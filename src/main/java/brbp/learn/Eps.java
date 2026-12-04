package brbp.learn;

import brbp.cover.CoverData;
import org.chocosolver.memory.IEnvironment;
import org.chocosolver.solver.Cause;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.search.SearchState;
import org.chocosolver.solver.search.limits.FailCounter;
import org.chocosolver.solver.search.loop.monitors.IMonitorOpenNode;
import org.chocosolver.solver.search.loop.monitors.IMonitorSolution;
import org.chocosolver.solver.search.loop.monitors.IMonitorUpBranch;
import org.chocosolver.solver.search.strategy.assignments.DecisionOperator;
import org.chocosolver.solver.search.strategy.assignments.DecisionOperatorFactory;
import org.chocosolver.solver.search.strategy.decision.Decision;
import org.chocosolver.solver.search.strategy.decision.IntDecision;
import org.chocosolver.solver.search.strategy.strategy.AbstractStrategy;
import org.chocosolver.solver.variables.IntVar;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Embarrassingly parallel search (Régin, Rezgui, Malapert, CP 2013; Malapert, Régin, Rezgui, JAIR 2016) for
 * {@link DNFLearner}.
 *
 * <p><b>Decomposition.</b> The search tree of the complete learner is cut at the smallest depth giving at least
 * {@code epsSubproblemsPerWorker} subproblems per worker: a depth-bounded DFS (iterative deepening) replays the
 * learner's own branching heuristic ({@link SearchKind#strategy}) on one model, propagating at every node, and keeps
 * the decision paths of the consistent nodes at the cut, plus the leaves above it. A decision and its refutation split
 * a domain into two disjoint parts, so the subproblems partition the solutions of the complete model (symmetry
 * breaking and dominance included), and they come in the order of the sequential search.
 *
 * <p><b>Resolution.</b> A pool of workers takes the subproblems in that order; each is solved on a fresh model with
 * its path posted as unary constraints and the strict bound of the best solution found so far. Every improving
 * solution is recorded once and becomes the bound of every running solver ({@link #shareBounds}). The result is optimal
 * iff every subproblem was solved to completion. With
 * {@link DNFLearner.Parallel#EPS_LNS}, one more thread runs the rule-wise LNS on the whole problem and feeds bounds.
 *
 * <p><b>Splitting on demand.</b> The search trees of DNF learning are very unbalanced ("literal used" prunes much more
 * than "literal unused"), so a static cut leaves a few huge subproblems at the end. When a worker is idle and the queue
 * is empty, every subproblem running for more than {@code epsSplitAfterMs} stops at its next node, and the regions its
 * search has not explored ({@link #openRegions}: the current node and the right branches still open on its decision
 * path) go to the front of the queue. Nothing unexplored is lost and at most one node per split is explored twice.
 */
final class Eps {

    /** Deepest cut tried by the decomposition. */
    static final int MAX_DEPTH = 64;

    /** A decision of a path, {@code op(var, value)} or its refutation; {@code var} indexes {@link SearchKind#decisionVars}. */
    record Step(int var, DecisionOperator<IntVar> op, int value, boolean refuted) {
    }

    /** Subproblems in the order of the sequential search, the depth of the cut and the nodes of the decomposition. */
    record Decomposition(List<List<Step>> subproblems, int depth, long nodes) {
    }

    private Eps() {
    }

    /** Splits the search space of the complete learner (see the class comment); no subproblem = no solution. */
    static Decomposition decompose(CoverData data, DNFLearner.Config cfg, int target, long deadlineNanos) {
        DNFLearner.Built b = DNFLearner.build(data, cfg, cfg.strictUpperBound, false);
        IntVar[] vars = SearchKind.decisionVars(b.x);
        Map<IntVar, Integer> index = new IdentityHashMap<>();
        for (int i = 0; i < vars.length; i++) {
            index.put(vars[i], i);
        }
        SearchKind kind = cfg.search == SearchKind.CHOCO_DEFAULT ? SearchKind.RULES_TOP_FIRST : cfg.search;
        AbstractStrategy<IntVar> strategy = kind.strategy(b.model, b.x, cfg.seed, data, cfg.fnWeight, cfg.fpWeight,
                cfg.literalWeight);
        strategy.init();
        Solver solver = b.model.getSolver();
        try {
            solver.propagate();
        } catch (ContradictionException e) {
            return new Decomposition(List.of(), 0, 1);
        }
        long[] nodes = {1};
        List<List<Step>> subproblems = List.of(List.of());
        int depth = 0;
        while (depth < MAX_DEPTH && subproblems.size() < target && System.nanoTime() < deadlineNanos) {
            List<List<Step>> deeper = new ArrayList<>();
            boolean[] cut = {false};
            dfs(solver, strategy, index, depth + 1, new ArrayList<>(), deeper, cut, nodes);
            depth++;
            subproblems = deeper;
            if (!cut[0]) {
                break; // the whole tree is shallower than the cut: deeper cuts give the same subproblems
            }
        }
        return new Decomposition(subproblems, depth, nodes[0]);
    }

    private static void dfs(Solver solver, AbstractStrategy<IntVar> strategy, Map<IntVar, Integer> index, int depth,
                            List<Step> path, List<List<Step>> out, boolean[] cut, long[] nodes) {
        if (path.size() == depth) {
            out.add(List.copyOf(path));
            cut[0] = true;
            return;
        }
        Decision<IntVar> d = strategy.getDecision();
        if (d == null) {
            out.add(List.copyOf(path)); // every decision variable is fixed
            return;
        }
        IntDecision decision = (IntDecision) d;
        IntVar var = decision.getDecisionVariable();
        int value = decision.getDecisionValue();
        DecisionOperator<IntVar> op = decision.getDecOp();
        decision.free();
        Integer id = index.get(var);
        if (id == null) {
            throw new IllegalStateException("the strategy branches on a non-decision variable " + var);
        }
        IEnvironment env = solver.getModel().getEnvironment();
        for (boolean refuted : new boolean[]{false, true}) {
            nodes[0]++;
            env.worldPush();
            try {
                if (refuted) {
                    op.unapply(var, value, Cause.Null);
                } else {
                    op.apply(var, value, Cause.Null);
                }
                solver.propagate();
                path.add(new Step(id, op, value, refuted));
                dfs(solver, strategy, index, depth, path, out, cut, nodes);
                path.remove(path.size() - 1);
            } catch (ContradictionException e) {
                solver.getEngine().flush(); // inconsistent branch: no subproblem
            }
            env.worldPop();
        }
    }

    /** Posts a step of a path as a unary constraint on {@code var}. */
    static void post(Model model, IntVar var, Step s) {
        String op;
        if (s.op() == DecisionOperatorFactory.makeIntEq()) {
            op = s.refuted() ? "!=" : "=";
        } else if (s.op() == DecisionOperatorFactory.makeIntNeq()) {
            op = s.refuted() ? "=" : "!=";
        } else if (s.op() == DecisionOperatorFactory.makeIntSplit()) {
            op = s.refuted() ? ">" : "<=";
        } else if (s.op() == DecisionOperatorFactory.makeIntReverseSplit()) {
            op = s.refuted() ? "<" : ">=";
        } else {
            throw new IllegalArgumentException("unsupported decision operator " + s.op());
        }
        model.arithm(var, op, s.value()).post();
    }

    /** Builds the complete model of a subproblem: its path, and the strict bound {@code strictUpperBound} if any. */
    static DNFLearner.Built subproblem(CoverData data, DNFLearner.Config cfg, List<Step> path, Long strictUpperBound) {
        DNFLearner.Built b = DNFLearner.build(data, cfg, strictUpperBound, false);
        IntVar[] vars = SearchKind.decisionVars(b.x);
        for (Step s : path) {
            post(b.model, vars[s.var()], s);
        }
        return b;
    }

    /** Statistics of a run: initial subproblems, depth of the cut, subproblems solved, splits and their pieces. */
    static final class Stats {
        int subproblems;
        int depth;
        int solved;
        int splits;
        int pieces;
    }

    /** Learns with {@code cfg.threads} threads (see the class comment). */
    static LearnedDNF learn(CoverData data, DNFLearner.Config cfg) {
        return learn(data, cfg, new Stats());
    }

    static LearnedDNF learn(CoverData data, DNFLearner.Config cfg, Stats stats) {
        long start = System.nanoTime();
        long deadline = cfg.timeLimitMs > 0 ? start + cfg.timeLimitMs * 1_000_000L : Long.MAX_VALUE;
        boolean withLns = cfg.parallel == DNFLearner.Parallel.EPS_LNS;
        int nbWorkers = Math.max(1, withLns ? cfg.threads - 1 : cfg.threads);
        // at most a tenth of the time limit for the decomposition
        long decompositionDeadline = cfg.timeLimitMs > 0 ? start + cfg.timeLimitMs * 100_000L : Long.MAX_VALUE;
        Decomposition dec = decompose(data, cfg, Math.max(1, cfg.epsSubproblemsPerWorker) * nbWorkers,
                decompositionDeadline);
        Shared shared = new Shared(data, cfg, deadline, nbWorkers, dec.subproblems());
        shared.nodes.addAndGet(dec.nodes());
        ExecutorService pool = Executors.newFixedThreadPool(nbWorkers + (withLns ? 1 : 0));
        List<Future<?>> workers = new ArrayList<>();
        for (int w = 0; w < nbWorkers; w++) {
            workers.add(pool.submit(shared::work));
        }
        Future<?> lns = withLns && !dec.subproblems().isEmpty() ? pool.submit(shared::lns) : null;
        try {
            for (Future<?> f : workers) {
                f.get();
            }
            shared.stop.set(true);
            if (lns != null) {
                lns.get();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (ExecutionException e) {
            throw new IllegalStateException(e.getCause());
        } finally {
            shared.stop.set(true);
            pool.shutdownNow();
        }
        boolean optimal = !shared.incomplete.get();
        double time = (System.nanoTime() - start) / 1e9;
        stats.subproblems = dec.subproblems().size();
        stats.depth = dec.depth();
        stats.solved = shared.solved.get();
        stats.splits = shared.splits.get();
        stats.pieces = shared.pieces.get();
        if (Boolean.getBoolean("brbp.eps.verbose")) {
            System.err.printf("# eps: %d workers%s, %d subproblems at depth %d (%d nodes), %d solved, %d splits into "
                            + "%d pieces, %.2fs%n", nbWorkers, withLns ? " + LNS" : "", dec.subproblems().size(),
                    dec.depth(), dec.nodes(), shared.solved.get(), shared.splits.get(), shared.pieces.get(), time);
        }
        DNFLearner.Incumbent inc = shared.inc;
        if (inc.solutions == 0) { // optimal = every subproblem finished: no solution exists (below the bound)
            int[][] theta = new int[cfg.maxRules][data.nbLiterals()];
            return new LearnedDNF(theta, new boolean[cfg.maxRules], 0, 0, data.totalPos(), data.totalNeg(), 0,
                    Long.MIN_VALUE, false, optimal, time, shared.nodes.get(), shared.fails.get(), 0);
        }
        return new LearnedDNF(inc.theta, inc.active, inc.pos, inc.neg, data.totalPos(), data.totalNeg(), inc.lits,
                inc.objective, true, optimal, time, shared.nodes.get(), shared.fails.get(), inc.solutions);
    }

    /**
     * Bound sharing between parallel solvers: every improving solution of the solver of {@code b} is recorded in
     * {@code inc} (once, under its lock) and its objective-variable value published in {@code best}; the solver pulls
     * {@code best} into its objective manager whenever it backtracks. Pulling at a backtrack, in the solver's own
     * thread, means the new cut is propagated before the next decision is chosen: a cut pushed from another thread
     * ({@link Solver#onReceivingExternalCut}) can land between the choice of a split decision and its application and
     * void it (sound, but it trips Choco's assertions).
     */
    static void shareBounds(DNFLearner.Built b, CoverData data, DNFLearner.Config cfg, long shift,
                            DNFLearner.Incumbent inc, AtomicLong best, Runnable afterRecord) {
        Solver solver = b.model.getSolver();
        solver.plugMonitor((IMonitorSolution) () -> {
            int value = b.objective.getValue();
            synchronized (inc) {
                if (value + shift < inc.objective) {
                    inc.record(b, data, cfg);
                    best.accumulateAndGet(value, Math::min);
                    if (afterRecord != null) {
                        afterRecord.run();
                    }
                }
            }
        });
        solver.plugMonitor(new IMonitorUpBranch() {
            @Override
            public void beforeUpBranch() {
                long v = best.get();
                if (v != Long.MAX_VALUE) {
                    solver.getObjectiveManager().updateBestSolution((int) v);
                }
            }
        });
    }

    /**
     * The regions of a subproblem that its search has not explored yet, as paths in depth-first order: the subtree of
     * the current node, then, from the deepest to the shallowest, the right branch of every decision of the current
     * path that is still on its left branch. Only valid when the current node has just been propagated and not yet
     * branched on (Choco's {@code beforeOpenNode}): every decision of the path is then applied, on its left branch
     * (one try left) or on its right branch (none), and the subtree of the current node is untouched.
     */
    static List<List<Step>> openRegions(Solver solver, List<Step> path, Map<IntVar, Integer> index) {
        List<Step> current = new ArrayList<>(path);
        List<List<Step>> rights = new ArrayList<>();
        var dp = solver.getDecisionPath();
        for (int i = 0; i < dp.size(); i++) {
            if (!(dp.getDecision(i) instanceof IntDecision d)) {
                continue; // the root decision
            }
            Integer id = index.get(d.getDecisionVariable());
            if (id == null) {
                throw new IllegalStateException("decision on a non-decision variable " + d);
            }
            boolean leftOpen = d.getArity() == 2 && d.triesLeft() == 1;
            boolean refuted = d.getArity() == 2 && d.triesLeft() == 0;
            if (leftOpen) {
                List<Step> right = new ArrayList<>(current);
                right.add(new Step(id, d.getDecOp(), d.getDecisionValue(), true));
                rights.add(right);
            }
            current.add(new Step(id, d.getDecOp(), d.getDecisionValue(), refuted));
        }
        List<List<Step>> regions = new ArrayList<>();
        regions.add(current);
        for (int i = rights.size() - 1; i >= 0; i--) {
            regions.add(rights.get(i));
        }
        return regions;
    }

    /**
     * State shared by the workers: queue of subproblems (split on demand when a worker is idle and the queue is
     * empty), incumbent, running solvers (for external cuts), stop flag, statistics.
     */
    private static final class Shared {
        final CoverData data;
        final DNFLearner.Config cfg;
        final long deadline;
        final long shift;
        final int nbWorkers;
        final Deque<List<Step>> queue;
        int idle; // guarded by queue
        boolean finished; // guarded by queue
        volatile boolean hungry; // an idle worker waits and the queue is empty
        final DNFLearner.Incumbent inc = new DNFLearner.Incumbent();
        /** Objective-variable value of the incumbent, pulled by every solver when it backtracks. */
        final AtomicLong best = new AtomicLong(Long.MAX_VALUE);
        final AtomicBoolean stop = new AtomicBoolean(false);
        final AtomicBoolean incomplete = new AtomicBoolean(false);
        final AtomicLong nodes = new AtomicLong();
        final AtomicLong fails = new AtomicLong();
        final AtomicInteger solved = new AtomicInteger();
        final AtomicInteger splits = new AtomicInteger();
        final AtomicInteger pieces = new AtomicInteger();

        Shared(CoverData data, DNFLearner.Config cfg, long deadline, int nbWorkers, List<List<Step>> subproblems) {
            this.data = data;
            this.cfg = cfg;
            this.deadline = deadline;
            this.shift = (long) cfg.fnWeight * data.totalPos();
            this.nbWorkers = nbWorkers;
            this.queue = new ArrayDeque<>(subproblems);
        }

        /**
         * Next subproblem, or null when every worker is idle and the queue is empty, or on stop or at the deadline
         * (which stops every worker).
         */
        List<Step> take() throws InterruptedException {
            synchronized (queue) {
                idle++;
                hungry = queue.isEmpty();
                queue.notifyAll();
                while (queue.isEmpty() && !finished && !stop.get()) {
                    if (idle == nbWorkers) {
                        finished = true;
                        queue.notifyAll();
                        break;
                    }
                    if (System.nanoTime() >= deadline) {
                        stop.set(true);
                        break;
                    }
                    queue.wait(20);
                }
                idle--;
                if (System.nanoTime() >= deadline) {
                    stop.set(true);
                }
                List<Step> next = finished || stop.get() ? null : queue.pollFirst();
                hungry = idle > 0 && queue.isEmpty();
                return next;
            }
        }

        /** Puts the open regions of a split subproblem in front of the queue, in depth-first order. */
        void pushFront(List<List<Step>> regions) {
            synchronized (queue) {
                for (int i = regions.size() - 1; i >= 0; i--) {
                    queue.addFirst(regions.get(i));
                }
                hungry = idle > 0 && queue.isEmpty();
                queue.notifyAll();
            }
        }

        /** Worker loop: solve subproblems until the queue is exhausted; split on demand. */
        void work() {
            try {
                List<Step> path;
                while ((path = take()) != null) {
                    solve(path);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                incomplete.set(true);
            } finally {
                synchronized (queue) {
                    if (!queue.isEmpty()) {
                        incomplete.set(true); // stopped (deadline or error) with subproblems left
                    }
                }
            }
        }

        /**
         * Solves one subproblem: to completion, or until the deadline, or until split on demand. The split is decided
         * when a node is about to be opened (the only state where {@link #openRegions} is exact) and never at the
         * root of the subproblem, so every split makes progress; the solver then stops at its next check.
         */
        void solve(List<Step> path) {
            Long bound;
            synchronized (inc) {
                bound = inc.solutions > 0 ? Long.valueOf(inc.objective) : cfg.strictUpperBound;
            }
            DNFLearner.Built b = subproblem(data, cfg, path, bound);
            Solver solver = b.model.getSolver();
            long sliceStart = System.nanoTime();
            long minSlice = cfg.epsSplitAfterMs * 1_000_000L;
            IntVar[] vars = SearchKind.decisionVars(b.x);
            Map<IntVar, Integer> index = new IdentityHashMap<>();
            for (int i = 0; i < vars.length; i++) {
                index.put(vars[i], i);
            }
            List<List<List<Step>>> split = new ArrayList<>(1);
            solver.plugMonitor(new IMonitorOpenNode() {
                @Override
                public void beforeOpenNode() {
                    if (split.isEmpty() && hungry && System.nanoTime() - sliceStart >= minSlice
                            && solver.getDecisionPath().size() > 1) {
                        split.add(openRegions(solver, path, index));
                    }
                }
            });
            solver.addStopCriterion(() -> !split.isEmpty());
            boolean done = run(b, false);
            if (done) {
                solved.incrementAndGet();
            } else if (!split.isEmpty() && !stop.get() && System.nanoTime() < deadline) {
                List<List<Step>> regions = split.get(0);
                splits.incrementAndGet();
                pieces.addAndGet(regions.size());
                pushFront(regions);
            } else {
                incomplete.set(true); // deadline or stop: this subproblem is not finished
                stop.set(true);
            }
        }

        /** Rule-wise LNS on the whole problem until the workers are done (EPS_LNS). */
        void lns() {
            DNFLearner.Config c = cfg.copy();
            c.seed = cfg.seed + 1;
            DNFLearner.Built b = DNFLearner.build(data, c, cfg.strictUpperBound, true);
            b.model.getSolver().setLNS(new RuleNeighborhood(SearchKind.decisionVars(b.x), cfg.maxRules, c.seed),
                    new FailCounter(b.model, cfg.lnsFailLimit));
            run(b, true);
        }

        /** Runs a solver to its end; true iff its search tree was exhausted (never for LNS). */
        private boolean run(DNFLearner.Built b, boolean lns) {
            Solver solver = b.model.getSolver();
            if (deadline != Long.MAX_VALUE) {
                solver.limitTime(Math.max(1, (deadline - System.nanoTime()) / 1_000_000));
            }
            solver.addStopCriterion(stop::get);
            shareBounds(b, data, cfg, shift, inc, best, cfg.stopAtFirstSolution ? () -> stop.set(true) : null);
            try {
                while (solver.solve()) {
                    // solutions are recorded and shared by the monitors
                }
            } finally {
                nodes.addAndGet(solver.getNodeCount());
                fails.addAndGet(solver.getFailCount());
            }
            return !lns && solver.getSearchState() == SearchState.TERMINATED;
        }
    }
}
