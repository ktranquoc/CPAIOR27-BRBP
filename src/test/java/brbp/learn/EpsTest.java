package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import brbp.data.Dataset;
import brbp.data.Loaders;
import brbp.data.Vocabulary;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.search.strategy.Search;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Embarrassingly parallel search: the decomposition partitions the solutions of the complete model (none lost, none
 * duplicated) for every branching strategy, and the parallel learner returns proven optima equal to exhaustive
 * enumeration.
 */
class EpsTest {

    private static CoverData randomData(Random rnd, int m, int n, int maxTop) {
        MonotoneLiteral[] lits = new MonotoneLiteral[n];
        for (int j = 0; j < n; j++) {
            int top = 1 + rnd.nextInt(maxTop);
            int[] t = new int[m];
            for (int e = 0; e < m; e++) {
                t[e] = rnd.nextInt(top + 1);
            }
            String[] labels = new String[top];
            for (int v = 0; v < top; v++) {
                labels[v] = "L" + j + "<=" + v;
            }
            lits[j] = MonotoneLiteral.of("L" + j, MonotoneLiteral.Kind.CUSTOM, top, t, labels);
        }
        if (rnd.nextInt(3) == 0) {
            int[] wp = new int[m];
            int[] wn = new int[m];
            for (int e = 0; e < m; e++) {
                wp[e] = rnd.nextInt(3);
                wn[e] = rnd.nextInt(3);
            }
            return CoverData.of(lits, wp, wn);
        }
        boolean[] pos = new boolean[m];
        for (int e = 0; e < m; e++) {
            pos[e] = rnd.nextBoolean();
        }
        return CoverData.ofLabels(lits, pos);
    }

    private static DNFLearner.Config randomConfig(Random rnd, int nbRules) {
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = nbRules;
        c.fnWeight = 1 + rnd.nextInt(5);
        c.fpWeight = 1 + rnd.nextInt(5);
        c.literalWeight = rnd.nextInt(3);
        c.ruleWeight = rnd.nextInt(3);
        c.hammingLoss = rnd.nextInt(3) == 0;
        c.dominance = rnd.nextInt(4) != 0;
        c.symmetryBreaking = rnd.nextInt(4) != 0;
        c.maxLiteralsPerRule = rnd.nextInt(4) == 0 ? 1 : null;
        c.timeLimitMs = 0;
        c.search = SearchKind.values()[rnd.nextInt(SearchKind.values().length)];
        return c;
    }

    /**
     * All solutions of a model (the objective removed, and a plain input-order search since Choco's default search
     * requires an objective), as "active:theta|" keys; the other variables are functions of these.
     */
    private static List<String> solutions(DNFLearner.Built b) {
        b.model.clearObjective();
        Solver s = b.model.getSolver();
        s.setSearch(Search.inputOrderLBSearch(SearchKind.decisionVars(b.x)));
        List<String> keys = new java.util.ArrayList<>();
        while (s.solve()) {
            keys.add(key(b));
        }
        return keys;
    }

    @Test
    void decompositionPartitionsTheSolutions() {
        Random rnd = new Random(41);
        int split = 0;
        for (int it = 0; it < 80; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            int target = 1 + rnd.nextInt(20);
            Eps.Decomposition dec = Eps.decompose(d, c, target, Long.MAX_VALUE);
            List<String> all = solutions(DNFLearner.build(d, c, null, false));
            Set<String> expected = new HashSet<>(all);
            assertEquals(all.size(), expected.size(), "the complete model enumerates a solution twice");
            Set<String> union = new HashSet<>();
            for (List<Eps.Step> path : dec.subproblems()) {
                for (String key : solutions(Eps.subproblem(d, c, path, null))) {
                    assertTrue(union.add(key), "instance " + it + ": solution " + key + " in two subproblems");
                }
            }
            assertEquals(expected, union, "instance " + it + " (" + c.search + ", depth " + dec.depth() + ")");
            split += dec.subproblems().size() > 1 ? 1 : 0;
            if (!expected.isEmpty() && dec.depth() < Eps.MAX_DEPTH) {
                // the cut stops at the target or when the whole tree is above it
                assertTrue(dec.subproblems().size() >= Math.min(target, 1));
            }
        }
        assertTrue(split > 40, "the decomposition rarely splits: " + split);
    }

    /**
     * Splitting on demand: after interrupting the search of a (sub)problem at an arbitrary node, the solutions found
     * so far and those of its open regions are all its solutions; the regions are pairwise disjoint and only the
     * first one (the current node) may repeat a solution found before the interruption.
     */
    @Test
    void openRegionsCoverWhatAnInterruptedSearchLeft() {
        Random rnd = new Random(43);
        SearchKind[] kinds = {SearchKind.GREEDY, SearchKind.GREEDY_SPLIT, SearchKind.RULES_TOP_FIRST,
                SearchKind.DOMWDEG_TOP_FIRST, SearchKind.DOMWDEG_SPLIT};
        int interrupted = 0;
        for (int it = 0; it < 120; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = kinds[rnd.nextInt(kinds.length)];
            Set<String> all = new HashSet<>(solutions(DNFLearner.build(d, c, null, false)));
            // a subproblem of the static decomposition, searched with the learner's own strategy until a node limit
            List<List<Eps.Step>> subs = Eps.decompose(d, c, 1 + rnd.nextInt(4), Long.MAX_VALUE).subproblems();
            if (subs.isEmpty()) {
                assertTrue(all.isEmpty());
                continue;
            }
            List<Eps.Step> path = subs.get(rnd.nextInt(subs.size()));
            Set<String> expected = new HashSet<>(solutions(Eps.subproblem(d, c, path, null)));
            DNFLearner.Built b = Eps.subproblem(d, c, path, null);
            b.model.clearObjective();
            Solver s = b.model.getSolver();
            java.util.Map<org.chocosolver.solver.variables.IntVar, Integer> index = new java.util.IdentityHashMap<>();
            org.chocosolver.solver.variables.IntVar[] vars = SearchKind.decisionVars(b.x);
            for (int i = 0; i < vars.length; i++) {
                index.put(vars[i], i);
            }
            // as in Eps.Shared.solve: capture the open regions when the k-th node (not the root) is about to be
            // opened, then stop
            int nodeLimit = 1 + rnd.nextInt(12);
            int[] opened = {0};
            List<List<List<Eps.Step>>> captured = new java.util.ArrayList<>();
            s.plugMonitor(new org.chocosolver.solver.search.loop.monitors.IMonitorOpenNode() {
                @Override
                public void beforeOpenNode() {
                    if (captured.isEmpty() && ++opened[0] >= nodeLimit && s.getDecisionPath().size() > 1) {
                        captured.add(Eps.openRegions(s, path, index));
                    }
                }
            });
            s.addStopCriterion(() -> !captured.isEmpty());
            Set<String> found = new HashSet<>();
            while (s.solve()) {
                found.add(key(b));
            }
            if (captured.isEmpty()) {
                assertEquals(expected, found, "instance " + it);
                continue;
            }
            interrupted++;
            List<List<Eps.Step>> regions = captured.get(0);
            Set<String> covered = new HashSet<>(found);
            Set<String> seen = new HashSet<>();
            for (int r = 0; r < regions.size(); r++) {
                for (String k : solutions(Eps.subproblem(d, c, regions.get(r), null))) {
                    assertTrue(seen.add(k), "instance " + it + ": regions overlap on " + k);
                    assertTrue(r == 0 || !found.contains(k), "instance " + it + ": region " + r + " repeats " + k);
                    covered.add(k);
                }
            }
            assertEquals(expected, covered, "instance " + it + " (" + c.search + ")");
        }
        assertTrue(interrupted > 30, "too few interrupted searches: " + interrupted);
    }

    private static String key(DNFLearner.Built b) {
        StringBuilder sb = new StringBuilder();
        for (int k = 0; k < b.x.nbRules(); k++) {
            sb.append(b.x.active()[k].getValue()).append(':');
            for (int j = 0; j < b.x.theta()[k].length; j++) {
                sb.append(b.x.theta()[k][j].getValue()).append(',');
            }
            sb.append('|');
        }
        return sb.toString();
    }

    /** End to end with aggressive splitting (split as soon as a worker is idle): still exact. */
    @Test
    void parallelSearchWithAggressiveSplittingMatchesExhaustiveEnumeration() {
        Random rnd = new Random(44);
        int splits = 0;
        for (int it = 0; it < 60; it++) {
            // somewhat larger than elsewhere (still enumerable) so that workers run out of work while others search
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 4 + rnd.nextInt(9), 2 + rnd.nextInt(3), 3);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = rnd.nextBoolean() ? SearchKind.GREEDY : SearchKind.DOMWDEG_SPLIT;
            c.threads = 2 + rnd.nextInt(3);
            c.parallel = rnd.nextBoolean() ? DNFLearner.Parallel.EPS : DNFLearner.Parallel.EPS_LNS;
            c.epsSubproblemsPerWorker = 1;
            c.epsSplitAfterMs = 0;
            c.seed = it;
            Integer maxLen = c.maxLiteralsPerRule;
            long[] best = {Long.MAX_VALUE};
            Exhaustive.forEach(d, nbRules, x -> {
                boolean ok = true;
                for (int k = 0; k < nbRules; k++) {
                    ok &= maxLen == null || !x.active()[k] || x.ruleLiterals()[k] <= maxLen;
                }
                if (ok) {
                    best[0] = Math.min(best[0], cost(c, d, x));
                }
            });
            Eps.Stats stats = new Eps.Stats();
            LearnedDNF r = Eps.learn(d, c, stats);
            splits += stats.splits;
            String where = "instance " + it + " " + c.parallel + " threads " + c.threads + " " + c.search;
            assertTrue(r.solved() && r.optimal(), where + ": not solved/proven");
            assertEquals(best[0], r.objective(), where);
            assertEquals(best[0], cost(c, d, Exhaustive.evaluate(d, r.theta(), r.active())), where);
        }
        // how often a worker finds the others busy depends on thread scheduling: only require that it happened
        assertTrue(splits > 0, "splitting on demand was never exercised");
    }

    private static long cost(DNFLearner.Config c, CoverData d, Exhaustive.Dnf x) {
        long fp = x.neg();
        if (c.hammingLoss) {
            fp = 0;
            for (int k = 0; k < x.active().length; k++) {
                fp += x.negRule()[k];
            }
        }
        return (long) c.fnWeight * (d.totalPos() - x.pos()) + (long) c.fpWeight * fp
                + (long) c.literalWeight * x.literals() + (long) c.ruleWeight * x.rules();
    }

    @Test
    void parallelSearchMatchesExhaustiveEnumeration() {
        Random rnd = new Random(42);
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            if (nbRules == 3) {
                c.search = SearchKind.GREEDY;
            }
            c.maxFalsePositives = rnd.nextInt(4) == 0 ? rnd.nextInt(2) : null;
            c.threads = 2 + rnd.nextInt(3);
            c.parallel = rnd.nextBoolean() ? DNFLearner.Parallel.EPS : DNFLearner.Parallel.EPS_LNS;
            c.epsSubproblemsPerWorker = 1 + rnd.nextInt(4);
            c.seed = it;
            Integer maxFp = c.maxFalsePositives;
            Integer maxLen = c.maxLiteralsPerRule;
            long[] best = {Long.MAX_VALUE};
            Exhaustive.forEach(d, nbRules, x -> {
                boolean ok = maxFp == null || x.neg() <= maxFp;
                for (int k = 0; k < nbRules; k++) {
                    ok &= maxLen == null || !x.active()[k] || x.ruleLiterals()[k] <= maxLen;
                }
                if (ok) {
                    best[0] = Math.min(best[0], cost(c, d, x));
                }
            });
            LearnedDNF r = DNFLearner.learn(d, c);
            String where = "instance " + it + " " + c.parallel + " threads " + c.threads + " " + c.search;
            if (best[0] == Long.MAX_VALUE) {
                assertFalse(r.solved(), where + ": infeasible but solved");
                continue;
            }
            assertTrue(r.solved() && r.optimal(), where + ": not solved/proven");
            assertEquals(best[0], r.objective(), where);
            Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
            assertEquals(check.pos(), r.pos(), where);
            assertEquals(check.neg(), r.neg(), where);
            assertEquals(check.literals(), r.nbLiterals(), where);
            assertEquals(best[0], cost(c, d, check), where);
        }
    }

    /** On a real dataset, both EPS modes prove the optimum of the sequential learner. */
    @Test
    void parallelSearchAgreesWithSequentialOnCp4im() throws IOException {
        Dataset ds = Loaders.cp4im(Path.of("data/cp4im/vote.txt"));
        CoverData d = Vocabulary.cp4imItems(ds, true).coverData(ds, ds.allRows()).mergeDuplicates();
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 2;
        c.fnWeight = 1;
        c.fpWeight = 1;
        c.literalWeight = 2;
        c.ruleWeight = 2;
        c.timeLimitMs = 120_000;
        LearnedDNF seq = DNFLearner.learn(d, c);
        assertTrue(seq.optimal());
        for (DNFLearner.Parallel mode : Arrays.asList(DNFLearner.Parallel.EPS, DNFLearner.Parallel.EPS_LNS)) {
            DNFLearner.Config p = c.copy();
            p.threads = 3;
            p.parallel = mode;
            LearnedDNF par = DNFLearner.learn(d, p);
            assertTrue(par.optimal(), mode + " not proven");
            assertEquals(seq.objective(), par.objective(), mode.toString());
        }
    }
}
