package brbp.cover;

import org.chocosolver.solver.constraints.Propagator;
import org.chocosolver.solver.constraints.PropagatorPriority;
import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.variables.IntVar;
import org.chocosolver.util.ESat;

import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

/**
 * Propagator of the global constraint
 * <pre>
 *   DNFCover(theta, A, G, L [, G_1..G_K, L_1..L_K])
 * </pre>
 * over {@code K} rule slots {@code q} and the parameterized literals {@code j \in J} of a {@link CoverData}, whose rows
 * are {@code t \in T} (the notation is that of the paper; the README maps it to the names in the code):
 * <ul>
 *   <li>{@code theta[q][j] \in [0, d_j]} is the parameter of literal {@code j} in rule {@code q}
 *       ({@code d_j} = literal unused);</li>
 *   <li>{@code A[q] \in {0,1}} tells whether rule {@code q} is part of the DNF (an inactive rule covers nothing);</li>
 *   <li>{@code cov_q = {t : A[q] = 1 and e_j(t) \le theta[q][j] \ \forall j}}, with {@code e_j(t)} the entry index of row
 *       {@code t}, and {@code U = \bigcup_q cov_q};</li>
 *   <li>{@code G = \omega^+(U)}, {@code L = \omega^-(U)} (gain and cost), and optionally {@code G_q = \omega^+(cov_q)} and
 *       {@code L_q = \omega^-(cov_q)}.</li>
 * </ul>
 *
 * <p><b>Filtering.</b> Because every cover grows with every parameter, the covers reachable from the current domains
 * are bracketed by a <em>kernel</em> (all parameters at their lower bound; surely active rules only) and an
 * <em>envelope</em> (all parameters at their upper bound; possibly active rules). With {@code X} any count:
 * <ol>
 *   <li>R1 bounds every count by its value on the kernel and on the envelope (both are reached by a completion, so
 *       they are tight);</li>
 *   <li>R2 removes the values {@code v} of {@code theta[q][j]} such that, with every other parameter at its upper
 *       bound, some {@code lb(X)} cannot be reached ("envelope rules"; it raises the lower bound);</li>
 *   <li>R3 (rule {@code q} surely active) removes the values {@code v} such that, with every other parameter at its
 *       lower bound, some {@code ub(X)} is exceeded ("kernel rules"; it lowers the upper bound);</li>
 *   <li>R4 fixes the activations in the same way; the passes are repeated up to a fixpoint.</li>
 * </ol>
 * The counts are monotone in each parameter, so the rules only move bounds, and each new bound is found by a
 * binary search. With {@code W = \lceil |T|/64 \rceil}, one pass costs {@code O(K \cdot |J| \cdot W \cdot \log d \cdot b)} where {@code d} is the
 * largest literal domain and {@code b} the number of weight bit-slices (1 for unit weights).
 *
 * <p><b>Consistency.</b> At the fixpoint, each count variable is bounds consistent and every remaining value of
 * every parameter has a support for a single one-sided bound {@code X \ge lb(X)} or {@code X \le ub(X)} on one count
 * taken alone. Deciding whether the full constraint has a solution is NP-complete, already for {@code K = 1}, binary
 * items, a lower bound on {@code G} and {@code L \le 0} (reduction from Vertex Cover).
 */
public final class PropDNFCover extends Propagator<IntVar> {

    /** Switches used for ablation studies; the default enables everything. */
    public static final class Options {
        /** Use the envelope rules (raise lower bounds of parameters, force rules active). */
        public boolean envelopeRules = true;
        /** Use the kernel rules (lower upper bounds of parameters, force rules inactive). */
        public boolean kernelRules = true;
        /** Iterate the pass until nothing changes (otherwise a single pass per call). */
        public boolean fixpoint = true;

        public static Options defaults() {
            return new Options();
        }

        /**
         * One filtering pass per call (plus a final update of the count bounds) instead of a fixpoint loop: Choco
         * calls the propagator again whenever another constraint modifies its variables. Soundness is unaffected;
         * the consistency guarantee only holds for {@link #defaults()}.
         */
        public static Options singlePass() {
            Options o = new Options();
            o.fixpoint = false;
            return o;
        }
    }

    private final CoverData data;
    private final int nbRules;
    private final int nbLits;
    private final IntVar[][] theta;
    private final IntVar[] active;
    private final IntVar pos;
    private final IntVar neg;
    private final IntVar[] posRule;
    private final IntVar[] negRule;
    private final Options options;
    private final int[] top;

    // scratch buffers: sets of rows as bitsets of W = ceil(|T| / 64) words; names of the paper in brackets
    private final long[][] kr;        // kernel of each rule [K_q]: krCore[q] if A_q is fixed to 1, else empty
    private final long[][] ev;        // envelope of each rule [E_q]: parameters at their upper bounds; empty if A_q = 0
    private final long[][] krCore;    // conjunction at the lower bounds, whatever A_q [\hat{K}_q]
    private final long[][] krOthers;  // union of the kernels of the other rules [K_{-q}]
    private final long[][] evOthers;  // union of the envelopes of the other rules [E_{-q}]
    private final long[] krAll;       // kernel of the union [K]: rows surely covered
    private final long[] evAll;       // envelope of the union [E]: rows possibly covered
    private final long[][] pre;       // prefix intersections over the literals of one rule (see prefixSuffix)
    private final long[][] suf;       // suffix intersections
    private final long[] loo;         // the rule without literal j, "leave one out" [\hat{K}_q^{\setminus j} or \hat{E}_q^{\setminus j}]
    private final long[] diff;        // loo minus what the other rules already cover
    private final long[] tmp;
    private final int[] list;
    private final int[] posInList;
    private final int[] thetaLb;
    private final int[] thetaUb;

    // statistics
    private long nbCalls;
    private long nbPasses;
    private long nbBoundUpdates;

    /**
     * @param data    literals and weights
     * @param theta   parameters, {@code theta[k][j]} for rule {@code k} and literal {@code j}
     * @param active  activation variables (0/1), or {@code null} if every rule is active
     * @param pos     total positive weight covered by the DNF
     * @param neg     total negative weight covered by the DNF
     * @param posRule positive weight covered by each rule, or {@code null}
     * @param negRule negative weight covered by each rule, or {@code null}
     * @param options filtering switches, or {@code null} for the defaults
     */
    public PropDNFCover(CoverData data, IntVar[][] theta, IntVar[] active, IntVar pos, IntVar neg,
                        IntVar[] posRule, IntVar[] negRule, Options options) {
        super(scope(theta, active, pos, neg, posRule, negRule), PropagatorPriority.CUBIC, false);
        this.data = data;
        this.nbRules = theta.length;
        this.nbLits = data.nbLiterals();
        if (nbRules == 0) {
            throw new IllegalArgumentException("DNFCover needs at least one rule");
        }
        for (IntVar[] row : theta) {
            if (row.length != nbLits) {
                throw new IllegalArgumentException("each rule needs " + nbLits + " parameter variables");
            }
        }
        if (active != null && active.length != nbRules) {
            throw new IllegalArgumentException("active must have one variable per rule");
        }
        if (posRule != null && posRule.length != nbRules || negRule != null && negRule.length != nbRules) {
            throw new IllegalArgumentException("per-rule count arrays must have one variable per rule");
        }
        this.theta = theta;
        this.active = active;
        this.pos = pos;
        this.neg = neg;
        this.posRule = posRule;
        this.negRule = negRule;
        this.options = options == null ? Options.defaults() : options;
        this.top = new int[nbLits];
        for (int j = 0; j < nbLits; j++) {
            top[j] = data.top(j);
        }
        int w = data.nbWords();
        this.kr = new long[nbRules][w];
        this.ev = new long[nbRules][w];
        this.krCore = new long[nbRules][w];
        this.krOthers = new long[nbRules][w];
        this.evOthers = new long[nbRules][w];
        this.krAll = new long[w];
        this.evAll = new long[w];
        this.pre = new long[nbLits + 1][w];
        this.suf = new long[nbLits + 1][w];
        this.loo = new long[w];
        this.diff = new long[w];
        this.tmp = new long[w];
        this.list = new int[nbLits];
        this.posInList = new int[nbLits];
        this.thetaLb = new int[nbLits];
        this.thetaUb = new int[nbLits];
    }

    private static IntVar[] scope(IntVar[][] theta, IntVar[] active, IntVar pos, IntVar neg,
                                  IntVar[] posRule, IntVar[] negRule) {
        Set<IntVar> seen = Collections.newSetFromMap(new IdentityHashMap<>());
        List<IntVar> vars = new ArrayList<>();
        for (IntVar[] row : theta) {
            for (IntVar v : row) {
                add(v, seen, vars);
            }
        }
        if (active != null) {
            for (IntVar v : active) {
                add(v, seen, vars);
            }
        }
        add(pos, seen, vars);
        add(neg, seen, vars);
        if (posRule != null) {
            for (IntVar v : posRule) {
                add(v, seen, vars);
            }
        }
        if (negRule != null) {
            for (IntVar v : negRule) {
                add(v, seen, vars);
            }
        }
        return vars.toArray(new IntVar[0]);
    }

    private static void add(IntVar v, Set<IntVar> seen, List<IntVar> vars) {
        if (v == null) {
            throw new IllegalArgumentException("null variable in DNFCover scope");
        }
        if (seen.add(v)) {
            vars.add(v);
        }
    }

    // ------------------------------------------------------------------ propagation

    @Override
    public void propagate(int evtmask) throws ContradictionException {
        nbCalls++;
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < nbLits; j++) {
                theta[k][j].updateBounds(0, top[j], this);
            }
            if (active != null) {
                active[k].updateBounds(0, 1, this);
            }
        }
        boolean changed;
        do {
            changed = pass();                 // R1, then R4, R2 and R3 for every rule
        } while (changed && options.fixpoint);
        if (changed) {
            // single-pass mode: the pass may have changed parameter domains after the counts were bounded; Choco
            // does not re-run a propagator on its own events, so bring the counts up to date (no more filtering)
            countBounds();
        }
    }

    private boolean possiblyActive(int k) {
        return active == null || active[k].getUB() >= 1;
    }

    private boolean surelyActive(int k) {
        return active == null || active[k].getLB() >= 1;
    }

    /** One filtering pass; returns true iff some domain changed. */
    private boolean pass() throws ContradictionException {
        nbPasses++;
        boolean changed = countBounds();
        // activation and parameters
        for (int k = 0; k < nbRules; k++) {
            if (active != null && !active[k].isInstantiated()) {
                changed |= filterActivation(k);
            }
            if (possiblyActive(k)) {
                changed |= filterRule(k);
            }
        }
        return changed;
    }

    /**
     * Computes the kernels and envelopes of the rules and of the union from the current domains and bounds the
     * count variables; returns true iff a count domain changed.
     * This is rule R1: by Lemma 1 of the paper (bracketing), every assignment covers between the kernel and the
     * envelope, and both ends are reached (all parameters at their lower, resp. upper bounds), so the minimum and
     * maximum of each count X are X(K) and X(E).
     */
    private boolean countBounds() throws ContradictionException {
        boolean changed = false;
        for (int k = 0; k < nbRules; k++) {
            if (possiblyActive(k)) {
                conjunction(k, false, ev[k]);
            } else {
                Bits.clearAll(ev[k]);
            }
            conjunction(k, true, krCore[k]);
            if (surelyActive(k)) {
                Bits.copy(krCore[k], kr[k]);
            } else {
                Bits.clearAll(kr[k]);
            }
        }
        others(ev, evOthers, evAll);
        others(kr, krOthers, krAll);
        // G in [\omega^+(K), \omega^+(E)], L in [\omega^-(K), \omega^-(E)]; per rule with K_q and E_q
        changed |= update(pos, data.posWeight(krAll), data.posWeight(evAll));
        changed |= update(neg, data.negWeight(krAll), data.negWeight(evAll));
        for (int k = 0; k < nbRules; k++) {
            if (posRule != null) {
                changed |= update(posRule[k], data.posWeight(kr[k]), data.posWeight(ev[k]));
            }
            if (negRule != null) {
                changed |= update(negRule[k], data.negWeight(kr[k]), data.negWeight(ev[k]));
            }
        }
        return changed;
    }

    private boolean update(IntVar x, int lb, int ub) throws ContradictionException {
        boolean c = x.updateBounds(lb, ub, this);
        if (c) {
            nbBoundUpdates++;
        }
        return c;
    }

    /** {@code dst} = conjunction of the literal covers of rule {@code k} at lower ({@code atLb}) or upper bounds. */
    private void conjunction(int k, boolean atLb, long[] dst) {
        Bits.copy(data.allExamples(), dst);
        for (int j = 0; j < nbLits; j++) {
            int v = atLb ? theta[k][j].getLB() : theta[k][j].getUB();
            if (v < top[j]) {                 // v = d_j: literal unused, it holds on every row
                // data.cover(j, v) = cov_j(v), the rows with e_j(t) <= v, precomputed for every j and v
                Bits.and(dst, data.cover(j, v));
            }
        }
    }

    /** {@code others[k]} = union of {@code sets[k']} for {@code k' \ne k}; {@code all} = union of every set. */
    // prefix and suffix unions: K_{-q} (or E_{-q}) for every q in O(K * W) instead of O(K^2 * W)
    private void others(long[][] sets, long[][] others, long[] all) {
        // prefix unions in others[k], then a running suffix union in 'tmp'
        Bits.clearAll(others[0]);
        for (int k = 1; k < nbRules; k++) {
            Bits.or(others[k - 1], sets[k - 1], others[k]);
        }
        Bits.or(others[nbRules - 1], sets[nbRules - 1], all);
        Bits.clearAll(tmp);
        for (int k = nbRules - 1; k >= 0; k--) {
            Bits.or(others[k], tmp);
            Bits.or(tmp, sets[k]);
        }
    }

    // ------------------------------------------------------------------ activation

    /**
     * Rule R4. A_q = 1 when, without rule q (the union is then at most E_{-q} and rule q covers nothing), some lower
     * bound cannot be reached; A_q = 0 when, with rule q active and as tight as possible (\hat{K}_q, joined with
     * K_{-q}), some upper bound is already exceeded.
     */
    private boolean filterActivation(int k) throws ContradictionException {
        boolean mustBeActive = false;
        boolean mustBeInactive = false;
        if (options.envelopeRules) {
            // without rule k the counts can reach at most the weight of the other envelopes, and 0 for P_k, N_k
            if (pos.getLB() > data.posWeight(evOthers[k]) || neg.getLB() > data.negWeight(evOthers[k])) {
                mustBeActive = true;
            }
            if (posRule != null && posRule[k].getLB() > 0 || negRule != null && negRule[k].getLB() > 0) {
                mustBeActive = true;
            }
        }
        if (options.kernelRules) {
            // with rule k active the counts are at least the weight of its kernel joined with the other kernels
            Bits.or(krOthers[k], krCore[k], tmp);
            if (data.negWeight(tmp) > neg.getUB() || data.posWeight(tmp) > pos.getUB()) {
                mustBeInactive = true;
            }
            if (posRule != null && data.posWeight(krCore[k]) > posRule[k].getUB()
                    || negRule != null && data.negWeight(krCore[k]) > negRule[k].getUB()) {
                mustBeInactive = true;
            }
        }
        boolean c = false;
        if (mustBeActive) {
            c |= active[k].updateLowerBound(1, this);
        }
        if (mustBeInactive) {
            c |= active[k].updateUpperBound(0, this);
        }
        if (c) {
            nbBoundUpdates++;
        }
        return c;
    }

    // ------------------------------------------------------------------ parameters

    private boolean filterRule(int k) throws ContradictionException {
        boolean changed = false;
        boolean anyFree = false;
        for (int j = 0; j < nbLits; j++) {
            thetaLb[j] = theta[k][j].getLB();
            thetaUb[j] = theta[k][j].getUB();
            anyFree |= thetaLb[j] < thetaUb[j];
        }
        if (!anyFree) {
            return false;
        }
        if (options.envelopeRules) {
            changed |= envelopeRules(k);      // R2: removes a prefix of each domain (raises lower bounds)
        }
        // R3 needs A_q fixed to 1: an inactive rule covers nothing, so its kernel says nothing
        if (options.kernelRules && surelyActive(k)) {
            // R2 may have raised lower bounds: refresh them
            for (int j = 0; j < nbLits; j++) {
                thetaLb[j] = theta[k][j].getLB();
                thetaUb[j] = theta[k][j].getUB();
            }
            changed |= kernelRules(k);        // R3: removes a suffix of each domain (lowers upper bounds)
        }
        return changed;
    }

    /**
     * Prefix/suffix conjunctions over the literals of rule {@code k} whose chosen bound is not {@code top}.
     * Afterwards the conjunction of every literal except {@code j} is {@code pre[i] \cap suf[i+1]} if
     * {@code posInList[j] = i \ge 0}, and {@code pre[size]} otherwise. Returns the size of the list.
     * This gives the leave-one-out sets of every literal with two intersections per literal, instead of one per pair
     * of literals.
     */
    private int prefixSuffix(int[] bound) {
        int size = 0;
        for (int j = 0; j < nbLits; j++) {
            if (bound[j] < top[j]) {
                posInList[j] = size;
                list[size++] = j;
            } else {
                posInList[j] = -1;
            }
        }
        Bits.copy(data.allExamples(), pre[0]);
        for (int i = 0; i < size; i++) {
            Bits.and(pre[i], data.cover(list[i], bound[list[i]]), pre[i + 1]);
        }
        Bits.copy(data.allExamples(), suf[size]);
        for (int i = size - 1; i >= 0; i--) {
            Bits.and(suf[i + 1], data.cover(list[i], bound[list[i]]), suf[i]);
        }
        return size;
    }

    /** {@code loo} = conjunction of every literal of the rule except {@code j} (after {@link #prefixSuffix}). */
    private void leaveOneOut(int j, int size) {
        int i = posInList[j];
        if (i < 0) {
            Bits.copy(pre[size], loo);
        } else {
            Bits.and(pre[i], suf[i + 1], loo);
        }
    }

    /**
     * Raises lower bounds: some completion with theta[k][j] = v must still reach every count lower bound.
     * Rule R2 of the paper: v is removed when X^max(v) < lb(X), with X^max(v) the count when rule q covers
     * E_{qj}(v) = \hat{E}_q^{\setminus j} \cap cov_j(v) and the union is E_{-q} \cup E_{qj}(v) (Lemma 2: it is the true
     * maximum with \theta_{qj} = v, and it is non-decreasing in v). Since \omega(E_{-q} \cup Y) = \omega(E_{-q})
     * + \omega(Y \setminus E_{-q}), the test compares \omega(diff \cap cov_j(v)) with lb(X) - \omega(E_{-q}) ("need").
     */
    private boolean envelopeRules(int k) throws ContradictionException {
        int needPos = pos.getLB() - data.posWeight(evOthers[k]);
        int needNeg = neg.getLB() - data.negWeight(evOthers[k]);
        int needPosRule = posRule == null ? 0 : posRule[k].getLB();
        int needNegRule = negRule == null ? 0 : negRule[k].getLB();
        if (needPos <= 0 && needNeg <= 0 && needPosRule <= 0 && needNegRule <= 0) {
            return false;
        }
        // quick exact skip: the kernel of rule k is contained in every set tested at v = lb, so if it already
        // reaches every lower bound, no value can be removed (the conditions only get easier as v grows)
        Bits.andNot(krCore[k], evOthers[k], diff);
        if ((needPos <= 0 || data.posWeight(diff) >= needPos) && (needNeg <= 0 || data.negWeight(diff) >= needNeg)
                && (needPosRule <= 0 || data.posWeight(krCore[k]) >= needPosRule)
                && (needNegRule <= 0 || data.negWeight(krCore[k]) >= needNegRule)) {
            return false;
        }
        int size = prefixSuffix(thetaUb);     // envelopes: the other literals at their upper bounds
        boolean changed = false;
        for (int j = 0; j < nbLits; j++) {
            int lb = thetaLb[j];
            int ub = thetaUb[j];
            if (lb == ub) {
                continue;
            }
            leaveOneOut(j, size);             // loo = \hat{E}_q^{\setminus j}
            Bits.andNot(loo, evOthers[k], diff);
            // smallest v in [lb, ub] satisfying every envelope condition; X^max is monotone, so the values that fail
            // form a prefix of the domain and binary search finds its end (log d tests instead of d)
            int lo = lb;
            int hi = ub + 1; // hi = candidate answer, ub + 1 means none
            if (envelopeOk(j, lb, needPos, needNeg, needPosRule, needNegRule)) {
                continue;
            }
            lo = lb + 1;
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (envelopeOk(j, mid, needPos, needNeg, needPosRule, needNegRule)) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            if (theta[k][j].updateLowerBound(hi, this)) {
                changed = true;
                nbBoundUpdates++;
            }
        }
        return changed;
    }

    // X^max(v) >= lb(X) for every count with a lower bound (union counts through diff, rule counts through loo)
    private boolean envelopeOk(int j, int v, int needPos, int needNeg, int needPosRule, int needNegRule) {
        long[] c = data.cover(j, v);
        if (needPos > 0 && data.posWeightAnd(diff, c) < needPos) {
            return false;
        }
        if (needNeg > 0 && data.negWeightAnd(diff, c) < needNeg) {
            return false;
        }
        if (needPosRule > 0 && data.posWeightAnd(loo, c) < needPosRule) {
            return false;
        }
        return needNegRule <= 0 || data.negWeightAnd(loo, c) >= needNegRule;
    }

    /** Lowers upper bounds: with theta[k][j] = v and every other parameter at its lower bound, no count upper bound may
     * be exceeded. Only called when rule {@code k} is surely active.
     * Rule R3 of the paper: v is removed when X^min(v) > ub(X), with X^min(v) the count when rule q covers
     * K_{qj}(v) = \hat{K}_q^{\setminus j} \cap cov_j(v) and the union is K_{-q} \cup K_{qj}(v). In pricing this is the rule that
     * removes the looser thresholds which would surely cover too much cost (L <= ub(L)). */
    private boolean kernelRules(int k) throws ContradictionException {
        int roomNeg = neg.getUB() - data.negWeight(krOthers[k]);
        int roomPos = pos.getUB() - data.posWeight(krOthers[k]);
        int roomNegRule = negRule == null ? Integer.MAX_VALUE : negRule[k].getUB();
        int roomPosRule = posRule == null ? Integer.MAX_VALUE : posRule[k].getUB();
        // a bound can only be exceeded if it is below the total weight
        boolean usefulNeg = neg.getUB() < data.totalNeg();
        boolean usefulPos = pos.getUB() < data.totalPos();
        boolean usefulNegRule = roomNegRule < data.totalNeg();
        boolean usefulPosRule = roomPosRule < data.totalPos();
        if (!usefulNeg && !usefulPos && !usefulNegRule && !usefulPosRule) {
            return false;
        }
        // quick exact skip: every set tested at v = ub is contained in the envelope of rule k, so if the envelope
        // exceeds no upper bound, no value can be removed (the conditions only get easier as v decreases)
        Bits.andNot(ev[k], krOthers[k], diff);
        if ((!usefulNeg || data.negWeight(diff) <= roomNeg) && (!usefulPos || data.posWeight(diff) <= roomPos)
                && (!usefulNegRule || data.negWeight(ev[k]) <= roomNegRule)
                && (!usefulPosRule || data.posWeight(ev[k]) <= roomPosRule)) {
            return false;
        }
        int size = prefixSuffix(thetaLb);     // kernels: the other literals at their lower bounds
        boolean changed = false;
        for (int j = 0; j < nbLits; j++) {
            int lb = thetaLb[j];
            int ub = thetaUb[j];
            if (lb == ub) {
                continue;
            }
            leaveOneOut(j, size);             // loo = \hat{K}_q^{\setminus j}
            Bits.andNot(loo, krOthers[k], diff);
            if (kernelOk(j, ub, roomNeg, roomPos, roomNegRule, roomPosRule, usefulNeg, usefulPos,
                    usefulNegRule, usefulPosRule)) {
                continue;
            }
            // largest v in [lb, ub - 1] satisfying every kernel condition, lb - 1 if none; X^min is monotone, so
            // the values that fail form a suffix of the domain (lb - 1 empties it: a contradiction)
            int lo = lb - 1;
            int hi = ub - 1;
            while (lo < hi) {
                int mid = (lo + hi + 1) >>> 1;
                if (kernelOk(j, mid, roomNeg, roomPos, roomNegRule, roomPosRule, usefulNeg, usefulPos,
                        usefulNegRule, usefulPosRule)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if (theta[k][j].updateUpperBound(lo, this)) {
                changed = true;
                nbBoundUpdates++;
            }
        }
        return changed;
    }

    // X^min(v) <= ub(X) for every count with a useful upper bound
    private boolean kernelOk(int j, int v, int roomNeg, int roomPos, int roomNegRule, int roomPosRule,
                             boolean usefulNeg, boolean usefulPos, boolean usefulNegRule, boolean usefulPosRule) {
        long[] c = data.cover(j, v);
        if (usefulNeg && data.negWeightAnd(diff, c) > roomNeg) {
            return false;
        }
        if (usefulPos && data.posWeightAnd(diff, c) > roomPos) {
            return false;
        }
        if (usefulNegRule && data.negWeightAnd(loo, c) > roomNegRule) {
            return false;
        }
        return !usefulPosRule || data.posWeightAnd(loo, c) <= roomPosRule;
    }

    // ------------------------------------------------------------------ entailment

    @Override
    public ESat isEntailed() {
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < nbLits; j++) {
                if (theta[k][j].getLB() > top[j] || theta[k][j].getUB() < 0) {
                    return ESat.FALSE;
                }
            }
        }
        long[][] kSets = new long[nbRules][];
        long[][] eSets = new long[nbRules][];
        long[] kAll = new long[data.nbWords()];
        long[] eAll = new long[data.nbWords()];
        boolean fixed = true;
        for (int k = 0; k < nbRules; k++) {
            long[] a = new long[data.nbWords()];
            long[] b = new long[data.nbWords()];
            conjunction(k, true, a);
            conjunction(k, false, b);
            kSets[k] = surelyActive(k) ? a : new long[data.nbWords()];
            eSets[k] = possiblyActive(k) ? b : new long[data.nbWords()];
            Bits.or(kAll, kSets[k]);
            Bits.or(eAll, eSets[k]);
            fixed &= active == null || active[k].isInstantiated();
            for (int j = 0; j < nbLits; j++) {
                fixed &= theta[k][j].isInstantiated();
            }
        }
        ESat r = check(pos, data.posWeight(kAll), data.posWeight(eAll), fixed);
        r = and(r, check(neg, data.negWeight(kAll), data.negWeight(eAll), fixed));
        for (int k = 0; k < nbRules && r != ESat.FALSE; k++) {
            if (posRule != null) {
                r = and(r, check(posRule[k], data.posWeight(kSets[k]), data.posWeight(eSets[k]), fixed));
            }
            if (negRule != null) {
                r = and(r, check(negRule[k], data.negWeight(kSets[k]), data.negWeight(eSets[k]), fixed));
            }
        }
        return r;
    }

    private static ESat check(IntVar x, int min, int max, boolean fixed) {
        if (x.nextValue(min - 1) > max) {
            return ESat.FALSE;
        }
        if (fixed && x.isInstantiatedTo(min)) {
            return ESat.TRUE;
        }
        return ESat.UNDEFINED;
    }

    private static ESat and(ESat a, ESat b) {
        if (a == ESat.FALSE || b == ESat.FALSE) {
            return ESat.FALSE;
        }
        if (a == ESat.TRUE && b == ESat.TRUE) {
            return ESat.TRUE;
        }
        return ESat.UNDEFINED;
    }

    // ------------------------------------------------------------------ statistics

    /** Number of calls to {@link #propagate(int)}. */
    public long nbCalls() {
        return nbCalls;
    }

    /** Number of filtering passes (\ge number of calls when the fixpoint loop iterates). */
    public long nbPasses() {
        return nbPasses;
    }

    /** Number of bound updates that changed a domain. */
    public long nbBoundUpdates() {
        return nbBoundUpdates;
    }

    public CoverData data() {
        return data;
    }
}
