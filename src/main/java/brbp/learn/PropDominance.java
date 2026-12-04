package brbp.learn;

import brbp.cover.Bits;
import brbp.cover.CoverData;
import org.chocosolver.solver.constraints.Propagator;
import org.chocosolver.solver.constraints.PropagatorPriority;
import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.variables.IntVar;
import org.chocosolver.util.ESat;

import java.util.ArrayList;
import java.util.List;

/**
 * Dominance rules for DNF learning (not part of the semantics of {@code DNFCover}).
 *
 * <p>Assume the objective never prefers fewer covered positives, more covered negatives, more literals or more
 * rules (e.g. {@code \alpha \cdot errors + \beta \cdot literals + \gamma \cdot rules}, or "maximise covered positives, then minimise literals"),
 * and that the other constraints survive the two transformations below. Then some optimal solution satisfies,
 * for every active rule {@code q}:
 * <pre>
 *   (D) loosest useful threshold: for every used literal \theta_{qj} = v &lt; d_j, some negative row t has
 *       e_j(t) = v + 1, satisfies every other literal of rule q, and (DNF level) is covered by no other rule;
 *   (R) private positive (optional): some positive row is covered by rule q and by no other rule.
 * </pre>
 * (D) is the dominance rule {@code Loosest} of the paper, constraint (7) of its CP model (proposition "Loosest
 * useful thresholds"); for items it implies that the rule is a generator.
 * If (D) fails, raising {@code \theta_{qj}} to {@code v + 1} adds only positives to the DNF (or nothing) and, when
 * {@code v + 1 = d_j}, removes a literal. If (R) fails, deactivating rule {@code q} keeps every positive covered,
 * never adds a negative and removes a rule. Each step strictly increases {@code (-\#rules, -\#literals, \sum \theta)}
 * (lexicographically), so repeated steps stop at a solution satisfying (D) and (R) that is at least as good.
 * (D) implies that every used literal excludes some negative example ("useful literal") and, at the root, that
 * thresholds sit on class boundaries. Both rules are compatible with the lexicographic ordering of rules, the
 * "active rules first" ordering and "each active rule covers a positive example" used by {@link DNFLearner},
 * since these are preserved by the steps and by re-sorting the rules.
 *
 * <p>With {@code ruleLevel = true} the condition "covered by no other rule" of (D) is dropped. Use it when
 * per-rule negative bounds or per-rule precision constraints are posted, or when other rules are frozen (LNS):
 * raising a parameter then never adds a negative example to the rule itself. (R) must not be used when rules are
 * frozen (a frozen redundant rule cannot be removed).
 *
 * <p>Filtering: values of {@code \theta_{qj}} that cannot satisfy (D) in any completion are removed (other literals of
 * rule q at their upper bounds, only the other rules' kernels (surely covered examples) excluded). For (R), a
 * rule whose envelope contains no positive outside the other rules' kernels is deactivated, and the lower bound of
 * each parameter is raised to the smallest value that keeps such a positive.
 */
public final class PropDominance extends Propagator<IntVar> {

    private final CoverData data;
    private final IntVar[][] theta;
    private final IntVar[] active;
    private final boolean ruleLevel;
    private final boolean privatePositive;
    private final int nbRules;
    private final int nbLits;
    private final int[] top;
    private final long[] negMask;
    private final long[] posMask;
    private final long[][] kr;
    private final long[][] krOthers;
    private final long[][] pre;
    private final long[][] suf;
    private final long[] cand;
    private final long[] tmp;
    private final boolean[] mark;
    private final int[] ub;
    private final int[] list;
    private final int[] posInList;

    /** Rule (D) only. */
    public PropDominance(CoverData data, IntVar[][] theta, IntVar[] active, boolean ruleLevel) {
        this(data, theta, active, ruleLevel, false);
    }

    /**
     * @param ruleLevel       drop "covered by no other rule" in (D)
     * @param privatePositive also enforce (R)
     */
    public PropDominance(CoverData data, IntVar[][] theta, IntVar[] active, boolean ruleLevel, boolean privatePositive) {
        super(scope(theta, active), PropagatorPriority.CUBIC, false);
        this.data = data;
        this.theta = theta;
        this.active = active;
        this.ruleLevel = ruleLevel;
        this.privatePositive = privatePositive;
        this.nbRules = theta.length;
        this.nbLits = data.nbLiterals();
        this.top = new int[nbLits];
        int maxTop = 1;
        for (int j = 0; j < nbLits; j++) {
            top[j] = data.top(j);
            maxTop = Math.max(maxTop, top[j]);
        }
        int w = data.nbWords();
        this.negMask = new long[w];
        this.posMask = new long[w];
        for (int e = 0; e < data.nbExamples(); e++) {
            if (data.weightNeg(e) > 0) {
                Bits.set(negMask, e);
            }
            if (data.weightPos(e) > 0) {
                Bits.set(posMask, e);
            }
        }
        this.kr = new long[nbRules][w];
        this.krOthers = new long[nbRules][w];
        this.pre = new long[nbLits + 1][w];
        this.suf = new long[nbLits + 1][w];
        this.cand = new long[w];
        this.tmp = new long[w];
        this.mark = new boolean[maxTop + 2];
        this.ub = new int[nbLits];
        this.list = new int[nbLits];
        this.posInList = new int[nbLits];
    }

    private static IntVar[] scope(IntVar[][] theta, IntVar[] active) {
        List<IntVar> l = new ArrayList<>();
        for (IntVar[] row : theta) {
            l.addAll(List.of(row));
        }
        if (active != null) {
            l.addAll(List.of(active));
        }
        return l.toArray(new IntVar[0]);
    }

    private boolean possiblyActive(int k) {
        return active == null || active[k].getUB() >= 1;
    }

    private boolean surelyActive(int k) {
        return active == null || active[k].getLB() >= 1;
    }

    @Override
    public void propagate(int evtmask) throws ContradictionException {
        boolean changed;
        do {
            changed = pass();                 // removing a value can remove candidates of other literals: fixpoint
        } while (changed);
    }

    private boolean pass() throws ContradictionException {
        // the kernels of the rules (rows surely covered) are needed only for "covered by no other rule": in (D) at the
        // DNF level and in (R). In pricing (one rule) K_{-q} is empty and they change nothing.
        if (!ruleLevel || privatePositive) {
            for (int k = 0; k < nbRules; k++) {
                if (surelyActive(k)) {
                    Bits.copy(data.allExamples(), kr[k]);
                    for (int j = 0; j < nbLits; j++) {
                        int v = theta[k][j].getLB();
                        if (v < top[j]) {
                            Bits.and(kr[k], data.cover(j, v));
                        }
                    }
                } else {
                    Bits.clearAll(kr[k]);
                }
            }
            // krOthers[k] = union of kr[k'] for k' != k
            Bits.clearAll(krOthers[0]);
            for (int k = 1; k < nbRules; k++) {
                Bits.or(krOthers[k - 1], kr[k - 1], krOthers[k]);
            }
            Bits.clearAll(tmp);
            for (int k = nbRules - 1; k >= 0; k--) {
                Bits.or(krOthers[k], tmp);
                Bits.or(tmp, kr[k]);
            }
        }
        boolean changed = false;
        for (int k = 0; k < nbRules; k++) {
            if (possiblyActive(k)) {
                changed |= filterRule(k);
            }
        }
        return changed;
    }

    /** Prefix/suffix conjunctions of rule {@code k} at the upper bounds; returns the size of the literal list. */
    private int prefixSuffix(int k) {
        int size = 0;
        for (int j = 0; j < nbLits; j++) {
            ub[j] = theta[k][j].getUB();
            if (ub[j] < top[j]) {
                posInList[j] = size;
                list[size++] = j;
            } else {
                posInList[j] = -1;
            }
        }
        Bits.copy(data.allExamples(), pre[0]);
        for (int i = 0; i < size; i++) {
            Bits.and(pre[i], data.cover(list[i], ub[list[i]]), pre[i + 1]);
        }
        Bits.copy(data.allExamples(), suf[size]);
        for (int i = size - 1; i >= 0; i--) {
            Bits.and(suf[i + 1], data.cover(list[i], ub[list[i]]), suf[i]);
        }
        return size;
    }

    /** {@code dst} = conjunction of every literal of the rule except {@code j} (after {@link #prefixSuffix}). */
    private void leaveOneOut(int j, int size, long[] dst) {
        int i = posInList[j];
        if (i < 0) {
            Bits.copy(pre[size], dst);
        } else {
            Bits.and(pre[i], suf[i + 1], dst);
        }
    }

    // Why the filtering is sound: the candidates are computed with the other literals of rule k at their UPPER bounds
    // (the largest cover any completion can give) and with only the rows SURELY covered by another rule excluded, so
    // they contain the witnesses of every completion; a value with no candidate has no witness in any completion.
    private boolean filterRule(int k) throws ContradictionException {
        int size = prefixSuffix(k);           // the other literals at their upper bounds
        boolean changed = false;
        if (privatePositive) {
            // (R): positives possibly covered by rule k and not surely covered by another rule
            Bits.andNot(pre[size], krOthers[k], cand);
            Bits.and(cand, posMask);
            if (Bits.isEmpty(cand)) {             // no private positive possible: the rule must be inactive
                if (active == null) {
                    fails();
                }
                return active[k].updateUpperBound(0, this);
            }
            for (int j = 0; j < nbLits; j++) {
                IntVar t = theta[k][j];
                if (t.isInstantiated()) {
                    continue;
                }
                // a private positive t must be covered by literal j, i.e. \theta_j \ge e_j(t): the lower bound of
                // \theta_j is raised to the smallest entry index among the candidate positives
                leaveOneOut(j, size, cand);
                Bits.andNot(cand, krOthers[k], cand);
                Bits.and(cand, posMask);
                int min = Integer.MAX_VALUE;
                for (int w = 0; w < cand.length; w++) {
                    long x = cand[w];
                    while (x != 0) {
                        int e = (w << 6) + Long.numberOfTrailingZeros(x);
                        min = Math.min(min, data.literal(j).entry(e));
                        x &= x - 1;
                    }
                }
                if (min != Integer.MAX_VALUE && min > t.getLB()) {
                    changed |= t.updateLowerBound(min, this);
                }
            }
        }
        boolean anyUsable = false;
        for (int j = 0; j < nbLits; j++) {
            anyUsable |= theta[k][j].getLB() < top[j];
        }
        if (!anyUsable) {
            return changed;
        }
        for (int j = 0; j < nbLits; j++) {
            IntVar t = theta[k][j];
            if (t.getLB() >= top[j]) {
                continue;
            }
            // (D) candidates: negatives satisfying the other literals, not surely covered by another rule.
            // Loosening \theta_j from v to v + 1 lets in exactly the rows with e_j(t) = v + 1 that satisfy the other
            // literals. If none of them is a negative row that the DNF does not already cover, the looser value is
            // never worse (only positives enter, and at v + 1 = d_j a literal is saved), so v can be removed.
            leaveOneOut(j, size, cand);
            Bits.and(cand, negMask);
            if (!ruleLevel) {
                Bits.andNot(cand, krOthers[k], cand);
            }
            // mark[e] = some candidate has entry index e (one pass over the candidates, then O(1) per value)
            java.util.Arrays.fill(mark, 0, top[j] + 1, false);
            for (int w = 0; w < cand.length; w++) {
                long x = cand[w];
                while (x != 0) {
                    int e = (w << 6) + Long.numberOfTrailingZeros(x);
                    mark[data.literal(j).entry(e)] = true;
                    x &= x - 1;
                }
            }
            // value v < top is allowed iff some candidate has entry v + 1
            int last = Math.min(t.getUB(), top[j] - 1);
            for (int v = t.getLB(); v <= last; v = t.nextValue(v)) {
                if (!mark[v + 1]) {
                    changed |= t.removeValue(v, this);
                }
            }
        }
        return changed;
    }

    @Override
    public ESat isEntailed() {
        if (!isCompletelyInstantiated()) {
            return ESat.UNDEFINED;
        }
        int[][] th = new int[nbRules][nbLits];
        boolean[] act = new boolean[nbRules];
        for (int k = 0; k < nbRules; k++) {
            act[k] = active == null || active[k].getValue() == 1;
            for (int j = 0; j < nbLits; j++) {
                th[k][j] = theta[k][j].getValue();
            }
        }
        return satisfied(data, th, act, ruleLevel, privatePositive) ? ESat.TRUE : ESat.FALSE;
    }

    /** Checks condition (D) on a complete assignment. */
    public static boolean satisfied(CoverData data, int[][] theta, boolean[] active, boolean ruleLevel) {
        return satisfied(data, theta, active, ruleLevel, false);
    }

    /** Checks (D), and (R) when {@code privatePositive}, on a complete assignment. */
    // (a direct check of the definitions, also used by the tests against the propagator)
    public static boolean satisfied(CoverData data, int[][] theta, boolean[] active, boolean ruleLevel,
                                    boolean privatePositive) {
        int nbRules = theta.length;
        int n = data.nbLiterals();
        long[][] cov = new long[nbRules][];
        for (int k = 0; k < nbRules; k++) {
            cov[k] = active[k] ? data.conjunctionCover(theta[k], new long[data.nbWords()]) : new long[data.nbWords()];
        }
        for (int k = 0; k < nbRules; k++) {
            if (!active[k]) {
                continue;
            }
            if (privatePositive) {
                boolean ok = false;
                for (int e = 0; e < data.nbExamples() && !ok; e++) {
                    if (data.weightPos(e) == 0 || !Bits.get(cov[k], e)) {
                        continue;
                    }
                    boolean other = false;
                    for (int k2 = 0; k2 < nbRules && !other; k2++) {
                        other = k2 != k && Bits.get(cov[k2], e);
                    }
                    ok = !other;
                }
                if (!ok) {
                    return false;
                }
            }
            for (int j = 0; j < n; j++) {
                int v = theta[k][j];
                if (v >= data.top(j)) {
                    continue;
                }
                boolean ok = false;
                for (int e = 0; e < data.nbExamples() && !ok; e++) {
                    if (data.weightNeg(e) == 0 || data.literal(j).entry(e) != v + 1) {
                        continue;
                    }
                    boolean rest = true;
                    for (int j2 = 0; j2 < n && rest; j2++) {
                        rest = j2 == j || data.literal(j2).entry(e) <= theta[k][j2];
                    }
                    boolean others = false;
                    for (int k2 = 0; k2 < nbRules && !ruleLevel && !others; k2++) {
                        others = k2 != k && Bits.get(cov[k2], e);
                    }
                    ok = rest && !others;
                }
                if (!ok) {
                    return false;
                }
            }
        }
        return true;
    }
}
