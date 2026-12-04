package brbp.learn;

import brbp.cover.Bits;
import brbp.cover.CoverData;
import brbp.cover.DNFCover;
import org.chocosolver.solver.search.strategy.selectors.values.IntValueSelector;
import org.chocosolver.solver.search.strategy.selectors.variables.VariableSelector;
import org.chocosolver.solver.variables.IntVar;

/**
 * Greedy rule-induction heuristic used as branching strategy (the search stays complete).
 *
 * <p>Rules are built one after the other. For the current rule {@code q} (the first active rule with a free
 * parameter), every free literal {@code j} and every value {@code v} of its domain is scored on the examples not
 * surely covered by the other rules:
 * <pre>
 *   score(j, v) = alpha_FN * omega+(R) - alpha_FP * omega-(R) - beta * [v &lt; d_j],   R = (conjunction of the other literals of rule q
 *                                                                     at their upper bound) intersect cov_j(v)
 * </pre>
 * and the decision {@code theta[q][j] = v} with the largest improvement over keeping the current upper bound is
 * taken first ({@code theta[q][j] != v} on backtrack). When no literal improves the rule, the next free literal is set
 * to its upper bound (usually "unused"). Activation variables are tried with value 1 first. This mimics
 * FOIL/CN2-style specialisation, so the first dive yields a good incumbent for branch and bound. The scores of
 * all values of a literal are computed in {@code O(m + d)} with one bucket per entry index.
 */
final class GreedyRuleHeuristic implements VariableSelector<IntVar>, IntValueSelector {

    private final CoverData data;
    private final DNFCover.Vars x;
    private final long fnWeight;
    private final long fpWeight;
    private final long literalWeight;
    private final int nbRules;
    private final int nbLits;
    private final int[] top;
    private final long[] others;
    private final long[] rest;
    private final long[] tmp;
    private final long[][] pre;
    private final long[][] suf;
    private final long[] bucketPos;
    private final long[] bucketNeg;
    private IntVar cachedVar;
    private int cachedVal;

    GreedyRuleHeuristic(CoverData data, DNFCover.Vars x, int fnWeight, int fpWeight, int literalWeight) {
        this.data = data;
        this.x = x;
        this.fnWeight = fnWeight;
        this.fpWeight = fpWeight;
        this.literalWeight = literalWeight;
        this.nbRules = x.nbRules();
        this.nbLits = data.nbLiterals();
        this.top = new int[nbLits];
        int maxTop = 1;
        for (int j = 0; j < nbLits; j++) {
            top[j] = data.top(j);
            maxTop = Math.max(maxTop, top[j]);
        }
        int w = data.nbWords();
        this.others = new long[w];
        this.rest = new long[w];
        this.tmp = new long[w];
        this.pre = new long[nbLits + 1][w];
        this.suf = new long[nbLits + 1][w];
        this.bucketPos = new long[maxTop + 1];
        this.bucketNeg = new long[maxTop + 1];
    }

    @Override
    public IntVar getVariable(IntVar[] vars) {
        for (int k = 0; k < nbRules; k++) {
            IntVar a = x.active() == null ? null : x.active()[k];
            if (a != null && !a.isInstantiated()) {
                return cache(a, 1);
            }
            if (a != null && a.getValue() == 0) {
                continue;
            }
            IntVar v = bestDecision(k);
            if (v != null) {
                return v;
            }
        }
        // every activation and parameter handled: any remaining free variable (should not happen)
        for (IntVar v : vars) {
            if (!v.isInstantiated()) {
                return cache(v, v.getUB());
            }
        }
        return null;
    }

    private IntVar cache(IntVar v, int val) {
        cachedVar = v;
        cachedVal = val;
        return v;
    }

    @Override
    public int selectValue(IntVar var) {
        if (var == cachedVar && var.contains(cachedVal)) {
            // an interval domain cannot represent the refutation "var != v" for an inner v: branch on a bound
            if (!var.hasEnumeratedDomain() && cachedVal != var.getLB() && cachedVal != var.getUB()) {
                return cachedVal - var.getLB() <= var.getUB() - cachedVal ? var.getLB() : var.getUB();
            }
            return cachedVal;
        }
        return var.getUB();
    }

    /** Best decision on the free parameters of rule {@code k}, or null if they are all instantiated. */
    private IntVar bestDecision(int k) {
        IntVar[] th = x.theta()[k];
        int firstFree = -1;
        for (int j = 0; j < nbLits; j++) {
            if (!th[j].isInstantiated()) {
                firstFree = j;
                break;
            }
        }
        if (firstFree < 0) {
            return null;
        }
        // examples surely covered by the other active rules (kernels)
        Bits.clearAll(others);
        for (int k2 = 0; k2 < nbRules; k2++) {
            if (k2 == k || x.active() != null && x.active()[k2].getLB() == 0) {
                continue;
            }
            Bits.copy(data.allExamples(), tmp);
            for (int j = 0; j < nbLits; j++) {
                int lb = x.theta()[k2][j].getLB();
                if (lb < top[j]) {
                    Bits.and(tmp, data.cover(j, lb));
                }
            }
            Bits.or(others, tmp);
        }
        // prefix/suffix conjunctions of rule k at the upper bounds
        Bits.copy(data.allExamples(), pre[0]);
        for (int j = 0; j < nbLits; j++) {
            int ub = th[j].getUB();
            if (ub < top[j]) {
                Bits.and(pre[j], data.cover(j, ub), pre[j + 1]);
            } else {
                Bits.copy(pre[j], pre[j + 1]);
            }
        }
        Bits.copy(data.allExamples(), suf[nbLits]);
        for (int j = nbLits - 1; j >= 0; j--) {
            int ub = th[j].getUB();
            if (ub < top[j]) {
                Bits.and(suf[j + 1], data.cover(j, ub), suf[j]);
            } else {
                Bits.copy(suf[j + 1], suf[j]);
            }
        }
        long bestGain = 0;
        int bestJ = -1;
        int bestV = -1;
        for (int j = 0; j < nbLits; j++) {
            IntVar t = th[j];
            if (t.isInstantiated()) {
                continue;
            }
            Bits.and(pre[j], suf[j + 1], rest);
            Bits.andNot(rest, others, rest);
            // weights of 'rest' per entry index
            java.util.Arrays.fill(bucketPos, 0, top[j] + 1, 0);
            java.util.Arrays.fill(bucketNeg, 0, top[j] + 1, 0);
            for (int w = 0; w < rest.length; w++) {
                long bits = rest[w];
                while (bits != 0) {
                    int e = (w << 6) + Long.numberOfTrailingZeros(bits);
                    int en = data.literal(j).entry(e);
                    bucketPos[en] += data.weightPos(e);
                    bucketNeg[en] += data.weightNeg(e);
                    bits &= bits - 1;
                }
            }
            // prefix sums: covered weight with parameter v
            long p = 0;
            long n = 0;
            long base = Long.MIN_VALUE;
            long best = Long.MIN_VALUE;
            int arg = -1;
            int ub = t.getUB();
            for (int v = 0; v <= ub; v++) {
                p += bucketPos[v];
                n += bucketNeg[v];
                if (v < t.getLB() || !t.contains(v)) {
                    continue;
                }
                long s = fnWeight * p - fpWeight * n - (v < top[j] ? literalWeight : 0);
                if (s >= best) {
                    best = s;
                    arg = v;
                }
                if (v == ub) {
                    base = s;
                }
            }
            long gain = best - base;
            if (gain > bestGain) {
                bestGain = gain;
                bestJ = j;
                bestV = arg;
            }
        }
        if (bestJ < 0) {
            return cache(th[firstFree], th[firstFree].getUB());
        }
        return cache(th[bestJ], bestV);
    }
}
