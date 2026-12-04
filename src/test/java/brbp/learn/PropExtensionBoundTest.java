package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.variables.IntVar;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The extension bound never exceeds the objective of any completion of random partial assignments of one rule
 * (exhaustive enumeration), is exact when at most one more literal fits and the used parameters are fixed, and
 * learning with it keeps the proven optima.
 */
class PropExtensionBoundTest {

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
        int[] wp = new int[m];
        int[] wn = new int[m];
        for (int e = 0; e < m; e++) {
            if (rnd.nextBoolean()) {
                wp[e] = 1 + rnd.nextInt(4);
            } else {
                wn[e] = 1 + rnd.nextInt(3);
            }
        }
        return CoverData.of(lits, wp, wn);
    }

    /** Objective (model units, without the constant fn*totalPos) of one complete rule; MAX_VALUE if infeasible. */
    private static long objective(CoverData d, int[] theta, boolean act, long fn, long fp, long lit, long rule,
                                  int maxLen) {
        int len = 0;
        for (int j = 0; j < d.nbLiterals(); j++) {
            len += theta[j] < d.top(j) ? 1 : 0;
        }
        if (!act) {
            return len > 0 ? Long.MAX_VALUE : 0;
        }
        if (len > maxLen) {
            return Long.MAX_VALUE;
        }
        long p = 0;
        long q = 0;
        for (int e = 0; e < d.nbExamples(); e++) {
            boolean covered = true;
            for (int j = 0; j < d.nbLiterals() && covered; j++) {
                covered = d.literal(j).covers(e, theta[j]);
            }
            if (covered) {
                p += d.weightPos(e);
                q += d.weightNeg(e);
            }
        }
        return -fn * p + fp * q + lit * len + rule;
    }

    /** Minimum objective over every completion of the domains. */
    private static long best(CoverData d, int[] lo, int[] hi, int actLo, long fn, long fp, long lit, long rule,
                             int maxLen) {
        int n = d.nbLiterals();
        int[] cur = lo.clone();
        long best = Long.MAX_VALUE;
        while (true) {
            for (int a = actLo; a <= 1; a++) {
                best = Math.min(best, objective(d, cur, a == 1, fn, fp, lit, rule, maxLen));
            }
            int i = n - 1;
            while (i >= 0 && cur[i] == hi[i]) {
                cur[i] = lo[i];
                i--;
            }
            if (i < 0) {
                return best;
            }
            cur[i]++;
        }
    }

    @Test
    void neverExceedsTheBestCompletionAndIsExactForTheLastLiteral() {
        Random rnd = new Random(21);
        int exact = 0;
        for (int it = 0; it < 500; it++) {
            CoverData d = randomData(rnd, 2 + rnd.nextInt(12), 1 + rnd.nextInt(4), 3);
            int n = d.nbLiterals();
            int[] lo = new int[n];
            int[] hi = new int[n];
            boolean lastLiteral = rnd.nextInt(3) == 0; // used parameters fixed, one optional slot left
            for (int j = 0; j < n; j++) {
                int a = rnd.nextInt(d.top(j) + 1);
                int b = rnd.nextInt(d.top(j) + 1);
                if (rnd.nextInt(3) == 0) {
                    b = d.top(j);
                }
                lo[j] = Math.min(a, b);
                hi[j] = Math.max(a, b);
                if (lastLiteral && hi[j] < d.top(j)) {
                    hi[j] = lo[j];
                }
            }
            int surely = 0;
            for (int j = 0; j < n; j++) {
                surely += hi[j] < d.top(j) ? 1 : 0;
            }
            int maxLen = lastLiteral ? surely + 1 : (rnd.nextInt(3) == 0 ? 1 + rnd.nextInt(3) : Integer.MAX_VALUE);
            int actLo = rnd.nextInt(4) == 0 ? 0 : 1;
            long fn = 1 + rnd.nextInt(4);
            long fp = 1 + rnd.nextInt(4);
            long lit = rnd.nextInt(4);
            long rule = rnd.nextInt(3);
            long expected = best(d, lo, hi, actLo, fn, fp, lit, rule, maxLen);
            Model model = new Model();
            IntVar[] theta = new IntVar[n];
            for (int j = 0; j < n; j++) {
                theta[j] = model.intVar(lo[j], hi[j]);
            }
            IntVar active = model.intVar(actLo, 1);
            IntVar obj = model.intVar(-1_000_000, 1_000_000);
            PropExtensionBound p = new PropExtensionBound(d, theta, active, obj, fn, fp, lit, rule, maxLen);
            long bound = p.bound(Long.MIN_VALUE);
            if (expected != Long.MAX_VALUE) {
                assertTrue(bound <= expected, "instance " + it + ": bound " + bound + " > best completion " + expected);
                if (lastLiteral) {
                    assertEquals(expected, bound, "instance " + it + ": not exact for the last literal");
                    exact++;
                }
            }
        }
        assertTrue(exact > 50, "few exactness checks: " + exact);
    }

    @Test
    void learningWithTheBoundKeepsTheProvenOptima() {
        Random rnd = new Random(22);
        int found = 0;
        int proved = 0;
        for (int it = 0; it < 80; it++) {
            CoverData d = randomData(rnd, 4 + rnd.nextInt(8), 2 + rnd.nextInt(3), 3);
            DNFLearner.Config base = new DNFLearner.Config();
            base.maxRules = 1;
            base.fnWeight = 1 + rnd.nextInt(4);
            base.fpWeight = 1 + rnd.nextInt(3);
            base.literalWeight = rnd.nextInt(3);
            base.ruleWeight = rnd.nextInt(3);
            base.hammingLoss = rnd.nextBoolean();
            base.maxLiteralsPerRule = rnd.nextInt(3) == 0 ? 1 + rnd.nextInt(2) : null;
            base.timeLimitMs = 0;
            base.extensionBound = true;
            int maxLen = base.maxLiteralsPerRule == null ? Integer.MAX_VALUE : base.maxLiteralsPerRule;
            int n = d.nbLiterals();
            int[] lo = new int[n];
            int[] hi = new int[n];
            for (int j = 0; j < n; j++) {
                hi[j] = d.top(j);
            }
            long optimum = best(d, lo, hi, 0, base.fnWeight, base.fpWeight, base.literalWeight, base.ruleWeight, maxLen)
                    + (long) base.fnWeight * d.totalPos();
            for (int variant = 0; variant < 8; variant++) {
                DNFLearner.Config c = base.copy();
                c.dominance = (variant & 1) == 0;
                c.exclusionBound = (variant & 2) == 0;
                c.search = (variant & 4) == 0 ? SearchKind.GREEDY : SearchKind.GREEDY_SPLIT;
                LearnedDNF r = DNFLearner.learn(d, c);
                assertTrue(r.solved() && r.optimal(), "not solved, instance " + it);
                assertEquals(optimum, r.objective(), "instance " + it + " variant " + variant);
            }
            long bound = optimum + rnd.nextInt(3) - 1;
            LearnedDNF r = DNFLearner.firstBelow(d, base, bound);
            if (optimum < bound) {
                assertTrue(r.solved() && r.objective() < bound, "instance " + it + ": nothing found below " + bound);
                found++;
            } else {
                assertTrue(!r.solved() && r.optimal(), "instance " + it + ": absence below " + bound + " not proved");
                proved++;
            }
        }
        assertTrue(found > 5 && proved > 5);
    }
}
