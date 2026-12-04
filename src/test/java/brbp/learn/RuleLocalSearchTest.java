package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The local search evaluates rules exactly, only returns legal rules below the bound, and finds the optimum of tiny
 * instances (checked against enumeration of every single rule).
 */
class RuleLocalSearchTest {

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
                wp[e] = 1 + rnd.nextInt(20); // dual gains
            } else {
                wn[e] = 1 + rnd.nextInt(5); // negative costs
            }
        }
        return CoverData.of(lits, wp, wn);
    }

    /** Objective computed from the entries directly. */
    private static long direct(CoverData d, int[] theta, long lambda) {
        long p = 0;
        long q = 0;
        int len = 0;
        for (int j = 0; j < d.nbLiterals(); j++) {
            len += theta[j] < d.top(j) ? 1 : 0;
        }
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
        return d.totalPos() - p + q + lambda * (1 + len);
    }

    /** Minimum objective over every rule with 1..maxLen literals. */
    private static long optimum(CoverData d, long lambda, int maxLen) {
        int n = d.nbLiterals();
        int[] theta = new int[n];
        long best = Long.MAX_VALUE;
        while (true) {
            int len = 0;
            for (int j = 0; j < n; j++) {
                len += theta[j] < d.top(j) ? 1 : 0;
            }
            if (len >= 1 && len <= maxLen) {
                best = Math.min(best, direct(d, theta, lambda));
            }
            int i = n - 1;
            while (i >= 0 && theta[i] == d.top(i)) {
                theta[i] = 0;
                i--;
            }
            if (i < 0) {
                return best;
            }
            theta[i]++;
        }
    }

    @Test
    void objectiveMatchesDirectEvaluation() {
        Random rnd = new Random(1);
        for (int it = 0; it < 50; it++) {
            CoverData d = randomData(rnd, 1 + rnd.nextInt(150), 1 + rnd.nextInt(6), 5);
            long lambda = rnd.nextInt(10);
            RuleLocalSearch ls = new RuleLocalSearch(d, lambda, d.nbLiterals());
            for (int r = 0; r < 20; r++) {
                int[] theta = new int[d.nbLiterals()];
                for (int j = 0; j < theta.length; j++) {
                    theta[j] = rnd.nextInt(d.top(j) + 1);
                }
                assertEquals(direct(d, theta, lambda), ls.objective(theta));
            }
        }
    }

    @Test
    void returnsDistinctLegalRulesBelowTheBound() {
        Random rnd = new Random(2);
        for (int it = 0; it < 40; it++) {
            CoverData d = randomData(rnd, 20 + rnd.nextInt(100), 2 + rnd.nextInt(8), 6);
            long lambda = 1 + rnd.nextInt(8);
            int maxLen = 1 + rnd.nextInt(3);
            RuleLocalSearch ls = new RuleLocalSearch(d, lambda, maxLen);
            long bound = d.totalPos() + lambda * 2 - rnd.nextInt(Math.max(1, d.totalPos()));
            List<RuleLocalSearch.Rule> found = ls.search(List.of(), bound, 5, 20, it);
            assertTrue(found.size() <= 5, "at most maxResults");
            for (int a = 0; a < found.size(); a++) {
                RuleLocalSearch.Rule r = found.get(a);
                assertEquals(direct(d, r.theta(), lambda), r.objective());
                assertTrue(r.objective() < bound);
                int len = ls.length(r.theta());
                assertTrue(len >= 1 && len <= maxLen, "length " + len);
                if (a > 0) {
                    assertTrue(found.get(a - 1).objective() <= r.objective(), "best first");
                }
                for (int b = 0; b < a; b++) {
                    assertFalse(java.util.Arrays.equals(found.get(b).theta(), r.theta()), "distinct");
                }
            }
        }
    }

    @Test
    void findsTheOptimumOfTinyInstances() {
        Random rnd = new Random(3);
        for (int it = 0; it < 30; it++) {
            CoverData d = randomData(rnd, 10 + rnd.nextInt(60), 2 + rnd.nextInt(3), 3);
            long lambda = rnd.nextInt(6);
            int maxLen = 1 + rnd.nextInt(3);
            long opt = optimum(d, lambda, maxLen);
            RuleLocalSearch ls = new RuleLocalSearch(d, lambda, maxLen);
            List<RuleLocalSearch.Rule> found = ls.search(List.of(), opt + 1, 1000, 100, it);
            assertFalse(found.isEmpty(), "instance " + it);
            assertEquals(opt, found.get(0).objective(), "instance " + it);
        }
    }

    @Test
    void descentsReturnTheObjectiveOfTheRuleTheyLeave() {
        Random rnd = new Random(5);
        for (int it = 0; it < 300; it++) {
            CoverData d = randomData(rnd, 5 + rnd.nextInt(80), 2 + rnd.nextInt(6), 5);
            long lambda = rnd.nextInt(6);
            int maxLen = 1 + rnd.nextInt(4);
            RuleLocalSearch ls = new RuleLocalSearch(d, lambda, maxLen);
            int[] theta = ls.emptyRule();
            for (int j = 0; j < theta.length && ls.length(theta) < maxLen; j++) {
                if (rnd.nextBoolean()) {
                    theta[j] = rnd.nextInt(d.top(j));
                }
            }
            long start = ls.objective(theta);
            long end = ls.descendWithPairs(theta, start, rnd);
            assertEquals(ls.objective(theta), end, "instance " + it + ": returned objective of another rule");
            assertTrue(ls.length(theta) <= maxLen && ls.length(theta) >= 1, "instance " + it + " length");
            if (ls.length(theta) > 0 && start != Long.MAX_VALUE && ls.length(ls.emptyRule()) == 0) {
                assertTrue(end <= start || start == ls.objective(ls.emptyRule()), "instance " + it + " got worse");
            }
        }
    }

    @Test
    void descendsFromTheGivenStarts() {
        Random rnd = new Random(4);
        CoverData d = randomData(rnd, 80, 6, 5);
        RuleLocalSearch ls = new RuleLocalSearch(d, 2, 3);
        int[] start = ls.emptyRule();
        start[0] = 0;
        List<RuleLocalSearch.Rule> found = ls.search(List.of(start), Long.MAX_VALUE, 1, 0, 0);
        assertFalse(found.isEmpty());
        assertTrue(ls.descents() >= 2, "the empty rule and the start");
        assertTrue(found.get(0).objective() <= ls.objective(start));
    }
}
