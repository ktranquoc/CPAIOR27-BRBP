package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.variables.IntVar;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The exclusion bound never exceeds the objective of any completion of random partial assignments (exhaustive
 * enumeration), and never falls below the bound of the separate counts; learning with it keeps the proven optima.
 */
class PropExclusionBoundTest {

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

    private record Setting(CoverData d, int[][] lo, int[][] hi, int[] actLo, int[] actHi, long fn, long fp, long lit,
                           long rule, int maxLen, boolean hamming) {
    }

    /** Minimum objective over every completion of the domains (Long.MAX_VALUE if none is feasible). */
    private static long bruteForce(Setting s) {
        int nbRules = s.lo().length;
        int n = s.d().nbLiterals();
        int nbVars = nbRules * n + nbRules;
        int[] lo = new int[nbVars];
        int[] hi = new int[nbVars];
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                lo[k * n + j] = s.lo()[k][j];
                hi[k * n + j] = s.hi()[k][j];
            }
            lo[nbRules * n + k] = s.actLo()[k];
            hi[nbRules * n + k] = s.actHi()[k];
        }
        int[] cur = lo.clone();
        long best = Long.MAX_VALUE;
        CoverData d = s.d();
        while (true) {
            long obj = objective(s, cur, nbRules, n, d);
            best = Math.min(best, obj);
            int i = nbVars - 1;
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

    /** Objective of one complete assignment, or Long.MAX_VALUE if infeasible. */
    private static long objective(Setting s, int[] cur, int nbRules, int n, CoverData d) {
        long p = 0;
        long fpSum = 0;
        long lits = 0;
        long rules = 0;
        boolean[] union = new boolean[d.nbExamples()];
        for (int k = 0; k < nbRules; k++) {
            boolean act = cur[nbRules * n + k] == 1;
            int len = 0;
            for (int j = 0; j < n; j++) {
                len += cur[k * n + j] < d.top(j) ? 1 : 0;
            }
            if (!act) {
                if (len > 0) {
                    return Long.MAX_VALUE; // canonical form: an inactive rule uses no literal
                }
                continue;
            }
            if (len > s.maxLen()) {
                return Long.MAX_VALUE;
            }
            rules++;
            lits += len;
            for (int e = 0; e < d.nbExamples(); e++) {
                boolean covered = true;
                for (int j = 0; j < n && covered; j++) {
                    covered = d.literal(j).covers(e, cur[k * n + j]);
                }
                if (covered) {
                    union[e] = true;
                    fpSum += d.weightNeg(e);
                }
            }
        }
        long neg = 0;
        for (int e = 0; e < d.nbExamples(); e++) {
            if (union[e]) {
                p += d.weightPos(e);
                neg += d.weightNeg(e);
            }
        }
        long fpTerm = s.hamming() ? fpSum : neg;
        return -s.fn() * p + s.fp() * fpTerm + s.lit() * lits + s.rule() * rules;
    }

    @Test
    void neverExceedsTheBestCompletionAndDominatesTheSeparateCounts() {
        Random rnd = new Random(11);
        int tighter = 0;
        for (int it = 0; it < 400; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(10), 1 + rnd.nextInt(3), 3);
            int n = d.nbLiterals();
            int[][] lo = new int[nbRules][n];
            int[][] hi = new int[nbRules][n];
            int[] actLo = new int[nbRules];
            int[] actHi = new int[nbRules];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    int a = rnd.nextInt(d.top(j) + 1);
                    int b = rnd.nextInt(d.top(j) + 1);
                    if (rnd.nextInt(3) == 0) {
                        b = d.top(j); // optional literal
                    }
                    lo[k][j] = Math.min(a, b);
                    hi[k][j] = Math.max(a, b);
                }
                actLo[k] = rnd.nextInt(4) == 0 ? 0 : 1;
                actHi[k] = 1;
            }
            boolean hamming = nbRules > 1 || rnd.nextBoolean();
            Setting s = new Setting(d, lo, hi, actLo, actHi, 1 + rnd.nextInt(4), 1 + rnd.nextInt(4),
                    1 + rnd.nextInt(4), rnd.nextInt(3), rnd.nextInt(3) == 0 ? 1 + rnd.nextInt(2) : Integer.MAX_VALUE,
                    hamming);
            long best = bruteForce(s);
            Model model = new Model();
            IntVar[][] theta = new IntVar[nbRules][n];
            IntVar[] active = new IntVar[nbRules];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    theta[k][j] = model.intVar(lo[k][j], hi[k][j]);
                }
                active[k] = model.intVar(actLo[k], actHi[k]);
            }
            IntVar pos = model.intVar(0, d.totalPos());
            IntVar obj = model.intVar(-1_000_000, 1_000_000);
            PropExclusionBound p = new PropExclusionBound(d, theta, active, pos, obj, s.fn(), s.fp(), s.lit(),
                    s.rule(), s.maxLen());
            long bound = p.bound();
            if (best != Long.MAX_VALUE) {
                assertTrue(bound <= best, "instance " + it + ": bound " + bound + " > best completion " + best);
            }
            // the bound of the separate counts: kernel negatives and surely used literals
            long separate = -s.fn() * d.totalPos();
            for (int k = 0; k < nbRules; k++) {
                if (actLo[k] == 0) {
                    continue;
                }
                long[] kernel = d.allExamples().clone();
                int surely = 0;
                for (int j = 0; j < n; j++) {
                    if (lo[k][j] < d.top(j)) {
                        brbp.cover.Bits.and(kernel, d.cover(j, lo[k][j]));
                    }
                    surely += hi[k][j] < d.top(j) ? 1 : 0;
                }
                separate += s.rule() + s.fp() * d.negWeight(kernel) + s.lit() * surely;
            }
            assertTrue(bound >= separate, "instance " + it + ": weaker than the separate counts");
            tighter += bound > separate ? 1 : 0;
        }
        assertTrue(tighter > 40, "the bound is rarely tighter (" + tighter + "/400): the test does not exercise it");
    }

    private static long cost(DNFLearner.Config c, CoverData d, Exhaustive.Dnf x) {
        long fp = 0;
        if (c.hammingLoss) {
            for (int k = 0; k < x.active().length; k++) {
                fp += x.active()[k] ? x.negRule()[k] : 0;
            }
        } else {
            fp = x.neg();
        }
        return (long) c.fnWeight * (d.totalPos() - x.pos()) + (long) c.fpWeight * fp
                + (long) c.literalWeight * x.literals() + (long) c.ruleWeight * x.rules();
    }

    @Test
    void learningWithTheBoundKeepsTheProvenOptima() {
        Random rnd = new Random(12);
        int found = 0;
        int proved = 0;
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            CoverData d = randomData(rnd, 4 + rnd.nextInt(6), 2 + rnd.nextInt(2), 2);
            DNFLearner.Config base = new DNFLearner.Config();
            base.maxRules = nbRules;
            base.fnWeight = 1 + rnd.nextInt(4);
            base.fpWeight = 1 + rnd.nextInt(3);
            base.literalWeight = 1 + rnd.nextInt(3);
            base.ruleWeight = rnd.nextInt(3);
            base.hammingLoss = nbRules > 1 || rnd.nextBoolean();
            base.maxLiteralsPerRule = rnd.nextInt(3) == 0 ? 1 : null;
            base.timeLimitMs = 0;
            base.exclusionBound = true;
            Integer maxLen = base.maxLiteralsPerRule;
            long[] best = {Long.MAX_VALUE};
            Exhaustive.forEach(d, nbRules, x -> {
                for (int k = 0; k < nbRules; k++) {
                    if (maxLen != null && x.ruleLiterals()[k] > maxLen) {
                        return;
                    }
                }
                best[0] = Math.min(best[0], cost(base, d, x));
            });
            for (int variant = 0; variant < 8; variant++) {
                DNFLearner.Config c = base.copy();
                c.dominance = (variant & 1) == 0;
                c.symmetryBreaking = (variant & 2) == 0;
                c.search = (variant & 4) == 0 ? SearchKind.GREEDY : SearchKind.GREEDY_SPLIT;
                LearnedDNF r = DNFLearner.learn(d, c);
                assertTrue(r.solved() && r.optimal(), "not solved, instance " + it);
                assertTrue(best[0] == r.objective(), "instance " + it + " variant " + variant + ": " + r.objective()
                        + " instead of " + best[0]);
            }
            long bound = best[0] + rnd.nextInt(3) - 1;
            LearnedDNF r = DNFLearner.firstBelow(d, base, bound);
            if (best[0] < bound) {
                assertTrue(r.solved() && r.objective() < bound, "instance " + it + ": nothing found below " + bound);
                found++;
            } else {
                assertTrue(!r.solved() && r.optimal(), "instance " + it + ": absence of a solution below " + bound
                        + " not proved");
                proved++;
            }
        }
        assertTrue(found > 5 && proved > 5);
    }
}
