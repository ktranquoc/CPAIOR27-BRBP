package brbp.cover;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Predicate;

/**
 * Test oracle: enumerates every assignment of the parameters and activation variables of a DNFCover constraint
 * within given interval domains and computes the exact counts by direct evaluation of the definition (no bitset,
 * no shared code with the propagator except {@link MonotoneLiteral#entry}).
 */
final class BruteForce {

    /** One complete assignment and its counts. */
    record Assignment(int[][] theta, int[] active, int pos, int neg, int[] posRule, int[] negRule) {

        String key(boolean withActive, boolean withRuleCounts) {
            StringBuilder sb = new StringBuilder();
            for (int[] row : theta) {
                sb.append(Arrays.toString(row));
            }
            if (withActive) {
                sb.append(" A").append(Arrays.toString(active));
            }
            sb.append(" P=").append(pos).append(" N=").append(neg);
            if (withRuleCounts) {
                sb.append(" Pk").append(Arrays.toString(posRule)).append(" Nk").append(Arrays.toString(negRule));
            }
            return sb.toString();
        }
    }

    private BruteForce() {
    }

    /**
     * Enumerates the assignments with {@code thetaLo[k][j] <= Theta[k][j] <= thetaHi[k][j]} and
     * {@code activeLo[k] <= A[k] <= activeHi[k]} (activation arrays may be null: every rule active).
     */
    static List<Assignment> enumerate(CoverData data, int[][] thetaLo, int[][] thetaHi, int[] activeLo, int[] activeHi) {
        int nbRules = thetaLo.length;
        int n = data.nbLiterals();
        int nbVars = nbRules * n + (activeLo == null ? 0 : nbRules);
        int[] lo = new int[nbVars];
        int[] hi = new int[nbVars];
        int p = 0;
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                lo[p] = thetaLo[k][j];
                hi[p++] = thetaHi[k][j];
            }
        }
        if (activeLo != null) {
            for (int k = 0; k < nbRules; k++) {
                lo[p] = activeLo[k];
                hi[p++] = activeHi[k];
            }
        }
        List<Assignment> out = new ArrayList<>();
        for (int i = 0; i < nbVars; i++) {
            if (lo[i] > hi[i]) {
                return out;
            }
        }
        int[] cur = lo.clone();
        while (true) {
            out.add(evaluate(data, nbRules, cur, activeLo != null));
            int i = nbVars - 1;
            while (i >= 0 && cur[i] == hi[i]) {
                cur[i] = lo[i];
                i--;
            }
            if (i < 0) {
                break;
            }
            cur[i]++;
        }
        return out;
    }

    static Assignment evaluate(CoverData data, int nbRules, int[] flat, boolean withActive) {
        int n = data.nbLiterals();
        int[][] theta = new int[nbRules][n];
        int[] active = new int[nbRules];
        Arrays.fill(active, 1);
        int p = 0;
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                theta[k][j] = flat[p++];
            }
        }
        if (withActive) {
            for (int k = 0; k < nbRules; k++) {
                active[k] = flat[p++];
            }
        }
        return evaluate(data, theta, active);
    }

    static Assignment evaluate(CoverData data, int[][] theta, int[] active) {
        int nbRules = theta.length;
        int n = data.nbLiterals();
        int pos = 0;
        int neg = 0;
        int[] posRule = new int[nbRules];
        int[] negRule = new int[nbRules];
        for (int e = 0; e < data.nbExamples(); e++) {
            boolean covered = false;
            for (int k = 0; k < nbRules; k++) {
                boolean ruleCovers = active[k] == 1;
                for (int j = 0; j < n && ruleCovers; j++) {
                    ruleCovers = data.literal(j).entry(e) <= theta[k][j];
                }
                if (ruleCovers) {
                    covered = true;
                    posRule[k] += data.weightPos(e);
                    negRule[k] += data.weightNeg(e);
                }
            }
            if (covered) {
                pos += data.weightPos(e);
                neg += data.weightNeg(e);
            }
        }
        return new Assignment(copy(theta), active.clone(), pos, neg, posRule, negRule);
    }

    private static int[][] copy(int[][] a) {
        int[][] c = new int[a.length][];
        for (int i = 0; i < a.length; i++) {
            c[i] = a[i].clone();
        }
        return c;
    }

    static List<Assignment> filter(List<Assignment> all, Predicate<Assignment> keep) {
        List<Assignment> r = new ArrayList<>();
        for (Assignment a : all) {
            if (keep.test(a)) {
                r.add(a);
            }
        }
        return r;
    }
}
