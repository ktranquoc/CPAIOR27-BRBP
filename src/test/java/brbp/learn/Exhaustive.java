package brbp.learn;

import brbp.cover.CoverData;

import java.util.function.Consumer;

/** Exhaustive enumeration of DNFs with at most K rules over a tiny vocabulary (test oracle). */
final class Exhaustive {

    /** A complete DNF with its statistics, computed directly from the entries. */
    record Dnf(int[][] theta, boolean[] active, int pos, int neg, int[] posRule, int[] negRule, int literals,
               int[] ruleLiterals, int rules) {
    }

    private Exhaustive() {
    }

    /** Calls {@code visit} on every DNF (every parameter vector and activation pattern). */
    static void forEach(CoverData d, int nbRules, Consumer<Dnf> visit) {
        int n = d.nbLiterals();
        int nbVars = nbRules * n + nbRules;
        int[] hi = new int[nbVars];
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                hi[k * n + j] = d.top(j);
            }
            hi[nbRules * n + k] = 1;
        }
        int[] cur = new int[nbVars];
        while (true) {
            visit.accept(evaluate(d, nbRules, cur));
            int i = nbVars - 1;
            while (i >= 0 && cur[i] == hi[i]) {
                cur[i] = 0;
                i--;
            }
            if (i < 0) {
                return;
            }
            cur[i]++;
        }
    }

    static Dnf evaluate(CoverData d, int nbRules, int[] flat) {
        int n = d.nbLiterals();
        int[][] theta = new int[nbRules][n];
        boolean[] active = new boolean[nbRules];
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                theta[k][j] = flat[k * n + j];
            }
            active[k] = flat[nbRules * n + k] == 1;
        }
        return evaluate(d, theta, active);
    }

    static Dnf evaluate(CoverData d, int[][] theta, boolean[] active) {
        int nbRules = theta.length;
        int n = d.nbLiterals();
        int pos = 0;
        int neg = 0;
        int[] pr = new int[nbRules];
        int[] nr = new int[nbRules];
        for (int e = 0; e < d.nbExamples(); e++) {
            boolean covered = false;
            for (int k = 0; k < nbRules; k++) {
                boolean c = active[k];
                for (int j = 0; j < n && c; j++) {
                    c = d.literal(j).entry(e) <= theta[k][j];
                }
                if (c) {
                    covered = true;
                    pr[k] += d.weightPos(e);
                    nr[k] += d.weightNeg(e);
                }
            }
            if (covered) {
                pos += d.weightPos(e);
                neg += d.weightNeg(e);
            }
        }
        int lits = 0;
        int rules = 0;
        int[] rl = new int[nbRules];
        for (int k = 0; k < nbRules; k++) {
            if (active[k]) {
                rules++;
                for (int j = 0; j < n; j++) {
                    if (theta[k][j] < d.top(j)) {
                        rl[k]++;
                    }
                }
                lits += rl[k];
            }
        }
        return new Dnf(theta, active, pos, neg, pr, nr, lits, rl, rules);
    }
}
