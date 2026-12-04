package brbp.cover;

import java.util.Random;

/** Random small instances for differential and property-based tests. */
final class RandomInstances {

    private RandomInstances() {
    }

    /** Random literals with tops in {@code [1, maxTop]} and random entries; random labels (unit weights). */
    static CoverData labelled(Random rnd, int m, int n, int maxTop) {
        boolean[] positive = new boolean[m];
        for (int e = 0; e < m; e++) {
            positive[e] = rnd.nextBoolean();
        }
        return CoverData.ofLabels(literals(rnd, m, n, maxTop), positive);
    }

    /** Random literals and random weights in {@code [0, maxWeight]} for both classes. */
    static CoverData weighted(Random rnd, int m, int n, int maxTop, int maxWeight) {
        int[] wp = new int[m];
        int[] wn = new int[m];
        for (int e = 0; e < m; e++) {
            wp[e] = rnd.nextInt(maxWeight + 1);
            wn[e] = rnd.nextInt(maxWeight + 1);
        }
        return CoverData.of(literals(rnd, m, n, maxTop), wp, wn);
    }

    static MonotoneLiteral[] literals(Random rnd, int m, int n, int maxTop) {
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
        return lits;
    }
}
