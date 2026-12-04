package brbp.data;

import java.util.Random;

/** Synthetic datasets with a known target formula. */
public final class Synthetic {
    private Synthetic() {
    }

    /**
     * {@code rows} rows of the planted formula (x1 <= 30 and c in {a, b}) or x2 - x3 >= 20 ({@link #target}) over three
     * numerical attributes and one categorical one, with label noise {@code noise}.
     */
    public static Dataset planted(int rows, double noise, long seed) {
        Random rnd = new Random(seed);
        double[][] x = new double[4][rows];
        String[] c = new String[rows];
        String[] values = {"a", "b", "c", "d"};
        boolean[] y = new boolean[rows];
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < 4; i++) {
                x[i][r] = rnd.nextInt(100);
            }
            c[r] = values[rnd.nextInt(4)];
            y[r] = target(x[0][r], x[1][r], x[2][r], c[r]);
            if (rnd.nextDouble() < noise) {
                y[r] = !y[r];
            }
        }
        Dataset.Builder b = new Dataset.Builder("planted", rows);
        for (int i = 0; i < 4; i++) {
            b.numeric("x" + (i + 1), x[i]);
        }
        b.categorical("c", c);
        return b.labels(y, "true").build();
    }

    public static boolean target(double x1, double x2, double x3, String c) {
        return x1 <= 30 && (c.equals("a") || c.equals("b")) || x2 - x3 >= 20;
    }
}
