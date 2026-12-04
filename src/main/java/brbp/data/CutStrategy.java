package brbp.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeMap;

/**
 * Candidate thresholds of a numeric feature, computed on training values. Every candidate is the midpoint of two
 * consecutive distinct observed values, so each threshold separates the training data differently.
 */
public interface CutStrategy {

    /**
     * Candidate thresholds, strictly increasing.
     *
     * @param values   feature values ({@code NaN} = missing, ignored)
     * @param positive labels of the same rows
     */
    double[] cuts(double[] values, boolean[] positive);

    /** Every midpoint between consecutive distinct values. */
    static CutStrategy all() {
        return (values, positive) -> {
            double[] d = groups(values, positive).keySet().stream().mapToDouble(Double::doubleValue).toArray();
            double[] c = new double[Math.max(0, d.length - 1)];
            for (int i = 0; i + 1 < d.length; i++) {
                c[i] = (d[i] + d[i + 1]) / 2;
            }
            return c;
        };
    }

    /**
     * Class boundary points (Fayyad &amp; Irani): the midpoint between two consecutive distinct values is kept
     * unless both values are only observed in examples of the same class. For any objective that never prefers
     * fewer covered positives nor more covered negatives, some optimal DNF uses boundary thresholds only.
     */
    static CutStrategy boundary() {
        return (values, positive) -> {
            TreeMap<Double, int[]> g = groups(values, positive);
            List<Double> keys = new ArrayList<>(g.keySet());
            List<Double> cuts = new ArrayList<>();
            for (int i = 0; i + 1 < keys.size(); i++) {
                int[] a = g.get(keys.get(i));
                int[] b = g.get(keys.get(i + 1));
                boolean pureSame = a[0] == 0 && b[0] == 0 || a[1] == 0 && b[1] == 0;
                if (!pureSame) {
                    cuts.add((keys.get(i) + keys.get(i + 1)) / 2);
                }
            }
            return cuts.stream().mapToDouble(Double::doubleValue).toArray();
        };
    }

    /**
     * At most {@code q - 1} thresholds near the {@code i/q} quantiles (each one the midpoint just above the
     * quantile value); duplicates removed.
     */
    static CutStrategy quantiles(int q) {
        if (q < 2) {
            throw new IllegalArgumentException("need at least 2 quantiles");
        }
        return (values, positive) -> {
            double[] sorted = Arrays.stream(values).filter(v -> !Double.isNaN(v)).sorted().toArray();
            double[] all = all().cuts(values, positive);
            if (sorted.length == 0 || all.length == 0) {
                return new double[0];
            }
            java.util.TreeSet<Double> cuts = new java.util.TreeSet<>();
            for (int i = 1; i < q; i++) {
                double v = sorted[Math.min(sorted.length - 1, (int) Math.floor((double) i * sorted.length / q))];
                // smallest midpoint >= v
                int lo = 0;
                int hi = all.length;
                while (lo < hi) {
                    int mid = (lo + hi) >>> 1;
                    if (all[mid] >= v) {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                if (lo < all.length) {
                    cuts.add(all[lo]);
                }
            }
            return cuts.stream().mapToDouble(Double::doubleValue).toArray();
        };
    }

    /** For each distinct value, the number of positive (index 0) and negative (index 1) rows. */
    private static TreeMap<Double, int[]> groups(double[] values, boolean[] positive) {
        TreeMap<Double, int[]> g = new TreeMap<>();
        for (int r = 0; r < values.length; r++) {
            if (!Double.isNaN(values[r])) {
                g.computeIfAbsent(values[r], k -> new int[2])[positive[r] ? 0 : 1]++;
            }
        }
        return g;
    }
}
