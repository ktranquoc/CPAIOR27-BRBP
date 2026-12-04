package brbp.cover;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Immutable, pre-computed data of a {@link PropDNFCover} constraint: a vocabulary of {@link MonotoneLiteral}s over
 * {@code m = |T|} rows (examples), and two non-negative integer weights per row (its weight among the positive examples and
 * among the negative examples).
 *
 * <p>With unit weights, an example is either positive ({@code omega+ = 1, omega- = 0}) or negative ({@code omega+ = 0, omega- = 1}).
 * Weights allow exact duplicate merging ({@link #mergeDuplicates()}), including duplicates with conflicting
 * labels, and integer dual weights for column-generation pricing.
 *
 * <p>For each literal {@code j} and each parameter value {@code v < d_j} the cover
 * {@code {t : e_j(t) <= v}} is stored as a bitset; {@code v = d_j} is the full set and is not stored.
 * Weighted counts use bit-slices: {@code omega(Y) = sum_i 2^i * |Y intersect T_i|} where {@code T_i} holds the rows whose
 * weight has bit {@code i} set, so unit weights cost a single popcount.
 */
public final class CoverData {

    private final MonotoneLiteral[] lits;
    private final int m;
    private final int nWords;
    private final long[][][] covers;
    private final long[] all;
    private final int[] wPos;
    private final int[] wNeg;
    private final long[][] posSlices;
    private final long[][] negSlices;
    private final int totalPos;
    private final int totalNeg;

    private CoverData(MonotoneLiteral[] lits, int m, int[] wPos, int[] wNeg) {
        this.lits = lits.clone();
        this.m = m;
        this.nWords = Bits.words(m);
        this.all = Bits.full(m);
        this.wPos = wPos.clone();
        this.wNeg = wNeg.clone();
        long tp = 0;
        long tn = 0;
        for (int e = 0; e < m; e++) {
            if (wPos[e] < 0 || wNeg[e] < 0) {
                throw new IllegalArgumentException("negative weight for example " + e);
            }
            tp += wPos[e];
            tn += wNeg[e];
        }
        if (tp > Integer.MAX_VALUE / 4 || tn > Integer.MAX_VALUE / 4) {
            throw new IllegalArgumentException("total weight too large for integer count variables");
        }
        this.totalPos = (int) tp;
        this.totalNeg = (int) tn;
        this.posSlices = slices(wPos, m);
        this.negSlices = slices(wNeg, m);
        this.covers = new long[lits.length][][];
        for (int j = 0; j < lits.length; j++) {
            MonotoneLiteral l = lits[j];
            if (l.size() != m) {
                throw new IllegalArgumentException("literal " + l.name() + " has " + l.size() + " examples, expected " + m);
            }
            long[][] c = new long[l.top()][nWords];
            for (int e = 0; e < m; e++) {
                int t = l.entry(e);
                if (t < l.top()) {
                    Bits.set(c[t], e);
                }
            }
            for (int v = 1; v < l.top(); v++) {
                Bits.or(c[v], c[v - 1]);
            }
            covers[j] = c;
        }
    }

    /** Data with explicit weights ({@code wPos[e]}, {@code wNeg[e]} >= 0). */
    public static CoverData of(MonotoneLiteral[] lits, int[] wPos, int[] wNeg) {
        if (wPos.length != wNeg.length) {
            throw new IllegalArgumentException("weight vectors of different lengths");
        }
        return new CoverData(lits, wPos.length, wPos, wNeg);
    }

    /** Data with unit weights: example {@code e} is positive iff {@code positive[e]}. */
    public static CoverData ofLabels(MonotoneLiteral[] lits, boolean[] positive) {
        int[] p = new int[positive.length];
        int[] n = new int[positive.length];
        for (int e = 0; e < positive.length; e++) {
            if (positive[e]) {
                p[e] = 1;
            } else {
                n[e] = 1;
            }
        }
        return new CoverData(lits, positive.length, p, n);
    }

    private static long[][] slices(int[] w, int m) {
        int max = 0;
        for (int x : w) {
            max = Math.max(max, x);
        }
        int nb = 32 - Integer.numberOfLeadingZeros(max);
        long[][] s = new long[nb][Bits.words(m)];
        for (int e = 0; e < m; e++) {
            for (int b = 0; b < nb; b++) {
                if ((w[e] >>> b & 1) != 0) {
                    Bits.set(s[b], e);
                }
            }
        }
        return s;
    }

    /**
     * Merges examples with identical entry vectors into one example whose weights are the sums of the merged
     * ones. Every cover count of every assignment is unchanged, so {@code DNFCover} has the same solutions.
     */
    public CoverData mergeDuplicates() {
        Map<Key, Integer> index = new HashMap<>();
        List<int[]> rows = new ArrayList<>();
        List<int[]> weights = new ArrayList<>();
        for (int e = 0; e < m; e++) {
            int[] row = new int[lits.length];
            for (int j = 0; j < lits.length; j++) {
                row[j] = lits[j].entry(e);
            }
            Key k = new Key(row);
            Integer id = index.get(k);
            if (id == null) {
                index.put(k, rows.size());
                rows.add(row);
                weights.add(new int[]{wPos[e], wNeg[e]});
            } else {
                int[] w = weights.get(id);
                w[0] += wPos[e];
                w[1] += wNeg[e];
            }
        }
        int mm = rows.size();
        MonotoneLiteral[] nl = new MonotoneLiteral[lits.length];
        for (int j = 0; j < lits.length; j++) {
            int[] t = new int[mm];
            for (int e = 0; e < mm; e++) {
                t[e] = rows.get(e)[j];
            }
            MonotoneLiteral l = lits[j];
            String[] labels = new String[l.top()];
            for (int v = 0; v < l.top(); v++) {
                labels[v] = l.describe(v);
            }
            nl[j] = new MonotoneLiteral(l.name(), l.kind(), l.top(), t, labels);
        }
        int[] p = new int[mm];
        int[] n = new int[mm];
        for (int e = 0; e < mm; e++) {
            p[e] = weights.get(e)[0];
            n[e] = weights.get(e)[1];
        }
        return new CoverData(nl, mm, p, n);
    }

    private record Key(int[] row) {
        @Override
        public boolean equals(Object o) {
            return o instanceof Key k && Arrays.equals(row, k.row);
        }

        @Override
        public int hashCode() {
            return Arrays.hashCode(row);
        }
    }

    // ------------------------------------------------------------------ accessors

    /** Number of examples. */
    public int nbExamples() {
        return m;
    }

    /** Number of literals. */
    public int nbLiterals() {
        return lits.length;
    }

    public int nbWords() {
        return nWords;
    }

    public MonotoneLiteral literal(int j) {
        return lits[j];
    }

    public MonotoneLiteral[] literals() {
        return lits.clone();
    }

    /** Parameter value meaning "unused" for literal {@code j}. */
    public int top(int j) {
        return lits[j].top();
    }

    /** Cover of literal {@code j} with parameter {@code v} (shared array, do not modify). */
    public long[] cover(int j, int v) {
        return v >= lits[j].top() ? all : covers[j][Math.max(v, 0)];
    }

    /** The full example set (shared array, do not modify). */
    public long[] allExamples() {
        return all;
    }

    public int weightPos(int e) {
        return wPos[e];
    }

    public int weightNeg(int e) {
        return wNeg[e];
    }

    public int[] weightsPos() {
        return wPos.clone();
    }

    public int[] weightsNeg() {
        return wNeg.clone();
    }

    /** Sum of the positive weights. */
    public int totalPos() {
        return totalPos;
    }

    /** Sum of the negative weights. */
    public int totalNeg() {
        return totalNeg;
    }

    /** Positive weight of a set of examples. */
    public int posWeight(long[] set) {
        return (int) weighted(set, posSlices);
    }

    /** Negative weight of a set of examples. */
    public int negWeight(long[] set) {
        return (int) weighted(set, negSlices);
    }

    /** Positive weight of {@code a intersect b}. */
    public int posWeightAnd(long[] a, long[] b) {
        return (int) weightedAnd(a, b, posSlices);
    }

    /** Negative weight of {@code a intersect b}. */
    public int negWeightAnd(long[] a, long[] b) {
        return (int) weightedAnd(a, b, negSlices);
    }

    private static long weighted(long[] set, long[][] slices) {
        long s = 0;
        for (int b = 0; b < slices.length; b++) {
            long[] sl = slices[b];
            int c = 0;
            for (int i = 0; i < set.length; i++) {
                c += Long.bitCount(set[i] & sl[i]);
            }
            s += ((long) c) << b;
        }
        return s;
    }

    private static long weightedAnd(long[] a, long[] b, long[][] slices) {
        long s = 0;
        for (int k = 0; k < slices.length; k++) {
            long[] sl = slices[k];
            int c = 0;
            for (int i = 0; i < a.length; i++) {
                c += Long.bitCount(a[i] & b[i] & sl[i]);
            }
            s += ((long) c) << k;
        }
        return s;
    }

    /**
     * Examples satisfying the conjunction given by parameter values {@code theta[j]} (one per literal).
     * Written into {@code dst}, which is returned.
     */
    public long[] conjunctionCover(int[] theta, long[] dst) {
        Bits.copy(all, dst);
        for (int j = 0; j < lits.length; j++) {
            if (theta[j] < lits[j].top()) {
                Bits.and(dst, covers[j][Math.max(theta[j], 0)]);
            }
        }
        return dst;
    }

    /** Human-readable conjunction for parameter values {@code theta} ({@code "true"} if every literal is unused). */
    public String describe(int[] theta) {
        StringBuilder sb = new StringBuilder();
        for (int j = 0; j < lits.length; j++) {
            if (theta[j] < lits[j].top()) {
                if (sb.length() > 0) {
                    sb.append(" AND ");
                }
                sb.append(lits[j].describe(theta[j]));
            }
        }
        return sb.length() == 0 ? "true" : sb.toString();
    }
}
