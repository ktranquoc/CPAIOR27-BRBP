package brbp.learn;

/**
 * Segment tree over the positions {@code 0..size-1} of an array of longs (initially zero) with point additions and
 * range queries of the minimum prefix sum: {@code minPrefix(lo, hi) = min_{lo <= w <= hi} sum_{x <= w} value[x]}. Each node
 * keeps the sum of its segment and the minimum prefix sum inside it, combined as
 * {@code minPref = min(left.minPref, left.sum + right.minPref)}. Both operations are O(log size); {@link #clear()}
 * only resets the positions touched since the last clear.
 */
final class PrefixMinTree {

    private final int size;
    private final int leaves;
    private final long[] sum;
    private final long[] minPref;
    private final int[] touched;
    private int nbTouched;
    private final boolean[] isTouched;

    PrefixMinTree(int size) {
        this.size = Math.max(1, size);
        int l = 1;
        while (l < this.size) {
            l <<= 1;
        }
        this.leaves = l;
        this.sum = new long[2 * l];
        this.minPref = new long[2 * l];
        this.touched = new int[this.size];
        this.isTouched = new boolean[this.size];
    }

    int size() {
        return size;
    }

    /** value[pos] += delta. */
    void add(int pos, long delta) {
        if (!isTouched[pos]) {
            isTouched[pos] = true;
            touched[nbTouched++] = pos;
        }
        int i = pos + leaves;
        sum[i] += delta;
        minPref[i] = sum[i];
        for (i >>= 1; i >= 1; i >>= 1) {
            sum[i] = sum[2 * i] + sum[2 * i + 1];
            minPref[i] = Math.min(minPref[2 * i], sum[2 * i] + minPref[2 * i + 1]);
        }
    }

    /** sum of every value. */
    long total() {
        return sum[1];
    }

    /** min over lo <= w <= hi of sum_{x <= w} value[x] (Long.MAX_VALUE if lo > hi). */
    long minPrefix(int lo, int hi) {
        if (lo > hi) {
            return Long.MAX_VALUE;
        }
        acc = 0;
        best = Long.MAX_VALUE;
        query(1, 0, leaves - 1, lo, hi);
        return best;
    }

    private long acc;
    private long best;

    /** Visits the nodes left to right: acc = sum of the values before the node's segment (restricted to w <= hi). */
    private void query(int node, int nodeLo, int nodeHi, int lo, int hi) {
        if (nodeLo > hi) {
            return;
        }
        if (nodeHi < lo) {
            acc += sum[node]; // entirely before the range: only contributes to the prefix
            return;
        }
        if (lo <= nodeLo && nodeHi <= hi) {
            best = Math.min(best, acc + minPref[node]);
            acc += sum[node];
            return;
        }
        int mid = (nodeLo + nodeHi) >>> 1;
        query(2 * node, nodeLo, mid, lo, hi);
        query(2 * node + 1, mid + 1, nodeHi, lo, hi);
    }

    /** Back to all zeros (cost proportional to the touched positions). */
    void clear() {
        for (int t = 0; t < nbTouched; t++) {
            int pos = touched[t];
            isTouched[pos] = false;
            int i = pos + leaves;
            sum[i] = 0;
            minPref[i] = 0;
            for (i >>= 1; i >= 1; i >>= 1) {
                sum[i] = 0;
                minPref[i] = 0;
            }
        }
        nbTouched = 0;
    }
}
