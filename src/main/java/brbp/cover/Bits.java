package brbp.cover;

import java.util.Arrays;

/**
 * Static helpers on plain {@code long[]} bitsets (bit {@code e} of word {@code e >>> 6}).
 * All binary operations assume arrays of the same length.
 */
public final class Bits {

    private Bits() {
    }

    /** Number of 64-bit words needed for {@code n} bits. */
    public static int words(int n) {
        return (n + 63) >>> 6;
    }

    /** A bitset with bits {@code [0, n)} set. */
    public static long[] full(int n) {
        long[] a = new long[words(n)];
        Arrays.fill(a, -1L);
        int rem = n & 63;
        if (rem != 0) {
            a[a.length - 1] = (1L << rem) - 1;
        }
        return a;
    }

    public static boolean get(long[] a, int i) {
        return (a[i >>> 6] & (1L << i)) != 0;
    }

    public static void set(long[] a, int i) {
        a[i >>> 6] |= 1L << i;
    }

    public static void clear(long[] a, int i) {
        a[i >>> 6] &= ~(1L << i);
    }

    /** {@code dst = src}. */
    public static void copy(long[] src, long[] dst) {
        System.arraycopy(src, 0, dst, 0, dst.length);
    }

    /** {@code dst &= a}. */
    public static void and(long[] dst, long[] a) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] &= a[i];
        }
    }

    /** {@code dst = a & b}. */
    public static void and(long[] a, long[] b, long[] dst) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] = a[i] & b[i];
        }
    }

    /** {@code dst |= a}. */
    public static void or(long[] dst, long[] a) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] |= a[i];
        }
    }

    /** {@code dst = a | b}. */
    public static void or(long[] a, long[] b, long[] dst) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] = a[i] | b[i];
        }
    }

    /** {@code dst = a & ~b}. */
    public static void andNot(long[] a, long[] b, long[] dst) {
        for (int i = 0; i < dst.length; i++) {
            dst[i] = a[i] & ~b[i];
        }
    }

    public static void clearAll(long[] a) {
        Arrays.fill(a, 0L);
    }

    public static int count(long[] a) {
        int c = 0;
        for (long w : a) {
            c += Long.bitCount(w);
        }
        return c;
    }

    public static boolean isEmpty(long[] a) {
        for (long w : a) {
            if (w != 0) {
                return false;
            }
        }
        return true;
    }

    /** True iff every bit of {@code a} is also in {@code b}. */
    public static boolean subset(long[] a, long[] b) {
        for (int i = 0; i < a.length; i++) {
            if ((a[i] & ~b[i]) != 0) {
                return false;
            }
        }
        return true;
    }

    /** Indices of the set bits, in increasing order. */
    public static int[] toArray(long[] a) {
        int[] r = new int[count(a)];
        int k = 0;
        for (int w = 0; w < a.length; w++) {
            long x = a[w];
            while (x != 0) {
                r[k++] = (w << 6) + Long.numberOfTrailingZeros(x);
                x &= x - 1;
            }
        }
        return r;
    }
}
