package brbp.learn;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** The segment tree answers minimum-prefix-sum range queries like a brute-force scan, across clears. */
class PrefixMinTreeTest {

    @Test
    void matchesBruteForce() {
        Random rnd = new Random(7);
        for (int it = 0; it < 200; it++) {
            int size = 1 + rnd.nextInt(40);
            PrefixMinTree tree = new PrefixMinTree(size);
            long[] values = new long[size];
            for (int op = 0; op < 300; op++) {
                if (rnd.nextInt(50) == 0) {
                    tree.clear();
                    values = new long[size];
                }
                int pos = rnd.nextInt(size);
                long delta = rnd.nextInt(21) - 10;
                tree.add(pos, delta);
                values[pos] += delta;
                int lo = rnd.nextInt(size);
                int hi = lo + rnd.nextInt(size - lo);
                long expected = Long.MAX_VALUE;
                long prefix = 0;
                for (int w = 0; w <= hi; w++) {
                    prefix += values[w];
                    if (w >= lo) {
                        expected = Math.min(expected, prefix);
                    }
                }
                assertEquals(expected, tree.minPrefix(lo, hi), "it " + it + " op " + op + " [" + lo + "," + hi + "]");
                long total = 0;
                for (long v : values) {
                    total += v;
                }
                assertEquals(total, tree.total());
            }
        }
    }
}
