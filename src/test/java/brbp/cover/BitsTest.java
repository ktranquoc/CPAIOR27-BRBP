package brbp.cover;

import org.junit.jupiter.api.Test;

import java.util.BitSet;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BitsTest {

    @Test
    void fullSetsExactlyTheFirstBits() {
        for (int n = 0; n <= 200; n++) {
            long[] a = Bits.full(n);
            assertEquals(Bits.words(n), a.length);
            assertEquals(n, Bits.count(a));
            for (int i = 0; i < a.length * 64; i++) {
                assertEquals(i < n, Bits.get(a, i));
            }
        }
    }

    @Test
    void operationsAgreeWithJavaBitSet() {
        Random rnd = new Random(11);
        for (int it = 0; it < 200; it++) {
            int n = 1 + rnd.nextInt(300);
            BitSet x = new BitSet();
            BitSet y = new BitSet();
            long[] a = new long[Bits.words(n)];
            long[] b = new long[Bits.words(n)];
            for (int i = 0; i < n; i++) {
                if (rnd.nextBoolean()) {
                    x.set(i);
                    Bits.set(a, i);
                }
                if (rnd.nextInt(3) == 0) {
                    y.set(i);
                    Bits.set(b, i);
                }
            }
            long[] r = new long[a.length];
            Bits.and(a, b, r);
            BitSet e = (BitSet) x.clone();
            e.and(y);
            assertEquals(e.cardinality(), Bits.count(r));
            Bits.or(a, b, r);
            e = (BitSet) x.clone();
            e.or(y);
            assertEquals(e.cardinality(), Bits.count(r));
            Bits.andNot(a, b, r);
            e = (BitSet) x.clone();
            e.andNot(y);
            assertEquals(e.cardinality(), Bits.count(r));
            assertArrayEquals(e.stream().toArray(), Bits.toArray(r));
            assertEquals(e.isEmpty(), Bits.isEmpty(r));
            BitSet inter = (BitSet) x.clone();
            inter.and(y);
            long[] ia = new long[a.length];
            Bits.and(a, b, ia);
            assertTrue(Bits.subset(ia, a));
            assertTrue(Bits.subset(ia, b));
        }
    }

    @Test
    void setAndClear() {
        long[] a = new long[3];
        Bits.set(a, 0);
        Bits.set(a, 63);
        Bits.set(a, 64);
        Bits.set(a, 191);
        assertEquals(4, Bits.count(a));
        Bits.clear(a, 63);
        assertFalse(Bits.get(a, 63));
        assertArrayEquals(new int[]{0, 64, 191}, Bits.toArray(a));
    }
}
