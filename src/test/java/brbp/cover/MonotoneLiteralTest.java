package brbp.cover;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MonotoneLiteralTest {

    @Test
    void itemAndNegatedItem() {
        boolean[] present = {true, false, true};
        MonotoneLiteral i = MonotoneLiteral.item("x", present);
        MonotoneLiteral n = MonotoneLiteral.notItem("x", present);
        assertEquals(1, i.top());
        assertArrayEquals(new int[]{0, 1, 0}, i.entries());
        assertArrayEquals(new int[]{1, 0, 1}, n.entries());
        assertTrue(i.covers(0, 0) && !i.covers(1, 0) && i.covers(1, 1));
        assertEquals("x", i.describe(0));
        assertEquals("not(x)", n.describe(0));
        assertEquals("true", n.describe(1));
    }

    @Test
    void lessOrEqualThresholds() {
        double[] x = {1, 2, 3, 4, Double.NaN};
        MonotoneLiteral l = MonotoneLiteral.leq("x", x, new double[]{1.5, 3.5});
        // v=0: x<=1.5 ; v=1: x<=3.5 ; v=2: true
        assertArrayEquals(new int[]{0, 1, 1, 2, 2}, l.entries());
        assertEquals("x <= 1.5", l.describe(0));
        assertEquals("x <= 3.5", l.describe(1));
        assertFalse(l.covers(4, 1), "missing values satisfy no threshold");
        assertTrue(l.covers(4, 2));
    }

    @Test
    void greaterOrEqualThresholds() {
        double[] x = {1, 2, 3, 4};
        MonotoneLiteral g = MonotoneLiteral.geq("x", x, new double[]{3.5, 1.5});
        // v=0: x>=3.5 ; v=1: x>=1.5 ; v=2: true
        assertArrayEquals(new int[]{2, 1, 1, 0}, g.entries());
        assertEquals("x >= 3.5", g.describe(0));
    }

    @Test
    void thresholdsMustBeStrictlyOrdered() {
        double[] x = {1, 2};
        assertThrows(IllegalArgumentException.class, () -> MonotoneLiteral.leq("x", x, new double[]{2, 1}));
        assertThrows(IllegalArgumentException.class, () -> MonotoneLiteral.geq("x", x, new double[]{1, 2}));
        assertThrows(IllegalArgumentException.class, () -> MonotoneLiteral.leq("x", x, new double[0]));
    }

    @Test
    void firstSatisfiedIsABinarySearch() {
        double[] cuts = {1, 2, 3, 4, 5};
        for (double x = 0; x <= 6; x += 0.5) {
            int expected = 0;
            while (expected < cuts.length && !(x <= cuts[expected])) {
                expected++;
            }
            assertEquals(expected, MonotoneLiteral.firstSatisfied(x, cuts, true));
        }
    }

    @Test
    void restrictKeepsParameterMeaning() {
        MonotoneLiteral l = MonotoneLiteral.leq("x", new double[]{5, 1, 3}, new double[]{2, 4});
        MonotoneLiteral r = l.restrict(new int[]{2, 0});
        assertArrayEquals(new int[]{1, 2}, r.entries());
        assertEquals(l.describe(1), r.describe(1));
    }

    @Test
    void formatting() {
        assertEquals("42", MonotoneLiteral.fmt(42.0));
        assertEquals("42.5", MonotoneLiteral.fmt(42.5));
        assertEquals("-0.05", MonotoneLiteral.fmt(-0.05));
    }

    @Test
    void rejectsBadEntries() {
        assertThrows(IllegalArgumentException.class,
                () -> MonotoneLiteral.of("x", MonotoneLiteral.Kind.CUSTOM, 1, new int[]{2}, new String[]{"x"}));
        assertThrows(IllegalArgumentException.class,
                () -> MonotoneLiteral.of("x", MonotoneLiteral.Kind.CUSTOM, 0, new int[]{0}, new String[0]));
    }
}
