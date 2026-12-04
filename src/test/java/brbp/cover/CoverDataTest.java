package brbp.cover;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CoverDataTest {

    @Test
    void coversAreNestedAndMatchEntries() {
        Random rnd = new Random(21);
        for (int it = 0; it < 50; it++) {
            CoverData d = RandomInstances.weighted(rnd, 1 + rnd.nextInt(150), 1 + rnd.nextInt(5), 6, 5);
            for (int j = 0; j < d.nbLiterals(); j++) {
                for (int v = 0; v <= d.top(j); v++) {
                    long[] c = d.cover(j, v);
                    for (int e = 0; e < d.nbExamples(); e++) {
                        assertEquals(d.literal(j).entry(e) <= v, Bits.get(c, e));
                    }
                    if (v > 0) {
                        assertTrue(Bits.subset(d.cover(j, v - 1), c));
                    }
                }
                assertEquals(d.nbExamples(), Bits.count(d.cover(j, d.top(j))));
            }
        }
    }

    @Test
    void weightedCountsUseBitSlicesCorrectly() {
        Random rnd = new Random(22);
        for (int it = 0; it < 100; it++) {
            int m = 1 + rnd.nextInt(200);
            CoverData d = RandomInstances.weighted(rnd, m, 1, 2, rnd.nextInt(1000) + 1);
            long[] a = new long[d.nbWords()];
            long[] b = new long[d.nbWords()];
            int expPos = 0;
            int expNeg = 0;
            int expPosAnd = 0;
            int expNegAnd = 0;
            for (int e = 0; e < m; e++) {
                boolean inA = rnd.nextBoolean();
                boolean inB = rnd.nextBoolean();
                if (inA) {
                    Bits.set(a, e);
                    expPos += d.weightPos(e);
                    expNeg += d.weightNeg(e);
                }
                if (inB) {
                    Bits.set(b, e);
                }
                if (inA && inB) {
                    expPosAnd += d.weightPos(e);
                    expNegAnd += d.weightNeg(e);
                }
            }
            assertEquals(expPos, d.posWeight(a));
            assertEquals(expNeg, d.negWeight(a));
            assertEquals(expPosAnd, d.posWeightAnd(a, b));
            assertEquals(expNegAnd, d.negWeightAnd(a, b));
        }
    }

    @Test
    void mergeDuplicatesSumsWeights() {
        boolean[] present = {true, true, false, false, true};
        boolean[] positive = {true, false, true, true, true};
        CoverData d = CoverData.ofLabels(new MonotoneLiteral[]{MonotoneLiteral.item("a", present)}, positive);
        CoverData m = d.mergeDuplicates();
        assertEquals(2, m.nbExamples());
        // group "has a": examples 0,1,4 -> w+ = 2, w- = 1 ; group "no a": examples 2,3 -> w+ = 2
        assertArrayEquals(new int[]{2, 2}, m.weightsPos());
        assertArrayEquals(new int[]{1, 0}, m.weightsNeg());
        assertEquals(d.totalPos(), m.totalPos());
        assertEquals(d.totalNeg(), m.totalNeg());
    }

    @Test
    void conjunctionCoverAndDescription() {
        double[] age = {30, 45, 50, 62, Double.NaN};
        MonotoneLiteral le = MonotoneLiteral.leq("age", age, new double[]{40, 55});
        MonotoneLiteral ge = MonotoneLiteral.geq("age", age, new double[]{60, 40});
        CoverData d = CoverData.ofLabels(new MonotoneLiteral[]{le, ge}, new boolean[]{true, false, true, false, true});
        long[] c = d.conjunctionCover(new int[]{1, 1}, new long[d.nbWords()]); // 40 <= age <= 55
        assertArrayEquals(new int[]{1, 2}, Bits.toArray(c));
        assertEquals("age <= 55 AND age >= 40", d.describe(new int[]{1, 1}));
        assertEquals("true", d.describe(new int[]{2, 2}));
    }

    @Test
    void rejectsInconsistentInput() {
        MonotoneLiteral l = MonotoneLiteral.item("a", new boolean[]{true, false});
        assertThrows(IllegalArgumentException.class, () -> CoverData.of(new MonotoneLiteral[]{l}, new int[]{1, 1, 1}, new int[]{0, 0, 0}));
        assertThrows(IllegalArgumentException.class, () -> CoverData.of(new MonotoneLiteral[]{l}, new int[]{1, -1}, new int[]{0, 0}));
    }
}
