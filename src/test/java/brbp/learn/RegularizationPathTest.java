package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * For every \lambda, the hull point selected by the regularisation path has the minimum of errors + \lambda \cdot size over all DNFs
 * (exhaustive enumeration), and the hull is the lower convex hull of the front.
 */
class RegularizationPathTest {

    private static CoverData randomData(Random rnd, int m, int n, int maxTop) {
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
        boolean[] pos = new boolean[m];
        for (int e = 0; e < m; e++) {
            pos[e] = rnd.nextBoolean();
        }
        return CoverData.ofLabels(lits, pos);
    }

    @Test
    void selectedPointsAreLambdaOptimal() {
        Random rnd = new Random(31);
        for (int it = 0; it < 40; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 4 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config base = new DNFLearner.Config();
            base.maxRules = nbRules;
            base.fnWeight = 1 + rnd.nextInt(3);
            base.fpWeight = 1 + rnd.nextInt(3);
            base.timeLimitMs = 0;
            base.dominance = rnd.nextBoolean();
            int maxSize = nbRules * (d.nbLiterals() + 1);
            RegularizationPath path = RegularizationPath.compute(d, base, maxSize);
            assertTrue(path.exact());
            for (int q = 0; q < 10; q++) {
                int p = rnd.nextInt(12); // lambda = p / 4
                long[] best = {Long.MAX_VALUE};
                Exhaustive.forEach(d, nbRules, x -> {
                    long err = (long) base.fnWeight * (d.totalPos() - x.pos()) + (long) base.fpWeight * x.neg();
                    best[0] = Math.min(best[0], 4 * err + (long) p * (x.literals() + x.rules()));
                });
                RegularizationPath.Point sel = path.select(p / 4.0);
                assertEquals(best[0], 4 * sel.errors() + (long) p * sel.size(), "instance " + it + " lambda " + p + "/4");
                assertEquals(sel.errors(), (long) base.fnWeight * sel.dnf().falseNegatives()
                        + (long) base.fpWeight * sel.dnf().falsePositives(), "errors of the stored DNF");
                assertEquals(sel.size(), sel.dnf().nbLiterals() + sel.dnf().nbRules(), "size of the stored DNF");
            }
        }
    }

    @Test
    void hullIsTheLowerConvexHull() {
        // front (size, errors): (0,10) (1,6) (2,5) (3,1) (5,0): (2,5) lies above the segment (1,6)-(3,1)
        List<RegularizationPath.Point> pts = List.of(new RegularizationPath.Point(0, 0, 10, null),
                new RegularizationPath.Point(1, 1, 6, null), new RegularizationPath.Point(2, 2, 5, null),
                new RegularizationPath.Point(3, 3, 1, null), new RegularizationPath.Point(5, 5, 0, null));
        RegularizationPath path = RegularizationPath.of(pts);
        assertEquals(List.of(0, 1, 3, 5), path.hull().stream().map(RegularizationPath.Point::size).toList());
        double[] b = path.breaks();
        assertEquals(4.0, b[0], 1e-12); // (10-6)/(1-0)
        assertEquals(2.5, b[1], 1e-12); // (6-1)/(3-1)
        assertEquals(0.5, b[2], 1e-12); // (1-0)/(5-3)
        assertEquals(0, path.select(5).size());
        assertEquals(1, path.select(3).size());
        assertEquals(3, path.select(1).size());
        assertEquals(5, path.select(0.1).size());
        assertEquals(0, path.select(4.0).size()); // tie: the smaller one
    }
}
