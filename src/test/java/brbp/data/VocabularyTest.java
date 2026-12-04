package brbp.data;

import brbp.cover.Bits;
import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class VocabularyTest {

    /** Chain view and itemset view describe exactly the same covers. */
    @Test
    void cp4imChainsHaveTheSameCoversAsTheirItems() throws IOException {
        for (String name : new String[]{"heart-cleveland", "hepatitis", "lymph", "australian-credit", "anneal"}) {
            Path f = LoadersTest.CP4IM.resolve(name + ".txt");
            assumeTrue(Files.exists(f), "data/cp4im not available");
            Dataset d = Loaders.cp4im(f);
            Vocabulary chains = Vocabulary.cp4imChains(d, false);
            int itemsInChains = 0;
            for (int j = 0; j < chains.size(); j++) {
                if (chains.def(j) instanceof Vocabulary.ItemChain ch) {
                    for (int v = 0; v < ch.top(); v++) {
                        int col = ch.cols()[v];
                        itemsInChains++;
                        for (int r = 0; r < d.nbRows(); r++) {
                            assertEquals(d.cat(col, r) == 1, ch.entry(d, r) <= v, name + " " + ch.describe(v));
                        }
                    }
                }
            }
            assertEquals(d.nbColumns(), itemsInChains + (chains.size() - chainCount(chains)),
                    name + ": every item is either in a chain or a literal of its own");
        }
    }

    private static int chainCount(Vocabulary v) {
        int c = 0;
        for (Vocabulary.LiteralDef def : v.defs()) {
            c += def instanceof Vocabulary.ItemChain ? 1 : 0;
        }
        return c;
    }

    @Test
    void heartChainViewHas31Literals() throws IOException {
        Path f = LoadersTest.CP4IM.resolve("heart-cleveland.txt");
        assumeTrue(Files.exists(f));
        Dataset d = Loaders.cp4im(f);
        Vocabulary chains = Vocabulary.cp4imChains(d, false);
        // 6 numeric attributes x {<=, >} + 19 categorical items
        assertEquals(12, chainCount(chains));
        assertEquals(31, chains.size());
        assertEquals(95, Vocabulary.cp4imItems(d, false).size());
        assertEquals(190, Vocabulary.cp4imItems(d, true).size());
        assertEquals("age <= 42.5", chains.def(0).describe(0));
    }

    @Test
    void thresholdEntriesAgreeWithRawValues() {
        Random rnd = new Random(61);
        double[] x = new double[80];
        boolean[] y = new boolean[80];
        for (int r = 0; r < x.length; r++) {
            x[r] = rnd.nextInt(10) == 0 ? Double.NaN : rnd.nextInt(30);
            y[r] = rnd.nextBoolean();
        }
        Dataset d = new Dataset.Builder("t", x.length).numeric("x", x).labels(y, "1").build();
        for (CutStrategy s : new CutStrategy[]{CutStrategy.all(), CutStrategy.boundary(), CutStrategy.quantiles(4)}) {
            Vocabulary v = Vocabulary.attributes(d, d.allRows(), s, false);
            assertEquals(2, v.size());
            Vocabulary.Threshold le = (Vocabulary.Threshold) v.def(0);
            Vocabulary.Threshold ge = (Vocabulary.Threshold) v.def(1);
            assertTrue(le.leq() && !ge.leq());
            for (int k = 1; k < le.cuts().length; k++) {
                assertTrue(le.cuts()[k - 1] < le.cuts()[k]);
                assertTrue(ge.cuts()[k - 1] > ge.cuts()[k]);
            }
            for (int r = 0; r < x.length; r++) {
                for (int c = 0; c < le.top(); c++) {
                    assertEquals(!Double.isNaN(x[r]) && x[r] <= le.cuts()[c], le.entry(d, r) <= c);
                    assertEquals(!Double.isNaN(x[r]) && x[r] >= ge.cuts()[c], ge.entry(d, r) <= c);
                }
                assertTrue(le.entry(d, r) <= le.top());
            }
        }
        double[] all = CutStrategy.all().cuts(x, y);
        double[] boundary = CutStrategy.boundary().cuts(x, y);
        for (double c : boundary) {
            assertTrue(Arrays.binarySearch(all, c) >= 0, "boundary cuts are midpoints");
        }
        assertTrue(CutStrategy.quantiles(4).cuts(x, y).length <= 3);
    }

    @Test
    void boundaryCutsSkipPureRunsOfOneClass() {
        double[] x = {1, 2, 3, 4, 5, 6};
        boolean[] y = {true, true, true, false, false, true};
        // groups: 1+ 2+ 3+ | 4- 5- | 6+  -> boundaries between 3/4 and 5/6 only
        assertEquals(Arrays.toString(new double[]{3.5, 5.5}), Arrays.toString(CutStrategy.boundary().cuts(x, y)));
        assertEquals(5, CutStrategy.all().cuts(x, y).length);
    }

    @Test
    void relationEntries() {
        double[] a = {10, 20, 30, 5};
        double[] b = {1, 25, 10, Double.NaN};
        boolean[] y = {true, false, true, false};
        Dataset d = new Dataset.Builder("r", 4).numeric("a", a).numeric("b", b).labels(y, "1").build();
        Vocabulary v = Vocabulary.relations(d, d.allRows(), new int[][]{{0, 1}}, new double[]{1, 2}, CutStrategy.all());
        assertEquals(4, v.size());
        for (Vocabulary.LiteralDef def : v.defs()) {
            Vocabulary.Relation rel = (Vocabulary.Relation) def;
            for (int r = 0; r < 4; r++) {
                double g = a[r] - rel.coef() * b[r];
                for (int c = 0; c < rel.top(); c++) {
                    boolean sat = !Double.isNaN(g) && (rel.leq() ? g <= rel.cuts()[c] : g >= rel.cuts()[c]);
                    assertEquals(sat, rel.entry(d, r) <= c, rel.describe(c) + " row " + r);
                }
            }
        }
        assertEquals("a - 2*b", v.def(2).name());
    }

    @Test
    void categoricalItemsNegationsAndMissingValues() {
        String[] color = {"red", "green", "blue", null, "red"};
        boolean[] y = {true, false, true, false, true};
        Dataset d = new Dataset.Builder("c", 5).categorical("color", color).labels(y, "1").build();
        Vocabulary v = Vocabulary.attributes(d, d.allRows(), CutStrategy.all(), true);
        assertEquals(6, v.size(), "3 values x (item, negation)");
        Vocabulary.Item red = (Vocabulary.Item) v.def(0);
        Vocabulary.Item notRed = (Vocabulary.Item) v.def(1);
        assertTrue(notRed.negated());
        assertEquals(0, red.entry(d, 0));
        assertEquals(1, notRed.entry(d, 0));
        assertEquals(0, notRed.entry(d, 1));
        assertEquals(1, red.entry(d, 3), "missing is not red");
        assertEquals(1, notRed.entry(d, 3), "missing is not 'not red' either");
        CoverData cd = v.coverData(d, d.allRows());
        // color in {red, blue}  ==  not(green)
        int[] theta = new int[v.size()];
        for (int j = 0; j < theta.length; j++) {
            theta[j] = v.def(j).top();
        }
        theta[3] = 0; // not(color = green)
        long[] c = cd.conjunctionCover(theta, new long[cd.nbWords()]);
        assertEquals(Arrays.toString(new int[]{0, 2, 4}), Arrays.toString(Bits.toArray(c)));
        assertEquals("not(color = green)", v.describe(theta));
        assertTrue(v.satisfies(d, 2, theta));
        assertFalse(v.satisfies(d, 1, theta));
    }

    /** Regression: category codes depend on the order of appearance, items must match by value. */
    @Test
    void itemsMatchCategoriesByValueAcrossDatasets() {
        boolean[] y = {true, false, true};
        Dataset a = new Dataset.Builder("a", 3).categorical("color", new String[]{"red", "green", "red"}).labels(y, "1").build();
        Dataset b = new Dataset.Builder("b", 3).categorical("color", new String[]{"green", "red", "blue"}).labels(y, "1").build();
        Vocabulary v = Vocabulary.attributes(a, a.allRows(), CutStrategy.all(), false);
        Vocabulary.Item red = (Vocabulary.Item) v.def(0);
        assertEquals("red", red.value());
        assertEquals(1, red.entry(b, 0), "green is not red");
        assertEquals(0, red.entry(b, 1), "red is red although its code differs");
        assertEquals(1, red.entry(b, 2), "blue (unseen in training) is not red");
    }

    @Test
    void literalsOverSubsetsKeepTheParameterMeaning() {
        Dataset d = brbp.data.Synthetic.planted(50, 0, 5);
        Vocabulary v = Vocabulary.attributes(d, d.allRows(), CutStrategy.quantiles(4), true);
        int[] rows = {3, 7, 11};
        MonotoneLiteral[] sub = v.literals(d, rows);
        for (int j = 0; j < v.size(); j++) {
            for (int i = 0; i < rows.length; i++) {
                assertEquals(v.def(j).entry(d, rows[i]), sub[j].entry(i));
            }
        }
    }
}
