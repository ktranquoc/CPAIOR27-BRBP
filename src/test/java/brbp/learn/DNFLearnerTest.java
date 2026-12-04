package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.DNFCover;
import brbp.cover.MonotoneLiteral;
import brbp.data.CutStrategy;
import brbp.data.Dataset;
import brbp.data.Vocabulary;
import brbp.data.Synthetic;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * The learner returns proven optima that match exhaustive enumeration over all DNFs, for every combination of
 * encoding, dominance rule and symmetry breaking, with and without hard constraints; it recovers planted
 * hybrid formulas.
 */
class DNFLearnerTest {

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
        if (rnd.nextInt(3) == 0) {
            int[] wp = new int[m];
            int[] wn = new int[m];
            for (int e = 0; e < m; e++) {
                wp[e] = rnd.nextInt(3);
                wn[e] = rnd.nextInt(3);
            }
            return CoverData.of(lits, wp, wn);
        }
        boolean[] pos = new boolean[m];
        for (int e = 0; e < m; e++) {
            pos[e] = rnd.nextBoolean();
        }
        return CoverData.ofLabels(lits, pos);
    }

    private static long cost(DNFLearner.Config c, CoverData d, Exhaustive.Dnf x) {
        return (long) c.fnWeight * (d.totalPos() - x.pos()) + (long) c.fpWeight * x.neg()
                + (long) c.literalWeight * x.literals() + (long) c.ruleWeight * x.rules();
    }

    /** Minimum cost over all DNFs accepted by {@code feasible}; Long.MAX_VALUE if none. */
    private static long bruteForce(CoverData d, DNFLearner.Config c, Predicate<Exhaustive.Dnf> feasible) {
        long[] best = {Long.MAX_VALUE};
        Exhaustive.forEach(d, c.maxRules, x -> {
            if (feasible.test(x)) {
                best[0] = Math.min(best[0], cost(c, d, x));
            }
        });
        return best[0];
    }

    private static DNFLearner.Config randomConfig(Random rnd, int nbRules) {
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = nbRules;
        c.fnWeight = 1 + rnd.nextInt(5);
        c.fpWeight = 1 + rnd.nextInt(5);
        c.literalWeight = rnd.nextInt(3);
        c.ruleWeight = rnd.nextInt(3);
        c.timeLimitMs = 0;
        c.search = SearchKind.values()[rnd.nextInt(SearchKind.values().length)];
        return c;
    }

    @Test
    void optimumMatchesExhaustiveEnumeration() {
        Random rnd = new Random(31);
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config base = randomConfig(rnd, nbRules);
            long expected = bruteForce(d, base, x -> true);
            for (DNFCover.Encoding enc : DNFCover.Encoding.values()) {
                for (int variant = 0; variant < 4; variant++) {
                    DNFLearner.Config c = base.copy();
                    c.encoding = enc;
                    c.dominance = (variant & 1) == 0;
                    c.symmetryBreaking = (variant & 2) == 0;
                    LearnedDNF r = DNFLearner.learn(d, c);
                    assertTrue(r.solved() && r.optimal(), "not solved, instance " + it);
                    assertEquals(expected, r.objective(),
                            "instance " + it + " enc " + enc + " dominance " + c.dominance + " sym " + c.symmetryBreaking);
                    // the reported statistics are those of the returned DNF
                    Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
                    assertEquals(check.pos(), r.pos());
                    assertEquals(check.neg(), r.neg());
                    assertEquals(check.literals(), r.nbLiterals());
                    assertEquals(expected, cost(c, d, check));
                }
            }
        }
    }

    private static long hammingCost(DNFLearner.Config c, CoverData d, Exhaustive.Dnf x) {
        long fp = 0;
        for (int k = 0; k < x.active().length; k++) {
            fp += x.negRule()[k]; // zero for inactive rules
        }
        return (long) c.fnWeight * (d.totalPos() - x.pos()) + (long) c.fpWeight * fp
                + (long) c.literalWeight * x.literals() + (long) c.ruleWeight * x.rules();
    }

    /**
     * With the Hamming loss (a negative counts once per covering rule, as in BRCG and branch-and-price) the optimum
     * still matches exhaustive enumeration, for every encoding, with and without dominance (rule-level (D) and (R))
     * and symmetry breaking, with and without a rule-length bound.
     */
    @Test
    void hammingLossMatchesExhaustiveEnumeration() {
        Random rnd = new Random(35);
        int differs = 0;
        for (int it = 0; it < 60; it++) {
            // two or three rules, false negatives dearer than false positives: overlapping rules then pay off under
            // the 0/1 loss and not under the Hamming loss, so the two optima differ on some instances
            int nbRules = 2 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 4 + rnd.nextInt(6), 2 + rnd.nextInt(2), 2);
            DNFLearner.Config base = randomConfig(rnd, nbRules);
            base.fnWeight = 2 + rnd.nextInt(4);
            base.fpWeight = 1;
            base.literalWeight = rnd.nextInt(2);
            base.ruleWeight = rnd.nextInt(2);
            base.hammingLoss = true;
            base.maxLiteralsPerRule = rnd.nextInt(3) == 0 ? 1 : null;
            Integer maxLen = base.maxLiteralsPerRule;
            long[] best = {Long.MAX_VALUE, Long.MAX_VALUE};
            Exhaustive.forEach(d, nbRules, x -> {
                boolean ok = true;
                for (int k = 0; k < nbRules; k++) {
                    ok &= maxLen == null || x.ruleLiterals()[k] <= maxLen;
                }
                if (ok) {
                    best[0] = Math.min(best[0], hammingCost(base, d, x));
                    best[1] = Math.min(best[1], cost(base, d, x));
                }
            });
            differs += best[0] != best[1] ? 1 : 0;
            for (DNFCover.Encoding enc : DNFCover.Encoding.values()) {
                for (int variant = 0; variant < 4; variant++) {
                    DNFLearner.Config c = base.copy();
                    c.encoding = enc;
                    c.dominance = (variant & 1) == 0;
                    c.privatePositive = variant == 0;
                    c.symmetryBreaking = (variant & 2) == 0;
                    LearnedDNF r = DNFLearner.learn(d, c);
                    assertTrue(r.solved() && r.optimal(), "not solved, instance " + it);
                    assertEquals(best[0], r.objective(), "instance " + it + " enc " + enc + " variant " + variant);
                    Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
                    assertEquals(best[0], hammingCost(c, d, check), "returned DNF, instance " + it);
                }
            }
        }
        assertTrue(differs > 0, "the Hamming and 0/1 optima never differ: the test does not exercise the option");
    }

    /**
     * The parallel portfolio (one complete worker, LNS workers sharing the best bound) returns proven optima equal to
     * exhaustive enumeration, for both losses and with hard constraints, and reports the statistics of the returned
     * DNF.
     */
    @Test
    void parallelPortfolioMatchesExhaustiveEnumeration() {
        Random rnd = new Random(36);
        for (int it = 0; it < 30; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = SearchKind.GREEDY;
            c.hammingLoss = rnd.nextBoolean();
            c.maxFalsePositives = rnd.nextInt(3) == 0 ? rnd.nextInt(2) : null;
            c.threads = 2 + rnd.nextInt(3);
            c.seed = it;
            Integer maxFp = c.maxFalsePositives;
            long[] best = {Long.MAX_VALUE};
            Exhaustive.forEach(d, nbRules, x -> {
                if (maxFp == null || x.neg() <= maxFp) {
                    best[0] = Math.min(best[0], c.hammingLoss ? hammingCost(c, d, x) : cost(c, d, x));
                }
            });
            LearnedDNF r = DNFLearner.learn(d, c);
            if (best[0] == Long.MAX_VALUE) {
                assertFalse(r.solved(), "instance " + it + ": infeasible but solved");
                continue;
            }
            assertTrue(r.solved() && r.optimal(), "not solved/proven, instance " + it);
            assertEquals(best[0], r.objective(), "instance " + it + " threads " + c.threads);
            Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
            assertEquals(check.pos(), r.pos());
            assertEquals(check.neg(), r.neg());
            assertEquals(check.literals(), r.nbLiterals());
            assertEquals(best[0], c.hammingLoss ? hammingCost(c, d, check) : cost(c, d, check));
        }
    }

    /** On a real dataset the portfolio proves the same optimum as the sequential learner. */
    @Test
    void parallelPortfolioAgreesWithSequentialOnCp4im() throws java.io.IOException {
        Dataset ds = brbp.data.Loaders.cp4im(java.nio.file.Path.of("data/cp4im/vote.txt"));
        CoverData d = Vocabulary.cp4imItems(ds, true).coverData(ds, ds.allRows()).mergeDuplicates();
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 2;
        c.fnWeight = 1;
        c.fpWeight = 1;
        c.literalWeight = 2;
        c.ruleWeight = 2;
        c.timeLimitMs = 120_000;
        LearnedDNF seq = DNFLearner.learn(d, c);
        c.threads = 3;
        LearnedDNF par = DNFLearner.learn(d, c);
        assertTrue(seq.optimal() && par.optimal());
        assertEquals(seq.objective(), par.objective());
    }

    /**
     * firstBelow (the "any improving column" query of column generation) finds a DNF strictly below the bound iff
     * the optimum is below it, and otherwise proves that none exists.
     */
    @Test
    void firstBelowFindsAnImprovingSolutionIffOneExists() {
        Random rnd = new Random(37);
        int found = 0;
        int proved = 0;
        for (int it = 0; it < 80; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = SearchKind.GREEDY;
            c.hammingLoss = rnd.nextBoolean();
            long optimum = c.hammingLoss ? bruteForceHamming(d, c) : bruteForce(d, c, x -> true);
            long bound = optimum + rnd.nextInt(3) - 1; // below, at or just above the optimum
            LearnedDNF r = DNFLearner.firstBelow(d, c, bound);
            if (optimum < bound) {
                assertTrue(r.solved(), "instance " + it + ": optimum " + optimum + " < bound " + bound);
                assertTrue(r.objective() < bound, "instance " + it);
                Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
                assertEquals(r.objective(), c.hammingLoss ? hammingCost(c, d, check) : cost(c, d, check));
                found++;
            } else {
                assertFalse(r.solved(), "instance " + it + ": nothing below " + bound);
                assertTrue(r.optimal(), "instance " + it + ": absence not proved");
                proved++;
            }
        }
        assertTrue(found > 10 && proved > 10);
    }

    /** The same with the embarrassingly parallel search (EPS and EPS + LNS, 2 to 4 threads, aggressive splitting). */
    @Test
    void parallelFirstBelowFindsAnImprovingSolutionIffOneExists() {
        Random rnd = new Random(38);
        int found = 0;
        int proved = 0;
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = SearchKind.GREEDY;
            c.hammingLoss = rnd.nextBoolean();
            c.threads = 2 + rnd.nextInt(3);
            c.parallel = rnd.nextBoolean() ? DNFLearner.Parallel.EPS : DNFLearner.Parallel.EPS_LNS;
            c.epsSubproblemsPerWorker = 1 + rnd.nextInt(3);
            c.epsSplitAfterMs = 0;
            c.seed = it;
            long optimum = c.hammingLoss ? bruteForceHamming(d, c) : bruteForce(d, c, x -> true);
            long bound = optimum + rnd.nextInt(3) - 1;
            LearnedDNF r = DNFLearner.firstBelow(d, c, bound);
            String where = "instance " + it + " " + c.parallel + " threads " + c.threads;
            if (optimum < bound) {
                assertTrue(r.solved(), where + ": optimum " + optimum + " < bound " + bound);
                assertTrue(r.objective() < bound, where);
                Exhaustive.Dnf check = Exhaustive.evaluate(d, r.theta(), r.active());
                assertEquals(r.objective(), c.hammingLoss ? hammingCost(c, d, check) : cost(c, d, check), where);
                found++;
            } else {
                assertFalse(r.solved(), where + ": nothing below " + bound);
                assertTrue(r.optimal(), where + ": absence not proved");
                proved++;
            }
        }
        assertTrue(found > 5 && proved > 5);
    }

    /**
     * improvingBelow (several improving columns per pricing call): every DNF returned is below the bound, the
     * objectives decrease, nothing is returned iff the optimum is not below the bound, and an exhausted search ends
     * with the optimum.
     */
    @Test
    void improvingBelowReturnsDecreasingSolutionsBelowTheBound() {
        Random rnd = new Random(39);
        int several = 0;
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(8), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            c.search = SearchKind.GREEDY;
            long optimum = bruteForce(d, c, x -> true);
            long bound = optimum + rnd.nextInt(8) - 1;
            int max = 1 + rnd.nextInt(5);
            boolean[] exhausted = new boolean[1];
            List<LearnedDNF> found = DNFLearner.improvingBelow(d, c, bound, max, 10_000, exhausted);
            assertTrue(found.size() <= max, "instance " + it);
            assertEquals(optimum >= bound, found.isEmpty(), "instance " + it + ": optimum " + optimum + " bound " + bound);
            long previous = bound;
            for (LearnedDNF r : found) {
                assertTrue(r.objective() < previous, "instance " + it + ": not decreasing");
                assertEquals(r.objective(), cost(c, d, Exhaustive.evaluate(d, r.theta(), r.active())), "instance " + it);
                previous = r.objective();
            }
            if (exhausted[0] && !found.isEmpty()) {
                assertEquals(optimum, found.get(found.size() - 1).objective(), "instance " + it + ": exhausted");
            }
            if (found.isEmpty()) {
                assertTrue(exhausted[0], "instance " + it + ": absence not proved");
            }
            several += found.size() > 1 ? 1 : 0;
        }
        assertTrue(several > 5, "rarely more than one solution: " + several);
    }

    private static long bruteForceHamming(CoverData d, DNFLearner.Config c) {
        long[] best = {Long.MAX_VALUE};
        Exhaustive.forEach(d, c.maxRules, x -> best[0] = Math.min(best[0], hammingCost(c, d, x)));
        return best[0];
    }

    /**
     * Regression: with a single filtering pass the counts must still be instantiated when every decision variable
     * is (the learner branches on parameters and activations only). Every ablation variant reaches the optimum.
     */
    @Test
    void ablationVariantsReachTheSameOptimum() {
        Random rnd = new Random(34);
        for (int it = 0; it < 40; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(8), 1 + rnd.nextInt(3), 3);
            DNFLearner.Config base = randomConfig(rnd, nbRules);
            long expected = bruteForce(d, base, x -> true);
            for (int variant = 0; variant < 3; variant++) {
                brbp.cover.PropDNFCover.Options o = new brbp.cover.PropDNFCover.Options();
                o.envelopeRules = variant != 0;
                o.kernelRules = variant != 1;
                o.fixpoint = variant != 2;
                for (DNFCover.Encoding enc : new DNFCover.Encoding[]{DNFCover.Encoding.GLOBAL, DNFCover.Encoding.PER_RULE}) {
                    DNFLearner.Config c = base.copy();
                    c.filtering = o;
                    c.encoding = enc;
                    LearnedDNF r = DNFLearner.learn(d, c);
                    assertTrue(r.solved() && r.optimal(), "instance " + it + " variant " + variant);
                    assertEquals(expected, r.objective(), "instance " + it + " variant " + variant + " " + enc);
                }
            }
        }
    }

    @Test
    void hardConstraintsAreRespectedAndOptimal() {
        Random rnd = new Random(32);
        for (int it = 0; it < 75; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            CoverData d = randomData(rnd, 2 + rnd.nextInt(7), 1 + rnd.nextInt(3), 2);
            DNFLearner.Config c = randomConfig(rnd, nbRules);
            int kind = it % 5;
            Predicate<Exhaustive.Dnf> feasible;
            switch (kind) {
                case 0 -> {
                    c.maxFalsePositives = rnd.nextInt(d.totalNeg() + 1);
                    int b = c.maxFalsePositives;
                    feasible = x -> x.neg() <= b;
                }
                case 1 -> {
                    c.maxFalseNegatives = rnd.nextInt(d.totalPos() + 1);
                    int b = c.maxFalseNegatives;
                    feasible = x -> d.totalPos() - x.pos() <= b;
                }
                case 4 -> {
                    c.minLiteralsPerRule = 1 + rnd.nextInt(2);
                    int b = c.minLiteralsPerRule;
                    feasible = x -> {
                        for (int k = 0; k < x.active().length; k++) {
                            if (x.active()[k] && x.ruleLiterals()[k] < b) {
                                return false;
                            }
                        }
                        return true;
                    };
                }
                case 2 -> {
                    c.maxLiteralsPerRule = rnd.nextInt(3);
                    int b = c.maxLiteralsPerRule;
                    feasible = x -> {
                        for (int k = 0; k < x.active().length; k++) {
                            if (x.active()[k] && x.ruleLiterals()[k] > b) {
                                return false;
                            }
                        }
                        return true;
                    };
                }
                default -> {
                    c.maxRuleNegatives = rnd.nextInt(d.totalNeg() + 1);
                    int b = c.maxRuleNegatives;
                    feasible = x -> {
                        for (int k = 0; k < x.active().length; k++) {
                            if (x.negRule()[k] > b) {
                                return false;
                            }
                        }
                        return true;
                    };
                }
            }
            long expected = bruteForce(d, c, feasible);
            for (DNFCover.Encoding enc : DNFCover.Encoding.values()) {
                DNFLearner.Config cc = c.copy();
                cc.encoding = enc;
                LearnedDNF r = DNFLearner.learn(d, cc);
                if (expected == Long.MAX_VALUE) {
                    assertFalse(r.solved(), "found a solution of an infeasible problem, instance " + it);
                    continue;
                }
                assertTrue(r.solved() && r.optimal(), "instance " + it + " kind " + kind);
                assertEquals(expected, r.objective(), "instance " + it + " kind " + kind + " enc " + enc);
                assertTrue(feasible.test(Exhaustive.evaluate(d, r.theta(), r.active())), "returned DNF infeasible");
            }
        }
    }

    @Test
    void globalAndDecompositionAgreeOnLargerInstances() {
        Random rnd = new Random(33);
        for (int it = 0; it < 12; it++) {
            CoverData d = randomData(rnd, 20 + rnd.nextInt(20), 4 + rnd.nextInt(3), 4);
            DNFLearner.Config c = randomConfig(rnd, 2);
            c.search = SearchKind.DOMWDEG_TOP_FIRST;
            DNFLearner.Config g = c.copy();
            g.encoding = DNFCover.Encoding.GLOBAL;
            DNFLearner.Config dd = c.copy();
            dd.encoding = DNFCover.Encoding.DECOMPOSITION;
            LearnedDNF a = DNFLearner.learn(d, g);
            LearnedDNF b = DNFLearner.learn(d, dd);
            assertTrue(a.optimal() && b.optimal(), "instance " + it);
            assertEquals(a.objective(), b.objective(), "instance " + it);
        }
    }

    /** Noise-free planted target (x1 <= 30 AND c in {a,b}) OR (x2 - x3 >= 20) is recovered with relations. */
    @Test
    void recoversPlantedHybridFormula() {
        Dataset train = Synthetic.planted(300, 0.0, 7);
        Dataset test = Synthetic.planted(3000, 0.0, 8);
        Vocabulary voc = Vocabulary.attributes(train, train.allRows(), CutStrategy.boundary(), true)
                .concat(Vocabulary.relations(train, train.allRows(), new int[][]{{1, 2}}, new double[]{1},
                        CutStrategy.boundary()));
        CoverData data = voc.coverData(train, train.allRows()).mergeDuplicates();
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 2;
        c.fnWeight = 20;
        c.fpWeight = 20;
        c.timeLimitMs = 60_000;
        c.lnsFraction = 0.5;
        LearnedDNF r = DNFLearner.learn(data, c);
        assertTrue(r.solved());
        assertEquals(0, r.errors(), "noise-free data must be fitted exactly:\n" + r.describe(voc));
        assertTrue(r.nbLiterals() <= 4, "target has 4 literals, got:\n" + r.describe(voc));
        double acc = r.accuracy(voc, test, test.allRows());
        assertTrue(acc >= 0.97, "test accuracy against the planted formula " + acc + "\n" + r.describe(voc));
    }

    /** More than DNFCover.MAX_ENUMERATED thresholds: interval domains, the search must still terminate correctly. */
    @Test
    void intervalDomainsForVeryLargeThresholdSets() {
        int m = 5000;
        double[] x = new double[m];
        boolean[] y = new boolean[m];
        for (int r = 0; r < m; r++) {
            x[r] = r;
            y[r] = r <= 1234;
        }
        Dataset d = new Dataset.Builder("big", m).numeric("x", x).labels(y, "1").build();
        Vocabulary voc = Vocabulary.attributes(d, d.allRows(), CutStrategy.all(), false);
        CoverData data = voc.coverData(d, d.allRows());
        assertTrue(data.top(0) > DNFCover.MAX_ENUMERATED, "the test needs an interval domain");
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 1;
        c.timeLimitMs = 60_000;
        LearnedDNF r = DNFLearner.learn(data, c);
        assertTrue(r.solved() && r.optimal());
        assertEquals(0, r.errors());
        assertEquals("x <= 1234.5", voc.describe(r.rules().get(0)));
    }

    /** Hard precision (no false positive) on data with a single noisy negative inside the target region. */
    @Test
    void semiPerfectRegime() {
        Dataset train = Synthetic.planted(200, 0.0, 9);
        Vocabulary voc = Vocabulary.attributes(train, train.allRows(), CutStrategy.boundary(), true);
        CoverData data = voc.coverData(train, train.allRows());
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 2;
        c.maxFalsePositives = 0;
        c.timeLimitMs = 30_000;
        LearnedDNF r = DNFLearner.learn(data, c);
        assertTrue(r.solved());
        assertEquals(0, r.falsePositives());
    }
}
