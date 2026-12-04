package brbp.cover;

import brbp.cover.BruteForce.Assignment;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.Solution;
import org.chocosolver.solver.Solver;
import org.chocosolver.solver.constraints.Constraint;
import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.variables.BoolVar;
import org.chocosolver.solver.variables.IntVar;
import org.chocosolver.util.ESat;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

/**
 * Correctness of {@link PropDNFCover}: differential tests against a brute-force oracle and against the
 * decomposition, soundness under random domains, exactness of the filtering for each one-sided count bound
 * (the stated consistency), tightness of the count bounds, and special cases.
 */
class PropDNFCoverTest {

    // ------------------------------------------------------------------ helpers

    /** Random restrictions on the count variables (null = unrestricted). */
    record Bounds(Integer posLo, Integer posHi, Integer negLo, Integer negHi,
                  Integer[] posRuleLo, Integer[] posRuleHi, Integer[] negRuleLo, Integer[] negRuleHi) {

        static Bounds none(int nbRules) {
            return new Bounds(null, null, null, null, new Integer[nbRules], new Integer[nbRules],
                    new Integer[nbRules], new Integer[nbRules]);
        }

        boolean accepts(Assignment a) {
            if (posLo != null && a.pos() < posLo || posHi != null && a.pos() > posHi) {
                return false;
            }
            if (negLo != null && a.neg() < negLo || negHi != null && a.neg() > negHi) {
                return false;
            }
            for (int k = 0; k < posRuleLo.length; k++) {
                if (posRuleLo[k] != null && a.posRule()[k] < posRuleLo[k]) {
                    return false;
                }
                if (posRuleHi[k] != null && a.posRule()[k] > posRuleHi[k]) {
                    return false;
                }
                if (negRuleLo[k] != null && a.negRule()[k] < negRuleLo[k]) {
                    return false;
                }
                if (negRuleHi[k] != null && a.negRule()[k] > negRuleHi[k]) {
                    return false;
                }
            }
            return true;
        }

        void post(Model model, DNFCover.Vars x) {
            bound(model, x.pos(), posLo, posHi);
            bound(model, x.neg(), negLo, negHi);
            for (int k = 0; k < posRuleLo.length; k++) {
                if (x.posRule() != null) {
                    bound(model, x.posRule()[k], posRuleLo[k], posRuleHi[k]);
                }
                if (x.negRule() != null) {
                    bound(model, x.negRule()[k], negRuleLo[k], negRuleHi[k]);
                }
            }
        }

        private static void bound(Model model, IntVar v, Integer lo, Integer hi) {
            if (lo != null) {
                model.arithm(v, ">=", lo).post();
            }
            if (hi != null) {
                model.arithm(v, "<=", hi).post();
            }
        }
    }

    private static Bounds randomBounds(Random rnd, CoverData d, int nbRules, boolean ruleCounts) {
        Bounds b = Bounds.none(nbRules);
        Integer posLo = rnd.nextInt(3) == 0 ? rnd.nextInt(d.totalPos() + 1) : null;
        Integer posHi = rnd.nextInt(3) == 0 ? rnd.nextInt(d.totalPos() + 1) : null;
        Integer negLo = rnd.nextInt(3) == 0 ? rnd.nextInt(d.totalNeg() + 1) : null;
        Integer negHi = rnd.nextInt(3) == 0 ? rnd.nextInt(d.totalNeg() + 1) : null;
        b = new Bounds(posLo, posHi, negLo, negHi, b.posRuleLo(), b.posRuleHi(), b.negRuleLo(), b.negRuleHi());
        if (ruleCounts) {
            for (int k = 0; k < nbRules; k++) {
                b.posRuleLo()[k] = rnd.nextInt(4) == 0 ? rnd.nextInt(d.totalPos() + 1) : null;
                b.posRuleHi()[k] = rnd.nextInt(4) == 0 ? rnd.nextInt(d.totalPos() + 1) : null;
                b.negRuleLo()[k] = rnd.nextInt(4) == 0 ? rnd.nextInt(d.totalNeg() + 1) : null;
                b.negRuleHi()[k] = rnd.nextInt(4) == 0 ? rnd.nextInt(d.totalNeg() + 1) : null;
            }
        }
        return b;
    }

    private static int[][] fullLo(CoverData d, int nbRules) {
        return new int[nbRules][d.nbLiterals()];
    }

    private static int[][] fullHi(CoverData d, int nbRules) {
        int[][] hi = new int[nbRules][d.nbLiterals()];
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < d.nbLiterals(); j++) {
                hi[k][j] = d.top(j);
            }
        }
        return hi;
    }

    private static int[] ones(int n) {
        int[] a = new int[n];
        java.util.Arrays.fill(a, 1);
        return a;
    }

    /** All solutions of a model as keys, searching every variable of the constraint. */
    private static Set<String> solveAll(Model model, DNFCover.Vars x, boolean act, boolean rc) {
        List<IntVar> vars = new ArrayList<>(List.of(x.flatTheta()));
        if (act) {
            vars.addAll(List.of(x.active()));
        }
        vars.add(x.pos());
        vars.add(x.neg());
        if (rc) {
            vars.addAll(List.of(x.posRule()));
            vars.addAll(List.of(x.negRule()));
        }
        Solver s = model.getSolver();
        s.setSearch(Search.inputOrderLBSearch(vars.toArray(new IntVar[0])));
        Set<String> keys = new HashSet<>();
        while (s.solve()) {
            Assignment a = read(x, act, rc);
            if (!keys.add(a.key(act, rc))) {
                fail("duplicate solution " + a.key(act, rc));
            }
        }
        return keys;
    }

    private static Assignment read(DNFCover.Vars x, boolean act, boolean rc) {
        int nbRules = x.nbRules();
        int[][] th = new int[nbRules][];
        int[] a = ones(nbRules);
        int[] pr = new int[nbRules];
        int[] nr = new int[nbRules];
        for (int k = 0; k < nbRules; k++) {
            th[k] = new int[x.theta()[k].length];
            for (int j = 0; j < th[k].length; j++) {
                th[k][j] = x.theta()[k][j].getValue();
            }
            if (act) {
                a[k] = x.active()[k].getValue();
            }
            if (rc) {
                pr[k] = x.posRule()[k].getValue();
                nr[k] = x.negRule()[k].getValue();
            }
        }
        return new Assignment(th, a, x.pos().getValue(), x.neg().getValue(), pr, nr);
    }

    private static Set<String> keys(List<Assignment> l, boolean act, boolean rc) {
        Set<String> s = new HashSet<>();
        for (Assignment a : l) {
            s.add(a.key(act, rc));
        }
        return s;
    }

    private static Set<Integer> domain(IntVar v) {
        Set<Integer> s = new TreeSet<>();
        for (int x = v.getLB(); x <= v.getUB(); x = v.nextValue(x)) {
            s.add(x);
        }
        return s;
    }

    // ------------------------------------------------------------------ differential tests

    @Test
    void solutionsMatchBruteForceAndDecomposition() {
        Random rnd = new Random(1);
        int checked = 0;
        for (int it = 0; it < 250; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(8);
            boolean act = rnd.nextBoolean();
            boolean rc = rnd.nextBoolean();
            CoverData d = rnd.nextInt(4) == 0 ? RandomInstances.weighted(rnd, m, n, 3, 3)
                    : RandomInstances.labelled(rnd, m, n, 3);
            Bounds b = randomBounds(rnd, d, nbRules, rc);
            List<Assignment> all = BruteForce.enumerate(d, fullLo(d, nbRules), fullHi(d, nbRules),
                    act ? new int[nbRules] : null, act ? ones(nbRules) : null);
            Set<String> expected = keys(BruteForce.filter(all, b::accepts), act, rc);

            for (DNFCover.Encoding enc : DNFCover.Encoding.values()) {
                Model model = new Model();
                DNFCover.Vars x = DNFCover.vars(model, d, nbRules, act, rc);
                DNFCover.post(model, d, x, enc);
                b.post(model, x);
                Set<String> got = solveAll(model, x, act, rc);
                assertEquals(expected, got, "encoding " + enc + " instance " + it);
            }
            checked += expected.size();
        }
        assertTrue(checked > 1000, "too few solutions exercised: " + checked);
    }

    // ------------------------------------------------------------------ consistency

    /** One of the one-sided count restrictions, used alone. */
    private record OneSided(String name, Predicate<Assignment> keep, java.util.function.BiConsumer<Model, DNFCover.Vars> post) {
    }

    private static List<OneSided> oneSided(Random rnd, CoverData d, int nbRules, boolean rc) {
        int p = rnd.nextInt(d.totalPos() + 1);
        int q = rnd.nextInt(d.totalNeg() + 1);
        int k = rnd.nextInt(nbRules);
        List<OneSided> l = new ArrayList<>();
        l.add(new OneSided("P>=" + p, a -> a.pos() >= p, (mo, x) -> mo.arithm(x.pos(), ">=", p).post()));
        l.add(new OneSided("P<=" + p, a -> a.pos() <= p, (mo, x) -> mo.arithm(x.pos(), "<=", p).post()));
        l.add(new OneSided("N>=" + q, a -> a.neg() >= q, (mo, x) -> mo.arithm(x.neg(), ">=", q).post()));
        l.add(new OneSided("N<=" + q, a -> a.neg() <= q, (mo, x) -> mo.arithm(x.neg(), "<=", q).post()));
        if (rc) {
            l.add(new OneSided("P" + k + ">=" + p, a -> a.posRule()[k] >= p,
                    (mo, x) -> mo.arithm(x.posRule()[k], ">=", p).post()));
            l.add(new OneSided("P" + k + "<=" + p, a -> a.posRule()[k] <= p,
                    (mo, x) -> mo.arithm(x.posRule()[k], "<=", p).post()));
            l.add(new OneSided("N" + k + ">=" + q, a -> a.negRule()[k] >= q,
                    (mo, x) -> mo.arithm(x.negRule()[k], ">=", q).post()));
            l.add(new OneSided("N" + k + "<=" + q, a -> a.negRule()[k] <= q,
                    (mo, x) -> mo.arithm(x.negRule()[k], "<=", q).post()));
        }
        return l;
    }

    /**
     * With a single one-sided count restriction, root propagation removes exactly the parameter and activation
     * values that have no support: domain consistency for that relaxation.
     */
    @Test
    void rootFilteringIsExactForEachOneSidedCountBound() {
        Random rnd = new Random(2);
        int pruned = 0;
        for (int it = 0; it < 200; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(9);
            boolean act = rnd.nextBoolean();
            boolean rc = rnd.nextBoolean();
            CoverData d = rnd.nextInt(4) == 0 ? RandomInstances.weighted(rnd, m, n, 3, 3)
                    : RandomInstances.labelled(rnd, m, n, 3);
            List<Assignment> all = BruteForce.enumerate(d, fullLo(d, nbRules), fullHi(d, nbRules),
                    act ? new int[nbRules] : null, act ? ones(nbRules) : null);
            for (OneSided c : oneSided(rnd, d, nbRules, rc)) {
                List<Assignment> sup = BruteForce.filter(all, c.keep());
                Model model = new Model();
                DNFCover.Vars x = DNFCover.vars(model, d, nbRules, act, rc);
                DNFCover.global(d, x).post();
                c.post().accept(model, x);
                try {
                    model.getSolver().propagate();
                } catch (ContradictionException ex) {
                    assertTrue(sup.isEmpty(), "failure with supports, " + c.name() + " instance " + it);
                    continue;
                }
                assertFalse(sup.isEmpty(), "no failure without support, " + c.name() + " instance " + it);
                for (int k = 0; k < nbRules; k++) {
                    for (int j = 0; j < n; j++) {
                        Set<Integer> expected = new TreeSet<>();
                        final int kk = k;
                        final int jj = j;
                        sup.forEach(a -> expected.add(a.theta()[kk][jj]));
                        assertEquals(expected, domain(x.theta()[k][j]),
                                "theta[" + k + "][" + j + "] with " + c.name() + " instance " + it);
                        pruned += d.top(j) + 1 - expected.size();
                    }
                    if (act) {
                        Set<Integer> expected = new TreeSet<>();
                        final int kk = k;
                        sup.forEach(a -> expected.add(a.active()[kk]));
                        assertEquals(expected, domain(x.active()[k]), "active[" + k + "] with " + c.name());
                    }
                }
            }
        }
        assertTrue(pruned > 200, "the test barely exercised pruning: " + pruned);
    }

    /**
     * With several count restrictions at once, every value left by the fixpoint has a support for each one-sided
     * restriction taken separately, within the propagated domains.
     */
    @Test
    void everyRemainingValueHasASupportForEachOneSidedBound() {
        Random rnd = new Random(3);
        for (int it = 0; it < 200; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(9);
            boolean act = rnd.nextBoolean();
            boolean rc = rnd.nextBoolean();
            CoverData d = RandomInstances.labelled(rnd, m, n, 3);
            Bounds b = randomBounds(rnd, d, nbRules, rc);
            Model model = new Model();
            DNFCover.Vars x = DNFCover.vars(model, d, nbRules, act, rc);
            DNFCover.global(d, x).post();
            b.post(model, x);
            try {
                model.getSolver().propagate();
            } catch (ContradictionException ex) {
                continue; // soundness of failures is covered by the other tests
            }
            int[][] lo = new int[nbRules][n];
            int[][] hi = new int[nbRules][n];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    lo[k][j] = x.theta()[k][j].getLB();
                    hi[k][j] = x.theta()[k][j].getUB();
                }
            }
            int[] alo = act ? new int[nbRules] : null;
            int[] ahi = act ? new int[nbRules] : null;
            if (act) {
                for (int k = 0; k < nbRules; k++) {
                    alo[k] = x.active()[k].getLB();
                    ahi[k] = x.active()[k].getUB();
                }
            }
            List<Assignment> all = BruteForce.enumerate(d, lo, hi, alo, ahi);
            List<Predicate<Assignment>> sides = new ArrayList<>();
            int pl = x.pos().getLB();
            int pu = x.pos().getUB();
            int nl = x.neg().getLB();
            int nu = x.neg().getUB();
            sides.add(a -> a.pos() >= pl);
            sides.add(a -> a.pos() <= pu);
            sides.add(a -> a.neg() >= nl);
            sides.add(a -> a.neg() <= nu);
            if (rc) {
                for (int k = 0; k < nbRules; k++) {
                    final int kk = k;
                    int a1 = x.posRule()[k].getLB();
                    int a2 = x.posRule()[k].getUB();
                    int a3 = x.negRule()[k].getLB();
                    int a4 = x.negRule()[k].getUB();
                    sides.add(a -> a.posRule()[kk] >= a1);
                    sides.add(a -> a.posRule()[kk] <= a2);
                    sides.add(a -> a.negRule()[kk] >= a3);
                    sides.add(a -> a.negRule()[kk] <= a4);
                }
            }
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    for (int v : domain(x.theta()[k][j])) {
                        for (int s = 0; s < sides.size(); s++) {
                            final int kk = k;
                            final int jj = j;
                            Predicate<Assignment> side = sides.get(s);
                            boolean supported = all.stream().anyMatch(a -> a.theta()[kk][jj] == v && side.test(a));
                            assertTrue(supported, "theta[" + k + "][" + j + "]=" + v + " has no support for side " + s
                                    + " instance " + it);
                        }
                    }
                }
            }
        }
    }

    /** Without count restrictions, the bounds of every count variable are its exact min and max. */
    @Test
    void countBoundsAreExactMinAndMax() {
        Random rnd = new Random(4);
        for (int it = 0; it < 200; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(10);
            boolean act = rnd.nextBoolean();
            CoverData d = RandomInstances.weighted(rnd, m, n, 3, 4);
            Model model = new Model();
            DNFCover.Vars x = DNFCover.vars(model, d, nbRules, act, true);
            DNFCover.global(d, x).post();
            // random restrictions of the parameters only
            int[][] lo = new int[nbRules][n];
            int[][] hi = new int[nbRules][n];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    int a = rnd.nextInt(d.top(j) + 1);
                    int b = rnd.nextInt(d.top(j) + 1);
                    lo[k][j] = Math.min(a, b);
                    hi[k][j] = Math.max(a, b);
                    model.arithm(x.theta()[k][j], ">=", lo[k][j]).post();
                    model.arithm(x.theta()[k][j], "<=", hi[k][j]).post();
                }
            }
            try {
                model.getSolver().propagate();
            } catch (ContradictionException ex) {
                fail("no count restriction, yet failure");
            }
            List<Assignment> all = BruteForce.enumerate(d, lo, hi, act ? new int[nbRules] : null, act ? ones(nbRules) : null);
            assertEquals(all.stream().mapToInt(Assignment::pos).min().orElseThrow(), x.pos().getLB());
            assertEquals(all.stream().mapToInt(Assignment::pos).max().orElseThrow(), x.pos().getUB());
            assertEquals(all.stream().mapToInt(Assignment::neg).min().orElseThrow(), x.neg().getLB());
            assertEquals(all.stream().mapToInt(Assignment::neg).max().orElseThrow(), x.neg().getUB());
            for (int k = 0; k < nbRules; k++) {
                final int kk = k;
                assertEquals(all.stream().mapToInt(a -> a.posRule()[kk]).min().orElseThrow(), x.posRule()[k].getLB());
                assertEquals(all.stream().mapToInt(a -> a.posRule()[kk]).max().orElseThrow(), x.posRule()[k].getUB());
                assertEquals(all.stream().mapToInt(a -> a.negRule()[kk]).min().orElseThrow(), x.negRule()[k].getLB());
                assertEquals(all.stream().mapToInt(a -> a.negRule()[kk]).max().orElseThrow(), x.negRule()[k].getUB());
            }
        }
    }

    /** Random domains and count bounds: propagation never removes a value that belongs to a solution. */
    @Test
    void propagationIsSoundUnderRandomDomains() {
        Random rnd = new Random(5);
        for (int it = 0; it < 300; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(10);
            boolean act = rnd.nextBoolean();
            boolean rc = rnd.nextBoolean();
            CoverData d = rnd.nextBoolean() ? RandomInstances.weighted(rnd, m, n, 3, 3)
                    : RandomInstances.labelled(rnd, m, n, 4);
            Bounds b = randomBounds(rnd, d, nbRules, rc);
            int[][] lo = new int[nbRules][n];
            int[][] hi = new int[nbRules][n];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    int a = rnd.nextInt(d.top(j) + 1);
                    int c = rnd.nextInt(d.top(j) + 1);
                    lo[k][j] = rnd.nextBoolean() ? 0 : Math.min(a, c);
                    hi[k][j] = rnd.nextBoolean() ? d.top(j) : Math.max(a, c);
                }
            }
            List<Assignment> sols = BruteForce.filter(BruteForce.enumerate(d, lo, hi,
                    act ? new int[nbRules] : null, act ? ones(nbRules) : null), b::accepts);
            Model model = new Model();
            DNFCover.Vars x = DNFCover.vars(model, d, nbRules, act, rc);
            DNFCover.global(d, x).post();
            b.post(model, x);
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    model.arithm(x.theta()[k][j], ">=", lo[k][j]).post();
                    model.arithm(x.theta()[k][j], "<=", hi[k][j]).post();
                }
            }
            try {
                model.getSolver().propagate();
            } catch (ContradictionException ex) {
                assertTrue(sols.isEmpty(), "failure although a solution exists, instance " + it);
                continue;
            }
            for (Assignment a : sols) {
                for (int k = 0; k < nbRules; k++) {
                    for (int j = 0; j < n; j++) {
                        assertTrue(x.theta()[k][j].contains(a.theta()[k][j]), "lost a solution value, instance " + it);
                    }
                    if (act) {
                        assertTrue(x.active()[k].contains(a.active()[k]));
                    }
                }
                assertTrue(x.pos().contains(a.pos()) && x.neg().contains(a.neg()));
            }
        }
    }

    // ------------------------------------------------------------------ special cases

    /** K = 1, binary items, every example positive: P is the itemset frequency, as in CoverSize. */
    @Test
    void coverSizeSpecialCaseOnPasquierContext() {
        int[][] transactions = {{1, 3, 4}, {2, 3, 5}, {1, 2, 3, 5}, {2, 5}, {1, 2, 3, 5}};
        MonotoneLiteral[] items = new MonotoneLiteral[5];
        for (int i = 1; i <= 5; i++) {
            boolean[] present = new boolean[transactions.length];
            for (int t = 0; t < transactions.length; t++) {
                for (int it : transactions[t]) {
                    present[t] |= it == i;
                }
            }
            items[i - 1] = MonotoneLiteral.item("i" + i, present);
        }
        boolean[] allPositive = {true, true, true, true, true};
        CoverData d = CoverData.ofLabels(items, allPositive);
        // every itemset: fix theta (0 = item selected, 1 = not selected) and read P
        for (int mask = 0; mask < 32; mask++) {
            Model model = new Model();
            DNFCover.Vars x = DNFCover.vars(model, d, 1, false, false);
            DNFCover.global(d, x).post();
            int expected = 0;
            for (int[] t : transactions) {
                boolean ok = true;
                for (int i = 1; i <= 5; i++) {
                    if ((mask >> (i - 1) & 1) == 1) {
                        boolean has = false;
                        for (int it : t) {
                            has |= it == i;
                        }
                        ok &= has;
                    }
                }
                expected += ok ? 1 : 0;
            }
            for (int i = 0; i < 5; i++) {
                model.arithm(x.theta()[0][i], "=", (mask >> i & 1) == 1 ? 0 : 1).post();
            }
            Solution s = model.getSolver().findSolution();
            assertEquals(expected, s.getIntVal(x.pos()), "frequency of itemset mask " + mask);
            assertEquals(0, s.getIntVal(x.neg()));
        }
        // frequency >= 3 with item 1 selected: CoverSize's rule R3 removes item 4 (freq({1,4}) = 1)
        Model model = new Model();
        DNFCover.Vars x = DNFCover.vars(model, d, 1, false, false);
        DNFCover.global(d, x).post();
        model.arithm(x.pos(), ">=", 3).post();
        model.arithm(x.theta()[0][0], "=", 0).post();
        try {
            model.getSolver().propagate();
        } catch (ContradictionException e) {
            fail(e);
        }
        assertTrue(x.theta()[0][3].isInstantiatedTo(1), "item 4 must be excluded");
        assertEquals(3, x.pos().getUB(), "freq({1}) = 3");
    }

    @Test
    void inactiveRuleCoversNothingAndEmptyRuleCoversEverything() throws ContradictionException {
        Random rnd = new Random(6);
        CoverData d = RandomInstances.labelled(rnd, 12, 3, 3);
        Model model = new Model();
        DNFCover.Vars x = DNFCover.vars(model, d, 2, true, true);
        DNFCover.global(d, x).post();
        model.arithm(x.active()[0], "=", 0).post();
        model.arithm(x.active()[1], "=", 1).post();
        for (int j = 0; j < 3; j++) {
            model.arithm(x.theta()[1][j], "=", d.top(j)).post();
        }
        model.getSolver().propagate();
        assertTrue(x.posRule()[0].isInstantiatedTo(0) && x.negRule()[0].isInstantiatedTo(0));
        assertTrue(x.pos().isInstantiatedTo(d.totalPos()) && x.neg().isInstantiatedTo(d.totalNeg()));
    }

    /** Integer weights give the same solutions as duplicating the examples; merging duplicates changes nothing. */
    @Test
    void weightsAndDuplicateMergingPreserveSolutions() {
        Random rnd = new Random(7);
        for (int it = 0; it < 60; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(10);
            // few distinct entry values so that duplicates appear
            CoverData d = RandomInstances.labelled(rnd, m, n, 1);
            CoverData merged = d.mergeDuplicates();
            assertTrue(merged.nbExamples() <= d.nbExamples());
            assertEquals(d.totalPos(), merged.totalPos());
            assertEquals(d.totalNeg(), merged.totalNeg());
            Set<String> a = allSolutions(d, nbRules);
            Set<String> b = allSolutions(merged, nbRules);
            assertEquals(a, b, "instance " + it);
        }
    }

    private static Set<String> allSolutions(CoverData d, int nbRules) {
        Model model = new Model();
        DNFCover.Vars x = DNFCover.vars(model, d, nbRules, true, true);
        DNFCover.global(d, x).post();
        return solveAll(model, x, true, true);
    }

    @Test
    void entailment() throws ContradictionException {
        Random rnd = new Random(8);
        CoverData d = RandomInstances.labelled(rnd, 10, 2, 3);
        int[][] theta = {{1, 0}};
        Assignment a = BruteForce.evaluate(d, theta, new int[]{1});
        Model model = new Model();
        DNFCover.Vars x = DNFCover.vars(model, d, 1, true, true);
        Constraint c = DNFCover.global(d, x);
        c.post();
        assertEquals(ESat.UNDEFINED, c.isSatisfied());
        model.arithm(x.theta()[0][0], "=", 1).post();
        model.arithm(x.theta()[0][1], "=", 0).post();
        model.arithm(x.active()[0], "=", 1).post();
        model.getSolver().propagate();
        assertTrue(x.pos().isInstantiatedTo(a.pos()) && x.neg().isInstantiatedTo(a.neg()));
        assertEquals(ESat.TRUE, c.isSatisfied());
        // a model where the counts cannot match: the propagator detects it
        Model m2 = new Model();
        DNFCover.Vars y = DNFCover.vars(m2, d, 1, true, false);
        DNFCover.global(d, y).post();
        m2.arithm(y.theta()[0][0], "=", 1).post();
        m2.arithm(y.theta()[0][1], "=", 0).post();
        m2.arithm(y.active()[0], "=", 1).post();
        m2.arithm(y.pos(), "!=", a.pos()).post();
        assertThrows(ContradictionException.class, () -> m2.getSolver().propagate());
    }

    /** Disabling rule families weakens filtering but never loses solutions. */
    @Test
    void ablationOptionsRemainSound() {
        Random rnd = new Random(9);
        for (int it = 0; it < 80; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            int m = 1 + rnd.nextInt(8);
            CoverData d = RandomInstances.labelled(rnd, m, n, 3);
            Bounds b = randomBounds(rnd, d, nbRules, true);
            List<Assignment> all = BruteForce.enumerate(d, fullLo(d, nbRules), fullHi(d, nbRules),
                    new int[nbRules], ones(nbRules));
            Set<String> expected = keys(BruteForce.filter(all, b::accepts), true, true);
            for (int variant = 0; variant < 3; variant++) {
                PropDNFCover.Options o = new PropDNFCover.Options();
                o.envelopeRules = variant != 0;
                o.kernelRules = variant != 1;
                o.fixpoint = variant != 2;
                Model model = new Model();
                DNFCover.Vars x = DNFCover.vars(model, d, nbRules, true, true);
                DNFCover.global(d, x, o).post();
                b.post(model, x);
                assertEquals(expected, solveAll(model, x, true, true), "variant " + variant + " instance " + it);
            }
        }
    }

    /**
     * At search nodes (random parameter domains) the global constraint prunes at least as much as the decomposition
     * and as the per-rule baseline on the parameter and activation domains, and strictly more on some instances.
     * (At the root with K >= 2 the union reasoning is void: the other rules' envelopes cover every example.)
     */
    @Test
    void globalRootPruningIsAtLeastAsStrongAsTheBaselines() {
        Random rnd = new Random(10);
        DNFCover.Encoding[] encs = DNFCover.Encoding.values();
        int[] strictlyStronger = new int[encs.length];
        for (int it = 0; it < 400; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            int n = 1 + rnd.nextInt(3);
            int m = 2 + rnd.nextInt(10);
            CoverData d = RandomInstances.labelled(rnd, m, n, 3);
            int p = rnd.nextInt(d.totalPos() + 1);
            int q = rnd.nextInt(d.totalNeg() + 1);
            int[][] lo = new int[nbRules][n];
            int[][] hi = new int[nbRules][n];
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    int a = rnd.nextInt(d.top(j) + 1);
                    int b = rnd.nextInt(d.top(j) + 1);
                    lo[k][j] = rnd.nextBoolean() ? 0 : Math.min(a, b);
                    hi[k][j] = rnd.nextBoolean() ? d.top(j) : Math.max(a, b);
                }
            }
            long[] sizes = new long[encs.length];
            boolean[] failed = new boolean[encs.length];
            for (DNFCover.Encoding enc : encs) {
                Model model = new Model();
                DNFCover.Vars x = DNFCover.vars(model, d, nbRules, true, false);
                DNFCover.post(model, d, x, enc);
                model.arithm(x.pos(), ">=", p).post();
                model.arithm(x.neg(), "<=", q).post();
                for (int k = 0; k < nbRules; k++) {
                    for (int j = 0; j < n; j++) {
                        model.arithm(x.theta()[k][j], ">=", lo[k][j]).post();
                        model.arithm(x.theta()[k][j], "<=", hi[k][j]).post();
                    }
                }
                try {
                    model.getSolver().propagate();
                    long s = 0;
                    for (IntVar v : x.flatTheta()) {
                        s += v.getDomainSize();
                    }
                    for (BoolVar v : x.active()) {
                        s += v.getDomainSize();
                    }
                    sizes[enc.ordinal()] = s;
                } catch (ContradictionException e) {
                    failed[enc.ordinal()] = true;
                }
            }
            int g = DNFCover.Encoding.GLOBAL.ordinal();
            for (DNFCover.Encoding enc : encs) {
                int o = enc.ordinal();
                if (o == g) {
                    continue;
                }
                if (failed[o]) {
                    assertTrue(failed[g], enc + " fails but not the global constraint, instance " + it);
                } else if (failed[g]) {
                    strictlyStronger[o]++;
                } else {
                    assertTrue(sizes[g] <= sizes[o], "global keeps more values than " + enc + ", instance " + it);
                    if (sizes[g] < sizes[o]) {
                        strictlyStronger[o]++;
                    }
                }
            }
        }
        assertNotEquals(0, strictlyStronger[DNFCover.Encoding.DECOMPOSITION.ordinal()]);
        assertNotEquals(0, strictlyStronger[DNFCover.Encoding.PER_RULE.ordinal()]);
    }
}
