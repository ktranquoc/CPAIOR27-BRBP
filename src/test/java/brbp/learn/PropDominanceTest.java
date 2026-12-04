package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.DNFCover;
import brbp.cover.MonotoneLiteral;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.constraints.Constraint;
import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.variables.IntVar;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * {@link PropDominance}: (i) the filtering never removes an assignment that satisfies condition (D);
 * (ii) the raising argument: every DNF can be transformed into one satisfying (D) that is at least as good for
 * every monotone objective; (iii) hand-made examples.
 */
class PropDominanceTest {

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

    /** Canonical form used by the learner: inactive rules have every literal unused. */
    private static boolean canonical(CoverData d, Exhaustive.Dnf x) {
        for (int k = 0; k < x.active().length; k++) {
            if (!x.active()[k]) {
                for (int j = 0; j < d.nbLiterals(); j++) {
                    if (x.theta()[k][j] != d.top(j)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    @Test
    void filteringKeepsEveryAssignmentSatisfyingTheCondition() {
        Random rnd = new Random(41);
        for (int it = 0; it < 150; it++) {
            int nbRules = 1 + rnd.nextInt(2);
            int n = 1 + rnd.nextInt(3);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(8), n, 3);
            boolean ruleLevel = rnd.nextBoolean();
            boolean privatePositive = rnd.nextBoolean();
            // random restrictions of the domains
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
            int[] alo = new int[nbRules];
            int[] ahi = new int[nbRules];
            for (int k = 0; k < nbRules; k++) {
                alo[k] = rnd.nextInt(4) == 0 ? 1 : 0;
                ahi[k] = rnd.nextInt(4) == 0 ? alo[k] : 1;
            }
            List<Exhaustive.Dnf> keep = new ArrayList<>();
            Exhaustive.forEach(d, nbRules, x -> {
                for (int k = 0; k < nbRules; k++) {
                    int a = x.active()[k] ? 1 : 0;
                    if (a < alo[k] || a > ahi[k]) {
                        return;
                    }
                    for (int j = 0; j < n; j++) {
                        if (x.theta()[k][j] < lo[k][j] || x.theta()[k][j] > hi[k][j]) {
                            return;
                        }
                    }
                }
                if (canonical(d, x) && PropDominance.satisfied(d, x.theta(), x.active(), ruleLevel, privatePositive)) {
                    keep.add(x);
                }
            });
            Model model = new Model();
            DNFCover.Vars v = DNFCover.vars(model, d, nbRules, true, false);
            new Constraint("Dominance", new PropDominance(d, v.theta(), v.active(), ruleLevel, privatePositive)).post();
            for (int k = 0; k < nbRules; k++) {
                for (int j = 0; j < n; j++) {
                    model.arithm(v.theta()[k][j], ">=", lo[k][j]).post();
                    model.arithm(v.theta()[k][j], "<=", hi[k][j]).post();
                    // canonical form: used => active
                    model.addClausesBoolLe(model.isLeq(v.theta()[k][j], d.top(j) - 1), v.active()[k]);
                }
                model.arithm(v.active()[k], ">=", alo[k]).post();
                model.arithm(v.active()[k], "<=", ahi[k]).post();
            }
            try {
                model.getSolver().propagate();
            } catch (ContradictionException e) {
                assertTrue(keep.isEmpty(), "failure although an assignment satisfies the rules, instance " + it);
                continue;
            }
            for (Exhaustive.Dnf x : keep) {
                for (int k = 0; k < nbRules; k++) {
                    for (int j = 0; j < n; j++) {
                        IntVar t = v.theta()[k][j];
                        assertTrue(t.contains(x.theta()[k][j]), "removed a value of an assignment satisfying (D), instance " + it);
                    }
                }
            }
        }
    }

    /**
     * The raising argument behind (D): repeatedly raising a violating parameter by one reaches an assignment that
     * satisfies (D), never loses covered positives, never adds covered negatives (DNF level), never adds literals.
     */
    @Test
    void raisingReachesAnAssignmentSatisfyingTheConditionWithoutDegradingAnything() {
        Random rnd = new Random(42);
        for (int it = 0; it < 400; it++) {
            int nbRules = 1 + rnd.nextInt(3);
            int n = 1 + rnd.nextInt(4);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(12), n, 4);
            boolean ruleLevel = rnd.nextBoolean();
            int[][] theta = new int[nbRules][n];
            boolean[] active = new boolean[nbRules];
            for (int k = 0; k < nbRules; k++) {
                active[k] = rnd.nextInt(4) != 0;
                for (int j = 0; j < n; j++) {
                    theta[k][j] = active[k] ? rnd.nextInt(d.top(j) + 1) : d.top(j);
                }
            }
            Exhaustive.Dnf start = Exhaustive.evaluate(d, theta, active);
            int guard = 0;
            boolean progress = true;
            while (progress) {
                progress = false;
                for (int k = 0; k < nbRules && !progress; k++) {
                    for (int j = 0; j < n && !progress; j++) {
                        if (!active[k] || theta[k][j] >= d.top(j)) {
                            continue;
                        }
                        if (!conditionHolds(d, theta, active, k, j, ruleLevel)) {
                            theta[k][j]++;
                            progress = true;
                        }
                    }
                }
                assertTrue(++guard < 10_000);
            }
            assertTrue(PropDominance.satisfied(d, theta, active, ruleLevel));
            Exhaustive.Dnf end = Exhaustive.evaluate(d, theta, active);
            assertTrue(end.pos() >= start.pos(), "lost positives, instance " + it);
            assertTrue(end.neg() <= start.neg(), "gained negatives, instance " + it);
            assertTrue(end.literals() <= start.literals(), "gained literals, instance " + it);
            if (ruleLevel) {
                for (int k = 0; k < nbRules; k++) {
                    assertTrue(end.negRule()[k] <= start.negRule()[k], "rule-level raise added a negative to a rule");
                    assertTrue(end.posRule()[k] >= start.posRule()[k]);
                }
            }
        }
    }

    /**
     * Raising (D) and removing rules without a private positive (R), in any order, reaches an assignment satisfying
     * both without losing positives or adding negatives, literals or rules.
     */
    @Test
    void raisingAndRemovingRedundantRulesNeverDegrades() {
        Random rnd = new Random(43);
        for (int it = 0; it < 400; it++) {
            int nbRules = 1 + rnd.nextInt(4);
            int n = 1 + rnd.nextInt(4);
            CoverData d = randomData(rnd, 1 + rnd.nextInt(12), n, 4);
            int[][] theta = new int[nbRules][n];
            boolean[] active = new boolean[nbRules];
            for (int k = 0; k < nbRules; k++) {
                active[k] = rnd.nextInt(4) != 0;
                for (int j = 0; j < n; j++) {
                    theta[k][j] = active[k] ? rnd.nextInt(d.top(j) + 1) : d.top(j);
                }
            }
            Exhaustive.Dnf start = Exhaustive.evaluate(d, theta, active);
            boolean progress = true;
            int guard = 0;
            while (progress) {
                progress = false;
                for (int k = 0; k < nbRules && !progress; k++) {
                    if (!active[k]) {
                        continue;
                    }
                    if (!hasPrivatePositive(d, theta, active, k)) {
                        active[k] = false;
                        for (int j = 0; j < n; j++) {
                            theta[k][j] = d.top(j);
                        }
                        progress = true;
                        continue;
                    }
                    for (int j = 0; j < n && !progress; j++) {
                        if (theta[k][j] < d.top(j) && !conditionHolds(d, theta, active, k, j, false)) {
                            theta[k][j]++;
                            progress = true;
                        }
                    }
                }
                assertTrue(++guard < 10_000);
            }
            assertTrue(PropDominance.satisfied(d, theta, active, false, true));
            Exhaustive.Dnf end = Exhaustive.evaluate(d, theta, active);
            assertTrue(end.pos() >= start.pos(), "lost positives, instance " + it);
            assertTrue(end.neg() <= start.neg(), "gained negatives, instance " + it);
            assertTrue(end.literals() <= start.literals(), "gained literals, instance " + it);
            assertTrue(end.rules() <= start.rules(), "gained rules, instance " + it);
        }
    }

    private static boolean hasPrivatePositive(CoverData d, int[][] theta, boolean[] active, int k) {
        for (int e = 0; e < d.nbExamples(); e++) {
            if (d.weightPos(e) == 0 || !covers(d, theta[k], e)) {
                continue;
            }
            boolean other = false;
            for (int k2 = 0; k2 < theta.length && !other; k2++) {
                other = k2 != k && active[k2] && covers(d, theta[k2], e);
            }
            if (!other) {
                return true;
            }
        }
        return false;
    }

    private static boolean covers(CoverData d, int[] rule, int e) {
        for (int j = 0; j < d.nbLiterals(); j++) {
            if (d.literal(j).entry(e) > rule[j]) {
                return false;
            }
        }
        return true;
    }

    /** (D) for one literal, evaluated directly. */
    private static boolean conditionHolds(CoverData d, int[][] theta, boolean[] active, int k, int j, boolean ruleLevel) {
        int v = theta[k][j];
        for (int e = 0; e < d.nbExamples(); e++) {
            if (d.weightNeg(e) == 0 || d.literal(j).entry(e) != v + 1) {
                continue;
            }
            boolean rest = true;
            for (int j2 = 0; j2 < d.nbLiterals() && rest; j2++) {
                rest = j2 == j || d.literal(j2).entry(e) <= theta[k][j2];
            }
            if (!rest) {
                continue;
            }
            boolean other = false;
            for (int k2 = 0; k2 < theta.length && !ruleLevel && !other; k2++) {
                if (k2 == k || !active[k2]) {
                    continue;
                }
                boolean c = true;
                for (int j2 = 0; j2 < d.nbLiterals() && c; j2++) {
                    c = d.literal(j2).entry(e) <= theta[k2][j2];
                }
                other = c;
            }
            if (!other) {
                return true;
            }
        }
        return false;
    }

    /** x <= 1 (cuts 0..2) where the only negative sits at x = 3: thresholds 0 and 1 are dominated by 2. */
    @Test
    void thresholdsBelowTheFirstNegativeAreDominated() throws ContradictionException {
        double[] x = {0, 1, 2, 3};
        boolean[] positive = {true, true, true, false};
        MonotoneLiteral l = MonotoneLiteral.leq("x", x, new double[]{0.5, 1.5, 2.5});
        CoverData d = CoverData.ofLabels(new MonotoneLiteral[]{l}, positive);
        Model model = new Model();
        DNFCover.Vars v = DNFCover.vars(model, d, 1, true, false);
        new Constraint("Dominance", new PropDominance(d, v.theta(), v.active(), false)).post();
        model.getSolver().propagate();
        IntVar t = v.theta()[0][0];
        assertFalse(t.contains(0));
        assertFalse(t.contains(1));
        assertTrue(t.contains(2), "x <= 2.5 excludes the negative at 3");
        assertTrue(t.contains(3), "unused");
    }
}
