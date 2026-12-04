package brbp.learn;

import org.chocosolver.solver.exception.ContradictionException;
import org.chocosolver.solver.search.loop.lns.neighbors.IntNeighbor;
import org.chocosolver.solver.variables.IntVar;

import java.util.Random;

/**
 * LNS neighbourhood for DNF learning: every rule of the incumbent is frozen except one (sometimes two) rules,
 * chosen at random, which are re-optimised from scratch. With {@code DNFCover} a single free rule is a cheap
 * subproblem, so each move is an (almost) exact block-coordinate step. Occasionally, instead, a random fraction
 * of all decision variables is relaxed to diversify.
 *
 * <p>The decision variables must be laid out rule by rule, {@code perRule} variables per rule (see
 * {@link SearchKind#decisionVars}).
 */
final class RuleNeighborhood extends IntNeighbor {

    private final int nbRules;
    private final int perRule;
    private final Random rnd;
    private final boolean[] relaxed;

    RuleNeighborhood(IntVar[] vars, int nbRules, long seed) {
        super(vars);
        if (vars.length % nbRules != 0) {
            throw new IllegalArgumentException("variables must be laid out rule by rule");
        }
        this.nbRules = nbRules;
        this.perRule = vars.length / nbRules;
        this.rnd = new Random(seed);
        this.relaxed = new boolean[vars.length];
    }

    @Override
    public void fixSomeVariables() throws ContradictionException {
        java.util.Arrays.fill(relaxed, false);
        if (rnd.nextInt(5) == 0) {
            for (int i = 0; i < variables.length; i++) {
                relaxed[i] = rnd.nextInt(10) < 3;
            }
        } else {
            int r1 = rnd.nextInt(nbRules);
            relaxRule(r1);
            if (nbRules > 1 && rnd.nextInt(3) == 0) {
                int r2 = rnd.nextInt(nbRules - 1);
                relaxRule(r2 >= r1 ? r2 + 1 : r2);
            }
        }
        for (int i = 0; i < variables.length; i++) {
            if (!relaxed[i]) {
                freeze(i);
            }
        }
    }

    private void relaxRule(int r) {
        for (int i = r * perRule; i < (r + 1) * perRule; i++) {
            relaxed[i] = true;
        }
    }
}
