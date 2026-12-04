package brbp.learn;

import org.chocosolver.solver.search.strategy.assignments.DecisionOperatorFactory;
import org.chocosolver.solver.search.strategy.decision.Decision;
import org.chocosolver.solver.search.strategy.strategy.AbstractStrategy;
import org.chocosolver.solver.variables.IntVar;

/**
 * The greedy rule-induction heuristic ({@link GreedyRuleHeuristic}) with decisions that always move a bound. For the
 * variable and the value {@code v} the heuristic selects, it branches {@code theta <= v | theta > v}, or
 * {@code theta >= v | theta < v} when {@code v} is the upper bound (so {@code theta = v} is always tried first, possibly after
 * {@code theta <= v}). With {@code theta = v | theta != v}, the refutation of an inner value only makes a hole in the domain, and
 * the kernel and the envelope of the propagators, which only see the bounds, do not tighten along a chain of
 * refutations; here every branch narrows {@code [lb, ub]}, so both do (a ternary split {@code = v | < v | > v}).
 */
final class GreedySplitStrategy extends AbstractStrategy<IntVar> {

    private final GreedyRuleHeuristic heuristic;

    GreedySplitStrategy(GreedyRuleHeuristic heuristic, IntVar... vars) {
        super(vars);
        this.heuristic = heuristic;
    }

    @Override
    public Decision<IntVar> getDecision() {
        IntVar var = heuristic.getVariable(vars);
        if (var == null || var.isInstantiated()) {
            return null;
        }
        int v = heuristic.selectValue(var);
        if (v >= var.getUB()) {
            // theta >= ub (i.e. theta = ub) | theta < ub
            return decisionPath.makeIntDecision(var, DecisionOperatorFactory.makeIntReverseSplit(), var.getUB());
        }
        // theta <= v | theta > v, with lb <= v < ub: both branches move a bound
        return decisionPath.makeIntDecision(var, DecisionOperatorFactory.makeIntSplit(), Math.max(v, var.getLB()));
    }
}
