package brbp.learn;

import brbp.cover.CoverData;
import brbp.cover.DNFCover;
import org.chocosolver.solver.Model;
import org.chocosolver.solver.search.strategy.Search;
import org.chocosolver.solver.search.strategy.assignments.DecisionOperatorFactory;
import org.chocosolver.solver.search.strategy.selectors.values.IntDomainMax;
import org.chocosolver.solver.search.strategy.selectors.values.IntDomainMiddle;
import org.chocosolver.solver.search.strategy.selectors.variables.DomOverWDeg;
import org.chocosolver.solver.search.strategy.selectors.variables.InputOrder;
import org.chocosolver.solver.search.strategy.strategy.AbstractStrategy;
import org.chocosolver.solver.variables.IntVar;

import java.util.ArrayList;
import java.util.List;

/** Branching strategies over the activation and parameter variables of a DNF model. */
public enum SearchKind {
    /** Rule by rule (activation first), literal by literal, largest value first ("unused" first). */
    RULES_TOP_FIRST,
    /** dom/wdeg variable selection, largest value first. */
    DOMWDEG_TOP_FIRST,
    /** dom/wdeg variable selection, domain bisection keeping the upper (looser) half first. */
    DOMWDEG_SPLIT,
    /** Choco's black-box default search on every variable of the model. */
    CHOCO_DEFAULT,
    /** Greedy rule induction (FOIL/CN2-like) as branching heuristic, see {@link GreedyRuleHeuristic}. */
    GREEDY,
    /** The same choices with decisions that always move a bound ({@code = v | < v | > v}), see {@link GreedySplitStrategy}. */
    GREEDY_SPLIT;

    /** Decision variables in rule order: {@code A[0], theta[0][*], A[1], theta[1][*], ...}. */
    static IntVar[] decisionVars(DNFCover.Vars x) {
        List<IntVar> l = new ArrayList<>();
        for (int k = 0; k < x.nbRules(); k++) {
            if (x.active() != null) {
                l.add(x.active()[k]);
            }
            l.addAll(List.of(x.theta()[k]));
        }
        return l.toArray(new IntVar[0]);
    }

    /**
     * Installs the strategy (with last-conflict) on the model's solver. The data and the objective weights are
     * only used by {@link #GREEDY} and {@link #GREEDY_SPLIT}.
     */
    void install(Model model, DNFCover.Vars x, long seed, CoverData data, int fnWeight, int fpWeight,
                 int literalWeight) {
        AbstractStrategy<IntVar> s = strategy(model, x, seed, data, fnWeight, fpWeight, literalWeight);
        if (s == null) {
            Search.defaultSearch(model);
            return;
        }
        model.getSolver().setSearch(Search.lastConflict(s));
    }

    /**
     * The branching strategy over {@link #decisionVars} (without last-conflict), or null for {@link #CHOCO_DEFAULT}.
     * Used by {@link #install} and by the decomposition of embarrassingly parallel search, which replays it.
     */
    AbstractStrategy<IntVar> strategy(Model model, DNFCover.Vars x, long seed, CoverData data, int fnWeight,
                                      int fpWeight, int literalWeight) {
        IntVar[] vars = decisionVars(x);
        return switch (this) {
            case GREEDY -> {
                GreedyRuleHeuristic h = new GreedyRuleHeuristic(data, x, fnWeight, fpWeight, literalWeight);
                yield Search.intVarSearch(h, h, vars);
            }
            case GREEDY_SPLIT -> new GreedySplitStrategy(
                    new GreedyRuleHeuristic(data, x, fnWeight, fpWeight, literalWeight), vars);
            case RULES_TOP_FIRST -> Search.intVarSearch(new InputOrder<>(model), new IntDomainMax(), vars);
            case DOMWDEG_TOP_FIRST -> Search.intVarSearch(new DomOverWDeg<>(vars, seed), new IntDomainMax(), vars);
            case DOMWDEG_SPLIT -> Search.intVarSearch(new DomOverWDeg<>(vars, seed), new IntDomainMiddle(false),
                    DecisionOperatorFactory.makeIntReverseSplit(), vars);
            case CHOCO_DEFAULT -> null;
        };
    }
}
