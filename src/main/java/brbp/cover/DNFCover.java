package brbp.cover;

import org.chocosolver.solver.Model;
import org.chocosolver.solver.constraints.Constraint;
import org.chocosolver.solver.variables.BoolVar;
import org.chocosolver.solver.variables.IntVar;

import java.util.ArrayList;
import java.util.List;

/**
 * Factory for the {@code DNFCover} global constraint (see {@link PropDNFCover}) and for its decomposition into
 * reified Boolean constraints, which is used as a baseline and as a test oracle.
 *
 * <pre>{@code
 * DNFCover.Vars x = DNFCover.vars(model, data, 3, true, false);
 * DNFCover.global(data, x).post();                 // or DNFCover.decompose(model, data, x);
 * }</pre>
 */
public final class DNFCover {

    /** Parameter domains up to this size are enumerated (holes allowed), larger ones are intervals. */
    public static final int MAX_ENUMERATED = 4096;

    private DNFCover() {
    }

    /** How the constraint is enforced. */
    public enum Encoding {
        /** The global constraint {@link PropDNFCover}. */
        GLOBAL,
        /** Reified decomposition (one Boolean per rule and example, CP4IM-style). */
        DECOMPOSITION,
        /**
         * CoverSize-like baseline: one single-rule {@code DNFCover} per rule (reasoning on each rule's own counts)
         * and the reified decomposition of the union, linked by {@code G_q <= G}, {@code L_q <= L},
         * {@code sum_q G_q >= G}, {@code sum_q L_q >= L}. It isolates the value of reasoning on the union.
         */
        PER_RULE
    }

    /**
     * The variables of one {@code DNFCover} constraint.
     *
     * @param theta   {@code theta[q][j]}: parameter of literal {@code j} in rule {@code q}, in {@code [0, d_j]}
     * @param active  activation of each rule, or {@code null} (every rule active)
     * @param pos     gain {@code G}: positive weight covered by the DNF
     * @param neg     cost {@code L}: negative weight covered by the DNF
     * @param posRule positive weight covered by each rule, or {@code null}
     * @param negRule negative weight covered by each rule, or {@code null}
     */
    public record Vars(IntVar[][] theta, BoolVar[] active, IntVar pos, IntVar neg, IntVar[] posRule,
                       IntVar[] negRule) {

        public int nbRules() {
            return theta.length;
        }

        /** All parameter variables, rule by rule. */
        public IntVar[] flatTheta() {
            List<IntVar> l = new ArrayList<>();
            for (IntVar[] row : theta) {
                l.addAll(List.of(row));
            }
            return l.toArray(new IntVar[0]);
        }
    }

    /**
     * Creates the variables of a {@code DNFCover} constraint with full domains.
     *
     * @param nbRules        number of rules {@code K}
     * @param withActivation create one 0/1 activation variable per rule
     * @param withRuleCounts create per-rule count variables
     */
    public static Vars vars(Model model, CoverData data, int nbRules, boolean withActivation, boolean withRuleCounts) {
        int n = data.nbLiterals();
        IntVar[][] theta = new IntVar[nbRules][n];
        for (int k = 0; k < nbRules; k++) {
            for (int j = 0; j < n; j++) {
                theta[k][j] = model.intVar("theta_" + k + "_" + j, 0, data.top(j), data.top(j) > MAX_ENUMERATED);
            }
        }
        BoolVar[] active = withActivation ? model.boolVarArray("active", nbRules) : null;
        IntVar pos = model.intVar("P", 0, data.totalPos(), true);
        IntVar neg = model.intVar("N", 0, data.totalNeg(), true);
        IntVar[] posRule = null;
        IntVar[] negRule = null;
        if (withRuleCounts) {
            posRule = model.intVarArray("P_rule", nbRules, 0, data.totalPos(), true);
            negRule = model.intVarArray("N_rule", nbRules, 0, data.totalNeg(), true);
        }
        return new Vars(theta, active, pos, neg, posRule, negRule);
    }

    /** The global constraint, default filtering. */
    public static Constraint global(CoverData data, Vars x) {
        return global(data, x, null);
    }

    /** The global constraint with explicit filtering options (ablation). */
    public static Constraint global(CoverData data, Vars x, PropDNFCover.Options options) {
        return new Constraint("DNFCover",
                new PropDNFCover(data, x.theta(), x.active(), x.pos(), x.neg(), x.posRule(), x.negRule(), options));
    }

    /** Posts the constraint with the given encoding. */
    public static void post(Model model, CoverData data, Vars x, Encoding encoding) {
        post(model, data, x, encoding, null);
    }

    /** Posts the constraint with the given encoding; {@code options} only affects the propagator-based ones. */
    public static void post(Model model, CoverData data, Vars x, Encoding encoding, PropDNFCover.Options options) {
        switch (encoding) {
            case GLOBAL -> global(data, x, options).post();
            case DECOMPOSITION -> decompose(model, data, x);
            case PER_RULE -> perRule(model, data, x, options);
        }
    }

    /** The {@link Encoding#PER_RULE} baseline. */
    public static void perRule(Model model, CoverData data, Vars x, PropDNFCover.Options options) {
        decompose(model, data, x);
        int nbRules = x.nbRules();
        IntVar[] pk = new IntVar[nbRules];
        IntVar[] nk = new IntVar[nbRules];
        for (int k = 0; k < nbRules; k++) {
            pk[k] = x.posRule() != null ? x.posRule()[k] : model.intVar("P1_" + k, 0, data.totalPos(), true);
            nk[k] = x.negRule() != null ? x.negRule()[k] : model.intVar("N1_" + k, 0, data.totalNeg(), true);
            IntVar[] act = x.active() == null ? null : new IntVar[]{x.active()[k]};
            new Constraint("DNFCover1", new PropDNFCover(data, new IntVar[][]{x.theta()[k]}, act, pk[k], nk[k],
                    null, null, options)).post();
            model.arithm(pk[k], "<=", x.pos()).post();
            model.arithm(nk[k], "<=", x.neg()).post();
        }
        model.sum(pk, ">=", x.pos()).post();
        model.sum(nk, ">=", x.neg()).post();
    }

    /**
     * Posts the decomposition: for each rule {@code q} and row {@code t},
     * {@code c[q][t] <=> A[q] and (theta[q][j] >= e_j(t) for every j with e_j(t) > 0)}; then {@code covered[t] <=> OR_q c[q][t]},
     * {@code G = sum_t omega+_t*covered[t]}, {@code L = sum_t omega-_t*covered[t]} and the per-rule sums.
     * The literal "theta >= v" is a Boolean view, so the model has {@code K*|T| + |T|} Boolean variables and as many
     * reified conjunctions/disjunctions.
     */
    public static void decompose(Model model, CoverData data, Vars x) {
        int nbRules = x.nbRules();
        int m = data.nbExamples();
        int n = data.nbLiterals();
        BoolVar[][] cov = new BoolVar[nbRules][m];
        for (int k = 0; k < nbRules; k++) {
            for (int e = 0; e < m; e++) {
                List<BoolVar> lits = new ArrayList<>();
                if (x.active() != null) {
                    lits.add(x.active()[k]);
                }
                for (int j = 0; j < n; j++) {
                    int t = data.literal(j).entry(e);
                    if (t > 0) {
                        lits.add(model.isGeq(x.theta()[k][j], t));
                    }
                }
                if (lits.isEmpty()) {
                    cov[k][e] = model.boolVar(true);
                } else if (lits.size() == 1) {
                    cov[k][e] = lits.get(0);
                } else {
                    cov[k][e] = model.boolVar("c_" + k + "_" + e);
                    model.addClausesBoolAndArrayEqVar(lits.toArray(new BoolVar[0]), cov[k][e]);
                }
            }
        }
        BoolVar[] covered = new BoolVar[m];
        for (int e = 0; e < m; e++) {
            if (nbRules == 1) {
                covered[e] = cov[0][e];
            } else {
                BoolVar[] col = new BoolVar[nbRules];
                for (int k = 0; k < nbRules; k++) {
                    col[k] = cov[k][e];
                }
                covered[e] = model.boolVar("covered_" + e);
                model.addClausesBoolOrArrayEqVar(col, covered[e]);
            }
        }
        weightedSum(model, covered, data.weightsPos(), x.pos());
        weightedSum(model, covered, data.weightsNeg(), x.neg());
        for (int k = 0; k < nbRules; k++) {
            if (x.posRule() != null) {
                weightedSum(model, cov[k], data.weightsPos(), x.posRule()[k]);
            }
            if (x.negRule() != null) {
                weightedSum(model, cov[k], data.weightsNeg(), x.negRule()[k]);
            }
        }
    }

    private static void weightedSum(Model model, BoolVar[] b, int[] w, IntVar total) {
        List<BoolVar> vars = new ArrayList<>();
        List<Integer> coefs = new ArrayList<>();
        for (int e = 0; e < b.length; e++) {
            if (w[e] > 0) {
                vars.add(b[e]);
                coefs.add(w[e]);
            }
        }
        if (vars.isEmpty()) {
            model.arithm(total, "=", 0).post();
            return;
        }
        int[] c = coefs.stream().mapToInt(Integer::intValue).toArray();
        model.scalar(vars.toArray(new BoolVar[0]), c, "=", total).post();
    }
}
