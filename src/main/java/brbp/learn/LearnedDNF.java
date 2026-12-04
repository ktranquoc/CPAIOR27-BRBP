package brbp.learn;

import brbp.cover.CoverData;
import brbp.data.Dataset;
import brbp.data.Vocabulary;

import java.util.ArrayList;
import java.util.List;

/**
 * A DNF returned by {@link DNFLearner}, with its training statistics and the search
 * statistics of the run that produced it.
 *
 * @param theta     parameters of every rule slot ({@code theta[q][j]}, {@code d_j} = literal unused)
 * @param active    which rule slots are part of the DNF
 * @param pos       positive weight covered on the training data
 * @param neg       negative weight covered on the training data
 * @param totalPos  total positive weight of the training data
 * @param totalNeg  total negative weight of the training data
 * @param nbLiterals number of literals over the active rules
 * @param objective objective value (meaning depends on the caller; {@link Long#MIN_VALUE} if none)
 * @param solved    whether at least one solution was found
 * @param optimal   whether optimality was proven (search completed)
 * @param timeSec   solving time in seconds
 * @param nodes     search nodes
 * @param fails     search failures
 * @param solutions number of improving solutions found
 */
public record LearnedDNF(int[][] theta, boolean[] active, int pos, int neg, int totalPos, int totalNeg,
                         int nbLiterals, long objective, boolean solved, boolean optimal, double timeSec,
                         long nodes, long fails, long solutions) {

    public int falsePositives() {
        return neg;
    }

    public int falseNegatives() {
        return totalPos - pos;
    }

    public int errors() {
        return falsePositives() + falseNegatives();
    }

    public int nbRules() {
        int r = 0;
        for (boolean a : active) {
            r += a ? 1 : 0;
        }
        return r;
    }

    /** Parameters of the active rules. */
    public List<int[]> rules() {
        List<int[]> l = new ArrayList<>();
        for (int k = 0; k < theta.length; k++) {
            if (active[k]) {
                l.add(theta[k].clone());
            }
        }
        return l;
    }

    /** Training accuracy (weighted). */
    public double trainingAccuracy() {
        int total = totalPos + totalNeg;
        return total == 0 ? 1.0 : (double) (total - errors()) / total;
    }

    /** Readable DNF, one rule per line, using the literal labels of {@code data}. */
    public String describe(CoverData data) {
        StringBuilder sb = new StringBuilder();
        for (int[] rule : rules()) {
            sb.append(sb.length() == 0 ? "    " : " OR ").append(data.describe(rule)).append('\n');
        }
        return sb.length() == 0 ? "    false (empty DNF)\n" : sb.toString();
    }

    /** Readable DNF using a vocabulary. */
    public String describe(Vocabulary voc) {
        StringBuilder sb = new StringBuilder();
        for (int[] rule : rules()) {
            sb.append(sb.length() == 0 ? "    " : " OR ").append(voc.describe(rule)).append('\n');
        }
        return sb.length() == 0 ? "    false (empty DNF)\n" : sb.toString();
    }

    /** Prediction for one row: positive iff some active rule is satisfied. */
    public boolean predict(Vocabulary voc, Dataset d, int row) {
        for (int[] rule : rules()) {
            if (voc.satisfies(d, row, rule)) {
                return true;
            }
        }
        return false;
    }

    /** Accuracy on the given rows (e.g. a test fold). */
    public double accuracy(Vocabulary voc, Dataset d, int[] rows) {
        if (rows.length == 0) {
            return 1.0;
        }
        int ok = 0;
        for (int r : rows) {
            ok += predict(voc, d, r) == d.positive(r) ? 1 : 0;
        }
        return (double) ok / rows.length;
    }

    /** Confusion counts {TP, FP, FN, TN} on the given rows. */
    public int[] confusion(Vocabulary voc, Dataset d, int[] rows) {
        int[] c = new int[4];
        for (int r : rows) {
            boolean p = predict(voc, d, r);
            boolean y = d.positive(r);
            c[p ? (y ? 0 : 1) : (y ? 2 : 3)]++;
        }
        return c;
    }
}
