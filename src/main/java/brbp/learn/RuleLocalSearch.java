package brbp.learn;

import brbp.cover.Bits;
import brbp.cover.CoverData;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Local search for a single weighted rule: a heuristic for the pricing problem of column generation, which asks for
 * any rule of objective below a bound (an improving column); the exact search of {@link DNFLearner} is then only
 * needed to prove that none exists.
 *
 * <p>The objective is that of {@link DNFLearner} with one active rule, {@code fnWeight = fpWeight = 1} and rule
 * weight = literal weight = {@code \lambda}:
 * <pre>
 *   obj(\theta) = \omega^+(E) - \omega^+(C) + \omega^-(C) + \lambda \cdot (1 + |S|),   C = cover of the conjunction, S = its used literals
 * </pre>
 * Only rules with 1 to maxLen literals are searched (the empty rule is not a column).
 * A move sets one parameter \theta_j to another value of [0, d_j] (d_j: literal unused), keeping 1 \le |S| \le maxLen; all the
 * values of one literal are evaluated at once in O(m + d) with one bucket per entry index, as in
 * {@link GreedyRuleHeuristic}. Descents take the best move until none improves. Every
 * {@value #INTENSIFY_EVERY}th iteration, the best rule found that has not been intensified yet is descended again
 * with joint moves of two parameters (both changed at once, e.g. adding two literals that do not pay off alone, or
 * moving both ends of an interval) among its used literals and the {@value #PAIR_CANDIDATES} best other ones (they
 * cost more than single moves, so they are kept for the most promising rules): for a pair (a, b) the values of
 * \theta_a are swept in increasing order, inserting the covered examples into a {@link PrefixMinTree} over the entry
 * index of b, so that the best \theta_b for each \theta_a is a minimum-prefix-sum query, O((m + d) log d) per pair.
 * The search descends from the given
 * starts (e.g. the columns of the restricted master), then alternates randomised greedy constructions from the empty
 * rule (GRASP: a random literal among the best few at each step) and random kicks of the best rules found (iterated
 * local search), until the time limit or enough distinct rules below the bound.
 */
public final class RuleLocalSearch {

    /** A rule and its objective. */
    public record Rule(int[] theta, long objective) {
    }

    private final CoverData data;
    private final int n;
    private final int[] top;
    private final long lambda;
    private final int maxLen;
    private final long[][] pre;
    private final long[][] suf;
    private final long[] rest;
    private final long[] scratch;
    private final long[] bucketPos;
    private final long[] bucketNeg;
    private final long[] bestObj;
    private final int[] bestVal;
    private final long[] others;
    private final int[] order;
    private final int[] countByEntry;
    private final PrefixMinTree tree;
    private boolean pairMoves = true;
    private boolean pairsInDescent;
    private long descents;
    private long pairMovesTaken;

    /** Number of other literals tried in joint moves besides the used ones. */
    static final int PAIR_CANDIDATES = 12;
    /** Period (in iterations of the search) of the intensification of the best rule with joint moves. */
    static final int INTENSIFY_EVERY = 8;

    /**
     * @param lambda weight of the rule and of each literal
     * @param maxLen maximum number of literals of a rule (at least 1)
     */
    public RuleLocalSearch(CoverData data, long lambda, int maxLen) {
        this.data = data;
        this.n = data.nbLiterals();
        this.top = new int[n];
        int maxTop = 1;
        for (int j = 0; j < n; j++) {
            top[j] = data.top(j);
            maxTop = Math.max(maxTop, top[j]);
        }
        this.lambda = lambda;
        this.maxLen = Math.max(1, maxLen);
        int w = data.nbWords();
        this.pre = new long[n + 1][w];
        this.suf = new long[n + 1][w];
        this.rest = new long[w];
        this.scratch = new long[w];
        this.bucketPos = new long[maxTop + 1];
        this.bucketNeg = new long[maxTop + 1];
        this.bestObj = new long[n];
        this.bestVal = new int[n];
        this.others = new long[w];
        this.order = new int[data.nbExamples()];
        this.countByEntry = new int[maxTop + 2];
        this.tree = new PrefixMinTree(maxTop + 1);
    }

    /** Turns the joint moves of two parameters on or off (on by default). */
    public RuleLocalSearch pairMoves(boolean on) {
        this.pairMoves = on;
        return this;
    }

    /** Number of joint moves of two parameters taken so far. */
    public long pairMovesTaken() {
        return pairMovesTaken;
    }

    /** The rule with every literal unused. */
    public int[] emptyRule() {
        return top.clone();
    }

    /** Number of used literals of a rule. */
    public int length(int[] theta) {
        int len = 0;
        for (int j = 0; j < n; j++) {
            len += theta[j] < top[j] ? 1 : 0;
        }
        return len;
    }

    /** Objective of a rule. */
    public long objective(int[] theta) {
        data.conjunctionCover(theta, scratch);
        return (long) data.totalPos() - data.posWeight(scratch) + data.negWeight(scratch)
                + lambda * (1L + length(theta));
    }

    /** Number of descents run so far. */
    public long descents() {
        return descents;
    }

    // One "move" changes one parameter. scan() evaluates every move at once: for each literal j, every value v of
    // \theta_j with the other literals fixed, in O(m + d_j) per literal instead of one cover computation per value.
    /** For every literal j, the best other value of \theta_j and the resulting objective (MAX_VALUE if none is legal). */
    private void scan(int[] theta, int len) {
        // prefix and suffix intersections of the literal covers, so that the rule without literal j (the rows that
        // the other literals cover) is pre[j] \cap suf[j + 1], two intersections per literal
        long[] all = data.allExamples();
        Bits.copy(all, pre[0]);
        for (int j = 0; j < n; j++) {
            if (theta[j] < top[j]) {
                Bits.and(pre[j], data.cover(j, theta[j]), pre[j + 1]);
            } else {
                Bits.copy(pre[j], pre[j + 1]);
            }
        }
        Bits.copy(all, suf[n]);
        for (int j = n - 1; j >= 0; j--) {
            if (theta[j] < top[j]) {
                Bits.and(suf[j + 1], data.cover(j, theta[j]), suf[j]);
            } else {
                Bits.copy(suf[j + 1], suf[j]);
            }
        }
        long totalPos = data.totalPos();
        for (int j = 0; j < n; j++) {
            Bits.and(pre[j], suf[j + 1], rest);   // rows covered by the other literals of the rule
            int lenOthers = len - (theta[j] < top[j] ? 1 : 0);
            // one bucket per entry index: a row of `rest` with entry index e_j(t) is covered by \theta_j = v iff
            // e_j(t) \le v, so the gain and cost weights covered at v are the prefix sums of the buckets up to v
            Arrays.fill(bucketPos, 0, top[j] + 1, 0);
            Arrays.fill(bucketNeg, 0, top[j] + 1, 0);
            for (int w = 0; w < rest.length; w++) {
                long bits = rest[w];
                while (bits != 0) {
                    int e = (w << 6) + Long.numberOfTrailingZeros(bits);
                    int en = data.literal(j).entry(e);
                    bucketPos[en] += data.weightPos(e);
                    bucketNeg[en] += data.weightNeg(e);
                    bits &= bits - 1;
                }
            }
            long p = 0;
            long q = 0;
            long best = Long.MAX_VALUE;
            int arg = -1;
            for (int v = 0; v <= top[j]; v++) {
                p += bucketPos[v];
                q += bucketNeg[v];
                int l = lenOthers + (v < top[j] ? 1 : 0);   // v = d_j removes the literal
                if (v == theta[j] || l > maxLen || l == 0) {
                    continue;                          // not a move, too long, or the empty rule (not a column)
                }
                // the objective of the rule with \theta_j = v: missed gain + covered cost + \lambda (1 + |S|)
                long o = totalPos - p + q + lambda * (1L + l);
                if (o < best) {
                    best = o;
                    arg = v;
                }
            }
            bestObj[j] = best;
            bestVal[j] = arg;
        }
    }

    /**
     * Improves {@code theta} in place until no move improves it, taking at each step a random move among the
     * {@code rcl} best improving literals ({@code rcl = 1}: steepest descent); returns the final objective. From the
     * empty rule (not a column) the first move is taken even if it does not improve.
     */
    long descend(int[] theta, long objective, int rcl, Random rnd) {
        descents++;
        int len = length(theta);
        // the empty rule is not a column: give it an infinite objective so that the first move is always taken
        long cur = len == 0 ? Long.MAX_VALUE : objective;
        Integer[] order = new Integer[n];
        while (true) {
            scan(theta, len);
            int pick;
            if (rcl <= 1) {                            // steepest descent: the best improving move
                pick = -1;
                for (int j = 0; j < n; j++) {
                    if (bestVal[j] >= 0 && bestObj[j] < cur && (pick < 0 || bestObj[j] < bestObj[pick])) {
                        pick = j;
                    }
                }
            } else {                                   // GRASP: a random move among the rcl best improving ones
                int cnt = 0;
                for (int j = 0; j < n; j++) {
                    if (bestVal[j] >= 0 && bestObj[j] < cur) {
                        order[cnt++] = j;
                    }
                }
                if (cnt == 0) {
                    pick = -1;
                } else {
                    Arrays.sort(order, 0, cnt, Comparator.comparingLong(j -> bestObj[j]));
                    pick = order[rnd.nextInt(Math.min(rcl, cnt))];
                }
            }
            if (pick < 0) {
                // local minimum for single moves: try a joint move of two parameters (intensification only)
                long p = pairsInDescent ? bestPairMove(theta, len, cur) : cur;
                if (p >= cur) {
                    return cur;
                }
                pairMovesTaken++;
                cur = p;
                len = length(theta);
                continue;
            }
            boolean wasUsed = theta[pick] < top[pick];
            theta[pick] = bestVal[pick];
            len += (theta[pick] < top[pick] ? 1 : 0) - (wasUsed ? 1 : 0);
            cur = bestObj[pick];
        }
    }

    /** A steepest descent with joint moves of two parameters when single moves are exhausted (tests, intensification). */
    long descendWithPairs(int[] theta, long objective, Random rnd) {
        boolean before = pairsInDescent;
        pairsInDescent = true;
        try {
            return descend(theta, objective, 1, rnd);
        } finally {
            pairsInDescent = before;
        }
    }

    /**
     * Applies the best joint move of two parameters if it improves on {@code cur} and returns the new objective
     * ({@code cur} otherwise). Uses {@link #bestObj} of the last {@link #scan} to pick the candidates.
     */
    private long bestPairMove(int[] theta, int len, long cur) {
        // candidates: the used literals and the PAIR_CANDIDATES best single moves of the other ones
        int[] cand = new int[n];
        int nbCand = 0;
        for (int j = 0; j < n; j++) {
            if (theta[j] < top[j]) {
                cand[nbCand++] = j;
            }
        }
        Integer[] rest = new Integer[n];
        int nbRest = 0;
        for (int j = 0; j < n; j++) {
            if (theta[j] >= top[j] && bestVal[j] >= 0) {
                rest[nbRest++] = j;
            }
        }
        Arrays.sort(rest, 0, nbRest, Comparator.comparingLong(j -> bestObj[j]));
        for (int i = 0; i < Math.min(PAIR_CANDIDATES, nbRest); i++) {
            cand[nbCand++] = rest[i];
        }
        long best = cur;
        int bestA = -1;
        int bestB = -1;
        int bestV = -1;
        boolean bestBUsed = false;
        long totalPos = data.totalPos();
        for (int x = 0; x < nbCand; x++) {
            for (int y = x + 1; y < nbCand; y++) {
                int a = cand[x];
                int b = cand[y];
                // cover of the other used literals
                Bits.copy(data.allExamples(), others);
                for (int j = 0; j < n; j++) {
                    if (j != a && j != b && theta[j] < top[j]) {
                        Bits.and(others, data.cover(j, theta[j]));
                    }
                }
                int lenOthers = len - (theta[a] < top[a] ? 1 : 0) - (theta[b] < top[b] ? 1 : 0);
                // Sweep \theta_a = v upwards: the rows of `others` with e_a(t) \le v enter the cover, each inserted in
                // the tree at its entry index e_b(t) with value (cost - gain). Then the best \theta_b \le top_b - 1
                // is the minimum prefix sum over [0, \theta_b], and "b unused" is the sum of every inserted row.
                int cnt = sortByEntry(a);
                tree.clear();
                int idx = 0;
                for (int v = 0; v <= top[a]; v++) {
                    while (idx < cnt && data.literal(a).entry(order[idx]) == v) {
                        int e = order[idx++];
                        tree.add(data.literal(b).entry(e), (long) data.weightNeg(e) - data.weightPos(e));
                    }
                    int la = lenOthers + (v < top[a] ? 1 : 0);
                    if (la + 1 <= maxLen && top[b] > 0) { // b used, \theta_b \in [0, top_b - 1]
                        long o = totalPos + tree.minPrefix(0, top[b] - 1) + lambda * (2L + la);
                        if (o < best) {
                            best = o;
                            bestA = a;
                            bestB = b;
                            bestV = v;
                            bestBUsed = true;
                        }
                    }
                    if (la >= 1 && la <= maxLen) { // b unused
                        long o = totalPos + tree.total() + lambda * (1L + la);
                        if (o < best) {
                            best = o;
                            bestA = a;
                            bestB = b;
                            bestV = v;
                            bestBUsed = false;
                        }
                    }
                }
            }
        }
        tree.clear();
        if (bestA < 0) {
            return cur;                                // no joint move improves
        }
        theta[bestA] = bestV;
        theta[bestB] = top[bestB];
        if (bestBUsed) {
            // the best \theta_b for \theta_a = bestV: scan the prefix sums over the entry index of b
            Bits.copy(data.allExamples(), others);
            for (int j = 0; j < n; j++) {
                if (j != bestB && theta[j] < top[j]) {
                    Bits.and(others, data.cover(j, theta[j]));
                }
            }
            Arrays.fill(bucketPos, 0, top[bestB] + 1, 0);
            for (int w = 0; w < others.length; w++) {
                long bits = others[w];
                while (bits != 0) {
                    int e = (w << 6) + Long.numberOfTrailingZeros(bits);
                    bucketPos[data.literal(bestB).entry(e)] += (long) data.weightNeg(e) - data.weightPos(e);
                    bits &= bits - 1;
                }
            }
            long prefix = 0;
            long min = Long.MAX_VALUE;
            int arg = 0;
            for (int w = 0; w < top[bestB]; w++) {
                prefix += bucketPos[w];
                if (prefix < min) {
                    min = prefix;
                    arg = w;
                }
            }
            theta[bestB] = arg;
        }
        return objective(theta);
    }

    /** The examples of {@link #others} sorted by their entry index for literal a (counting sort); their number. */
    private int sortByEntry(int a) {
        Arrays.fill(countByEntry, 0, top[a] + 2, 0);
        int cnt = 0;
        for (int w = 0; w < others.length; w++) {
            long bits = others[w];
            while (bits != 0) {
                int e = (w << 6) + Long.numberOfTrailingZeros(bits);
                countByEntry[data.literal(a).entry(e) + 1]++;
                cnt++;
                bits &= bits - 1;
            }
        }
        for (int v = 1; v <= top[a] + 1; v++) {
            countByEntry[v] += countByEntry[v - 1];
        }
        for (int w = 0; w < others.length; w++) {
            long bits = others[w];
            while (bits != 0) {
                int e = (w << 6) + Long.numberOfTrailingZeros(bits);
                order[countByEntry[data.literal(a).entry(e)]++] = e;
                bits &= bits - 1;
            }
        }
        return cnt;
    }

    /**
     * Distinct rules with at least one literal and an objective strictly below {@code bound}, best first.
     *
     * @param starts     rules to descend from first (not modified), e.g. the columns found before
     * @param maxResults stop once that many rules are found
     * @param timeMs     time limit (the starts are always descended from)
     */
    public List<Rule> search(List<int[]> starts, long bound, int maxResults, long timeMs, long seed) {
        // No certificate: an empty result proves nothing, and the pricing server then runs the exact search.
        long deadline = System.nanoTime() + timeMs * 1_000_000L;
        Random rnd = new Random(seed);
        Map<String, Rule> found = new HashMap<>();
        List<Rule> elite = new ArrayList<>();
        List<int[]> initial = new ArrayList<>();
        initial.add(emptyRule());
        for (int[] s : starts) {
            if (s.length == n && length(s) <= maxLen) {
                initial.add(s.clone());
            }
        }
        // 1. descents from the empty rule and from the given starts (the columns returned before: after the duals
        //    change, a small change of an old column is often improving again)
        for (int[] theta : initial) {
            record(theta, descend(theta, objective(theta), 1, rnd), bound, found, elite);
        }
        java.util.Set<String> intensified = new java.util.HashSet<>();
        for (long it = 0; found.size() < maxResults && System.nanoTime() < deadline; it++) {
            int[] theta;
            // 2. every INTENSIFY_EVERY iterations: the best elite rule not intensified yet, descended with joint moves
            if (pairMoves && it % INTENSIFY_EVERY == INTENSIFY_EVERY - 1) {
                Rule target = null;
                for (Rule e : elite) { // best first
                    if (!intensified.contains(Arrays.toString(e.theta()))) {
                        target = e;
                        break;
                    }
                }
                if (target != null) {
                    intensified.add(Arrays.toString(target.theta()));
                    theta = target.theta().clone();
                    pairsInDescent = true;
                    long obj = descend(theta, target.objective(), 1, rnd);
                    pairsInDescent = false;
                    record(theta, obj, bound, found, elite);
                    continue;
                }
            }
            // 3. otherwise, alternately, a randomized greedy construction (GRASP) and a kick of an elite rule (iterated
            //    local search: one or two random parameter changes, then a steepest descent)
            if (it % 2 == 0 || elite.isEmpty()) {
                theta = emptyRule(); // GRASP construction
                record(theta, descend(theta, objective(theta), 3, rnd), bound, found, elite);
            } else {
                theta = elite.get(rnd.nextInt(elite.size())).theta().clone(); // kick
                int changes = 1 + rnd.nextInt(2);
                for (int c = 0; c < changes; c++) {
                    int j = rnd.nextInt(n);
                    theta[j] = rnd.nextInt(top[j] + 1);
                    if (length(theta) > maxLen) {
                        theta[j] = top[j];
                    }
                }
                record(theta, descend(theta, objective(theta), 1, rnd), bound, found, elite);
            }
        }
        List<Rule> out = new ArrayList<>(found.values());
        out.sort(Comparator.comparingLong(Rule::objective));
        return out;
    }

    // keeps the rule if it is improving (objective below the bound, i.e. reduced cost below -THETA in pricing), and in
    // the elite list of the 10 best distinct rules seen, from which kicks and intensification start
    private void record(int[] theta, long obj, long bound, Map<String, Rule> found, List<Rule> elite) {
        if (length(theta) == 0) {
            return;
        }
        Rule r = new Rule(theta.clone(), obj);
        String key = Arrays.toString(theta);
        if (obj < bound) {
            found.putIfAbsent(key, r);
        }
        for (Rule e : elite) {
            if (Arrays.equals(e.theta(), theta)) {
                return;
            }
        }
        elite.add(r);
        elite.sort(Comparator.comparingLong(Rule::objective));
        if (elite.size() > 10) {
            elite.remove(elite.size() - 1);
        }
    }
}
