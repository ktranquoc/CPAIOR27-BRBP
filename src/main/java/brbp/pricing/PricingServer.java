package brbp.pricing;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import brbp.data.CutStrategy;
import brbp.data.Dataset;
import brbp.data.Loaders;
import brbp.data.Synthetic;
import brbp.data.Vocabulary;
import brbp.learn.DNFLearner;
import brbp.learn.LearnedDNF;
import brbp.learn.RuleLocalSearch;
import brbp.learn.SearchKind;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Exact pricing over parameterised literals for branch-and-price, solved by DNFCover with one rule slot.
 * <pre>
 * java -cp target/classes:CHOCO_JAR brbp.pricing.PricingServer export --data heart.csv --label class \
 *      --class disease --negations --cuts boundary --out heart.txt
 * java -cp target/classes:CHOCO_JAR brbp.pricing.PricingServer serve --data heart.csv --label class \
 *      --class disease --negations --cuts boundary --gamma 2
 * </pre>
 * Commands:
 * <ul>
 *   <li>{@code export}: writes the vocabulary of parameterised literals as a binary item matrix, the item language
 *       of the generator search (see {@link #export});</li>
 *   <li>{@code serve}: answers pricing requests on stdin, one per line (see {@link #serve}).</li>
 * </ul>
 * Data options: {@code --data F} (CP4IM {@code .txt}, Orange {@code .tab}, or {@code .csv}), {@code --label COL}
 * (label column of a .csv), {@code --class C} (positive class of a .tab or .csv), {@code --views items|chains|numeric}
 * (default numeric), {@code --negations}, {@code --relations} (differences between numerical attributes),
 * {@code --cuts all|boundary|qN} (default boundary). Pricing options: {@code --gamma G}, {@code --threads T},
 * {@code --scale S}, {@code --search S}, {@code --exclusion}, {@code --extension}, {@code --ls-ms MS},
 * {@code --ls-pool N}, {@code --rows F}.
 */
public final class PricingServer {

    private final Map<String, String> opt = new HashMap<>();

    private PricingServer(String[] args) {
        for (int i = 1; i < args.length; i++) {
            if (args[i].startsWith("--")) {
                String key = args[i].substring(2);
                if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    opt.put(key, args[++i]);
                } else {
                    opt.put(key, "true");
                }
            }
        }
    }

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.ROOT);
        if (args.length == 0) {
            System.err.println("usage: PricingServer export|serve [options] (see the class javadoc)");
            System.exit(2);
        }
        PricingServer s = new PricingServer(args);
        switch (args[0]) {
            case "export" -> s.export();
            case "serve" -> s.serve();
            default -> {
                System.err.println("unknown command " + args[0]);
                System.exit(2);
            }
        }
    }

    private String get(String k, String def) {
        return opt.getOrDefault(k, def);
    }

    private int getInt(String k, int def) {
        return Integer.parseInt(get(k, Integer.toString(def)));
    }

    private boolean has(String k) {
        return opt.containsKey(k);
    }

    // ------------------------------------------------------------------ data

    private Dataset dataset() throws IOException {
        Path p = Path.of(get("data", "data/cp4im/heart-cleveland.txt"));
        String f = p.getFileName().toString();
        if (f.endsWith(".tab")) {
            return Loaders.orangeTab(p, get("class", "1"));
        }
        if (f.endsWith(".csv")) {
            return Loaders.csv(p, get("label", "class"), get("class", "1"));
        }
        return Loaders.cp4im(p);
    }

    private CutStrategy cuts() {
        String c = get("cuts", "boundary");
        if (c.equals("all")) {
            return CutStrategy.all();
        }
        if (c.startsWith("q")) {
            return CutStrategy.quantiles(Integer.parseInt(c.substring(1)));
        }
        return CutStrategy.boundary();
    }

    private Vocabulary vocabulary(Dataset d, String view, int[] rows) {
        boolean neg = has("negations");
        return switch (view) {
            case "items" -> Vocabulary.cp4imItems(d, neg);
            case "chains" -> Vocabulary.cp4imChains(d, neg);
            case "numeric" -> {
                Vocabulary v = Vocabulary.attributes(d, rows, cuts(), neg);
                if (has("relations")) {
                    v = v.concat(Vocabulary.relations(d, rows, Vocabulary.numericPairs(d), new double[]{1}, cuts()));
                }
                yield v;
            }
            default -> throw new IllegalArgumentException("unknown view " + view);
        };
    }

    private static int[] readRows(String path) throws IOException {
        return Files.readAllLines(Path.of(path)).stream().filter(l -> !l.isBlank()).mapToInt(l -> Integer.parseInt(l.trim()))
                .toArray();
    }

    /**
     * Writes a vocabulary as a binary item matrix in the CP4IM format ({@code --out F}): one item per literal j and
     * parameter value v < d_j, present in row t iff e_j(t) <= v, i.e. iff the literal with parameter v holds;
     * each row ends with its class (1 = positive). A conjunction of such items is a rule of the parameterised
     * language (nested items of one literal are redundant, so generator itemsets use at most one per literal), which
     * lets itemset learners (BRBP) solve exactly the problems of the DNFCover pricing. With
     * {@code --synth} the planted data ({@link Synthetic#planted}; {@code --rows --noise --seed}) are used, and
     * {@code --csv F} writes the data themselves.
     */
    private void export() throws IOException {
        Dataset d = has("synth")
                ? Synthetic.planted(getInt("rows", 300), Double.parseDouble(get("noise", "0")), getInt("seed", 1))
                : dataset();
        if (has("csv")) {
            writeCsv(d, Path.of(get("csv", "data.csv")));
        }
        String view = get("views", "numeric").split(",")[0];
        Vocabulary voc = vocabulary(d, view, d.allRows());
        MonotoneLiteral[] lits = voc.literals(d, d.allRows());
        int[][] item = new int[lits.length][];
        StringBuilder sb = new StringBuilder();
        int next = 0;
        for (int j = 0; j < lits.length; j++) {
            item[j] = new int[lits[j].top()];
            for (int v = 0; v < lits[j].top(); v++) {
                item[j][v] = next;
                sb.append('@').append(next).append(": ").append(lits[j].describe(v)).append('\n');
                next++;
            }
        }
        sb.append("@data\n");
        for (int e : d.allRows()) {
            for (int j = 0; j < lits.length; j++) {
                // literal j with parameter v holds on row e iff e_j(e) <= v: the row gets the items of every v from
                // its entry index up (nested covers, the looser the larger)
                for (int v = lits[j].entry(e); v < lits[j].top(); v++) {
                    sb.append(item[j][v]).append(' ');
                }
            }
            sb.append(d.positive(e) ? 1 : 0).append('\n');
        }
        Files.writeString(Path.of(get("out", d.name() + ".txt")), sb.toString(), StandardCharsets.UTF_8);
        Map<MonotoneLiteral.Kind, Integer> kinds = new java.util.TreeMap<>();
        for (MonotoneLiteral l : lits) {
            kinds.merge(l.kind(), 1, Integer::sum);
        }
        System.out.printf("%s: %d rows, %d literals %s, %d items%n", d.name(), d.nbRows(), lits.length, kinds, next);
    }

    /**
     * Pricing as a service for a column-generation master in another process (the Python hybrid pricing): builds the
     * vocabulary once, then answers one request per stdin line, {@code MAXLEN TIME_S MODE THETA NCOLS EXTRA_MS w_1 ...
     * w_n} (row weights a_t = fp_t - mu_t, passed as w_t, one per row in the order of the data),
     * with one line {@code conclusive;rounded_rc true_rc item...;...}:
     * whether the answer is conclusive, then conjunctions of at most MAXLEN literals with their rounded and true reduced
     * costs and their items in the numbering of {@link #export} (literal j with parameter v is item offset_j + v).
     * MODE {@code best}: the conjunction of minimum rounded reduced cost, conclusive iff proved; {@code first}: up to
     * NCOLS conjunctions of rounded reduced cost below -THETA, the first one found and then the successively better
     * ones found within EXTRA_MS more milliseconds ({@link DNFLearner#improvingBelow}; with {@code --threads} > 1 only
     * the first one, {@link DNFLearner#firstBelow}), conclusive when one is found or none exists (proved). Since a rounded
     * cost is at most the true one and at least the true one minus (covered positives) / scale, a returned
     * conjunction is truly improving when THETA exceeds that rounding error (so never a column already in an optimal
     * LP), and "none" certifies that every reduced cost is at least -THETA. No items (and rc 0) when nothing qualifies.
     * The weights are scaled by {@code --scale} (default 10^6) and rounded safely: gains (a_t < 0) up, costs down.
     * THETA is the pricing tolerance (\vartheta in the paper).
     * With {@code --ls-ms MS}, MODE {@code first} first runs
     * {@link RuleLocalSearch} for at most MS milliseconds, from the columns returned before and from new rules, and
     * answers with the (up to NCOLS) improving conjunctions it finds; the exact search only runs when it finds none.
     * A summary of the calls answered by each method is printed on stderr at the end of the input. The empty
     * conjunction is never returned (it is not a column); when it would be improving, MODE {@code first} answers
     * "inconclusive" unless the local search finds a column.
     */
    private void serve() throws IOException {
        Dataset d = dataset();
        String view = get("views", "numeric").split(",")[0];
        Vocabulary voc = vocabulary(d, view, d.allRows());
        // --rows F: the examples are these rows (one index per line, e.g. a training fold), in this order; the
        // vocabulary (cut points) is still that of every row, so the items match `export` on the whole dataset
        MonotoneLiteral[] lits = voc.literals(d, has("rows") ? readRows(get("rows", "")) : d.allRows());
        // item numbering of `export`: literal j with parameter v is item offset[j] + v (v < d_j; v = d_j, "literal
        // not used", has no item)
        int[] offset = new int[lits.length];
        for (int j = 1; j < lits.length; j++) {
            offset[j] = offset[j - 1] + lits[j - 1].top();
        }
        double scaleMax = Double.parseDouble(get("scale", "1000000"));
        double gamma = Double.parseDouble(get("gamma", "2"));
        long rescaled = 0;
        long rescaledOut = 0;
        java.io.BufferedReader in = new java.io.BufferedReader(new java.io.InputStreamReader(System.in,
                StandardCharsets.UTF_8));
        java.io.PrintStream out = System.out;
        // handshake: the number of items, which the client checks against its item matrix
        out.println("ready " + (offset[lits.length - 1] + lits[lits.length - 1].top()));
        out.flush();
        long lsMs = getInt("ls-ms", 0);
        int poolSize = getInt("ls-pool", 500);
        List<int[]> pool = new ArrayList<>(); // columns returned so far (they are in the restricted master)
        long lsCalls = 0;
        long lsHits = 0;
        long lsNanos = 0;
        long exactCalls = 0;
        long exactNanos = 0;
        String line;
        while ((line = in.readLine()) != null) {
            if (line.isBlank()) {
                continue;
            }
            // --- 1. parse the request: MAXLEN TIME_S MODE THETA NCOLS EXTRA_MS w_1 ... w_n -----------------------
            String[] tok = line.trim().split("\\s+");
            int maxLen = Integer.parseInt(tok[0]);
            double seconds = Double.parseDouble(tok[1]);
            boolean first = tok[2].equals("first");
            double theta = Double.parseDouble(tok[3]);
            int nbColumns = Integer.parseInt(tok[4]);
            long extraMs = Long.parseLong(tok[5]);
            double[] w = new double[tok.length - 6];
            for (int t = 0; t < w.length; t++) {
                w[t] = Double.parseDouble(tok[t + 6]);
            }
            // Deep in the branch-and-price tree the duals grow, and on data with many positive rows their sum is large:
            // lower the scale of this request so that the scaled weights fit the integer count variables. Rounding
            // stays safe at any scale ("none below -THETA" holds, so finding nothing certifies). A conjunction found
            // is truly improving when THETA * scale exceeds the number of positive rows (the rounding error is below
            // covered positives / scale); below that scale ("coarse") its true reduced cost is checked, and an answer
            // whose conjunctions are none truly improving is "inconclusive".
            double gains = 0;
            double costs = 0;
            int positiveRows = 0;
            for (double x : w) {
                if (x < 0) {
                    gains -= x;
                    positiveRows++;
                } else {
                    costs += x;
                }
            }
            double limit = Integer.MAX_VALUE / 4.0 - w.length - 1;
            double scale = Math.max(gains, costs) * scaleMax > limit ? Math.floor(limit / Math.max(gains, costs))
                    : scaleMax;
            boolean coarse = theta * scale <= positiveRows;
            rescaled += scale < scaleMax ? 1 : 0;
            // --- 2. integer weights, rounded so that a rounded reduced cost never exceeds the true one ------------
            // gain rows (w_t < 0, the \omega^+ of the paper) rounded UP, cost rows (w_t > 0, \omega^-) rounded DOWN
            int[] wPos = new int[w.length];
            int[] wNeg = new int[w.length];
            for (int t = 0; t < w.length; t++) {
                if (w[t] < 0) {
                    wPos[t] = (int) Math.ceil(-w[t] * scale - 1e-9);
                } else if (w[t] > 0) {
                    wNeg[t] = (int) Math.floor(w[t] * scale + 1e-9);
                }
            }
            // rows with the same entry index on every literal are merged, their weights summed
            CoverData data = CoverData.of(lits, wPos, wNeg).mergeDuplicates();
            // --- 3. the pricing model: DNFCover with ONE rule slot (K = 1) ------------------------------------------
            // With the slot active, the learner's objective fn * (missed gain weight) + fp * L + ruleWeight
            // + literalWeight * |theta| is (totalPos - G) + L + gamma * scale * (1 + |theta|)
            //   = totalPos + scale * (rounded reduced cost of the rule),
            // since the reduced cost is gamma * (1 + |theta|) + (cost weight covered) - (gain weight covered).
            DNFLearner.Config c = new DNFLearner.Config();
            c.maxRules = 1;
            c.fnWeight = 1;
            c.fpWeight = 1;
            c.literalWeight = (int) Math.round(gamma * scale);
            c.ruleWeight = c.literalWeight;
            c.maxLiteralsPerRule = maxLen;            // the length limit k, constraint (6) of the CP model
            c.exclusionBound = has("exclusion");
            c.extensionBound = has("extension");
            c.search = SearchKind.valueOf(get("search", c.search.name()).toUpperCase(Locale.ROOT));
            c.timeLimitMs = Math.max(1, (long) (seconds * 1000));
            c.threads = getInt("threads", 1);
            // objective < bound  <=>  rounded reduced cost < -THETA: the columns that count as improving
            long bound = data.totalPos() - (long) Math.ceil(theta * scale);
            List<LearnedDNF> found = new ArrayList<>();
            List<RuleLocalSearch.Rule> heuristic = List.of();
            boolean conclusive;
            // --- 4. optional local search (--ls-ms): cheap columns, no certificate needed when it finds one ----------
            if (first && lsMs > 0) {
                long t0 = System.nanoTime();
                RuleLocalSearch ls = new RuleLocalSearch(data, c.literalWeight, maxLen);
                heuristic = ls.search(pool, bound, Math.max(1, nbColumns), Math.min(lsMs, c.timeLimitMs), lsCalls);
                lsCalls++;
                lsNanos += System.nanoTime() - t0;
                lsHits += heuristic.isEmpty() ? 0 : 1;
            }
            // The empty conjunction is not a column. When it would be improving, the exact search may return it (and
            // (D) prunes the conjunctions of useless literals, which have its cover), so "first" cannot certify:
            // answer "inconclusive". Never happens when the positives are fewer than the negatives + gamma (duals <= 1).
            long emptyRule = (long) data.totalNeg() + c.ruleWeight;
            boolean emptyImproving = emptyRule < bound;
            // --- 5. the exact search, unless the local search answered ------------------------------------------
            // conclusive means: improving columns were found, or the search PROVED that none exists (the
            // certificate); a search cut by its time limit without a column is not conclusive
            long t1 = System.nanoTime();
            if (!heuristic.isEmpty()) {
                conclusive = true;                    // columns found: enough for column generation
            } else if (first && emptyImproving) {
                conclusive = false;
            } else if (!first) {                      // "best": the minimum, proved optimal or not
                LearnedDNF r = DNFLearner.learn(data, c);
                conclusive = r.optimal();
                if (r.solved()) {
                    found.add(r);
                }
            } else if (c.threads > 1) {               // "first", parallel: the first column below the bound
                LearnedDNF r = DNFLearner.firstBelow(data, c, bound);
                conclusive = r.solved() || r.optimal();
                if (r.solved()) {
                    found.add(r);
                }
            } else {                                  // "first": the first columns below the bound, then better ones
                boolean[] exhausted = new boolean[1];  // true when the search space was exhausted (a proof)
                found = DNFLearner.improvingBelow(data, c, bound, Math.max(1, nbColumns), extraMs, exhausted);
                conclusive = !found.isEmpty() || exhausted[0];
            }
            if (heuristic.isEmpty()) {
                exactCalls++;
                exactNanos += System.nanoTime() - t1;
            }
            // --- 6. the reply: for each rule its rounded and TRUE reduced cost (recomputed from the unrounded w) and
            // its items; the client keeps only the rules whose true reduced cost is below its own tolerance
            // best first
            List<int[]> rules = new ArrayList<>();
            List<Long> objectives = new ArrayList<>();
            for (RuleLocalSearch.Rule r : heuristic) {
                rules.add(r.theta());
                objectives.add(r.objective());
            }
            for (int f = found.size() - 1; f >= 0; f--) {
                if (found.get(f).active()[0]) {
                    rules.add(found.get(f).theta()[0]);
                    objectives.add(found.get(f).objective());
                }
            }
            StringBuilder sb = new StringBuilder();
            boolean anyImproving = false;
            for (int f = 0; f < rules.size(); f++) {
                int[] rule = rules.get(f);
                double rounded = (objectives.get(f) - data.totalPos()) / scale;
                double trueRc = gamma;                // gamma * (1 + |theta|): one gamma here, one per literal used
                List<Integer> items = new ArrayList<>();
                for (int j = 0; j < lits.length; j++) {
                    if (rule[j] < lits[j].top()) {    // theta_j < d_j: literal j is used
                        items.add(offset[j] + rule[j]);
                        trueRc += gamma;
                    }
                }
                for (int t = 0; t < w.length; t++) {
                    boolean covered = true;
                    for (int j = 0; j < lits.length && covered; j++) {
                        covered = lits[j].covers(t, rule[j]);
                    }
                    if (covered) {
                        trueRc += w[t];
                    }
                }
                anyImproving |= trueRc < -1e-9;
                sb.append(';').append(rounded).append(' ').append(trueRc);
                for (int it : items) {
                    sb.append(' ').append(it);
                }
                if (lsMs > 0 && pool.size() < poolSize) {
                    pool.add(rule.clone());
                }
            }
            if (coarse && !rules.isEmpty() && !anyImproving) {
                conclusive = false; // found below the rounded bound, but none truly improving at this scale
                rescaledOut++;
            }
            out.println((conclusive ? "1" : "0") + sb);
            out.flush();
        }
        System.err.printf("# pricing server: local search answered %d/%d calls (%.2f s); exact search %d calls "
                + "(%.2f s); %d calls at a lower scale, %d inconclusive for scale%n", lsHits, lsCalls, lsNanos / 1e9,
                exactCalls, exactNanos / 1e9, rescaled, rescaledOut);
    }

    private static void writeCsv(Dataset d, Path file) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (int c = 0; c < d.nbColumns(); c++) {
            sb.append(d.column(c)).append(',');
        }
        sb.append("class\n");
        for (int r = 0; r < d.nbRows(); r++) {
            for (int c = 0; c < d.nbColumns(); c++) {
                sb.append(d.isNumeric(c) ? MonotoneLiteral.fmt(d.num(c, r)) : d.category(c, d.cat(c, r))).append(',');
            }
            sb.append(d.positive(r) ? 1 : 0).append('\n');
        }
        Files.writeString(file, sb.toString(), StandardCharsets.UTF_8);
    }
}
