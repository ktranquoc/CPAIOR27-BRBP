package brbp.experiments;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;
import brbp.cover.DNFCover;
import brbp.data.CutStrategy;
import brbp.data.Dataset;
import brbp.data.Loaders;
import brbp.data.Vocabulary;
import brbp.learn.DNFLearner;
import brbp.learn.LearnedDNF;
import brbp.learn.RegularizationPath;
import brbp.learn.RuleLocalSearch;
import brbp.learn.SearchKind;
import brbp.pricing.PricingServer;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

/**
 * Command-line experiments of the paper. Run after {@code mvn package}:
 * <pre>
 * java -cp "target/classes:target/lib/*" brbp.experiments.Bench pricing \
 *      --data data/hybrid/heart.csv --label class --class disease --views numeric --cuts q10 --weights w.txt
 * </pre>
 * Commands:
 * <ul>
 *   <li>{@code compare}: learns a DNF of at most {@code --rules} rules on the whole data with each encoding of
 *       {@code --enc} ({@code global}, {@code decomp}, {@code per-rule}; default both of the first two) and each view of
 *       {@code --views}, with {@code --merge} (identical rows merged, weighted by their numbers of positive and negative
 *       examples) and {@code --show} (prints the DNF); one CSV line per run (see {@link #HEADER});</li>
 *   <li>{@code export}: writes a vocabulary of parameterised literals as a binary item matrix
 *       ({@link PricingServer}, command {@code export});</li>
 *   <li>{@code pricing}: one column-generation pricing problem solved by DNFCover with K = 1 (see {@link #pricing});</li>
 *   <li>{@code pricing-server}: the same, as a persistent server answering branch-and-price
 *       ({@link PricingServer}, command {@code serve}, used by {@code brbp.hybrid});</li>
 *   <li>{@code path}: the regularisation path of the \lambda regime ({@link RegularizationPath}: epsilon-constraint solves
 *       of size at most {@code --maxsize}, lower convex hull, \lambda breakpoints);</li>
 *   <li>{@code nestedcv}: nested cross-validation of \lambda with the path ({@code --folds}, {@code --inner},
 *       {@code --maxsize}; the 0/1-loss DNF baseline of the learning benchmark; {@code --lambda L} skips the inner
 *       cross-validation and uses that \lambda; each line ends with the test fold's TP, FP, FN, TN).</li>
 * </ul>
 * Options: {@code --data F} (CP4IM {@code .txt}, Orange {@code .tab}, or {@code .csv}), {@code --class C}
 * (positive class for .tab/.csv), {@code --label COL} (label column of .csv), {@code --views chains,items|numeric},
 * {@code --rules K}, {@code --time S}, {@code --fn W --fp W --lit W --rule W},
 * {@code --maxfp F}, {@code --maxlen L}, {@code --hamming} (false positives counted once per covering rule),
 * {@code --search S}, {@code --lns F} (fraction of time in LNS), {@code --threads T} (parallel workers) with
 * {@code --parallel epslns|eps|portfolio} (embarrassingly parallel search, with or without an LNS worker feeding bounds,
 * or a portfolio of one complete worker and T - 1 LNS workers), {@code --eps-per-worker N} (EPS subproblems per worker)
 * and {@code --eps-split-ms M} (split a subproblem on demand after M ms),
 * {@code --nodominance}, {@code --private} / {@code --noprivate} (add / drop dominance rule (R)), {@code --exclusion}
 * (exclusion bound, {@link brbp.learn.PropExclusionBound}; also for pricing), {@code --folds F}, {@code --seed S},
 * {@code --noise P}, {@code --rows N}, {@code --relations}, {@code --cuts all|boundary|qN}, {@code --merge},
 * {@code export} ({@code --out F}, {@code --synth},
 * {@code --csv F}) writes a vocabulary as a binary item matrix (see {@link PricingServer}); {@code pricing} ({@code --weights F},
 * {@code --gamma G}, {@code --scale S}) solves one column-generation pricing problem with K = 1 (see {@link #pricing}).
 */
public final class Bench {

    private final Map<String, String> opt = new HashMap<>();

    private Bench(String[] args) {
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
            System.err.println("usage: Bench compare|export|pricing|pricing-server|path|nestedcv [options] (see the class javadoc)");
            System.exit(2);
        }
        Bench b = new Bench(args);
        switch (args[0]) {
            case "export" -> PricingServer.main(args);
            case "compare" -> b.compare();
            case "pricing" -> b.pricing();
            case "pricing-server" -> {
                String[] a = args.clone();
                a[0] = "serve";
                PricingServer.main(a);
            }
            case "path" -> b.path();
            case "nestedcv" -> b.nestedcv();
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

    /** Columns of the lines printed by {@link #compare}. */
    private static final String HEADER = "dataset,view,encoding,K,literals_pool,examples,examples_merged,objective,"
            + "errors,fp,fn,literals,rules,optimal,time_s,nodes,fails,solutions";

    private static List<DNFCover.Encoding> encodings(String s) {
        List<DNFCover.Encoding> l = new ArrayList<>();
        for (String e : s.split(",")) {
            l.add(e.startsWith("g") ? DNFCover.Encoding.GLOBAL
                    : e.startsWith("p") ? DNFCover.Encoding.PER_RULE : DNFCover.Encoding.DECOMPOSITION);
        }
        return l;
    }

    private static String row(String dataset, String view, DNFCover.Encoding enc, int k, CoverData data, int merged,
                              LearnedDNF r) {
        return String.format("%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%.3f,%d,%d,%d", dataset, view, enc, k,
                data.nbLiterals(), data.nbExamples(), merged, r.objective(), r.errors(), r.falsePositives(),
                r.falseNegatives(), r.nbLiterals(), r.nbRules(), r.optimal(), r.timeSec(), r.nodes(), r.fails(),
                r.solutions());
    }

    /**
     * Exact DNF learning on the whole data (the "DNFCover beyond pricing" experiment): for every view of
     * {@code --views} and encoding of {@code --enc}, learns a DNF of at most {@code --rules} rules minimising the
     * objective of {@link #learnerConfig} and prints one line of {@link #HEADER}.
     */
    private void compare() throws IOException {
        Dataset d = dataset();
        DNFLearner.Config cfg = learnerConfig();
        System.out.println(HEADER);
        for (String view : get("views", "chains,items").split(",")) {
            Vocabulary voc = vocabulary(d, view, d.allRows());
            CoverData full = voc.coverData(d, d.allRows());
            CoverData data = has("merge") ? full.mergeDuplicates() : full;
            for (DNFCover.Encoding enc : encodings(get("enc", "global,decomp"))) {
                DNFLearner.Config c = cfg.copy();
                c.encoding = enc;
                LearnedDNF r = DNFLearner.learn(data, c);
                System.out.println(row(d.name(), view, enc, c.maxRules, full, data.nbExamples(), r));
                if (has("show")) {
                    System.out.print(r.describe(data));
                }
            }
        }
    }

    private DNFLearner.Config learnerConfig() {
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = getInt("rules", 2);
        c.fnWeight = getInt("fn", 10);
        c.fpWeight = getInt("fp", 10);
        c.literalWeight = getInt("lit", 1);
        c.ruleWeight = getInt("rule", 1);
        if (has("maxfp")) {
            c.maxFalsePositives = getInt("maxfp", 0);
        }
        if (has("maxlen")) {
            c.maxLiteralsPerRule = getInt("maxlen", 3);
        }
        c.hammingLoss = has("hamming");
        c.search = SearchKind.valueOf(get("search", c.search.name()).toUpperCase(Locale.ROOT));
        c.seed = getInt("seed", 0);
        c.timeLimitMs = (long) (Double.parseDouble(get("time", "10")) * 1000);
        c.lnsFraction = Double.parseDouble(get("lns", "0"));
        c.threads = getInt("threads", 1);
        c.parallel = switch (get("parallel", "epslns")) {
            case "portfolio" -> DNFLearner.Parallel.PORTFOLIO;
            case "eps" -> DNFLearner.Parallel.EPS;
            default -> DNFLearner.Parallel.EPS_LNS;
        };
        c.epsSubproblemsPerWorker = getInt("eps-per-worker", c.epsSubproblemsPerWorker);
        c.epsSplitAfterMs = getInt("eps-split-ms", (int) c.epsSplitAfterMs);
        if (has("nodominance")) {
            c.dominance = false;
        }
        c.exclusionBound = has("exclusion");
        c.extensionBound = has("extension");
        if (has("noprivate")) {
            c.privatePositive = false;
        }
        if (has("private")) {
            c.privatePositive = true;
        }
        return c;
    }

    // ------------------------------------------------------------------ commands

    /** {@code path}: the regularisation path on the whole dataset, with the DNF of every hull point. */
    private void path() throws IOException {
        Dataset d = dataset();
        DNFLearner.Config cfg = learnerConfig();
        String view = get("views", "chains").split(",")[0];
        Vocabulary voc = vocabulary(d, view, d.allRows());
        CoverData data = voc.coverData(d, d.allRows()).mergeDuplicates();
        long start = System.nanoTime();
        RegularizationPath p = RegularizationPath.compute(data, cfg, getInt("maxsize", 12));
        System.out.printf("# %s: front of %d points, hull of %d, exact=%s, %.1f s%n", d.name(), p.front().size(),
                p.hull().size(), p.exact(), (System.nanoTime() - start) / 1e9);
        System.out.println("bound,size,errors,on_hull,lambda_from,lambda_to");
        double[] br = p.breaks();
        for (RegularizationPath.Point pt : p.front()) {
            int h = p.hull().indexOf(pt);
            String from = h < 0 ? "" : String.format(Locale.ROOT, "%.4f", br[h]);
            String to = h < 0 ? "" : h == 0 ? "inf" : String.format(Locale.ROOT, "%.4f", br[h - 1]);
            System.out.printf("%d,%d,%d,%s,%s,%s%n", pt.bound(), pt.size(), pt.errors(), h >= 0, from, to);
        }
        for (RegularizationPath.Point pt : p.hull()) {
            System.out.printf("## size %d, errors %d%n", pt.size(), pt.errors());
            System.out.print(pt.dnf().describe(voc));
        }
    }

    /**
     * {@code nestedcv}: nested cross-validation of \lambda with the regularisation path. Outer stratified {@code --folds}
     * folds; the outer training rows are split again into {@code --inner} stratified folds; on each inner training
     * set the path gives the \lambda-optimal DNFs, so the mean inner validation error is a step function of \lambda, minimised
     * over one \lambda per step (the largest \lambda, i.e. the smallest DNFs, among ties); the path on the outer training set then
     * gives the DNF of that \lambda, evaluated on the outer test fold. One CSV line per outer fold.
     */
    private void nestedcv() throws IOException {
        Dataset d = dataset();
        DNFLearner.Config cfg = learnerConfig();
        int folds = getInt("folds", 5);
        int inner = getInt("inner", 4);
        int maxSize = getInt("maxsize", 12);
        long seed = getInt("seed", 0);
        String view = get("views", "chains").split(",")[0];
        // --fold-file F: the outer folds (one per row, 0..F-1) shared with other learners; --only-fold f: that one
        int[] fold = has("fold-file") ? Files.readAllLines(Path.of(get("fold-file", ""))).stream()
                .filter(l -> !l.isBlank()).mapToInt(l -> Integer.parseInt(l.trim())).toArray()
                : d.stratifiedFolds(folds, seed);
        if (has("fold-file")) {
            folds = java.util.Arrays.stream(fold).max().orElse(0) + 1;
        }
        System.out.println("dataset,view,fold,lambda,size,errors_train,train_acc,test_acc,hull_points,exact,time_s,"
                + "rules,literals,tp,fp,fn,tn");
        double sum = 0;
        int done = 0;
        for (int f = 0; f < folds; f++) {
            if (has("only-fold") && f != getInt("only-fold", 0)) {
                continue;
            }
            done++;
            long start = System.nanoTime();
            int[] train = Dataset.rowsOfFold(fold, f, true);
            int[] test = Dataset.rowsOfFold(fold, f, false);
            // --lambda L: the given \lambda (e.g. the one a previous run recorded) instead of the inner cross-validation
            double bestLambda = has("lambda") ? Double.parseDouble(get("lambda", "0"))
                    : chooseLambda(d, train, cfg, rows -> vocabulary(d, view, rows), inner, maxSize, seed + 1 + f);
            boolean exact = true;
            Vocabulary voc = vocabulary(d, view, train);
            RegularizationPath p = RegularizationPath.compute(voc.coverData(d, train).mergeDuplicates(), cfg, maxSize);
            exact &= p.exact();
            RegularizationPath.Point pt = p.select(bestLambda);
            double acc = pt.dnf().accuracy(voc, d, test);
            sum += acc;
            int[] cm = pt.dnf().confusion(voc, d, test);   // TP, FP, FN, TN on the test fold
            System.out.printf(Locale.ROOT, "%s,%s,%d,%.4f,%d,%d,%.4f,%.4f,%d,%s,%.1f,%d,%d,%d,%d,%d,%d%n", d.name(), view, f,
                    bestLambda, pt.size(), pt.errors(), pt.dnf().accuracy(voc, d, train), acc, p.hull().size(), exact,
                    (System.nanoTime() - start) / 1e9, pt.dnf().nbRules(), pt.dnf().nbLiterals(), cm[0], cm[1], cm[2], cm[3]);
        }
        System.out.printf(Locale.ROOT, "# mean test accuracy %.4f%n", sum / Math.max(1, done));
    }

    /** Builds the vocabulary of a learning problem from the given training rows. */
    @FunctionalInterface
    private interface VocabularyFactory {
        Vocabulary make(int[] rows) throws IOException;
    }

    /**
     * \lambda chosen by {@code inner}-fold stratified cross-validation over {@code rows} with the regularisation path: the
     * mean validation error is a step function of \lambda, minimised over one \lambda per step (the largest \lambda among ties).
     */
    private static double chooseLambda(Dataset d, int[] rows, DNFLearner.Config cfg, VocabularyFactory vocabularies,
                                       int inner, int maxSize, long seed) throws IOException {
        int[] innerFold = stratifiedSubset(d, rows, inner, seed);
        List<RegularizationPath> paths = new ArrayList<>();
        List<Vocabulary> vocs = new ArrayList<>();
        List<int[]> vals = new ArrayList<>();
        java.util.TreeSet<Double> steps = new java.util.TreeSet<>();
        for (int g = 0; g < inner; g++) {
            int[] itrain = pick(rows, innerFold, g, true);
            int[] ival = pick(rows, innerFold, g, false);
            Vocabulary voc = vocabularies.make(itrain);
            RegularizationPath p = RegularizationPath.compute(voc.coverData(d, itrain).mergeDuplicates(), cfg, maxSize);
            paths.add(p);
            vocs.add(voc);
            vals.add(ival);
            double[] br = p.breaks();
            for (int i = 0; i + 1 < br.length; i++) {
                steps.add(br[i]);
            }
        }
        List<Double> cands = new ArrayList<>();
        Double prev = null;
        for (double b : steps.descendingSet()) {
            cands.add(prev == null ? b + 1 : (prev + b) / 2);
            prev = b;
        }
        cands.add(prev == null ? 1.0 : prev / 2);
        cands.add(0.0);
        double bestLambda = 0;
        double bestErr = Double.MAX_VALUE;
        for (double lambda : cands) {
            double err = 0;
            int n = 0;
            for (int g = 0; g < inner; g++) {
                RegularizationPath.Point pt = paths.get(g).select(lambda);
                err += (1 - pt.dnf().accuracy(vocs.get(g), d, vals.get(g))) * vals.get(g).length;
                n += vals.get(g).length;
            }
            err /= Math.max(1, n);
            if (err < bestErr - 1e-12) { // strict: the first (largest) \lambda wins ties
                bestErr = err;
                bestLambda = lambda;
            }
        }
        return bestLambda;
    }

    /** Row indices, one per line. */
    private static int[] readRows(String path) throws IOException {
        return Files.readAllLines(Path.of(path)).stream().filter(l -> !l.isBlank()).mapToInt(l -> Integer.parseInt(l.trim()))
                .toArray();
    }

    /** Stratified k-fold assignment of the given rows (aligned with {@code rows}). */
    private static int[] stratifiedSubset(Dataset d, int[] rows, int k, long seed) {
        Random rnd = new Random(seed);
        int[] fold = new int[rows.length];
        for (boolean cls : new boolean[]{true, false}) {
            List<Integer> idx = new ArrayList<>();
            for (int i = 0; i < rows.length; i++) {
                if (d.positive(rows[i]) == cls) {
                    idx.add(i);
                }
            }
            java.util.Collections.shuffle(idx, rnd);
            for (int i = 0; i < idx.size(); i++) {
                fold[idx.get(i)] = i % k;
            }
        }
        return fold;
    }

    /** The rows whose (aligned) fold is g, or is not g if {@code complement}. */
    private static int[] pick(int[] rows, int[] fold, int g, boolean complement) {
        return java.util.stream.IntStream.range(0, rows.length).filter(i -> (fold[i] == g) != complement)
                .map(i -> rows[i]).toArray();
    }

    /**
     * One pricing problem of column generation over rules, solved exactly by DNFCover with K = 1 on the parameterised
     * literals of the chosen vocabulary: minimise rc(c) = gamma * (1 + |c|) + sum of w_t over the rows t covered by c,
     * over conjunctions c of at most {@code --maxlen} literals, with the row weights w_t of {@code --weights F} (one
     * number per line, in the order of the data rows; BRBP uses w_t = fp_t - u_t). The weights
     * are scaled by {@code --scale} (default 10000) and rounded safely -- gains (w_t < 0) up, costs down, gamma exact
     * when gamma * scale is an integer -- so the rounded rc of any conjunction is at most its true rc and a
     * non-negative rounded minimum certifies that no column has a negative reduced cost. The true rc of the returned
     * conjunction is recomputed from the unrounded weights. Prints
     * {@code pricing,rounded_min_rc,true_rc,literals,optimal,time_s,nodes} and the conjunction.
     */
    private void pricing() throws IOException {
        Dataset d = dataset();
        String view = get("views", "numeric").split(",")[0];
        Vocabulary voc = vocabulary(d, view, d.allRows());
        MonotoneLiteral[] lits = voc.literals(d, d.allRows());
        double[] w = Files.readAllLines(Path.of(get("weights", "weights.txt"))).stream()
                .filter(l -> !l.isBlank()).mapToDouble(Double::parseDouble).toArray();
        if (w.length != d.nbRows()) {
            throw new IllegalArgumentException(w.length + " weights for " + d.nbRows() + " rows");
        }
        double scale = Double.parseDouble(get("scale", "10000"));
        double gamma = Double.parseDouble(get("gamma", "2"));
        int[] wPos = new int[w.length];
        int[] wNeg = new int[w.length];
        for (int t = 0; t < w.length; t++) {
            if (w[t] < 0) {
                wPos[t] = (int) Math.ceil(-w[t] * scale - 1e-9); // gain rounded up
            } else if (w[t] > 0) {
                wNeg[t] = (int) Math.floor(w[t] * scale + 1e-9); // cost rounded down
            }
        }
        CoverData data = CoverData.of(lits, wPos, wNeg).mergeDuplicates();
        DNFLearner.Config c = new DNFLearner.Config();
        c.maxRules = 1;
        c.fnWeight = 1;
        c.fpWeight = 1;
        c.literalWeight = (int) Math.round(gamma * scale);
        c.ruleWeight = c.literalWeight;
        c.maxLiteralsPerRule = has("maxlen") ? getInt("maxlen", 5) : null;
        c.exclusionBound = has("exclusion");
        c.extensionBound = has("extension");
        c.search = SearchKind.valueOf(get("search", c.search.name()).toUpperCase(Locale.ROOT));
        c.timeLimitMs = (long) (Double.parseDouble(get("time", "60")) * 1000);
        c.threads = getInt("threads", 1);
        long[] profile = has("profile") ? profile(data, c) : null;
        if (has("first")) {
            pricingFirst(data, lits, w, gamma, scale, c);
            printProfile(profile);
            return;
        }
        LearnedDNF r = DNFLearner.learn(data, c);
        long base = data.totalPos(); // objective of the empty rule set: every gain lost
        double rounded = r.solved() ? (r.objective() - base) / scale : Double.NaN;
        double trueRc = 0;
        int nbLits = 0;
        if (r.solved() && r.active()[0]) {
            for (int j = 0; j < lits.length; j++) {
                nbLits += r.theta()[0][j] < lits[j].top() ? 1 : 0;
            }
            trueRc = gamma * (1 + nbLits);
            for (int t = 0; t < w.length; t++) {
                boolean covered = true;
                for (int j = 0; j < lits.length && covered; j++) {
                    covered = lits[j].covers(t, r.theta()[0][j]);
                }
                if (covered) {
                    trueRc += w[t];
                }
            }
        }
        System.out.printf("pricing,%.6f,%.6f,%d,%s,%.3f,%d%n", rounded, trueRc, nbLits, r.optimal(), r.timeSec(),
                r.nodes());
        printProfile(profile);
        if (r.solved() && r.active()[0]) {
            System.out.print(r.describe(voc));
        }
    }

    /**
     * {@code --profile}: counts the nodes of the complete search (one rule) by the number of literals surely used
     * there (parameter upper bound below top); printed as {@code profile,f0,f1,...}.
     */
    private static long[] profile(CoverData data, DNFLearner.Config c) {
        long[] hist = new long[data.nbLiterals() + 1];
        c.onBuild = b -> b.model.getSolver().plugMonitor(new org.chocosolver.solver.search.loop.monitors.IMonitorOpenNode() {
            @Override
            public void beforeOpenNode() {
                int f = 0;
                org.chocosolver.solver.variables.IntVar[] th = b.x.theta()[0];
                for (int j = 0; j < th.length; j++) {
                    f += th[j].getUB() < data.top(j) ? 1 : 0;
                }
                hist[f]++;
            }
        });
        return hist;
    }

    private static void printProfile(long[] hist) {
        if (hist == null) {
            return;
        }
        int last = hist.length - 1;
        while (last > 0 && hist[last] == 0) {
            last--;
        }
        StringBuilder sb = new StringBuilder("profile");
        for (int f = 0; f <= last; f++) {
            sb.append(',').append(hist[f]);
        }
        System.out.println(sb);
    }

    /**
     * {@code pricing --first THETA}: time to the first conjunction of rounded reduced cost below -THETA, by the exact
     * search ({@code --method exact}, {@link DNFLearner#firstBelow}) or by local search ({@code --method ls},
     * {@link RuleLocalSearch}, from the empty rule only); prints
     * {@code pricing-first,method,found,rounded_rc,true_rc,literals,time_s,conclusive}.
     */
    private void pricingFirst(CoverData data, MonotoneLiteral[] lits, double[] w, double gamma, double scale,
                              DNFLearner.Config c) {
        double theta = Double.parseDouble(get("first", "1e-3"));
        long bound = data.totalPos() - (long) Math.ceil(theta * scale);
        String method = get("method", "exact");
        long start = System.nanoTime();
        int[] rule = null;
        long objective = 0;
        boolean conclusive;
        if (method.equals("ls")) {
            RuleLocalSearch ls = new RuleLocalSearch(data, c.literalWeight,
                    c.maxLiteralsPerRule != null ? c.maxLiteralsPerRule : data.nbLiterals()).pairMoves(!has("no-pairs"));
            // --ls-results N: keep searching until N rules below the bound (or the time limit), report the best
            List<RuleLocalSearch.Rule> found = ls.search(List.of(), bound, getInt("ls-results", 1), c.timeLimitMs,
                    getInt("seed", 0));
            if (!found.isEmpty()) {
                rule = found.get(0).theta();
                objective = found.get(0).objective();
            }
            conclusive = rule != null;
        } else {
            LearnedDNF r = DNFLearner.firstBelow(data, c, bound);
            if (r.solved() && r.active()[0]) {
                rule = r.theta()[0];
                objective = r.objective();
            }
            conclusive = r.solved() || r.optimal();
        }
        double seconds = (System.nanoTime() - start) / 1e9;
        double rounded = rule == null ? 0 : (objective - data.totalPos()) / scale;
        double trueRc = 0;
        int nbLits = 0;
        if (rule != null) {
            for (int j = 0; j < lits.length; j++) {
                nbLits += rule[j] < lits[j].top() ? 1 : 0;
            }
            trueRc = gamma * (1 + nbLits);
            for (int t = 0; t < w.length; t++) {
                boolean covered = true;
                for (int j = 0; j < lits.length && covered; j++) {
                    covered = lits[j].covers(t, rule[j]);
                }
                if (covered) {
                    trueRc += w[t];
                }
            }
        }
        System.out.printf("pricing-first,%s,%s,%.6f,%.6f,%d,%.3f,%s%n", method, rule != null, rounded, trueRc, nbLits,
                seconds, conclusive);
    }
}
