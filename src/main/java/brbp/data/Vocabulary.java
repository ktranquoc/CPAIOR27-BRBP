package brbp.data;

import brbp.cover.CoverData;
import brbp.cover.MonotoneLiteral;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A list of literal definitions that can be evaluated on any row of a {@link Dataset}, so that a DNF learned on
 * training rows can be applied to test rows with the same parameter meaning. {@link #coverData} turns the
 * definitions into the {@link MonotoneLiteral}s of a {@code DNFCover} constraint over a subset of rows.
 */
public final class Vocabulary {

    /** A monotone literal family defined on dataset rows. */
    public interface LiteralDef {
        /** Family name (attribute or relation). */
        String name();

        MonotoneLiteral.Kind kind();

        /** Parameter value meaning "unused". */
        int top();

        /** Entry index of row {@code r}: the literal with parameter v is satisfied iff {@code entry <= v}. */
        int entry(Dataset d, int r);

        /** Condition for parameter {@code v < top}. */
        String describe(int v);
    }

    /**
     * {@code column = value} (or its negation {@code column != value}); missing values satisfy neither. The category
     * is matched by its name, so the definition can be applied to another dataset with the same columns (category
     * codes depend on the order of appearance in each dataset).
     */
    public record Item(int col, String value, boolean negated, String label) implements LiteralDef {
        @Override
        public String name() {
            return label;
        }

        @Override
        public MonotoneLiteral.Kind kind() {
            return negated ? MonotoneLiteral.Kind.NOT_ITEM : MonotoneLiteral.Kind.ITEM;
        }

        @Override
        public int top() {
            return 1;
        }

        @Override
        public int entry(Dataset d, int r) {
            int c = d.cat(col, r);
            if (c < 0) {
                return 1;
            }
            return d.category(col, c).equals(value) != negated ? 0 : 1;
        }

        @Override
        public String describe(int v) {
            return negated ? "not(" + label + ")" : label;
        }
    }

    /** {@code x <= theta} (cuts increasing) or {@code x >= theta} (cuts decreasing) on a numeric column. */
    public record Threshold(String attr, int col, double[] cuts, boolean leq) implements LiteralDef {
        @Override
        public String name() {
            return attr;
        }

        @Override
        public MonotoneLiteral.Kind kind() {
            return leq ? MonotoneLiteral.Kind.LEQ : MonotoneLiteral.Kind.GEQ;
        }

        @Override
        public int top() {
            return cuts.length;
        }

        @Override
        public int entry(Dataset d, int r) {
            double x = d.num(col, r);
            return Double.isNaN(x) ? cuts.length : firstSatisfied(x, cuts, leq);
        }

        @Override
        public String describe(int v) {
            return attr + (leq ? " <= " : " >= ") + MonotoneLiteral.fmt(cuts[v]);
        }
    }

    /** Arithmetic relation {@code x_a - c*x_b <= theta} or {@code >= theta} between two numeric columns. */
    public record Relation(String name, int colA, int colB, double coef, double[] cuts, boolean leq) implements LiteralDef {
        @Override
        public MonotoneLiteral.Kind kind() {
            return leq ? MonotoneLiteral.Kind.REL_LEQ : MonotoneLiteral.Kind.REL_GEQ;
        }

        @Override
        public int top() {
            return cuts.length;
        }

        double value(Dataset d, int r) {
            return d.num(colA, r) - coef * d.num(colB, r);
        }

        @Override
        public int entry(Dataset d, int r) {
            double g = value(d, r);
            return Double.isNaN(g) ? cuts.length : firstSatisfied(g, cuts, leq);
        }

        @Override
        public String describe(int v) {
            return name + (leq ? " <= " : " >= ") + MonotoneLiteral.fmt(cuts[v]);
        }
    }

    /**
     * Chain of nested binary item columns, ordered from the tightest to the loosest (e.g. the CP4IM items
     * {@code age <= 42.5}, {@code age <= 47.5}, ...): entry = first item of the chain present in the row.
     */
    public record ItemChain(String attr, int[] cols, String[] labels, MonotoneLiteral.Kind kind) implements LiteralDef {
        @Override
        public String name() {
            return attr;
        }

        @Override
        public int top() {
            return cols.length;
        }

        @Override
        public int entry(Dataset d, int r) {
            for (int v = 0; v < cols.length; v++) {
                if (d.cat(cols[v], r) == 1) {
                    return v;
                }
            }
            return cols.length;
        }

        @Override
        public String describe(int v) {
            return labels[v];
        }
    }

    static int firstSatisfied(double x, double[] cuts, boolean leq) {
        int lo = 0;
        int hi = cuts.length;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (leq ? x <= cuts[mid] : x >= cuts[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }

    private final List<LiteralDef> defs;

    private Vocabulary(List<LiteralDef> defs) {
        this.defs = List.copyOf(defs);
    }

    public static Vocabulary of(List<LiteralDef> defs) {
        return new Vocabulary(defs);
    }

    public List<LiteralDef> defs() {
        return defs;
    }

    public int size() {
        return defs.size();
    }

    public LiteralDef def(int j) {
        return defs.get(j);
    }

    /** Concatenation of two vocabularies over the same dataset. */
    public Vocabulary concat(Vocabulary other) {
        List<LiteralDef> l = new ArrayList<>(defs);
        l.addAll(other.defs);
        return new Vocabulary(l);
    }

    // ------------------------------------------------------------------ evaluation

    /** The monotone literals over the given rows. */
    public MonotoneLiteral[] literals(Dataset d, int[] rows) {
        MonotoneLiteral[] lits = new MonotoneLiteral[defs.size()];
        for (int j = 0; j < defs.size(); j++) {
            LiteralDef def = defs.get(j);
            int[] t = new int[rows.length];
            for (int i = 0; i < rows.length; i++) {
                t[i] = def.entry(d, rows[i]);
            }
            String[] labels = new String[def.top()];
            for (int v = 0; v < def.top(); v++) {
                labels[v] = def.describe(v);
            }
            lits[j] = MonotoneLiteral.of(def.name(), def.kind(), def.top(), t, labels);
        }
        return lits;
    }

    /** Cover data (unit weights) of the given rows. */
    public CoverData coverData(Dataset d, int[] rows) {
        boolean[] pos = new boolean[rows.length];
        for (int i = 0; i < rows.length; i++) {
            pos[i] = d.positive(rows[i]);
        }
        return CoverData.ofLabels(literals(d, rows), pos);
    }

    /** True iff row {@code r} satisfies the conjunction {@code theta} (one parameter per definition). */
    public boolean satisfies(Dataset d, int r, int[] theta) {
        for (int j = 0; j < defs.size(); j++) {
            LiteralDef def = defs.get(j);
            if (theta[j] < def.top() && def.entry(d, r) > theta[j]) {
                return false;
            }
        }
        return true;
    }

    /** Readable conjunction. */
    public String describe(int[] theta) {
        StringBuilder sb = new StringBuilder();
        for (int j = 0; j < defs.size(); j++) {
            if (theta[j] < defs.get(j).top()) {
                if (sb.length() > 0) {
                    sb.append(" AND ");
                }
                sb.append(defs.get(j).describe(theta[j]));
            }
        }
        return sb.length() == 0 ? "true" : sb.toString();
    }

    // ------------------------------------------------------------------ builders

    /**
     * Generic table: {@code x <= theta} and {@code x >= theta} for every numeric column (cuts computed on {@code rows});
     * {@code col = v} for every category, plus {@code col != v} when {@code negations} and the column has at least 3
     * categories (a conjunction of {@code !=} literals is a set condition {@code col in S}).
     */
    public static Vocabulary attributes(Dataset d, int[] rows, CutStrategy cuts, boolean negations) {
        boolean[] pos = new boolean[rows.length];
        for (int i = 0; i < rows.length; i++) {
            pos[i] = d.positive(rows[i]);
        }
        List<LiteralDef> l = new ArrayList<>();
        for (int c = 0; c < d.nbColumns(); c++) {
            if (d.isNumeric(c)) {
                double[] x = new double[rows.length];
                for (int i = 0; i < rows.length; i++) {
                    x[i] = d.num(c, rows[i]);
                }
                double[] cut = cuts.cuts(x, pos);
                if (cut.length > 0) {
                    l.add(new Threshold(d.column(c), c, cut, true));
                    l.add(new Threshold(d.column(c), c, reversed(cut), false));
                }
            } else {
                String[] cats = d.categories(c);
                for (String cat : cats) {
                    l.add(new Item(c, cat, false, d.column(c) + " = " + cat));
                    if (negations && cats.length >= 3) {
                        l.add(new Item(c, cat, true, d.column(c) + " = " + cat));
                    }
                }
            }
        }
        return new Vocabulary(l);
    }

    /**
     * Relation literals {@code x_a - c*x_b <= theta} and {@code >= theta} for the given numeric column pairs and
     * coefficients, with cuts computed on {@code rows}.
     */
    public static Vocabulary relations(Dataset d, int[] rows, int[][] pairs, double[] coefs, CutStrategy cuts) {
        boolean[] pos = new boolean[rows.length];
        for (int i = 0; i < rows.length; i++) {
            pos[i] = d.positive(rows[i]);
        }
        List<LiteralDef> l = new ArrayList<>();
        for (int[] p : pairs) {
            if (!d.isNumeric(p[0]) || !d.isNumeric(p[1])) {
                throw new IllegalArgumentException("relations need numeric columns");
            }
            for (double c : coefs) {
                String name = d.column(p[0]) + " - " + (c == 1 ? "" : MonotoneLiteral.fmt(c) + "*") + d.column(p[1]);
                double[] g = new double[rows.length];
                for (int i = 0; i < rows.length; i++) {
                    g[i] = d.num(p[0], rows[i]) - c * d.num(p[1], rows[i]);
                }
                double[] cut = cuts.cuts(g, pos);
                if (cut.length > 0) {
                    l.add(new Relation(name, p[0], p[1], c, cut, true));
                    l.add(new Relation(name, p[0], p[1], c, reversed(cut), false));
                }
            }
        }
        return new Vocabulary(l);
    }

    /** All pairs of distinct numeric columns. */
    public static int[][] numericPairs(Dataset d) {
        List<int[]> p = new ArrayList<>();
        for (int a = 0; a < d.nbColumns(); a++) {
            for (int b = a + 1; b < d.nbColumns(); b++) {
                if (d.isNumeric(a) && d.isNumeric(b)) {
                    p.add(new int[]{a, b});
                }
            }
        }
        return p.toArray(new int[0][]);
    }

    private static double[] reversed(double[] a) {
        double[] r = new double[a.length];
        for (int i = 0; i < a.length; i++) {
            r[i] = a[a.length - 1 - i];
        }
        return r;
    }

    /** CP4IM itemset view: one binary item per column (and its negation when {@code negations}). */
    public static Vocabulary cp4imItems(Dataset d, boolean negations) {
        List<LiteralDef> l = new ArrayList<>();
        for (int c = 0; c < d.nbColumns(); c++) {
            l.add(new Item(c, "1", false, d.column(c)));
            if (negations) {
                l.add(new Item(c, "1", true, d.column(c)));
            }
        }
        return new Vocabulary(l);
    }

    private static final Pattern LE = Pattern.compile("^(.*) = '\\(-inf-(.+)\\]'$");
    private static final Pattern GT = Pattern.compile("^(.*) = '\\((.+)-inf\\)'$");
    private static final Pattern EQ = Pattern.compile("^(.*) = (.*)$");

    /**
     * CP4IM chain view: the threshold items of each numeric attribute ({@code attr = '(-inf-c]'} and
     * {@code attr = '(c-inf)'}) are grouped into two chain literals {@code attr <= theta} and {@code attr > theta};
     * the other items {@code attr = value} stay binary items, and when {@code negations} holds and the attribute
     * has at least 3 values, their negations are added (set conditions). A group whose items are not nested on
     * the data falls back to separate items.
     */
    public static Vocabulary cp4imChains(Dataset d, boolean negations) {
        Map<String, List<double[]>> le = new LinkedHashMap<>();
        Map<String, List<double[]>> gt = new LinkedHashMap<>();
        Map<String, List<Integer>> eq = new LinkedHashMap<>();
        List<Integer> plain = new ArrayList<>();
        for (int c = 0; c < d.nbColumns(); c++) {
            String name = d.column(c);
            Matcher m;
            if ((m = LE.matcher(name)).matches() && parses(m.group(2))) {
                le.computeIfAbsent(m.group(1), k -> new ArrayList<>()).add(new double[]{Double.parseDouble(m.group(2)), c});
            } else if ((m = GT.matcher(name)).matches() && parses(m.group(2))) {
                gt.computeIfAbsent(m.group(1), k -> new ArrayList<>()).add(new double[]{Double.parseDouble(m.group(2)), c});
            } else if ((m = EQ.matcher(name)).matches()) {
                eq.computeIfAbsent(m.group(1), k -> new ArrayList<>()).add(c);
            } else {
                plain.add(c);
            }
        }
        List<LiteralDef> l = new ArrayList<>();
        for (Map.Entry<String, List<double[]>> en : le.entrySet()) {
            addChain(d, l, en.getKey(), en.getValue(), true);
        }
        for (Map.Entry<String, List<double[]>> en : gt.entrySet()) {
            addChain(d, l, en.getKey(), en.getValue(), false);
        }
        for (Map.Entry<String, List<Integer>> en : eq.entrySet()) {
            List<Integer> cols = en.getValue();
            for (int c : cols) {
                l.add(new Item(c, "1", false, d.column(c)));
                if (negations && cols.size() >= 3) {
                    l.add(new Item(c, "1", true, d.column(c)));
                }
            }
        }
        for (int c : plain) {
            l.add(new Item(c, "1", false, d.column(c)));
            if (negations) {
                l.add(new Item(c, "1", true, d.column(c)));
            }
        }
        return new Vocabulary(l);
    }

    private static boolean parses(String s) {
        try {
            Double.parseDouble(s);
            return true;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    private static void addChain(Dataset d, List<LiteralDef> out, String attr, List<double[]> items, boolean leq) {
        List<double[]> sorted = new ArrayList<>(items);
        // tightest first: increasing cut for "<=", decreasing cut for ">"
        sorted.sort((a, b) -> leq ? Double.compare(a[0], b[0]) : Double.compare(b[0], a[0]));
        int[] cols = new int[sorted.size()];
        String[] labels = new String[sorted.size()];
        for (int v = 0; v < cols.length; v++) {
            cols[v] = (int) sorted.get(v)[1];
            labels[v] = attr + (leq ? " <= " : " > ") + MonotoneLiteral.fmt(sorted.get(v)[0]);
        }
        if (nested(d, cols)) {
            out.add(new ItemChain(attr, cols, labels, leq ? MonotoneLiteral.Kind.LEQ : MonotoneLiteral.Kind.GEQ));
        } else {
            for (int c : cols) {
                out.add(new Item(c, "1", false, d.column(c)));
            }
        }
    }

    /** True iff, on every row, having item {@code cols[v]} implies having every later item of the chain. */
    static boolean nested(Dataset d, int[] cols) {
        for (int r = 0; r < d.nbRows(); r++) {
            boolean seen = false;
            for (int col : cols) {
                boolean has = d.cat(col, r) == 1;
                if (seen && !has) {
                    return false;
                }
                seen |= has;
            }
        }
        return true;
    }

    /** Number of definitions of each kind (for reporting). */
    public Map<MonotoneLiteral.Kind, Integer> kindCounts() {
        Map<MonotoneLiteral.Kind, Integer> m = new LinkedHashMap<>();
        for (LiteralDef def : defs) {
            m.merge(def.kind(), 1, Integer::sum);
        }
        return Collections.unmodifiableMap(m);
    }
}
