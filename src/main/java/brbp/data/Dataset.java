package brbp.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Random;

/**
 * A labelled table: numeric columns ({@code NaN} = missing) and categorical columns (codes, {@code -1} = missing),
 * and a binary label (positive class or not). Immutable.
 */
public final class Dataset {

    private final String name;
    private final String[] columns;
    private final boolean[] numeric;
    private final double[][] num;
    private final int[][] cat;
    private final String[][] categories;
    private final boolean[] positive;
    private final String positiveClass;

    private Dataset(String name, String[] columns, boolean[] numeric, double[][] num, int[][] cat,
                    String[][] categories, boolean[] positive, String positiveClass) {
        this.name = name;
        this.columns = columns;
        this.numeric = numeric;
        this.num = num;
        this.cat = cat;
        this.categories = categories;
        this.positive = positive;
        this.positiveClass = positiveClass;
    }

    /** Incremental construction, column by column. */
    public static final class Builder {
        private final String name;
        private final int nbRows;
        private final List<String> columns = new ArrayList<>();
        private final List<Boolean> numeric = new ArrayList<>();
        private final List<double[]> num = new ArrayList<>();
        private final List<int[]> cat = new ArrayList<>();
        private final List<String[]> categories = new ArrayList<>();
        private boolean[] positive;
        private String positiveClass = "positive";

        public Builder(String name, int nbRows) {
            this.name = name;
            this.nbRows = nbRows;
        }

        public Builder numeric(String column, double[] values) {
            check(values.length);
            columns.add(column);
            numeric.add(true);
            num.add(values.clone());
            cat.add(null);
            categories.add(null);
            return this;
        }

        /** Categorical column; {@code codes[r]} indexes {@code values}, -1 = missing. */
        public Builder categorical(String column, int[] codes, String[] values) {
            check(codes.length);
            for (int c : codes) {
                if (c < -1 || c >= values.length) {
                    throw new IllegalArgumentException("bad code " + c + " in column " + column);
                }
            }
            columns.add(column);
            numeric.add(false);
            num.add(null);
            cat.add(codes.clone());
            categories.add(values.clone());
            return this;
        }

        /** Categorical column from raw strings ({@code null}, "" or "?" = missing); values in order of appearance. */
        public Builder categorical(String column, String[] raw) {
            List<String> values = new ArrayList<>();
            int[] codes = new int[raw.length];
            for (int r = 0; r < raw.length; r++) {
                String s = raw[r];
                if (s == null || s.isEmpty() || s.equals("?")) {
                    codes[r] = -1;
                } else {
                    int i = values.indexOf(s);
                    if (i < 0) {
                        i = values.size();
                        values.add(s);
                    }
                    codes[r] = i;
                }
            }
            return categorical(column, codes, values.toArray(new String[0]));
        }

        public Builder labels(boolean[] positive, String positiveClass) {
            check(positive.length);
            this.positive = positive.clone();
            this.positiveClass = positiveClass;
            return this;
        }

        private void check(int len) {
            if (len != nbRows) {
                throw new IllegalArgumentException("column of length " + len + ", expected " + nbRows);
            }
        }

        public Dataset build() {
            Objects.requireNonNull(positive, "labels not set");
            int n = columns.size();
            boolean[] isNum = new boolean[n];
            for (int c = 0; c < n; c++) {
                isNum[c] = numeric.get(c);
            }
            return new Dataset(name, columns.toArray(new String[0]), isNum, num.toArray(new double[0][]),
                    cat.toArray(new int[0][]), categories.toArray(new String[0][]), positive, positiveClass);
        }
    }

    public String name() {
        return name;
    }

    public int nbRows() {
        return positive.length;
    }

    public int nbColumns() {
        return columns.length;
    }

    public String column(int c) {
        return columns[c];
    }

    /** Index of a column by name, or -1. */
    public int columnIndex(String column) {
        for (int c = 0; c < columns.length; c++) {
            if (columns[c].equals(column)) {
                return c;
            }
        }
        return -1;
    }

    public boolean isNumeric(int c) {
        return numeric[c];
    }

    public double num(int c, int r) {
        return num[c][r];
    }

    /** Copy of a numeric column. */
    public double[] numColumn(int c) {
        return num[c].clone();
    }

    public int cat(int c, int r) {
        return cat[c][r];
    }

    public String[] categories(int c) {
        return categories[c].clone();
    }

    /** Name of category {@code code} of column {@code c} (no copy). */
    public String category(int c, int code) {
        return categories[c][code];
    }

    public boolean positive(int r) {
        return positive[r];
    }

    public boolean[] labels() {
        return positive.clone();
    }

    public String positiveClass() {
        return positiveClass;
    }

    public int nbPositive() {
        int p = 0;
        for (boolean b : positive) {
            p += b ? 1 : 0;
        }
        return p;
    }

    /** All row indices. */
    public int[] allRows() {
        int[] r = new int[nbRows()];
        Arrays.setAll(r, i -> i);
        return r;
    }

    /**
     * Stratified k-fold assignment: {@code fold[r]} in {@code [0, k)}; positives and negatives are shuffled
     * separately (seeded) and dealt round-robin.
     */
    public int[] stratifiedFolds(int k, long seed) {
        Random rnd = new Random(seed);
        int[] fold = new int[nbRows()];
        for (boolean cls : new boolean[]{true, false}) {
            List<Integer> rows = new ArrayList<>();
            for (int r = 0; r < nbRows(); r++) {
                if (positive[r] == cls) {
                    rows.add(r);
                }
            }
            java.util.Collections.shuffle(rows, rnd);
            for (int i = 0; i < rows.size(); i++) {
                fold[rows.get(i)] = i % k;
            }
        }
        return fold;
    }

    /** Rows whose fold is (or is not, if {@code complement}) the given one. */
    public static int[] rowsOfFold(int[] fold, int f, boolean complement) {
        return java.util.stream.IntStream.range(0, fold.length)
                .filter(r -> (fold[r] == f) != complement).toArray();
    }

    @Override
    public String toString() {
        return name + " (" + nbRows() + " rows, " + nbColumns() + " columns, " + nbPositive() + " positive)";
    }
}
