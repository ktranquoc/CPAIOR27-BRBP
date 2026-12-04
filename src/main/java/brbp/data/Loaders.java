package brbp.data;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Readers for the data formats found in this workspace. */
public final class Loaders {

    private Loaders() {
    }

    private static final Pattern ITEM_LINE = Pattern.compile("^@(\\d+):\\s*(.*)$");
    private static final Pattern CLASS_LINE = Pattern.compile("^@class:\\s*1='([^']*)'.*$");

    /**
     * CP4IM transactional format ({@code data/cp4im/*.txt}): header lines {@code @i: name}, a line
     * {@code @class: 1='label' 0={...}}, then {@code @data} and one transaction per line whose last number is the
     * class (1 = positive). Each item becomes a categorical column with values {@code {"0","1"}}; code 1 means
     * the transaction contains the item. Item names are unescaped ({@code \'} becomes {@code '}).
     */
    public static Dataset cp4im(Path file) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        Map<Integer, String> items = new TreeMap<>();
        String positiveClass = "1";
        List<int[]> transactions = new ArrayList<>();
        List<Boolean> labels = new ArrayList<>();
        boolean data = false;
        for (String raw : lines) {
            String line = raw.strip();
            if (line.isEmpty()) {
                continue;
            }
            if (!data) {
                Matcher m = ITEM_LINE.matcher(line);
                if (m.matches()) {
                    items.put(Integer.parseInt(m.group(1)), m.group(2).replace("\\'", "'").strip());
                    continue;
                }
                Matcher c = CLASS_LINE.matcher(line);
                if (c.matches()) {
                    positiveClass = c.group(1);
                    continue;
                }
                if (line.startsWith("@data")) {
                    data = true;
                }
                continue;
            }
            String[] tok = line.split("\\s+");
            int[] t = new int[tok.length - 1];
            for (int i = 0; i < t.length; i++) {
                t[i] = Integer.parseInt(tok[i]);
            }
            transactions.add(t);
            labels.add(Integer.parseInt(tok[tok.length - 1]) == 1);
        }
        int nbItems = items.isEmpty() ? 0 : items.keySet().stream().mapToInt(Integer::intValue).max().getAsInt() + 1;
        int rows = transactions.size();
        int[][] codes = new int[nbItems][rows];
        for (int r = 0; r < rows; r++) {
            for (int i : transactions.get(r)) {
                if (i < 0 || i >= nbItems) {
                    throw new IOException("item " + i + " out of range in " + file);
                }
                codes[i][r] = 1;
            }
        }
        String name = file.getFileName().toString().replaceFirst("\\.txt$", "");
        Dataset.Builder b = new Dataset.Builder(name, rows);
        for (int i = 0; i < nbItems; i++) {
            b.categorical(items.getOrDefault(i, "item" + i), codes[i], new String[]{"0", "1"});
        }
        boolean[] pos = new boolean[rows];
        for (int r = 0; r < rows; r++) {
            pos[r] = labels.get(r);
        }
        return b.labels(pos, positiveClass).build();
    }

    /**
     * Orange {@code .tab} format (three header lines: names, types, flags). Columns typed {@code c}/{@code continuous} are numeric, the
     * others categorical; the column flagged {@code class} is the label; {@code meta}/{@code ignore} columns are
     * dropped. Missing values: {@code ?} or empty.
     *
     * @param positiveClass class value that defines the positive examples
     */
    public static Dataset orangeTab(Path file, String positiveClass) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        if (lines.size() < 3) {
            throw new IOException("not an Orange .tab file: " + file);
        }
        String[] names = lines.get(0).split("\t", -1);
        String[] types = pad(lines.get(1).split("\t", -1), names.length);
        String[] flags = pad(lines.get(2).split("\t", -1), names.length);
        List<String[]> rows = new ArrayList<>();
        for (int i = 3; i < lines.size(); i++) {
            if (!lines.get(i).isBlank()) {
                rows.add(pad(lines.get(i).split("\t", -1), names.length));
            }
        }
        int classCol = -1;
        for (int c = 0; c < names.length; c++) {
            if (flags[c].strip().equals("class")) {
                classCol = c;
            }
        }
        if (classCol < 0) {
            throw new IOException("no class column in " + file);
        }
        String name = file.getFileName().toString().replaceFirst("\\.tab$", "");
        Dataset.Builder b = new Dataset.Builder(name, rows.size());
        for (int c = 0; c < names.length; c++) {
            String flag = flags[c].strip();
            if (c == classCol || flag.equals("meta") || flag.equals("m") || flag.equals("i") || flag.equals("ignore")) {
                continue;
            }
            String type = types[c].strip();
            String[] raw = new String[rows.size()];
            for (int r = 0; r < rows.size(); r++) {
                raw[r] = rows.get(r)[c].strip();
            }
            if (type.equals("c") || type.equals("continuous")) {
                b.numeric(names[c].strip(), parseNumbers(raw));
            } else {
                b.categorical(names[c].strip(), raw);
            }
        }
        boolean[] pos = new boolean[rows.size()];
        for (int r = 0; r < rows.size(); r++) {
            pos[r] = rows.get(r)[classCol].strip().equals(positiveClass);
        }
        return b.labels(pos, positiveClass).build();
    }

    /**
     * Comma-separated file with a header line. A column is numeric if every non-missing value parses as a number.
     * Double quotes around fields are removed.
     *
     * @param classColumn   name of the label column
     * @param positiveValue label value of the positive class
     */
    public static Dataset csv(Path file, String classColumn, String positiveValue) throws IOException {
        List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        String[] header = splitCsv(lines.get(0));
        List<String[]> rows = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            if (!lines.get(i).isBlank()) {
                rows.add(pad(splitCsv(lines.get(i)), header.length));
            }
        }
        int classCol = -1;
        for (int c = 0; c < header.length; c++) {
            if (header[c].equals(classColumn)) {
                classCol = c;
            }
        }
        if (classCol < 0) {
            throw new IOException("no column " + classColumn + " in " + file);
        }
        String name = file.getFileName().toString().replaceFirst("\\.csv$", "");
        Dataset.Builder b = new Dataset.Builder(name, rows.size());
        for (int c = 0; c < header.length; c++) {
            if (c == classCol) {
                continue;
            }
            String[] raw = new String[rows.size()];
            for (int r = 0; r < rows.size(); r++) {
                raw[r] = rows.get(r)[c];
            }
            if (allNumeric(raw)) {
                b.numeric(header[c], parseNumbers(raw));
            } else {
                b.categorical(header[c], raw);
            }
        }
        boolean[] pos = new boolean[rows.size()];
        for (int r = 0; r < rows.size(); r++) {
            pos[r] = rows.get(r)[classCol].equals(positiveValue);
        }
        return b.labels(pos, positiveValue).build();
    }

    static String[] splitCsv(String line) {
        List<String> out = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        boolean quoted = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (ch == '"') {
                if (quoted && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    cur.append('"');
                    i++;
                } else {
                    quoted = !quoted;
                }
            } else if (ch == ',' && !quoted) {
                out.add(cur.toString().strip());
                cur.setLength(0);
            } else {
                cur.append(ch);
            }
        }
        out.add(cur.toString().strip());
        return out.toArray(new String[0]);
    }

    private static boolean missing(String s) {
        return s == null || s.isEmpty() || s.equals("?") || s.equalsIgnoreCase("nan") || s.equalsIgnoreCase("na");
    }

    private static boolean allNumeric(String[] raw) {
        boolean any = false;
        for (String s : raw) {
            if (missing(s)) {
                continue;
            }
            try {
                Double.parseDouble(s);
                any = true;
            } catch (NumberFormatException e) {
                return false;
            }
        }
        return any;
    }

    private static double[] parseNumbers(String[] raw) {
        double[] x = new double[raw.length];
        for (int r = 0; r < raw.length; r++) {
            x[r] = missing(raw[r]) ? Double.NaN : Double.parseDouble(raw[r]);
        }
        return x;
    }

    private static String[] pad(String[] a, int n) {
        if (a.length >= n) {
            return a;
        }
        String[] b = java.util.Arrays.copyOf(a, n);
        for (int i = a.length; i < n; i++) {
            b[i] = "";
        }
        return b;
    }
}
