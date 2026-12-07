package brbp.learn;

import brbp.cover.CoverData;

import java.util.ArrayList;
import java.util.List;

/**
 * Regularisation path of the \lambda regime: for every \lambda \ge 0, a DNF minimising {@code err + \lambda \cdot size}, where {@code err} is
 * the weighted error ({@code fn \cdot FN + fp \cdot FP}) and {@code size} the number of literals plus the number of rules, from a
 * few exact epsilon-constraint solves and a lower convex hull (the "convex hull trick").
 *
 * <p>Every DNF {@code D} is a line in \lambda, {@code cost_D(\lambda) = err(D) + \lambda \cdot size(D)}, and the optimum over all DNFs is
 * their lower envelope, a concave piecewise-linear function of \lambda. With {@code e(s) = min{err(D) : size(D) \le s}},
 * solved exactly for {@code s = 0, 1, 2, \dots} until {@code e(s) = 0} or {@code s = maxSize},
 * {@code min_D cost_D(\lambda) = min_s e(s) + \lambda \cdot s} (a DNF of size s has at least e(s) errors), and only the vertices of the
 * lower convex hull of the points {@code (s, e(s))} can be optimal: the hull vertex {@code i} is optimal for \lambda between
 * the slopes of its two hull edges, {@code breaks[i] = (e_i - e_{i+1}) / (s_{i+1} - s_i)} (decreasing in i). A query
 * is a binary search on the breakpoints. The path is exact when every solve is proven optimal ({@link #exact()});
 * otherwise the timed-out points are only upper bounds on {@code e(s)}.
 */
public final class RegularizationPath {

    /** A point of the error--size front: the best DNF found with at most {@code bound} of size. */
    public record Point(int bound, int size, long errors, LearnedDNF dnf) {
    }

    private final List<Point> front;
    private final List<Point> hull;
    private final double[] breaks;
    private final boolean exact;

    private RegularizationPath(List<Point> points, boolean exact) {
        // Pareto front: sizes increasing, errors strictly decreasing (with timed-out solves the size of a DNF found
        // under a larger bound can be smaller, so sort first)
        List<Point> sorted = new ArrayList<>(points);
        sorted.sort(java.util.Comparator.comparingInt(Point::size).thenComparingLong(Point::errors));
        List<Point> front = new ArrayList<>();
        for (Point p : sorted) {
            if (front.isEmpty() || p.errors() < front.get(front.size() - 1).errors()) {
                front.add(p);
            }
        }
        this.front = front;
        this.exact = exact;
        this.hull = lowerHull(front);
        this.breaks = new double[hull.size()];
        for (int i = 0; i + 1 < hull.size(); i++) {
            Point a = hull.get(i);
            Point b = hull.get(i + 1);
            breaks[i] = (double) (a.errors() - b.errors()) / (b.size() - a.size());
        }
    }

    /**
     * Solves {@code min err s.t. size \le s} for {@code s = 0, 1, \dots, maxSize} (stopping at zero error) with the
     * learner configured by {@code base} (its error weights, number of rules, time limit, \dots; its literal and rule
     * weights are ignored).
     */
    public static RegularizationPath compute(CoverData data, DNFLearner.Config base, int maxSize) {
        List<Point> points = new ArrayList<>();
        boolean exact = true;
        long best = Long.MAX_VALUE;
        for (int s = 0; s <= maxSize; s++) {
            DNFLearner.Config c = base.copy();
            c.literalWeight = 0;
            c.ruleWeight = 0;
            c.maxSize = s;
            LearnedDNF r = DNFLearner.learn(data, c);
            if (!r.solved()) {
                exact = false;
                continue;
            }
            exact &= r.optimal();
            long err = r.objective();
            int size = r.nbLiterals() + r.nbRules();
            if (err < best) {
                best = err;
                points.add(new Point(s, size, err, r));
            }
            if (err == 0) {
                break;
            }
        }
        return new RegularizationPath(points, exact);
    }

    /** Builds a path from given points (tests). */
    static RegularizationPath of(List<Point> points) {
        return new RegularizationPath(points, true);
    }

    /** Lower convex hull of points sorted by increasing size and decreasing errors (monotone chain). */
    static List<Point> lowerHull(List<Point> points) {
        List<Point> h = new ArrayList<>();
        for (Point p : points) {
            // same size: keep the fewer errors
            if (!h.isEmpty() && h.get(h.size() - 1).size() == p.size()) {
                if (p.errors() < h.get(h.size() - 1).errors()) {
                    h.remove(h.size() - 1);
                } else {
                    continue;
                }
            }
            while (h.size() >= 2) {
                Point a = h.get(h.size() - 2);
                Point b = h.get(h.size() - 1);
                // b is on or above the segment a--p: (e_b - e_a)(s_p - s_a) \ge (e_p - e_a)(s_b - s_a)
                if ((b.errors() - a.errors()) * (long) (p.size() - a.size())
                        >= (p.errors() - a.errors()) * (long) (b.size() - a.size())) {
                    h.remove(h.size() - 1);
                } else {
                    break;
                }
            }
            h.add(p);
        }
        return h;
    }

    /** The error--size front (sizes increasing, errors strictly decreasing). */
    public List<Point> front() {
        return front;
    }

    /** The \lambda-optimal points, from the largest \lambda (smallest size) to \lambda = 0. */
    public List<Point> hull() {
        return hull;
    }

    /** {@code breaks()[i]}: the \lambda below which {@code hull()[i + 1]} is better than {@code hull()[i]}. */
    public double[] breaks() {
        return breaks.clone();
    }

    /** Whether every epsilon-constraint solve was proven optimal. */
    public boolean exact() {
        return exact;
    }

    /** The hull point optimal for \lambda (the smallest one at a tie): binary search on the breakpoints. */
    public Point select(double lambda) {
        int lo = 0;
        int hi = hull.size() - 1;
        while (lo < hi) { // first i with lambda >= breaks[i] (breaks decreasing, breaks[last] = 0)
            int mid = (lo + hi) >>> 1;
            if (lambda >= breaks[mid]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return hull.get(lo);
    }
}
