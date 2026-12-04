"""Branch-and-price for Boolean rule sets: a certified optimal DNF over all conjunctions of at
most max_len items.

Every node solves the LP relaxation of the master by column generation, with the exact pricing
over generators of ColumnGeneration:

    min  sum_{t in P} fn_t * xi_t + sum_c kappa(c) * w_c,    kappa(c) = fp(cov(c)) + gamma * (1 + |c|),
    s.t. xi_t + sum_{c : t in cov(c)} w_c >= 1   for every t in P,   w in {0, 1},

where fp(cov(c)) is the cost of the rows that conjunction c covers (n(c), their number of negative
rows, with unit costs).

Branching restricts covers only, so every node is again a cover-linear master priced over
generators. Two rules are applied, in this order:

1. Row coverage. For a row t whose LP coverage sum_{c : t in cov(c)} w_c lies in (0, 1), one child
   requires t to be covered (a covering constraint with an artificial slack) and the other
   forbids every conjunction covering t (a large positive pricing weight on t).
2. Cover class. If no row coverage lies in (0, 1) but some w_c is fractional, one child forces
   w_c >= 1 and the other forbids every conjunction with the cover of c. For gamma > 0 the forced
   conjunction is a shortest one with its cover: at a certified node a shorter one would have
   reduced cost at most -gamma.

Row branching alone may stall on a fractional set cover whose every row has LP coverage 0 or at
least 1; cover-class branching then applies, and there are finitely many covers. Artificial slacks cost
M = 1 + fp(all rows) + gamma * (1 + max_len), more than any column, so a positive artificial
slack at convergence proves a node infeasible.

Bounds. With rigorous=True and gamma > 0, the node bound holds for any duals ("Valid node bound
under a pricing tolerance" in the accompanying paper). Let the duals mu be clipped to [0, fn_t]
for a free positive row and to [0, M] for a row that must be covered, let eps bound -rc from above
over the allowed columns, let
E be the errors of the positive rows that the node leaves uncovered, and let D be the sum of the
clipped duals, plus max(rc, 0) over the forced columns, plus E. Every rule set of the node then
has a value of at least (D + eps * E / gamma) / (1 + eps / gamma). (Elsewhere in the code D names
the item matrix; the duals and this sum are the variables u and s.) With integer gamma and unit
error costs the bounds are rounded up; a node whose pricing reaches the deadline keeps its
parent's bound. Nodes are explored best-first, and incumbents come from integral node LPs and
from integer solves over the column pool.
"""

import heapq
import os
import math
import time

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack, identity

from .colgen import _bits, _cover, price_weighted
from .measures import chi2

PRICING_TOL = 1e-7   # a column is improving when its reduced cost is below -PRICING_TOL

try:  # SciPy's own HiGHS binding (the version pinned with SciPy), for the incremental master LP
    from scipy.optimize._highspy import _core as _hs
except ImportError:  # pragma: no cover
    _hs = None


class _Node:
    """A node of the search tree: the branching decisions taken on the way from the root.

    bound is a lower bound on every rule set in the node's subtree (its parent's LP value until the
    node is solved). A child copies its parent's decisions and adds one (`child`).

    >>> root = _Node()
    >>> left = root.child(1.5, covered=frozenset({3}))      # "row 3 must be covered"
    >>> right = root.child(1.5, uncovered=frozenset({3}))   # "no clause may cover row 3"
    >>> left.depth, sorted(left.covered), sorted(right.uncovered)
    (1, [3], [3])
    """

    def __init__(self, bound=-np.inf, depth=0, covered=frozenset(), uncovered=frozenset(), forced=frozenset(),
                 forbidden=frozenset()):
        self.bound, self.depth = bound, depth
        self.covered = covered        # rows that must be covered
        self.uncovered = uncovered    # rows no clause may cover
        self.forced = forced          # covers (bitsets) whose clause is selected
        self.forbidden = forbidden    # covers (bitsets) no selected clause may have

    def child(self, bound, **change):
        """A child node one level deeper, with the given lower bound and one decision set changed."""
        fields = dict(covered=self.covered, uncovered=self.uncovered, forced=self.forced, forbidden=self.forbidden)
        fields.update(change)
        return _Node(bound, self.depth + 1, **fields)


class _Master:
    """The restricted master LP of one node in a single HiGHS model: its rows are built once, the columns that column
    generation adds are appended, and each solve starts from the previous basis. solve() returns what
    scipy.optimize.linprog would (fun, x over the node's allowed columns then the slacks, success,
    ineqlin.marginals = -u), so that the node LP can be solved either way.

    Model layout: one row per covering constraint (sum of the covering columns + slack >= 1), one
    slack column per row (cost fn_t for a free positive row, the big M for a row the node requires
    to be covered), then the clause columns in the order they are added."""

    def __init__(self, bp, node, rows):
        self.bp, self.node, self.rows = bp, node, np.asarray(rows, dtype=int)
        R = len(rows)
        self.h = _hs._Highs()
        self.h.setOptionValue("output_flag", False)
        inf = _hs.kHighsInf
        self.h.addRows(R, np.ones(R), np.full(R, inf), 0, np.zeros(R, dtype=np.int32), np.zeros(0, dtype=np.int32),
                       np.zeros(0))
        slack_cost = np.concatenate([bp._fn[self.rows[:R - len(node.covered)]], np.full(len(node.covered), bp._big_m)])
        self.h.addCols(R, slack_cost, np.zeros(R), np.full(R, inf), R, np.arange(R, dtype=np.int32),
                       np.arange(R, dtype=np.int32), np.ones(R))
        self.col = {}             # pool index -> HiGHS column
        self.cost = {}            # pool index -> cost in the model
        self.forced = {bp._index[b] for b in node.forced}

    def sync(self, allowed):
        """Append the allowed pool columns not in the model yet, and update the costs of the shortened ones."""
        bp, new = self.bp, [k for k in allowed.tolist() if k not in self.col]
        changed = [k for k in self.cost if bp._cost[k] != self.cost[k]]
        if changed:
            self.h.changeColsCost(len(changed), np.array([self.col[k] for k in changed], dtype=np.int32),
                                  np.array([bp._cost[k] for k in changed], dtype=float))
            for k in changed:
                self.cost[k] = bp._cost[k]
        if not new:
            return
        starts, index = [], []
        for k in new:
            starts.append(len(index))
            index.extend(np.flatnonzero(bp._covers[k][self.rows]).tolist())
        base = self.h.getNumCol()
        costs = np.array([bp._cost[k] for k in new], dtype=float)
        lower = np.array([1.0 if k in self.forced else 0.0 for k in new])
        self.h.addCols(len(new), costs, lower, np.full(len(new), _hs.kHighsInf), len(index),
                       np.array(starts, dtype=np.int32), np.array(index, dtype=np.int32), np.ones(len(index)))
        for i, k in enumerate(new):
            self.col[k], self.cost[k] = base + i, bp._cost[k]

    def solve(self, allowed, deadline=None):
        """Re-optimize from the last basis; the result mimics scipy.optimize.linprog's."""
        from types import SimpleNamespace
        self.h.setOptionValue("time_limit", float("inf") if deadline is None else max(0.1, deadline - time.time()))
        self.h.run()
        ok = self.h.getModelStatus() == _hs.HighsModelStatus.kOptimal
        sol = self.h.getSolution()
        value = np.asarray(sol.col_value)
        R = len(self.rows)
        x = np.concatenate([value[[self.col[k] for k in allowed.tolist()]], value[:R]]) if ok else None
        return SimpleNamespace(fun=self.h.getInfo().objective_function_value if ok else np.inf, x=x, success=ok,
                               ineqlin=SimpleNamespace(marginals=-np.asarray(sol.row_dual) if ok else None))


class BranchAndPrice:
    """Rule set learning by branch-and-price with exact generator pricing.

    fit() returns the best rule set found and a certificate `lower` <= optimum <= `upper` over
    all conjunctions of up to max_len items; `optimal` is True when the search tree was
    exhausted. `root_lower` and `root_upper` are what column generation alone gives (the root LP
    bound, rounded up for integer objectives, and the integer master over the root columns).
    `time_budget` bounds the whole search, `time_limit` each integer solve, `node_limit` the
    number of nodes; every `ip_every` nodes the integer master over the whole column pool is
    solved again for a better incumbent.

    Parameters
    ----------
    gamma, max_len, n_columns, tiebreak, min_frac, class_weight : as in ColumnGeneration.
    time_budget : seconds for the whole search (None: no limit).
    time_limit : seconds for each integer solve over the pool.
    node_limit : maximum number of nodes (None: no limit).
    ip_every : solve the integer master over the pool every this many nodes (0: only at the root).
    lp : "incremental" (one HiGHS model per node, warm-started) or "linprog".
    rigorous : valid node bounds under a pricing tolerance, for any duals (default); False: the node LP value
        (valid up to the pricing and LP tolerances).
    bound_tol : the eps of the valid node bound before clipping (None: the pricing tolerance 1e-7 plus the
        rounding of the pricing weights, at most 1e-12 per row).
    lagrangian : price with one full search per iteration (every length at once, no early stop), whose
        minimum reduced cost gives a valid node bound at every iteration, before column generation
        converges (see `_lagrangian_bound`). A node is then closed as soon as that bound reaches the
        incumbent, and keeps it if the deadline stops its column generation.
    smoothing : Wentges' dual smoothing, alpha in [0, 1) (0: off; implies lagrangian). Pricing runs at
        alpha * center + (1 - alpha) * (LP duals), the center being the duals with the best Lagrangian
        bound so far at the node; when no column found there prices below zero at the LP duals (a
        mis-price), pricing runs again at the LP duals, so the node is certified as without smoothing.
    lagrangian_every : without smoothing, the full search (and the bound) runs at the first iteration of a
        node and every this many iterations; the others price as without lagrangian (short clauses first,
        stopping at the first length with new improving clauses), which is cheaper per call.
    early_stop : with lagrangian, stop a node's column generation once the rounded Lagrangian bound
        equals the rounded restricted LP value (integer objectives only): the node LP cannot bound
        better. The node then branches on a fractional row of the restricted LP; if it would need a
        cover-class branch, an artificial or an integral solution, column generation resumes.
    pricer : a replacement for the generator search, called as `price_weighted` (e.g. a
        `brbp.hybrid.DNFCoverPricer`); its attribute `tolerance`, if any, is the default bound_tol.

    Attributes set by fit()
    -----------------------
    selected : the learned rule set (list of clauses); upper : its objective.
    lower : certified lower bound on the optimum; optimal : True when lower == upper is proven.
    root_lower, root_upper : what column generation alone gives at the root.
    nodes, branches_row, branches_class, pricing_calls : search statistics.
    bound_nodes, bound_lowered, bound_worst : with rigorous bounds, the certified nodes, those whose
        rounded bound is below the rounded LP value, and the largest LP value minus bound.
    lagrangian_pruned, early_stopped, misprices : with lagrangian, the nodes closed by their
        Lagrangian bound before convergence, those whose column generation stopped early, and the
        mis-priced smoothed iterations.
    columns : every clause generated in the whole tree (the pool); seconds : wall time.

    Examples
    --------
    On the six-patient toy data the root LP is already integral: one node, no branching.

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> bp = BranchAndPrice(gamma=0.5).fit(D, y)
    >>> print(bp.selected, bp.lower, bp.upper, bp.optimal, bp.nodes)
    [(0,)] 2.0 2.0 True 1

    A case where column generation alone is not enough. Three sick patients (rows 0, 1, 2) and
    three items, each held by two of them (item 0: rows 0, 1; item 1: rows 1, 2; item 2: rows 0, 2),
    plus two healthy patients with no item. Each single-item rule costs gamma * 2 = 1.

    >>> D = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0], dtype=bool)
    >>> bp = BranchAndPrice(gamma=0.5).fit(D, y)

    At the root the LP takes every rule at weight 1/2: each patient is covered 1/2 + 1/2 = 1 times
    for a total cost of 1.5. No whole rule set costs that little (two rules: 2; one rule and one
    missed patient: 1 + 1 = 2; no rule: 3 missed patients), so 1.5 < 2 is a gap. (The certified root
    bound, valid for any duals, lies 3e-7 below the LP value 1.5: gamma = 0.5 is not an integer, so
    bounds are not rounded up.)

    >>> print(round(bp.root_lower, 6), bp.root_upper)
    1.5 2.0

    Every patient is covered exactly once by the LP (no fractional row), so the search branches on
    a rule's cover: here item 0's cover {0, 1}. The child that forces item 0 has LP value 2 (item 0
    plus missed patient 2); the child that forbids it keeps items 1 and 2 and also has LP value 2.
    No child can go below 2, so 2 is proven optimal after three nodes:

    >>> print(bp.selected, bp.lower, bp.upper, bp.optimal, bp.nodes, bp.branches_class)
    [(0,), (2,)] 2.0 2.0 True 3 1
    """

    def __init__(self, gamma=1.0, max_len=None, n_columns=10, time_budget=None, time_limit=60, node_limit=None,
                 ip_every=25, tiebreak=True, min_frac=0.0, class_weight=None, lp=None, rigorous=True,
                 bound_tol=None, lagrangian=False, smoothing=0.0, early_stop=True, lagrangian_every=1,
                 pricer=None):
        self.gamma = gamma
        self.max_len = max_len
        self.n_columns = n_columns
        self.time_budget = time_budget
        self.time_limit = time_limit
        self.node_limit = node_limit
        self.ip_every = ip_every
        self.tiebreak = tiebreak
        self.min_frac = min_frac
        self.class_weight = class_weight
        # "incremental" (_Master, the default) or "linprog" (one solve per iteration); the environment
        # variable BRBP_LP sets the default
        lp = lp or os.environ.get("BRBP_LP", "incremental")
        self.lp = lp if _hs is not None else "linprog"
        self.rigorous = rigorous
        self.bound_tol = bound_tol
        self.lagrangian = lagrangian or smoothing > 0
        self.smoothing = smoothing
        self.early_stop = early_stop
        self.lagrangian_every = max(1, int(lagrangian_every))
        self.pricer = pricer

    # column pool: one column per cover, kept at its shortest clause

    def _add(self, itemset):
        """Add a clause to the pool; True if it is new or shortens its cover's clause."""
        cover = _cover(self._D.T, itemset, self._n)
        bits = _bits(cover)
        cost = float(self._fp @ cover) + self.gamma * (1 + len(itemset))
        # The pool is indexed by cover, not by itemset: two clauses with the same cover are the same column for
        # the master (same coefficients up to the length term), and only the shorter one is worth keeping.
        # Cover-class branching forces or forbids a cover, i.e. one entry of this index.
        k = self._index.get(bits)
        if k is None:
            self._index[bits] = len(self.columns)
            self.columns.append(itemset)
            self._covers.append(cover)
            self._cover_bits.append(bits)
            self._cost.append(cost)
            return True
        if len(itemset) < len(self.columns[k]):
            self.columns[k], self._cost[k] = itemset, cost
            return True
        return False

    def _matrix(self):
        """Cover matrix of the pool, (n_rows, n_columns): C[t, k] is True when clause k covers row t."""
        return np.array(self._covers).T

    def _allowed(self, node, C):
        """Indices of the pool columns the node allows: none covers a row in node.uncovered and none
        has a cover in node.forbidden."""
        ok =np.ones(C.shape[1], dtype=bool)
        if node.uncovered:
            ok &= ~C[sorted(node.uncovered)].any(axis=0)
        if node.forbidden:
            ok &= np.array([b not in node.forbidden for b in self._cover_bits])
        return np.flatnonzero(ok)

    def _allowed_columns(self, node, start=0):
        """The pool columns from index `start` that the node allows (as _allowed, without the cover matrix)."""
        unc = np.array(sorted(node.uncovered), dtype=int)
        return [k for k in range(start, len(self.columns))
                if not (len(unc) and self._covers[k][unc].any()) and self._cover_bits[k] not in node.forbidden]

    # node LP and column generation

    def _lp(self, node, allowed, C, deadline=None):
        """Restricted master LP of a node: (lp, rows, const), or None if a forced clause is not allowed. With a
        deadline, HiGHS gets the time left (lp.success is False when it runs out)."""
        allowed_set = set(allowed.tolist())
        if any(self._index[b] not in allowed_set for b in node.forced):
            return None
        free = [i for i in self._pos if i not in node.covered and i not in node.uncovered]
        rows = free + sorted(node.covered)
        K, R = len(allowed), len(rows)
        cover = csr_matrix(C[np.ix_(rows, allowed)].astype(float)) if R else csr_matrix((0, K))
        A = hstack([-cover, -identity(R, format="csr")], format="csr")
        c = np.concatenate([np.asarray(self._cost)[allowed], self._fn[free], np.full(len(node.covered), self._big_m)])
        forced = {self._index[b] for b in node.forced}
        bounds = [(1, None) if k in forced else (0, None) for k in allowed.tolist()] + [(0, None)] * R
        options = {} if deadline is None else {"time_limit": max(0.1, deadline - time.time())}
        lp = linprog(c, A_ub=A if R else None, b_ub=-np.ones(R) if R else None, bounds=bounds, method="highs",
                     options=options)
        const = float(sum(self._fn[i] for i in node.uncovered))
        return lp, rows, const

    def _weights(self, node, lp, rows):
        """Pricing weights: fp_t - u_t, with u_t >= 0 the dual of row t's covering constraint."""
        weight = self._fp.copy()
        if rows:
            weight[rows] += lp.ineqlin.marginals      # marginals are -u_t for A x <= b rows
        if node.uncovered:
            # BRANCH "row t uncovered": a weight larger than every possible gain makes any clause covering t
            # price above zero, so pricing never returns one. Only the weights change, so the pricing problem
            # keeps its form and the search over generators stays exact at this node.
            weight[sorted(node.uncovered)] = 1 + np.abs(weight).sum() + self.gamma * (1 + self._max_len)
        return weight

    def _valid_bound(self, node, lp, allowed, rows, const, C):
        """Valid node bound: a lower bound on every rule set of a certified node, valid for any duals.

        u are the node LP's duals, mu in the paper (u_t >= 0 in exact arithmetic), clipped to [0, fn_t] for a free
        positive row and to [0, M] for a row that must be covered; eps is the pricing tolerance plus
        what the clipping can lower a reduced cost by, and at least the largest -rc over the pool
        columns the node allows.
        """
        u = -np.asarray(lp.ineqlin.marginals, dtype=float) if rows else np.zeros(0)
        upper = np.array([self._big_m if t in node.covered else self._fn[t] for t in rows], dtype=float)
        clipped = np.clip(u, 0.0, upper) if rows else u
        eps = self._bound_tol + float(np.clip(-u, 0.0, None).sum())
        rc = np.asarray(self._cost, dtype=float)[allowed]
        if rows:
            rc = rc - clipped @ C[np.ix_(rows, allowed)].astype(float)
        if len(rc):
            eps = max(eps, float(-rc.min()))
        forced = {self._index[b] for b in node.forced}
        at_forced = [i for i, k in enumerate(allowed.tolist()) if k in forced]
        s = float(clipped.sum()) + float(np.clip(rc[at_forced], 0.0, None).sum()) + const
        return (s + eps * const / self.gamma) / (1.0 + eps / self.gamma)

    def _weights_at(self, node, u, rows):
        """Pricing weights at row duals u (one per row of `rows`): fp_t - u_t, as `_weights` does for the LP's."""
        weight = self._fp.copy()
        if rows:
            weight[rows] -= u
        if node.uncovered:
            weight[sorted(node.uncovered)] = 1 + np.abs(weight).sum() + self.gamma * (1 + self._max_len)
        return weight

    def _lagrangian_bound(self, node, u, rows, const, rc_min):
        """The valid node bound at any duals u, with eps the exact minimum reduced cost: a bound on every
        rule set of the node that holds at every iteration of column generation (the Lagrangian bound).

        rc_min is the least reduced cost over every clause the node allows, at the weights `_weights_at(u)`, from
        a complete pricing search. Clipping u to [0, fn_t] (free positive rows) or [0, M] (rows that must be
        covered) lowers a reduced cost by at most the clipped negative mass, so every allowed clause has a
        reduced cost of at least -eps at the clipped duals, with eps = tolerance + that mass + max(0, -rc_min).
        Weak duality then gives z >= D - eps * sum_c w_c, as in the valid node bound, and sum_c w_c <= (z - E) / c_min
        with c_min = min(2 gamma, gamma + fp(all rows)) the least cost of a clause (two items or more cost at
        least 2 gamma; the empty clause costs gamma plus every negative row).
        """
        u = np.asarray(u, dtype=float)
        upper = np.array([self._big_m if t in node.covered else self._fn[t] for t in rows], dtype=float)
        clipped = np.clip(u, 0.0, upper) if rows else u
        eps = self._bound_tol + float(np.clip(-u, 0.0, None).sum()) + max(0.0, -float(rc_min))
        s = float(clipped.sum()) + const
        row_index = np.asarray(rows, dtype=int)
        for b in node.forced:
            k = self._index[b]
            rc = self._cost[k] - (float(clipped @ self._covers[k][row_index]) if rows else 0.0)
            s += max(rc, 0.0)
        c_min = min(2 * self.gamma, self.gamma + float(self._fp.sum()))
        return (s + eps * const / c_min) / (1.0 + eps / c_min)

    def _lagrangian_step(self, node, lp, rows, const, deadline, st):
        """One pricing round with the Lagrangian bound (and smoothing): (added a column?, search complete?).

        st holds the node's state: center duals and their bound, the best bound (st["bound"]), mis-prices."""
        st["iter"] = st.get("iter", 0) + 1
        if self.smoothing == 0 and (st["iter"] - 1) % self.lagrangian_every:
            return self._plain_round(node, lp, rows, deadline)
        u_lp = -np.asarray(lp.ineqlin.marginals, dtype=float) if rows else np.zeros(0)
        w_lp = self._weights(node, lp, rows)
        if st["center"] is None or len(st["center"]) != len(u_lp):
            st["center"], st["center_bound"] = u_lp.copy(), -np.inf
        alphas = [self.smoothing, 0.0] if self.smoothing > 0 else [0.0]
        found = []
        for alpha in alphas:
            u = alpha * st["center"] + (1 - alpha) * u_lp if alpha > 0 else u_lp
            weight = self._weights_at(node, u, rows) if alpha > 0 else w_lp
            found, complete = self._price(node, weight, self._max_len, deadline, stop_early=False)
            if not complete:
                return False, False
            best = self._last_best if np.isfinite(self._last_best) else 0.0
            bound = self._lagrangian_bound(node, u, rows, const, min(best, 0.0))
            if bound > st["center_bound"]:
                st["center"], st["center_bound"] = u.copy(), bound
            st["bound"] = max(st["bound"], bound)
            if alpha > 0:   # keep the columns that improve the LP itself
                found = [c for c in found if self._rc(w_lp, c) < -PRICING_TOL]
            if [c for c in found if self._add(c)]:
                return True, True
            if alpha > 0:
                self.misprices += 1
        if found:
            # every improving clause found is already in the LP (LP tolerances): a larger search either finds
            # a new one or certifies up to that tolerance
            found, complete = self._price(node, w_lp, self._max_len, deadline, stop_early=False,
                                          n_columns=len(self.columns) + self.n_columns)
            return bool([c for c in found if self._add(c)]), complete
        return False, True

    def _rc(self, weight, itemset):
        """Reduced cost of a clause at pricing weights `weight`."""
        return self.gamma * (1 + len(itemset)) + float(weight[_cover(self._D.T, itemset, self._n)].sum())

    def _lagrangian_stop(self, lp, const, st):
        """After a pricing round: "pruned" when the Lagrangian bound reaches the incumbent, "early" when (with
        early_stop and integer objectives) its rounding equals that of the restricted LP value, else None."""
        bound = math.ceil(st["bound"] - 1e-9) if self._integral else st["bound"]
        if bound >= self.upper - 1e-9:
            return "pruned"
        if self.early_stop and st["allow_early"] and self._integral and bound >= self._round(lp.fun + const) - 1e-9:
            return "early"
        return None

    def _price(self, node, weight, length, deadline, stop_early=True, n_columns=None):
        """Pricing at a node: (improving clauses of at most `length` items, search complete?). The node's
        forbidden covers are excluded; its uncovered rows are already excluded by their huge weight."""
        info = {}
        price = price_weighted if self.pricer is None else self.pricer
        # BRANCH "cover class forbidden": passed as `forbidden`; the search skips these covers but still
        # explores below them, so it remains exact (the minimum over the allowed covers is at a generator).
        # info["complete"] is False when the deadline cut the search: then the node is not certified.
        best, _, found = price(self._D, weight, self.gamma, length, n_columns or self.n_columns,
                               tol=PRICING_TOL, stop_early=stop_early, deadline=deadline, info=info,
                               min_count=self._min_count, support=self._y, forbidden=node.forbidden)
        self.pricing_calls += 1
        self._last_best = best
        return found, info["complete"]

    def _pricing_round(self, node, lp, rows, const, deadline):
        """One pricing round at a node: (added a column?, search complete?)."""
        if self.lagrangian:
            return self._lagrangian_step(node, lp, rows, const, deadline, self._st)
        return self._plain_round(node, lp, rows, deadline)

    def _plain_round(self, node, lp, rows, deadline):
        """The pricing round without the Lagrangian bound: (added a column?, search complete?)."""
        weight = self._weights(node, lp, rows)
        added, found, complete = False, [], True
        for length in range(1, self._max_len + 1):
            # short clauses first, stopping at the first length that yields new improving columns
            found, complete = self._price(node, weight, length, deadline)
            if [c for c in found if self._add(c)]:
                added = True
                break
        if not added and found and complete:
            # every improving clause found is already in the LP, which only LP tolerances can
            # cause; a full search either finds a new one or certifies up to that tolerance
            found, complete = self._price(node, weight, self._max_len, deadline, stop_early=False,
                                          n_columns=len(self.columns) + self.n_columns)
            added = bool([c for c in found if self._add(c)])
        # not added and complete: no allowed clause prices below -PRICING_TOL, so the node LP is certified
        return added, complete

    def _solve(self, node, deadline, allow_early=True):
        """Column generation at a node: (lp, allowed, rows, const, C, certified), or None. At the deadline, before
        a new LP or inside it, the last LP solved is returned, not certified. With lagrangian, self._st["bound"]
        is the node's best Lagrangian bound and self._st["status"] says why an uncertified node stopped:
        "deadline", "pruned" or "early" (see `_lagrangian_stop`)."""
        self._st = dict(center=None, center_bound=-np.inf, bound=-np.inf, status="deadline", allow_early=allow_early)
        if self.lp == "incremental":
            return self._solve_incremental(node, deadline)
        return self._solve_linprog(node, deadline)

    def _solve_linprog(self, node, deadline):
        """_solve with one scipy linprog solve per iteration."""
        last = None
        while True:
            if last is not None and deadline is not None and time.time() > deadline:
                return (*last, False)
            C = self._matrix()
            allowed = self._allowed(node, C)
            out = self._lp(node, allowed, C, deadline)
            if out is None:
                return None
            lp, rows, const = out
            if not lp.success:                                # the time limit inside the LP
                return (*last, False) if last is not None else (lp, allowed, rows, const, C, False)
            last = (lp, allowed, rows, const, C)
            added, complete = self._pricing_round(node, lp, rows, const, deadline)
            stop = self._lagrangian_stop(lp, const, self._st) if self.lagrangian and complete else None
            if stop:
                self._st["status"] = stop
                return lp, allowed, rows, const, C, False
            if not added:
                return lp, allowed, rows, const, C, complete

    def _solve_incremental(self, node, deadline):
        """_solve with the node's master LP kept in one HiGHS model (_Master): same columns, prices and certificate;
        each LP starts from the previous basis."""
        free = [i for i in self._pos if i not in node.covered and i not in node.uncovered]
        rows = free + sorted(node.covered)
        if not rows:
            return self._solve_linprog(node, deadline)
        const = float(sum(self._fn[i] for i in node.uncovered))
        master = _Master(self, node, rows)
        allowed_list, checked, last = [], 0, None
        while True:
            if last is not None and deadline is not None and time.time() > deadline:
                return (*last, self._matrix(), False)
            allowed_list += self._allowed_columns(node, checked)
            checked = len(self.columns)
            allowed = np.array(allowed_list, dtype=int)
            allowed_set = set(allowed_list)
            if any(self._index[b] not in allowed_set for b in node.forced):
                return None
            master.sync(allowed)
            lp = master.solve(allowed, deadline)
            if not lp.success:                                # the time limit inside the LP
                if last is not None:
                    return (*last, self._matrix(), False)
                return lp, allowed, rows, const, self._matrix(), False
            last = (lp, allowed, rows, const)
            added, complete = self._pricing_round(node, lp, rows, const, deadline)
            stop = self._lagrangian_stop(lp, const, self._st) if self.lagrangian and complete else None
            if stop:
                self._st["status"] = stop
                return lp, allowed, rows, const, self._matrix(), False
            if not added:
                return lp, allowed, rows, const, self._matrix(), complete

    # integer solves over the pool

    def _integer(self):
        """Integer master over every pool column: (objective, chosen columns)."""
        C = self._matrix()
        P, K = len(self._pos), C.shape[1]
        A = hstack([csr_matrix(C[self._pos].astype(float)), identity(P, format="csr")], format="csr")
        c = np.concatenate([self._cost, self._fn[self._pos]])
        res = milp(c, constraints=[LinearConstraint(A, 1, np.inf)],
                   integrality=np.concatenate([np.ones(K), np.zeros(P)]), bounds=(0, 1),
                   options={"time_limit": self.time_limit})
        if res.x is None:
            return np.inf, []
        chosen = np.flatnonzero(np.round(res.x[:K])).tolist()
        return self._objective(chosen), chosen

    def _greedy(self, lp, allowed):
        """An incumbent from a node LP: its columns by decreasing value, each kept if it lowers the objective."""
        if lp is None or lp.x is None:
            return np.inf, []
        w = np.asarray(lp.x[:len(allowed)])
        order = np.argsort(-w, kind="stable")
        missed = self._fn * self._y                           # errors of the positive rows not covered yet
        chosen, obj = [], float(missed.sum())
        for i in order:
            if w[i] <= 1e-6:
                break
            k = int(allowed[i])
            gain = float(missed[self._covers[k]].sum()) - self._cost[k]
            if gain > 1e-9:
                chosen.append(k)
                obj -= gain
                missed = np.where(self._covers[k], 0.0, missed)
        return self._objective(chosen), chosen

    def _objective(self, chosen):
        """Objective of the rule set made of the pool columns `chosen`: their costs (length and false
        positives) plus the cost of every positive row none of them covers."""
        covered = np.zeros(self._n, dtype=bool)
        for k in chosen:
            covered |= self._covers[k]
        return float(sum(self._cost[k] for k in chosen) + self._fn[self._pos][~covered[self._pos]].sum())

    def _offer(self, obj, chosen):
        """Keep `chosen` as the incumbent (best rule set so far) if it is strictly better."""
        if obj < self.upper - 1e-9:
            self.upper, self._chosen = obj, list(chosen)

    def _round(self, value):
        """Round a bound up when every objective is an integer (integer gamma, unit error costs):
        a rule set costing at least 1.5 costs at least 2."""
        return math.ceil(value - 1e-6) if self._integral else value

    # search

    def fit(self, D, y):
        """Learn a certified rule set on the item matrix D (n_rows, n_items) and labels y; returns self.

        Best-first search: pop the open node with the least bound, solve its LP by column
        generation, update the incumbent, and either close the node (bound no better than the
        incumbent, infeasible, or integral LP) or split it into two children.
        """
        start = time.time()
        deadline = None if self.time_budget is None else start + self.time_budget
        self._D = D = np.asarray(D, dtype=bool)
        self._y = y = np.asarray(y, dtype=bool)
        self._n, self._pos = len(y), np.flatnonzero(y)
        n, P, Z = len(y), int(y.sum()), int((~y).sum())
        balanced = self.class_weight == "balanced"
        self._fp = np.where(~y, n / (2 * Z) if balanced else 1.0, 0.0)
        self._fn = np.where(y, n / (2 * P) if balanced else 1.0, 0.0)
        self._integral = not balanced and float(self.gamma).is_integer()
        self._max_len = D.shape[1] if self.max_len is None else self.max_len
        self._min_count = int(np.ceil(self.min_frac * P))
        self._big_m = 1 + self._fp.sum() + self.gamma * (1 + self._max_len)
        # the valid node bound needs gamma > 0 (every column then costs at least gamma)
        self._rigorous = self.rigorous and self.gamma > 0
        tol = self.bound_tol if self.bound_tol is not None else getattr(self.pricer, "tolerance", None)
        self._bound_tol = PRICING_TOL + 1e-12 * n if tol is None else tol
        self.bound_nodes = self.bound_lowered = 0
        self.bound_worst = 0.0
        # the column pool, shared by every node: one clause per cover
        self.columns, self._covers, self._cover_bits, self._cost, self._index = [], [], [], [], {}
        for j in range(D.shape[1]):
            if D[y, j].sum() >= max(1, self._min_count):
                self._add((j,))
        if not self.columns:
            self._add(())
        self.upper, self._chosen = self._objective([]), []   # first incumbent: the empty rule set
        self.nodes = self.pricing_calls = self.branches_row = self.branches_class = 0
        self.lagrangian_pruned = self.early_stopped = self.misprices = 0
        self.root_lower = self.root_upper = float("nan")

        # open nodes, keyed by (bound, -depth, insertion order): least bound first, deepest on ties
        heap, counter = [], 0
        heapq.heappush(heap, (-np.inf, 0, counter, _Node()))
        while heap:
            if (deadline is not None and time.time() > deadline) or (self.node_limit and self.nodes >= self.node_limit):
                break
            entry = heapq.heappop(heap)
            node = entry[-1]
            if node.bound >= self.upper - 1e-9:
                continue                                      # pruned: cannot beat the incumbent
            self.nodes += 1
            allow_early = True
            while True:
                out = self._solve(node, deadline, allow_early)
                if out is None:
                    break
                lp, allowed, rows, const, C, certified = out
                status = "certified" if certified else self._st["status"]
                if status != "early":
                    break
                # an early stop branches on a fractional row of the restricted LP, without artificials;
                # otherwise column generation resumes until it is certified
                K, n_art = len(allowed), len(node.covered)
                coverage = C[:, allowed] @ lp.x[:K]
                free = np.ones(self._n, dtype=bool)
                free[list(node.covered | node.uncovered)] = False
                frac = free & (coverage > 1e-6) & (coverage < 1 - 1e-6)
                if frac.any() and not (n_art and lp.x[len(lp.x) - n_art:].sum() > 1e-6):
                    break
                allow_early = False
            if out is None:
                continue                                      # a forced clause is forbidden here
            lag = self._st["bound"]
            if np.isfinite(lag) and self._integral:
                lag = math.ceil(lag - 1e-9)
            if lp.success:
                self._offer(*self._greedy(lp, allowed))       # a quick incumbent from the node LP
            if status == "deadline":                          # the deadline hit inside column generation
                node.bound = max(node.bound, lag)             # the Lagrangian bound, if any, holds
                if node.depth == 0 and np.isfinite(node.bound):
                    self.root_lower = node.bound
                heapq.heappush(heap, (node.bound, entry[1], entry[2], node))
                break
            if status == "pruned":                            # closed by its Lagrangian bound
                self.lagrangian_pruned += 1
                if node.depth == 0:
                    self.root_lower = lag
                    self.root_upper, chosen = self._integer()
                    self._offer(self.root_upper, chosen)
                continue
            K, n_art = len(allowed), len(node.covered)
            if status == "early":                             # the Lagrangian bound is the node LP's, rounded
                self.early_stopped += 1
                bound = max(node.bound, lag)
            elif n_art and lp.x[len(lp.x) - n_art:].sum() > 1e-6:
                # BRANCH "row t covered": the artificial slack costs M, more than any column, so a positive one
                # in a certified LP means no allowed clause can cover t: the node is infeasible
                continue
            else:
                value = lp.fun + const
                if self._rigorous:
                    # VALID NODE BOUND: pricing certifies rc >= -tolerance only, so lp.fun is not a proven
                    # bound by itself; this one holds for any duals (see the module docstring)
                    lb = self._valid_bound(node, lp, allowed, rows, const, C)
                    valid = math.ceil(lb - 1e-9) if self._integral else lb
                    self.bound_nodes += 1
                    self.bound_lowered += int(valid < self._round(value))
                    self.bound_worst = max(self.bound_worst, value - lb)
                    bound = max(node.bound, valid)
                else:
                    bound = max(node.bound, self._round(value))
                bound = max(bound, lag)
            if node.depth == 0:
                self.root_lower = bound
                self.root_upper, chosen = self._integer()
                self._offer(self.root_upper, chosen)
            elif self.ip_every and self.nodes % self.ip_every == 0:
                self._offer(*self._integer())
            if bound >= self.upper - 1e-9:
                continue                                      # pruned by its own LP bound
            # choose how to split: first a row covered fractionally, else a fractional clause
            w = lp.x[:K]
            coverage = C[:, allowed] @ w                      # how much each row is covered by the LP
            free = np.ones(self._n, dtype=bool)
            free[list(node.covered | node.uncovered)] = False
            frac = free & (coverage > 1e-6) & (coverage < 1 - 1e-6)
            if frac.any():                                    # row branching, on the row closest to 1/2
                # children: "t must be covered" (a covering row with an artificial slack in the master) and
                # "t covered by no clause" (a huge pricing weight on t, see _weights)
                t = int(np.flatnonzero(frac)[np.argmin(np.abs(coverage[frac] - 0.5))])
                children = [node.child(bound, covered=node.covered | {t}),
                            node.child(bound, uncovered=node.uncovered | {t})]
                self.branches_row += 1
            elif ((w > 1e-6) & (w < 1 - 1e-6)).any():        # cover-class branching
                # every row is covered 0 or >= 1 times but some w_c is fractional: branch on the cover of c,
                # "this cover is selected" (w_c >= 1) or "no clause with this cover" (`forbidden` in pricing).
                # A column of a certified LP has rc = 0 here, so for gamma > 0 its clause is a shortest one
                # with that cover: any shorter clause would price at most -gamma
                b =self._cover_bits[allowed[int(np.argmin(np.abs(w - 0.5)))]]
                children = [node.child(bound, forced=node.forced | {b}),
                            node.child(bound, forbidden=node.forbidden | {b})]
                self.branches_class += 1
            else:                                             # integral: the node's optimum
                chosen = allowed[w > 0.5].tolist()
                self._offer(self._objective(chosen), chosen)
                continue
            for child in children:
                counter += 1
                heapq.heappush(heap, (child.bound, -child.depth, counter, child))

        if any(e[-1].bound < self.upper - 1e-9 for e in heap):
            # interrupted: one more integer solve over the whole pool -- otherwise a search stopped
            # before the root LP was certified would return the empty rule set
            self._offer(*self._integer())
        open_bounds = [e[-1].bound for e in heap if e[-1].bound < self.upper - 1e-9]
        self.optimal = not open_bounds          # no open node can beat the incumbent
        self.lower = self.upper if self.optimal else min(open_bounds)
        if not np.isfinite(self.lower):
            self.lower = float("nan")                         # the root LP was never certified
        chosen = self._tiebreak(self._chosen) if self.tiebreak and self._chosen else self._chosen
        self.selected = [self.columns[k] for k in chosen]
        self.seconds = time.time() - start
        return self

    def _tiebreak(self, chosen):
        """Among pool rule sets with the incumbent's objective, the largest total chi-square (the
        same deterministic choice among ties as ColumnGeneration)."""
        C = self._matrix()
        K, P = C.shape[1], len(self._pos)
        n_pos, n_neg = P, self._n - P
        score = np.array([float(chi2(int(C[self._y, k].sum()), int(C[~self._y, k].sum()), n_pos, n_neg))
                          for k in range(K)])
        cost = np.concatenate([self._cost, self._fn[self._pos]])
        A = hstack([csr_matrix(C[self._pos].astype(float)), identity(P, format="csr")], format="csr")
        res = milp(np.concatenate([-score, np.zeros(P)]),
                   constraints=[LinearConstraint(A, 1, np.inf),
                                LinearConstraint(csr_matrix(cost[None, :]), -np.inf, self.upper + 1e-6)],
                   integrality=np.concatenate([np.ones(K), np.zeros(P)]), bounds=(0, 1),
                   options={"time_limit": self.time_limit})
        if res.x is None:
            return chosen
        tied = np.flatnonzero(np.round(res.x[:K])).tolist()
        return tied if self._objective(tied) <= self.upper + 1e-6 else chosen

    def predict(self, D):
        """True on the rows covered by at least one selected clause."""
        D = np.asarray(D, dtype=bool)
        pred = np.zeros(len(D), dtype=bool)
        for c in self.selected:
            pred |= _cover(D.T, c, len(D))
        return pred
