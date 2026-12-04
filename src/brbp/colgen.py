"""Column generation for Boolean rule sets (DNF) with exact pricing over generator itemsets.

Notation
--------
D       Boolean item matrix (rows x items); D[i, j] is True when item j holds on row i.
y       Boolean labels; P and Z denote the positive and the negative rows.
clause  a tuple of item indices read as a conjunction c (a rule), e.g. (0, 2) = item 0 AND item 2.
        Its cover cov(c) is the set of rows on which all its items hold; the empty clause () covers
        every row.
gamma   price of one unit of complexity; a conjunction costs gamma * (1 + |c|).
k       maximum length of a conjunction (the argument max_len).
mu      LP dual prices of the positive rows, in [0, 1].
a_t     pricing weight of row t, of any sign (the argument weight).

A rule set is a disjunction of clauses. The master problem minimizes the Hamming loss plus a
complexity penalty (Dash, Gunluk and Wei, NeurIPS 2018, with the complexity budget replaced by a
penalty):

    min  sum_{t in P} xi_t + sum_c kappa(c) * w_c,    kappa(c) = n(c) + gamma * (1 + |c|),
    s.t. xi_t + sum_{c : t in cov(c)} w_c >= 1   for every t in P,   w, xi >= 0,

where n(c) is the number of negative rows covered by conjunction c.

Pricing over generators. A master is cover-linear when every column coefficient is a multiple of
1 + (clause length) plus a sum of per-row constants over the covered rows. This includes the
master above, per-row class or cost weights, the complexity budget and equalized-odds
constraints (Lawless et al., JMLR 2023). The reduced cost then reads

    rc(c) = f * (1 + |c|) + sum_{t in cov(c)} a_t,   f >= 0,

so among the itemsets with a given cover a shortest one, i.e. a generator, has the least reduced
cost. The exact pricing enumerates generators only, extending each itemset c by the items of its
tail L only; with the bound rc(c') >= f * (1 + |c|) + (sum of the negative a_t over cov(c))
+ (sum of the positive a_t over cov(c + L)) for every c' between c and c + L, it removes an item
from the tail for the whole subtree as soon as it cannot lead to an improving generator.

The examples use a toy data set of six patients and three items (0 = fever, 1 = cough,
2 = headache); patients 0, 1 and 2 are positive:

    patient  fever  cough  headache  sick
       0       1      1       0       1
       1       1      0       1       1
       2       1      1       1       1
       3       0      1       0       0
       4       0      0       1       0
       5       1      0       0       0
"""

import math
import time

import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix, hstack, identity

from .measures import chi2

SLICE_BITS = 16  # bit slices of the bounds of price_weighted (sliced=True)


def price(D, y, mu, gamma, max_len=None, n_columns=10, tol=1e-9, exact=False, stop_early=False,
          deadline=None, info=None, min_count=0, generators_only=True, tails=True, stats=None, sliced=True,
          pass_loss=True, lazy=True):
    """Pricing for the Hamming-loss master: find the clauses with the most negative reduced cost.

    The reduced cost of a clause c, given the dual prices mu of the positive rows, is

        rc(c) = gamma * (1 + |c|)  +  (negatives c covers)  -  (sum of mu_i over the positives c covers)

    i.e. its cost in the master minus the value, at the current prices, of the positives it
    covers. A clause with rc(c) < 0 would improve the current LP; when no clause has one, the LP
    is optimal over all clauses. This is a thin wrapper around `price_weighted` with the row
    weights -mu_i on the positive rows and +1 on the negative rows.

    Parameters
    ----------
    D : (n_rows, n_items) Boolean array, the item matrix.
    y : (n_rows,) Boolean array, the labels.
    mu : one dual price per positive row, in the order of np.flatnonzero(y).
    gamma : complexity price (>= 0).
    The remaining parameters are those of `price_weighted`.

    Returns
    -------
    (best_rc, best_clause, columns), as in `price_weighted`.

    Examples
    --------
    Toy data of the module docstring, with every positive priced at 1 and gamma = 0.5:

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> best_rc, best, columns = price(D, y, mu=[1, 1, 1], gamma=0.5)
    >>> float(best_rc), best
    (-1.0, (0,))

    "fever" = (0,) costs 0.5 * (1 + 1) = 1 for its length plus 1 for the healthy patient 5, and
    covers three positives worth 1 each: rc = 1 + 1 - 3 = -1. The other improving clauses,
    "fever and cough" and "fever and headache", cover two positives and no negative:
    rc = 0.5 * 3 - 2 = -0.5. They cannot beat -1, so the search cuts them (tails=False keeps them):

    >>> columns, price(D, y, mu=[1, 1, 1], gamma=0.5, tails=False)[2]
    ([(0,)], [(0,), (0, 1), (0, 2)])

    With low prices no clause is worth adding, and exact=True reports the true minimum:

    >>> best_rc, best, columns = price(D, y, mu=[0.2, 0.2, 0.2], gamma=0.5, exact=True)
    >>> round(float(best_rc), 6), best, columns
    (1.1, (0, 1), [])
    """
    y = np.asarray(y, dtype=bool)
    weight = np.ones(len(y))
    weight[y] = -np.asarray(mu, dtype=float)
    return price_weighted(D, weight, gamma, max_len, n_columns, tol, exact, stop_early, deadline, info,
                          min_count, support=y, generators_only=generators_only, tails=tails, stats=stats,
                          sliced=sliced, pass_loss=pass_loss, lazy=lazy)


def price_weighted(D, weight, gamma, max_len=None, n_columns=10, tol=1e-9, exact=False, stop_early=False,
                   deadline=None, info=None, min_count=0, support=None, forbidden=(), generators_only=True,
                   tails=True, stats=None, sliced=True, pass_loss=True, lazy=True):
    """Minimum over generator itemsets c of rc(c) = gamma * (1 + |c|) + sum of weight[t] over c's cover.

    weight has one value per row, of any sign; gamma >= 0. Returns (best_rc, best_itemset,
    columns), columns being up to n_columns itemsets with rc below -tol (best first). With
    exact=False (what column generation needs), subtrees that cannot reach a negative rc are cut,
    so best_rc is exact whenever the minimum is negative and otherwise only certified
    non-negative; exact=True finds the minimum in all cases. stop_early ends the search once
    n_columns negative columns are found (best_rc is then only an upper bound). Columns that
    cannot beat the best one found are cut too, so fewer than n_columns may be returned.

    min_count keeps only clauses covering at least that many rows of `support` (anti-monotone, so
    it also cuts subtrees). forbidden is a set of cover bitsets (as built by _bits) that no
    returned clause may have; like min_count it restricts the cover only, so the minimum over the
    remaining itemsets is still attained at a generator, but the supersets of a clause with a
    forbidden cover are still searched (branch_price.py uses this). With a deadline (a
    time.time() value) the search stops when it is reached and info["complete"] (if info is a
    dict) is set to False; no certificate then holds. generators_only=False searches every
    itemset instead (same bounds and pruning otherwise), for measuring what the restriction to
    generators saves. tails=False runs the earlier search without tails (`_price_weighted_plain`),
    for comparison. stats, a dict, receives the number of visited itemsets ("nodes").

    Covers are Python integer bitsets; weights are grouped by value, so each sum over a cover is a
    handful of popcounts (LP duals take few distinct values). Late in column generation they may
    take many (170 on german-credit), and the bounds of (c) cost one popcount per value for every
    child. sliced=True (the default) then computes these bounds from bit slices instead: the magnitudes of the
    negative weights are scaled by a power of two S, rounded up to integers w_t < 2^SLICE_BITS,
    and stored as one bitset per binary digit, so that the sum of w_t over a cover is
    sum_b 2^b |cover & slice_b|, at most SLICE_BITS popcounts. Rounding up makes the negative part
    of the bound smaller, by less than one unit of 1/S per row: the bounds stay valid and the result
    is the same, while the rc of every visited itemset is still computed exactly from the groups.
    pass_loss=True (the default) hands each child the sum of the negative weights over its cover, computed by its
    parent for the bound of (c), instead of computing it again for the child's rc and bound (with
    sliced bounds in use the child computes it exactly once). lazy=True (the default; it applies
    with sliced bounds and pass_loss) hands each child its sliced loss instead and computes the
    exact one only when needed: for the rc when the lower bound gamma * (1 + |c|) + (positive
    weights) + (sliced loss) is below max(best rc, -tol), so that the rc could be recorded, and for
    the bound of the itemset when the sliced loss does not already reach the cutoff. The recorded
    columns and the visited itemsets are the same as without it.

    Search (Algorithm 1 of the paper). Depth-first over itemsets, each extended only by the items
    of its *tail*: the root's tail is every item, and a child c + j gets the items kept after j in
    the tail of c, so every itemset is visited at most once. At each itemset c: compute its rc and
    record it; stop if |c| = max_len or if the bound below (for every strict superset of c) reaches
    the cutoff (the best rc so far, at most -tol unless exact). Otherwise filter the tail: item j
    leaves it, for the whole subtree of c, when
      (a) cov(c + j) = cov(c): then no itemset of the subtree that contains j is a generator
          (generators_only);
      (b) cov(c + j) holds no row of negative weight: then c + j and its supersets have rc >= 0
          (unless exact);
      (c) the bound gamma * (2 + |c|) + (negative weights over cov(c + j)) on c + j and all its
          supersets reaches the cutoff;
      (d) cov(c + j) covers fewer than min_count rows of the support.
    Then each kept j is visited unless
      (e) the bound of (c) plus the positive weights over cov(c + j) and the rows that hold every
          item of its own tail reaches the cutoff: every itemset of that subtree covers these rows.
          This bound holds for the subtree of c + j only, so j stays in the tails of its siblings;
    and unless c + j fails the generator test (dropping any other item enlarges its cover).
    Rules (a) and (d) are the filtering of the Generator and CoverSize constraints of CP-based
    itemset mining (Belaid et al., SDM 2019; Schaus et al., CP 2017), (c) and (e) the bound of
    CoverSize on the weighted cover.

    Parameters
    ----------
    D : (n_rows, n_items) Boolean item matrix.
    weight : (n_rows,) per-row weights a_t (negative = the row is worth covering).
    gamma : length coefficient; a clause of length L pays gamma * (1 + L).
    max_len : maximum clause length (None: no limit).
    n_columns : how many improving clauses to return.
    tol : a clause is "improving" when rc < -tol.
    exact, stop_early, deadline, info, min_count, support, forbidden, generators_only, tails, stats, sliced,
    pass_loss, lazy :
        see above.

    Returns
    -------
    best_rc : float, the least reduced cost found (np.inf if nothing was visited).
    best_itemset : tuple of item indices of that clause.
    columns : list of up to n_columns clauses with rc < -tol, most negative first.

    Examples
    --------
    Toy data of the module docstring. Weight -1 on each sick patient (they are worth covering)
    and +1 on each healthy one (covering them is an error):

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> best_rc, best, columns = price_weighted(D, [-1, -1, -1, 1, 1, 1], gamma=0.5)
    >>> float(best_rc), best, columns
    (-1.0, (0,), [(0,)])

    "fever" alone has rc 0.5 * 2 + 1 - 3 = -1; "fever and cough" (rc -0.5) is cut, since its bound
    0.5 * 3 - 2 = -0.5 cannot beat -1. The earlier search, which bounds only the strict supersets
    of the itemset it visits, also returns the two-item clauses:

    >>> price_weighted(D, [-1, -1, -1, 1, 1, 1], gamma=0.5, tails=False)[2]
    [(0,), (0, 1), (0, 2)]

    A cover may be forbidden (branch-and-price does this). "fever" covers rows 0, 1, 2, 5, whose
    bitset is 0b100111 (bit i = row i); forbidding it leaves its refinements:

    >>> best_rc, best, columns = price_weighted(D, [-1, -1, -1, 1, 1, 1], gamma=0.5,
    ...                                         forbidden={0b100111})
    >>> float(best_rc), best
    (-0.5, (0, 1))

    max_len=1 keeps only single items:

    >>> price_weighted(D, [-1, -1, -1, 1, 1, 1], gamma=0.5, max_len=1)[2]
    [(0,)]
    """
    if not tails:
        return _price_weighted_plain(D, weight, gamma, max_len, n_columns, tol, exact, stop_early, deadline, info,
                                     min_count, support, forbidden, generators_only)
    D = np.asarray(D, dtype=bool)
    n, m = D.shape
    max_len = m if max_len is None else max_len
    item = [_bits(D[:, j]) for j in range(m)]          # item[j] = bitset of the rows where item j holds
    # Group the rows by weight value: sum of a_t over a cover = sum_v v * |cover & rows of weight v|.
    rounded = np.round(np.asarray(weight, dtype=float), 12)
    groups = [(float(v), _bits(rounded == v)) for v in np.unique(rounded) if v != 0]
    losses = [(v, g) for v, g in groups if v < 0]      # gain rows (a_t < 0): they lower rc when covered
    costs = [(v, g) for v, g in groups if v > 0]       # cost rows (a_t > 0): they raise it
    gains = 0                                          # union of the rows of negative weight
    for _, g in losses:
        gains |= g
    bound_losses = losses                              # (coefficient, rows) pairs of the bounds of (c)
    if sliced and len(losses) > SLICE_BITS:
        # S = 2^q with max |v| * S < 2^SLICE_BITS; v * S is exact, so ceil gives w >= |v| * S
        q = math.floor(math.log2((2 ** SLICE_BITS - 1) / max(-v for v, _ in losses)))
        w = [(math.ceil(-v * 2.0 ** q), g) for v, g in losses]
        bound_losses = []
        for b in range(max(x for x, _ in w).bit_length()):
            rows = 0
            for x, g in w:
                if x >> b & 1:
                    rows |= g
            if rows:
                bound_losses.append((-(2.0 ** (b - q)), rows))
    exact_bounds = pass_loss and bound_losses is losses   # the bound sums are then the children's losses
    lazy_loss = lazy and pass_loss and not exact_bounds   # children get their sliced loss, exact one on demand
    support_bits = _bits(np.ones(n, dtype=bool) if support is None else support)
    everything = (1 << n) - 1                          # cover of the empty clause: all rows
    best = [np.inf, None]
    found = []
    complete = [True]
    nodes = [0]

    def cover_of(itemset):
        cover = everything
        for j in itemset:
            cover &= item[j]
        return cover

    def cutoff():
        return best[0] if exact else min(best[0], -tol)

    # One call of visit = one node of the search tree of Algorithm 1: the itemset c (`itemset`), its cover
    # cov(c) as a bitset (`cover`), and its tail L (`tail`), the items that may still be added below c.
    def visit(itemset, cover, tail, loss=None):
        if stop_early and len(found) >= n_columns:
            return                                     # enough improving columns for column generation
        if deadline is not None and time.time() > deadline:
            complete[0] = False                        # cut by time: no certificate from this call
            return
        nodes[0] += 1
        # --- 1. reduced cost of c, recorded if c is a usable column -------------------------------------
        if lazy_loss:                                  # loss: the sliced bound of the negative weights, from the parent
            if loss is None:
                loss = sum(v * (cover & g).bit_count() for v, g in bound_losses)
            k = len(itemset)
            # lb <= rc(c) (the sliced loss is at most the exact one), so rc(c) is computed exactly only when
            # lb leaves room for c to be recorded
            lb = gamma * (1 + k) + sum((v * (cover & g).bit_count() for v, g in costs), loss)
            exact_loss = None
            if lb - 1e-9 * (1 + abs(lb)) < max(best[0], -tol):   # rc >= lb: only then can rc be recorded
                exact_loss = sum(v * (cover & g).bit_count() for v, g in losses)
                rc = gamma * (1 + k) + sum((v * (cover & g).bit_count() for v, g in costs), exact_loss)
                # a forbidden cover (cover-class branching of branch_price.py) is never returned, but the
                # search goes on below it: a superset of c has a smaller cover, which may be allowed
                if cover not in forbidden:
                    if rc < best[0]:
                        best[0], best[1] = rc, itemset
                    if rc < -tol:
                        found.append((rc, itemset))    # improving column: rc(c) < 0
            if k >= max_len:
                return                                 # length limit k reached
            # --- 2. bound of (c): prune the whole subtree of c ----------------------------------------------
            # every strict superset has at least |c| + 1 items, hence the length term gamma * (2 + |c|), and
            # covers a subset of cov(c), so at best it keeps every gain row of cov(c) and no cost row
            base = gamma * (2 + k)
            cut = cutoff()                             # best rc so far, at most -tol: only improving columns count
            if base + loss >= cut:
                return                                 # pruned with the cheap (sliced) bound
            if exact_loss is None:
                exact_loss = sum(v * (cover & g).bit_count() for v, g in losses)
            if base + exact_loss >= cut:
                return                                 # pruned with the exact bound
            node_loss = exact_loss
        elif pass_loss:                                # loss: negative weights over the cover, from the parent
            if loss is None:
                loss = sum(v * (cover & g).bit_count() for v, g in losses)
            # groups lists the negative values first: the same additions, in the same order, as the sum over groups
            rc = gamma * (1 + len(itemset)) + sum((v * (cover & g).bit_count() for v, g in costs), loss)
            node_loss = loss
        else:
            rc = gamma * (1 + len(itemset)) + sum(v * (cover & g).bit_count() for v, g in groups)
            node_loss = sum(v * (cover & g).bit_count() for v, g in bound_losses)
        if not lazy_loss:
            if cover not in forbidden:                 # forbidden cover: not returned, subtree still searched
                if rc < best[0]:
                    best[0], best[1] = rc, itemset
                if rc < -tol:
                    found.append((rc, itemset))        # improving column: rc(c) < 0
            # bound of (c) on every strict superset (see step 2 of the lazy branch above)
            base = gamma * (2 + len(itemset))
            if len(itemset) >= max_len or base + node_loss >= cutoff():
                return
        # --- 3. filter the tail: an item removed here is removed for the whole subtree of c ------------------
        kept = []                                      # (bound, item, cover) of the items left in the tail
        for j in tail:
            new_cover = cover & item[j]                # cov(c + j): adding an item can only shrink the cover
            if generators_only and new_cover == cover:
                # (a) GENERATOR CHECK, part 1: j holds on every row of cov(c), so c + j has the same cover as c
                # and is not a generator; nor is any superset of c + j, so j leaves the tail for good
                continue
            if not exact and not new_cover & gains:
                continue                               # (b) no gain row left: rc >= 0 on the whole subtree
            if min_count and (new_cover & support_bits).bit_count() < min_count:
                continue                               # (d) too few support rows (anti-monotone)
            child_loss = sum(v * (new_cover & g).bit_count() for v, g in bound_losses)
            bound = base + child_loss
            if bound >= cutoff():
                continue                               # (c) bound of c + j and its supersets reaches the cutoff
            kept.append((bound, j, new_cover, child_loss if exact_bounds or lazy_loss else None))
        child_bound = [e[0] for e in kept]
        if costs:
            # (e) tail bound of the subtree of c + j: every itemset below c + j only adds items that come
            # after j in the tail, so it still covers the rows of cov(c + j) on which all those later items
            # hold ("rest"); the cost rows among them can never be shed and are added to the bound
            rest = everything                          # rows holding every item after position i
            for i in range(len(kept) - 1, -1, -1):
                child_bound[i] += sum(v * (kept[i][2] & rest & g).bit_count() for v, g in costs)
                rest &= item[kept[i][1]]
        items = [e[1] for e in kept]
        # --- 4. descend into the children c + j, in tail order --------------------------------------------
        for i, (_, j, new_cover, child_loss) in enumerate(kept):
            if child_bound[i] >= cutoff():             # (e); the cutoff may have dropped since the tail was filtered
                continue
            extended = itemset + (j,)
            # GENERATOR CHECK, part 2: c + j is a generator iff dropping any one of its items enlarges its
            # cover. Dropping j gives back c, already tested in (a); the loop tests the other items. A child
            # that fails is skipped, but j stays in its siblings' tails (they may still be generators).
            if not generators_only or all(new_cover != cover_of(extended[:x] + extended[x + 1:])
                                          for x in range(len(extended) - 1)):
                visit(extended, new_cover, items[i + 1:], child_loss)   # the child's tail: the kept items after j

    visit((), everything, list(range(m)))              # root: the empty clause, whose tail is every item
    if info is not None:
        info["complete"] = complete[0]
    if stats is not None:
        stats["nodes"] = nodes[0]
    found.sort(key=lambda e: e[0])
    return best[0], best[1], [c for _, c in found[:n_columns]]


def _price_weighted_plain(D, weight, gamma, max_len=None, n_columns=10, tol=1e-9, exact=False, stop_early=False,
                          deadline=None, info=None, min_count=0, support=None, forbidden=(), generators_only=True):
    """The search of `price_weighted` without tails of candidate items (price_weighted(..., tails=False)).

    Minimum over generator itemsets c of rc(c) = gamma * (1 + |c|) + sum of weight[t] over c's cover.

    weight has one value per row, of any sign; gamma >= 0. Returns (best_rc, best_itemset,
    columns), columns being up to n_columns itemsets with rc below -tol (best first). With
    exact=False (what column generation needs), subtrees that cannot reach a negative rc are cut,
    so best_rc is exact whenever the minimum is negative and otherwise only certified
    non-negative; exact=True finds the minimum in all cases. stop_early ends the search once
    n_columns negative columns are found (best_rc is then only an upper bound).

    min_count keeps only clauses covering at least that many rows of `support` (anti-monotone, so
    it also cuts subtrees). forbidden is a set of cover bitsets (as built by _bits) that no
    returned clause may have; like min_count it restricts the cover only, so the minimum over the
    remaining itemsets is still attained at a generator, but the supersets of a clause with a
    forbidden cover are still searched (as required by branch-and-price). With a deadline (a
    time.time() value) the search stops when it is reached and info["complete"] (if info is a
    dict) is set to False; no certificate then holds. generators_only=False searches every
    itemset instead (same bound and pruning otherwise), for measuring what the restriction to
    generators saves.

    Bound: a strict superset of c covers a subset of c's rows and has at least |c| + 1 items, so
    its rc is at least gamma * (2 + |c|) plus the sum of the negative weights in c's cover.
    Covers are Python integer bitsets; weights are grouped by value, so each sum is a handful of
    popcounts (LP duals take few distinct values).

    Search. Depth-first over itemsets in increasing item order (each itemset is visited once,
    from its sorted prefix). At each itemset: compute its rc, record it if it is the best so far
    or negative, compute the bound of its strict supersets, and extend it with each later item
    unless (a) the extension is not a generator (same cover as a subset), or (b) the extended
    cover contains no row of negative weight (then no superset can have rc < 0).

    Parameters
    ----------
    D : (n_rows, n_items) Boolean item matrix.
    weight : (n_rows,) per-row weights a_t (negative = the row is worth covering).
    gamma : length coefficient; a clause of length L pays gamma * (1 + L).
    max_len : maximum clause length (None: no limit).
    n_columns : how many improving clauses to return.
    tol : a clause is "improving" when rc < -tol.
    exact, stop_early, deadline, info, min_count, support, forbidden, generators_only : see above.

    Returns
    -------
    best_rc : float, the least reduced cost found (np.inf if nothing was visited).
    best_itemset : tuple of item indices of that clause.
    columns : list of up to n_columns clauses with rc < -tol, most negative first.

    Examples
    --------
    Toy data of the module docstring. Weight -1 on each sick patient (they are worth covering)
    and +1 on each healthy one (covering them is an error):

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> best_rc, best, columns = _price_weighted_plain(D, [-1, -1, -1, 1, 1, 1], gamma=0.5)
    >>> float(best_rc), best, columns
    (-1.0, (0,), [(0,), (0, 1), (0, 2)])

    A cover may be forbidden (branch-and-price does this). "fever" covers rows 0, 1, 2, 5, whose
    bitset is 0b100111 (bit i = row i); forbidding it leaves its two refinements:

    >>> best_rc, best, columns = _price_weighted_plain(D, [-1, -1, -1, 1, 1, 1], gamma=0.5,
    ...                                         forbidden={0b100111})
    >>> float(best_rc), columns
    (-0.5, [(0, 1), (0, 2)])

    max_len=1 keeps only single items:

    >>> _price_weighted_plain(D, [-1, -1, -1, 1, 1, 1], gamma=0.5, max_len=1)[2]
    [(0,)]
    """
    D = np.asarray(D, dtype=bool)
    n, m = D.shape
    max_len = m if max_len is None else max_len
    item = [_bits(D[:, j]) for j in range(m)]          # item[j] = bitset of the rows where item j holds
    # Group the rows by weight value: sum of weight over a cover = sum_v v * |cover & rows of weight v|.
    rounded = np.round(np.asarray(weight, dtype=float), 12)
    groups = [(float(v), _bits(rounded == v)) for v in np.unique(rounded) if v != 0]
    losses = [(v, g) for v, g in groups if v < 0]      # the rows that lower rc when covered
    gains = 0                                          # union of those rows
    for _, g in losses:
        gains |= g
    support_bits = _bits(np.ones(n, dtype=bool) if support is None else support)
    everything = (1 << n) - 1                          # cover of the empty clause: all rows
    best = [np.inf, None]                              # [best rc, its itemset] (lists: mutable in visit)
    found = []                                         # (rc, itemset) of the improving clauses
    complete = [True]

    def cover_of(itemset):
        # recomputed rather than cached: a cache of every visited itemset's cover grew to several
        # GB on splice-1 (287 items, clauses up to 5), and this is at most max_len - 1 ANDs
        cover = everything
        for j in itemset:
            cover &= item[j]
        return cover

    def visit(itemset, cover):
        if stop_early and len(found) >= n_columns:
            return
        if deadline is not None and time.time() > deadline:
            complete[0] = False
            return
        # reduced cost of this clause: length term + sum of the row weights over its cover
        rc = gamma * (1 + len(itemset)) + sum(v * (cover & g).bit_count() for v, g in groups)
        if cover not in forbidden:
            if rc < best[0]:
                best[0], best[1] = rc, itemset
            if rc < -tol:
                found.append((rc, itemset))
        # Extension bound: every strict superset has one more item at least and covers a subset of
        # this cover, so at best it keeps all the negative weights and none of the positive ones.
        cutoff = best[0] if exact else min(best[0], -tol)
        bound = gamma * (2 + len(itemset)) + sum(v * (cover & g).bit_count() for v, g in losses)
        if len(itemset) >= max_len or bound >= cutoff:
            return                                     # no superset can beat the cutoff: prune
        start = itemset[-1] + 1 if itemset else 0      # items in increasing order: each itemset once
        for j in range(start, m):
            new_cover = cover & item[j]                # adding an item can only shrink the cover
            if (generators_only and new_cover == cover) or (not exact and not new_cover & gains):
                continue   # not a generator; or rc >= 0 on the whole subtree
            if min_count and (new_cover & support_bits).bit_count() < min_count:
                continue
            extended = itemset + (j,)
            # generator test: dropping any one item must enlarge the cover (dropping the last item
            # gives back `cover`, already checked above, so only the other positions are tested)
            if not generators_only or all(new_cover != cover_of(extended[:x] + extended[x + 1:])
                                          for x in range(len(extended) - 1)):
                visit(extended, new_cover)

    visit((), everything)                              # start from the empty clause
    if info is not None:
        info["complete"] = complete[0]
    found.sort(key=lambda e: e[0])
    return best[0], best[1], [c for _, c in found[:n_columns]]


def price_mip(D, y, mu, gamma, max_len=None, time_limit=60):
    """The same pricing problem as an integer program (Dash, Gunluk and Wei's formulation).

    Variables z_j (item j in the clause) and delta_i (row i covered). For a positive row,
    delta_i <= 1 - z_j for every item j the row lacks; for a negative row,
    delta_i >= 1 - sum of z_j over the items it lacks. Solved with HiGHS. Returns
    (rc, itemset, proven_optimal), rc being the incumbent's reduced cost (None if no incumbent).

    It is the baseline that `price` replaces: same answer, found by a generic MIP solver instead
    of a search that knows the minimum lies at a generator.

    Examples
    --------
    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> rc, clause, proven = price_mip(D, y, mu=[1, 1, 1], gamma=0.5)
    >>> round(rc, 6), clause, proven
    (-1.0, (0,), True)
    """
    D = np.asarray(D, dtype=bool)
    y = np.asarray(y, dtype=bool)
    n, m = D.shape
    max_len = m if max_len is None else max_len
    weight = np.zeros(n)
    weight[y] = mu
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for i in range(n):
        absent = np.flatnonzero(~D[i])
        if y[i]:
            for j in absent:
                rows += [r, r]; cols += [j, m + i]; vals += [1, 1]; lo.append(-np.inf); hi.append(1); r += 1
        else:
            rows += [r] * (len(absent) + 1); cols += list(absent) + [m + i]; vals += [1] * (len(absent) + 1)
            lo.append(1); hi.append(np.inf); r += 1
    rows += [r] * m; cols += list(range(m)); vals += [1] * m; lo.append(-np.inf); hi.append(max_len); r += 1
    A = csr_matrix((vals, (rows, cols)), shape=(r, m + n))
    c = np.concatenate([np.full(m, gamma), np.where(y, -weight, 1.0)])
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=np.concatenate([np.ones(m), np.zeros(n)]),
               bounds=(0, 1), options={"time_limit": time_limit})
    if res.x is None:
        return None, None, False
    itemset = tuple(int(j) for j in np.flatnonzero(np.round(res.x[:m])))
    return res.fun + gamma, itemset, res.status == 0


def _bits(mask):
    """Boolean array -> Python integer bitset, bit i set when mask[i] is True.

    Covers are stored this way so that intersecting two covers is one `&` and counting a cover is
    one `bit_count()`, which is much faster than NumPy arrays for the many small operations of the
    pricing search.

    >>> _bits([True, False, True, True])      # rows 0, 2, 3
    13
    >>> bin(_bits([True, False, True, True]))
    '0b1101'
    """
    return int.from_bytes(np.packbits(np.asarray(mask, dtype=bool), bitorder="little").tobytes(), "little")


def _cover(cols, itemset, n):
    """Boolean cover (length n) of a clause; cols is D.T, so cols[j] is item j's column.

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> _cover(D.T, (0, 1), 6).tolist()       # fever and cough: patients 0 and 2
    [True, False, True, False, False, False]
    >>> bool(_cover(D.T, (), 6).all())        # the empty clause covers everyone
    True
    """
    cover = np.ones(n, dtype=bool)
    for j in itemset:
        cover &= cols[j]
    return cover


class ColumnGeneration:
    """Rule set learning by column generation with exact generator pricing.

    fit() solves the master LP to optimality (no column with negative reduced cost remains, as
    certified by the exact pricing), then the integer master over the generated columns. lower
    is the LP optimum, a lower bound on the best rule set over *all* conjunctions (up to max_len
    items) up to the LP solver's tolerances (about 1e-7 per column); upper is the integer
    objective reached; their difference bounds how far the returned rule set can be from optimal.
    For a bound that holds for any duals, whatever the tolerances, use BranchAndPrice (its node
    bounds, "Valid node bound under a pricing tolerance" in the accompanying paper).

    Master (cover-linear): minimize sum_{t in P} fn_t * xi_t + sum_c (sum of fp_t over the
    negatives c covers + gamma * (1 + |c|)) * w_c subject to xi_t + sum_{c : t in cov(c)} w_c >= 1
    for every positive t, and optionally
    - complexity_budget B: sum_c (1 + |c|) * w_c <= B (Dash, Gunluk and Wei's original form);
    - fairness_eps with fit(..., groups=...): the two groups' false-positive rates, and their
      false-negative rates, differ by at most fairness_eps (equalized odds on the Hamming loss,
      as in Lawless, Dash, Gunluk and Wei, JMLR 2023).
    class_weight="balanced" sets fn_t = n / (2 |P|) and fp_t = n / (2 |Z|); otherwise both are 1.

    Every column coefficient above is a non-decreasing function of the clause length plus a sum
    of per-row coefficients over its cover, so a column's reduced cost is
    (gamma + lambda) * (1 + |c|) + sum of a_t over c's cover, with lambda >= 0 the budget's dual
    and a_t collecting every row's dual contributions (of any sign: a fairness dual can make a
    negative row's weight negative). Its minimum is attained at a generator, and price_weighted
    searches exactly those.

    tiebreak (default True): integer optima are rarely unique, and which one the MIP solver
    returns is arbitrary. A second integer solve keeps the objective at its optimum and maximizes
    the total chi-square of the chosen clauses, a deterministic, data-driven choice among ties.

    Parameters
    ----------
    gamma : complexity price per unit (a clause of length L costs gamma * (1 + L)).
    max_len : maximum clause length (None: no limit).
    n_columns : clauses added to the master per pricing round.
    max_iter : maximum number of column-generation rounds.
    time_limit : seconds for each integer solve.
    time_budget : seconds for the whole pricing loop (None: no limit; if reached, no certificate).
    tiebreak : see above.
    min_frac : only clauses covering at least this fraction of the positives.
    class_weight, complexity_budget, fairness_eps : the master variants above.

    Attributes set by fit()
    -----------------------
    selected : the learned rule set, a list of clauses.
    lower : the LP optimum, a lower bound over all clauses up to LP tolerances (nan if not certified).
    upper : the objective of `selected`.
    converged : True when pricing certified that no clause outside the master has a negative reduced
        cost (the columns already in the master can only price below zero by the LP's tolerances).
    columns : every clause generated (the restricted master's columns).
    iterations : number of rounds; duals : the positive rows' prices mu at each round.

    Examples
    --------
    Toy data of the module docstring with gamma = 0.5. Column generation starts from the three
    single items, prices, adds two clauses and stops when no clause has a negative reduced cost:

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> cg = ColumnGeneration(gamma=0.5).fit(D, y)
    >>> cg.selected                   # the rule set "fever"
    [(0,)]
    >>> print(cg.lower, cg.upper, cg.converged, cg.iterations)
    2.0 2.0 True 3
    >>> cg.columns
    [(0,), (1,), (2,), (0, 2), (0, 1)]
    >>> cg.predict(D).tolist()        # patient 5 is the one false positive
    [True, True, True, False, False, True]

    lower == upper, so "fever" is certified optimal: no rule set over any conjunction of the
    three items has a smaller objective than 2 (= 1 for the rule's length + 1 false positive).

    The bound and the integer solution can differ. Three sick patients and three items, each item
    shared by two of them, plus two healthy patients with no item: the LP takes every item at 1/2
    (value 1.5), while any integer rule set costs at least 2. Column generation alone leaves this
    gap open; `BranchAndPrice` closes it.

    >>> D = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0], dtype=bool)
    >>> cg = ColumnGeneration(gamma=0.5).fit(D, y)
    >>> print(cg.lower, cg.upper, cg.selected)
    1.5 2.0 [(0,), (2,)]
    """

    def __init__(self, gamma=1.0, max_len=None, n_columns=10, max_iter=500, time_limit=60, time_budget=None,
                 tiebreak=True, min_frac=0.0, class_weight=None, complexity_budget=None, fairness_eps=None):
        self.gamma = gamma
        self.max_len = max_len
        self.n_columns = n_columns
        self.max_iter = max_iter
        self.time_limit = time_limit
        self.time_budget = time_budget
        self.tiebreak = tiebreak
        self.min_frac = min_frac
        self.class_weight = class_weight
        self.complexity_budget = complexity_budget
        self.fairness_eps = fairness_eps

    def _setup(self, D, y, groups):
        """Error costs of the master: _fn (one per positive row, the cost of missing it), _fp (per
        row, the cost of covering it; 0 on the positives) and, with fairness_eps, the coefficients
        of the two equalized-odds constraints (_fair)."""
        n, P, Z = len(y), int(y.sum()), int((~y).sum())
        balanced = self.class_weight == "balanced"
        self._fn = np.full(P, n / (2 * P) if balanced else 1.0)
        self._fp = np.where(~y, n / (2 * Z) if balanced else 1.0, 0.0)
        self._fair = None
        if self.fairness_eps is not None:
            g = np.asarray(groups, dtype=bool)
            fp_coef = np.where(~y & ~g, 1 / max(1, (~y & ~g).sum()), 0.0) - np.where(~y & g, 1 / max(1, (~y & g).sum()), 0.0)
            pos = np.flatnonzero(y)
            fn_coef = np.where(~g[pos], 1 / max(1, (y & ~g).sum()), 0.0) - np.where(g[pos], 1 / max(1, (y & g).sum()), 0.0)
            self._fair = (fp_coef, fn_coef)

    def _system(self, D, y, columns):
        """Objective c and rows A x <= b over x = (w_1..w_K, xi_1..xi_P)."""
        pos = np.flatnonzero(y)
        covers = np.array([_cover(D.T, c, len(y)) for c in columns]).T   # rows x K
        lengths = np.array([1 + len(c) for c in columns], dtype=float)
        K, P = len(columns), len(pos)
        c = np.concatenate([self._fp @ covers + self.gamma * lengths, self._fn])
        rows = [np.hstack([-covers[pos].astype(float), -np.eye(P)])]
        b = [-np.ones(P)]
        if self.complexity_budget is not None:
            rows.append(np.concatenate([lengths, np.zeros(P)])[None, :])
            b.append([self.complexity_budget])
        if self._fair is not None:
            fp_coef, fn_coef = self._fair
            for fp_row, fn_row in ((fp_coef @ covers, np.zeros(P)), (np.zeros(K), fn_coef)):
                row = np.concatenate([fp_row, fn_row])
                rows += [row[None, :], -row[None, :]]
                b += [[self.fairness_eps], [self.fairness_eps]]
        return c, csr_matrix(np.vstack(rows)), np.concatenate(b), K, P

    def _row_weights(self, lp, P):
        """Pricing data from the LP duals: (per-row weights a_t, length coefficient)."""
        m = lp.ineqlin.marginals          # <= 0 for A x <= b rows
        weight = self._fp.copy()
        weight[self._pos] = m[:P]         # -mu_i on the positives
        r, length_coef = P, self.gamma
        if self.complexity_budget is not None:
            length_coef -= m[r]
            r += 1
        if self._fair is not None:
            weight += (m[r + 1] - m[r]) * self._fair[0]
        return weight, length_coef

    def _integer(self, c, A, b, K, P, extra=None):
        """The integer master over the generated columns: w_c in {0, 1}, xi_t in [0, 1]."""
        constraints = [LinearConstraint(A, -np.inf, b)] + ([extra] if extra is not None else [])
        return milp(c, constraints=constraints, integrality=np.concatenate([np.ones(K), np.zeros(P)]),
                    bounds=(0, 1), options={"time_limit": self.time_limit})

    def _tiebreak(self, D, y, columns, ip, c, A, b, K, P):
        """Among the integer solutions with the optimal objective (up to 1e-6), the one whose clauses
        have the largest total chi-square; falls back to `ip` if that solve finds nothing."""
        covers =np.array([_cover(D.T, col, len(y)) for col in columns]).T
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        score = np.array([float(chi2(int(covers[y, k].sum()), int(covers[~y, k].sum()), n_pos, n_neg))
                          for k in range(K)])
        res = milp(np.concatenate([-score, np.zeros(P)]),
                   constraints=[LinearConstraint(A, -np.inf, b), LinearConstraint(csr_matrix(c[None, :]), -np.inf, ip.fun + 1e-6)],
                   integrality=np.concatenate([np.ones(K), np.zeros(P)]), bounds=(0, 1),
                   options={"time_limit": self.time_limit})
        return res if res.x is not None else ip

    def fit(self, D, y, groups=None):
        """Learn a rule set on the item matrix D (n_rows, n_items) and labels y; returns self.

        groups (Boolean, one per row) is the protected attribute, needed only with fairness_eps.
        Steps: (1) start from the single items; (2) solve the master LP and read the dual prices;
        (3) price: search for clauses with negative reduced cost and add them; repeat (2)-(3) until
        pricing finds none (the LP is then optimal over all clauses, and its value is `lower`);
        (4) solve the integer master over the generated columns (`upper`, `selected`).
        """
        D = np.asarray(D, dtype=bool)
        y = np.asarray(y, dtype=bool)
        self._pos = np.flatnonzero(y)
        self._setup(D, y, groups)
        min_count = int(np.ceil(self.min_frac * y.sum()))
        # (1) initial columns: every single item that covers enough positives (or the empty clause)
        columns = [(j,) for j in range(D.shape[1]) if D[y, j].sum() >= max(1, min_count)] or [()]
        max_len = D.shape[1] if self.max_len is None else self.max_len
        self.iterations, self.converged, self.duals = 0, False, []
        deadline = None if self.time_budget is None else time.time() + self.time_budget
        for self.iterations in range(1, self.max_iter + 1):
            # (2) restricted master LP over the current columns, and its duals
            c, A, b, K, P = self._system(D, y, columns)
            lp = linprog(c, A_ub=A, b_ub=b, bounds=(0, None), method="highs")
            # duals -> pricing data: rc(c) = length_coef * (1 + |c|) + sum of weight[t] over cov(c); a positive
            # row gets weight -mu_t (a gain row), a negative row its false-positive cost (a cost row)
            weight, length_coef = self._row_weights(lp, P)
            self.duals.append(-weight[self._pos])     # mu_i, the price of each positive row
            # (3) pricing
            known = set(columns)
            for length in range(1, max_len + 1):
                # short clauses first, stopping at the first length that yields improving columns;
                # only when every length up to max_len has none is the LP certified optimal
                info = {}
                best_rc, _, new = price_weighted(D, weight, length_coef, length, self.n_columns, stop_early=True,
                                                 deadline=deadline, info=info, min_count=min_count, support=y)
                new = [col for col in new if col not in known]
                if new:
                    break
            if not new and best_rc < -1e-9 and info["complete"]:
                # every improving clause found is already in the LP, which only the LP solver's
                # tolerances (about 1e-7) can cause: a full search either finds a new one or shows
                # that only pool columns price below zero
                info = {}
                best_rc, _, found = price_weighted(D, weight, length_coef, max_len, len(columns) + self.n_columns,
                                                   deadline=deadline, info=info, min_count=min_count, support=y)
                new = [col for col in found if col not in known]
            if not new:
                # CERTIFICATE: the search over generators up to max_len found no new clause with negative
                # reduced cost. Since a generator has the least rc among the itemsets with its cover, no
                # clause at all has one: the LP is optimal over every clause (up to the LP solver's
                # tolerances), provided the search was not cut by the deadline
                self.converged = info["complete"]
                break
            columns += new                             # add the improving columns and solve the LP again
        self.restricted_lp = lp.fun
        self.lower = lp.fun if self.converged else float("nan")   # a lower bound only once certified
        # (4) integer master over the generated columns
        c, A, b, K, P = self._system(D, y, columns)
        ip = self._integer(c, A, b, K, P)
        self.columns = columns
        if ip.x is None:
            # the integer solve stopped before any solution: return the empty rule set (every positive
            # missed), which is feasible for every master variant
            self.upper, self.selected = float(self._fn.sum()), []
            return self
        self.upper = ip.fun
        if self.tiebreak:
            ip = self._tiebreak(D, y, columns, ip, c, A, b, K, P)
        self.selected = [columns[k] for k in np.flatnonzero(np.round(ip.x[:len(columns)]))]
        return self

    def predict(self, D):
        """True on the rows covered by at least one selected clause (the rule set is an OR of ANDs)."""
        D = np.asarray(D, dtype=bool)
        pred = np.zeros(len(D), dtype=bool)
        for c in self.selected:
            pred |= _cover(D.T, c, len(D))
        return pred


def enumerate_generators(D, y, max_len=None, min_count=1, max_covers=None, deadline=None):
    """One shortest clause per cover over the generator itemsets of D with at least min_count
    positive rows and at most max_len items: ({cover bitset: itemset}, complete).

    complete is False when the search stopped at max_covers distinct covers or at the deadline
    (a time.time() value). Clauses covering no positive row are skipped with their subtrees:
    they can only add cost to a rule set.

    Examples
    --------
    The toy data has seven distinct covers, so seven clauses represent every rule anyone could
    write over the three items (bit i of a key = row i):

    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> clauses, complete = enumerate_generators(D, y)
    >>> complete, sorted(clauses.values())
    (True, [(), (0,), (0, 1), (0, 2), (1,), (1, 2), (2,)])
    >>> bin(next(cover for cover, c in clauses.items() if c == (0,)))     # fever: rows 0, 1, 2, 5
    '0b100111'

    (0, 1, 2) is absent: it covers only patient 2, like (1, 2), which is shorter.
    """
    D = np.asarray(D, dtype=bool)
    y = np.asarray(y, dtype=bool)
    n, m = D.shape
    max_len = m if max_len is None else max_len
    item = [_bits(D[:, j]) for j in range(m)]
    positives = _bits(y)
    everything = (1 << n) - 1
    best = {}
    complete = [True]

    def cover_of(itemset):
        cover = everything
        for j in itemset:
            cover &= item[j]
        return cover

    def visit(itemset, cover):
        if not complete[0]:
            return
        if (max_covers is not None and len(best) >= max_covers) or (deadline is not None and time.time() > deadline):
            complete[0] = False
            return
        if (cover & positives).bit_count() >= max(1, min_count) and (cover not in best or len(itemset) < len(best[cover])):
            best[cover] = itemset
        if len(itemset) >= max_len:
            return
        start = itemset[-1] + 1 if itemset else 0
        for j in range(start, m):
            new_cover = cover & item[j]
            # generator check, part 1 (same cover as c) and too few positives
            if new_cover == cover or (new_cover & positives).bit_count() < max(1, min_count):
                continue
            extended = itemset + (j,)
            # generator check, part 2: dropping any other item must enlarge the cover
            if all(new_cover != cover_of(extended[:x] + extended[x + 1:]) for x in range(len(extended) - 1)):
                visit(extended, new_cover)

    visit((), everything)
    return best, complete[0]


class EnumerationMIP:
    """Baseline: enumerate every clause (one shortest per cover) up to max_len items, then solve the
    same integer master as ColumnGeneration / BranchAndPrice over all of them as a single MIP.

    It is exact when the enumeration completes and the MIP is solved to optimality, but it
    materializes the whole language. status is "optimal", "mip_time_limit", "too_many_covers"
    (more than max_covers), "too_large" (the MIP's cover matrix would exceed max_nonzeros) or
    "enumeration_time_limit"; lower and upper are the MIP's dual bound and objective when a MIP
    was solved.

    Examples
    --------
    >>> import numpy as np
    >>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
    >>> y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
    >>> mip = EnumerationMIP(gamma=0.5).fit(D, y)
    >>> print(mip.status, mip.n_covers, mip.selected, mip.upper)
    optimal 7 [(0,)] 2.0

    Same answer as ColumnGeneration, but every cover had to be listed first; on real data sets
    their number explodes, which is what column generation avoids.
    """

    def __init__(self, gamma=1.0, max_len=None, min_frac=0.0, max_covers=500_000, max_nonzeros=50_000_000,
                 enumeration_time=300, time_limit=300):
        self.gamma = gamma
        self.max_len = max_len
        self.min_frac = min_frac
        self.max_covers = max_covers
        self.max_nonzeros = max_nonzeros
        self.enumeration_time = enumeration_time
        self.time_limit = time_limit

    def fit(self, D, y):
        D = np.asarray(D, dtype=bool)
        y = np.asarray(y, dtype=bool)
        n, pos = len(y), np.flatnonzero(y)
        start = time.time()
        clauses, complete = enumerate_generators(D, y, self.max_len, int(np.ceil(self.min_frac * y.sum())),
                                                 self.max_covers, start + self.enumeration_time)
        self.n_covers, self.enumeration_seconds = len(clauses), time.time() - start
        self.selected, self.lower, self.upper, self.optimal = [], float("nan"), float("nan"), False
        if not complete:
            self.status = "too_many_covers" if len(clauses) >= self.max_covers else "enumeration_time_limit"
            return self
        if not clauses:                                  # no clause may be used: every positive is missed
            self.status, self.optimal, self.upper, self.lower = "optimal", True, float(len(pos)), float(len(pos))
            return self
        itemsets = list(clauses.values())
        positives, negatives = _bits(y), _bits(~y)
        self.nonzeros = sum((cover & positives).bit_count() for cover in clauses)
        if self.nonzeros > self.max_nonzeros:
            self.status = "too_large"
            return self
        n_bytes = (n + 7) // 8
        rows, cols = [], []
        for k, cover in enumerate(clauses):
            bits = np.unpackbits(np.frombuffer(cover.to_bytes(n_bytes, "little"), dtype=np.uint8), bitorder="little")
            hit = np.flatnonzero(bits[pos])          # indices among the positive rows
            rows.append(hit)
            cols.append(np.full(len(hit), k))
        K, P = len(itemsets), len(pos)
        cover_matrix = csr_matrix((np.ones(self.nonzeros), (np.concatenate(rows), np.concatenate(cols))), shape=(P, K))
        cost = np.array([(cover & negatives).bit_count() + self.gamma * (1 + len(c)) for cover, c in clauses.items()])
        A = hstack([cover_matrix, identity(P, format="csr")], format="csr")
        res = milp(np.concatenate([cost, np.ones(P)]), constraints=[LinearConstraint(A, 1, np.inf)],
                   integrality=np.concatenate([np.ones(K), np.zeros(P)]), bounds=(0, 1),
                   options={"time_limit": self.time_limit})
        self.mip_seconds = time.time() - start - self.enumeration_seconds
        if res.x is None:
            self.status = "mip_time_limit"
            return self
        self.upper = float(res.fun)
        self.lower = float(getattr(res, "mip_dual_bound", np.nan))
        self.optimal = res.status == 0
        self.status = "optimal" if self.optimal else "mip_time_limit"
        self.selected = [itemsets[k] for k in np.flatnonzero(np.round(res.x[:K]))]
        return self

    def predict(self, D):
        D = np.asarray(D, dtype=bool)
        pred = np.zeros(len(D), dtype=bool)
        for c in self.selected:
            pred |= _cover(D.T, c, len(D))
        return pred
