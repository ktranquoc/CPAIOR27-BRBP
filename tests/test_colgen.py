import numpy as np
import pytest

from brbp.colgen import SLICE_BITS, ColumnGeneration, EnumerationMIP, enumerate_generators, price, price_weighted
from brbp.itemsets import is_generator
from conftest import brute_force, cover_of, itemsets, objective, planted_instance, random_instance


def reduced_cost(D, weight, gamma, itemset):
    return gamma * (1 + len(itemset)) + float(np.asarray(weight)[cover_of(D, itemset)].sum())


def test_pricing_finds_the_minimum_reduced_cost():
    for seed in range(30):
        D, _ = random_instance(seed, n=9, m=4)
        weight = np.random.default_rng(seed).integers(-3, 4, len(D)).astype(float)
        gamma = [0.0, 0.5, 1.0][seed % 3]
        expected = min(reduced_cost(D, weight, gamma, c) for c in itemsets(4, 4))
        best_rc, best, _ = price_weighted(D, weight, gamma, exact=True)
        assert best_rc == pytest.approx(expected)
        assert reduced_cost(D, weight, gamma, best) == pytest.approx(best_rc)


def test_pricing_returns_improving_generators_best_first():
    """Columns are improving generators, best first, led by the minimum; the search prunes the subtrees that
    cannot beat the best clause found, so it does not list every improving generator."""
    for seed in range(30):
        D, y = random_instance(seed, n=9, m=4)
        weight = np.random.default_rng(100 + seed).integers(-3, 3, len(D)).astype(float)
        gamma = 0.5
        best_rc, best, columns = price_weighted(D, weight, gamma, n_columns=1000)
        improving = {c for c in itemsets(4, 4) if reduced_cost(D, weight, gamma, c) < -1e-9
                     and is_generator(D, set(c))}
        assert set(columns) <= improving
        assert bool(columns) == bool(improving)
        if improving:
            rcs = [reduced_cost(D, weight, gamma, c) for c in columns]
            assert rcs == sorted(rcs)
            assert best_rc == pytest.approx(min(reduced_cost(D, weight, gamma, c) for c in improving))
            assert columns[0] == best



def many_weights(seed, n, m):
    """A random item matrix and row weights whose negative values are more than SLICE_BITS distinct ones, so that
    price_weighted uses its bit-sliced bounds."""
    rng = np.random.default_rng(seed)
    D = rng.random((n, m)) < rng.uniform(0.3, 0.7)
    weight = np.where(rng.random(n) < 0.6, -rng.uniform(0.01, 3.0, n).round(4), rng.uniform(0.0, 2.0, n).round(2))
    assert len(np.unique(weight[weight < 0])) > SLICE_BITS
    return D, weight


def test_sliced_bounds_find_the_minimum_reduced_cost():
    for seed in range(20):
        D, weight = many_weights(seed, n=40, m=6)
        gamma = [0.1, 0.5, 1.0, 2.0][seed % 4]
        expected = min(reduced_cost(D, weight, gamma, c) for c in itemsets(6, 6))
        for lazy in (False, True):
            best_rc, best, _ = price_weighted(D, weight, gamma, exact=True, lazy=lazy)
            assert best_rc == pytest.approx(expected)
            assert reduced_cost(D, weight, gamma, best) == pytest.approx(best_rc)


def test_sliced_bounds_and_lazy_losses_change_neither_columns_nor_visited_itemsets():
    """The bit-sliced bounds only loosen the bounds of (c) and the lazy losses only defer the exact sums: with them,
    the search returns the same columns and visits the same itemsets as with exact bounds computed eagerly."""
    for seed in range(40):
        D, weight = many_weights(100 + seed, n=60, m=9)
        gamma, exact = [0.1, 0.5, 1.0][seed % 3], seed % 4 == 0
        runs = []
        for options in (dict(sliced=False, pass_loss=False, lazy=False), dict(sliced=True, pass_loss=True, lazy=False),
                        dict(sliced=True, pass_loss=True, lazy=True)):
            stats = {}
            best_rc, _, columns = price_weighted(D, weight, gamma, max_len=4, n_columns=1000, exact=exact,
                                                 stats=stats, **options)
            runs.append((best_rc, set(columns), stats["nodes"]))
        for best_rc, columns, _ in runs[1:]:
            assert best_rc == pytest.approx(runs[0][0])
            assert columns == runs[0][1]
        assert runs[1][2] == runs[2][2]           # lazy: the same visited itemsets as the eager sliced search

def test_n_columns_caps_the_answer():
    D, y = planted_instance(1)
    _, _, columns = price_weighted(D, np.where(y, -1.0, 1.0), 0.1, n_columns=2)
    assert len(columns) <= 2


def test_forbidden_covers_are_excluded():
    D, y = planted_instance(3)
    weight = np.where(y, -1.0, 1.0)
    _, _, columns = price_weighted(D, weight, 0.25, n_columns=1000)
    from brbp.colgen import _bits
    banned = _bits(cover_of(D, columns[0]))
    _, _, remaining = price_weighted(D, weight, 0.25, n_columns=1000, forbidden={banned})
    assert columns[0] not in remaining
    assert all(_bits(cover_of(D, c)) != banned for c in remaining)


def test_min_count_restricts_the_positive_cover():
    D, y = planted_instance(5)
    weight = np.where(y, -1.0, 1.0)
    _, _, columns = price_weighted(D, weight, 0.1, n_columns=1000, min_count=2, support=y)
    assert columns and all((cover_of(D, c) & y).sum() >= 2 for c in columns)


def test_max_len_bounds_the_clauses():
    D, y = planted_instance(7, m=5)
    weight = np.where(y, -1.0, 1.0)
    _, _, columns = price_weighted(D, weight, 0.1, max_len=2, n_columns=1000)
    assert columns and max(len(c) for c in columns) <= 2


def test_deadline_marks_the_search_incomplete():
    D, y = random_instance(1, n=9, m=4)
    info = {}
    price_weighted(D, np.where(y, -1.0, 1.0), 0.1, deadline=0.0, info=info)
    assert info["complete"] is False
    info = {}
    price_weighted(D, np.where(y, -1.0, 1.0), 0.1, info=info)
    assert info["complete"] is True


def test_price_wrapper_uses_the_duals_of_the_positives(toy):
    D, y = toy
    best_rc, best, _ = price(D, y, mu=[1, 1, 1], gamma=0.5)
    assert (best_rc, best) == (-1.0, (0,))


def test_enumerate_generators_lists_one_shortest_clause_per_useful_cover():
    for seed in range(15):
        D, y = random_instance(seed, n=9, m=4)
        clauses, complete = enumerate_generators(D, y)
        assert complete
        expected = {}
        for c in itemsets(4, 4):
            cov = cover_of(D, c)
            if (cov & y).any() and (cov.tobytes() not in expected or len(c) < len(expected[cov.tobytes()])):
                expected[cov.tobytes()] = c
        got = {cover_of(D, c).tobytes(): c for c in clauses.values()}
        assert {k: len(v) for k, v in got.items()} == {k: len(v) for k, v in expected.items()}


def test_enumeration_stops_at_the_cover_limit():
    D, y = random_instance(2, n=10, m=5)
    clauses, complete = enumerate_generators(D, y, max_covers=3)
    assert not complete and len(clauses) <= 3


@pytest.mark.parametrize("gamma", [0.5, 1.0, 2.0])
def test_column_generation_brackets_the_optimum(gamma):
    for seed in range(8):
        D, y = random_instance(seed, n=8, m=3)
        optimum = brute_force(D, y, gamma)
        cg = ColumnGeneration(gamma=gamma).fit(D, y)
        assert cg.converged
        assert cg.lower <= optimum + 1e-6 <= cg.upper + 2e-6
        assert objective(D, y, cg.selected, gamma) == pytest.approx(cg.upper)
        covered = np.zeros(len(y), dtype=bool)
        for c in cg.selected:
            covered |= cover_of(D, c)
        assert cg.predict(D).tolist() == covered.tolist()


def test_column_generation_respects_max_len():
    D, y = random_instance(4, n=10, m=5)
    cg = ColumnGeneration(gamma=0.5, max_len=1).fit(D, y)
    assert all(len(c) <= 1 for c in cg.columns)
    assert cg.lower <= brute_force(D, y, 0.5, max_len=1) + 1e-6


def test_column_generation_without_certificate_has_no_lower_bound():
    D, y = random_instance(6, n=10, m=5)
    cg = ColumnGeneration(gamma=0.5, time_budget=0.0).fit(D, y)
    assert not cg.converged and np.isnan(cg.lower)


def test_class_weight_balanced_changes_the_costs_but_stays_valid():
    D, y = random_instance(9, n=10, m=4)
    cg = ColumnGeneration(gamma=0.5, class_weight="balanced").fit(D, y)
    assert cg.converged and cg.lower <= cg.upper + 1e-6


def test_enumeration_mip_agrees_with_brute_force():
    for seed in range(8):
        D, y = random_instance(seed, n=8, m=3)
        mip = EnumerationMIP(gamma=1.0).fit(D, y)
        assert mip.status == "optimal"
        assert mip.upper == pytest.approx(brute_force(D, y, 1.0))
        assert objective(D, y, mip.selected, 1.0) == pytest.approx(mip.upper)
