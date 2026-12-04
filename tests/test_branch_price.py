import numpy as np
import pytest

from brbp.branch_price import BranchAndPrice
from brbp.colgen import price_weighted
from conftest import brute_force, objective, random_instance


@pytest.mark.parametrize("gamma", [1.0, 2.0])
def test_integer_gamma_gives_the_exact_optimum(gamma):
    for seed in range(12):
        D, y = random_instance(seed, n=8, m=3)
        bp = BranchAndPrice(gamma=gamma, tiebreak=False).fit(D, y)
        optimum = brute_force(D, y, gamma)
        assert bp.optimal
        assert bp.lower == bp.upper == pytest.approx(optimum)
        assert objective(D, y, bp.selected, gamma) == pytest.approx(optimum)


def test_fractional_gamma_gives_a_certified_bracket():
    for seed in range(8):
        D, y = random_instance(seed, n=8, m=3)
        bp = BranchAndPrice(gamma=0.5, tiebreak=False).fit(D, y)
        optimum = brute_force(D, y, 0.5)
        assert bp.lower <= optimum + 1e-9 and bp.upper == pytest.approx(optimum)
        assert bp.upper - bp.lower < 1e-5     # the certified bound sits a few 1e-7 below the optimum


def test_max_len_restricts_the_language():
    for seed in range(6):
        D, y = random_instance(seed, n=8, m=4)
        bp = BranchAndPrice(gamma=1.0, max_len=1, tiebreak=False).fit(D, y)
        assert all(len(c) <= 1 for c in bp.selected)
        assert bp.optimal and bp.upper == pytest.approx(brute_force(D, y, 1.0, max_len=1))


def test_branching_closes_the_gap_that_column_generation_leaves():
    D = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0], [0, 0, 0]], dtype=bool)
    y = np.array([1, 1, 1, 0, 0], dtype=bool)
    bp = BranchAndPrice(gamma=0.5).fit(D, y)
    assert bp.root_lower < 2.0 == bp.upper
    assert bp.optimal and bp.nodes == 3 and bp.branches_class == 1
    assert bp.lower == pytest.approx(2.0)


def test_node_limit_leaves_a_valid_bracket():
    D, y = random_instance(11, n=14, m=6)
    bp = BranchAndPrice(gamma=1.0, node_limit=1, tiebreak=False).fit(D, y)
    optimum = brute_force(D, y, 1.0)
    assert bp.lower <= optimum + 1e-9 <= bp.upper + 1e-9


def test_lagrangian_and_smoothing_do_not_change_the_result():
    for seed in range(6):
        D, y = random_instance(seed, n=9, m=4)
        reference = BranchAndPrice(gamma=1.0, tiebreak=False).fit(D, y)
        for options in (dict(lagrangian=True), dict(smoothing=0.5), dict(lagrangian=True, lagrangian_every=3)):
            bp = BranchAndPrice(gamma=1.0, tiebreak=False, **options).fit(D, y)
            assert bp.optimal and bp.upper == pytest.approx(reference.upper)
            assert bp.lower == pytest.approx(reference.upper)


def test_linprog_and_incremental_masters_agree():
    for seed in range(5):
        D, y = random_instance(seed, n=8, m=3)
        a = BranchAndPrice(gamma=1.0, tiebreak=False, lp="linprog").fit(D, y)
        b = BranchAndPrice(gamma=1.0, tiebreak=False, lp="incremental").fit(D, y)
        assert a.upper == pytest.approx(b.upper) and a.lower == pytest.approx(b.lower)


def test_balanced_class_weights():
    D, y = random_instance(2, n=10, m=4)
    bp = BranchAndPrice(gamma=0.5, class_weight="balanced", tiebreak=False).fit(D, y)
    assert bp.lower <= bp.upper + 1e-9


def test_the_predictions_are_the_union_of_the_rule_covers():
    D, y = random_instance(3, n=10, m=4)
    bp = BranchAndPrice(gamma=1.0).fit(D, y)
    expected = np.zeros(len(y), dtype=bool)
    for c in bp.selected:
        expected |= D[:, list(c)].all(axis=1)
    assert bp.predict(D).tolist() == expected.tolist()


class CountingPricer:
    """A pricing function equal to the generator search, with a tolerance attribute."""

    tolerance = 1e-3

    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return price_weighted(*args, **kwargs)


def test_pricer_hook_is_used_and_does_not_change_the_result():
    D, y = random_instance(5, n=10, m=4)
    reference = BranchAndPrice(gamma=1.0, tiebreak=False).fit(D, y)
    pricer = CountingPricer()
    bp = BranchAndPrice(gamma=1.0, tiebreak=False, pricer=pricer).fit(D, y)
    assert pricer.calls == bp.pricing_calls > 0
    assert bp.upper == pytest.approx(reference.upper) and bp.lower == pytest.approx(reference.lower)


def test_bound_tolerance_comes_from_the_pricer_unless_given():
    D, y = random_instance(5, n=8, m=3)
    assert BranchAndPrice(gamma=1.0, pricer=CountingPricer()).fit(D, y)._bound_tol == 1e-3
    assert BranchAndPrice(gamma=1.0, pricer=CountingPricer(), bound_tol=1e-5).fit(D, y)._bound_tol == 1e-5
    assert BranchAndPrice(gamma=1.0).fit(D, y)._bound_tol < 1e-6
