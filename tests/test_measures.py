from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import chi2_contingency

from brbp.measures import chi2


def test_matches_scipy_on_random_tables():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        n_pos, n_neg = (int(v) for v in rng.integers(2, 30, 2))
        p, n = int(rng.integers(0, n_pos + 1)), int(rng.integers(0, n_neg + 1))
        table = [[p, n], [n_pos - p, n_neg - n]]
        if min(map(sum, table)) == 0 or min(map(sum, zip(*table))) == 0:
            assert chi2(p, n, n_pos, n_neg) == 0
            continue
        expected = chi2_contingency(table, correction=False)[0]
        assert float(chi2(p, n, n_pos, n_neg)) == pytest.approx(expected)
        checked += 1
    assert checked > 100


def test_is_exact():
    assert isinstance(chi2(3, 1, 3, 3), Fraction)
    assert chi2(3, 1, 3, 3) == 3


def test_independent_and_degenerate_tables_give_zero():
    assert chi2(2, 2, 4, 4) == 0       # same rate in both classes
    assert chi2(0, 0, 4, 4) == 0       # covers nothing
    assert chi2(4, 4, 4, 4) == 0       # covers everything
    assert chi2(2, 0, 3, 0) == 0       # no negative row at all


def test_swapping_the_classes_keeps_the_value():
    assert chi2(5, 2, 8, 6) == chi2(2, 5, 6, 8)
