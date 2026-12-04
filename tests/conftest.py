"""Shared helpers: random small instances and a brute-force optimum of the master problem."""
import itertools
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TOY_D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
TOY_Y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)


@pytest.fixture
def toy():
    return TOY_D.copy(), TOY_Y.copy()


def random_instance(seed, n=8, m=3, density=0.5):
    """A random item matrix and labels with at least one positive and one negative row."""
    rng = np.random.default_rng(seed)
    D = rng.random((n, m)) < density
    y = rng.random(n) < 0.5
    y[0], y[1] = True, False
    return D, y


def planted_instance(seed, n=12, m=4):
    """Like random_instance, with item 0 equal to the label up to one flipped row: rules worth adding exist."""
    D, y = random_instance(seed, n=n, m=m)
    D[:, 0] = y
    D[2, 0] = ~D[2, 0]
    return D, y


def itemsets(m, max_len):
    """Every itemset of at most max_len items out of m, the empty one included."""
    return [c for L in range(max_len + 1) for c in itertools.combinations(range(m), L)]


def cover_of(D, itemset):
    return D[:, list(itemset)].all(axis=1) if itemset else np.ones(len(D), dtype=bool)


def objective(D, y, rules, gamma):
    """The master objective of a rule set: positives left uncovered, plus for each rule the negatives it
    covers and gamma * (1 + its length)."""
    y = np.asarray(y, dtype=bool)
    covered = np.zeros(len(y), dtype=bool)
    value = 0.0
    for rule in rules:
        c = cover_of(D, rule)
        covered |= c
        value += int((c & ~y).sum()) + gamma * (1 + len(rule))
    return value + int((y & ~covered).sum())


def brute_force(D, y, gamma, max_len=None):
    """The optimum of the master over every rule set made of itemsets of at most max_len items.

    Exhaustive over the clauses and exact: a rule set costs the positives it leaves uncovered plus, for each
    rule, its negatives and gamma * (1 + length), so a dynamic program over the set of covered positives
    (one shortest itemset per cover) finds the minimum."""
    D = np.asarray(D, dtype=bool)
    y = np.asarray(y, dtype=bool)
    max_len = D.shape[1] if max_len is None else max_len
    positives = np.flatnonzero(y)
    shortest = {}
    for c in itemsets(D.shape[1], max_len):
        key = cover_of(D, c).tobytes()
        if key not in shortest or len(c) < len(shortest[key]):
            shortest[key] = c
    clauses = []
    for c in shortest.values():
        cov = cover_of(D, c)
        mask = sum(1 << k for k, t in enumerate(positives) if cov[t])
        clauses.append((mask, int((cov & ~y).sum()) + gamma * (1 + len(c))))
    best = {0: 0.0}
    for _ in range(len(positives)):          # a rule set never needs more rules than positives
        grown = dict(best)
        for mask, state in list(best.items()):
            for cmask, cost in clauses:
                new = mask | cmask
                if cost + state < grown.get(new, np.inf):
                    grown[new] = cost + state
        if grown == best:
            break
        best = grown
    return min(cost + len(positives) - mask.bit_count() for mask, cost in best.items())
