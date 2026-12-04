import numpy as np

from brbp.itemsets import closure, cover, is_generator, rule_matrix
from conftest import random_instance


def test_empty_itemset_covers_every_row(toy):
    D, _ = toy
    assert cover(D, set()).all()
    assert cover(D, frozenset()).shape == (len(D),)


def test_cover_is_the_conjunction(toy):
    D, _ = toy
    assert cover(D, {0, 1}).tolist() == (D[:, 0] & D[:, 1]).tolist()


def test_closure_keeps_the_cover_and_is_the_largest_such_itemset():
    for seed in range(20):
        D, _ = random_instance(seed, n=9, m=5)
        for items in ({0}, {1, 2}, {0, 3, 4}):
            c = closure(D, items)
            if cover(D, items).any():
                assert set(items) <= c
                assert cover(D, c).tolist() == cover(D, items).tolist()
                for j in set(range(D.shape[1])) - c:
                    assert cover(D, c | {j}).sum() < cover(D, c).sum()


def test_generators_have_a_strictly_smaller_cover_than_every_subset():
    for seed in range(20):
        D, _ = random_instance(seed, n=9, m=5)
        for items in ({0, 1}, {1, 2, 3}, {0, 2, 3, 4}):
            expected = all(cover(D, set(items) - {j}).sum() > cover(D, items).sum() for j in items)
            assert is_generator(D, set(items)) == expected


def test_empty_itemset_is_a_generator(toy):
    assert is_generator(toy[0], set())


def test_rule_matrix(toy):
    D, _ = toy
    R = rule_matrix(D, [{0}, {1, 2}])
    assert R.shape == (6, 2)
    assert R[:, 0].tolist() == D[:, 0].tolist()
    assert R[:, 1].tolist() == (D[:, 1] & D[:, 2]).tolist()
    assert rule_matrix(D, []).shape == (6, 0)
