"""Itemsets over a Boolean item matrix D (rows x items): covers and closures.

An itemset is a frozenset of item indices; its cover is the set of rows that
contain all its items.

The examples use the six-patient toy data (items 0 = fever, 1 = cough, 2 = headache):

>>> import numpy as np
>>> D = np.array([[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=bool)
>>> cover(D, {0, 1}).tolist()                 # fever and cough: patients 0 and 2
[True, False, True, False, False, False]
>>> sorted(int(j) for j in closure(D, {1, 2}))  # only patient 2 has cough and headache, and has all three
[0, 1, 2]
>>> is_generator(D, {0, 1}), is_generator(D, {0, 1, 2})   # {1, 2} already covers what {0, 1, 2} does
(True, False)
>>> rule_matrix(D, [{0}, {1, 2}]).astype(int).tolist()
[[1, 0], [1, 0], [1, 1], [0, 0], [0, 0], [1, 0]]
"""

import numpy as np


def cover(D, itemset):
    """Boolean array of the rows that contain every item of the itemset."""
    return D[:, sorted(itemset)].all(axis=1) if itemset else np.ones(len(D), dtype=bool)


def closure(D, itemset):
    """The items shared by every row of the itemset's cover."""
    return frozenset(np.flatnonzero(D[cover(D, itemset)].all(axis=0)))


def is_generator(D, itemset):
    """No one-item-smaller subset has the same cover."""
    size = cover(D, itemset).sum()
    return all(cover(D, itemset - {j}).sum() > size for j in itemset)


def rule_matrix(D, rules):
    """Boolean matrix (n_rows, n_rules): row i satisfies every item of rule k."""
    if not rules:
        return np.zeros((len(D), 0), dtype=bool)
    return np.column_stack([cover(D, r) for r in rules])
