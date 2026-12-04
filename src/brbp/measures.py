"""Quality measures of an itemset from its positive and negative cover sizes (p, n)."""

from fractions import Fraction


def chi2(p, n, n_pos, n_neg):
    """Exact chi-square of the 2x2 table (p, n, n_pos - p, n_neg - n), as a Fraction (0 if degenerate).

    p, n: positives and negatives the itemset covers; n_pos, n_neg: totals in the data. Used to
    break ties between equally good rule sets (more discriminative rules win).

    >>> chi2(3, 1, 3, 3)          # "fever" on the toy data: 3 of 3 sick, 1 of 3 healthy
    Fraction(3, 1)
    >>> chi2(2, 2, 4, 4)          # same rate on both classes: independent of the label
    Fraction(0, 1)
    >>> chi2(2, 0, 3, 0)          # no negative row at all: the table is degenerate
    Fraction(0, 1)
    """
    N, r = n_pos + n_neg, p + n
    if r == 0 or r == N or n_pos == 0 or n_neg == 0:
        return Fraction(0)
    return Fraction(N * (p * n_neg - n * n_pos) ** 2, n_pos * n_neg * r * (N - r))
