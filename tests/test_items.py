import numpy as np
import pandas as pd
import pytest

from brbp.items import complement_index, item_mask, item_matrix, item_name, make_items


def frame():
    return pd.DataFrame({"fever": [True, True, False, False, True, False],
                         "age": [30.0, 62.0, 71.0, 45.0, np.nan, 55.0],
                         "blood": ["A", "B", "O", "A", "B", "O"],
                         "sex": ["f", "m", "f", "m", "f", "m"]})


def test_item_language_by_column_type():
    items = make_items(frame(), n_bins=2)
    by_column = {}
    for col, op, value in items:
        by_column.setdefault(col, []).append((op, value))
    assert by_column["fever"] == [("==", True)]
    assert [op for op, _ in by_column["age"]] == ["<=", ">"]         # one cut: the median
    assert by_column["blood"] == [(op, v) for v in "ABO" for op in ("==", "!=")]
    assert by_column["sex"] == [("==", "f"), ("==", "m")]             # two values: no negated items


def test_numeric_cuts_ignore_missing_values_and_never_split_off_nothing():
    X = pd.DataFrame({"x": [1.0, 2.0, 2.0, 2.0, np.nan]})
    # quantiles of the observed values: 1.75, 2, 2; the cut at the maximum would leave `x > 2` empty
    assert make_items(X, n_bins=4) == [("x", "<=", 1.75), ("x", ">", 1.75)]


def test_item_mask_semantics():
    X = frame()
    assert item_mask(X, ("age", ">", 50.0)).tolist() == [False, True, True, False, False, True]
    assert item_mask(X, ("age", "<=", 50.0)).tolist() == [True, False, False, True, False, False]
    # a missing value satisfies no item, a negated one included
    assert not item_mask(X, ("age", ">", 50.0))[4] and not item_mask(X, ("age", "<=", 50.0))[4]
    X = pd.DataFrame({"c": ["a", None, "b"]})
    assert item_mask(X, ("c", "!=", "a")).tolist() == [False, False, True]
    assert item_mask(X, ("c", "==", "a")).tolist() == [True, False, False]


def test_unknown_operator_is_rejected():
    with pytest.raises(ValueError):
        item_mask(frame(), ("age", "~", 3))


def test_item_matrix_matches_the_items():
    X = frame()
    items = make_items(X, n_bins=3)
    D = item_matrix(X, items)
    assert D.shape == (len(X), len(items)) and D.dtype == bool
    for j, item in enumerate(items):
        assert D[:, j].tolist() == item_mask(X, item).tolist()


def test_item_names():
    assert item_name(("fever", "==", True)) == "fever"
    assert item_name(("age", "<=", 50.0)) == "age <= 50"
    assert item_name(("age", ">", 0.55)) == "age > 0.55"
    assert item_name(("blood", "==", "A")) == "blood == A"


def test_complements_partition_the_rows():
    X = frame()
    items = make_items(X, n_bins=3)
    D = item_matrix(X, items)
    for j, k in enumerate(complement_index(items)):
        if k < 0:
            continue
        assert complement_index(items)[k] == j
        known = ~X[items[j][0]].isna().to_numpy()
        assert not (D[:, j] & D[:, k]).any()
        assert (D[:, j] | D[:, k])[known].all()


def test_binary_categorical_items_complement_each_other():
    items = [("sex", "==", "f"), ("sex", "==", "m")]
    assert complement_index(items) == [1, 0]
