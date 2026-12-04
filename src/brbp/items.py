"""Items: Boolean literals over the columns of a data frame, and their evaluation on rows."""

import numpy as np
import pandas as pd

COMPLEMENT = {"<=": ">", ">": "<=", "==": "!=", "!=": "=="}


def make_items(X, n_bins=4):
    """Build the item language of a data frame.

    Boolean columns (already binarized data) give the single item `col == True`.
    Numeric columns give `col <= t` and `col > t` at the inner quantiles
    (unsupervised, so they can be computed on a training fold). Other columns
    give `col == v`, plus `col != v` when the column has more than two values.
    Returns a list of items (column, op, value).

    >>> import pandas as pd
    >>> X = pd.DataFrame({"fever": [True, True, True, False, False, True],
    ...                   "age": [30, 62, 71, 45, 28, 55],
    ...                   "blood": ["A", "B", "O", "A", "B", "O"]})
    >>> [item_name(item) for item in make_items(X, n_bins=2)]
    ['fever', 'age <= 50', 'age > 50', 'blood == A', 'blood != A', 'blood == B', 'blood != B', 'blood == O', 'blood != O']

    With n_bins=2 the only cut of `age` is its median, 50.
    """
    items = []
    for col in X.columns:
        x = X[col].dropna()
        if pd.api.types.is_bool_dtype(x):
            items.append((col, "==", True))
        elif pd.api.types.is_numeric_dtype(x):
            qs = np.quantile(x, [k / n_bins for k in range(1, n_bins)])
            for t in np.unique(qs):
                if t < x.max():
                    items += [(col, "<=", float(t)), (col, ">", float(t))]
        else:
            values = sorted(x.unique())
            ops = ("==", "!=") if len(values) > 2 else ("==",)
            items += [(col, op, v) for v in values for op in ops]
    return items


def item_name(item):
    """Readable name of an item.

    >>> item_name(("fever", "==", True)), item_name(("age", ">", 50.0)), item_name(("blood", "!=", "A"))
    ('fever', 'age > 50', 'blood != A')
    """
    col, op, value = item
    if value is True:
        return str(col)
    if isinstance(value, float):
        value = f"{value:g}"
    return f"{col} {op} {value}"


def item_mask(X, item):
    """Boolean array: the item holds on each row (missing values satisfy no item)."""
    col, op, value = item
    x = X[col]
    if op == "<=":
        mask = x <= value
    elif op == ">":
        mask = x > value
    elif op == "==":
        mask = x == value
    elif op == "!=":
        mask = x.notna() & (x != value)
    else:
        raise ValueError(f"unknown operator {op!r}")
    return mask.to_numpy(dtype=bool)


def item_matrix(X, items):
    """Boolean matrix D (n_rows, n_items): D[i, j] is True iff item j holds on row i.

    This is the input D of ColumnGeneration and BranchAndPrice.

    >>> import pandas as pd
    >>> X = pd.DataFrame({"fever": [True, False, True], "age": [30, 62, 71]})
    >>> items = [("fever", "==", True), ("age", ">", 50.0)]
    >>> item_matrix(X, items).astype(int).tolist()
    [[1, 0], [0, 1], [1, 1]]
    """
    return np.column_stack([item_mask(X, item) for item in items])


def complement_index(items):
    """For each item, the index of its complement item, or -1 if the language has none.

    >>> complement_index([("fever", "==", True), ("age", "<=", 50.0), ("age", ">", 50.0)])
    [-1, 2, 1]
    """
    index = {item: j for j, item in enumerate(items)}
    result = []
    for col, op, value in items:
        j = index.get((col, COMPLEMENT[op], value), -1)
        if j < 0 and op == "==" and value is not True:
            others = [k for (c, o, v), k in index.items() if c == col and o == "==" and v != value]
            j = others[0] if len(others) == 1 else -1
        result.append(j)
    return result
