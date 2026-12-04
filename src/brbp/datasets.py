"""Loaders for the benchmark datasets; each returns (X, y) with y a Boolean array (True = positive)."""

from pathlib import Path

import numpy as np
import pandas as pd

CP4IM = ["anneal", "audiology", "australian-credit", "german-credit", "heart-cleveland", "hepatitis",
         "hypothyroid", "kr-vs-kp", "lymph", "mushroom", "primary-tumor", "soybean", "splice-1",
         "tic-tac-toe", "vote", "zoo-1"]

BENCHMARKS = ["heart", "mushroom-tiny"] + CP4IM


def load_heart(data_dir="data"):
    """UCI Heart Disease (Cleveland), raw attributes; positive class = disease."""
    df = pd.read_csv(Path(data_dir) / "heart.csv")
    return df.drop(columns="class"), (df["class"] == "disease").to_numpy()


def load_mushroom_tiny(data_dir="data"):
    """A small sample of the OpenML mushroom data, raw attributes; positive class = poisonous."""
    df = pd.read_csv(Path(data_dir) / "mushroom_tiny.csv")
    return df.drop(columns="class"), (df["class"] == "p").to_numpy()


def read_cp4im(path):
    """A CP4IM file: `@j: name` item headers, then `@data` and one transaction per line.

    Items are already binarized; the last number of each transaction is the
    class label (1 = positive). Returns a Boolean data frame (one column per item) and y.
    """
    names, rows, labels = {}, [], []
    in_data = False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("@data"):
                in_data = True
            elif line.startswith("@") and not in_data:
                key, _, rest = line[1:].partition(":")
                if key.isdigit():
                    names[int(key)] = rest.strip().replace("\\'", "'")
            elif in_data:
                values = [int(v) for v in line.split()]
                rows.append(values[:-1])
                labels.append(values[-1] == 1)
    D = np.zeros((len(rows), len(names)), dtype=bool)
    for t, items in enumerate(rows):
        D[t, items] = True
    return pd.DataFrame(D, columns=[names[j] for j in range(len(names))]), np.array(labels)


def load_cp4im(name, data_dir="data"):
    """A CP4IM benchmark by name, from `<data_dir>/cp4im/<name>.txt`."""
    return read_cp4im(Path(data_dir) / "cp4im" / f"{name}.txt")


def load_benchmark(name, data_dir="data"):
    """Any benchmark listed in BENCHMARKS."""
    if name == "heart":
        return load_heart(data_dir)
    if name == "mushroom-tiny":
        return load_mushroom_tiny(data_dir)
    if name in CP4IM:
        return load_cp4im(name, data_dir)
    raise ValueError(f"unknown benchmark {name!r}")
