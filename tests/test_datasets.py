import numpy as np
import pytest

from brbp.datasets import BENCHMARKS, CP4IM, load_benchmark, read_cp4im
from conftest import DATA


def test_read_cp4im(tmp_path):
    f = tmp_path / "tiny.txt"
    f.write_text("@0: a\n@1: b\n@2: it\\'s c\n@data\n0 1 1\n2 0\n\n1 2 1\n")
    X, y = read_cp4im(f)
    assert list(X.columns) == ["a", "b", "it's c"]
    assert X.to_numpy().astype(int).tolist() == [[1, 1, 0], [0, 0, 1], [0, 1, 1]]
    assert y.tolist() == [True, False, True]


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError):
        load_benchmark("no-such-dataset", DATA)


@pytest.mark.parametrize("name", CP4IM)
def test_cp4im_benchmarks_are_boolean_with_both_classes(name):
    X, y = load_benchmark(name, DATA)
    assert X.shape[0] == len(y) > 0 and X.shape[1] > 0
    assert X.to_numpy().dtype == bool
    assert 0 < y.sum() < len(y)


def test_known_shapes():
    assert load_benchmark("zoo-1", DATA)[0].shape == (101, 36)
    X, y = load_benchmark("vote", DATA)
    assert X.shape == (435, 48) and int(y.sum()) == 267
    X, y = load_benchmark("heart", DATA)
    assert X.shape == (297, 13) and int(y.sum()) == 137 and "class" not in X.columns
    X, y = load_benchmark("mushroom-tiny", DATA)
    assert X.shape == (50, 22) and int(y.sum()) == 25


def test_every_listed_benchmark_loads():
    for name in BENCHMARKS:
        X, y = load_benchmark(name, DATA)
        assert len(X) == len(y)
