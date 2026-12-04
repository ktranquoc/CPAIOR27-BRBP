"""The DNFCover pricer: its decisions without Java (the server is replaced), and, when the Java library is
built (`mvn package`), against the generator search on the same item matrix."""
import shutil

import numpy as np
import pytest

from brbp.branch_price import BranchAndPrice
from brbp.colgen import price_weighted
from brbp.hybrid import DNFCoverPricer, default_classpath
from conftest import DATA, ROOT, random_instance


def make(**kw):
    return DNFCoverPricer("unused.csv", gamma=1.0, max_len=3, classpath="/nonexistent", **kw)


def instance():
    D, y = random_instance(4, n=10, m=4)
    return D, np.where(y, -1.0, 1.0)


def test_parameters_must_match_branch_and_price():
    D, w = instance()
    pricer = make()
    with pytest.raises(ValueError):
        pricer(D, w, 2.0, 3, stop_early=True)
    with pytest.raises(ValueError):
        pricer(D, w, 1.0, 4, stop_early=True)


@pytest.mark.parametrize("kwargs", [dict(forbidden={1}), dict(min_count=1), dict(exact=True), dict(stop_early=False)])
def test_restrictions_that_dnfcover_cannot_express_use_the_generator_search(kwargs):
    D, w = instance()
    pricer = make()
    got = pricer(D, w, 1.0, 3, support=w < 0, **kwargs)
    assert got == price_weighted(D, w, 1.0, 3, support=w < 0, **kwargs)
    assert pricer.calls == 0 and pricer.fallback_calls == 1


def test_an_easy_problem_is_settled_by_the_generator_search_within_the_cap():
    D, w = instance()
    pricer = make(cap=60.0)
    info = {}
    got = pricer(D, w, 1.0, 3, stop_early=True, info=info)
    assert got == price_weighted(D, w, 1.0, 3, stop_early=True)
    assert info["complete"] and pricer.calls == 0


def test_dnfcover_answers_are_filtered_by_their_true_reduced_cost(monkeypatch):
    D, w = instance()
    pricer = make(cap=None)
    answers = [(True, [(-5.0, -0.5, [2, 0]), (-4.0, -0.0000001, [1]), (-3.0, -0.2, [])])]
    monkeypatch.setattr(pricer, "_solve", lambda weight, seconds: answers[0])
    info = {}
    best, column, columns = pricer(D, w, 1.0, 3, tol=1e-7, stop_early=True, info=info)
    # kept: the column with a true reduced cost below -tol and some item, items sorted; the empty one is dropped
    assert (best, column, columns) == (-0.5, (0, 2), [(0, 2)])
    assert info["complete"] is True


def test_an_empty_conclusive_answer_certifies_the_node(monkeypatch):
    D, w = instance()
    pricer = make(cap=None)
    monkeypatch.setattr(pricer, "_solve", lambda weight, seconds: (True, []))
    info = {}
    assert pricer(D, w, 1.0, 3, stop_early=True, info=info) == (0.0, None, [])
    assert info["complete"] is True


def test_an_inconclusive_answer_is_not_a_certificate(monkeypatch):
    D, w = instance()
    pricer = make(cap=None)
    monkeypatch.setattr(pricer, "_solve", lambda weight, seconds: (False, []))
    info = {}
    pricer(D, w, 1.0, 3, stop_early=True, info=info)
    assert info["complete"] is False


def test_the_answer_is_cached_for_the_other_lengths_of_an_iteration(monkeypatch):
    D, w = instance()
    pricer = make(cap=None)
    calls = []
    monkeypatch.setattr(pricer, "_solve", lambda weight, seconds: calls.append(1) or (True, []))
    for length in (1, 2, 3):
        pricer(D, w, 1.0, length, stop_early=True)
    assert len(calls) == 1
    pricer(D, w * 2, 1.0, 1, stop_early=True)          # other duals: a new request
    assert len(calls) == 2


def test_a_server_that_stops_is_reported_not_taken_for_an_inconclusive_answer():
    class Dead:
        class stdin:
            write = staticmethod(lambda text: None)
            flush = staticmethod(lambda: None)

        class stdout:
            readline = staticmethod(lambda: "")

    pricer = make()
    pricer._process = Dead
    with pytest.raises(RuntimeError, match="stopped unexpectedly"):
        pricer._solve(np.zeros(3), 1.0)
    assert pricer._process is None


@pytest.mark.skipif(shutil.which("java") is None, reason="java not installed")
def test_a_missing_class_path_is_reported():
    with pytest.raises(RuntimeError, match="mvn package"):
        make().start()


def test_default_classpath_names_the_build_directories(monkeypatch):
    monkeypatch.delenv("BRBP_CLASSPATH", raising=False)
    assert str(ROOT / "target" / "classes") in default_classpath()
    monkeypatch.setenv("BRBP_CLASSPATH", "custom")
    assert default_classpath() == "custom"


BUILT = (ROOT / "target" / "classes").is_dir() and (ROOT / "target" / "lib").is_dir() and shutil.which("java")


@pytest.mark.skipif(not BUILT, reason="build the Java library with `mvn package`")
@pytest.mark.parametrize("gamma, max_len", [(1.0, 2), (2.0, 2)])
def test_dnfcover_pricing_matches_the_generator_search_on_the_same_items(gamma, max_len):
    """Exact on both sides: the same optimum, and a bound that is valid with the pricer's tolerance."""
    with DNFCoverPricer(DATA / "hybrid" / "planted0.csv", "class", "1", gamma=gamma, max_len=max_len) as pricer:
        X, y = pricer.items()
        D = X.to_numpy(dtype=bool)
        assert pricer.n_items == D.shape[1]
        reference = BranchAndPrice(gamma=gamma, max_len=max_len, time_budget=300, tiebreak=False).fit(D, y)
        bp = BranchAndPrice(gamma=gamma, max_len=max_len, time_budget=300, tiebreak=False, pricer=pricer).fit(D, y)
        assert reference.optimal and bp.optimal
        assert bp.upper == pytest.approx(reference.upper)
        assert bp.lower == pytest.approx(reference.upper)
        assert pricer.calls + pricer.fallback_calls > 0
