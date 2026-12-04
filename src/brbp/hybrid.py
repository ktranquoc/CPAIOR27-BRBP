"""Hybrid pricing over parameterized literals: generator search first, then DNFCover.

Numerical attributes are encoded by parameterized literals (a threshold per literal); the Java
class `brbp.pricing.PricingServer` builds them from a data file and exports them as an item
matrix in which literal j with parameter value v is one item, held by the rows that satisfy it.
Branch-and-price runs on this item matrix unchanged; only its pricing is replaced. On each
pricing call the generator search of `brbp.colgen.price_weighted` runs first, for at most `cap`
seconds; if it neither returns an improving column nor completes, the pricing problem is sent to
a persistent server process that solves it with the global constraint DNFCover (one rule slot,
conjunctions of at most `max_len` literals) and returns improving columns or proves that none
exists. The server's answer is cached for the remaining lengths of the same iteration.

The server rounds the dual weights to integers (scale 10^6) so that a rounded reduced cost is at
most the true one; it looks for columns of rounded reduced cost below -tolerance, so every column
it returns is truly improving unless the rounding error exceeds the tolerance, and an empty answer
certifies every reduced cost to be at least -tolerance. Since the server stops at the first columns
it finds, an answer whose columns are none improving at the master's tolerance certifies nothing, and
that call is priced by the generator search. Branch-and-price then uses this tolerance in its node bounds ("Valid node bound under a
pricing tolerance" in the accompanying paper), which keeps them valid. Restrictions that DNFCover does not express
(forbidden covers of cover-class branching, minimum counts) and the complete searches that
branch-and-price runs when every improving column found is already in the pool use the generator search.

Example (needs `mvn package`, which builds target/classes and target/lib):

    from brbp.branch_price import BranchAndPrice
    from brbp.hybrid import DNFCoverPricer

    with DNFCoverPricer("data/hybrid/heart.csv", "class", "disease", gamma=2, max_len=3) as pricer:
        X, y = pricer.items()
        bp = BranchAndPrice(gamma=2, max_len=3, time_budget=600, tiebreak=False, pricer=pricer)
        bp.fit(X.to_numpy(dtype=bool), y)
        rules = [[X.columns[j] for j in rule] for rule in bp.selected]
"""

import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .colgen import price_weighted
from .datasets import read_cp4im

ROOT = Path(__file__).resolve().parents[2]


def default_classpath():
    """The classes and dependencies built by `mvn package` (environment variable BRBP_CLASSPATH overrides)."""
    return os.environ.get("BRBP_CLASSPATH",
                          os.pathsep.join([str(ROOT / "target" / "classes"), str(ROOT / "target" / "lib" / "*")]))


class DNFCoverPricer:
    """Pricing function for `BranchAndPrice(pricer=...)` backed by a DNFCover pricing server.

    Parameters
    ----------
    data : a .csv file (or a CP4IM .txt file) with the raw attributes.
    label, positive : the label column of a .csv file and its positive class.
    gamma : the complexity weight of the master (must match BranchAndPrice).
    max_len : the maximum number of literals per rule (must match BranchAndPrice).
    cuts : candidate thresholds of the numerical literals: "boundary" (class boundaries, default),
        "all", or "qN" (N quantiles).
    negations : also use the negated literals; relations : also use differences of numerical
        attributes.
    cap : seconds given to the generator search before DNFCover takes over (None: DNFCover only).
    tolerance : the server returns columns of reduced cost below -tolerance; also the bound_tol of
        branch-and-price.
    n_columns, extra_ms : at most n_columns columns per call, the first found and the better ones
        found within extra_ms more milliseconds.
    threads : threads of the DNFCover search.
    java, classpath, memory : the Java executable, its class path and its heap option.
    """

    def __init__(self, data, label="class", positive="1", gamma=1.0, max_len=3, cuts="boundary", negations=True,
                 relations=False, cap=1.0, tolerance=1e-3, n_columns=10, extra_ms=2000, threads=1, java=None,
                 classpath=None, memory="-Xmx3g"):
        self.data, self.label, self.positive = str(data), label, str(positive)
        self.gamma, self.max_len, self.cap, self.tolerance = gamma, max_len, cap, tolerance
        self.n_columns, self.extra_ms, self.threads = n_columns, extra_ms, threads
        self.java = java or (os.path.join(os.environ["JAVA_HOME"], "bin", "java") if os.environ.get("JAVA_HOME")
                             else "java")
        self.classpath = classpath or default_classpath()
        self.memory = memory
        self.options = ["--data", self.data, "--label", label, "--class", self.positive, "--views", "numeric",
                        "--cuts", cuts] + (["--negations"] if negations else []) + (["--relations"] if relations else [])
        self.calls = self.fallback_calls = self.ambiguous_calls = 0
        self.seconds = self.fallback_seconds = 0.0
        self._process, self._cache = None, {}

    # the item language

    def items(self):
        """The item matrix of the parameterized literals (a Boolean data frame, one column per literal
        and parameter value, named by the condition it expresses) and the labels."""
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "items.txt")
            subprocess.run(self._command("export") + ["--out", out], check=True, stdout=subprocess.DEVNULL)
            return read_cp4im(out)

    # the server

    def _command(self, verb):
        return [self.java, self.memory, "-cp", self.classpath, "brbp.pricing.PricingServer", verb] + self.options

    def start(self):
        if self._process is None:
            cmd = self._command("serve") + ["--gamma", repr(float(self.gamma)), "--threads", str(self.threads)]
            self._process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                             bufsize=1)
            first = self._process.stdout.readline().split()
            if len(first) != 2 or first[0] != "ready":
                self._process.wait(timeout=30)
                self._process = None
                raise RuntimeError(f"the pricing server did not start (class path {self.classpath!r}); "
                                   "build the Java library with `mvn package`")
            self.n_items = int(first[1])
        return self

    def close(self):
        if self._process is not None:
            self._process.stdin.close()
            self._process.wait(timeout=30)
            self._process = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    def _solve(self, weight, seconds):
        """One request: (conclusive, [(rounded_rc, true_rc, items)], best first)."""
        # Protocol, one line each way. Request: "MAXLEN TIME_S first THETA NCOLS EXTRA_MS w_1 ... w_n" (mode
        # "first": stop at the first improving columns, plus those found in EXTRA_MS more ms). Reply:
        # "conclusive;rounded_rc true_rc item ...;..." with conclusive 1 or 0. The server scales the weights by
        # 10^6 and rounds them so that a rounded reduced cost never exceeds the true one.
        start = time.time()
        p = self.start()._process
        p.stdin.write(f"{self.max_len} {seconds:.3f} first {self.tolerance!r} {self.n_columns} {self.extra_ms} "
                      + " ".join(repr(float(x)) for x in weight) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            self._process = None
            raise RuntimeError("the pricing server stopped unexpectedly (see its error output above)")
        parts = line.strip().split(";")
        self.calls += 1
        self.seconds += time.time() - start
        columns = []
        for part in parts[1:]:
            tok = part.split()
            columns.append((float(tok[0]), float(tok[1]), [int(x) for x in tok[2:]]))
        return parts[0] == "1", columns

    def _generators(self, D, weight, gamma, max_len, **kw):
        # the generator search of colgen.py over the exported items (each literal and value is one item; a
        # generator never holds two items of one literal, so both searches price the same rules)
        start = time.time()
        out = price_weighted(D, weight, gamma, max_len, **kw)
        self.fallback_calls += 1
        self.fallback_seconds += time.time() - start
        return out

    # the pricing function

    def __call__(self, D, weight, gamma, max_len=None, n_columns=10, tol=1e-9, exact=False, stop_early=False,
                 deadline=None, info=None, min_count=0, support=None, forbidden=(), generators_only=True):
        """Same contract as `brbp.colgen.price_weighted`: (best_rc, best_itemset, improving columns)."""
        if gamma != self.gamma or (max_len is not None and max_len > self.max_len):
            raise ValueError(f"the pricer was built for gamma={self.gamma} and max_len={self.max_len}, "
                             f"but branch-and-price calls it with gamma={gamma} and max_len={max_len}")
        kw = dict(n_columns=n_columns, tol=tol, exact=exact, stop_early=stop_early, deadline=deadline, info=info,
                  min_count=min_count, support=support, forbidden=forbidden, generators_only=generators_only)
        # --- 0. calls that DNFCover does not handle go to the generator search -------------------------------
        # forbidden covers (cover-class branching) and minimum counts are not expressed in the server's model;
        # stop_early=False is the complete re-search of branch-and-price (every improving column found was
        # already in the pool) and exact=True asks for the true minimum. The generator search over the same
        # items is exact for all of them, so the certificate does not depend on which search answers.
        if forbidden or min_count > 0 or not stop_early or exact:
            return self._generators(D, weight, gamma, max_len, **kw)
        # The weights identify the pricing problem of one column-generation iteration: branch-and-price calls
        # with max_len = 1, 2, ... in turn on the same weights, and the server's answer is reused for them.
        key = np.asarray(weight, dtype=float).tobytes()
        # --- 1. generator search, at most `cap` seconds ----------------------------------------------------
        if self.cap is not None and key not in self._cache:
            limit = time.time() + self.cap
            quick = dict(kw, deadline=min(deadline, limit) if deadline else limit, info={})
            out = self._generators(D, weight, gamma, max_len, **quick)
            complete = quick["info"].get("complete", True)
            if out[2] or complete:  # improving columns, or this length certified within the cap
                if info is not None:
                    info["complete"] = complete
                return out
            # cut by the cap without a column: nothing is certified, and the work done is not reused
        # --- 2. DNFCover: one exact search at the server's max_len, with the time left -------------------------
        if key not in self._cache:
            remaining = max(0.05, deadline - time.time()) if deadline else 3600.0
            self._cache = {key: self._solve(weight, remaining)}   # keeps the current iteration only
        conclusive, columns = self._cache[key]
        # conclusive: the server finished its search (False: it reached its time limit, no certificate)
        if info is not None:
            info["complete"] = conclusive
        # --- 3. read the answer ------------------------------------------------------------------------------
        # A column is kept only if its reduced cost, recomputed from the unrounded weights (true_rc), is below
        # -tol; the empty conjunction (no items), which the server may report, is not a column. The server
        # solved at its own max_len, so on a call at a smaller length the columns may be longer than asked;
        # they are still within the master's language (at most self.max_len literals).
        improving = [(true_rc, tuple(sorted(items))) for _, true_rc, items in columns if items and true_rc < -tol]
        if improving:
            return improving[0][0], improving[0][1], [c for _, c in improving]
        if any(items for _, _, items in columns):
            # The server stopped at columns that are not improving at tolerance `tol` once recomputed exactly
            # (rounding error, or the server's 1e-9 against `tol`): its search was not exhaustive, so its answer
            # certifies nothing; price this call by the generator search.
            self.ambiguous_calls += 1
            return self._generators(D, weight, gamma, max_len, **kw)
        # no column: with conclusive=True, every reduced cost is at least -tolerance (the CERTIFICATE that the
        # node LP is optimal, up to the tolerance that the valid node bound of branch-and-price accounts for)
        return 0.0, None, []
