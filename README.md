<p align="center">
  <img src="assets/brbp_logo.jpg" alt="BRBP Logo" width="460">
</p>

# BRBP: Optimal Boolean Rule Sets via Cover-Based Branch-and-Price

[![Conference](https://img.shields.io/badge/CPAIOR%202027-In%20preparation-blue.svg)](#citation)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24663059-1682D4.svg?logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.24663059)
[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Java](https://img.shields.io/badge/Java-%E2%89%A517-ED8B00.svg?logo=openjdk&logoColor=white)](https://openjdk.org/)
[![Choco](https://img.shields.io/badge/Choco--solver-6.0.1-4B8BBE.svg)](https://choco-solver.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Code accompanying the paper *Optimal Boolean Rule Sets via Cover-Based Branch-and-Price*
(Quoc-Khang Tran and Samir Loudni). The supplementary material is available at
[doi:10.5281/zenodo.24663059](https://doi.org/10.5281/zenodo.24663059).

**TL;DR:** Generator search and the new global constraint `DNFCover` give exact pricing for branch-and-price, which certifies optimal Boolean rule sets over Boolean and numerical data with a median $173\times$ pricing speedup over integer programming.

## News

* **[2026]** Paper in preparation for **CPAIOR 2027**; source code and supplementary material archived on Zenodo ([doi:10.5281/zenodo.24663059](https://doi.org/10.5281/zenodo.24663059)).

## Highlights

* **Certified Optimality and Bounds:** Minimizes the Hamming loss plus a complexity penalty $\gamma\,(1 + |c|)$ per rule $c$, returning both the rule set and a certified lower bound over all conjunctions of at most $k$ literals.
* **Exact Pricing over Generators:** Solves the master problem by column generation; on Boolean data, pricing is a bounded bitset search over generators (shortest itemsets of their cover) with reduced-cost bounds for supersets.
* **Parameterized Literals via `DNFCover`:** Represents each threshold family by one integer variable and prices thresholds, negations and pairwise relations between numerical attributes with the global constraint `DNFCover` in Choco 6 (`brbp.cover.DNFCover`); hybrid pricing runs the generator search first and CP pricing when it is inconclusive.
* **Cover-Based Branch-and-Price:** Branches on row coverage, then on cover classes, so that the pricing problem keeps its structure at every node, and certifies node bounds under a pricing tolerance. Ties between rule sets of equal objective can optionally be broken by $\chi^2$ (a code option, not used in the paper).

## Abstract

Boolean rule sets are interpretable classifiers expressed as disjunctions of conjunctions. Column generation
learns them over an exponential rule space, but integer-programming pricing limits scalability. BRBP exploits the
weighted-cover structure of reduced costs with two exact pricing approaches: generator search with reduced-cost
bounds for Boolean data, and a constraint programming model based on `DNFCover`, a global constraint on the
weighted cover of a disjunction of conjunctions, for parameterized thresholds and relations between attributes.
Both are embedded in branch-and-price with two structure-preserving branching rules, which certify optimal rule
sets without full enumeration.

On 16 CP4IM benchmarks, generator pricing achieves a median $173\times$ speedup over integer programming, and
BRBP certifies 14 optima versus 7 for enumeration. On 56 numerical instances, hybrid pricing certifies 47 optima
with six threads versus 31 for generator search alone. Across 21 datasets, BRBP achieves the best average accuracy
rank among interpretable learners, while decision trees expressed as rule sets use 2.9 to 4.0 times as many
literals.

## Contents

```text
.
├── src/
│   ├── brbp/                      # Python package
│   │   ├── items.py               # Item language of a data frame (Boolean, categorical, numerical)
│   │   ├── itemsets.py            # Covers, closures, and generators of itemsets
│   │   ├── colgen.py              # Master problem, generator pricing, column generation
│   │   ├── branch_price.py        # Branch-and-price with certified node bounds
│   │   ├── hybrid.py              # Pricing over parameterized literals: generator search, then DNFCover
│   │   ├── measures.py            # Chi-square tie-break between rule sets of equal objective
│   │   └── datasets.py            # Dataset loaders
│   ├── main/java/brbp/            # Java library (Choco 6)
│   │   ├── cover/                 # The global constraint DNFCover and its propagator
│   │   ├── data/                  # Datasets, vocabularies of parameterized literals, threshold candidates
│   │   ├── learn/                 # DNF learner on top of DNFCover (search strategies, dominance, bounds,
│   │   │                          #   regularization path)
│   │   ├── pricing/               # Pricing server used by the Python package (brbp.pricing.PricingServer)
│   │   └── experiments/           # Command line of the experiments (brbp.experiments.Bench): exact DNF
│   │                              #   learning on the whole data (compare), one pricing problem solved by
│   │                              #   DNFCover, regularization path, nested cross-validation of the 0/1-loss
│   │                              #   DNF baseline
│   └── test/java/                 # JUnit tests
├── assets/                        # Logo and documentation assets
│   └── brbp_logo.jpg              # Project logo
├── data/                          # Benchmark datasets (see below)
├── pyproject.toml                 # Python package specification
└── pom.xml                        # Maven project descriptor
```

## Requirements and installation

* Python 3.10 or later with NumPy, pandas and SciPy (SciPy provides HiGHS for the linear and integer
  programs).
* A Java Development Kit 17 or later and Maven, for DNFCover and the pricing over parameterized literals.

The experiments of the paper ran on an AMD EPYC 9275F (16 cores, 64 GB RAM) with Python 3.12, SciPy 1.18.1
(HiGHS) and JDK 25, on one thread unless stated otherwise.

```bash
pip install -e .
```

```bash
mvn package
```

`mvn package` compiles the Java library into `target/classes`, copies Choco and its dependencies into
`target/lib`, and runs the JUnit tests (add `-DskipTests` to skip them). The Python package finds both
directories automatically; the environment variable `BRBP_CLASSPATH` overrides this class path.

## Usage

> [!NOTE]
> Run all examples from the root of the repository so that the dataset loaders find `data/`.

### 1. Boolean and categorical data

```python
from brbp.branch_price import BranchAndPrice
from brbp.datasets import load_benchmark

X, y = load_benchmark("vote")                         # data/cp4im/vote.txt, one Boolean column per item
bp = BranchAndPrice(gamma=2, max_len=3, time_budget=600).fit(X.to_numpy(dtype=bool), y)
print(bp.lower, bp.upper, bp.optimal)                 # certified bound, objective, optimality proof
for rule in bp.selected:
    print(" AND ".join(X.columns[j] for j in rule))
```

<details>
<summary>Output (root LP is integral, so no branching is needed)</summary>

```text
27.0 27.0 True
physician_fee_freeze = n
physician_fee_freeze = other
```

</details>

**Key parameters and helpers:**

| Symbol / API | Description |
| :--- | :--- |
| `gamma` ($\gamma$) | Complexity weight per rule $c$ ($1 + \lvert c \rvert$) relative to one classification error |
| `max_len` ($k$) | Maximum number of literals per rule |
| `time_budget` | Total search budget in seconds (`lower` and `upper` remain valid bounds if reached) |
| `brbp.items` | Converts categorical or numerical data frames into an item matrix (`make_items`, `item_matrix`) |
| `brbp.colgen.ColumnGeneration` | Solves the root node only (column generation followed by the integer master over generated columns) |

### 2. Numerical data: pricing over parameterized literals

```python
from brbp.branch_price import BranchAndPrice
from brbp.hybrid import DNFCoverPricer

with DNFCoverPricer("data/hybrid/heart.csv", "class", "disease", gamma=2, max_len=3) as pricer:
    X, y = pricer.items()                             # one item per literal and threshold
    bp = BranchAndPrice(gamma=2, max_len=3, time_budget=600, tiebreak=False, pricer=pricer)
    bp.fit(X.to_numpy(dtype=bool), y)
    print(X.shape, bp.lower, bp.upper, bp.optimal, bp.nodes)
    for rule in bp.selected:
        print(" AND ".join(X.columns[j] for j in rule))
```

<details>
<summary>Output (297 rows, 618 items; optimality proved in 3 nodes, ~48 s on one core of an AMD EPYC 9275F)</summary>

```text
(297, 618) 59.0 59.0 True 3
not(cp = typical_angina) AND oldpeak >= 0.55 AND not(thal = normal)
sex = male AND not(cp = non_anginal) AND ca >= 0.5
# pricing server: local search answered 0/0 calls (0.00 s); exact search 17 calls (19.78 s); 0 calls at a lower scale, 0 inconclusive for scale
```

The final line is printed by the persistent Java pricing process upon exit and summarizes the calls solved by `DNFCover`.

</details>

**How hybrid pricing works:**

* **Two-stage pricing:** Each pricing call first runs generator search for 1 second (`cap`); if it neither finds an improving rule nor completes, the pricing problem is delegated to `DNFCover` in a persistent Java process.
* **Certified tolerance:** the pricing tolerance $\zeta$ is $10^{-7}$ for the generator search (`PRICING_TOL`) and $10^{-3}$ for `DNFCover` (`tolerance`). The pricing server scales the dual weights by $s = 10^6$ (lower only when the scaled weights would overflow 32-bit integers) and rounds them so that a rounded reduced cost never exceeds the true one; `DNFCover` returns rules with reduced cost below $-\zeta$ or proves none exists, and branch-and-price accounts for $\zeta$ in its valid node bounds.
* **Literal generation:** `cuts` controls candidate thresholds (`"boundary"`, `"all"`, or `"qN"` for $N$ quantiles), while `negations` and `relations` add negated literals and differences between numerical attributes.

### 3. The global constraint `DNFCover` in Choco

```java
Dataset d = Loaders.cp4im(Path.of("data/cp4im/hepatitis.txt"));
Vocabulary voc = Vocabulary.cp4imChains(d, false);
CoverData data = voc.coverData(d, d.allRows()).mergeDuplicates();

Model model = new Model();
DNFCover.Vars x = DNFCover.vars(model, data, 2, true, false);   // at most two rules
DNFCover.global(data, x).post();
model.arithm(x.neg(), "<=", 3).post();                         // at most three covered negatives
Solution s = model.getSolver().findOptimalSolution(x.pos(), Model.MAXIMIZE);
```

* `x.pos()` and `x.neg()` count the positive and negative rows covered by the DNF, while each rule's parameter variables select the threshold of each literal.
* `brbp.learn.DNFLearner` builds complete learning models (objective, search strategy, symmetry breaking, and bounds) on top of the constraint.

## Notation: paper and code

The documentation follows the notation of the paper; the identifiers of the code keep their own names.

| Paper | Python | Java |
| :--- | :--- | :--- |
| row $t$, rows $T$, positives $P$, negatives $Z$, labels $y_t$ | row index, `y` | example `e`, `nbExamples()` |
| item set $I$, conjunction (rule) $c$, cover $\mathrm{cov}(c)$, length bound $k$ | items, clause, cover bitset, `max_len` | |
| covered negatives $n(c)$, column cost $\kappa(c) = n(c) + \gamma\,(1 + \lvert c \rvert)$ | | |
| master: column weight $w_c$, slack $\xi_t$ | `w`, `xi` | |
| complexity weight $\gamma$, reduced cost $\mathrm{rc}(c)$ | `gamma`, `rc` | `lambda` in `RuleLocalSearch` |
| duals $\mu_t$, pricing weight $a_t$ ($-\mu_t$ on a positive row, $1$ on a negative row) | `u` / `mu`, `weight` | `w_t` in the pricing server |
| gain and cost weights $\omega^+$, $\omega^-$ ($\omega_t^+ = \max(0, -a_t)$, $\omega_t^- = \max(0, a_t)$) | | `wPos`, `wNeg` (scaled integers) |
| generator search: tail $\Lambda$, cost rows $T^-$, best reduced cost $\rho^*$, bound $\underline{\rho}$ | `tail`, `cutoff()` in `colgen.price_weighted` | |
| node $N$: required and forbidden rows $R_N^+$, $R_N^-$ | `_Node.covered`, `_Node.uncovered` | |
| node $N$: forced and forbidden covers $\mathcal{C}_N^+$, $\mathcal{C}_N^-$; node language $\mathcal{L}_N$ | `_Node.forced`, `_Node.forbidden` | |
| shortest representative $c_C$ of a cover $C$ | the pool's clause of cover $C$ | |
| valid node bound $LB_N$: $D$, $\varepsilon$, $E$, $M$ | `s`, `eps`, `const`, `_big_m` | |
| pricing tolerance $\zeta$, scale $s$ | `PRICING_TOL`, `tolerance` | `scale` in the pricing server |
| parameterized literal $j \in J$, parameter $\theta_j \in \{0, \dots, d_j\}$ ($d_j$: literal unused), use $u_j$ | | `j`, `theta[0][j]` (one rule), `top[j]` |
| entry index $\iota_j(t)$, cover $\mathrm{cov}_j(v) = \{t : \iota_j(t) \le v\}$ | | `literal(j).entry(e)` |
| rule slot $q$, number of rules $K$ | | index `k`, `nbRules` |
| parameter $\theta_q^j$ of literal $j$ in rule $q$, activation $A_q$ | | `theta[k][j]`, `active[k]` |
| gain $G$, cost $L$, per rule $G_q$, $L_q$ | | `pos`, `neg`, `posRule[k]`, `negRule[k]` |
| bit slices $T^{(i)}$ of the weights | | `posSlices`, `negSlices` |
| kernels, envelopes $\mathcal{K}_q$, $\mathcal{E}_q$; union $U$ | | `kr[k]`, `ev[k]` |
| filtering rules R1 to R4 (Proposition 3) | | `PropDNFCover` (R2: envelope rules, R3: kernel rules) |
| dominance rule "Loosest useful thresholds" (Proposition 4) | | `PropDominance`, rule (D) |

Note that the rule slot $q$ of the paper is the index `k` in the Java code, while $k$ in the paper is the length
bound (`max_len`).

## Data

* `data/cp4im/`: the binarized UCI datasets of the CP4IM benchmark (item names in the header, then one transaction
  per row with the class label last).
* `data/hybrid/`: UCI datasets with numerical attributes (heart, breast cancer, housing, iris, wine) and two
  synthetic datasets with a planted target rule set.
* `data/learning/`: breast cancer and wine in CSV form.
* `data/heart.csv`, `data/mushroom_tiny.csv`: small datasets with raw categorical and numerical attributes.

## Tests

```bash
mvn test
```

```bash
pip install -e ".[test]"
python -m pytest --doctest-modules src/brbp tests
```

The Python tests check the item language, itemsets, the chi-square measure and the dataset loaders, and compare
pricing, column generation and branch-and-price with an exhaustive search on small random instances. The tests of
the DNFCover pricing against the generator search on the same items need the Java library (`mvn package`) and are
skipped without it.

## Citation

```bibtex
@unpublished{tran2027brbp,
  author = {Tran, Quoc-Khang and Loudni, Samir},
  title  = {Optimal {B}oolean Rule Sets via Cover-Based Branch-and-Price},
  note   = {In preparation for CPAIOR 2027},
  year   = {2026}
}
```

## License

MIT (see `LICENSE`).
