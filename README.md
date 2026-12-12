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

## News

* **[2026]** Paper in preparation for **CPAIOR 2027**; source code and supplementary material archived on Zenodo ([doi:10.5281/zenodo.24663059](https://doi.org/10.5281/zenodo.24663059)).

## Highlights

* **Certified Optimality and Bounds:** Minimizes Hamming loss plus a rule-complexity penalty ($1 + |c|$), returning both the rule set and a certified lower bound over all conjunctions of at most $k$ literals.
* **Column Generation with Generator Pricing:** Solves the master problem via column generation and searches over generator itemsets for Boolean and categorical features.
* **Parameterized Literals via `DNFCover`:** Learns thresholds, negations, and attribute differences on numerical data using the global constraint `DNFCover` in Choco 6 (`brbp.cover.DNFCover`), combining fast generator search with exact CP pricing.
* **Structure-Preserving Branch-and-Price:** Closes the remaining gap using branching rules that preserve the pricing problem structure, with optional $\chi^2$ tie-breaking.

## Abstract

BRBP learns a rule set in disjunctive normal form that minimizes the Hamming loss plus a complexity penalty,
and returns, together with the rule set, a lower bound on the optimum over all conjunctions of at most $k$
literals. The master problem is solved by column generation; pricing searches over generator itemsets for
Boolean features, or over parameterized literals (thresholds of numerical attributes) with the global
constraint `DNFCover` in Choco; branch-and-price closes the remaining gap with branching rules that preserve
the structure of the pricing problem.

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
* **Certified tolerance:** `DNFCover` returns rules with reduced cost below `-tolerance` (default `1e-3`) or proves none exists; branch-and-price applies the same tolerance to keep node lower bounds valid.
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
| row $t$, rows $T$, positives $P$, negatives $Z$ | row index, `y` | example `e`, `nbExamples()` |
| conjunction (rule) $c$, length bound $k$ | clause, `max_len` | |
| pool column weight $w_c$, slack $\xi_t$ | `w`, `xi` | |
| complexity weight $\gamma$, reduced cost $\mathrm{rc}(c)$ | `gamma`, `rc` | `lambda` in `RuleLocalSearch` |
| pricing weight $a_t$, duals $\mu_t$ | `weight`, `u` / `mu` | `w_t` in the pricing server |
| valid node bound: $D$, $\varepsilon$, $E$, $M$ | `s`, `eps`, `const`, `_big_m` | |
| rule slot $q$, number of rules $K$ | | index `k`, `nbRules` |
| literal $j \in J$, parameter $\theta_{qj}$, unused value $d_j$ | | `j`, `theta[k][j]`, `top` / `top[j]` |
| entry index $e_j(t)$ | | `literal(j).entry(e)` |
| activation $A_q$ | | `active[k]` |
| gain $G$, cost $L$, per rule $G_q$, $L_q$ | | `pos`, `neg`, `posRule[k]`, `negRule[k]` |
| weights $\omega^+$, $\omega^-$, bit slices $T^{(i)}$ | | `wPos`, `wNeg`, `posSlices`, `negSlices` |
| kernels, envelopes $\mathcal{K}_q$, $\mathcal{E}_q$; union $U$ | | `kr[k]`, `ev[k]` |
| filtering rules R1 to R4 | | `PropDNFCover` (R2: envelope rules, R3: kernel rules) |
| dominance rule "Loosest useful thresholds" | | `PropDominance`, rule (D) |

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
