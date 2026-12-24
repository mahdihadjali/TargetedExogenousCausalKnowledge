# TargetedExogenousCausalKnowledge

This repository contains the code and supplementary materials for the article **"Quantifying a Causal Effect from a CPDAG with Targeted Exogenous Causal Knowledge"** (ECAI 2024). In this work, we explore methods for accurately quantifying causal effects within the framework of a CPDAG. The focus is on leveraging targeted exogenous causal knowledge to refine and enhance causal inference in scenarios where the underlying causal structure is only partially known.

> **Citation**
> Mahdi Hadj Ali, Yann Le Biannic, and Pierre-Henri Wuillemin.
> *Quantifying a Causal Effect from a CPDAG with Targeted Exogenous Causal Knowledge.*
> Proceedings of the 27th European Conference on Artificial Intelligence (ECAI 2024), pp. 3187–3194.
> DOI: `10.3233/FAIA240863`

---

## What Comes From the ECAI 2024 Paper vs. Post-Publication Extensions

To keep the exact paper contribution clearly separated from later additions:

### Included in the ECAI 2024 Paper
* **Theorem 1** (Generalized Backdoor Criterion in a CPDAG): `backdoor_generalized`
* **Theorem 6** (Localization of informative edges in $\mathcal{T}_{\mathcal{C}}(X)$): `extract_local_problem`
* **Figure 4** (Meek orientation rules R1–R4): `meek_propagate_bitmask`
* **Algorithm 1** (Minimax worst-case scenario tree ranking):
  * Readable reference implementation: `solver_naive.py` → `rank_edges_naive`
  * Equivalent exact solver (`criterion="ecai2024"`, default): `solver_optimized.py` → `rank_edges_optimized`
* **Section 5** experimental evaluation protocol (CPDAGs, random queries, Figures 8 & 9): `benchmark.py`

### Post-Publication Extensions
* **Algorithmic speedups** (exact same Algorithm 1 output): local subgraph reduction $H = \mathcal{C}[\mathcal{T}_{\mathcal{C}}(X)] + S_Y$, bitmask Meek R1–R4, dynamic programming with alpha-beta pruning, $D_X(G)$ upper bounds, and CPT-free `cpdag_from_dag` enabling scaling up to $N = 1\,000$ nodes.
* **Optional MPDAG stopping criteria** (perspectives discussed in Section 6 of the paper): `criterion="ancestor"` ($Y \in \text{An}(X, G)$) and `criterion="perkovic"` (MPDAG amenability via *b-possibly causal* paths), plus Meek-closure input validation (`check_meek_closed`) and `RankingResult.resolution`.
* **Additional topology & heuristic**: Barabási–Albert *scale-free* DAG generator (`generate_scale_free_dag`) and 1-step Meek lookahead greedy heuristic (`rank_edges_greedy`).
* **Expert abstention modeling** (in the separate [`abstention/`](abstention/) directory): reactive minimax with refused edges $U$, exact DAG-extension counting `#ext(G)`, unbudgeted and budgeted exact MDP solvers, and paired imperfect-expert simulation.

---

## Overview: Mapping the Paper to the Code

If you are reading the paper and want to understand how each concept is implemented:

| Paper concept | Module & function | Role |
|---|---|---|
| **Theorem 1** — Generalized Backdoor Criterion in a CPDAG | [`graph_utils.py`](src/targeted_causal/graph_utils.py) → `backdoor_generalized` | Checks $Y \notin pa(X, \mathcal{C})$ and $Y \notin \text{possDe}(X, \mathcal{C}_{\underline{X}})$. |
| **Theorem 6** — Localization in $\mathcal{T}_{\mathcal{C}}(X)$ | [`graph_utils.py`](src/targeted_causal/graph_utils.py) → `extract_local_problem` | Extracts the induced chain component $H = \mathcal{C}[\mathcal{T}_{\mathcal{C}}(X)]$ and precomputes the exit-node set $S_Y$ toward $Y$. |
| **Figure 4** — Meek orientation rules (R1–R4) | [`meek.py`](src/targeted_causal/meek.py) → `meek_propagate_bitmask` | Exact bitmask implementation of Meek's rules R1–R4 (closure to an MPDAG). |
| **Algorithm 1** — Readable reference version | [`solver_naive.py`](src/targeted_causal/solver_naive.py) → `rank_edges_naive` | Direct, easy-to-read recursive implementation of Algorithm 1 (using `pyAgrum`). **Start here to read the algorithm line-by-line.** |
| **Algorithm 1** — Fast exact solver | [`solver_optimized.py`](src/targeted_causal/solver_optimized.py) → `rank_edges_optimized` | Exact same minimax ranking as Algorithm 1, accelerated via local subgraph reduction, dynamic programming, alpha-beta pruning, and $D_X(G)$ bounds. |
| **Section 5** — Benchmarks (Figures 8 & 9, extended to 1 000 nodes) | [`benchmark.py`](src/targeted_causal/benchmark.py) | Speedup comparison (naive vs. optimized) and scalability on Erdős–Rényi and Barabási–Albert *scale-free* graphs. |

---

## Quick Start

### Requirements

Python 3.9+ with `pyAgrum` and `pandas`:

```bash
pip install -r requirements.txt
# Or install as an editable package:
pip install -e .
```

### Example: Reproducing Figure 6a from the Paper

```python
import sys
sys.path.insert(0, "src")

from targeted_causal import (
    backdoor_generalized,
    cpdag_from_dag,
    rank_edges_optimized,
)

# Nodes: 0=X, 1=V1, 2=V2, 3=V3, 4=V4, 5=V5, 6=V6, 7=Y
nodes = list(range(8))
dag_arcs = [
    (0, 1), (0, 2), (1, 2), (0, 3), (0, 7),
    (3, 4), (3, 5), (4, 5),
    (6, 4), (6, 5), (5, 7),
]

# 1. Recover the CPDAG (essential graph) of the DAG
cpdag = cpdag_from_dag(nodes, dag_arcs)

# 2. Check Generalized Backdoor (Theorem 1) for effect of X (0) on Y (7)
identifiable, reason = backdoor_generalized(cpdag, interest=0, target=7)
print("Directly identifiable:", identifiable, "-", reason)

# 3. Rank informative edges in T_C(X) by worst-case number of expert questions
result = rank_edges_optimized(cpdag, interest=0, target=7)
print("Informative component size:", result.comp_nodes, "nodes,", result.comp_edges, "edges")
print("Optimal worst-case questions (h*):", result.optimal_height)
print("Edge ranking [(worst_case_questions, edges), ...]:", result.ranking)
# -> [(1, [(0, 3)]), (2, [(0, 1), (0, 2), (1, 2)])]
# Asking X - V3 (0, 3) resolves the query in 1 question in both directions;
# V4 - V5 (4, 5) is outside T_C(X) and automatically pruned by Theorem 6.
```

---

## Code Structure

```text
src/targeted_causal/
├── __init__.py          # Public API exports
├── graph_utils.py       # SimplePDAG, DAG generators, cpdag_from_dag, Generalized Backdoor,
│                        # Meek-closure check, query selection, and local reduction H = C[T_C(X)]
├── meek.py              # Exact bitmask Meek orientation rules (R1–R4)
├── solver_naive.py      # Readable baseline reproducing Algorithm 1 (pyAgrum-based)
├── solver_optimized.py  # Fast exact minimax solver (DP + Alpha-Beta) and 1-step greedy heuristic
└── benchmark.py         # Benchmark suite (speedup, Erdős–Rényi, scale-free up to N=1 000)

tests/
├── test_solver.py       # Unit tests (Meek R1–R4, DAG->CPDAG, Fig. 6a, criteria, equivalence)
└── test_regressions.py  # Regression, dense-graph, and input-guard tests

abstention/              # Post-publication extension: expert abstention ("I don't know")
├── reactive.py          # Reactive minimax solver with refused edges U
├── mdp.py               # Exact #ext(G) counting & unbudgeted/budgeted MDP solvers
├── simulator.py         # Paired simulation benchmark against imperfect expert oracles
└── test_abstention.py   # Unit tests for abstention solvers and simulator

results/                 # Generated CSV outputs from benchmark.py
```

---

## Post-Publication Improvements Over the Original Prototype

While preserving exact fidelity to Algorithm 1 (`criterion="ecai2024"`, default), this updated implementation adds several clean engineering and theoretical improvements:

1. **Exact Local Subgraph Reduction (`extract_local_problem`)**:
   By Proposition 1 and Theorem 6, orientations inside $\mathcal{T}_{\mathcal{C}}(X)$ never propagate outside it. Precomputing the exit-node set $S_Y \subseteq \mathcal{T}_{\mathcal{C}}(X)$ once ($O(N + E)$) makes the entire minimax search independent of total graph size $N$.
2. **Dynamic Programming + Alpha-Beta Pruning (`rank_edges_optimized`)**:
   Memoizes states by their canonical `out_arcs` bitmask with proven `[lo, hi, best_edge]` bounds, uses the guaranteed upper bound $h^*(G) \le |D_X(G)|$ and the $O(1)$ shortcut $|D_X(G)| = 1 \implies h^*(G) = 1$, and reconstructs an optimal `ScenarioTreeNode` on demand.
3. **Complete Bitmask Meek Rules R1–R4 (`meek_propagate_bitmask`)**:
   Applies exact R1–R4 (`use_r4=True`, default) or exact R1–R3 (`use_r4=False`). By default (`validate_input=True`), `check_meek_closed` verifies that the input PDAG is already Meek-closed.
   *(Note: `pyAgrum 1.13`'s `MeekRules.propagate()` omits the undirected case of R4 and applies R3 without verifying parent non-adjacency, so naive `pyAgrum` rankings can differ on dense components containing $K_4$.)*
4. **Optional MPDAG Stopping Criteria** (perspective from Section 6 of the paper):
   - `criterion="ecai2024"` *(default)*: strict Algorithm 1 ($Y \notin \text{possDe}(X, G_{\underline{X}})$).
   - `criterion="ancestor"` *(requires `use_r4=True`)*: additionally stops recursively once $Y \in \text{An}(X, G)$ (zero causal effect, Section 3.3(i)).
   - `criterion="perkovic"` *(requires `use_r4=True`)*: MPDAG amenability via *b-possibly causal* paths (Perković et al., 2017/2020).
   - `RankingResult.resolution` explicitly distinguishes `"adjustment"` (`pa(X)` is a valid adjustment set), `"zero_effect"` ($Y \in \text{An}(X)$ at the root), and `"needs_orientations"`.
5. **CPT-Free Graph Generation & Greedy Heuristic**:
   Uniform Erdős–Rényi and Barabási–Albert *scale-free* DAG generators + dirty-queue `cpdag_from_dag` (verified exact by DAG enumeration up to $n = 7$; agrees with `pyAgrum.EssentialGraph` on almost all sparse graphs, whereas `pyAgrum 1.13` errs on 2/25 402 sparse graphs and on dense graphs such as $K_6$). Includes a 1-step Meek lookahead greedy heuristic (`rank_edges_greedy`: choosing the next question is polynomial in $|\mathcal{T}_{\mathcal{C}}(X)|$, while evaluating its full two-branch tree remains exponential on cliques).

---

## Running Tests and Benchmarks

```bash
# Run the core test suite (27 tests)
python -m unittest discover -s tests -v

# Run the post-publication abstention test suite (10 tests)
PYTHONPATH=src:. python -m unittest discover -s abstention -v

# Run all benchmarks and write CSVs to results/
PYTHONPATH=src python -m targeted_causal.benchmark
```

### Summary of Benchmark Results (Uniform DAGs)

* **Speedup (`results/speedup_benchmark.csv`, median of per-instance ratios; $n = 15$ for $m \le 7$, $n = 5$ for $m = 8, 9$)**:
  * $m = 6$ edges in $\mathcal{T}_{\mathcal{C}}(X)$: **149×** (range 43×–478×; median times 74.1 ms $\to$ 0.61 ms).
  * $m = 7$ edges: **449×** (range 101×–3 352×; 284.9 ms $\to$ 0.36 ms).
  * $m = 8$ edges ($n = 5$): **3 526×** (range 2 607×–9 354×; 1 446 ms $\to$ 0.40 ms).
  * $m = 9$ edges ($n = 5$): median exact runtime **2.23 ms**.
* **Erdős–Rényi Scalability ($N = 10..1\,000$, arc ratios $1.2..1.8$, per-$N$ means)**:
  * `mode="main_py"` (`results/scalability_er_main_py.csv`, 420/420 exact): median runtime **0.15 ms** (90.2% $< 1$ ms, max 185.9 ms); $h_{\min} \in [1.27, 1.85]$ (per $N \times \text{ratio}$: $[1.07, 2.40]$), `h_mean_ranking` $\in [1.84, 2.26]$, `opt_avg_depth` $\in [1.15, 1.50]$.
  * `mode="paper_random"` (`results/scalability_er_paper_random.csv`, 414/420 collected — 9/15 at $N = 1\,000$, ratio 1.2 due to the 6 000-attempt cap — 414/414 exact): median runtime **0.13 ms** (96.6% $< 1$ ms, max 48.4 ms); $h_{\min} \in [1.00, 1.22]$, `h_mean_ranking` $\in [1.60, 1.75]$, `opt_avg_depth` $\in [1.00, 1.20]$.
* **Scale-Free Scalability ($N = 50..1\,000$, exact cutoff $m \le 16$ edges)**:
  * `mode="main_py"` (`m_attach=2`, `results/scalability_sf_main_py.csv`, 55/75 exact): node 0 is an early hub (mean 26.4 edges at $N = 1\,000$). Exact $h_{\min} \in [2.00, 2.57]$ covers only the 55 instances with $\le 16$ edges (survivorship bias; greedy upper bound across all 75 gives per-$N$ means in $[2.33, 3.73]$). Median exact runtime **1.18 ms** (max 1 602 ms).
  * `mode="paper_random"` (`m_attach in (1, 2)`, `results/scalability_sf_paper_random.csv`, 131/150 exact): median exact runtime **0.15 ms** (96.2% $< 1$ ms, max 2.79 ms), $h_{\min} \in [1.00, 1.11]$.
* **Greedy heuristic gap**: `greedy_gap == 0` on all **1 020 / 1 020** exact-solved benchmark instances above (not optimal in general: rare counterexamples exist with `greedy = 5` vs `h* = 4`, ~0.02% under `main_py`).

---

## BibTeX

```bibtex
@inproceedings{hadjali2024quantifying,
  title     = {Quantifying a Causal Effect from a {CPDAG} with Targeted Exogenous Causal Knowledge},
  author    = {Hadj Ali, Mahdi and Le Biannic, Yann and Wuillemin, Pierre-Henri},
  booktitle = {Proceedings of the 27th European Conference on Artificial Intelligence (ECAI 2024)},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {392},
  pages     = {3187--3194},
  year      = {2024},
  publisher = {IOS Press},
  doi       = {10.3233/FAIA240863}
}
```
