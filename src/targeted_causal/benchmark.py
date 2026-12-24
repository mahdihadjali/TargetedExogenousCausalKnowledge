"""Benchmark suite for Targeted Exogenous Causal Knowledge (ECAI 2024+).

Runs three experiments:
1. Speedup comparison (Naive main.py vs Optimized solver, `criterion="ecai2024"`)
   by component edge count (reproducing and extending Fig. 8).
2. Scalability on uniform Erdős–Rényi random DAGs from N=10 up to N=1000 nodes
   under BOTH (X, Y) sampling modes:
   - `main_py`: faithful single-shot `main.py` selection with pyAgrum backdoor filter.
   - `paper_random`: faithful single-shot uniform random (X, Y) per graph (Section 5).
   Logs `h_min`, `h_mean_ranking`, `opt_avg_depth`, plus comparison across
   criteria (`ecai2024`, `ancestor`, `perkovic`) and greedy heuristic.
3. Scale-free (Barabási–Albert) DAGs up to N=1000 under both sampling modes.
"""

import random
import time
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

from .graph_utils import (
    SimplePDAG,
    cpdag_from_dag,
    extract_local_problem,
    find_var_and_target,
    generate_random_dag,
    generate_scale_free_dag,
)
from .solver_naive import rank_edges_naive
from .solver_optimized import rank_edges_greedy, rank_edges_optimized


def run_speedup_benchmark(seed: int = 2024, max_edges: int = 9) -> pd.DataFrame:
    """Compare Naive (main.py) vs Optimized solver on the exact same instances."""
    rng = random.Random(seed)
    targets = {m: (15 if m <= 7 else 5) for m in range(1, max_edges + 1)}
    by_size: Dict[int, List[Dict]] = {m: [] for m in range(1, max_edges + 1)}

    attempts = 0
    while any(len(by_size[m]) < targets[m] for m in targets) and attempts < 8000:
        attempts += 1
        n = rng.choice([20, 40, 60, 100])
        ratio = rng.choice([1.05, 1.15, 1.25, 1.4, 1.6])
        nodes, arcs = generate_random_dag(n, ratio, rng)
        cpdag = cpdag_from_dag(nodes, arcs)
        x, y = find_var_and_target(
            nodes, arcs, cpdag, rng=rng, require_unidentifiable=True, mode="main_py"
        )
        if x == -1:
            continue
        prob = extract_local_problem(cpdag, x, y)
        m = prob.num_edges
        if m not in by_size or len(by_size[m]) >= targets[m]:
            continue

        t0 = time.perf_counter()
        res_opt = rank_edges_optimized(
            cpdag, x, y, use_r4=False, build_optimal_tree=True, criterion="ecai2024", validate_input=False
        )
        t_opt = time.perf_counter() - t0

        naive_mismatch = False
        if m <= 8:
            mg = cpdag.to_pyagrum_mixed()
            t0 = time.perf_counter()
            res_naive = rank_edges_naive(mg, x, y)
            t_naive = time.perf_counter() - t0
            # Note: pyAgrum 1.13 applies R3 without checking parent non-adjacency,
            # so the naive pyAgrum baseline can diverge on dense components containing K4.
            naive_mismatch = res_opt.ranking != res_naive
            speedup = t_naive / t_opt if t_opt > 0 else float("inf")
        else:
            t_naive = float("nan")
            speedup = float("nan")

        by_size[m].append(
            {
                "comp_edges": m,
                "n_nodes": n,
                "t_naive_ms": t_naive * 1000.0,
                "t_opt_ms": t_opt * 1000.0,
                "speedup": speedup,
                "naive_mismatch": naive_mismatch,
                "h_min": res_opt.optimal_height,
                "h_mean_ranking": res_opt.h_mean_ranking,
                "opt_avg_depth": res_opt.avg_depth_optimal_tree,
                "states_explored": res_opt.states_explored,
                "cache_hits": res_opt.cache_hits,
                "cutoffs": res_opt.cutoffs,
            }
        )

    rows = [row for m in sorted(by_size) for row in by_size[m]]
    return pd.DataFrame(rows)


def _evaluate_query(cpdag: SimplePDAG, x: int, y: int, exact_edge_limit: int) -> Dict:
    """Evaluate a single unidentifiable query under all three criteria and greedy."""
    prob = extract_local_problem(cpdag, x, y)
    comp_edges = prob.num_edges
    y_in_comp = prob.y_local_idx is not None

    t_g0 = time.perf_counter()
    g_worst, g_avg = rank_edges_greedy(
        cpdag, x, y, use_r4=True, criterion="ecai2024", validate_input=False
    )
    t_greedy = time.perf_counter() - t_g0

    if comp_edges <= exact_edge_limit:
        t0 = time.perf_counter()
        res_ecai = rank_edges_optimized(
            cpdag, x, y, use_r4=True, build_optimal_tree=True, criterion="ecai2024", validate_input=False
        )
        t_opt = time.perf_counter() - t0

        res_anc = rank_edges_optimized(
            cpdag, x, y, use_r4=True, build_optimal_tree=True, criterion="ancestor", validate_input=False
        )
        res_perk = rank_edges_optimized(
            cpdag, x, y, use_r4=True, build_optimal_tree=True, criterion="perkovic", validate_input=False
        )

        return {
            "cpdag_edges": cpdag.num_edges,
            "comp_nodes": prob.num_nodes,
            "comp_edges": comp_edges,
            "y_in_comp": y_in_comp,
            "h_min": res_ecai.optimal_height,
            "h_mean_ranking": res_ecai.h_mean_ranking,
            "opt_avg_depth": res_ecai.avg_depth_optimal_tree,
            "ancestor_h_min": res_anc.optimal_height,
            "ancestor_h_mean_ranking": res_anc.h_mean_ranking,
            "ancestor_avg_depth": res_anc.avg_depth_optimal_tree,
            "perkovic_h_min": res_perk.optimal_height,
            "perkovic_h_mean_ranking": res_perk.h_mean_ranking,
            "perkovic_avg_depth": res_perk.avg_depth_optimal_tree,
            "greedy_h_min": g_worst,
            "greedy_avg_depth": g_avg,
            "greedy_gap": g_worst - res_ecai.optimal_height,
            "t_opt_ms": t_opt * 1000.0,
            "t_greedy_ms": t_greedy * 1000.0,
            "states_explored": res_ecai.states_explored,
        }

    return {
        "cpdag_edges": cpdag.num_edges,
        "comp_nodes": prob.num_nodes,
        "comp_edges": comp_edges,
        "y_in_comp": y_in_comp,
        "h_min": None,
        "h_mean_ranking": float("nan"),
        "opt_avg_depth": float("nan"),
        "ancestor_h_min": None,
        "ancestor_h_mean_ranking": float("nan"),
        "ancestor_avg_depth": float("nan"),
        "perkovic_h_min": None,
        "perkovic_h_mean_ranking": float("nan"),
        "perkovic_avg_depth": float("nan"),
        "greedy_h_min": g_worst,
        "greedy_avg_depth": g_avg,
        "greedy_gap": None,
        "t_opt_ms": float("nan"),
        "t_greedy_ms": t_greedy * 1000.0,
        "states_explored": None,
    }


def run_scalability_benchmark(
    selection_mode: str = "main_py",
    node_sizes: Sequence[int] = (10, 20, 50, 100, 200, 500, 1000),
    arc_ratios: Sequence[float] = (1.2, 1.4, 1.6, 1.8),
    instances_per_combo: int = 15,
    seed: int = 2024,
    exact_edge_limit: int = 20,
) -> pd.DataFrame:
    """Benchmark uniform Erdős–Rényi random DAGs under `selection_mode`."""
    rng = random.Random(seed)
    rows: List[Dict] = []

    for n in node_sizes:
        for ratio in arc_ratios:
            found = 0
            attempts = 0
            # paper_random has lower acceptance rate on large sparse graphs (1 single pair per graph)
            if selection_mode == "paper_random":
                max_attempts = max(600, instances_per_combo * (120 if n <= 100 else (250 if n <= 500 else 400)))
            else:
                max_attempts = instances_per_combo * 60

            while found < instances_per_combo and attempts < max_attempts:
                attempts += 1
                nodes, arcs = generate_random_dag(n, ratio, rng)
                t_cpdag0 = time.perf_counter()
                cpdag = cpdag_from_dag(nodes, arcs)
                t_cpdag = time.perf_counter() - t_cpdag0

                x, y = find_var_and_target(
                    nodes,
                    arcs,
                    cpdag,
                    rng=rng,
                    require_unidentifiable=True,
                    mode=selection_mode,
                )
                if x == -1:
                    continue

                metrics = _evaluate_query(cpdag, x, y, exact_edge_limit)
                rows.append(
                    {
                        "topology": "erdos_renyi",
                        "selection_mode": selection_mode,
                        "n_nodes": n,
                        "arc_ratio": ratio,
                        "t_cpdag_ms": t_cpdag * 1000.0,
                        **metrics,
                    }
                )
                found += 1

    return pd.DataFrame(rows)


def run_scalefree_benchmark(
    selection_mode: str = "main_py",
    node_sizes: Sequence[int] = (50, 100, 200, 500, 1000),
    m_values: Sequence[int] = (1, 2),
    instances_per_combo: int = 15,
    seed: int = 999,
    exact_edge_limit: int = 20,
) -> pd.DataFrame:
    """Benchmark Barabási–Albert scale-free DAGs under `selection_mode`."""
    rng = random.Random(seed)
    rows: List[Dict] = []

    for n in node_sizes:
        for m_attach in m_values:
            found = 0
            attempts = 0
            if selection_mode == "paper_random":
                max_attempts = max(600, instances_per_combo * (120 if n <= 100 else (250 if n <= 500 else 400)))
            else:
                max_attempts = instances_per_combo * 60

            while found < instances_per_combo and attempts < max_attempts:
                attempts += 1
                nodes, arcs = generate_scale_free_dag(n, m_attach, rng)
                t_cpdag0 = time.perf_counter()
                cpdag = cpdag_from_dag(nodes, arcs)
                t_cpdag = time.perf_counter() - t_cpdag0

                x, y = find_var_and_target(
                    nodes,
                    arcs,
                    cpdag,
                    rng=rng,
                    require_unidentifiable=True,
                    mode=selection_mode,
                )
                if x == -1:
                    continue

                metrics = _evaluate_query(cpdag, x, y, exact_edge_limit)
                rows.append(
                    {
                        "topology": "scale_free",
                        "selection_mode": selection_mode,
                        "n_nodes": n,
                        "m_attach": m_attach,
                        "t_cpdag_ms": t_cpdag * 1000.0,
                        **metrics,
                    }
                )
                found += 1

    return pd.DataFrame(rows)


def main() -> None:
    """Run speedup, Erdős–Rényi, and scale-free benchmarks and save CSVs to `results/`."""
    out_dir = Path(__file__).resolve().parents[2] / "results"
    out_dir.mkdir(exist_ok=True)

    print("=== 1. Speedup Benchmark (Naive vs Optimized, uniform DAGs) ===")
    df_speed = run_speedup_benchmark(seed=2024, max_edges=9)
    df_speed.to_csv(out_dir / "speedup_benchmark.csv", index=False)
    summary_speed = (
        df_speed.groupby("comp_edges")
        .agg(
            n=("t_opt_ms", "count"),
            t_naive_ms=("t_naive_ms", "median"),
            t_opt_ms=("t_opt_ms", "median"),
            speedup_med=("speedup", "median"),
            speedup_min=("speedup", "min"),
            speedup_max=("speedup", "max"),
            h_min=("h_min", "median"),
            states=("states_explored", "median"),
        )
        .round(3)
    )
    print(summary_speed.to_string())

    cols_summary = [
        "cpdag_edges",
        "comp_edges",
        "h_min",
        "h_mean_ranking",
        "opt_avg_depth",
        "ancestor_avg_depth",
        "perkovic_h_min",
        "perkovic_avg_depth",
        "t_opt_ms",
    ]

    er_dfs = []
    for mode, seed_off in (("main_py", 0), ("paper_random", 100)):
        print(f"\n=== 2. Erdős–Rényi Scalability (mode={mode}, N=10..1000) ===")
        df_er = run_scalability_benchmark(
            selection_mode=mode,
            node_sizes=(10, 20, 50, 100, 200, 500, 1000),
            arc_ratios=(1.2, 1.4, 1.6, 1.8),
            instances_per_combo=15,
            seed=2024 + seed_off,
        )
        df_er.to_csv(out_dir / f"scalability_er_{mode}.csv", index=False)
        er_dfs.append(df_er)
        if not df_er.empty:
            counts = df_er.groupby("n_nodes").size().rename("n_queries")
            summary = df_er.groupby("n_nodes")[cols_summary].mean().round(3)
            print(pd.concat([counts, summary], axis=1).to_string())
    pd.concat(er_dfs, ignore_index=True).to_csv(out_dir / "scalability_er.csv", index=False)

    sf_dfs = []
    # Note: Barabasi-Albert with m_attach=1 is a tree (no undirected cycles => no
    # confounding backdoor paths => pyAgrum backDoor is always None under mode="main_py").
    # Use m_attach=(2,) for main_py and m_attach=(1, 2) for paper_random.
    for mode, m_vals, seed_off in (("main_py", (2,), 0), ("paper_random", (1, 2), 100)):
        print(f"\n=== 3. Scale-Free Scalability (mode={mode}, m={m_vals}, N=50..1000) ===")
        df_sf = run_scalefree_benchmark(
            selection_mode=mode,
            node_sizes=(50, 100, 200, 500, 1000),
            m_values=m_vals,
            instances_per_combo=15,
            seed=999 + seed_off,
            exact_edge_limit=16,
        )
        df_sf.to_csv(out_dir / f"scalability_sf_{mode}.csv", index=False)
        sf_dfs.append(df_sf)
        if not df_sf.empty:
            counts = df_sf.groupby("n_nodes").size().rename("n_queries")
            summary = df_sf.groupby("n_nodes")[cols_summary].mean().round(3)
            print(pd.concat([counts, summary], axis=1).to_string())
    pd.concat(sf_dfs, ignore_index=True).to_csv(out_dir / "scalability_sf.csv", index=False)


if __name__ == "__main__":
    main()
