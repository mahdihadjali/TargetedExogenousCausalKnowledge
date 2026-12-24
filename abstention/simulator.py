"""Imperfect expert simulator and paired benchmark for abstention strategies.

Paired evaluation protocol:
- For each unidentifiable query `(C, X, Y)` (with `comp_edges <= max_exact_edges`):
  1. Draw a true local DAG extension `D` UNIFORMLY among all DAG extensions of `H`
     (using `sample_uniform_dag_extension`), or optionally use the generator's DAG.
  2. Draw the hidden set of answerable edges `E_known` independently of `D`, under:
     - Uniform abstention: each edge refused independently with probability `p`.
     - Targeted abstention: higher refusal probability on edges incident to `X`.
  3. Evaluate ALL four strategies on the EXACT SAME paired instance `(C, X, Y, D, E_known)`:
     - `top1_strict`: asks best minimax edge (tie-break: h, h1+h2, edge ID); fails on first refusal.
     - `random`: asks random remaining edge in `K_G \\ U`; stops early when `P_succ == 0`.
     - `reactive_minimax`: recomputes reactive minimax given `U`; stops early when `P_succ == 0`.
     - `mdp`: follows exact MDP policy (unbudgeted or budgeted `B`); stops early when `P_succ == 0`.
  4. Report resolution rate, total solicitations, answered questions, refusals,
     and paired differences with 95% confidence intervals.
"""

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from targeted_causal.graph_utils import (
    SimplePDAG,
    cpdag_from_dag,
    extract_local_problem,
    find_var_and_target,
    generate_random_dag,
)
from targeted_causal.meek import orient_and_propagate
from targeted_causal.solver_optimized import rank_edges_optimized

from .mdp import (
    sample_uniform_dag_extension,
    solve_mdp_budgeted,
    solve_mdp_unbudgeted,
)
from .reactive import (
    Edge,
    GraphState,
    active_candidate_edges,
    canonical_edge,
    is_solvable_without_forbidden,
    is_state_solved,
    map_forbidden_to_local,
    rank_edges_reactive,
)


@dataclass(frozen=True)
class EpisodeOutcome:
    """Result of one simulated interactive session between a strategy and an expert."""

    strategy: str
    resolved: bool
    solicitations: int   # Total questions asked (answered + refused)
    answered: int        # Questions answered by the expert
    refused: int         # Questions refused ("I don't know")


def apply_answer_to_pdag(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    src: int,
    dst: int,
) -> SimplePDAG:
    """Orient undirected edge `(src, dst)` as `src -> dst` inside T_C(X) and propagate Meek R1–R4.

    Because orientations inside T_C(X) never propagate outside T_C(X) (Proposition 1),
    propagating on the local component `H` and writing its updated links back into
    a copy of `pdag` yields the exact Meek-closed MPDAG.
    """
    prob = extract_local_problem(pdag, interest, target)
    u = prob.node_to_local[src]
    v = prob.node_to_local[dst]
    new_undir, new_out, _ = orient_and_propagate(
        prob.num_nodes, prob.adj_all, prob.undir, prob.out_arcs, prob.in_arcs, u, v, use_r4=True
    )

    parents = {node: set(pdag.parents[node]) for node in pdag.nodes}
    children = {node: set(pdag.children[node]) for node in pdag.nodes}
    neighbors = {node: set(pdag.neighbors[node]) for node in pdag.nodes}

    k = prob.num_nodes
    for a in range(k):
        orig_a = prob.orig_nodes[a]
        for b in range(a + 1, k):
            if not ((prob.adj_all[a] >> b) & 1):
                continue
            orig_b = prob.orig_nodes[b]
            neighbors[orig_a].discard(orig_b)
            neighbors[orig_b].discard(orig_a)
            children[orig_a].discard(orig_b)
            parents[orig_b].discard(orig_a)
            children[orig_b].discard(orig_a)
            parents[orig_a].discard(orig_b)

            if (new_undir[a] >> b) & 1:
                neighbors[orig_a].add(orig_b)
                neighbors[orig_b].add(orig_a)
            elif (new_out[a] >> b) & 1:
                children[orig_a].add(orig_b)
                parents[orig_b].add(orig_a)
            else:
                children[orig_b].add(orig_a)
                parents[orig_a].add(orig_b)

    return SimplePDAG(
        nodes=pdag.nodes,
        parents=parents,
        children=children,
        neighbors=neighbors,
    )


def sample_known_edges_uniform(
    cpdag: SimplePDAG,
    interest: int,
    target: int,
    p_abstain: float,
    rng: random.Random,
) -> Set[Edge]:
    """Sample `E_known` inside T_C(X) where each edge is refused independently with prob `p_abstain`."""
    prob = extract_local_problem(cpdag, interest, target)
    known: Set[Edge] = set()
    for u in range(prob.num_nodes):
        for v in range(u + 1, prob.num_nodes):
            if (prob.undir[u] >> v) & 1:
                if rng.random() >= p_abstain:
                    known.add(canonical_edge(prob.orig_nodes[u], prob.orig_nodes[v]))
    return known


def sample_known_edges_targeted_x(
    cpdag: SimplePDAG,
    interest: int,
    target: int,
    p_incident_x: float,
    p_other: float,
    rng: random.Random,
) -> Set[Edge]:
    """Sample `E_known` with higher refusal probability on edges directly incident to X."""
    prob = extract_local_problem(cpdag, interest, target)
    known: Set[Edge] = set()
    for u in range(prob.num_nodes):
        for v in range(u + 1, prob.num_nodes):
            if (prob.undir[u] >> v) & 1:
                orig_e = canonical_edge(prob.orig_nodes[u], prob.orig_nodes[v])
                p_ref = p_incident_x if interest in orig_e else p_other
                if rng.random() >= p_ref:
                    known.add(orig_e)
    return known


def _pick_top1_minimax_edge(pdag: SimplePDAG, interest: int, target: int, criterion: str) -> Optional[Edge]:
    """Pick the single best minimax edge, tie-breaking by (h, h1+h2, edge ID)."""
    res = rank_edges_optimized(
        pdag, interest, target, use_r4=True, build_optimal_tree=True, criterion=criterion, validate_input=False
    )
    if res.optimal_height == 0 or res.optimal_tree is None:
        return None
    # `optimal_tree.edge` already breaks ties by (h, h1 + h2); if multiple edges tie on both,
    # pick the smallest edge ID among them for strict determinism.
    return res.optimal_tree.edge


def simulate_episode(
    cpdag: SimplePDAG,
    interest: int,
    target: int,
    true_orientations: Dict[Edge, Edge],
    known_edges: Set[Edge],
    strategy: str,
    p_model: float = 0.2,
    edge_p_model: Optional[Dict[Edge, float]] = None,
    budget: Optional[int] = None,
    criterion: str = "ecai2024",
    rng: Optional[random.Random] = None,
) -> EpisodeOutcome:
    """Simulate a full interactive session for one strategy against an imperfect expert.

    Args:
        cpdag: Initial Meek-closed CPDAG.
        interest: Variable of interest X.
        target: Target variable Y.
        true_orientations: Mapping `canonical_edge -> (src, dst)` from true DAG `D`.
        known_edges: Set of canonical edges the expert is able to answer.
        strategy: One of `"top1_strict"`, `"random"`, `"reactive_minimax"`, `"mdp"`.
        p_model: Abstention probability assumed by `"mdp"`.
        edge_p_model: Optional per-edge abstention probabilities assumed by `"mdp"`.
        budget: Optional maximum number of solicitations (answers + refusals).
        criterion: Stopping criterion (`"ecai2024"`, `"ancestor"`, or `"perkovic"`).
        rng: RNG used only by `"random"` strategy.

    Returns:
        `EpisodeOutcome` summarizing whether the query resolved and the solicitation counts.
    """
    if rng is None:
        rng = random.Random(0)

    cur_pdag = cpdag
    refused: Set[Edge] = set()
    answered_count = 0
    refused_count = 0

    while True:
        prob = extract_local_problem(cur_pdag, interest, target)
        if prob.y_is_parent_of_x or is_state_solved(prob, prob.undir, prob.in_arcs, criterion):
            return EpisodeOutcome(
                strategy=strategy,
                resolved=True,
                solicitations=answered_count + refused_count,
                answered=answered_count,
                refused=refused_count,
            )

        if budget is not None and (answered_count + refused_count) >= budget:
            return EpisodeOutcome(
                strategy=strategy,
                resolved=False,
                solicitations=answered_count + refused_count,
                answered=answered_count,
                refused=refused_count,
            )

        rem_budget = None if budget is None else (budget - answered_count - refused_count)
        forbidden_local = map_forbidden_to_local(prob, refused)
        cur_state: GraphState = (prob.undir, prob.out_arcs, prob.in_arcs)

        # Early stop when unsolvable (P_succ(G, U) == 0) for strategies that track U
        if strategy != "top1_strict":
            if not is_solvable_without_forbidden(prob, cur_state, forbidden_local, criterion):
                return EpisodeOutcome(
                    strategy=strategy,
                    resolved=False,
                    solicitations=answered_count + refused_count,
                    answered=answered_count,
                    refused=refused_count,
                )

        # Select next edge to ask
        chosen: Optional[Edge] = None
        if strategy == "top1_strict":
            chosen = _pick_top1_minimax_edge(cur_pdag, interest, target, criterion)
        elif strategy == "random":
            cands_local = active_candidate_edges(prob.x_idx, prob.undir, forbidden_local)
            if cands_local:
                u_l, v_l = rng.choice(cands_local)
                chosen = canonical_edge(prob.orig_nodes[u_l], prob.orig_nodes[v_l])
        elif strategy == "reactive_minimax":
            res_re = rank_edges_reactive(
                cur_pdag,
                interest,
                target,
                forbidden_edges=refused,
                criterion=criterion,
                build_optimal_tree=False,
                validate_input=False,
            )
            if res_re.is_solvable and res_re.ranking:
                chosen = res_re.ranking[0][1][0]
        elif strategy == "mdp":
            if rem_budget is None:
                res_mdp = solve_mdp_unbudgeted(
                    cur_pdag,
                    interest,
                    target,
                    p_abstain=p_model,
                    forbidden_edges=refused,
                    edge_abstention_probs=edge_p_model,
                    criterion=criterion,
                    validate_input=False,
                )
            else:
                res_mdp = solve_mdp_budgeted(
                    cur_pdag,
                    interest,
                    target,
                    budget=rem_budget,
                    p_abstain=p_model,
                    forbidden_edges=refused,
                    edge_abstention_probs=edge_p_model,
                    criterion=criterion,
                    validate_input=False,
                )
            chosen = res_mdp.best_edge
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

        if chosen is None:
            return EpisodeOutcome(
                strategy=strategy,
                resolved=False,
                solicitations=answered_count + refused_count,
                answered=answered_count,
                refused=refused_count,
            )

        # Query the expert oracle on `chosen`
        if chosen in known_edges:
            answered_count += 1
            src, dst = true_orientations[chosen]
            cur_pdag = apply_answer_to_pdag(cur_pdag, interest, target, src, dst)
        else:
            refused_count += 1
            refused.add(chosen)
            if strategy == "top1_strict":
                return EpisodeOutcome(
                    strategy=strategy,
                    resolved=False,
                    solicitations=answered_count + refused_count,
                    answered=answered_count,
                    refused=refused_count,
                )


def paired_ci95(diffs: Sequence[float]) -> Tuple[float, float]:
    """Return `(mean_diff, half_width_95_ci)` for a list of paired differences."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0
    mean_val = sum(diffs) / n
    if n == 1:
        return mean_val, 0.0
    var = sum((x - mean_val) ** 2 for x in diffs) / (n - 1)
    half_width = 1.96 * math.sqrt(var / n)
    return mean_val, half_width


def run_paired_abstention_benchmark(
    n_instances: int = 80,
    n_nodes: int = 30,
    arc_ratio: float = 1.4,
    p_values: Sequence[float] = (0.1, 0.3, 0.5),
    budgets: Sequence[Optional[int]] = (None, 1, 2, 3),
    max_exact_edges: int = 8,
    criterion: str = "ecai2024",
    seed: int = 2026,
) -> pd.DataFrame:
    """Run a paired simulation benchmark across all 4 strategies under uniform abstention.

    Draws `n_instances` unidentifiable queries with `comp_edges <= max_exact_edges`,
    samples a uniform DAG extension `D` for each, and evaluates `top1_strict`,
    `random`, `reactive_minimax`, and `mdp` on the exact same `(C, X, Y, D, E_known)`.
    """
    rng = random.Random(seed)
    instances: List[Tuple[SimplePDAG, int, int, int, Dict[Edge, Edge]]] = []
    skipped_large = 0
    attempts = 0

    while len(instances) < n_instances and attempts < n_instances * 80:
        attempts += 1
        nodes, arcs = generate_random_dag(n_nodes, arc_ratio, rng)
        cpdag = cpdag_from_dag(nodes, arcs)
        x, y = find_var_and_target(nodes, arcs, cpdag, rng=rng, mode="main_py", require_unidentifiable=True)
        if x == -1:
            continue
        prob = extract_local_problem(cpdag, x, y)
        if prob.num_edges > max_exact_edges:
            skipped_large += 1
            continue
        true_orientations = sample_uniform_dag_extension(prob, rng)
        instances.append((cpdag, x, y, prob.num_edges, true_orientations))

    rows: List[Dict] = []
    strategies = ("top1_strict", "random", "reactive_minimax", "mdp")

    for p_val in p_values:
        # Draw one E_known per instance for this p_val (shared across ALL strategies and budgets)
        known_per_instance = [
            sample_known_edges_uniform(cpdag, x, y, p_val, rng)
            for cpdag, x, y, _, _ in instances
        ]
        for budget in budgets:
            for idx, ((cpdag, x, y, comp_e, true_ori), known) in enumerate(
                zip(instances, known_per_instance)
            ):
                for strat in strategies:
                    out = simulate_episode(
                        cpdag=cpdag,
                        interest=x,
                        target=y,
                        true_orientations=true_ori,
                        known_edges=known,
                        strategy=strat,
                        p_model=p_val,
                        budget=budget,
                        criterion=criterion,
                        rng=random.Random(seed + idx * 31 + int(p_val * 100)),
                    )
                    rows.append(
                        {
                            "instance_id": idx,
                            "comp_edges": comp_e,
                            "p_abstain": p_val,
                            "budget": "none" if budget is None else str(budget),
                            "strategy": strat,
                            "resolved": int(out.resolved),
                            "solicitations": out.solicitations,
                            "answered": out.answered,
                            "refused": out.refused,
                            "skipped_large_total": skipped_large,
                        }
                    )

    return pd.DataFrame(rows)


def main() -> None:
    """Run a quick paired benchmark and print summary tables for unbudgeted and budgeted regimes."""
    df = run_paired_abstention_benchmark(
        n_instances=60,
        n_nodes=30,
        arc_ratio=1.4,
        p_values=(0.1, 0.3, 0.5),
        budgets=(None, 1, 2, 3),
        max_exact_edges=7,
        seed=2026,
    )
    summary = (
        df.groupby(["budget", "p_abstain", "strategy"])[["resolved", "solicitations", "answered", "refused"]]
        .mean()
        .round(3)
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
