"""Exact probabilistic MDP solver for expert abstention ("I don't know").

Key mathematical foundation (coherent DAG-extension weighting):
- Rather than assigning an arbitrary 50/50 probability to each edge orientation
  (which is NOT a consistent distribution over DAGs in the Markov equivalence
  class and makes unbudgeted resolution probability depend artificially on
  question order), each orientation `d` of edge `e` is weighted by the exact
  proportion of compatible DAG extensions:
      pi_d(G, e) = #ext(G_d) / #ext(G).
- Two well-defined optimization regimes:
  1. Unbudgeted (`solve_mdp_unbudgeted`): stops immediately as soon as the query
     is resolved OR `P_succ(G, U) == 0` (residual cost 0), and minimizes expected
     solicitation cost `V(G, U)`.
  2. Budgeted (`solve_mdp_budgeted`, budget `b` solicitations): maximizes
     resolution probability `P(G, U, b)`, breaking ties by minimizing expected
     cost — and stops immediately with residual cost 0 whenever `P(G, U, b) == 0`.
"""

from dataclasses import dataclass
import random
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from targeted_causal.graph_utils import (
    LocalSubgraphProblem,
    SimplePDAG,
    check_meek_closed,
    extract_local_problem,
)
from targeted_causal.meek import orient_and_propagate
from targeted_causal.solver_optimized import VALID_CRITERIA

from .reactive import (
    Edge,
    GraphState,
    active_candidate_edges,
    canonical_edge,
    is_solvable_without_forbidden,
    is_state_solved,
    map_forbidden_to_local,
)

PROB_TOL = 1e-12


@dataclass(frozen=True)
class MDPActionScore:
    """Evaluation of a single candidate edge at the root of an MDP."""

    edge: Edge               # Original node IDs (u, v) with u < v
    p_succ: float            # Resolution probability when starting with this edge
    expected_cost: float     # Expected solicitation cost when starting with this edge


@dataclass
class MDPResult:
    """Result returned by the exact abstention MDP solver.

    Attributes:
        best_edge: Recommended next edge in original node IDs, or None if already
            resolved or unsolvable (`p_succ == 0`).
        p_succ: Optimal resolution probability from the root state.
        expected_cost: Optimal expected solicitation cost from the root state.
        ranking: All answerable candidate edges sorted by optimality.
        states_visited: Number of distinct DP states evaluated.
        comp_edges: Number of initial undirected edges in T_C(X).
    """

    best_edge: Optional[Edge]
    p_succ: float
    expected_cost: float
    ranking: List[MDPActionScore]
    states_visited: int
    comp_edges: int


def _first_undirected_edge(k: int, undir: Tuple[int, ...]) -> Optional[Edge]:
    """Return the first undirected edge `(u, v)` with `u < v`, or None if fully oriented."""
    for u in range(k):
        mask = undir[u]
        if mask != 0:
            for v in range(u + 1, k):
                if (mask >> v) & 1:
                    return (u, v)
    return None


def count_dag_extensions(
    k: int,
    adj_all: Tuple[int, ...],
    state: GraphState,
    memo: Optional[Dict[Tuple[int, ...], int]] = None,
) -> int:
    """Count the exact number of DAG extensions `#ext(G)` of a Meek-closed local MPDAG.

    Uses exact memoized recursion over Meek R1–R4 closures. By Meek (1995),
    orienting any single undirected edge in either direction in a valid MPDAG
    always yields a consistent MPDAG, so the sum over both branches partitions
    all compatible DAG extensions exactly.
    """
    undir, out_arcs, in_arcs = state
    if memo is None:
        memo = {}
    if out_arcs in memo:
        return memo[out_arcs]

    edge = _first_undirected_edge(k, undir)
    if edge is None:
        memo[out_arcs] = 1
        return 1

    u, v = edge
    s_uv = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4=True)
    s_vu = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4=True)
    total = count_dag_extensions(k, adj_all, s_uv, memo) + count_dag_extensions(k, adj_all, s_vu, memo)
    memo[out_arcs] = total
    return total


def orientation_weights(
    k: int,
    adj_all: Tuple[int, ...],
    s_uv: GraphState,
    s_vu: GraphState,
    ext_memo: Dict[Tuple[int, ...], int],
) -> Tuple[float, float]:
    """Compute exact Markov-equivalence-class weights `(pi_uv, pi_vu)` for an edge."""
    n_uv = count_dag_extensions(k, adj_all, s_uv, ext_memo)
    n_vu = count_dag_extensions(k, adj_all, s_vu, ext_memo)
    total = n_uv + n_vu
    return n_uv / total, n_vu / total


def sample_uniform_dag_extension(
    prob: LocalSubgraphProblem,
    rng: random.Random,
    ext_memo: Optional[Dict[Tuple[int, ...], int]] = None,
) -> Dict[Edge, Edge]:
    """Sample a DAG extension of `prob` UNIFORMLY over all compatible DAG extensions.

    Returns a dictionary mapping each canonical undirected original edge `(a, b)`
    in T_C(X) to its oriented arc `(src, dst)` in the sampled DAG.
    """
    if ext_memo is None:
        ext_memo = {}
    k = prob.num_nodes
    adj_all = prob.adj_all
    state: GraphState = (prob.undir, prob.out_arcs, prob.in_arcs)

    while True:
        edge = _first_undirected_edge(k, state[0])
        if edge is None:
            break
        u, v = edge
        s_uv = orient_and_propagate(k, adj_all, state[0], state[1], state[2], u, v, use_r4=True)
        s_vu = orient_and_propagate(k, adj_all, state[0], state[1], state[2], v, u, use_r4=True)
        pi_uv, _ = orientation_weights(k, adj_all, s_uv, s_vu, ext_memo)
        if rng.random() < pi_uv:
            state = s_uv
        else:
            state = s_vu

    # Extract final orientation of every initial undirected edge in original node IDs
    final_out = state[1]
    orientations: Dict[Edge, Edge] = {}
    for u in range(k):
        for v in range(u + 1, k):
            if (prob.undir[u] >> v) & 1:
                orig_u = prob.orig_nodes[u]
                orig_v = prob.orig_nodes[v]
                key = canonical_edge(orig_u, orig_v)
                if (final_out[u] >> v) & 1:
                    orientations[key] = (orig_u, orig_v)
                else:
                    orientations[key] = (orig_v, orig_u)
    return orientations


def _prune_forbidden(
    x_idx: int,
    undir: Tuple[int, ...],
    forbidden_local: FrozenSet[Edge],
) -> FrozenSet[Edge]:
    """Keep only refused edges that are still undirected inside X's current component."""
    if not forbidden_local:
        return forbidden_local
    still_active = set(active_candidate_edges(x_idx, undir, frozenset()))
    return forbidden_local & still_active


def _build_local_abstention_probs(
    prob: LocalSubgraphProblem,
    p_abstain: float,
    edge_abstention_probs: Optional[Dict[Edge, float]],
) -> Dict[Edge, float]:
    """Map each canonical local edge in H to its abstention probability `p_e`."""
    if not (0.0 <= p_abstain < 1.0):
        raise ValueError(f"p_abstain must be in [0, 1), got {p_abstain}")
    local_probs: Dict[Edge, float] = {}
    for u in range(prob.num_nodes):
        for v in range(u + 1, prob.num_nodes):
            if (prob.adj_all[u] >> v) & 1:
                orig_edge = canonical_edge(prob.orig_nodes[u], prob.orig_nodes[v])
                if edge_abstention_probs is not None and orig_edge in edge_abstention_probs:
                    p_e = edge_abstention_probs[orig_edge]
                else:
                    p_e = p_abstain
                if not (0.0 <= p_e <= 1.0):
                    raise ValueError(f"Abstention probability for {orig_edge} must be in [0, 1], got {p_e}")
                local_probs[(u, v)] = p_e
    return local_probs


def _prepare_mdp_problem(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    forbidden_edges: Optional[Iterable[Edge]],
    criterion: str,
    max_exact_edges: int,
    validate_input: bool,
) -> Tuple[LocalSubgraphProblem, FrozenSet[Edge]]:
    """Validate inputs and extract the local problem and local refused-edge set."""
    if criterion not in VALID_CRITERIA:
        raise ValueError(f"Unknown criterion: {criterion!r}. Expected one of {VALID_CRITERIA}.")
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")
    if validate_input:
        check_meek_closed(pdag, use_r4=True)

    prob = extract_local_problem(pdag, interest, target)
    if prob.num_edges > max_exact_edges:
        raise ValueError(
            f"Component has {prob.num_edges} edges, exceeding exact MDP limit ({max_exact_edges})."
        )
    forbidden_local = map_forbidden_to_local(prob, forbidden_edges)
    forbidden_local = _prune_forbidden(prob.x_idx, prob.undir, forbidden_local)
    return prob, forbidden_local


def solve_mdp_unbudgeted(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    p_abstain: float = 0.2,
    forbidden_edges: Optional[Iterable[Edge]] = None,
    edge_abstention_probs: Optional[Dict[Edge, float]] = None,
    c_ans: float = 1.0,
    c_skip: float = 1.0,
    criterion: str = "ecai2024",
    conservative: bool = False,
    max_exact_edges: int = 9,
    validate_input: bool = True,
) -> MDPResult:
    """Solve the unbudgeted abstention MDP (minimize expected solicitation cost).

    Without a question budget, `P_succ(G, U)` is invariant to question order under
    the DAG-extension weighting `pi_d(G, e) = #ext(G_d) / #ext(G)`. The solver
    stops immediately (residual cost 0) whenever `G` is resolved OR `P_succ(G, U) == 0`,
    and minimizes expected cost `V(G, U)`:
        V(G, U) = min_e [ p_e * (c_skip + V(G, U|{e}))
                          + (1 - p_e) * (c_ans + A(V(G_1, U), V(G_2, U))) ]
    where `A` is the DAG-extension expectation (`conservative=False`, default)
    or `max` (`conservative=True`, prudent variant).
    """
    prob, init_forbidden = _prepare_mdp_problem(
        pdag, interest, target, forbidden_edges, criterion, max_exact_edges, validate_input
    )
    k = prob.num_nodes
    adj_all = prob.adj_all
    orig_nodes = prob.orig_nodes
    local_probs = _build_local_abstention_probs(prob, p_abstain, edge_abstention_probs)

    if prob.y_is_parent_of_x or is_state_solved(prob, prob.undir, prob.in_arcs, criterion):
        return MDPResult(
            best_edge=None,
            p_succ=1.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=1,
            comp_edges=prob.num_edges,
        )

    ext_memo: Dict[Tuple[int, ...], int] = {}
    # Memo key: (out_arcs, active_forbidden) -> (p_succ, expected_cost, best_edge_local)
    dp_memo: Dict[Tuple[Tuple[int, ...], FrozenSet[Edge]], Tuple[float, float, Optional[Edge]]] = {}
    # Cache solvability checks per forbidden set to avoid redundant work
    solvable_cache: Dict[FrozenSet[Edge], Dict[Tuple[int, ...], bool]] = {}

    def check_solvable(state: GraphState, forbidden: FrozenSet[Edge]) -> bool:
        """Return True iff `P_succ(state, forbidden) > 0`."""
        sub_memo = solvable_cache.setdefault(forbidden, {})
        return is_solvable_without_forbidden(prob, state, forbidden, criterion, sub_memo)

    def eval_state(state: GraphState, forbidden: FrozenSet[Edge]) -> Tuple[float, float, Optional[Edge]]:
        """Evaluate `(p_succ, optimal_expected_cost, best_local_edge)` for `(state, forbidden)`."""
        undir, out_arcs, in_arcs = state
        active_u = _prune_forbidden(prob.x_idx, undir, forbidden)
        key = (out_arcs, active_u)
        if key in dp_memo:
            return dp_memo[key]

        if is_state_solved(prob, undir, in_arcs, criterion):
            res = (1.0, 0.0, None)
            dp_memo[key] = res
            return res

        # Early stop as soon as P_succ(G, U) == 0 (residual cost is 0.0)
        if not check_solvable(state, active_u):
            res = (0.0, 0.0, None)
            dp_memo[key] = res
            return res

        candidates = active_candidate_edges(prob.x_idx, undir, active_u)
        if not candidates:
            res = (0.0, 0.0, None)
            dp_memo[key] = res
            return res

        best_cost = float("inf")
        best_p_succ = 0.0
        best_edge: Optional[Edge] = None
        best_orig_tie: Optional[Edge] = None

        for edge in candidates:
            u, v = edge
            p_e = local_probs[edge]
            if p_e >= 1.0:
                continue

            # Branch 1: expert refuses -> same graph, edge added to U
            if p_e > 0.0:
                p_ref, cost_ref, _ = eval_state(state, active_u | {edge})
            else:
                p_ref, cost_ref = 0.0, 0.0

            # Branches 2 & 3: expert answers u -> v or v -> u
            s_uv = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4=True)
            s_vu = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4=True)
            pi_uv, pi_vu = orientation_weights(k, adj_all, s_uv, s_vu, ext_memo)

            p_uv, cost_uv, _ = eval_state(s_uv, active_u)
            p_vu, cost_vu, _ = eval_state(s_vu, active_u)

            p_succ_e = p_e * p_ref + (1.0 - p_e) * (pi_uv * p_uv + pi_vu * p_vu)
            if conservative:
                answered_future_cost = max(cost_uv, cost_vu)
            else:
                answered_future_cost = pi_uv * cost_uv + pi_vu * cost_vu
            cost_e = p_e * (c_skip + cost_ref) + (1.0 - p_e) * (c_ans + answered_future_cost)

            orig_e = canonical_edge(orig_nodes[u], orig_nodes[v])
            if cost_e < best_cost - PROB_TOL or (
                abs(cost_e - best_cost) <= PROB_TOL
                and (best_orig_tie is None or orig_e < best_orig_tie)
            ):
                best_cost = cost_e
                best_p_succ = p_succ_e
                best_edge = edge
                best_orig_tie = orig_e

        if best_edge is None:
            res = (0.0, 0.0, None)
        else:
            res = (best_p_succ, best_cost, best_edge)
        dp_memo[key] = res
        return res

    # Root evaluation: score every answerable candidate edge cleanly
    init_state: GraphState = (prob.undir, prob.out_arcs, prob.in_arcs)
    if not check_solvable(init_state, init_forbidden):
        return MDPResult(
            best_edge=None,
            p_succ=0.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=1,
            comp_edges=prob.num_edges,
        )

    root_candidates = active_candidate_edges(prob.x_idx, prob.undir, init_forbidden)
    scores: List[MDPActionScore] = []
    for edge in root_candidates:
        u, v = edge
        p_e = local_probs[edge]
        if p_e >= 1.0:
            continue
        if p_e > 0.0:
            p_ref, cost_ref, _ = eval_state(init_state, init_forbidden | {edge})
        else:
            p_ref, cost_ref = 0.0, 0.0

        s_uv = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, u, v, use_r4=True)
        s_vu = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, v, u, use_r4=True)
        pi_uv, pi_vu = orientation_weights(k, adj_all, s_uv, s_vu, ext_memo)

        p_uv, cost_uv, _ = eval_state(s_uv, init_forbidden)
        p_vu, cost_vu, _ = eval_state(s_vu, init_forbidden)

        p_succ_e = p_e * p_ref + (1.0 - p_e) * (pi_uv * p_uv + pi_vu * p_vu)
        if conservative:
            answered_future_cost = max(cost_uv, cost_vu)
        else:
            answered_future_cost = pi_uv * cost_uv + pi_vu * cost_vu
        cost_e = p_e * (c_skip + cost_ref) + (1.0 - p_e) * (c_ans + answered_future_cost)
        orig_edge = canonical_edge(orig_nodes[u], orig_nodes[v])
        scores.append(MDPActionScore(edge=orig_edge, p_succ=p_succ_e, expected_cost=cost_e))

    scores.sort(key=lambda s: (round(s.expected_cost, 12), s.edge))
    if not scores:
        return MDPResult(
            best_edge=None,
            p_succ=0.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=len(dp_memo),
            comp_edges=prob.num_edges,
        )

    top = scores[0]
    return MDPResult(
        best_edge=top.edge,
        p_succ=top.p_succ,
        expected_cost=top.expected_cost,
        ranking=scores,
        states_visited=len(dp_memo) + 1,
        comp_edges=prob.num_edges,
    )


def solve_mdp_budgeted(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    budget: int,
    p_abstain: float = 0.2,
    forbidden_edges: Optional[Iterable[Edge]] = None,
    edge_abstention_probs: Optional[Dict[Edge, float]] = None,
    c_ans: float = 1.0,
    c_skip: float = 1.0,
    criterion: str = "ecai2024",
    max_exact_edges: int = 9,
    validate_input: bool = True,
) -> MDPResult:
    """Solve the budgeted abstention MDP (budget of `budget` total solicitations).

    Lexicographic objective:
    1. Maximize resolution probability `P(G, U, b)` within `b` solicitations
       (each answer or refusal consumes 1 unit of budget).
    2. Among edges achieving the maximum `P(G, U, b)`, minimize expected cost.
    3. Early stopping: whenever `max_e P(G, U, b) == 0`, stop immediately with
       residual expected cost `0.0` (do not ask hopeless questions).
    """
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget}")

    prob, init_forbidden = _prepare_mdp_problem(
        pdag, interest, target, forbidden_edges, criterion, max_exact_edges, validate_input
    )
    k = prob.num_nodes
    adj_all = prob.adj_all
    orig_nodes = prob.orig_nodes
    local_probs = _build_local_abstention_probs(prob, p_abstain, edge_abstention_probs)

    if prob.y_is_parent_of_x or is_state_solved(prob, prob.undir, prob.in_arcs, criterion):
        return MDPResult(
            best_edge=None,
            p_succ=1.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=1,
            comp_edges=prob.num_edges,
        )

    if budget == 0:
        return MDPResult(
            best_edge=None,
            p_succ=0.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=1,
            comp_edges=prob.num_edges,
        )

    ext_memo: Dict[Tuple[int, ...], int] = {}
    # Memo key: (out_arcs, active_forbidden, rem_budget) -> (p_succ, expected_cost, best_local_edge)
    dp_memo: Dict[Tuple[Tuple[int, ...], FrozenSet[Edge], int], Tuple[float, float, Optional[Edge]]] = {}

    def eval_state(
        state: GraphState,
        forbidden: FrozenSet[Edge],
        rem_budget: int,
    ) -> Tuple[float, float, Optional[Edge]]:
        """Evaluate `(max_p_succ, min_expected_cost, best_local_edge)` with `rem_budget` left."""
        undir, out_arcs, in_arcs = state
        active_u = _prune_forbidden(prob.x_idx, undir, forbidden)
        key = (out_arcs, active_u, rem_budget)
        if key in dp_memo:
            return dp_memo[key]

        if is_state_solved(prob, undir, in_arcs, criterion):
            res = (1.0, 0.0, None)
            dp_memo[key] = res
            return res

        if rem_budget <= 0:
            res = (0.0, 0.0, None)
            dp_memo[key] = res
            return res

        candidates = active_candidate_edges(prob.x_idx, undir, active_u)
        if not candidates:
            res = (0.0, 0.0, None)
            dp_memo[key] = res
            return res

        best_p = 0.0
        best_cost = float("inf")
        best_edge: Optional[Edge] = None
        best_orig_tie: Optional[Edge] = None

        for edge in candidates:
            u, v = edge
            p_e = local_probs[edge]
            if p_e >= 1.0:
                continue

            if p_e > 0.0:
                p_ref, cost_ref, _ = eval_state(state, active_u | {edge}, rem_budget - 1)
            else:
                p_ref, cost_ref = 0.0, 0.0

            s_uv = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4=True)
            s_vu = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4=True)
            pi_uv, pi_vu = orientation_weights(k, adj_all, s_uv, s_vu, ext_memo)

            p_uv, cost_uv, _ = eval_state(s_uv, active_u, rem_budget - 1)
            p_vu, cost_vu, _ = eval_state(s_vu, active_u, rem_budget - 1)

            p_succ_e = p_e * p_ref + (1.0 - p_e) * (pi_uv * p_uv + pi_vu * p_vu)
            cost_e = p_e * (c_skip + cost_ref) + (1.0 - p_e) * (
                c_ans + pi_uv * cost_uv + pi_vu * cost_vu
            )
            orig_e = canonical_edge(orig_nodes[u], orig_nodes[v])

            if p_succ_e > best_p + PROB_TOL:
                best_p = p_succ_e
                best_cost = cost_e
                best_edge = edge
                best_orig_tie = orig_e
            elif abs(p_succ_e - best_p) <= PROB_TOL and best_p > PROB_TOL:
                if cost_e < best_cost - PROB_TOL or (
                    abs(cost_e - best_cost) <= PROB_TOL
                    and (best_orig_tie is None or orig_e < best_orig_tie)
                ):
                    best_cost = cost_e
                    best_edge = edge
                    best_orig_tie = orig_e

        # Early stopping: if no edge achieves P_succ > 0 within rem_budget, stop with cost 0!
        if best_p <= PROB_TOL:
            res = (0.0, 0.0, None)
        else:
            res = (best_p, best_cost, best_edge)
        dp_memo[key] = res
        return res

    # Root evaluation: rank all candidate edges
    init_state: GraphState = (prob.undir, prob.out_arcs, prob.in_arcs)
    root_candidates = active_candidate_edges(prob.x_idx, prob.undir, init_forbidden)
    scores: List[MDPActionScore] = []

    for edge in root_candidates:
        u, v = edge
        p_e = local_probs[edge]
        if p_e >= 1.0:
            continue
        if p_e > 0.0:
            p_ref, cost_ref, _ = eval_state(init_state, init_forbidden | {edge}, budget - 1)
        else:
            p_ref, cost_ref = 0.0, 0.0

        s_uv = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, u, v, use_r4=True)
        s_vu = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, v, u, use_r4=True)
        pi_uv, pi_vu = orientation_weights(k, adj_all, s_uv, s_vu, ext_memo)

        p_uv, cost_uv, _ = eval_state(s_uv, init_forbidden, budget - 1)
        p_vu, cost_vu, _ = eval_state(s_vu, init_forbidden, budget - 1)

        p_succ_e = p_e * p_ref + (1.0 - p_e) * (pi_uv * p_uv + pi_vu * p_vu)
        cost_e = p_e * (c_skip + cost_ref) + (1.0 - p_e) * (
            c_ans + pi_uv * cost_uv + pi_vu * cost_vu
        )
        orig_edge = canonical_edge(orig_nodes[u], orig_nodes[v])
        scores.append(MDPActionScore(edge=orig_edge, p_succ=p_succ_e, expected_cost=cost_e))

    scores.sort(key=lambda s: (-round(s.p_succ, 12), round(s.expected_cost, 12), s.edge))

    # Early stopping at root: if even the best edge has P_succ == 0, stop immediately (cost 0)
    if not scores or scores[0].p_succ <= PROB_TOL:
        return MDPResult(
            best_edge=None,
            p_succ=0.0,
            expected_cost=0.0,
            ranking=[],
            states_visited=len(dp_memo) + 1,
            comp_edges=prob.num_edges,
        )

    top = scores[0]
    return MDPResult(
        best_edge=top.edge,
        p_succ=top.p_succ,
        expected_cost=top.expected_cost,
        ranking=scores,
        states_visited=len(dp_memo) + 1,
        comp_edges=prob.num_edges,
    )
