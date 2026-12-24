"""Reactive minimax solver with refused (unanswerable) edges U.

When an expert cannot answer a question on an edge `e`, we add `e` to the set
of refused edges `U`. Refused edges are never proposed again as questions, but
they remain present in the graph so Meek's rules (R1–R4) can still orient them
indirectly from answers on other edges.

Design notes:
- Written in clear, explicit Python (no cryptic bit-twiddling) while reusing
  the validated Meek propagation and local subgraph extraction from
  `targeted_causal`.
- All shortcuts that assume every edge is answerable (`h* <= d`, `d == 1 => h = 1`,
  memo upper bounds initialized to `d`) are properly adapted whenever `U` is
  non-empty.
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from targeted_causal.graph_utils import (
    LocalSubgraphProblem,
    SimplePDAG,
    _dag_descendants,
    check_meek_closed,
    extract_local_problem,
)
from targeted_causal.meek import orient_and_propagate
from targeted_causal.solver_optimized import (
    VALID_CRITERIA,
    _blocking_neighbors_of_x,
    _undirected_component_edges,
)

INF = 10**9

Edge = Tuple[int, int]
GraphState = Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]


@dataclass
class ReactiveTreeNode:
    """Scenario tree node for the reactive solver with refused edges.

    Attributes:
        status: One of `"solved"`, `"dead_end"`, or `"question"`.
        edge: Original node ID pair `(u, v)` with `u < v` when `status == "question"`.
        left: Subtree for orientation `edge[0] -> edge[1]`.
        right: Subtree for orientation `edge[1] -> edge[0]`.
    """

    status: str
    edge: Optional[Edge] = None
    left: Optional["ReactiveTreeNode"] = None
    right: Optional["ReactiveTreeNode"] = None

    def worst_case_depth(self) -> int:
        """Return worst-case remaining questions (`INF` if any leaf is a dead end)."""
        if self.status == "solved":
            return 0
        if self.status == "dead_end":
            return INF
        assert self.left is not None and self.right is not None
        left_depth = self.left.worst_case_depth()
        right_depth = self.right.worst_case_depth()
        if left_depth >= INF or right_depth >= INF:
            return INF
        return 1 + max(left_depth, right_depth)


@dataclass
class ReactiveRankingResult:
    """Output of the reactive minimax solver given refused edges U.

    Attributes:
        ranking: List of `(worst_case_height, sorted_original_edges)`. Heights
            equal to `INF` indicate edges that do not guarantee worst-case
            resolution (at least one orientation branch can end in a dead end).
        optimal_height: Minimum worst-case height over available edges (`INF`
            if no strategy guarantees resolution in all branches).
        is_solvable: True iff there exists at least one valid completion of
            answerable edges that resolves the query (i.e., `P_succ(G, U) > 0`).
        optimal_tree: Reconstructed optimal tree (None if `optimal_height == INF`
            or `build_optimal_tree=False`).
        resolution: `"adjustment"`, `"zero_effect"`, `"needs_orientations"`,
            or `"unsolvable"`.
        comp_nodes: Number of nodes in T_C(X).
        comp_edges: Number of initial undirected edges in T_C(X).
    """

    ranking: List[Tuple[int, List[Edge]]]
    optimal_height: int
    is_solvable: bool
    optimal_tree: Optional[ReactiveTreeNode]
    resolution: str
    comp_nodes: int
    comp_edges: int


def canonical_edge(u: int, v: int) -> Edge:
    """Return an undirected edge in canonical order `(min(u, v), max(u, v))`."""
    return (u, v) if u < v else (v, u)


def active_candidate_edges(
    x_idx: int,
    undir: Tuple[int, ...],
    forbidden_local: FrozenSet[Edge],
) -> List[Edge]:
    """Return undirected edges in X's current component that are NOT refused."""
    comp_edges = _undirected_component_edges(x_idx, undir)
    return [edge for edge in comp_edges if edge not in forbidden_local]


def blocking_edges_of_x(
    prob: LocalSubgraphProblem,
    undir: Tuple[int, ...],
    in_arcs: Tuple[int, ...],
    criterion: str,
) -> List[Edge]:
    """Return blocking undirected edges incident to X as canonical local pairs."""
    mask = _blocking_neighbors_of_x(
        prob.x_idx,
        prob.target_mask,
        undir,
        in_arcs,
        criterion=criterion,
        y_local_idx=prob.y_local_idx,
    )
    edges: List[Edge] = []
    for v in range(prob.num_nodes):
        if (mask >> v) & 1:
            edges.append(canonical_edge(prob.x_idx, v))
    return edges


def is_state_solved(
    prob: LocalSubgraphProblem,
    undir: Tuple[int, ...],
    in_arcs: Tuple[int, ...],
    criterion: str,
) -> bool:
    """Return True iff the stopping criterion is satisfied at the local state."""
    blocking_mask = _blocking_neighbors_of_x(
        prob.x_idx,
        prob.target_mask,
        undir,
        in_arcs,
        criterion=criterion,
        y_local_idx=prob.y_local_idx,
    )
    return blocking_mask == 0


def is_solvable_without_forbidden(
    prob: LocalSubgraphProblem,
    state: GraphState,
    forbidden_local: FrozenSet[Edge],
    criterion: str = "ecai2024",
    memo: Optional[Dict[Tuple[int, ...], bool]] = None,
) -> bool:
    """Return True iff at least one consistent orientation of edges outside U resolves the query.

    In probabilistic terms, this checks whether `P_succ(G, U) > 0`.
    Note: simply checking `len(active_candidate_edges) > 0` is NOT sufficient
    because remaining answerable edges may be unable to orient a refused
    blocking edge in any DAG extension.
    """
    undir, out_arcs, in_arcs = state
    if memo is None:
        memo = {}
    if out_arcs in memo:
        return memo[out_arcs]

    if is_state_solved(prob, undir, in_arcs, criterion):
        memo[out_arcs] = True
        return True

    candidates = active_candidate_edges(prob.x_idx, undir, forbidden_local)
    if not candidates:
        memo[out_arcs] = False
        return False

    # Because Meek closure is confluent, orienting all remaining answerable edges
    # in ANY order reaches the same set of final MPDAGs. Thus it suffices to branch
    # on a SINGLE available edge `e = candidates[0]` and check whether at least one
    # of its two orientations can lead to a solved state!
    u, v = candidates[0]
    next_uv = orient_and_propagate(
        prob.num_nodes, prob.adj_all, undir, out_arcs, in_arcs, u, v, use_r4=True
    )
    if is_solvable_without_forbidden(prob, next_uv, forbidden_local, criterion, memo):
        memo[out_arcs] = True
        return True

    next_vu = orient_and_propagate(
        prob.num_nodes, prob.adj_all, undir, out_arcs, in_arcs, v, u, use_r4=True
    )
    solvable = is_solvable_without_forbidden(prob, next_vu, forbidden_local, criterion, memo)
    memo[out_arcs] = solvable
    return solvable


def map_forbidden_to_local(
    prob: LocalSubgraphProblem,
    forbidden_edges: Optional[Iterable[Edge]],
) -> FrozenSet[Edge]:
    """Convert refused edges in original node IDs to canonical local index pairs."""
    if not forbidden_edges:
        return frozenset()
    local_set: Set[Edge] = set()
    for orig_u, orig_v in forbidden_edges:
        u = prob.node_to_local.get(orig_u)
        v = prob.node_to_local.get(orig_v)
        if u is not None and v is not None:
            local_set.add(canonical_edge(u, v))
    return frozenset(local_set)


def rank_edges_reactive(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    forbidden_edges: Optional[Iterable[Edge]] = None,
    criterion: str = "ecai2024",
    build_optimal_tree: bool = True,
    validate_input: bool = True,
) -> ReactiveRankingResult:
    """Rank remaining answerable edges by worst-case remaining questions given refused edges U.

    Refused edges in `forbidden_edges` are never proposed as questions, but remain
    in the graph so Meek rules (R1–R4, mandatory here) can orient them indirectly.

    Args:
        pdag: Input Meek-closed CPDAG / MPDAG.
        interest: Variable of interest X.
        target: Target variable Y.
        forbidden_edges: Iterable of `(u, v)` edges already refused by the expert.
        criterion: Stopping criterion (`"ecai2024"`, `"ancestor"`, or `"perkovic"`).
        build_optimal_tree: Whether to reconstruct a `ReactiveTreeNode` when solvable
            in the worst case (`optimal_height < INF`).
        validate_input: If True, verifies `pdag` is closed under Meek R1–R4.

    Returns:
        `ReactiveRankingResult` containing the full edge ranking, worst-case height
        (`INF` if no worst-case guarantee exists), solvability flag, and status.
    """
    if criterion not in VALID_CRITERIA:
        raise ValueError(f"Unknown criterion: {criterion!r}. Expected one of {VALID_CRITERIA}.")
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")
    if validate_input:
        check_meek_closed(pdag, use_r4=True)

    prob = extract_local_problem(pdag, interest, target)
    k = prob.num_nodes
    adj_all = prob.adj_all
    orig_nodes = prob.orig_nodes
    forbidden_local = map_forbidden_to_local(prob, forbidden_edges)

    # Check if already resolved at the root
    if prob.y_is_parent_of_x:
        return ReactiveRankingResult(
            ranking=[(0, [])],
            optimal_height=0,
            is_solvable=True,
            optimal_tree=ReactiveTreeNode("solved") if build_optimal_tree else None,
            resolution="zero_effect",
            comp_nodes=k,
            comp_edges=prob.num_edges,
        )

    if is_state_solved(prob, prob.undir, prob.in_arcs, criterion):
        is_zero = target in _dag_descendants(pdag.parents, interest)
        return ReactiveRankingResult(
            ranking=[(0, [])],
            optimal_height=0,
            is_solvable=True,
            optimal_tree=ReactiveTreeNode("solved") if build_optimal_tree else None,
            resolution="zero_effect" if is_zero else "adjustment",
            comp_nodes=k,
            comp_edges=prob.num_edges,
        )

    init_state: GraphState = (prob.undir, prob.out_arcs, prob.in_arcs)
    solvable_root = is_solvable_without_forbidden(prob, init_state, forbidden_local, criterion)
    root_candidates = active_candidate_edges(prob.x_idx, prob.undir, forbidden_local)

    if not solvable_root or not root_candidates:
        return ReactiveRankingResult(
            ranking=[],
            optimal_height=INF,
            is_solvable=False,
            optimal_tree=ReactiveTreeNode("dead_end") if build_optimal_tree else None,
            resolution="unsolvable",
            comp_nodes=k,
            comp_edges=prob.num_edges,
        )

    # Exact DP memo for fixed forbidden_local: out_arcs -> (minimax_height, best_edge_local)
    # Using exact memoization without unsafe `d`-based bounds keeps the code simple,
    # completely readable, and immune to forbidden-edge shortcut pitfalls.
    memo: Dict[Tuple[int, ...], Tuple[int, Optional[Edge]]] = {}

    def solve(undir: Tuple[int, ...], out_arcs: Tuple[int, ...], in_arcs: Tuple[int, ...]) -> int:
        """Compute exact minimax worst-case height from state `(undir, out_arcs, in_arcs)`."""
        if out_arcs in memo:
            return memo[out_arcs][0]

        if is_state_solved(prob, undir, in_arcs, criterion):
            memo[out_arcs] = (0, None)
            return 0

        candidates = active_candidate_edges(prob.x_idx, undir, forbidden_local)
        if not candidates:
            memo[out_arcs] = (INF, None)
            return INF

        # Safe shortcut: if there is only 1 blocking edge incident to X AND it is NOT refused,
        # asking it resolves both orientations in 1 step.
        blocking = blocking_edges_of_x(prob, undir, in_arcs, criterion)
        if len(blocking) == 1 and blocking[0] not in forbidden_local:
            memo[out_arcs] = (1, blocking[0])
            return 1

        # First check whether any available candidate resolves BOTH branches in 1 step
        transitions: List[Tuple[Edge, GraphState, GraphState]] = []
        for u, v in candidates:
            s1 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4=True)
            s2 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4=True)
            solved_1 = is_state_solved(prob, s1[0], s1[2], criterion)
            solved_2 = is_state_solved(prob, s2[0], s2[2], criterion)
            if solved_1 and solved_2:
                memo[out_arcs] = (1, (u, v))
                return 1
            transitions.append(((u, v), s1, s2))

        best_h = INF
        best_edge: Optional[Edge] = None
        for edge, s1, s2 in transitions:
            h1 = solve(s1[0], s1[1], s1[2])
            # Simple safe pruning: if branch 1 already cannot beat best_h, skip branch 2
            if h1 >= INF or h1 + 1 >= best_h:
                continue
            h2 = solve(s2[0], s2[1], s2[2])
            if h2 >= INF:
                continue
            h = min(max(h1, h2) + 1, INF)
            if h < best_h:
                best_h = h
                best_edge = edge
                if best_h == 2:
                    # We already checked all candidates for h == 1 above
                    break

        memo[out_arcs] = (best_h, best_edge)
        return best_h

    # Root evaluation: score every answerable candidate edge
    by_height: Dict[int, List[Edge]] = {}
    root_best_key = (INF, INF)
    root_best_h = INF
    root_best_edge: Optional[Edge] = None

    for u, v in root_candidates:
        s1 = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, u, v, use_r4=True)
        s2 = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, v, u, use_r4=True)
        h1 = solve(s1[0], s1[1], s1[2])
        h2 = solve(s2[0], s2[1], s2[2])
        if h1 >= INF or h2 >= INF:
            h = INF
        else:
            h = min(max(h1, h2) + 1, INF)

        orig_edge = canonical_edge(orig_nodes[u], orig_nodes[v])
        by_height.setdefault(h, []).append(orig_edge)

        tie_sum = INF if (h1 >= INF or h2 >= INF) else (h1 + h2)
        key = (h, tie_sum)
        if key < root_best_key:
            root_best_key = key
            root_best_h = h
            root_best_edge = (u, v)

    ranking = [(h, sorted(edges)) for h, edges in sorted(by_height.items())]
    memo[prob.out_arcs] = (root_best_h, root_best_edge)

    opt_tree: Optional[ReactiveTreeNode] = None
    if build_optimal_tree and root_best_h < INF and root_best_edge is not None:
        def build_tree(
            undir: Tuple[int, ...],
            out_arcs: Tuple[int, ...],
            in_arcs: Tuple[int, ...],
        ) -> ReactiveTreeNode:
            """Reconstruct one minimax-optimal reactive tree from `memo`."""
            if is_state_solved(prob, undir, in_arcs, criterion):
                return ReactiveTreeNode("solved")
            h_val, chosen_edge = memo.get(out_arcs, (INF, None))
            if h_val >= INF or chosen_edge is None:
                return ReactiveTreeNode("dead_end")
            u, v = chosen_edge
            orig_u, orig_v = orig_nodes[u], orig_nodes[v]
            if orig_u < orig_v:
                orig_edge = (orig_u, orig_v)
                src_l, dst_l = u, v
            else:
                orig_edge = (orig_v, orig_u)
                src_l, dst_l = v, u
            s_left = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, src_l, dst_l, use_r4=True)
            s_right = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, dst_l, src_l, use_r4=True)
            return ReactiveTreeNode(
                status="question",
                edge=orig_edge,
                left=build_tree(s_left[0], s_left[1], s_left[2]),
                right=build_tree(s_right[0], s_right[1], s_right[2]),
            )

        opt_tree = build_tree(prob.undir, prob.out_arcs, prob.in_arcs)

    return ReactiveRankingResult(
        ranking=ranking,
        optimal_height=root_best_h,
        is_solvable=True,
        optimal_tree=opt_tree,
        resolution="needs_orientations",
        comp_nodes=k,
        comp_edges=prob.num_edges,
    )
