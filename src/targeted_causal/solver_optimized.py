"""Optimized exact & heuristic solvers for ranking informative edges (ECAI 2024).

Optimizations over main.py:
1. Local subgraph reduction: operates solely on H = C[T_C(X)] with precomputed
   exit targets S_Y (search phase is independent of total graph size N).
2. Bitmask Meek rules R1–R4 (exact R1–R4 with use_r4=True; exact R1–R3 with
   use_r4=False).
3. Transposition table (DP memoization) keyed by canonical `out_arcs` bitmask,
   storing exact bounds [lo, hi] so alpha-beta cutoffs remain 100% exact.
4. Free upper bound & h=1 shortcut from D_X(G) (blocking undirected edges
   incident to X): h*(G) <= |D_X(G)|, and |D_X(G)| == 1 => h*(G) == 1 in O(1).
5. Move ordering: tests blocking edges incident to X first, then orders by
   immediate Meek propagation power, evaluating the harder branch first.
6. Zero TreeNode allocations during search; optimal scenario tree can be
   reconstructed on demand from the transposition table.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .graph_utils import (
    LocalSubgraphProblem,
    SimplePDAG,
    _dag_descendants,
    check_meek_closed,
    extract_local_problem,
)
from .meek import orient_and_propagate

INF = 10**9


@dataclass
class ScenarioTreeNode:
    """Compact scenario tree reconstructed on demand for the optimal strategy."""

    edge: Optional[Tuple[int, int]]  # Original node IDs (u, v), None if leaf
    left: Optional["ScenarioTreeNode"] = None   # branch u -> v
    right: Optional["ScenarioTreeNode"] = None  # branch v -> u

    def worst_case_depth(self) -> int:
        """Return the maximum number of questions (tree height) from root to any leaf."""
        if self.edge is None:
            return 0
        return 1 + max(self.left.worst_case_depth(), self.right.worst_case_depth())

    def average_depth(self) -> float:
        """Expected leaf depth assuming uniform 50/50 branching at each node.

        Note: this weights both edge orientations equally rather than by the
        number of DAG extensions in each branch of the Markov equivalence class.
        """
        if self.edge is None:
            return 0.0
        return 1.0 + 0.5 * (self.left.average_depth() + self.right.average_depth())


@dataclass
class RankingResult:
    """Result returned by the optimized solver.

    Attributes:
        ranking: List of `(worst_case_height, sorted_edges)` pairs.
        optimal_height: Exact minimax worst-case height `h*`.
        h_mean_ranking: Mean worst-case height across all candidate edges at the root.
        optimal_tree: One minimax-optimal `ScenarioTreeNode` (or None).
        avg_depth_optimal_tree: Average leaf depth (50/50 branching) of `optimal_tree`.
            Note: serves as an upper bound on the minimum achievable average depth
            among minimax-optimal trees, because internal alpha-beta ties are not
            broken by expected depth.
        states_explored: Number of `solve` calls.
        cache_hits: Number of transposition-table hits.
        cutoffs: Number of alpha-beta cutoffs.
        comp_nodes: Number of nodes in T_C(X).
        comp_edges: Number of undirected edges in T_C(X).
        resolution: Root status — `"zero_effect"` if Y is already a directed
            ancestor of X in `pdag` (causal effect is 0; note `pa(X)` is NOT a
            valid adjustment set when Y is a direct parent of X, though it remains
            valid for a more distant ancestor), `"adjustment"` if solved directly
            with valid adjustment set `pa(X)`, or `"needs_orientations"` if
            exogenous orientations are required.
    """

    ranking: List[Tuple[int, List[Tuple[int, int]]]]  # [(worst_case_h, [(u, v), ...]), ...]
    optimal_height: int
    h_mean_ranking: float
    optimal_tree: Optional[ScenarioTreeNode]
    avg_depth_optimal_tree: float
    states_explored: int
    cache_hits: int
    cutoffs: int
    comp_nodes: int
    comp_edges: int
    resolution: str = "needs_orientations"


VALID_CRITERIA = ("ecai2024", "ancestor", "perkovic")


def _directed_ancestors(node_idx: int, in_arcs: Tuple[int, ...]) -> int:
    """Return bitmask of node_idx and all its directed ancestors in H."""
    visited = 1 << node_idx
    frontier = in_arcs[node_idx]
    while frontier:
        visited |= frontier
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            u = lsb.bit_length() - 1
            f ^= lsb
            nxt |= in_arcs[u]
        frontier = nxt & ~visited
    return visited


def _blocking_neighbors_of_x(
    x_idx: int,
    target_mask: int,
    undir: Tuple[int, ...],
    in_arcs: Tuple[int, ...],
    criterion: str = "ecai2024",
    y_local_idx: Optional[int] = None,
) -> int:
    """Return bitmask of blocking undirected neighbors v of X under `criterion`.

    Criteria:
    - "ecai2024": Strict Algorithm 1 of ECAI 2024 — `Y not in possDesc(X, G_X)`.
      Backward BFS from S_Y avoiding only X.
    - "ancestor": Stops as soon as `Y in An(X, G)` (fully directed path Y -> ... -> X,
      implying zero causal effect by Section 3.3(i)) OR `ecai2024` holds.
    - "perkovic": Amenability criterion of Perković et al. (2017/2020) for
      singleton X in an MPDAG — no b-possibly causal path from X to Y starts
      with an undirected edge X - v. Under complete Meek closure (R1–R4),
      this is equivalent to backward BFS from S_Y avoiding `An(X, H)`.
      Requires `use_r4=True` (enforced by caller).

    Under all three criteria, `blocking == 0` iff the state is solved, `d == 1`
    implies `h*(G) == 1`, and `h*(G) <= popcount(blocking)` always holds.
    """
    if target_mask == 0 or undir[x_idx] == 0:
        return 0

    if criterion == "ecai2024":
        blocked = 1 << x_idx
    elif criterion == "ancestor":
        if y_local_idx is not None:
            an_x = _directed_ancestors(x_idx, in_arcs)
            if an_x & (1 << y_local_idx):
                return 0
        blocked = 1 << x_idx
    elif criterion == "perkovic":
        blocked = _directed_ancestors(x_idx, in_arcs)
        if y_local_idx is not None and (blocked & (1 << y_local_idx)):
            return 0
    else:
        raise ValueError(f"Unknown criterion: {criterion!r}. Expected one of {VALID_CRITERIA}.")

    visited = target_mask & ~blocked
    if visited == 0:
        return 0
    frontier = visited
    while frontier:
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            u = lsb.bit_length() - 1
            f ^= lsb
            nxt |= in_arcs[u] | undir[u]
        frontier = nxt & ~visited & ~blocked
        visited |= frontier

    return undir[x_idx] & visited


def _undirected_component_edges(
    x_idx: int,
    undir: Tuple[int, ...],
) -> List[Tuple[int, int]]:
    """Return all undirected edges (u, v) with u < v in the undirected component of X."""
    comp = 1 << x_idx
    frontier = undir[x_idx]
    while frontier:
        comp |= frontier
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            u = lsb.bit_length() - 1
            f ^= lsb
            nxt |= undir[u]
        frontier = nxt & ~comp

    edges: List[Tuple[int, int]] = []
    nodes_mask = comp
    while nodes_mask:
        lsb = nodes_mask & -nodes_mask
        u = lsb.bit_length() - 1
        nodes_mask ^= lsb
        nbrs = undir[u] & comp
        while nbrs:
            n_lsb = nbrs & -nbrs
            v = n_lsb.bit_length() - 1
            nbrs ^= n_lsb
            if v > u:
                edges.append((u, v))
    return edges


def _count_undir_edges(undir: Tuple[int, ...]) -> int:
    """Count the total number of undirected edges encoded in bitmask tuple `undir`."""
    return sum(bin(m).count("1") for m in undir) // 2


def rank_edges_optimized(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    use_r4: bool = True,
    build_optimal_tree: bool = True,
    criterion: str = "ecai2024",
    validate_input: bool = True,
) -> RankingResult:
    """Compute the exact minimax worst-case ranking of all informative edges.

    Args:
        pdag: Input Meek-closed CPDAG / MPDAG (SimplePDAG).
        interest: Variable of interest X (must be distinct from target).
        target: Target variable Y (must be distinct from interest).
        use_r4: Apply complete Meek R1–R4 (True) or exact R1–R3 (False).
            Note: `criterion="ancestor"` and `criterion="perkovic"` require
            `use_r4=True`.
        build_optimal_tree: Whether to reconstruct one optimal ScenarioTreeNode.
        criterion: Stopping criterion — "ecai2024" (default, Algorithm 1; note
            that Y in pa(X) is only checked at the root per Algorithm 1 — use
            "ancestor" or "perkovic" for step-by-step interactive consistency),
            "ancestor" (adds recursive Y in An(X) check), or "perkovic"
            (MPDAG amenability via b-possibly causal paths).
        validate_input: If True (default), verifies that `pdag` is closed under
            Meek's rules and raises `ValueError` otherwise. Set to False only
            when the caller guarantees Meek closure (e.g., output of `cpdag_from_dag`).

    Returns:
        RankingResult containing the full edge ranking, optimal depth, mean height
        across ranked edges, average leaf depth of the optimal tree, resolution
        status, and search diagnostics.
    """
    if criterion not in VALID_CRITERIA:
        raise ValueError(f"Unknown criterion: {criterion!r}. Expected one of {VALID_CRITERIA}.")
    if criterion != "ecai2024" and not use_r4:
        raise ValueError(f"criterion={criterion!r} requires use_r4=True")
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")
    if validate_input:
        check_meek_closed(pdag, use_r4=use_r4)

    prob: LocalSubgraphProblem = extract_local_problem(pdag, interest, target)
    k = prob.num_nodes
    x_idx = prob.x_idx
    y_local_idx = prob.y_local_idx
    target_mask = prob.target_mask
    adj_all = prob.adj_all
    orig_nodes = prob.orig_nodes

    if prob.y_is_parent_of_x:
        return RankingResult(
            ranking=[(0, [])],
            optimal_height=0,
            h_mean_ranking=0.0,
            optimal_tree=ScenarioTreeNode(None) if build_optimal_tree else None,
            avg_depth_optimal_tree=0.0,
            states_explored=1,
            cache_hits=0,
            cutoffs=0,
            comp_nodes=k,
            comp_edges=prob.num_edges,
            resolution="zero_effect",
        )

    init_blocking = _blocking_neighbors_of_x(
        x_idx, target_mask, prob.undir, prob.in_arcs, criterion=criterion, y_local_idx=y_local_idx
    )
    if init_blocking == 0:
        is_zero_effect = target in _dag_descendants(pdag.parents, interest)
        return RankingResult(
            ranking=[(0, [])],
            optimal_height=0,
            h_mean_ranking=0.0,
            optimal_tree=ScenarioTreeNode(None) if build_optimal_tree else None,
            avg_depth_optimal_tree=0.0,
            states_explored=1,
            cache_hits=0,
            cutoffs=0,
            comp_nodes=k,
            comp_edges=prob.num_edges,
            resolution="zero_effect" if is_zero_effect else "adjustment",
        )

    # Transposition table: out_arcs -> [lo, hi, best_edge_local]
    memo: Dict[Tuple[int, ...], List] = {}
    stats = [0, 0, 0]  # [states_explored, cache_hits, cutoffs]

    def solve(
        undir: Tuple[int, ...],
        out_arcs: Tuple[int, ...],
        in_arcs: Tuple[int, ...],
        budget: int,
    ) -> int:
        """Exact minimax height with alpha-beta budget and transposition table.

        Contract:
        - If h*(state) <= budget: returns exact h*(state).
        - If h*(state) > budget: returns a proven lower bound > budget.
        """
        entry = memo.get(out_arcs)
        if entry is not None:
            lo, hi, _ = entry
            if lo == hi:
                stats[1] += 1
                return lo
            if lo > budget:
                stats[1] += 1
                return lo
            if hi < budget:
                budget = hi

        stats[0] += 1
        blocking = _blocking_neighbors_of_x(
            x_idx, target_mask, undir, in_arcs, criterion=criterion, y_local_idx=y_local_idx
        )
        if blocking == 0:
            memo[out_arcs] = [0, 0, None]
            return 0

        d = bin(blocking).count("1")
        if d == 1:
            v = blocking.bit_length() - 1
            best_e = (x_idx, v) if x_idx < v else (v, x_idx)
            memo[out_arcs] = [1, 1, best_e]
            return 1

        if budget <= 0:
            if entry is None:
                memo[out_arcs] = [1, d, None]
            else:
                if entry[0] < 1:
                    entry[0] = 1
                if entry[1] > d:
                    entry[1] = d
            stats[2] += 1
            return 1

        cand_edges = _undirected_component_edges(x_idx, undir)
        if not cand_edges:
            memo[out_arcs] = [0, 0, None]
            return 0

        # Precompute 1-step Meek transitions for move ordering & immediate h==1 detection
        transitions = []
        for u, v in cand_edges:
            u1, o1, i1 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4)
            u2, o2, i2 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4)

            b1 = _blocking_neighbors_of_x(
                x_idx, target_mask, u1, i1, criterion=criterion, y_local_idx=y_local_idx
            )
            b2 = _blocking_neighbors_of_x(
                x_idx, target_mask, u2, i2, criterion=criterion, y_local_idx=y_local_idx
            )
            if b1 == 0 and b2 == 0:
                # Immediate optimal height 1!
                memo[out_arcs] = [1, 1, (u, v)]
                return 1

            # Priority: blocking edges incident to X first, then smallest max remaining blocking / edges
            c1 = bin(b1).count("1")
            c2 = bin(b2).count("1")
            e1 = _count_undir_edges(u1)
            e2 = _count_undir_edges(u2)
            is_blocking_x = (
                0
                if (
                    (u == x_idx and (blocking & (1 << v)))
                    or (v == x_idx and (blocking & (1 << u)))
                )
                else 1
            )
            # Put harder branch first (more blocking neighbors, then more undirected edges)
            if (c1, e1) >= (c2, e2):
                first = (u1, o1, i1, b1)
                second = (u2, o2, i2, b2)
            else:
                first = (u2, o2, i2, b2)
                second = (u1, o1, i1, b1)

            score = (is_blocking_x, max(c1, c2), max(e1, e2), min(e1, e2))
            transitions.append((score, (u, v), first, second))

        # No single edge resolves both branches => h*(state) >= 2
        if budget < 2:
            lo_prev = entry[0] if entry is not None else 0
            hi_prev = entry[1] if entry is not None else d
            lo_final = max(lo_prev, 2)
            hi_final = min(hi_prev, d)
            # If lo_final == hi_final == d, any blocking edge incident to X is optimal!
            fallback_edge = entry[2] if entry is not None else None
            if lo_final == hi_final == d and fallback_edge is None:
                v0 = (blocking & -blocking).bit_length() - 1
                fallback_edge = (x_idx, v0) if x_idx < v0 else (v0, x_idx)
            memo[out_arcs] = [lo_final, hi_final, fallback_edge]
            stats[2] += 1
            return 2

        transitions.sort(key=lambda t: t[0])

        best_h = min(d, entry[1]) if entry is not None else d
        best_edge = entry[2] if entry is not None else None
        # Keep track of whether we actually evaluated an edge achieving best_h
        found_exact_candidate = False

        for _, edge, first, second in transitions:
            # If we already have a candidate with height best_h <= budget, we only
            # need strictly better edges (h <= best_h - 1 => child <= best_h - 2).
            # Otherwise we want any edge with h <= min(budget, best_h) => child <= min(budget, best_h) - 1.
            limit = (best_h - 2) if found_exact_candidate else (min(budget, best_h) - 1)
            if limit < 1:
                # We already checked all edges for h==1 above, so every edge has h >= 2
                break

            u1, o1, i1, b1 = first
            h1 = 0 if b1 == 0 else solve(u1, o1, i1, limit)
            if h1 > limit:
                stats[2] += 1
                continue

            u2, o2, i2, b2 = second
            h2 = 0 if b2 == 0 else solve(u2, o2, i2, limit)
            if h2 > limit:
                stats[2] += 1
                continue

            h = (h1 if h1 >= h2 else h2) + 1
            if (not found_exact_candidate) or (h < best_h):
                best_h = h
                best_edge = edge
                found_exact_candidate = True
                if best_h == 2:
                    # We already proved h* >= 2 (no h==1 edge exists), so 2 is globally optimal!
                    break

        if found_exact_candidate and best_h <= budget:
            memo[out_arcs] = [best_h, best_h, best_edge]
            return best_h

        # No edge achieved <= budget => proven lower bound is budget + 1
        lo_new = budget + 1
        hi_prev = entry[1] if entry is not None else d
        lo_prev = entry[0] if entry is not None else 0
        lo_final = max(lo_prev, lo_new)
        hi_final = min(hi_prev, best_h)
        if lo_final == hi_final == d and best_edge is None:
            v0 = (blocking & -blocking).bit_length() - 1
            best_edge = (x_idx, v0) if x_idx < v0 else (v0, x_idx)
        memo[out_arcs] = [lo_final, hi_final, best_edge]
        return lo_new

    # Root level: evaluate the EXACT worst-case height for EVERY candidate edge
    root_edges = _undirected_component_edges(x_idx, prob.undir)
    # Order root edges so easy/good edges populate the transposition table early
    root_transitions = []
    for u, v in root_edges:
        u1, o1, i1 = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, u, v, use_r4)
        u2, o2, i2 = orient_and_propagate(k, adj_all, prob.undir, prob.out_arcs, prob.in_arcs, v, u, use_r4)
        e1 = _count_undir_edges(u1)
        e2 = _count_undir_edges(u2)
        root_transitions.append((max(e1, e2), (u, v), (u1, o1, i1), (u2, o2, i2)))
    root_transitions.sort(key=lambda t: t[0])

    by_height: Dict[int, List[Tuple[int, int]]] = {}
    root_best_key = (INF, INF)
    root_best_h = INF
    root_best_edge_local: Optional[Tuple[int, int]] = None

    for _, (u, v), s1, s2 in root_transitions:
        h1 = solve(s1[0], s1[1], s1[2], INF)
        h2 = solve(s2[0], s2[1], s2[2], INF)
        h = max(h1, h2) + 1
        orig_u, orig_v = orig_nodes[u], orig_nodes[v]
        orig_edge = (orig_u, orig_v) if orig_u < orig_v else (orig_v, orig_u)
        by_height.setdefault(h, []).append(orig_edge)
        # Break minimax ties by smaller h1 + h2 (better average-case depth)
        key = (h, h1 + h2)
        if key < root_best_key:
            root_best_key = key
            root_best_h = h
            root_best_edge_local = (u, v)

    ranking = [(h, sorted(edges)) for h, edges in sorted(by_height.items())]
    all_heights = [h for h, edges in ranking for _ in edges]
    h_mean_ranking = sum(all_heights) / len(all_heights) if all_heights else 0.0
    memo[prob.out_arcs] = [root_best_h, root_best_h, root_best_edge_local]

    # Reconstruct one optimal scenario tree on demand
    opt_tree: Optional[ScenarioTreeNode] = None
    avg_depth = 0.0
    if build_optimal_tree and root_best_edge_local is not None:
        def build_tree(
            undir: Tuple[int, ...],
            out_arcs: Tuple[int, ...],
            in_arcs: Tuple[int, ...],
        ) -> ScenarioTreeNode:
            """Reconstruct one minimax-optimal ScenarioTreeNode recursively from `memo`."""
            blocking = _blocking_neighbors_of_x(
                x_idx, target_mask, undir, in_arcs, criterion=criterion, y_local_idx=y_local_idx
            )
            if blocking == 0:
                return ScenarioTreeNode(None)
            entry = memo.get(out_arcs)
            if entry is None or entry[0] != entry[1] or entry[2] is None:
                # Clear stale/edge-less cache entry and solve with unbounded budget
                memo.pop(out_arcs, None)
                solve(undir, out_arcs, in_arcs, INF)
                entry = memo[out_arcs]
            u, v = entry[2]
            orig_u, orig_v = orig_nodes[u], orig_nodes[v]
            if orig_u < orig_v:
                orig_edge = (orig_u, orig_v)
                src_l, dst_l = u, v
            else:
                orig_edge = (orig_v, orig_u)
                src_l, dst_l = v, u
            u1, o1, i1 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, src_l, dst_l, use_r4)
            u2, o2, i2 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, dst_l, src_l, use_r4)
            return ScenarioTreeNode(
                edge=orig_edge,
                left=build_tree(u1, o1, i1),
                right=build_tree(u2, o2, i2),
            )

        opt_tree = build_tree(prob.undir, prob.out_arcs, prob.in_arcs)
        avg_depth = opt_tree.average_depth()

    return RankingResult(
        ranking=ranking,
        optimal_height=root_best_h,
        h_mean_ranking=h_mean_ranking,
        optimal_tree=opt_tree,
        avg_depth_optimal_tree=avg_depth,
        states_explored=stats[0],
        cache_hits=stats[1],
        cutoffs=stats[2],
        comp_nodes=k,
        comp_edges=prob.num_edges,
    )


def rank_edges_greedy(
    pdag: SimplePDAG,
    interest: int,
    target: int,
    use_r4: bool = True,
    criterion: str = "ecai2024",
    validate_input: bool = True,
) -> Tuple[int, float]:
    """One-step Meek lookahead greedy heuristic (no backtracking).

    Choosing the next question is polynomial in |T_C(X)|, but evaluating the
    full scenario tree over both branches can still explore exponentially many
    states (e.g., 2^(k-1) - 1 non-leaf states on a clique K_k).
    Returns (worst_case_depth, average_depth) of the resulting greedy scenario tree.
    """
    if criterion not in VALID_CRITERIA:
        raise ValueError(f"Unknown criterion: {criterion!r}. Expected one of {VALID_CRITERIA}.")
    if criterion != "ecai2024" and not use_r4:
        raise ValueError(f"criterion={criterion!r} requires use_r4=True")
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")
    if validate_input:
        check_meek_closed(pdag, use_r4=use_r4)

    prob = extract_local_problem(pdag, interest, target)
    if prob.y_is_parent_of_x:
        return 0, 0.0
    k = prob.num_nodes
    x_idx = prob.x_idx
    y_local_idx = prob.y_local_idx
    target_mask = prob.target_mask
    adj_all = prob.adj_all

    memo: Dict[Tuple[int, ...], Tuple[int, float]] = {}

    def greedy_eval(
        undir: Tuple[int, ...],
        out_arcs: Tuple[int, ...],
        in_arcs: Tuple[int, ...],
    ) -> Tuple[int, float]:
        """Recursively evaluate worst-case and average depth of the greedy policy from `out_arcs`."""
        cached = memo.get(out_arcs)
        if cached is not None:
            return cached

        blocking = _blocking_neighbors_of_x(
            x_idx, target_mask, undir, in_arcs, criterion=criterion, y_local_idx=y_local_idx
        )
        if blocking == 0:
            memo[out_arcs] = (0, 0.0)
            return 0, 0.0
        if bin(blocking).count("1") == 1:
            memo[out_arcs] = (1, 1.0)
            return 1, 1.0

        cand_edges = _undirected_component_edges(x_idx, undir)
        best_score = None
        best_pair = None
        for u, v in cand_edges:
            u1, o1, i1 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, u, v, use_r4)
            u2, o2, i2 = orient_and_propagate(k, adj_all, undir, out_arcs, in_arcs, v, u, use_r4)
            c1 = bin(
                _blocking_neighbors_of_x(
                    x_idx, target_mask, u1, i1, criterion=criterion, y_local_idx=y_local_idx
                )
            ).count("1")
            c2 = bin(
                _blocking_neighbors_of_x(
                    x_idx, target_mask, u2, i2, criterion=criterion, y_local_idx=y_local_idx
                )
            ).count("1")
            e1 = _count_undir_edges(u1)
            e2 = _count_undir_edges(u2)
            score = (max(c1, c2), min(c1, c2), max(e1, e2), min(e1, e2))
            if best_score is None or score < best_score:
                best_score = score
                best_pair = ((u1, o1, i1), (u2, o2, i2))

        (u1, o1, i1), (u2, o2, i2) = best_pair
        w1, a1 = greedy_eval(u1, o1, i1)
        w2, a2 = greedy_eval(u2, o2, i2)
        res = (1 + max(w1, w2), 1.0 + 0.5 * (a1 + a2))
        memo[out_arcs] = res
        return res

    return greedy_eval(prob.undir, prob.out_arcs, prob.in_arcs)
