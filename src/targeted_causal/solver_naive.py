"""Reference naive implementation reproducing main.py (ECAI 2024) with pyAgrum.

Used as a runtime baseline. Note: pyAgrum 1.13's `MeekRules.propagate()` omits
the undirected case of R4 AND applies R3 without checking non-adjacency of
parents, so outputs can diverge from exact R1–R3 on dense components containing
K4 or on MPDAG inputs. Do not use as an exact oracle on MPDAGs or dense graphs.
Fixes only the lvl==0 bug (returns +inf instead of 0 when max_depth is exceeded).
"""

import itertools
from typing import Any, Dict, List, Optional, Tuple

import pyAgrum as gum

INF = 10**9


def _pdag_to_comp(pdag: Any) -> gum.MixedGraph:
    """Build an undirected-only MixedGraph keeping only the undirected edges of `pdag`."""
    mg = gum.MixedGraph()
    for node in pdag.nodes():
        mg.addNodeWithId(node)
    for edge in pdag.edges():
        mg.addEdge(edge[0], edge[1])
    return mg


def _find_comp_of(components: Dict[Any, Any], value: int) -> Optional[List[int]]:
    """Return the connected component containing node `value`, or None if absent."""
    for comp in components.values():
        if value in comp:
            return list(comp)
    return None


def _edges_in_comp(graph_comp: gum.MixedGraph, nodes_comp: Optional[List[int]]) -> List[Tuple[int, int]]:
    """Return all undirected edges `(u, v)` (`u < v`) induced by `nodes_comp`."""
    edges = []
    if nodes_comp:
        for u, v in itertools.combinations(sorted(nodes_comp), 2):
            if graph_comp.existsEdge(u, v):
                edges.append((u, v))
    return edges


def _critere_pdag(mg: gum.MixedGraph, interest: int, target: int) -> bool:
    """Check Condition (2) of Theorem 1: `target not in possDesc(interest, G_X)`."""
    mg_out = gum.MixedGraph(mg)
    for child in mg.children(interest):
        mg_out.eraseArc(interest, child)
    return not mg_out.hasMixedOrientedPath(interest, target)


def rank_edges_naive(
    cpdag: Any,
    interest: int,
    target: int,
    max_depth: Optional[int] = None,
) -> List[Tuple[int, List[Tuple[int, int]]]]:
    """Exhaustive scenario tree construction matching Algorithm 1 / main.py (no DP or pruning)."""
    meekrules = gum.MeekRules()
    mg_init = gum.MixedGraph(cpdag)

    if _critere_pdag(mg_init, interest, target):
        return [(0, [])]

    def solve(mg: gum.MixedGraph, depth_left: Optional[int]) -> int:
        """Recursively compute the minimax worst-case number of questions from state `mg`."""
        if _critere_pdag(mg, interest, target):
            return 0
        if depth_left is not None and depth_left == 0:
            return INF

        graph_comp = _pdag_to_comp(mg)
        comp_interest = _find_comp_of(graph_comp.connectedComponents(), interest)
        edges_component = _edges_in_comp(graph_comp, comp_interest)
        if not edges_component:
            return 0

        best_h = INF
        next_depth = None if depth_left is None else depth_left - 1
        for u, v in edges_component:
            mg1 = gum.MixedGraph(mg)
            mg1.eraseEdge(u, v)
            mg1.addArc(u, v)
            mg1 = meekrules.propagate(mg1)
            h1 = solve(mg1, next_depth)

            mg2 = gum.MixedGraph(mg)
            mg2.eraseEdge(u, v)
            mg2.addArc(v, u)
            mg2 = meekrules.propagate(mg2)
            h2 = solve(mg2, next_depth)

            h = max(h1, h2) + 1
            if h < best_h:
                best_h = h
        return best_h

    graph_comp = _pdag_to_comp(mg_init)
    comp_interest = _find_comp_of(graph_comp.connectedComponents(), interest)
    edges_component = _edges_in_comp(graph_comp, comp_interest)

    by_height: Dict[int, List[Tuple[int, int]]] = {}
    next_depth = None if max_depth is None else max_depth - 1
    for u, v in edges_component:
        mg1 = gum.MixedGraph(mg_init)
        mg1.eraseEdge(u, v)
        mg1.addArc(u, v)
        mg1 = meekrules.propagate(mg1)
        h1 = solve(mg1, next_depth)

        mg2 = gum.MixedGraph(mg_init)
        mg2.eraseEdge(u, v)
        mg2.addArc(v, u)
        mg2 = meekrules.propagate(mg2)
        h2 = solve(mg2, next_depth)

        h = max(h1, h2) + 1
        by_height.setdefault(h, []).append((min(u, v), max(u, v)))

    return [(h, sorted(edges)) for h, edges in sorted(by_height.items())]
