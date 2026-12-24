"""Graph generation, DAG -> CPDAG conversion, Generalized Backdoor, and local reduction.

Key design choices:
- Works directly on lightweight DAG/PDAG structures (no CPT allocation), enabling
  fast scaling to 500–1000+ nodes.
- Provides both pyAgrum interop (accepting gum.PDAG / gum.MixedGraph / gum.BayesNet)
  and fast pure-Python graph conversion for large graphs.
"""

from collections import deque
from dataclasses import dataclass
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyAgrum as gum


@dataclass(frozen=True)
class SimplePDAG:
    """Lightweight adjacency-set representation of a PDAG / CPDAG."""

    nodes: Tuple[int, ...]
    parents: Dict[int, Set[int]]
    children: Dict[int, Set[int]]
    neighbors: Dict[int, Set[int]]

    @property
    def num_edges(self) -> int:
        """Number of undirected edges in the PDAG."""
        return sum(len(v) for v in self.neighbors.values()) // 2

    @property
    def num_arcs(self) -> int:
        """Number of directed arcs in the PDAG."""
        return sum(len(v) for v in self.children.values())

    def edges(self) -> List[Tuple[int, int]]:
        """Return all undirected edges as canonical `(u, v)` pairs with `u < v`."""
        res = []
        for u, nbrs in self.neighbors.items():
            for v in nbrs:
                if u < v:
                    res.append((u, v))
        return res

    def to_pyagrum_mixed(self) -> gum.MixedGraph:
        """Convert this SimplePDAG to a `pyAgrum.MixedGraph`."""
        mg = gum.MixedGraph()
        for u in self.nodes:
            mg.addNodeWithId(u)
        for u, chs in self.children.items():
            for v in chs:
                mg.addArc(u, v)
        for u, v in self.edges():
            mg.addEdge(u, v)
        return mg

    @classmethod
    def from_pyagrum(cls, graph: Any) -> "SimplePDAG":
        """Build a SimplePDAG from a `pyAgrum.PDAG` or `pyAgrum.MixedGraph`."""
        nodes = tuple(sorted(graph.nodes()))
        parents = {u: set(graph.parents(u)) for u in nodes}
        children = {u: set(graph.children(u)) for u in nodes}
        neighbors = {u: set(graph.neighbours(u)) for u in nodes}
        return cls(nodes=nodes, parents=parents, children=children, neighbors=neighbors)


@dataclass(frozen=True)
class LocalSubgraphProblem:
    """Induced chain component H = C[T_C(X)] and precomputed exit targets S_Y.

    By Proposition 1 and Theorem 6 (ECAI 2024), resolving possible descendancy
    from X to Y in C_X is strictly equivalent to resolving reachability from
    x_idx to target_mask in H_{x_idx} under Meek propagation on H alone.
    """

    orig_nodes: Tuple[int, ...]        # local index -> original node ID
    node_to_local: Dict[int, int]      # original node ID -> local index
    x_idx: int                         # local index of X (always 0 if X in comp)
    y_local_idx: Optional[int]         # local index of Y if Y in T_C(X), else None
    target_mask: int                   # bitmask of exit nodes S_Y in H
    adj_all: Tuple[int, ...]           # skeleton adjacency bitmasks in H
    undir: Tuple[int, ...]             # initial undirected bitmasks in H
    out_arcs: Tuple[int, ...]          # initial directed outgoing bitmasks in H
    in_arcs: Tuple[int, ...]           # initial directed incoming bitmasks in H
    y_is_parent_of_x: bool             # Condition (1) of Theorem 1

    @property
    def num_nodes(self) -> int:
        """Number of nodes in the chain component T_C(X)."""
        return len(self.orig_nodes)

    @property
    def num_edges(self) -> int:
        """Number of initial undirected edges inside T_C(X)."""
        return sum(bin(m).count("1") for m in self.undir) // 2


def generate_random_dag(
    n_nodes: int,
    arc_ratio: float,
    rng: random.Random,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Generate a random DAG with n_nodes and ~round(n_nodes * arc_ratio) arcs.

    Uses a random topological ordering so there are no cycles and no CPT overhead,
    allowing effortless generation of graphs with 1000+ nodes.
    """
    order = list(range(n_nodes))
    rng.shuffle(order)
    max_arcs = n_nodes * (n_nodes - 1) // 2
    target_arcs = min(max_arcs, int(round(n_nodes * arc_ratio)))

    arcs_set: Set[Tuple[int, int]] = set()
    # Sample pairs (i < j) uniformly in the topological order
    if target_arcs < max_arcs // 2:
        while len(arcs_set) < target_arcs:
            i = rng.randrange(n_nodes)
            j = rng.randrange(n_nodes)
            if i == j:
                continue
            if i > j:
                i, j = j, i
            arcs_set.add((order[i], order[j]))
    else:
        all_pairs = [(order[i], order[j]) for i in range(n_nodes) for j in range(i + 1, n_nodes)]
        arcs_set = set(rng.sample(all_pairs, target_arcs))

    return list(range(n_nodes)), list(arcs_set)


def generate_scale_free_dag(
    n_nodes: int,
    m_attach: int,
    rng: random.Random,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Generate a Barabasi-Albert scale-free DAG (realistic hub topology).

    Each new node attaches to m_attach existing nodes preferentially by degree,
    and edges are oriented according to a random global topological order so
    hubs can act as both sources and sinks.
    """
    if n_nodes < 0:
        raise ValueError(f"n_nodes must be non-negative, got {n_nodes}")
    if n_nodes <= 1:
        return list(range(n_nodes)), []

    m_attach = max(1, min(m_attach, n_nodes - 1))
    # Build undirected BA skeleton
    adj: List[Set[int]] = [set() for _ in range(n_nodes)]
    # Start with a small clique of size m_attach + 1
    repeated_nodes: List[int] = []
    for u in range(m_attach + 1):
        for v in range(u + 1, m_attach + 1):
            adj[u].add(v)
            adj[v].add(u)
            repeated_nodes.append(u)
            repeated_nodes.append(v)

    for new_node in range(m_attach + 1, n_nodes):
        targets: Set[int] = set()
        while len(targets) < m_attach:
            targets.add(rng.choice(repeated_nodes))
        for t in targets:
            adj[new_node].add(t)
            adj[t].add(new_node)
            repeated_nodes.append(new_node)
            repeated_nodes.append(t)

    # Orient via random permutation (gives both hubs with high out-degree and hubs with high in-degree)
    order = list(range(n_nodes))
    rng.shuffle(order)
    rank = {node: pos for pos, node in enumerate(order)}
    arcs: List[Tuple[int, int]] = []
    for u in range(n_nodes):
        for v in adj[u]:
            if u < v:
                if rank[u] < rank[v]:
                    arcs.append((u, v))
                else:
                    arcs.append((v, u))

    return list(range(n_nodes)), arcs


def cpdag_from_dag(
    nodes: Sequence[int],
    arcs: Sequence[Tuple[int, int]],
) -> SimplePDAG:
    """Compute the exact CPDAG (Essential Graph) of a DAG without building CPTs.

    Algorithm (Meek 1995):
    1. Identify all v-structures (immoralities): u -> w <- v with u not adjacent to v.
    2. Keep arcs participating in at least one v-structure directed; make all
       other edges undirected.
    3. Propagate Meek rules R1, R2, R3 to closure (which is proven sound and
       complete for reconstructing the CPDAG of a DAG).
    """
    parents_dag: Dict[int, Set[int]] = {u: set() for u in nodes}
    adj_all: Dict[int, Set[int]] = {u: set() for u in nodes}
    for u, v in arcs:
        parents_dag[v].add(u)
        adj_all[u].add(v)
        adj_all[v].add(u)

    directed: Set[Tuple[int, int]] = set()
    # Step 1: immoralities
    for w in nodes:
        pa = list(parents_dag[w])
        m = len(pa)
        for i in range(m):
            u = pa[i]
            adj_u = adj_all[u]
            for j in range(i + 1, m):
                v = pa[j]
                if v not in adj_u:
                    directed.add((u, w))
                    directed.add((v, w))

    parents: Dict[int, Set[int]] = {u: set() for u in nodes}
    children: Dict[int, Set[int]] = {u: set() for u in nodes}
    neighbors: Dict[int, Set[int]] = {u: set() for u in nodes}
    undir_edges: Set[Tuple[int, int]] = set()

    for u, v in arcs:
        if (u, v) in directed:
            children[u].add(v)
            parents[v].add(u)
        else:
            neighbors[u].add(v)
            neighbors[v].add(u)
            undir_edges.add((u, v) if u < v else (v, u))

    # Step 2: Meek R1–R3 to closure via a dirty-edge queue.
    # Any newly oriented arc (src -> dst) can only newly trigger R1, R2, or R3
    # on undirected edges incident to src or dst.
    in_queue: Set[Tuple[int, int]] = set()
    queue_edges: deque = deque()

    def enqueue_incident(node: int) -> None:
        """Push all undirected edges incident to `node` onto the dirty queue."""
        for nb in neighbors[node]:
            key = (node, nb) if node < nb else (nb, node)
            if key in undir_edges and key not in in_queue:
                in_queue.add(key)
                queue_edges.append(key)

    for u, v in directed:
        enqueue_incident(u)
        enqueue_incident(v)

    while queue_edges:
        u, v = queue_edges.popleft()
        in_queue.discard((u, v))
        if (u, v) not in undir_edges:
            continue

        # Check u -> v
        orient_dir = None
        # R1: w -> u, w not adj v
        for w in parents[u]:
            if w not in adj_all[v]:
                orient_dir = (u, v)
                break
        # R2: u -> w -> v
        if orient_dir is None and (children[u] & parents[v]):
            orient_dir = (u, v)
        # R3: u - w1, u - w2, w1 -> v, w2 -> v, w1 not adj w2
        if orient_dir is None:
            cands = neighbors[u] & parents[v]
            if len(cands) >= 2:
                c_list = list(cands)
                for i in range(len(c_list)):
                    w1 = c_list[i]
                    adj_w1 = adj_all[w1]
                    for j in range(i + 1, len(c_list)):
                        if c_list[j] not in adj_w1:
                            orient_dir = (u, v)
                            break
                    if orient_dir is not None:
                        break

        # Check v -> u
        if orient_dir is None:
            for w in parents[v]:
                if w not in adj_all[u]:
                    orient_dir = (v, u)
                    break
            if orient_dir is None and (children[v] & parents[u]):
                orient_dir = (v, u)
            if orient_dir is None:
                cands = neighbors[v] & parents[u]
                if len(cands) >= 2:
                    c_list = list(cands)
                    for i in range(len(c_list)):
                        w1 = c_list[i]
                        adj_w1 = adj_all[w1]
                        for j in range(i + 1, len(c_list)):
                            if c_list[j] not in adj_w1:
                                orient_dir = (v, u)
                                break
                        if orient_dir is not None:
                            break

        if orient_dir is not None:
            src, dst = orient_dir
            undir_edges.remove((u, v))
            neighbors[src].discard(dst)
            neighbors[dst].discard(src)
            children[src].add(dst)
            parents[dst].add(src)
            enqueue_incident(src)
            enqueue_incident(dst)

    return SimplePDAG(
        nodes=tuple(nodes),
        parents=parents,
        children=children,
        neighbors=neighbors,
    )


def has_possibly_directed_path(
    pdag: SimplePDAG,
    src: int,
    dst: int,
    ignore_out_arcs_of_src: bool = False,
) -> bool:
    """Return True iff dst is reachable from src via a possibly directed path."""
    if src == dst:
        return True
    visited = {src}
    first_step = pdag.neighbors[src] if ignore_out_arcs_of_src else (pdag.neighbors[src] | pdag.children[src])
    queue = deque()
    for nxt in first_step:
        if nxt == dst:
            return True
        if nxt not in visited:
            visited.add(nxt)
            queue.append(nxt)
    while queue:
        u = queue.popleft()
        for nxt in pdag.children[u]:
            if nxt == dst:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        for nxt in pdag.neighbors[u]:
            if nxt == dst:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def backdoor_generalized(pdag: SimplePDAG, interest: int, target: int) -> Tuple[bool, str]:
    """Check Theorem 1 (Generalized Backdoor Criterion for CPDAGs)."""
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")
    if target in pdag.parents[interest]:
        return False, "Target is a parent of variable of interest"
    if has_possibly_directed_path(pdag, interest, target, ignore_out_arcs_of_src=True):
        return False, "Target is a possible descendant of variable of interest"
    return True, ""


def check_meek_closed(pdag: SimplePDAG, use_r4: bool = True) -> None:
    """Raise ValueError if `pdag` is not closed under Meek's orientation rules.

    Runs in O(|E_undir| * d_max) using adjacency sets (linear in graph size on
    sparse graphs) and stops on the first edge where R1–R4 (or R1–R3 when
    use_r4=False) can fire.
    """
    parents = pdag.parents
    children = pdag.children
    neighbors = pdag.neighbors

    def is_adj(a: int, b: int) -> bool:
        """Return True iff `a` and `b` share any directed or undirected link."""
        return b in neighbors[a] or b in parents[a] or b in children[a]

    for u, nbrs_u in neighbors.items():
        for v in nbrs_u:
            if v <= u:
                continue
            for a, b in ((u, v), (v, u)):
                # R1: exists w -> a with w not adjacent to b
                for w in parents[a]:
                    if not is_adj(w, b):
                        raise ValueError(
                            f"Input PDAG is not Meek-closed (R1 triggers {a}->{b} via {w}->{a}); propagate it first."
                        )
                # R2: exists w with a -> w -> b
                if children[a] & parents[b]:
                    raise ValueError(
                        f"Input PDAG is not Meek-closed (R2 triggers {a}->{b}); propagate it first."
                    )
                # R3: exists non-adjacent w1, w2 with a-w1, a-w2, w1->b, w2->b
                cands = neighbors[a] & parents[b]
                if len(cands) >= 2:
                    c_list = list(cands)
                    for i in range(len(c_list)):
                        w1 = c_list[i]
                        for j in range(i + 1, len(c_list)):
                            if not is_adj(w1, c_list[j]):
                                raise ValueError(
                                    f"Input PDAG is not Meek-closed (R3 triggers {a}->{b}); propagate it first."
                                )
                # R4: exists w2 with a-w2, w2->b and w1->w2 with w1 adj a, w1 not adj b
                if use_r4 and cands:
                    for w2 in cands:
                        for w1 in parents[w2]:
                            if w1 != b and is_adj(w1, a) and not is_adj(w1, b):
                                raise ValueError(
                                    f"Input PDAG is not Meek-closed (R4 triggers {a}->{b} via {w1}->{w2}->{b}); propagate it first."
                                )


def _dag_descendants(children: Dict[int, Set[int]], start: int) -> Set[int]:
    """Return all proper descendants of `start` following the `children` adjacency map."""
    visited: Set[int] = set()
    queue = deque(children[start])
    while queue:
        u = queue.popleft()
        if u not in visited:
            visited.add(u)
            queue.extend(children[u])
    return visited


def has_pyagrum_backdoor(
    nodes: Sequence[int],
    parents: Dict[int, Set[int]],
    children: Dict[int, Set[int]],
    cause: int,
    effect: int,
    desc_cause: Optional[Set[int]] = None,
) -> bool:
    """Exact pure-Python equivalent of `pyAgrum.causal.CausalModel(bn).backDoor(cause, effect) is not None`.

    Mirrors `pyAgrum.causal._CausalModel.backdoor_generator` (without building CPTs
    or enumerating subsets):
    1. Requires `parents[cause]` non-empty and `effect` not a parent of `cause`.
    2. Reduces the DAG to ancestors of `{cause, effect}` (removing barren nodes).
    3. Removes dangling root chains (`_filaires(..., inf=False)`).
    4. Removes descendants of `cause` and keeps only undirected connected components
       intersecting `{cause, effect}`.
    5. In any DAG without latent confounders, a non-empty backdoor set exists iff
       at least one candidate node remains outside `desc(cause) | {cause, effect}`.
    """
    if not parents[cause] or effect in parents[cause]:
        return False

    interest = {cause, effect}

    # Step 1: Ancestral subgraph (remove barren nodes w.r.t. {cause, effect})
    keep: Set[int] = set(interest)
    q = deque(interest)
    while q:
        u = q.popleft()
        for p in parents[u]:
            if p not in keep:
                keep.add(p)
                q.append(p)

    g_parents = {u: parents[u] & keep for u in keep}
    g_children = {u: children[u] & keep for u in keep}

    # Step 2: Remove dangling root chains (_filaires with inf=False)
    removed_filaires: Set[int] = set()
    for x in keep:
        if x not in interest and not (g_parents[x] - removed_filaires) and len(g_children[x]) == 1:
            a = x
            while True:
                removed_filaires.add(a)
                a = next(iter(g_children[a]))
                if len(g_children[a]) != 1 or (g_parents[a] - removed_filaires) or a in interest:
                    break

    g_nodes = keep - removed_filaires
    if cause not in g_nodes or effect not in g_nodes:
        return False

    # Step 3: Remove descendants of cause in GG and keep components intersecting {cause, effect}
    if desc_cause is None:
        desc_cause = _dag_descendants(children, cause)
    gg_nodes = g_nodes - desc_cause

    # Find all nodes in gg_nodes connected (undirected in G) to interest & gg_nodes
    seeds = interest & gg_nodes
    visited: Set[int] = set(seeds)
    q = deque(seeds)
    while q:
        u = q.popleft()
        for nbr in g_parents[u]:
            if nbr in gg_nodes and nbr not in visited:
                visited.add(nbr)
                q.append(nbr)
        for nbr in g_children[u]:
            if nbr in gg_nodes and nbr not in visited:
                visited.add(nbr)
                q.append(nbr)

    # Nodes remaining in G outside desc(cause) | {cause, effect} are exactly visited - interest
    return bool(visited - interest)


def find_var_and_target(
    nodes: Sequence[int],
    arcs: Sequence[Tuple[int, int]],
    cpdag: SimplePDAG,
    rng: Optional[random.Random] = None,
    require_unidentifiable: bool = True,
    mode: str = "main_py",
) -> Tuple[int, int]:
    """Select a single query pair (X, Y) for a graph (one shot per graph).

    Modes:
    - "main_py": Reproduces `main.py`'s `findVarandTarget` logic:
      scans nodes in sorted order, picks the FIRST pair (X, Y) such that
      `len(desc(X)) > 1`, `pa(X) != empty`, `Y in desc(X) \\ ch(X)` (sorted for
      determinism; `main.py` iterated an unsorted set), and
      `has_pyagrum_backdoor(X, Y)` holds. If `require_unidentifiable=True` and
      that single pair is already identifiable (or `Y in pa(X)`), returns
      `(-1, -1)` so the caller discards the graph and draws a new one.
    - "paper_random": Faithfully reproduces Section 5 of ECAI 2024:
      draws ONE distinct pair (X, Y) uniformly at random from the graph. If
      `require_unidentifiable=True` and that pair is already identifiable (or
      `Y in pa(X)`), returns `(-1, -1)` so the caller ignores the graph.
    """
    if mode == "paper_random":
        node_list = list(nodes)
        if len(node_list) < 2:
            return -1, -1
        if rng is None:
            rng = random.Random(0)
        x, y = rng.sample(node_list, 2)
        if not require_unidentifiable:
            return x, y
        if y in cpdag.parents[x]:
            return -1, -1
        ok, _ = backdoor_generalized(cpdag, x, y)
        return (x, y) if not ok else (-1, -1)

    if mode != "main_py":
        raise ValueError(f"Unknown selection mode: {mode!r}")

    children: Dict[int, Set[int]] = {u: set() for u in nodes}
    parents: Dict[int, Set[int]] = {u: set() for u in nodes}
    for u, v in arcs:
        children[u].add(v)
        parents[v].add(u)

    selected_x, selected_y = -1, -1
    for x in sorted(nodes):
        if not parents[x] or not children[x]:
            continue
        desc = _dag_descendants(children, x)
        if len(desc) <= 1:
            continue
        indirect_desc = sorted(desc - children[x])
        for y in indirect_desc:
            if has_pyagrum_backdoor(nodes, parents, children, x, y, desc_cause=desc):
                selected_x, selected_y = x, y
                break
        if selected_x != -1:
            break

    if selected_x == -1 or not require_unidentifiable:
        return selected_x, selected_y
    if selected_y in cpdag.parents[selected_x]:
        return -1, -1
    ok, _ = backdoor_generalized(cpdag, selected_x, selected_y)
    return (selected_x, selected_y) if not ok else (-1, -1)


def extract_local_problem(
    pdag: SimplePDAG,
    interest: int,
    target: int,
) -> LocalSubgraphProblem:
    """Extract the induced chain component H = C[T_C(X)] and precompute S_Y.

    Precondition: `pdag` must be Meek-closed (a CPDAG or MPDAG) so that by
    Lemma 3 / Proposition 1 no directed arc outside T_C(X) can trigger Meek
    propagations inside T_C(X).

    S_Y is the set of nodes U in T_C(X) \\ {X} such that either U == Y, or U has
    a directed outgoing arc U -> W (with W outside T_C(X)) from which Y is
    reachable by a possibly directed path in C \\ T_C(X).
    """
    if interest == target:
        raise ValueError("interest and target must be distinct nodes")

    # 1. Undirected connected component of X: T_C(X)
    comp_set: Set[int] = {interest}
    queue = deque([interest])
    while queue:
        u = queue.popleft()
        for v in pdag.neighbors[u]:
            if v not in comp_set:
                comp_set.add(v)
                queue.append(v)

    # Put interest at local index 0, rest sorted for determinism
    other_nodes = sorted(comp_set - {interest})
    orig_nodes = (interest,) + tuple(other_nodes)
    node_to_local = {orig: idx for idx, orig in enumerate(orig_nodes)}
    k = len(orig_nodes)

    # 2. Compute backward reachability to Y outside T_C(X)
    # Any node W outside T_C(X) that can reach Y via a possibly directed path
    # without entering T_C(X) (remember: no partially directed cycle can leave
    # and re-enter T_C(X) in a CPDAG/chain graph!).
    can_reach_y_outside: Set[int] = set()
    if target not in comp_set:
        can_reach_y_outside.add(target)
        bqueue = deque([target])
        while bqueue:
            u = bqueue.popleft()
            for p in pdag.parents[u]:
                if p not in comp_set and p not in can_reach_y_outside:
                    can_reach_y_outside.add(p)
                    bqueue.append(p)
            for nb in pdag.neighbors[u]:
                if nb not in comp_set and nb not in can_reach_y_outside:
                    can_reach_y_outside.add(nb)
                    bqueue.append(nb)

    # 3. Build S_Y bitmask inside T_C(X) \ {X}
    target_mask = 0
    for idx, orig_u in enumerate(orig_nodes):
        if idx == 0:
            continue
        if orig_u == target:
            target_mask |= 1 << idx
        else:
            # Check outgoing arcs from orig_u to nodes outside comp_set that reach Y
            for ch in pdag.children[orig_u]:
                if ch in can_reach_y_outside:
                    target_mask |= 1 << idx
                    break

    # 4. Build bitmask adjacency for induced subgraph H = C[T_C(X)]
    undir = [0] * k
    out_arcs = [0] * k
    in_arcs = [0] * k
    adj_all = [0] * k

    for idx_u, orig_u in enumerate(orig_nodes):
        for orig_v in pdag.neighbors[orig_u]:
            idx_v = node_to_local.get(orig_v)
            if idx_v is not None:
                bit_v = 1 << idx_v
                undir[idx_u] |= bit_v
                adj_all[idx_u] |= bit_v
        for orig_v in pdag.children[orig_u]:
            idx_v = node_to_local.get(orig_v)
            if idx_v is not None:
                bit_v = 1 << idx_v
                out_arcs[idx_u] |= bit_v
                in_arcs[idx_v] |= 1 << idx_u
                adj_all[idx_u] |= bit_v
                adj_all[idx_v] |= 1 << idx_u

    return LocalSubgraphProblem(
        orig_nodes=orig_nodes,
        node_to_local=node_to_local,
        x_idx=0,
        y_local_idx=node_to_local.get(target),
        target_mask=target_mask,
        adj_all=tuple(adj_all),
        undir=tuple(undir),
        out_arcs=tuple(out_arcs),
        in_arcs=tuple(in_arcs),
        y_is_parent_of_x=(target in pdag.parents[interest]),
    )
