"""Fast bitmask implementation of Meek's orientation rules (R1–R4).

Operates on compact integer bitmask adjacency representations of a small
partially directed graph H (typically the chain component T_C(X)).
"""

from typing import Tuple

StateKey = Tuple[Tuple[int, ...], ...]


def meek_propagate_bitmask(
    k: int,
    adj_all: Tuple[int, ...],
    undir_in: Tuple[int, ...],
    out_in: Tuple[int, ...],
    in_in: Tuple[int, ...],
    use_r4: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Apply Meek rules R1–R4 (or R1–R3 when use_r4=False) until fixed point.

    Args:
        k: Number of nodes in the subgraph (0..k-1).
        adj_all: Bitmask of all adjacent nodes (arcs + edges) for each node.
        undir_in: Bitmask of undirected neighbors for each node.
        out_in: Bitmask of outgoing arc targets (children) for each node.
        in_in: Bitmask of incoming arc sources (parents) for each node.
        use_r4: Whether to apply Meek Rule 4 in addition to R1–R3.
            Note: `use_r4=False` applies exact R1–R3. `pyAgrum 1.13`'s
            `MeekRules.propagate()` omits the undirected case of R4 AND applies
            R3 without checking non-adjacency of parents, so results can differ
            from `pyAgrum 1.13` whenever a component contains K4. `use_r4=True`
            is strictly complete for MPDAGs (Meek 1995).

    Returns:
        (undir, out_arcs, in_arcs) after propagation to closure.
    """
    undir = list(undir_in)
    out_arcs = list(out_in)
    in_arcs = list(in_in)

    changed = True
    while changed:
        changed = False
        for u in range(k):
            rem = undir[u]
            while rem:
                lsb = rem & -rem
                v = lsb.bit_length() - 1
                rem ^= lsb
                if v <= u:
                    continue

                # Check if u -> v is forced
                u_to_v = False
                # R1: exists w -> u with w not adjacent to v
                if in_arcs[u] & ~adj_all[v]:
                    u_to_v = True
                # R2: exists w with u -> w -> v
                elif out_arcs[u] & in_arcs[v]:
                    u_to_v = True
                else:
                    # R3: exists w1, w2 non-adjacent with u - w1, u - w2, w1 -> v, w2 -> v
                    cand = undir[u] & in_arcs[v]
                    if cand & (cand - 1):
                        c = cand
                        while c:
                            c_lsb = c & -c
                            w1 = c_lsb.bit_length() - 1
                            c ^= c_lsb
                            if cand & ~adj_all[w1] & ~c_lsb:
                                u_to_v = True
                                break
                    # R4: exists w2 with u - w2, w2 -> v and w1 with w1 -> w2, w1 adj u, w1 not adj v
                    if not u_to_v and use_r4 and cand:
                        not_adj_v = ~adj_all[v] & ~(1 << v)
                        adj_u = adj_all[u]
                        c = cand
                        while c:
                            c_lsb = c & -c
                            w2 = c_lsb.bit_length() - 1
                            c ^= c_lsb
                            if in_arcs[w2] & adj_u & not_adj_v:
                                u_to_v = True
                                break

                if u_to_v:
                    bit_u = 1 << u
                    bit_v = 1 << v
                    undir[u] &= ~bit_v
                    undir[v] &= ~bit_u
                    out_arcs[u] |= bit_v
                    in_arcs[v] |= bit_u
                    changed = True
                    continue

                # Check if v -> u is forced
                v_to_u = False
                # R1: exists w -> v with w not adjacent to u
                if in_arcs[v] & ~adj_all[u]:
                    v_to_u = True
                # R2: exists w with v -> w -> u
                elif out_arcs[v] & in_arcs[u]:
                    v_to_u = True
                else:
                    # R3: exists w1, w2 non-adjacent with v - w1, v - w2, w1 -> u, w2 -> u
                    cand = undir[v] & in_arcs[u]
                    if cand & (cand - 1):
                        c = cand
                        while c:
                            c_lsb = c & -c
                            w1 = c_lsb.bit_length() - 1
                            c ^= c_lsb
                            if cand & ~adj_all[w1] & ~c_lsb:
                                v_to_u = True
                                break
                    # R4: exists w2 with v - w2, w2 -> u and w1 with w1 -> w2, w1 adj v, w1 not adj u
                    if not v_to_u and use_r4 and cand:
                        not_adj_u = ~adj_all[u] & ~(1 << u)
                        adj_v = adj_all[v]
                        c = cand
                        while c:
                            c_lsb = c & -c
                            w2 = c_lsb.bit_length() - 1
                            c ^= c_lsb
                            if in_arcs[w2] & adj_v & not_adj_u:
                                v_to_u = True
                                break

                if v_to_u:
                    bit_u = 1 << u
                    bit_v = 1 << v
                    undir[u] &= ~bit_v
                    undir[v] &= ~bit_u
                    out_arcs[v] |= bit_u
                    in_arcs[u] |= bit_v
                    changed = True

    return tuple(undir), tuple(out_arcs), tuple(in_arcs)


def orient_and_propagate(
    k: int,
    adj_all: Tuple[int, ...],
    undir: Tuple[int, ...],
    out_arcs: Tuple[int, ...],
    in_arcs: Tuple[int, ...],
    src: int,
    dst: int,
    use_r4: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Orient undirected edge (src, dst) as src -> dst and apply Meek rules."""
    bit_src = 1 << src
    bit_dst = 1 << dst
    new_undir = list(undir)
    new_out = list(out_arcs)
    new_in = list(in_arcs)
    new_undir[src] &= ~bit_dst
    new_undir[dst] &= ~bit_src
    new_out[src] |= bit_dst
    new_in[dst] |= bit_src
    return meek_propagate_bitmask(
        k, adj_all, tuple(new_undir), tuple(new_out), tuple(new_in), use_r4=use_r4
    )
