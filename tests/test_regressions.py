"""Regression, dense-graph, alpha-beta, and input-guard unit tests."""

import random
import sys
import unittest
from pathlib import Path

import pyAgrum as gum
import pyAgrum.causal as csl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from targeted_causal.graph_utils import (
    SimplePDAG,
    backdoor_generalized,
    check_meek_closed,
    cpdag_from_dag,
    find_var_and_target,
    generate_random_dag,
    generate_scale_free_dag,
    has_pyagrum_backdoor,
)
from targeted_causal.meek import meek_propagate_bitmask
from targeted_causal.solver_naive import rank_edges_naive
from targeted_causal.solver_optimized import rank_edges_greedy, rank_edges_optimized

K5_MINUS = (5, [(0, 1), (0, 2), (0, 3), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3)])  # K5 sans 1-2
SF_MIN = 30


def _bm(n, edges, arcs):
    a, u, o, i = ([0] * n for _ in range(4))
    for x, y in edges:
        u[x] |= 1 << y
        u[y] |= 1 << x
        a[x] |= 1 << y
        a[y] |= 1 << x
    for x, y in arcs:
        o[x] |= 1 << y
        i[y] |= 1 << x
        a[x] |= 1 << y
        a[y] |= 1 << x
    return n, tuple(a), tuple(u), tuple(o), tuple(i)


def _desc(ch, u):
    seen, q = set(), list(ch[u])
    while q:
        v = q.pop()
        if v not in seen:
            seen.add(v)
            q += ch[v]
    return seen


class TestSolverRegressionsAndGuards(unittest.TestCase):
    def rk(self, case, x, y, **k):
        r = rank_edges_optimized(cpdag_from_dag(range(case[0]), case[1]), x, y, **k)
        self.assertEqual(r.optimal_tree.worst_case_depth(), r.optimal_height)
        return r

    def test_golden_dense_rankings(self):
        # Dense K5-minus component exercising alpha-beta cutoffs, R3/R4, and h_mean_ranking
        r = self.rk(K5_MINUS, 4, 1)
        self.assertEqual(
            r.ranking,
            [(4, [(0, 4), (1, 4), (2, 4), (3, 4)]), (5, [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3)])],
        )
        self.assertAlmostEqual(r.h_mean_ranking, 41 / 9)
        self.assertEqual(
            self.rk(K5_MINUS, 3, 0).ranking,
            [(4, [(0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (3, 4)]), (5, [(0, 4), (1, 4), (2, 4)])],
        )
        # Alpha-beta cutoff exactness on an 8-node dense component
        c = (8, [(0, 4), (0, 6), (1, 7), (2, 7), (4, 1), (4, 2), (4, 3), (5, 7), (6, 1), (6, 2), (6, 3), (6, 4)])
        self.assertEqual(
            self.rk(c, 4, 0).ranking,
            [(5, [(0, 4), (1, 4), (1, 6), (2, 4), (2, 6), (3, 4), (3, 6), (4, 6)]), (6, [(0, 6)])],
        )
        # Lower-bound handling under exact R1-R3 (use_r4=False)
        c = (6, [(0, 2), (1, 2), (3, 0), (3, 1), (4, 0), (4, 1), (4, 2), (4, 3), (4, 5), (5, 1), (5, 3)])
        self.assertEqual(
            self.rk(c, 4, 0, use_r4=False).ranking,
            [(4, [(0, 4), (1, 3), (1, 4), (1, 5), (3, 4), (3, 5), (4, 5)]), (5, [(0, 3)])],
        )
        # Ancestor criterion with Meek R4 propagation
        c = (7, [(2, 0), (2, 5), (3, 1), (3, 2), (3, 5), (3, 6), (4, 1), (5, 0), (5, 6), (6, 1)])
        self.assertEqual(
            self.rk(c, 6, 5, criterion="ancestor").ranking,
            [(2, [(3, 6), (5, 6)]), (3, [(0, 2), (0, 5), (2, 3), (2, 5), (3, 5)])],
        )

    def test_build_tree_on_dense_cutoff_case(self):
        c = (5, [(0, 1), (0, 2), (2, 1), (2, 4), (3, 0), (3, 1), (3, 2), (3, 4)])
        self.assertEqual(self.rk(c, 3, 1).optimal_height, 4)

    def test_mpdag_inputs(self):
        # Y -> X already known with open undirected path X - V - Y
        p = SimplePDAG((0, 1, 2), {0: {2}, 1: set(), 2: set()}, {0: set(), 1: set(), 2: {0}}, {0: {1}, 1: {0, 2}, 2: {1}})
        res = rank_edges_optimized(p, 0, 2)
        self.assertEqual(res.ranking, [(0, [])])
        self.assertEqual(res.resolution, "zero_effect")
        self.assertEqual(rank_edges_greedy(p, 0, 2), (0, 0.0))
        # Partially oriented 7-node MPDAG
        dag = [(2, 0), (2, 1), (2, 4), (2, 6), (3, 5), (4, 0), (4, 1), (4, 5), (4, 6), (6, 0), (6, 1), (6, 5)]
        arcs = {(2, 1), (3, 5), (4, 5), (4, 6), (6, 5)}
        pa, ch, nb = ({u: set() for u in range(7)} for _ in range(3))
        for a, b in dag:
            if (a, b) in arcs:
                ch[a].add(b)
                pa[b].add(a)
            else:
                nb[a].add(b)
                nb[b].add(a)
        self.assertEqual(
            rank_edges_optimized(SimplePDAG(tuple(range(7)), pa, ch, nb), 2, 4).ranking,
            [(2, [(2, 4)]), (3, [(0, 2), (0, 4), (0, 6), (1, 4), (1, 6), (2, 6)])],
        )

    def test_meek_r3_mirror_and_non_adjacency(self):
        # R3 in the reverse orientation v -> u
        n, a, u, o, i = _bm(4, [(3, 2), (3, 1), (3, 0)], [(2, 0), (1, 0)])
        self.assertTrue(meek_propagate_bitmask(n, a, u, o, i)[1][3] & 1)
        # K4 with adjacent parents: R3 must NOT fire in either direction
        for t, w in ((2, 3), (3, 2), (0, 1), (1, 0)):
            p, q = [z for z in range(4) if z not in (t, w)]
            n, a, u, o, i = _bm(4, [(w, p), (w, q), (w, t), (p, q)], [(p, t), (q, t)])
            self.assertEqual(meek_propagate_bitmask(n, a, u, o, i), (u, o, i))

    def test_averages(self):
        # 3-leaf star from X=0 toward Y=4: comb tree of depth 3 => avg depth 1 + 0.5*(1 + 0.5) = 1.75
        p = SimplePDAG(
            tuple(range(5)),
            {0: set(), 1: set(), 2: set(), 3: set(), 4: {1, 2, 3}},
            {0: set(), 1: {4}, 2: {4}, 3: {4}, 4: set()},
            {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}, 4: set()},
        )
        r = rank_edges_optimized(p, 0, 4)
        self.assertEqual((r.optimal_height, r.avg_depth_optimal_tree), (3, 1.75))
        self.assertEqual(rank_edges_greedy(p, 0, 4), (3, 1.75))

    def test_greedy_quality(self):
        self.assertEqual(rank_edges_greedy(cpdag_from_dag(range(4), [(0, 3), (1, 0), (1, 2), (1, 3)]), 3, 1)[0], 2)
        d = [(1, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3), (4, 6), (5, 3), (6, 3), (7, 2), (7, 4), (7, 6)]
        self.assertEqual(rank_edges_greedy(cpdag_from_dag(range(8), d), 4, 1)[0], 4)

    def test_generators(self):
        class NoShuffle(random.Random):
            def shuffle(self, x):
                pass

        rng = NoShuffle(7)
        cnt = {(i, j): 0 for i in range(6) for j in range(i + 1, 6)}
        for _ in range(2000):  # Dense branch of generate_random_dag
            for a in generate_random_dag(6, 2.0, rng)[1]:
                cnt[a] += 1
        self.assertGreater(min(cnt.values()), 1500)
        self.assertLess(max(cnt.values()), 1700)

        deg0 = flips = tot = 0
        for s in range(200):
            nodes, arcs = generate_scale_free_dag(60, 2, random.Random(s))
            self.assertEqual(len(arcs), 3 + 2 * 57)
            deg0 += sum(u < 3 or v < 3 for u, v in arcs)
            flips += sum(u > v for u, v in arcs)
            tot += len(arcs)
            ch = {u: set() for u in nodes}
            for u, v in arcs:
                ch[u].add(v)
            self.assertTrue(all(u not in _desc(ch, u) for u in nodes))
        self.assertTrue(0.45 < flips / tot < 0.55)
        self.assertGreater(deg0 / 200, SF_MIN)

    def test_has_backdoor_all_pairs(self):
        gum.initRandom(11)
        for _ in range(12):
            bn = gum.randomBN(n=8, ratio_arc=1.3, domain_size=2)
            cm = csl.CausalModel(bn)
            N = sorted(bn.nodes())
            P = {u: set(bn.parents(u)) for u in N}
            C = {u: set(bn.children(u)) for u in N}
            for x in N:
                for y in N:
                    if x != y:
                        self.assertEqual(
                            has_pyagrum_backdoor(N, P, C, x, y),
                            cm.backDoor(x, y, withNames=False) is not None,
                        )

    def test_selection_reference(self):
        gum.initRandom(5)
        rejected = 0
        for _ in range(60):
            bn = gum.randomBN(n=10, ratio_arc=1.4, domain_size=2)
            cm = csl.CausalModel(bn)
            ref = (-1, -1)
            for x in sorted(bn.nodes()):
                if len(bn.descendants(x)) > 1 and bn.parents(x):
                    for y in sorted(bn.descendants(x) - bn.children(x)):
                        if cm.backDoor(x, y, withNames=False) is not None:
                            ref = (x, y)
                            break
                if ref != (-1, -1):
                    break
            N, A = sorted(bn.nodes()), list(bn.arcs())
            cp = cpdag_from_dag(N, A)
            self.assertEqual(find_var_and_target(N, A, cp, require_unidentifiable=False), ref)
            if ref != (-1, -1) and backdoor_generalized(cp, *ref)[0]:
                ref = (-1, -1)
                rejected += 1
            self.assertEqual(find_var_and_target(N, A, cp), ref)
        self.assertGreater(rejected, 5)

    def test_paper_random_single_shot_mixed_graph(self):
        A = [(0, 1), (2, 4), (3, 4)]
        cp = cpdag_from_dag(range(5), A)
        ko = 0
        for s in range(200):
            q = tuple(random.Random(s).sample(list(range(5)), 2))
            exp = q if set(q) == {0, 1} else (-1, -1)
            ko += exp == (-1, -1)
            self.assertEqual(
                find_var_and_target(list(range(5)), A, cp, rng=random.Random(s), mode="paper_random"),
                exp,
            )
        self.assertGreater(ko, 100)

    def test_naive_max_depth(self):
        mg = cpdag_from_dag(range(4), [(0, 3), (1, 0), (1, 2), (1, 3)]).to_pyagrum_mixed()
        self.assertEqual([h for h, _ in rank_edges_naive(mg, 3, 1)], [2, 3])
        r = rank_edges_naive(mg, 3, 1, max_depth=2)
        self.assertEqual(r[0], (2, [(0, 3), (1, 3)]))
        self.assertGreaterEqual(r[1][0], 10**9)

    def test_input_guards_and_resolution_status(self):
        # ancestor and perkovic require use_r4=True
        cp = cpdag_from_dag(range(3), [(0, 1), (1, 2), (0, 2)])
        with self.assertRaises(ValueError):
            rank_edges_optimized(cp, 0, 2, use_r4=False, criterion="perkovic")
        with self.assertRaises(ValueError):
            rank_edges_optimized(cp, 0, 2, use_r4=False, criterion="ancestor")
        with self.assertRaises(ValueError):
            rank_edges_greedy(cp, 0, 2, use_r4=False, criterion="perkovic")

        # Non-Meek-closed inputs must raise ValueError (R1, R2, R3, R4)
        non_closed_r1 = SimplePDAG(
            (0, 1, 2),
            {0: {2}, 1: set(), 2: set()},
            {0: set(), 1: set(), 2: {0}},
            {0: {1}, 1: {0}, 2: set()},
        )
        with self.assertRaises(ValueError):
            check_meek_closed(non_closed_r1, use_r4=True)
        with self.assertRaises(ValueError):
            rank_edges_optimized(non_closed_r1, 0, 1)
        with self.assertRaises(ValueError):
            rank_edges_greedy(non_closed_r1, 0, 1)

        # Non-closed under R2 (0->1->2, 0-2)
        non_closed_r2 = SimplePDAG(
            (0, 1, 2),
            {0: set(), 1: {0}, 2: {1}},
            {0: {1}, 1: {2}, 2: set()},
            {0: {2}, 1: set(), 2: {0}},
        )
        with self.assertRaises(ValueError):
            check_meek_closed(non_closed_r2, use_r4=True)
        with self.assertRaises(ValueError):
            rank_edges_optimized(non_closed_r2, 0, 2)

        # Non-closed under R3 (0-1, 0-2, 0-3, 1->3, 2->3, 1 not adj 2)
        non_closed_r3 = SimplePDAG(
            (0, 1, 2, 3),
            {0: set(), 1: set(), 2: set(), 3: {1, 2}},
            {0: set(), 1: {3}, 2: {3}, 3: set()},
            {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}},
        )
        with self.assertRaises(ValueError):
            check_meek_closed(non_closed_r3, use_r4=True)
        with self.assertRaises(ValueError):
            rank_edges_optimized(non_closed_r3, 0, 3)

        # Non-closed under R4 (0-1, 0-2, 0-3, 1->2->3)
        non_closed_r4 = SimplePDAG(
            (0, 1, 2, 3),
            {0: set(), 1: set(), 2: {1}, 3: {2}},
            {0: set(), 1: {2}, 2: {3}, 3: set()},
            {0: {1, 2, 3}, 1: {0}, 2: {0}, 3: {0}},
        )
        check_meek_closed(non_closed_r4, use_r4=False)  # closed under R1-R3
        with self.assertRaises(ValueError):
            check_meek_closed(non_closed_r4, use_r4=True)  # fails R4

        # resolution distinguishes "adjustment", "zero_effect" (parent and distant ancestor), "needs_orientations"
        v_struct = cpdag_from_dag(range(3), [(0, 2), (1, 2)])
        self.assertEqual(rank_edges_optimized(v_struct, 0, 2).resolution, "adjustment")
        self.assertEqual(rank_edges_optimized(v_struct, 2, 0).resolution, "zero_effect")
        self.assertEqual(rank_edges_optimized(cp, 0, 2).resolution, "needs_orientations")
        # Distant directed ancestor outside T_C(X): 0->1, 2->1, 1->3 with X=3, Y=0
        distant_anc = cpdag_from_dag(range(4), [(0, 1), (2, 1), (1, 3)])
        for crit in ("ecai2024", "ancestor", "perkovic"):
            self.assertEqual(rank_edges_optimized(distant_anc, 3, 0, criterion=crit).resolution, "zero_effect")

        # X == Y raises ValueError (optimized, greedy, backdoor); scale-free handles n <= 1
        with self.assertRaises(ValueError):
            rank_edges_optimized(cp, 0, 0)
        with self.assertRaises(ValueError):
            rank_edges_greedy(cp, 0, 0)
        with self.assertRaises(ValueError):
            backdoor_generalized(cp, 0, 0)
        self.assertEqual(generate_scale_free_dag(0, 2, random.Random(0)), ([], []))
        self.assertEqual(generate_scale_free_dag(1, 2, random.Random(0)), ([0], []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
