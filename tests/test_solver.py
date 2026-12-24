"""Comprehensive unit test suite for targeted_causal.

Verifies:
1. Meek rules R1–R4 individually and against brute-force enumeration of all
   consistent DAG extensions on the 4-node chordal fan (across all consistent
   background-knowledge subsets of size 1..3).
2. Pure-Python DAG -> CPDAG conversion matches pyAgrum EssentialGraph 100%.
3. Pure-Python `has_pyagrum_backdoor` matches `pyAgrum.causal.CausalModel.backDoor`
   and `mode="main_py"` / `mode="paper_random"` obey single-shot semantics.
4. Paper motivating example (Fig. 6a) built as a valid CPDAG from its DAG.
5. Exact bit-for-bit ranking equivalence between naive solver (main.py + pyAgrum)
   and optimized solver (`criterion="ecai2024"`) on random graphs.
6. Stopping criteria `ecai2024`, `ancestor`, and `perkovic` verified against
   unpruned exact DP and exact b-possibly-causal DFS.
7. Regression tests for optimal tree reconstruction and uniform DAG sampling.
"""

import itertools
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
    cpdag_from_dag,
    extract_local_problem,
    find_var_and_target,
    generate_random_dag,
    has_pyagrum_backdoor,
)
from targeted_causal.meek import meek_propagate_bitmask, orient_and_propagate
from targeted_causal.solver_naive import rank_edges_naive
from targeted_causal.solver_optimized import (
    _blocking_neighbors_of_x,
    rank_edges_greedy,
    rank_edges_optimized,
)


def _make_bitmasks(k, edges, arcs):
    undir = [0] * k
    out_arcs = [0] * k
    in_arcs = [0] * k
    adj_all = [0] * k
    for u, v in edges:
        undir[u] |= 1 << v
        undir[v] |= 1 << u
        adj_all[u] |= 1 << v
        adj_all[v] |= 1 << u
    for u, v in arcs:
        out_arcs[u] |= 1 << v
        in_arcs[v] |= 1 << u
        adj_all[u] |= 1 << v
        adj_all[v] |= 1 << u
    return tuple(adj_all), tuple(undir), tuple(out_arcs), tuple(in_arcs)


class TestMeekRules(unittest.TestCase):
    def test_r1(self):
        # 0 -> 1 - 2 (0 not adj 2) => 1 -> 2
        adj, undir, out_a, in_a = _make_bitmasks(3, [(1, 2)], [(0, 1)])
        u, o, i = meek_propagate_bitmask(3, adj, undir, out_a, in_a, use_r4=True)
        self.assertEqual(u, (0, 0, 0))
        self.assertTrue(o[1] & (1 << 2))

    def test_r2(self):
        # 0 -> 1 -> 2, 0 - 2 => 0 -> 2
        adj, undir, out_a, in_a = _make_bitmasks(3, [(0, 2)], [(0, 1), (1, 2)])
        u, o, i = meek_propagate_bitmask(3, adj, undir, out_a, in_a, use_r4=True)
        self.assertEqual(u, (0, 0, 0))
        self.assertTrue(o[0] & (1 << 2))

    def test_r3(self):
        # 0-1, 0-2, 0-3, 1->3, 2->3 (1 not adj 2) => 0 -> 3
        adj, undir, out_a, in_a = _make_bitmasks(4, [(0, 1), (0, 2), (0, 3)], [(1, 3), (2, 3)])
        u, o, i = meek_propagate_bitmask(4, adj, undir, out_a, in_a, use_r4=True)
        self.assertTrue(o[0] & (1 << 3))
        self.assertFalse(u[0] & (1 << 3))

    def test_r4_undirected_case(self):
        # Chordal fan: 0-1, 0-2, 0-3, 1->2, 2->3 (1 not adj 3) => 0 -> 3 ONLY via R4!
        adj, undir, out_a, in_a = _make_bitmasks(4, [(0, 1), (0, 2), (0, 3)], [(1, 2), (2, 3)])
        u_no_r4, o_no_r4, _ = meek_propagate_bitmask(4, adj, undir, out_a, in_a, use_r4=False)
        self.assertFalse(o_no_r4[0] & (1 << 3))

        u_r4, o_r4, _ = meek_propagate_bitmask(4, adj, undir, out_a, in_a, use_r4=True)
        self.assertTrue(o_r4[0] & (1 << 3))
        self.assertFalse(u_r4[0] & (1 << 3))

    def test_r1_to_r4_complete_against_dag_enumeration_on_chordal_4node(self):
        """On chordal 4-node fan with background knowledge, R1-R4 matches DAG intersection."""
        # Chordal fan: 0-1, 0-2, 0-3, 1-2, 2-3 (1 not adj 3)
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)]
        adj_set = {u: set() for u in range(4)}
        for u, v in edges:
            adj_set[u].add(v)
            adj_set[v].add(u)

        # Enumerate all valid DAG orientations with NO v-structures
        def has_cycle(arcs):
            g = {u: [] for u in range(4)}
            for a, b in arcs:
                g[a].append(b)
            state = [0] * 4
            def dfs(u):
                state[u] = 1
                for nxt in g[u]:
                    if state[nxt] == 1 or (state[nxt] == 0 and dfs(nxt)):
                        return True
                state[u] = 2
                return False
            return any(state[u] == 0 and dfs(u) for u in range(4))

        def has_v_structure(arcs):
            pa = {u: set() for u in range(4)}
            for a, b in arcs:
                pa[b].add(a)
            for w in range(4):
                for a, b in itertools.combinations(pa[w], 2):
                    if b not in adj_set[a]:
                        return True
            return False

        valid_dags = []
        for dirs in itertools.product((0, 1), repeat=len(edges)):
            arcs = {(u, v) if d == 0 else (v, u) for (u, v), d in zip(edges, dirs)}
            if not has_cycle(arcs) and not has_v_structure(arcs):
                valid_dags.append(arcs)

        # Check ALL non-empty consistent background-knowledge subsets of size 1..3
        all_oriented = [(u, v) for u, v in edges] + [(v, u) for u, v in edges]
        checked_subsets = 0
        for sz in (1, 2, 3):
            for bk_tuple in itertools.combinations(all_oriented, sz):
                bk = set(bk_tuple)
                consistent = [d for d in valid_dags if bk.issubset(d)]
                if not consistent:
                    continue
                checked_subsets += 1
                forced_by_enum = set.intersection(*consistent)
                rem_edges = [(u, v) for u, v in edges if (u, v) not in bk and (v, u) not in bk]
                adj, undir, out_a, in_a = _make_bitmasks(4, rem_edges, list(bk))
                _, out_meek, _ = meek_propagate_bitmask(4, adj, undir, out_a, in_a, use_r4=True)
                forced_by_meek = {(u, v) for u in range(4) for v in range(4) if out_meek[u] & (1 << v)}
                self.assertEqual(forced_by_meek, forced_by_enum)
        self.assertGreater(checked_subsets, 30)


class TestCPDAGConversion(unittest.TestCase):
    def test_matches_pyagrum_essential_graph(self):
        """Pure-Python cpdag_from_dag must match gum.EssentialGraph on random BNs."""
        gum.initRandom(42)
        for n in (6, 12, 20, 35):
            for ratio in (1.2, 1.5, 1.8):
                for _ in range(10):
                    bn = gum.randomBN(n=n, ratio_arc=ratio, domain_size=2)
                    gum_cpdag = gum.EssentialGraph(bn).pdag()
                    nodes = sorted(bn.nodes())
                    arcs = list(bn.arcs())
                    ours = cpdag_from_dag(nodes, arcs)

                    gum_edges = {(min(u, v), max(u, v)) for u, v in gum_cpdag.edges()}
                    our_edges = set(ours.edges())
                    gum_arcs = set(gum_cpdag.arcs())
                    our_arcs = {(u, v) for u, chs in ours.children.items() for v in chs}

                    self.assertEqual(our_edges, gum_edges)
                    self.assertEqual(our_arcs, gum_arcs)


class TestPaperExamples(unittest.TestCase):
    def _build_fig6_cpdag(self):
        # Exact CPDAG of Fig. 6a (ECAI 2024), generated from a valid DAG so it is
        # guaranteed to be a legitimate CPDAG:
        # Nodes: 0=X, 1=V1, 2=V2, 3=V3, 4=V4, 5=V5, 6=V6, 7=Y
        # Immoralities: V3->V4<-V6, V3->V5<-V6, X->Y<-V5.
        nodes = list(range(8))
        dag_arcs = [
            (0, 1), (0, 2), (1, 2), (0, 3), (0, 7),
            (3, 4), (3, 5), (4, 5),
            (6, 4), (6, 5), (5, 7),
        ]
        return cpdag_from_dag(nodes, dag_arcs)

    def test_fig5_and_fig6_example(self):
        cpdag = self._build_fig6_cpdag()
        # Verify exact CPDAG edges and arcs match Fig. 6a
        self.assertEqual(set(cpdag.edges()), {(0, 1), (0, 2), (1, 2), (0, 3), (4, 5)})
        arcs = {(u, v) for u, chs in cpdag.children.items() for v in chs}
        self.assertEqual(arcs, {(0, 7), (3, 4), (3, 5), (6, 4), (6, 5), (5, 7)})

        ok, _ = backdoor_generalized(cpdag, 0, 7)
        self.assertFalse(ok)

        prob = extract_local_problem(cpdag, 0, 7)
        # T_C(X) must be {0, 1, 2, 3}, excluding V4-V5 completely (Theorem 6)
        self.assertEqual(set(prob.orig_nodes), {0, 1, 2, 3})
        # Only exit node to Y from T_C(X) is V3 (node 3)
        self.assertEqual(prob.target_mask, 1 << prob.node_to_local[3])

        res = rank_edges_optimized(cpdag, 0, 7, use_r4=True)
        # Asking X - V3 (0, 3) resolves in 1 question in both directions!
        self.assertEqual(res.optimal_height, 1)
        self.assertEqual(res.ranking[0], (1, [(0, 3)]))
        # Asking V1-X (0, 1) or V2-X (0, 2): if V1->X forces X->V3 (height 0);
        # if X->V1, then X-V3 can be asked next (height 1) => total worst-case 2!
        self.assertIn((0, 1), dict(res.ranking)[2])
        self.assertIn((0, 2), dict(res.ranking)[2])

        # Verify exact match with naive solver
        naive = rank_edges_naive(cpdag.to_pyagrum_mixed(), 0, 7)
        res_no_r4 = rank_edges_optimized(cpdag, 0, 7, use_r4=False)
        self.assertEqual(res_no_r4.ranking, naive)


class TestEquivalenceNaiveVsOptimized(unittest.TestCase):
    def test_exact_equivalence_random_graphs(self):
        """Optimized solver (use_r4=False) must match naive pyAgrum solver on 100% of instances."""
        rng = random.Random(12345)
        tested = 0
        for n in (10, 20, 30, 50):
            for ratio in (1.2, 1.4, 1.6):
                found = 0
                attempts = 0
                while found < 5 and attempts < 80:
                    attempts += 1
                    nodes, arcs = generate_random_dag(n, ratio, rng)
                    cpdag = cpdag_from_dag(nodes, arcs)
                    x, y = find_var_and_target(nodes, arcs, cpdag, rng=rng, require_unidentifiable=True)
                    if x == -1:
                        continue
                    prob = extract_local_problem(cpdag, x, y)
                    # Keep naive runtime fast during unit tests (<= 7 edges in T_C(X))
                    if prob.num_edges > 7:
                        continue

                    naive_ranking = rank_edges_naive(cpdag.to_pyagrum_mixed(), x, y)
                    opt_no_r4 = rank_edges_optimized(cpdag, x, y, use_r4=False, build_optimal_tree=True)
                    opt_r4 = rank_edges_optimized(cpdag, x, y, use_r4=True, build_optimal_tree=True)

                    self.assertEqual(
                        opt_no_r4.ranking,
                        naive_ranking,
                        f"Mismatch on n={n}, ratio={ratio}, x={x}, y={y}, edges={prob.num_edges}",
                    )
                    # With R4 enabled, optimal height can only be <= height without R4
                    self.assertLessEqual(opt_r4.optimal_height, opt_no_r4.optimal_height)

                    # Verify reconstructed tree depth matches reported optimal height
                    # AND satisfies Generalized Backdoor at every leaf
                    self.assertIsNotNone(opt_r4.optimal_tree)
                    self.assertEqual(opt_r4.optimal_tree.worst_case_depth(), opt_r4.optimal_height)
                    self._assert_tree_leaves_solved(prob, opt_r4.optimal_tree, use_r4=True)

                    # Greedy heuristic is a valid strategy => worst_case >= exact optimal
                    g_worst, g_avg = rank_edges_greedy(cpdag, x, y, use_r4=True)
                    self.assertGreaterEqual(g_worst, opt_r4.optimal_height)
                    self.assertGreaterEqual(g_worst, g_avg)

                    found += 1
                    tested += 1

        self.assertGreaterEqual(tested, 40)

    def _assert_tree_leaves_solved(self, prob, tree, use_r4=True):
        def walk(node, undir, out_a, in_a):
            if node.edge is None:
                blocking = _blocking_neighbors_of_x(prob.x_idx, prob.target_mask, undir, in_a)
                self.assertEqual(blocking, 0, "Leaf in optimal tree is not resolved!")
                return
            u = prob.node_to_local[node.edge[0]]
            v = prob.node_to_local[node.edge[1]]
            u1, o1, i1 = orient_and_propagate(prob.num_nodes, prob.adj_all, undir, out_a, in_a, u, v, use_r4)
            u2, o2, i2 = orient_and_propagate(prob.num_nodes, prob.adj_all, undir, out_a, in_a, v, u, use_r4)
            walk(node.left, u1, o1, i1)
            walk(node.right, u2, o2, i2)

        walk(tree, prob.undir, prob.out_arcs, prob.in_arcs)


class TestOptimalTreeRegression(unittest.TestCase):
    def test_tree_rebuilt_when_memo_has_no_edge(self):
        """Regression test: build_tree must never crash on memo entries without a stored edge."""
        cases = [
            (
                8,
                [
                    (0, 4), (2, 6), (5, 1), (3, 6), (3, 5), (3, 2),
                    (0, 1), (0, 6), (3, 7), (3, 0), (2, 7), (5, 2),
                ],
                2,
                0,
            ),
            (
                9,
                [
                    (5, 4), (3, 0), (0, 1), (0, 2), (1, 6), (2, 5),
                    (8, 4), (3, 6), (5, 8), (0, 6), (3, 2),
                ],
                0,
                6,
            ),
        ]
        for n, arcs, x, y in cases:
            cpdag = cpdag_from_dag(range(n), arcs)
            res = rank_edges_optimized(cpdag, x, y, build_optimal_tree=True)
            self.assertEqual(res.optimal_height, 3)
            self.assertIsNotNone(res.optimal_tree)
            self.assertEqual(res.optimal_tree.worst_case_depth(), 3)

    def test_random_dag_sampling_uniform(self):
        """Regression test: pairs of topological positions must be sampled uniformly."""
        class NoShuffle(random.Random):
            def shuffle(self, x):  # keeps order == identity, so label == topological position
                pass

        rng = NoShuffle(2026)
        n, trials = 10, 4000
        counts = {(i, j): 0 for i in range(n) for j in range(i + 1, n)}
        for _ in range(trials):
            _, arcs = generate_random_dag(n, 1.0, rng)
            for arc in arcs:
                counts[arc] += 1
        # Expected count per pair: trials * 10 / 45 = 888.9
        self.assertGreater(min(counts.values()), 750)
        self.assertLess(max(counts.values()), 1030)


class TestSelectionModes(unittest.TestCase):
    def test_has_pyagrum_backdoor_matches_pyagrum(self):
        """Pure-Python `has_pyagrum_backdoor` must match `cm.backDoor(x, y) is not None` 100%."""
        gum.initRandom(314)
        checked = 0
        for _ in range(30):
            bn = gum.randomBN(n=14, ratio_arc=1.4, domain_size=2)
            cm = csl.CausalModel(bn)
            nodes = sorted(bn.nodes())
            arcs = list(bn.arcs())
            parents = {u: set() for u in nodes}
            children = {u: set() for u in nodes}
            for u, v in arcs:
                children[u].add(v)
                parents[v].add(u)
            for x in nodes:
                if len(bn.descendants(x)) <= 1 or not bn.parents(x):
                    continue
                for y in bn.descendants(x) - bn.children(x):
                    checked += 1
                    gum_has = cm.backDoor(x, y, withNames=False) is not None
                    our_has = has_pyagrum_backdoor(nodes, parents, children, x, y)
                    self.assertEqual(our_has, gum_has)
        self.assertGreater(checked, 200)

    def test_main_py_rejects_chain_without_confounding(self):
        # P -> X -> M -> Y has no backdoor set in pyAgrum (filaire P is removed)
        nodes = [0, 1, 2, 3]
        arcs = [(0, 1), (1, 2), (2, 3)]
        cpdag = cpdag_from_dag(nodes, arcs)
        x, y = find_var_and_target(nodes, arcs, cpdag, mode="main_py", require_unidentifiable=False)
        self.assertEqual((x, y), (-1, -1))
        # Adding P -> Y creates a confounding backdoor path P -> Y
        arcs2 = arcs + [(0, 3)]
        cpdag2 = cpdag_from_dag(nodes, arcs2)
        x2, y2 = find_var_and_target(nodes, arcs2, cpdag2, mode="main_py", require_unidentifiable=False)
        self.assertEqual((x2, y2), (1, 3))

    def test_paper_random_is_single_shot(self):
        # In 0->2<-1 (v-structure), all pairs are identifiable => paper_random must return (-1, -1).
        nodes = [0, 1, 2]
        arcs = [(0, 2), (1, 2)]
        cpdag = cpdag_from_dag(nodes, arcs)
        rng = random.Random(42)
        for _ in range(20):
            self.assertEqual(
                find_var_and_target(nodes, arcs, cpdag, rng=rng, mode="paper_random", require_unidentifiable=True),
                (-1, -1),
            )


class TestCriteriaAncestorAndPerkovic(unittest.TestCase):
    def _unpruned_exact_dp(self, cpdag, x, y, criterion):
        """Independent unpruned DP over ALL remaining edges of H (no alpha-beta, no D_X shortcuts)."""
        prob = extract_local_problem(cpdag, x, y)
        k = prob.num_nodes
        x_idx = prob.x_idx
        y_idx = prob.y_local_idx
        target_mask = prob.target_mask
        adj_all = prob.adj_all

        def is_solved_exact(undir, out_a, in_a):
            if criterion == "ecai2024":
                return _blocking_neighbors_of_x(x_idx, target_mask, undir, in_a, "ecai2024", y_idx) == 0
            if criterion == "ancestor":
                return _blocking_neighbors_of_x(x_idx, target_mask, undir, in_a, "ancestor", y_idx) == 0
            # Exact b-possibly-causal DFS from x_idx to target_mask starting with an undirected edge
            def dfs(u, visited, forbidden):
                if target_mask & (1 << u):
                    return True
                cands = (out_a[u] | undir[u]) & ~visited & ~forbidden
                while cands:
                    lsb = cands & -cands
                    nxt = lsb.bit_length() - 1
                    cands ^= lsb
                    if dfs(nxt, visited | lsb, forbidden | in_a[nxt]):
                        return True
                return False

            c1 = undir[x_idx] & ~in_a[x_idx]
            while c1:
                lsb = c1 & -c1
                v1 = lsb.bit_length() - 1
                c1 ^= lsb
                if dfs(v1, (1 << x_idx) | lsb, in_a[x_idx] | in_a[v1]):
                    return False
            return True

        memo = {}

        def dp(undir, out_a, in_a):
            if out_a in memo:
                return memo[out_a]
            if is_solved_exact(undir, out_a, in_a):
                memo[out_a] = 0
                return 0
            best = 10**9
            for u in range(k):
                for v in range(u + 1, k):
                    if undir[u] & (1 << v):
                        u1, o1, i1 = orient_and_propagate(k, adj_all, undir, out_a, in_a, u, v, True)
                        u2, o2, i2 = orient_and_propagate(k, adj_all, undir, out_a, in_a, v, u, True)
                        h = 1 + max(dp(u1, o1, i1), dp(u2, o2, i2))
                        if h < best:
                            best = h
            memo[out_a] = best
            return best

        return dp(prob.undir, prob.out_arcs, prob.in_arcs)

    def test_ancestor_and_perkovic_triangle_and_mpdag_cases(self):
        # 1) Undirected triangle {0-1, 1-2, 0-2} (0=X, 1=V, 2=Y):
        # Asking 0-2 (X-Y): if X->Y, path X-V-Y still exists (1 more question);
        # if Y->X, ecai2024 STILL asks X-V (depth 2), while ancestor & perkovic stop immediately (depth 1)!
        undir_tri = cpdag_from_dag([0, 1, 2], [(0, 1), (1, 2), (0, 2)])
        r_ecai = rank_edges_optimized(undir_tri, 0, 2, criterion="ecai2024")
        r_anc = rank_edges_optimized(undir_tri, 0, 2, criterion="ancestor")
        r_perk = rank_edges_optimized(undir_tri, 0, 2, criterion="perkovic")
        self.assertEqual(r_ecai.optimal_height, 2)
        self.assertEqual(r_anc.optimal_height, 2)
        self.assertEqual(r_perk.optimal_height, 2)
        self.assertLess(r_anc.avg_depth_optimal_tree, r_ecai.avg_depth_optimal_tree)
        self.assertEqual(r_perk.avg_depth_optimal_tree, r_anc.avg_depth_optimal_tree)

        # 2) MPDAG {A->X, X-V, V-A, A->Y} (0=X, 1=V, 2=A, 3=Y):
        # Y is NOT in An(X), so ecai2024 AND ancestor both think X-V-A->Y is blocking (h=1);
        # perkovic recognizes chord A->X makes X-V-A->Y non-b-possibly-causal => h=0!
        p2 = {0: {2}, 1: set(), 2: set(), 3: {2}}
        c2 = {0: set(), 1: set(), 2: {0, 3}, 3: set()}
        n2 = {0: {1}, 1: {0, 2}, 2: {1}, 3: set()}
        mpdag_4 = SimplePDAG((0, 1, 2, 3), p2, c2, n2)
        self.assertEqual(rank_edges_optimized(mpdag_4, 0, 3, criterion="ecai2024").optimal_height, 1)
        self.assertEqual(rank_edges_optimized(mpdag_4, 0, 3, criterion="ancestor").optimal_height, 1)
        self.assertEqual(rank_edges_optimized(mpdag_4, 0, 3, criterion="perkovic").optimal_height, 0)

    def test_ancestor_and_perkovic_match_unpruned_dp_on_random_graphs(self):
        """Both `ancestor` and `perkovic` match unpruned exact DP across random graphs (incl. Y in T_C(X))."""
        rng = random.Random(2026)
        checked = 0
        for _ in range(120):
            nodes, arcs = generate_random_dag(10, 1.5, rng)
            cpdag = cpdag_from_dag(nodes, arcs)
            x, y = find_var_and_target(nodes, arcs, cpdag, rng=rng, mode="paper_random", require_unidentifiable=True)
            if x == -1:
                continue
            prob = extract_local_problem(cpdag, x, y)
            if prob.num_edges > 7:
                continue
            checked += 1
            r_ecai = rank_edges_optimized(cpdag, x, y, criterion="ecai2024")
            r_anc = rank_edges_optimized(cpdag, x, y, criterion="ancestor")
            r_perk = rank_edges_optimized(cpdag, x, y, criterion="perkovic")

            self.assertEqual(r_anc.optimal_height, self._unpruned_exact_dp(cpdag, x, y, "ancestor"))
            self.assertEqual(r_perk.optimal_height, self._unpruned_exact_dp(cpdag, x, y, "perkovic"))
            self.assertLessEqual(r_perk.optimal_height, r_anc.optimal_height)
            self.assertLessEqual(r_anc.optimal_height, r_ecai.optimal_height)
        self.assertGreaterEqual(checked, 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
