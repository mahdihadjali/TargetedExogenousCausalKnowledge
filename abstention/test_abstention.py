"""Unit test suite for the post-publication abstention module (`abstention/`).

Verifies:
1. Exactness of `#ext(G)` (count_dag_extensions) against known chordal graphs.
2. Exactness of `rank_edges_reactive` against independent unpruned DP with refused edges U,
   including safe handling of dead ends (`INF`, no `INF + 1`, no `TypeError`).
3. Prudent variant (max) at p = 0, U = empty => V == optimal_height
   (and expected variant <= prudent variant, strictly less on some instances).
4. Fig. 6a with X - V3 refused and p = 0 => P_succ == 0.5 exactly
   (under DAG extension weighting).
5. Without a budget, P_succ is STRICTLY invariant to edge question order across
   all root choices.
6. Monotonicity — P_succ is non-increasing in p and U, and non-decreasing in B.
7. No edge in U is ever proposed; early stopping with residual cost 0 whenever
   P_succ(G, U) == 0 or P(G, U, b) == 0.
8. Simulator consistency: without a budget, random / reactive_minimax / mdp achieve
   the exact same resolution rate on every paired instance, while top1_strict can
   fail earlier.
"""

import itertools
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from targeted_causal.graph_utils import (
    cpdag_from_dag,
    extract_local_problem,
    find_var_and_target,
    generate_random_dag,
)
from targeted_causal.meek import orient_and_propagate
from targeted_causal.solver_optimized import rank_edges_optimized

from abstention.mdp import (
    count_dag_extensions,
    sample_uniform_dag_extension,
    solve_mdp_budgeted,
    solve_mdp_unbudgeted,
)
from abstention.reactive import (
    INF,
    is_solvable_without_forbidden,
    is_state_solved,
    rank_edges_reactive,
)
from abstention.simulator import (
    sample_known_edges_targeted_x,
    sample_known_edges_uniform,
    simulate_episode,
)


def _build_fig6a():
    """Exact CPDAG of Fig. 6a from ECAI 2024 (0=X, 1=V1, 2=V2, 3=V3, 4=V4, 5=V5, 6=V6, 7=Y)."""
    dag_arcs = [
        (0, 1), (0, 2), (1, 2), (0, 3), (0, 7),
        (3, 4), (3, 5), (4, 5),
        (6, 4), (6, 5), (5, 7),
    ]
    return cpdag_from_dag(list(range(8)), dag_arcs)


class TestDagExtensionCounting(unittest.TestCase):
    def test_exact_counts_known_chordal_graphs(self):
        # Complete graph K_k has exactly k! acyclic orientations (all without v-structures)
        for k, expected in ((3, 6), (4, 24), (5, 120)):
            arcs = [(i, j) for i in range(k) for j in range(i + 1, k)]
            cp = cpdag_from_dag(list(range(k)), arcs)
            prob = extract_local_problem(cp, 0, 1)
            state = (prob.undir, prob.out_arcs, prob.in_arcs)
            self.assertEqual(count_dag_extensions(prob.num_nodes, prob.adj_all, state), expected)

        # Fig. 6a component T_C(X) = triangle {0,1,2} + pendant edge 0-3:
        # Either 3 -> 0 (then 0->1 and 0->2 forced by R1, leaving 1-2 free => 2 DAGs),
        # or 0 -> 3 (triangle {0,1,2} has 3! = 6 DAGs, all valid with 0->3 => 6 DAGs).
        # Total = 8 DAG extensions!
        cp = _build_fig6a()
        prob = extract_local_problem(cp, 0, 7)
        state = (prob.undir, prob.out_arcs, prob.in_arcs)
        self.assertEqual(count_dag_extensions(prob.num_nodes, prob.adj_all, state), 8)

    def test_uniform_extension_sampling_matches_exact_distribution(self):
        # On Fig. 6a, P(0 -> 3) must be 6/8 = 0.75 and P(3 -> 0) = 2/8 = 0.25!
        cp = _build_fig6a()
        prob = extract_local_problem(cp, 0, 7)
        rng = random.Random(42)
        trials = 2000
        count_0_to_3 = 0
        for _ in range(trials):
            ori = sample_uniform_dag_extension(prob, rng)
            if ori[(0, 3)] == (0, 3):
                count_0_to_3 += 1
        frac = count_0_to_3 / trials
        self.assertGreater(frac, 0.71)
        self.assertLess(frac, 0.79)


class TestReactiveSolver(unittest.TestCase):
    def _unpruned_reactive_dp(self, cpdag, x, y, forbidden_edges):
        """Independent unpruned DP over ALL non-forbidden edges of H."""
        prob = extract_local_problem(cpdag, x, y)
        k = prob.num_nodes
        forb = set()
        for a, b in forbidden_edges:
            if a in prob.node_to_local and b in prob.node_to_local:
                la, lb = prob.node_to_local[a], prob.node_to_local[b]
                forb.add((min(la, lb), max(la, lb)))

        memo = {}

        def dp(undir, out_a, in_a):
            if out_a in memo:
                return memo[out_a]
            if is_state_solved(prob, undir, in_a, "ecai2024"):
                memo[out_a] = 0
                return 0
            best = INF
            for u in range(k):
                for v in range(u + 1, k):
                    if ((undir[u] >> v) & 1) and (u, v) not in forb:
                        s1 = orient_and_propagate(k, prob.adj_all, undir, out_a, in_a, u, v, True)
                        s2 = orient_and_propagate(k, prob.adj_all, undir, out_a, in_a, v, u, True)
                        h1 = dp(*s1)
                        h2 = dp(*s2)
                        h = INF if (h1 >= INF or h2 >= INF) else min(max(h1, h2) + 1, INF)
                        if h < best:
                            best = h
            memo[out_a] = best
            return best

        return dp(prob.undir, prob.out_arcs, prob.in_arcs)

    def test_reactive_matches_unpruned_dp_with_refused_edges(self):
        rng = random.Random(101)
        checked = 0
        for _ in range(80):
            nodes, arcs = generate_random_dag(12, 1.5, rng)
            cp = cpdag_from_dag(nodes, arcs)
            x, y = find_var_and_target(nodes, arcs, cp, rng=rng, mode="main_py", require_unidentifiable=True)
            if x == -1:
                continue
            prob = extract_local_problem(cp, x, y)
            if prob.num_edges > 6:
                continue
            edges = [
                (min(prob.orig_nodes[u], prob.orig_nodes[v]), max(prob.orig_nodes[u], prob.orig_nodes[v]))
                for u in range(prob.num_nodes)
                for v in range(u + 1, prob.num_nodes)
                if (prob.undir[u] >> v) & 1
            ]
            # Test empty U, 1 refused edge, and 2 refused edges
            for k_ref in (0, 1, min(2, len(edges))):
                refused = set(rng.sample(edges, k_ref))
                res = rank_edges_reactive(cp, x, y, forbidden_edges=refused, build_optimal_tree=True)
                ref_h = self._unpruned_reactive_dp(cp, x, y, refused)
                self.assertEqual(res.optimal_height, ref_h)
                # Ensure no refused edge is ever proposed in ranking
                for _, grp in res.ranking:
                    for e in grp:
                        self.assertNotIn(e, refused)
                if res.optimal_height < INF:
                    self.assertIsNotNone(res.optimal_tree)
                    self.assertEqual(res.optimal_tree.worst_case_depth(), res.optimal_height)
                checked += 1
        self.assertGreaterEqual(checked, 40)

    def test_fig6a_indirect_resolution_when_x_v3_refused(self):
        # On Fig. 6a with (0, 3) refused:
        # Worst case is INF (if X->V1 and X->V2, X-V3 remains undirected),
        # YET it IS still solvable (if V1->X or V2->X, Meek R1 forces X->V3)!
        cp = _build_fig6a()
        res = rank_edges_reactive(cp, 0, 7, forbidden_edges=[(0, 3)])
        self.assertTrue(res.is_solvable)
        self.assertEqual(res.optimal_height, INF)
        proposed = [e for _, grp in res.ranking for e in grp]
        self.assertNotIn((0, 3), proposed)
        self.assertEqual(set(proposed), {(0, 1), (0, 2), (1, 2)})


class TestMDPSolverProperties(unittest.TestCase):
    def test_property_i_prudent_max_matches_optimal_height_at_p0(self):
        """p=0, U=empty, conservative=True (max) => expected_cost == optimal_height."""
        rng = random.Random(2026)
        checked = 0
        strictly_less_expected = 0
        for _ in range(60):
            nodes, arcs = generate_random_dag(12, 1.5, rng)
            cp = cpdag_from_dag(nodes, arcs)
            x, y = find_var_and_target(nodes, arcs, cp, rng=rng, mode="main_py", require_unidentifiable=True)
            if x == -1:
                continue
            prob = extract_local_problem(cp, x, y)
            if prob.num_edges > 6:
                continue
            opt = rank_edges_optimized(cp, x, y)
            mdp_max = solve_mdp_unbudgeted(cp, x, y, p_abstain=0.0, conservative=True)
            mdp_exp = solve_mdp_unbudgeted(cp, x, y, p_abstain=0.0, conservative=False)
            self.assertAlmostEqual(mdp_max.p_succ, 1.0, places=9)
            self.assertAlmostEqual(mdp_max.expected_cost, float(opt.optimal_height), places=9)
            self.assertLessEqual(mdp_exp.expected_cost, mdp_max.expected_cost + 1e-9)
            if mdp_exp.expected_cost < mdp_max.expected_cost - 1e-6:
                strictly_less_expected += 1
            checked += 1
        self.assertGreaterEqual(checked, 15)
        self.assertGreater(strictly_less_expected, 0)

    def test_property_ii_fig6a_refused_x_v3_gives_psucc_half(self):
        """Fig. 6a with X - V3 refused and p = 0 => P_succ == 0.5 exactly.

        Proof: of the 8 DAG extensions of T_C(X):
        - 2 have V3 -> X (leaving X->V1, X->V2 forced, so V1, V2 never orient X-V3 -> FAIL)
        - 6 have X -> V3, of which 2 have X as source of triangle {X, V1, V2} (X->V1, X->V2 -> FAIL)
          and 4 have at least one of V1->X or V2->X (Meek R1 forces X->V3 -> SUCCESS!).
        Exact P_succ = 4 / 8 = 0.5!
        """
        cp = _build_fig6a()
        res = solve_mdp_unbudgeted(cp, 0, 7, p_abstain=0.0, forbidden_edges=[(0, 3)])
        self.assertAlmostEqual(res.p_succ, 0.5, places=9)
        for score in res.ranking:
            self.assertNotEqual(score.edge, (0, 3))
            self.assertAlmostEqual(score.p_succ, 0.5, places=9)

    def test_unbudgeted_psucc_invariant_to_edge_order(self):
        """Without a budget, EVERY root edge gives the exact same P_succ under #ext(G) weights."""
        cp_check = cpdag_from_dag(range(5), [(2, 1), (3, 1), (4, 2), (3, 0), (2, 3), (4, 1)])
        res_check = solve_mdp_unbudgeted(cp_check, 2, 4, p_abstain=0.3)
        self.assertAlmostEqual(res_check.p_succ, 0.82075, places=5)
        for score in res_check.ranking:
            self.assertAlmostEqual(score.p_succ, res_check.p_succ, places=9)

        # Verify on 20 random graphs too
        rng = random.Random(77)
        checked = 0
        for _ in range(60):
            nodes, arcs = generate_random_dag(10, 1.5, rng)
            cp = cpdag_from_dag(nodes, arcs)
            x, y = find_var_and_target(nodes, arcs, cp, rng=rng, mode="paper_random", require_unidentifiable=True)
            if x == -1:
                continue
            prob = extract_local_problem(cp, x, y)
            if prob.num_edges > 6:
                continue
            res = solve_mdp_unbudgeted(cp, x, y, p_abstain=0.3)
            for score in res.ranking:
                self.assertAlmostEqual(score.p_succ, res.p_succ, places=9)
            checked += 1
        self.assertGreaterEqual(checked, 10)

    def test_property_iv_and_v_monotonicity_and_early_stop(self):
        """P_succ is non-increasing in p and U, non-decreasing in B; hopeless states stop with cost 0."""
        cp = _build_fig6a()

        # Monotonicity in p (unbudgeted)
        ps = [solve_mdp_unbudgeted(cp, 0, 7, p_abstain=p).p_succ for p in (0.0, 0.2, 0.5, 0.8)]
        for a, b in zip(ps, ps[1:]):
            self.assertGreaterEqual(a, b - 1e-12)

        # Monotonicity in U
        p_u0 = solve_mdp_unbudgeted(cp, 0, 7, p_abstain=0.3, forbidden_edges=[]).p_succ
        p_u1 = solve_mdp_unbudgeted(cp, 0, 7, p_abstain=0.3, forbidden_edges=[(0, 3)]).p_succ
        p_u2 = solve_mdp_unbudgeted(cp, 0, 7, p_abstain=0.3, forbidden_edges=[(0, 3), (0, 1)]).p_succ
        self.assertGreaterEqual(p_u0, p_u1 - 1e-12)
        self.assertGreaterEqual(p_u1, p_u2 - 1e-12)

        # Monotonicity in budget B
        pb = [solve_mdp_budgeted(cp, 0, 7, budget=b, p_abstain=0.3).p_succ for b in (0, 1, 2, 3, 4)]
        for a, b in zip(pb, pb[1:]):
            self.assertLessEqual(a, b + 1e-12)
        self.assertAlmostEqual(pb[4], p_u0, places=9)

        # Early stopping when P(G, U, b) == 0: residual cost MUST be 0.0 and best_edge None!
        # Undirected triangle {0, 1, 2} with 1->3<-4 and 2->3<-4 (so 1->3 and 2->3 are directed):
        # Because 1 and 2 are adjacent, orienting any single edge triggers NO Meek rule on the
        # other blocking edge of X=0 => P(G, empty, 1) == 0 => cost MUST be 0.0!
        tri_two_exits = cpdag_from_dag(range(5), [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (4, 3)])
        res_hopeless = solve_mdp_budgeted(tri_two_exits, 0, 3, budget=1, p_abstain=0.2)
        self.assertEqual(res_hopeless.p_succ, 0.0)
        self.assertEqual(res_hopeless.expected_cost, 0.0)
        self.assertIsNone(res_hopeless.best_edge)

        # Also when all edges except an uninformative one are refused so P_succ(G, U) == 0
        res_dead = solve_mdp_unbudgeted(cp, 0, 7, p_abstain=0.2, forbidden_edges=[(0, 3), (0, 1), (0, 2)])
        self.assertEqual(res_dead.p_succ, 0.0)
        self.assertEqual(res_dead.expected_cost, 0.0)
        self.assertIsNone(res_dead.best_edge)


class TestSimulatorConsistency(unittest.TestCase):
    def test_unbudgeted_strategies_have_identical_resolution(self):
        """Without a budget, random / reactive_minimax / mdp must agree 100% on resolved/unresolved."""
        rng = random.Random(303)
        checked = 0
        for _ in range(40):
            nodes, arcs = generate_random_dag(14, 1.4, rng)
            cp = cpdag_from_dag(nodes, arcs)
            x, y = find_var_and_target(nodes, arcs, cp, rng=rng, mode="main_py", require_unidentifiable=True)
            if x == -1:
                continue
            prob = extract_local_problem(cp, x, y)
            if prob.num_edges > 6:
                continue
            ori = sample_uniform_dag_extension(prob, rng)
            known = sample_known_edges_uniform(cp, x, y, p_abstain=0.4, rng=rng)

            o_rand = simulate_episode(cp, x, y, ori, known, "random", p_model=0.4, budget=None, rng=random.Random(checked))
            o_re = simulate_episode(cp, x, y, ori, known, "reactive_minimax", p_model=0.4, budget=None)
            o_mdp = simulate_episode(cp, x, y, ori, known, "mdp", p_model=0.4, budget=None)

            self.assertEqual(o_rand.resolved, o_re.resolved)
            self.assertEqual(o_re.resolved, o_mdp.resolved)
            checked += 1
        self.assertGreaterEqual(checked, 15)

    def test_targeted_x_abstention_indirect_meek_resolution(self):
        """When X-V3 is refused on Fig. 6a and V1->X is known, reactive and MDP both resolve via Meek R1."""
        cp = _build_fig6a()
        ori = {(0, 3): (0, 3), (0, 1): (1, 0), (0, 2): (0, 2), (1, 2): (1, 2)}
        known = {(0, 1), (0, 2), (1, 2)}  # X - V3 is unknown!

        o_top1 = simulate_episode(cp, 0, 7, ori, known, "top1_strict")
        o_re = simulate_episode(cp, 0, 7, ori, known, "reactive_minimax")
        o_mdp = simulate_episode(
            cp,
            0,
            7,
            ori,
            known,
            "mdp",
            edge_p_model={(0, 3): 0.8, (0, 1): 0.1, (0, 2): 0.1, (1, 2): 0.1},
        )
        self.assertFalse(o_top1.resolved)  # top1 asks (0,3) and gives up!
        self.assertTrue(o_re.resolved)     # falls back to (0,1), gets 1->0, Meek R1 forces 0->3!
        self.assertTrue(o_mdp.resolved)    # anticipates high refusal on (0,3)!
        # Verify targeted sampler helper works cleanly
        k_t = sample_known_edges_targeted_x(cp, 0, 7, p_incident_x=0.9, p_other=0.0, rng=random.Random(1))
        self.assertIn((1, 2), k_t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
