"""Post-publication extension: modeling expert abstention ("I don't know").

Kept cleanly separate from `src/targeted_causal/` (the ECAI 2024 core).
Modules:
- `reactive.py`: Reactive minimax solver with refused edges U (forbidden edges
  remain in the graph so Meek R1–R4 can still orient them indirectly).
- `mdp.py`: Exact DAG-extension counting `#ext(G)` and exact MDP solver for
  both unbudgeted (minimize expected solicitations) and budgeted (maximize
  resolution probability P_succ, then minimize expected cost) regimes.
- `simulator.py`: Paired simulation benchmark comparing Top-1 strict, Random,
  Reactive Minimax, and MDP against an imperfect expert oracle.
"""

from .mdp import (
    MDPActionScore,
    MDPResult,
    count_dag_extensions,
    sample_uniform_dag_extension,
    solve_mdp_budgeted,
    solve_mdp_unbudgeted,
)
from .reactive import (
    ReactiveRankingResult,
    ReactiveTreeNode,
    is_solvable_without_forbidden,
    rank_edges_reactive,
)

__all__ = [
    "MDPActionScore",
    "MDPResult",
    "ReactiveRankingResult",
    "ReactiveTreeNode",
    "count_dag_extensions",
    "is_solvable_without_forbidden",
    "rank_edges_reactive",
    "sample_uniform_dag_extension",
    "solve_mdp_budgeted",
    "solve_mdp_unbudgeted",
]
