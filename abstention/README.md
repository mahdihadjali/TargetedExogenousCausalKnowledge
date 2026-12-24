# Expert Abstention Extension (Post-Publication)

This folder contains a standalone, post-publication extension to the ECAI 2024 code in `src/targeted_causal/`, modeling an imperfect expert who may answer **"I don't know"** on some edges.

## Design Highlights

- **Kept separate from the ECAI 2024 core**: imports read-only graph utilities and Meek R1–R4 from `src/targeted_causal/` without modifying it.
- **Readable, explicit Python**: avoids cryptic bit-twiddling so each module can be read directly alongside the paper and equations.
- **Coherent DAG-extension probabilities**: rather than assigning an inconsistent 50/50 split per edge, orientations are weighted by the exact fraction of compatible DAG extensions $\pi_d(G, e) = \#ext(G_d) / \#ext(G)$.
- **Two optimization regimes**:
  - **Unbudgeted** (`solve_mdp_unbudgeted`): minimizes expected solicitations, stopping immediately with residual cost `0` once $P_{\text{succ}}(G, U) = 0$.
  - **Budgeted** (`solve_mdp_budgeted`, budget $b$): maximizes resolution probability $P(G, U, b)$, breaking ties by minimizing expected cost, and stopping immediately with residual cost `0` once $P(G, U, b) = 0$.

## Modules

- `reactive.py`: reactive minimax solver with refused edges $U$ (`rank_edges_reactive`) and exact solvability check (`is_solvable_without_forbidden`).
- `mdp.py`: exact `#ext(G)` counter (`count_dag_extensions`), uniform DAG-extension sampler (`sample_uniform_dag_extension`), and exact unbudgeted/budgeted MDP solvers (`solve_mdp_unbudgeted`, `solve_mdp_budgeted`).
- `simulator.py`: paired simulation benchmark (`run_paired_abstention_benchmark`) comparing `top1_strict`, `random`, `reactive_minimax`, and `mdp`.
- `test_abstention.py`: unit test suite validating `#ext(G)`, reactive DP parity, $P_{\text{succ}}$ order-invariance, monotonicity, early stopping, and simulator consistency.

## Usage

```bash
# Run abstention unit tests
PYTHONPATH=src:. python -m unittest discover -s abstention -v

# Run a paired abstention simulation benchmark
PYTHONPATH=src:. python -m abstention.simulator
```
