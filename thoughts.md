
# Thoughts and Plan — RL Experiment Book

Purpose
------
This file captures a focused, actionable plan for the RL experiment book: clear audience and constraints, a prioritized chapter list, concrete experiment designs per chapter, dataset suggestions, reproducibility rules, and immediate next steps.

Audience & Constraints
----------------------
- Target reader: intermediate ML practitioners with basic PyTorch/JAX familiarity.
- Compute & scope: modest resources (single GPU or cloud instance), prefer short experiments (default: 2,000 training epochs or equivalent sample budget where epochs don't apply).
- Data type: state vectors only (no pixel-based experiments unless explicitly requested).
- Frameworks: primary implementations in PyTorch and JAX (Brax for fast continuous control), supporting NumPy for minimal examples.

High-level goals
----------------
- Teach experimental design and reproducibility for RL.
- Demonstrate core RL algorithms with reproducible baselines.
- Showcase model-based methods (world models), planning (MCTS/MuZero-style), and LLM-assisted reasoning where appropriate.
- Emphasize fast iteration and clear evaluation metrics.

Prioritized Chapter List (concise)
---------------------------------
1. Foundations: Tabular & Simple Policy Gradients
	- Environment: Tic-Tac-Toe (state vector board representation)
	- Baselines: random, tabular Q-learning, REINFORCE with PyTorch MLP
	- Dataset (offline pretrain): fczaja/tic-tac-toe (or synthetic generator)
	- Metrics: win-rate vs random, sample efficiency curve

2. Planning & Search: MCTS + AlphaZero-lite
	- Environments: Tic-Tac-Toe, Connect4
	- Approach: MCTS + small neural net value/policy heads (AlphaZero-lite)
	- Bootstrapping: supervised imitation dataset for initial policy (if available)
	- Metrics: Elo-like rating, playouts-per-move vs performance

3. Constraint Solving: Sudoku as RL/IL hybrid
	- Environment: Sudoku (state vector representation of cells and constraints)
	- Baselines: backtracking solver, behavioral cloning (BC), DQN or policy-gradient hybrid
	- Dataset: brianarbuckle/sudoku or Kyubyong/sudoku
	- Metrics: puzzle completion rate, moves-to-solution

4. Continuous Control: Actor-Critic & PPO (Brax)
	- Environments: Brax Walker/Ant or gym-compatible state only tasks
	- Algorithms: PPO, A2C, SAC (optional) in JAX/PyTorch
	- Offline baseline: D4RL (or HF D4RL mirrors) for initial evaluation
	- Metrics: episodic return, stability across seeds

5. Imperfect Information: Poker / CFR comparison
	- Environments: simplified Leduc/Kuhn Poker or small-scale poker simulator
	- Baselines: CFR (rule-based) vs deep RL (policy gradients + opponent modeling)
	- Datasets: synthetic poker hands or HF ports where available
	- Metrics: exploitability, head-to-head win-rate

6. Human-centric Multi-agent: Overcooked & Coordination
	- Environment: Overcooked-like episodic tasks (state vectors for agent/objects)
	- Approach: centralized training / decentralized execution; reward shaping and curricula
	- Dataset: Human trajectory datasets (Human-Centered-AI/overcooked if available)
	- Metrics: task completion time, cooperation index

7. Social Deduction: Werewolf (lightweight text + actions)
	- Scope: simplified turn-based social deduction using structured state (roles, votes)
	- Approach: supervised dialogue analysis + policy learning for role strategies
	- Dataset candidates: hpi-nlp/werewolf-mafia-corpus or synthetic logs
	- Metrics: success rate for different roles, interpretability of policies

8. World Models & Dreaming: Dreamer-like experiments
	- Task: short-horizon continuous control + long-horizon planning examples
	- Approach: DreamerV3 / TransDreamer ideas — train latent dynamics, validate in imagined rollouts
	- Experiments: ablation on symlog/normalization and residual stability techniques
	- Metrics: model prediction error, policy transfer performance

9. LLM-Assisted Reasoning & Verification
	- Task: math puzzles (GSM8K-like) or stepwise planning tasks where LLMs propose plans and a verifier checks them
	- Datasets: openai/gsm8k, hendrycks/competition_math
	- Approach: RLHF/PPO sketch and verifiable rollout checks (small-scale demos)
	- Metrics: verifier accuracy, downstream task success

10. Advanced Topics & Tools (appendix)
	- Short entries: Offline RL (CQL), Curriculum Learning, Intrinsic Motivation (RND), HRL sketches, GNNs for structured problems

Experiment template (per chapter)
-------------------------------
- Objective: concise sentence describing what the experiment verifies.
- Environment & representation: name and exact state vector used.
- Baselines: 1–2 deterministic baselines and 1–2 learned methods.
- Dataset(s): exact HF id or generator script.
- Metrics: primary metric, secondary metrics, and plotting conventions.
- Hyperparameters: learning rate, batch size, epochs (default: 2,000), seed list (e.g., [0,1,2,3,4]).
- Reproducibility checklist: random seeds, env version, deterministic flags, config saved, requirements.txt, Dockerfile/conda spec (optional).

Implementation notes
--------------------
- Use small, well-documented reference implementations first (NumPy → PyTorch/JAX).
- Prefer deterministic, unit-testable environment wrappers and fixed-seed runs for CI.
- For world models and deep nets: stabilize via LayerNorm, skip connections, SiLU/Swish activations, symlog transforms for targets where appropriate.
- Keep training loops modular (train/eval/checkpoint) and log to a common format (TensorBoard/Weights & Biases-friendly).

Datasets (initial HF candidates)
--------------------------------
- Tic-Tac-Toe: fczaja/tic-tac-toe or synthetic generator
- Sudoku: brianarbuckle/sudoku or Kyubyong/sudoku
- Math reasoning: openai/gsm8k, hendrycks/competition_math
- Continuous control / offline: D4RL mirrors (via HF or local mirroring), edbeeching/decision_transformer_gym_replay
- Overcooked trajectories: Human-Centered-AI/overcooked (if accessible)

Reproducibility & evaluation standards
-------------------------------------
- Always run N seeds (recommend 5) and report mean ± std.
- Save exact configuration and random seeds with each checkpoint.
- Make plotting scripts that reproduce key figures from raw logs.
- Include small unit tests for environment step and reward calculations.

Immediate next steps
--------------------
1. Confirm or reorder the prioritized chapter list.
2. For chapters 1–4, pin exact dataset HF ids or add small synthetic generators.
3. Scaffold repository structure: `experiments/`, `envs/`, `notebooks/`, `references/`.
4. Implement Chapter 1 reference code (Tic-Tac-Toe): generator, tabular baselines, PyTorch MLP baseline.

If you'd like, I can scaffold the repository directories and create the Chapter 1 reference implementation next.

---

Backlinks
---------
See the project README for high-level context: [README.md](README.md)

