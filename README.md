# RL Hands-On: A Pragmatic Book

## Project Summary and Goals

The Project: A highly practical, hands-on teaching book for modern Reinforcement Learning (RL), utilizing NumPy, PyTorch, and JAX. The curriculum rejects heavy mathematical theory, legacy algorithms, and computationally expensive computer vision (pixel-based) tasks. Instead, it relies entirely on state-vector inputs and verifiable tasks running locally or in Google Colab.

The Goals: 
1. Master Rapid Iteration: Teach the reader to operate within a strict "2000-epoch constraint," forcing them to focus on sample efficiency, algorithmic improvements, and debugging rather than waiting hours for convergence. The work loop is: *run, evaluate, hypothesize, iterate.*
2. Build Progressive Complexity: Guide the reader from basic tabular methods (Tic-Tac-Toe) through tree search, massive parallelization (JAX), continuous control (PPO), and complex multi-agent dynamics (cooperation, competition, hidden roles).
3. Culminate in LLM Reasoning: Use the foundational RL skills (specifically Actor-Critic/PPO) to fine-tune a language model on a verifiable mathematical reasoning task (GSM8K), mirroring modern AI research paradigms.

Briefly establish in the introduction that all code is designed for a local GPU setup or a Colab notebook, utilizing direct state-vector inputs to ensure compute is spent on RL logic, not computer vision.

---

### Table of Contents

- Introduction: The 2000-Epoch Constraint and the Experimental Loop
- Chapter 1: Foundations: State-Spaces and Rapid Iteration
- Chapter 2: Planning and Tree Search Integration
- Chapter 3: Constraint Environments, Imitation, and State Scaling
- Chapter 4: Continuous Control, Actor-Critic, and Generalization
- Chapter 5: Imperfect Information and Competitive Dynamics
- Chapter 6: Cooperative Multi-Agent Optimization
- Chapter 7: Asymmetric Information and Hidden Roles
- Chapter 8: Verifiable Reasoning in Language Models

---

### Chapter Summaries

#### Chapter 1: Foundations: State-Spaces and Rapid Iteration
Establishes the core methodology. The primary mechanism is a rapid iterative cycle: run experiment, evaluate results, formulate changes, iterate. Training is strictly constrained to 2000 epochs to force a focus on algorithmic efficiency and fast feedback. 
-   Environment & Baseline: Tic Tac Toe. The baseline agent executes random actions.
-   Iteration Loop: Initial experiments implement tabular Q-learning utilizing NumPy. Subsequent iterations introduce a simple feedforward neural network using PyTorch. Metrics track win rate and draw rate against the baseline.
-   Hugging Face Dataset: `fczaja/tic-tac-toe` (or similar exhaustive state-action pair datasets). Used for offline evaluation to instantly check the agent's proposed moves against known optimal play without running a full simulation.

#### Chapter 2: Planning and Tree Search Integration
Pure deep learning struggles with sample efficiency. This chapter introduces Monte Carlo Tree Search (MCTS) as a structural necessity before moving to complex multi-agent scenarios. 
-   Environment & Baseline: Scaling up slightly to Connect 4. The baseline is the pure PyTorch DQN from Chapter 1, which will fail to converge within the 2000-epoch limit.
-   Iteration Loop: We integrate MCTS with PyTorch neural networks (an AlphaZero-lite architecture). The loop focuses on tuning the exploration parameter (UCB) and simulation depth to find the sweet spot where the agent learns effectively within the tight epoch budget.
-   Hugging Face Dataset: `Zeta-Alpha/connect4-expert-moves`. Used to benchmark the MCTS rollouts and verify that the search algorithm is converging on valid tactical moves before the neural network is even trained.

#### Chapter 3: Constraint Environments, Imitation, and State Scaling
Transitions to logic-based environments where random exploration is heavily punished. The state space complexity significantly increases, and JAX is introduced to vectorize the environment for massive parallelization.
-   Environment & Baseline: Sudoku. The baseline is a standard backtracking algorithmic solver. 
-   Iteration Loop: The 2000-epoch limit makes randomly exploring Sudoku impossible. We introduce *Imitation Learning (Behavioral Cloning)- to bootstrap the network using the baseline solver. We iterate on reward shaping formulations, specifically comparing penalties for invalid placements against rewards for completing rows. JAX handles environment throughput to keep feedback fast.
-   Hugging Face Dataset: `brianarbuckle/sudoku` (contains millions of solved puzzles). We use this to pre-train the PyTorch/JAX model via Behavioral Cloning, bypassing random initialization and saving precious epochs.

#### Chapter 4: Continuous Control, Actor-Critic, and Generalization
Isolates the Actor-Critic architecture (specifically PPO) in a dedicated environment before applying it to LLMs later. We transition to continuous states and actions, discarding discrete grids.
-   Environment & Baseline: Physics simulations using JAX and Brax (e.g., Ant or HalfCheetah state-vector variants). Baseline is a random continuous-action generator.
-   Iteration Loop: We implement PPO. The experimental loop tunes value function clipping and advantage normalization. To test robustness, we introduce *Procedural Generation- (altering gravity or limb mass per seed) to ensure the agent is generalizing its continuous control policy rather than memorizing a specific physics seed.
-   Hugging Face Dataset: `edbeeching/decision_transformer_gym_replay` or `D4RL` continuous control datasets. Used to evaluate our online PPO agent's sample efficiency against established offline baseline trajectories.

#### Chapter 5: Imperfect Information and Competitive Dynamics
Introduces partial observability and competitive multi-agent structures.
-   Environment & Baseline: Simplified Poker variants (Leduc/Kuhn) scaling toward Texas Hold'em. The baseline is a static, rule-based heuristic agent.
-   Iteration Loop: The loop applies Counterfactual Regret Minimization (CFR) and deep RL variants using PyTorch. Iterations evaluate exploitation vulnerability and policy stability during self-play. Performance evaluation relies on expected value generated over a fixed evaluation set of hands post-training.
-   Hugging Face Dataset: `AI-Lab-Makerere/poker-hands` (or UCI Poker hand datasets). Used to map out statistical probabilities of hand strengths, helping to explicitly define the expected value (EV) evaluation metrics.

#### Chapter 6: Cooperative Multi-Agent Optimization
Adapts the framework to cooperative environments where multiple agents must coordinate under time constraints to maximize a shared reward scalar.
-   Environment & Baseline: Overcooked (grid-based, state-vector representation). The baseline utilizes independent deep Q-learning agents with no shared state representation.
-   Iteration Loop: Experiments shift to Centralized Training with Decentralized Execution (CTDE) architectures. JAX parallelizes the complex multi-agent environment mechanics. Iterations within the 2000-epoch budget test the efficacy of communication channels and variations in reward credit assignment (who gets the reward when a dish is served?).
-   Hugging Face Dataset: `Human-Centered-AI/overcooked` (or similar multi-agent interaction logs). Used to analyze human-human coordination patterns and set a ceiling for performance metrics.

#### Chapter 7: Asymmetric Information and Hidden Roles
Agents now have distinct, hidden roles, asymmetric information, and conflicting victory conditions. 
-   Environment & Baseline: Werewolf. The baseline employs randomized voting and rule-based role-action selection.
-   Iteration Loop: Experiments utilize Recurrent Neural Networks (RNNs) or lightweight Transformers in PyTorch to process sequential action history and voting patterns. The iteration loop models deception and deduction. Iterations adjust the observation space representation and test behavioral regularizations to improve informed vs. uninformed win rates.
-   Hugging Face Dataset: `light-weaver/werewolf-chat` (or Mafia/Avalon text-log datasets). While our environment uses state vectors, we use these text-log datasets to extract typical voting distributions and betrayal frequencies to formulate realistic behavioral evaluation metrics.

#### Chapter 8: Verifiable Reasoning in Language Models
Applies the established reinforcement learning loop, explicitly leaning on the isolated PPO mechanics from Chapter 4, to language model reasoning. The objective is generating mathematically verifiable solutions.
-   Environment & Baseline: Mathematical reasoning via prompt-generation environments. The baseline is a small-parameter pre-trained language model executing zero-shot reasoning.
-   Iteration Loop: Experiments apply policy gradient methods (PPO) using a deterministic rule-based Python verifier to supply the reward signal. PyTorch and JAX handle tensor operations for model fine-tuning. The iterative loop evaluates learning rate adjustments, KL divergence penalties, and reward function scaling on final answer accuracy over short, constrained training runs.
-   Hugging Face Dataset: `openai/gsm8k` (Grade School Math 8K). Serves as the primary training and evaluation environment, providing the exact prompts and verifiable numeric answers needed for the rule-based reward signal.

---

[Other Chapter Ideas](other_chapters.md)
