# Chapter Rubrics

A structured rubric for every chapter. Each rubric defines what we're doing, why, how we'll know it's working, and where the reader can go next on their own.

---

## Rubric Template

For reference — every chapter answers these questions:

| Section | Question |
|---|---|
| **Goal** | What does the reader walk away knowing how to do? |
| **Environment** | What game/task are we training in? Why this one? |
| **Baseline** | What's the dumbest possible agent? What score does it get? |
| **Data** | What Hugging Face dataset (or other source) do we use for offline eval or bootstrapping? |
| **Algorithms** | What RL algorithms do we implement, and in what order? |
| **PyTorch → JAX Path** | How does the chapter transition from PyTorch to JAX? What's the porting strategy? |
| **Metrics & Plots** | What do we measure? What plots do we generate? |
| **Success Criteria** | What numbers/behaviors constitute "done, it works"? |
| **Failure Modes** | What does it look like when things go wrong? How do you diagnose? |
| **Performance Focus** | What's the computational bottleneck and how do we address it? |
| **Go Deeper** | Papers, projects, and rabbit holes for the self-guided reader. |

---

## Chapter 1: Foundations — State-Spaces and Rapid Iteration

### Goal
Internalize the Build → Run → Evaluate → Improve loop. Understand tabular vs. function approximation tradeoffs. Port a training pipeline from NumPy/PyTorch to JAX.

### Environment
**Tic-Tac-Toe.** 9-cell board, flat state vector, fully observable, solved game. Chosen because a known-optimal strategy exists — every suboptimal agent move is provably wrong, making debugging unambiguous.

### Baseline
Random agent sampling uniformly from legal moves. Expected: ~58% win rate as X, ~29% as O, ~13% draws. This is the floor.

### Data
- **`fczaja/tic-tac-toe`** (Hugging Face) — Exhaustive state → optimal-action mappings. Used as an offline oracle: compare the agent's chosen move against known-optimal play without simulating full games.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Random baseline | NumPy | Establish measurement floor |
| 2 | Tabular Q-learning | NumPy | Explore-exploit, fast convergence on small state spaces |
| 3 | DQN (feedforward) | PyTorch | Function approximation; why it's harder here |
| 4 | Tuned DQN + offline eval | PyTorch | Hyperparameter sensitivity, richer evaluation |
| 5 | Tabular Q-learning (JAX port) | JAX | Pure functions, `jit`, explicit RNG |
| 6 | Vectorized tabular Q + `vmap` | JAX | 512× parallel games, same epoch budget |
| 7 | DQN (Equinox + Optax) | JAX | End-to-end GPU pipeline |

### PyTorch → JAX Path
1. **Rewrite the environment as pure functions** — no classes, no mutation, explicit state in/state out.
2. **Replace `dict` Q-table with `jnp.ndarray`** — indexed by board hash (base-3 encoding). Required for `jit` compatibility.
3. **Replace `np.random` with `jax.random.PRNGKey`** — explicit key splitting before every stochastic call.
4. **Replace Python `if/for` with `jax.lax.cond`/`jax.lax.scan`** — data-independent control flow for `jit`.
5. **Vectorize with `vmap`** — add a batch dimension to `GameState`, apply `vmap(step)` to run N games per call.
6. **Replace `torch.nn` with Equinox, `torch.optim` with Optax** — same architecture, different API surface.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Win rate vs. random (as X and O) | Can the agent exploit a weak opponent? |
| Draw rate vs. optimal | Is the agent actually playing well, or just beating bad opponents? |
| Optimal move accuracy (offline) | Per-position correctness against known-optimal dataset |
| Invalid move rate | Is the state representation working at all? |
| Q-table coverage | What % of valid states have been visited? |
| Wall-clock time per epoch | Throughput comparison: NumPy → PyTorch → JAX → JAX+vmap |

**Plots:**
- Win rate vs. epoch (per iteration, overlaid)
- Optimal move accuracy vs. epoch
- Epsilon decay schedule overlaid on win rate
- Q-table size growth over training
- Loss curve (DQN iterations)
- Games per second: serial vs. vmap
- 5-way comparison: all iterations on one chart

### Success Criteria
- Tabular Q-learning: **≥95% win rate vs. random** as X within 2000 epochs.
- Tuned DQN: **≥93% win rate vs. random** as X, **≥60% optimal move accuracy** offline.
- JAX vmap tabular: **≥90% optimal move accuracy** (benefiting from 512× more games).
- JAX DQN: **≥85% optimal move accuracy**, wall-clock under 10 seconds for 2000 epochs.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Win rate stuck at ~58% (X) or ~29% (O) | Agent not learning; equivalent to random | Check reward signal, verify Q-updates are firing |
| Win rate oscillates wildly | Epsilon too high, or learning rate too aggressive | Slow epsilon decay, reduce LR |
| DQN worse than tabular | Overparameterized, insufficient data for generalization | Shrink architecture, increase replay buffer utilization |
| JAX `jit` errors about traced values | Python control flow inside jitted function | Replace `if/for` with `lax.cond`/`lax.scan` |
| `vmap` shape errors | Inconsistent batch dimensions in `GameState` | Ensure every field has leading batch dim |
| Optimal move accuracy high, win rate low | Agent plays optimally but opponent handling is bugged | Check game logic for off-by-one in turn order |

### Performance Focus
- **Bottleneck (Exp 01):** Serial game execution — one game per epoch.
- **Solution:** `vmap` vectorization in Exp 02 → 512 games per epoch.
- **Bottleneck (Exp 02):** JIT warmup on first call (~2–5s). Not a real issue after amortization.
- **Key metric:** Games per second. NumPy serial (~1K/s) → JAX serial (~5K/s) → JAX vmap (~500K/s).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [Sutton & Barto, Ch. 1–6](http://incompleteideas.net/book/the-book.html) | The canonical textbook treatment of tabular methods, if you want the theory behind what we just coded. |
| [Playing Atari with Deep Reinforcement Learning (Mnih et al., 2013)](https://arxiv.org/abs/1312.5602) | The DQN paper. Our Iteration 3 is a tiny version of this. See how the same architecture scales to 49 Atari games. |
| [Human-level control through deep RL (Mnih et al., 2015)](https://www.nature.com/articles/nature14236) | The Nature follow-up. Introduced target networks and experience replay — the exact techniques we used. |
| [JAX documentation — `vmap` tutorial](https://jax.readthedocs.io/en/latest/jax-101/03-vectorization.html) | The official guide to JAX's auto-vectorization. Goes deeper than our "JAX in 5 Minutes" section. |
| [PureJaxRL (Lu et al., 2022)](https://github.com/luchris429/purejaxrl) | End-to-end RL training pipelines in pure JAX. Our Exp 02 is a simplified version of this approach. |
| [Equinox documentation](https://docs.kidger.site/equinox/) | The neural network library we use. Excellent tutorials on JAX's functional paradigm. |
| **Project idea:** Implement board symmetry augmentation (8 symmetries) and measure the effect on optimal move accuracy with ≤500 epochs. Can you match 2000-epoch performance in 250? | |

---

## Chapter 2: Planning and Tree Search Integration

### Goal
Understand why pure deep RL fails on medium-complexity games within 2000 epochs, and how Monte Carlo Tree Search (MCTS) rescues sample efficiency by combining learned evaluation with principled exploration.

### Environment
**Connect 4.** 6×7 grid, ~4.5 trillion reachable states, solved game (first player wins with perfect play). Chosen because it's too large for tabular methods but small enough for tree search to make meaningful progress in 2000 epochs.

### Baseline
The Chapter 1 DQN, applied directly to Connect 4. Expected to fail — convergence in 2000 epochs is impractical without search. This failure motivates the chapter.

### Data
- **`Zeta-Alpha/connect4-expert-moves`** (Hugging Face) — Expert state → move pairs. Used to benchmark MCTS rollout quality and validate the search tree is finding tactically sound moves before neural network training.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | DQN from Ch1 (fails) | PyTorch | Prove the need for search |
| 2 | Pure MCTS (no neural net) | NumPy/JAX | Tree search fundamentals, UCB exploration |
| 3 | MCTS + neural value/policy net | PyTorch | AlphaZero-lite: learned evaluation guides search |
| 4 | MCTS + neural net (JAX) | JAX | Parallel MCTS rollouts, JIT-compiled tree operations |

### PyTorch → JAX Path
1. **Port the Connect 4 environment** — same pure-function pattern as Ch1.
2. **Vectorize MCTS simulations** — each simulation is independent; `vmap` over the simulation batch.
3. **Port the policy/value network to Equinox** — identical architecture, different API.
4. **Key challenge:** Tree data structures in JAX. Use fixed-size node arrays (pre-allocated) rather than dynamic Python dicts. Represent the search tree as parallel arrays: `parent`, `children`, `visit_count`, `value_sum`, `prior`.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Win rate vs. random | Low bar — should be near 100% for any search-based agent |
| Win rate vs. Ch1 DQN (applied to C4) | Does search outperform pure learning? |
| Win rate vs. expert dataset moves | Are we finding optimal moves? |
| MCTS simulations per second | Throughput of the search routine |
| Policy accuracy (top-1 match with expert) | Does the neural network guide MCTS toward good moves? |
| Win rate as Player 1 vs. self | First player should converge toward winning |

**Plots:**
- Win rate vs. epoch: DQN alone vs. MCTS vs. MCTS+NN
- UCB exploration constant sweep (c = 0.5, 1.0, 1.5, 2.0) vs. win rate
- Search depth histogram: how deep does MCTS look in practice?
- Policy loss and value loss over training
- MCTS simulations/sec: Python vs. JAX

### Success Criteria
- Pure MCTS: **≥80% win rate vs. random** with 100 simulations/move.
- MCTS + neural net: **≥90% win rate vs. random**, **≥60% top-1 policy accuracy** vs. expert data.
- JAX MCTS: same quality, **≥5× throughput** over Python MCTS.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| DQN converges on C4 (shouldn't) | Bug — probably not training enough | Verify it's actually 2000 epochs, not more |
| MCTS always picks same column | UCB constant too low (exploitation) | Increase exploration constant c |
| MCTS too slow on CPU | Python loop overhead in simulation | Port simulation loop to JAX `lax.while_loop` |
| NN+MCTS worse than pure MCTS | Neural net providing bad priors | Check that policy head is trained on MCTS visit counts, not raw outcomes |
| Value predictions all ~0 | Value head not learning | Verify reward propagation through search tree; check for gradient flow |

### Performance Focus
- **Bottleneck:** MCTS simulation speed. Each move requires 100–800 simulations, each simulation traverses the tree.
- **Solution:** Vectorize simulations across the batch dimension. Pre-allocate tree nodes as fixed-size JAX arrays. JIT-compile the entire select → expand → evaluate → backup loop.
- **Key metric:** Simulations per second. Python loops (~500/s) → JAX `lax.while_loop` (~50K/s).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [Mastering the game of Go with deep RL and tree search (Silver et al., 2016)](https://www.nature.com/articles/nature16961) | The original AlphaGo paper. Our architecture is a stripped-down version of this. |
| [Mastering Chess and Shogi by Self-Play (Silver et al., 2017)](https://arxiv.org/abs/1712.01815) | AlphaZero. Generalizes AlphaGo to any two-player game. Directly relevant — Connect 4 is an easier version of their setting. |
| [MuZero (Schrittwieser et al., 2020)](https://arxiv.org/abs/1911.08265) | Extends AlphaZero by learning a world model, eliminating the need for a perfect simulator. |
| [Gumbel AlphaZero (Danihelka et al., 2022)](https://arxiv.org/abs/2104.06303) | Improves MCTS action selection using Gumbel-Top-k sampling. More sample-efficient search. |
| [A Survey of Monte Carlo Tree Search Methods (Browne et al., 2012)](https://ieeexplore.ieee.org/document/6145622) | Comprehensive survey of MCTS variants, enhancements, and applications. |
| **Project idea:** Implement a progressive widening scheme where MCTS expands only the top-K actions per node (K grows with visit count). Measure whether this improves search depth within a fixed simulation budget. | |

---

## Chapter 3: Constraint Environments, Imitation, and State Scaling

### Goal
Learn when and how to bootstrap an RL agent with supervised pre-training (behavioral cloning) for environments where random exploration is catastrophically inefficient. Scale state spaces 10× beyond Connect 4 using JAX parallelization.

### Environment
**Sudoku.** 9×9 board, 81 cells, constraint-satisfaction problem. Chosen because random exploration fills invalid cells immediately — the agent needs a smarter starting point. State space is enormous (~6.7 × 10²¹ completed grids).

### Baseline
A standard backtracking algorithmic solver. It always finds the correct solution but provides no learning signal — it's a behavioral cloning teacher, not an RL agent.

### Data
- **`brianarbuckle/sudoku`** (Hugging Face) — Millions of (puzzle, solution) pairs. Used for behavioral cloning pre-training and for evaluating the agent's proposed placements against known solutions.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Random placement agent (fails) | NumPy | Show that random exploration is hopeless |
| 2 | Behavioral cloning from solver | PyTorch | Supervised pre-training; bootstrap the policy |
| 3 | Fine-tune with RL (reward shaping) | PyTorch | Iterate on: penalty for invalid placement vs. reward for row completion |
| 4 | Vectorized BC + RL pipeline | JAX | Scale: 1024 parallel Sudoku environments |

### PyTorch → JAX Path
1. **Port the Sudoku environment** — constraint checking as array operations (no Python loops). Key: vectorize row/col/box validity checks.
2. **Port the BC training loop** — straightforward; cross-entropy loss on action prediction.
3. **Port the RL fine-tuning loop** — replay buffer on GPU, same pattern as Ch1 Exp02.
4. **Key challenge:** Reward shaping in JAX. Reward functions must be pure — no global counters tracking "rows completed so far." Compute reward entirely from `(old_state, action, new_state)`.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| % of valid placements per game | Is the agent respecting Sudoku constraints? |
| % of puzzles fully solved | End-to-end success rate |
| Constraint violations per game | How often does the agent break row/col/box rules? |
| BC accuracy (pre-trained model) | How well does supervised learning clone the solver? |
| RL improvement over BC-only | Does RL fine-tuning add value, or does BC alone suffice? |

**Plots:**
- Valid placement rate vs. epoch: random vs. BC vs. BC+RL
- Constraint violations vs. epoch (should drop to ~0)
- Reward shaping comparison: penalty-only vs. reward-only vs. mixed
- Puzzle completion rate by difficulty (easy/medium/hard)
- Wall-clock comparison: PyTorch vs. JAX vectorized

### Success Criteria
- BC-only: **≥70% valid placements**, **≥30% puzzle completion** on easy puzzles.
- BC+RL fine-tuned: **≥90% valid placements**, **≥60% puzzle completion** on easy, **≥30%** on hard.
- JAX pipeline: same quality, **≥10× throughput** over PyTorch.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Random agent: 0% completion | Expected — this is why we need BC | Proceed to iteration 2 |
| BC model copies solver but can't generalize | Overfitting to training puzzles | Add dropout, use more diverse puzzle set |
| RL fine-tuning makes BC model worse | Reward signal too noisy or misaligned | Reduce RL learning rate, use KL penalty to anchor near BC policy |
| JAX constraint checker disagrees with NumPy | Off-by-one in box index calculation | Unit test: compare outputs on 1000 random boards |
| Completion rate plateaus at ~40% | Reward shaping rewards partial progress but not the final push | Add a completion bonus (large reward for placing the last valid cell) |

### Performance Focus
- **Bottleneck:** Sudoku has 81 cells — games are ~10× longer than Tic-Tac-Toe or Connect 4. Each step requires constraint validation.
- **Solution:** Vectorize constraint checks as JNP array operations (no Python loops). Use `vmap` over 1024 environments. Pre-compute row/col/box membership masks once.
- **Key metric:** Steps per second. PyTorch serial (~2K/s) → JAX vmap 1024 (~500K/s).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [DAgger: A Reduction of Imitation Learning (Ross et al., 2011)](https://arxiv.org/abs/1011.0686) | Behavioral cloning has distribution shift problems. DAgger fixes them by querying the expert on the agent's visited states. Directly applicable here. |
| [Reward Shaping (Ng et al., 1999)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf) | The original paper on potential-based reward shaping. Proves conditions under which shaping doesn't change the optimal policy. |
| [SATNet: Bridging Deep Learning and Logical Reasoning (Wang et al., 2019)](https://arxiv.org/abs/1905.12149) | Uses differentiable SAT solvers for Sudoku. A completely different approach — neural network that solves constraints by construction. |
| [Recurrent Relational Networks (Palm et al., 2018)](https://arxiv.org/abs/1711.08028) | Solves Sudoku with message-passing neural networks. The relational structure mirrors the row/col/box constraints. |
| **Project idea:** Implement DAgger — run the BC-trained agent, record where it diverges from the solver, add those (state, expert_action) pairs back to the training set, and retrain. Measure how many DAgger rounds it takes to hit 95% completion. | |

---

## Chapter 4: Continuous Control, Actor-Critic, and Generalization

### Goal
Master Proximal Policy Optimization (PPO) in a continuous-action environment. Understand the Actor-Critic split, advantage estimation, and policy clipping. This is the foundation for Chapter 8 (LLM fine-tuning).

### Environment
**Brax physics environments** (Ant, HalfCheetah — state-vector variants). Continuous states (positions, velocities, joint angles), continuous actions (torques). Chosen because PPO was designed for this domain, and Brax runs natively in JAX.

### Baseline
Random continuous-action generator (uniform sample from action space). Expected: near-zero reward — random torques produce nonsensical movement.

### Data
- **`edbeeching/decision_transformer_gym_replay`** or **D4RL** continuous control datasets. Used for offline comparison: how does our online PPO agent's sample efficiency compare against trajectories from published offline RL agents?

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Random agent | JAX/Brax | Establish reward floor |
| 2 | Vanilla policy gradient (REINFORCE) | PyTorch | See why raw policy gradients have high variance |
| 3 | PPO with GAE | PyTorch | Clipped surrogate, advantage normalization |
| 4 | PPO (JAX + Brax) | JAX | End-to-end JIT: environment + agent + training |
| 5 | PPO with procedural generation | JAX | Generalization: randomized gravity, limb mass |

### PyTorch → JAX Path
1. **Brax is already JAX-native** — no environment porting needed. This chapter's JAX transition is the smoothest.
2. **Port the actor and critic networks to Equinox** — continuous action head outputs mean + log_std for a Gaussian policy.
3. **Port the GAE computation** — `jax.lax.scan` replaces the reverse Python loop for advantage estimation.
4. **Key challenge:** PPO's clipped objective requires careful handling of log probabilities. Use `jax.scipy.stats.norm.logpdf` for Gaussian policies.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Episode reward (mean ± std) | Primary performance signal |
| Episode length | Is the agent surviving, or falling over immediately? |
| Policy entropy | Is the agent still exploring, or has it collapsed to a single action? |
| Value loss | Is the critic accurately predicting returns? |
| KL divergence (old policy vs. new) | How much is the policy changing per update? PPO clips to control this |
| Reward vs. D4RL baselines | Are we competitive with published offline results? |

**Plots:**
- Episode reward vs. epoch (with std envelope)
- REINFORCE vs. PPO reward curves (PPO should be lower variance)
- Policy entropy over training (should decline but not collapse)
- KL divergence per update (should stay within PPO's clip range)
- Generalization test: reward on unseen physics seeds vs. training seeds
- Actor loss vs. critic loss

### Success Criteria
- PPO on HalfCheetah: **≥3000 reward** in 2000 epochs (with parallel environments).
- Generalization: **≤20% reward drop** when evaluating on unseen procedurally-generated physics seeds.
- JAX+Brax: **≥10× training throughput** vs. PyTorch+Gym.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Reward doesn't improve from random | Learning rate too high, policy destabilized | Reduce LR; check that advantage normalization is active |
| Reward climbs then crashes to zero | KL divergence exploding — policy update too large | Reduce clip epsilon, add KL penalty term |
| Policy entropy collapses to 0 early | Premature convergence to suboptimal deterministic policy | Add entropy bonus to objective, increase initial log_std |
| Critic loss stays high | Value network underfitting | Increase critic network size, try more value update epochs |
| Generalization gap ≥50% | Agent memorized training physics seed | Enable procedural generation during training, not just eval |

### Performance Focus
- **Bottleneck:** PPO requires many environment steps per update (thousands of transitions). Serial stepping is prohibitive.
- **Solution:** Brax natively runs 2048+ environments in parallel on GPU. The entire pipeline (step, collect, compute GAE, update) is one `jit`-compiled function.
- **Key metric:** Environment steps per second. Gym CPU (~3K/s) → Brax JAX (~1M+/s).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [Proximal Policy Optimization (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347) | The PPO paper. Short, readable, and directly describes everything we implement. |
| [High-Dimensional Continuous Control Using GAE (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438) | Generalized Advantage Estimation — the variance reduction technique PPO relies on. |
| [Implementation Matters in Deep Policy Gradients (Engstrom et al., 2020)](https://arxiv.org/abs/2005.12729) | Shows that PPO's performance comes from code-level details (value clipping, advantage normalization) more than the algorithm itself. Essential reading. |
| [Brax documentation](https://github.com/google/brax) | The JAX physics engine we use. See their colab notebooks for environment examples. |
| [The 37 Implementation Details of PPO (Huang et al., 2022)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Blog post cataloging every implementation detail that matters. This is the reference when your PPO doesn't converge. |
| **Project idea:** Implement a curriculum over physics seeds — start with easy (normal gravity, standard limbs) and progressively introduce harder perturbations. Does curriculum ordering affect final generalization performance? | |

---

## Chapter 5: Imperfect Information and Competitive Dynamics

### Goal
Handle partial observability and adversarial opponents. Learn Counterfactual Regret Minimization (CFR) and understand when deep RL needs game-theoretic structure.

### Environment
**Poker variants.** Kuhn Poker (3 cards, trivially small) → Leduc Poker (6 cards, richer) → simplified Texas Hold'em. Chosen because imperfect information + competition breaks the assumptions of every algorithm we've used so far.

### Baseline
Static, rule-based heuristic agent (e.g., "bet with high cards, fold with low cards"). Expected: profitable against random, exploitable by any strategic agent.

### Data
- **`AI-Lab-Makerere/poker-hands`** or **UCI Poker Hand dataset** — hand strength distributions. Used to define expected value (EV) evaluation metrics and verify that the agent's play correlates with hand quality.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Rule-based heuristic | Python | Establish exploitable baseline |
| 2 | Tabular CFR (Kuhn Poker) | NumPy | Foundational imperfect-information algorithm |
| 3 | Deep CFR (Leduc Poker) | PyTorch | Neural network approximates regret tables |
| 4 | Neural Fictitious Self-Play (NFSP) | PyTorch → JAX | Combined RL + supervised learning; scales toward Hold'em |

### PyTorch → JAX Path
1. **Port information-state representation** — action history as fixed-length padded arrays (not variable-length Python lists).
2. **Port Deep CFR networks to Equinox** — advantage network and strategy network.
3. **Vectorize over poker hands** — `vmap` over a batch of hands being played simultaneously.
4. **Key challenge:** Imperfect information means agents have different observations of the same game state. The vectorization must maintain per-player observation masking without leaking hidden information.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Exploitability (milli-big-blinds/hand) | How far from Nash equilibrium? (Lower = better) |
| Expected value per hand vs. baseline | Is the agent profitable? |
| Bluff frequency | Does the agent bluff at game-theoretically correct rates? |
| Fold-to-bet ratio | Is the agent over- or under-folding? |
| Head-to-head win rate vs. heuristic | Practical performance |

**Plots:**
- Exploitability vs. iteration (should converge toward 0)
- Strategy evolution: bluff frequency over training
- Expected value per hand: CFR vs. deep CFR vs. NFSP
- Betting patterns by hand strength (heatmap)
- Head-to-head profit curve: agent vs. heuristic over 10K hands

### Success Criteria
- Tabular CFR on Kuhn Poker: **exploitability < 1 mbb/hand** (near-Nash).
- Deep CFR on Leduc: **exploitability < 50 mbb/hand**.
- NFSP: **positive EV** vs. rule-based heuristic over 10K hands.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Agent never bluffs | CFR not running enough iterations; strategy too timid | Increase CFR iterations, verify regret accumulation |
| Agent always goes all-in | Advantage network poorly calibrated | Check that both positive and negative regrets are tracked |
| Exploitability increasing | Averaging strategy incorrectly | Verify strategy averaging uses iteration-weighted sum |
| NFSP oscillates between exploitable policies | RL and SL learning rates mismatched | Tune anticipatory parameter η |
| Agent profitable vs. heuristic but exploitable | Overfitting to specific opponent | Evaluate against diverse opponents, check exploitability metric |

### Performance Focus
- **Bottleneck:** CFR iterates over every information set. For Leduc (~936 info sets) this is fine; for Hold'em (~10¹⁴ info sets) it's impossible without function approximation.
- **Solution:** Deep CFR replaces the regret table with a neural network. NFSP uses online learning. JAX vectorizes over hand batches.
- **Key metric:** Information sets processed per second. Tabular CFR (~100K/s) → Deep CFR (~10K/s but more info sets covered).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [An Introduction to Counterfactual Regret Minimization (Neller & Lanctot, 2013)](http://modelai.gettysburg.edu/2013/cfr/) | The best tutorial on CFR. Walks through Kuhn Poker as the running example — exactly our starting point. |
| [DeepStack (Moravčík et al., 2017)](https://arxiv.org/abs/1701.01724) | First AI to beat pros at heads-up no-limit Hold'em. Uses depth-limited solving with neural network value estimation. |
| [Libratus / Pluribus (Brown & Sandholm, 2017/2019)](https://www.science.org/doi/10.1126/science.aay2400) | Superhuman multi-player poker. Pluribus uses linear CFR + depth-limited solving. |
| [Neural Fictitious Self-Play (Heinrich & Silver, 2016)](https://arxiv.org/abs/1603.01121) | The NFSP paper. Combines Q-learning with behavioral cloning to approximate Nash equilibria. |
| [OpenSpiel (Lanctot et al., 2019)](https://github.com/deepmind/open_spiel) | Google DeepMind's game-playing framework. Has implementations of CFR, MCTS, and dozens of poker variants. Great reference code. |
| **Project idea:** Implement opponent modeling — detect whether your opponent is a bluffer or a tight player, and shift strategy to exploit them. Measure how much EV you gain vs. a naive Nash equilibrium strategy. | |

---

## Chapter 6: Cooperative Multi-Agent Optimization

### Goal
Coordinate multiple agents toward a shared objective. Understand centralized training with decentralized execution (CTDE), credit assignment, and emergent communication.

### Environment
**Overcooked** (grid-based, state-vector representation). Two agents must cook and serve dishes by coordinating movement and task sequencing in a shared kitchen. Chosen because cooperation is mandatory — no single agent can complete a recipe alone.

### Baseline
Independent deep Q-learning agents with no shared state representation. Expected: uncoordinated, blocking each other, very low dish completion rate.

### Data
- **`Human-Centered-AI/overcooked`** or similar multi-agent interaction logs — human-human coordination patterns. Used as a ceiling: how well do humans coordinate? Sets the upper bound for agent performance.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Independent DQN (no coordination) | PyTorch | Establish uncoordinated baseline |
| 2 | Shared-reward DQN | PyTorch | Same algorithm, shared reward signal — see what emerges |
| 3 | QMIX / centralized critic | PyTorch | CTDE: centralized training with decentralized execution |
| 4 | QMIX + communication channel | JAX | Agents can send messages; test if communication helps |

### PyTorch → JAX Path
1. **Port the Overcooked grid environment** — multiple agents as part of the state; pure-function step updates all agents.
2. **Port QMIX mixing network to Equinox** — the hypernetwork that combines per-agent Q-values. Non-trivial because QMIX constraints (monotonicity) require specific activation functions.
3. **Vectorize over kitchen layouts** — `vmap` over N kitchen configurations to test generalization.
4. **Key challenge:** Multi-agent action selection must be synchronized. Use `jax.lax.scan` over agents within a timestep.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Dishes served per episode | Primary performance signal |
| Coordination efficiency | Steps per dish — lower is better |
| Agent collision rate | How often do agents block each other? |
| Individual credit assignment accuracy | Does each agent know its contribution? |
| Communication utilization | If messages are available, does the agent use them meaningfully? |

**Plots:**
- Dishes served vs. epoch: independent vs. shared-reward vs. QMIX
- Collision rate vs. epoch (should decrease)
- Per-agent reward attribution over training
- Communication channel usage heatmap (if applicable)
- Layout generalization: performance on training layouts vs. unseen layouts

### Success Criteria
- Independent DQN: **≤1 dish/episode** (poor coordination).
- QMIX: **≥3 dishes/episode**, collision rate **≤10%**.
- Communication QMIX: measurable improvement over silent QMIX (or evidence that communication doesn't help on simple layouts).

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Both agents go to same ingredient | No coordination signal | Switch from independent to CTDE |
| QMIX doesn't improve over shared-reward DQN | Mixing network not learning; layout too simple | Try harder layouts, increase mixing network capacity |
| Communication channel ignored (all zeros) | No gradient signal through communication | Add auxiliary loss for message diversity |
| One agent dominant, other passive | Credit assignment collapse | Add individual reward components alongside shared reward |
| Generalization to new layouts fails | Agents memorized positions, not roles | Train on diverse layouts simultaneously |

### Performance Focus
- **Bottleneck:** Multi-agent environments are expensive — each step updates multiple agents with interaction effects.
- **Solution:** JAX `vmap` over multiple kitchen instances. Batch all agents' forward passes into one GPU call.
- **Key metric:** Environment steps per second across all parallel kitchens.

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [QMIX: Monotonic Value Function Factorisation (Rashid et al., 2018)](https://arxiv.org/abs/1803.11485) | The QMIX paper. Defines the monotonicity constraint and the hypernetwork mixer. Our implementation follows this directly. |
| [Too many cooks (Carroll et al., 2019)](https://arxiv.org/abs/1910.05789) | The Overcooked paper. Studies human-AI coordination. Great evaluation methodology. |
| [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive (Lowe et al., 2017)](https://arxiv.org/abs/1706.02275) | MADDPG — a continuous-action variant of CTDE. If you want to combine Ch4 (PPO) with Ch6 (multi-agent). |
| [Learning to Communicate (Foerster et al., 2016)](https://arxiv.org/abs/1605.06676) | Differentiable Inter-Agent Learning. Shows how agents can learn a communication protocol from scratch. |
| [JaxMARL (Rutherford et al., 2023)](https://github.com/FLAIROx/JaxMARL) | JAX implementations of multi-agent RL environments and algorithms. Good reference for vectorized multi-agent pipelines. |
| **Project idea:** Run QMIX on 3 layouts of increasing complexity. Plot the "coordination curve" — at what layout complexity does silent QMIX fail and communication become necessary? | |

---

## Chapter 7: Asymmetric Information and Hidden Roles

### Goal
Handle hidden roles, deception, and deduction. Build agents that maintain beliefs about other agents' hidden state and act strategically on partial information.

### Environment
**Werewolf (Mafia variant).** Players have hidden roles (villager, werewolf, seer). Night phase: werewolves eliminate; day phase: vote to eliminate. Chosen because victory conditions are asymmetric and role-dependent — werewolves must deceive, villagers must deduce.

### Baseline
Randomized voting with rule-based role-action selection (e.g., seer always investigates, werewolves target randomly). Expected: werewolves win ~60% of the time due to information advantage.

### Data
- **`light-weaver/werewolf-chat`** or Mafia/Avalon text-log datasets — voting distributions, betrayal frequencies. While our environment uses state vectors, we extract statistical priors from these logs to calibrate evaluation metrics (e.g., "how often should a good werewolf agent deflect suspicion?").

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Rule-based heuristic agents | Python | Establish role-based baseline |
| 2 | Independent DQN per role | PyTorch | Each role learns independently — no deception model |
| 3 | RNN/Transformer over action history | PyTorch | Learn to track voting patterns, maintain implicit beliefs |
| 4 | RNN/Transformer + behavioral regularization | JAX | Encourage werewolves to mimic villager voting patterns (deception) |

### PyTorch → JAX Path
1. **Port the game state** — hidden roles as masked fields; observation function strips role info based on the acting player.
2. **Port the sequence model (RNN or Transformer)** — action history as a fixed-length padded sequence. Equinox has `eqx.nn.GRUCell` and custom Transformer layers.
3. **Vectorize over game instances** — `vmap` over N simultaneous Werewolf games.
4. **Key challenge:** Variable-length games (players get eliminated). Handle with fixed-length sequences + masking, not dynamic arrays.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| Werewolf win rate | Is the informed team exploiting its advantage? |
| Villager win rate | Can the uninformed team deduce and eliminate threats? |
| Seer survival rate (past first night) | Is the seer being targeted, and can it survive? |
| Vote-pattern entropy | Are agents voting diversely or herding? |
| Deception index | How often does a werewolf's voting pattern match a villager's? (Higher = better deception) |

**Plots:**
- Win rate by role over training
- Voting pattern similarity: werewolf vs. villager (deception emergence)
- Seer usage effectiveness: games where seer info changes the outcome
- Action history attention weights (if using Transformer) — what events does the model attend to?
- Behavioral regularization coefficient sweep vs. deception index

### Success Criteria
- RNN agent (werewolf): **≥65% win rate** (above baseline heuristic).
- RNN agent (villager): **≥40% win rate** with seer surviving past first night **≥50%** of games.
- Deception index: werewolf voting pattern **≥70% similar** to villager pattern (measured by cosine similarity on vote distributions).

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Werewolf always votes for same target | Not learning deception; deterministic policy | Add entropy bonus, check exploration is active |
| Villagers randomly voting | RNN not learning from action history | Verify gradient flow through sequence; try longer history window |
| Seer eliminated first every game | Werewolves targeting seer perfectly (not realistic) | Verify observation masking — werewolves shouldn't know seer identity unless it's revealed |
| All agents converge to same behavior | Roles not differentiated in reward signal | Ensure reward is role-dependent (werewolves rewarded for team win, not individual survival) |
| Transformer attention collapses | Insufficient sequence diversity | Increase number of parallel games, use attention dropout |

### Performance Focus
- **Bottleneck:** Werewolf games have many players (5–10), each taking sequential actions with observations depending on role and game phase.
- **Solution:** Vectorize across games (not players within a game, since actions are sequential). Batch all players' forward passes within one game step.
- **Key metric:** Games per second. Serial Python (~50/s) → JAX vectorized (~5K/s).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [Hanabi is a challenge for AI (Bard et al., 2019)](https://arxiv.org/abs/1902.00506) | Similar problem structure — cooperative, hidden information, theory of mind. Different game, same algorithmic challenges. |
| [The Hanabi Challenge (Foerster et al., 2019)](https://arxiv.org/abs/1902.00506) | Benchmark for testing theory-of-mind in AI agents. |
| [AvalonBench (Light et al., 2023)](https://arxiv.org/abs/2310.05036) | Benchmarking LLM agents in Avalon (very similar to Werewolf). Good comparison of RL vs. LLM-based deception. |
| [Emergent Deception in Multi-Agent Settings (Hagendorff et al., 2024)](https://arxiv.org/abs/2404.00573) | Survey of when and how AI systems learn to deceive. Our werewolf agent is a clean, contained example. |
| [Opponent Modeling in Deep RL (He et al., 2016)](https://arxiv.org/abs/1609.05559) | Explicitly modeling other agents' policies. Could be applied to deduce hidden roles from observed behavior. |
| **Project idea:** Add an explicit "belief module" that predicts each other player's role based on observed actions. Plot belief accuracy vs. game round — does the agent's belief converge toward the truth? | |

---

## Chapter 8: Verifiable Reasoning in Language Models

### Goal
Apply PPO (from Chapter 4) to fine-tune a language model on a task with a deterministic, rule-based reward signal. Understand the RLHF pipeline at the mechanical level.

### Environment
**Mathematical reasoning prompts.** The "environment" is: receive a math problem, generate a chain-of-thought response, extract the final numeric answer, check it against the ground truth. The reward is binary: $+1$ for correct answer, $0$ for incorrect.

### Baseline
A small pre-trained language model (e.g., 1B–3B parameters) executing zero-shot reasoning. Expected: ~10–30% accuracy on GSM8K depending on model size.

### Data
- **`openai/gsm8k`** (Grade School Math 8K) — 8,792 grade school math problems with step-by-step solutions and final numeric answers. Training set is the "environment"; test set is held-out evaluation.

### Algorithms
| Order | Algorithm | Framework | Purpose |
|---|---|---|---|
| 1 | Zero-shot baseline | PyTorch/HF | Measure pre-trained accuracy |
| 2 | Few-shot prompting | PyTorch/HF | Simple baseline improvement without training |
| 3 | Supervised fine-tuning on solutions | PyTorch | Upper-bound on what supervised learning alone gets you |
| 4 | PPO with rule-based verifier | PyTorch + TRL | RL fine-tuning using binary reward from answer checker |
| 5 | PPO (JAX + Optax) | JAX | End-to-end JAX pipeline; faster iteration |

### PyTorch → JAX Path
1. **Load pre-trained weights into JAX** — use HuggingFace `transformers` to export, load into Equinox or Flax.
2. **Port the PPO training loop** — same structure as Ch4 but applied to token-level actions (next token prediction).
3. **Port the reward model** — rule-based verifier is just Python string parsing; doesn't need to be JAX. It runs on CPU; only the model forward pass and gradient update need GPU.
4. **Key challenge:** KL divergence penalty against the base model. Must compute log-probs from both the current policy and the frozen reference model per token. Use `jax.lax.stop_gradient` on the reference model's log-probs.

### Metrics & Plots
| Metric | What it tells you |
|---|---|
| GSM8K accuracy (test set) | Primary metric — % of problems answered correctly |
| KL divergence from base model | How far has the policy drifted? Too far = mode collapse |
| Response length (tokens) | Is the model generating longer chains of thought? |
| Reward per prompt (training set) | Learning signal over time |
| Format compliance rate | Does the model output a parseable final answer? |

**Plots:**
- GSM8K accuracy vs. training step: zero-shot → few-shot → SFT → PPO
- KL divergence vs. accuracy (tradeoff curve — too much KL = better accuracy but unstable)
- Response length distribution: before and after PPO
- Per-problem-type accuracy: arithmetic vs. multi-step reasoning vs. word problems
- Reward per prompt over training (should increase, then plateau)

### Success Criteria
- SFT: **≥40% accuracy** on GSM8K test (up from ~15% zero-shot).
- PPO: **≥50% accuracy** on GSM8K test, with KL divergence **< 15 nats** from base model.
- Format compliance: **≥95%** of responses contain a parseable numeric answer.

### Failure Modes
| Symptom | Likely cause | Fix |
|---|---|---|
| Accuracy doesn't improve over zero-shot | Reward signal not reaching model; PPO hyperparameters wrong | Verify reward is non-zero; check that advantage normalization is working |
| Model outputs gibberish | KL penalty too low; policy diverged from base model | Increase KL coefficient, reduce learning rate |
| Accuracy spikes then crashes | Reward hacking — model found a shortcut that breaks | Add format compliance penalty, inspect generated responses manually |
| Very long responses, low accuracy | Model producing filler tokens to delay commitment | Add length penalty or per-token KL cost |
| Training loss oscillates | PPO clip range too wide for the language model | Reduce clip epsilon to 0.1 or lower |
| GPU OOM | Model too large for available memory | Use gradient checkpointing, reduce batch size, or use a smaller model |

### Performance Focus
- **Bottleneck:** LLM forward passes are expensive. Each PPO step requires: generate response (autoregressive, slow) → compute reward (cheap) → compute loss (model forward pass) → gradient update.
- **Solution:** Batch prompts in groups of 32–128. Use JAX `pjit` for model parallelism if needed. Generation is the bottleneck — use KV-cache and reduced max sequence length (512 tokens).
- **Key metric:** Prompts processed per minute. PyTorch single-GPU (~5 prompts/min for 3B model) → JAX batched (~20 prompts/min).

### Go Deeper
| Resource | Why it's interesting |
|---|---|
| [Training language models to follow instructions with human feedback (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) | The InstructGPT / RLHF paper. Our Ch8 is a simplified version where the reward model is a rule-based verifier instead of a learned preference model. |
| [DeepSeek-R1 (DeepSeek, 2025)](https://arxiv.org/abs/2501.12948) | Uses RL (GRPO, a PPO variant) to train reasoning models. Directly relevant — same approach applied at much larger scale. |
| [Let's Verify Step by Step (Lightman et al., 2023)](https://arxiv.org/abs/2305.20050) | Process-level reward models: reward each reasoning step, not just the final answer. Could dramatically improve sample efficiency over our binary reward. |
| [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl) | HuggingFace's library for RLHF fine-tuning. We use it as a reference implementation; you may want to use it directly for faster iteration. |
| [GRPO (Shao et al., 2024)](https://arxiv.org/abs/2402.03300) | Group Relative Policy Optimization — a PPO variant that doesn't need a value function. Simpler and often as effective. |
| [STaR: Self-Taught Reasoner (Zelikman et al., 2022)](https://arxiv.org/abs/2203.14465) | Alternative to RL: generate rationales, filter for correct ones, fine-tune on those. Simpler pipeline, competitive results. |
| **Project idea:** Implement process-level rewards — award partial credit for each correct intermediate step (parsing "=" statements from chain-of-thought). Compare learning speed against our binary (final-answer-only) reward. | |

---

## Cross-Chapter Reference: The PyTorch → JAX Migration Pattern

Every chapter follows the same porting playbook:

| Step | What | Why |
|---|---|---|
| 1 | Rewrite environment as pure functions | Eliminate side effects; enable `jit` + `vmap` |
| 2 | Replace mutable state with explicit state objects (`NamedTuple`) | JAX arrays are immutable; state must flow through function args |
| 3 | Replace `np.random` with `jax.random.PRNGKey` + split | Explicit RNG for reproducibility under `jit` |
| 4 | Replace Python `if/for` with `lax.cond`/`lax.scan`/`lax.while_loop` | Data-independent control flow for `jit` compilation |
| 5 | Replace `torch.nn` with Equinox/Flax, `torch.optim` with Optax | Functional neural network and optimizer APIs |
| 6 | Add `vmap` batch dimension to environment and agent | Parallel execution: N environments in one GPU call |
| 7 | Wrap entire train step in `@jit` or `@eqx.filter_jit` | Compile the full update into one XLA kernel |

**When to stay in PyTorch:** Prototyping, debugging, and when the ecosystem matters (HuggingFace models, TorchRL). PyTorch's eager execution makes print-debugging easy.

**When to move to JAX:** When throughput is the bottleneck and you've validated the algorithm works. JAX's compilation makes the iteration loop faster — but only after the algorithm is correct.
