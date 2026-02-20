# Experiment 01: Tic-Tac-Toe — From Random to Learned

> **Goal:** Train an agent that never loses at Tic-Tac-Toe, within a 2000-epoch budget.  
> **Status:** Iterating  
> **Artifacts:** `ch01/data/`, `ch01/plots/`, `ch01/checkpoints/`, `ch01/reports/`

---

## Iteration 1: The Random Baseline

### Build

Before we train anything, we need to know what "bad" looks like. Our baseline is two agents choosing uniformly at random from the set of legal moves.

**What we're building:**
- A Tic-Tac-Toe environment (flat 9-vector board, legal move masking, win/draw/loss detection)
- A random agent (uniform sample from legal actions)
- An evaluation harness that runs N games and records win/draw/loss rates

```python
# Pseudocode — Environment
class TicTacToe:
    def reset(self) -> np.ndarray:        # returns 9-dim state vector
    def step(self, action: int) -> tuple:  # (next_state, reward, done, info)
    def legal_actions(self) -> list[int]:  # indices of empty cells

# Pseudocode — Random Agent
class RandomAgent:
    def act(self, state, legal_actions) -> int:
        return np.random.choice(legal_actions)
```

The environment returns:
- `+1` reward for a win
- `-1` reward for a loss
- `0` for a draw or non-terminal step

### Run

No training here. We just play 10,000 games of Random vs. Random and record the outcomes.

```
python ch01/scripts/iter01_baseline.py --games 10000
```

### Evaluate

**Expected results (Random X vs. Random O):**

| Metric | X Wins | O Wins | Draws |
|---|---|---|---|
| Approximate % | ~58% | ~29% | ~13% |

X wins more often because X moves first — it has 5 turns to O's 4. This is a well-known property of random Tic-Tac-Toe play.

**What the baseline tells us:**
- Any trained agent playing X should beat 58% win rate trivially.
- Any trained agent playing O should beat 29% win rate.
- The real target is **draw rate against optimal play** — but we need a trained agent first.

> **Checkpoint:** Save baseline stats to `ch01/reports/iter01_baseline.json`

### Identify Improvements

The random agent has no memory, no learning, and no strategy. It's a floor, not a ceiling.

**What to try next:**
- Tabular Q-learning. The state space is small enough (~5,478 states) that we can store a Q-value for every (state, action) pair in a dictionary. No neural network needed yet.
- Self-play. Train the agent against itself rather than against a static opponent.

---

## Iteration 2: Tabular Q-Learning (NumPy)

### Build

Q-learning maintains a table $Q(s, a)$ that estimates the expected future reward for taking action $a$ in state $s$. After each move, we update:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \Big]$$

Where:
- $\alpha = 0.1$ — learning rate
- $\gamma = 0.99$ — discount factor
- $\epsilon = 1.0 \to 0.05$ — exploration rate, decayed linearly over training

**What we're building:**
- A Q-table stored as a Python `dict` mapping `(state_tuple, action) → float`
- An $\epsilon$-greedy policy: with probability $\epsilon$, pick a random legal move; otherwise pick `argmax Q(s, a)` over legal moves
- Self-play training: the Q-agent plays both sides, updating after every move

```python
# Pseudocode — Q-Learning Agent
class TabularQAgent:
    def __init__(self, alpha=0.1, gamma=0.99, epsilon=1.0):
        self.q_table = {}  # (state_tuple, action) -> float

    def get_q(self, state, action) -> float:
        return self.q_table.get((tuple(state), action), 0.0)

    def act(self, state, legal_actions) -> int:
        if random.random() < self.epsilon:
            return random.choice(legal_actions)
        q_values = [self.get_q(state, a) for a in legal_actions]
        return legal_actions[np.argmax(q_values)]

    def update(self, state, action, reward, next_state, done):
        # Standard Q-learning update
        ...
```

**Key design decision — self-play:** The agent plays as both X and O. When updating Q-values, we negate the reward for the opponent's perspective. This is critical: without it, the agent only learns one side of the game.

### Run

```
python ch01/scripts/iter02_tabular_q.py --epochs 2000 --eval-every 100
```

Each "epoch" = one full game of self-play. Every 100 epochs, we pause and evaluate the current policy against a random opponent for 1,000 games.

### Evaluate

**Expected results after 2000 epochs:**

| Metric | Value |
|---|---|
| Win rate vs. random (as X) | ~95–99% |
| Win rate vs. random (as O) | ~85–92% |
| Draw rate vs. random | ~5–10% |
| Loss rate vs. random | ~1–3% |
| Q-table entries | ~8,000–15,000 |
| Invalid move rate | 0% (legal move masking handles this) |

**Plots to generate:**
- Win rate vs. epoch (should climb steeply in first 500 epochs, then plateau)
- Epsilon decay schedule overlaid on win rate
- Q-table size growth over training

> **Checkpoint:** Save Q-table to `ch01/checkpoints/iter02_qtable.pkl`  
> **Checkpoint:** Save eval metrics to `ch01/reports/iter02_tabular_q.json`  
> **Checkpoint:** Save plots to `ch01/plots/iter02_*.png`

### Identify Improvements

**What's working:**
- The agent crushes the random baseline. Q-learning converges fast on small state spaces.
- Legal move masking means zero invalid moves — the representation is clean.

**What's not working:**
- The Q-table doesn't generalize. It memorizes specific board states. Two states that are rotations or reflections of each other get separate entries.
- Against an *optimal* opponent (not random), the agent likely still loses some percentage of games — it hasn't seen enough of the state space to have perfect Q-values everywhere.
- The Q-table is a dead end for larger games. We can't use this approach in Chapter 2 (Connect 4 has ~4.5 trillion states).

**What to try next:**
- Replace the Q-table with a small neural network. This forces the agent to *generalize* across similar board states rather than memorizing each one.
- This will likely perform **worse** at first — and that's the point. Understanding why is the lesson.

---

## Iteration 3: Neural Network Q-Learning (PyTorch)

### Build

We replace the Q-table with a feedforward neural network that takes the 9-dim state vector as input and outputs Q-values for all 9 actions.

**Architecture:**

```
Input (9) → Linear(9, 128) → ReLU → Linear(128, 128) → ReLU → Linear(128, 9) → Output (9)
```

We mask illegal actions by setting their Q-values to $-\infty$ before taking the argmax.

**Training details:**
- **Optimizer:** Adam, $\text{lr} = 1 \times 10^{-3}$
- **Loss:** MSE between predicted $Q(s, a)$ and target $r + \gamma \max_{a'} Q(s', a')$
- **Replay buffer:** Store last 10,000 transitions, sample mini-batches of 64
- **Target network:** Separate copy of the network, updated every 100 steps (stabilizes training)
- **Epsilon schedule:** Same as Iteration 2

```python
# Pseudocode — DQN Agent
class DQNAgent(nn.Module):
    def __init__(self):
        self.net = nn.Sequential(
            nn.Linear(9, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 9)
        )
        self.target_net = copy.deepcopy(self.net)
        self.replay_buffer = deque(maxlen=10_000)

    def act(self, state, legal_actions, epsilon):
        if random.random() < epsilon:
            return random.choice(legal_actions)
        q_values = self.net(torch.tensor(state, dtype=torch.float32))
        q_values[illegal_mask] = -float('inf')
        return q_values.argmax().item()

    def train_step(self, batch_size=64):
        # Sample from replay buffer, compute TD targets, backprop
        ...
```

**Why a replay buffer?** Without it, the network trains on highly correlated consecutive transitions from the same game. The buffer decorrelates the training data, which is critical for stable learning.

**Why a target network?** The Q-learning target ($r + \gamma \max Q(s', a')$) depends on the same network we're updating. This creates a moving target problem. A frozen target network, updated periodically, stabilizes learning.

### Run

```
python ch01/scripts/iter03_dqn.py --epochs 2000 --eval-every 100
```

Same protocol: each epoch = one self-play game. Evaluate every 100 epochs against random.

### Evaluate

**Expected results after 2000 epochs:**

| Metric | Value |
|---|---|
| Win rate vs. random (as X) | ~80–92% |
| Win rate vs. random (as O) | ~65–80% |
| Draw rate vs. random | ~5–15% |
| Loss rate vs. random | ~5–15% |
| Invalid move rate | 0% (masked) |

**This is WORSE than tabular Q-learning.** And that's expected.

**Why the neural network underperforms:**
1. **Sample efficiency.** The tabular agent updates the exact state it visited. The neural network updates weights that affect *all* states — including ones it hasn't seen. With only 2000 games, the network hasn't seen enough of the state space to generalize well.
2. **Catastrophic forgetting.** Early in training, the agent learns some useful patterns. As it sees new states, gradient updates can overwrite those patterns. The replay buffer helps but doesn't fully solve this in 2000 epochs.
3. **Overkill architecture.** 128-unit hidden layers for a 9-dimensional input is way too much capacity. The network has more parameters than the tabular agent has entries.

**Plots to generate:**
- Win rate vs. epoch (should be noisier than tabular, lower plateau)
- Loss curve (TD loss over training steps)
- Comparison overlay: tabular vs. DQN win rate by epoch

> **Checkpoint:** Save model to `ch01/checkpoints/iter03_dqn.pt`  
> **Checkpoint:** Save eval metrics to `ch01/reports/iter03_dqn.json`  
> **Checkpoint:** Save plots to `ch01/plots/iter03_*.png`

### Identify Improvements

**What's working:**
- The agent does learn — it's better than random, just not as good as tabular.
- The replay buffer and target network prevent complete training collapse.

**What's not working:**
- Win rate is significantly below the tabular agent.
- Training is unstable — the win rate curves are noisy.
- The network is overparameterized for this problem.

**What to try next:**
- **Shrink the network.** Try `9 → 64 → 64 → 9` instead of 128-unit layers.
- **Increase replay buffer utilization.** Do multiple gradient steps per game instead of one.
- **Use offline evaluation with the Hugging Face dataset** to check move quality *without* playing full games. This gives us a denser training signal.
- **Tune the learning rate.** $10^{-3}$ may be too aggressive for this problem.

---

## Iteration 4: Tuned DQN + Offline Evaluation

### Build

This iteration makes three targeted changes based on the failure analysis above:

**Change 1 — Smaller network:**
```
Input (9) → Linear(9, 64) → ReLU → Linear(64, 64) → ReLU → Linear(64, 9) → Output (9)
```

Fewer parameters = less capacity to overfit to recent experience = more stable learning.

**Change 2 — More gradient steps per epoch:**
Instead of 1 training step per game, we do **4 gradient steps per game** (sampling fresh mini-batches each time). This squeezes more learning out of each game within our 2000-epoch budget.

**Change 3 — Offline move evaluation:**
We load the `fczaja/tic-tac-toe` dataset from Hugging Face, which contains board states mapped to optimal moves. Every 100 epochs, we sample 500 random board states from the dataset and check what percentage of the agent's chosen moves match the known-optimal move.

```python
# Pseudocode — Offline evaluation
def offline_eval(agent, dataset, n_samples=500):
    correct = 0
    for state, optimal_action in dataset.sample(n_samples):
        agent_action = agent.act(state, legal_actions(state), epsilon=0)
        if agent_action == optimal_action:
            correct += 1
    return correct / n_samples  # "move accuracy"
```

This gives us a **much richer signal** than win rate alone. An agent might win 90% against random but still make suboptimal moves in 40% of positions — those errors just don't get punished by a random opponent.

**Change 4 — Learning rate adjustment:**
Drop from $10^{-3}$ to $3 \times 10^{-4}$. Slower but more stable.

### Run

```
python ch01/scripts/iter04_tuned_dqn.py --epochs 2000 --eval-every 100
```

### Evaluate

**Expected results after 2000 epochs:**

| Metric | Value |
|---|---|
| Win rate vs. random (as X) | ~93–98% |
| Win rate vs. random (as O) | ~82–90% |
| Loss rate vs. random | ~1–4% |
| Optimal move accuracy (offline) | ~60–75% |
| Invalid move rate | 0% |

**Key insight:** The win rate is now competitive with tabular Q-learning, but the offline move accuracy reveals that the agent is still making suboptimal moves in 25–40% of positions. It's *winning* because random opponents don't punish mistakes — not because it's playing optimally.

**Plots to generate:**
- Win rate vs. epoch (should be smoother and higher than Iteration 3)
- Offline move accuracy vs. epoch (new metric — should climb steadily)
- Four-way comparison: random baseline, tabular Q, DQN, tuned DQN
- Final move accuracy heatmap: which board positions does the agent get right vs. wrong?

> **Checkpoint:** Save model to `ch01/checkpoints/iter04_tuned_dqn.pt`  
> **Checkpoint:** Save eval metrics to `ch01/reports/iter04_tuned_dqn.json`  
> **Checkpoint:** Save plots to `ch01/plots/iter04_*.png`

### Identify Improvements

**What's working:**
- The tuned DQN is competitive with tabular Q-learning on win rate.
- Offline evaluation exposed a gap between "wins games" and "plays optimally" that win rate alone would have hidden.
- The smaller network trains more stably with less noise in the curves.

**What's still on the table:**
- 60–75% optimal move accuracy isn't perfect. More training, curriculum design (playing against progressively stronger opponents), or a fundamentally better algorithm could push this higher.
- We haven't exploited **board symmetry.** Tic-Tac-Toe has 8 symmetries (4 rotations × 2 reflections). Augmenting the training data with symmetric equivalents would multiply our effective sample count by 8×.
- **Prioritized experience replay** could help — sampling transitions where the TD error is high, focusing learning on the states the agent is most confused about.

**But we're not done with Chapter 1 yet.** The point of this experiment was to internalize the iteration loop:

```
Build → Run → Evaluate → Identify Improvements → Repeat
```

And to learn this lesson: **tabular methods are unbeatable on small state spaces, and neural networks only justify their complexity when the state space makes tables impossible.**

But there's another lesson hiding in plain sight: our training loop runs **one game at a time.** For Tic-Tac-Toe that's fine — games are fast. But when we scale to Connect 4 (Chapter 2) and beyond, serial self-play becomes the bottleneck. Experiment 02 introduces JAX and shows how to run hundreds of games in parallel on a single GPU call.

---

## Chapter 1 Summary

| Iteration | Method | Win % vs Random (X) | Key Takeaway |
|---|---|---|---|
| 1 | Random baseline | ~58% | Establishes the floor |
| 2 | Tabular Q-learning | ~97% | Fast convergence on small state spaces |
| 3 | Naive DQN | ~86% | Neural nets need more data and tuning |
| 4 | Tuned DQN + offline eval | ~95% | Architecture and eval matter as much as the algorithm |

### What carries forward

- **The iteration loop.** Build, run, eval, improve. Every chapter follows this structure.
- **The 2000-epoch discipline.** If it doesn't learn in 2000 epochs, the answer isn't "more epochs" — it's "better approach."
- **Offline evaluation against known-good data.** Win rate against a weak opponent is a noisy, forgiving metric. Comparing directly against optimal play tells you the truth.
- **The limits of pure deep RL.** When we scale to Connect 4, the DQN approach from this chapter will hit a wall. That's what motivates tree search in Chapter 2.

---

**Previous: [Chapter 1 Introduction](ch01_intro.md)**  
**Next: [Experiment 02 — Moving to JAX](ch01_experiment02.md)**