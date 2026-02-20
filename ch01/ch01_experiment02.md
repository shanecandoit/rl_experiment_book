# Experiment 02: Moving to JAX — Vectorized Environments and Hardware Acceleration

> **Goal:** Port the Tic-Tac-Toe training pipeline to JAX. Run 512 games in parallel on a single GPU call.  
> **Prerequisite:** Complete Experiment 01 (or at least skim it — we reference the Q-learning and DQN iterations heavily).  
> **Status:** Iterating  
> **Artifacts:** `ch01/data/`, `ch01/plots/`, `ch01/checkpoints/`, `ch01/reports/`

---

## Why JAX? Why Now?

In Experiment 01, every training epoch played **one game** of self-play. The training loop looked like this:

```
for epoch in range(2000):
    play one game         # serial
    store transitions     # serial
    do gradient update    # serial (or batched over replay buffer)
```

For Tic-Tac-Toe this is fine — a single game takes microseconds. But starting in Chapter 2, environments get more expensive, and our 2000-epoch budget means we can't afford to waste wall-clock time on serial execution.

JAX solves this with three features:

| Feature | What it does | Why we care |
|---|---|---|
| **`jit`** | Compiles Python functions to XLA (hardware-optimized kernels) | Training loops run 10–100× faster than NumPy |
| **`vmap`** | Automatically vectorizes a function over a batch dimension | Run 512 games simultaneously with zero loop overhead |
| **`grad`** | Automatic differentiation, just like PyTorch's autograd | Drop-in replacement for our DQN gradient updates |

The mental model shift is the hard part. JAX requires you to write **pure functions** — no in-place mutation, no global state, no `self.variable = ...` side effects. Everything is explicit: state goes in, new state comes out. Once you internalize this, JAX becomes the fastest path from idea to trained agent.

## JAX in 5 Minutes

If you've used NumPy, you already know 80% of JAX. The API is nearly identical:

```python
import jax
import jax.numpy as jnp

# NumPy:                          # JAX:
# x = np.zeros((3, 3))           x = jnp.zeros((3, 3))
# y = np.dot(x, x)               y = jnp.dot(x, x)
# z = np.where(x > 0, x, 0)     z = jnp.where(x > 0, x, 0)
```

The differences that matter:

### 1. Arrays are immutable
```python
# NumPy (works)
board = np.zeros(9)
board[4] = 1  # mutate in place

# JAX (fails — arrays are immutable)
board = jnp.zeros(9)
# board[4] = 1  # ← TypeError

# JAX (correct — create a new array)
board = board.at[4].set(1)
```

### 2. Random numbers need explicit keys
```python
# NumPy
action = np.random.randint(0, 9)  # global RNG state (implicit)

# JAX
key = jax.random.PRNGKey(42)       # explicit seed
key, subkey = jax.random.split(key) # split before each use
action = jax.random.randint(subkey, shape=(), minval=0, maxval=9)
```

Why? Because implicit global state breaks `jit` compilation. JAX needs every input to be an explicit function argument so the compiler can reason about it.

### 3. Control flow uses `jax.lax` instead of Python `if/for`
```python
# Python if (won't work inside jit)
def reward(done, winner):
    if done:
        return winner
    return 0.0

# JAX equivalent (works inside jit)
def reward(done, winner):
    return jax.lax.cond(done, lambda: winner, lambda: 0.0)
```

This is the steepest part of the learning curve. `jit`-compiled functions must have **data-independent control flow** — the shape of the computation can't depend on runtime values. We handle this with `jax.lax.cond`, `jax.lax.switch`, and `jax.lax.scan`.

### Colab Note

On Colab, JAX with GPU is pre-installed. Verify it's working:

```python
import jax
print(jax.devices())  # Should show [GpuDevice(id=0, ...)]
```

If you see `[CpuDevice(id=0)]`, go to **Runtime → Change runtime type → T4 GPU**.

---

## Iteration 1: Port the Environment to JAX

### Build

We rewrite the Tic-Tac-Toe environment as a **pure function** operating on an explicit state data structure. No classes, no `self`, no mutation.

**The state representation:**

```python
from typing import NamedTuple

class GameState(NamedTuple):
    board: jnp.ndarray       # (9,) — flat board, 0=empty, 1=X, -1=O
    current_player: int       # 1 or -1
    done: bool
    winner: int               # 0=ongoing/draw, 1=X wins, -1=O wins
```

**The environment as pure functions:**

```python
def reset() -> GameState:
    return GameState(
        board=jnp.zeros(9, dtype=jnp.int32),
        current_player=1,
        done=False,
        winner=0
    )

def step(state: GameState, action: int) -> GameState:
    """Apply action, check for win/draw, swap player. Pure function."""
    new_board = state.board.at[action].set(state.current_player)
    won = check_winner(new_board, state.current_player)
    draw = jnp.all(new_board != 0) & ~won
    done = won | draw
    winner = jnp.where(won, state.current_player, 0)
    next_player = jnp.where(done, state.current_player, -state.current_player)
    return GameState(board=new_board, current_player=next_player, done=done, winner=winner)

def legal_actions_mask(state: GameState) -> jnp.ndarray:
    """Returns a (9,) boolean mask — True where the cell is empty."""
    return state.board == 0
```

**Key difference from Experiment 01:** There are no side effects. `step()` takes a state and returns a new state. This is what makes it compatible with `jit` and `vmap`.

We also port the **tabular Q-learning agent** from Experiment 01, Iteration 2. In JAX, the Q-table becomes a `jnp.ndarray` indexed by a hash of the board state (since JAX can't use Python dicts inside `jit`).

```python
# Q-table as a fixed-size array (works inside jit)
# Use a simple hash: treat the board as a base-3 number
def board_hash(board: jnp.ndarray) -> int:
    """Map board to index 0..19682 (3^9 - 1). Not all indices correspond to legal states."""
    return jnp.sum((board + 1) * (3 ** jnp.arange(9)))

# Q-table: shape (19683, 9) — one Q-value per (hashed state, action)
q_table = jnp.zeros((3**9, 9))
```

### Run

```
python ch01/scripts/iter05_jax_tabular.py --epochs 2000 --eval-every 100
```

### Evaluate

**Expected results:**

| Metric | NumPy Tabular (Exp01 Iter2) | JAX Tabular (this) |
|---|---|---|
| Win rate vs. random (as X) | ~95–99% | ~95–99% |
| Wall-clock time (2000 epochs) | ~2–5s | ~0.5–1s (after JIT warmup) |
| JIT compile time (first call) | N/A | ~2–5s |

The **learning results should be nearly identical** — we haven't changed the algorithm, just the substrate. The win here is wall-clock speed and the foundation for vectorization.

**Gotcha: JIT warmup.** The first call to a `jit`-compiled function is slow (JAX traces and compiles it). Subsequent calls are fast. This means timing the first epoch gives misleading results. Always time epochs 2+.

> **Checkpoint:** Save Q-table to `ch01/checkpoints/iter05_jax_qtable.npy`  
> **Checkpoint:** Save eval metrics to `ch01/reports/iter05_jax_tabular.json`

### Identify Improvements

**What's working:**
- The JAX environment is functionally identical to the NumPy version — same agent quality, faster execution.
- The pure-function constraint forced us to clean up the environment interface. No hidden state, no surprises.

**What's not working yet:**
- We're still running one game at a time. The `jit` speedup is nice, but the real payoff is parallelization.
- The Q-table-as-array wastes memory (19,683 entries, only ~5,478 are valid states). Acceptable for Tic-Tac-Toe, unacceptable for larger games.

**What to try next:**
- Use `vmap` to vectorize `step()` and run a **batch of 512 games simultaneously** in a single JAX call.

---

## Iteration 2: Vectorized Self-Play with `vmap`

### Build

`vmap` (vectorized map) transforms a function that operates on a single input into one that operates on a **batch** of inputs, in parallel, with no Python loop.

```python
# Single-game step
new_state = step(state, action)

# Vectorized: step 512 games at once
batched_step = jax.vmap(step)
new_states = batched_step(batched_states, batched_actions)  # all 512 in one call
```

Under the hood, JAX fuses this into a single GPU kernel. There's no Python loop, no per-game overhead, no GIL. Just one fat matrix operation.

**What we're building:**
- A batched game state: each field in `GameState` gains a leading batch dimension `(512, ...)`
- A batched self-play loop using `jax.lax.scan` (JAX's equivalent of a compiled for-loop)
- A batched Q-table update that processes all 512 games' transitions in one shot

```python
N_ENVS = 512

def batched_reset(n_envs: int) -> GameState:
    return GameState(
        board=jnp.zeros((n_envs, 9), dtype=jnp.int32),
        current_player=jnp.ones(n_envs, dtype=jnp.int32),
        done=jnp.zeros(n_envs, dtype=jnp.bool_),
        winner=jnp.zeros(n_envs, dtype=jnp.int32),
    )

# Vectorize the single-game step over the batch dimension
vec_step = jax.vmap(step)

# One "epoch" now plays 512 games simultaneously
def play_epoch(q_table, key):
    states = batched_reset(N_ENVS)
    
    def body_fn(carry, _):
        states, q_table, key = carry
        key, subkey = jax.random.split(key)
        actions = batched_epsilon_greedy(q_table, states, subkey, epsilon)
        new_states = vec_step(states, actions)
        q_table = batched_q_update(q_table, states, actions, new_states)
        return (new_states, q_table, key), None
    
    (final_states, q_table, _), _ = jax.lax.scan(body_fn, (states, q_table, key), length=9)
    return q_table
```

**The `lax.scan` pattern:** This is JAX's compiled for-loop. Instead of a Python `for i in range(9)` (which can't be JIT-compiled if the body has data-dependent shapes), `lax.scan` unrolls the loop at compile time. The `length=9` here is the maximum number of moves in a Tic-Tac-Toe game.

### Run

```
python ch01/scripts/iter06_jax_vmap.py --epochs 2000 --n-envs 512 --eval-every 100
```

Each "epoch" now plays **512 games in parallel**. In 2000 epochs, the agent sees $2000 \times 512 = 1{,}024{,}000$ games of self-play — compared to 2,000 games in Experiment 01.

### Evaluate

**Expected results after 2000 epochs (512 parallel games each):**

| Metric | Exp01 Tabular (2K games) | Vectorized (1M+ games) |
|---|---|---|
| Win rate vs. random (as X) | ~95–99% | ~99%+ |
| Optimal move accuracy (offline) | ~70–85% | ~90–98% |
| Wall-clock (2000 epochs) | ~2–5s | ~1–3s |
| Total games played | 2,000 | 1,024,000 |

**The key insight:** Same epoch budget, 512× more experience. The Q-table fills out much more thoroughly because the agent explores a vastly larger portion of the state space. Optimal move accuracy — the metric that exposed weaknesses in Experiment 01 — jumps dramatically.

**Plots to generate:**
- Optimal move accuracy vs. epoch: Exp01 tabular vs. vectorized (should show vectorized converging much faster)
- Games per second comparison: NumPy serial vs. JAX serial vs. JAX vmap
- Q-table coverage: percentage of valid states visited, by epoch

> **Checkpoint:** Save Q-table to `ch01/checkpoints/iter06_jax_vmap_qtable.npy`  
> **Checkpoint:** Save metrics to `ch01/reports/iter06_jax_vmap.json`  
> **Checkpoint:** Save plots to `ch01/plots/iter06_*.png`

### Identify Improvements

**What's working:**
- Massive throughput increase with zero algorithm changes. Same Q-learning, just more games.
- Optimal move accuracy is now in the 90s — the agent has seen nearly the entire state space.

**What's not working:**
- This is still tabular Q-learning. The Q-table approach doesn't scale to Connect 4 (~4.5 trillion states) regardless of how many games we parallelize.
- We're not using the GPU for gradient-based learning yet — just for parallel environment stepping.

**What to try next:**
- Replace the Q-table with a JAX neural network and run the entire pipeline — environment, agent, loss, gradients — on the GPU in one fused `jit` call.

---

## Iteration 3: End-to-End JAX Neural Network

### Build

We replace the Q-table with a neural network written in a JAX neural network library. Two good options:

- **Flax (Linen)** — Google's official library, widely used in research
- **Equinox** — A lighter, more Pythonic library by Patrick Kidger

We'll use **Equinox** for simplicity, but the concepts transfer directly to Flax.

```python
import equinox as eqx
import optax  # JAX optimizer library

class QNetwork(eqx.Module):
    layers: list

    def __init__(self, key):
        key1, key2, key3 = jax.random.split(key, 3)
        self.layers = [
            eqx.nn.Linear(9, 64, key=key1),
            eqx.nn.Linear(64, 64, key=key2),
            eqx.nn.Linear(64, 9, key=key3),
        ]

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = jax.nn.relu(layer(x))
        return self.layers[-1](x)  # raw Q-values for 9 actions
```

**The full training loop in JAX:**

```python
@eqx.filter_jit
def train_step(model, target_model, opt_state, batch):
    """Single gradient update — fully JIT-compiled."""
    def loss_fn(model):
        q_values = jax.vmap(model)(batch.states)                # (B, 9)
        q_taken = q_values[jnp.arange(len(batch.actions)), batch.actions]  # (B,)
        
        next_q = jax.vmap(target_model)(batch.next_states)      # (B, 9)
        next_q = jnp.where(batch.legal_masks, next_q, -jnp.inf)
        target = batch.rewards + 0.99 * jnp.max(next_q, axis=-1) * (1 - batch.dones)
        
        return jnp.mean((q_taken - jax.lax.stop_gradient(target)) ** 2)
    
    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state, model)
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss
```

**What's new compared to the PyTorch DQN (Experiment 01, Iteration 3):**

| Aspect | PyTorch DQN | JAX DQN |
|---|---|---|
| Environment execution | CPU, serial | GPU, 512 games parallel |
| Gradient computation | `loss.backward()` | `eqx.filter_value_and_grad()` |
| Compilation | None (eager) | Full JIT via `@eqx.filter_jit` |
| Optimizer | `torch.optim.Adam` | `optax.adam()` |
| Target network update | Manual `copy.deepcopy` | `eqx.tree_at` or `jax.tree.map` |
| Replay buffer | Python `deque` | JAX arrays with circular index |

**The replay buffer in JAX** is a fixed-size array with a write pointer, so it can live on the GPU:

```python
class ReplayBuffer(NamedTuple):
    states: jnp.ndarray       # (capacity, 9)
    actions: jnp.ndarray      # (capacity,)
    rewards: jnp.ndarray      # (capacity,)
    next_states: jnp.ndarray  # (capacity, 9)
    dones: jnp.ndarray        # (capacity,)
    legal_masks: jnp.ndarray  # (capacity, 9)
    ptr: int                   # write position
    size: int                  # current number of valid entries
```

### Run

```
python ch01/scripts/iter07_jax_dqn.py --epochs 2000 --n-envs 512 --eval-every 100
```

Each epoch: play 512 games in parallel → store transitions in GPU replay buffer → do 4 gradient steps on random mini-batches → repeat.

### Evaluate

**Expected results after 2000 epochs:**

| Metric | PyTorch DQN (Exp01) | JAX DQN (this) |
|---|---|---|
| Win rate vs. random (X) | ~93–98% | ~97–99% |
| Optimal move accuracy | ~60–75% | ~85–95% |
| Wall-clock (2000 epochs) | ~30–60s | ~5–10s |
| Total games seen | 2,000 | 1,024,000 |

The JAX DQN isn't better because JAX is a better framework — it's better because **512× more games feed the replay buffer**, giving the neural network dramatically more diverse data within the same epoch budget.

**Plots to generate:**
- Loss curve: JAX DQN vs. PyTorch DQN (JAX should be smoother due to more data)
- Optimal move accuracy: 5-way comparison across all iterations
- Wall-clock time per epoch: NumPy → PyTorch → JAX serial → JAX vmap
- GPU utilization trace (if running on Colab with `nvidia-smi`)

> **Checkpoint:** Save model to `ch01/checkpoints/iter07_jax_dqn.eqx`  
> **Checkpoint:** Save metrics to `ch01/reports/iter07_jax_dqn.json`  
> **Checkpoint:** Save plots to `ch01/plots/iter07_*.png`

### Identify Improvements

**What's working:**
- End-to-end GPU pipeline: environment, agent, loss, gradients — all in one `jit` call.
- ~85–95% optimal move accuracy is the best we've achieved, and it trained in seconds.
- The JAX codebase is arguably *simpler* than Pytorch once you internalize the pure-function pattern — no `model.train()`, no `optimizer.zero_grad()`, no device management.

**What we'd do with more time (but won't — we're moving to Chapter 2):**
- **Board symmetry augmentation inside `vmap`.** Apply all 8 symmetries to each game state before updating — effectively 8× more data for free.
- **Prioritized experience replay** in JAX — sort the replay buffer by TD error, sample proportionally.
- **Population-based training** — use `pmap` to run multiple agents with different hyperparameters across GPU cores simultaneously.

---

## Experiment 02 Summary

| Iteration | Method | Optimal Move Accuracy | Wall-Clock | Key Takeaway |
|---|---|---|---|---|
| 1 | JAX tabular Q (serial) | ~70–85% | ~1s | JAX's pure-function model; `jit` speedup |
| 2 | JAX tabular Q (`vmap` ×512) | ~90–98% | ~2s | Vectorization = 512× more data in same budget |
| 3 | JAX DQN (`vmap` + Equinox) | ~85–95% | ~8s | Full GPU pipeline; neural net benefits from scale |

### The JAX Mental Model

The single most important thing to take away:

> **JAX doesn't make your algorithm better. It makes your iteration loop faster.**

Same Q-learning. Same DQN. Same 2000-epoch budget. But by vectorizing across 512 environments and JIT-compiling the entire pipeline, we turned a 60-second experiment into a 5-second experiment. In a research loop where you run 20 experiments per hour, that's the difference between testing 4 ideas and testing 50.

### What carries forward to Chapter 2

- **Vectorized environments.** Every chapter from here on uses `vmap`-ed environments as the default. Serial execution is over.
- **Pure-function discipline.** Writing environments and agents as pure functions is initially annoying and eventually liberating. It makes debugging, testing, and parallelization trivial.
- **JAX neural network patterns.** The Equinox/Optax training loop from Iteration 3 is the template for every neural agent going forward.
- **The GPU replay buffer.** Keeping data on-device eliminates CPU↔GPU transfer overhead. This matters more as environments and models grow.

---

**Previous: [Experiment 01 — Tic-Tac-Toe from Random to Learned](ch01_experiment01.md)**  
**Next: Chapter 2 — Planning and Tree Search Integration**
