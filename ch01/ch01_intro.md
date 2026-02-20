# Chapter 1: Foundations — State-Spaces and Rapid Iteration

## Why Start Here

Reinforcement learning has a reputation problem. Most introductions front-load pages of Bellman equations, convergence proofs, and Markov chain formalism before you ever run an agent. By the time you get to code, you've forgotten why you cared.

This book takes the opposite approach. **You will run an experiment in the first ten minutes.** The math will arrive when you need it — as a tool to explain what you just observed, not as a prerequisite gatekeeping the fun part.

## The 2000-Epoch Constraint

Every experiment in this book is capped at **2000 training epochs**. This is not a suggestion — it's the central design constraint of the entire curriculum.

Why? Because in practice, the difference between a good RL engineer and a mediocre one is rarely "who can wait longer for training to converge." It's **who can iterate faster.** A 2000-epoch budget forces you to:

- **Think before you train.** You can't brute-force your way to convergence. Every architectural choice, every hyperparameter, every reward signal has to earn its place.
- **Evaluate critically.** When training is cheap, you actually look at the results instead of kicking off a 48-hour job and hoping for the best.
- **Build intuition.** Short runs give you dozens of data points per hour. You start to *feel* what's working before the loss curve confirms it.

The work loop is always the same:

```
Build → Run → Evaluate → Identify Improvements → Repeat
```

This is not just pedagogy — it mirrors how modern RL research actually operates. DeepMind and OpenAI don't ship their first training run. They ship their hundredth.

## The Environment: Tic-Tac-Toe

We start with Tic-Tac-Toe. Yes, it's a solved game. That's the point.

A solved game gives us something priceless: **a known-correct answer to compare against.** When your agent makes a suboptimal move, you don't have to guess whether it's the agent's fault or the environment's — you can look it up. Optimal play in Tic-Tac-Toe always results in a draw when both sides play perfectly.

### Why not something flashier?

Because debugging is the actual skill. If your agent can't learn Tic-Tac-Toe in 2000 epochs, the problem is in your code, your representation, or your learning algorithm — not in the environment complexity. By the time we leave this chapter, you'll have built the debugging reflexes that carry through every chapter that follows.

### The state space

Tic-Tac-Toe has a small, fully observable state space:

| Property | Value |
|---|---|
| Board positions | 3×3 = 9 cells |
| Cell states | Empty (0), X (1), O (−1) |
| State vector | 9-dimensional integer vector |
| Legal game states | ~5,478 (accounting for symmetry and terminal states) |
| Action space | 0–8 (index of the cell to play) |

We represent the board as a flat vector of length 9. No images, no convolutions, no spatial encoding tricks. Just raw state → action mapping. This keeps the compute budget focused entirely on **learning dynamics**, not perception.

## What We'll Build

This chapter contains **two experiments**. The first teaches an agent to play Tic-Tac-Toe across four iterations, each building on the failures of the last. The second ports the best approach into JAX, introducing vectorized environments and hardware-accelerated training.

### Experiment 01 — From Random to Learned

| Iteration | What We Build | What We Learn |
|---|---|---|
| **1** | Random baseline agent | How to measure: win rate, draw rate, loss rate |
| **2** | Tabular Q-learning (NumPy) | The explore-exploit tradeoff; why tables work for small state spaces |
| **3** | Simple neural network (PyTorch) | Function approximation; why it's harder than tabular for this problem |
| **4** | Tuned neural network + offline eval | Hyperparameter sensitivity; using known-optimal data to validate |

### Experiment 02 — Moving to JAX

| Iteration | What We Build | What We Learn |
|---|---|---|
| **1** | JAX environment + tabular Q-learning port | Pure-function paradigm, `jit`, key-based RNG |
| **2** | Vectorized self-play (vmap) | Running 512 games in parallel on one GPU call |
| **3** | JAX neural network (Flax/Equinox) | End-to-end JIT-compiled training loop |

Each iteration follows the same structure:

1. **Build** — What we're changing and why
2. **Run** — Training within the 2000-epoch budget
3. **Evaluate** — Metrics, plots, and what they tell us
4. **Identify Improvements** — What's broken, what's promising, what to try next

## Running the Code: Local Setup and Google Colab

Every script and notebook in this book is designed to run in one of two places:

1. **Locally** — on your own machine, with or without a GPU
2. **Google Colab** — free, browser-based, GPU-equipped notebooks

You do not need expensive hardware. Tic-Tac-Toe trains in seconds on a CPU. Later chapters (JAX parallelization, PPO) benefit from a GPU, but Colab's free tier is sufficient for everything in this book.

### Option A: Google Colab (Recommended for Getting Started)

Colab gives you a pre-configured Python environment with NumPy, PyTorch, and JAX already installed. If you've never used it:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Sign in with a Google account
3. Click **File → New notebook** (or open one of the chapter notebooks directly from GitHub)

**Key things to know about Colab:**

| Concept | What it means |
|---|---|
| **Runtime** | The virtual machine running your code. It resets after ~90 min of inactivity. |
| **Runtime type** | Go to **Runtime → Change runtime type** to select CPU, T4 GPU, or TPU. Use **T4 GPU** for chapters involving JAX or PyTorch training. |
| **Cells** | Notebooks are divided into code cells and text cells. Run a cell with `Shift+Enter`. |
| **State** | Variables persist between cells within a session. If you restart the runtime, all state is lost. |
| **File system** | Colab gives you a temporary disk. Files disappear when the runtime resets. Use Google Drive mounting to persist outputs. |
| **Installing packages** | Run `!pip install package_name` in a code cell. The `!` prefix runs shell commands. |

**Mounting Google Drive (to save checkpoints):**
```python
from google.colab import drive
drive.mount('/content/drive')

# Save outputs to Drive so they survive runtime resets
OUTPUT_DIR = '/content/drive/MyDrive/rl_experiments/ch01'
```

**Checking your GPU:**
```python
!nvidia-smi  # Shows GPU model and memory — empty output means CPU-only runtime
```

> **Tip:** Colab notebooks can also be run in VS Code using the Jupyter extension. If you prefer a local editor with Colab's compute, look into `colab-ssh` or just run locally.

### Option B: Local Setup

If you prefer working locally (VS Code, terminal, your own GPU):

```bash
# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
.venv\Scripts\activate      # Windows

# Install dependencies
pip install numpy torch matplotlib jax jaxlib
```

For JAX with GPU support locally, follow the [official JAX install guide](https://github.com/google/jax#installation) — it requires a matching CUDA version. On Colab, JAX + GPU works out of the box.

### What's installed where

| Package | Used in | Colab pre-installed? |
|---|---|---|
| NumPy | Experiment 01 (tabular Q-learning) | Yes |
| PyTorch | Experiment 01 (DQN iterations) | Yes |
| JAX | Experiment 02 (vectorized training) | Yes (GPU-ready) |
| Matplotlib | All experiments (plots) | Yes |

## Tools and Setup

All code for this chapter uses:

- **Python 3.10+**
- **NumPy** — for the tabular Q-learning implementation and environment logic
- **PyTorch** — for the neural network iterations
- **JAX** — for vectorized, hardware-accelerated training (Experiment 02)
- **Matplotlib** — for evaluation plots

The environment, the agent, and the training loop all live in single-file scripts. No frameworks, no abstractions, no magic. You should be able to read any script top to bottom and understand exactly what it does.

```bash
# Environment setup
pip install numpy torch matplotlib jax jaxlib
```

## Evaluation Strategy

We measure three things after every training run:

1. **Win rate vs. random opponent** — Can the agent beat a random player? (This is a low bar.)
2. **Draw rate vs. optimal opponent** — Against perfect play, a well-trained agent should draw ~100% of the time.
3. **Invalid move rate** — How often does the agent try to play in an occupied cell? (This is a proxy for whether the representation is working at all.)

We'll also use the `fczaja/tic-tac-toe` dataset from Hugging Face as an **offline oracle** — given a board state, we can instantly check whether the agent's chosen move matches known-optimal play without simulating a full game.

---

**Next: [Experiment 01 — Tic-Tac-Toe from Random to Learned](ch01_experiment01.md)**  
**Also: [Experiment 02 — Moving to JAX](ch01_experiment02.md)**