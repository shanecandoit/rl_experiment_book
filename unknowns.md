
# Ambiguities and Underexplored Areas (What we need to figure out)

While the conceptual outline is incredibly strong, there are a few pedagogical and technical realities we haven't fully solved yet:

1. The "JAX vs. PyTorch" Cognitive Load
- *The Problem:* We introduce PyTorch early on for basic neural networks, but to execute the massive batch sizes required for the NeurIPS 2025 paper and environment vectorization, we pivot heavily to JAX. 
- *The Ambiguity:* Do we teach both frameworks side-by-side, or do we transition linearly? Switching syntaxes mid-book might frustrate the "fast iteration" loop. We need to clearly define *when* and *why* we switch to JAX (likely around Chapter 4 or 6).

2. The Hardware Reality of Fine-Tuning LLMs (Chapter 8)
- *The Problem:* The book promises to work on a local setup or a Colab notebook. However, loading an LLM (even a small 3B parameter model), a PPO Actor, a Critic, and a Reference Model simultaneously into Colab GPU memory (usually 16GB VRAM on the free tier) will result in Out-of-Memory (OOM) errors. 
- *The Missing Piece:* We have not yet discussed integrating Parameter-Efficient Fine-Tuning (PEFT) techniques like LoRA (Low-Rank Adaptation) or QLoRA (Quantization). We *must* explicitly include LoRA in Chapter 8 to make the 2000-epoch LLM fine-tuning physically possible for the reader.

3. Implementing Custom JAX Environments
- *The Problem:* To use JAX's massive batch-size superpowers (`jax.vmap`), the *environment itself* must be written in JAX. If we use standard Python environments (like standard OpenAI Gym), JAX has to communicate back to the CPU on every step, bottlenecking the system and ruining the fast loop.
- *The Ambiguity:* Are we going to provide pre-written JAX environments (like Brax or customized gridworlds) for the reader to download, or are we teaching them how to write JAX environments from scratch? Teaching environment-writing is a massive tangent; providing pre-built ones keeps them focused on the RL algorithms. We need to specify that we are *providing* the environments.

4. Credit Assignment in Multi-Agent RL
- *The Problem:* In Overcooked, if Agent A chops the onion and Agent B serves the soup, who gets the +1 reward? We stated we would test variations in reward credit assignment, but we haven't defined the mechanism. 
- *The Missing Piece:* We need to explicitly decide if we are teaching Value Decomposition Networks (VDN) or QMIX to handle this, or if we are sticking to a simpler heuristic-based shared reward. (For the 2000-epoch limit, VDN is likely the fastest to implement and train).

[Back to Readme](README.md)
