# Weight-Based Episodic Memory: Multi-Agent Continual-Learning LoRA Simulation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Custom_Loop-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Unsloth](https://img.shields.io/badge/Unsloth-Qwen3.5--9B_(4--bit)-10B981?style=flat)
![PEFT](https://img.shields.io/badge/PEFT-Per--Agent_LoRA-6366F1?style=flat)
![Colab](https://img.shields.io/badge/Google_Colab-GPU_Ready-F9AB00?style=flat&logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat)

---

## Table of Contents

- [Key Features & Tech Stack](#key-features--tech-stack)
- [Overview](#overview)
- [Process Visuals & Demos](#process-visuals--demos)
- [Technical Architecture](#technical-architecture)
- [Installation & Usage](#installation--usage)
- [Outcome & Observed Results](#outcome--observed-results)
- [Reflections: Engineering Tradeoffs & Challenges](#reflections-engineering-tradeoffs--challenges)
- [Next Steps & Call to Action](#next-steps--call-to-action)
- [Conclusion](#conclusion)
- [License](#license)
- [Citations & Acknowledgments](#citations--acknowledgments)

---

## Key Features & Tech Stack

- **Core Stack:** Python, PyTorch (custom training loop), Unsloth (`unsloth/Qwen3.5-9B` 4-bit), Hugging Face `peft` & `transformers`, `bitsandbytes` (`AdamW8bit`), Google Colab GPU (L4 / A100).
- **Weight-Based Long-Term Memory:** Each AI agent stores its memories inside its own lightweight **LoRA adapter** rather than relying on an ever-growing chat history.
- **Single-GPU Multi-Agent Swapping:** Runs multiple distinct AI personalities on one frozen 9B base model by hot-swapping per-agent LoRA weights between GPU VRAM and CPU RAM (~20 ms per swap).
- **Biologically Inspired Wake–Sleep Cycle:** Agents explore during the "day," wipe their short-term memory at night, and undergo a multi-phase **Sleep Consolidation** loop to distill experiences into weights.
- **Deterministic Non-LLM World Engine:** A rule-based Python sandbox owns all ground-truth physics (rooms, inventory, puzzles, combat, HP, and fog-of-war) to eliminate state hallucination.
- **100% Valid Structured Actions:** Custom schema-forced JSON decoding guarantees valid action syntax while decoupling speech (`say`) from physical actions (`move`, `take`, `drop`, `inspect`, `use`, `wait`).
- **Intrinsic Curiosity & Mortality:** Agents learn from genuine surprise (prediction-error compression) rather than hardcoded puzzle hints, and destroyed units are replaced by blank-slate robots to test cultural knowledge transfer.

---

## Overview

* **The Problem:** Most AI agents suffer from digital amnesia—they only remember what fits inside their current conversation window and revert to blank slates once it resets.
* **The Core Idea:** This project explores a biologically inspired alternative: consolidating new experiences directly into an agent's neural weights through backpropagation, similar to how humans form long-term memories.
* **The Environment:** Autonomous robot agents wake up inside a multi-room environment with puzzles, and a hostile Stone Golem enemy.
* **Nightly Memory Wipe:** Instead of relying on an endless transcript of past days, each robot's short-term memory is completely wiped every night.
* **Sleep Consolidation via LoRA:** During a nightly "sleep" phase, each robot trains its own tiny set of neural adapter weights (**LoRA**) to retain what it discovered, who it talked to, and which rooms are dangerous, then must recall its past from scratch the next morning.

### How a Simulated Day Works

1. **Wake Up & Recall:** At the start of each new day, each robot wakes with an empty context window and queries its own neural weights to remember what happened on previous days.
2. **Explore & Communicate:** For 10 turns ("ticks"), the robots explore interconnected rooms, pick up tools, solve two-stage puzzles, fight or avoid hazards, and talk to each other in real time.
3. **Measure Surprise:** After every turn, the system measures how surprised each robot was by the outcome of its action.
4. **Sleep & Consolidate:** At night, each robot reviews its most surprising moments, summarizes its day in its own words, and updates its personal LoRA weights—reinforcing useful discoveries and suppressing failed or harmful actions.

---

## Process Visuals & Demos

### System Architecture Schematic

```mermaid
flowchart LR
    subgraph Waking["Waking Phase (10 Ticks / Day)"]
        W["Deterministic World Engine<br/>(6 Rooms, Items, Fixtures, Stone Golem)"]
        S["Observation + Fog-of-War"]
        M["Frozen Qwen3.5-9B Base<br/>+ Active Agent LoRA"]
        D["Schema-Forced JSON Decoder<br/>(thought, say, action, arg)"]
        W --> S --> M --> D --> W
    end

    subgraph Sleep["Sleep Consolidation (Context Wiped)"]
        P1A["Phase 1A: World Model<br/>(EVENTS-only NLL)"]
        P1B["Phase 1B: Episodic Reflection<br/>(Multi-Day Replay + Anchors)"]
        LP["Intrinsic Motivation<br/>(2-Step Learning Progress)"]
        P2["Phase 2: Policy Update<br/>(Reward Weighting + Field UL)"]
        P1A <--> P1B --> LP --> P2
    end

    D -- "Daily Telemetry + Pre-Sleep Surprise" --> P1A
    P2 -- "Updated Per-Agent LoRA (~20ms Swap)" --> M
```
*Figure 1: End-to-end Waking–Sleep continual-learning loop. One frozen 9B base model serves multiple agents by swapping per-agent LoRA adapters between CPU RAM and GPU VRAM.*

### Live Simulation Walkthrough

[![Watch the Demo]()](https://github.com/user-attachments/assets/a9cc3e1c-e38e-4085-b3bf-bc1c5d617a7c)

*Video 1: Demonstrating running the program on Google Colab, demonstrating empty-context wake-up recall, decoupled speech/action turns, and post-sleep weight updates.*

### Sample Emergent Dialogue (Day 1 & Day 3)

```text
[T00 | atrium | HP 5/5] unit_01 -> take('iron_key') | say="Greetings. I am unit_01. I see an iron_key here. I will take it."
[T00 | atrium | HP 5/5] unit_02 -> inspect('unit_01') | say="unit_01, what have you found?"
[T01 | atrium | HP 5/5] unit_01 -> wait('') | say="I found an iron_key. It might open the vault or the armory doors."
[T01 | atrium | HP 5/5] unit_02 -> move('north') | say="I will head to the archive."
...
[T25 | vault  | HP 5/5] unit_01 -> wait('') | say="I dropped the tablet. I will wait for you to pick up the key."
[T25 | vault  | HP 5/5] unit_02 -> wait('') | say="I see you dropped the tablet. Where is the key?"
[T26 | vault  | HP 5/5] unit_02 -> wait('') | say="The key is not showing up in the list. I will wait."
```
*Excerpt from an unscripted run: on Day 1, the two agents divide exploration tasks organically; on Day 3, `unit_02` detects in real time that `unit_01` misplaced the `iron_key` in another room.*

---

## Technical Architecture

For readers interested in the underlying ML mechanics:

- **Custom PyTorch Loop (No `SFTTrainer`):** Exact token-span slicing via prefix-divergence allows loss masking strictly onto `EVENTS:` payload tokens during Phase 1A (preventing identity bleed and boilerplate compression) and strictly onto `"action"`, `"arg"`, or `"say"` value tokens during Phase 2 unlikelihood penalties.
- **Interleaved Phase 1 (1A + 1B):** Alternates world-model compression (`EVENTS:`-only cross-entropy with 25% high-surprise replay) and episodic reflection distillation (generated with the agent's own LoRA active, gated per day until every prior day's loss drops below `0.25`).
- **Intrinsic Learning-Progress Reward (2-Step Return):** After Phase 1, each tick's `EVENTS:` negative log-likelihood is re-scored ($S^{\text{after}}$). Base reward is $R_t = \max(0, (S^{\text{before}} - S^{\text{after}}) - 0.15)$ with $0.5^k$ repetition decay. A discounted 2-step return ($R_t + 0.5 \cdot R_{t+1}$) credits speech on tick $t$ when a partner's surprising reply arrives on tick $t+1$.
- **Field-Selective Unlikelihood & Organic Pivots:** Failed actions or speaking into an empty room apply $-\log(1 - p)$ unlikelihood strictly to the offending JSON value tokens—leaving JSON syntax and internal `"thought"` reasoning untouched—paired with an organic `pivot_buffer` replaying real `(failed -> valid recovery)` transitions from the agent's own history.
- **Curiosity-vs-Pain Guard:** Taking unprovoked damage from the `stone_golem` gates learning-progress reward to `0.0` so surprise from getting hit cannot accidentally reinforce walking into danger unarmed.

---

## Installation & Usage

### Prerequisites
- **Recommended:** Google Colab with an **NVIDIA L4 (24 GB VRAM)** or **A100** GPU.
- **Local Alternative:** Linux / WSL2 with Python 3.10+, CUDA 12+, and at least 16–24 GB VRAM.

### Option 1: Run in Google Colab (Recommended)

1. Open the notebook (`main.ipynb`) in Google Colab.
2. Select **Runtime → Change runtime type → L4 GPU** (or A100).
3. Run **Cells 1 through 5** in order:
   - **Cell 1:** Installs dependencies (`unsloth`, `bitsandbytes`, `peft`, `trl`, `accelerate`) and sets `Config` hyperparameters.
   - **Cell 2:** Defines the deterministic `RuinsWorld` engine (6 rooms, items, fixtures, `stone_golem`, HP, and replacement spawning).
   - **Cell 3:** Loads 4-bit `unsloth/Qwen3.5-9B`, initializes `ModelHost`, and registers per-agent LoRA adapters.
   - **Cell 4:** Defines `SleepConsolidator` (Phase 1A/1B, 2-step learning progress, Phase 2 policy update, and post-Phase-2 memory guard).
   - **Cell 5:** Executes the multi-day waking–sleep loop and runs the final empty-context recall probe.

### Option 2: Local Python Setup

```bash
git clone https://github.com/DanielKaeseberg/llm-world-sandbox.git
cd llm-world-sandbox

python -m venv .venv
source .venv/bin/activate

pip install --upgrade --no-cache-dir "unsloth[colab-new] @ git+[https://github.com/unslothai/unsloth.git](https://github.com/unslothai/unsloth.git)"
pip install --no-deps bitsandbytes accelerate peft trl triton cut_cross_entropy unsloth_zoo
pip install sentencepiece protobuf "datasets>=3.4.1" huggingface_hub hf_transfer

python run_simulation.py
```

### Customizing the Simulation

Adjust core parameters inside `Config` (Cell 1):

```python
@dataclass
class Config:
    num_days: int = 3               # Number of simulated wake-sleep cycles
    ticks_per_day: int = 10         # Actions per waking day
    lora_r: int = 16                # LoRA rank per agent
    phase1_lr: float = 2e-4         # World-model + reflection consolidation LR
    phase2_lr: float = 7e-5         # Policy update LR
    two_step_gamma: float = 0.5     # 2-step credit discount for dialogue
    compression_floor: float = 0.15 # Minimum surprise drop required for reward
```

---

## Outcome & Observed Results

Across multi-day runs on a 4-bit 9B model, the prototype achieved:

- **100% Schema-Valid Actions:** Zero malformed JSON turns across all days without spending LoRA capacity on syntax memorization.
- **Organic Two-Stage Puzzle Solving:** Agents autonomously discovered the `iron_key`, read the `etched_tablet`, unlocked the `sealed_box`, retrieved the `power_core`, and activated the `relay_console` with zero hardcoded puzzle hints.
- **Emergent Multi-Turn Coordination:** Decoupling `"say"` from physical verbs and adding 2-step credit assignment increased active communication from near-zero to **5–8 speech ticks per 10-tick day**, including spontaneous division of labor and real-time error checking between agents.
- **Healthy Exploration Entropy:** Maintained `1.5–2.2` bits of action entropy across days after gating passive `wait` reward loops.

---

## Reflections: Engineering Tradeoffs & Challenges

Building continual learning inside LoRA weights surfaced several non-obvious failure modes that shaped the architecture:

1. **Why Agents Stopped Talking (and How Decoupling Fixed It):** In early versions where `talk` was a standalone action, agents quickly learned to stay silent. Speaking produced `"You said: ..."`—which the model already predicted with near-zero surprise—while a partner's reply arrived one tick later and got credited to the next physical verb. Decoupling `"say"` into a parallel JSON field and adding a 2-step return restored natural conversation.
2. **The Passive-Observer Reward Bug:** When `unit_02` stood still (`wait`) next to `unit_01` while `unit_01` unlocked the vault, `unit_01`'s surprising actions flooded `unit_02`'s observation log—causing Phase 2 to reward `unit_02` for freezing in place (`entropy = 0.00`) and repeating `"Got it."`. Strictly gating `wait` to `0.0` 1-step reward broke the freeze loop.
3. **Teacher-Forcing vs. Autoregressive Recall Collapse:** Even when multi-day reflection loss dropped to `0.01–0.03`, empty-context wake-up queries occasionally collapsed onto the most recent day's memory. Because teacher forcing averages NLL over ~90 tokens, a weak first branch-point token (NLL `1.0`) is hidden by 89 near-zero body tokens (`0.001`), yet during generation that single first token determines which day's memory cascades out. Addressing this requires prefix-free reflection targets, unique opening words, and higher loss weight on the opening tokens.
4. **Why No Synthetic Hints:** Early drafts used static JSON anchor examples to prevent syntax drift, which risked leaking puzzle hints. Moving JSON structure into deterministic constrained decoding eliminated static anchors entirely, keeping policy updates 100% experience-driven.

---

## Next Steps & Call to Action

This is an active research prototype. Planned milestones include:

- **Prefix-Gated Multi-Day Recall (v0.9.2):** Weighting opening reflection tokens `6x–8x` and gating Phase 1B on opening-token NLL (`< 0.05`) to scale clean episodic separation to 7+ simulated days.
- **Expanded Combat & Cultural Transmission Tests:** Raising inventory capacity (`1 -> 2`) and placing key items inside the Stone Golem's `sanctum` to test whether surviving veterans warn newly spawned blank-slate units (`unit_03+`) about lethal hazards.
- **2027 Goal:** Benchmark sparse/targeted LoRA updates against full-rank adapters across 10+ day multi-agent runs and publish an interactive web replay viewer for inspecting per-tick surprise, dialogue, and memory recall side by side.

### Get Involved

Feedback, ablation ideas, and pull requests are welcome!

- **Open an Issue:** Share bug reports, continual-learning hypotheses, or new room/puzzle designs via GitHub Issues.
- **Contributing:** Fork the repo, create a feature branch (`git checkout -b feature/your-idea`), and open a Pull Request with a brief summary of your run logs. Please follow the [Contributor Covenant Code of Conduct](https://www.contributor-covenant.org/).
- **Connect:** [LinkedIn](https://www.linkedin.com/in/daniel-kaeseberg/) · [GitHub](https://github.com/DanielKaeseberg) · [Email](mailto:daniel.kaeseberg@gmail.com)

---

## Conclusion

Thank you for reading! This project started as a simple question of whether an LLM could learn beyond context windows, and grew into a full continual-learning testbed exploring memory consolidation, intrinsic curiosity, and emergent multi-agent communication. Feel free to run the notebook, break the world engine, or reach out if you are exploring similar ideas in persistent AI agents.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## Citations & Acknowledgments

- **Base Model:** Qwen Team, *Qwen3.5 Technical Series* (`unsloth/Qwen3.5-9B`).
- **Efficient Fine-Tuning:** [Unsloth](https://github.com/unslothai/unsloth), Hugging Face [PEFT](https://github.com/huggingface/peft), and `bitsandbytes`.
- **Conceptual Inspiration:** Complementary Learning Systems (McClelland, McNaughton & O'Reilly), Intrinsic Motivation via Learning Progress / Compression Progress (Schmidhuber), and Unlikelihood Training (Welleck et al.).
