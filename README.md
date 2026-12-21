<p align="center">
  <img src="assets/triedecision-banner.svg" width="460" alt="TrieDecision" />
</p>

<p align="center">
  <strong>A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions</strong>
</p>

<p align="center">
  <a href="https://huggingface.co/TrieDecision/TrieDecision-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-TrieDecision--4B-blue" alt="Hugging Face · TrieDecision-4B" /></a>
  <a href="https://arxiv.org/abs/2612.30851"><img src="https://img.shields.io/badge/arXiv-2612.30851-b31b1b" alt="arXiv:2612.30851" /></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick%20Start-Python%20%7C%20CLI-2F855A" alt="Quick Start" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmark-results">Benchmarks</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#request-and-response-format">Request Format</a> ·
  <a href="#citation">Citation</a>
</p>

---

**TrieDecision** is an open-vocabulary probabilistic multimodal decision model built on **Qwen3.5-4B**. Given a shared multimodal context (text + optional images), one or more typed decision questions (`choice`, `noul`, `score`, `multilabel`), and arbitrary natural-language candidate options, TrieDecision evaluates all questions and candidates in a **single forward pass** and returns calibrated probabilities—without autoregressive text generation or fixed answer symbol codebooks.

This repository provides the official inference engine, Python API, and CLI runner for **TrieDecision-4B**.

<a id="highlights"></a>

## ✨ Highlights

- **Three-Level Trie Computation Reuse (`L1 → L2 → L3`)**: Encodes the shared multimodal context once (`L1`), branches into isolated questions (`L2`), and branches into isolated candidate options (`L3`) via layerwise KV cache reuse (full-attention layers) and explicit Gated DeltaNet recurrent state forking (linear-attention layers).
- **Zero Cross-Question Interference (`0.00%` +4D Flip)**: Strictly blocks lateral attention and recurrent state leakage across sibling questions. Bundling multiple questions or appending unrelated distractors never alters another question's decision.
- **Single-Point Symmetric Set Interaction & Order Equivariance (`0.00%` Flip)**: Candidates remain strictly isolated throughout the backbone; all cross-candidate comparison happens exclusively inside a lightweight, position-free **Symmetric Set Interaction** module (`SetEncoder`), achieving `0.00%` permutation flips and `4.35e-6` worst-case probability drift.
- **Open-Vocabulary Arbitrary-$K$ Scoring**: A shared scalar scoring head scores any number of natural-language candidates across `choice`, `noul` (binary), `score` (rubric/expected value), and `multilabel` modes without fixed `A–Z` LM-head symbol constraints.

<a id="architecture"></a>

## 🧠 Architecture

### Paradigm Comparison

<p align="center">
  <img src="assets/paradigm_comparison.png" width="100%" alt="Comparison of single-sequence packing, question-granular partitioning, and TrieDecision three-level Trie isolation." />
</p>

Unlike single-sequence packing (which suffers from cross-question interference and asymmetric causal option coupling) or question-granular partitioning (which still leaks causal order across options and relies on closed LM-head symbols), **TrieDecision** decouples the request into three hierarchical levels with **intra-block bidirectional attention** and **unidirectional ancestor reuse**.

### Model Overview

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="TrieDecision overview: L1 Shared Context -> L2 Isolated Questions -> L3 Isolated Candidates -> Symmetric Set Interaction (SetEncoder) -> Shared Scoring Head -> Probabilities." />
</p>

1. **Level 1 — Shared Context ($C$)**: Multimodal state and images are encoded once per request into a read-only layerwise KV cache and recurrent state.
2. **Level 2 — Isolated Questions ($`Q_1, \dots, Q_M`$)**: Each question reads $(C, Q_i)$ in parallel without seeing sibling questions or any candidate text.
3. **Level 3 — Isolated Candidates ($`A_{i,1}, \dots, A_{i,K_i}`$)**: Each candidate reads only its own ancestor path $(C, Q_i, A_{i,j})$, producing an isolated terminal hidden representation $\mathbf{u}_{i,j}$.
4. **Symmetric Set Interaction & Shared Scoring Head**: Within each question, $`\{\mathbf{u}_{i,1}, \dots, \mathbf{u}_{i,K_i}\}`$ interact exclusively through a 2-layer position-free Pre-LN Transformer (`SetEncoder`), followed by a shared residual linear head yielding open-vocabulary scalar logits $s_{i,j}$ and probabilities $\mathbf{p}_i$.

<a id="benchmark-results"></a>

## 📊 Benchmark Results

### Accuracy Across Twelve Public Benchmarks (%)

Evaluation spans twelve publicly available text and multimodal decision benchmarks (see [Evaluation Benchmarks](#evaluation-benchmarks)). `+4D Flip (%)` measures top-1 decision changes when appending four unrelated distractor questions on *Typed Decisions*. `N/S` denotes unsupported suites, `†` hosted closed-weight APIs, and `‡` text-only prefix-sharing evaluation. **Bold** and <ins>underline</ins> mark the best and second-best results.

| Model | JevB | Typed | DecB | ProcT | ZhDec | JevAlt | VDB&#8209;I | DI&#8209;T | DI&#8209;V | Tool | AG | WildJB | **Avg.&nbsp;↑** | **+4D&nbsp;Flip&nbsp;(%)&nbsp;↓** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5&#8209;9B | 78.35 | 62.35 | 66.83 | 55.47 | 87.79 | 76.88 | 55.00 | 34.64 | 31.01 | 88.71 | 87.68 | 90.23 | 67.91 | 28.40 |
| OpenAI&nbsp;Decisions† | 90.04 | 70.60 | 74.72 | 73.90 | 87.58 | 88.17 | 77.47 | 72.63 | 70.06 | 85.81 | 87.25 | 89.05 | 80.61 | 5.80 |
| Jev&#8209;1.14.0† | 88.74 | 74.90 | 73.57 | 82.26 | 89.72 | 90.61 | 85.59 | 80.29 | 79.40 | 90.97 | 89.42 | 96.38 | 85.15 | 2.40 |
| Intern&#8209;Decision&#8209;4B | 86.58 | 80.50 | 60.53 | 60.98 | 91.65 | 88.97 | 77.94 | 36.13 | 69.95 | 96.64 | 90.79 | 89.79 | 77.54 | 8.60 |
| Clef&#8209;Flash&#8209;9B | 82.68 | 70.20 | 78.47 | 67.94 | 90.79 | 90.11 | 82.24 | 78.65 | 73.82 | 81.61 | 90.33 | 85.25 | 81.01 | 8.60 |
| Valen&#8209;Decision&#8209;1.5&#8209;4B | 83.12 | 76.70 | 83.33 | 95.57 | 92.72 | 93.64 | 86.76 | 82.78 | 80.80 | 89.68 | 90.08 | 76.24 | **85.95** | 13.40 |
| AnyJev&#8209;Tacit&#8209;4B | 70.56 | 63.25 | 47.82 | 56.37 | 86.30 | 77.66 | N/S | 65.60 | N/S | 84.19 | 88.58 | 30.45 | 67.08 | 1.20 |
| Vjev&#8209;4B | 60.61 | 57.70 | 54.25 | 56.50 | 79.87 | 75.49 | 74.24 | 59.81 | 63.14 | 87.42 | 88.87 | 83.48 | 70.11 | **0.00** |
| Visual&#8209;Jev&#8209;4B | N/S | N/S | N/S | N/S | N/S | N/S | 77.94 | N/S | 66.21 | N/S | N/S | N/S | 72.07 | 0.60‡ |
| Kev&#8209;4B | 74.03 | 66.20 | 74.66 | 63.13 | 87.15 | 86.47 | N/S | 67.25 | N/S | 87.74 | 89.57 | 93.71 | 78.99 | **0.00** |
| JevK5&#8209;4B | 88.74 | 62.85 | 76.06 | 61.51 | 87.37 | 86.97 | N/S | 71.72 | N/S | 79.68 | 89.01 | 92.85 | 79.68 | **0.00** |
| H2O&#8209;Lightning&#8209;4B | 87.45 | 71.50 | 77.42 | 84.23 | 90.58 | 88.56 | 82.06 | 81.98 | 76.31 | 95.16 | 89.62 | 94.84 | 84.98 | **0.00** |
| LightDecision&#8209;1&#8209;4B | 88.31 | 67.80 | 74.49 | 66.04 | 86.51 | 87.50 | 82.88 | 72.73 | 73.88 | 88.71 | 89.39 | 85.29 | 80.29 | <ins>0.40</ins> |
| **TrieDecision** | 80.22 | 75.95 | 76.41 | 98.32 | 86.10 | 92.59 | 85.24 | 75.65 | 69.98 | 94.86 | 90.56 | 97.02 | <ins>85.24</ins> | **0.00** |

<a id="installation"></a>

## 🛠️ Installation

- **Python**: 3.10 or later (3.11 recommended)
- **Hardware**: NVIDIA GPU with CUDA + `bfloat16` support (~9 GB VRAM for 4B BF16 inference, plus activation memory for images/long contexts)

```bash
git clone https://github.com/TrieDecision/TrieDecision.git
cd TrieDecision
pip install -e .
pip install -e ".[fast]"
```

<a id="quick-start"></a>

## 🚀 Quick Start

### 1. Python API (Multi-Question Shared Context)

`TrieDecisionEngine` accepts either a Hugging Face model ID (e.g. `TrieDecision/TrieDecision-4B`) or a local release directory. Multiple questions sharing the exact same `(context, images)` pair are automatically packed into a single three-level Trie pass without cross-question interference.

```python
from triedecision import Candidate, Decision, TrieDecisionEngine

engine = TrieDecisionEngine(
    "TrieDecision/TrieDecision-4B",
    device="cuda:0",
)

shared_context = (
    "Order #4821: Customer purchased running shoes on Dec 10. "
    "Package arrived damaged on Dec 14; customer attached a photo and requested a replacement."
)

decisions = [
    Decision(
        id="route_queue",
        mode="choice",
        context=shared_context,
        question="Which support queue should handle this ticket?",
        candidates=(
            Candidate("shipping", "Package tracking or delivery delay inquiry"),
            Candidate("damage", "Damaged item replacement or refund request"),
            Candidate("billing", "Payment, invoice, or tax adjustment"),
        ),
    ),
    Decision(
        id="needs_escalation",
        mode="noul",
        context=shared_context,
        question="Does this ticket require immediate replacement approval?",
        candidates=(
            Candidate("yes", "The item arrived damaged and the customer requested a replacement."),
        ),
    ),
    Decision(
        id="urgency",
        mode="score",
        context=shared_context,
        question="Rate customer urgency.",
        candidates=(
            Candidate("low", "Low urgency", value=1.0),
            Candidate("medium", "Medium urgency", value=2.0),
            Candidate("high", "High urgency", value=3.0),
        ),
    ),
]

results = engine.decide(decisions)
for r in results:
    print(r["id"], "->", r["answer"], r["probabilities"])
```

### 2. Multimodal (Image + Text) Example

Pass image file paths via `images=(...)`. Multiple questions referencing the same `(context, images)` pair share both vision encoding and L1 context representations in a single pass.

```python
decision = Decision(
    id="shoe_color",
    mode="choice",
    context="A product photo from a shoe catalog.",
    images=("shoes.jpg",),
    question="What is the primary color of the shoes?",
    candidates=(
        Candidate("black", "Black"),
        Candidate("white", "White"),
        Candidate("red", "Red"),
    ),
)
print(engine.decide([decision])[0])
```

### 3. Command-Line JSONL Inference

```bash
triedecision \
  --model TrieDecision/TrieDecision-4B \
  --input examples/sample_input.jsonl \
  --output predictions.jsonl
```

Each line in the JSONL file may be either a single `Decision` JSON object or a grouped multi-question request `{"decisions": [...]}`.

<a id="request-and-response-format"></a>

## 📋 Request and Response Format

### Supported Decision Modes

| Mode | Candidates | Output Distribution | Primary Fields Returned |
| :--- | :--- | :--- | :--- |
| `choice` | ≥ 2 natural-language options | `Softmax(logits / temperature)` | `answer` (top-1 ID), `probabilities`, `max_probability` |
| `noul` | 1 affirmative proposition | `Sigmoid(logit / temperature)` | `answer` (`bool`), `probability`, `probabilities` |
| `score` | ≥ 2 options with finite `value` | `Softmax(logits / temperature)` | `score` ($`\sum_j p_j v_j`$), `answer`, `probabilities` |
| `multilabel` | ≥ 1 independent options | Independent `Sigmoid` per option | `answer` (list of IDs ≥ `threshold`), `probabilities` |

### Runtime Controls

- `max_questions_per_pass` (default `16`): Automatically chunks large multi-question requests; because cross-question isolation is exact, chunking or OOM bisection never alters predicted probabilities.
- `temperature` (default `1.0`): Positive scalar dividing candidate logits prior to `Softmax` / `Sigmoid`.
- `threshold` (default `0.5`): Decision threshold for `noul` and `multilabel` modes.
- `token_budget` (`32768`), `candidate_batch` (`256`), `mlp_tile` (`4096`): Configured in `config.json` to bound peak activation VRAM without dropping candidates or truncating inputs.


<a id="evaluation-benchmarks"></a>

## 📚 Evaluation Benchmarks

Evaluation is conducted on twelve publicly available benchmarks:

- **General Decision Suites**: *JevBench*, *Typed Decisions*, *DecisionBench*, *Procedural Typed Decisions*, *Zh DecisionBench*, and *JevAltBench* (via [JevalKit](https://github.com/Valen-Team/JevalKit)).
- **Multimodal & Text-Only Decision Suites**: *Visual Decision Bench Image* ([VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench)), *Decision Index 0.4.1 Vision*, and *Decision Index 0.4.1 Text* ([Decision Index](https://github.com/apolinario/decision-index)).
- **Downstream Adapted Benchmarks**: *ToolACE* (Liu et al., ICLR 2025), *AG News* (Zhang et al., NeurIPS 2015), and *WildJailbreak* (Jiang et al., 2024).

Please follow the original licenses and citation guidelines of each benchmark when reproducing evaluation results.

## 📄 License and Acknowledgments

Released under the [Apache-2.0 License](LICENSE). TrieDecision-4B is built on [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B); upstream model weights and third-party dependencies retain their respective licenses. We thank the Qwen team for the Qwen3.5 backbone and multimodal processor.

<a id="citation"></a>

## 📖 Citation

If you find TrieDecision useful in your research or applications, please cite:

```bibtex
@article{triedecision2026,
  title   = {TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions},
  author  = {Jiao Li and Xiaoshuang Huang and Wensen Feng and Xiaolong Jiang and Yao Hu and Jiayin Cai},
  journal = {arXiv preprint arXiv:2612.30851},
  year    = {2026}
}
```
