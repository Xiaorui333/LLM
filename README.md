# Large Language Models — From Fundamentals to Alignment

A progressive series of four projects building from neural network basics through transformer architecture to modern LLM alignment techniques (instruction tuning, self-alignment, and preference-based optimization).

**Author:** Xiaorui (Frida) Liu | **Course:** INFO 7374

---

## Table of Contents

- [Project 1 — Backpropagation and Neural Network Fundamentals](#project-1--backpropagation-and-neural-network-fundamentals)
- [Project 2 — Bigram Language Model and GPT](#project-2--bigram-language-model-and-gpt)
- [Project 3 — Self-Alignment with Instruction Backtranslation](#project-3--self-alignment-with-instruction-backtranslation)
- [Project 4 — Preference Dataset Collection and DPO Training](#project-4--preference-dataset-collection-and-dpo-training)
- [Tech Stack](#tech-stack)
- [How to Run](#how-to-run)

---

## Project 1 — Backpropagation and Neural Network Fundamentals

**Notebook:** `INFO 7374 Assignment 1_Xiaorui_Liu.ipynb`

### What Was Done

- Derived and implemented **backpropagation by hand** using pure Python — computing gradients via the chain rule for LeakyReLU + L2 loss and Sigmoid + L1 loss objectives.
- Reimplemented the same optimization using **PyTorch autograd** (manual parameter updates, no `torch.optim`).
- Built **2-layer MLPs** with `nn.Module` and trained them end-to-end using `torch.optim.SGD` on batched inputs (shape `[4, 32]`).

### Key Skillsets

| Skill | Detail |
|---|---|
| Manual gradient derivation | Chain rule across piecewise functions (LeakyReLU, absolute value) and smooth activations (Sigmoid) |
| PyTorch autograd | `requires_grad`, `.backward()`, manual weight updates with `torch.no_grad()` |
| Neural network design | `nn.Module`, `nn.Linear`, activation functions, loss functions |
| Optimization | SGD with `torch.optim`, learning rate tuning |

### Impact

Established a solid mathematical foundation for understanding how neural networks learn — from manual gradient computation to PyTorch abstractions — forming the prerequisite for all subsequent transformer and LLM work.

---

## Project 2 — Bigram Language Model and GPT

**Notebook:** `Xiaorui_Liu_Assignment 2.ipynb`

### What Was Done

- Implemented **character-level tokenization** (encode/decode) on the TinyShakespeare dataset.
- Built a **Bigram One-Hot MLP** and a **Bigram Embedding MLP** for next-character prediction on the first 1,000 characters, trained with cross-entropy loss.
- Designed and implemented a **full GPT model from scratch**, including:
  - Token and positional embeddings
  - Scaled dot-product **self-attention heads**
  - **Multi-head attention** (4 heads concatenated + linear projection)
  - **Transformer blocks** with LayerNorm and residual connections
  - Feed-forward MLP layers with dropout
- Trained the GPT (128-dim embeddings, 8 heads, 4 blocks, context length 100) on the full TinyShakespeare corpus for 20,000 steps on a T4 GPU, achieving a final loss of ~0.086.
- Implemented **top-k, top-p (nucleus), and temperature sampling** for text generation.

### Key Skillsets

| Skill | Detail |
|---|---|
| Tokenization | Character-level encoding/decoding, one-hot vs. learned embeddings |
| Attention mechanisms | Scaled dot-product attention, causal masking, multi-head attention |
| Transformer architecture | Residual connections, LayerNorm, positional embeddings, sequential blocks |
| Training at scale | Batch training on GPU, Adam optimizer, StepLR learning rate scheduling |
| Decoding strategies | Top-k filtering, nucleus sampling (top-p), temperature-controlled generation |

### Impact

Built a complete generative transformer from the ground up — demonstrating deep understanding of the architecture that powers modern LLMs like GPT and LLaMA. The model successfully learned character-level patterns from Shakespeare, validating the full training pipeline.

---

## Project 3 — Self-Alignment with Instruction Backtranslation

**Notebook:** `Assignment3_Self Alignment with Instruction Backtranslation.ipynb`

### What Was Done

Reproduced the **Self-Alignment with Instruction Backtranslation** pipeline (Meta AI, 2023) end-to-end:

1. **Pre-processing** — Parsed the OpenAssistant-Guanaco dataset into instruction–response pairs using regex extraction.
2. **Backward Model Training** — Fine-tuned **LLaMA-7B** with **LoRA** (r=8, 8-bit quantization via BitsAndBytes) to predict instructions from assistant responses (backtranslation).
3. **Self-Augmentation** — Applied the backward model to the LIMA dataset to generate synthetic instructions for unlabeled assistant outputs.
4. **Self-Curation** — Used a **5-point LLM-based evaluation rubric** to score each generated instruction–response pair, filtering for high-quality examples (score = 5).
5. **Fine-tuning** — Trained the base LLaMA-7B on the curated high-quality dataset and published the model to Hugging Face Hub (`Fridaaaaaa/instruction_finetuned_model`).

### Key Skillsets

| Skill | Detail |
|---|---|
| Parameter-efficient fine-tuning | LoRA with PEFT library, 8-bit quantization with BitsAndBytes |
| LLM fine-tuning | Hugging Face Trainer, custom learning rate schedules, causal language modeling |
| Data engineering | Regex parsing, dataset filtering, CSV/Hugging Face Dataset pipelines |
| Self-alignment pipeline | Backtranslation, self-augmentation, LLM-as-evaluator curation |
| Model deployment | Publishing models and tokenizers to Hugging Face Hub |

### Impact

Demonstrated a complete **self-alignment loop** where a model improves its own training data quality — a technique that reduces reliance on expensive human annotation. The pipeline successfully filtered synthetic data to retain only high-quality instruction–response pairs, producing a fine-tuned model published to Hugging Face.

---

## Project 4 — Preference Dataset Collection and DPO Training

**Notebook:** `Copy of Assignment 4_Preference Dataset Collection and DPO Model Training.ipynb`

### What Was Done

Built two distinct **preference dataset collection pipelines** and used them for **Direct Preference Optimization (DPO)**:

**Part 1 — Dataset Generation**
- **(a) LLM-as-Judge:** Sampled 50 prompts from LIMA, generated paired responses using GPT-4o-mini, then used GPT-4o-mini as a judge to label winner/loser with position-swap debiasing. Published as `Fridaaaaaa/LLM_Judge_dataset`.
- **(b) PairRM Ranking:** Generated 5 candidate responses per prompt using Llama-3.2-1B, applied **LLM-Blender PairRM** for pairwise ranking to extract preference pairs. Published as `Fridaaaaaa/PairRMe_dataset`.

**Part 2 — DPO Fine-tuning and Evaluation**
- Fine-tuned **Llama-3.2-1B** via DPO (using `trl.DPOTrainer`) with LoRA (r=16, alpha=32) on both preference datasets separately.
- Conducted **comparative analysis** across three models (original, PairRM-DPO, Judge-DPO) using 10 novel instructions with **human ranking**.
- The LLM-Judge-trained model was ranked best 50% of the time; the PairRM model reduced repetition vs. the baseline.
- Analyzed training stability, computational efficiency, limitations, and proposed improvements.

### Key Skillsets

| Skill | Detail |
|---|---|
| Preference learning | DPO theory and implementation, chosen/rejected pair construction |
| LLM-as-Judge | Prompt engineering for evaluation, position-swap debiasing, structured scoring |
| Reward modeling | PairRM pairwise ranking, LLM-Blender integration |
| DPO training | `trl.DPOTrainer`, `DPOConfig`, LoRA-based parameter-efficient training |
| API integration | OpenAI API (GPT-4o-mini) for generation and judging |
| Model evaluation | Human ranking, qualitative analysis, training curve comparison |
| Hugging Face ecosystem | Dataset creation, model publishing, Hub integration |

### Impact

Compared two leading approaches to preference data collection — **LLM-as-Judge** and **automated reward models (PairRM)** — and demonstrated that DPO fine-tuning meaningfully improves model alignment. The Judge-based model produced the most accurate and relevant answers, while PairRM offered a more computationally efficient path. All datasets and models were published to Hugging Face Hub for reproducibility.

---

## Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python |
| **Deep Learning** | PyTorch |
| **LLM Frameworks** | Hugging Face Transformers, Datasets, PEFT, TRL |
| **Models** | LLaMA-7B, Llama-3.2-1B, GPT-4o-mini |
| **Quantization** | BitsAndBytes (8-bit) |
| **Alignment** | LoRA, DPO, PairRM (LLM-Blender) |
| **APIs** | OpenAI API |
| **Visualization** | Matplotlib, Pandas |
| **Compute** | Google Colab (T4, A100 GPUs) |

---

## How to Run

All notebooks are designed to run on **Google Colab** with GPU acceleration:

1. Upload the notebook to Google Colab.
2. Set the runtime to **GPU** (T4 for Projects 1–3, A100 recommended for Project 4).
3. Run cells sequentially — dependencies are installed inline via `!pip install`.
4. For Projects 3 and 4, mount Google Drive when prompted and log into Hugging Face Hub.

---

## Skills Progression

```
Project 1                Project 2               Project 3                Project 4
Backprop & MLPs   →   Transformers & GPT   →   Instruction Tuning    →   Preference Learning
                                                 & Self-Alignment          & DPO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Foundations            Architecture             Alignment (SFT)          Alignment (RLHF/DPO)
```
