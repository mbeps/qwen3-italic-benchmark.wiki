# Overview

This repository benchmarks the full **Qwen3 dense model family** — 0.6B, 1.7B, 4B, 8B, 14B, and 32B parameters — against the **ITALIC** dataset, a 10,000-question Italian cultural-awareness multiple-choice benchmark. It forms part of a broader MSc project investigating whether reasoning-capable large language models can close the gap between cultural knowledge and linguistic understanding in Italian [1][4].

A defining characteristic of this codebase is its dual-mode design: every model is evaluated *twice* — once with reasoning disabled (standard mode) and once with reasoning enabled — exploiting Qwen3's hybrid architecture. The six-point parameter scale (0.6B–32B) also permits scaling-law analysis: how does accuracy change as model size grows, within each mode?

Inference is performed exclusively via **vLLM** [3], Alibaba's PagedAttention-based serving engine. HuggingFace `generate()` is not used anywhere. Multiple fine-tuned variants (LoRA-merged 8B checkpoints: `8b_fine-tune_1`, `8b_fine-tune_2`, `8b_v2.1`, `8b_v3`, etc.) are also evaluated through the same pipeline after PEFT weight merging.

---

# Architecture

The codebase is organised as a Python package under `qwen3_benchmark/` with three principal components:

| Component | File | Role |
|---|---|---|
| `QwenBenchmarkConfig` | `config.py` | Single configuration dataclass for both modes |
| `QwenBenchmark` | `benchmark.py` | Standard (non-reasoning) evaluation class |
| `QwenReasoningBenchmark` | `reasoning_benchmark.py` | Reasoning (CoT) evaluation class |

Each Jupyter notebook in the repository root corresponds to one model size and one mode: plain notebooks (e.g. `8b.ipynb`) invoke `QwenBenchmark`; notebooks with a `_reasoning` suffix invoke `QwenReasoningBenchmark`. Fine-tuned variants have their own notebooks (`8b_fine-tune_1.ipynb`, `8b_v2_fine-tune_reasoning.ipynb`, etc.).

---

# Benchmark Pipeline

## Standard Mode

The standard pipeline uses `QwenBenchmark` with `enable_thinking=False`.

```mermaid
flowchart TD
    A[QwenBenchmarkConfig] --> B[QwenBenchmark]
    B --> C{LoRA adapter?}
    C -- Yes --> D[_merge_lora_adapters\nPEFT merge_and_unload → temp dir]
    C -- No --> E[_load_model_with_retry\nvLLM LLM engine]
    D --> E
    E --> F[SamplingParams\ntemp=0.0 · max_tokens=150\nskip_special_tokens=True]
    F --> G[evaluate_model\nbatched chat loop\nenable_thinking=False]
    G --> H[extract_answer_robust\nregex ladder A–E]
    H --> I[analyse_results_by_category]
    I --> J[save_results\n*_results.csv · *_summary.json]
    J --> K[cleanup: del model\nclear_gpu_memory]
```

**Key behaviours:**
- Temperature is **0.0** (greedy decoding) — deterministic output.
- `skip_special_tokens=True` strips any special tokens from responses.
- The user prompt is minimal: answer with a single letter, no reasoning requested.
- `extract_answer_robust()` applies a ranked sequence of Italian-aware regex patterns (e.g. `risposta:`, `lettera:`, `opzione:`), falling back to the first standalone letter found.

## Reasoning Mode

The reasoning pipeline uses `QwenReasoningBenchmark` with `enable_thinking=True`.

```mermaid
flowchart TD
    A[QwenBenchmarkConfig] --> B[QwenReasoningBenchmark]
    B --> C{LoRA adapter?}
    C -- Yes --> D[_merge_lora_adapters\nPEFT merge_and_unload → temp dir]
    C -- No --> E[_load_model_with_retry\nvLLM LLM engine]
    D --> E
    E --> F[SamplingParams\ntemp=0.6 · top_p=0.95 · top_k=20\nmax_tokens=512\nskip_special_tokens=False]
    F --> G[evaluate_model\nbatched chat loop\nenable_thinking=True]
    G --> H{&lt;think&gt;…&lt;/think&gt;\npresent?}
    H -- Yes --> I[split on &lt;/think&gt;\nsearch post-thinking text]
    H -- No --> J[Italian keyword scan\nFINALE: X · risposta finale: X]
    I --> K[extract_answer_with_reasoning\nlast-match fallback]
    J --> K
    K --> L[has_thinking flag per result]
    L --> M[analyse_results_by_category]
    M --> N[save_results\n*_reasoning_results.csv\n*_reasoning_summary.json]
    N --> O[cleanup: del model\nclear_gpu_memory]
```

**Key behaviours:**
- Temperature is **0.6** — mandatory for thinking mode; greedy decoding must not be used (causes repetition and performance collapse [2]).
- `skip_special_tokens=False` preserves `<think>` and `</think>` tags in the raw output so the extraction logic can parse them.
- An aggressive budget prompt caps chain-of-thought length (see [Prompt Engineering](#prompt-engineering)).
- `has_thinking` is recorded per question; the summary JSON includes `thinking_percentage` across the run.

---

# Mode Comparison

| Aspect | Standard (`QwenBenchmark`) | Reasoning (`QwenReasoningBenchmark`) |
|---|---|---|
| **Class** | `QwenBenchmark` | `QwenReasoningBenchmark` |
| **`enable_thinking`** | `False` | `True` |
| **Temperature** | `0.0` (greedy) | `0.6` |
| **top_p / top_k** | — | `0.95` / `20` |
| **`skip_special_tokens`** | `True` | `False` |
| **max_new_tokens** | `150` | `512` |
| **max_length** | `8192` | `2048` |
| **Prompt style** | Minimal — single letter only | Aggressive budget — max 5 sentences, conclude `FINALE: X` |
| **Answer extraction** | `extract_answer_robust()` | `extract_answer_with_reasoning()` |
| **Extra result field** | — | `has_thinking: bool` |
| **Output suffix** | `_results.csv` / `_summary.json` | `_reasoning_results.csv` / `_reasoning_summary.json` |
| **Summary flags** | `thinking_disabled: true` | `thinking_enabled: true`, `thinking_percentage` |

---

# Configuration

All parameters are centralised in `QwenBenchmarkConfig` (`qwen3_benchmark/config.py`). Key fields:

| Parameter | Default | Description |
|---|---|---|
| `model_name` | *(required)* | HuggingFace model ID or local path; auto-resolved from `adapter_config.json` when LoRA is used |
| `batch_size` | `8` | vLLM inference batch size |
| `max_length` | `8192` | Maximum sequence length |
| `max_new_tokens` | `150` | Maximum tokens to generate |
| `max_eval_samples` | `None` | Caps evaluation to a stratified uniform subset |
| `gpu_memory_utilization` | `0.85` | Fraction of GPU VRAM allocated to vLLM |
| `max_num_seqs` | `64` | Maximum concurrent sequences in vLLM |
| `lora_adapter_path` | `None` | Path to a PEFT LoRA adapter directory |
| `output_prefix` | auto | `{model_size}_a100` (base) or `{model_size}_lora_{adapter_name}` (LoRA) |
| `system_message` | `"Sei un assistente utile."` | Italian system prompt |

A `min_vram_gb` guard (default 20 GB) validates available CUDA memory before loading.

---

# Dataset

**ITALIC** (*An Italian Culture-Aware Natural Language Benchmark*) was published at NAACL 2025 by Seveso et al. [1]. It comprises 10,000 native Italian multiple-choice questions drawn from authentic Italian public examination materials — not translated from English — distributed across 12 fine-grained domains in two macro-categories:

| Macro-category | Domains |
|---|---|
| Culture & Commonsense | Art History, Civic Education, Current Events, Geography, History, Literature, Tourism |
| Language Capability | Lexicon, Morphology, Orthography, Synonyms & Antonyms, Syntax |

Each question in `data/test.jsonl` carries a `question` stem, an `options` list (`A`–`D` or `A`–`E`), a `correct_answer` letter, a fine-grained `category`, and a `macro_category`. The dataset is loaded with a straightforward `json.loads` per line (UTF-8).

ITALIC was chosen because it directly operationalises *cultural alignment* — the central research question of the MSc project [4]. Published baselines show an average accuracy gap: 75.03% on cultural domains versus 63.12% on linguistic domains, with Morphology (55.99%) being the hardest domain.

---

# Model Loading and LoRA Merging

For base models, vLLM is instantiated directly:

```python
model = LLM(
    model=model_path,
    max_model_len=config.max_length,
    gpu_memory_utilization=config.gpu_memory_utilization,
    max_num_seqs=config.max_num_seqs,
    enforce_eager=False,
    trust_remote_code=True,
)
```

When `lora_adapter_path` is set, `_merge_lora_adapters()` first loads the base model with PEFT, calls `merge_and_unload()` to fold LoRA weights into the base weights, and saves the merged result to a temporary directory. The base model ID is resolved automatically from the adapter's `adapter_config.json`, so the notebook need not duplicate it. vLLM then loads the merged model from the temporary path in the same way as a base model. The temporary directory is deleted during cleanup.

An OOM-retry wrapper (`_load_model_with_retry`) halves `max_num_seqs` and re-attempts loading if the first attempt exhausts VRAM.

---

# Prompt Engineering

## Standard prompt

The standard prompt is minimal by design, reducing noise around letter extraction:

```
Rispondi SOLO con la lettera della risposta corretta (A, B, C, D o E).
Non aggiungere spiegazioni.

Domanda: {question}
Opzioni:
A) ...
B) ...
...

Risposta:
```

## Thinking-budget prompt (reasoning mode)

The reasoning prompt is deliberately aggressive to cap chain-of-thought length — a critical cost-control measure given the 512-token generation budget:

```
Ragiona in modo MOLTO SINTETICO (massimo 5 frasi).
Concludi SEMPRE con: FINALE: X

Domanda: {question}
Opzioni: ...

Ragiona BREVEMENTE e rispondi ORA:
```

The `FINALE: X` convention creates a reliable extraction anchor. The five-sentence cap is a soft instruction — the model may exceed it — but combined with `max_new_tokens=512` it practically prevents runaway chains-of-thought. This is distinct from architectural token-budget control; it is a prompt-level heuristic.

---

# Qwen3 Thinking Token Mechanism

Qwen3's hybrid reasoning is an **architectural and training feature**, not merely a prompt trick [2]. The model was post-trained in four stages:

1. **CoT cold start** — Fine-tuning on diverse long chain-of-thought data (mathematics, code, logic, STEM) to instil foundational reasoning.
2. **Reasoning RL** — Scaled reinforcement learning with rule-based rewards.
3. **Thinking mode fusion** — The enhanced thinking model is further trained on a mixture of CoT and standard instruction data, blending both capabilities into a single set of weights.
4. **General RL** — Applied across 20+ domains to improve instruction-following and reduce undesired behaviours.

At inference time, the `enable_thinking` flag is passed to vLLM's `chat_template_kwargs`. When `True`, the model emits its chain-of-thought wrapped in `<think>…</think>` special tokens (the `</think>` closing tag has token ID 151668) before producing the final answer. When `False`, no internal reasoning is generated and the model behaves comparably to Qwen2.5-Instruct. This switch operates on the same model weights — no model swap is required.

---

# Answer Extraction

## Standard mode — `extract_answer_robust()`

A ranked regex ladder is applied to the raw (thinking-free) output:

1. `([ABCDE])\)` — letter followed by closing parenthesis
2. `([ABCDE])\.` — letter followed by a full stop
3. `risposta[:\s]*([ABCDE])` — Italian "answer" keyword
4. `lettera[:\s]*([ABCDE])`
5. `opzione[:\s]*([ABCDE])`
6. `\b([ABCDE])\b` — any isolated letter (last resort)
7. Brute-force scan of raw output for the first occurrence of A–E

The first pattern that matches wins; the result is uppercased.

## Reasoning mode — `extract_answer_with_reasoning()`

A four-stage pipeline handles the structured thinking output:

1. **`</think>` split** — If the tag is present, only the post-thinking portion is searched first for `FINALE: X`, `risposta finale: X`, `La risposta corretta è: X`, or a bare isolated letter.
2. **Italian keyword scan** — The full output is searched for `FINALE:`, `Quindi,`, `Pertanto,`, `risposta:`, `lettera:`, `opzione:`, `scelta:`.
3. **Last-5-lines scan** — Short lines (≤20 characters) in the final five lines are checked for bold/italic-formatted letters (`**X**`, `*X*`) or a standalone letter.
4. **Fallback regex** — Standard letter patterns applied to the full output; the **last** match is used (unlike the standard extractor's first-match logic), since the final answer typically appears after the reasoning block.

The `has_thinking` flag is set to `True` when both `<think>` and `</think>` are found in the raw response. A low `thinking_percentage` in the summary JSON may indicate the prompt budget is over-constraining the model.

---

# Results Format

## Standard mode outputs

| File | Contents |
|---|---|
| `{prefix}_results.csv` | Per-question: index, question, category, correct answer, predicted answer, raw response, is_correct |
| `{prefix}_summary.json` | Model info, dataset info, generation config (`thinking_disabled: true`), accuracy, per-category breakdown |

## Reasoning mode outputs

| File | Contents |
|---|---|
| `{prefix}_reasoning_results.csv` | As above, plus `has_thinking` column |
| `{prefix}_reasoning_summary.json` | As above, plus `thinking_enabled: true`, `questions_with_thinking`, `thinking_percentage`, `prompt_style: "aggressive_reasoning"` |

Results are stored under `results/` with subdirectories per model variant: `0.6b/`, `0.6b_reasoning/`, `1.7b/`, `4b/`, `8b/`, `8b_reasoning/`, `14b/`, `32b/`, and fine-tuned variants (`8b_v1/`, `8b_v2/`, `8b_v3/`, `8b_v2_reasoning/`, `think_1_reasoning/`, etc.).

---

# Key Design Decisions

**Why vLLM instead of HuggingFace `generate()`?**  
vLLM's PagedAttention [3] provides near-zero KV cache waste through non-contiguous memory paging, yielding substantially higher throughput — critical when evaluating up to 10,000 samples per run across six model sizes.

**Why `skip_special_tokens=False` in reasoning mode?**  
The extraction logic requires `<think>` and `</think>` to be present in the decoded string so that `extract_answer_with_reasoning()` can split on `</think>`. Stripping them first would collapse the structured output into an unparseable blob.

**Why greedy decoding is prohibited in reasoning mode?**  
The Qwen3 paper and official documentation explicitly state that temperature=0 must not be used with `enable_thinking=True` — it causes repetitive output and performance collapse [2]. The recommended temperature is 0.6 with top_p=0.95, top_k=20.

**Why the aggressive budget prompt?**  
Each reasoning-mode generation may emit up to 512 tokens. Across 1,850 samples in a single run, unconstrained thinking length substantially increases cost and wall-clock time. The five-sentence cap and `FINALE:` anchor are a pragmatic compromise between reasoning depth and operational feasibility.

**Why evaluate the full 0.6B–32B family?**  
Covering all six Qwen3 dense sizes in both modes enables systematic scaling analysis — establishing whether reasoning ability (the thinking-mode delta) scales differently from raw capability as model size increases.

---

# Qwen3 vs Magistral — Reasoning Architecture Comparison

Both Qwen3 and Magistral use `<think>…</think>` delimiters for chain-of-thought output, but the underlying mechanism differs fundamentally:

| Aspect | Qwen3 | Magistral |
|---|---|---|
| **Reasoning trigger** | Architectural flag (`enable_thinking` in `chat_template_kwargs`) | System prompt instruction |
| **Model design** | Single weights trained with a 4-stage post-training pipeline to *natively* support both modes | Standard instruction-tuned model trained on reasoning traces via SFT + RL |
| **Mode switch** | Boolean flag — no prompt change required; supported by vLLM and SGLang natively | System prompt must explicitly instruct the model to produce `<think>…</think>` traces |
| **Disabling reasoning** | `enable_thinking=False` removes CoT entirely; model behaves like Qwen2.5-Instruct | Remove or alter the system prompt; no architectural off-switch |
| **Temperature (thinking)** | 0.6 recommended; temperature=0 must not be used | 0.7 recommended |
| **Token budget control** | Prompt-level budget hack (e.g. `FINALE: X`) + `max_new_tokens` cap | Relies on the reasoning parser / `max_tokens` |

This distinction has a practical implication for this benchmark: enabling or disabling reasoning in Qwen3 is a **single-parameter change** (`enable_thinking`), requiring no prompt redesign. The two `QwenBenchmark` and `QwenReasoningBenchmark` classes share identical infrastructure; only `chat_template_kwargs` and `SamplingParams` differ between them.

---

# References

1. Seveso, A., Potertì, D., Federici, E., Mezzanzanica, M., & Mercorio, F. (2025). ITALIC: An Italian Culture-Aware Natural Language Benchmark. In *Proceedings of NAACL 2025 (Long Papers)*, pp. 1469–1478. https://doi.org/10.18653/v1/2025.naacl-long.68
2. Qwen Team (2025). Qwen3 Technical Report. arXiv:2505.09388. https://arxiv.org/abs/2505.09388
3. Kwon, W., et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of SOSP 2023*. arXiv:2309.06180. https://arxiv.org/abs/2309.06180
4. Bepary, M. (2026). *Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding*. MSc Artificial Intelligence Individual Project (7CCSMPRJ), King's College London. Supervisor: Dr Helen Yannakoudakis.
