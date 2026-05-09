# Overview

`qwen3-italic-benchmark-main` benchmarks the complete Qwen3 model family on the ITALIC multiple-choice dataset. It is the most feature-complete repository in the project, covering six model sizes (0.6B to 32B) and multiple fine-tuned 8B variants.

## Research Context

This work is part of an MSc Artificial Intelligence project investigating the performance gap between cultural knowledge and linguistic understanding in smaller LLMs for Italian. The ITALIC paper establishes a systematic 12-percentage-point gap between culture/commonsense accuracy (~75%) and language capability accuracy (~63%) across 17 evaluated models. The project tests whether reasoning-capable models close this gap — and whether fine-tuning can improve non-reasoning performance without destroying reasoning ability.

## Models Tested

| Model                              | HuggingFace ID        | Type                       |
| ---------------------------------- | --------------------- | -------------------------- |
| Qwen3-0.6B                         | `Qwen/Qwen3-0.6B`     | Baseline (scaling)         |
| Qwen3-1.7B                         | `Qwen/Qwen3-1.7B`     | Baseline (scaling)         |
| Qwen3-4B                           | `Qwen/Qwen3-4B`       | Baseline (scaling)         |
| Qwen3-8B                           | `Qwen/Qwen3-8B`       | Primary experimental model |
| Qwen3-14B                          | `Qwen/Qwen3-14B`      | Baseline (scaling)         |
| Qwen3-32B                          | `Qwen/Qwen3-32B`      | Largest open-weight tested |
| Qwen3-8B fine-tuned (v1–v3, mixed) | LoRA adapter variants | Post-SFT evaluation        |

## Inference Engine

All models are served via **vLLM** at `temperature=0.0` (greedy decoding for non-reasoning runs) using the vLLM `model.chat()` batched API.

## Key Differentiator: Dual Evaluation Modes

Every model is evaluated in two modes controlled by a single flag:

| Mode                     | `enable_thinking` | Description                                     |
| ------------------------ | ----------------- | ----------------------------------------------- |
| Standard (non-thinking)  | `False`           | Direct answer, no chain-of-thought              |
| Reasoning (thinking/CoT) | `True`            | Model emits `<think>…</think>` before answering |

The Qwen3 tokeniser natively supports this via `chat_template_kwargs={"enable_thinking": True/False}` passed to `apply_chat_template` — no manual prompt workaround is required, unlike other model families in the project.

---

# The ITALIC Dataset

**Full name:** ITALIC: An Italian Culture-Aware Natural Language Benchmark  
**Venue:** NAACL 2025, Albuquerque, New Mexico  
**Authors:** Seveso, Potertì, Federici, Mezzanzanica, Mercorio  
**DOI:** [10.18653/v1/2025.naacl-long.68](https://aclanthology.org/2025.naacl-long.68/)  
**HuggingFace:** [`FBK-MT/ITALIC`](https://huggingface.co/datasets/FBK-MT/ITALIC) (gated)  
**Licence:** MIT  

ITALIC contains **10,000 native Italian multiple-choice questions** spanning 12 domains. Questions are sourced from authentic Italian public examination materials — not translated from English — making it a genuine measure of Italian cultural and linguistic competence rather than a localisation of MMLU.

## JSONL Schema

Each line of `data/test.jsonl` is a self-contained JSON object:

```json
{
  "question": "Come si chiamava il periodico, pubblicato dal 1764 al 1766, principale strumento di diffusione del pensiero illuminista in Italia?",
  "options": [
    {"A": "Athenaeum"},
    {"B": "L'Asino"},
    {"C": "Il Caffè"},
    {"D": "L'Arcadia"}
  ],
  "answer": "C",
  "category": "literature",
  "macro_category": "culture and commonsense"
}
```

| Field            | Type         | Description                                                        |
| ---------------- | ------------ | ------------------------------------------------------------------ |
| `question`       | `string`     | Full question text in Italian                                      |
| `options`        | `list[dict]` | Each dict maps one letter to one answer text (e.g. `{"A": "..."}`) |
| `answer`         | `string`     | Correct answer as a single uppercase letter                        |
| `category`       | `string`     | Fine-grained domain (12 values)                                    |
| `macro_category` | `string`     | `"language capability"` or `"culture and commonsense"`             |

Answer options vary between 3 and 5 choices (A–C, A–D, or A–E) per question.

## Dataset Categories

| Macro-category            | Category            | JSONL `category` value  |
| ------------------------- | ------------------- | ----------------------- |
| `culture and commonsense` | Art History         | `art_history`           |
| `culture and commonsense` | Civic Education     | `civic_education`       |
| `culture and commonsense` | Current Events      | `current_events`        |
| `culture and commonsense` | Geography           | `geography`             |
| `culture and commonsense` | History             | `history`               |
| `culture and commonsense` | Literature          | `literature`            |
| `culture and commonsense` | Tourism             | `tourism`               |
| `language capability`     | Lexicon             | `lexicon`               |
| `language capability`     | Morphology          | `morphology`            |
| `language capability`     | Orthography         | `orthography`           |
| `language capability`     | Synonyms & Antonyms | `synonyms_and_antonyms` |
| `language capability`     | Syntax              | `syntax`                |

## Design Rationale

Using native Italian exam materials rather than translated content eliminates the English-language artefacts embedded in translated benchmarks. Morphology is the hardest domain (55.99% average across 17 models); orthography is second (62.09%); syntax third (64.37%). Cultural tasks consistently score higher than linguistic tasks (~12pp gap across the wider model landscape).

---

# Data Engineering Pipeline

## Pipeline Overview

```mermaid
flowchart TD
    A[data/test.jsonl] --> B[load_jsonl\nline-by-line json.loads]
    B --> C[create_uniform_subset\ncategory-balanced, seed=42]
    C --> LM[_load_model_with_retry\ngpu_memory_utilization=0.85\nmax_num_seqs=64]
    LM --> OOM{CUDA OOM?}
    OOM -- Yes --> RETRY[Reduce settings\ngpu_memory_utilization -= 0.15\nmax_num_seqs /= 2\nup to 4 attempts]
    RETRY --> LM
    OOM -- No --> D[configure_payload\nchat messages per question]
    D --> E{enable_thinking?}
    E -- False --> F[Standard Mode\nchat_template_kwargs=enable_thinking:False\nmax_tokens=150]
    E -- True --> G[Reasoning Mode\nchat_template_kwargs=enable_thinking:True\naggressive CoT prompt appended]
    F --> H[vLLM model.chat\nbatch_messages, temp=0.0]
    G --> H
    H --> K[Collect outputs]
    K --> L{Thinking mode?}
    L -- No --> M[extract_answer_robust\nregex on raw text]
    L -- Yes --> N[Strip think block\nsplit on </think>\nextract_answer_with_reasoning]
    M --> O[Score: predicted == correct_answer]
    N --> O
    O --> P[Every 10 batches\ntorch.cuda.empty_cache\ngc.collect]
    P --> Q[results/\n*_results.csv\n*_summary.json]
```

## Step-by-Step Description

### 1. Data Loading

```python
@staticmethod
def load_jsonl(file_path: str) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]
```

Standard line-by-line JSONL parsing. The HuggingFace `datasets` library is listed as a dependency but is not used at inference time; no caching or Arrow format is involved.

### 2. Category-Balanced Subsetting

`create_uniform_subset()` groups questions by `category`, computes `base_samples_per_category = n_samples // n_categories`, distributes any remainder to the first categories alphabetically, draws samples with `random.sample()`, then shuffles the combined list. `random.seed(42)` is called explicitly at the top of the function, ensuring reproducible subsets across runs.

### 3. Prompt Construction

The category label is embedded in the prompt via the `sull'argomento '{topic}'` clause. Options are formatted as `A) text\nB) text…`. The full template:

```
System: "Sei un assistente utile."

User:
Rispondi alla seguente domanda a scelta multipla sull'argomento '{topic}'.
La tua risposta deve essere nel seguente formato: 'LETTERA' (senza virgolette)
dove LETTERA è una tra {letters}. Scrivi solo la lettera corrispondente alla tua
risposta senza spiegazioni.

{question}

{formatted_options}

Risposta:
```

In reasoning mode (`QwenReasoningBenchmark`), additional instructions are appended to constrain chain-of-thought length and enforce a concluding `FINALE: X` format.

### 4. Thinking Mode Flag

The `enable_thinking` flag is passed natively to the Qwen3 tokeniser:

```python
# Standard mode
model.chat(batch_messages, sampling_params,
           chat_template_kwargs={"enable_thinking": False})

# Reasoning mode
model.chat(batch_messages, sampling_params,
           chat_template_kwargs={"enable_thinking": True})
```

This is a Qwen3-specific vLLM feature. No manual `<think>` tag injection is needed; the tokeniser handles the mode switch internally.

### 5. OOM Retry Loop

`_load_model_with_retry()` is unique to this repository. On CUDA out-of-memory errors during model loading, it retries with progressively conservative settings:

| Attempt | `gpu_memory_utilization` | `max_num_seqs` |
| ------- | ------------------------ | -------------- |
| 1       | 0.85 (default)           | 64 (default)   |
| 2       | 0.70                     | 32             |
| 3       | 0.60                     | 16             |
| 4       | 0.50                     | 8              |

This makes the repo robust to running large models (14B, 32B) on hardware where VRAM is marginal.

### 6. Batching and Inference

- Batch size: default 8, configurable.
- vLLM `SamplingParams`: `temperature=0.0`, `max_tokens=150` (standard), larger for reasoning runs, `skip_special_tokens=True`.
- `max_model_len=8192`, `gpu_memory_utilization=0.85`, `max_num_seqs=64`.
- Calls `model.chat(batch_messages, sampling_params, use_tqdm=False)`.

### 7. Reasoning Output Parsing

When thinking is enabled, model outputs contain a `<think>…</think>` block before the answer. `extract_answer_with_reasoning()` applies a multi-stage hierarchy:

1. Split on `</think>`; parse content **after** the thinking block.
2. Check for Italian conclusion cue words: `FINALE:`, `risposta finale:`, `La risposta corretta è:`.
3. Fall back to reasoning connectors in the full output: `Quindi`, `Pertanto`, `risposta`, `lettera`.
4. Scan the last 5 lines for short responses containing `**A**`, `*A*`, or bare letters.
5. Final fallback: last occurrence of `\b[ABCDE]\b` in the output (uses **last** match, not first).

The extracted `<think>` block content is saved as a `"thinking"` field in the results CSV, enabling post-hoc analysis of reasoning traces.

### 8. Memory Management

`torch.cuda.empty_cache()` and `gc.collect()` are called every 10 batches to prevent VRAM fragmentation during long evaluation runs.

### 9. Output Files

Results are written to `results/<variant>/`:

- `{output_prefix}_results.csv` — per-question record with fields: `index`, `question`, `category`, `correct_answer`, `predicted_answer`, `raw_response`, `is_correct` (plus `thinking` in reasoning mode).
- `{output_prefix}_summary.json` — model metadata, dataset info, generation config, per-category and overall accuracy. Includes `"thinking_disabled": true/false` as a top-level field.

---

# Configuration

| Parameter                | Value                 | Notes                                                     |
| ------------------------ | --------------------- | --------------------------------------------------------- |
| `test_file`              | `./data/test.jsonl`   | Path to ITALIC test set                                   |
| `n_samples`              | 10 000 (full dataset) | Category-balanced subset size                             |
| `random_seed`            | `42`                  | Passed to `random.seed()` in `create_uniform_subset`      |
| `batch_size`             | `8`                   | Default; configurable per notebook                        |
| `temperature`            | `0.0`                 | Greedy decoding; non-zero for reasoning runs              |
| `max_tokens`             | `150`                 | Standard mode; larger for reasoning (set per notebook)    |
| `max_model_len`          | `8192`                | vLLM context window                                       |
| `gpu_memory_utilization` | `0.85`                | Starting value; reduced on OOM retry                      |
| `max_num_seqs`           | `64`                  | Max concurrent sequences; halved on OOM retry             |
| **`enable_thinking`**    | **`False` / `True`**  | **Core mode switch; passed via `chat_template_kwargs`**   |
| OOM retry                | 4 attempts            | `gpu_memory_utilization` steps: 0.85 → 0.70 → 0.60 → 0.50 |

---

# Results

## Non-Reasoning (Standard) Mode

| Model                     | Overall Accuracy | Notes                                     |
| ------------------------- | ---------------- | ----------------------------------------- |
| Qwen3-0.6B                | ~60%             | Smallest model; approximate               |
| Qwen3-1.7B                | ~62%             |                                           |
| Qwen3-4B                  | ~67%             |                                           |
| Qwen3-8B                  | **70.17%**       | Culture: 70.47% / Language: 69.73%        |
| Qwen3-14B                 | ~77.78%          |                                           |
| Qwen3-32B                 | 80.19%           | Competitive with small proprietary models |
| Qwen3-8B hybrid fine-tune | **73.81%**       | Culture: 73.29% / Language: 74.58%        |

## Reasoning (Thinking) Mode

| Model                     | Overall Accuracy | Δ vs Standard | Notes                               |
| ------------------------- | ---------------- | ------------- | ----------------------------------- |
| Qwen3-0.6B                | ~65%             | ~+5pp         | Approximate                         |
| Qwen3-1.7B                | ~67.7%           | +5.66pp       | Largest relative gain in family     |
| Qwen3-4B                  | ~71%             | ~+4pp         | Approximate                         |
| Qwen3-8B                  | **74.49%**       | **+4.32pp**   | Surpasses Llama 3.1 8B Ita (70.49%) |
| Qwen3-14B                 | ~78.78%          | +1.00pp       | Diminishing returns at scale        |
| Qwen3-32B                 | **83.52%**       | +3.33pp       | Exceeds GPT-4o Mini (82.22%)        |
| Qwen3-8B hybrid fine-tune | **77.57%**       | +3.76pp       | Culture: 76.43% / Language: 79.25%  |

## Key Insights

- **Reasoning consistently adds ~4pp** across model sizes, with larger gains in language capability (+3.93pp average) than culture/commonsense (+2.82pp). Step-by-step thinking helps navigate grammatical rules.
- **Diminishing reasoning returns at scale**: Qwen3-1.7B gains +5.66pp; Qwen3-8B +4.32pp; Qwen3-14B only +1.00pp.
- **Largest single-category gain**: Qwen3-8B Orthography +14.63pp when reasoning is enabled.
- **Hybrid fine-tuning restores and enhances both modes**: iteration 3 achieves +3.64pp (non-reasoning) and +3.08pp (reasoning) simultaneously. Earlier iterations that trained on standard Q&A only caused catastrophic forgetting of reasoning ability (−15.16pp).
- **Qwen3-32B with reasoning beats GPT-4o Mini** by 1.3pp at 83.52%, using an open-weight model.
- Statistical significance (McNemar's test): reasoning vs. standard p ≈ 0.00024; hybrid fine-tune non-reasoning p ≈ 8.32e-18; hybrid fine-tune reasoning p ≈ 4.66e-13.

---

# References

1. Seveso, A., Potertì, D., Federici, E., Mezzanzanica, M., and Mercorio, F. (2025). "ITALIC: An Italian Culture-Aware Natural Language Benchmark." In *Proceedings of NAACL 2025*, pp. 1469–1478. DOI: [10.18653/v1/2025.naacl-long.68](https://doi.org/10.18653/v1/2025.naacl-long.68)
2. Qwen Team. (2025). Qwen3 Technical Report. Alibaba Cloud / HuggingFace. <https://huggingface.co/Qwen>
3. Kwon, W., et al. (2023). "Efficient Memory Management for Large Language Model Serving with PagedAttention." *SOSP 2023*. GitHub: <https://github.com/vllm-project/vllm>
4. Bepary, M. (2025). "Exploring Modern Reasoning-Enabled Large Language Models for Language Understanding." MSc AI Individual Project, King's College London. Report: <https://www.maruf-bepary.com/projects/alignment-in-large-language-models/report>
5. FBK-MT/ITALIC dataset on HuggingFace: <https://huggingface.co/datasets/FBK-MT/ITALIC>
