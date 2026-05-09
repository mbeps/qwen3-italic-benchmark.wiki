# Overview

The Qwen3 Italian benchmark is the most comprehensive evaluation in this project. It assesses the full Qwen3 dense model family — six sizes from 0.6B to 32B parameters — on a 10,000-question Italian cultural-awareness dataset, in two distinct evaluation modes: standard (non-reasoning) and reasoning (chain-of-thought). Nine fine-tuned variants of the 8B model are included, making this a three-dimensional study of scale, reasoning, and supervised adaptation.

The central research question is: **does reasoning help Italian cultural understanding, and does the benefit diminish as model scale increases?** Qwen3's native dual-mode architecture — where a single model switches between reasoning and non-reasoning behaviour via a single flag — makes this the cleanest experimental design in the project for isolating that effect.

---

# The Model Family

Qwen3 is the latest generation of Alibaba Cloud's open-weight language model series, released in April 2025 under the Apache 2.0 licence [1]. It supports 119 languages, with Italian explicitly listed among its target languages — a significant expansion over its predecessor, Qwen2.5, which covered only 29 languages.

The dense family spans six sizes, all publicly available:

| Model      | Parameters |
| ---------- | ---------- |
| Qwen3-0.6B | 0.6B       |
| Qwen3-1.7B | 1.7B       |
| Qwen3-4B   | 4B         |
| Qwen3-8B   | 8.2B       |
| Qwen3-14B  | 14B        |
| Qwen3-32B  | 32B        |

Qwen3's defining architectural feature is the integration of both reasoning and chat modes into **a single set of model weights**, trained through a four-stage post-training pipeline. Earlier approaches required maintaining separate models for reasoning tasks (e.g. QwQ-32B) and general instruction-following (e.g. Qwen2.5-Instruct). Qwen3 eliminates that distinction. This is the property that makes the present benchmark uniquely well-controlled: switching between modes requires no change to prompts, no alternative model, and no additional infrastructure — only a single boolean parameter at inference time.

---

# The Benchmark Dataset

All models are evaluated on **ITALIC** (*An Italian Culture-Aware Natural Language Benchmark*), published at NAACL 2025 by Seveso et al. [2]. ITALIC is the evaluation dataset used across the entire project — applied consistently to Llama 3.1, Mistral, Magistral, and Qwen3.

ITALIC comprises **10,000 multiple-choice questions** drawn from authentic Italian public examination materials. Critically, the questions are written natively in Italian — not machine-translated from English — which avoids the Anglo-centric bias that affects most existing multilingual benchmarks [3].

Questions span **12 domains** across two macro-categories:

| Macro-category        | Domains                                                                               |
| --------------------- | ------------------------------------------------------------------------------------- |
| Culture & Commonsense | Art History, Civic Education, Current Events, Geography, History, Literature, Tourism |
| Language Capability   | Lexicon, Morphology, Orthography, Synonyms & Antonyms, Syntax                         |

Published baselines across 17 models reveal a consistent gap: approximately 75% average accuracy on cultural domains versus 63% on linguistic domains. Morphology is the hardest domain at ~56%. This cultural–linguistic gap directly operationalises the project's central research question about Italian alignment.

---

# Evaluation Scope

The Qwen3 benchmark spans two independent dimensions: **scale** (six model sizes) and **mode** (standard vs reasoning). The 8B model receives additional evaluation through nine fine-tuned variants. The full evaluation matrix is shown below.

```mermaid
graph TD
    subgraph Scale["Scale Dimension — Model Sizes"]
        A[0.6B]
        B[1.7B]
        C[4B]
        D[8B]
        E[14B]
        F[32B]
    end

    subgraph Modes["Mode Dimension"]
        S[Standard Mode]
        R[Reasoning Mode]
    end

    subgraph FT["Fine-Tuned 8B Variants — 9 Checkpoints"]
        FT1[v1 standard]
        FT2[v2 standard]
        FT3[v2.1 standard]
        FT4[v3 standard]
        FT5[mixed_v1 standard]
        FT6[v2 reasoning]
        FT7[v2.1 reasoning]
        FT8[v3 reasoning]
        FT9[mixed_v1 reasoning]
    end

    A --> S
    A --> R
    B --> S
    B --> R
    C --> S
    C --> R
    D --> S
    D --> R
    D --> FT1
    D --> FT2
    D --> FT3
    D --> FT4
    D --> FT5
    D --> FT6
    D --> FT7
    D --> FT8
    D --> FT9
    E --> S
    E --> R
    F --> S
    F --> R
```

In total, the benchmark covers **21 evaluation runs** across base models, plus 9 fine-tuned variants — the largest single evaluation effort in the project.

---

# Evaluation Methodology

## Standard Mode

Standard evaluation uses greedy (deterministic) decoding with reasoning disabled. The model receives a concise Italian prompt and is asked to reply with a single letter (A–E). This mode tests raw comprehension without any chain-of-thought scaffolding and serves as the baseline for all comparisons.

## Reasoning Mode

Reasoning evaluation enables Qwen3's native chain-of-thought mechanism. The model generates an internal reasoning trace — delimited by special thinking tokens — before producing its final answer. A structured prompt constrains the length of the chain-of-thought and anchors the final answer to a specific format for reliable extraction.

Because the Qwen3 thinking mechanism is an **architectural feature** (not a prompt hack), the model can be switched deterministically between modes without any change to the question prompt, the system message, or the inference infrastructure [1]. This contrasts with Magistral, where reasoning is triggered via system-prompt instruction. The cleanliness of Qwen3's design means that any observed accuracy difference between the two modes can be attributed unambiguously to reasoning, rather than to prompt variation.

## Fine-Tuned Variants

LoRA-adapted 8B checkpoints from the companion fine-tuning project are evaluated through the same pipeline. This tests whether supervised fine-tuning on Italian data — under various training configurations — improves accuracy in one or both evaluation modes.

## Statistical Significance

All pairwise accuracy comparisons (e.g. reasoning vs standard, fine-tuned vs base) are validated using **McNemar's test**, which accounts for the paired structure of per-question predictions and is appropriate for correlated binary outcomes on the same dataset.

---

# Results

## Accuracy by Model Size and Mode

```mermaid
xychart-beta
    title "Qwen3 ITALIC Accuracy by Size and Mode"
    x-axis ["0.6B", "1.7B", "4B", "8B", "14B", "32B"]
    y-axis "Accuracy (%)" 55 --> 90
    bar [60, 62, 67, 70.17, 77.78, 80.19]
    line [65, 67.7, 71, 74.49, 78.78, 83.52]
```

*Bar: Standard mode. Line: Reasoning mode.*

## Key Findings

**Reasoning provides a consistent uplift.** Enabling chain-of-thought reasoning adds approximately 4 percentage points across model sizes, a statistically significant improvement (McNemar's test, p ≈ 0.00024). The effect is larger for Language Capability domains (+3.93pp on average) than for Culture & Commonsense (+2.82pp), suggesting that step-by-step reasoning is especially beneficial for grammar and orthographic tasks where rules can be applied explicitly.

**Gains diminish at scale.** The smallest models benefit most from reasoning: the 1.7B model gains +5.66pp, compared to just +1.00pp for the 14B model. This diminishing-returns pattern implies that larger models already reason implicitly during standard inference, leaving less room for explicit chain-of-thought to add value.

**Qwen3-32B with reasoning beats GPT-4o Mini.** At 83.52%, the 32B model in reasoning mode surpasses the published GPT-4o Mini score of 82.22% on ITALIC — a notable result for an open-weight model.

**Pure fine-tuning causes catastrophic forgetting.** Models fine-tuned exclusively on standard question-and-answer data lose reasoning ability — a drop of approximately −15pp when subsequently evaluated in reasoning mode. This demonstrates that standard supervised fine-tuning disrupts the multi-mode post-training of the base model.

**Hybrid fine-tuning preserves both modes.** The mixed-data fine-tuned variant, trained on a combination of standard Q&A and reasoning traces, improves accuracy in *both* modes simultaneously: +3.64pp in standard mode and +3.08pp in reasoning mode relative to the base 8B model (McNemar's p ≈ 8.32×10⁻¹⁸ and p ≈ 4.66×10⁻¹³ respectively). This is the most practically significant finding from the fine-tuning evaluation.

## Summary Table

| Model               | Standard | Reasoning  | Δ       |
| ------------------- | -------- | ---------- | ------- |
| Qwen3-0.6B          | ~60%     | ~65%       | ~+5pp   |
| Qwen3-1.7B          | ~62%     | ~67.7%     | +5.66pp |
| Qwen3-4B            | ~67%     | ~71%       | ~+4pp   |
| Qwen3-8B            | 70.17%   | 74.49%     | +4.32pp |
| Qwen3-14B           | ~77.78%  | ~78.78%    | +1.00pp |
| Qwen3-32B           | 80.19%   | **83.52%** | +3.33pp |
| 8B hybrid fine-tune | 73.81%   | 77.57%     | +3.76pp |

---

# Connection to the Wider Project

The Qwen3 benchmark is the most extensive evaluation in the project, and its findings have significance beyond Qwen3 itself.

**It confirms the reasoning uplift observed in Magistral.** The Magistral benchmark showed that enabling structured chain-of-thought reasoning improves Italian cultural understanding. The Qwen3 results replicate this finding across six model sizes, with consistent statistical significance, providing stronger evidence that the effect is genuine and not model-specific.

**Its dual-mode design answers the reasoning question definitively.** Because Qwen3 switches reasoning on and off with a single architectural flag — requiring no prompt changes — the mode comparison is exceptionally well-controlled. This makes the Qwen3 results the most rigorous evidence in the project for the reasoning-uplift hypothesis.

**The fine-tuned variants directly connect to the fine-tuning wiki.** The nine 8B checkpoints evaluated here are produced by the companion Qwen3 fine-tuning project. The catastrophic forgetting result from pure SFT, and the recovery achieved through mixed-data training, are findings that inform the fine-tuning project's conclusions. See the [Qwen3 Fine-Tuning Overview](qwen3-fine-tuning.md) for details.

**It extends the scaling analysis across the project.** Together with the single-size evaluations of Llama 3.1 8B, Mistral NeMo, and Magistral 24B, the six-size Qwen3 scaling curve contextualises how those models sit relative to the Qwen3 family — and reveals that the 8B reasoning fine-tune (77.57%) competes with the base 14B model in standard mode.

---

# References

1. Qwen Team, Alibaba Cloud. *Qwen3 Technical Report*. arXiv:2505.09388, 2025. https://arxiv.org/abs/2505.09388
2. Seveso, A., Potertì, D., Federici, E., Mezzanzanica, M., & Mercorio, F. *ITALIC: An Italian Culture-Aware Natural Language Benchmark*. NAACL 2025, pp. 1469–1478. https://doi.org/10.18653/v1/2025.naacl-long.68
3. Rinaldi, M., Gili, J., Francis, M., Goffetti, M., Patti, V., & Nissim, M. *Mult-IT: Multiple Choice Questions on Multiple Topics in Italian — A CALAMITA Challenge*. CLiC-it 2024, pp. 1184–1201. https://aclanthology.org/2024.clicit-1.131/
