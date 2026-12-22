---
title: "LLaMA: Open and Efficient Foundation Language Models"
type: source
tags: [NLP, LLM, transformer, pretraining, scaling-laws]
created: 2026-09-28
last_updated: 2026-10-21
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-10-13
audited_by: paper-audit-v0.19.1
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-13
sources: [touvron2023llama]
citation_key: touvron2023llama
arxiv_id: "2302.13971"
year: 2023
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-modeling
venue: "arXiv:2302.13971v1 (27 February 2023); 27-page PDF with Appendices A–D"
key_innovation: "Trains foundation language models on more tokens than is typically used, aiming at the best possible performance at various inference budgets, using publicly available data exclusively; reports LLaMA-13B outperforming GPT-3 on most benchmarks and LLaMA-65B competitive with Chinchilla-70B and PaLM-540B."
lineage: [hoffmann2022chinchilla, brown2020gpt3, chowdhery2022palm, black2022gptneox]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLaMA: Open and Efficient Foundation Language Models (2023)

## TL;DR

Touvron and colleagues train a family of transformer language models whose smaller members see more text than a training-compute-optimal recipe would prescribe. Their aim is strong performance at a practical *inference* budget: a model may cost more to train yet cost less to run repeatedly. The paper reports that LLaMA-13B outperforms GPT-3 (175B) on most benchmarks and that LLaMA-65B is competitive with Chinchilla-70B and PaLM-540B, with training data drawn from “publicly available datasets exclusively, without resorting to proprietary and inaccessible datasets”, while documenting bias, toxicity and truthfulness limitations (Abstract; §§1, 3, 5).

## 🎓 For the newcomer

- **Intuition.** Training cost is paid before deployment; inference cost recurs for every use. The authors therefore ask whether training a smaller model for longer can make it useful without paying the inference cost of a much larger one (§1).
- **Prerequisites.** [Language model](../concepts/language-model.md), [self-attention](../concepts/self-attention.md), [self-supervised learning](../concepts/self-supervised-learning.md), and [few-shot evaluation](../concepts/few-shot.md) help distinguish pre-training from the later prompting tests (§§2–3).
- **Analogy (epidemiology; not an identity).** Investing more work in developing a compact prediction rule can be worthwhile if that rule will be applied to many records. Here the analogous recurring cost is language-model inference, while the up-front cost is pre-training. This analogy does not establish that the model is suitable for clinical prediction (§1).
- **Why it mattered.** The paper makes the training-versus-inference-budget distinction concrete with a family of model sizes and a broad evaluation, while retaining a separate section on harms and limitations (§§1, 3, 5).

## Background

The authors contrast their deployment objective with the compute-budget objective of Hoffmann et al.'s Chinchilla scaling laws: the cheapest model to *train* to a target performance need not be the cheapest to *serve* (§1). They describe their training approach as similar to Brown et al. and Chowdhery et al., and inspired by the Chinchilla scaling laws (§2). They use the Transformer architecture, then specify changes to normalization, activation and positional encoding (§2.2).

## Method

- **Data and tokenization (§2.1; Table 1).** The sampling mixture is English CommonCrawl 67.0%, C4 15.0%, GitHub 4.5%, Wikipedia 4.5%, books 4.5%, arXiv 2.5%, and Stack Exchange 2.0%. The authors apply source-specific filtering and deduplication. Books include Gutenberg and Books3; GitHub projects are filtered by named licenses. They use SentencePiece byte-pair encoding, split numbers into individual digits, and use a byte fallback for unknown UTF-8 characters. The resulting corpus contains roughly 1.4T tokens after tokenization; Wikipedia and books are reused for approximately two epochs.
- **Model family (§2.2; Table 2).** The four tabled parameter counts are 6.7B, 13.0B, 32.5B and 65.2B, marketed in the paper as 7B, 13B, 33B and 65B. The first two see 1.0T training tokens; the latter two see 1.4T. The model uses pre-normalization with RMSNorm, SwiGLU activation, and rotary positional embeddings at each layer. These are modifications of a Transformer-based network, rather than inventions of those three components by this paper.
- **Optimization and training efficiency (§§2.3–2.4).** The authors use AdamW with $`\beta_1=0.9`$, $`\beta_2=0.95`$, a cosine learning-rate schedule ending at 10% of the maximum rate, weight decay 0.1, gradient clipping 1.0 and 2,000 warmup steps. They describe a memory-efficient causal multi-head-attention implementation, selective activation recomputation, model and sequence parallelism, and overlap of computation with communication. Table 2 gives the model-specific learning rates and a 4M-token batch size.
- **Evaluation (§3).** Zero-shot tests provide a task description and test example; few-shot tests add between 1 and 64 examples. Multiple-choice evaluation ranks candidate completions by conditional likelihood, with the paper specifying normalization exceptions for OpenBookQA and BoolQ. Closed-book question answering provides no evidence documents at inference. Appendix A specifies the answer-extraction and exact-match procedure.

## Results

The figures below are the paper's reported values. Where the paper states a source, comparator scores are taken from other publications: for Table 3 it reports “numbers from the corresponding papers” (§3.1); for Table 7 “The numbers for PaLM and Minerva are taken from Lewkowycz et al. (2022)” (§3.4); for Table 10 “All the reported numbers are from the corresponding papers” (§4); and for TruthfulQA it reports GPT-3's performance from Ouyang et al. (2022) (§5.4). For Table 7's PaLM rows and for GPT-3 on TruthfulQA, the cited publication is not the comparator's own: the paper cites GPT-3 as Brown et al. (2020) and PaLM as Chowdhery et al. (2022) (§3), whereas Lewkowycz et al. (2022) is the citation it attaches to Minerva (“we compare with PaLM and Minerva (Lewkowycz et al., 2022)”, §3.4) and Ouyang et al. (2022) is “Training language models to follow instructions with human feedback” (reference list). Cross-model rows are therefore not guaranteed to be like-for-like. In Table 3's zero-shot common-sense benchmarks, LLaMA-13B scores above GPT-3 on five of the seven benchmarks with a GPT-3 entry (BoolQ, HellaSwag, WinoGrande, ARC-e and ARC-c) and below it on PIQA and OBQA; the first two rows below are two of those five.

| Result | Reported value | Source and qualification |
|---|---:|---|
| LLaMA-13B vs GPT-3 175B, zero-shot HellaSwag | 79.2 vs 78.9 | Table 3; reported benchmark score |
| LLaMA-13B vs GPT-3 175B, zero-shot ARC-challenge | 52.7 vs 51.4 | Table 3; reported benchmark score |
| LLaMA-65B vs Chinchilla-70B, zero-shot BoolQ / PIQA / SIQA / HellaSwag / WinoGrande | 85.3 / 82.8 / 52.3 / 84.2 / 77.0 vs 83.7 / 81.8 / 51.3 / 80.8 / 74.9 | Table 3; LLaMA-65B is higher on all five benchmarks with a Chinchilla entry. The §3.1 prose says “all reported benchmarks but BoolQ”, which Table 3's BoolQ values do not bear out |
| LLaMA-65B vs PaLM-540B, zero-shot BoolQ / WinoGrande | 85.3 / 77.0 vs 88.0 / 81.1 | Table 3; the two benchmarks on which §3.1 says LLaMA-65B does not surpass PaLM-540B; it is higher on the other five with a PaLM-540B entry |
| LLaMA-65B vs Chinchilla-70B / PaLM-540B, 5-shot MMLU average | 63.4 vs 67.5 / 69.3 | Table 9; §3.6: LLaMA-65B “is behind both Chinchilla-70B and PaLM-540B by a few percent in average, and across most domains”. The authors offer “A potential explanation”: the limited books and academic papers in their pre-training data (ArXiv, Gutenberg and Books3), “that sums up to only 177GB, while these models were trained on up to 2TB of books” (§3.6) |
| LLaMA-I 65B vs base LLaMA-65B, 5-shot MMLU | 68.9 vs 63.4 | Table 10; LLaMA-I received the paper's single instruction-finetuning experiment (§4) |
| LLaMA-65B vs GPT-3 175B, TruthfulQA truthful / truthful-and-informative | 0.57 / 0.53 vs 0.28 / 0.25 | Table 14; fractions scored by specially trained models via the OpenAI API (§5.4). The paper's reading: “Compared to GPT-3, our model scores higher in both categories, but the rate of correct answers is still low, showing that our model is likely to hallucinate incorrect answers” (§5.4) |

For Natural Questions, Table 4 reports LLaMA-65B exact match of 23.8 at zero-shot and 39.9 at 64-shot, against 16.6 and 35.5 for Chinchilla-70B and 21.2 and 39.6 for PaLM-540B; Appendix A specifies the 3,610-question open-domain test split, greedy decoding, answer stopping and normalization. For TriviaQA, Table 5 reports LLaMA-65B exact match of 68.2 at zero-shot and 73.0 at 64-shot, against 55.4 and 64.6 for Chinchilla-70B; its only comparators are Gopher and Chinchilla. Section 3.2 says LLaMA-65B achieves “state-of-the-arts performance in the zero-shot and few-shot settings” on both benchmarks and that LLaMA-13B “is also competitive on these benchmarks with GPT-3 and Chinchilla”. That GPT-3 comparison is not like-for-like on TriviaQA: LLaMA was evaluated on the **filtered dev set**, whereas Appendix A states that GPT-3 and PaLM were evaluated on the **unfiltered test set**. Against PaLM-540B, Table 8 gives LLaMA-65B a lower HumanEval pass@1 (23.7 vs 26.2) but a higher MBPP pass@1 (37.7 vs 36.8), HumanEval pass@100 (79.3 vs 76.2) and MBPP pass@80 (76.8 vs 75.0). The paper's prose states that “for a similar number of parameters, LLaMA outperforms other general models such as LaMDA and PaLM” and that “LLaMA 65B also outperforms PaLM 62B, even when it is trained longer” (§3.5).

The authors report harms alongside task scores. Table 11 gives LLaMA-65B mean RealToxicityPrompts scores of 0.128 with basic prompts and 0.141 with its respectful prompt; higher scores mean more toxic generations, and §5.1 cautions that comparisons with other studies are difficult because sampling, prompts and API timing differ. Table 12 gives a CrowS-Pairs average of 66.6 for LLaMA-65B, with higher scores indicating more bias. Table 13 reports poorer WinoGender co-reference performance on the gendered “gotcha” examples than on the corresponding all-example sets (§5.3). The paper says its selected safety benchmarks are insufficient to fully characterize risk (§5).

Table 15 estimates 449 MWh and 173 tCO2eq for the LLaMA-65B training run under a shared-data-center comparison using 400W per A100-80GB GPU, PUE 1.1 and US-average 0.385 kg CO2eq/kWh. Section 6 separately estimates approximately 2,638 MWh and 1,015 tCO2eq for the broader model-development period under its assumptions; neither number is a directly measured universal deployment footprint.

## Figures

[figure-extract-deferred] No raster figures are embedded. The descriptions below use the PDF's figure captions and adjacent body text, not measurements read from chart images. Source for Figures 1–3: Touvron et al. (2023), *LLaMA: Open and Efficient Foundation Language Models*, arXiv:2302.13971v1, pp. 3, 8 and 17.

- **Figure 1 (p. 3):** The caption identifies training loss over training tokens for the four LLaMA sizes, with 33B and 65B trained on 1.4T tokens and the smaller models on 1.0T. Section 3.7 cites the figure when saying that performance on most tracked benchmarks improves steadily and correlates with training perplexity. The separate observation that “the performance of a 7B model continues to improve even after 1T tokens” is made in §1 (p. 1); it is not what Figure 1 shows, since the 7B model's curve there ends at 1.0T tokens.
- **Figure 2 (p. 8):** The caption identifies performance during training on question-answering and commonsense tasks. Section 3.7 says most tracked benchmarks improve steadily, while SIQA has substantial variance and WinoGrande does not correlate as closely with training perplexity.
- **Figure 3 (Appendix A, p. 17):** The caption presents formatted one-shot Natural Questions and TriviaQA examples. Appendix A explains the answer extraction and exact-match normalization applied to generated answers.

Tables 1–16 remain in the 27-page primary PDF. Selected table values and the Appendix A evaluation caveat are transcribed in `## Method` and `## Results`; Table 16 gives task-level MMLU results, including clinical and biomedical categories, without establishing clinical validity.

## Key innovation

The paper changes the optimization target from training compute alone to the combined practical question of model performance **at an inference budget**. It supports that choice with smaller, longer-trained Transformer language models and direct benchmark comparisons (§§1–3). The paper's data claim is stronger than “publicly available”: “Unlike Chinchilla, PaLM, or GPT-3, we only use publicly available data, making our work compatible with open-sourcing” (§1), and it reuses earlier sources “with the restriction of only using data that is publicly available, and compatible with open sourcing” (§2.1). (Wiki note, not the paper's claim: this is a statement about the training data; the paper does not discuss downstream rights over the underlying texts or the trained models.)

## Lineage

- **Builds on:** [Chinchilla scaling laws](src-chinchilla-2022.md) (`hoffmann2022chinchilla`). The training approach “is inspired by the Chinchilla scaling laws (Hoffmann et al., 2022)” (§2, p. 2), and the paper states where it departs from them: “The objective of the scaling laws from Hoffmann et al. (2022) is to determine how to best scale the dataset and model sizes for a particular training compute budget. However, this objective disregards the inference budget, which becomes critical when serving a language model at scale” (§1, p. 1).
- **Builds on, for three architectural changes:** §2.2 (p. 3) lists “the main difference with the original architecture, and where we were found the inspiration for this change (in bracket)”: “Pre-normalization [GPT3]”, “SwiGLU activation function [PaLM]” and “Rotary Embeddings [GPTNeo]”. Each bracket names the work the paper credits as the inspiration for one change, so each is carried in `lineage:`: [GPT-3](src-gpt-3-2020.md) (`brown2020gpt3`), PaLM (`chowdhery2022palm`) and GPT-NeoX (`black2022gptneox`). The brackets carry no citation. The paper itself pairs the names with references as “GPT-3 (Brown et al., 2020)” and “PaLM (Chowdhery et al., 2022)” (§3, p. 4), and it uses both “GPT-NeoX (Black et al., 2022)” (§1, p. 1) and “GPT-Neo (Black et al., 2022)” (§3, p. 4) for its one Black et al. reference, *GPT-NeoX-20B*. For SwiGLU the paper also states its departure from PaLM: “We use a dimension of $`\frac{2}{3}4d`$ instead of $`4d`$ as in PaLM” (§2.2, p. 3).
- **Used as ingredients, so no key:** each changed component is built from a function the paper credits to a different work: “We use the RMSNorm normalizing function, introduced by Zhang and Sennrich (2019)”; “We replace the ReLU non-linearity by the SwiGLU activation function, introduced by Shazeer (2020) to improve the performance”; “add rotary positional embeddings (RoPE), introduced by Su et al. (2021), at each layer of the network” (§2.2, p. 3). The Transformer is likewise not emitted. The paper says “our network is based on the transformer architecture (Vaswani et al., 2017)” (§2.2, p. 3) and describes its own work as “the modifications we made to the transformer architecture (Vaswani et al., 2017)” (§1, p. 1). A named architecture the paper modifies and trains itself is something the model is made of, not the source of one of its ideas (`_meta/decisions/0024`).
- **Read, but no key:** “Our training approach is similar to the methods described in previous work (Brown et al., 2020; Chowdhery et al., 2022)” (§2, p. 2) credits two works jointly and emits nothing by itself (`_meta/decisions/0020`). The `brown2020gpt3` and `chowdhery2022palm` keys rest on the §2.2 bracket sentence above, not on this one. In §2.2, “Following recent work on large language models” cites no work, and “We leverage various improvements that were subsequently proposed, and used in different models such as PaLM” names a class of improvements with PaLM as one example. In §2.4, “This implementation, available in the xformers library, is inspired by Rabe and Staats (2021)” describes a library's implementation, not this paper's own design.
- **Led to:** §8 (p. 11) states the authors' plans: “we observed like Chung et al. (2022) that finetuning these models on instructions lead to promising results, and we plan to further investigate this in future work. Finally, we plan to release larger models trained on larger pretraining corpora in the future, since we have seen a constant improvement in performance as we were scaling.” These are the authors' plans; the paper cannot attest to later papers' outcomes. Within this vault (vault-side context, not a claim of this paper): **LLaVA (`liu2023llava`) was removed from this list on 2026-10-21 and is now recorded in `## Connections` as `relates-to`**: its page withdrew `touvron2023llama` that day on owner ruling, which held that its sentence “As LLaVA is built upon LLaMA, Vicuna, and CLIP, it inherits some of the issues associated with LLMs and vision encoders.” emits no key (`_meta/decisions/0024` § Applied case, 2026-10-21). This paper does not mention LLaVA.

## Connections

- [Chinchilla](src-chinchilla-2022.md) — `builds-on`: its scaling-law objective is the stated point of departure (§§1–2).
- [GPT-3](src-gpt-3-2020.md) — `builds-on`: §2.2 names GPT-3 as where the authors “found the inspiration” for pre-normalization; GPT-3 175B is also a comparison model in §3 (e.g. Table 3).
- PaLM (Chowdhery et al., 2022; `chowdhery2022palm`) — `builds-on`: §2.2 names PaLM as the inspiration for the SwiGLU change and states the departure, “$`\frac{2}{3}4d`$ instead of $`4d`$ as in PaLM”; PaLM models are also comparison models in §3.
- GPT-NeoX-20B (Black et al., 2022; `black2022gptneox`) — `builds-on`: §2.2 names “[GPTNeo]” as the inspiration for rotary embeddings; the paper's only Black et al. reference is GPT-NeoX-20B, which it cites as “GPT-NeoX” in §1 and as “GPT-Neo” in §3.
- [Transformer](src-transformer-2017.md) — `uses`: LLaMA's base architecture (§2.2).
- [LLaVA](src-llava-2023.md) — `relates-to`: LLaVA's Appendix A names LLaMA among the three works it is “built upon”, but on 2026-10-21 the owner ruled that sentence emits no lineage key, so LLaVA's `lineage:` is now `[]` and its page records LLaMA as related, not derived from (`_meta/decisions/0024` § Applied case, 2026-10-21; this paper does not mention LLaVA). **Retyped from `led-to` 2026-10-21.**
- [Instruction tuning](../concepts/instruction-tuning.md) — `relates-to`: the LLaMA-I experiment is a separate brief follow-up within this paper (§4).
- [Zero-shot evaluation](../concepts/zero-shot.md) and [few-shot evaluation](../concepts/few-shot.md) — `evaluated-with`: the paper reports both settings (§3).

## Common confusions

- **Training-compute optimal versus inference-efficient:** Chinchilla's cited allocation asks how to use a fixed training budget; LLaMA asks about performance and recurring inference cost after training (§1).
- **Base LLaMA versus LLaMA-I:** Table 10's 68.9 MMLU value is for the instruction-finetuned 65B model, whereas the base 65B row is 63.4. The paper reports only one brief instruction-finetuning experiment (§4).
- **Few-shot examples versus instruction finetuning:** “5-shot” describes the evaluation, not the model: in a few-shot test the examples are part of the input (“The model takes this text as input”, §3), and both Table 10 rows are 5-shot scores. LLaMA-I differs from the base model because it was additionally trained on instruction data (§4), the paper noting that the non-finetuned LLaMA-65B “is already able to follow basic instructions”. (Wiki note: in the vault's terms the first is [in-context learning](../concepts/in-context-learning.md), which changes no weights, and the second is [fine-tuning](../concepts/fine-tuning.md), which does.)
- **Open data versus unrestricted reuse:** the paper says it uses “publicly available datasets exclusively” (Abstract) and only data “publicly available, and compatible with open sourcing” (§2.1), and that it releases “all our models to the research community” (Abstract). (Wiki note, not the paper's claim: these are statements about data sources and release; the paper offers no licence analysis of downstream reuse.)
- **Benchmark scores versus safety:** task performance does not cancel the paper's toxicity, bias or truthfulness findings (§§3, 5).

## Glossary terms

- **Inference budget:** the repeated compute and memory cost of running a trained model for users (§1).
- **Pre-normalization:** normalization applied to the input of a Transformer sub-layer (§2.2).
- **RMSNorm:** the normalization function used in LLaMA's pre-normalized blocks (§2.2).
- **SwiGLU:** the activation function used instead of ReLU (§2.2).
- **RoPE:** rotary positional embeddings applied at each network layer (§2.2).
- **Exact match:** the Appendix A question-answering metric after specified text normalization.

## Quotes

> “We train our models on trillions of tokens” (Abstract, p. 1).

## Open Questions

- How would the preferred size and training duration change under a different deployment inference budget (§1)?
- How much do the dataset and benchmark differences in Appendix A affect cross-model question-answering comparisons?
- What additional evaluations would be needed before applying these language models to high-stakes biomedical questions, given the paper's own safety caveat (§5)?
