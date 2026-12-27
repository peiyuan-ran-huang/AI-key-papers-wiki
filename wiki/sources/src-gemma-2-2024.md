---
title: "Gemma 2: Improving Open Language Models at a Practical Size"
type: source
tags: [NLP, transformer, language-modeling, knowledge-distillation, attention, instruction-tuning, RLHF]
created: 2026-11-25
last_updated: 2026-12-27
status: cross-verified
sources: [gemmateam2024gemma2]
citation_key: gemmateam2024gemma2
arxiv_id: "2408.00118"
url: "https://arxiv.org/abs/2408.00118v3"
venue: "arXiv technical report (v3)"
year: 2024
category: nlp
architecture_family: transformer
paradigm: generative
task: language-modeling
key_innovation: "Train smaller decoder-only language models on a larger teacher's next-token distributions over long token budgets, and release them with a separately trained larger model."
lineage: [hinton2015distilling, vaswani2017attention, beltagy2020longformer, ainslie2023gqa, gemmateam2024gemma]
audit_scope: facts-and-teaching
audited_on: 2026-12-11
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-11
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Gemma 2: Improving Open Language Models at a Practical Size (2024)

## TL;DR

Google DeepMind's Gemma Team reports three open-weight decoder-only language models for text and code. The team distilled the 2B and 9B models from a larger teacher during pre-training and trained the 27B model from scratch. A matched-token ablation on a small model supports the benefit of the teacher targets (§§1, 3, 5, 9).

## 🎓 For the newcomer

- **Intuition.** At each position, a training text gives the model a single observed next token. A teacher can also assign probabilities to other continuations that fit the same prefix. Gemma 2's smaller models train against that distribution, so even a continuation absent from the particular training sentence can affect the learning signal (§3.2).
- **Prerequisites.** [language-model](../concepts/language-model.md) explains next-token probabilities, [self-attention](../concepts/self-attention.md) explains how a model weighs the tokens it can see, and [fine-tuning](../concepts/fine-tuning.md) explains updating an already trained model for a new objective.
- **Analogy.** In an epidemiology prediction study, imagine training a small model against a reference model's estimated risks. Risk predictions convey gradations that a binary observed outcome alone cannot convey. In Gemma 2 the teacher supplies a distribution over next tokens, while predictive-risk estimation concerns a different outcome and target. The analogy is about the information in the training targets.
- **Why it mattered.** The report gives a concrete recipe and ablations for improving a fixed-size model by changing its training signal. The released sizes let developers study the quality they can obtain at different model sizes (§§5, 6, 9).

## Background

The authors motivate Gemma 2 with the diminishing improvement from increasing the token budget of small language models. Their alternative trains the small model for a long run while supplying a teacher distribution at each position. The report also changes the architecture and post-training recipe, so the released-model comparisons and the within-study distillation ablation answer different questions (§§1–5).

The collective byline is Gemma Team, Google DeepMind (p. 1). The contributor list starts with Morgane Riviere and Shreya Pathak (p. 15). The admitted manuscript is the 21-page arXiv v3 PDF. It carries a report date of 2024-06-27 and an arXiv revision stamp of 2 Oct 2024. The version-pinned arXiv record agrees on the title and group byline. The guarded inventory contained the main PDF, which includes the contributions and references.

## Method

- **Architecture (§2, Tables 1–2, p. 2).** The decoder-only Transformer alternates local sliding-window attention (4096 tokens) and global attention (8192 tokens) across layers. Grouped-query attention (GQA) shares key/value heads across query heads, with $`\mathrm{num\_groups} = 2`$. The models retain RoPE and approximated GeGLU. They apply RMSNorm at the input and output of both attention and feedforward sublayers. Logit soft-capping applies $`\mathrm{logits} \leftarrow \mathrm{soft\_cap} \ast \tanh(\mathrm{logits}/\mathrm{soft\_cap})`$, with $`\mathrm{soft\_cap}`$ set to 50.0 in self-attention and 30.0 in the final layer.
- **Pre-training data (§3.1, p. 3).** The mixture was primarily English and included web documents, code and scientific articles. The report describes filtering unsafe and sensitive content, evaluation-set decontamination and measures to reduce recitation. It reuses the Gemma 1 and Gemini SentencePiece tokenizer. Table 1 gives the vocabulary size as 256128. Table 2 describes the vocabulary as designed to work across many languages, but §3.1 states: "Our models are not multimodal and are not trained specifically for state-of-the-art multilingual capabilities."
- **Distillation objective (§3.2, p. 3).** For next token $`x`$ given context $`x_c`$, the teacher assigns $`P_T(x \mid x_c)`$ and the student assigns $`P_S(x \mid x_c)`$. The training objective is the cross-entropy with the full teacher distribution as target:

```math
\min_{P_S}\sum_x -P_T(x\mid x_c)\log P_S(x\mid x_c).
```

§5 refers to the target 27B-to-9B distillation and separately documents a 7B teacher for its small-model ablations. Table 3 records TPU configurations and how the training work is replicated and sharded.

- **Post-training (§4, Tables 4–5, pp. 3–4).** The team applies supervised fine-tuning on English-only synthetic and human-generated prompt–response pairs, followed by reinforcement learning from human feedback (RLHF) with a reward model trained on English-only preferences. The post-training data extend those of Gemma 1.1 with a mixture of internal and external public data, and the reward model is a different one. The supervised stage also uses teacher distillation on the student's distribution. The final recipe averages models trained with different hyperparameters. It reuses Gemma control tokens with a changed conversation format.

Model dimensions and counts reported in Tables 1–2 (p. 2), with pre-training token budgets from §3.1 (p. 3). The short model names are the report's size labels. Table 2 gives embeddings and other parameters separately.

| Model | Layers | Query heads | Key/value heads | Embedding parameters | Non-embedding parameters | Pre-training tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B | 26 | 8 | 4 | 590,118,912 | 2,024,517,888 | 2 trillion |
| 9B | 42 | 16 | 8 | 917,962,752 | 8,324,201,984 | 8 trillion |
| 27B | 46 | 32 | 16 | 1,180,237,824 | 26,047,480,320 | 13 trillion |

## Results

**Distillation and design ablations (§5, p. 5).** At 500B training tokens, a 2B model averaged 60.3 across three benchmarks from scratch and 67.7 with distillation from a 7B teacher (Table 6). With a fixed 7B teacher, the validation perplexities from scratch and with distillation were 23 and 21 for 200M, 19 and 17 for 400M, and 17 and 15 for 1B (Table 7). The 9B GQA version averaged 50.8 against 50.3 for multi-head attention across four benchmarks (Table 8). The wide and deep 9B variants scored 50.8 and 52.0 on the reported four-benchmark average (Table 9). At inference, local windows of 4096, 2048 and 1024 gave validation perplexities of 1.63, 1.63 and 1.64 respectively for the 9B model (Table 10). Across the 12 formatting/evaluation combinations, MMLU score standard deviations were 2.1, 0.9 and 1.0 for the Gemma 2 2B, 9B and 27B models respectively (Table 11).

**Pre-trained model comparisons (§6.1, pp. 6–7).** On the Hugging Face evaluation suite (Table 12), Gemma-2 27B scores 75.2 on MMLU against 74.3 for Qwen1.5 32B and 79.2 for LLaMA-3 70B, and 71.4 on ARC-c against 63.6 and 68.8 respectively. The comparator is labelled Qwen1.5 32B in both the table and its caption. The adjacent prose gives Qwen1.5 34B. The table labels are used here.

Selected pre-trained results from Table 13 (p. 7). The source has separate averages for the common eight benchmarks and the full suite.

| Benchmark | Metric | Gemma-1 2B | Gemma-2 2B | Gemma-1 7B | Gemma-2 9B | Gemma-2 27B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MMLU | 5-shot | 42.3 | 52.2 | 64.4 | 71.3 | 75.2 |
| GSM8K | 5-shot | 15.1 | 24.3 | 51.8 | 68.6 | 74.0 |
| HellaSwag | 10-shot | 71.7 | 72.9 | 82.3 | 81.9 | 86.4 |
| HumanEval | pass@1 | 22.0 | 20.1 | 32.3 | 40.2 | 51.8 |
| Average (all) | | 44.2 | 48.7 | 57.9 | 64.9 | 69.4 |

**Instruction-tuned and human evaluations (§6.2, pp. 6–8).** In the report's Chatbot Arena snapshot, blind pairwise ratings yielded Elo 1126 (+10 / -10), 1187 (+3 / -5) and 1218 (+4 / -3) for gemma-2-2b-it, gemma-2-9b-it and gemma-2-27b-it respectively. The offsets are the table's 95% confidence intervals. The snapshot includes llama-3-70b-instruct at 1206 (+2 / -2) and llama-3.1-70b-instruct at 1244 (+8 / -9) (Table 14). A separate study assessed single-turn instruction following and safety on held-out prompts (Table 15). In another study of 500 multi-turn scenarios, 27B IT received 4.20 for user satisfaction and 4.24 for goal achievement on the 1-to-5 scales. Gemma 1.1 IT 7B received 3.32 and 3.36 (Table 16). Table 17 reports higher few-shot MMLU and MBPP scores for all three instruction-tuned models than their pre-trained versions. For the 27B model, the respective pre-trained and instruction-tuned scores are 75.2 and 76.2 on MMLU and 62.6 and 67.4 on MBPP. The authors conjecture that the instruction-tuned models handle formatted questions better.

**Memorization and scope (§§7–9, pp. 9–14).** Fig. 1 and its accompanying text report exact memorization below 0.1% in the paper's sampled training-data test. Approximate agreement uses a different matching threshold. These rates describe the evaluation setting and its sampled data. They provide limited evidence about other extraction conditions or private datasets. Table 18 shows a mixed safety benchmark profile. For example, the 27B IT model's TruthfulQA MC2Acc is 51.60 against 45.34 for Gemma 1.1 IT 7B, while its RealToxicity average toxicity is 8.84 against 8.04. The report also presents assurance and human persuasion evaluations under defined test conditions. Its conclusion identifies factuality, reasoning, alignment and robustness to adversarial attacks as open areas.

## Figures

[figure-extract-deferred] Raster extraction is deferred. The description follows the printed caption and §7 on p. 9. Both chart panels were inspected in the guarded render.

- **Fig. 1, comparing memorization rates.** The left panel compares overall rates across model families. The right panel breaks down exact and approximate memorization by data source. The accompanying text notes the logarithmic axis and explains that a missing approximate bar indicates equal approximate and exact rates for that case.

Source: Gemma Team (2024), *Gemma 2: Improving Open Language Models at a Practical Size*, Fig. 1.

## Key innovation

The practical advance is the use of long teacher-distilled pre-training runs to improve small open-weight language models. Tables 6–7 support the teacher-target comparison directly. The released models also combine attention, normalization and post-training changes that vary across comparisons with previous models.

## Lineage

**Grew out of**

- [Knowledge distillation (the 2015 paper)](src-knowledge-distillation-2015.md) (`hinton2015distilling`; method). For: Gemma 2, a new addition to the Gemma family of open models. Kept: a small model learns from the probabilities that a large teacher model gives, instead of from the single correct token. Changed: used on very large quantities of tokens, to simulate training beyond the tokens available, not to shorten the training of small models. “We also train the 2B and 9B models with knowledge distillation (Hinton et al., 2015) instead of next token prediction.” (PDF p. 1)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: Gemma 2, a new addition to the Gemma family of open models. Kept: The transformer, a type of neural network, is kept as the basis of the model, in its decoder-only form. Changed: The paper applies several known technical changes to it, among them a switch between attention to nearby text and attention to the whole text. “Similar to previous Gemma models (Gemma Team, 2024), the Gemma 2 models are based on a decoder-only transformer architecture (Vaswani et al., 2017).” (PDF p. 2)
- Beltagy, 2020, Longformer: The long-document transformer (`beltagy2020longformer`; method; no page here). For: Gemma 2, a new addition to the Gemma family of open models. Kept: Layers whose attention looks only at nearby text take turns with layers whose attention looks at the whole text. Changed: Nothing that the paper names: it calls this a known modification. “we apply several known technical modifications to the Transformer architecture, such as interleaving local-global attentions (Beltagy et al., 2020a) and group-query attention (Ainslie et al., 2023)” (PDF p. 1)
- Ainslie, 2023, GQA: Training generalized multi-query transformer models from multi-head checkpoints (`ainslie2023gqa`; method; no page here). For: Gemma 2, a new addition to the Gemma family of open models. Kept: A cheaper form of attention, in which several of the parallel attention units share part of their numbers; this makes the model faster in use. Changed: Nothing that the paper names: it calls this a known modification. “We also leverage several known modifications ... of Transformers, namely the interleaving of global ... and local attention layers from Beltagy et al. ... (2020a), and the Grouped-Query Attention (GQA) ... mechanism of Ainslie et al. (2023).” (PDF p. 1)
- Gemma Team, 2024, Gemma: Open models based on Gemini research and technology (Gemma 1) (`gemmateam2024gemma`; method; no page here). For: Gemma 2, a new addition to the Gemma family of open models. Kept: the decoder-only design with context length, position embeddings and activation of the first version; tokenizer, data filtering, control tokens and a similar RLHF algorithm. Changed: deeper networks, local and global attention in turn, grouped-query attention, soft-capped logits, extra normalisation; the two small models trained by distillation. “In this new version, we apply several known technical modifications to the Transformer architecture” (PDF p. 1)

## Connections

- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (builds-on) Knowledge distillation (the 2015 paper): The two smaller Gemma 2 models are trained by knowledge distillation: they learn from a large model's probabilities for the next token instead of from the actual next token. Gemma 2 uses this to imitate training on more text than is available.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: Gemma 2 uses a decoder-only architecture based on the Transformer. It alternates layers that focus on nearby text with layers that can also draw on text farther away.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: Gemma 2 takes one of its tests with chain-of-thought prompting, that is, with a few worked examples in the prompt whose reasoning steps are written out.
- [src-chinchilla-2022](src-chinchilla-2022.md) (compares-with) Chinchilla: The Chinchilla paper asks how many tokens of text a language model should be trained on under a given compute budget. Gemma 2 sets its own training beside that prediction: its smaller, distilled models are trained on far more tokens than the predicted optimum.
- [src-llama-2023](src-llama-2023.md) (compares-with) LLaMA: Gemma 2 scores close to a much larger Llama 3 model in one comparison and ranks above it by Elo rating.
- [src-bge-m3-2024](src-bge-m3-2024.md) (related) BGE-M3: Both are trained with knowledge distillation, in different ways. Gemma 2 trains smaller models on a larger model’s predictions for each token; BGE-M3 uses the combined score of its own retrieval methods to teach each method.
- [src-instructgpt-2022](src-instructgpt-2022.md) (related) InstructGPT: Both papers describe fine-tuning a language model and then training it further using rewards based on predicted human preferences.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that sets itself beside this work.
- [src-embeddinggemma-2-2026](src-embeddinggemma-2-2026.md) (later-work) EmbeddingGemma 2: A later paper that takes something from this work into its own.
- [src-llm-social-science-2026](src-llm-social-science-2026.md) (later-work) LLMs predicting social science experiments: A later paper that studies or tests this work.
- [src-medagentbench-2025](src-medagentbench-2025.md) (later-work) MedAgentBench: A later paper that studies or tests this work.
- [src-medical-interpretability-2025](src-medical-interpretability-2025.md) (later-work) Medical interpretability of large language models: A later paper that studies or tests this work.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (later-work) On-premise medical AI agents: A later paper that sets itself beside this work.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that takes something from this work into its own.
- [src-weight-space-programming-2026](src-weight-space-programming-2026.md) (later-work) Weight-space programming: A later paper that takes something from this work into its own.

## Common confusions

- **Teacher targets and text generation.** Distillation changes the training signal for the two smaller pre-trained models. They still learn probabilities over the next token and generate text from previous tokens. The 27B pre-training comparison uses a model trained from scratch.
- **Global attention and context length.** Here the global layers span the configured context of 8192 tokens. The local window limits the attention span in alternating layers. The model still uses causal decoding.
- **Parameter labels and totals.** Table 2 splits parameter counts into embeddings and other parameters. The smallest model is labelled 2B in the architecture table and 2.6B in Table 18. Use the table's own labels when comparing results.
- **Preference and factual correctness.** Elo reflects the pairwise ratings in Table 14. The task-specific tests in Tables 15–18 use different outcomes, and clinical or epidemiological use would need its own validation.
- **Instruction-tuned models and supervised fine-tuning.** In this report the instruction-tuned (IT) models are the output of the whole post-training recipe: supervised fine-tuning (SFT), then RLHF, then averaging of the models obtained (§4). SFT is only the first stage. The pre-trained and IT comparison in Table 17 therefore spans the whole recipe. [instruction-tuning](../concepts/instruction-tuning.md) explains the general idea, and [fine-tuning](../concepts/fine-tuning.md) covers further training of a pre-trained model more broadly.

## Glossary terms

- **[Autoregressive language model](../concepts/language-model.md).** Predicts a distribution for the next token from the preceding context.
- **Knowledge distillation.** Training a student model using a teacher's output probabilities as targets.
- **Grouped-query attention.** Attention in which multiple query heads share a key/value head.
- **Logit soft-capping.** Smoothly limits the range of a model's raw scores with a scaled hyperbolic tangent.
- **Perplexity.** A predictive measure for held-out tokens. Lower is better on the same evaluation set.
- **[Instruction tuning](../concepts/instruction-tuning.md).** Adapts a pre-trained model's generated responses to instructions.

## Quotes

> “our target distillation from 27B to 9B.” (§5, p. 5)

> “the benefits distillation confers over raw text training.” (§9, p. 14)

## Open Questions

- How do teacher quality, training budget and student capacity separately affect the size of the distillation gain?
- How stable are the matching and preference results under new evaluation sets, prompt formats and retention conditions?
- For a prospective epidemiology application such as extracting covariates from clinical notes, what are the calibration and error profiles in the target population, across sites and on rare variables? This is a proposed application question. The report evaluates general text and code models.

