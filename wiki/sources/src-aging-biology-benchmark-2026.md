---
title: "An open benchmark and language models for AI in aging biology"
type: source
tags: [LLM, aging, benchmark, multi-omics, fine-tuning, clinical-prediction, agent]
created: 2026-11-08
last_updated: 2026-12-26
status: cross-verified
sources: [zhavoronkov2026agingbenchmark]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 5370bd39 + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), no genuine in-scope mismatch on either arm (the GPT arm's one in-scope MISMATCH was refuted by V-round), report _meta/audit-reports/2026-12-09-1353-src-aging-biology-benchmark-2026.md
cross_model_verified_on: 2026-12-09
citation_key: zhavoronkov2026agingbenchmark
doi: "10.1016/j.cell.2026.08.026"
year: 2026
category: health-bio
architecture_family: hybrid
paradigm: supervised
task: aging-biology-benchmarking
venue: "Cell 189(19):5980–5994.e8"
key_innovation: "LongevityBench tests text-based language models on structured aging data and supports evaluating compact, domain-tuned multitask models against frontier systems and feature-matched classical predictors."
lineage: [amini2025lfm2, yang2025qwen3, kuznetsov2026mmaigym, qwenteam2026qwen35omni]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# An open benchmark and language models for AI in aging biology (2026)

## TL;DR

LongevityBench asks language models to interpret structured clinical and molecular measurements, rather than only answer questions about published biology. Its core suite contains 17 tasks across five data domains; compact Longevity-LLMs trained on aging data lead the paper's equal-domain aggregate comparison, but performance depends on task format, matched classical comparators outperform the best language models on some tasks, answer delivery decides which models enter the main comparison, and one of the paper's alternative aggregation rules changes the leader. The study evaluates prediction and format robustness and does not directly test causal or mechanistic understanding, and its Longevity Claw target-generation demonstration is not experimentally validated discovery.

## 🎓 For the newcomer

**Intuition.** A model can recognize the name of an aging gene yet struggle to tell which of two unfamiliar molecular profiles belongs to an older person. The paper turns that distinction into a benchmark: put measurements into a text prompt, ask a question with an answer grounded in the source records, and evaluate the returned answer. It then tests whether further training on relevant data helps smaller models handle these inputs.

**Prerequisites.** [Language models](../concepts/language-model.md), [fine-tuning](../concepts/fine-tuning.md), [LoRA](src-lora-2021.md), and [zero-shot evaluation](../concepts/zero-shot.md). The paper describes all its evaluations as zero-shot, meaning that no few-shot examples are given in the prompt (STAR Methods, p.e5). The Longevity-LLMs, however, were fine-tuned on training counterparts of the same tasks (same format and annotation schema, no shared held-out items), so their results are not zero-shot under the vault's definition (no task-specific training examples).

**Analogy — an analogy, not a statistical identity.** Think of comparing clinical prediction methods on several outcome families. If one family supplies many more records or tests, a simple pooled score can let it dominate. LongevityBench's primary ranking first averages within each data domain and then gives the domains equal weight. This resembles choosing how to weight outcome families in a comparison; it is not a meta-analysis, and an average rank is neither a clinical effect size nor evidence that a method wins every task.

**Why it mattered in this paper's setting.** The contribution is a shared evaluation of structured aging data, paired with compact multitask models that can be adapted locally. Its useful lesson for health research is to compare domain training, input representation and matched conventional methods together, rather than infer biological competence from general question-answering scores or parameter count alone.

## Background

The authors contrast aging clocks tied to particular modalities and feature sets, specialist biological foundation models, and language-model agents that call external tools. LongevityBench examines a different component of that landscape: whether a text-based model can interpret supplied biological measurements in a single interaction. The separate Longevity Claw demonstration adds tools around a trained model; it should not be confused with the tool-free benchmark.

The paper reports only computational experiments on existing public resources, with no new human recruitment, animal experiments or cell-line experiments (STAR Methods, experimental-model details). The authors also disclose employment, equity or share-option interests in Insilico Medicine and Liquid AI; evaluated LFM2 models and the released toolkit are associated with these companies (Declaration of interests).

## Method

### Benchmark composition and input representation

Prompts combine an experiment description, structured measurements or biological context, an answer format and a question. The core formats are binary classification, pairwise comparison, multiclass classification and numerical regression. Measurements are represented in text; this is not a claim that the benchmark introduces a native multimodal encoder. The paper reports 25,457 core evaluation prompts (Table 1; Supplementary Table S1).

| Domain | Core task | LB ID | Prompts |
|---|---|---|---:|
| Clinical | NHANES age, pairwise | LB-0034 | 2,102 |
| Clinical | NHANES age, multiclass | LB-0030 | 4,206 |
| Clinical | NHANES age, regression | LB-0038 | 4,206 |
| Clinical | NHANES mortality, binary | LB-0042 | 4,206 |
| Clinical | NHANES mortality, pairwise | LB-0050 | 3,889 |
| Clinical | NHANES mortality, multiclass | LB-0046 | 1,363 |
| Epigenomics | GEO DNAm age, pairwise | LB-0006 | 500 |
| Epigenomics | GEO DNAm age, multiclass | LB-0002 | 500 |
| Epigenomics | GEO DNAm age, regression | LB-0010 | 500 |
| Transcriptomics | GTEx age, pairwise | LB-0018 | 900 |
| Transcriptomics | GTEx age, multiclass | LB-0014 | 900 |
| Proteomics | Olink age, pairwise | LB-0299 | 1,615 |
| Proteomics | Olink age, multiclass | LB-0074 | 93 |
| Proteomics | Olink age, regression | LB-0082 | 93 |
| Genetics | OpenGenes expression direction, masked binary | LB-0086 | 332 |
| Genetics | SynergyAge lifespan, pairwise | LB-0122 | 26 |
| Genetics | SynergyAge lifespan change, regression | LB-0126 | 26 |

These are prompt counts, not counts of independent participants. Multiple formats can reuse a source cohort. NHANES mortality binary prompts ask about survival for at least 10 years; mortality multiclass prompts use 0–5, 5–10, 10–15 and 15+ year bins. Pairwise survival comparisons exclude pairs for which censoring prevents the stated comparison. Exploratory time-to-death regression uses deceased participants and is outside the ranked core suite (STAR Methods, pp.e2–e3).

Splits are enforced within domains: NHANES reserves survey waves 1999 and 2001 for evaluation and uses 2003–2017 for training; GEO uses the DeepMAge study-based split with 16 held-out series; GTEx and Olink split by subject; OpenGenes splits by protein family; SynergyAge trains on *C. elegans* and evaluates on *D. melanogaster* and *M. musculus*. The paper explicitly leaves cross-domain reuse of genes, CpGs or subjects unaudited, and acknowledges that training and evaluation still originate from the same underlying data resources (STAR Methods, leakage audit; Limitations).

Feature representations vary substantially. Core DNAm single-profile tasks show the 100 most and 100 least methylated CpGs, while pairwise prompts show the 160 most dissimilar sites. GTEx pairwise prompts use top-expressed gene sets and enrichment annotations; multiclass prompts include expression values. Separate ancillary DNAm formats use a fixed 353-CpG consensus panel or rotating clock-specific panels. These auxiliary tasks and molecular-set generation are not additional members of the 17-task ranked suite.

### Models and training

The study evaluates 18 frontier systems, five fine-tuned Longevity-LLMs and five corresponding base models. The main comparison retains 16 frontier systems after excluding o3 and o4-mini for inadequate answer delivery, producing a 26-model comparison; the complete evaluated roster has 28 models (Results; Table S2). Do not substitute a sensitivity-analysis column for the main comparison.

The Longevity-LLM family comprises L-Qwen3-0.6B, L-Qwen3-1.7B, L-Qwen3.5-9B, L-LFM2-1.2B and L-LFM2-2.6B. The page's `hybrid` architecture classification reflects the paper's explicit descriptions of Qwen3.5's mixed linear-attention/self-attention architecture and LFM2 hybrid models; Qwen3 variants are described as standard Transformers. `supervised` describes the task-adaptation component, while the larger model also has a continued-pretraining stage (STAR Methods, pp.e4–e5).

L-Qwen3.5-9B uses two LoRA stages: continued pretraining followed by supervised multitask fine-tuning, with rank 32, alpha 32, rsLoRA normalization and dropout 0.0, targeting all linear layers. Its context length is 32,768 tokens; the stages run for 1 and 3 epochs at learning rates $`2 \times 10^{-5}`$ and $`1 \times 10^{-4}`$, respectively. The paper reports 1.4B unique tokens and 4B tokens seen in training, with approximately 28 h on 8 NVIDIA RTX PRO 6000 Blackwell GPUs. Figure 1 instead labels the training set 1.37B tokens; these are the source's different reported precisions, not newly reconciled counts.

The other four models use full-parameter supervised fine-tuning for 3 epochs at the same 32,768-token context length on 8 H100-80GB GPUs. The mixture balances domains and tasks. LFM2 checkpoints trained with longevity data alone or with 10% or 20% general chat data are combined by equal-weight linear merging. All four models apply the supervised loss only to assistant-response tokens. Teacher-generated reasoning traces are included for specified training datasets; the Methods say the correct task answer was not presented to the teacher when generating those traces.

### Evaluation, scoring and classical comparators

Benchmark prompts are submitted once, without retrieval, external tools, iterative prompting or few-shot examples. Frontier reasoning settings follow provider defaults; they are not a uniformly equalized reasoning-compute condition. Longevity-LLM thinking is disabled at inference (STAR Methods, p.e5).

The main analysis drops invalid responses from the scored denominator rather than counting them as wrong. Inclusion requires mean per-task delivery reaching 0.80 in the Methods; the SI sometimes phrases the threshold as exceeding 80%. Delivery and parse validity are separately tabulated. Invalid-as-wrong results are a sensitivity analysis, not the primary score (Table S4; Table S5).

Primary metrics are concordance for pairwise questions, balanced accuracy for binary/multiclass questions, MAE for regression, and mean per-prompt Jaccard similarity for ancillary generation. The primary aggregate ranks models within tasks, averages ranks within domains, then averages the five domains equally. Figures 3–5 show bootstrap standard errors, not 95% confidence intervals. Rank intervals are reported as 95% CIs; the source's inconsistent resampling descriptions are recorded below.

Conventional comparators are trained on the features exposed to the corresponding prompts and evaluated on the same frozen items. They include elastic-net/ridge or boosted age predictors, a ridge-penalized Cox mortality model, set-respecting nearest-neighbour methods, and modality-specific clocks. A published clock applied as-is to its fuller native input is a reference, distinct from a de novo model fit on the prompt's matched feature set. Leading-versus-runner-up comparisons use paired tests on shared answered prompts with Holm correction across the core tasks; feature ablation uses a different correction scheme (STAR Methods, pp.e5–e8).

## Results

### Domain adaptation helps, with important comparator limits

| Result and scope | Source-reported values | Locator |
|---|---|---|
| Equal-domain aggregate leader | L-Qwen3.5-9B rank 4.4; 95% CI 3.5–5.1 | Results, p.5984; Figure 2B |
| Highest-ranked frontier system under that aggregate | Gemini-3.1-Pro rank CI 6.7–9.5; intervals overlap those of several other frontier systems | Results, p.5982 |
| Small-model competitiveness | L-Qwen3-0.6B places sixth among the 26 main-comparison models | Results, p.5984 |
| Olink core age regression | Best L-LLM MAE 5.7 years; best frontier system 10.1 years; matched de novo elastic-net clock 3.9 years | Results, pp.5986–5988 |
| Olink matched-clock gap | Best L-LLM remains 1.8 years above the de novo comparator; paired difference 95% CI 0.9–2.7 | Results, p.5988 |
| Ancillary fixed-panel DNAm regression | L-LFM2-2.6B MAE 5.8 years, 95% CI 5.5–6.1; matched ridge clock 4.3 years | Results, pp.5987–5988 |
| Core Olink pairwise comparison | Best frontier concordance 0.703; supervised protein-clock comparator 0.749 | Results, p.5983 |

The numerical precision in this table follows the cited main-text passages. Supplementary tables sometimes provide more digits or different values; unresolved differences are not silently harmonized below. The rank leader does not beat every comparator or every runner-up on every task. In particular, the fixed-panel regression results do not show superiority to the feature-matched classical clocks.

The authors present the ranking as robust to the aggregation scheme (Figure S1: "Leaderboard rankings are robust to the choice of aggregation scheme"; Results, p.5982). Table S5 supports this for the leader in 10 of its 12 scheme-by-validity combinations, where L-Qwen3.5-9B ranks first among the main 26 models. The exception is the prompt-weighted rule, which places Gemini-3.1-Pro first and L-Qwen3.5-9B third under both validity treatments (S5 rows 99/113 and 267/281). The lead therefore holds under every reported scheme except prompt-count weighting.

### Format, retrieval and feature dependence

The GTEx ternary variant adds a same-age-bracket option and reduces raw accuracy relative to pairwise comparison; its chance baseline also changes. OpenGenes masked/unmasked comparisons test a retrieval shortcut, while CellAge is an ancillary control based on published senescence experiments. Strong CellAge performance does not establish the ability to interpret unfamiliar omics measurements, and weaker performance on it does not refute a model's advantage on the data-driven tasks (Results; Table S10).

The ablation analysis removes biologically defined groups from initially correctly answered prompts in five pairwise tasks. The paper reports 1,922 selected prompts and 20 of 47 ablations reducing L-Qwen3.5-9B's correct-answer margin after Benjamini–Hochberg correction (p < 0.05). Table S9 supplies the corresponding model/group records; these are selected-prompt occlusion results, not causal effects of biomarkers on aging. Correlated molecular features can make single-group occlusion understate dependence (STAR Methods, pp.e6–e7).

### Longevity Claw demonstration

Longevity Claw wraps L-Qwen3.5-9B with aging-research tools. For the illustrative target-generation run, it queries 14 categories, requests 30 genes per category, and repeats the generation six times. After deduplication and retention of a best-scoring profile per gene, the paper reports 328 candidates. Scores cover confidence, druggability, safety, novelty, commercial potential and mechanistic clarity on a 0–100 scale; they are generated judgments, not measured biological outcomes (Figure 6; STAR Methods, p.e7; Table S11).

The authors report overlap with an earlier PandaOmics target set: 12 genes among 300 targets (2.4-fold enrichment, Fisher's exact p = 0.004), 7 among 150 druggable targets (2.8-fold, p = 0.012), and CXCL12/ADAMTS14 among 9 experimentally validated targets (5.6-fold, p = 0.045), using a 19,969-gene background. These are the paper's comparisons with prior work, not new experiments validating the generated list. KDM1A's frequency of five of six runs is also present in Table S11 (A176/J176). The authors explicitly warn that the overlap can be inflated and that the generated target scores were not experimentally validated.

### Source inconsistencies retained in this page

- **Rank uncertainty:** Figure 2B's caption says task resampling; the Results say prompt-level bootstrap and STAR Methods specify paired item-level resampling within tasks. Table S5 labels CI bounds without resolving the unit. The intervals above are quoted as reported, not independently reconstructed.
- **Aggregation robustness:** Figure S1's caption says "all pairs agree at r >= 0.86, and the top and bottom of the table are unchanged", while the Results say the 12 schemes "were highly correlated (Spearman ρ > 0.89)". In Table S5 the leader changes under the prompt-weighted rule, and the bottom-ranked model differs across schemes.
- **Generation metrics:** Table S8 reports Olink L-LFM2-2.6B mean Jaccard 0.168, broadly matching the main text's 0.17. Table S6's Olink generation row instead reports 0.353 and a 0.08 frequency baseline, whereas the Results describe a near-zero frequency-complement baseline. This page does not choose an unexplained reconciled estimate or use generation as proof of age-specific inference.
- **Regression precision/value differences:** Table S7 reports the L-Qwen3.5-9B DNAm core regression comparison at MAE 12.92, while Table S6 gives 12.96 for the named best-model result. The difference is retained as unresolved rather than repaired by rounding.
- **Representation descriptions:** Figure 5's caption describes Olink regression as lacking a static feature set; the Methods and regression discussion describe a fixed consensus panel. Figure S8 says approximately 397 shown proteins, while the Methods describe selection of 400. The comparator interpretation above follows the explicitly matched-feature analysis while retaining these discrepancies.
- **Chronology:** The discussion calls KDM1A validation subsequent, but reference 48 is dated 2023 and this article is dated 2026. No prospective discovery chronology is inferred.
- **Supplement labels:** S1's unmasked OpenGenes rows retain a contamination note saying identity is masked; S7 also contains comparison-label anomalies. They do not establish that contamination was absent or resolve the task labels by themselves.

## Figures

[figure-extract-deferred] No cropped figure collection or tracked figure manifest is created in this ingest. The summaries below derive from the source's figure captions; no plot values are inferred from pixels. Selected annotation-safe renders were inspected to check the Figure 2 caption, the Methods' learning-rate notation and SI Table S8. Other image-only plot details have not been individually transcribed.

Source for all figures below: Zhavoronkov et al. (2026), *An open benchmark and language models for AI in aging biology*, main Figures 1–6 and supplementary Figures S1–S10.

| Figure | Caption-grounded role |
|---|---|
| 1 | MMAI Gym, LongevityBench, Longevity-LLMs and Longevity Claw framework |
| 2 | Task ranks, equal-domain rank intervals and developer-level comparison |
| 3 | Binary and pairwise task performance, with chance and ML comparators |
| 4 | Multiclass task performance |
| 5 | Chronological-age and lifespan-change regression |
| 6 | Candidate-target generation and score aggregation in Longevity Claw |
| S1–S2 | Aggregation sensitivity and critical-difference comparison |
| S3 | Feature-group occlusion effects and corrected tests |
| S4 | GTEx question-format and OpenGenes identity-masking variants |
| S5–S8 | DNAm and Olink regression representations and comparators |
| S9 | Exploratory NHANES time-to-death regression, excluded from the core suite |
| S10 | CellAge senescence-role retrieval control |

## Key innovation

The paper combines a measurement-grounded, cross-domain evaluation suite with a test of domain adaptation in compact conversational models. Its useful methodological feature is the separation of data interpretation, published-knowledge retrieval, task-format sensitivity and feature-matched conventional prediction. The reported gains remain bounded by those choices and by the validity-conditioned scoring rule.

## Lineage

**Grew out of**

- Amini, 2025, LFM2 Technical Report (`amini2025lfm2`; weights; no page here). For: Longevity-LLMs. Kept: the trained weights of the 1.2B and 2.6B base models. Changed: further trained in three supervised variants on aging data, which were merged into one model. “The four remaining L-LLMs (L-LFM2-1.2B, L-LFM2-2.6B, L-Qwen3-0.6B, and L-Qwen3-1.7B) were trained using full-parameter supervised fine-tuning on the same dataset collection” (PDF p. 21)
- Yang, 2025, Qwen3 Technical Report (`yang2025qwen3`; weights; no page here). For: Longevity-LLMs. Kept: the trained weights of the 0.6B and 1.7B base models. Changed: further trained by full-parameter supervised fine-tuning on the aging data collection. “The four remaining L-LLMs (L-LFM2-1.2B, L-LFM2-2.6B, L-Qwen3-0.6B, and L-Qwen3-1.7B) were trained using full-parameter supervised fine-tuning on the same dataset collection” (PDF p. 21)
- Kuznetsov, 2026, MMAI Gym for Science: Training Liquid Foundation Models for Drug Discovery (`kuznetsov2026mmaigym`; method; no page here). For: Longevity-LLMs. Kept: the training framework: fine-tuning open general-purpose language models on verbalised structured biological data with reasoning traces. Changed: moved from drug discovery to aging biology, with new aging data sets and LongevityBench as its measuring layer. “we present the results of applying the MMAI Gym framework to open-source base models to produce a family of five multitask Longevity-LLMs” (PDF p. 4)
- Qwen Team, 2026, Qwen3.5 (cited as Qwen3.5-Omni Technical Report) (`qwenteam2026qwen35omni`; weights; no page here). For: Longevity-LLMs. Kept: the trained weights of the 9-billion-parameter base model. Changed: further trained in two LoRA stages on aging data (continued pretraining, then supervised fine-tuning). “Our biggest L-LLM, L-Qwen3.5-9B, was built by LoRA fine-tuning Qwen3.5-9B \[78\] (Apache license 2.0)” (PDF p. 20)

**Source not named**

- LongevityBench: the paper names the data sources but no earlier benchmark whose design it takes over.
- Longevity Claw: the paper names no source for the design of the agentic interface.

## Connections

- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (evaluates) DeepSeek-R1: DeepSeek-R1 was among the frontier models tested on LongevityBench and produced internal reasoning under its default settings.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The study uses AdamW, a version of the Adam optimization method, to train models.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: Part of the training material for the paper's own language models consists of written-out chains of thought produced by another model, the teacher; they are meant to keep the trained models from losing their ability to converse.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: The authors used FlashAttention-2 to compute self-attention. The FlashAttention method speeds up this calculation by reducing how often it reads from and writes to the graphics processor’s memory.
- [src-lora-2021](src-lora-2021.md) (uses) LoRA: The largest Longevity-LLM was trained with LoRA, which freezes the weights of an already trained model and learns only added matrices with far fewer parameters. The authors chose it to reduce computing cost.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: The Longevity-LLMs are general-purpose language models fine-tuned on aging data. The largest was trained through added adapters that were then merged into it; for the four smaller ones all parameters were trained.
- [language-model](../concepts/language-model.md) (applies) Language model: LongevityBench uses text prompts to test language models on aging data, including gene expression profiles. The study also fine-tunes its own language models on aging data.
- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (cites) Co-Scientist: The paper cites Co-Scientist as an example of a dedicated research application. It describes such applications as typically using several steps and tools, while LongevityBench asks for a biological conclusion in one exchange.
- [src-evo2-2026](src-evo2-2026.md) (cites) Evo 2: The paper cites Evo 2, a model trained on DNA sequences, as an example of specialization in one kind of biological data. It uses that example to motivate conversational models that can handle several kinds of data.
- [src-scgpt-2024](src-scgpt-2024.md) (cites) scGPT: The paper cites scGPT, a model for single-cell biology, as an example of specialization in one kind of biological data. It uses that example to motivate conversational models that can handle several kinds of data.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: All models answered the benchmark without worked examples in the prompt, which the authors call zero-shot. The Longevity-LLMs had been fine-tuned on training tasks in the same format, so the kind of question was not new to them.

## Common confusions

- **Benchmark accuracy versus causal or mechanistic understanding.** The authors state that LongevityBench "does not directly test mechanistic reasoning or causal inference" (Limitations).
- **The paper's "zero-shot" versus the vault's zero-shot.** The paper calls all its evaluations zero-shot because no few-shot examples are given in the prompt (STAR Methods, p.e5). The vault's definition also excludes task-specific training examples, so the Longevity-LLMs' results are not zero-shot in the vault's sense: the Methods state that each evaluation task is separated from a training counterpart, although Table S1 lists no training row for the Olink tasks. The frontier and untuned base models received no task-specific training in this study; whether their pretraining exposed them to related material is not established.
- **Main core suite versus auxiliary probes.** Molecular generation, fixed-panel DNAm variants, CellAge and time-to-death regression have separate roles.
- **Valid-answer performance versus operational reliability.** Dropping invalid completions changes the scored denominator; the delivery table and invalid-as-wrong analysis remain necessary context.
- **A published clock versus a fair matched-input baseline.** A reference using a fuller native profile answers a different comparison from a de novo model fitted on the shown features.
- **Generated target scores versus experimental evidence.** Neither a high score nor overlap with a published list validates an intervention or establishes safety.

## Glossary terms

- **LongevityBench:** the paper's core aging-biology task suite, with ancillary probes reported separately.
- **Longevity-LLM:** one of the five compact language models further trained on aging-related data.
- **Delivery fraction:** the proportion of prompts for which a non-empty completion is returned (Table S4); distinguish it from parse validity, a legal answer parsed from a delivered completion. The STAR Methods and Results instead gloss delivery as the proportion of parseable answers.
- **Balanced accuracy:** the classification metric reported for the core binary and multiclass tasks.
- **Concordance:** the metric used for the pairwise comparisons.
- **MAE:** mean absolute error, with units depending on the regression task.
- **Equal-domain mean rank:** task ranks averaged within each domain and then equally across domains.
- **Feature occlusion:** deleting a supplied feature group and comparing the model's answer margin with the intact prompt.
- **Frequency-complement baseline:** completing a partial molecular set using commonly observed features, without relying on donor age.
- **Longevity Claw:** the tool-wrapping research interface used for the separate target-generation demonstration.

## Quotes

> "does not directly test mechanistic reasoning" — Limitations of the study, p.5990.

## Open Questions

- Can external cohorts and explicitly audited cross-domain partitions preserve these results? The paper's within-domain holdouts do not establish that broader independence.
- How would conclusions change with uniform reasoning budgets, inference costs and demographic fairness evaluated explicitly? These were not established here.
- What is the intended resolution of the rank-bootstrap, generation-metric, regression-value, feature-panel and chronology discrepancies listed above?
- Can generation probes distinguish age-conditioned inference from familiarity with tissue or assay-panel structure? The paper itself treats that distinction as unresolved.
- Can the target demonstration yield prospective, independent experimental validation rather than generated scores and retrospective overlap?

**Ingest source coverage.** The supplied main PDF has 24 pages and the SI PDF mmc1 has 27 pages; both text streams were read completely, with selected safe renders. The 51-page mmc8 text matches their concatenation after whitespace normalization. Ordinary workbooks mmc2/S1, mmc4/S5, mmc5/S7, mmc6/S9 and mmc7/S11 were read completely through values-only caches. The owner-authorized mmc3/S3 route completely extracted and validated 18,042 values in three bounded chunks, with no uncached formulas; semantic inspection here covers A1:M14 for its headers and performance-table purpose. A15:M1579 remains individually uninspected, and no whole-table statistic is newly derived from it. Numerical results above are attributed to their cited PDF passages or the separately read ordinary tables, not to an asserted full semantic reading of S3. Prompt-example datasets, external repositories, model weights and biological experiments were not executed or independently reproduced in this ingest.
