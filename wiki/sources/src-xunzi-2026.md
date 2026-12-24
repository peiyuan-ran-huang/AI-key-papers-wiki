---
title: "XunZi, an AI biologist, reveals disease-modifying targets"
type: source
tags: [LLM, GCN, multi-omics, hypothesis-generation, target-discovery, instruction-tuning, health-bio]
created: 2026-10-18
last_updated: 2026-12-24
status: cross-verified
sources: [huang2026xunzi]
citation_key: huang2026xunzi
doi: "10.1038/s41551-026-01769-6"
year: 2026
category: health-bio
architecture_family: hybrid
paradigm: supervised
key_innovation: "Combining a biomedical language model's mechanistic reasoning and self-rated confidence with an omics-informed graph model to prioritize disease-related genes for experimental follow-up."
lineage: [sperry1968hemisphere, trevarthen1981hemispheric, jiang2023mistral]
task: disease-target-hypothesis-generation
venue: "Nature Biomedical Engineering (2026); first author Xinhe Huang. Publisher lists online publication on 4 August 2026; the supplied PDF retains a publication-date placeholder."
audit_scope: facts-and-teaching
audited_on: 2026-10-31
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship): codex(gpt-6.1-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-10-31-1733-src-xunzi-2026-r2.md
cross_model_verified_on: 2026-10-31
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# XunZi, an AI biologist, reveals disease-modifying targets (2026)

## TL;DR

XunZi combines a biomedical language model with a molecular graph model to prioritize disease-related genes and propose testable mechanisms. The paper reports computational evaluations and follow-up experiments in cancer cells and Parkinson's disease models, including genetic and pharmacological evidence for CHK2 in mice. These are preclinical results; generated mechanisms and high prediction scores do not establish human therapeutic efficacy.

## 🎓 For the newcomer

- **Intuition.** A plausible story about a gene is useful only if it is worth testing. XunZi brings together two kinds of input: published descriptions of biology, and measurements plus molecular relationships. Its language model proposes a mechanism and rates its confidence; its graph model learns patterns in molecular data. A final layer combines their features to help select genes for experiments.
- **Prerequisites.** [fine-tuning](../concepts/fine-tuning.md) explains adapting an already trained model; [instruction-tuning](../concepts/instruction-tuning.md) explains fine-tuning on instruction–response examples; [language-model](../concepts/language-model.md) explains the next-token pretraining objective; [embedding-space](../concepts/embedding-space.md) introduces learned numerical representations. Here, a graph is a collection of molecular entities and relationships, and a graph convolutional network passes information between connected entities. This is the paper's molecular setting, not a claim that all graph connections are causal.
- **Analogy — analogy only.** Think of a target-selection meeting where one researcher reviews the literature and another examines omics data. XunZi turns aspects of those two perspectives into model inputs and learns how to combine them. The analogy stops at evidence assessment: the model's confidence is not an epidemiological effect estimate, and neither a coherent explanation nor agreement between modules supplies the assumptions needed for causal identification.
- **Why it mattered.** The contribution is a concrete bridge from language-based biological hypotheses to molecular-data prediction and experimental follow-up. The authors also report that XunZi outperformed the compared methods on their benchmarks (see Results). In this page's reading, its value in this paper lies mainly in selected hypotheses that receive cellular or animal support, rather than in replacing researchers or validating every generated explanation.

## Background

Huang and colleagues frame target discovery as a problem of synthesizing fragmented literature with heterogeneous empirical data. They contrast language-based hypothesis generation with multimodal pattern learning and propose joining the two. Their left/right brain comparison motivates the design as an **author analogy**; it is not evidence that XunZi implements human brain function. The computational target is functional gene–disease relevance and a proposed mechanism, not a clinical treatment effect. (Main PDF, Introduction and Results, pp. 1–2.)

The paper discusses AI co-scientist, biomedical language models and graph-based predictors as context. Its own workflow also depends on curated databases, human correction of generated training material and researcher-run experiments. The abstract describes XunZi as integrating reasoning and data fusion "to autonomously generate de novo therapeutic target hypotheses with testable mechanisms"; that autonomy concerns hypothesis generation. Thus, “AI biologist” describes the authors' system, not an autonomous laboratory demonstrated end to end.

## Method

### Language component: XunZi-R

The authors adopt **Mistral 7B**, described as having **7.3 B** parameters, as the backbone. They continually pretrain it on **24,411,924** biomedical publications and **2,054,130** structured biological corpus entries, then instruction-tune it on **336,108** mechanistic interpretation instances. Methods specifies PubMed abstracts before 2025, together with gene annotations and ontology definitions; “publications” should not be read as millions of complete article PDFs. (Results, p. 2; Methods, "Preparation of the biomedical knowledge data" and "Implementation of the reasoning module of XunZi", pp. 10–12.)

The mechanism corpus uses DisGeNET and CTD gene–disease associations, supporting literature and GPT-4-generated explanations. The authors manually check entries and correct fabrication, factual errors, logical inconsistencies and incomplete summaries. The final corpus has **116,301** positive and **219,807** negative instances. These are training instances, not a count of unique gene–disease pairs. Unsupported associations contribute to the negative examples; they are not all experimentally established non-associations. (Methods, pp. 10–11; Extended Data Fig. 1.)

XunZi-R produces an answer about functional relevance, a proposed mechanistic interpretation and a self-assessed confidence score. Domain adaptation changes the backbone's weights: this is not merely prompting an unchanged Mistral model. The page's `supervised` classification describes the target/instruction-learning stages; the preceding continual language-model pretraining is also part of the recipe.

### Molecular component: XunZi-M

XunZi-M uses protein–protein interactions, Gene Ontology (GO) information and transcriptomic, proteomic and phosphoproteomic measurements. The reported graph contains **621,152** nodes and **6,094,282** edges; the input resources include **2,813,799** protein–protein interactions and **47,922** GO terms. These are graph/resource counts, not numbers of human participants or distinct human genes. (Results, p. 2; Methods, pp. 11–13.)

The authors construct node features from molecular measurements and semantic information, and use a two-layer GCN with normalized adjacency, self-loops and ReLU activations. Broad pan-cancer and neurodegenerative-disease training is followed by disease-specific modeling for non-small-cell lung cancer (NSCLC) and Parkinson's disease (PD), incorporating the corresponding omics features. Binary cross-entropy trains functional-relevance prediction. For a disease-specific model the paper says it "fine-tuned the pretrained graph representation on a task-specific subgraph": the final-layer node embeddings of the broadly pretrained GCN are concatenated with disease-specific omics features to train a new two-layer GCN. In this page's reading that resembles the feature-based use of pretrained representations which the [fine-tuning](../concepts/fine-tuning.md) page distinguishes from fine-tuning; the paper does not say whether the pretrained GCN weights are themselves updated. (Methods, "Implementation of XunZi-M", p. 13.)

### Combining the components

XunZi-R's self-rated confidence on a **0–10** scale is normalized to **[0, 1]** and used as a scalar feature $`s_i`$. For gene $`i`$, the last GCN representation is $`\mathbf{h}_i`$. The paper's fusion equations are:

```math
\mathbf{z}_i=[\mathbf{h}_i\parallel s_i]\in\mathbb{R}^{d+1},\qquad
\hat y_i=\mathrm{fusion\_fc}(\mathbf{z}_i)=W_f\mathbf{z}_i+b_f.
```

This is **feature concatenation followed by a linear layer**, not an average of two calibrated probabilities. The prose defines $`s_i`$ as scalar, although the following notation also prints $`s_i\in\mathbb{R}^{d}`$; the scalar description and the displayed $`d+1`$ concatenation are reported here without silently treating that dimensional inconsistency as resolved. No probability-calibration result is established by these equations. (Methods, “Development of the AI biologist, XunZi,” pp. 13–14, equations 15–16.)

### Evaluation and what it tests

Computational evaluation uses fivefold cross-validation and reciprocal testing: train with DisGeNET and test on a non-overlapping CTD subset, and vice versa. Non-overlapping associations do not by themselves establish gene-disjoint, disease-disjoint or prospectively collected test sets. BERTScore, BLEU and ROUGE compare generated mechanisms with curated reference descriptions; textual agreement is not independent experimental proof of the proposed biological mechanism. (Results, p. 2; Methods, pp. 12–13.)

For experimental follow-up, the authors screen prioritized genes with siRNA in cell models, then investigate selected targets more deeply. PD work includes MPTP and alpha-synuclein preformed-fibril (PFF) mouse models, CHK2 genetic depletion, and the CHK2 inhibitor CCT241533. These experiments test selected predictions, rather than every gene or explanation produced by the system. (Main Figs. 2–4 and Methods.)

## Results

### Predictive discrimination

The following AUC values are transcribed from the labeled fivefold-cross-validation plots; they are not independently recomputed. Each row is its own task, not a comparable clinical effect size or a pooled estimate. (Fig. 1f–g and Fig. 2a,k,m.)

| Task | XunZi | XunZi-R | XunZi-M | GPT-4o | DNN | SVM |
|---|---:|---:|---:|---:|---:|---:|
| Pan-cancer | 0.85 | 0.70 | 0.68 | 0.57 | 0.64 | 0.63 |
| Neurodegenerative diseases | 0.80 | 0.65 | 0.75 | 0.61 | 0.64 | 0.70 |
| NSCLC | 0.86 | 0.72 | 0.79 | 0.65 | 0.72 | 0.70 |
| PD genes | 0.88 | 0.70 | 0.80 | 0.61 | 0.65 | 0.71 |
| PD kinases | 0.92 | 0.65 | 0.79 | 0.52 | 0.69 | 0.70 |

These selected source plots do not supply confidence intervals for the transcribed AUC entries. No intervals, p-values or independent test-sample counts are inferred here. The molecular-data catalog's sample counts must not be substituted for evaluation-set sizes.

### Experimental support

- **NSCLC.** Of **20** prioritized genes screened in A549 cells, knockdown of **five** reduced viability: MYO1B, NAA30, BRCC3, GFPT1 and PGAM5. MYO1B follow-up found reduced AKT and ERK phosphorylation. An expression-based comparator panel of **20** previously uncharacterized GEPIA genes yielded **one** A549 hit; this was not a random-gene comparator. These findings support selected hypotheses, not every step in the generated mechanisms. (Results, pp. 5 and 7; Fig. 2b–h; Supplementary Fig. 3.)
- **PD cell screening.** Chk2, Irak4 and Stk33 knockdown attenuated cell death in the MPP+-treated N2a screen. Other predicted functional regulators had different directions of effect; functional involvement must not be equated with benefit from inhibition. The strongest subsequent animal intervention evidence centers on CHK2. (Results, p. 7; Fig. 2o and Supplementary Fig. 6h–j; Supplementary Fig. 7 for the Stk33 follow-up.)
- **Genetic CHK2 follow-up.** AAV-mediated manipulation reduced Chk2 protein by approximately **50%** in the substantia nigra, rather than producing complete knockout. In the MPTP setting, the authors report improved motor outcomes and preservation of dopaminergic markers/neurons. (Results, p. 9; Fig. 3; Supplementary Fig. 9.)
- **Pharmacological CHK2 follow-up.** Intranasal CCT241533 improved behavioral and neuronal outcomes in the reported PD mouse experiments. The study also uses the LRRK2 inhibitor DNL-201 as a comparator. The authors report that "CHK2 inhibition in the MPTP mouse model significantly suppressed LRRK2 activation, evidenced by reduced p-LRRK2/LRRK2 ratios" (Fig. 4c,e; Supplementary Fig. 11d,e), alongside CHK2–LRRK2 co-immunoprecipitation and overlapping transcriptional responses, and they call CHK2 "a putative regulator of LRRK2" whose identification by XunZi "was subsequently validated by our experiments". They leave the route open: "it is unclear whether CHK2 directly phosphorylates LRRK2, or modulates LRRK2 activity indirectly". The authors also state that CCT "did not alter behavioural performance in control mice, indicating a safe profile"; in this page's reading, unchanged control-mouse behavior is not a comprehensive drug-safety assessment. (Results, p. 9; Discussion, p. 10; Methods, p. 15, for the intranasal dosing; Fig. 4; Supplementary Figs. 10–13.)

Sample sizes vary by panel and outcome. For example, the Fig. 3 AAV groups (control + saline, control + MPTP, Chk2 knockdown + MPTP) have **9, 8, 5** mice for the pole test and **9, 9, 5** for the rotarod test. These are not one common sample size. The experimental summaries above retain the reported directions without inventing a common effect estimate, confidence interval or p-value. (Fig. 3 caption.)

### Limitations and source inconsistencies

The Reporting Summary states that no statistical method was used to pre-determine sample sizes (the authors add that their sample sizes are similar to those of previous publications), that all experiments used at least **three** independent biological repeats and are reported as reproducible, that no data were excluded, and most experiments were not randomized, although animals were randomly allocated. Investigators were not blinded to all conditions because they also performed experimental design and data collection. The mouse work uses males; human clinical efficacy is not established. (Reporting Summary, printed pp. 2 and 6; duplicate PDF blocks pp. 33–41 and 70–78.)

The authors acknowledge the limitations of unsupported negative labels, subjective curation, and "risks of overfitting and limited generalization", which they call particularly pronounced in diseases with sparse data or limited previous knowledge. Context-specific biology and further experimental validation remain important. Additional tensions in the supplied sources should remain visible:

- The abstract reports **613.6 TB**, while the body and Methods report **613.2 TB**. These are inconsistent source values, not a rounding decision made by this page.
- The overall stated scope of **21,008** human genes and **5,850** diseases differs from the mechanism corpus's **27,188** genes and **7,744** diseases. The reported scopes differ; their relationship is not fully reconciled in the paper.
- Fig. 1's schematic labels the mechanism dataset **360K**, whereas the text reports **336,108** instances. Use the text's explicit count when describing the corpus and retain the discrepancy.
- Supplementary Table S2b (MOESM4, cell A4) labels its first data row "2.4 billion Publication", whereas the text reports **24,411,924** publications. The workbook label is retained as a source inconsistency, not reconciled here.
- Exact treatment/test timelines differ between Results, Methods and Supplementary Fig. 10. This page does not choose one timeline as definitive.

## Figures

**[figure-extract-deferred]** Raster embedding is deferred. Descriptions below follow the source's figure captions; the AUC table above uses in-figure labels additionally checked against the rendered Main Figs. 1–2. Descriptions of the other plots are not interpretations of unviewed pixels. No additional image-only numerical values are claimed. The separately supplied unprocessed-blot PDF was visually inspected but is not reproduced here.

Collective attribution for these text descriptions: Huang et al. (2026), *XunZi, an AI biologist, reveals disease-modifying targets*, main article and supplementary information, DOI **10.1038/s41551-026-01769-6**.

| Figure | Caption-grounded content |
|---|---|
| Main 1 | XunZi architecture, curated disease categories, molecular-data coverage and broad-task predictive comparisons. |
| Main 2 | NSCLC and PD prediction tasks, candidate selection, cellular screening and MYO1B follow-up. |
| Main 3 | CHK2 activation and genetic-depletion experiments in PD mouse models. |
| Main 4 | CHK2 inhibitor experiments and the proposed regulatory relationship with LRRK2. |
| Extended Data 1 | Examples of errors corrected in generated mechanistic interpretations. |
| Extended Data 2 | Distribution of curated associations across disease categories. |
| Extended Data 3 | Gene–disease classification evaluations of language models. |
| Extended Data 4 | Disease-category comparisons of XunZi-R and GPT-4o. |
| Extended Data 5 | Evaluation of generated mechanistic text using NLP metrics. |
| Extended Data 6 | Collected multi-omics data coverage. |
| Extended Data 7 | Broad pan-cancer and neurodegenerative-disease AUC/AUPR evaluations. |
| Extended Data 8 | Disease-specific ROC evaluations across a group of cancer tasks. |
| Extended Data 9 | Further cancer-task ROC evaluations. |
| Extended Data 10 | Neurodegenerative-disease-specific ROC evaluations. |
| Supplementary 1 | NSCLC AUC/AUPR and reciprocal database testing. |
| Supplementary 2 | Model responses concerning EGFR and MYO1B in lung cancer. |
| Supplementary 3 | Additional cell-line experiments, including the panel (d) that the main Results identify as the GEPIA comparator set. |
| Supplementary 4 | Behavioral characterization of the two PD mouse models. |
| Supplementary 5 | Conventional omics analysis and XunZi-derived biological-process summaries. |
| Supplementary 6 | PD prediction evaluation and kinase-knockdown checks. |
| Supplementary 7 | STK33 hypotheses and cellular follow-up. |
| Supplementary 8 | CHK2/IRAK4-related protein measurements in substantia nigra and cerebellum. |
| Supplementary 9 | CHK2 knockdown and motor performance in the control setting. |
| Supplementary 10 | Treatment schedules for the two mouse models; see the timeline caveat above. |
| Supplementary 11 | Protein measurements after treatment in the MPTP model. |
| Supplementary 12 | CHK2–LRRK2 co-immunoprecipitation and overlapping transcriptional responses. |
| Supplementary 13 | Protein measurements after treatment in the PFF model. |

Supplementary Tables 1–13 and the figure-source workbooks document training/evaluation material, molecular-data sources, candidate predictions, differential-expression/enrichment outputs, reagents and source values. A generated response in a candidate table is still a model output; a reagent sequence or an experimental-selection flag is not an efficacy result. Detailed large-table coverage and source ambiguities are retained in the ingest receipt.

Two material spreadsheet ambiguities remain unresolved: Table S8b's caption identifies CCT/CHEK2, while its numerical column headers name DNL; Table S13 labels the delivered predictions a **subset**, although the main Data Availability text calls the table complete. The external full prediction dataset was not accessed. No comparator-specific result or complete-prediction coverage is inferred from these inconsistent labels.

**Source and reading scope.** This page uses the supplied main PDF, its supplementary information, the separate source-blot PDF, and all supplied spreadsheets. The PDFs' text and the nine small workbooks were read in full; both Reporting Summary blocks and the separate source blots were visually inspected. Main Figs. 1–2 were viewed, with all five AUC panels checked against the reported values in Results. The six large workbooks were completely machine-extracted and validated, with every sheet's headers and purpose reviewed through bounded ranges under the approved large-table route. Their remaining data rows were not all semantically read. No whole-table statistic, ranking or biological absence is inferred from those sampled ranges. Other plot pixels beyond extracted text remain visually unverified; the figure descriptions above follow source text. The local extraction/reading receipt records the exact coverage and hashes.


## Key innovation

The central contribution is coupling a domain-adapted language model's mechanistic proposals and confidence with omics-informed graph representations, then taking selected predictions into experiments. The empirical support is bounded by the evaluated tasks and tested targets; it does not establish that explanation fluency removes hallucination or that predictive ranking alone identifies causal therapeutic effects.

## Lineage

**Grew out of**

- Sperry, 1968, Hemisphere deconnection and unity in conscious awareness (`sperry1968hemisphere`; idea; no page here). For: XunZi, an AI biologist that integrates logical reasoning and multimodal data fusion. Kept: the idea that one half of the brain reasons step by step and the other grasps the whole, and that both work together. Changed: turned into a computer system: a language model for reasoning and a graph network for data, joined into one score. “we develop XunZi, an AI biologist inspired by the hybrid architecture of human brain, which can efficiently integrate logical reasoning from the left hemisphere with holistic thinking from the right hemisphere.” (PDF p. 2)
- Trevarthen, 1981, Hemispheric modes of consciousness in the human brain (`trevarthen1981hemispheric`; idea; no page here). For: XunZi, an AI biologist that integrates logical reasoning and multimodal data fusion. Kept: the idea that one half of the brain reasons step by step and the other grasps the whole, and that both work together. Changed: turned into a computer system: a language model for reasoning and a graph network for data, joined into one score. “we develop XunZi, an AI biologist inspired by the hybrid architecture of human brain, which can efficiently integrate logical reasoning from the left hemisphere with holistic thinking from the right hemisphere.” (PDF p. 2)
- Jiang, 2023, Mistral 7B (`jiang2023mistral`; weights; no page here). For: XunZi-R, the LLM-based reasoning module. Kept: the trained language model Mistral 7B, its architecture and its starting weights. Changed: trained further on biomedical abstracts and biological reference texts, then fine-tuned on a corpus of gene-disease explanations; its output is joined with that of a graph network. “we first selected a leading 7.3-B-parameter LLM, Mistral 7B \[27\], as the initial model. Then, continual pretraining was performed using 24,411,924 curated biomedical publications” (PDF p. 2)

**Source not named**

- XunZi-M: for the graph convolutional network, named in the introduction, the paper cites only a survey (ref. 35), not a work that introduced it.
- Joining the two modules (the language model's confidence score added to the graph network's last layer): no source is given.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: The modules of XunZi are trained with AdamW, a later version of the optimisation method Adam.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: To judge the explanations that the models write, the study compares them with reference texts checked by experts. SciBERT, a version of BERT for scientific text, turns the texts into numbers for this comparison.
- [src-cot-2022](src-cot-2022.md) (uses) Chain-of-thought prompting: XunZi trains its reasoning module on chain-of-thought examples that spell out intermediate reasoning steps. The earlier paper gives the model such examples in the prompt.
- [src-gcn-2016](src-gcn-2016.md) (uses) GCN: XunZi’s data module uses the kind of graph convolutional network described in the earlier paper. It passes information along links between proteins and along links from proteins to terms describing their functions.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (compares-with) DeepSeek-R1: DeepSeek-R1 is one of the general language models against which XunZi's reasoning module is tested. Each model had to say whether a gene plays a part in a disease and to explain how.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: XunZi's reasoning module is an existing language model that was trained further: first on biomedical publications, then fine-tuned on a hand-checked collection of explanations of how genes act in diseases.
- [instruction-tuning](../concepts/instruction-tuning.md) (applies) Instruction tuning: XunZi’s reasoning module trains on questions about whether a gene plays a part in a disease. Each question is paired with a yes-or-no answer and a step-by-step explanation.
- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (cites) Co-Scientist: XunZi’s authors cite Co-Scientist as an example of an AI system whose agents use published research to generate research proposals.
- [src-clip-2021](src-clip-2021.md) (cites) CLIP: XunZi's authors name CLIP as an example of a general model that joins different kinds of data well but is hard to interpret, because its reasoning is not visible. XunZi adds a language module that explains how a gene may act in a disease.
- [src-sora-2024](src-sora-2024.md) (cites) Sora: XunZi's authors name Sora as an example of a general model that joins different kinds of data well but is hard to interpret, because its reasoning is not visible. XunZi adds a language module that explains how a gene may act in a disease.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: XunZi represents each node in its graph as a list of numbers. An analysis of the learned gene representations found that known regulators of non-small-cell lung cancer clustered together.

## Common confusions

- **Mechanistic explanation versus established mechanism.** Generated gene/pathway narratives are hypotheses; experiments support only the portions they actually test.
- **Self-rated confidence versus calibrated probability.** XunZi-R's rating enters the fusion model as a feature. A high score is not a validated probability of successful intervention.
- **Gene relevance versus treatment direction.** A gene may be functionally involved while its inhibition worsens the modeled phenotype.
- **Benchmark discrimination versus clinical benefit.** AUC concerns ranking against the task's labels. Cell viability, mouse motor tests and human treatment efficacy are different outcomes.
- **Training instances versus unique associations or participants.** The mechanism corpus, omics catalog and gene–disease evaluation sets count different things; their counts cannot be exchanged or summed as independent participants.
- **Training versus prompting.** Both of XunZi-R's training stages update the model's weights. The trained model's later self-confidence prompt is an inference-time instruction ([prompting](../concepts/prompting.md)), which updates none.
- **Continual pretraining versus fine-tuning.** The paper builds XunZi-R through "continual pretraining using domain-specific biomedical knowledge, followed by instruction fine-tuning with our CoT-style mechanistic corpus". The first stage continues language-model pretraining on biomedical text, which is the pretraining side of the line the [fine-tuning](../concepts/fine-tuning.md) page draws; only the second, supervised stage is fine-tuning ([fine-tuning](../concepts/fine-tuning.md), [instruction-tuning](../concepts/instruction-tuning.md)).
- **Chain-of-thought training data versus chain-of-thought prompting.** The [src-cot-2022](src-cot-2022.md) page describes chain of thought as a prompting method that updates no weights. XunZi uses chain-of-thought-formatted mechanistic explanations as supervised fine-tuning targets, which do change the weights, and separately uses "CoT prompting" at inference.

## Glossary terms

- **GCN:** graph convolutional network; here, a model that propagates features through molecular relationships to predict gene relevance.
- **Multi-omics:** the transcriptomic, proteomic and phosphoproteomic measurements combined in this study.
- **CoT:** chain of thought. Here it names mainly the format of the supervised training corpus (a "CoT-style mechanistic corpus"), and the paper also uses CoT prompting at inference; this differs from the prompting-only sense of [src-cot-2022](src-cot-2022.md). Neither sense guarantees causal validity.
- **NSCLC:** non-small-cell lung cancer, one disease-specific application in the paper.
- **PD:** Parkinson's disease, studied computationally and through cellular and mouse models here.
- **PFF:** preformed fibril; alpha-synuclein PFFs are used in one of the mouse models.
- **AUC:** area under the receiver operating characteristic curve, reported for the gene-relevance classification tasks.
- **CCT:** CCT241533, the CHK2 inhibitor tested in the paper's preclinical experiments.

## Quotes

> “We adopted Mistral-7B as the backbone model.”

— Methods, PDF p. 11, model-development paragraph.

> “This confidence level was then normalized to the range [0, 1] and treated as a scalar feature”

— Methods, PDF p. 13, “Development of the AI biologist, XunZi”; excerpt ending before the gene-specific symbol.

## Open Questions

- How reliably do the curated negative labels distinguish absence of evidence from genuine lack of functional involvement?
- How well would prioritization generalize to prospectively tested associations, rare diseases and biological contexts poorly represented in training?
- Does CHK2 directly phosphorylate LRRK2, or is the observed relationship indirect?
- Which preclinical effects translate to human disease, with what intervention-specific benefit and safety profile?
- How should the source's data-volume, corpus-scope, notation and treatment-timeline inconsistencies be reconciled against author clarification or a definitive source revision?
- The authors propose richer temporal/spatial and other data, as well as robotic experimental integration, as future directions. These should not be read as capabilities demonstrated by the present system.
