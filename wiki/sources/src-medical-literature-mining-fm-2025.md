---
title: "A foundation model for human-AI collaboration in medical literature mining"
type: source
tags: [LLM, NLP, instruction-tuning, literature-mining, systematic-review, human-AI-collaboration]
created: 2026-11-07
last_updated: 2026-12-24
status: cross-verified
sources: [wang2025literaturemining]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 4abb1048 + Claude Step-6 FIX-1 to FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-12-09-0902-src-medical-literature-mining-fm-2025-r4.md
cross_model_verified_on: 2026-12-09
citation_key: wang2025literaturemining
doi: 10.1038/s41467-025-62058-5
url: https://www.nature.com/articles/s41467-025-62058-5
year: 2025
category: health-bio
architecture_family: transformer
paradigm: supervised
key_innovation: "LEADS combines linked review, publication and trial-registry data with synthetic instruction generation to fine-tune one model for six medical literature-mining tasks and evaluate its use alongside experts."
lineage: [jiang2023mistral]
task: medical-literature-mining
venue: "Nature Communications 16:8361"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A foundation model for human-AI collaboration in medical literature mining (2025)

## TL;DR

LEADS is a Mistral-based language model instruction-tuned for literature search, citation screening and structured data extraction. Wang et al. report that LEADS “demonstrates consistent improvements over four cutting-edge large language models (LLMs) on six literature mining tasks” and “yields all-around superiority over cutting-edge generic LLMs like GPT-4o across all target tasks”, while describing its screening performance as “comparable to GPT-4o”; they also report expert-assistance results from small pilot studies. This page's own reading is narrower: the paper's own figures and Source Data contain comparisons where a baseline scores higher (see Results and Open Questions). It is an assistant for parts of a review workflow; neither benchmark recall nor a plausible extraction establishes a complete, error-free systematic review. [Main pp. 1–2, 5, 9–13.]

This page uses the 2025 journal version, its scientific Supplementary information and supplied Source Data. Several numerical and design statements disagree within these sources; the differences are retained below rather than resolved by inference.

## 🎓 For the newcomer

- **Intuition.** A review requires different kinds of work: translating a question into a database query, checking eligibility, and finding particular values in papers. LEADS learns examples of each job in a common instruction/input/output format, then supplies outputs that an expert can inspect. Its screening output includes decisions and rationales for individual eligibility criteria, rather than just an unexplained final ranking. [Main pp. 2, 10–12; Extended Figs. 12–17.]
- **Prerequisites.** [Language models](../concepts/language-model.md), [fine-tuning](../concepts/fine-tuning.md), [instruction tuning](../concepts/instruction-tuning.md) and [in-context learning](../concepts/in-context-learning.md). Here, instruction tuning changes model weights; supplying a research question and document at use time is the task interface. PICO means population, intervention, comparison and outcome. [Main pp. 2, 10–13.]
- **Analogy — not an identity.** Think of training a research assistant using worked review forms, then asking them to prepare a screening worksheet or draft extraction table for your checking. This illustrates the paper's division between model preparation and expert review; it does not imply that synthetic examples have the reliability of independently adjudicated human labels. [Derived teaching analogy; Main pp. 9–12.]
- **Why it mattered.** The paper joins a large task-specific instruction dataset with evaluation of expert use. Its contribution is the medical literature-mining data/training/workflow combination, rather than a newly invented Transformer architecture or evidence that humans can safely be removed from the process. [Main pp. 2, 9–12.]

## Background

The authors distinguish task-specific literature-mining models from general LLMs prompted for review work. They describe their earlier TrialMind work as prompting general models and providing a platform for interaction, then motivate domain-specific fine-tuning and broader evaluation. Their proposed route is to create instruction data from links between systematic reviews, included publications and clinical trial records. [Main p. 2.]

The reported collection contains **21,335 systematic reviews**, **453,625 publication citations**, and **27,015 trial records** linked through **8485 reviews**. These are source-collection counts, not the number of participants in the pilot user studies or a count of independently adjudicated training answers. The reported LEADSInstruct total is **633,759 instruction data points**. [Main pp. 1–2, 10–11.]

## Method

### Tasks and evidence construction

The six tasks are search query generation, study eligibility assessment, study characteristic extraction, arm design extraction, participant statistics extraction and trial result extraction. Search operates on a review question expressed through PICO; screening operates on criteria and candidate citations; extraction operates on target fields and study content. The review PICO elements used as input for search query generation and eligibility assessment were extracted from the reviews’ abstracts by GPT-4o. [Main pp. 2, 10; Extended Figs. 7–17.]

For search/screening data, the starting point is the **MS2** dataset's links between reviews and included studies. PubMed metadata/abstracts and explicit NCT identifiers supply further links to ClinicalTrials.gov. The authors remove duplicate and incomplete records and reviews without citations. For extraction, they identify **8674** linked publications with available full text and trial-registry results. This construction assumes that a linked publication contains the corresponding registry information; linkage alone does not establish that every value and time point agrees across the two documents. [Main pp. 10–12.]

The training targets combine mined structured information with GPT-generated material:

- **Search queries.** Main p. 11 says GPT-4o extracts population and intervention terms from included studies; the cited Extended Fig. 21 prompt is titled for GPT-4 (see Open Questions). Terms within a study are combined with AND, study-specific sets are combined with OR, and the population/intervention queries are combined with AND. Generated queries are executed; those with recall below **0.2** are filtered. The surviving synthetic target queries have reported average recall **0.82**. This is an instruction-data construction result, not LEADS's held-out search performance. At evaluation time, LEADS receives the review PICO, not the included-study term sets used to construct its training targets. [Main p. 11, Eqs. 1–2; Extended Figs. 12, 21.]
- **Eligibility.** Included-study membership provides an overall reference label. Main p. 11 says GPT-4o generates criterion-level decisions and rationales, including for retrieved studies outside the review; the same paragraph also names GPT-4, and the cited Extended Fig. 22 prompt is titled for GPT-4 (see Open Questions). The training procedure filters eligible-labelled examples whose generated overall score is negative. The synthetic rationales are training outputs, rather than independently established clinical reasoning traces. [Main p. 11; Extended Fig. 22.]
- **Extraction.** Structured trial-registry fields supply reference outputs for linked publication content. The tasks distinguish study-level fields, intervention arms, cohort statistics and outcome results. The supplied prompts specify the target fields, group definitions, units and requested structured output. [Main pp. 10, 12; Extended Figs. 8–11, 14–17.]

### Model and screening score

The model is fine-tuned from **Mistral-7B-Instruct-v0.3**. The authors report **one epoch**, **batch size 5**, AdamW, peak learning rate **1 × 10−6**, **10%** warm-up, and maximum sequence length **30,000 tokens**. Training uses **5 Nvidia A100 80G GPUs** for approximately **2.5 days**. `supervised` here denotes fitting the instruction/input/output pairs; the label does not certify that all outputs were human-written. [Main pp. 11–12.]

For each eligibility criterion, the output is `YES`, `PARTIAL`, `UNCERTAIN` or `NO`, scored **1**, **0.5**, **0** or **−1**, respectively. The overall eligibility score is the arithmetic mean of the criterion scores (Main p. 11, Eq. 3). It is a ranking score, not a calibrated probability of eligibility. Extended Fig. 13 instructs the model to use `UNCERTAIN` when the supplied paper cannot support a definite decision.

### Evaluation design and limits

The publication-review split for screening is **6:2:2**, with **12,801 training**, **4217 development** and **4217 test reviews**. The automated screening comparison samples **200** test reviews, each with **2000** candidate citations. Recall@K measures recovery of the reference studies in a shortlist; the source gives conflicting search-specific cutoffs, recorded in Open Questions. LEADS+ensemble generates **ten** queries and combines/deduplicates their results, so its expanded retrieval strategy must be distinguished from a single pass. [Main pp. 2–5, 11–13.]

Extraction evaluation uses exact matching for numerical fields. Text fields use embedding similarity, with values exceeding **0.75** counted as correct. Manual evaluation samples **75 studies per extraction task**, **300 cases per model prediction**, with the same selected studies across models. Automatic text similarity, exact numerical matching and manual assessment are different outcomes and should not be pooled into one accuracy claim. [Main p. 13.]

In the screening pilot, participants select up to **10** studies from **30** candidates for each assigned review topic, with half of their topics using AI assistance. The extraction pilot uses **90** clinical trial studies and four tasks, reported as **360 tasks**, with two medical researchers and **180** tasks per arm for each participant. Participant totals and allocation descriptions require reconciliation before treating these studies as a single, fully specified randomised design. [Main pp. 6, 8–9, 13.]

## Results

### Automated search and screening

The following values retain the reported scales; the search rows use the numerical Recall scale in Fig. 2c, while the screening row uses the Recall@50 scale in Source Data Fig. 3b.

| Evaluation | LEADS | Comparator | Source |
|---|---:|---:|---|
| Publication search, single pass | 24.68 | 20.92, Haiku-3 with ICL (see Open Questions) | Main pp. 3–5; Source Data `Fig. 2c!C15` / `C12` |
| Trial search, single pass | 32.11 | 24.68, Haiku-3 with ICL (see Open Questions) | Main pp. 3–5; Source Data `Fig. 2c!E15` / `E12` |
| Screening Recall@50 | 82 | 81.2, GPT-4o | Source Data `Fig. 3b!F7` / `F5` |

In the comparator column, “ICL” is the paper's label for one of four baseline prompt arms: zero-shot; few-shot, “which provided example search queries as guidance”; “in-context learning (ICL), incorporating detailed expert-like guidance for query formulation”; and ICL combined with few-shot. The best baseline here was therefore the detailed-instruction arm without example queries. This label is narrower than the vault's [in-context-learning](../concepts/in-context-learning.md), under which zero-shot and few-shot [prompting](../concepts/prompting.md) also count as in-context learning; the paper itself uses “in-context learning (ICL)” in that broader sense when it introduces prompting, and reports that “adding examples to the prompts offered little to no benefit for most cases”. [Main pp. 2, 5; Extended Fig. 18; Source Data `Fig. 2c!B2:B15`.] These are evaluation-specific comparisons. Source Data Fig. 2d contains topic rows where single-pass LEADS publication-search recall is lower than GPT-4o; an overall advantage is not an advantage on every topic. Source Data Fig. 3b also reports Recall@100 **88.9** for LEADS and **90.2** for GPT-4o. A high shortlist recall does not guarantee that no eligible study will be missed.

Extended Figs. 1–2 provide an additional **31-review** pseudo-prospective evaluation. Extended Fig. 2 reports average screening Recall@50 **0.85** for LEADS and **0.86** for GPT-4o. Extended Fig. 1 has Deep Research entries only for a subset of the review rows. Its displayed average difference **0.30** is a difference from the best available baseline for each row, not a complete head-to-head Deep Research comparison over all reviews. The exact publication-date boundary remains unclear from the wording. [SI PDF pp. 1–2, printed pp. 27–28.]

### Extraction: keep text, numbers and assessment routes separate

Selected automatic results below use Fig. 4a and its Source Data. The study-characteristics value is explicitly disputed by the accompanying Results prose.

| Automatic extraction accuracy | LEADS | GPT-4o | Qualification |
|---|---:|---:|---|
| Study characteristics, text | 0.58 | 0.55 | Fig. 4a / Source Data `Fig. 4a!B2:B3`; main p. 5 instead states 0.68 for LEADS |
| Arm design, text | 0.53 | 0.45 | Source Data `Fig. 4a!C2:C3` |
| Participant statistics, text | 0.94 | 0.55 | Source Data `Fig. 4a!D2:D3` |
| Participant statistics, numerical | 0.33 | 0.2 | Source Data `Fig. 4a!E2:E3` |
| Trial results, text | 0.78 | 0.45 | Source Data `Fig. 4a!F2:F3` |
| Trial results, numerical | 0.16 | 0.21 | Source Data `Fig. 4a!G2:G3`; LEADS is lower on this metric |

Manual evaluation gives different results: for example, study-characteristic accuracy is **66.2** for LEADS versus **59.7** for GPT-4o, while numerical trial-result accuracy is **56.7** versus **55.7**. These are the numerical scales printed in Fig. 4b and Source Data `Fig. 4b!B2:C2` / `B7:C7`, rather than the automatic evaluation above. They do not establish that arbitrary clinical numbers can be extracted without checking. [Main pp. 5–7.]

### Expert-assistance pilots

| Pilot outcome | Expert+AI | Expert-only | Source |
|---|---:|---:|---|
| Screening Recall@10 | 0.81 | 0.78 | Main pp. 8–9, Fig. 5d; Source Data `Fig. 5d!B2:B3` |
| Screening time per study, seconds (Fig. 5d) | 72.1 | 91.1 | Main p. 8, Fig. 5d; Source Data `Fig. 5d!C2:C3`; differs from main-text times |
| Extraction accuracy | 0.85 | 0.80 | Main p. 9; Source Data `Fig. 5g!B2:B3` stores 0.85 / 0.8 |
| Extraction time, seconds | 83.3 | 113.9 | Main p. 9; Source Data `Fig. 5g!C2:C3` |

The authors report **20.8%** screening time savings and **26.9%** extraction time savings. The screening paragraph instead gives **449 s** with AI versus **580 s** without; these times differ from the per-study times printed in Fig. 5d and stored in its Source Data, and they do not straightforwardly reconcile with the reported percentage. This page preserves all three representations and does not substitute a recalculated estimate. The extraction times and reported percentage are retained as published. [Main pp. 1, 8–10.]

Fig. 5d and 5g report two-sided Mann–Whitney U tests: the time comparisons have p = 4.24e-04 (screening) and p = 1.81e-12 (extraction), whereas the quality comparisons are marked “ns”, with Recall@10 0.81 versus 0.78 (p = 0.418, n = 4500) and accuracy 0.85 versus 0.80 (p = 0.091, n = 720). The pilots therefore show time savings without a detectable difference in screening recall or extraction accuracy; the authors’ text nonetheless describes quality gains (see Open Questions). [Main pp. 8–9, Fig. 5d, 5g.] The assistance findings concern bounded pilot tasks, not end-to-end review completion or downstream patient outcomes. Participants still verified and corrected extraction outputs. The paper itself calls for larger participant samples, screening scenarios beyond the pilot's **30** candidates, better workflow integration, attention to data bias/outdated information/errors, and coverage of tasks such as study-quality assessment and evidence uncertainty. It also notes local deployment requirements of **20 GB plus GPU memory**. [Main pp. 9–10.]

### Source Data coverage

The complete values-only workbook was read: **13,301 cells**, **19 sheets**, with no uncached formula cells reported by the guarded extractor. The separate Fig. 1e CSV contains **1,142,253 data records plus a header**, describing token lengths by task and Input/Output type. Under the owner's exact-file ruling, that CSV received complete byte/record-structure validation and every-field/range inspection, but **not individual semantic review of every record**. No new scientific estimate or replication claim is derived from those structural checks. Supplied-byte publisher provenance has not been independently established. The full main article and SI were read; source discrepancies remain open.

## Figures

[figure-extract-deferred] Raster extraction is deliberately deferred; no image assets or `figures_manifest` are claimed. The summaries below are derived from figure captions and, where relevant, in-figure labels in the guarded source text. They are not descriptions of exported figure captures. Main PDF pages 1, 7, 9 and 11 were additionally viewed for identifiers, selected numerical labels, prose and equations.

Collective attribution: Wang et al. (2025), *A foundation model for human-AI collaboration in medical literature mining*, main Figs. 1–5 and Extended Figs. 1–22, DOI: 10.1038/s41467-025-62058-5.

- **Fig. 1** — linked source collection, instruction-data construction, topic/token-length distributions, multi-task model evaluation and expert-study setup. The distribution labels should be checked against the supplied workbook before copying a panel-specific count. [Main p. 3.]
- **Fig. 2** — search-query workflow, topic distribution, model/prompt comparisons, query ensembles and performance by number of target studies. [Main p. 4.]
- **Fig. 3** — screening Recall@K, topic-specific comparisons, target-study groups and criterion-level eligibility/ranking workflow. [Main p. 6.]
- **Fig. 4** — automatic and manual extraction evaluations, input-length/accuracy relationships and extraction workflow. The 0.58/0.68 source discrepancy is not resolved here. [Main p. 7.]
- **Fig. 5** — expert-only versus expert+AI study setup, participant/citation distributions and aggregate/stratified quality and timing comparisons. [Main pp. 8–9.]
- **Extended Figs. 1–3** — Fig. 1 gives pseudo-prospective search results; Fig. 2 gives pseudo-prospective screening results; Fig. 3 gives topic-wise screening precision. [SI PDF pp. 1–3.]
- **Extended Fig. 4** — expert selection distributions across AI scores and confusion matrices restricted to designated extreme score groups; this is not a confusion matrix for every candidate at every possible threshold. [SI PDF p. 4.]
- **Extended Figs. 5–7** — Fig. 5 shows screening forms and AI reference assessments; Fig. 6 shows extraction forms and AI reference outputs; Fig. 7 maps LEADS's intended role to review-workflow stages. [SI PDF pp. 5–7.]
- **Extended Figs. 8–11** — example input/output pairs for study characteristics (8), arm design (9), participant statistics (10) and trial results (11). These are examples, not independent guarantees that the illustrated outputs match every detail of the underlying study. [SI PDF pp. 8–11.]
- **Extended Figs. 12–17** — prompts for query generation (12), eligibility decisions with insufficient-information instructions (13), study characteristics (14), arm design (15), participant statistics (16) and trial results (17). Extraction prompts specify the requested fields/groups. [SI PDF pp. 12–17.]
- **Extended Figs. 18–20** — baseline search-query prompting variants (18), simple screening scoring (19) and two-stage screening criteria generation/scoring (20). [SI PDF pp. 18–20.]
- **Extended Figs. 21–22** — GPT-based term extraction (21) and eligibility-rationale generation conditioned on supplied review-membership information (22), used for data construction. [SI PDF pp. 21–22.]

## Key innovation

The main idea is to turn existing review–publication–registry links into reusable instruction data, combining structured reference information with filtered synthetic queries and criterion-level rationales. A comparatively small, fine-tuned model can then serve several related review tasks through flexible instructions. The accompanying expert pilots examine assistance rather than equating stand-alone benchmark performance with usefulness to a reviewer. [Main pp. 2, 9–13.]

## Lineage

**Grew out of**

- Jiang, 2023, Mistral 7B (`jiang2023mistral`; weights; no page here). For: LEADS, a foundation model for medical literature mining. Kept: the trained language model with its architecture and weights. Changed: further trained on instruction data for searching, screening and extracting medical studies. “LEADS was built upon the Mistral-7B-Instruct-v0.3 model \[44\], chosen for its inherently long context window. We fine-tuned this base model on the LEADSInstruct dataset, resulting in the LEADS model.” (PDF p. 12)

**Undecided**

- DeYoung, 2021, MS2: Multi-document summarization of medical studies. For: The paper says that it began with the list of systematic reviews in MS2, which links each review to its included studies, and calls this dataset an ideal foundation for its instruction data on literature search and screening. Against: The paper describes MS2 as the source from which the list of reviews was obtained, and does not say that it extends or rebuilds that dataset or adopts its task of summarising several documents.

**Line of research**

- fine-tuned medical language models as the reason to train a specialised model: BioGPT (Luo 2022), health-system-scale language models (Jiang 2023), ClinicalBench (Chen 2024); given as motive, not as source.

**Source not named**

- the iterative pipeline that builds search queries from the included studies: no source given beyond the authors' own earlier observation.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: LEADS is fine-tuned on literature-mining tasks with AdamW, a later version of the optimisation method Adam.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: The training of LEADS uses the second version of FlashAttention, together with another technique, to run faster and need less memory.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: The general models with which LEADS is compared in literature search are guided by in-context learning and by a few examples in the prompt. GPT-3 studied this way of working, in which a model gets its task only as text and is not trained further.
- [src-llama-2023](src-llama-2023.md) (compares-with) LLaMA: Llama 3, a later version of LLaMA, is one of the general language models with which LEADS is compared in extracting data from study reports; LEADS does better.
- [src-llm-assisted-sr-llm-clinical-2026](src-llm-assisted-sr-llm-clinical-2026.md) (contrasts-with) LLM-assisted systematic review of LLMs in clinical medicine: LEADS is trained for systematic-review tasks. The later review gives a language model written instructions to screen studies and extract data from abstracts.
- [in-context-learning](../concepts/in-context-learning.md) (contrasts-with) In-context learning: In-context learning adapts a language model through guidance in the prompt, whereas LEADS is trained further on examples of its tasks. In the literature search test, general models that are given such prompts serve as the comparison.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: LEADS is a general language model fine-tuned for medical literature work. The authors argue that general models that are only given prompts may fall short of such specially trained ones.
- [instruction-tuning](../concepts/instruction-tuning.md) (applies) Instruction tuning: LEADS is made by instruction tuning: a general language model is trained further on pairs of a written request and the expected answer, here for searching, screening and extracting data from medical studies.
- [src-decide-ai-2022](src-decide-ai-2022.md) (related) DECIDE-AI: Both concern early tests of people working with an AI tool. DECIDE-AI says what reports on such tests should contain when the tool supports clinical decisions; LEADS, a tool for literature work, was tried by clinicians in a pilot study.

## Common confusions

- **Instruction tuning versus prompting.** LEADS is trained on paired examples; at inference, both LEADS and baselines receive prompts. A shared prompt does not mean a shared training history. In-context learning is a way of prompting, so when the Fig. 4d caption says LEADS performs the four extraction tasks "via in-context learning", it describes how LEADS is used: LEADS processes study documents "based on the definition of the target field and cohorts". The caption says nothing about how LEADS was trained. The caption uses the term in this broad sense, not as the paper's narrower "ICL" prompt arm described under Results: the Methods state that "we applied in-context learning (ICL) and few-shot prompting for study search but not for study screening or data extraction". [Main p. 7, Fig. 4d; Main pp. 11–13; [instruction-tuning](../concepts/instruction-tuning.md), [in-context-learning](../concepts/in-context-learning.md).]
- **Recall versus precision or completeness.** Recovering reference studies near the top of a ranking does not establish that every relevant study has been found, or that all returned studies are relevant. The paper also notes that original reviews are not exhaustive. [Main p. 5; Extended Fig. 3.]
- **Eligibility score versus probability.** Averaging the criterion scores (one score of 1, 0.5, 0 or −1 per eligibility criterion) produces a ranking score; the paper does not establish probability calibration for that score. [Main p. 11, Eq. 3.]
- **Text accuracy versus numerical accuracy.** Semantic matching can accept similar text; exact matching asks a different question about numerical fields. The reported numerical trial-result comparison is a counterexample to a blanket claim of superiority on every metric. [Main pp. 7, 13.]
- **Explanation versus verified reasoning.** The rationale is generated output for expert inspection. In the training-data prompt, overall membership is supplied to the generator; this is different from an independent adjudication of eligibility. [Main p. 11; Extended Figs. 13, 22.]
- **Expert assistance versus autonomous review.** The pilots include human selection, verification and correction. The authors require expert oversight and identify important review tasks still needing work. [Main pp. 9–10.]

## Glossary terms

- **LEADSInstruct** — the paper's instruction/input/output dataset for the six literature-mining tasks. [Main pp. 2, 10–12.]
- **PICO** — population, intervention, comparison and outcome, used to formulate the review question and criteria. [Main pp. 10–11.]
- **Criterion-level eligibility assessment** — separate decisions and rationales for the individual selection criteria. [Main p. 11.]
- **Recall@K** — proportion of reference studies recovered within a K-entry shortlist; the source-specific search cutoff discrepancy remains open. [Main pp. 5, 12–13.]
- **LEADS+ensemble** — combining and deduplicating results from ten generated queries. [Main p. 11.]
- **Exact match / soft match** — the distinct numerical/textual comparison rules in automated extraction evaluation. [Main p. 13.]

## Quotes

> “Rigorous expert oversight is essential to ensure accuracy and to prevent biased or erroneous outputs.”

— Main p. 10, Discussion, final limitation paragraph.

## Open Questions

- **Published-value discrepancies.** Main p. 5 reports study-characteristic automatic accuracy 0.68, while Fig. 4a and Source Data `Fig. 4a!B2` give 0.58. Main p. 9 states that LEADS “achieves Recall@100 over 90%”, whereas Fig. 3b (main p. 6) gives 88.9 for LEADS (90.2 for GPT-4o). Main p. 9's screening times 580 s / 449 s differ from the per-study times 91.1 / 72.1 printed in Fig. 5d (main p. 8) and stored in Source Data `Fig. 5d!C3:C2`; the reported 20.8% does not straightforwardly reconcile with the main-text times. Main p. 11 names GPT-4o as the generator of the synthetic search-query terms and eligibility rationales, but the same paragraph says “We provided GPT-4 with each study’s PICO elements as criteria” and “GPT-4 then generated an eligibility analysis”, and Extended Figs. 21–22 are titled “Prompt for GPT-4 Term Extraction” and “Prompt for GPT-4 Study Eligibility Analysis”; which model was used is not resolved here. The Haiku comparator is named Haiku-3 on main pp. 2 and 12 (ref. 47, “Claude 3 Haiku”), whereas Methods p. 12 names “Claude-3.5-Haiku” for the search and screening comparisons; which version was run is not resolved here. Main pp. 9–10 describe quality gains (“LEADS’s support significantly enhances the study screening process”; “a Recall improvement of 5.2%”; “LEADS significantly enhances data extraction efficiency and accuracy”), whereas Fig. 5d and 5g mark the recall and accuracy comparisons “ns” (p = 0.418 and p = 0.091). No corrected value or common aggregation unit is inferred here.
- **Search cutoff and date boundary.** Main p. 5 describes K as the number of target studies; Methods p. 12 specifies recall@3000; Extended Fig. 1 specifies Recall@2000. The pseudo-prospective set is described as published “after 2025” in a 2025 paper. Exact cutoff/date definitions and comparability require clarification; the raw Source Data have not been treated as an independent resolution.
- **Pilot denominators and allocation.** The abstract reports 16 clinicians/researchers and main p. 2 describes fourteen clinicians plus two researchers, while pp. 8–10 and 13 describe 15 clinicians plus a two-researcher extraction study. Some textual role/specialty subtotals differ from those totals; Source Data Fig. 5b has its own counts. Results (pp. 6, 9) describe arm assignment using randomisation language, but Statistics & reproducibility says experiments were not randomised and investigators were not blinded. These statements are retained as unresolved design/reporting limitations.
- **Topic and header consistency.** Main p. 5's broad publication-search superiority wording does not hold for every row in Source Data Fig. 2d. Source Data Fig. 2e's publication-column headers assign some values differently from the corresponding main-text examples. Panel-specific numbers should not be reused until labels, units and aggregation are reconciled. This page retains only comparisons with explicit locations and qualifications.
- **Generalisability and reference quality.** How would performance change for review types outside the linked clinical-trial literature, larger real screening sets, errors or disagreement in registry–publication pairs, and review tasks beyond the six evaluated? The paper identifies related limitations; no new experiment or replication is claimed here. [Main pp. 10–13.]
- **Deferred verification.** Full CSV record-by-record semantic reading and raster figure extraction were not performed; the limited CSV coverage is explicitly owner-authorised.
