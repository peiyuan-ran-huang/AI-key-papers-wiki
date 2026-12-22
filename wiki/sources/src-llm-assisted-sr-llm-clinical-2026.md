---
title: "LLM-assisted systematic review of large language models in clinical medicine"
type: source
tags: [health-bio, LLM, systematic-review, clinical-evaluation, evidence-tiering, screening]
created: 2026-11-07
last_updated: 2026-12-08
status: cross-verified
sources: [chen2026llmassistedreview]
audit_scope: facts-and-teaching
audited_on: 2026-12-08
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-08
citation_key: chen2026llmassistedreview
doi: "10.1038/s41591-026-04229-5"
url: "https://www.nature.com/articles/s41591-026-04229-5"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "An LLM-assisted review combines human-validated screening and evidence tiering with misclassification-adjusted estimates to map the clinical LLM evidence base."
lineage: []
task: clinical-llm-evidence-mapping
venue: "Nature Medicine 32(3), 1152–1159; published online 3 March 2026"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLM-assisted systematic review of large language models in clinical medicine (2026)

**Source and scope.** Sully F. Chen and colleagues report an evidence-mapping systematic review, rather than a new model architecture, training method or pooled treatment-effect analysis. The review contribution is therefore classified as `architecture_family: other` and `paradigm: other`. The supplied article's first page and the [PubMed record](https://pubmed.ncbi.nlm.nih.gov/41776077/) agree on the title, first author, DOI and online publication date. Article-page locators below refer to pp. 1152–1159; Methods and extended data are unpaginated additions in the supplied PDF.

**Source coverage.** The main PDF, Supplementary Information and supplied data/code directory were read through their guarded routes. The main/SI extracted text, both notebook extracts, prompts, helper classifications and small static files were read completely. Large CSV/JSONL files and the HTML's embedded records received complete byte/structural validation plus per-file field and first/last-record inspection under the exact-source ruling in ADR 0029; their record interiors were not individually semantically checked. Scientific aggregates below are the paper's reported results, not a rerun of the supplied analysis. Notebooks and web scripts were never executed. Publisher provenance of the supplied supplementary byte set has not been independently established. Literal `NaN` in two JSONL files remains an uninterpreted source token, never an assumed missing value or a numerical input.

## TL;DR

Chen et al. use GPT-5 to screen, classify and extract information from clinical LLM studies, with human validation of screening and evidence-tier assignment. The review includes **4,609 studies**; its Bayesian adjustment estimates **1,048 Tier S/I studies** using real clinical data, while manual review confirms **19 Tier S randomized trials**. The central lesson is to distinguish exam or simulation performance from evidence about deployed clinical care, while retaining uncertainty from automated review itself (pp. 1152–1154; Methods).

## 🎓 For the newcomer

- **Intuition.** A model can answer an exam question correctly without showing that it improves care. This review first asks what kind of evaluation each study performed, then maps the literature within those categories. It also measures disagreement between automated and human review rather than treating every model label as correct.
- **Prerequisites.** [In-context learning](../concepts/in-context-learning.md) is one of the capabilities the paper's introduction names, in which models “adapt to new tasks by leveraging examples or information provided within the prompt”; contrasting it with training a model is the linked concept page's framing, not the introduction's. Clinical evidence tiering is a forward reference, defined here by the authors' S/I/II/III scheme. A study's evaluation setting, the quality of its reporting and its risk of bias are separate questions.
- **Analogy — explicitly an analogy.** Imagine an epidemiological literature map in which an automated reviewer applies an eligibility rule and labels study designs. A human-labelled subset helps estimate classification error; the raw machine counts and the adjusted population estimates answer different questions. This analogy describes the review workflow. It does not establish a causal effect of LLM use on patients or make every human consensus label infallible.
- **Why it mattered.** The paper connects the scale of clinical LLM publishing with the realism of its evaluations. Its practical contribution is an evidence-tiered map and a transparent browsing resource, alongside a warning that the volume of papers exceeds the amount of prospective, patient-centred evidence (Introduction; Discussion).

## Background

The authors contrast rapid growth in medical LLM studies with uncertainty about real-world clinical impact. Exam-style benchmarks can test knowledge retrieval and synthesis, while retrospective analyses, simulated encounters and live interventions ask different questions. Earlier reviews also face a curation workload that grows with the literature (pp. 1152–1153).

The review aims to estimate the number and evidence tiers of clinical LLM studies, describe tasks and specialties, identify methodological gaps, and guide future clinical research. It uses an LLM as a review tool and evaluates studies of LLMs; those are distinct roles (p. 1153).

## Method

### Search and eligibility

The search covered **1 January 2022 to 6 September 2025** in PubMed, Embase and Scopus. The paper supplies database-specific query strings and deduplicates by DOI and exact title. Eligibility requires original evaluations of LLMs on clinical tasks; use of an LLM solely for a nonclinical activity such as abstract screening is excluded. Methods list articles, conference papers, preprints and letters among the searched original-research forms, so the abstract's description of the corpus as peer-reviewed should not be taken as verification of every included record's publication status (Methods, Search strategy and study selection).

GPT-5 with reasoning effort set to **high** performs inclusion/exclusion screening, evidence-tier assignment and structured extraction from titles and abstracts. The extracted fields include models, specialties, tasks, human evaluators, sample size, datasets and whether the reported model outperformed a human comparator. The authors manually curate category lists, then use GPT-5 with **minimal** reasoning effort to classify free-form extracted metadata into them (Methods, Automated screening, Automated tiering and Data extraction).

### The evidence tiers

| Tier | Published Methods definition | Interpretation boundary |
|---|---|---|
| S | Prospective evaluation of a deployed system in a live clinical environment, randomized and controlled, blinded if applicable, using real patient data and a clinically relevant task | The authors' strongest intervention-evidence category; a positive effect is not part of eligibility for the tier. |
| I | Retrospective or prospective evaluation on real, never-before-seen clinical data | Live deployment and evaluator blinding are not required. |
| II | Simulated clinical situations, open-ended free-response questions and subjective patient ratings, using data not taken directly from a real clinical setting | Clinical resemblance does not establish performance in an actual clinical setting. |
| III | Board or multiple-choice exams, or cases/vignettes with a clear-cut answer | Mainly tests clinical knowledge retrieval and synthesis. |

These are the paper's definitions, not a substitute for a study-specific risk-of-bias assessment. The supplied tiering prompt contains broader prospective-cohort wording before its explicit randomized-trial requirement; the table follows the published Methods (Methods, Automated tiering; supplied `Prompts/tiering_prompt.txt`).

### Human validation and adjustment

For inclusion screening, **500** records were randomly selected without replacement and assessed by two independent groups, with **five** nonoverlapping screeners in each group and an independent tiebreaker. Deferrals triggered a tiebreak and counted as disagreements. For tiering, **250** LLM-included studies were selected for two groups of **four** reviewers; an initial human pass removed erroneous inclusions, leaving **234** for the tiering validation (Methods, Screening human validation and Tiering human validation).

Screening uncertainty uses **50,000** bootstrap resamples. The prevalence calculation combines human inclusion/exclusion decisions with a Jeffreys-prior beta posterior and propagates sensitivity and specificity. For tier prevalence, Tier S is combined with Tier I because S is sparse. A hierarchical Dirichlet-multinomial model jointly estimates true tier prevalence and the LLM's confusion probabilities from the human validation and LLM-assigned totals. Methods describe Dirichlet priors with unit entries, **four NUTS chains**, **4,000 draws** each, **2,000 warm up steps** and an acceptance ratio of **0.9**, with reported convergence criteria of R-hat below **1.01** and effective sample sizes above **400** (Methods, Statistical analysis).

**Validation boundary.** Human checks cover screening and tiering. The authors explicitly chose **not to perform separate human validation of metadata extraction**. The review was **not prospectively registered**, and **no protocol was prepared**. Methods (Statistical analysis, final paragraph) explains why a conventional study-level risk-of-bias assessment and treatment-effect pooling were not undertaken for this descriptive mapping exercise; the supplementary PRISMA checklist points to that paragraph for risk of bias and itself explains why sensitivity analyses and a reporting-bias assessment were not undertaken (Methods; Supplementary Information, PRISMA checklist). The authors call the title-and-abstract-only automated analysis “A critical limitation of our work”: details of methodology and data quality may not be ascertainable from abstracts, and uncertainty remains in the summary statistics from automated extraction and classification (Discussion).

## Results

### Corpus and reviewer agreement

The paper reports **8,666 Embase**, **5,633 PubMed** and **9,315 Scopus** records, **23,614** in total, yielding **12,894** unique records. GPT-5 included **4,609** and excluded **8,285** (p. 1153; Fig. 1).

| Validation task | Human-group Cohen's kappa (95% CI) | GPT-5 versus tiebroken human consensus (95% CI) | Additional reported results |
|---|---|---|---|
| Inclusion/exclusion | **0.741 (0.685–0.796)** | **0.820 (0.765–0.870)** | **41** model/consensus disagreements; sensitivity **0.911 (0.866–0.952)**; specificity **0.921 (0.892–0.949)** |
| Evidence tier | **0.645 (0.560–0.726)** | **0.695 (0.611–0.772)** | **48** model/consensus disagreements; macro-averaged sensitivity **0.822 (0.772–0.869)** and specificity **0.896 (0.868–0.923)** |

These agreement results concern review labels, not diagnostic performance on patients. The paper's screening-error model estimates **4,361 (95% CI 3,838–4,906)** truly eligible studies in the searched corpus. That estimated count is distinct from the **4,609** records actually selected and used for subsequent mapping (p. 1153).

### Raw labels versus adjusted tier estimates

| Evidence category | Raw GPT-5 assignments | Misclassification-adjusted estimate reported in Results |
|---|---|---|
| S | **21** | Combined with I in the Bayesian model; manual review of the S candidates confirmed **19** true positives |
| I | **1,094** | S and I together: **1,048 (95% CI 847–1,252)** |
| II | **1,767** | **1,857 (95% CI 1,427–2,280)** |
| III | **1,727** | **1,704 (95% CI 1,273–2,134)** |

The Results label the adjusted intervals **95% CI**, whereas Statistical analysis describes the posterior intervals as **95% credible intervals**. Both source labels are retained here rather than silently treating them as interchangeable. The **19** confirmed S studies are a manually reviewed count, not a separate posterior estimate or evidence that every trial favoured the LLM (p. 1153; Methods).

### What was evaluated

OpenAI/ChatGPT models constitute **65.7%** of evaluated models; Gemini/Bard constitute **13.1%**. The paper classifies **87.7%** of evaluated models as closed-source. These are the review's historical model groupings and evaluation frequencies, not current market shares or independent licence assessments (pp. 1153–1154).

Each study evaluates **1.93 tasks** on average. The leading task categories are patient-facing communication and education, **1,545** with **17.4%** reported in the text; knowledge retrieval and clinical Q/A, **1,128 (12.7%)**; and education, assessment and simulation, **1,064 (12.0%)**. These percentages use task assignments as the denominator: the supplied `analysis-and-figures.ipynb`, cell 11, explicitly sets its denominator to the sum of task-category counts. They must not be read as percentages of the distinct included studies, despite Extended Data Table 1's percentage-column wording (p. 1154; Extended Data Table 1; supplied notebook, cell 11).

Dataset information was undetected in **1,091 abstracts (23.7%)**. Reported dataset categories include board/self-assessment questions, **1,047 (22.7%)**, patient-facing Q&A/FAQs, **691 (15.0%)**, clinical vignettes/case reports, **652 (14.2%)**, and real-world EHRs, **423 (9.18%)**. Studies can contribute multiple dataset, model and specialty entries (p. 1154; Fig. 3 caption; Extended Data Table 2).

### Human comparisons and study size

The outcome of a comparison with a human was detectable in **1,046 studies (22.7%)**: the LLM outperformed the comparator in **345 (33.0%)**, underperformed in **675 (64.5%)**, and had mixed results in **26 (2.49%)**. Mixed results were excluded from the binary outperformance analysis. The paper reports outperformance more often in Tier III than Tier I, **38.4% versus 25.9%; P < 0.001**. These are heterogeneous study-level outcome classifications, not a pooled patient benefit, an overall model accuracy, or the probability that an LLM will beat a clinician in practice (pp. 1154–1155; Fig. 4).

Sample sizes appeared in **71.4%** of abstracts. Among those studies, **35% (1,151 studies)** had sample size below **30**; the authors therefore state the conservative lower bound that **at least 25%** of all included studies used sample sizes below **30**. This lower bound must not be substituted for an estimate covering the abstracts with unreported size (p. 1155; Fig. 5).

### What the supplementary material adds

The SI supplies model-by-human-training, specialty-by-tier and model-by-task outperformance tables, plus the PRISMA checklist. These are subgroup descriptions with potentially sparse cells, not interchangeable with the main text's model or specialty frequency counts. The supplied code exposes the screening, tiering, extraction, category-normalization and plotting workflow; its saved notebook extracts contain code rather than a rerun performed for this wiki.

The delivered deduplicated JSONL and screening-response file each contain **12,896 records**, whereas the paper reports **12,894** screened unique records. The screening notebook documents handling of records that disappeared in a later scrape, but this ingest has not reconciled the versions record by record. The final processed JSONL contains **4,609 records**. These are structural delivery observations, not replacements for the paper's reported corpus counts. No individual study result from a large record interior is used as evidence on this page.

## Figures

**[figure-extract-deferred]** No figure raster is embedded. The descriptions below use the source's figure captions, rather than visual interpretation of the main figures. The extended-data render checks are identified separately. Collective attribution: Chen et al. (2026), *LLM-assisted systematic review of large language models in clinical medicine*, DOI **10.1038/s41591-026-04229-5**.

- **Figure 1 — review flow.** Database retrieval, deduplication, LLM screening, human validation and tier assignment. Its raw tier counts precede Bayesian adjustment (p. 1154).
- **Figure 2 — publishing trends.** Cumulative counts and monthly publication counts by tier. The caption explains that database dates lacking month/day default to January and that nonspecific dates are spread across the year for the monthly analysis (p. 1155).
- **Figure 3 — datasets, models and specialties.** Counts or percentages by category. The caption explicitly permits category totals to exceed the number of studies because one study can contribute multiple entries (p. 1156).
- **Figure 4 — human comparison.** Outperformance proportions by tier, year and human experience, plus the composition of human evaluators. These are comparisons across the literature, not one shared clinical test set (p. 1157).
- **Figure 5 — sample sizes.** Cumulative percentages stratified by tier; sample sizes above **1,000** are omitted for clarity (p. 1158).
- **Extended Data Figure 1 and Tables 1–2.** Annotation-safe renders were viewed: the human/LLM tier confusion matrix, task-category counts/percentages and dataset-category counts/percentages. The task denominator qualification above is necessary when reading Table 1. The appended Reporting Summary was also read; no image is reproduced here.

## Key innovation

The contribution combines an explicit evaluation-realism taxonomy with an LLM-assisted literature workflow and human calibration of screening/tiering error. Keeping raw assignments separate from misclassification-adjusted estimates is central to interpreting its evidence map. The authors also release the extracted resource and browsing code for inspection (Introduction; Methods; Data and Code availability).

## Lineage

**Builds on.** No per-work derivation claim meeting this vault's lineage criterion was identified in the complete main article and Methods; `lineage: []` records that textual finding. The paper follows PRISMA 2020, uses GPT-5 and uses statistical estimators, but using a reporting guideline, model or estimator does not by itself establish a builds-on edge.

**Led to.** No downstream derivation is established from this source. The proposed research directions remain proposals in the Discussion.

## Connections

- [in-context-learning](../concepts/in-context-learning.md) (related-to) — introductory background for giving an existing LLM instructions and examples in its context; this review's contribution is the review workflow and validation, rather than a new account of ICL.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (contrasts-with) — a specific differential-diagnosis evaluation provides a useful reading counterpart to this literature-wide map. A favourable result for a particular system and task can coexist with a heterogeneous field-wide evidence distribution.
- [src-medical-ai-safety-risks-2026](src-medical-ai-safety-risks-2026.md) (related-to) — evidence tiers here concern evaluation design and realism. The linked paper's deployment safety levels address governance and harm; matching letters do not make the schemes equivalent.

## Common confusions

- **The LLM reviewer versus the LLMs being reviewed.** GPT-5 processes the literature; the evaluated models described in those papers are the subject of the map.
- **Agreement versus correctness.** Kappa is agreement with another reviewer or the tiebroken human consensus. It is neither proof that all labels are true nor a clinical diagnostic-accuracy estimate.
- **Raw selected records versus adjusted population counts.** The selected corpus, the screening model's eligible-population estimate and the tier model's adjusted counts are different outputs. They must not be substituted for one another.
- **Evidence tier versus benefit or safety.** A live randomized evaluation can qualify for S without a positive result. The tiers do not certify low risk of bias, harmlessness or regulatory acceptability; compare [deployment safety classification](src-medical-ai-safety-risks-2026.md).
- **Multiple labels versus independent studies.** Tasks, models, datasets and specialties can have several entries per study. Each reported percentage needs its own denominator.
- **Outperformance frequency versus pooled clinical effectiveness.** A study reporting a better score on one task does not supply a common effect measure across the review or establish better patient outcomes.

## Glossary terms

- **Evidence tier** — the authors' S/I/II/III grouping by clinical realism and evaluation design.
- **Cohen's kappa** — an agreement statistic used here for reviewer labels; preserve which two sets of labels are compared.
- **Tiebroken consensus** — the reference label formed from the two human reviewer groups' decisions, with disagreements resolved by a tiebreaker (for inclusion screening, “an independent screener”; Methods).
- **Confusion matrix** — counts relating human reference tiers to LLM-assigned tiers; used to estimate classification error.
- **Dirichlet-multinomial adjustment** — the Bayesian model combining validation labels and full-corpus machine assignments to estimate tier prevalence under misclassification.
- **Credible interval** — the posterior interval terminology used in Methods, distinguished above from the Results' CI label.
- **Task assignment** — one category entry for a study; a study can have more than one.

## Quotes

- “This review was not prospectively registered.” — Methods, Search strategy and study selection.
- “we opted not to perform human validation on this task.” — Methods, Unsupervised data extraction; the task is metadata extraction.

## Open Questions

1. How well do title/abstract-derived labels reflect details available only in full texts? The authors identify this restriction as a critical limitation; extraction quality has no separate human-validation estimate in this review.
2. How sensitive are adjusted tier estimates to the validation subset, its consensus labels and transfer of its confusion probabilities to the full corpus? The statistical adjustment quantifies uncertainty within its model; this page does not establish those assumptions empirically.
3. Can the supplied scrape versions be reconciled exactly with the published screened-record count? The recorded discrepancy is retained without changing raw sources or inventing its cause.
4. Can the main text's model/specialty frequency-table references be reconciled with the delivered SI tables, which present subgroup outperformance? This ingest does not invent a missing table or relabel the supplied ones.
5. The authors call for larger prospective clinical studies, appropriate human comparators, more representative data and attention to understudied specialties. Their heterogeneous descriptive comparisons do not identify a universal best clinical model (Discussion).
