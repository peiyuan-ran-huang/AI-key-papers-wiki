---
title: "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods"
type: source
tags: [AI, clinical-prediction, reporting-guidelines, fairness, open-science, health-bio]
created: 2026-11-05
last_updated: 2026-11-10
status: cross-verified
sources: [collins2024tripodai]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-10
citation_key: collins2024tripodai
doi: 10.1136/bmj-2023-078378
url: https://www.bmj.com/content/385/bmj-2023-078378
year: 2024
category: health-bio
architecture_family: other
paradigm: other
task: clinical-prediction-reporting
venue: "BMJ 385:e078378"
key_innovation: "A unified reporting guideline for regression and machine-learning prediction model studies, with fairness, open science, and patient and public involvement embedded in its recommendations."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods (2024)

## TL;DR

TRIPOD+AI updates the reporting guidance for studies developing or evaluating clinical prediction models, whether they use regression or machine learning. Its checklist has **27 main items and 52 checklist subitems**, accompanied by a **13-item** abstract checklist; it supersedes the TRIPOD 2015 checklist, which should no longer be used. It specifies what a study report should disclose, rather than prescribing a modelling method or certifying a model's quality, fairness, or clinical benefit (main PDF pp. 1, 7–9).

## 🎓 For the newcomer

- **Intuition.** A prediction model paper should let readers establish who the model is for, what information it uses, how it was developed and evaluated, and what remains uncertain. A high performance number is difficult to appraise if the population, data handling, evaluation design, or usable model is missing. TRIPOD+AI is a shared reporting checklist for making those details visible (main PDF pp. 1–2, 6–9).
- **Prerequisites.** Clinical prediction estimates an outcome value or risk (main PDF p. 1); model evaluation assesses a model's predictive accuracy by estimating its discrimination, calibration, and clinical utility; calibration concerns agreement between predictions and observed outcomes; discrimination concerns separating those with and without the outcome. The last three definitions follow Box 1 (main PDF p. 4).
- **Analogy — explicitly an analogy.** Think of the role a reporting checklist plays when writing an epidemiological study: it prompts disclosure of the population, measurements, missing data, analyses, and limitations so a reader can assess the work. Completing that report does not repair a flawed study design. Here the same distinction separates complete prediction-model reporting from sound methods and reliable clinical use (main PDF pp. 2, 8).
- **Why it mattered.** The update brings regression and machine-learning reports under one framework while making fairness, open science, and patient and public involvement more explicit. Its importance is improved transparency and appraisability, rather than an experimental improvement in predictive accuracy (main PDF pp. 2, 8–10).

## Background

The authors describe persistent incomplete reporting, poor methodology, limited reproducibility, and overinterpretation in clinical prediction research. Missing information prevents readers from appraising methods, evaluating a model independently, or judging whether it could be used in their setting. Poor reporting can also conceal flaws that matter for patient safety and health inequalities (main PDF pp. 1–2).

TRIPOD 2015 supplied minimum reporting recommendations and an accompanying explanation and elaboration document. This update responds to methodological developments, the increasing use of machine learning, and greater attention to fairness, open science, and public involvement. The “+” denotes consolidated guidance across regression and machine learning; it is not restricted to neural networks (main PDF pp. 2–3).

The article is by Gary S Collins and colleagues, published on **16 April 2024** in **BMJ 385:e078378**, DOI [10.1136/bmj-2023-078378](https://doi.org/10.1136/bmj-2023-078378). The contributor statement names Collins and Karel G M Moons as joint first authors (main PDF pp. 1, 12). The [publisher's correction](https://www.bmj.com/content/385/bmj.q902.long) concerns author affiliations; this page makes no institutional attribution.

**Source set.** The main PDF has 14 pages. The owner-requested merged supplementary PDF has 30 pages, preserving four publisher components in order:

| Component | Merged PDF pages | Content |
|---|---|---|
| Supplementary Table 1, `colg078378.wt1.pdf` | 1–14 | Expanded checklist, labelled “Explanation & Elaboration Light”; version 7-February-2024 |
| Supplementary Table 2, `colg078378.wt2.pdf` | 15–16 | Checklist with a column for the page reporting each item; version 11-January-2024 |
| Supplementary Table 3, `colg078378.wt3.pdf` | 17–23 | Aggregated responses from Delphi round 1 |
| Supplementary Table 4, `colg078378.wt4.pdf` | 24–30 | Aggregated responses from Delphi round 2 |

Locators below use main PDF pagination or **merged** supplementary pagination. The four component page counts reflect the supplied files, not an additional research result. Both PDFs were read in full through their annotation-safe extracts, with renders for selected dense tables.

## Method

### How the guideline was developed

The steering group used literature reviews and consensus exercises, following EQUATOR guidance. Two of its members (GSC and KGMM) drafted an initial item list using TRIPOD 2015; additional items came from other reporting guidance and from literature identified by the steering group, which harmonised the list into **65 unique candidate items**. Panellists rated each as “can be omitted,” “possibly include,” “desirable for inclusion,” or “essential for inclusion,” and could comment or suggest items. Agreement combined the desirable and essential categories; items with **70% or higher** agreement were carried into the second round, while lower-agreement items could be excluded, merged, or rephrased (main PDF pp. 3–5).

| Stage | Reported participation and process |
|---|---|
| Delphi round 1 | **19 April 2021 to 13 May 2021**; **292** invited; **170** reported as completing the survey, including **eight** partial responses; **65** candidate items |
| Delphi round 2 | **16 December 2021 to 17 January 2022**; **395** invited; **200** reported as completing the survey, including **15** partial responses; **59** candidate items |
| Patient and public involvement and engagement meeting | **8 April 2022**; **nine** group members; the article identifies this additional meeting as the only deviation from the published protocol |
| Consensus meeting | **5 July 2022**; **28** attendees for part or all of the meeting, including **one non-voting attendee**; **17** items selected for discussion and voting |

These are guideline-development participants and items, not patients in a model-development cohort (main PDF pp. 5–6). Round 2 could include people who had not participated in round 1, so its count should not be interpreted as retention from a closed first-round cohort.

Patient and public involvement received **69%** agreement in round 2. Although below the **70%** threshold, the steering group retained it for consensus discussion. The supplementary row reports **11% / 20% / 39% / 30% / 69%** across the four response categories and their desirable-plus-essential total; the final checklist includes patient and public involvement as item **19** (main PDF pp. 5, 7; merged supplement p. 28, Table 4, row n).

### How to use the reporting checklist

**D** marks development-only recommendations, **E** evaluation-only recommendations, and **D;E** recommendations for both. Choose the applicable items for the study's activities. The following is a teaching summary of the final checklist, not a replacement for its exact wording (main PDF Table 2, pp. 6–7; merged supplement pp. 1–16).

| Main item | What the report should make visible |
|---|---|
| 1 — Title | Development or evaluation, target population, and predicted outcome |
| 2 — Abstract | The separate TRIPOD+AI for Abstracts checklist |
| 3 — Background | Healthcare context, existing models, intended purpose and users in the care pathway, and known health inequalities |
| 4 — Objectives | Whether the study develops a model, evaluates it, or does both |
| 5 — Data | Separate data sources, rationale and representativeness for development and evaluation, and relevant dates |
| 6 — Participants | Setting and centres, eligibility, and relevant treatments and their handling |
| 7 — Data preparation | Pre-processing and quality checks, including similarity across relevant sociodemographic groups |
| 8 — Outcome | Definition and time horizon, assessment and its rationale and consistency across groups; assessor characteristics where interpretation is subjective; blinding |
| 9 — Predictors | Initial choice and pre-selection (**9a: D**); definitions, timing and blinding (**9b: D;E**); assessor characteristics where subjective (**9c: D;E**) |
| 10 — Sample size | How development and evaluation sizes were determined and justified, with calculation details when applicable |
| 11 — Missing data | Handling of missing values and reasons for omitting data |
| 12 — Analytical methods | Data use/partitioning, predictor handling, model building and tuning (**12a–c: D**); clustering and performance measures/plots (**12d–e: D;E**); updating and calculation of predictions in evaluation (**12f–g: E**) |
| 13 — Class imbalance | If imbalance methods were used, why and how, and subsequent recalibration methods |
| 14 — Fairness | Approaches used to address fairness and their rationale |
| 15 — Model output | Probabilities or classifications, classification rationale and threshold selection (**D**) |
| 16 — Training versus evaluation | Differences in setting, eligibility, outcome, and predictors |
| 17 — Ethical approval | Approving committee and informed consent or waiver |
| 18 — Open science | Funding and funder role (**18a**), conflicts (**18b**), protocol (**18c**), registration (**18d**), data availability (**18e**), and analytical code availability (**18f**) |
| 19 — Patient and public involvement | Involvement in design, conduct, reporting, interpretation, or dissemination, or an explicit statement of none |
| 20 — Participants in results | Participant flow (**20a: D;E**), characteristics and missingness including demographic differences (**20b: D;E**), comparison with development data (**20c: E**) |
| 21 — Model development | Participants and outcome events in each analysis, including tuning and evaluation |
| 22 — Model specification | Full usable model and access/reuse restrictions to permit new predictions, third-party evaluation, and implementation (**D**) |
| 23 — Performance | Estimates with confidence intervals, including key subgroups (**23a**), and any examined heterogeneity across clusters (**23b**) |
| 24 — Model updating | Updated model and subsequent performance (**E**) |
| 25 — Interpretation | Findings, fairness, objectives, and previous studies |
| 26 — Limitations | Limitations and effects on bias, statistical uncertainty, and generalisability |
| 27 — Usability in current care | Handling poor or unavailable inputs (**27a: D**), required user interaction and expertise (**27b: D**), and future applicability/generalisability research (**27c: D;E**) |

Except where D/E exceptions are specified above, these rows apply to both development and evaluation. “Model development” in item 21 is the checklist's label; its applicability is D;E, and its text asks for counts for **each analysis**, not just training (main PDF p. 7).

### Details from the expanded checklist that change practical reporting

- **Leakage and repeated records.** State whether training/tuning and evaluation data leak information or individuals across partitions. For repeated samples from an individual, describe handling in model building and internal validation, including keeping that individual's records in the same cross-validation fold where applicable. Describe whether internal validation repeats all model-building steps, including tuning (supplement pp. 5–6, items 11–12c).
- **Missingness has distinct settings.** Explain missing-data assumptions and imputation, including separate training and test handling to avoid leakage. Also address missing or poor-quality inputs when the deployed model would be used; the expanded item 27a asks that strategies for missing values at that point also be evaluated (supplement pp. 5, 13).
- **Performance is multidimensional.** The expanded item 12e generally expects at least discrimination and calibration, including calibration plots; it also addresses censoring, competing risks where applicable, prediction time-points, decision curves, and explicit criteria for comparing models (supplement p. 7). Item 23a asks for performance and confidence intervals overall and for relevant groups, with clear identification of the evaluation data (supplement p. 12).
- **Class imbalance is not a default recommendation.** Item 13 conditionally asks why and how imbalance methods were used and how resulting predictions were recalibrated; the expanded text flags their impact on calibration (supplement p. 8).
- **Analysis code and a usable model are different deliverables.** Item 18f concerns code for cleaning, feature engineering, model building, and evaluation, including dependencies and versions. Item 22 concerns what others need to generate predictions for new individuals: for example, an equation, code, software object, or API, with access restrictions and relevant requirements. Declaring restrictions is not equivalent to supplying unrestricted access (supplement pp. 10–12).
- **Availability statements need detail.** The expanded checklist asks for data access conditions and reasons when data cannot be shared; it discourages an unspecified “reasonable request” statement (supplement p. 10, item 18e). Notable deviations from the protocol should be summarised, with reasons (supplement p. 9, item 18c).

Fairness is distributed across the background, methods, results, and discussion, as well as the dedicated item 14. The paper stresses that representation of underserved groups is important but **does not guarantee fairness** (main PDF p. 9). The classifications `architecture_family: other` and `paradigm: other` describe this guideline contribution, not the model families to which its recommendations can apply.

## Results

The output is a consensus reporting guideline, **not a model benchmark or a clinical-effectiveness trial**. Its reported products are the **27-main-item / 52-subitem** checklist, the **13-item** abstract checklist, an expanded explanation-and-elaboration checklist, a checklist template, and aggregated Delphi responses (main PDF pp. 1, 7–9, 14).

The abstract checklist covers: **1** title; **2** healthcare background/rationale; **3** objectives; **4** data sources; **5** eligibility and setting; **6** outcome and prognostic horizon; **7** model type, building, and internal validation; **8** performance measures; **9** participant and outcome-event counts; **10** final predictors; **11** performance estimates with confidence intervals; **12** interpretation; and **13** registration number and registry/repository. Items **7** and **10** are development-only (main PDF Table 3, p. 8).

**Supplementary evidence.** Tables 3 and 4 preserve item wording and aggregated rating percentages from the two Delphi rounds. Their candidates are intermediate proposals, not interchangeable with the final checklist. The 69% patient-and-public-involvement result illustrates an explicitly discussed exception, not a rule that every final item passed the same threshold (main PDF pp. 5–6; supplement pp. 17–30).

**Source inconsistency retained.** In the consensus-meeting account on main PDF p. 6, “aggregated responses from round 2” points to “supplementary table 3.” Main PDF p. 5 and its supplementary-material list on p. 14, together with the actual supplement headings, identify **Table 3 as round 1** and **Table 4 as round 2**. This page uses those explicit file identities rather than silently reassigning the tables. A second inconsistency concerns TRIPOD for Abstracts: the body text cites it as reference 18 (Heus et al., 2020), whereas the Table 3 footnote cites reference 17, which is the 2015 explanation and elaboration (main PDF pp. 8, 13).

**Interpretive limit.** Table 4 of the main article lists stakeholders' proposed actions and **potential benefits** of adherence. Those benefits should not be read as measured reductions in harm or demonstrated increases in clinical effectiveness. The article's contribution is reporting guidance and its development process (main PDF pp. 8–10).

## Figures


The main article is table-based: **Table 1** maps adjacent reporting guidelines to their scopes (p. 3); **Table 2** gives the final checklist (pp. 6–7); **Table 3** gives the abstract checklist (p. 8); **Table 4** lists stakeholder actions and potential benefits (p. 10). The checklist and development outputs are summarised above. Box 1 defines terms; Box 2 highlights changes from TRIPOD 2015 (pp. 4, 8).

The merged supplement contains the expanded checklist, page-location template, and both Delphi tables, mapped in Background. Main PDF p. 7 and merged supplementary p. 28 were visually inspected through annotation-safe renders to check applicability labels and the patient-and-public-involvement percentages. No claim is made that all table pages were visually inspected.

Source: Collins et al. (2024), *TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods*, main Tables 1–4, Boxes 1–2, and Supplementary Tables 1–4. Tables are paraphrased here; no source images are reproduced.

## Key innovation

1. **One reporting framework across modelling approaches.** Regression and machine-learning prediction studies receive harmonised recommendations and terminology, rather than treating machine learning as exempt from established prediction-research reporting (main PDF pp. 2, 8).
2. **Transparency extends beyond the headline metric.** Fairness, public involvement, protocols, registration, data and code availability, model access, subgroup performance, and use in the care pathway receive explicit attention (main PDF pp. 6–10).

These are reporting contributions. The article does not establish a new predictive architecture, a new training objective, or a performance gain attributable to checklist use.

## Lineage

**Builds on.** No `lineage:` key; the ground is an owner ruling, read against the paper's own sentences quoted here. The paper presents itself as an update of earlier TRIPOD guidance: “TRIPOD+AI was developed by updating TRIPOD 2015” (main PDF p. 9), and its abstract checklist “updates the TRIPOD for Abstracts statement” (p. 8). It also describes content carried forward from that guidance: the initial item list “was drafted by GSC and KGMM using TRIPOD 2015” (p. 3); the 2015 explanation and elaboration “remains an important document to provide background and examples for most of the TRIPOD+AI reporting items … (because many items have not changed or have been minimally changed), while we produce a detailed and updated document for TRIPOD+AI” (p. 8); and the abstract checklist “is based on the TRIPOD for Abstracts statement published in 2020 … but has been revised and updated for consistency with the TRIPOD+AI statement” (p. 8, Table 3 footnote). The paper runs no ablation. The predecessor guidelines are described here and not entered as `lineage:` keys because on 2026-11-10 the owner ruled that this page, as a successor reporting guideline, withholds its predecessor guidelines' keys and describes them only in this prose; `_meta/decisions/0024` § Applied case, 2026-11-10 records that ruling as an owner decision on the framing presented, not as a verdict established from these quotations. The predecessors are:

- Collins et al. (2015), *Transparent Reporting of a multivariable prediction model for Individual Prognosis or Diagnosis (TRIPOD): the TRIPOD statement*, [doi:10.7326/M14-0697](https://doi.org/10.7326/M14-0697) (reference 16).
- Moons et al. (2015), *Transparent Reporting of a multivariable prediction model for Individual Prognosis or Diagnosis (TRIPOD): explanation and elaboration*, [doi:10.7326/M14-0698](https://doi.org/10.7326/M14-0698) (reference 17).
- Heus et al. (2020), *Transparent Reporting of Multivariable Prediction Models in Journal and Conference Abstracts: TRIPOD for Abstracts*, [doi:10.7326/M20-0193](https://doi.org/10.7326/M20-0193) (reference 18 in the body text; see Results for the Table 3 footnote's reference number).

References 16 and 17 attach to TRIPOD 2015 on pp. 2–3; the p. 9 sentence carries no reference number. The new checklist supersedes the **2015 checklist**, “which should no longer be used” (p. 8).

Other guidelines informed candidate generation, but that role alone is not treated here as a per-work derivation claim. **Led to:** later extensions are not evaluated in this source; no forward derivation is asserted from this article alone.

## Connections

- model-evaluation (clarifies) — the paper prefers “evaluation” to avoid treating validation as a permanent property of a model (main PDF pp. 3–4).
- calibration (requires-reporting) and discrimination (requires-reporting) — complementary performance properties, rather than interchangeable accuracy labels (Box 1; supplement p. 7).
- data-leakage (requires-disclosure) — partitions, repeated patient records, and imputation require explicit reporting (supplement pp. 5–6).
- algorithmic-fairness (addresses) — data representation, measurement, methods, subgroup results, and interpretation all matter (main PDF p. 9).
- [src-decide-ai-2022](src-decide-ai-2022.md) (contrasts-with) — DECIDE-AI, which Table 1 assigns to early-stage clinical evaluation, including safety and human factors evaluation, of decision support systems driven by AI: a different study type from developing or evaluating a prediction model (main PDF p. 3).
- [src-spirit-ai-2020](src-spirit-ai-2020.md) (contrasts-with) — SPIRIT-AI, which Table 1 assigns to protocols for clinical trials evaluating an intervention with an AI component; it is also one of the guidelines from which additional candidate items were identified (main PDF p. 3).
- [src-consort-ai-2020](src-consort-ai-2020.md) (contrasts-with) — CONSORT-AI, which Table 1 assigns to clinical trial reports evaluating an intervention with an AI component; it is also one of the guidelines from which additional candidate items were identified (main PDF p. 3).
- [src-panda-2023](src-panda-2023.md) (reading-application) — a separate clinical-prediction paper on which a reader could practise locating the intended population, outcome, threshold choice, and independent evaluation. This is a proposed reading exercise, not a claim that TRIPOD+AI assessed PANDA or that PANDA complied with this checklist.

## Common confusions

- **Reporting completeness versus study quality.** The checklist is explicitly not a quality-appraisal tool and does not prescribe how to develop or evaluate a model. The article points to PROBAST and, at publication, the forthcoming PROBAST+AI for quality and risk-of-bias appraisal (main PDF p. 8).
- **“Validation data” versus an independent evaluation.** The term can denote tuning data or evaluation data in different communities. State each dataset's actual role; evaluation data should be distinct from training, tuning, and selection data, without participant overlap (Box 1, p. 4).
- **Discrimination versus calibration versus clinical utility.** Ranking individuals with and without an outcome, agreement between predicted and observed outcomes, and usefulness for decisions are different questions (Box 1; Table 2, item 12e).
- **AI-only versus regression-inclusive.** The update applies to regression and machine-learning prediction models. Conversely, foundation models and large language models were not considered during its development: its primary target is **non-generative models**, although the authors see many transparency principles as applicable to generative AI (main PDF pp. 2, 9).
- **Representative data versus guaranteed fairness.** Representation helps, but the paper expressly says it is insufficient to guarantee fairness (main PDF p. 9).
- **Open-science reporting versus unrestricted release.** The checklist asks for availability and restrictions, with reasons for non-sharing where relevant; analytical code availability and access to the usable prediction model are separate items (supplement pp. 10–12).
- **TRIPOD+AI versus adjacent AI reporting guidelines.** Table 1 maps study types to guidelines. TRIPOD+AI covers studies developing or evaluating the performance of a prediction model using AI, including machine learning methods. The other rows are STARD-AI (in preparation) for studies evaluating the diagnostic accuracy of an AI-based test; CLAIM for medical imaging studies using AI; DECIDE-AI for early-stage clinical evaluation, including safety and human factors evaluation, of AI-driven decision support systems; CHEERS-AI for health economic evaluations estimating the value for money of AI interventions; SPIRIT-AI for protocols, and CONSORT-AI for reports, of clinical trials evaluating an intervention with an AI component; and PRISMA-AI (in preparation) for systematic reviews and meta-analyses of AI interventions (main PDF p. 3, Table 1).

## Glossary terms

- **Diagnostic prediction:** estimating whether a health condition is present, as distinguished from a future prognostic outcome (main PDF p. 1).
- **Calibration:** agreement between model estimates and observed outcomes, preferably examined graphically with a flexible calibration curve (Box 1).
- **Discrimination:** how well predictions distinguish individuals with and without the outcome (Box 1).
- **Internal validation:** performance evaluation within the population from which the model was developed, such as cross-validation or bootstrapping (Box 1).
- **Evaluation data:** data used to estimate performance, distinct from development, tuning, and model selection (Box 1).
- **Hyperparameters:** values controlling model development or learning; tuning searches for settings for a model-building strategy (Box 1).
- **Fairness:** in this guideline's context, prediction models “designed and used in a way that does not adversely discriminate against any particular group of individuals and does not create or exacerbate (and ideally mitigates or reduces) existing inequalities in healthcare provision or patient outcomes” (main PDF p. 9). Here “discriminate” has the sense of Box 1's fairness entry, discriminating against individuals or groups based on attributes such as age, race/ethnicity, sex/gender, or socioeconomic status; it is not the performance property called discrimination above (Box 1).
- **Patient and public involvement:** involvement in the research process, distinguished here from merely having patients' records in a dataset (item 19 and its expanded guidance).
- **D / E / D;E:** development-only, evaluation-only, and shared reporting recommendations (Table 2 footnote).

## Quotes

> “The checklist is not a quality appraisal tool.” — Main PDF p. 8, paragraph before “How to use TRIPOD+AI.”

> “representation alone does not guarantee fairness.” — Main PDF p. 9, Discussion.

## Open Questions

- How should the reporting framework be updated for generative AI? Foundation and large language models were not considered during guideline development, and the guidance is “primarily aimed at non-generative models”, although the authors add that “many of the principles are applicable for driving transparency in generative AI studies in health”. They state that periodic updating will be needed, for example by explicitly looking at generative approaches (main PDF p. 9).
- Which stakeholder actions actually improve reporting and downstream model use? Table 4 presents potential benefits; this paper does not measure those implementation effects (main PDF p. 10).
- For a particular prediction study, are the supplied model, analytical code, access conditions, subgroup estimates, and deployment-input procedures sufficient for an independent evaluation? This is a source-derived application question, not a claim that the checklist alone establishes sufficiency (items 18, 22–23, 27).

