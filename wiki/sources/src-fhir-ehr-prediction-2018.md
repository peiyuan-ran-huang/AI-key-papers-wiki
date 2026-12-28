---
title: "Scalable and accurate deep learning with electronic health records"
type: source
tags: [EHR, FHIR, LSTM, clinical-prediction, longitudinal-data, attention, ensembling]
created: 2026-11-25
last_updated: 2026-12-28
status: cross-verified
sources: [rajkomar2018ehr]
citation_key: rajkomar2018ehr
doi: "10.1038/s41746-018-0029-1"
year: 2018
category: health-bio
architecture_family: hybrid
paradigm: supervised
task: inpatient-outcome-prediction
venue: "npj Digital Medicine 1:18"
key_innovation: "A shared time-ordered FHIR representation lets an ensemble learn from longitudinal hospital records for multiple prediction tasks."
lineage: [mandel2016smart, healthlevelseven2017fhir]
audit_scope: facts-and-teaching
audited_on: 2026-12-11
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-11
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Scalable and accurate deep learning with electronic health records (2018)

## TL;DR

Rajkomar and colleagues mapped longitudinal electronic health records (EHRs) into time-ordered FHIR resources and used the resulting token histories for several inpatient prediction tasks. Their ensemble had higher reported AUROC than the corresponding clinical baselines for mortality, unplanned readmission and prolonged stay in two hospitals. Evaluation was retrospective and used held-out patients within each hospital (main pp. 2, 4, 6–8).

## 🎓 For the newcomer

- **Intuition.** Imagine opening a patient's chart at a specified time and laying out everything available so far in time order. The model learns which combinations of events carry predictive information for different outcomes.
- **Prerequisites.** [attention](../concepts/attention.md) explains weights that are computed afresh for each input and used to pool it, the mechanism of the feedforward TANN. [TRIPOD+AI](src-tripod-ai-2024.md) gives reporting context for evaluating clinical prediction models.
- **Analogy.** In an epidemiological register, you might put each person's encounter, prescription and lab records into a common event format before assembling their history. FHIR does a similar job here. The models learn how to use that history for prediction from observed outcomes.
- **Why it mattered.** The study tested whether one representation of hospital records could support several outcomes and prediction times. It compared the ensemble with linear models given the broader feature set, which helps put the comparison with clinical scores in context (main pp. 2, 4–5 and Supplement §5).

## Background

Clinical risk scores often require choosing a small predictor set separately for each task. The authors describe previous work using autoencoders for diagnosis and temporal models for selected EHR variables. They tested a broader representation that could include structured fields, orders, flowsheets and clinical notes where available (main pp. 1–2, 6).

**Evidence.** The local journal article corresponds to [the published record](https://doi.org/10.1038/s41746-018-0029-1). The accompanying Supplementary Materials uses “for electronic health records” on its cover. Page references are to the two local PDFs.

## Method

### Population and targets

The retrospective cohort used UCSF records from 2012 to 2016 and University of Chicago Medicine records from 2009 to 2016. Both included structured data from inpatient and outpatient encounters. The University of Chicago Medicine dataset additionally included de-identified free-text notes. Eligible hospitalizations lasted at least 24 h and patients were 18 years or older (main pp. 6–8).

| Outcome | Label and prediction times (main pp. 6–8 and Supplement §2) |
|---|---|
| Inpatient mortality | Discharge disposition “expired.” Predictions every 12 h from 24 h before admission through 24 h after admission, the primary evaluation time. |
| 30-day unplanned readmission | Same-institution admission within 30 days after an eligible index discharge, classified by modified CMS logic. Predictions at admission, 24 h after admission and discharge, the primary evaluation time. |
| Prolonged stay | At least 7 days from admission to discharge. Predictions at admission and 24 h after admission. |
| Discharge diagnoses | Primary and secondary diagnoses from 14,025 ICD-9 codes. Predictions at admission, 24 h after admission and discharge, the primary evaluation time. The task excluded encounters without ICD-9 diagnoses. |

### Representation and timing

The authors manually mapped vendor tables to FHIR resource types and retained site-specific values where applicable. The supplement describes mapping exceptions for diagnoses and procedures and for data used to define outcomes. Resource attributes became tokens. Notes were split into words and numeric observations were represented with value or quantile information, depending on the model. Inputs were restricted to information available by the prediction time. For flowsheets the authors used entry time to reflect availability. They excluded billing diagnoses and procedures from the index admission for readmission prediction and placed billing diagnosis codes immediately after discharge for the discharge-diagnosis task (main pp. 6–8 and Supplement §§1–2).

### Models and evaluation

- **Weighted LSTM.** The model learns nonnegative weights for averaging feature embeddings within a category and time step. It concatenates category and time-delta embeddings, processes the sequence with an LSTM and predicts from the final hidden state (Supplement §3, pp. 5–6).
- **Time-aware neural network (TANN).** The sequence includes a prior embedding $`E_0`$ with $`\Delta_0=0`$. A learned projection of each embedding gives coefficients $`p_{j,i}`$ for functions $`A_j`$ of elapsed time $`\Delta_i`$. The supplement defines $`\alpha_i=\sum_{j=1}^k p_{j,i} A_j(\Delta_i)`$ and $`\beta_i=e^{\alpha_i}/\sum_{j=0}^n e^{\alpha_j}`$. A feedforward network receives the pooled embedding $`E=\sum_j\beta_j E_j`$ with $`\log(n+1)`$ and $`\log(\sum_j\beta_j^2)`$ (Supplement §3, pp. 6–7, Eqs. 2–3).
- **Boosted embedded time-series model.** Boosting selects binary predicates such as presence, counts, time or value thresholds and conjunctions. The selected predicates are embedded and passed to a feedforward network (Supplement §3, pp. 7–9).
- **Ensemble and evaluation.** The authors averaged the models' probabilities. They trained and tested by site, using a random patient-level development, validation and test split of 80%, 10% and 10%. They kept test data hidden until final evaluation and used 1000 bootstrap samples for 95% confidence intervals where reported (main p. 8 and Supplement §4).

## Results

The Results section reports **216,221 hospitalizations involving 114,003 unique patients**. Table 1 lists **21,751** test hospitalizations, with **9624** at Hospital A and **12,127** at Hospital B. The discharge-time histories across both datasets contained **46,864,534,945** tokens (main pp. 2–3).

### Discrimination by outcome and prediction time

Main Table 2 (p. 4). Entries for mortality, readmission and length of stay are AUROC (95% CI). Entries for discharge diagnoses are frequency-weighted AUROC.

| Outcome, model and prediction time | Hospital A | Hospital B |
|---|---:|---:|
| Mortality, 24 h before admission | 0.87 (0.85–0.89) | 0.81 (0.79–0.83) |
| Mortality, admission | 0.90 (0.88–0.92) | 0.90 (0.86–0.91) |
| Mortality, 24 h after admission | 0.95 (0.94–0.96) | 0.93 (0.92–0.94) |
| Mortality, augmented Early Warning Score at 24 h | 0.85 (0.81–0.89) | 0.86 (0.83–0.88) |
| Readmission, admission | 0.73 (0.71–0.74) | 0.72 (0.71–0.73) |
| Readmission, 24 h after admission | 0.74 (0.72–0.75) | 0.73 (0.72–0.74) |
| Readmission, discharge | 0.77 (0.75–0.78) | 0.76 (0.75–0.77) |
| Readmission, modified HOSPITAL at discharge | 0.70 (0.68–0.72) | 0.68 (0.67–0.69) |
| Prolonged stay, admission | 0.81 (0.80–0.82) | 0.80 (0.80–0.81) |
| Prolonged stay, 24 h after admission | 0.86 (0.86–0.87) | 0.85 (0.85–0.86) |
| Prolonged stay, modified Liu at 24 h | 0.76 (0.75–0.77) | 0.74 (0.73–0.75) |
| Discharge diagnoses, admission | 0.87 | 0.86 |
| Discharge diagnoses, 24 h after admission | 0.89 | 0.88 |
| Discharge diagnoses, discharge | 0.90 | 0.90 |

The diagnosis task required full-code agreement. Micro-F1 at discharge was **0.41** for Hospital A and **0.40** for Hospital B. At 80% sensitivity, the 24 h mortality work-up-to-detection ratio was **7.4 vs 14.3** for Hospital A and **8.0 vs 15.4** for Hospital B, ensemble versus augmented Early Warning Score (main pp. 2–3, 8).

### Full-feature baselines

Supplemental Table 1 (p. 12) adds logistic regression baselines that use the broader feature set. The simple baseline flattens history into feature-presence indicators. The enhanced baseline groups features by recency. The limited-feature comparators in Main Table 2 use clinical predictor sets adapted from NEWS, HOSPITAL and Liu’s length-of-stay model (main p. 8 and Supplement §5). Entries are AUROC (95% CI).

| Outcome and baseline | Hospital A | Hospital B |
|---|---:|---:|
| Mortality at 24 h, simple | 0.93 (0.91–0.94) | 0.90 (0.88–0.92) |
| Mortality at 24 h, enhanced | 0.93 (0.92–0.95) | 0.91 (0.89–0.92) |
| Readmission at discharge, simple | 0.74 (0.73–0.76) | 0.73 (0.72–0.74) |
| Readmission at discharge, enhanced | 0.75 (0.73–0.76) | 0.75 (0.74–0.76) |
| Prolonged stay at 24 h, simple | 0.83 (0.82–0.84) | 0.81 (0.80–0.82) |
| Prolonged stay at 24 h, enhanced | 0.85 (0.84–0.85) | 0.83 (0.83–0.84) |

**Source discrepancies.** The abstract calls 216,221 the number of adult patients. The Results identify that count as hospitalizations and give a separate patient count. The abstract also reports across-site AUROC ranges of 0.93–0.94 for mortality and 0.75–0.76 for readmission. The results table above uses Main Table 2, corroborated at the primary time points by Supplemental Table 1. Both tables give Hospital B's prolonged-stay interval at 24 h as 0.85–0.86. The Results prose on p. 2 gives 0.84–0.86. The discharge-diagnosis metric is called frequency-weighted AUROC in the abstract, weighted AUROC in Main Table 2 and macro-weighted-AUROC in the Methods (main pp. 1, 4 and 8).

## Figures

[figure-extract-deferred] Raster export is deferred. Descriptions follow the printed captions and panel captions, checked on guarded page renders.

- **Fig. 1 (main p. 4).** Log-scale boxplots show the distribution of available EHR tokens growing during a hospitalization. The caption reports median token counts at discharge of 86,477 at Hospital A and 122,961 at Hospital B.
- **Fig. 2 (main p. 5).** Mortality discrimination for deep learning and baseline models over 12 h steps around admission, with bootstrapped 95% confidence intervals.
- **Fig. 3 (main p. 6).** A single-patient timeline illustrates attribution at 24 h after admission using medication, nursing and note tokens. The visualization uses separately trained, single-data-type TANNs. Supplement p. 9 refers to the attribution timeline as main Fig. 4. The journal article labels it Fig. 3.
- **Fig. 4 (main p. 7).** Hospital data are mapped into FHIR resources and placed in time order so each prediction can use data available up to its cutoff.
- **Supplemental Fig. 1 (p. 4).** Medication and procedure examples trace FHIR resource features through token IDs, embeddings and weighted combination in the RNN.
- **Supplemental Fig. 2 (p. 13).** Calibration curves for both hospitals show mortality and length of stay at 24 h and readmission at discharge.

Source: Rajkomar et al. (2018), *Scalable and accurate deep learning with electronic health records*, main Figs. 1–4 and Supplemental Figs. 1–2.

## Key innovation

A common time-ordered representation supports different downstream outcomes and prediction times. The reusable part is the data representation and modelling approach. The study fitted and evaluated models separately within each site (main pp. 6–8).

## Lineage

**Grew out of**

- Mandel, 2016, SMART on FHIR: an interoperable apps platform for electronic health records (`mandel2016smart`; method; no page here). For: a representation of patients' entire raw health records in FHIR format, with the pipeline that produces it. Kept: FHIR, a common format for storing and exchanging clinical data, is kept as the basis of the new representation. Changed: The paper uses the format to lay out each patient's entire raw record in the order of time, as one data structure for all predictions. “Recently, a ﬂexible data structure called FHIR (Fast Healthcare Interoperability Resources) \[28\] was developed to represent clinical data in a consistent, hierarchical, and extensible container format” (PDF p. 2)
- Health Level 7, 2017, FHIR specification (Fast Healthcare Interoperability Resources) (`healthlevelseven2017fhir`; method; no page here). For: representation of the entire record in FHIR format. Kept: the resource types of FHIR (patient, encounter, medication order, observation and so on) with their attributes as the frame for all data. Changed: values stay as each hospital coded them; all resources are put in order of time and split into tokens that a neural network can read. “We propose a representation of patients’ entire raw EHR records based on the Fast Healthcare Interoperability Resources (FHIR) format.” (PDF p. 1)

## Connections

- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (uses) Bahdanau attention: Bahdanau attention finds parts of a source sentence relevant to a word in the translation. The paper draws on that idea to identify entries in a patient’s record that may influence a prediction.
- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: The paper uses an LSTM to read a sequence representing a patient’s record. At each step, it decides what information to carry forward.
- [src-computable-patient-journeys-2026](src-computable-patient-journeys-2026.md) (contrasts-with) Computable patient journeys: This paper represents patient records, including notes, to predict medical events. The later work uses language models to extract clinical facts from notes and links those facts with structured records in a graph.
- [ehr-foundation-model](../concepts/ehr-foundation-model.md) (contrasts-with) EHR foundation model: The paper puts entire patient records into one common format, from which deep learning models predict several medical events. A foundation model for health records is defined by something else: it first learns from unlabelled records and is then reused for many tasks.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (related) TRIPOD+AI: Both concern models that predict what will happen to a patient. This paper builds such models, for example for death in hospital and readmission; TRIPOD+AI is a later checklist of what authors should report when they develop or test one.
- [attention](../concepts/attention.md) (related) Attention: The paper uses attention to give weights to parts of a patient’s record and identify entries that may have influenced a prediction.
- [src-high-performance-medicine-2019](src-high-performance-medicine-2019.md) (later-work) High-performance medicine: A later review that describes this work.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that takes something from this work into its own.

## Common confusions

- **FHIR structure and semantic harmonization.** FHIR provides consistent containers. A site can still retain its local codes and terminologies inside those containers, since the authors imported the data without harmonizing them to a standard terminology, subject to the mapping exceptions above (Supplement §1).
- **Two-site replication and transportability.** Development, validation and test sets came from within each site. How well a fitted model transfers to a new site remains open.
- **Discrimination and clinical benefit.** AUROC measures ranking. Calibration curves address agreement between predicted and observed risks. The Discussion calls for prospective trials to establish benefit to care.
- **Attention weights and learned feature weights.** Supplement §4 names two attribution mechanisms. The feedforward models use an [attention](../concepts/attention.md) mechanism whose weights are recomputed for each patient sequence. The Weighted LSTM instead learns a nonnegative weight for each feature, trained jointly with the model (Supplement §§3–4). The authors use both to perform attribution.
- **Attribution and causal effects.** The timeline highlights model-weighted inputs from illustrative modality-specific models. The effect of changing a highlighted feature is a separate causal question. The authors caution that differences between the two hospital populations preclude attributing their AUROC differences to whether notes were available (main p. 5).

## Glossary terms

- **FHIR** — Fast Healthcare Interoperability Resources, a standard for representing and exchanging health data.
- **EHR token** — a discrete input value or text unit derived from a recorded event.
- **Delta-time** — elapsed time from the resource timestamp to the prediction time.
- **Work-up-to-detection ratio** — the number of evaluations prompted per true event detected at the specified operating point.
- **Micro-F1** — an F1 score pooling classification counts over the diagnosis labels.

## Quotes

- “the format does not ensure semantic consistency” (main p. 2, Related work).
- “prospective trials are needed to demonstrate this” (main p. 5, Discussion, on whether accurate predictions improve care).

## Open Questions

- How much do clinical notes add when assessed within the same population and at the same prediction cutoff?
- How should models trained at one institution be adapted and evaluated at a different institution?
- What changes in clinical decisions or outcomes arise when the predictions are used prospectively?
