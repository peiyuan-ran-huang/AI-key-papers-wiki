---
title: "EHR foundation model"
type: concept
tags: [EHR, health-bio, foundation-model, transformer, self-supervised, LLM, clinical-prediction, external-validation]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [rajkomar2018ehr, wang2025lifeclock, shmatko2025delphi, liao2025ehrr1, urbut2026aladynoulli, hegselmann2026ehrencoders, liu2026mochiagent, liu2026oncoformer]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# EHR foundation model

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the eight in `sources:`); it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is *inherited* rather than freshly run (`cross_model_verified_by: provenance-chain`, carried from the eight cited pages; no independent-model pass is made on this page itself). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it.

## In short

An electronic health record (EHR) holds a patient's coded events, such as diagnoses, drugs and laboratory tests. The page on [Hegselmann et al. (2026)](../sources/src-llm-ehr-encoders-2026.md) defines an EHR foundation model as a model pretrained on unlabelled sequences of EHR codes, whose internal states are then reused for many tasks. This page starts from that definition and widens it to models pretrained on visits with laboratory values (*this page's reading*), because three of the papers here work that way.

The eight papers are not eight such models. Three pretrain a model on patients' visits and then fine-tune it. One, Delphi-2M, is trained on disease histories to predict the next event. One borrows a language model trained on general text. One continues the training of a language model on hospital data. One is a statistical model without a neural network, and one is an earlier study that trained directly on outcomes. They also ask different questions of different people, so their results are not ranked here.

## 🎓 For the newcomer

- **Intuition.** A usual risk model is built for one outcome: choose predictors, collect labelled cases, fit. A foundation model splits the work in two. First it learns the general patterns of many records from a task that needs no outcome label, such as guessing a hidden laboratory value. This stage is called *pretraining*. Then a smaller step adapts it to an outcome, such as future diabetes. This is often called *fine-tuning*, and the added output part is called a *head*.
- **What to know first.** [self-supervised-learning](self-supervised-learning.md) explains training without outcome labels. [fine-tuning](fine-tuning.md) explains the second step. [embedding-space](embedding-space.md) explains how a patient becomes a list of numbers. [language-model](language-model.md) explains models that predict the next piece of text. From epidemiology you need discrimination, calibration, and internal and external validation.
- **Analogy (an analogy, not an identity).** The page on [LifeClock](../sources/src-ehrformer-lifeclock-2025.md) compares pretraining with building a data-driven health index, such as a frailty index, before anyone's outcome is known, and relating that index to disease only afterwards. The analogy stops there: these models are neural networks, not a chosen list of items with weights.
- **Why it matters.** If one pretrained model can serve many outcomes, each new outcome may need less work (*this page's reading*). Whether that holds has to be shown against simple baselines and in new populations. The sections below give some of the comparisons and tests in new populations that the papers report.

## Which papers use the name

The papers do not all use the label, or use it in one sense. This table says where it appears.

| Paper | What was built or tested | Is it called a foundation model? |
|---|---|---|
| [Rajkomar et al. (2018)](../sources/src-fhir-ehr-prediction-2018.md) | An average of three kinds of model, trained on known outcomes, separately in each hospital | The term is not on its source page |
| [EHRFormer, in LifeClock (2025)](../sources/src-ehrformer-lifeclock-2025.md) | A transformer pretrained on sequences of visits, then fine-tuned for diseases | Yes, its source page describes it so |
| [Delphi-2M (2025)](../sources/src-delphi-2m-2025.md) | A modified GPT-2 that models disease histories | Not on its own source page. Hegselmann et al. cite it among EHR foundation models |
| [EHR-R1 (2025)](../sources/src-ehr-r1-2025.md) | General Qwen language models trained further on hospital data | Yes, but in another sense. The title says "Foundational Language Model" and the Discussion "A robust and generalizable foundation model": a general language model trained further on records |
| [ALADYNOULLI (2026)](../sources/src-aladynoulli-2026.md) | A Bayesian model of hidden disease "signatures", with no neural network | No. The paper sets its model against generative transformer models of disease history such as Delphi-2M |
| [Hegselmann et al. (2026)](../sources/src-llm-ehr-encoders-2026.md) | A test of general language models as readers of records | The term is used for the comparator, CLMBR-T-Base |
| [MoChiFormer, in MoChiAgent (2026)](../sources/src-mochiagent-2026.md) | A transformer pretrained on visits of mothers and infants, then fine-tuned | Yes. Its source page warns that this does not mean pretraining on broad, general data |
| [Oncoformer (2026)](../sources/src-oncoformer-2026.md) | A transformer pretrained on visits, with chest X-rays where available, then given task heads | The term is not on its source page |

A *transformer* is the kind of neural network from which the language models in these papers are built. [self-attention](self-attention.md) explains how it relates the parts of a sequence to each other.

## How a record becomes model input

A model needs the record in a regular form. The papers take four routes (*this page's grouping*).

1. **The broad record as tokens.** A *token* is one unit that the model reads. Rajkomar et al. mapped each hospital's tables to FHIR, a standard for exchanging health data, and put the entries in time order. Attributes became tokens, and notes, available at one of the two hospitals, were split into words. FHIR gives consistent containers, but local codes can remain inside them.
2. **A sequence of codes.** Delphi-2M reads the first record of each top-level ICD-10 diagnosis with the age at that time. Sex, body mass index, smoking and alcohol are inputs that it does not predict. ALADYNOULLI uses the age at first diagnosis for 348 disease groups, together with polygenic risk scores, sex and genetic principal components. CLMBR-T-Base reads clinical codes from a fixed vocabulary of 26,249.
3. **A sequence of visits.** EHRFormer, MoChiFormer and Oncoformer turn each visit into a row of values. Continuous results are cut into bins, and a missing value has a code of its own. MoChiFormer adds structured record fields. Oncoformer adds a chest X-ray when there is one.
4. **The record as text.** Hegselmann et al. write each code as its plain-language description, one per line. They keep only the most recent occurrence of each code and cut the text at 8192 tokens. EHR-R1 receives the history as formatted text. For its MIMIC-IV data that history covers at most 24 hours.

At least two of these routes leave something out (*this page's reading*). A fixed vocabulary cannot read codes that it has never seen. When CLMBR-T-Base was applied to UK Biobank, only 7969 of 50,702 unique codes (16%) could be mapped to it, and these covered 25% of the events. The text route does not depend on a fixed medical vocabulary, but its simple list drops earlier occurrences of the same code.

## What is pretrained, and on whom

- **Filling in hidden values.** EHRFormer hides 50% of the valid test results of a visit and predicts them for that visit and the next one. It adds further goals, among them estimating age from the records of healthy people only. It was pretrained on subsets of a corpus of 9,680,764 people from Chinese hospitals. Oncoformer also hides 50% of the valid results. Its development used COMPASS-Main, with 2,810,742 patients. MoChiFormer rebuilds hidden features. It was developed on 1,064,733 mothers and 393,375 infants from two Chinese centres, and pretraining used only patients of the training split.
- **Predicting what comes next.** Delphi-2M learns which event comes next and when. It was trained on 402,799 UK Biobank participants and has 2.2 million parameters (adjustable numbers in the network). CLMBR-T-Base learns the next code. It was trained on 2.57 million records from Stanford Medicine and has 141 million parameters.
- **Borrowing a language model.** In the main experiments of Hegselmann et al., the language model is not trained on the study's patients at all. It turns the text into a vector, and only a logistic regression is fitted to the study data.
- **Training a language model further.** EHR-R1 starts from Qwen models and continues in three stages on data built from MIMIC-IV, a hospital database. Part of the training answers carry a written rationale. GPT-4o wrote these rationales with the correct answer in view, and only for the decision-making tasks.
- **No pretraining stage described.** Rajkomar et al. fitted their models to outcomes within each hospital. ALADYNOULLI is fitted to diagnosis histories through a likelihood.

## What the papers measure

Most results here are areas under the ROC curve (AUROC or AUC). *General background:* this is the chance that a person with the outcome gets a higher score than a person without it, and 0.5 is no better than chance. It measures ranking. It does not say whether a predicted risk of 10% is right (calibration), or whether using the model helps patients.

| Paper | Outcomes | Time frame |
|---|---|---|
| Rajkomar et al. | Death in hospital, unplanned readmission, long stay, discharge diagnoses | One hospital stay; readmission within 30 days |
| EHRFormer | Age estimated from routine data; current and future disease | Current visit; later disease, including 5-year and 10-year incidence |
| Delphi-2M | Rates of more than 1,000 diseases, and death | Next event; a later test with a one-year gap; simulated futures |
| EHR-R1 | 24 tasks on what is recorded next; 18 risk tasks such as death and readmission | Next recorded event; risks over set periods, such as readmission within 30 or 60 days |
| ALADYNOULLI | Diagnosis; 348 diseases modelled, AUCs for 28 in the main prediction figure | 1 year and 10 years |
| Hegselmann et al. | EHRSHOT: 15 tasks, from long stay to laboratory results. UK Biobank: hospitalisation, death and 23 diagnoses | UK Biobank: described as one-year risk, predicted at recruitment |
| MoChiFormer | Diseases of mothers and infants; gestational, fetal and infant age; missing laboratory values | Current visit; later disease |
| Oncoformer | Cancer detection, stage, treatment response, recurrence-free survival | At diagnosis; before diagnosis (six-month and one-year tasks, last 90 days removed); before treatment, for later response and recurrence |

**In these three examples, detecting scores higher than predicting.** Finding a disease that is present at the visit is a different question from predicting one that comes later. Each row below stays within one study and one data set. The rows cannot be compared with each other, because diseases, people and timing rules differ.

| Study and data | Outcome | AUROC, present disease | AUROC, later disease |
|---|---|---|---|
| EHRFormer, internal test cohort | Diabetes | 0.976 | 0.898 |
| MoChiFormer, internal held-out cohort | Gestational diabetes | 0.910 | 0.785 |
| Oncoformer, COMPASS-Replication | Any cancer | 0.956 | 0.869, one-year task |

Oncoformer's one-year task uses data from 365 to 91 days before diagnosis, so it is not a forecast made a full year ahead. MoChiFormer's paper does not state how long an interval it left out for its headline value. EHRFormer's source page states no excluded interval.

**Looking further ahead gave lower values in two UK Biobank studies, but not in every study here.** ALADYNOULLI's AUC for atherosclerotic cardiovascular disease, predicted at enrolment, was 0.881 for 1-year outcomes and 0.733 for 10-year outcomes. The paper describes the 10-year figure in two ways, one of them a predicted 1-year risk checked against 10-year outcomes. Delphi-2M's average AUC fell from 0.76 to 0.70 when the last 10 years before the outcome were left out. The first pair is for one disease and the second is an average over many, so the two pairs cannot be compared. EHRFormer did not show such a fall: its AUCs ranged from 0.80 to 0.90 for five-year incidence and from 0.81 to 0.91 for ten-year incidence.

**"Correct" can mean "what was recorded".** In EHR-R1's decision-making tasks, the right answer is the content of the next recorded event. A high score means agreement with the care that was given, not that the care was appropriate.

## Internal and external validation

On this page, internal validation means testing on people held out from the same source as the training data. External validation means testing on people from another source. In these papers "external" covers three different things (*this page's grouping*).

- **The trained model is tested on new people.** Delphi-2M was applied to 1.93 million people in Danish registers without retraining. The average AUC was 0.67, against 0.69 in the longitudinal UK Biobank test. That UK Biobank test looked at a later period, but it covered all participants still alive at the cut-off date, so it includes people used for training (*this page's reading*). EHRFormer was tested in a fifth hospital cohort and in UK Biobank; its source page calls this external validation and does not say whether any part was fitted again. MoChiFormer was tested in a hospital in Dazhou, China, and Oncoformer in COMPASS-Replication, a separate Chinese cohort. One of EHR-R1's two zero-shot tests used EHRSHOT, records from Stanford, without training on it. The other, MIMIC-IV-CDM, comes from the same database as the training data, and the paper does not say whether its patients were kept out of training.
- **The pretrained part is carried over, the last step is fitted again.** In Hegselmann et al., the logistic regressions for UK Biobank were fitted on UK Biobank labels. This tests whether the representation transfers, not whether a finished prediction model does. Oncoformer reports both kinds of test in UK Biobank. For future lung cancer the AUROC was 0.742 with the unchanged model, 0.787 after fine-tuning a head, and 0.708 for a reference model trained in UK Biobank. For future breast cancer the values were 0.730, 0.772 and 0.758, so there the unchanged model was below the reference.
- **The method is repeated elsewhere.** ALADYNOULLI was fitted again in two other cohorts, Mass General Brigham and All of Us. Its signatures were replicated there, but its Methods say that no prediction tasks were run in them. Rajkomar et al. did not do external validation in the sense used here: they trained and tested within each of two hospitals, so how a fitted model transfers to a new site stays open.

## Compared with simpler methods

The answer depends on the study and on the baseline. Each comparison below is within one study, and the list is a selection.

- **Rajkomar et al.** For death in hospital, predicted 24 hours after admission at Hospital A, the ensemble had an AUROC of 0.95. A clinical early-warning score had 0.85. Logistic regression with the broad feature set had 0.93.
- **Hegselmann et al.** On EHRSHOT with all training data, the average AUROC was 0.769 for the EHR foundation model CLMBR-T-Base, 0.769 for the language-model route, and 0.777 for a baseline that counts events. In UK Biobank the values were 0.736, 0.751 and 0.708. The paper did not test the overall differences. CLMBR-T-Base was trained on data from the same hospital system as EHRSHOT. In UK Biobank, the language model fell to 0.743 when it was limited to codes that CLMBR-T-Base can read, and the authors attribute part of its gain to reading more codes. The language model was slow: encoding EHRSHOT took almost 22 hours, against about 6 minutes for CLMBR-T-Base.
- **EHRFormer.** For future diabetes in the external hospital cohort, the AUROC was 0.911, against 0.837 for the machine-learning method XGBoost and 0.876 for a recurrent neural network.
- **Delphi-2M.** The paper reports results similar to routine risk scores for cardiovascular disease and dementia, and better than those used for death. For diabetes, the single marker HbA1c did better.
- **EHR-R1.** It scored well above general language models on the authors' own benchmark. The measure was F1, based on exact matches, for the decision-making tasks and AUROC for the risk tasks. The parts of the paper read for its source page describe no statistical test of these comparisons. On the decision-making tasks the settings differed: the other models chose from a list of candidate answers, while EHR-R1 wrote its answer freely.

## Limits

- **Who is in the data.** Delphi-2M's paper names healthy-volunteer bias in UK Biobank, whose participants include more white British citizens than the general population and are on average more affluent and educated. MoChiFormer's cohorts all come from China. The COMPASS cohorts of Oncoformer are regional, with more than 99% Asian participants.
- **Records show care as well as disease.** Delphi-2M predicted diseases that appear only in hospital records at rates ten times higher, on average, in people who had other hospital records. ALADYNOULLI's authors note that the first recorded code stands in for the date of diagnosis and often lags by several years for chronic conditions. The papers on MoChiFormer and Oncoformer name incomplete data and differences in testing practice as limits.
- **Prediction is not cause.** Delphi-2M's authors caution against reading its learned links as causal relationships that could be used to change future health. Oncoformer forecasts the response to the treatment that a patient received. Such a forecast does not show that another treatment would have been better.
- **Benefit to patients is still to be shown.** Rajkomar et al., and the authors of MoChiFormer and Oncoformer, call for prospective studies. Oncoformer adds a prospective pilot in people at high risk of colorectal cancer, which does not estimate performance in unselected screening.
- **Comparisons are confounded.** Hegselmann et al. say that their two main models differ in architecture, size and pretraining data at once, so the effect of each is hard to isolate.

## Common confusions

- **EHR foundation model and language model.** CLMBR-T-Base learned from health records. The language model in Hegselmann et al. learned from general text and reads the record only when it is used. EHR-R1 lies between them (*this page's reading*): a general language model that was then trained on records.
- **"Zero-shot".** For EHR-R1 and Oncoformer this means that the model was not trained on the new data set. EHR-R1's training had included some similar tasks, and Oncoformer had already been trained for the same cancer tasks. [zero-shot](zero-shot.md) mainly describes a stricter sense, a task without any task-specific training examples, and also records a broader one, use on unseen data sets.
- **"Generative".** Delphi-2M can sample possible future disease histories. ALADYNOULLI is "generative" in the statistical sense: it specifies a probability model from which histories could be simulated. It is not a generative AI model.
- **The agent and the predictor.** In MoChiAgent a language model passes questions to tools and writes the report. The predictions come from MoChiFormer.

## Connections

- [src-aladynoulli-2026](../sources/src-aladynoulli-2026.md) (grounded-in) ALADYNOULLI: The paper is the source for a statistical alternative: a model that combines diagnoses over time, age and inherited risk to find hidden patterns of disease. Its predictions are meant to complement models such as Delphi-2M.
- [src-delphi-2m-2025](../sources/src-delphi-2m-2025.md) (grounded-in) Delphi-2M: The paper is the source for treating a disease history much like a text: a design made for language is modified to learn how illnesses follow one another, and it predicts the rates of later diseases from earlier ones.
- [src-ehr-r1-2025](../sources/src-ehr-r1-2025.md) (grounded-in) EHR-R1: The paper is the source for a route that starts from language models: they are trained further in several stages on tasks made from health records, so that they can reason about a record and make predictions.
- [src-ehrformer-lifeclock-2025](../sources/src-ehrformer-lifeclock-2025.md) (grounded-in) LifeClock: EHRFormer learns from successive clinical visits. It uses routine health records and laboratory tests to estimate biological age and predict current and future risks of age-related diseases.
- [src-fhir-ehr-prediction-2018](../sources/src-fhir-ehr-prediction-2018.md) (grounded-in) Deep learning with electronic health records (FHIR): The paper is the source for feeding a patient's entire raw record to a neural network in a common data format, instead of picking a few variables, and for predicting hospital events such as death from it.
- [src-llm-ehr-encoders-2026](../sources/src-llm-ehr-encoders-2026.md) (grounded-in) LLMs as electronic health record encoders: The paper is the source for what the name means: a model first trained on health records without labels. It also compares such a model with general language models that read the record as plain text.
- [src-mochiagent-2026](../sources/src-mochiagent-2026.md) (grounded-in) MoChiAgent: MoChiFormer is the predictive engine of a health-record assistant built around a language model. It fills in missing laboratory values, learns representations of the records and helps estimate current and future disease risk.
- [src-oncoformer-2026](../sources/src-oncoformer-2026.md) (grounded-in) Oncoformer: The paper describes a model that reads routine laboratory tests and chest X-rays. It uses those inputs to detect cancer, infer its stage and group patients by treatment response and recurrence risk.
- [world-model](world-model.md) (contrasts-with) World model: A health-record foundation model is trained for reuse across clinical tasks, while a world model used in care predicts how a patient’s condition might change. A single model can do both.
- [src-tripod-ai-2024](../sources/src-tripod-ai-2024.md) (related) TRIPOD+AI: When a health-record model is used for clinical prediction, TRIPOD+AI explains what the study should report. Its guidance covers models built with regression or machine learning.
- [embedding-space](embedding-space.md) (related) Embedding space: A health-record model can turn a visit or a whole patient into a list of numbers. Such lists form an embedding space, and a small additional model can use them to predict an outcome.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: Several of these models are trained in two steps. Fine-tuning is the second: a model that has already learned the general patterns of many records is trained further for one outcome, such as a later disease.
- [language-model](language-model.md) (related) Language model: Both can learn by predicting what comes next. A health-record foundation model starts from health records, while a language model starts from general text and can be trained further on such records, as EHR-R1 is.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: A health-record model can learn from unlabelled records by predicting missing laboratory values or the next recorded event. The records themselves provide the answers used for training.
- [transfer-learning](transfer-learning.md) (related) Transfer learning: Transfer learning is the wider strategy of training once on plenty of data and reusing the result for another task. A health-record model is built for such reuse, so that each new outcome may need less work.

## What the cited pages do not answer

- Which design is best. No cited page tests EHRFormer, Delphi-2M, MoChiFormer and Oncoformer together on the same people and outcomes. Pairwise comparisons exist: Oncoformer's paper retrained Delphi as a baseline, and ALADYNOULLI's paper compares itself with Delphi-2M's published results.
- Who first used the term "EHR foundation model", and whether there is an agreed definition.
- How much pretraining data is enough for a given outcome.
- Whether using such a model in routine care improves health.
