---
title: "High-performance medicine: the convergence of human and artificial intelligence"
type: source
tags: [healthcare, clinical-validation, deep-learning, diagnostic-accuracy, workflow, safety]
created: 2026-11-26
last_updated: 2026-12-28
status: cross-verified
sources: [topol2019highperformancemedicine]
citation_key: topol2019highperformancemedicine
doi: "10.1038/s41591-018-0300-7"
year: 2019
category: health-bio
architecture_family: other
paradigm: other
task: clinical-ai-evaluation-review
venue: "Nature Medicine 25(1), 44–56"
key_innovation: "This review frames medical AI around clinicians, health systems and patients, and calls for prospective clinical validation before implementation."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-13
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-13
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# High-performance medicine: the convergence of human and artificial intelligence (2019)

## TL;DR

Topol reviews how AI could support clinicians interpreting images, health systems anticipating events and managing workflow, and patients using their own data. The review's central distinction is between performance on an evaluation dataset and evidence that AI helps in actual care. It argues for clinical validation before rollout and for combining the strengths of clinicians and machines (pp. 44–45, 50–52).

## 🎓 For the newcomer

- **Intuition.** A system can flag a suspicious image in a test set. To know whether it helps in a clinic, follow what happens next. Can staff obtain usable images? Who acts on the flag? Do earlier referrals help, and how many unnecessary evaluations follow? The review's examples bear on some of these questions: unusable images (p. 47), unnecessary evaluations after false alerts (p. 50) and the gap between accuracy and clinical efficacy (p. 45). The other questions are this page's framing; the review calls for prospective validation before implementation (p. 52).
- **Prerequisites.** [Convolution](../concepts/convolution.md) helps explain how image models detect local patterns. A reference standard supplies the labels against which predictions are compared. Sensitivity measures the share of reference-positive cases detected, and specificity measures the share of reference-negative cases correctly dismissed. An ROC curve shows how the true-positive and false-positive rates change with the score threshold. These definitions are general background: the review reports sensitivity and specificity values (p. 47) and describes the ROC as a plot of true-positive versus false-positive rates whose AUC “is used to express the level of accuracy” (p. 44).
- **Analogy.** An epidemiologist might show that a risk score ranks people who will and will not be admitted. To study the effect of using that score, define the response to an alert and compare the outcomes under that workflow with outcomes under usual care. This analogy illustrates the review's gap between prediction and impact. The review itself proposes a validation sequence in Fig. 4 rather than a single study design (pp. 48–50, 52).
- **Why it mattered.** The review brought image interpretation, hospital prediction and patient-facing tools into one clinical evaluation argument. Its proposed sequence helps a reader ask what evidence is still needed before a promising example changes practice (pp. 44–45, 50–52).

## Background

Topol juxtaposes growing health expenditure and persistent problems in care with a rise in data from images, biosensors, sequencing and electronic records. He presents pattern recognition as a way to use data that clinicians could not feasibly process unaided, with labeled datasets and increased computing capacity supporting deep learning. Box 1 introduces multilayer neural networks. It notes that, except for games and self-driving cars, a major limitation to interpreting claims of suprahuman performance is that the analyses use previously generated data in silico, not prospective evaluation in real-world clinical conditions (pp. 44–45).

## Method

This is a review article. It organizes examples of model development and evaluation around the user and setting of each application.

- **Clinicians (pp. 44–48, Table 1).** Deep neural networks learn image patterns from labeled examples. The cited studies compare algorithm outputs with expert decisions or reference labels in settings including radiology, pathology, dermatology and ophthalmology. Topol highlights clinician-plus-algorithm reading in pathology alongside studies that compare each separately.
- **Health systems (pp. 48–49, Table 3).** Machine-learning models use electronic health records to predict outcomes such as mortality, readmission and sepsis. Topol discusses how predictions might inform resource allocation and distinguishes cohort-level discrimination from the accuracy of an individual's estimated risk. He also notes the potential to overfit small samples, the absence of κ-fold cross-validation (the review's spelling of k-fold, not the kappa agreement statistic) in most of these publications, the debate over AUC because it ignores actual probability values, and, for biological-age prediction, inputs that omit unstructured clinician notes and other modalities (pp. 48–49). The section also describes ambient sensing and remote monitoring as possible ways to support safety, noting that remote monitoring had not yet had algorithmic development or prospective testing (p. 49).
- **Patients (pp. 49–50, Fig. 3).** Wearables and smartphone tools could give patients information or guidance outside visits. Topol contrasts practical examples, such as a watch prompting an ECG after a detected signal change, with a proposed virtual coach that would combine multiple data types and medical knowledge.
- **Upstream biomedical research (pp. 50–51).** The review also surveys uses in research, including in silico labeling (Christiansen et al., ref. 143), which predicts fluorescent labels from microscopy images. This use of “in silico” means computational prediction, not the validation stage of Fig. 4. It separates this setting from the evidence and oversight needed to implement AI in patient care.

Figure 4 moves from testing a model on data to validating it in real-world medicine and then implementing it. The review calls for peer-reviewed publication and clinical validation before use in patient care. It also highlights the consequences of deploying faulty recommendations at scale, unrepresentative training data, unequal access, limited transparency, and privacy and security risks (pp. 50–52).

## Results

Selected results are transcribed at the precision used **in Topol's review**, which discusses separate studies with different tasks, designs and metrics. Page numbers use the journal pagination.

| Example | Result reported in the review | Evaluation context |
|---|---|---|
| Cranial CT screening, Titano et al. (ref. 27, pp. 44–45) | **1.2 versus 177 seconds** for the algorithm and radiologists, respectively | The timing comes from a simulated prospective study using cases from the dataset. The review also reports poorer screening diagnostic accuracy for the algorithm than for humans. |
| Primary-care diabetic retinopathy, Abramoff et al. (ref. 31, p. 47) | **900** enrolled, **819** with analyzable images. Sensitivity **87%**, specificity **91%** among those with analyzable images. | The prospective trial assessed patients with diabetes but no known retinopathy in primary care clinics. The review reports that it led to FDA approval for autonomous detection of ‘more than mild’ diabetic retinopathy. It notes that the accuracy was not as good as in the in silico studies discussed earlier in the review, “which should be anticipated”, that the algorithm was locked for testing, and that the extent of uptake was unknown. |
| Hospital outcome prediction, Rajkomar et al. (ref. 96, p. 48, Table 3) | AUC **0.93** for in-hospital mortality, **0.75** for unplanned readmission and **0.85** for prolonged length of stay | These are the three values linked to those outcomes by the table footnote. Topol presents the hospital prediction literature here as retrospective. |

The review also describes what it calls the first prospective study to test a pathology-slide algorithm in a real clinical setting: six pathologists and a deep neural network identified breast cancer micrometastases, the combined pathologist and algorithm reading had the best accuracy, and the algorithm markedly sped up slide review (ref. 35, p. 46; starred as prospective in Table 1). For a different workflow, it cautions that smartwatch alerts in a younger population at low risk for atrial fibrillation could generate unnecessary evaluations (p. 50). The review treats both accuracy and downstream consequences as relevant to clinical deployment.

## Figures

[figure-extract-deferred] Figures are described from their captions and in-figure labels, checked on annotation-safe page renders. Raster exports are deferred for these conceptual illustrations.

Source: Topol (2019), *High-performance medicine: the convergence of human and artificial intelligence*, Figs. 1–5 and Tables 1–3 (this attribution covers every item below). Figure credit: Debbie Maizels/Springer Nature.

- **Fig. 1 (p. 45).** A schematic neural network with an input layer, hidden layers and an output layer.
- **Fig. 2 (p. 48).** Examples of AI applications across the human lifespan, including genome interpretation for sick newborns, assisted reading of scans, slides and lesions, and prediction of in-hospital death.
- **Fig. 3 (p. 49).** A proposed virtual medical coach uses inputs such as medical history, sensor data and the literature to provide individualized guidance.
- **Fig. 4 (p. 50).** The proposed path runs from in silico validation through real-world clinical validation to implementation. The diagram marks publication at the first two stages and places FDA and CMS approval at the clinical-validation stage.
- **Fig. 5 (p. 51).** The driving analogy uses increasing levels of automation to illustrate changes in the role of human backup. The caption identifies complementary clinician and machine functions as the objective.
- **Tables 1–2 (p. 46).** Table 1 lists peer-reviewed comparisons with doctors by specialty and marks prospective studies with an asterisk. Table 2 lists regulatory examples by company, date and indication as presented in the 2019 review.
- **Table 3 (p. 48).** Selected prediction study results. Its footnote maps the three AUCs above to their corresponding outcomes.

## Key innovation

The review's contribution is a clinical framing. It connects three settings for AI use to a concrete evidence question about what happens when predictions enter care. It places prospective validation and clinician–machine cooperation at the center of that argument (pp. 44–45, 50–52).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (reviews) AlexNet: The review describes AlexNet’s record-low error rate on ImageNet as a milestone in the wider acceptance of deep learning.
- [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md) (reviews) Deep learning for diabetic retinopathy: The review describes the study on diabetic retinopathy: a neural network was trained on photographs of the retina labelled by ophthalmologists, and its grading of diabetic eye disease was then compared with that of ophthalmologists.
- [src-fhir-ehr-prediction-2018](src-fhir-ehr-prediction-2018.md) (reviews) Deep learning with electronic health records (FHIR): The review lists the work of Rajkomar and co-authors among the algorithms that predict clinical outcomes from electronic health records, here death in hospital, unplanned readmission, a prolonged stay and discharge diagnoses, and notes that all such reports are retrospective.
- [src-skin-cancer-classification-2017](src-skin-cancer-classification-2017.md) (reviews) Skin cancer classification with deep networks: The review describes the study on skin cancer as one in which an algorithm that classifies skin cancer from images at least matched dermatologists, and adds that it was not carried out in a clinical setting.
- [src-decide-ai-2022](src-decide-ai-2022.md) (related) DECIDE-AI: Both deal with testing medical AI in real care before wide use. The review calls for clinical validation before AI is introduced; DECIDE-AI is a reporting guideline for the early, small-scale clinical evaluation of AI decision support.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (related) TRIPOD+AI: The review calls for rigorous validation of clinical AI in real care. TRIPOD+AI guides reporting of studies that develop or evaluate clinical prediction models.
- [clinical-ai-deployment-and-safety](../concepts/clinical-ai-deployment-and-safety.md) (related) Clinical AI deployment and safety: The review says that the accuracy of an algorithm is not the same as proof that it works in medical practice. It asks for published results and validation in real-world medicine before such a system is used in care.

## Common confusions

- **Discrimination and patient benefit.** ROC AUC summarizes separation of positive and negative cases across thresholds. The review adds that AUC ignores actual probability values and may mislead about the sensitivity and specificity values of clinical interest (p. 49); compare the “Discrimination and clinical benefit” entry on [src-fhir-ehr-prediction-2018](src-fhir-ehr-prediction-2018.md) and the “Operating point” glossary entry on [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md). To establish patient benefit, evaluate the actions that the model actually triggers and their effects in the intended care setting (pp. 45, 48–49, 52).
- **Reader performance and clinical workflow.** A comparison on a selected set of images addresses a task under test conditions. Workflows also involve acquiring usable images, considering other information, making a decision and arranging follow-up (pp. 44–47).
- **A narrow autonomous task and automation across care.** The primary-care retinopathy example concerns a defined diagnostic output. Fig. 5 and the closing discussion describe broader clinical care as an interplay of machine assistance and human oversight (pp. 47, 51–52).

## Glossary terms

- **Deep neural network (DNN)** — a neural network with multiple layers that transform inputs before generating an output (Box 1 and Fig. 1).
- **ROC AUC** — area under the receiver operating characteristic curve, a summary of how well scores separate positive from negative cases across thresholds (discrimination, the standard term). The review says AUC “is used to express the level of accuracy” and that ROC and AUC metrics are not necessarily indicative of clinical utility (pp. 44–45).
- **In silico validation** — evaluation of an algorithm on previously generated data, not prospectively in real-world clinical conditions (Box 1, p. 45). It is the first stage of the sequence proposed in Fig. 4, before clinical validation in real-world medicine. The review's “in silico labeling” (p. 50) is a different use of the term.
- **AI chasm** — the gap between measured algorithm performance and demonstrated clinical efficacy (p. 45). The review credits the term to an earlier article by Keane and Topol (ref. 30).

## Quotes

> “Validation of the performance of an algorithm in terms of its accuracy is not equivalent to demonstrating clinical efficacy.”

— p. 45, Radiology discussion.

## Open Questions

- In an EHR prediction study, what action follows a high-risk alert, who takes it, and what comparator would estimate its effect on care?
- Which outcomes capture the benefit of earlier detection together with the burden of false-positive referrals and unusable images?
- How would prospective evaluation check performance and access across populations and settings, and who would supervise decisions after rollout?
