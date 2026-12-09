---
title: "High-performance medicine: the convergence of human and artificial intelligence"
type: source
tags: [healthcare, clinical-validation, deep-learning, diagnostic-accuracy, workflow, safety]
created: 2026-11-26
last_updated: 2026-11-26
status: draft
sources: [topol2019highperformancemedicine]
citation_key: topol2019highperformancemedicine
doi: "10.1038/s41591-018-0300-7"
year: 2019
category: health-bio
architecture_family: other
paradigm: other
venue: "Nature Medicine 25(1), 44–56"
key_innovation: "This review frames medical AI around clinicians, health systems and patients, and calls for prospective clinical validation before implementation."
lineage: []
---
> **Status: `draft` (has not passed the checks).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# High-performance medicine: the convergence of human and artificial intelligence (2019)

## TL;DR

Topol reviews how AI could support clinicians interpreting images, health systems anticipating events and managing workflow, and patients using their own data. The review's central distinction is between performance on an evaluation dataset and evidence that AI helps in actual care. It argues for clinical validation before rollout and for combining the strengths of clinicians and machines (pp. 44–45, 50–52).

## 🎓 For the newcomer

- **Intuition.** A system can flag a suspicious image in a test set. To know whether it helps in a clinic, follow what happens next. Can staff obtain usable images? Who acts on the flag? Do earlier referrals help, and how many unnecessary evaluations follow? The review uses clinical examples to show why those questions need separate evidence (pp. 45, 47, 50, 52).
- **Prerequisites.** [Convolution](../concepts/convolution.md) helps explain how image models detect local patterns. A reference standard supplies the labels against which predictions are compared. Sensitivity measures the share of reference-positive cases detected, and specificity measures the share of reference-negative cases correctly dismissed. An ROC curve shows how the true-positive and false-positive rates change with the score threshold (pp. 44–45, 47).
- **Analogy.** An epidemiologist might show that a risk score ranks people who will and will not be admitted. To study the effect of using that score, define the response to an alert and compare the outcomes under that workflow with outcomes under usual care. This analogy illustrates the review's gap between prediction and impact. The review itself proposes a validation sequence in Fig. 4 rather than a single study design (pp. 48–50, 52).
- **Why it mattered.** The review brought image interpretation, hospital prediction and patient-facing tools into one clinical evaluation argument. Its proposed sequence helps a reader ask what evidence is still needed before a promising example changes practice (pp. 44–45, 50–52).

## Background

Topol juxtaposes growing health expenditure and persistent problems in care with a rise in data from images, biosensors, sequencing and electronic records. He presents pattern recognition as a way to use data that clinicians could not feasibly process unaided, with labeled datasets and increased computing capacity supporting deep learning. Box 1 introduces multilayer neural networks and flags the limited relevance of results obtained on previously collected data to real-world care (pp. 44–45).

## Method

This is a review article. It organizes examples of model development and evaluation around the user and setting of each application.

- **Clinicians (pp. 44–48, Table 1).** Deep neural networks learn image patterns from labeled examples. The cited studies compare algorithm outputs with expert decisions or reference labels in settings including radiology, pathology, dermatology and ophthalmology. Topol highlights clinician-plus-algorithm reading in pathology alongside studies that compare each separately.
- **Health systems (pp. 48–49, Table 3).** Machine-learning models use electronic health records to predict outcomes such as mortality, readmission and sepsis. Topol discusses how predictions might inform resource allocation and distinguishes cohort-level discrimination from the accuracy of an individual's estimated risk. The section also describes ambient sensing and remote monitoring as possible ways to support safety.
- **Patients (pp. 49–50, Fig. 3).** Wearables and smartphone tools could give patients information or guidance outside visits. Topol contrasts practical examples, such as a watch prompting an ECG after a detected signal change, with a proposed virtual coach that would combine multiple data types and medical knowledge.
- **Upstream biomedical research (pp. 50–51).** The review also surveys uses in research, including predicting fluorescent labels from microscopy images. It separates this setting from the evidence and oversight needed to implement AI in patient care.

Figure 4 moves from testing a model on data to validating it in real-world medicine and then implementing it. The review calls for peer-reviewed publication and clinical validation before use in patient care. It also highlights the consequences of deploying faulty recommendations at scale, unrepresentative training data, unequal access, limited transparency, and privacy and security risks (pp. 50–52).

## Results

Selected results are transcribed at the precision used **in Topol's review**, which discusses separate studies with different tasks, designs and metrics. Page numbers use the journal pagination.

| Example | Result reported in the review | Evaluation context |
|---|---|---|
| Cranial CT screening, Titano et al. (ref. 27, pp. 44–45) | **1.2 versus 177 seconds** for the algorithm and radiologists, respectively | The timing comes from a simulated prospective study using cases from the dataset. The review also reports poorer screening diagnostic accuracy for the algorithm than for humans. |
| Primary-care diabetic retinopathy, Abramoff et al. (ref. 31, p. 47) | **900** enrolled, **819** with analyzable images. Sensitivity **87%**, specificity **91%** among those with analyzable images. | The endpoint was detection of more than mild diabetic retinopathy. The prospective trial evaluated the system in primary care clinics. |
| Hospital outcome prediction, Rajkomar et al. (ref. 96, p. 48, Table 3) | AUC **0.93** for in-hospital mortality, **0.75** for unplanned readmission and **0.85** for prolonged length of stay | These are the three values linked to those outcomes by the table footnote. Topol presents the hospital prediction literature here as retrospective. |

The review also describes a pathology reader study of breast cancer micrometastases in which the combined human and algorithm reading had the best accuracy and the algorithm sped up slide review (ref. 35, p. 46). For a different workflow, it cautions that smartwatch alerts in a younger population at low risk for atrial fibrillation could generate unnecessary evaluations (p. 50). The review treats both accuracy and downstream consequences as relevant to clinical deployment.

## Figures

[figure-extract-deferred] Figures are described from their captions and in-figure labels, checked on annotation-safe page renders. Raster exports are deferred for these conceptual illustrations.

Source — Eric J. Topol (2019), *High-performance medicine: the convergence of human and artificial intelligence*, Figs. 1–5 and Tables 1–3. Figure credit — Debbie Maizels/Springer Nature.

- **Fig. 1 (p. 45).** A schematic neural network with an input layer, hidden layers and an output layer.
- **Fig. 2 (p. 48).** Examples across the lifespan, including newborn genome interpretation, clinical image reading and inpatient outcome prediction.
- **Fig. 3 (p. 49).** A proposed virtual medical coach uses inputs such as medical history, sensor data and the literature to provide individualized guidance.
- **Fig. 4 (p. 50).** The proposed path runs from in-silico validation through real-world clinical validation to implementation. The diagram marks publication at the first two stages.
- **Fig. 5 (p. 51).** The driving analogy uses increasing levels of automation to illustrate changes in the role of human backup. The caption identifies complementary clinician and machine functions as the objective.
- **Tables 1–2 (p. 46).** Table 1 lists peer-reviewed comparisons with doctors by specialty and marks prospective studies with an asterisk. Table 2 lists regulatory examples by company, date and indication as presented in the 2019 review.
- **Table 3 (p. 48).** Selected prediction study results. Its footnote maps the three AUCs above to their corresponding outcomes.

## Key innovation

The review's contribution is a clinical framing. It connects three settings for AI use to a concrete evidence question about what happens when predictions enter care. It places prospective validation and clinician–machine cooperation at the center of that argument (pp. 44–45, 50–52).

## Lineage

The review synthesizes earlier studies and clinical arguments. It attributes the term “AI chasm” to Keane and Topol's earlier discussion (p. 45, ref. 30); the paper cites that framing when explaining the evidence gap. It makes no per-work derivation claim for a new method.

## Connections

- [Esteva et al.](src-skin-cancer-classification-2017.md) and [Gulshan et al.](src-diabetic-retinopathy-2016.md) are imaging studies cited by the review (refs. 47 and 51). Their source pages give study-specific endpoints and test conditions.
- [Rajkomar et al.](src-fhir-ehr-prediction-2018.md) is a hospital prediction study summarized in Table 3 (ref. 96). Its source page distinguishes hospitalizations from unique patients and breaks out metrics by hospital and prediction time.
- [DECIDE-AI](src-decide-ai-2022.md) is a later reporting guideline for early live evaluation of decision support. [TRIPOD+AI](src-tripod-ai-2024.md) is later guidance for reporting clinical prediction model studies.

## Common confusions

- **Discrimination and patient benefit.** ROC AUC summarizes separation of positive and negative cases across thresholds. To establish patient benefit, evaluate the actions that the model actually triggers and their effects in the intended care setting (pp. 45, 48–49, 52).
- **Reader performance and clinical workflow.** A comparison on a selected set of images addresses a task under test conditions. Workflows also involve acquiring usable images, considering other information, making a decision and arranging follow-up (pp. 44–47).
- **A narrow autonomous task and automation across care.** The primary-care retinopathy example concerns a defined diagnostic output. Fig. 5 and the closing discussion describe broader clinical care as an interplay of machine assistance and human oversight (pp. 47, 51–52).

## Glossary terms

- **Deep neural network (DNN)** — a neural network with multiple layers that transform inputs before generating an output (Box 1 and Fig. 1).
- **ROC AUC** — area under the receiver operating characteristic curve, a measure of discrimination across score thresholds (pp. 44–45).
- **In silico validation** — evaluation using data in a computational setting, preceding clinical validation in the sequence proposed in Fig. 4.
- **AI chasm** — the gap between measured algorithm performance and demonstrated clinical efficacy (p. 45).

## Quotes

> “Validation of the performance of an algorithm in terms of its accuracy is not equivalent to demonstrating clinical efficacy.”

— p. 45, Radiology discussion.

## Open Questions

- In an EHR prediction study, what action follows a high-risk alert, who takes it, and what comparator would estimate its effect on care?
- Which outcomes capture the benefit of earlier detection together with the burden of false-positive referrals and unusable images?
- How would prospective evaluation check performance and access across populations and settings, and who would supervise decisions after rollout?
