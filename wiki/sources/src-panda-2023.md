---
title: "Large-scale pancreatic cancer detection via non-contrast CT and deep learning"
type: source
tags: [PANDA, CT, CNN, transformer, segmentation, health-bio]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
sources: [cao2023panda]
citation_key: cao2023panda
doi: "10.1038/s41591-023-02640-w"
year: 2023
venue: "Nature Medicine 29, 3033–3043 (2023)"
category: health-bio
architecture_family: hybrid
paradigm: supervised
task: pancreatic-lesion-detection-and-diagnosis
key_innovation: "PANDA combines pancreas localization, lesion detection and lesion-subtype classification to assess pancreatic disease from non-contrast CT, using pathology labels and contrast-CT-derived lesion masks for training."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-16
audited_by: paper-audit-v0.19.2
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Large-scale pancreatic cancer detection via non-contrast CT and deep learning (2023)

## TL;DR

Cao et al. develop **PANDA**, a three-stage deep-learning system that detects and classifies pancreatic lesions on non-contrast CT. It combines segmentation and patient-level classification, is tested at multiple centers and in retrospective hospital cohorts, and is intended as a screening aid before diagnostic work-up. The study does not measure pancreatic-cancer mortality as an outcome (study-design inference; main PDF pp. 1–9, 12–15).

## 🎓 For the newcomer

- **Intuition.** An ordinary CT scan without injected contrast can contain subtle clues to a pancreatic lesion. PANDA first finds the pancreas, then asks whether a lesion is present, then assigns a lesion type when appropriate. The model learns from patients with pathology-confirmed lesions and from lesion outlines transferred from paired contrast-enhanced scans (main PDF pp. 2–3, 12–13; supplementary PDF pp. 7–8).
- **Prerequisites.** [Convolution](../concepts/convolution.md) helps explain the image-processing stages; [cross-attention](../concepts/cross-attention.md) and [self-attention](../concepts/self-attention.md) help explain how the memory branch combines lesion features. Sensitivity measures the fraction of actual positives detected; specificity measures the fraction of actual negatives ruled out. The paper reports both at particular operating points, separately from AUC (main PDF pp. 3, 12–14; supplementary PDF pp. 11–12).
- **Analogy (epidemiology; analogy only).** Think of Stage 1 as selecting an anatomical region for closer review, Stage 2 as a high-specificity triage test, and Stage 3 as a more detailed classification after a positive screen. This is an analogy about workflow, not a claim that the algorithm estimates causal effects or that its reported test accuracy guarantees population benefit (main PDF pp. 2–3, 9, 13–14).
- **Why it mattered.** The work tests whether a model trained with richer contrast-CT annotation can use only non-contrast CT at inference, including scans obtained for other clinical reasons. Its reader studies and retrospective deployment evaluation connect model metrics to radiology workflow, while leaving prospective benefit and broader population transportability open (main PDF pp. 2–9, 12–15).

## Background

Pancreatic ductal adenocarcinoma (PDAC) is often diagnosed late, but a low-prevalence disease requires strong control of false positives for broad screening. The authors target non-contrast CT scans already acquired in routine care, including some chest CT scans that capture part of the pancreas. They contrast this input with conventional contrast-enhanced CT, MRI and endoscopic ultrasound used for diagnostic assessment (main PDF pp. 1–2, 9).

The training cohort comprised 3,208 patients at the Shanghai Institution of Pancreatic Diseases. The paper distinguishes lesion detection (any pancreatic lesion versus normal), PDAC identification (PDAC versus non-PDAC plus normal), and differential diagnosis among PDAC and seven non-PDAC categories. These are different endpoints and their reported sensitivities should not be interchanged (main PDF pp. 2–3, 12–14).

## Method

**Training labels and images.** Lesion categories in the development and most evaluation cohorts were confirmed by surgery or biopsy; normal controls were assessed using at least two years of follow-up. In training, an experienced radiologist outlined lesions on paired contrast-enhanced CT, registered those outlines to the original non-contrast scans, then checked and edited the transferred masks. PANDA uses non-contrast CT at inference; its training annotations therefore use information unavailable in the inference image (main PDF pp. 2–3, 12; supplementary PDF pp. 7–8).

**Three-stage cascade.** Stage 1 uses a low-resolution 3D nnU-Net to localize the pancreas. Stage 2 uses a full-resolution nnU-Net backbone plus a patient-level classification head to detect abnormality while segmenting pancreas and lesion. Its loss is $`\mathcal{L}=\mathcal{L}_{\mathrm{seg}}+\alpha\mathcal{L}_{\mathrm{cls}}`$, with $`\alpha=0.3`$; the segmentation term combines Dice and voxel-wise cross-entropy loss. The Stage-2 decision threshold was chosen for 99% specificity on five-fold training cross-validation, then held for independent testing (main PDF pp. 3, 13; supplementary PDF p. 11).

**Subtype classification.** When a lesion is detected, Stage 3 combines a U-Net path with learnable memory tokens that interact with multi-level image features through cross-attention and self-attention. The main Methods describe 200 initialized memory tokens with 320 channels and eight lesion classes. Stage 2 and Stage 3 use five-fold model ensembles. A separate classifier distinguishes main/mixed-duct from branch-duct intraductal papillary mucinous neoplasm (IPMN) (main PDF pp. 13–14; supplementary PDF pp. 11–12).

**Adaptation and study design.** Training augmentation simulates a partly scanned pancreas for chest CT. After the first retrospective real-world cohort (RW1), the authors fine-tuned PANDA with 275 selected multicenter cases and 147 selected RW1 cases, emphasizing errors and adding acute pancreatitis; this evolved model, **PANDA Plus**, was evaluated in the second cohort (RW2). Thus RW1 and RW2 are neither one unchanged-model test nor a randomized comparison. The 33-reader non-contrast study reused the same 291 cases after at least a one-month washout with AI outputs shown in the second session; a separate 15-specialist study used contrast-enhanced CT (main PDF pp. 3, 7, 13–15; supplementary PDF pp. 12–13).

## Results

- **Internal test.** In 291 patients (108 PDAC, 67 non-PDAC, 116 controls), lesion detection AUC was 0.996 (95% CI 0.991–1.00), sensitivity 94.9% (95% CI 91.4–97.8%) and specificity 100% (95% CI 100–100%). PDAC-identification AUC was 0.987 (95% CI 0.975–0.996). In the enlarged internal differential-diagnosis cohort of 786 lesion cases, eight-class accuracy was 79.6% (95% CI 76.8–82.6%) and balanced accuracy 60.7% (95% CI 55.7–65.4%) (main PDF p. 3). The test set of the authors' earlier study (Xia et al., reference 47) was the source of the internal test cohort.
- **External centers.** Nine external centers contributed 5,337 patients (2,737 PDAC, 932 non-PDAC, 1,668 controls). Lesion detection AUC was 0.984 (95% CI 0.980–0.987), sensitivity 93.3% (95% CI 92.5–94.1%) and specificity 98.8% (95% CI 98.3–99.4%). The external lesion-only eight-class differential-diagnosis cohort had 3,669 cases, accuracy 81.4% (95% CI 80.2–82.6%) and balanced accuracy 52.6% (95% CI 50.0–55.1%) (main PDF pp. 3–4).
- **Chest CT.** In an independent 492-patient chest-CT cohort (63 PDAC, 51 non-PDAC, 378 controls), lesion-detection AUC was 0.979 (95% CI 0.962–0.993), sensitivity 86.0% (95% CI 79.4–91.9%) and specificity 98.9% (95% CI 97.8–100%). Some lesions were not fully within the chest scan; detection of indirect signs does not mean the lesion itself was imaged (main PDF pp. 4, 6).
- **Reader comparison and assistance.** In the 33-reader non-contrast study on 291 cases, PANDA exceeded the mean reader sensitivity for PDAC identification by 34.1% (95% CI 29.3–38.9%, P = 0.0002) and specificity by 6.3% (95% CI 4.1–8.4%, P = 0.0002). When the readers returned after the washout with PANDA's segmentation and probabilities, their mean sensitivity increased by 20.5% (95% CI 17.8–23.4%, P = 0.0002) and specificity by 3.1% (95% CI 2.1–4.1%, P = 0.0002) for PDAC identification. The assisted comparison is sequential, not randomized by assistance order (main PDF p. 3; main Methods p. 14).
- **Retrospective real-world RW1.** Of 18,654 consecutive candidates, 16,420 remained after exclusions; this cohort included 44 PDAC and 135 non-PDAC cases. Original PANDA's lesion-detection sensitivity was 84.6% (95% CI 79.4–89.9%) and specificity 99.0% (95% CI 98.9–99.2%). Its PDAC-identification sensitivity was 95.5% (95% CI 89.3–100%), specificity 99.8% (95% CI 99.7–99.9%) and positive predictive value 56.0% (95% CI 44.8–67.2%). After the authors excluded 80 of 156 AI false positives that a multidisciplinary team judged to be other (peri-)pancreatic findings needing attention, **adjusted** lesion-detection specificity was 99.5%, and adjusted PDAC-identification specificity and positive predictive value were 99.9% and 68.9%; these adjusted values have a different false-positive definition (main PDF p. 7; supplementary Table 14).
- **RW2 and follow-up.** A further 4,110 of 4,815 consecutive candidates remained after exclusions, including 32 PDAC and 134 non-PDAC cases. The evolved PANDA Plus reduced false positives by more than 80% relative to PANDA in RW2; the paper reports **adjusted** specificity of 99.9% for both lesion detection (95% CI 99.8–100%) and PDAC identification (95% CI 99.7–100%). Across RW1, the authors report 26 lesions missed by the initial standard of care and detected by PANDA; one patient with a PNET subsequently underwent surgery after contact and imaging. These are retrospective findings, not evidence that deployment improves mortality (main PDF p. 7).

The external test cohorts deliberately contain many pathology-confirmed lesions, while the real-world cohorts are from one institutional setting and use clinical records plus multidisciplinary review as the reference process. Study exclusions, changing prevalence, adjusted false-positive definitions and model updating matter when translating these metrics to population screening. The authors state two limitations: the multicentre training data include "only limited data outside the East Asian population and hospitals", and "PANDA exhibited relatively low accuracy for PNET" (pancreatic neuroendocrine tumour), which they attribute to PNETs being rare and highly diverse in appearance, adding that the model "may primarily miss some cases with very low image contrast in non-contrast CT" (main PDF p. 9). The authors call for prospective, international and cost-effectiveness studies; the PANDA implementation code was not publicly released (main PDF pp. 9, 12–15; supplementary PDF pp. 9–13).

## Figures

> [figure-extract-deferred] Figures below are indexed and described from the printed captions and adjacent source text; no raster capture was extracted or visually interpreted for this page. The main PDF also contains three Extended Data Tables, and the supplementary PDF contains Tables 1–14. No `figures_manifest` is claimed. Collective attribution for all figure descriptions: Kai Cao et al. (2023), “Large-scale pancreatic cancer detection via non-contrast CT and deep learning,” *Nature Medicine* 29, 3033–3043, DOI:10.1038/s41591-023-02640-w.

- **Fig. 1 (main PDF p. 2):** Development, evaluation cohorts and proposed clinical-translation questions.
- **Fig. 2 (main PDF p. 4):** Internal/external lesion and PDAC discrimination, stage-stratified detection, site results and subtype confusion matrices.
- **Fig. 3 (main PDF p. 5):** Reader comparisons, assisted readings and illustrative missed cases.
- **Fig. 4 (main PDF p. 6):** Chest-CT scan coverage and lesion-detection results.
- **Fig. 5 (main PDF p. 8):** RW1/RW2 evaluation, performance, findings and cases missed by initial care.
- **Extended Data Fig. 1 (main PDF p. 17):** Three-stage network architecture.
- **Extended Data Fig. 2 (main PDF p. 18):** Stage-2 and Stage-3 ablations.
- **Extended Data Fig. 3 (main PDF p. 19):** Training-data proportion analysis.
- **Extended Data Fig. 4 (main PDF pp. 20–21):** Activation and attention-map examples.
- **Extended Data Fig. 5 (main PDF p. 22):** RW1 reference-standard workflow.
- **Extended Data Fig. 6 (main PDF p. 23):** RW2 reference-standard workflow.
- **Extended Data Fig. 7 (main PDF pp. 24–25):** Clinical follow-up of the detected PNET case.
- **Supplementary Fig. 1 (supplementary PDF p. 15):** Second-reader radiology-report differential-diagnosis matrix.
- **Supplementary Fig. 2 (supplementary PDF p. 16):** Unassisted primary-diagnosis results for the 33 non-contrast readers.
- **Supplementary Fig. 3 (supplementary PDF p. 17):** Examples of the prediction format shown to readers during assistance.
- **Supplementary Fig. 4 (supplementary PDF p. 18):** Assisted primary-diagnosis results for the 33 readers.
- **Supplementary Fig. 5 (supplementary PDF p. 19):** Primary-diagnosis results for the 15 contrast-CT readers.
- **Supplementary Fig. 6 (supplementary PDF p. 20):** External-center differential-diagnosis results where non-PDAC cases were available.
- **Supplementary Fig. 7 (supplementary PDF p. 21):** Full-pipeline confusion matrices for internal and external cohorts.
- **Supplementary Fig. 8 (supplementary PDF p. 22):** Other (peri-)pancreatic findings in real-world evaluation.
- **Supplementary Fig. 9 (supplementary PDF p. 23):** Integration with hospital imaging systems.
- **Supplementary Fig. 10 (supplementary PDF p. 24):** Overall RW1 patient test flow.
- **Supplementary Fig. 11 (supplementary PDF p. 25):** RW1 physical-examination-center flow.
- **Supplementary Fig. 12 (supplementary PDF p. 26):** RW1 emergency-department flow.
- **Supplementary Fig. 13 (supplementary PDF p. 27):** RW1 outpatient flow.
- **Supplementary Fig. 14 (supplementary PDF p. 28):** RW1 inpatient flow.
- **Supplementary Fig. 15 (supplementary PDF p. 29):** Overall RW2 patient test flow.
- **Supplementary Fig. 16 (supplementary PDF p. 30):** RW2 physical-examination-center flow.
- **Supplementary Fig. 17 (supplementary PDF p. 31):** RW2 emergency-department flow.
- **Supplementary Fig. 18 (supplementary PDF p. 32):** RW2 outpatient flow.
- **Supplementary Fig. 19 (supplementary PDF p. 33):** RW2 inpatient flow.
- **Supplementary Fig. 20 (supplementary PDF p. 34):** PANDA-to-PANDA-Plus model evolution.

Supplementary Tables 1–3 describe lesion categories, reference standards and lesion sizes; Tables 4–5 cover radiology-report comparison and segmentation; Tables 6–11 cover reader comparisons and assistance; Tables 12–13 cover external differential diagnosis and IPMN subtyping; Table 14 analyzes RW1/RW2 false-positive predictions (supplementary PDF pp. 35–46).

## Key innovation

The contribution is a cascaded supervised system trained to learn subtle pancreatic findings on non-contrast CT from pathology labels and registered contrast-CT lesion masks, with a memory-enhanced subtype classifier and an evaluation extending from curated cases to routine-care scans. The paper also tests an updated model after collecting difficult cases from earlier evaluations; that adaptation must be kept distinct from original PANDA's independent tests (main PDF pp. 2–3, 7, 12–14; supplementary PDF pp. 11–13).

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- Data augmentation that cuts off the pancreas region to imitate chest CT: presented as the paper's own, no source.
- Hard example mining and incremental learning behind PANDA Plus: named as known in machine learning, with no work cited at that place; the discussion calls the step continual learning and cites a general review for it (Rajpurkar and Lungren 2023).

## Connections

- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: In its last stage PANDA sorts lesions of the pancreas into types. A transformer branch added there learns the typical texture and position of each type, so that the types can be told apart more accurately.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: All three stages of PANDA work with U-Net networks, taken in the form of nnU-Net: one outlines the pancreas, one forms the backbone for finding lesions, and one supplies image features for telling lesion types apart.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: PANDA credits the Vision Transformer paper as one source for the design of the transformer branch that helps distinguish types of pancreatic lesion.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper develops a medical-imaging model for one set clinical task: it finds and classifies lesions of the pancreas on scans taken without contrast agent, after training with confirmed diagnoses and marked lesions.
- [convolution](../concepts/convolution.md) (related) Convolution: PANDA detects lesions with convolutional neural networks and a classification component, which together pick up subtle changes of texture in the CT images.
- [cross-attention](../concepts/cross-attention.md) (related) Cross-attention: PANDA uses cross-attention alongside self-attention to draw on image features from several levels of the network and help distinguish types of pancreatic lesion.
- [src-eagle-2026](src-eagle-2026.md) (later-work) EAGLE: A later paper that mentions this work.
- [src-grape-2025](src-grape-2025.md) (later-work) GRAPE: A later paper that mentions this work.

## Common confusions

- **Non-contrast input versus non-contrast-only development.** The deployed model consumes non-contrast CT, but lesion outlines for original training were transferred from paired contrast-enhanced images (main PDF pp. 2–3, 12; supplementary PDF pp. 7–8).
- **Lesion detection versus PDAC identification versus subtype diagnosis.** They have different positive classes and denominators; the eight-class differential-diagnosis analysis includes lesion cases, not normal controls (main PDF pp. 3–4, 14).
- **Original PANDA versus PANDA Plus.** RW1 assessed the original model; RW2 assessed a version updated with selected multicenter and RW1 errors and acute-pancreatitis cases (main PDF pp. 7, 13–14; supplementary PDF pp. 12–13).
- **Adjusted specificity versus unadjusted specificity.** Reclassifying some AI false positives as clinically relevant (peri-)pancreatic findings changes the reported specificity and PPV; the adjusted numbers do not simply describe the original lesion-versus-normal endpoint (main PDF p. 7; supplementary Table 14).
- **Retrospective detection versus proven screening benefit.** The study reports model and reader accuracy and selected clinical follow-up, not a prospective randomized screening effect or a mortality estimate (main PDF pp. 7, 9, 12–15).

## Glossary terms

- **PDAC:** pancreatic ductal adenocarcinoma, the main cancer target (main PDF pp. 1–3).
- **Non-contrast CT:** CT imaging without injected contrast agent; PANDA's inference input (main PDF pp. 1–3).
- **Lesion detection:** the paper's binary task of lesion versus normal, distinct from PDAC identification (main PDF p. 14).
- **Balanced accuracy:** mean accuracy over lesion classes in the differential-diagnosis analysis (main PDF pp. 3–4, 14).
- **PANDA Plus:** the version fine-tuned after collecting difficult cases and assessed on RW2 (main PDF pp. 7, 13–14; supplementary PDF pp. 12–13).

## Quotes

> “PANDA is meant to be used in screening, a pre-step before diagnosis” (main PDF p. 9, Discussion). This states the authors' intended role, not a demonstrated improvement in screening outcomes.

## Open Questions

- Would a prospective study across additional countries reproduce performance and establish patient benefit, including downstream investigation burdens? The authors request broader prospective validation and risk–benefit assessment (main PDF p. 9).
- How would false-positive rates, PPV and costs change when the tool is applied in a population with a different lesion prevalence and clinical workflow? This is a proposed transportability question, not a reported result (main PDF pp. 7, 9).
- Can an independent team reproduce the full method when the PANDA implementation code and underlying patient scans are unavailable for public release? The Methods provide implementation details but state those access limits (main PDF p. 15).
