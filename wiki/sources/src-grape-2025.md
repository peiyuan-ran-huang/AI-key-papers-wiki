---
title: "AI-based large-scale screening of gastric cancer from noncontrast CT imaging"
type: source
tags: [GRAPE, CT, CNN, segmentation, health-bio]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
sources: [hu2025grape]
citation_key: hu2025grape
doi: "10.1038/s41591-025-03785-6"
year: 2025
venue: "Nature Medicine 31, 3011–3019 (2025)"
category: health-bio
architecture_family: cnn
paradigm: supervised
task: gastric-cancer-detection-on-noncontrast-ct
key_innovation: "GRAPE combines stomach localization with joint tumor segmentation and patient-level classification to flag gastric cancer on noncontrast CT scans acquired in routine care."
lineage: [isensee2021nnunet]
audit_scope: facts-and-teaching
audited_on: 2026-10-16
audited_by: paper-audit-v0.19.2
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-10-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# AI-based large-scale screening of gastric cancer from noncontrast CT imaging (2025)

## TL;DR

Hu et al. develop **GRAPE** to flag possible gastric cancer (GC) from noncontrast CT scans. A stomach-localization stage feeds a joint tumor-segmentation and patient-classification stage; the authors test it in curated internal and external cohorts, a reader study, and retrospective opportunistic-screening cohorts. The study reports detection and diagnostic-performance measures, not a prospective reduction in GC mortality (main PDF pp. 1–8, 10–11).

## 🎓 For the newcomer

- **Intuition.** A CT scan taken for another reason may still contain information about the stomach. GRAPE first finds that organ, then examines its cropped three-dimensional image for patterns associated with GC. It supplies both a risk score for the person and a possible tumor outline for review (main PDF pp. 2, 10).
- **Prerequisites.** [Convolution](../concepts/convolution.md) helps explain image-feature extraction; [data augmentation](../concepts/data-augmentation.md) helps explain the noise added during training. Sensitivity and specificity are measured at a decision threshold, whereas AUC summarizes discrimination over thresholds; a high AUC in a curated cohort is not itself a screening yield in routine care (main PDF pp. 2, 4, 10–11).
- **Analogy (epidemiology; analogy only).** Think of GRAPE as an automated triage test applied to scans already collected: a positive flag could prioritize endoscopy, but the flag is not the biopsy-based diagnosis. This analogy describes the proposed workflow; it does not establish that using the model improves patient outcomes (main PDF pp. 1–3, 6, 10).
- **Why it mattered.** The paper joins multicenter image testing to reader comparison and retrospective follow-up in routine hospital settings, making the gap between model discrimination and a workable screening pathway visible. The authors themselves call for prospective validation and improved early-stage sensitivity (main PDF pp. 1–8).

## Background

The authors describe endoscopy with biopsy as the diagnostic test for GC, but note that cost, invasiveness and uptake constrain broad endoscopic screening. They propose using noncontrast CT scans acquired during ordinary care to identify people who might warrant follow-up endoscopy. They cite earlier noncontrast-CT work on pancreatic cancer as context, without stating that GRAPE derives its design from that paper (main PDF pp. 1–2, 8, reference 15).

The distinction between **finding a high-risk person on CT** and **confirming GC** matters throughout the study: the model predicts from an image, whereas gastroscopy/pathology or follow-up supplies the study's reference information. The development cohorts and hospital screening cohorts have different enrollment and verification processes (main PDF pp. 2–4, 10).

## Method

**Population and reference information.** The development set contained 3,470 GC and 3,250 non-GC participants from two Chinese centers. Internal validation comprised 650 GC and 648 non-GC participants; external validation enrolled 18,160 participants from 16 centers. GC inclusion required gastroscopic pathology and pretreatment noncontrast CT. Non-GC inclusion used gastroscopy or a one-year follow-up route, with specified CT timing. The two later retrospective real-world cohorts comprised 41,178 consecutive regional-hospital patients and 37,415 cancer-center patients (main PDF pp. 1–2, 10; Fig. 1).

**Labels and image preparation.** For tumor outlines, two radiologists delineated lesions on portal venous-phase contrast CT; DEEDS registration transferred the outlines to noncontrast images, followed by further review. At inference, GRAPE takes noncontrast CT. The authors resampled scans to the training-set median voxel spacing of 0.717 mm × 0.717 mm × 5.0 mm, normalized intensities using training-set statistics, used 256 × 256 × 28 training patches and injected Gaussian noise (main PDF p. 10). The training scans also covered a wide range of stomach filling, from fasting to over-distended, because differences in filling make GC harder to recognize (main PDF p. 10).

**Two-stage model.** A 3D full-resolution nnU-Net first segments the stomach and defines a three-dimensional crop. Within that crop, a second network jointly segments tumors and classifies the patient as GC or non-GC, with its classification branch integrating multilevel features from the segmentation branch. Five models were trained in fivefold cross-validation; at testing, classification probabilities were averaged and segmentation outputs combined by pixel-level voting. The paper also uses Grad-CAM heatmaps to inspect model attention. This is a supervised convolutional imaging system; the semi-supervised step mentioned in Methods concerns preparation of stomach-segmentation labels (main PDF pp. 2, 10; Extended Data Fig. 1).

**Evaluation.** The paper reports AUC, sensitivity, specificity and other classification measures; a GRAPE score greater than 0.5 defines its high-risk category. Its reader study had 13 radiologists assess 297 scans, then reassess with model outputs after a washout of at least one month. Real-world analyses reviewed records, gastroscopy and follow-up for flagged patients; the low-risk groups were searched through available records rather than receiving uniform gastroscopy. Confidence intervals used 1,000 bootstrap replications, and comparisons used two-sided permutation tests with 10,000 permutations (main PDF pp. 2–4, 10–11; Figs. 1, 4–5).

## Results

- **Curated validation.** Internal validation AUC was 0.970 (95% CI 0.962–0.978), sensitivity 0.851 (95% CI 0.825–0.877) and specificity 0.968 (95% CI 0.953–0.980). In the external cohort, the corresponding values were AUC 0.927 (95% CI 0.922–0.931), sensitivity 0.817 (95% CI 0.807–0.827) and specificity 0.905 (95% CI 0.900–0.910). These cohorts were assembled using the study's case/reference criteria, not as an unselected screening population (main PDF pp. 2, 10; Fig. 2; Extended Data Tables 1–2).
- **Stage and scan conditions.** Detection increased with tumor T stage; the Discussion describes sensitivity of approximately 50% for early GC and more than 90% for T3/T4 disease. In one subgroup analysis, better stomach filling was associated with a 10.72% higher early-GC detection rate than poor filling. These are subgroup findings, not a guarantee for an individual early cancer (main PDF pp. 2, 6, 8; Extended Data Fig. 3).
- **Readers.** In the 297-scan study, GRAPE's AUC was 0.92 versus the readers' range of 0.76–0.85. After the washout, AI-assisted readers had mean improvements of 6.6% in sensitivity and 13.3% in specificity, but their augmented performance remained below GRAPE's standalone performance in this study. The assisted read occurred after the unassisted read, so it is a sequential comparison (main PDF pp. 2–3, 11; Fig. 3).
- **Regional hospitals.** Among 41,178 routine patients, GRAPE flagged 4,645 (11.28%) as high risk: 1,248 of 20,097 at Fenghua People's Hospital (FHPH) and 3,397 of 21,081 at Pingyang People's Hospital (PYPH). After excluding flagged patients without gastroscopy or sufficient follow-up from these yield denominators, confirmed GC detection was 289 of 1,180 (24.49%) at FHPH and 556 of 3,151 (17.65%) at PYPH. These are yields among evaluable flagged patients, not percentages of everyone scanned (main PDF pp. 3–4, 6; Fig. 4; Extended Data Table 4).
- **Cancer center and earlier scans.** In 37,415 cancer-center patients, 3,045 were flagged high risk and 311 GC cases were confirmed in the flagged group. Among 26 of those patients previously followed for another cancer, 11 had noncontrast CT in the six months before GC diagnosis; GRAPE flagged 7 of the 11 (63.64%). This small retrospective subset does not measure the effect of acting on an earlier flag (main PDF pp. 4–5, 7; Fig. 5; Extended Data Table 4).

The real-world reference process combined gastroscopy, clinical records and follow-up. Some high-risk patients lacked sufficient verification, and low-risk cases were sought through available records. The authors request prospective screening validation and better early-stage detection; the patient data and full implementation code are not publicly released under the stated access and patent constraints (main PDF pp. 4, 8, 10–11).

## Figures

> [figure-extract-deferred] Figures are indexed and described from their printed captions and adjacent source text; no raster captures were extracted or visually interpreted for this page. Extended Data Tables 1–4 were inspected in the main PDF but are not reproduced here. No `figures_manifest` is claimed. Collective attribution for these descriptions: Can Hu et al. (2025), “AI-based large-scale screening of gastric cancer from noncontrast CT imaging,” *Nature Medicine* 31, 3011–3019, DOI:10.1038/s41591-025-03785-6. The PDF also embeds a scanned Reporting Summary on pp. 19–22; it is excluded from this ingest at the owner's instruction.

- **Fig. 1 (main PDF p. 3):** Development and validation cohorts, reader comparison, and real-world screening workflow.
- **Fig. 2 (main PDF p. 4):** Internal/external ROC curves and performance, model-score distributions, and stage/location subgroup plots.
- **Fig. 3 (main PDF p. 5):** Radiologist comparison and assistance, stage/location detection, and illustrative reader-missed cases.
- **Fig. 4 (main PDF p. 6):** Regional-hospital screening flows and case histories for FHPH and PYPH.
- **Fig. 5 (main PDF p. 7):** Cancer-center screening flow, prediagnosis-scan selection, and illustrative cases.
- **Extended Data Fig. 1 (main PDF p. 12):** Model architecture and interpretability examples.
- **Extended Data Fig. 2 (main PDF p. 13):** External-center ROC curves for centers with more than 100 participants.
- **Extended Data Fig. 3 (main PDF p. 14):** Center performance and sensitivity by stage, location, stomach filling, age and sex.

Extended Data Table 1 (main PDF p. 15) describes cohort characteristics; Table 2 (p. 16) gives internal/external model performance; Table 3 (p. 17) describes reader experience; Table 4 (p. 18) describes GRAPE-high-risk patients in the real-world cohorts.

## Key innovation

GRAPE combines organ localization, lesion segmentation and patient-level classification for noncontrast CT assessment of GC, then evaluates that score in several settings, including routine-care scans. Its segmentation output can support case review, while the paper leaves prospective clinical benefit and stronger early-stage sensitivity to future study (main PDF pp. 2, 6–8, 10).

## Lineage

**Grew out of**

- Isensee, 2021, nnU-Net (`isensee2021nnunet`; method; no page here). For: GRAPE. Kept: the nnU-Net segmentation network, used as it is to find the stomach and as the backbone of the second stage. Changed: a second branch is joined to the backbone, which turns its feature maps into a score for cancer or no cancer beside the tumour outline. “By adapting the nnUNet backbone—a proven architecture known for its robust and high-performance visual feature extraction capabilities—our model achieved enhanced capacity” (PDF p. 8)

**Source not named**

- the design of the second stage, a network that outlines the tumour and classifies the patient at once: only its backbone has a source.

## Connections

- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: GRAPE uses a U-Net twice, in the form of nnU-Net: one finds the stomach on the scan, another is the backbone of the second stage, which outlines the tumour and classifies the patient.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper develops an artificial intelligence system for one set medical task: it reads computed tomography scans taken without contrast agent and identifies stomach cancer on them.
- [src-panda-2023](src-panda-2023.md) (cites) PANDA: The paper names pancreatic cancer detection, citing PANDA, as an example that artificial intelligence can find cancer on CT scans taken without contrast medium. PANDA looks for lesions of the pancreas, GRAPE for gastric cancer.
- [convolution](../concepts/convolution.md) (related) Convolution: GRAPE's classification branch works with convolutional feature maps. The authors draw one of them as a heatmap to show which regions of the scan counted most for the classification.
- [data-augmentation](../concepts/data-augmentation.md) (related) Data augmentation: During training, GRAPE is shown randomly chosen pieces of the scans with random noise added, a simple form of data augmentation meant to make the model more robust.
- [src-eagle-2026](src-eagle-2026.md) (later-work) EAGLE: A later paper that mentions this work.

## Common confusions

- **Flag versus diagnosis.** GRAPE's high-risk score triggers possible follow-up; GC confirmation in this study comes from gastroscopy/pathology or the specified record/follow-up processes (main PDF pp. 3–4, 10–11).
- **Noncontrast inference versus labels from contrast imaging.** The model's input is noncontrast CT, but tumor segmentation labels were transferred from paired venous-phase contrast scans during development (main PDF p. 10).
- **AUC versus detection yield.** Validation AUC describes discrimination in selected cohorts. The 24.49% and 17.65% regional yields use evaluable high-risk patients as their denominators, not the full scanned populations (main PDF pp. 2, 4; Fig. 4).
- **Early-stage versus overall performance.** Higher overall and advanced-stage detection does not remove the paper's stated early-stage sensitivity limitation (main PDF pp. 2, 6, 8).
- **Retrospective signal versus clinical benefit.** An earlier positive score in an archived scan does not establish that acting on that score improves survival; prospective screening remains to be validated (main PDF pp. 5, 8).

## Glossary terms

- **GC:** gastric cancer, the paper's target condition (main PDF p. 1).
- **GRAPE:** Gastric Cancer Risk Assessment Procedure with Artificial Intelligence, the model developed in the paper (main PDF p. 1).
- **Noncontrast CT:** CT acquired without intravenous contrast; the model's inference input (main PDF pp. 1–2, 10).
- **AUC:** area under the receiver operating characteristic curve, reported for GC discrimination in validation and reader comparisons (main PDF pp. 2–3, 11).
- **High risk:** the model's score category above 0.5 for the paper's evaluation, not a pathology result (main PDF p. 11).

## Quotes

> “GRAPE is not intended to replace endoscopic evaluation.” (main PDF p. 6, Discussion)

## Open Questions

- In prospective use, which cutoff and endoscopy-follow-up pathway balance missed early GC against unnecessary investigations? The authors state that the optimal cutoff depends on the setting (main PDF p. 8).
- How well would early-stage detection transport to other hospitals and stomach-filling conditions? The authors identify both early-stage sensitivity and generalization as future priorities (main PDF p. 8).
- Can external researchers replicate the full pipeline when patient data require approvals and the GRAPE implementation code is not publicly released? This is a reproducibility question derived from the paper's access statements (main PDF p. 11).
