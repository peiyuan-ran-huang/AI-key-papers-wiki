---
title: "Large-scale esophageal cancer screening through noncontrast computed tomography and artificial intelligence"
type: source
tags: [EAGLE, CT, CNN, segmentation, health-bio]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
sources: [zhou2026eagle]
citation_key: zhou2026eagle
doi: "10.1038/s41591-026-04656-4"
year: 2026
venue: "Nature Medicine (2026)"
category: health-bio
architecture_family: cnn
paradigm: supervised
task: esophageal-malignancy-detection-on-noncontrast-ct
key_innovation: "EAGLE uses esophagus localization and joint lesion segmentation and patient classification to flag esophageal cancer and high-grade intraepithelial neoplasia on noncontrast chest CT, with separate operating points for opportunistic detection and pre-endoscopy triage."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-16
audited_by: paper-audit-v0.19.2
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-10-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Large-scale esophageal cancer screening through noncontrast computed tomography and artificial intelligence (2026)

## TL;DR

Zhou et al. develop **EAGLE**, a supervised CT model that first localizes the esophagus and then predicts esophageal malignancy while outlining suspicious lesions. They evaluate it on regular-dose and low-dose noncontrast CT, in radiologist-assistance and routine-care settings, and as a possible triage test before endoscopy. The reported evidence includes retrospective cohorts, a prospective hospital deployment and an exploratory simulated endoscopy-triage analysis; it does not establish a population-level reduction in esophageal-cancer mortality (main PDF pp. 1–10, 13–16; Supplementary Information pp. 5–10).

## 🎓 For the newcomer

- **Intuition.** A chest CT acquired for another reason already images the esophagus. EAGLE narrows the image to that organ, scores the person for cancer or high-grade intraepithelial neoplasia (HGIN), and marks a possible lesion for review. A positive CT flag prompts clinical assessment; it is not a pathology diagnosis (main PDF pp. 2–3, 13–14).
- **Prerequisites.** [Convolution](../concepts/convolution.md) helps explain the image backbone; [data augmentation](../concepts/data-augmentation.md) helps explain simulated low-dose training scans. Sensitivity and specificity depend on a chosen score threshold, while positive predictive value (PPV) also depends on who is screened (main PDF pp. 3, 5, 14–15).
- **Analogy (epidemiology; analogy only).** Think of an adjustable triage test: a high-specificity threshold limits follow-up alerts among routine CT patients, while a higher-sensitivity threshold sends more people to endoscopy in a high-risk screening program. This analogy describes threshold choice; the tested cohorts do not prove that either pathway improves survival (main PDF pp. 3, 8, 14).
- **Why it mattered.** The paper tests whether CT-based esophageal findings can be moved beyond selected case-control-like samples into radiologist workflow and real-world cohorts, and explicitly exposes the trade-off between missed early lesions and additional endoscopy. Its prospective hospital and prospective-enrollment components still leave larger prospective screening evaluation necessary (main PDF pp. 5–10).

## Background

The authors describe endoscopy as the method for direct visualization and biopsy of suspected esophageal cancer (EC), while invasiveness, cost and participation constrain population screening. Early lesions are difficult to see on noncontrast CT because the esophagus can collapse and move near the heart. The study asks whether supervised learning from pathology-informed lesion annotations can nevertheless flag EC and HGIN on chest scans already taken in care or screening (main PDF pp. 1–3, 8, 13).

The paper distinguishes two proposed uses. **Opportunistic detection** works at a high-specificity operating point in routine hospital or low-dose CT (LDCT) scans. **Pre-endoscopy risk stratification** works at a higher-sensitivity operating point among people already eligible for an endoscopic screening program. Their disease prevalences, reference standards and consequences of a negative result differ, so their reported accuracy and PPV should not be interchanged (main PDF pp. 3, 8, 13–16; Supplementary Information pp. 5–6, 24).

## Method

**Targets and reference standards.** Positive cases were pathology-confirmed HGIN or EC. Retrospective negative controls used at least two years of clinical follow-up or a negative endoscopic examination within one year, depending on cohort; real-world and prospective pathways used the more varied follow-up processes detailed in Supplementary Table 3. This partial and cohort-dependent verification matters when interpreting real-world sensitivity (main PDF pp. 3, 13–16; Supplementary Information pp. 5, 24).

**Training and annotation.** The training set had 6,813 patients from two Chinese centers: 264 HGIN, 548 stage I EC, 2,932 stage II–IV EC and 3,069 negative controls. Radiologists outlined lesions on paired contrast-enhanced CT, used pathology to locate subtle lesions, adjudicated disagreements and transferred outlines to noncontrast CT by image registration. The model's inference input is noncontrast CT, even though contrast scans helped create training labels. The paper notes that the internal test cohort also contained difficult early cases from the concurrent training cohort for which lesion outlines could not be supplied; this is a qualification of that internal evaluation (main PDF pp. 3, 13; Extended Data Fig. 1; Supplementary Information p. 5).

**Model.** Stage 1 uses a three-dimensional nnU-Net V2 with a ResEnc backbone to localize the esophagus. Stage 2 takes its cropped region of interest through a three-dimensional UNet-like network. A segmentation head outputs a lesion mask; a classification head combines multiscale decoder features to estimate patient-level malignancy probability. Its training objective is $`\mathcal{L}_{\mathrm{EAGLE}}=\mathcal{L}_{\mathrm{seg}}+\alpha\mathcal{L}_{\mathrm{cls}}`$, where the second term is classification cross-entropy. Class activation maps provide a second spatial display; neither display alone verifies diagnosis. The authors selected a convolutional ResEnc backbone after comparisons with transformer- and Mamba-based alternatives (main PDF pp. 3, 14–15; Extended Data Fig. 2 and Table 3; Supplementary Information pp. 11–12).

**Operating points and adaptation.** Fivefold cross-validation selected a threshold targeting 99% specificity for opportunistic screening (fixed thresholds 0.93 for EAGLE, 0.88 for EAGLE-Plus) and another targeting 98% sensitivity for endoscopic-screening triage. A low-dose simulation generated synthetic LDCT training images. Separately, hard false-positive and difficult positive cases from a first routine-care series (RW1) were used to fine-tune EAGLE into EAGLE-Plus; its second series (RW2) was reserved for evaluation (main PDF pp. 3, 5, 14–15; Supplementary Information pp. 7–8).

**Evaluation design.** Internal testing involved 2,500 patients; regular-dose external testing involved 11,466 at eight centers in China, the Czech Republic and Australia; an LDCT test involved 1,607 at two centers. A sequential reader study had 17 radiologists read 300 scans without, then with, AI after at least a three-month washout. Real-world cohorts comprised RW1 (20,758), RW2 (14,644), a prospective hospital deployment (17,446), and retrospective routine LDCT screening (10,959). Separately, 702 people at two endoscopy-screening centers had paired CT and endoscopy, while 530 people were prospectively enrolled at one screening site for an exploratory analysis with resampled cancer cases (main PDF pp. 2–8, 13–16; Supplementary Information pp. 5–10).

## Results

- **Selected regular-dose tests.** The internal cohort AUC was 0.991 (95% CI 0.989–0.994), sensitivity 89.4% (95% CI 87.7–91.1%) and specificity 99.3% (95% CI 98.8–99.8%). In the eight-center external cohort, AUC was 0.976, sensitivity 89.5% (95% CI 88.3–90.6%) and specificity 98.5% (95% CI 98.2–98.8%). External sensitivity was 90.0% (95% CI 88.9–91.1%) for EC, 52.5% (95% CI 37.5–67.5%) for HGIN and 60.1% (95% CI 54.8–65.0%) for stage I EC. Overall malignancy sensitivity therefore should not stand in for early-lesion sensitivity. The external-AUC CI lower bound differs between the narrative text (0.972) and Fig. 2a (0.973); the AUC point estimate is reported here without choosing one of those CI bounds (main PDF pp. 3–4).
- **Low-dose test.** In the 1,607-person LDCT test, the model trained with LDCT simulation achieved 88.4% overall sensitivity (95% CI 83.2–88.7%) versus 83.0% (95% CI 76.9–88.7%) for original EAGLE at the paper's 99.0%-specificity operating criterion; the reported paired comparison was $`P=0.024`$. The source describes HGIN sensitivity as 42.9% (95% CI 21.4–71.4%) with simulation. This selected test cohort included 147 malignant and 1,460 negative cases (main PDF pp. 3–5, 14; Fig. 2).
- **Readers.** On 300 selected scans, the mean reader sensitivity rose from 71.9% (95% CI 67.7–76.4%) to 85.7% (95% CI 82.2–89.2%) with AI assistance, while specificity rose from 79.6% (95% CI 76.6–82.6%) to 91.7% (95% CI 87.6–95.1%); both comparisons report $`P<0.001`$. The sequential reading order and washout do not amount to a full crossover design (main PDF pp. 5–6, 10, 15; Fig. 3).
- **Routine hospital cohorts.** In RW2 (14,644 patients), EAGLE-Plus reduced false positives from 432 to 118 (72.7%) relative to original EAGLE; PPV rose from 25.3% (95% CI 23.2–27.3%) to 55.0% (95% CI 50.4–59.5%; $`P<0.001`$), while sensitivity was 88.3% (95% CI 83.4–93.3%) versus 89.8% (95% CI 86.1–93.5%; $`P=0.6186`$). In the prospective hospital deployment, 90 of 17,446 patients were AI-positive; 38 were confirmed malignant, yielding PPV 42.2% (95% CI 31.8–52.1%). Five of the AI-positive patients were lost to follow-up, and only three of 16 additionally referred by the multidisciplinary team completed endoscopy, limiting conclusions about the full pathway (main PDF pp. 5–7, 15; Fig. 4; Supplementary Information pp. 8–9).
- **Routine LDCT.** In 10,959 consecutive physical-examination participants, EAGLE-Plus flagged eight; one was later confirmed as EC, five did not undergo the recommended endoscopy, and reported specificity was 99.94% (95% CI 99.88–99.97%). Its reported PPV was 12.5% (95% CI 7.1–25.0%). Follow-up and verification were incomplete for some flagged and negative participants (main PDF pp. 5–6, 15; Supplementary Information p. 10).
- **Endoscopy-screening cohorts.** In the retrospective paired CT–endoscopy cohort (n=702, including 552 malignant cases), the high-sensitivity operating point yielded AUC 0.932 (95% CI 0.909–0.954), sensitivity 90.2% (95% CI 87.8–92.7%) and specificity 84.7% (95% CI 79.1–90.3%). HGIN sensitivity was 65.0% (95% CI 50.0–80.0%) and stage I EC sensitivity 78.4% (95% CI 71.9–84.3%). In the prospectively enrolled site, only six HGIN and no invasive cancers were observed; three EC cases were **resampled from a separate retrospective cohort** for 1,000 exploratory hybrid simulations. The simulated endoscopy detection rate rose from 1.7% (9/533) without triage to 5.2% (6.8/130.8; 95% CI 5.1–5.4%) among those sent to endoscopy, while two of six HGIN cases were missed. These are simulation estimates, not an observed prospective gain in cancer detection (main PDF pp. 8–9, 16; Fig. 5; Supplementary Information pp. 10–11).

The authors call for broader external validation, more data for subgroups, mature prospective screening evidence and longer follow-up. Patient datasets and the complete EAGLE code were not publicly released under the paper's stated institutional and patent constraints (main PDF pp. 10, 16).

## Figures

> [figure-extract-deferred] Figures are indexed and described from printed captions and adjacent source text; no raster captures were extracted or visually interpreted for this page. Extended Data Tables 1–4 and Supplementary Tables 1–4 were inspected but are not reproduced. No `figures_manifest` is claimed. Collective attribution: Jian Zhou et al. (2026), “Large-scale esophageal cancer screening through noncontrast computed tomography and artificial intelligence,” *Nature Medicine*, DOI:10.1038/s41591-026-04656-4, main PDF and Supplementary Information. The main PDF embeds a scanned Reporting Summary on pp. 28–31, excluded from this ingest.

- **Fig. 1 (main PDF p. 2):** Training and validation settings, including hospital, LDCT and endoscopic-screening pathways.
- **Fig. 2 (main PDF p. 4):** Internal/external CT and LDCT ROC/performance plots, lesion subgroups and examples.
- **Fig. 3 (main PDF p. 6):** EAGLE versus radiologists, reader performance with assistance, stage sensitivities and illustrative cases.
- **Fig. 4 (main PDF p. 7):** RW1/RW2 calibration, prospective hospital workflow and real-world LDCT results.
- **Fig. 5 (main PDF p. 9):** Paired CT–endoscopy testing, earlier scans and the exploratory hybrid triage analysis.
- **Extended Data Figs. 1–2 (main PDF pp. 18–19):** Pathology/contrast-CT-guided lesion annotation and the two-stage network with spatial output examples.
- **Extended Data Figs. 3–4 (main PDF pp. 20–21):** Training-data-size analysis and prospective hospital validation workflow.
- **Extended Data Figs. 5–6 (main PDF pp. 22–23):** Endoscopic findings by EAGLE risk group and context-specific modeled time/cost estimates.
- **Supplementary Figs. 1–3 (Supplementary Information pp. 13–15):** Center operating points, the reader-study interface, and RW1/RW2 performance by center or setting.
- **Supplementary Figs. 4–6 (Supplementary Information pp. 16–18):** Clinical examples and LDCT endoscopic findings by model prediction.
- **Supplementary Figs. 7–9 (Supplementary Information pp. 19–21):** Consent form, endoscopy-matched examples, and an exploratory esophagogastric-junction-enhanced model comparison; the last is not the frozen prospective model.

Extended Data Table 1 (main PDF p. 24) gives cohort characteristics; Table 2 (p. 25) test performance; Table 3 (p. 26) backbone comparisons; and Table 4 (p. 27) prospective AI-positive case dispositions. Supplementary Table 1 (Supplementary Information p. 22) lists readers, Table 2 (p. 23) endoscopic-finding categories, Table 3 (p. 24) cohort reference standards, and Table 4 (p. 25) economic-cost input sources.

## Key innovation

EAGLE combines organ localization, joint lesion segmentation and patient classification for noncontrast CT, using pathology- and contrast-CT-informed labels to train detection of subtle esophageal lesions. The paper evaluates the same clinical question under two threshold regimes and adds low-dose simulation and hard-case calibration for different workflows. The proposed pre-endoscopy efficiency gain remains exploratory because the prospectively enrolled cohort contained no invasive cancers and required resampled cases for that analysis (main PDF pp. 3, 5, 8, 13–16).

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- The two-stage design (find the esophagus first, then look for lesions in the cut-out region) and the idea of one joint network for outlining and classification: no source is named; for the networks themselves the paper names nnU-Net and its ResEnc backbone.

## Connections

- [src-mamba-2023](src-mamba-2023.md) (uses) Mamba: EAGLE's authors tried two networks based on Mamba as the core of their cancer detector, and then chose a simpler network that held up well on data from several centres.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: EAGLE uses ResEnc, a ResNet encoder in the nnU-Net V2 framework for medical imaging. The authors selected it after comparing it with networks based on Transformers and Mamba.
- [src-swin-2021](src-swin-2021.md) (uses) Swin Transformer: EAGLE's authors tried Swin-UNETR, a network based on the Swin Transformer, as one of several candidates for the core of their cancer detector, and then chose a simpler network.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: EAGLE works with networks of the U-Net type, which outline structures in medical images. One finds the esophagus on the scan; a second outlines suspicious lesions and also judges whether the patient has a malignant lesion.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper develops a medical-imaging model for one set clinical task: it looks for cancer of the esophagus (the food pipe), and for lesions that may precede it, on a widely available kind of chest scan.
- [src-grape-2025](src-grape-2025.md) (cites) GRAPE: EAGLE cites GRAPE among earlier studies showing that AI can find subtle lesions on medical images. Both are meant for screening with CT scans taken without contrast dye: GRAPE for stomach cancer, EAGLE for cancer of the esophagus and its precursors.
- [src-panda-2023](src-panda-2023.md) (cites) PANDA: EAGLE cites PANDA among earlier studies showing that AI can find subtle lesions on medical images. Both look for cancer on CT scans taken without contrast dye: PANDA in the pancreas, EAGLE in the esophagus, including the stage before cancer.
- [convolution](../concepts/convolution.md) (related) Convolution: EAGLE reads CT scans with a purely convolutional network. The authors also tried networks based on Transformers and on Mamba, and kept the convolutional one because it is simple and held up well on data from many hospitals.
- [data-augmentation](../concepts/data-augmentation.md) (related) Data augmentation: To train EAGLE for noisier low-dose CT, the authors simulated low-dose scans from existing training scans and included those altered copies in the training data.

## Common confusions

- **HGIN versus low-grade lesions.** HGIN is positive in this paper's malignancy definition; low-grade intraepithelial neoplasia (LGIN) is categorized separately in endoscopic findings (main PDF p. 3; Supplementary Information pp. 5, 10–11, 23).
- **Noncontrast input versus contrast-informed labels.** EAGLE takes noncontrast CT at inference; paired contrast CT and pathology helped create lesion masks during development (main PDF pp. 13–14).
- **Operating criterion versus achieved performance.** The thresholds target 99% specificity or 98% sensitivity during cross-validation; achieved values in external cohorts differ (main PDF pp. 3, 8, 14).
- **Prospective enrollment versus simulated effect.** The hospital deployment is prospective, whereas the pre-endoscopy improvement combines prospective HGIN observations with retrospectively resampled EC cases (main PDF pp. 5, 8, 16).
- **Flag, PPV and diagnosis.** Model-positive patients require review and, where indicated, endoscopy/biopsy. PPV from curated, hospital and low-prevalence LDCT settings has different denominators and verification limitations (main PDF pp. 5–6, 15; Supplementary Information pp. 9–10).

## Glossary terms

- **EC:** esophageal cancer; one component of the study's positive class (main PDF p. 3).
- **HGIN:** high-grade intraepithelial neoplasia, the malignant precancerous lesion included with EC in the positive class (main PDF p. 3; Supplementary Information p. 5).
- **EAGLE:** Esophageal AI-Guided malignant Lesion Evaluation, the model assessed in this paper (main PDF p. 3).
- **EAGLE-Plus:** the version fine-tuned on difficult RW1 cases before RW2 and prospective evaluation (main PDF p. 5).
- **LDCT:** low-dose CT, tested here as a possible route to add esophageal assessment to existing chest-scan workflows (main PDF pp. 3–5).
- **PPV:** positive predictive value, the proportion of model-positive cases confirmed as malignant under a study's ascertainment process (main PDF pp. 5, 15).

## Quotes

> “The value of EAGLE as a pre-endoscopy screening test requires larger and more mature prospective data.” (main PDF p. 10, Discussion)

## Open Questions

- How will a larger prospective endoscopy-screening cohort quantify missed early EC and HGIN without resampled cancer cases? (main PDF pp. 8, 10, 16)
- How will sensitivity and workload change under complete follow-up and endoscopic verification of flagged and negative patients? (main PDF pp. 5–6, 10, 15; Supplementary Information pp. 9–10)
- How transportable are thresholds and performance across populations with different esophageal-cancer subtypes and prevalence? The authors identify population expansion and subgroup imbalance as limitations (main PDF pp. 3, 10).
- Which lower bound is intended for the external-cohort AUC confidence interval: 0.972 in the Results text or 0.973 in Fig. 2a? (main PDF pp. 3–4)
