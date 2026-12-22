---
title: "Advancing cancer detection and treatment using longitudinal routine clinical data"
type: source
tags: [oncoformer, cancer, EHR, transformer, multimodal, self-supervised, risk-prediction, health-bio]
created: 2026-09-27
last_updated: 2026-12-10
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-09-27
audited_by: "paper-audit-v0.15.0; Codex/GPT-6 main session (exact variant not exposed); fresh independent GPT Gate-1 workers"
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-27
sources: [liu2026oncoformer]
citation_key: liu2026oncoformer
doi: "10.1016/j.cell.2026.07.009"
year: 2026
category: health-bio
architecture_family: transformer
paradigm: multimodal
key_innovation: "Oncoformer combines longitudinal routine clinical measurements and opportunistic chest X-rays in a shared patient representation for cancer detection, pre-diagnostic staging, treatment-response forecasting and recurrence-risk stratification."
lineage: [park2024tumorarchitecture]
task: pan-cancer-prediction-staging-treatment-response-and-prognosis
venue: "Cell 189, 5995–6011.e8 (2026); DOI 10.1016/j.cell.2026.07.009."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-27, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Advancing cancer detection and treatment using longitudinal routine clinical data (2026)

## TL;DR

Liu et al. introduce **Oncoformer**, which learns from repeated routine laboratory measurements, other EHR variables and available chest X-rays to address several points in the cancer-care pathway. In the independent COMPASS-Replication cohort, the authors report a pan-cancer diagnostic AUROC of **0.956 (95% CI 0.955–0.958)** and a pre-diagnostic, one-year predictive AUROC of **0.869 (95% CI 0.861–0.877)**. These are discrimination results from study cohorts, not evidence that deploying the model improves patient outcomes (Summary; Results, pp. 5995, 6000; Limitations, p. 6007).

## 🎓 For the newcomer

- **Intuition.** A single blood test or X-ray is a snapshot. Oncoformer tries to read a patient's *sequence* of ordinary visits, learning which changes over time may be associated with cancer before diagnosis and which patterns relate to later stage, therapy response or recurrence. It builds a representation of each visit from the available measurements and image, then combines visits while preventing future visits from entering an earlier prediction (STAR Methods, pp. e2–e4).
- **Prerequisites.** [Transformers](src-transformer-2017.md) and [attention](../concepts/attention.md) explain the sequence model; [self-supervised learning](../concepts/self-supervised-learning.md) explains masked-measurement pretraining; [latent representations](../concepts/embedding-space.md) explain the shared patient space. Clinical prerequisites are AUROC, calibration, the difference between prevalent diagnosis and incident-risk prediction, TNM stage, and recurrence-free survival.
- **Analogy (an analogy, not an identity).** In an EHR cohort study, one might construct a time-updated history of previous tests and visits, then freeze that history at each prediction date to avoid using future information. Oncoformer's causal mask and pre-diagnostic washout serve a similar time-ordering purpose. The network also learns non-linear representations and images, so it is not a conventional longitudinal regression model (STAR Methods, pp. e3, e5).
- **Why it mattered.** The paper brings routine-care time series and chest imaging into one framework spanning detection, staging, treatment-response prediction and prognosis, and evaluates it in separate Chinese cohorts and UK Biobank data. Its prospective colorectal-screening pilot is an early feasibility test in a selected high-risk group; the authors call for broader prospective trials before clinical deployment (Results, pp. 5997–6005; Limitations, p. 6007).

## Background

The authors contrast repeated, relatively accessible routine measurements with cancer tests that give a single-time-point snapshot or require specialized assays. Earlier EHR models and oncology AI systems often addressed narrower tasks. Their proposed clinical question is whether longitudinal laboratory results, vital signs and opportunistic chest X-rays can inform several stages of the cancer continuum using one learned patient representation (Introduction, pp. 5995–5997). The paper cites the earlier [LifeClock/EHRFormer](src-ehrformer-lifeclock-2025.md) study by overlapping authors as the source from which its prospective pilot's "study design and specific criteria for defining the high-risk cohort were adapted" (reference 92; STAR Methods, p. e1); that does not establish that Oncoformer's model extends EHRFormer.

## Method

**Cohorts and separation.** COMPASS contains **3,672,989** individuals and **17,748,334** visits: COMPASS-Main has **2,810,742** patients and **11,934,576** visits; COMPASS-Replication has **862,247** patients and **5,813,758** visits. The former was split at patient level **8:1:1** into training (**2,248,594**), tuning (**281,074**) and internal validation (**281,074**). Model development and tuning used COMPASS-Main; COMPASS-Replication was the separate Chinese validation cohort. The UK Biobank resource has **502,665** participants, including **44,275** with a cancer diagnosis; its fine-tuned analysis uses a UKB training partition and must be distinguished from the zero-shot application of the COMPASS-trained model (STAR Methods, pp. e1, e5, e7; Tables S1, S5–S6).

**Inputs and representation.** A record is a time-ordered sequence $`S=\{(X_0,I_0,T_0),\ldots,(X_L,I_L,T_L)\}`$: $`X_i`$ is tabular clinical data, $`I_i`$ an available chest X-ray or a null input, and $`T_i`$ days since the first visit. Continuous measurements are discretized, categorical variables indexed, and missing values assigned a distinct token. X-rays are de-identified, resized to **518 × 518** pixels and encoded with a pretrained vision transformer using DINOv2. A BERT-like visit encoder combines feature and image embeddings. Visit representations plus elapsed-time embeddings enter a causally masked temporal transformer decoder, producing a representation from information available through visit $`i`$ (STAR Methods, pp. e2–e3).

**Learning objectives.** The model aligns tabular and image latent distributions with a VAE-based fusion component, reconstructs masked clinical measurements, and uses gradient reversal against missingness and cohort discriminators. Pretraining masks **50%** of valid results in the current examination and predicts masked values in the current and subsequent examinations. Task-specific heads are then fine-tuned for classification or continuous outcomes. The reported examination encoder has **24 layers** and hidden dimension **1024**; the temporal autoregressive decoder has **12 layers** and hidden dimension **768**. The authors report **200** pretraining epochs and **100** fine-tuning epochs (STAR Methods, pp. e3–e5).

**Prediction time and outcomes.** The authors distinguish current diagnosis from future prediction. Their pre-diagnostic prediction removes all data in the **90 days** before the first confirmed diagnosis; the one-year task uses data from **365 to 91 days** before diagnosis. Cancer cases are defined with pathology and a first-ever ICD-10 C00–C97 code, and matched controls have no recorded malignant-neoplasm diagnosis over their observation period. Separate heads or analyses address future clinical stage, first post-treatment response and its biomarker/tumor-size trajectory, and recurrence-free survival (RFS). Treatment-response inputs end before therapy starts; RFS risk at baseline uses data before first-line therapy. The authors define RFS events as recurrence or death from any cause (STAR Methods, pp. e5–e7).

**Evaluation.** Classification uses AUROC and DeLong-based 95% CIs; treatment and biomarker trajectories use $`R^2`$; RFS uses Kaplan–Meier curves, age/sex-adjusted Cox hazard ratios and Harrell's C-index. The prospective colorectal pilot selected asymptomatic high-risk volunteers and compared model predictions with colonoscopy and pathology. The molecular concordance analysis used independent tumor genomic profiles as validation targets, not as Oncoformer inputs (STAR Methods, pp. e1–e2, e6–e8).

## Results

**Cancer detection and prediction.** In COMPASS-Replication, pan-cancer diagnosis reached **AUROC 0.956 (95% CI 0.955–0.958)**; pre-diagnostic prediction reached **0.884** at six months and **0.869 (95% CI 0.861–0.877)** at one year, under the stated washout. Predictive AUROC was **0.901** for lung cancer and **0.966** for prostate cancer (Results, p. 6000; Fig. 3C; Table S4). The full model's pan-cancer Brier score was **0.041** and expected calibration error **0.014** in COMPASS-Replication. The source's identity for one comparison curve is inconsistent between Fig. S3's caption/body and its in-figure legend; see `## Open Questions` before using that comparator (Results, p. 6000; Fig. S3).

**Sensitivity analyses and prospective pilot.** Table S4 reports a lung-cancer predictive AUROC of **0.818 (95% CI 0.792–0.844)** for the lab model *without* common serum tumor markers, versus **0.901 (95% CI 0.884–0.918)** for the full model. A utilization-only baseline had pan-cancer predictive AUROC **0.612 (95% CI 0.601–0.623)**, versus **0.869 (95% CI 0.861–0.877)** for full Oncoformer; on different restricted subcohorts the full model had **0.855 (95% CI 0.842–0.868)** for routine-health-check visits and **0.848 (95% CI 0.838–0.858)** after excluding utilization spikes (Table S8). In the selected prospective colorectal-screening cohort, **3,025** of **38,059** consenting participants entered the high-risk blinded study. AUROC was **0.927 (95% CI 0.880–0.965)**; **54 of 60** cancer cases were identified, with **90.0%** sensitivity and **86.8%** specificity (Results, p. 6000; STAR Methods, pp. e1–e2; Fig. S4). This does not estimate performance in an unselected screening population.

**UK Biobank transfer.** Table S6 distinguishes a UKB-trained reference, zero-shot Oncoformer and Oncoformer with a head fine-tuned on UKB data. For future lung cancer prediction (in UKB, cancer first diagnosed between 6 months and 5 years after the baseline assessment visit), their AUROCs were **0.708 (95% CI 0.680–0.736)**, **0.742 (95% CI 0.716–0.768)** and **0.787 (95% CI 0.764–0.810)**, respectively. The zero-shot model did *not* beat the UKB reference in every cancer: for future breast cancer the values were **0.730 (95% CI 0.723–0.737)** versus **0.758 (95% CI 0.752–0.764)**. The fine-tuned model exceeded the reference on that task at **0.772 (95% CI 0.767–0.777)** (Table S6). Fine-tuning is additional UKB training, so these are different generalization tests (STAR Methods, pp. e7–e8).

**Stage and treatment.** The authors report overall-stage AUROC above **0.90** for most malignancies, and M-stage AUROC **0.923** for colorectal and **0.943** for prostate cancer (Results, p. 6001; Fig. 4). Predictions made from pre-diagnostic data correlated with later pathological tumor diameter: Spearman $`\rho=0.519`$ in lung and $`\rho=0.635`$ in breast cancer (Results, p. 6002; Fig. 5). Across six therapy/marker examples in COMPASS-Replication, the reported test of response trajectories included $`R^2=0.658`$ for EGFR-inhibitor tumor shrinkage in non-small-cell lung cancer, $`R^2=0.702`$ for breast-cancer endocrine therapy and $`R^2=0.721`$ for colorectal-cancer cetuximab response (Results, pp. 6003–6004; Fig. 6). These are forecasts conditional on observed treatment, not randomized estimates of treatment benefit.

**Recurrence-free survival.** Using pre-treatment information, the high-risk versus low-risk RFS hazard ratio was **2.86 (95% CI 2.53–3.23; p < 0.001)** for colorectal cancer and **2.76 (95% CI 2.54–3.01; p < 0.001)** for lung cancer. Table S7 gives Oncoformer C-index **0.780 (95% CI 0.769–0.792)** for colorectal cancer and **0.767 (95% CI 0.760–0.775)** for lung cancer, compared on the same task with Cox proportional hazards, random survival forest and DeepHit (Results, pp. 6004–6005; Fig. 7; Table S7).

**Study limits.** Much of the evaluation is retrospective. The authors identify possible unobserved confounding, regional COMPASS cohorts with **>99%** Asian participants, UKB volunteer selection bias, variation by cancer type, sensitivity to missingness and testing practice, and incomplete mechanistic interpretation. They call for larger prospective and randomized evaluations of clinical impact before deployment (Limitations, p. 6007).

## Figures

[figure-extract-deferred] This first-pass ingest describes the PDF's **seven main figures and nine supplementary figures** from their printed captions and surrounding source text; no figure raster is reproduced and no manifest is attached. Figure S3 was additionally checked against a rendered PDF page to identify a caption/legend conflict. Captions and in-figure labels are distinguished below; numerical results used for comparison are given in `## Results`. The multi-panel image extraction and visual check of every panel remain for a later figure backfill. Attribution for all descriptions: Liu et al. (2026), "Advancing cancer detection and treatment using longitudinal routine clinical data," *Cell*, DOI 10.1016/j.cell.2026.07.009.

- **Fig. 1 (caption, p. 5997):** COMPASS cohort design, the sequence of cancer-related tasks, two input streams and their fusion in Oncoformer.
- **Fig. 2 (caption, p. 5998):** Latent-space projections, Leiden clusters, age/cancer-type patterns, cluster-associated cancer risks and cancer-type laboratory profiles.
- **Fig. 3 (caption, p. 5999):** Visit availability, performance against record depth, ten-cancer diagnosis/prediction AUROCs and decision curves.
- **Fig. 4 (caption, p. 6001):** Pre-diagnostic overall and TNM-stage inference and a velocity-based latent-space progression map.
- **Fig. 5 (caption, p. 6002):** Postoperative pathological checks of pre-diagnostic staging scores, including diameter, invasion, nodes, metastasis and grade.
- **Fig. 6 (caption, p. 6004):** Treatment mix, pre-treatment representations and observed versus predicted response trajectories for six therapy/cancer examples.
- **Fig. 7 (caption, p. 6005):** Forecasts of future biomarkers and tumor size, plus RFS curves by risk group.
- **Fig. S1 (caption and accompanying text):** Cohort construction and partitioning flowchart.
- **Fig. S2 (caption):** Masked-variable reconstruction, multimodal embeddings and missingness/cohort adversarial heads.
- **Fig. S3 (caption and viewed in-figure legend):** Pan-cancer ROC and calibration plots. The printed caption calls the third calibration comparator DINO v2; the in-figure legend calls it ResNet-50. These are conflicting source labels, not two independently established comparisons.
- **Fig. S4 (caption):** High-risk colorectal-pilot recruitment, ROC and confusion matrix.
- **Fig. S5 (caption):** Hierarchical genomic-pathway concordance and protein association networks.
- **Fig. S6 (caption):** SHAP biomarker network for ten cancer-specific staging tasks.
- **Fig. S7 (caption):** SHAP importance across six prediction tasks.
- **Fig. S8 (caption):** Predictive AUROC over progressively longer pre-diagnostic exclusion windows.
- **Fig. S9 (caption):** Subgroup discrimination and calibration by sex, age and ethnicity in the Chinese and UKB validation cohorts.

Supplementary Tables S1–S8 supply cohort characteristics, input variables, benchmark and modality-ablation results, UKB transfer results, RFS C-indices and utilization sensitivity analyses. Selected values from S1 and S4–S8 are transcribed in `## Results`.

## Key innovation

The paper's main contribution is a **shared, longitudinal, multimodal representation** used across cancer detection, stage inference, treatment-response forecasting and prognosis, coupled with explicit pre-diagnostic timing rules and separate validation cohorts. Its self-supervised and adversarial objectives target missingness and cohort variation; the reported pilot suggests a possible care pathway, while the paper's limitations leave clinical benefit to prospective testing (Introduction; STAR Methods, pp. e2–e8; Discussion).

## Lineage

- **Builds on (one analysis):** the paper states that its pathway-level molecular-validation analysis "was inspired by the hierarchical visible neural network approach developed by Park et al.,66" (Park et al., 2024, "A deep learning model of tumor cell architecture elucidates response and resistance to CDK4/6 inhibitors", *Nature Cancer*, DOI 10.1038/s43018-024-00740-1; STAR Methods, p. e7). It defines Oncoformer-Genomic Concordance as a Spearman correlation between the staging inference score and pathway-level somatic mutation burden across a four-level gene/pathway hierarchy. The Key Resources Table also lists "NeST-VNN (hierarchical visible neural network)" by Park et al. under Software and algorithms (STAR Methods, p. e1). The `park2024tumorarchitecture` lineage key records the paper's stated inspiration for this validation analysis.
- **Adapted, not recorded as a key:** the paper states that "The study design and specific criteria for defining the high-risk cohort were adapted from the methodology established in our previous work.92" (Wang et al., 2025, [LifeClock/EHRFormer](src-ehrformer-lifeclock-2025.md); STAR Methods, p. e1). The prospective pilot's design therefore derives from that work. It is not recorded as a `lineage` key because what was taken is the cohort-eligibility criteria themselves, which the pilot applies in modified form, not an idea that Oncoformer's model develops.
- **Collective claim, not recorded as keys:** "Our work builds upon and extends a rich body of previous work leveraging computational models for cancer prediction," exemplified by refs 30 (pan-cancer EHR risk stratification), 60, 71 and 72 (specific malignancies), and 47, 48 and 73 (multimodal models adding pathology or omics) (Discussion, p. 6005). The derivation is claimed for that body of work as a whole and for no named member individually, so no single work is recorded as an ancestor.
- **Components and benchmarks:** DINOv2, ViT, BERT, Med-BERT and Delphi are named as components or benchmarks; those roles alone do not warrant `lineage` entries (STAR Methods, pp. e2–e3; Results, p. 6000).
- **Led to:** no later paper is claimed here; this page does not infer descendants.

## Connections

- [LifeClock/EHRFormer](src-ehrformer-lifeclock-2025.md) (related-to: overlapping authors and routine longitudinal EHR modeling; distinct age-clock and oncology tasks).
- [BERT](src-bert-2018.md) and [ViT](src-vit-2020.md) (used-by: within-visit tabular encoder style and image backbone family, respectively).
- [Self-supervised learning](../concepts/self-supervised-learning.md) and [embedding space](../concepts/embedding-space.md) (method concepts).
- Park et al. (2024), DOI 10.1038/s43018-024-00740-1 (builds-on: the hierarchical visible neural network approach that inspired the pathway-level molecular-validation analysis).
- [ResNet](src-resnet-2015.md) (benchmark: ResNet-50 is an imaging comparator in Table S3; Fig. S3's calibration labeling needs separate resolution).

## Common confusions

- **Detection versus prediction:** the diagnostic AUROC includes data at diagnosis; the future-prediction AUROC uses pre-diagnostic data and a **90-day** washout. They answer different questions (STAR Methods, p. e5).
- **Zero-shot versus UKB fine-tuned transfer:** the latter trains an additional head on a UKB partition. Table S6 does not support describing every UKB result as zero-shot external validation. The paper's "zero-shot" is also narrower than the vault's usage: the model "trained exclusively on the COMPASS cohort", including its training for the cancer tasks, "was directly applied to the UKB data without any parameter updates or exposure to UKB outcomes" (STAR Methods, p. e7; Table S6 footnote). That is cross-population external validation of a model already trained on the same task, not [zero-shot](../concepts/zero-shot.md) in the sense of performing a task with no task-specific training examples.
- **Prognostic versus causal treatment effect:** forecasting outcomes after the therapy a patient actually received does not show that assigning a different therapy would improve that patient's outcome. The authors acknowledge that observational treatment selection may not be fully captured by their pre-treatment representation (STAR Methods, p. e4).
- **Stage labels versus model inputs:** pathological stage supplied training targets; later postoperative pathological variables were held for an additional association check. The paper says those variables were not fed into the model as inputs (STAR Methods, p. e6; Fig. 5 caption).
- **Source-label conflict:** the S3 calibration comparator is ambiguous between caption and graph legend; the values should not be attached confidently to DINO v2 or ResNet-50 until reconciled.

## Glossary terms

- **AUROC:** discrimination measure across classification thresholds; it does not report calibration or clinical benefit.
- **Expected calibration error (ECE):** summary of predicted versus observed risk across probability bins, as implemented here (STAR Methods, p. e8).
- **Washout period:** exclusion of visits close to diagnosis to reduce diagnostic-workup leakage.
- **Causal mask:** sequence-model rule restricting each prediction to information available by that visit.
- **Oncoformer-Genomic Concordance (OGC):** the paper's Spearman correlation between a staging score and pathway-level somatic mutation burden (STAR Methods, p. e7).
- **Recurrence-free survival (RFS):** time from first-line therapy to recorded recurrence or death from any cause in this study (STAR Methods, p. e7).

## Quotes

- “using only data available prior to treatment initiation” (STAR Methods, Treatment Response Prediction Framework, p. e4).
- “future large-scale prospective trials will expand to unselected, average-risk populations” (Discussion, p. 6007).

## Open Questions

- **Figure S3 source inconsistency:** which comparator produced Brier **0.082** and ECE **0.072**? The Results text and S3 caption name DINO v2, whereas the viewed S3 graph's label and legend name ResNet-50. The ingest page withholds comparator attribution; an audit may seek author clarification or code.
- **Selection and utility:** how would calibration, false-positive workload and net benefit change in an unselected, average-risk population? The prospective pilot intentionally enriched for high-risk asymptomatic people (STAR Methods, pp. e1–e2; Limitations).
- **Transport and treatment assignment:** how would performance change across different testing practices, missingness patterns and treatment-selection mechanisms? The paper flags those limitations and says the conditional treatment-response model's assumption about pre-treatment representation is not formally verifiable from observational data (STAR Methods, p. e4; Limitations).
