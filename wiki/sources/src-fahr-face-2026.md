---
title: "Foundation artificial intelligence models for health recognition by use of face photographs (FAHR-Face): a model development and validation study"
type: source
tags: [CV, ViT, self-supervised-learning, foundation-model, ageing, survival, oncology]
created: 2026-11-07
last_updated: 2026-12-24
status: cross-verified
sources: [haugg2026fahrface]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 00a60ddb + Claude Step-6 FIX-1 to FIX-3 and the granted FIX-4): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-12-09-0724-src-fahr-face-2026-r5.md
cross_model_verified_on: 2026-12-09
citation_key: haugg2026fahrface
doi: 10.1016/j.landig.2026.101056
year: 2026
category: health-bio
architecture_family: transformer
paradigm: self-supervised
task: facial-age-estimation-and-survival-prediction
venue: The Lancet Digital Health
key_innovation: "A facial-image foundation model supports separately fine-tuned age and survival biomarkers evaluated in radiotherapy cohorts."
lineage: [he2021mae]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# FAHR-Face: facial-image foundation models for age and survival (2026)

## TL;DR

FAHR-Face adapts a pretrained masked autoencoder to a large collection of facial photographs, then fine-tunes separate models for age estimation and survival ranking. The resulting age-deviation and survival scores carry complementary prognostic information in the studied radiotherapy cohorts. These are model development and validation findings; prospective clinical benefit remains to be established. (Main article, pp 2, 7–8, 15–16; appendix, pp 1–7.)

## 🎓 For the newcomer

- **Intuition** — First learn facial structure by reconstructing hidden image patches without age or survival labels. Then adapt that representation in separate supervised tasks: estimate age, or rank patients by mortality risk. The age model's deviation from chronological age is evaluated as a health biomarker; it is not trained against a directly observed biological-age ground truth. (Main, pp 1–2, 7; appendix, pp 1–6.)
- **Prerequisites** — [Vision Transformer](src-vit-2020.md) image patches, [masked autoencoders](src-mae-2021.md), and [self-supervised learning](../concepts/self-supervised-learning.md). Here a hazard ratio describes a relative instantaneous mortality hazard; the C-index evaluates survival ranking. These answer different questions from age-estimation error. (Main, pp 7–9; appendix, pp 6–7.)
- **Analogy — epidemiology, not an identity** — Think of the foundation model as learning a reusable measurement representation before fitting separate outcome models. The facial age deviation resembles an age-referenced biomarker subsequently entered into a Cox model. This analogy explains the workflow; it does not make the deviation a causal ageing measure or a treatment-effect estimate. (Teaching analogy derived from the training and survival-analysis design.)
- **Why it mattered** — In this study, a shared pretrained backbone could be adapted both to public age-labelled images and to clinical survival labels, with a second radiotherapy cohort used for external validation. The proposed value is reusable representations for facial health assessment, subject to the paper's limits on representativeness and prospective clinical evidence. (Main, pp 15–16.)

## Background

The authors frame facial appearance as an accessible source of health-related information that is difficult to quantify objectively. Their previous FaceAge model linked appearing older than chronological age with poorer survival; FAHR-Face investigates a foundation-model approach and a separate outcome-trained survival model. FaceAge is a comparator in this paper, not another name for FAHR-FaceAge. (Main, pp 1–2, 7–8.)

The journal PDF identifies Fridolin Haugg and Grace Lee as joint first authors, gives the DOI above, and labels the article “Lancet Digit Health 2026”. This page uses that journal-PDF year. Source coverage comprises the 17-page main PDF and the supplied supplementary appendix, whose 34-page PDF has a cover, printed pages 1–31, and a completed two-page TRIPOD+AI checklist that is outside that page numbering (the main text's appendix pp 32–33). (Main, pp 1, 7; appendix cover and PDF pp 32–34.)

## Method

**Foundation stage.** The appendix specifies exactly **40,615,808** WebFace42M images, approximately **2 million** individuals, and **112x112** pixel inputs. FAHR-Face starts from the pretrained `facebook/vit-mae-base` weights, uses **16x16** pixel patches and a **75%** masking rate, and interpolates positional embeddings for the smaller input resolution. Its facial-image training uses AdamW, learning rate **1.5e-5**, weight decay **0.05**, beta values **(0.9, 0.9999)**, batch size **1024**, and **23 epochs**. The self-supervised paradigm label describes this foundation stage; the downstream models are supervised. (Appendix, p 1.)

**Age stage.** FAHR-FaceAge adds a linear regression head to the CLS-token representation. The first age-training stage combines IMDB-WIKI, KANFace, FG-NET, CACD, AFAD, MegaAge, MORPH, and LAGENDA, with age-dependent oversampling. A second stage uses UTK and AgeDB with balancing within **5-year** bins to **200 samples** per bin. The first stage uses mean absolute error (MAE) loss for **30 epochs**, batch size **64**, and learning rate **1e-5**; the second uses MAE loss for **10 epochs**, batch size **8**, and learning rate **1e-6**. APPA-REAL is reserved for evaluation. The biological-age interpretation is supported by subsequent associations with survival rather than by a biological-age training label. (Main, pp 6–7; appendix, pp 2–3.)

Define **FAD = FAHR-FaceAge minus chronological age**, in years. Positive FAD means the model estimates an older face age than chronological age. (Main, p 7.)

**Survival stage.** Harvard-RT contains **38 183** patients; its random **90:10** split gives **34 363** training images and **3820** held-out test images. The appendix says **5%** of training data was used for validation. A separate linear head maps the pretrained CLS representation to a survival score. A ranking loss compares an observed death with a patient observed to survive longer; it also includes a smoothing regularizer. Training uses **10 epochs**, batch size **32**, learning rate **1e-5**, and regularization strength **1e-4**. Scores are min–max scaled to **0–1 separately for each evaluation dataset**. The resulting score is a relative ranking biomarker; the scaling description does not establish a calibrated probability of death at a fixed time. (Main, p 7; appendix, pp 5–6.)

**Clinical evaluation.** FAHR-FaceAge is evaluated in all **38 183** Harvard-RT patients; FAHR-FaceSurvival is evaluated in the **3820** held-out patients. Both are externally evaluated in **4892** Maastro-RT patients. Photographs precede radiotherapy. The appendix describes Maastro selection excluding metastatic disease, palliative treatment, and breast DCIS. This external cohort therefore differs in case mix from Harvard-RT. (Main, pp 3, 7–8; appendix, p 6.)

Overall survival runs from photograph acquisition to death or last follow-up, censoring surviving patients. Cause of death was unavailable. The Harvard multivariable Cox models adjust for age, sex, race or ethnicity, cancer site, treatment intent, treatment year, and radiation technique, with univariate screening described in Methods. The main Maastro models adjust for age, sex, and cancer site. C-index, time-dependent AUC, Kaplan–Meier curves, and AIC serve different evaluation purposes. Subgroup adjustment sets are sometimes reduced for limited event counts. (Main, pp 7–9, 12–15; appendix, pp 6–7, 22–25.)

## Results

**Selected results, not a transcription of every subgroup or table.** Numbers below retain the source's precision, including its p-value thresholds.

| Evaluation | Reported result | Source |
|---|---|---|
| Age estimation, APPA-REAL, n=6783 | MAE **5.1 years**, versus **6.92 years** for the randomly initialized ViT baseline | Main, pp 3–4, 7; appendix, pp 3–5, 10 |
| Age estimation, Harvard-RT, n=38,183 | FAHR-FaceAge MAE **7.5 years**, FaceAge MAE **7.2 years**; average bin-wise MAE **6.1 years** versus **11.3 years**, respectively | Appendix, pp 3–4; Extended Data Fig 1 |
| Single-predictor survival ranking, Harvard-RT, n=38 183 | FAD C-index **0.57**, versus **0.52** for FaceAge minus chronological age | Main, p 8; Fig 2C |
| Survival ranking, Harvard-RT held-out test, n=3820 | FAHR-FaceSurvival C-index **0.72**; randomly initialized ViT baseline **0.66** | Main, p 8; appendix, p 7 |

The Harvard age-error comparison is important: FAHR-FaceAge does **not** have the lowest overall MAE in that patient cohort, although it has the lower average bin-wise MAE in the reported comparison. Neither age MAE nor the bin-wise metric is a survival-discrimination measure. The random-initialization comparisons also disable layer-wise learning-rate decay, as stated in the appendix; they should not be described as changing weights alone. (Appendix, pp 3–5, 7.)

| Adjusted association with overall survival | HR (95% CI) | p value | Analysis population / source |
|---|---|---|---|
| FAD, per decade | **1.14 (1.12–1.16)** | **<0.0001** | Harvard-RT multivariable n=34 775, 12 801 events; Table 1, p 9 |
| FAD ≥5 years versus <5 years | **1.21 (1.17–1.26)** | **<0.0001** | Same population, separate FAD parameterization; Table 1 |
| FAHR-FaceSurvival, per 0.1 unit | **1.17 (1.14–1.20)** | **<0.0001** | Harvard-RT test multivariable n=3478, 1318 events; Table 2, p 13 |
| FAHR-FaceSurvival ≥0.75 versus <0.25 | **3.23 (2.70–3.86)** | **<0.0001** | Same test analysis population, categorized-score model; Table 2 |
| FAD, per decade | **1.13 (1.06–1.20)** | **0.0003** | Maastro-RT cohort n=4892, 1811 deaths; age-, sex-, cancer-site-adjusted model; Fig 4C, p 14; Extended Data Table 1 |
| FAHR-FaceSurvival, per 0.1 unit | **1.09 (1.06–1.11)** | **<0.0001** | Same Maastro cohort and adjustment set, separate model; Fig 4D |

These Harvard adjusted-analysis sample sizes are smaller than the corresponding full cohorts. Table 2 calls the score categories quartiles, but they are fixed score intervals with unequal numbers of patients; this page does not reinterpret them as four equal-sized patient groups. The **3.23** figure is an adjusted hazard ratio, not a mortality-probability ratio. (Tables 1–2; Extended Data Table 1.)

In Maastro-RT, a combined Cox model including both biomarkers and adjusting for age, sex, and cancer site gives FAD HR **1.07 (1.01–1.15), p=0.030**, and FAHR-FaceSurvival HR **1.08 (1.06–1.10), p<0.0001**. AIC is **26560** for the combined model, **26602** for FAD alone, and **26563** for FAHR-FaceSurvival alone. This supports complementary prognostic information and improved penalized model fit in that analysis; it does not itself demonstrate improved treatment decisions. (Main, p 15; Fig 4F.)

**Heterogeneity and robustness.** Generalisability is qualified by the actual subgroup results. For example, the Harvard-RT test Hispanic subgroup contains **59 patients** and has a continuous-score adjusted HR **1.18 (0.99–1.41), p=0.060**, with the reduced age/sex adjustment set stated in the appendix. The robustness analysis detects a mean estimated-age increase of **1.11 years** after nose correction in **174 photograph pairs**, **p<0.0001**, while the other listed paired comparisons are reported as not statistically different. The authors nevertheless warn that image quality, lighting, and facial expression can affect accuracy. (Appendix, pp 5, 11, 24–25; main, pp 8, 11–12, 16.)

**Attention and independence.** The authors report different average attention regions for the two models, low FAD–score correlations, and near-orthogonal final embeddings, and they present these analyses as showing the two models' independence: “Attention maps showed their independence” (main p 16), under appendix headings on interpretability, independence, and biological basis. They also read the attention regions biologically, describing the area under the eyes and around the nose as “regions of the face linked with dying” and the nasolabial folds and temples as “regions associated with ageing”. This page adds its own caution: the reported correlations are low but not zero (R 0.22 in the Harvard-RT test set and R 0.16 in Maastro-RT), so different attention patterns and low correlation are not by themselves proof of statistical independence or of a causal biological mechanism. (Main, pp 12, 15–16; appendix, pp 7–8, 16.)

## Figures

[figure-extract-deferred] Raster extraction is deferred for this page. No figure images are embedded and no `figures_manifest` is claimed. The inventory below summarizes the source's figure captions; where a numeric plot annotation is used elsewhere, its figure or table locator is given separately. No visual-completeness claim is made.

Source for all listed figures: Haugg et al. (2026), *Foundation artificial intelligence models for health recognition by use of face photographs (FAHR-Face): a model development and validation study*, main article and supplementary appendix.

- **Figure 1, p 3:** foundation-model and two-task workflow, with Harvard-RT patient characteristics.
- **Figure 2, pp 4–7:** age estimation, FAD, comparisons with FaceAge, and Harvard-RT survival analyses.
- **Figure 3, pp 10–12:** Harvard-RT test survival-score distributions, risk stratification, attention mapping, early mortality, and subgroup C-indices.
- **Figure 4, pp 14–15:** external Maastro-RT survival analyses, biomarker correlation, combined models, and comparisons with FaceAge.
- **Extended Data Figure 1, appendix pp 10–11:** age-model benchmarks and paired robustness comparisons.
- **Extended Data Figure 2, pp 12–13:** diagnosis-specific Harvard-RT Kaplan–Meier comparisons using FAD.
- **Extended Data Figure 3, pp 14–15:** lifestyle-factor associations with FAD.
- **Extended Data Figure 4, p 16:** attention maps, biomarker correlation, and embedding cosine similarity.
- **Extended Data Figure 5, pp 17–18:** masked reconstruction of synthetic faces; this is a reconstruction demonstration, not clinical validation.
- **Extended Data Figure 6, p 19:** age-dataset collection, age distributions, and oversampling.

The appendix also contains **Extended Data Tables 1–5**: cohort characteristics; FAD subgroup Cox analyses; survival-score subgroup Cox analyses; prior FaceAge Cox analyses; and diagnosis grouping by ICD codes. These tables were read for this page; their complete contents are not reproduced here. The appendix ends with the completed two-page TRIPOD+AI checklist (appendix PDF pp 33–34).

## Key innovation

The contribution is a reusable facial representation adapted to two differently supervised biomarkers, with clinical evaluation distinguishing facial-age deviation from an outcome-trained survival score. The second cohort and joint prognostic models test transfer and complementarity within the reported study setting. The paper's proposals for clinical use remain proposals pending broader validation and prospective trials. (Main, pp 2, 15–16.)

## Lineage

**Grew out of**

- [MAE](src-mae-2021.md) (`he2021mae`; method and weights). For: FAHR-Face, a foundation model trained on facial photographs. Kept: the trained base-sized model and its training task: most image patches are hidden and their pixels reconstructed. Changed: smaller input images with interpolated position embeddings; training continued on face photographs. “The fine-tuning process leverages transfer learning from the pre-trained weights of the 'facebook/vit-mae-base' \[3\] model” (supplement, PDF p. 2)

**Undecided**

- Bontempi et al., 2025, FaceAge. For: The paper says that the authors developed FaceAge in their previous study to estimate biological age from facial photographs, and its new FAHR-FaceAge has nearly the same name and the same task. Against: The paper uses FaceAge as the earlier model against which the new one is compared, and it names no design, training method or weights that were taken over from it.

**Source not named**

- the two-stage, age-balanced fine-tuning of FAHR-FaceAge: no source given.
- the ranking loss that trains FAHR-FaceSurvival: described as custom, no source given.

## Connections

- [src-mae-2021](src-mae-2021.md) (builds-on) MAE: FAHR-Face starts from the released masked-autoencoder model and continues its training on face photographs with the same task: most patches of an image are hidden and their pixels reconstructed. It is then fine-tuned for age and for survival.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (uses) TRIPOD+AI: The FAHR-Face study follows TRIPOD+AI guidance for reporting clinical prediction models that use regression or machine learning.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: The FAHR-Face models use the Vision Transformer as their network: it treats a photograph as a sequence of small patches. The same network with random starting weights is the baseline that shows what the pretraining contributes.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: FAHR-Face learns from unlabelled face photographs by reconstructing hidden patches. It is then fine-tuned with labels in two separate models, one for estimating age from a face and one for predicting survival.
- [attention](../concepts/attention.md) (related) Attention: From the trained FAHR-Face models the authors generate attention maps, which show the regions of the face that contribute most to a prediction. The age model and the survival model turn out to rely on distinct regions.

## Common confusions

- **FAHR-Face, FAHR-FaceAge, FAHR-FaceSurvival, and FaceAge:** the shared foundation, its two separately fine-tuned models, and a previous comparator are distinct.
- **Predicted age versus biological-age ground truth:** training uses chronological age labels; survival associations motivate the biological-age interpretation.
- **FAD versus facial age:** FAD subtracts chronological age and can be negative.
- **MAE (mean absolute error) versus MAE (masked autoencoder):** on this page MAE always means mean absolute error, the age-estimation loss and accuracy metric. The masked autoencoder is the self-supervised method behind the foundation model and its `facebook/vit-mae-base` starting weights; the paper's appendix uses the same letters for both. (Main, p 7; appendix, pp 1, 3, 18.)
- **Pre-training versus fine-tuning stage names:** on this page, as on [fine-tuning](../concepts/fine-tuning.md), pre-training is the stage that produces the starting weights (here the self-supervised foundation stage), and both age-training stages fine-tune the foundation model. The paper's own labels differ by place: the main article's Summary calls both age stages fine-tuning, Figure 1 labels them "pretraining and fine-tuning", and the appendix assigns the eight age-labelled datasets of the first, supervised age stage to "pre-training" and only UTK and AgeDB to "fine-tuning"; for the foundation stage, the main article (pp 2, 16) and the appendix's random-initialization baselines (pp 5, 7) say pre-training, as this page does, but appendix p 1 describes the masked-autoencoder training on WebFace42M as fine-tuning from the `facebook/vit-mae-base` weights. (Main, pp 1–3, 16; appendix, pp 1–3, 5, 7, 19.)
- **Age accuracy versus prognosis:** overall MAE, average bin-wise MAE, survival C-index, adjusted HR, and AIC measure different properties.
- **Survival score versus absolute probability:** dataset-specific min–max scaling supports a relative score; it does not supply a calibrated fixed-horizon mortality probability.
- **Prediction versus intervention:** retrospective prognostic associations and better Cox-model fit do not establish that altering facial appearance or acting on the score improves outcomes. Prospective clinical trials are explicitly called for. (Main, pp 7–16; appendix, pp 3–7.)

## Glossary terms

- **Masked autoencoder:** learns representations by reconstructing masked image patches from visible patches.
- **FAD:** FAHR-FaceAge minus chronological age, measured in years.
- **MAE:** mean absolute age-estimation error; average bin-wise MAE instead averages the errors calculated within age bins.
- **Ranking loss:** trains survival-score ordering using comparable patient pairs.
- **C-index:** assesses survival-risk ordering; distinguish it from age accuracy and risk calibration.
- **AIC:** compares fitted models through likelihood with a parameter-count penalty; lower values are preferred in the paper's comparison.

## Quotes

> “Image quality, lighting, and facial expression can still affect accuracy”

— Main article, p 16, Discussion.

## Open Questions

- How well do the biomarkers transfer beyond the studied radiotherapy settings, particularly to other diseases, regions, and under-represented groups? The authors identify these as generalisability limits. (Main, p 16.)
- What standardized capture procedures and governance would be needed, and would prospective use alongside standard prognostic models improve clinical outcomes? The authors call for such work. (Main, p 16.)
- How should the separately dataset-scaled survival score be transported to a new population? The appendix describes scaling, but this page makes no claim that an absolute-risk deployment rule has been established. (Appendix, p 6.)
- The main text states that reporting followed TRIPOD+AI and points to appendix pp 32–33 for the checklist. The supplied appendix contains the completed two-page TRIPOD+AI checklist on its last two PDF pages, after printed p 31. This page has not assessed the checklist's entries and draws no reporting-compliance conclusion from it. (Main, p 7; appendix PDF pp 33–34.)
