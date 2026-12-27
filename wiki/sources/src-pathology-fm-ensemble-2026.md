---
title: "Ensemble learning of pathology foundation models for precision oncology"
type: source
tags: [CV, pathology, foundation-model, ensemble-learning, contrastive-learning, weak-supervision, precision-oncology]
created: 2026-11-08
last_updated: 2026-12-27
status: cross-verified
sources: [luo2026pathologyensemble]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-09
citation_key: luo2026pathologyensemble
doi: "10.1016/j.ccell.2026.08.008"
url: "https://pubmed.ncbi.nlm.nih.gov/42721959/"
year: 2026
category: health-bio
architecture_family: hybrid
paradigm: other
key_innovation: "ELF trains a shared slide encoder across heterogeneous pathology foundation-model features and concatenates attention-pooled native embeddings for downstream oncology prediction."
lineage: [ilse2018abmil, vandenoord2018cpc, he2020moco, lenz2025cobra]
task: [disease-subtyping, biomarker-prediction, treatment-response-prediction]
venue: "Cancer Cell 44(10):1981-1996.e8"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Ensemble learning of pathology foundation models for precision oncology (2026)

> Xiangde Luo and Xiyue Wang are equal-contributing first authors. The journal issue is dated October 12, 2026; online publication was September 10, 2026 (article p. 1993; metadata checked against PubMed).
>
> **Source coverage.** The owner-supplied merged PDF contains the main article, STAR Methods, and Supplemental Information with Figures S1-S19 and Tables S1-S17. Its complete annotation-safe text was read. Results below retain their specific source locators and original precision. Source-internal discrepancies are disclosed rather than silently reconciled. No code, model weights, or participant-level dataset was executed or analyzed for this page.

## TL;DR

ELF (Ensemble Learning of Foundation models) combines five pretrained pathology models through a shared attention-based slide encoder trained on 53,699 whole-slide images. It improves the reported disease-subtyping, biomarker, and treatment-response benchmarks over the tested constituent and slide-level models. These retrospective prediction results support further validation; they do not establish which treatment causes better outcomes for an individual patient.

## 🎓 For the newcomer

- **Intuition.** Different pathology models encode different aspects of the same tissue. ELF learns how to summarize each model's tile features into a slide representation, then combines those summaries while retaining their original feature dimensions. The final representation can support a comparatively small downstream predictor.
- **Prerequisites.** [embedding-space](../concepts/embedding-space.md) for vector representations; [contrastive-learning](../concepts/contrastive-learning.md) for learning from matching and nonmatching representations; [self-supervised-learning](../concepts/self-supervised-learning.md) for the contrastive component; [softmax](../concepts/softmax.md) for normalized patch weights. ELF also uses cancer/normal and organ labels, so its complete pretraining procedure is not exclusively self-supervised.
- **Analogy, explicitly an analogy.** Think of several pathology-derived covariate blocks entering an epidemiological prediction model. Each block can contribute different information; combining blocks need not mean averaging their predictions or replacing them with one average block. Here the blocks are learned image features, and ELF additionally learns a shared way to pool patches. This is a prediction analogy, not meta-analysis, a causal estimator, or evidence that model features are independent.
- **Why it mattered.** In the evaluated settings, the paper offers a way to reuse complementary existing foundation models for slide-level clinical prediction, including tasks with limited labels, instead of developing another tile encoder from scratch. The price includes running the constituent feature extractors.

## Background

The paper motivates ELF by the heterogeneous pretraining datasets and strategies of existing pathology foundation models. A single model need not perform best across all downstream problems. The proposed contribution is to exploit complementary representations at the slide level while retaining information specific to each constituent model (Introduction and Discussion).

The five tile encoders are UNI, CONCHV1.5, GigaPath, H-Optimus-0, and Virchow2. The main slide-level comparators are CHIEF, Prov-GigaPath, and TITAN. Additional ablations compare pooling, attention-based multiple instance learning (ABMIL), COBRAII, and the distillation-based GPFM. These are ingredients or comparators.

## Method

### From tiles to an ensemble slide embedding

1. **Prepare images and extract features.** The CLAM toolbox segments tissue and extracts nonoverlapping patches. STAR Methods describes patching at 40×, 20×, or 10×; the reported main feature-extraction setting is 10×. Each constituent model supplies tile embeddings using its default settings (STAR Methods pp. e2-e3).
2. **Harmonize features for attention.** The heterogeneous feature dimensions are linearly interpolated to 768 dimensions and normalized by LayerNorm. The shared slide encoder uses 8 ABMIL attention heads, each processing a 96-dimensional slice. Gated attention scores are averaged across heads and softmax-normalized across patches. This is ABMIL attention, not a claim that the slide encoder is a Transformer (p. e3).
3. **Preserve native features.** The attention weights pool both the harmonized features and each encoder's original features. The harmonized slide vectors facilitate training; the native vectors preserve the constituent feature dimensions and are concatenated into the final slide representation. Thus dimensional harmonization for attention does not replace the final representation with an average 768-dimensional vector (p. e3; Table S9).

The frontmatter uses `architecture_family: hybrid` for the combination of pretrained tile encoders with an ABMIL slide module, and `paradigm: other` for contrastive plus auxiliary weakly supervised pretraining. These are vault classifications of the described system, not labels supplied by the authors.

### Pretraining

The development data comprise 53,699 H&E-stained WSIs from 11 public datasets and 20 anatomical sites, with a stated 90%/10% training/validation split. Only TCGA-THCA, TCGA-CESC, TCGA-ESCA, and TCGA-UCEC were included from TCGA (pp. e2, e4; Table S7).

- **Contrastive component.** The paper uses the MoCoV3 framework. Positive pairs can represent the same tissue region through different foundation models, or spatially overlapping views through the same model. Nonoverlapping regions supply cross-model and within-model negatives. The InfoNCE temperature is 0.2 (pp. e3-e4).
- **Auxiliary labels.** Binary cancer/normal and 20-organ classification provide weak supervision. The combined objective is $`L_{\mathrm{total}}=L_{\mathrm{cont}}+\lambda L_{\mathrm{cls}}`$, with $`\lambda=1`$ in the training settings. The classification term averages the cancer and organ cross-entropy losses over the two views (p. e4).
- **Training setup.** The stated setup uses 300 epochs, 8 NVIDIA H100 GPUs, effective batch size 768, up to 4,096 patch embeddings per sample, AdamW, a peak learning rate of $`1\times10^{-4}`$, and weight decay 0.05. Checkpoints were evaluated every 2 epochs and selected using organ and cancer/normal classification (p. e4).
- **Unresolved source discrepancy.** The contrastive-pretraining description sets the momentum coefficient to 0.99 (p. e3), while the training-settings paragraph describes a cosine schedule from 0.996 to 0.999 (p. e4). This page does not choose between them.

### Downstream evaluation and clinical design

The slide encoder is frozen for downstream evaluation. Classification uses logistic-regression probing; aneuploidy regression uses XGBoost "with the same linear probing strategy" (p. e4). The paper does not state which XGBoost booster it used; since XGBoost's default booster is tree-based, "linear probing" for this regression task is best read as the paper's own label (a page note, not a statement of the source). Patient-level splitting or official partitions are used; where a patient has multiple slides, predictions are averaged at patient level (pp. e4-e5).

- **Disease subtyping:** BCCC, BRACS, and EBRAINS use their stated benchmark splits. BCCC removes one low-quality training slide; its final training/test counts are 1,434/397. BRACS uses 395/65/87 training/validation/test WSIs; EBRAINS uses 1,151/595/573 (p. e5; Table S10).
- **Biomarkers:** the TCGA panel contains 84 biomarker-cancer combinations involving 28 biomarkers and 14 cancer types, with at least five altered cases per evaluated pair. CRC generalization uses SR386 for development and SR1482, MCO, and TCGA-CRC for external evaluation. Marker-specific denominators vary (p. e5; Tables S11-S12).
- **Other molecular tasks:** aneuploidy regression and WGD classification share the TCGA split of 6,163/889/1,767 patients. TMB classification uses a cutoff of 10 mut/Mb and five-fold patient-level cross-validation (pp. e5-e6; Tables S13-S14).
- **Therapy response:** the anticancer analysis contains eight breast/ovarian cohorts with 679 patients. The IMPRESS chemotherapy and trastuzumab cohorts are external evaluations of models developed with TransNEO. The immunotherapy analysis contains 13 cohorts with 1,057 patients; Stanford lung models are applied to CMB and MSKCC lung cohorts, and the breast neoadjuvant model is applied to advanced breast cancer (pp. e6-e7; Tables S15-S16).
- **Endpoints differ:** durable immunotherapy response is PFS ≥6 months in advanced disease and PFS ≥24 months in nonadvanced disease; the breast neoadjuvant endpoint is pCR at surgery. These outcomes must not be pooled conceptually as one uniform clinical endpoint (pp. 1990, e7).
- **Missingness and inference:** the paper restricts analyses to matched cases with the variables needed for that analysis, including PD-L1 where applicable; missing Stanford TMB values use cohort-median imputation. It reports no prospective sample-size calculation and no randomized treatment allocation (pp. e4, e7).

Statistical uncertainty depends on the analysis: cross-validation summaries can be mean ± standard error over folds; held-out-test summaries use bootstrap or DeLong procedures as specified. Aggregate task comparisons use paired Wilcoxon tests, and prespecified comparisons with the three main competitors receive Bonferroni correction. These uncertainty types are not interchangeable (p. e8; figure and table captions).

## Results

### Disease subtyping and biomarker prediction

Selected results below are transcribed at their reported precision; they are not newly calculated estimates.

| Evaluation | Source-reported ELF result | Scope and locator |
|---|---|---|
| BCCC, 2/3/5 classes | BA 0.961 (95% CI: 0.941–0.979); 0.871 (0.839–0.903); 0.709 (0.663–0.752) | BCCC test n = 397 WSIs; main text p. 1983 and Fig. 2A |
| BRACS, 7 classes | BA 0.457 (95% CI: 0.359–0.566) | Test n = 87 WSIs; TITAN BA 0.393; main text p. 1983 and Fig. 2A |
| EBRAINS, 12/30 classes | BA 0.907 (95% CI: 0.869–0.944); 0.757 (0.716–0.795) | Test n = 573 WSIs; main text p. 1983 and Fig. 2A |
| TCGA biomarker panel | AUC 0.719 ± 0.142 | Reported aggregate across 84 biomarker-indication combinations; 6,510 patients, 7,721 WSIs; main text pp. 1986, 1988 and Fig. 3A. The prose sentence does not label the ± term's uncertainty type; this page does not treat it as one task's CI. |
| Aneuploidy regression | Pearson correlation 0.645 ± 0.014; MSE 40.308 ± 1.687; R² 0.414 ± 0.018 | Test n = 1,767 patients; mean with bootstrap SD, Fig. 3D and p. 1988 |
| WGD classification | AUC 0.845 ± 0.010 | Same test population; bootstrap SD, Fig. 3D and p. 1988 |

CRC marker-specific evaluation is important. Table S4 reports MCO ELF AUCs of 0.843 for BRAF, 0.636 for KRAS, and 0.897 for MSI. In that table, BRAF PPV/NPV are 0.347/0.953 and MSI PPV/NPV are 0.552/0.950. These are operating-point-dependent quantities, not replacement molecular assays. Table S12 gives MCO n = 1,488 for BRAF and MSI and n = 1,490 for KRAS.

### Treatment response and external validation

For four cross-validation anticancer cohorts, the main text reports AUCs of 0.710 ± 0.032 for metastatic breast/platinum (n = 77), 0.761 ± 0.018 for ovary/platinum (n = 158), 0.749 ± 0.040 for breast/trastuzumab Yale (n = 85), and 0.817 ± 0.076 for ovary/bevacizumab (n = 36). Figure 4 specifies standard errors across folds for these cross-validation cohorts (pp. 1988-1990).

In external IMPRESS testing, chemotherapy-response AUC is 0.668 (95% CI: 0.515–0.806; n = 64) and trastuzumab-response AUC is 0.662 (0.530–0.790; n = 62). Adding CD8 to ELF predictions gives AUCs of 0.743 and 0.759, respectively (main text p. 1990, Fig. 4C). These are regimen-specific prediction tasks with different patient groups.

For immunotherapy, Table S5 reports an average across eight cancer types of 0.724 ± 0.013 for ELF. Its external-cohort entries are:

| External cohort | Patients (Table S16) | ELF AUC with 95% bootstrap CI (Table S5) |
|---|---|---|
| Breast advanced | 33 | 0.798 (0.635–0.936) |
| Lung, CMB | 34 | 0.684 (0.481–0.864) |
| Lung, MSKCC | 275 | 0.640 (0.573–0.708) |

The PD-L1-matched analyses use narrower populations: Stanford n = 127 and MSKCC n = 226 (Fig. 5B-C). In MSKCC, the main text reports AUC 0.640 for ELF, 0.603 for PD-L1, 0.506 for TMB, and 0.722 for the composite model combining the pathology prediction with PD-L1 and TMB (p. 1991). At the internally selected and externally locked threshold of 0.441, Table S6 reports the combination model's sensitivity 0.86 (95% CI: 0.78–0.92), specificity 0.44 (0.37–0.52), PPV 0.48 (0.41–0.56), and NPV 0.84 (0.75–0.91). The main text explicitly notes lower specificity than PD-L1 alone. Improved sensitivity and NPV therefore do not mean improvement in every operating characteristic.

Figure S14's caption reports statistically significant PFS differences between ELF-predicted risk groups (two-sided log-rank tests) in the two lung cohorts, advanced breast cancer, and head and neck cancer, but not in advanced bladder or endometrial cancer, whose panels show HR 1.86 (0.95-3.63), P = 0.0650 and HR 1.76 (0.99-3.13), P = 0.0510. The lung cohorts were split at the fixed threshold from the Stanford training cohort, the other four at each cohort's median predicted risk score (Figure S14). The survival analyses are observational prognostic stratification within treated cohorts; treatment-benefit heterogeneity is not identified by those curves.

The authors state that many results are based on retrospective and single-institution cohorts "with some notable exceptions", which they do not name. They also state that H&E histology-based predictions alone may be insufficient to guide clinical treatment decisions, that integrating genomics, imaging, or clinical records may further improve performance, and that the choice of base models was guided by their availability and benchmark performance at the time of development. Prospective trials in diverse populations remain necessary for clinical translation (Limitations, p. 1992).

### Ablations and computational cost

- Table S1 compares individual-model and ensemble aggregation. Its ABMIL ensemble concatenates the five models' tile-level features and feeds them into ABMIL, while mean pooling, COBRAII and ELF are evaluated by linear probing. For EBRAINS, the ensemble BA is 0.699 ± 0.021 with ABMIL, 0.706 ± 0.021 with COBRAII, and 0.757 ± 0.021 with ELF; uncertainties are bootstrap SDs. Table S3 reports average BA 0.6881 for COBRAII_50K and 0.7746 for ELF across six tasks.
- Figure S3 studies pretraining-data scale. Figure S4 varies the number of included models while retaining the same pretrained ELF slide encoder; it is not a set of separately pretrained encoders for every ensemble size. The authors report diminishing gains with larger data volumes and ensemble sizes (p. 1986; SI pp. 3-4).
- The 0.15 M parameter count refers to the ELF slide encoder, not the complete five-encoder system. On 573 EBRAINS test WSIs using an NVIDIA L40S GPU, the paper reports 0.1 s per slide for slide encoding, but 849 s end-to-end in sequential deployment and 202 s with the five feature extractors on separate GPUs. Tile extraction dominates cost (p. e3).

### Source-internal discrepancies retained

- **Momentum:** 0.99 in the conceptual description versus 0.996 to 0.999 in training settings (pp. e3-e4).
- **Subtyping values:** Table S3 reports BCCC ELF BA 0.9644/0.8603/0.7017, while the main results paragraph reports 0.961/0.871/0.709. They are retained with separate locators; this page does not infer a common run or silently substitute one set for the other.
- **CRC AUCs:** the main text reports external BRAF AUCs of 0.777/0.842/0.763 for SR1482/MCO/TCGA-CRC; Table S4 reports 0.776/0.843/0.762. The MCO entries above explicitly use Table S4. The source does not establish that every difference is explained by rounding.
- **Anatomical sites:** the pretraining prose lists soft tissue, while Table S7 lists spleen. The page retains the reported 20-site total and does not resolve the organ-label difference (p. e2; SI p. 23).
- **MSKCC regimen counts:** Figure S15 gives 138 ICI-monotherapy and 137 combination-therapy patients; Table S17 gives concurrent chemotherapy Yes 97 and No 178. These source groupings/counts remain unreconciled, so this page does not use them as equivalent denominators.

## Figures

[figure-extract-deferred] Tracked figure crops and a figure manifest are deferred. The descriptions below summarize the complete annotation-safe **caption text**, without reproducing images or inferring unreported panel values. Safe page renders used to check selected methods/tables are distinct from a complete visual inspection of every figure.

Collective attribution for the deferred figures: Source: Luo et al. (2026), *Ensemble learning of pathology foundation models for precision oncology*, main Figures 1-5 and Supplemental Figures S1-S19.

- **Figure 1:** model pretraining, pretraining-data distribution, clinical task overview, model comparisons, and external-validation overview.
- **Figure 2:** six disease-subtyping tasks, embedding visualization, constituent-model comparison, and alternative ensemble methods.
- **Figure 3:** TCGA biomarker prediction, biomarker heatmap, CRC validation, and aneuploidy/WGD performance.
- **Figure 4:** anticancer-response prediction, survival stratification, TransNEO-to-IMPRESS validation, and representative HER2-positive breast histology/attention examples.
- **Figure 5:** immunotherapy cohorts; matched PD-L1 analyses; operating characteristics; response groups and PFS analyses. Its panels use different full-cohort and matched-subset denominators.
- **S1-S2:** clustering comparisons and correlations of attention scores/slide embeddings.
- **S3-S4:** pretraining-data and ensemble-size ablations.
- **S5-S8:** detailed TCGA biomarker results, aneuploidy/WGD and TMB comparisons, and IMPRESS ablations.
- **S9-S11:** representative HER2-positive breast, triple-negative breast, and ovarian histology/attention examples, as interpreted by the source captions.
- **S12-S15:** external immunotherapy ablations, decision curves, survival analyses, and MSKCC treatment subgroups.
- **S16-S18:** representative advanced breast, neoadjuvant breast, and head/neck immunotherapy examples.
- **S19:** CellViT-based tumor/TME patch composition in high-attention regions; the caption explicitly calls the analysis descriptive, with no inferential test. It does not establish causal tissue mechanisms.

Supplementary tables cover aggregation/method comparisons (S1-S3), a patch-magnification ablation of biomarker prediction (S8), the feature-harmonization ablation (S9), CRC performance (S4), immunotherapy performance/operating points (S5-S6), pretraining composition (S7), and downstream populations/clinical characteristics (S10-S17). All are included in the merged PDF.

## Key innovation

The contribution is a jointly pretrained, shared slide-aggregation module for heterogeneous pathology foundation-model features, combining cross-model/cross-view alignment with weak supervision. Final attention pooling preserves native encoder features before concatenation. This differs from directly concatenating the models' high-dimensional features for a multiple-instance classifier, which the authors say typically demands large-scale labeled data and may introduce training instability, and from distillation into a replacement tile encoder (pp. e2-e4; Discussion).

## Lineage

**Grew out of**

- Ilse, 2018, Attention-based deep multiple instance learning (ABMIL) (`ilse2018abmil`; method; no page here). For: ELF. Kept: a learned attention weight for each image tile, with which the tiles are averaged into one description of the slide. Changed: eight such networks side by side, shared by the features of five models and trained in advance without task labels. “ELF employs the attention-based multiple instance learning (ABMIL) model \[28,71\] with multiple attention heads as a backbone, \[6,29,74\] because many recent studies \[18,75,76\] have demonstrated that ABMIL is a broadly applicable and effective method” (PDF p. 20)
- van den Oord, 2018, Representation learning with contrastive predictive coding (InfoNCE) (`vandenoord2018cpc`; method; no page here). For: ELF (Ensemble Learning of Foundation models), a pretrained slide-level foundation model. Kept: the InfoNCE contrastive loss: pull a query to its positive key and away from negative samples. Changed: positive and negative pairs are formed across foundation models and tissue regions, and a weakly supervised classification loss is added. “The contrastive loss follows the InfoNCE formulation,80 where for a given query q, the objective maximizes agreement with its corresponding positive key k+ while minimizing similarity to negative samples:” (PDF p. 21)
- [MoCo](src-moco-2019.md) (`he2020moco`; method). For: ELF. Kept: contrastive learning with a base encoder and a slowly updated momentum encoder. Changed: what counts as a matching pair: the same tissue seen by different pathology models, or overlapping regions seen by one model; a classification task is added. “We trained ELF with the momentum contrastive learning framework (MoCoV3), \[16\] which consists of a base encoder and a momentum encoder to learn discriminative slide-level representations.” (PDF p. 20)
- Lenz, 2025, Unsupervised foundation model-agnostic slide-level representation learning (COBRA II) (`lenz2025cobra`; method; no page here). For: ELF (Ensemble Learning of Foundation models), a pretrained slide-level foundation model. Kept: The outputs of several foundation models for tissue images are joined into one description of a slide, with weights that are learned. Changed: The weights are learned under the guidance of all five models together during pretraining. “Although both COBRAII and ELF integrate information from multiple foundation models, COBRAII learns attention weights by fusing features from multiple models and applies the same weights to tile-level features, whereas ELF jointly optimizes these weights under the supervision of all five models during pretraining” (PDF p. 7)

**Source not named**

- combining several pathology models by ensemble learning: earlier attempts are named mainly as what does not work well enough; one of them, COBRA II, is also said to integrate several foundation models, like ELF, though in another way.
- the added classification task (cancer or not, organ of origin): the text does not say where it was taken from; it cites CHIEF and SuperCLIP for training with both losses, contrastive and classification, and a supplement table puts a citation of CHIEF beside the weakly-supervised learning, to which this task belongs.

## Connections

- [src-moco-2019](src-moco-2019.md) (builds-on) MoCo: ELF trains with MoCo v3, using a slowly updated encoder. It matches descriptions of the same tissue region from different models, or descriptions of overlapping regions from the same model.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: ELF is pretrained with AdamW, a later version of the optimisation method Adam.
- [src-mae-2021](src-mae-2021.md) (uses) MAE: For its tests ELF adopts linear probing and cites MAE for it: the trained model is frozen, and only a simple classifier is fitted on its output for each task.
- [src-vit-2020](src-vit-2020.md) (uses) ViT: The ELF study applies the pretrained model CellViT-SAM-H to patches of tissue images. The title of the paper that it cites for this model describes it as vision transformers for cell segmentation.
- [fine-tuning](../concepts/fine-tuning.md) (contrasts-with) Fine-tuning: For downstream tasks, ELF leaves the slide encoder unchanged and fits a simple classifier to its output. The authors suggest this can help when there are too few data to fine-tune a model.
- [self-attention](../concepts/self-attention.md) (contrasts-with) Self-attention: ELF’s multi-head pooling differs from self-attention. Each head scores the image tiles, and the combined scores determine how much each tile contributes to the slide summary.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: ELF uses contrastive learning to bring together slide descriptions from different models or different views of the same slide. It pushes apart descriptions from separate tissue regions.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: ELF turns each tissue slide into one list of numbers, a point in an embedding space, by joining what five pathology models say about it. In this space, slides of the same brain tumour type lie in clusters.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (related) Self-supervised learning: ELF learns to align features from its pathology models without using slide labels. Another part of pretraining uses weak supervision to learn to detect cancer and identify the organ.
- [softmax](../concepts/softmax.md) (related) Softmax: ELF uses softmax as a standard step: it turns the raw attention scores of all image tiles of a slide into weights for averaging them, so that slides with few or many tiles can be treated alike.

## Common confusions

- **ELF versus feature concatenation into ABMIL.** Both end with model-specific information side by side, but Table S1's ensemble baseline concatenates the five tile-level feature sets and trains ABMIL on them for the task, whereas ELF pools each model's tile features with one shared attention module pretrained across all five models and then fits only a linear probe on the concatenated slide vectors.
- **Shared attention versus identical information.** Cross-model alignment trains the shared module while final features preserve model-specific information. Low correlation is the paper's evidence for complementarity, not proof of statistical independence.
- **ABMIL heads versus Transformer heads.** Both use attention terminology, but the described slide module performs gated patch weighting rather than Transformer query-key-value self-attention; see [attention](../concepts/attention.md) and [self-attention](../concepts/self-attention.md) for that mechanism.
- **Frozen representation versus no supervised learning.** Downstream predictors still require outcome labels, and pretraining includes weakly supervised metadata tasks.
- **Frozen-encoder probing versus fine-tuning.** Downstream evaluation fits logistic regression (XGBoost for aneuploidy) on frozen ELF slide embeddings; no encoder weights are updated for the task, unlike [fine-tuning](../concepts/fine-tuning.md). The paper presents this as useful when large datasets for model fine-tuning are not available (pp. 1983, e4).
- **Performance spread versus confidence interval.** Across-task SD, bootstrap SD, fold SE, and a 95% CI refer to different sources of variation. Keep the caption/table-specific interpretation.
- **Biomarker prediction versus assay replacement.** The authors discuss rule-out or prioritization roles; an AUC or a high NPV alone does not validate substituting image predictions for molecular testing.
- **Response prediction versus causal treatment selection.** Treatment was not randomized. Predicting outcomes among recipients does not estimate their counterfactual outcomes under another therapy.
- **Small slide module versus cheap complete system.** The feature extractors remain the major inference cost.
- **ELF name collision.** This pathology ensemble is distinct from the vault's [Embedded Language Flows](src-elf-2026.md) paper.

## Glossary terms

- **WSI:** whole-slide image, divided into patches for feature extraction and then pooled into a slide representation.
- **ABMIL:** attention-based multiple instance learning, here used to weight and aggregate patch embeddings.
- **Linear probing:** in this classification evaluation, logistic regression fitted to frozen slide representations; the regression task instead uses XGBoost.
- **BA:** balanced accuracy, the paper's primary disease-subtyping metric.
- **AUC:** area under the receiver operating characteristic curve, used for biomarker and response prediction.
- **MSI / WGD / TMB:** microsatellite instability, whole-genome doubling, and tumor mutational burden, with task definitions specified in STAR Methods.
- **pCR:** pathological complete response; distinct from the PFS-defined durable-response endpoints.
- **PD-L1 TPS:** programmed death-ligand 1 tumor proportion score, a comparator/composite-model input in the lung analyses.
- **TME patch:** in the S19 analysis, a patch with <50% neoplastic cells and ≥10% inflammatory cells; this operational definition is specific to that descriptive analysis.

## Quotes

> "Treatment allocation was not randomized."
>
> — STAR Methods p. e4, Sample size and data split.

## Open Questions

- The authors call for prospective trials in diverse populations; would the retrospective gains persist under prospective clinical use and heterogeneous workflows?
- The stated limitations include base-model selection guided by availability and benchmark performance at the time of development, the possibility that H&E predictions alone are insufficient to guide treatment decisions, and possible benefit from other modalities. Which model additions improve performance enough to justify their computational cost?
- Can the momentum specification, subtyping-run values, CRC discrepancies, site names, and MSKCC regimen counts be reconciled against author-provided implementation details? They remain open source questions here.
- How would calibration and clinical usefulness behave when biomarker prevalence or treatment practice changes? The present prediction and decision-curve results do not establish this across all deployment settings.
- Can the feature combination improve a separately designed causal treatment-effect study? The present nonrandomized prediction evaluation does not answer that question.
