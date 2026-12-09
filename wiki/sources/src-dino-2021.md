---
title: "Emerging Properties in Self-Supervised Vision Transformers"
type: source
tags: [ViT, CV, SSL, self-distillation, pretraining, self-attention]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [caron2021dino]
citation_key: caron2021dino
url: "https://openaccess.thecvf.com/content/ICCV2021/html/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.html"
year: 2021
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
task: self-supervised-image-pretraining
venue: "ICCV 2021"
key_innovation: "DINO uses cross-view self-distillation from a momentum teacher with centered, sharpened targets to train a vision backbone on unlabeled images."
lineage: [grill2020byol, caron2020swav, xie2020noisystudent]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Emerging Properties in Self-Supervised Vision Transformers (2021)

## TL;DR

DINO trains a visual encoder on unlabeled images by asking a student to predict the outputs of a slowly updated teacher on other crops of the same image. With Vision Transformers, the resulting features support strong frozen-feature nearest-neighbor classification and retain spatial information visible in last-layer attention maps (Abstract, §§3–4).

## 🎓 For the newcomer

- **Intuition.** Show the teacher a wide crop of an image and the student a different crop, sometimes seeing only a part of the image. The student learns to match the teacher's pattern of output scores. The teacher updates more slowly and provides the next targets from a running average of recent student weights.
- **Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md) explains where the training target comes from. [Vision Transformer](src-vit-2020.md) explains image patches and the summary token. [self-attention](../concepts/self-attention.md) explains how the summary token can draw on other image tokens.
- **Analogy.** Think of two representations of the same patient record, one limited to a visit and one covering a longer interval. Training for agreement across views could encourage features shared by the two representations. This analogy illustrates the matching objective. The paper's experiments use images.
- **Why it mattered.** In the paper's experiments, simply comparing frozen ViT features to labeled neighbors worked well. Attention maps also revealed aspects of object layout after pretraining that used unlabeled images. These are different tests of what one representation can retain (§4.2).

## Background

Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jegou, Julien Mairal, Piotr Bojanowski, and Armand Joulin investigated whether self-supervision gave vision Transformers distinctive feature properties. The CVF byline lists Facebook AI Research, Inria, and Sorbonne University. The authors compare DINO with contrastive, clustering, and representation-matching methods on matched and varied architectures (§§1–2, 4.1).

**Source edition.** CVF's ICCV 2021 open-access accepted paper, printed pp. 9650–9660, and its separate Supplementary Material, §§A–H. The local evidence files are the main paper and the supplement. The CVF record identifies the conference work. The reported results and page locators follow the supplied CVF PDFs.

## Method

**Target and matching objective.** Student $`g_{\theta_s}`$ and teacher $`g_{\theta_t}`$ have the same architecture and distinct parameters. Each maps a view $`x`$ through a backbone $`f`$ and projection head $`h`$, with $`g=h\circ f`$. Student probabilities are $`P_s(x)=\operatorname{softmax}(g_{\theta_s}(x)/\tau_s)`$ across the $`K`$ output dimensions. The implemented teacher probability is $`P_t(x)=\operatorname{softmax}((g_{\theta_t}(x)-c)/\tau_t)`$, using the running logit center $`c`$ and teacher temperature $`\tau_t`$ (Eq. 1 and Algorithm 1).

**Views and gradients.** With two global crops $`x_1^g,x_2^g`$ at $`224\times224`$ and smaller local crops at $`96\times96`$, the student sees all views in $`V`$ and the teacher sees the globals. For each teacher global view $`x`$, the student matches the target on every other view $`x'\in V`$, using $`H(P_t(x),P_s(x'))`$ in Eq. 3. Here $`H(a,b)=-\sum_i a_i\log b_i`$. Stop-gradient on the teacher makes the student loss update the student alone (§3.1, Fig. 2, Algorithm 1).

**Two moving averages.** The teacher starts from the student's parameters. The parameter update is $`\theta_t\leftarrow\lambda\theta_t+(1-\lambda)\theta_s`$, with $`\lambda`$ increasing from 0.996 to 1 on a cosine schedule. The logit-center update is $`c\leftarrow mc+(1-m)B^{-1}\sum_{i=1}^B g_{\theta_t}(x_i)`$ in Eq. 4. Algorithm 1 illustrates subtracting its running center from raw teacher logits before softmax. A lower teacher temperature sharpens the distribution. In the tested momentum-teacher setting, centering counteracts dominance by one output dimension and sharpening counteracts a uniform distribution (§3.1 and Supplement §D).

**Backbone and head.** The paper primarily studies ViT and also trains ResNet-50. The ViT uses the summary [CLS] token as input to the head. The default head has a three-layer MLP, an $`\ell_2`$-normalized bottleneck and a weight-normalized output layer. DINO's student and teacher share the head architecture. The setup described for ViT uses no batch normalization and no additional student predictor. Downstream evaluation uses backbone features (§§3.1–3.2 and Supplement §C).

**Evaluation.** In weighted $`k`$-nearest-neighbor classification, labeled training features vote for the query's label. The backbone stays frozen, and the supplement uses the final [CLS] representation with $`k=20`$ in the reported setup. Linear evaluation trains a supervised readout on frozen features. The ViT-S linear probe can concatenate class tokens across layers, while for ViT-B the reported protocol combines the final class token with average-pooled patch tokens. Fine-tuning adapts pretrained parameters for a downstream task (§3.2 and Supplement §F).

## Results

**ImageNet validation top-1 accuracy (%)**, selected main Table 2 rows. Parameter count is for the feature extractor. Throughput was measured on a V100 at 128 samples per forward pass. The ViT-S row in the same-architecture panel corresponds to ViT-S/16. Supplement §D reports longer pretraining for DINO, SwAV and MoCo-v2 in the main comparison than for BYOL. Supplement Table 4 matches pretraining duration at 300 epochs.

| DINO backbone | Parameters (M) | Images/s | Linear | Weighted k-NN |
| --- | --- | --- | --- | --- |
| ResNet-50 | 23 | 1237 | 75.3 | 67.5 |
| ViT-S/16 | 21 | 1007 | 77.0 | 74.5 |
| ViT-B/16 | 85 | 312 | 78.2 | 76.1 |
| ViT-S/8 | 21 | 180 | 79.7 | 78.3 |
| ViT-B/8 | 85 | 63 | 80.1 | 77.4 |

**Which components mattered?** Main Table 7 uses ViT-S/16 trained for 300 epochs. Accuracy is ImageNet validation top-1 (%). The baseline uses momentum, multi-crop, centering and sharpening, cross-entropy and no predictor. The variants remove or replace a component or add a predictor. The Sinkhorn-Knopp variant replaces centering, and the MSE variant drops sharpening as part of changing the loss (Supplement §B).

| Configuration | k-NN | Linear |
| --- | --- | --- |
| Baseline | 72.8 | 76.1 |
| Student copy in place of momentum teacher | 0.1 | 0.1 |
| Sinkhorn-Knopp | 72.2 | 76.0 |
| Two global crops only | 67.9 | 72.5 |
| MSE | 52.6 | 62.4 |
| Additional student predictor | 71.8 | 75.6 |

**Retrieval and transfer.** On revisited Oxford, the DINO ViT-S/16 pretrained on ImageNet scored 41.8 and 13.7 mAP on the Medium and Hard splits. Pretraining the same architecture on Google Landmarks v2 gave 51.5 and 24.3 (Table 3). On the Copydays strong subset, at $`224\times224`$ with ViT-B/16, supervised pretraining gave 76.4 mAP and DINO 81.7 (Table 4). After downstream fine-tuning, Table 6 gives 81.5 ImageNet top-1 for DINO ViT-S/16 and 79.9 for the supervised counterpart.

**Spatial information.** On DAVIS 2017 at 480p, frozen DINO ViT-S/8 features gave 69.9 on $`(\mathcal J\&\mathcal F)_m`$ versus 66.0 for the ImageNet-supervised ViT-S/8. The protocol uses nearest-neighbor correspondences across frames (Table 5 and §4.2.2). On PASCAL VOC12 validation images, Fig. 4 reports Jaccard similarities of 23.7 and 44.7 for supervised and DINO ViT-S/8 respectively. These probe thresholded last-layer attention and use the best head. Main Fig. 4 reports a 60% attention-mass threshold. Supplement §D describes an 80% threshold and repeats the ViT-S/16 random, supervised and DINO values from main Fig. 4. The source reports both thresholds, so the two descriptions are preserved separately. The supplementary comparisons support the authors' observation that spatial structure in ViT attention appears across several self-supervised recipes.

**Read the supplement alongside the headline table.** The ResNet-50 and ViT-S/16 weighted k-NN scores at 1% ImageNet labels are 47.2 and 61.3 in Supplement Table 1. Supplement Table 4 gives a matched 300-epoch comparison that includes BYOL, MoCo-v2 and SwAV on both backbones. Supplement Fig. 2 gives 66.6 top-1 with a previous-epoch teacher and 72.8 with the momentum teacher in its k-NN comparison. Supplement Table 7 reports 76.1 top-1 in a linear evaluation after 300 epochs with two global and ten local crops, taking 72.6h with peak memory of 15.4G per GPU across two eight-GPU machines.

## Figures

Figure raster export is deferred. The descriptions follow the captions and their associated sections.

- **Fig. 1 (p. 9650).** Last-layer [CLS] attention in a self-supervised ViT with $`8\times8`$ patches. Source — Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 1.
- **Fig. 2 (p. 9651).** Diagram of the two-view student and teacher, the stop-gradient, the momentum update and the cross-entropy. Source — Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 2.
- **Fig. 3 (p. 9656).** Attention of different final-layer heads for the [CLS] query of a DINO ViT-S/8. Color distinguishes heads. Source — Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 3.
- **Fig. 4 (p. 9656).** Thresholded attention masks and their agreement with PASCAL VOC12 masks. Source — Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 4.
- **Fig. 5 (p. 9657).** ImageNet k-NN accuracy versus throughput at different patch sizes after 300 epochs. Source — Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers*, Fig. 5.
- **Fig. S1 (Supplement §C).** Projection head with and without the normalized bottleneck. Source — Caron et al. (2021), Supplementary Material, Fig. 1.
- **Fig. S2 (Supplement §D).** Teacher and student k-NN performance during training and a comparison of teacher updates. Source — Caron et al. (2021), Supplementary Material, Fig. 2.
- **Fig. S3 (Supplement §D).** Teacher entropy and teacher–student divergence as centering and sharpening are varied. Source — Caron et al. (2021), Supplementary Material, Fig. 3.
- **Fig. S4 (Supplement §G).** Last-layer [CLS] attention on example images. Source — Caron et al. (2021), Supplementary Material, Fig. 4.
- **Fig. S5 (Supplement §H).** A two-dimensional visualization of per-class ImageNet features after PCA and t-SNE. Source — Caron et al. (2021), Supplementary Material, Fig. 5.

## Key innovation

DINO makes the cross-view agreement of centered, sharpened teacher probabilities the self-supervised task. The teacher is learned in the same run as the student. It receives only global crops, creating a local-to-global target when the student sees a local crop (§3.1). This setup also works with ResNet-50. The ViT experiments demonstrate strong nearest-neighbor classification and visible object-related attention (§4).

## Lineage

**Builds on.**

- [BYOL](src-byol-2020.md) (Grill et al., main ref. 23) is the authors' explicit inspiration for matching learned targets. DINO changes the matching loss and uses a symmetric network architecture with different teacher and student weights (§2).
- SwAV (Caron et al., main ref. 9 and Supplement ref. 5) supplies the projection-head design inspiration named in Supplement §C. Its multi-crop strategy is also used in §3.1 and varied experimentally in Supplement §E.
- *Self-training with Noisy Student improves ImageNet classification* (Xie et al., main ref. 62) supplies the link between self-training and knowledge distillation that the authors say they build on. DINO extends that connection to a training setup with unlabeled data and a dynamically built teacher (§2).

The introduction says the work was “inspired from these methods” after discussing the convnet self-supervision work of SwAV, SimCLR, BYOL and MoCo (§1, refs. 9, 11, 23 and 26). This is a collective statement of inspiration. The individual claims above have their own passages. ViT and the DeiT implementation supply a backbone. The paper compares the teacher's role to Mean Teacher and its averaging to Polyak–Ruppert averaging (§§2–3).

**Led to.** The authors propose image retrieval and weakly supervised segmentation as directions for using these features (§6). Those are proposed applications within this source's historical scope.

## Connections

- [src-vit-2020](src-vit-2020.md) (uses-backbone) — the paper's principal architecture is a ViT, evaluated with multiple patch sizes.
- [src-moco-2019](src-moco-2019.md) (shares-momentum-update) — both methods maintain a moving-average encoder. MoCo pairs its encoder with a contrastive dictionary, and DINO uses the teacher output as the distributional target.
- [src-simsiam-2021](src-simsiam-2021.md) (compares-with) — both methods stop gradients through target outputs. SimSiam uses a predictor and a copied target branch. DINO uses a separate momentum teacher with centered and sharpened logits.
- [contrastive-learning](../concepts/contrastive-learning.md) (related-approach) — the ablations compare cross-entropy matching and the InfoNCE recipe used by MoCo-v2.
- [fine-tuning](../concepts/fine-tuning.md) (evaluated-with) — downstream adaptation in §4.2.3 is a separate test from frozen-feature classification in §4.1.

## Common confusions

- **Attention map versus trained segmentation output.** Main Fig. 4 thresholds existing attention maps and compares them to reference masks. The training objective matches outputs across views and has no mask targets.
- **Unlabeled pretraining versus labeled evaluation.** DINO learns its backbone from unlabeled images. ImageNet k-NN evaluation uses the labels of its stored neighbors, and the linear classifier uses labels during its own training.
- **Crop size versus patch size.** A crop defines the view passed into a network. A ViT patch defines the spatial unit of tokenization within that view. Shorter patch sides increase the token count and affect memory and throughput (Table 1, §5).
- **Center versus teacher weights.** The center tracks the average of teacher logits. The momentum teacher tracks the student's weights. Each has its own rate (Algorithm 1 and Eq. 4).

## Glossary terms

- **Self-distillation.** A training objective in which a model learns from targets produced by a teacher derived during training from the student.
- **Momentum teacher.** Teacher with weights updated by an exponential moving average of student weights.
- **Centering and sharpening.** Subtract a running teacher-output center, then apply temperature-scaled softmax to concentrate the target distribution.
- **Collapse.** A representation that gives the same output across inputs, including a uniform target or one dominated by a single coordinate in this study.
- **Weighted k-NN.** A labeled prediction based on similarity-weighted votes of neighboring frozen features.
- **Multi-crop.** Sample several views at different sizes from one input image.

## Quotes

- “our teacher is dynamically built during training” — main §2, p. 9652.
- “only the global views are passed through the teacher” — main §3.1, p. 9652.

## Open Questions

- What teacher update rules improve on the momentum and previous-epoch alternatives compared in Supplement §D?
- Why does adding local crops to the BYOL configuration help early and then hurt in the experiments in Supplement §E?
- How far do the spatial properties of the features transfer to segmentation tasks with limited annotations (§6)?

