---
title: "Barlow Twins: Self-Supervised Learning via Redundancy Reduction"
type: source
tags: [SSL, CV, CNN, pretraining, redundancy-reduction]
created: 2026-11-27
last_updated: 2026-12-17
status: cross-verified
sources: [zbontar2021barlow]
citation_key: zbontar2021barlow
url: https://proceedings.mlr.press/v139/zbontar21a.html
year: 2021
venue: ICML 2021
category: vit-ssl
architecture_family: cnn
paradigm: self-supervised
task: image-representation-learning
key_innovation: "Learn from two augmentations of each image by pushing their batch cross-correlation matrix toward the identity, rewarding agreement between matching features and penalizing correlation between different features."
lineage: [barlow1961possible]
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest e9c691c9 + Claude FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all eight chunks CLEAN, report _meta/audit-reports/2026-12-17-0259-src-barlow-twins-2021.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Barlow Twins: Self-Supervised Learning via Redundancy Reduction (2021)

## TL;DR

Barlow Twins trains image features to agree across two altered views of the same image and penalizes cross-view correlation between different features. A shared network processes both views. The loss uses their batch statistics to discourage the trivial solution of assigning every image the same representation.

## 🎓 For the newcomer

- **Intuition.** Imagine looking at two crops of every picture in a pile. The network produces a list of measurements for each crop. Across the pile, it should give consistent readings for the same measurement, while different measurements should capture different patterns.
- **Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md), [data-augmentation](../concepts/data-augmentation.md), and the [ResNet](src-resnet-2015.md) encoder.
- **Analogy.** Think of two repeat measurements on each participant in an epidemiological study. You want each measure to track the same between-participant differences on both occasions. You would also gain little from recording several measures that all carry the same signal. The parallel is limited to the pattern of correlations. The study itself evaluates learned features on image benchmarks.
- **Why it mattered.** The paper demonstrated a way to train useful visual representations by assigning the work of discouraging collapse to the loss itself. Its results also showed that expanding the training-only projector can help even when the representation used downstream stays the same size (§§2.2, 3, 4).

## Background

Jure Zbontar, Li Jing, Ishan Misra, Yann LeCun, and Stéphane Deny presented the work at ICML 2021 (PMLR 139, pp. 12310–12320). This page draws on the proceedings paper and its separate supplementary PDF (Appendices A–C). [Proceedings record](https://proceedings.mlr.press/v139/zbontar21a.html)

Invariance to augmentations gives a way to make training targets from unlabeled images. Agreement alone has a trivial solution, since a network could return the same vector for every view of every image. The paper distinguishes approaches that use negative sample pairs, predict cluster assignments across views, or introduce an asymmetric target branch. Its own proposal takes inspiration from H. Barlow's idea that sensory systems recode redundant inputs (§1).

## Method

**Two views and one shared network.** For a batch $`X`$, draw two augmentations of each image to obtain $`Y^A`$ and $`Y^B`$. The same function $`f_\theta`$ produces two batches of embeddings $`Z^A`$ and $`Z^B`$. Equation (2) treats the embedding dimensions as mean-centered along the batch. For sample index $`b`$ and output coordinates $`i,j`$, the cross-view correlation is

```math
\mathcal C_{ij} =
\frac{\sum_b z^A_{b,i}z^B_{b,j}}
{\sqrt{\sum_b(z^A_{b,i})^2}\sqrt{\sum_b(z^B_{b,j})^2}}.
```

The square matrix has one row per coordinate of view A and one column per coordinate of view B. Equation (1) defines the loss with a positive weight $`\lambda`$ as

```math
\mathcal L_{\mathrm{BT}} =
\underbrace{\sum_i (1-\mathcal C_{ii})^2}_{\text{invariance}}
+ \lambda\underbrace{\sum_i\sum_{j\ne i}\mathcal C_{ij}^{2}}_{\text{redundancy reduction}}.
```

The diagonal rewards high correlation between matching coordinates. The off-diagonal penalty targets both positive and negative correlations between different coordinates. The two terms together encourage stable features with a spread of information across coordinates. Algorithm 1 computes the matrix by standardizing along the batch and multiplying the transposed first view by the second view, divided by batch size. It backpropagates through the shared network. The base loss has no negative image pairs, predictor, stop-gradient operator, or momentum target encoder (§§1, 2.1, 5.1).

**Encoder, projector, and training (§2.2).** The ResNet-50 encoder drops its classifier and outputs a 2048-dimensional representation for downstream tasks. The projector maps it through three linear layers of width 8192. Its first two layers have batch normalization and ReLU. The loss consumes the projector's embeddings. Random cropping and resizing to $`224\times224`$ are always applied. Horizontal flipping, color jitter, grayscale, blur, and solarization are stochastic. Blur and solarization probabilities differ across the view pipelines. The authors reuse BYOL's augmentation parameters and follow its optimization protocol. The main pretraining run uses LARS, 1000 epochs, batch size 2048, $`\lambda=5\cdot10^{-3}`$, and weight decay $`1.5\cdot10^{-6}`$, with biases and batch-normalization parameters excluded from weight decay and LARS adaptation.

**Information bottleneck interpretation (Supplement §A).** The authors frame the goal as minimizing $`I(Z_\theta;Y)-\beta I(Z_\theta;X)`$, where $`X`$ is the input image, $`Y`$ its distorted view, $`Z_\theta`$ the network output, and $`\beta`$ the trade-off in this theoretical objective. The appendix assumes a deterministic encoder and approximates the embedding distribution as Gaussian to express the entropy terms using covariance log determinants. When $`\beta\le 1`$, the best solution to this trade-off is a constant representation, so the appendix keeps only the case $`\beta>1`$. The authors report that directly optimizing the determinants “does not lead to SoTA solutions”. They therefore replace the second term with a proxy that decorrelates the output units, and they state that each practical term shares its global optimum with the term it stands for. Consistency with the theoretical objective would compute the decorrelation term from a single branch's autocorrelation, while the implemented objective uses the cross-view matrix for both terms. The authors see no strong difference in performance between these alternatives in practice. The paper presents a connection through these approximations. One caution is added by this page and is not stated in the paper: the decorrelation penalty acts on pairwise correlations, so it does not by itself establish general statistical independence.

## Results

**ImageNet linear evaluation (Table 1, selected ResNet-50 rows).** The encoder is pretrained on ImageNet ILSVRC-2012 without labels, then frozen. The linear classifier is trained with labels and evaluated on the ImageNet validation set. Supplement §B.1 specifies 100 epochs, SGD, batch size 256, and a cosine learning-rate schedule. The SwAV row uses multi-crop, a strategy that trains on several crops of each image (explained on the [SwAV page](src-swav-2020.md)). Without multi-crop the table gives SwAV 71.8 top-1. The supervised ResNet-50 in the same table reaches 76.5 top-1. A dash below marks a result the table does not report.

| Method | Top-1 (%) | Top-5 (%) |
| --- | ---: | ---: |
| SimCLR | 69.3 | 89.0 |
| SimSiam | 71.3 | – |
| BYOL | 74.3 | 91.6 |
| SwAV | 75.3 | – |
| Barlow Twins | 73.2 | 91.0 |

**ImageNet low-label fine-tuning (Table 2, selected rows).** The pretrained encoder is fine-tuned on the same 1% and 10% labeled splits used by SimCLR, then evaluated on the validation set. Supplement §B.2 specifies 20 epochs, an initial learning rate of 0.002 for the encoder and 0.5 for the classifier, and no weight decay. Barlow Twins leads the listed methods in both metrics at 1%. SwAV leads both metrics at 10%. The supervised row is taken from Zhai et al. (2019).

| Method | Top-1, 1% | Top-1, 10% | Top-5, 1% | Top-5, 10% |
| --- | ---: | ---: | ---: | ---: |
| Supervised | 25.4 | 56.4 | 48.4 | 80.4 |
| BYOL | 53.2 | 68.8 | 78.4 | 89.0 |
| SwAV | 53.9 | 70.2 | 78.5 | 89.9 |
| Barlow Twins | 55.0 | 69.7 | 79.2 | 89.3 |

**Transfer with a frozen encoder (Table 3, selected rows).** Supplement §C.1 describes SGD-trained linear classifiers for Places-205 and iNaturalist2018, and SVMs for VOC07 with the regularization parameter selected by cross-validation. Barlow Twins is above the supervised reference on Places-205 and below it on VOC07 and iNat18. The SwAV row again uses multi-crop. Without it the table gives SwAV 52.8, 86.4 and 39.5. BYOL, not shown below, reaches 54.0, 86.6 and 47.6.

| Method | Places-205 top-1 | VOC07 classification mAP | iNat18 top-1 |
| --- | ---: | ---: | ---: |
| Supervised | 53.2 | 87.5 | 46.7 |
| SwAV | 56.7 | 88.9 | 48.6 |
| Barlow Twins | 54.1 | 86.2 | 46.5 |

**Transfer with detector fine-tuning (Table 4, selected rows and aggregate AP columns).** The protocols use a C4 backbone. Faster R-CNN is fine-tuned on VOC07+12. Mask R-CNN is trained on COCO 2017 train and evaluated on val using the COCO $`1\times`$ schedule (§3.2, Supplement §C.2). Barlow Twins exceeds the supervised reference in each aggregate AP column shown. MoCo-v2 has the highest value among the displayed methods in all three columns.

| Method | VOC07+12 detection AP-all | COCO box AP | COCO mask AP |
| --- | ---: | ---: | ---: |
| Supervised | 53.5 | 38.2 | 33.3 |
| MoCo-v2 | 57.4 | 39.3 | 34.4 |
| Barlow Twins | 56.8 | 39.2 | 34.3 |

**Training length in the ablations.** Every Barlow Twins ablation in §4, in Tables 5 and 6 and in Figs. 2–5, pretrains for 300 epochs instead of the 1000 epochs of the main run. Their accuracies should be compared with the 300-epoch baseline of 71.4% top-1, not with the 73.2% of Table 1.

**Loss ablations (Table 5).** These runs linearly evaluate the frozen 2048-dimensional res5 features. The authors conclude that both terms are necessary for good performance, and that removing either one leads to worse or collapsed solutions. With the redundancy term alone, top-1 accuracy is 0.1. The row on feature-dimension normalization tests a step that is common in losses built on cosine similarity, such as InfoNCE. There, each image's embedding is scaled to unit length, so that comparing two images gives a cosine similarity. Barlow Twins instead standardizes each coordinate across the images of the batch. In the test run the embeddings are normalized along the batch and then along the feature dimension, and a covariance matrix replaces the cross-correlation matrix. Top-1 accuracy falls slightly, to 69.8.

The two rows without batch normalization (BN) in the projector MLP form a stepwise test. Removing BN from the two hidden layers alone barely changes top-1 accuracy (71.2 against 71.4). Replacing the cross-correlation matrix with the cross-covariance matrix as well, so that features are no longer normalized along the batch, lowers it to 53.4. The table has no run that makes the second change while keeping hidden-layer BN.

| Loss function variant | Top-1 (%) | Top-5 (%) |
| --- | ---: | ---: |
| Baseline | 71.4 | 90.2 |
| Invariance term only | 57.3 | 80.5 |
| Redundancy reduction term only | 0.1 | 0.5 |
| Feature-dimension normalization | 69.8 | 88.8 |
| No BN in MLP | 71.2 | 89.7 |
| No BN in MLP and no loss normalization | 53.4 | 76.7 |
| Cross-entropy with temperature | 63.3 | 85.7 |

**Symmetry ablations (Table 6).** These change the Barlow Twins baseline, keeping its loss. The joint intervention lowers accuracy more than either intervention alone in these experiments.

| Added mechanism | Top-1 (%) | Top-5 (%) |
| --- | ---: | ---: |
| Neither | 71.4 | 90.2 |
| Stop-gradient | 70.5 | 89.0 |
| Predictor | 70.2 | 89.0 |
| Both | 61.3 | 83.5 |

**Batch size, augmentation, and projector (§4, Figs. 2–5).** With a learning-rate search for each batch size, the best reported Barlow Twins point in Fig. 2 is 71.7% at batch size 1024, and the curve at 256 drops less than the SimCLR comparison relative to each method's own best point. Fig. 3 reports a weakness. The authors find that Barlow Twins “is not robust to removing some types of data augmentations”, like SimCLR but unlike BYOL. They accept that this can be seen as a disadvantage compared with BYOL. They add that it can also be argued that their representations are better controlled by the chosen distortions. Fig. 4 shows improvement across the tested Barlow Twins projector output widths, which are the embedding dimensions, with $`\lambda`$ held fixed. The 2048-dimensional encoder output remains fixed across that sweep. The BYOL and SimCLR curves in Figs. 2–4 come from earlier papers (Chen et al., 2020a; Grill et al., 2020), so these comparisons are across studies. In Fig. 5 the authors find the method “not very sensitive” to $`\lambda`$. Table 7 reports 74.1% top-1 for the BYOL baseline and 72.3% for the BYOL variant using the Barlow Twins projector and a two-layer predictor. These are protocol-specific experiments, separate from the comparison in Table 1.

## Figures

[figure-extract-deferred] No images are reproduced here. Descriptions follow the figure captions in the admitted source files.

Source — Zbontar et al. (2021), *Barlow Twins: Self-Supervised Learning via Redundancy Reduction*, main Figs. 1–5 and Supplement Fig. 6.

- **Fig. 1 (main).** Twin networks encode distorted views of the same batch. The objective pushes their cross-correlation matrix toward the identity.
- **Fig. 2 (main).** For each method, reports top-1 accuracy relative to that method's best tested batch size.
- **Fig. 3 (main).** Shows how much accuracy Barlow Twins, BYOL and SimCLR lose as data augmentations are progressively removed.
- **Fig. 4 (main).** Plots performance against the final projector width, with $`\lambda`$ fixed in the Barlow Twins sweep.
- **Fig. 5 (main).** Plots Barlow Twins top-1 accuracy against the redundancy weight $`\lambda`$.
- **Fig. 6 (supplement).** Presents the information bottleneck interpretation of preserving information about an image while reducing information about its distortions.

## Key innovation

The identity target splits the training signal into matching a feature across views and reducing its redundancy with other features across views. The comparison in §5.1 places the latter mechanism alongside InfoNCE. The two objectives both use batch statistics, but InfoNCE contrasts samples and Barlow Twins penalizes correlations between embedding coordinates.

## Lineage

- **Builds on — Barlow (1961),** *Possible Principles Underlying the Transformations of Sensory Messages* (bibliographic key: barlow1961possible). Section 1 explicitly bases the proposed cross-correlation objective on the redundancy-reduction principle described in that work. Barlow (2001) is cited there as a review.
- **An interpretation, not a recorded predecessor — the information bottleneck.** Section 2.1 says that the objective “can be understood through the lens of information theory, and specifically as an instanciation of the Information Bottleneck (IB) objective (Tishby & Zaslavsky, 2015; Tishby et al., 2000)” (spelling as printed). Section 5.2 goes further and calls the method “just one possible instanciation of the Information Bottleneck principle applied to SSL”, without citing a work there. Supplement §A says that the loss is “only connected to the IB loss” through simplifications and approximations. These sentences say what the objective is an instance of. The paper names the source of the objective elsewhere. After describing Barlow's principle it writes: “Based on this principle, we propose an objective function” (§1). Neither of the two cited works therefore has a `lineage` key.
- **Implementation and comparisons.** BYOL supplies augmentation parameters and an optimization protocol. BYOL and SimSiam also motivate interventions in the symmetry ablation. The paper compares the resulting base objective to InfoNCE, asymmetric twins, hard whitening, clustering, and IMAX (§§2.2, 4, 5.1).

## Connections

- [self-supervised-learning](../concepts/self-supervised-learning.md) (instance-of) — the learning signal comes from paired distortions of unlabeled images.
- [src-resnet-2015](src-resnet-2015.md) (uses) — the encoder is a ResNet-50 without its final classification layer.
- [data-augmentation](../concepts/data-augmentation.md) (uses) — random distortions of one image produce its two views.
- [src-simclr-2020](src-simclr-2020.md) (contrasts-with) — uses augmented image pairs, with an InfoNCE-style comparison between samples.
- [src-byol-2020](src-byol-2020.md) (compares-with) — uses an asymmetric online/target pair. The paper adopts its augmentation parameters.
- [src-simsiam-2021](src-simsiam-2021.md) (compares-with) — a predictor and stop-gradient are part of the compared method. Barlow Twins tests them as additions to its own base setup.
- [src-swav-2020](src-swav-2020.md) (compares-with) — trains by predicting other views' cluster assignments.
- [src-moco-2019](src-moco-2019.md) (compares-with) — the result tables include MoCo and MoCo v2. Section 5.1 contrasts MoCo's large dictionary of stored negative samples with this method, which needs no such dictionary.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) — the paper distinguishes its coordinate-wise penalty from a loss with negative sample pairs.

## Common confusions

- **Self-supervised and contrastive.** Barlow Twins is a [self-supervised](../concepts/self-supervised-learning.md) method, but it is not a [contrastive](../concepts/contrastive-learning.md) one like [SimCLR](src-simclr-2020.md). Both kinds of loss draw the two views of an image together. A contrastive loss also pushes different images apart by using negative pairs. Barlow Twins has no negative pairs and instead decorrelates the coordinates of the embedding (§5.1).
- **Representation and embedding.** Section 2.2 calls the encoder output the *representations* and the projector output the *embeddings*. The downstream classifier consumes the former. The paper does not keep to these words everywhere. Supplement §A calls the network output a representation, and Algorithm 1 labels the whole network, projector included, as the encoder. [embedding-space](../concepts/embedding-space.md) discusses the same split between the space the loss uses and the space that is kept.
- **Cross-view decorrelation and whitening.** The redundancy term is a soft cross-view constraint. The hard-whitening method in §5.1 explicitly transforms each branch's embeddings before measuring their agreement.
- **Symmetric network and view pipeline.** The base network and update are shared across views. The augmentation probabilities for blur and solarization differ between the two views.
- **A useful small batch and a small default batch.** The two statements refer to separate experiments. The main run uses 2048 examples per batch for 1000 epochs, while Fig. 2 assesses sensitivity to batch size in 300-epoch runs with retuned learning rates.

## Glossary terms

- **Cross-correlation matrix** — pairwise correlations between the coordinates in one view and the coordinates in the other view, with images in the batch as the paired observations.
- **Projector** (also called a projection head) — the network placed after the encoder during pretraining. Here it has three linear layers, each with 8192 outputs, so it widens the 2048-dimensional encoder output. The paper notes that the projectors of SimCLR and BYOL shrink it instead (§4). Its output feeds the loss and is not used downstream.
- **InfoNCE** — a popular contrastive loss. It raises the similarity of two views of one image and lowers the similarity of different images. In this paper's formula, those are the other images in the batch ([contrastive-learning](../concepts/contrastive-learning.md)).
- **Whitening** — transforming a batch of embeddings so that their coordinates are uncorrelated and on the same scale. The paper describes its own redundancy term as a soft version of this constraint.
- **Redundancy reduction** — here, penalizing off-diagonal cross-view correlations so different embedding coordinates can carry different information.
- **Representation collapse** — the trivial outcome in which outputs fail to distinguish images, for example by giving the same embedding to every input.
- **Linear evaluation** — training a linear classifier above a fixed pretrained encoder.

## Quotes

- “Based on this principle, we propose an objective function” — main §1, PDF page 2, on Barlow's redundancy-reduction principle.
- “This equation is still not exactly the one we optimize for in practice” — Supplement §A, PDF page 1, after Eq. (8).

## Open Questions

- Does increasing the projector width continue to improve results beyond the sizes tested, given the memory demands of operating on very wide embeddings? (§5.2)
- How well would a cross-covariance loss on embeddings that are not normalized along the batch work if hidden-layer batch normalization were kept? Table 5 reports this loss only together with the removal of that normalization. Section 5.2 names a cross-covariance objective as a possible direction.
- Does computing the redundancy term from a single branch's autocorrelation change the result? The authors say that their preliminary analyses point to similar performance but do not show them (§5.2, Supplement §A).
- For a medical-imaging application, which view transformations would preserve the clinical signal of interest? This is an application question prompted by Fig. 3. The paper's benchmark evidence comes from computer-vision datasets in §3.
