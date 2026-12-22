---
title: "DINOv2: Learning Robust Visual Features without Supervision"
type: source
tags: [ViT, CV, SSL, knowledge-distillation]
created: 2026-11-28
last_updated: 2026-12-20
status: cross-verified
sources: [oquab2024dinov2]
citation_key: oquab2024dinov2
url: "https://openreview.net/forum?id=a68SUt6zFt"
year: 2024
venue: "Transactions on Machine Learning Research"
task: visual-representation-learning
category: vit-ssl
architecture_family: transformer
paradigm: self-supervised
key_innovation: "Training image-level and patch-level visual features at scale with retrieval-curated image data, an adapted iBOT training recipe, and distillation from a frozen ViT-g teacher."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 1a3c2dc2 + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all four chunks CLEAN, report _meta/audit-reports/2026-12-17-0546-src-dinov2-2023.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# DINOv2: Learning Robust Visual Features without Supervision (2024)

## TL;DR

DINOv2 trains vision transformers on a large collection of images curated by visual similarity. Whole-image and patch-level teacher targets make the same frozen encoder useful for classifying images, matching instances and predicting at individual image locations. The paper distils its largest model into smaller encoders, and evaluates their features with task-specific probes and decoders.

## 🎓 For the newcomer

- **Intuition** — Show two crops of one photograph to the model and ask it to agree about what the whole scene contains. Then hide patches from the student and ask it to agree with a teacher that could see those patches. The first exercise helps build a summary of the image. The second gives features at locations within it.
- **Prerequisites** — [self-supervised learning](../concepts/self-supervised-learning.md), [ViT tokens and patches](src-vit-2020.md), [teacher and student views in DINO](src-dino-2021.md), and [knowledge distillation](src-knowledge-distillation-2015.md).
- **Analogy** — In an epidemiology study, a scoring model trained on one diverse data resource might be held fixed while an analyst fits a small outcome model in each target cohort. Freezing the image encoder likewise tests what information its existing features already contain. The analogy is about holding a representation fixed while refitting a readout.
- **Why it mattered** — The paper measures the same family of encoders on image and dense prediction tasks using frozen features. This setup tests whether self-supervised image-only pretraining can give reusable features competitive with those from text-guided models (§§1, 7).

## Background

The paper distinguishes prediction of a signal inside the same image from discriminative learning, which uses signals between images or groups of images (§2). It revisits the latter at scale, specifically iBOT, and considers both global and local representations. Existing methods discussed in the paper cover different comparisons. [MAE](src-mae-2021.md) evaluates masked reconstruction and later fine-tuning, DINO provides image-level self-distillation, and OpenCLIP tests a route with image–text pretraining (§§2, 4, 7).

Reading edition is the 32-page TMLR published PDF, January 2024, including Appendices A–C. Its first page prints the paper's [OpenReview address](https://openreview.net/forum?id=a68SUt6zFt). The local basename follows the 2023 preprint debut. Section, table and figure locators below follow the TMLR edition.

## Method

**Curating LVD-142M (§3, Appendix A).** The authors start with a broad pool from crawled web images and use selected curated sets as visual queries. The pipeline screens links, post-processes images, and removes near-duplicates. It uses a copy-detection embedding to deduplicate and a self-supervised ViT-H/16 pretrained on ImageNet-22k for similarity retrieval. Similarities are computed with cosine similarity. For a large query set, the authors collect a fixed number of nearest images from the pool for each query image (Appendix A.4). For small query sets, the authors sample from corresponding clusters in the uncurated pool. Appendix A.3 reports within-pool matching with $`k=64`$ and similarity $`>0.6`$, followed by relative deduplication at $`>0.45`$ to yield 744M candidates. Table 15 gives the final **142,109,386** images and identifies direct inclusions and retrievals. Table 18 distinguishes those inclusions, retrieval queries and evaluation datasets.

**Whole-image and patch-level objectives (§4).**

- **DINO image objective.** The teacher and student see different crops of the same image. Each projection head converts a class token to prototype scores, giving student and teacher distributions $`p_s`$ and $`p_t`$ after their respective normalisations. The loss is $`L_{\mathrm{DINO}}=-\sum p_t\log p_s`$.
- **iBOT patch objective.** Some student input patches are masked. The teacher sees those locations and supplies prototype targets at the corresponding patch positions. The cross-entropy over masked positions $`i`$ is $`L_{\mathrm{iBOT}}=-\sum_i p_{ti}\log p_{si}`$, using the paper's notation for patch distributions. During self-supervised pretraining, the student learns by gradient updates and the teacher tracks it by an exponential moving average (EMA).
- **Changes at scale.** The image and patch objectives have separate projection heads. On the teacher side, the Sinkhorn–Knopp step of [SwAV](src-swav-2020.md), run for three iterations, replaces the softmax and centering step of DINO and iBOT. In SwAV, this step alternately rescales the rows and columns of a batch's score matrix, which spreads the batch evenly over the prototypes. The student side uses a softmax. After feature $`\ell_2`$ normalisation, the KoLeo term $`L_{\mathrm{koleo}}=-\frac{1}{n}\sum_i\log(d_{n,i})`$ penalises small nearest-neighbour distances $`d_{n,i}=\min_{j\ne i}\|x_i-x_j\|`$ within a batch. Appendix B.1 applies this term to the first global crop's class tokens within each GPU, with weight 0.1.

**Scaling the implementation (§§4–5, Appendix B).** The authors' own version of [FlashAttention](src-flashattention-2022.md), block-diagonal attention over packed crop sequences, and skipping the computation for dropped stochastic-depth residuals improve throughput. Fully Sharded Data Parallel distributes the model states. The ViT-g/14 backbone has 1.1B parameters, 1536 embedding dimensions, 24 attention heads and 40 blocks (§5, Table 17). In the authors' same-hardware comparison against the iBOT implementation, the DINOv2 code runs around $`2\times`$ faster using one third of the memory (§5). The main recipe increases resolution to $`518\times518`$ for a short final phase. Appendix B.2 describes a 10k-iteration adaptation with compressed schedules and a lower base learning rate.

**Distilling smaller encoders (§5, Appendix B.1).** For the distilled models the large teacher is a *frozen* ViT-g. This stage keeps an EMA of the student as the final model, removes masking and stochastic depth, and applies the patch objective on the two global crops. Table 16 lists the distilled S/B/L models with batch size 2048 and learning rate 1e-3, and the scratch L/g runs with batch size 3072 and learning rate 3.5e-4. Table 17 lists MLP feed-forward networks for the distilled variants and SwiGLU for the scratch variants.

## Results

**Changes from the iBOT recipe (§6.1, Table 1, p. 8).** These are cumulative ablations with ViT-Large on ImageNet-22k pretraining. Each row adds one step to the row above it. The two columns are ImageNet-1k k-NN and linear-probe scores.

| Recipe step | k-NN | Linear |
|---|---:|---:|
| iBOT | 72.9 | 82.3 |
| Authors' iBOT reproduction | 74.5 | 83.2 |
| +LayerScale and stochastic depth | 75.4 | 82.0 |
| +128k prototypes | 76.6 | 81.9 |
| +KoLeo | 78.9 | 82.5 |
| +SwiGLU feed-forward layers | 78.7 | 83.1 |
| +Patch size 14 | 78.9 | 83.5 |
| +Teacher momentum 0.994 | 79.4 | 83.6 |
| +Tweaked warmup schedules | 80.5 | 83.8 |
| +Batch size 3k | 81.7 | 84.7 |
| +Sinkhorn–Knopp | 81.7 | 84.7 |
| +Separate projection heads, full recipe | 82.0 | 84.5 |

The authors optimised k-NN. LayerScale and stochastic depth reduced linear-probe performance at that step and improved training stability. The Sinkhorn–Knopp step left both scores unchanged. The final recipe's linear score is below the preceding row despite its higher k-NN.

**Data curation (§6.2, Table 2, p. 8).** ViT-g/14 runs use the same iteration count, shorter than the final run, without high-resolution adaptation.

| Pretraining data | INet-1k | Im-A | ADE-20k | Oxford-M | iNat2018 | iNat2021 | Places205 |
|---|---:|---:|---:|---:|---:|---:|---:|
| INet-22k | 85.9 | 73.5 | 46.6 | 62.5 | 81.1 | 85.6 | 67.0 |
| INet-22k excluding INet-1k synsets | 85.3 | 70.3 | 46.2 | 58.7 | 80.1 | 85.1 | 66.5 |
| Uncurated data | 83.3 | 59.4 | 48.5 | 54.3 | 68.0 | 76.4 | 67.2 |
| LVD-142M | 85.8 | 73.9 | 47.7 | 64.6 | 82.3 | 86.4 | 67.6 |

The curated data give higher scores in most of these columns than the uncurated data, a random sample of 142 million images from the same source. The uncurated run leads on ADE-20k, and INet-22k leads on INet-1k. In Table 3 (p. 9), adding the KoLeo term changes Oxford-M retrieval mAP from 55.6 to 63.9 while ADE-20k mIoU changes from 47.2 to 47.1. In the separate patch-loss ablation, adding the iBOT objective changes ADE-20k mIoU from 44.2 to 47.1. Both ablations use shorter training than the final run.

**Distillation and resolution.** Figure 5 (§6.5) compares ViT-L/14 trained from scratch versus distilled using the ViT-g/14 teacher. The distilled model improves on the scratch run in the 12 individual benchmarks reported in §6.5. Figure 6 (§6.6) uses a smaller ViT-L/16 setup on ImageNet-1k, comparing fixed $`224\times224`$, fixed $`416\times416`$ and a $`224\times224`$ run extended at $`416\times416`$ for 10k iterations. The short extension approaches the high-resolution run on the two plotted tasks at lower cost. These are distinct from the final $`518\times518`$ adaptation.

**Frozen ImageNet features (§7.1, Table 4, p. 12).** Top-1 accuracy. Linear probes use labels to train the classifier over frozen features. The table reports k-NN on ImageNet-1k validation as well. The rows below are a selection, and they differ in pretraining data as well as in method. OpenCLIP trains on LAION-2B and EVA-CLIP on a custom mixture, both with text supervision. The iBOT row uses ImageNet-22k, and the DINOv2 rows use LVD-142M.

| Method and model | k-NN val | Linear val | Linear ReaL | Linear V2 |
|---|---:|---:|---:|---:|
| OpenCLIP ViT-G/14 | 83.2 | 86.2 | 89.4 | 77.2 |
| EVA-CLIP ViT-g/14 | 83.5 | 86.4 | 89.3 | 77.4 |
| iBOT ViT-L/16 | 72.9 | 82.3 | 87.5 | 72.4 |
| DINOv2 ViT-L/14 | 83.5 | 86.3 | 89.5 | 78.0 |
| DINOv2 ViT-g/14 | 83.5 | 86.5 | 89.6 | 78.4 |

The separate supervised fine-tuning experiment reports 86.5 linear and 88.5 fine-tuned at resolution 224, and 86.7 linear and 88.9 fine-tuned at 448 for ViT-g/14 (Table 5, p. 12).

**Transfer and limits of the comparison (§§7.1–7.4).**

- **Distribution shift.** Reusing the ImageNet-1k linear classifier, DINOv2-g scores 75.9 on Im-A, 78.8 on Im-R, 28.2 on Im-C (lower is better), and 62.5 on Sketch. OpenCLIP-G scores 63.8, 87.8, 45.3 and 66.4 respectively (Table 6, p. 13).
- **Classification and instance retrieval.** Table 7 gives DINOv2-g top-1 accuracies of 81.6 and 85.7 on iNat2018 and iNat2021, and 67.5 on Places205. OpenCLIP-G gives 73.0, 76.0 and 69.8 respectively. The video test fits a classifier over features from eight sampled frames, averaging for K400 and UCF-101 and concatenating for SSv2. The printed DINOv2-g/OpenCLIP-G values are 78.4/78.3 on K400, 91.2/90.7 on UCF-101, and 38.3/35.8 on SSv2. The prose reverses the two small gains for K400 and UCF. The figures here follow the table. On SSv2 the table's iBOT ViT-L/16 scores higher than both, at 38.7, although the prose says that DINOv2 sets a new state of the art among self-supervised approaches. The 12-task fine-grained classification averages are 92.1 for DINOv2-g and 91.9 for OpenCLIP-G (Table 8, p. 14). The retrieval evaluation ranks database images by cosine similarity to a query. Its mean average precision on Oxford-H is 54.0 for DINOv2-L, 52.3 for DINOv2-g and 19.7 for OpenCLIP-G (§7.3, Table 9, p. 14). Figure 5a (p. 10) prints slightly different Oxford-H values for the two DINOv2 models.
- **Segmentation.** Table 10 (p. 15) reports 49.0/53.0 mIoU on ADE20K for DINOv2-g using a linear head and its multiscale variant, versus 39.3/46.0 for OpenCLIP-G. With a trained ViT-Adapter and Mask2Former head over a frozen backbone, DINOv2-g reaches 60.2 mIoU against the 62.9 reference.
- **Depth.** Table 11 (p. 16) combines frozen features with a trained probe from one or four layers, or with a trained DPT decoder. Using DPT, DINOv2-g gives RMSE 0.279 on NYUd, 2.11 on KITTI and 0.338 on transfer from NYUd to SUN RGB-D. OpenCLIP-G gives 0.414, 2.56 and 0.408, respectively. Lower RMSE is better.

**Fairness and resource use (§§8–9).** On the Dollar Street task, Table 12 reports 74.0 for Africa and 89.7 for Europe, and 67.4 and 90.5 in the low- and high-income buckets. The prose in §8.1 gives the two gaps as 25.7% and 31.7%, which do not follow from the table's scores. The authors acknowledge bias toward wealthier and Western households. Table 13's separate frozen-backbone test on Casual Conversations reports rare harmful label associations under its specific thresholds. This test covers 2955 images. The authors see no clear pattern of bias against a particular group in it, and they add that a more thorough evaluation may reveal flaws in the model (§8.2). Table 14 estimates 22,016 GPU-hours, 9.7 MWh and 3.7 tCO2 eq to reproduce DINOv2-g under its electricity assumptions. It labels the GPU A100-40GB, whereas §9's power-assumption prose specifies A100-80GB. The estimate is for retraining on the assumed grid. The paper separately estimates the whole project and excludes manufacturing and disposal.

## Figures

[figure-extract-deferred] Descriptions follow the published captions, the Fig. 2 axis label and, where stated, the accompanying paper text. Raster captures are deferred.

- **Fig. 1 (p. 2)** — PCA of patch features within columns of related images. The first component helps mask the background. The colour channels show the first three components.
- **Fig. 2 (p. 3)** — Eight task groups compare self-supervised and weakly supervised encoders as model size increases. The horizontal-axis label in the figure is FLOPs.
- **Fig. 3 (p. 4)** — Embedding-based pipeline that deduplicates uncurated images and retrieves visually similar images for curated queries.
- **Fig. 4 (p. 9)** — Model scaling on ImageNet-22k versus LVD-142M. The largest model favours LVD-142M on most of the reported benchmarks.
- **Fig. 5 (p. 10)** — Distilled and scratch ViT-L against the ViT-g teacher, with individual benchmarks and groups of tasks.
- **Fig. 6 (p. 10)** — Fixed or staged pretraining resolution for ViT-L/16, with ImageNet-1k top-1 and ADE20K mIoU plotted over probe input resolution.
- **Fig. 7 (p. 17)** — Segmentation and depth examples with linear probes over frozen DINOv2-g and OpenCLIP-G features.
- **Fig. 8 (p. 17)** — Examples of applying linear probes with frozen DINOv2-g features out of distribution.
- **Fig. 9 (p. 18)** — Additional PCA visualisations across patches, with negative first-component scores removed to suppress the background.
- **Fig. 10 (p. 19)** — Patch correspondences across domains, poses and objects. Section 7.5 describes foreground selection, distance-based assignment and non-maximum suppression.

Source for Figs. 1–10: Oquab et al. (2024), *DINOv2: Learning Robust Visual Features without Supervision*, TMLR.

## Key innovation

The paper adapts a discriminative self-supervised recipe to make large curated pretraining practical. Visual-neighbour retrieval determines which image distributions enter the dataset, the teacher objectives train both image and patch features, and the smaller models inherit targets from the largest encoder. The data ablations and frozen-probe experiments show where these decisions improve transfer and where comparison methods still lead.

## Lineage

- **iBOT, with no key recorded.** Section 2 says “we build on top of Zhou et al. (2022a) that we find particularly suited for scaling”. Section 6.1 says “Our approach improves over the iBOT method by combining it with several existing components described in Sec. 4”, and its ablation adds components to a baseline iBOT model. The cited work is [iBOT](https://openreview.net/forum?id=ydopy-e6Dg) (Jinghao Zhou et al., ICLR 2022). These sentences name iBOT as the starting point of the whole method. Other passages treat parts of iBOT as parts of DINOv2. Section 4 describes “a combination of DINO and iBOT losses with the centering of SwAV”, and Table 3b removes the iBOT masked-image loss while the rest of the recipe stays. The owner ruled on 2026-12-20 that the first two sentences give iBOT no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design, and that where the paper takes over the work's parts the reading as a part wins. On this page's reading, iBOT supplies parts of the training recipe. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)).
- **Training components.** DINO contributes the class-token objective and SwAV the Sinkhorn–Knopp normalisation used for teacher centering (§4). Both enter the new training procedure as components, so no key is recorded for them. Appendix B.1 also credits the DINO and iBOT codebases, which are tools.
- **Data curation.** The curation approach is “inspired by text curation pipelines” (§2), with Wenzek et al. (2020) as the one cited example. Section 1 also says that the pipeline “is inspired by pipelines used in NLP” and cites the same work. Each sentence names a class of pipelines and not one work, so no key is recorded for either. Section 2 also says “Our dataset construction borrows from the image retrieval community” and cites Weinzaepfel et al. (2021), Radenović et al. (2018b), Berman et al. (2019), Douze et al. (2009), Tolias et al. (2016) and Revaud et al. (2019). This is a collective credit to a community, so it gives no key.
- **Led to** — Section 10 proposes scaling further and integrating the features into a language-enabled system. These are the authors' proposed directions.

## Connections

- **Architecture** — [ViT](src-vit-2020.md) supplies the patch and class-token encoder.
- **Objectives** — [DINO](src-dino-2021.md) supplies the image-level loss and [SwAV](src-swav-2020.md) supplies the Sinkhorn–Knopp normalisation used for teacher centering.
- **Training relation** — [Knowledge distillation](src-knowledge-distillation-2015.md) explains transfer from a large frozen teacher to smaller students.
- **Concept** — [Self-supervised learning](../concepts/self-supervised-learning.md) explains pretraining targets derived from inputs.
- **Contrast** — [Contrastive learning](../concepts/contrastive-learning.md) scores matching pairs against non-matching ones, which the DINO and iBOT losses do not do. [MAE](src-mae-2021.md) is trained to predict the masked part of an image from the rest.
- **Comparison group** — [CLIP](src-clip-2021.md) and OpenCLIP are what the paper calls weakly supervised models (§7). Their features are trained with the help of text, which §1 calls text-guided pretraining. OpenCLIP ViT-G/14 stands for this group in the later comparisons (§7.1).

## Common confusions

- **Self-supervised pretraining and supervised probing.** Pretraining uses image-derived teacher targets. Linear probes and the supervised fine-tuning comparison use task labels (§§4, 7.1). Several retrieval query sets are training splits of labelled benchmarks (Table 15), and retrieval compares the images themselves without using metadata or text (§3). Others are the base image sets of the Oxford and Paris retrieval benchmarks, on which the features are also evaluated (Tables 15 and 18).
- **Discriminative and contrastive learning.** The paper calls its method discriminative, meaning that the training signal comes from comparing images or groups of images (§2). [Contrastive learning](../concepts/contrastive-learning.md) is a narrower idea. It pulls matching pairs together and pushes non-matching pairs apart. The image and patch losses printed in §4 are cross-entropies between teacher and student prototype scores for the same image, and neither has a term for non-matching pairs. The KoLeo regulariser does spread the features of a batch apart, and it is a separate term with its own weight (§4, Appendix B.1).
- **The two teachers.** The large model's pretraining teacher follows the student's EMA. Small-model distillation reads a fixed pretrained ViT-g, while the student EMA is saved for evaluation. Distillation reuses the self-supervised training loop, with a few exceptions and without modified loss terms (§5).
- **Patch-level prototype scores and image reconstruction.** The iBOT loss compares distributions from student mask tokens and visible teacher patch tokens. Predicting the masked part of the image itself, as in [MAE](src-mae-2021.md), is a different objective (§§2, 4).
- **Sinkhorn–Knopp and the BatchNorm layer.** The paper speaks of “the Sinkhorn-Knopp (SK) batch normalization of SwAV” (§4). The phrase refers to prototype scores that are normalised across a batch to form the teacher's targets. The layer usually called [batch normalization](src-batchnorm-2015.md) is something else. It sits inside a network, standardises each activation and then applies a learned scale and shift.
- **Frozen features and zero-shot transfer.** Most results use a trained readout. The paper calls the NYUd-to-SUN depth test [zero-shot](../concepts/zero-shot.md) transfer (§7.4). Its decoder is fitted on NYUd only, so the term describes the depth decoder. The depth task itself has been trained, and only the target dataset is new to the decoder. In the sense explained on the linked page, the task has no training examples at all. SUN RGB-D training images served as retrieval queries for the pretraining data (Table 15), so images similar to them entered the encoder's training set.
- **Curation and deduplication.** Retrieval brings in pool images that are similar to the curated queries. Deduplication removes near-duplicates, first within the pool and then of images in the evaluation datasets (Appendix A). Table 18 documents where a dataset supplies training-side retrieval queries and also has an evaluation role.

## Glossary terms

- **Class token** — the ViT token used for the global image representation.
- **Patch token** — a representation for a spatial patch, used in the patch objective and for dense tasks.
- **EMA teacher** — a slowly changing model obtained by exponential averaging of student parameters.
- **Linear probe** — a trained linear readout that receives features from a fixed encoder.
- **Prototype score** — one number in the vector that a projection head outputs for a class or patch token (§4).
- **Sinkhorn–Knopp centering** — the step taken from [SwAV](src-swav-2020.md) that turns a batch of teacher prototype scores into targets. It replaces a softmax followed by centering with a moving average, and it is not the [BatchNorm](src-batchnorm-2015.md) layer.
- **KoLeo** — a feature-spreading regulariser based on nearest-neighbour distances.
- **LVD-142M** — the paper's retrieval-curated pretraining image set.

## Quotes

> “features that work across image distributions and tasks without finetuning” (§Abstract, p. 1).

## Open Questions

- Which retrieval queries and which curation choices account for transfers to domains outside the curation process (§6.2)?
- How do results change with another pretraining image distribution or bias evaluation protocol, given the group disparities in Tables 12–13?
- Can language grounding use the patch representation directly and retain its spatial information (§10)?
