---
title: Unsupervised Learning of Visual Features by Contrasting Cluster Assignments
type: source
tags: [SSL, CNN, clustering, pretraining]
created: 2026-11-27
last_updated: 2026-12-20
status: cross-verified
sources: [caron2020swav]
citation_key: caron2020swav
url: "https://proceedings.neurips.cc/paper/2020/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html"
year: 2020
category: vit-ssl
architecture_family: cnn
paradigm: self-supervised
venue: "Advances in Neural Information Processing Systems 33 (NeurIPS 2020)"
task: image-representation-learning
key_innovation: "SwAV learns image representations by predicting soft prototype assignments across augmented views, with balanced assignments computed online."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 2c8a8ca8 + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all six chunks CLEAN, report _meta/audit-reports/2026-12-17-0224-src-swav-2020.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Unsupervised Learning of Visual Features by Contrasting Cluster Assignments (2020)

## TL;DR

SwAV (Swapping Assignments between multiple Views) learns from several crops of each unlabeled image. It computes a soft cluster assignment to learned prototypes from one view, then trains the encoder to predict that assignment from another view of the same image. It computes assignments during training, which avoids a separate clustering pass over the whole dataset.

## 🎓 For the newcomer

- **Intuition** — Imagine seeing the full image and a small detail from it. The network uses the full view to decide how strongly the image resembles each of several learned reference patterns. It then tries to recover those weights from the detail. Repeating this across many images trains the encoder to keep information shared by different views.
- **Prerequisites** — In [self-supervised-learning](../concepts/self-supervised-learning.md), the training target is derived from the input. [contrastive-learning](../concepts/contrastive-learning.md) explains the direct feature comparisons that motivate SwAV. [data-augmentation](../concepts/data-augmentation.md) explains how random changes to one image give its different views. A prototype is a learned reference vector for the assignment step.
- **Analogy** — Suppose two image patches come from the same pathology slide. One patch gives a provisional mixture over common visual patterns, and the model tries to infer that mixture from the other patch. This is an analogy for cross-view prediction. The learned patterns would still need validation against pathology labels and external slides before clinical interpretation.
- **Why it mattered** — The online assignment step let the authors compute cluster assignments within minibatches while the representation is being learned, and demonstrate pretraining on a billion uncurated images. The separate multi-crop experiment also showed gains for several tested self-supervised objectives.

## Background

Mathilde Caron, Ishan Misra, Julien Mairal, Priya Goyal, Piotr Bojanowski and Armand Joulin (Inria and Facebook AI Research) presented SwAV at NeurIPS 2020. The sources are the proceedings paper, pp. 1–13, and its separate Supplementary Material, pp. 1–11. Section and figure numbers below identify the two files explicitly where necessary.

Instance discrimination treats each image and its transformations as one instance. In the methods reviewed in §§1–2, the contrastive objective compares representations from the same image and from distinct images, often using large batches or stored features. Earlier clustering approaches such as DeepCluster and SeLa obtain codes for the whole dataset before a training phase. SwAV instead updates the representation while solving an assignment problem within training batches (main §§2–3.1).

## Method

1. **Encode views.** Apply a random transformation $`t`$ to image $`x_n`$ and L2-normalize the encoder output to get $`z_{nt}=f_\theta(x_{nt})/\lVert f_\theta(x_{nt})\rVert_2`$. The columns $`c_k`$ of $`C`$ are trainable prototypes. The implementation uses a two-layer MLP projection head with 128-dimensional output and normalizes the prototype columns (main §3.1, Supplementary Material §A.1).
2. **Predict across views.** The paper calls this the “swapped” prediction problem. For representations $`z_t,z_s`$ of the same image and their codes $`q_t,q_s`$, minimize $`L(z_t,z_s)=\ell(z_t,q_s)+\ell(z_s,q_t)`$. Here $`\ell(z_t,q_s)=-\sum_k q_s^{(k)}\log p_t^{(k)}`$, where $`p_t^{(k)}`$ is the softmax over $`z_t^\top c_k/\tau`$. The assignment is computed without gradient in the pseudocode. The loss updates the encoder and prototypes through the prediction scores (main Eqs. (1)–(2), Supplementary Material §A.1). The authors write that they “do not consider the codes as a target, but only enforce consistent mapping between views of the same image” (main §3).
3. **Compute balanced soft codes.** For $`B`$ features in $`Z`$ and $`K`$ prototypes, solve $`\max_{Q\in\mathcal Q}\mathop{\mathrm{Tr}}\nolimits(Q^\top C^\top Z)+\varepsilon H(Q)`$, with $`H(Q)=-\sum_{ij}Q_{ij}\log Q_{ij}`$. Equation (4) sets row sums to $`1/K`$ and column sums to $`1/B`$. The probability codes used for the loss come from column normalization of this transport solution. Sinkhorn-Knopp alternates row and column scaling of $`\exp(C^\top Z/\varepsilon)`$. The main setup uses 3000 prototypes, $`\tau=0.1`$ and $`\varepsilon=0.05`$ with 3 Sinkhorn iterations. The balance constraint distributes assignment mass across prototypes. Its purpose is to keep the codes of different images in a batch distinct, “thus preventing the trivial solution where every image has the same code” (main §3.1). A network that settles on such a solution has collapsed: its output no longer tells images apart. Strong entropy regularization brings a second kind of collapse. The authors observe that a high $`\varepsilon`$ generally leads to all samples sharing one representation and being assigned uniformly to all prototypes, so they keep $`\varepsilon`$ low (main Eqs. (3)–(5), Supplementary Material §§A.1, C.1, C.4).
4. **Use small crops to broaden the prediction task.** Sample two global crops and $`V`$ additional smaller crops. Compute codes only for the two global crops. Each global code is predicted from all the other views, including the other global view (main Eq. (6)). The supplement describes global views resized to $`224\times224`$ by default and local views to $`96\times96`$, with $`160\times160`$ global views in some experiments (Supplementary Material §A.2).
5. **Augment the assignment batch when necessary.** When a batch has too few features compared with the number of prototypes, it cannot be partitioned equally among them. Features from earlier batches then fill the gap. In the 256-image configuration, the queue stores 3,840 features from the previous 15 batches. It starts after 15 epochs. The assignment problem includes those features, and the loss uses the codes of the current batch. Table 3's SwAV runs use no momentum encoder (main §3.1 and Table 3, Supplementary Material §A.6).

## Results

**Frozen features on ImageNet.** Main Fig. 2 (left) reports top-1 accuracy with a linear classifier on frozen ResNet-50 features. The SwAV model was pretrained for 800 epochs at batch size 4096 with multi-crop (8 crops, main §5.1). Its 75.3 therefore reflects the clustering objective and multi-crop together. The comparison of crop settings below separates the two at 400 epochs. The linear classifier is fitted separately with labels (main §4.1 and Supplementary Material §A.3). The table gives selected rows of the figure.

| Pretraining | Top-1 accuracy (%) |
| --- | ---: |
| Supervised | 76.5 |
| SimCLR | 70.0 |
| MoCov2 | 71.1 |
| SwAV | 75.3 |

The wider SwAV models in main Fig. 2 (right) reach 77.3, 77.9 and 78.5 top-1 for widths $`\times2`$, $`\times4`$ and $`\times5`$, respectively. Each was trained for 400 epochs with $`2\times224+4\times96`$ crops, at batch sizes 4096, 2560 and 1536. The $`\times4`$ and $`\times5`$ models also used a feature queue from the start of training (Supplementary §B.2). The $`\times2`$ point is plotted at 94M in main Fig. 2, while Supplementary Table 2 lists 188 in the parameter column for SwAV R50-w2. A single parameter count for that model is unresolved from these files.

**Semi-supervised (few-label) fine-tuning on ImageNet.** Main Table 1 uses ResNet-50 and fine-tunes with the indicated percentage of labels. The rows below are a selection. The paper's table separates methods using label propagation (UDA and FixMatch) from methods using self-supervision only (PIRL, PCL, SimCLR and SwAV). FixMatch uses RandAugment in the reported comparison and leads SwAV in top-1 at 10% labels. The authors note that SwAV “is not specifically designed for semi-supervised learning” (main §4.1). Among the omitted rows, PCL reaches 75.6 top-5 with 1% of the labels, just above SimCLR.

| Method | 1% top-1 | 1% top-5 | 10% top-1 | 10% top-5 |
| --- | ---: | ---: | ---: | ---: |
| Supervised | 25.4 | 48.4 | 56.4 | 80.4 |
| SimCLR | 48.3 | 75.5 | 65.6 | 87.8 |
| SwAV | 53.9 | 78.5 | 70.2 | 89.9 |
| FixMatch (RandAugment) | – | – | 71.5 | 89.1 |

**Downstream evaluations.** Main Table 2 compares ImageNet-supervised and SwAV-pretrained ResNet-50 backbones. The first three columns use frozen features. Detection uses fine-tuned features in Faster R-CNN on VOC07+12 and DETR on COCO (Supplementary Material §A.5).

| Pretraining | Places205 top-1 | VOC07 mAP | iNat18 top-1 | VOC07+12 AP50 | COCO AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Supervised | 53.2 | 87.5 | 46.7 | 81.3 | 40.8 |
| SwAV | 56.7 | 88.9 | 48.6 | 82.6 | 42.1 |

For COCO, Supplementary Table 5 gives small-object AP of 19.7 for SwAV and 20.1 for the ImageNet-label backbone. That column qualifies Supplementary §B.4's claim about outperforming the supervised model across all detection metrics. The same section notes that MoCov2 does better than SwAV on some detection metrics. On VOC07+12, for example, AP75 is 64.0 for MoCov2 and 62.7 for SwAV (Supplementary Table 4).

**Small batches and crop settings.** Main Table 3 reports ImageNet top-1 with a frozen ResNet-50 and batch size 256. With 3,840 stored features, SwAV reaches 72.0 at 200 epochs using $`2\times160+4\times96`$ crops and 74.3 at 400 epochs using $`2\times224+6\times96`$ crops. The table reports 71.1 for MoCov2 at 800 epochs with $`2\times224`$ crops, 65,536 stored features and a momentum encoder, so the crop settings differ as well. At 200 epochs MoCov2 reaches 67.5. Epochs also differ in cost: the paper puts SwAV with $`2\times160+4\times96`$ crops at around 1.4 times slower than MoCov2 (main §4.3).

Main Fig. 3 (left) compares two crop settings at 400 epochs for the self-supervised models and 200 epochs for the supervised row. Supplementary Table 1 reports runtime per 100 epochs and peak memory per GPU in the authors' 64-GPU, batch-size-4096 setup. SimCLR with $`2\times224`$ crops took 4h00 with peak memory 8.6G per GPU, and SwAV with the same crops took 4h09 with 8.6G. With $`2\times160+4\times96`$ it took 4h50 with 8.5G, and with $`2\times224+6\times96`$ it took 6h15 with 12.8G.

| Method | Two $`224`$ crops | Two $`160`$ and four $`96`$ crops | Reported change |
| --- | ---: | ---: | ---: |
| Supervised | 76.5 | 76.0 | −0.5 |
| SimCLR | 68.2 | 70.6 | +2.4 |
| SeLa-v2 | 67.2 | 71.8 | +4.6 |
| DeepCluster-v2 | 70.2 | 74.3 | +4.1 |
| SwAV | 70.1 | 74.1 | +4.0 |

**Clustering ablations.** These are frozen-feature ImageNet results from the supplement. Its ablation study setting is 400 epochs with $`2\times160+4\times96`$ crops (stated in Supplementary §§C.1 and C.3), so the 73.9 below is not comparable with the 75.3 above. Main Fig. 3 gives 74.1 for the same number of epochs and crops, and the files do not explain the difference. Learned prototypes give 73.9 versus 73.1 with fixed prototypes. Soft assignments give 73.9 versus 73.3 for hard assignments (Supplementary Table 9). One Sinkhorn iteration fails in the reported setup. Three, ten and thirty iterations give 73.9, 73.8 and 73.7 (Supplementary Table 10).

**Uncurated pretraining.** SwAV and SimCLR use the same uncurated sample of 1 billion random public non-EU Instagram images in main §5.4 and Fig. 4 (left). SwAV reaches 66.5 top-1 on ImageNet with frozen features and 77.8 with fine-tuning. SimCLR reaches 60.4 and 77.2, respectively. A ResNet-50 trained on ImageNet from random initialization reaches 76.5, so the gain from pretraining is 1.3 points for SwAV. The MoCo result in that panel comes from a separate dataset that the paper calls curated, filtered by hashtags similar to ImageNet classes.

## Figures

[figure-extract-deferred] These descriptions use the proceedings and supplementary captions. Results that cite plotted labels identify the relevant panel.

Source: Caron et al. (2020), Unsupervised Learning of Visual Features by Contrasting Cluster Assignments, main Figs. 1–4 and Supplementary Material Figs. 1–3.

- **Fig. 1 (main)** — Direct feature comparison in contrastive instance learning and SwAV's cross-view prediction of prototype codes.
- **Fig. 2 (main)** — Frozen-feature ImageNet linear classification, with a standard ResNet-50 at left and wider variants at right.
- **Fig. 3 (main)** — Multi-crop comparison across learning methods and the dependence of SwAV accuracy on training length.
- **Fig. 4 (main)** — Transfer to ImageNet from Instagram pretraining, including the frozen and fine-tuned ResNet-50 comparison and the ResNeXt capacity comparison.
- **Fig. 1 (supplement)** — Two global views and $`V`$ small zoomed views of the same image in multi-crop.
- **Fig. 2 (supplement)** — Frozen-feature ImageNet top-1 across running times in the authors' implementation.
- **Fig. 3 (supplement)** — Training loss with soft and hard assignments under the same crop schedule and training duration.

## Key innovation

SwAV makes a batch-level balanced assignment and cross-view prediction work together. Each crop can contribute to prediction while the global crops supply the codes. The main experiments separate the online clustering rule from multi-crop augmentation by applying multi-crop to several other methods and comparing those settings in Fig. 3.

## Lineage

- **SeLa, with no key recorded** (Asano, Rupprecht and Vedaldi, 2020, main reference [2]). Main §3.1 says of the equal-partition constraint: “They work on the full dataset, and we propose to adapt their solution to work on minibatches by restricting the transportation polytope to the minibatch”. Main §2 says that the authors consider “a similar formulation to map representations to prototype vectors, but unlike [2] we keep the soft assignment produced by the Sinkhorn-Knopp algorithm [12]”. The first statement names SeLa as a starting point, and the constraint it supplies is also part of SwAV's own assignment step. The owner ruled on 2026-12-20 that these sentences give SeLa no `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, the constraint is a part of SwAV's assignment step. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)). [SeLa paper](https://www.robots.ox.ac.uk/~vedaldi/assets/pubs/asano20self-labelling.pdf)
- **Contrastive instance learning, with no key recorded.** Main §3 says “This solution is inspired by contrastive instance learning [49] as we do not consider the codes as a target, but only enforce consistent mapping between views of the same image”. Reference [49] is Wu, Xiong, Yu and Lin (2018), on non-parametric instance discrimination (NPID). The sentence names a class of methods, for which the paper elsewhere uses SimCLR as its example (main §5.1), and not the method of Wu et al. as the source of SwAV's design. It therefore gives no key. [NPID proceedings paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Wu_Unsupervised_Feature_Learning_CVPR_2018_paper.html)
- **Offline comparison.** For main §5.1 and Supplementary §D the authors “re-implement and improve” DeepCluster and SeLa as DeepCluster-v2 and SeLa-v2, so the scores of the two -v2 methods are not those of the originals. In the authors' comparison, DeepCluster-v2 can be interpreted as swapping assignments across epochs, while SwAV swaps at the batch level. In SwAV's best setting DeepCluster-v2 reaches 75.2 top-1 against 75.3. The advantage the authors claim for SwAV is that it is online, whereas DeepCluster-v2 needs several passes over the dataset. The paper also says “we also improve DeepCluster model by introducing explicit comparisons to k-means centroids”. That sentence concerns the comparison method and not SwAV. By the same ruling it gives no key: on this page's reading, DeepCluster is a comparator.
- **Later use.** [src-dino-2021](src-dino-2021.md) (led-to) documents how DINO used SwAV as a source for its projection-head design and multi-crop setup (DINO main §3.1 and Supplementary §C).

## Connections

- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) — SwAV compares cluster assignments across views and does not compare image features directly (main Fig. 1).
- [data-augmentation](../concepts/data-augmentation.md) (uses) — the views come from random crops, flips, color distortion and blur, and the paper presents multi-crop as a new augmentation strategy (main abstract, Supplementary §A.2).
- [src-simclr-2020](src-simclr-2020.md) (compares-with) — Direct instance-level comparisons and a reference for the SwAV training recipe. Supplementary §A.8 adapts the SimCLR comparison to multiple positive views for the multi-crop experiment.
- [src-moco-2019](src-moco-2019.md) (compares-with) — Momentum encoding and a large feature queue provide a comparison for SwAV's smaller feature queue in main §4.3. Table 3 reports the later MoCov2 configuration.
- [src-resnet-2015](src-resnet-2015.md) (uses-backbone) — The main comparisons use the ResNet-50 image encoder.
- [src-detr-2020](src-detr-2020.md) (transfer-evaluation) — SwAV pretraining supplies the backbone features for a COCO detection experiment.
- [transfer-learning](../concepts/transfer-learning.md) — Frozen-feature evaluation and fine-tuning test different uses of the pretrained representation.

## Common confusions

- **Is SwAV contrastive?** The title speaks of contrasting, and the paper compares SwAV with [contrastive](../concepts/contrastive-learning.md) methods such as [SimCLR](src-simclr-2020.md). It places SwAV among the clustering-based methods (main Fig. 3) and says that it “does not directly compare image features” (main Fig. 1). Its loss scores a view against prototypes. It has no explicit term for negative pairs of images, whereas SimCLR's loss has one (main Eq. (2), Supplementary §A.8). The link to contrastive learning remains: the authors say that the method “can be interpreted as a way of contrasting between multiple image views by comparing their cluster assignments instead of their features” (main §3).
- **Prototype code and class label.** A code distributes weight over learned reference vectors. Training gives these vectors no named class labels. Supplementary §C.2 observes that fixed random prototypes can also support the objective.
- **Balanced mass and hard clusters.** Equal row sums in Eq. (4) control aggregate assignment mass in the batch. Code columns may remain soft and give weight to multiple prototypes. The equal partition stops the whole batch from piling onto a few prototypes. It does not rule out uniform codes, which large entropy regularization can still produce.
- **SwAV's small queue and MoCov2's large queue.** SwAV's small-batch queue supports assignment estimation. MoCov2's stored representations support its feature comparisons. The tested queues serve different parts of their respective objectives.
- **Pretraining and evaluation labels.** SwAV uses no manual labels to pretrain the encoder in the ImageNet experiment. Main Tables 1 and 2 evaluate it with labeled downstream tasks and distinguish frozen and fine-tuned features.

## Glossary terms

- **Prototype** — a reference vector $`c_k`$ used to score a representation.
- **Code (soft code)** — a normalized vector of assignment weights over prototypes for one view. This is the “cluster assignment” of the title.
- **Swapped prediction** — predicting the code of one view from the representation of another.
- **Collapse** — a trivial solution in which the model gives every image the same output.
- **Equipartition** — the equal-mass constraints across prototypes used to construct the codes.
- **Sinkhorn-Knopp** — alternating row and column scaling used to estimate the balanced assignment matrix.
- **Multi-crop** — a mix of global and local crops of one training image.

## Quotes

- “we predict the code of a view from the representation of another view” (main abstract, p. 1).
- “we propose to adapt their solution to work on minibatches” (main §3.1, p. 4).

## Open Questions

- Would architectures selected directly under self-supervision differ from architectures designed for supervised tasks? Main §6 identifies architecture search and pruning as extensions to explore.
- How would adding a momentum mechanism and a larger queue affect SwAV? Main §4.3 leaves that combination open.
- For a health-imaging transfer study, would multi-crop preserve details needed for a clinical prediction task? The paper motivates expert-annotation settings in its Broader Impact section. Its reported transfer results come from the vision benchmarks above.
