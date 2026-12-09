---
title: "End-to-End Object Detection with Transformers"
type: source
tags: [CV, CNN, attention, object-detection, segmentation, set-prediction]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [carion2020detr]
citation_key: carion2020detr
doi: "10.1007/978-3-030-58452-8_13"
year: 2020
category: cv
architecture_family: transformer
paradigm: supervised
task: object-detection
venue: "ECCV 2020, LNCS 12346, pp. 213–229"
key_innovation: "A Transformer decoder predicts an unordered set of detections in parallel, with one-to-one assignment during training."
lineage: [vaswani2017attention]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# End-to-End Object Detection with Transformers (2020)

## TL;DR

DETR predicts a set of object labels and boxes in one pass. During training it assigns each annotated object to one prediction slot, which lets the final decoder produce detections without anchors or non-maximum suppression. On COCO, the paper reports comparable overall box AP to a tuned Faster R-CNN baseline, with better large-object AP and worse small-object AP.

## 🎓 For the newcomer

- **Intuition** — Give the model a fixed set of slots to fill. Each slot reads the image, can exchange information with other slots, and can propose a box and label or signal that it found no object. During training, assign each annotated object to exactly one slot so several slots cannot all get credit for spotting the same thing.
- **Prerequisites** — [Attention](../concepts/attention.md) explains how the model weights input evidence. [Self-attention](../concepts/self-attention.md) explains how slots exchange information. [Cross-attention](../concepts/cross-attention.md) explains how those slots read the image features.
- **Analogy** — Imagine validating candidate cases against an adjudicated epidemiology register. If two candidates refer to the same actual case, a one-to-one linkage can credit only one candidate to that case. The analogy is about enforcing a unique assignment. DETR uses the assignment to train a detector, with box geometry and class predictions as the matching evidence.
- **Why it mattered** — It showed that a single model could learn a direct set of detections at competitive COCO accuracy. The decoder outputs also provided inputs to a mask head for panoptic segmentation.

## Background

Object detection locates instances and assigns categories. In the paper's comparison, proposal-based or anchor-based detectors start from predefined candidates and often rely on non-maximum suppression (NMS) to remove near-duplicate detections. Earlier approaches already applied bipartite matching. DETR combines this training idea with a parallel Transformer decoder whose slots can interact (main §§1–2).

Carion, Massa, Synnaeve, Usunier, Kirillov, and Zagoruyko report this work at ECCV 2020. Locators here refer to the owner-supplied ECVA proceedings PDF, which runs to locally numbered p. 17, and the separate Springer supplement, which runs to p. 10. Springer cites the chapter at pp. 213–229. [Conference record](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php), [publisher record and Electronic supplementary material](https://link.springer.com/chapter/10.1007/978-3-030-58452-8_13).

## Method

**Feature extraction and decoding (main §3.2, Fig. 2, supplement §§1.1 and 1.3).** An ImageNet-pretrained ResNet provides a spatial feature map. A $`1\times1`$ projection changes its channel dimension to $`d`$. DETR flattens the spatial dimensions into a sequence. The encoder uses self-attention over image positions. The decoder starts from zero content vectors and distinct learned output positional embeddings called object queries. Each decoder layer processes the queries in parallel, with self-attention among slots and cross-attention to the encoder output. In the detailed model, the encodings enter the query and key projections while the value projection uses the content alone. Shared prediction heads output class probabilities and a normalized box from each final slot. The label set includes the no-object class $`\varnothing`$.

**Assignment during training (main §3.1, Eqs. 1–2).** With $`N`$ slots, pad the target set $`y`$ to size $`N`$ with $`\varnothing`$. Let $`y_i=(c_i,b_i)`$ denote a target class and box, and let $`\hat{p}_{\sigma(i)}(c_i)`$ and $`\hat{b}_{\sigma(i)}`$ be the class probability and box for the prediction assigned to it. Hungarian assignment finds the minimizing permutation.

```math
\hat{\sigma}=\arg\min_{\sigma\in\mathfrak{S}_N}\sum_{i=1}^{N}\mathcal{L}_{\mathrm{match}}(y_i,\hat{y}_{\sigma(i)}).
```

The matching cost uses the negative class probability and the box loss for real targets. No-object targets contribute a constant assignment cost. The supervised loss then uses that fixed assignment.

```math
\mathcal{L}_{\mathrm{Hungarian}}(y,\hat{y})=\sum_{i=1}^{N}\left[-\log\hat{p}_{\hat{\sigma}(i)}(c_i)+\mathbf{1}_{\{c_i\ne\varnothing\}}\mathcal{L}_{\mathrm{box}}(b_i,\hat{b}_{\hat{\sigma}(i)})\right].
```

The no-object classification term is down-weighted by a factor of 10. The box term combines $`\ell_1`$ distance and generalized IoU loss with $`\lambda_{L1}=5`$ and $`\lambda_{\mathrm{iou}}=2`$. The supplement describes normalizing by the total object count across sub-batches in distributed training. Auxiliary class-and-box supervision is applied after each decoder layer (main §§3.1–3.2, supplement §§1.2 and 1.4).

**Training and evaluation settings (main §4, supplement §1.4).** The baseline uses 6 encoder and 6 decoder layers, width 256, 8 attention heads, and $`N=100`$ slots. AdamW uses initial learning rates of $`10^{-4}`$ for the Transformer and $`10^{-5}`$ for the backbone, with weight decay $`10^{-4}`$. The ablations use 300 epochs with a learning-rate drop after 200. The longer comparison uses 500 epochs with a drop after 400. For box AP evaluation, a slot whose highest-scoring class is empty is assigned its second-highest-scoring class with that class's confidence. The supplement's Listing 1 illustrates inference with learned spatial encodings added at input only and a single image at a time.

**Panoptic extension (main §4.3, Fig. 7).** Box training covers both countable things and stuff regions so the Hungarian matching still uses boxes. A mask head uses the decoder outputs to attend to encoded image features and upsamples the resulting maps using an FPN-style design. The reported two-step procedure freezes the box detector and trains the mask head for 25 epochs. Inference first filters detections with confidence below 85%, then assigns each pixel by argmax over mask scores, merges regions of the same stuff category, and filters masks smaller than 4 pixels.

## Results

The authors used COCO 2017 with 118k training images and 5k validation images. The main comparisons report validation AP at the last training epoch. The ablation AP is the median over the last 10 epochs (main §4).

**Box detection on COCO validation (selected rows, main Table 1).** The plus baseline uses the authors' stronger recipe with GIoU, random crops and the longer schedule. The table preserves the source's reported values.

| Model | GFLOPS/FPS | Params | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Faster RCNN-FPN+ | 180/26 | 42M | 42.0 | 62.1 | 45.5 | 26.6 | 45.4 | 53.4 |
| DETR | 86/28 | 41M | 42.0 | 62.4 | 44.2 | 20.5 | 45.8 | 61.1 |
| DETR-DC5 | 187/12 | 41M | 43.3 | 63.1 | 45.9 | 22.5 | 47.3 | 61.1 |
| DETR-DC5-R101 | 253/10 | 60M | 44.9 | 64.7 | 47.7 | 23.7 | 49.5 | 62.3 |

**Panoptic segmentation on COCO validation (selected rows, main Table 2).** Mask AP is measured on thing classes before per-pixel argmax. Panoptic Quality (PQ) evaluates the final segmentation. The PQ gain for the ResNet-101 DETR row is concentrated in stuff categories. The same row reports lower mask AP than the matched-backbone PanopticFPN++.

| Model | Backbone | PQ | PQ things | PQ stuff | Mask AP |
|---|---|---:|---:|---:|---:|
| PanopticFPN++ | R101 | 44.1 | 51.0 | 33.6 | 39.7 |
| DETR | R101 | 45.1 | 50.5 | 37.0 | 33.0 |
| DETR-DC5 | R101 | 45.6 | 50.9 | 37.5 | 33.1 |

**Ablations and instance counts.**

- With a fixed decoder depth, AP is 36.7, 40.1, 40.6 and 41.6 with 0, 3, 6 and 12 encoder layers, respectively (supplement Table 1).
- All positional-encoding variants in supplement Table 2 retain learned output encodings. Passing spatial sine encodings at each attention layer of both encoder and decoder gives 40.6 AP. Passing them in the decoder alone gives 39.3 AP. With spatial encodings omitted and learned output encodings passed at the input only, AP is 32.8.
- With the classification loss retained, AP is 35.8 with only $`\ell_1`$ box loss, 39.9 with only GIoU box loss and 40.6 with both. The authors used the same weights for the included terms (supplement §1.5 and Table 3).
- A synthetic giraffe example contains 24 detected instances, while the training set had no image with more than 13 giraffes (main §4.2, Fig. 5). In a separate repeated-image grid experiment, missed detections rise at high counts. With all 100 cells visible, the model detects 30 instances on average. The authors caution that the grid changes both the image distribution and the instance count (supplement §1.5, Fig. 4).

## Figures

[figure-extract-deferred] The entries below paraphrase the source figure and panel captions. Selected quantitative values were checked against guarded page renders. Figure rasters are deferred.

Source attribution for all figures below: Carion et al. (2020), *End-to-End Object Detection with Transformers*, main paper and supplementary material.

| Locator | Caption description |
|---|---|
| Main Fig. 1 | CNN and Transformer produce detections in parallel. Training pairs predictions and targets and assigns no-object to unmatched predictions. |
| Main Fig. 2 | CNN features, spatial encodings, learned object queries, and shared feed-forward prediction heads form the detector. |
| Main Fig. 3 | Encoder self-attention maps for selected points in a validation image illustrate separation of instances. |
| Main Fig. 4 | Box AP and AP50 across decoder layers with and without NMS. NMS helps earlier layers and lowers AP in later layers. |
| Main Fig. 5 | A giraffe example illustrates detection beyond the largest training-image count for that class. |
| Main Fig. 6 | Validation examples visualize DETR-DC5 decoder attention patterns around predicted objects, typically at extremities. |
| Main Fig. 7 | The panoptic head predicts binary masks in parallel and merges them by per-pixel argmax. |
| Main Fig. 8 | DETR-R101 panoptic examples show aligned masks for things and stuff. |
| Supplement Fig. 1 | Detailed Transformer diagram for the architecture described in supplement §1.3. |
| Supplement Fig. 2 | Panoptic examples compare ground truth, PanopticFPN and DETR with ResNet-101, including a failure case with overlapping objects. |
| Supplement Fig. 3 | Slot-wise plots show box-center distributions and specialization by position and box size. |
| Supplement Fig. 4 | The plot reports mean and standard deviation of missed-instance percentages. Misses increase as the instance count approaches the slot limit. |

## Key innovation

The matching objective gives each real target a unique assignment. Parallel decoder attention lets the slots incorporate information about each other before producing the final set. The authors report that applying NMS helps the first layer's predictions but hurts later layers, where it can suppress true positives (main §4.2, Fig. 4).

## Lineage

- **Builds on** [src-transformer-2017](src-transformer-2017.md) (builds-on). Main §§1 and 3.2 base the decoder on Vaswani et al. [46] and identify the change from sequential output generation to parallel object decoding.
- The related-work opening attributes the design to “prior work in several domains” and names set losses, Transformer encoder-decoders, parallel decoding and detection methods. The discussion cites Kuhn for Hungarian assignment, Stewart et al. for earlier end-to-end detection, and earlier parallel-generation work in audio, translation and word representations. The direct adaptation of the Vaswani decoder is the separately attributable link above. The ResNet checkpoint, GIoU loss and previously described 2D spatial encoding are used as components.
- The paper demonstrates an extension of its own decoder outputs to panoptic segmentation in §4.3.

## Connections

- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (compares-with) supplies the proposal-based comparison in main §4.1.
- [src-resnet-2015](src-resnet-2015.md) (uses) supplies the CNN feature extractor.
- [self-attention](../concepts/self-attention.md) (uses) connects slots in the decoder and positions in the encoder.
- [cross-attention](../concepts/cross-attention.md) (uses) lets decoder slots read the encoded image.

## Common confusions

- **Object query and anchor.** The query is a learned slot embedding. A predicted box uses coordinates relative to the image. Queries can specialize in some regions or sizes, as supplement Fig. 3 illustrates.
- **Hungarian matching and NMS.** Matching assigns training targets before the loss. NMS suppresses overlapping predictions after detection. The paper explicitly tests NMS on intermediate decoders and omits it from the final detector.
- **No-object class and panoptic stuff.** No-object denotes an unused prediction slot. Stuff categories represent labeled background regions such as sky.
- **Box AP, mask AP and PQ.** These measure different outputs. In Table 2, mask AP is computed on things before the final panoptic mask assembly. PQ assesses the assembled non-overlapping segmentation.

## Glossary terms

- **Object query** — A learned output positional embedding that distinguishes a decoder slot.
- **Bipartite matching** — A one-to-one assignment between two sets, here padded training targets and predictions.
- **Hungarian algorithm** — The algorithm used to find the minimum-cost assignment in Eq. 1.
- **Non-maximum suppression (NMS)** — Postprocessing that suppresses overlapping lower-scoring detections.
- **Generalized intersection over union (GIoU)** — A box comparison incorporating overlap and the enclosing region.
- **Panoptic segmentation** — A pixel-level prediction that distinguishes countable object instances and labels stuff regions in the same output.

## Quotes

- “direct set prediction problem” (main abstract, p. 1).
- “a set loss function which performs bipartite matching” (main §1, p. 2).
- “decodes the N objects in parallel at each decoder layer” (main §3.2, p. 7).

## Open Questions

- How can matching, spatial resolution or multi-scale features improve small-object AP without the high encoder cost of denser global attention?
- How much of the missed-instance pattern in the repeated-image test is attributable to instance count versus the synthetic layout?

