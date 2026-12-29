---
title: "End-to-End Object Detection with Transformers"
type: source
tags: [CV, CNN, attention, object-detection, segmentation, set-prediction]
created: 2026-11-27
last_updated: 2026-12-29
status: cross-verified
sources: [carion2020detr]
citation_key: carion2020detr
doi: "10.1007/978-3-030-58452-8_13"
year: 2020
category: cv
architecture_family: transformer
paradigm: supervised
task: object-detection
venue: "ECCV 2020, LNCS, pp. 213–229"
key_innovation: "A Transformer decoder predicts an unordered set of detections in parallel, with one-to-one assignment during training."
lineage: [stewart2015people, vaswani2017attention]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# End-to-End Object Detection with Transformers (2020)

## TL;DR

DETR predicts a set of object labels and boxes in one pass. It predicts each box directly in image coordinates, so it needs no anchors. During training it assigns each annotated object to one prediction slot, and the slots exchange information in the decoder, so the final predictions need no non-maximum suppression. On COCO, the paper reports comparable overall box AP to a tuned Faster R-CNN baseline, with better large-object AP and worse small-object AP. It was trained far longer than that baseline, for 500 epochs against 109.

## 🎓 For the newcomer

- **Intuition** — Give the model a fixed set of slots to fill. Each slot reads the image, can exchange information with other slots, and can propose a box and label or signal that it found no object. During training, assign each annotated object to exactly one slot so several slots cannot all get credit for spotting the same thing.
- **Prerequisites** — [Attention](../concepts/attention.md) explains how the model weights input evidence. [Self-attention](../concepts/self-attention.md) explains how slots exchange information. [Cross-attention](../concepts/cross-attention.md) explains how those slots read the image features.
- **Analogy** — Imagine validating candidate cases against an adjudicated epidemiology register. If two candidates refer to the same actual case, a one-to-one linkage can credit only one candidate to that case. The analogy is about enforcing a unique assignment. DETR uses the assignment to train a detector, with box geometry and class predictions as the matching evidence.
- **Why it mattered** — It showed that a single model could learn a direct set of detections at competitive COCO accuracy. The decoder outputs also provided inputs to a mask head for panoptic segmentation.

## Background

Object detection locates instances and assigns categories. In the paper's account, most detectors predict relative to initial guesses, which are proposals, anchors or a grid of possible object centers, and often rely on non-maximum suppression (NMS) to remove near-duplicate detections. Earlier approaches already applied bipartite matching. DETR combines this training idea with a parallel Transformer decoder whose slots can interact (main §§1–2).

Carion, Massa, Synnaeve, Usunier, Kirillov, and Zagoruyko report this work at ECCV 2020. Locators here refer to the owner-supplied ECVA proceedings PDF, which runs to locally numbered p. 17, and the separate supplementary PDF, which runs to p. 10. Springer cites the chapter at pp. 213–229. [Conference record](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php), [publisher record](https://link.springer.com/chapter/10.1007/978-3-030-58452-8_13).

## Method

**Feature extraction and decoding (main §§3.2 and 4, Fig. 2, supplement §§1.1 and 1.3).** An ImageNet-pretrained ResNet provides a spatial feature map. A $`1\times1`$ projection changes its channel dimension to $`d`$. DETR flattens the spatial dimensions into a sequence. The encoder uses self-attention over image positions. The decoder starts from zero content vectors and distinct learned output positional embeddings called object queries. Each decoder layer processes the slots in parallel, with self-attention among slots and cross-attention to the encoder output. In the detailed model, the positional encodings, object queries included, are added to the content before the attention query and key projections, while the value projection uses the content alone. Shared prediction heads output class probabilities and a normalized box from each final slot. The label set includes the no-object class $`\varnothing`$.

**Assignment during training (main §3.1, Eqs. 1–2).** $`N`$ is set “to be significantly larger than the typical number of objects in an image”. DETR cannot predict more objects than it has slots (supplement §1.5). With $`N`$ slots, pad the target set $`y`$ to size $`N`$ with $`\varnothing`$. Let $`y_i=(c_i,b_i)`$ denote a target class and box, and let $`\hat{p}_{\sigma(i)}(c_i)`$ and $`\hat{b}_{\sigma(i)}`$ be the class probability and box for the prediction assigned to it. Hungarian assignment finds the minimizing permutation.

```math
\hat{\sigma}=\arg\min_{\sigma\in\mathfrak{S}_N}\sum_{i=1}^{N}\mathcal{L}_{\mathrm{match}}(y_i,\hat{y}_{\sigma(i)}).
```

The matching cost uses the negative class probability and the box loss for real targets. No-object targets contribute a constant assignment cost. The supervised loss then uses that fixed assignment.

```math
\mathcal{L}_{\mathrm{Hungarian}}(y,\hat{y})=\sum_{i=1}^{N}\left[-\log\hat{p}_{\hat{\sigma}(i)}(c_i)+\mathbf{1}_{\{c_i\ne\varnothing\}}\mathcal{L}_{\mathrm{box}}(b_i,\hat{b}_{\hat{\sigma}(i)})\right].
```

The no-object classification term is down-weighted by a factor of 10. The box term combines $`\ell_1`$ distance and generalized IoU loss with $`\lambda_{L1}=5`$ and $`\lambda_{\mathrm{iou}}=2`$. The supplement describes normalizing by the total object count across sub-batches in distributed training. Auxiliary class-and-box supervision is applied after each decoder layer (main §§3.1–3.2, supplement §§1.2 and 1.4).

**Training and evaluation settings (main §4, supplement §§1.4 and 1.6).** The baseline uses 6 encoder and 6 decoder layers, width 256, 8 attention heads, and $`N=100`$ slots. AdamW uses initial learning rates of $`10^{-4}`$ for the Transformer and $`10^{-5}`$ for the backbone, with weight decay $`10^{-4}`$. The ablations use 300 epochs with a learning-rate drop after 200. The longer comparison uses 500 epochs with a drop after 400. The same ResNet-50 model reaches 40.6 AP on the short schedule and 42.0 on the long one (main §4.2). The authors say that the model “requires extra-long training schedule” (main §1). The DC5 variants add a dilation to the last backbone stage and remove a stride there. This doubles the feature resolution, which helps small objects, at a 16 times higher cost in the encoder's self-attention and about twice the computation overall (main §4). For box AP evaluation, a slot whose highest-scoring class is empty is assigned its second-highest-scoring class with that class's confidence. The supplement's Listing 1 illustrates inference with learned spatial encodings added at input only and a single image at a time.

**Panoptic extension (main §4.3, Fig. 7).** Box training covers both countable things and stuff regions so the Hungarian matching still uses boxes. A mask head uses the decoder outputs to attend to encoded image features and upsamples the resulting maps using an FPN-style design. The reported two-step procedure freezes the box detector and trains the mask head for 25 epochs. Inference first filters detections with confidence below 85%, then assigns each pixel by argmax over mask scores, merges regions of the same stuff category, and filters masks smaller than 4 pixels.

## Results

The authors used COCO 2017 with 118k training images and 5k validation images. The main comparisons report validation AP at the last training epoch. The ablation AP is the median over the last 10 epochs (main §4).

**Box detection on COCO validation (selected rows, main Table 1).** The plus baselines use the authors' stronger recipe with GIoU, random crops and a 9x schedule of 109 epochs. The DETR rows use the 500-epoch schedule. Rows without R101 in the name use a ResNet-50 backbone, so each DETR row is best read against the baseline with the same backbone. The baselines in the table are Detectron2 models of Faster R-CNN with a feature pyramid network (FPN), not the original version of that detector.

| Model | GFLOPS/FPS | Params | AP | AP50 | AP75 | AP small | AP medium | AP large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Faster RCNN-FPN+ | 180/26 | 42M | 42.0 | 62.1 | 45.5 | 26.6 | 45.4 | 53.4 |
| Faster RCNN-R101-FPN+ | 246/20 | 60M | 44.0 | 63.9 | 47.8 | 27.2 | 48.1 | 56.0 |
| DETR | 86/28 | 41M | 42.0 | 62.4 | 44.2 | 20.5 | 45.8 | 61.1 |
| DETR-DC5 | 187/12 | 41M | 43.3 | 63.1 | 45.9 | 22.5 | 47.3 | 61.1 |
| DETR-R101 | 152/20 | 60M | 43.5 | 63.8 | 46.4 | 21.9 | 48.0 | 61.8 |
| DETR-DC5-R101 | 253/10 | 60M | 44.9 | 64.7 | 47.7 | 23.7 | 49.5 | 62.3 |

The authors expect both detectors to improve further with longer training (main §4.1). They name training, optimization and performance on small objects as challenges that the new design brings (main §5).

**Panoptic segmentation on COCO validation (selected rows, main Table 2).** PanopticFPN++ is the authors' own retrained baseline, with DETR's data augmentation and an 18x schedule. Mask AP is measured on thing classes before per-pixel argmax. Panoptic Quality (PQ) evaluates the final segmentation. The PQ gain for the ResNet-101 DETR row is concentrated in stuff categories. The same row reports lower mask AP than the matched-backbone PanopticFPN++.

| Model | Backbone | PQ | PQ things | PQ stuff | Mask AP |
|---|---|---:|---:|---:|---:|
| PanopticFPN++ | R101 | 44.1 | 51.0 | 33.6 | 39.7 |
| DETR | R101 | 45.1 | 50.5 | 37.0 | 33.0 |
| DETR-DC5 | R101 | 45.6 | 50.9 | 37.5 | 33.1 |

**Ablations and instance counts.**

- With a fixed decoder depth, AP is 36.7, 40.1, 40.6 and 41.6 with 0, 3, 6 and 12 encoder layers, respectively (supplement Table 1).
- All positional-encoding variants in supplement Table 2 retain learned output encodings. Passing spatial sine encodings at each attention layer of both encoder and decoder gives 40.6 AP. Passing them in the decoder alone gives 39.3 AP. With spatial encodings omitted and learned output encodings passed at the input only, AP is 32.8.
- With the classification loss retained, AP is 35.8 with only $`\ell_1`$ box loss, 39.9 with only GIoU box loss and 40.6 with both. The authors used the same weights for the included terms (supplement §1.5 and Table 3).
- A synthetic giraffe example contains 24 detected instances, while the training set had no image with more than 13 giraffes (main §4.2, Fig. 5). In a separate repeated-image grid experiment, detection is near-perfect up to about 50 visible instances, and misses rise after that. With all 100 cells visible, the model detects 30 instances on average. The authors read the result up to 50 as a sign that the model does not overfit the label and position distribution of COCO. The authors caution that the grid changes both the image distribution and the instance count (supplement §1.5, Fig. 4).

## Figures

[figure-extract-deferred] The entries below paraphrase the source figure and panel captions.

Source: Carion et al. (2020), *End-to-End Object Detection with Transformers*, Figs. 1–8 (main paper) and Figs. 1–4 (Supplementary material).

| Locator | Caption description |
|---|---|
| Main Fig. 1 | CNN and Transformer produce detections in parallel. Training pairs predictions and targets and assigns no-object to unmatched predictions. |
| Main Fig. 2 | CNN features, spatial encodings, learned object queries, and shared feed-forward prediction heads form the detector. |
| Main Fig. 3 | Encoder self-attention maps for selected points in a validation image illustrate separation of instances. |
| Main Fig. 4 | Box AP and AP50 across decoder layers with and without NMS, for a baseline model trained on the long schedule. The caption says of AP that NMS raises it in the first layers and lowers it in the final ones. |
| Main Fig. 5 | A giraffe example illustrates detection beyond the largest training-image count for that class. |
| Main Fig. 6 | Validation examples visualize DETR-DC5 decoder attention patterns around predicted objects, typically at extremities. |
| Main Fig. 7 | The panoptic head predicts binary masks in parallel and merges them by per-pixel argmax. |
| Main Fig. 8 | DETR-R101 panoptic examples show aligned masks for things and stuff. |
| Supplement Fig. 1 | Detailed Transformer diagram for the architecture described in supplement §1.3. |
| Supplement Fig. 2 | Panoptic examples compare ground truth, PanopticFPN and DETR with ResNet-101, including a failure case with overlapping objects. |
| Supplement Fig. 3 | Slot-wise plots show box-center distributions and specialization by position and box size. |
| Supplement Fig. 4 | The plot reports mean and standard deviation of missed-instance percentages. Misses increase as the instance count approaches the slot limit. |

## Key innovation

The matching objective gives each real target a unique assignment. Parallel decoder attention lets the slots incorporate information about each other before producing the final set. The authors tested NMS on the output of every decoder layer of a baseline model trained on the long schedule. It improves AP in the first layers, the gain shrinks with depth, and in the last layers NMS lowers AP because it removes true positives (main §4.2, Fig. 4).

## Lineage

**Grew out of**

- Stewart 2015, End-to-end people detection in crowded scenes (`stewart2015people`; method; no page here). For: DETR (the set-based bipartite matching loss). Kept: end-to-end detection as set prediction, with a one-to-one matching of predictions and true objects computed by the Hungarian algorithm. Changed: the recurrent, one-by-one decoder is replaced by a transformer with parallel decoding; the matching cost and box loss are defined anew. “This optimal assignment is computed efficiently with the Hungarian algorithm, following prior work (e.g. \[42\]).” (PDF p. 5)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: DETR. Kept: the encoder-decoder transformer with multi-head self-attention and encoder-decoder attention. Changed: the decoder outputs all objects in parallel instead of one element at a time, starting from learned object queries, and works on image features. “We adopt an encoder-decoder architecture based on transformers \[46\], a popular architecture for sequence prediction.” (PDF p. 2)

**Line of research**

- Parallel (non-autoregressive) decoding: van den Oord 2017 (Parallel WaveNet), Gu 2018, Ghazvininejad 2019 (Mask-Predict), Devlin 2018 (BERT).

**Source not named**

- The learned object queries: the paper describes them as learnt positional encodings and gives no source.

**Led to**

- [Deformable DETR](src-deformable-detr-2021.md) (method)
- [Flamingo](src-flamingo-2022.md) (method)
- [Segment Anything](src-segment-anything-2023.md) (idea)

## Connections

- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: DETR takes over the encoder-decoder transformer and uses it to detect objects in images. Its decoder gives all objects at once, whereas the original model gives its output one element at a time.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: DETR is trained with AdamW, a later version of the optimisation method Adam.
- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: The ResNet that DETR uses as its first stage contains batch normalisation layers. They are kept frozen while DETR is trained.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: DETR produces all its answers at once instead of one after another. It credits this way of working to several earlier systems, among them BERT for learning representations of words.
- [src-fpn-2016](src-fpn-2016.md) (uses) FPN: For panoptic segmentation, which labels every pixel of an image, DETR gets an extra part that draws a mask for each object. This part uses a network in the style of FPN to raise the resolution of the masks.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (uses) Mask R-CNN: DETR follows the example of Mask R-CNN by extending its detector with a component that predicts which pixels belong to each detected object.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: DETR uses a ResNet that was already trained on ImageNet as its first stage. This network turns the image into a compact set of features, which the transformer then works on.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (compares-with) Faster R-CNN: DETR is measured against Faster R-CNN. Faster R-CNN predicts boxes relative to proposed regions, which training rules assign to the true objects; DETR predicts the set of boxes directly and matches each true object to one prediction.
- [src-yolo-2016](src-yolo-2016.md) (compares-with) YOLO: DETR counts YOLO among earlier detectors that also used a matching loss. Unlike DETR, these relate their predictions to one another only through convolutional or fully connected layers, and a hand-designed removal of duplicates can still improve them.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: The paper's method for finding objects in images is built from an encoder and a decoder. The decoder starts from a small, fixed number of learned inputs and also draws on what the encoder delivers.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: DETR uses self-attention in the encoder, over all positions of the image, and in the decoder, where it relates the predicted objects to one another. This helps the model not to predict the same object twice.
- [cross-attention](../concepts/cross-attention.md) (related) Cross-attention: In the decoder, each of DETR's object slots reads the encoded image through cross-attention, the attention between encoder and decoder.
- [src-deformable-detr-2021](src-deformable-detr-2021.md) (led-to) Deformable DETR: A later paper whose core contribution grew out of this one.
- [src-flamingo-2022](src-flamingo-2022.md) (led-to) Flamingo: A later paper whose core contribution grew out of this one.
- [src-segment-anything-2023](src-segment-anything-2023.md) (led-to) Segment Anything: A later paper whose core contribution grew out of this one.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that takes something from this work into its own.
- [src-swav-2020](src-swav-2020.md) (later-work) SwAV: A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that takes something from this work into its own.

## Common confusions

- **Object query and attention query.** In [attention](../concepts/attention.md), a query is a vector computed inside a layer and compared with keys. An object query is a learned embedding, one per slot and the same for every image. DETR adds it to the slot's content before the attention query is computed, and in decoder self-attention before the key is computed as well.
- **Object query and anchor.** An anchor, as in [Faster R-CNN](src-faster-rcnn-2015.md), is a fixed reference box, and a detector predicts offsets from it. An object query is a learned slot embedding with no box attached. A predicted box uses coordinates relative to the image. Queries can specialize in some regions or sizes, as supplement Fig. 3 illustrates.
- **DETR's decoder and the original Transformer decoder.** The decoder of [the Transformer](src-transformer-2017.md) is autoregressive: it produces its output one element at a time, each step using what came before. DETR's decoder works on all $`N`$ slots in parallel and gives all predictions at once.
- **DETR and YOLO.** Both predict all boxes in one pass, without a separate stage that proposes regions. [YOLO](src-yolo-2016.md) makes the grid cell that holds an object's center responsible for it, and removal of duplicates by NMS still improves its results. In DETR no slot is tied to a place in advance; the matching decides which slot answers for which object, and the slots exchange information through self-attention.
- **Hungarian matching and NMS.** Matching assigns training targets before the loss. NMS suppresses overlapping predictions after detection. The paper tests NMS after every decoder layer, the last included, and omits it from the final detector.
- **No-object class and panoptic stuff.** No-object denotes an unused prediction slot. The authors compare it with the “background” class of standard detectors, which marks a candidate box that holds no object. Stuff categories are something else: they are labels for regions without countable instances, such as sky. (What the background class and stuff mean, and the example, are general background, not spelled out in the paper.)
- **Box AP, mask AP and PQ.** These measure different outputs. In Table 2, mask AP is computed on things before the final panoptic mask assembly. PQ assesses the assembled non-overlapping segmentation.

## Glossary terms

- **Object query** — A learned output positional embedding that distinguishes a decoder slot.
- **Average precision (AP)** — Here the COCO box metric averaged over several overlap (IoU) thresholds. The [Faster R-CNN page](src-faster-rcnn-2015.md) writes the same metric as mAP@[.5, .95], and AP50 as mAP@0.5, so compare like with like. AP50 and AP75 use the single thresholds 0.5 and 0.75 (COCO's definition; the paper does not spell it out). AP small, medium and large split the objects by size.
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
