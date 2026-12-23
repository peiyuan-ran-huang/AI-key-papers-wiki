---
title: "Deformable DETR: Deformable Transformers for End-to-End Object Detection"
type: source
tags: [CV, attention, object-detection, multi-scale, set-prediction]
created: 2026-11-27
last_updated: 2026-12-20
status: cross-verified
sources: [zhu2021deformabledetr]
citation_key: zhu2021deformabledetr
url: "https://openreview.net/forum?id=gZ9hCDWe6ke"
year: 2021
category: cv
architecture_family: transformer
paradigm: supervised
task: object-detection
venue: "International Conference on Learning Representations (ICLR 2021)"
key_innovation: "Each image-facing attention head predicts a small set of sampling locations and weights across feature resolutions for each query."
lineage: [dai2017deformable, teed2020raft]
audit_scope: facts-and-teaching
audited_on: 2026-12-16
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest ecdec5a0 + Claude FIX-1, FIX-2 and FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all four chunks CLEAN, report _meta/audit-reports/2026-12-16-2249-src-deformable-detr-2021.md
cross_model_verified_on: 2026-12-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Deformable DETR: Deformable Transformers for End-to-End Object Detection (2021)

## TL;DR

Deformable DETR replaces the parts of DETR that attend to image features, so that each query gathers image evidence from a small set of locations, predicted from the query itself, across feature maps at several resolutions. On COCO 2017 validation, the paper reports higher overall and small-object average precision than the original DETR row with fewer training epochs. The attention change also supports a variant that refines boxes across decoder layers and a variant that starts that refinement from image-derived proposals.

## 🎓 For the newcomer

- **Intuition** — A detector needs detailed evidence for small objects and broader evidence for large ones. Give each prediction a starting location and let it learn where to look. It samples a few useful places on several versions of the image features, some finely gridded and some coarse.
- **Prerequisites** — [Attention](../concepts/attention.md) introduces weighted aggregation. [Self-attention](../concepts/self-attention.md) explains how prediction slots exchange information. [Cross-attention](../concepts/cross-attention.md) explains how a slot reads a separate set of image features. [DETR](src-detr-2020.md) introduces the object queries and one-to-one training assignment.
- **Analogy** — In a chart-validation study, an index date can guide where an adjudicator looks for supporting evidence. A nearby lab or note gives detailed evidence, and a broader encounter summary gives context. This analogy illustrates using a reference point to choose a small set of places at different resolutions. The detector learns how to predict, from each query, offsets on the grid of each feature map and weights for the sampled features.
- **Why it mattered** — The comparison in §5 shows that the DETR set-prediction design can reach competitive COCO validation accuracy with much shorter training schedules when image-facing attention uses deformable sampling.

## Background

DETR uses a Transformer encoder and decoder to transform image features into a set of class and bounding-box predictions. Its Hungarian matching pairs ground-truth objects and predictions one to one during training. The encoder's dense self-attention compares spatial positions across the feature map. This becomes expensive on a finer grid, where features can retain evidence for smaller objects. The authors also describe the contrast between initially diffuse image attention and the sparse locations it learns, and propose that this shift contributes to slow training. These are the paper's motivations for changing the image-facing attention (§§1, 3 and 4.1).

Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang and Jifeng Dai published the paper at ICLR 2021. The source is the owner-supplied conference PDF, pp. 1–16, including Appendix A on pp. 12–16. The [ICLR conference record](https://iclr.cc/virtual/2021/poster/3105) links to the [OpenReview proceedings entry](https://openreview.net/forum?id=gZ9hCDWe6ke). Page references below use the conference PDF's own numbering.

## Method

### Learned sampling within and across scales

In single-scale deformable attention (§4.1, Eq. 2), query $`q`$ has feature $`z_q`$ and reference point $`p_q`$. For head $`m`$, the query feature predicts the $`K`$ offsets $`\Delta p_{mqk}`$ and the logits for the $`K`$ weights $`A_{mqk}`$. The softmax normalizes the weights across those sampled locations within each head. The paper allows unconstrained real offsets, so the reference defines an origin for sampling. At fractional coordinates the operator uses bilinear interpolation. It projects the sampled values with $`W'_m`$, takes the weighted sum for each head and combines the output projections $`W_m`$.

The multi-scale form (§4.1, Eq. 3) uses feature maps $`\{x^l\}_{l=1}^{L}`$ and a normalized reference point $`\hat p_q`$. The map $`\phi_l`$ converts that reference point to the coordinates of feature level $`l`$. The offset is then applied in that level's coordinates. For each query and head, the weights sum to one jointly across the $`L K`$ level-and-point pairs.

```math
\mathop{\mathrm{MSDeformAttn}}\nolimits(z_q,\hat p_q,\{x^l\}_{l=1}^{L})
= \sum_{m=1}^{M} W_m
\left[
\sum_{l=1}^{L}\sum_{k=1}^{K} A_{mlqk}\cdot W'_m
x^l\left(\phi_l(\hat p_q)+\Delta p_{mlqk}\right)
\right],
\qquad
\sum_{l=1}^{L}\sum_{k=1}^{K}A_{mlqk}=1.
```

For relatively small $`MK`$, §4.1 gives the complexity of the single-scale operator in the image encoder, where $`N_q=HW`$, as $`O(HWC^2)`$. The dense image self-attention term discussed in §3 is $`O(H^2W^2C)`$. Appendix A.1 derives the general expression. These are attention-module costs, and they do not give the running speed. The authors report that Deformable DETR runs 1.6 times as fast as DETR-DC5 but 25% slower than Faster R-CNN + FPN. They attribute the slowness of DETR-DC5 mainly to the large amount of memory access in Transformer attention. Deformable attention mitigates this at the cost of unordered memory access, so it is still slightly slower than traditional convolution (§5.1).

### Encoder, decoder and training

- **Encoder (§4.1 and Appendix A.2).** The encoder uses ResNet stages C3–C5 with $`1\times1`$ projections and adds C6 with a stride-2 $`3\times3`$ convolution from C5. The four maps have $`C=256`$ channels. Each query pixel starts from its own location and has a learned scale-level embedding, which identifies its feature level, alongside its positional embedding. Deformable self-attention exchanges information across feature levels. The default backbone path uses these levels without a top-down FPN.
- **Decoder (§4.1 and Appendix A.3).** Deformable cross-attention gathers encoder features for each object query. Ordinary self-attention continues to mix the object queries. For the one-stage model, a linear projection of the query embedding followed by a sigmoid gives the normalized reference point. The box head adds its predicted center offsets in inverse-sigmoid coordinates and maps the result back with the sigmoid. Width and height are separately predicted and normalized by the sigmoid.
- **Training (§5 and Appendix A.4).** The models are trained on the COCO 2017 train set. The ablations use an ImageNet-pretrained ResNet-50. The default attention has $`M=8`$ heads and $`K=4`$ samples per head per feature level. Initial weights are uniform over those samples within each head, and the offset biases start the heads in different directions. The reported default uses 300 object queries, focal loss with weight 2 for box classification, and 50 epochs with a learning-rate drop by a factor of 0.1 at epoch 40.

### Box refinement and the two-stage variant

In iterative box refinement (§4.2 and Appendix A.4), each decoder layer predicts changes relative to the previous box in inverse-sigmoid coordinates. The previous center is the next attention reference point, and the previous width and height scale the offsets horizontally and vertically. To stabilize training, the gradient passes only through the predicted changes and is blocked at the inverse-sigmoid term for the previous box. The paper calls this similar to Teed and Deng (2020). The prediction heads have separate parameters at each layer.

The two-stage variant (§4.2 and Appendix A.4) first uses an encoder-only Deformable DETR. The decoder is removed at this stage because its self-attention cost grows quadratically with the number of queries. A detection head gives a foreground score and a box at each feature-map position. The head uses Hungarian training as described in the appendix. It picks the top-scoring proposals and passes them to the decoder without non-maximum suppression between stages. Proposal coordinates initialize the second-stage boxes and supply the positional embeddings for their queries.

## Results

**COCO 2017 validation, selected Table 1 columns (p. 8).** AP is average precision and AP_S is the small-object result. GPU hours measure training cost. Reported inference throughput is in frames per second, evaluated on an NVIDIA Tesla V100 (§5).

| Method | Epochs | AP | AP_S | Training GPU hours | Inference FPS |
|---|---:|---:|---:|---:|---:|
| Faster R-CNN + FPN | 109 | 42.0 | 26.6 | 380 | 26 |
| DETR | 500 | 42.0 | 20.5 | 2000 | 28 |
| DETR-DC5 | 500 | 43.3 | 22.5 | 7000 | 12 |
| DETR-DC5 | 50 | 35.3 | 15.2 | 700 | 12 |
| DETR-DC5+ | 50 | 36.2 | 16.3 | 700 | 12 |
| Deformable DETR | 50 | 43.8 | 26.4 | 325 | 19 |
| + iterative bounding box refinement | 50 | 45.4 | 26.8 | 325 | 19 |
| ++ two-stage Deformable DETR | 50 | 46.2 | 28.8 | 340 | 19 |

DC5 marks a DETR variant with a dilated last backbone stage and a finer feature map, as the [DETR](src-detr-2020.md) page explains. DETR-DC5+ uses the paper's focal-loss and 300-query settings. The authors' headline claim is better performance than DETR, especially on small objects, with ten times fewer training epochs, which here means 50 against 500. Epochs, measured GPU hours and inference FPS answer separate questions. In this table the base Deformable DETR has higher small-object AP than the DETR rows and slightly lower small-object AP than Faster R-CNN + FPN. Large objects go the other way. In a Table 1 column not shown above, the base model has a large-object AP of 58.0, against 61.1 for both 500-epoch DETR rows, and reaches 61.7 with box refinement. Its measured inference throughput is below that of the original DETR and Faster R-CNN + FPN and above that of DETR-DC5.

**COCO 2017 validation ablations, Table 2 (p. 9).** The columns distinguish taking several levels as input from explicitly aggregating across levels in the attention operation.

| Multi-scale inputs | Multi-scale attention | K | Pyramid | AP | AP_S |
|---|---|---:|---|---:|---:|
| No | No | 1 | None | 39.7 | 21.2 |
| Yes | No | 1 | None | 41.4 | 24.1 |
| Yes | No | 4 | None | 42.3 | 24.8 |
| Yes | Yes | 4 | None | 43.8 | 26.4 |
| Yes | Yes | 4 | FPN | 43.8 | 26.5 |
| Yes | Yes | 4 | BiFPN | 43.9 | 25.6 |

**COCO 2017 test-dev, Deformable DETR rows in Table 3 (p. 9).** Each row uses refinement and the two-stage variant (§5.3). DCN marks a backbone that contains deformable convolutions. The final row adds horizontal flips and multi-scale testing at inference.

| Backbone | Test-time augmentation | AP | AP_S |
|---|---|---:|---:|
| ResNet-50 | No | 46.9 | 27.7 |
| ResNet-101 | No | 48.7 | 29.1 |
| ResNeXt-101 | No | 49.0 | 29.7 |
| ResNeXt-101 + DCN | No | 50.1 | 30.6 |
| ResNeXt-101 + DCN | Yes | 52.3 | 34.4 |

## Figures

[figure-extract-deferred] Raster export is deferred for this page. Descriptions use figure captions and the accompanying sections of the paper.

Source: Zhu et al. (2021), *Deformable DETR: Deformable Transformers for End-to-End Object Detection*, Figs. 1–6.

- **Fig. 1, p. 2.** Overview of the detector. Image feature maps go through the encoder, and object queries gather this evidence in the decoder to produce boxes (§§1, 4.1).
- **Fig. 2, p. 5.** Deformable attention predicts sampling offsets and weights from the query feature, then aggregates the sampled image values (§4.1).
- **Fig. 3, p. 8.** COCO validation learning curves compare Deformable DETR schedules with DETR-DC5. The tested Deformable DETR schedules vary when the learning rate drops.
- **Fig. 4, p. 12.** Construction of the multi-scale feature maps from successive ResNet stages and the extra downsampled map (Appendix A.2).
- **Fig. 5, p. 14.** Image-pixel gradient norms for the predicted center coordinates, width, height and category score. The authors interpret the examples as boundary sensitivity for box geometry and some interior sensitivity for the category score (Appendix A.5).
- **Fig. 6, p. 15.** Sampling points and weights from the last encoder and decoder layers, overlaid across feature resolutions. Filled circles are weighted samples, a green cross marks the reference point, and the decoder panel shows the predicted box and label (Appendix A.6 and caption).

## Key innovation

The model makes the selection of a small set of image locations part of the learned query operation. Each head can place its samples at different offsets for different queries and combine fine and coarse features inside the attention layer. This preserves the set-based detector while replacing direct dense image attention with a query-dependent feature lookup (§4.1).

## Lineage

**Builds on** — Two works carry a `lineage` key, by the owner's ruling of 2026-12-20: RAFT (`teed2020raft`) and Dai et al. (2017) on deformable convolution (`dai2017deformable`). The paper also describes its design with reference to the other works below, which carry none.

- **[RAFT](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470392.pdf) (Teed and Deng, 2020).** Section 4.2 says of iterative bounding box refinement “This is inspired by the iterative refinement developed in optical flow estimation (Teed & Deng, 2020)”. That sentence names the source of an idea. Appendix A.4 says of the same component “To stabilize training, similar to Teed & Deng (2020), the gradients only back propagate through” the predicted box changes. That sentence ties one rule of the component to RAFT. The key rests on the Section 4.2 sentence.
- **[DETR](src-detr-2020.md) (Carion et al., 2020).** Section 4.1 says “We replace the Transformer attention modules processing feature maps in DETR with the proposed multi-scale deformable attention module” and “By replacing Transformer attention modules with deformable attention modules in DETR, we establish an efficient and fast converging detection system, dubbed as Deformable DETR”. The new model is still built from DETR, with some of its attention modules replaced. DETR gets no key, by the ruling below.
- **Deformable convolution.** Section 4.1 says “Inspired by deformable convolution (Dai et al., 2017; Zhu et al., 2019b), the deformable attention module only attends to a small set of key sampling points around a reference point”. Section 2 also says “Our proposed deformable attention module is inspired by deformable convolution”. The two citations are [Deformable Convolutional Networks](https://openaccess.thecvf.com/content_ICCV_2017/papers/Dai_Deformable_Convolutional_Networks_ICCV_2017_paper.pdf) and its second version. Sections 1 and 4.1 also cite Dai et al. alone for the operator, and §4.1 says that the module “will degenerate to deformable convolution (Dai et al., 2017)” in a special case. The module applies bilinear interpolation “as in Dai et al. (2017)”, which is a borrowed ingredient. The key is for Dai et al. (2017) and rests on the “inspired by” sentences. The second version (Zhu et al., 2019b) carries none.
- **[The Transformer](src-transformer-2017.md) (Vaswani et al., 2017).** Section 1 says of Deformable DETR “It combines the best of the sparse spatial sampling of deformable convolution, and the relation modeling capability of Transformers”. Section 4.1 says that the attention module “can also be perceived as an efficient variant of Transformer attention”.
- **The owner's rulings on these works.** For RAFT and Dai et al. (2017), the ground put to the owner was that the paper names one work as what inspired a design of its own, or calls its model an instantiation of that work's architecture. DETR, the Transformer and the second version of deformable convolution get no key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design. On this page's reading, DETR supplies the detector whose attention modules are replaced, and the Transformer supplies the attention mechanism, of which the paper says the module “can also be perceived as an efficient variant”. The rulings decide these sentences only (`_meta/decisions/0024` § Applied case, 2026-12-20).
- **Two-stage detectors.** Section 4.2 introduces the two-stage variant with “Inspired by two-stage object detectors”. This names a class of detectors and cites no single work, so it gives no key.

**Led to** — The paper names no later work. Section 6 says that the detector “enables us to explore more interesting and practical variants of end-to-end object detectors”.

## Connections

- [src-detr-2020](src-detr-2020.md) (compares-with) — DETR is the main comparison in Table 1. Section 4.1 replaces the DETR attention modules that process image features.
- [src-transformer-2017](src-transformer-2017.md) (uses) — The decoder keeps ordinary Transformer self-attention between object queries (§4.1).
- [src-resnet-2015](src-resnet-2015.md) (uses-backbone) — ResNet supplies the image features for the default and ablation configurations (§§4.1, 5).
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (compares-with) — Faster R-CNN + FPN is the conventional proposal-based detector in the Table 1 comparison. The linked page describes the original detector without a feature pyramid network (FPN), so its COCO results are not the ones of this baseline.

## Common confusions

- **Three uses of “query”.** In [attention](../concepts/attention.md), a query is compared with keys, and the resulting weights average the matching values. This paper uses “key” for the attended element together with its content. In the encoder of this model, each query is a pixel of a feature map. In the decoder, each query is an object query. An object query starts as a learned embedding, and in the original DETR it has no relation to the current image (§4.2). The one-stage model predicts each reference point from this embedding. Image evidence enters afterwards, through cross-attention. The two-stage variant builds its object queries from region proposals instead.
- **Deformable attention and ordinary dot-product attention.** The image-facing module predicts sampling offsets and weight logits from the query feature itself. Ordinary attention in §3 computes weights by comparing queries and keys. The decoder still uses that ordinary form for the interaction between object queries. See [attention](../concepts/attention.md) and [cross-attention](../concepts/cross-attention.md).
- **Reference point and anchor.** An anchor, as in [Faster R-CNN](src-faster-rcnn-2015.md), is a fixed reference box, and a detector predicts offsets from it. A reference point is a single point with no size. In the one-stage decoder it is predicted from the object query, and it serves as the initial guess of the box center (§4.1 and Appendix A.3). The sampling offsets place the attention samples around it. They are separate from the center offsets that the box head predicts.
- **Several input scales and a feature pyramid network.** Section 4.1 gets features at multiple resolutions from the backbone and an added downsampling layer. Cross-level fusion in the default uses deformable attention. Table 2 evaluates adding a separate FPN or BiFPN.
- **Deformable attention and a deformable-convolution backbone.** The deformable operator belongs to the encoder and decoder. The DCN in selected Table 3 rows is a separate backbone choice. Section 4.1 connects the two operators under a special case with one scale, one sample per head and an identity value projection. The authors say that deformable convolution lacks a mechanism for modeling relations between elements (§§1 and 2). They also report noticeably lower accuracy when their module has $`K=1`$ and no multi-scale attention, the setting in which they say it degenerates to deformable convolution (§5.2).
- **Sampling location and object prediction.** A sampled value contributes image evidence to a query. The detection head reads the resulting query feature and predicts the box and class. Figure 6 shows sampling weights. Figure 5 shows gradient-based pixel sensitivity, which is a different quantity.

## Glossary terms

- **Reference point** — The spatial starting coordinate used to place the query's samples.
- **Sampling offset** — A two-dimensional displacement from that reference in a feature map. A learned projection predicts it from the query feature.
- **Bilinear interpolation** — A weighted combination of neighboring grid values used to evaluate a fractional location.
- **Object query** — A learned embedding that identifies one decoder slot. The slot's features then gather image evidence for one candidate detection through the decoder layers. In the two-stage variant, proposal coordinates supply the embedding.
- **AP_S** — The COCO average precision for small objects in the reported tables.

## Quotes

> “a small set of key sampling points around a reference point”
> — §4.1, p. 5.

> “each decoder layer refines the bounding boxes based on the predictions from the previous layer”
> — §4.2, p. 7.

## Open Questions

- How much of the short-schedule gain would carry over to other backbones, training budgets and spatial resolutions? Table 2 isolates several design choices for COCO validation.
- In medical-image detection, would learned cross-resolution sampling help with small lesions across scanners or sites? A study could report performance by lesion size and site alongside overall detection accuracy and throughput. This is a transfer question prompted by the design. The paper evaluates COCO object detection.
