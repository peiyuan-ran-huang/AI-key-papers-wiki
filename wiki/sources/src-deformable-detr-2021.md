---
title: "Deformable DETR: Deformable Transformers for End-to-End Object Detection"
type: source
tags: [CV, attention, object-detection, multi-scale, set-prediction]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [zhu2021deformabledetr]
citation_key: zhu2021deformabledetr
url: "https://openreview.net/forum?id=gZ9hCDWe6ke"
year: 2021
category: cv
architecture_family: transformer
paradigm: supervised
task: object-detection
venue: "International Conference on Learning Representations (ICLR 2021)"
key_innovation: "Each image-facing attention head learns a small set of sampling locations and weights across feature resolutions for each query."
lineage: [carion2020detr, dai2017deformable, teed2020raft]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Deformable DETR: Deformable Transformers for End-to-End Object Detection (2021)

## TL;DR

Deformable DETR adapts DETR so that each query gathers image evidence from a small set of learned locations across feature maps at several resolutions. On COCO 2017 validation, the paper reports higher overall and small-object average precision than the original DETR row with fewer training epochs. The attention change also supports a variant that refines boxes across decoder layers and a variant that starts that refinement from image-derived proposals.

## 🎓 For the newcomer

- **Intuition** — A detector needs detailed evidence for small objects and broader evidence for large ones. Give each prediction a starting location and let it learn where to look. It samples a few useful places on several versions of the image features, some finely gridded and some coarse.
- **Prerequisites** — [Attention](../concepts/attention.md) introduces weighted aggregation. [Self-attention](../concepts/self-attention.md) explains how prediction slots exchange information. [Cross-attention](../concepts/cross-attention.md) explains how a slot reads a separate set of image features. [DETR](src-detr-2020.md) introduces the object queries and one-to-one training assignment.
- **Analogy** — In a chart-validation study, an index date can guide where an adjudicator looks for supporting evidence. A nearby lab or note gives detailed evidence, and a broader encounter summary gives context. This analogy illustrates using a reference point to choose a small set of places at different resolutions. The detector learns offsets in image coordinates and learns weights for the sampled features.
- **Why it mattered** — The comparison in §5 shows that the DETR set-prediction design can reach competitive COCO validation accuracy with much shorter training schedules when image-facing attention uses deformable sampling.

## Background

DETR uses a Transformer encoder and decoder to transform image features into a set of class and bounding-box predictions. Its Hungarian matching pairs ground-truth objects and predictions one to one during training. The encoder's dense self-attention compares spatial positions across the feature map. This becomes expensive on a finer grid, where features can retain evidence for smaller objects. The authors also describe the contrast between initially diffuse image attention and the sparse locations it learns, and propose that this shift contributes to slow training. These are the paper's motivations for changing the image-facing attention (§§1, 3 and 4.1).

Xizhou Zhu, Weijie Su, Lewei Lu, Bin Li, Xiaogang Wang and Jifeng Dai published the paper at ICLR 2021. The source is the owner-supplied conference PDF, pp. 1–16, including Appendix A on pp. 12–16. The [ICLR conference record](https://iclr.cc/virtual/2021/poster/3105) links to the [OpenReview proceedings entry](https://openreview.net/forum?id=gZ9hCDWe6ke). Page references below use the conference PDF's own numbering.

## Method

### Learned sampling within and across scales

In single-scale deformable attention (§4.1, Eq. 2), query $`q`$ has feature $`z_q`$ and reference point $`p_q`$. For head $`m`$, the query feature predicts the $`K`$ offsets $`\Delta p_{mqk}`$ and the logits for the $`K`$ weights $`A_{mqk}`$. The softmax normalizes the weights across those sampled locations within each head. The paper allows unconstrained real offsets, so the reference defines an origin for sampling. At fractional coordinates the operator uses bilinear interpolation. It projects the sampled values with $`W'_m`$, takes the weighted sum for each head and combines the output projections $`W_m`$.

The multi-scale form (§4.1, Eq. 3) uses feature maps $`\{x^l\}_{l=1}^{L}`$ and a normalized reference point $`\hat p_q`$. The map $`\phi_l`$ converts that reference point to the coordinates of feature level $`l`$. The offset is then applied in that level's coordinates. For each query and head, the weights sum to one jointly across the $`L K`$ level-and-point pairs.

```math
\operatorname{MSDeformAttn}(z_q,\hat p_q,\{x^l\}_{l=1}^{L})
=
\sum_{m=1}^{M} W_m
\left[
\sum_{l=1}^{L}\sum_{k=1}^{K} A_{mlqk}\cdot W'_m
x^l\left(\phi_l(\hat p_q)+\Delta p_{mlqk}\right)
\right],
\qquad
\sum_{l=1}^{L}\sum_{k=1}^{K}A_{mlqk}=1.
```

Appendix A.1 analyzes the single-scale operator. In the image encoder case $`N_q=HW`$, with small $`MK`$ as assumed there, its complexity is $`O(HWC^2)`$ in place of the dense image self-attention interaction term $`O(H^2W^2C)`$ discussed in §3. These are attention-module costs. Section 5.1 separately discusses measured inference throughput and memory access.

### Encoder, decoder and training

- **Encoder (§4.1 and Appendix A.2).** The encoder uses ResNet stages C3–C5 with $`1\times1`$ projections and adds C6 with a stride-2 $`3\times3`$ convolution from C5. The four maps have $`C=256`$ channels. Each query pixel starts from its own location and has a learned feature-level embedding alongside its positional representation. Deformable self-attention exchanges information across feature levels. The default backbone path uses these levels without a top-down FPN.
- **Decoder (§4.1 and Appendix A.3).** Deformable cross-attention gathers encoder features for each object query. Ordinary self-attention continues to mix the object queries. For the one-stage model, a linear projection of the query embedding followed by a sigmoid gives the normalized reference point. The box head adds its predicted center offsets in inverse-sigmoid coordinates and maps the result back with the sigmoid. Width and height are separately predicted and normalized by the sigmoid.
- **Training (§5 and Appendix A.4).** The ablations use ImageNet-pretrained ResNet-50. The default attention has $`M=8`$ heads and $`K=4`$ samples per head per feature level. Initial weights are uniform over those samples within each head, and the offset biases start the heads in different directions. The reported default uses 300 object queries, focal loss with weight 2 for box classification, and 50 epochs with a learning-rate drop by a factor of 0.1 at epoch 40.

### Box refinement and the two-stage variant

In iterative box refinement (§4.2 and Appendix A.4), each decoder layer predicts changes relative to the previous box in inverse-sigmoid coordinates. The previous center is the next attention reference point, and the previous width and height scale the offsets horizontally and vertically. In the stated refinement update the gradient is blocked at the inverse-sigmoid term for the previous box. The prediction heads have separate parameters at each layer.

The two-stage variant (§4.2 and Appendix A.4) first applies an encoder-only head for foreground scoring and box regression at each feature-map position. The head uses Hungarian training as described in the appendix. It picks the top-scoring proposals and passes them to the decoder without non-maximum suppression between stages. Proposal coordinates initialize the second-stage boxes and supply the positional embeddings for their queries.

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

DETR-DC5+ uses the paper's focal-loss and 300-query settings. The authors' headline epoch comparison refers to the reported schedules. Measured GPU hours and inference FPS answer separate questions. In this table the base Deformable DETR has higher small-object AP than the DETR rows and slightly lower small-object AP than Faster R-CNN + FPN. Its measured inference throughput lies between the original DETR and the dilated DETR-DC5.

**COCO 2017 validation ablations, Table 2 (p. 9).** The columns distinguish taking several levels as input from explicitly aggregating across levels in the attention operation.

| Multi-scale inputs | Multi-scale attention | K | Pyramid | AP | AP_S |
|---|---|---:|---|---:|---:|
| No | No | 1 | None | 39.7 | 21.2 |
| Yes | No | 1 | None | 41.4 | 24.1 |
| Yes | No | 4 | None | 42.3 | 24.8 |
| Yes | Yes | 4 | None | 43.8 | 26.4 |
| Yes | Yes | 4 | FPN | 43.8 | 26.5 |
| Yes | Yes | 4 | BiFPN | 43.9 | 25.6 |

**COCO 2017 test-dev, Deformable DETR rows in Table 3 (p. 9).** Each row uses refinement and the two-stage variant (§5.3). The final row adds horizontal flips and multi-scale testing at inference.

| Backbone | Test-time augmentation | AP | AP_S |
|---|---|---:|---:|
| ResNet-50 | No | 46.9 | 27.7 |
| ResNet-101 | No | 48.7 | 29.1 |
| ResNeXt-101 | No | 49.0 | 29.7 |
| ResNeXt-101 + DCN | No | 50.1 | 30.6 |
| ResNeXt-101 + DCN | Yes | 52.3 | 34.4 |

## Figures

[figure-extract-deferred] Raster export is deferred for this draft. Descriptions use figure captions and the accompanying sections of the paper.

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

**Builds on**

- [src-detr-2020](src-detr-2020.md) (builds-on) — Carion et al. (2020). Section 4.1 defines the model by replacing the attention modules that process image feature maps in DETR. It retains the detector's set-prediction framework.
- [Deformable Convolutional Networks (Dai et al., 2017)](https://openaccess.thecvf.com/content_ICCV_2017/papers/Dai_Deformable_Convolutional_Networks_ICCV_2017_paper.pdf) — Section 4.1 identifies deformable convolution as the inspiration for sparse spatial sampling and points specifically to Dai et al. for bilinear interpolation and the single-level, single-sample special case. The inspiration sentence also cites Zhu et al. (2019b) alongside Dai et al. The comparison in Table 3 uses the later version as a backbone ingredient in selected rows.
- [RAFT (Teed and Deng, 2020)](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470392.pdf) — Section 4.2 explicitly credits optical-flow refinement as the inspiration for the box-refinement variant. Appendix A.4 also points to Teed and Deng when describing the blocked gradient in the refinement update.

**Led to** — The authors close by proposing further exploration of practical end-to-end detector variants (§6).

## Connections

- [src-transformer-2017](src-transformer-2017.md) (adapts) — §3 reviews conventional Transformer attention before the replacement of DETR's image-facing modules.
- [src-resnet-2015](src-resnet-2015.md) (uses-backbone) — ResNet supplies the image features for the default and ablation configurations (§§4.1, 5).
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (compares-with) — Faster R-CNN + FPN anchors the Table 1 comparison to a conventional proposal-based detector.

## Common confusions

- **Deformable attention and ordinary dot-product attention.** The image-facing module predicts sampling offsets and weight logits from the query feature itself. Ordinary attention in §3 computes weights by comparing queries and keys. The decoder still uses that ordinary form for the interaction between object queries. See [attention](../concepts/attention.md) and [cross-attention](../concepts/cross-attention.md).
- **Several input scales and a feature pyramid network.** Section 4.1 gets features at multiple resolutions from the backbone and an added downsampling layer. Cross-level fusion in the default uses deformable attention. Table 2 evaluates adding a separate FPN or BiFPN.
- **Deformable attention and a deformable-convolution backbone.** The deformable operator belongs to the encoder and decoder. The DCN in selected Table 3 rows is a separate backbone choice. Section 4.1 connects the two operators under a special case with one scale, one sample per head and an identity value projection.
- **Sampling location and object prediction.** A sampled value contributes image evidence to a query. The detection head reads the resulting query feature and predicts the box and class. Figure 6 also distinguishes sampling weights from the gradient-based pixel sensitivity in Figure 5.

## Glossary terms

- **Reference point** — The spatial starting coordinate used to place the query's samples.
- **Sampling offset** — A learned two-dimensional displacement from that reference in a feature map.
- **Bilinear interpolation** — A weighted combination of neighboring grid values used to evaluate a fractional location.
- **Object query** — A decoder slot whose representation carries evidence for one candidate detection.
- **AP_S** — The COCO average precision for small objects in the reported tables.

## Quotes

> “a small set of key sampling points around a reference point”
> — §4.1, p. 5.

> “each decoder layer refines the bounding boxes based on the predictions from the previous layer”
> — §4.2, p. 7.

## Open Questions

- How much of the short-schedule gain would carry over to other backbones, training budgets and spatial resolutions? Table 2 isolates several design choices for COCO validation.
- In medical-image detection, would learned cross-resolution sampling help with small lesions across scanners or sites? A study could report performance by lesion size and site alongside overall detection accuracy and throughput. This is a transfer question prompted by the design. The paper evaluates COCO object detection.

