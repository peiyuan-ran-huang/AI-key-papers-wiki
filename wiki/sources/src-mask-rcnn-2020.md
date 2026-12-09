---
title: Mask R-CNN
type: source
tags: [CNN, CV, instance-segmentation, object-detection, pose-estimation]
created: 2026-11-27
last_updated: 2026-11-27
status: draft
sources: [he2020maskrcnn]
citation_key: he2020maskrcnn
doi: "10.1109/TPAMI.2018.2844175"
year: 2020
category: cv
architecture_family: cnn
paradigm: supervised
task: instance-segmentation
venue: "IEEE Transactions on Pattern Analysis and Machine Intelligence 42(2):386–397"
key_innovation: "Mask R-CNN extends Faster R-CNN with a parallel per-instance mask head and uses RoIAlign to preserve spatial alignment."
lineage: [ren2015fasterrcnn, he2016resnet, lin2017fpn]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Mask R-CNN (2020)

## TL;DR

Mask R-CNN adds a pixel mask to the class and bounding box predicted for each detected object. RoIAlign keeps the cropped features aligned with the proposed region, and a separate classification head supplies the class used to pick the predicted mask.

## 🎓 For the newcomer

- **Intuition** — Suppose two cells touch in a microscope image. A detector can draw a rectangle around each cell. Mask R-CNN goes further and marks which pixels belong to each detected cell. It preserves the location of the rectangle edges when reading the feature map so the mask head has a better chance of placing the boundary correctly.
- **Prerequisites** — [convolution](../concepts/convolution.md) builds spatial feature maps. [Faster R-CNN](src-faster-rcnn-2015.md) proposes candidate rectangles and then classifies and adjusts them. Intersection over union measures the overlap of two regions as a fraction of their combined area.
- **Analogy** — In an imaging study, an annotator could first mark a rough window around each cell and then trace its boundary within that window. Rounding the window to a coarser image grid can shift the features available to the tracing step. This is a teaching analogy for the proposal and mask stages. The paper evaluates COCO and Cityscapes images.
- **Why it mattered** — A detector with a small spatial head could recover individual object boundaries and, with a different training target, locate person keypoints. The study tested that design against the published systems in its COCO comparisons and isolated the effect of preserving alignment.

## Background

Kaiming He, Georgia Gkioxari, Piotr Dollár and Ross Girshick published the journal article in *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(2), 386–397, February 2020. The article first appeared online on 5 June 2018 and identifies the authors' ICCV 2017 paper as a preliminary version (p. 386 and §1, ref. [7]). This note uses the journal version, including the advanced COCO experiments (§§4.5 and 5.3) and Cityscapes (§6).

Object detection assigns a category and box to each detected object. Semantic segmentation assigns a category to each pixel. Instance segmentation requires a distinct pixel mask for each detected object, including objects of the same category that touch or overlap. He and colleagues start from the candidate object regions of Faster R-CNN and predict the mask in the second stage (§§1–3).

## Method

### Propose a region, then predict three outputs

A region proposal network (RPN) proposes candidate boxes on image features. For each region of interest (RoI), the second stage uses aligned RoI features to predict the class, refine the box, and produce a mask. The paper tests convolutional backbones including ResNet and ResNeXt, either with single-stage features such as C4 or with a feature pyramid network (FPN). FPN supplies feature maps at several scales from one input image, and the detector selects a pyramid level based on the size of the RoI (§3, pp. 387–389).

### Preserve fractional coordinates with RoIAlign

A proposed box can fall between feature-map grid points. RoIPool rounds the box coordinates and the boundaries of the bins into which it divides the box. RoIAlign retains fractional coordinates for the region, bin boundaries and sampling locations. In the illustrated implementation it samples four regularly spaced points in each bin by bilinear interpolation of nearby feature-map values, then aggregates within the bin. The ablation compares max and average aggregation, and §4.2 reports using average in the rest of the paper. RoIWarp provides a control that uses bilinear sampling and still quantizes the RoI in its cited implementation (§3 and Fig. 3, pp. 388–389, §4.2 and Table 2c, p. 391).

### Separate classification from the mask loss

For each sampled RoI, the multi-task loss is $`L = L_{cls} + L_{box} + L_{mask}`$. The fully convolutional mask head preserves spatial layout and predicts $`K`$ masks of resolution $`m \times m`$, one per class. On a positive RoI associated with ground-truth class $`k`$, the mask loss is the average pixelwise binary cross-entropy on the $`k`$th mask after sigmoid, using the intersection of the RoI with its matched ground-truth mask as the target. The other class masks receive no mask-loss contribution for that RoI. An RoI is positive when its box has IoU of at least 0.5 with a ground-truth box (§§3–3.1, pp. 387–389).

At inference, the detector runs the class and box outputs, applies non-maximum suppression, and runs the mask head on the highest-scoring 100 detection boxes. For each box, it selects the mask for the **predicted** class, resizes it to the RoI size and binarizes it at 0.5 (§3.1, p. 389).

### Adapt the head to keypoints

For each visible ground-truth keypoint type, the target marks one spatial position in the person's RoI. The keypoint head trains with a spatial softmax over $`m^2`$ locations for that type. Each keypoint type has its own distribution. The paper also evaluates a model with both the person mask head and the keypoint head (§5, pp. 393–394).

## Results

COCO mask AP averages average precision across mask-IoU thresholds. $`AP_{50}`$ and $`AP_{75}`$ refer to particular IoU thresholds. The paper separately reports box AP and person keypoint AP. The headline tests use COCO `test-dev`, while the ablations use `minival`. For the main instance-segmentation experiments, the paper trains on `trainval35k` (80k train images and 35k val images) and reserves the remaining 5k val images for `minival` (§4, p. 390).

**COCO results on `test-dev`** (Tables 1, 3 and 5, pp. 390, 392–393). Table 3 evaluates box predictions from the trained model and does not use the mask output at inference.

| Table | Metric | Model and backbone | AP | AP50 | AP75 |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | Mask | FCIS+++ +OHEM, ResNet-101-C5-dilated | 33.6 | 54.5 | — |
| 1 | Mask | Mask R-CNN, ResNet-101-FPN | 35.7 | 58.0 | 37.8 |
| 1 | Mask | Mask R-CNN, ResNeXt-101-FPN | 37.1 | 60.0 | 39.4 |
| 3 | Box | Faster R-CNN with FPN, ResNet-101-FPN | 36.2 | 59.1 | 39.0 |
| 3 | Box | Faster R-CNN with RoIAlign, ResNet-101-FPN | 37.3 | 59.6 | 40.3 |
| 3 | Box | Mask R-CNN, ResNet-101-FPN | 38.2 | 60.3 | 41.7 |
| 3 | Box | Mask R-CNN, ResNeXt-101-FPN | 39.8 | 62.3 | 43.4 |
| 5 | Keypoint | Mask R-CNN, keypoint-only, ResNet-50-FPN | 62.7 | 87.0 | 68.4 |
| 5 | Keypoint | Mask R-CNN, keypoint & mask, ResNet-50-FPN | 63.1 | 87.3 | 68.7 |

**COCO mask ablations on `minival`** (Table 2, p. 391).

| Panel and backbone | Comparison | Mask AP | Mask AP75 |
| --- | --- | ---: | ---: |
| 2b, ResNet-50-C4 | Per-pixel softmax and multinomial loss | 24.8 | 25.1 |
| 2b, ResNet-50-C4 | Per-class sigmoid and binary loss | 30.3 | 31.5 |
| 2c, ResNet-50-C4 | RoIPool, max | 26.9 | 26.4 |
| 2c, ResNet-50-C4 | RoIWarp, average | 27.1 | 27.1 |
| 2c, ResNet-50-C4 | RoIAlign, average | 30.3 | 31.5 |
| 2d, ResNet-50-C5 | RoIPool | 23.6 | 21.6 |
| 2d, ResNet-50-C5 | RoIAlign | 30.9 | 32.1 |

The class-agnostic single-mask variant reaches 29.7 mask AP against 30.3 for the class-specific mask head on ResNet-50-C4 (§4.2, p. 391). Table 7 compares keypoint AP of 59.8 with RoIPool and 64.2 with RoIAlign on `minival` using ResNet-50-FPN (p. 394). In the joint-task ablation, adding the person mask head to the keypoint model raises keypoint AP from 64.2 to 64.7, while adding the keypoint head to the mask-only model lowers person box and mask AP (Table 6, p. 394).

**Advanced results and transfer.**

- **COCO `minival` instance segmentation and detection.** The cumulative recipe in Table 4 moves from 36.7 mask AP and 39.6 box AP to 41.8 mask AP and 47.3 box AP. The final ResNeXt-152-FPN-NL model combines updates to training, pretraining, augmentation and architecture, including test-time augmentation. These rows have a different evaluation split from Tables 1 and 3 (§4.5, pp. 392–393).
- **COCO `minival` keypoints.** Table 8 reports 67.3 keypoint AP with its ResNeXt-101-FPN row before data distillation, 69.1 after using data distillation with the additional 120k unlabelled COCO images, and 70.4 after test-time augmentation. This series uses keypoint annotations and no mask annotations (§5.3 and Table 8, pp. 394–395).
- **Cityscapes.** With ResNet-50-FPN and the fine-labelled Cityscapes training set, Mask R-CNN obtains 31.5 mask AP on validation and 26.2 on test. With additional COCO pretraining, it obtains 36.4 and 32.0, respectively. The authors report that the validation–test gap for truck, bus and train persists with COCO pretraining (§6.2 and Table 9, pp. 395–396).
- **Timing.** The feature-sharing ResNet-101-FPN model took 195 ms per image on an NVIDIA Tesla M40 GPU, plus 15 ms of CPU output resizing (§4.4, p. 392). These timings describe the reported configuration.

## Figures

Source for Figs. 1–8 — He et al. (2020), *Mask R-CNN*, IEEE TPAMI.

1. **Fig. 1 (p. 387).** The instance-segmentation framework.
2. **Fig. 2 (p. 388).** COCO test examples showing masks, bounding boxes, categories and confidences.
3. **Fig. 3 (p. 389).** RoIAlign sampling locations over the feature-map grid and their interpolation from nearby grid points.
4. **Fig. 4 (p. 389).** The heads for the ResNet C4 and FPN backbones, with the mask branch added to each.
5. **Fig. 5 (p. 390).** Additional COCO test examples using ResNet-101-FPN.
6. **Fig. 6 (p. 391).** FCIS+++ and Mask R-CNN outputs in examples with overlapping objects.
7. **Fig. 7 (p. 394).** COCO test examples with person keypoints and person masks from one model.
8. **Fig. 8 (p. 396).** Cityscapes test examples, including a failure prediction in the bottom-right example.

## Key innovation

The paper makes pixel alignment explicit in a region-based detector and gives the mask head a spatial prediction task of its own. Holding the backbone fixed, the loss and pooling comparisons show the roles of independent binary predictions for each class at individual pixels and preserving coordinates during feature sampling.

## Lineage

- **Builds on** [Faster R-CNN](src-faster-rcnn-2015.md). Sections 1 and 3 describe the mask branch as an extension of Faster R-CNN's two-stage detector.
- **Builds on the detection heads from** [ResNet](src-resnet-2015.md) and [Feature Pyramid Networks](src-fpn-2016.md). Section 3 (p. 389) and Fig. 4 identify the head designs in refs. [4] and [14] and describe adding a mask branch to each. The ResNet-C4 head also changes the first convolution of the res5 stage as Fig. 4 explains.
- **Later uptake reported by the paper.** The journal version reports that the three winning teams in the COCO 2017 instance-segmentation task used extensions of the Mask R-CNN framework (§1 and §4.5).

## Connections

- [Contrast with U-Net](src-u-net-2015.md). Both produce spatial masks, with Mask R-CNN assigning a separate output to each detected instance.
- [Compare with DETR](src-detr-2020.md). DETR uses object queries and set prediction where Mask R-CNN uses learned proposals and per-region heads.
- [Compare with Segment Anything](src-segment-anything-2023.md). Mask R-CNN learns class and instance-mask predictions from labelled detections. Segment Anything studies prompt-conditioned segmentation.

## Common confusions

- A class label identifies the object category. An instance mask identifies which pixels belong to that object. Multiple masks can carry the same category.
- RoIAlign changes where the features are sampled. Its location-preserving step is the lack of coordinate rounding, which distinguishes it from the compared RoIWarp implementation despite both using bilinear interpolation.
- The mask sigmoid acts separately at each pixel within a class-specific mask. The keypoint softmax distributes probability across positions for one keypoint type.
- Box AP, mask AP and keypoint AP evaluate different outputs. The advanced COCO `minival` results and `test-dev` results also use different splits.

## Glossary terms

- **Region of interest (RoI)** — a candidate image region whose features feed per-region prediction heads.
- **Feature map** — a spatial grid of features produced by the image backbone.
- **Bilinear interpolation** — estimates a fractional-location feature from neighbouring grid locations.
- **Intersection over union (IoU)** — the overlap area divided by the union area for two regions.
- **Non-maximum suppression (NMS)** — suppresses lower-scoring overlapping detections after box prediction.
- **Mask AP** — average precision for instance masks evaluated using mask overlap.

## Quotes

> The mask branch is a small FCN applied to each RoI

— Introduction, p. 386.

> we avoid any quantization of the RoI

— RoIAlign, §3, p. 388.

## Open Questions

- How much could joint modelling of body structure improve keypoint predictions beyond the independent targets in §5?
- Would more examples for the rare Cityscapes vehicle classes narrow the observed validation–test gap, and how much of the gap would persist across settings?
- In an imaging study with touching cells, how sensitive would per-instance counts be to errors in the initial region proposals and to the overlap threshold used for box suppression?

