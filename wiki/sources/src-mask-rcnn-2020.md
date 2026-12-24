---
title: Mask R-CNN
type: source
tags: [CNN, CV, instance-segmentation, object-detection, pose-estimation]
created: 2026-11-27
last_updated: 2026-12-24
status: cross-verified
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
lineage: [he2014sppnet, girshick2015fastrcnn, long2015fcn, ren2015fasterrcnn]
audit_scope: facts-and-teaching
audited_on: 2026-12-16
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 3ec2cdb3 + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all ten chunks CLEAN, report _meta/audit-reports/2026-12-16-2331-src-mask-rcnn-2020.md
cross_model_verified_on: 2026-12-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Mask R-CNN (2020)

## TL;DR

Mask R-CNN adds a pixel mask to the class and bounding box predicted for each detected object. RoIAlign keeps the cropped features aligned with the proposed region, and a separate classification head supplies the class used to pick the predicted mask.

## 🎓 For the newcomer

- **Intuition** — Suppose two cells touch in a microscope image. A detector can draw a rectangle around each cell. Mask R-CNN goes further and marks which pixels belong to each detected cell. It preserves the location of the rectangle edges when reading the feature map so the mask head has a better chance of placing the boundary correctly.
- **Prerequisites** — [convolution](../concepts/convolution.md) builds spatial feature maps. [Faster R-CNN](src-faster-rcnn-2015.md) proposes candidate rectangles and then classifies and adjusts them. Intersection over union (IoU) divides the area two regions share by the area they cover together, which is their union.
- **Analogy** — In an imaging study, an annotator could first mark a rough window around each cell and then trace its boundary within that window. Rounding the window to a coarser image grid can shift the features available to the tracing step. This is a teaching analogy for the proposal and mask stages. The paper evaluates COCO and Cityscapes images.
- **Why it mattered** — A detector with a small spatial head could recover individual object boundaries and, with a different training target, locate person keypoints. The study tested that design against the published systems in its COCO comparisons and isolated the effect of preserving alignment.

## Background

Kaiming He, Georgia Gkioxari, Piotr Dollár and Ross Girshick published the journal article in *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(2), 386–397, February 2020. The article first appeared online on 5 June 2018 and identifies the authors' ICCV 2017 paper as a preliminary version (p. 386 and §1, ref. [7]). This note uses the journal version, including the advanced COCO experiments (§§4.5 and 5.3) and Cityscapes (§6).

Object detection assigns a category and box to each detected object. Semantic segmentation assigns a category to each pixel. Instance segmentation requires a distinct pixel mask for each detected object, including objects of the same category that touch or overlap. He and colleagues start from the candidate object regions of Faster R-CNN and predict the mask in the second stage (§§1–3).

## Method

### Propose a region, then predict three outputs

A region proposal network (RPN) proposes candidate boxes on image features. For each region of interest (RoI), the second stage uses aligned RoI features to predict the class, refine the box, and produce a mask. The paper tests convolutional backbones including ResNet and ResNeXt, with two ways of reading features from them. A C4 backbone supplies one feature map, taken from the last convolutional layer of the network's fourth stage. The coarser C5 variant in Table 2d has a stride of 32 pixels, against 16 for C4 (§4.2). A feature pyramid network (FPN) supplies feature maps at several scales from one input image, and the detector selects a pyramid level based on the size of the RoI (§3, pp. 387–389).

### Preserve fractional coordinates with RoIAlign

A proposed box can fall between feature-map grid points. RoIPool (RoI pooling) rounds the box coordinates and the boundaries of the bins into which it divides the box. RoIAlign retains fractional coordinates for the region, bin boundaries and sampling locations. In the illustrated implementation it samples four regularly spaced points in each bin by bilinear interpolation of nearby feature-map values, then aggregates within the bin. The ablation compares max and average aggregation, and §4.2 reports using average in the rest of the paper. RoIWarp provides a control that uses bilinear sampling and still quantizes the RoI in its cited implementation (§3 and Fig. 3, pp. 388–389, §4.2 and Table 2c, p. 391).

### Separate classification from the mask loss

For each sampled RoI, the multi-task loss is $`L = L_{cls} + L_{box} + L_{mask}`$. The classification and bounding-box losses are identical to those defined in the Fast R-CNN paper (§3). The fully convolutional mask head preserves spatial layout and predicts $`K`$ masks of resolution $`m \times m`$, one per class. On a positive RoI associated with ground-truth class $`k`$, the mask loss is the average pixelwise binary cross-entropy on the $`k`$th mask after sigmoid, using the intersection of the RoI with its matched ground-truth mask as the target. The other class masks receive no mask-loss contribution for that RoI. An RoI is positive when its box has IoU of at least 0.5 with a ground-truth box (§§3–3.1, pp. 387–389).

At inference, the detector runs the class and box outputs, applies non-maximum suppression, and runs the mask head on the highest-scoring 100 detection boxes. For each box, it selects the mask for the **predicted** class, resizes it to the RoI size and binarizes it at 0.5 (§3.1, p. 389).

### Adapt the head to keypoints

For each visible ground-truth keypoint type, the target marks one spatial position in the person's RoI. The keypoint head trains with a spatial softmax over $`m^2`$ locations for that type. Each keypoint type has its own distribution, and the types are treated independently. The authors use minimal domain knowledge about human pose, since these experiments mainly aim to show that the framework is general. The paper also evaluates a model with both the person mask head and the keypoint head (§5, pp. 393–394).

## Results

COCO mask AP averages average precision across mask-IoU thresholds. The paper separately reports box AP and person keypoint AP. For masks and boxes, $`AP_{50}`$ and $`AP_{75}`$ use the single IoU thresholds 0.50 and 0.75. The keypoint rows below share these column names under a different matching rule. COCO scores a predicted pose by object keypoint similarity, which depends on the distance between predicted and annotated keypoints, and sets the keypoint thresholds on that score. The article does not define the keypoint metric, so this explanation is background from COCO's own evaluation rules. The headline tests use COCO `test-dev`, while the ablations use `minival`. For the main instance-segmentation experiments, the paper trains on `trainval35k` (80k train images and 35k val images) and reserves the remaining 5k val images for `minival` (§4, p. 390).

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

FCIS stands for fully convolutional instance segmentation, the method that won the COCO 2016 segmentation challenge. The FCIS+++ entry includes multi-scale training and testing, a horizontal flip test and online hard example mining (OHEM). Without those additions, Mask R-CNN with a ResNet-101-FPN backbone outperforms FCIS+++, while the ResNet-101-C4 variant, at 33.1 mask AP, does not (Table 1 and §4.1, p. 390). Both Faster R-CNN rows use a ResNet-101-FPN backbone and are later systems than the detectors in the original [Faster R-CNN](src-faster-rcnn-2015.md) paper, so that paper's COCO values do not compare directly with them. The row with RoIAlign is the authors' own version of Mask R-CNN trained without the mask branch (§4.3, p. 392).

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
- **COCO `minival` keypoints.** Table 8 reports 67.3 keypoint AP with its ResNeXt-101-FPN row before data distillation, 69.1 after using data distillation with the additional 120k unlabelled COCO images, and 70.4 after test-time augmentation. Data distillation here means self-training: a model trained on labelled data predicts annotations for unlabelled images and is then updated with them. This series uses keypoint annotations and no mask annotations (§5.3 and Table 8, pp. 394–395).
- **Cityscapes.** With ResNet-50-FPN and the fine-labelled Cityscapes training set, Mask R-CNN obtains 31.5 mask AP on validation and 26.2 on test. With additional COCO pretraining, it obtains 36.4 and 32.0, respectively. The authors report that the validation–test gap for truck, bus and train persists with COCO pretraining. They say it suggests a domain shift on these categories, which have only about 200–500 training samples each, and they see no such gap for person and car (§6.2 and Table 9, pp. 395–396).
- **Timing.** The feature-sharing ResNet-101-FPN model took 195 ms per image on an NVIDIA Tesla M40 GPU, plus 15 ms of CPU output resizing (§4.4, p. 392). The ResNet-101-C4 variant took about 400 ms because its box head is heavier, and the authors do not recommend using C4 in practice. They also note that the design is not optimized for speed and that better speed/accuracy trade-offs could be achieved.

## Figures


1. **Fig. 1 (p. 387).** The instance-segmentation framework. Source: He et al. (2020), *Mask R-CNN*, Fig. 1.
2. **Fig. 2 (p. 388).** COCO test examples showing masks, bounding boxes, categories and confidences. Source: He et al. (2020), *Mask R-CNN*, Fig. 2.
3. **Fig. 3 (p. 389).** RoIAlign sampling locations over the feature-map grid and their interpolation from nearby grid points. Source: He et al. (2020), *Mask R-CNN*, Fig. 3.
4. **Fig. 4 (p. 389).** The heads for the ResNet C4 and FPN backbones, with the mask branch added to each. Source: He et al. (2020), *Mask R-CNN*, Fig. 4.
5. **Fig. 5 (p. 390).** Additional COCO test examples using ResNet-101-FPN. Source: He et al. (2020), *Mask R-CNN*, Fig. 5.
6. **Fig. 6 (p. 391).** FCIS+++ and Mask R-CNN outputs in examples with overlapping objects. Source: He et al. (2020), *Mask R-CNN*, Fig. 6.
7. **Fig. 7 (p. 394).** COCO test examples with person keypoints and person masks from one model. Source: He et al. (2020), *Mask R-CNN*, Fig. 7.
8. **Fig. 8 (p. 396).** Cityscapes test examples, including a failure prediction in the bottom-right example. Source: He et al. (2020), *Mask R-CNN*, Fig. 8.

## Key innovation

The paper makes pixel alignment explicit in a region-based detector and gives the mask head a spatial prediction task of its own. Holding the backbone fixed, the loss and pooling comparisons show the roles of independent binary predictions for each class at individual pixels and preserving coordinates during feature sampling.

## Lineage

**Grew out of**

- He 2014, Spatial pyramid pooling in deep convolutional networks (SPPnet) (`he2014sppnet`; method; no page here). For: RoIAlign. Kept: Taking features for each region from one shared feature map. Changed: The rounding of region borders and bins is removed; values are computed by bilinear interpolation. “This is most evident in how RoIPool \[1\], \[5\], the de facto core operation for attending to instances, performs coarse spatial quantization for feature extraction.” (PDF p. 1)
- Girshick 2015, Fast R-CNN (`girshick2015fastrcnn`; method; no page here). For: RoIAlign. Kept: Pooling a small feature map of fixed size from each region; predicting several outputs for a region in parallel. Changed: No rounding of region borders or bins; values are computed by bilinear interpolation. A mask is added to the parallel outputs. “RoIPool \[1\] is a standard operation for extracting a small feature map” (PDF p. 3)
- Long 2015, Fully convolutional networks for semantic segmentation (FCN) (`long2015fcn`; method; no page here). For: Mask R-CNN. Kept: A network of convolutions only, which predicts a mask pixel by pixel and keeps the spatial layout. Changed: Applied to each region instead of the whole image; one independent binary mask per class with a per-pixel sigmoid, instead of a per-pixel choice among all classes. “The mask branch is a small FCN applied to each RoI, predicting a segmentation mask in a pixel-to-pixel manner.” (PDF p. 1)
- [Faster R-CNN](src-faster-rcnn-2015.md) (`ren2015fasterrcnn`; method). For: Mask R-CNN. Kept: The two-stage detector: region proposal network, then class and box prediction for each region. Changed: A third branch predicts a mask for each region in parallel with class and box; RoIPool is replaced by RoIAlign. “The method, called Mask R-CNN, extends Faster R-CNN by adding a branch for predicting an object mask in parallel with the existing branch for bounding box recognition.” (PDF p. 1)

**Source not named**

- Mask R-CNN: for viewing a body keypoint as a one-hot mask (pose estimation in the same framework) the paper names no source.

## Connections

- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (builds-on) Faster R-CNN: Mask R-CNN extends Faster R-CNN. It keeps its two stages, which first propose regions and then predict a class and a box for each, and adds a branch that predicts a mask of the object in parallel.
- [src-fpn-2016](src-fpn-2016.md) (uses) FPN: Mask R-CNN uses the Feature Pyramid Network to extract image details at several scales. It takes the paper’s box-prediction component and adds a component that marks which pixels belong to each object.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: Mask R-CNN uses ResNet to extract features from the whole image. In one design, it also uses ResNet’s fifth stage to process each proposed object region.
- [src-googlenet-2014](src-googlenet-2014.md) (compares-with) GoogLeNet: Some of the object detectors beside which Mask R-CNN is set are built on Inception-ResNet-v2, a later version of Inception. One of them held the best earlier result of a single model, which Mask R-CNN surpasses.
- [src-segment-anything-2023](src-segment-anything-2023.md) (contrasts-with) Segment Anything: Mask R-CNN detects and labels objects in an image and predicts a mask for each. Segment Anything predicts a mask in response to a prompt, such as a point or a text description.
- [src-u-net-2015](src-u-net-2015.md) (contrasts-with) U-Net: U-Net assigns a class label to each pixel. Mask R-CNN predicts a separate mask for each object alongside its class and bounding box.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that takes something from this work into its own.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that takes something from this work into its own.
- [src-moco-2019](src-moco-2019.md) (later-work) MoCo: A later paper that takes something from this work into its own.
- [src-simsiam-2021](src-simsiam-2021.md) (later-work) SimSiam: A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that takes something from this work into its own.

## Common confusions

- Semantic segmentation gives each pixel a class label, and the labels alone do not say which object a pixel belongs to. Instance segmentation gives each object its own mask. [U-Net](src-u-net-2015.md) is an example of the first and Mask R-CNN of the second. U-Net can still keep touching cells apart, because its weighted loss trains it to label a thin strip of background between them.
- A class label identifies the object category. An instance mask identifies which pixels belong to that object. Multiple masks can carry the same category.
- RoIAlign changes where the features are sampled. Its location-preserving step is the lack of coordinate rounding, which distinguishes it from the compared RoIWarp implementation despite both using bilinear interpolation.
- The mask sigmoid acts separately at each pixel within a class-specific mask, so classes do not compete. The per-pixel softmax it is compared with in Table 2b normalizes across classes at one pixel, which makes them compete. The keypoint [softmax](../concepts/softmax.md) distributes probability across positions for one keypoint type.
- Box AP, mask AP and keypoint AP evaluate different outputs. The thresholds for boxes and masks are IoU values, while those for keypoints are set on keypoint similarity, so the same column name does not mean the same test. The advanced COCO `minival` results and `test-dev` results also use different splits.

## Glossary terms

- **Region of interest (RoI)** — a candidate image region whose features feed per-region prediction heads.
- **Instance segmentation** — predicting a class and a separate pixel mask for each object in an image.
- **RoIAlign** — the layer this paper introduces. It reads a fixed-size grid of features from an RoI at fractional coordinates, with bilinear interpolation and no rounding.
- **RoIPool (RoI pooling)** — the earlier operation for the same purpose, which rounds the RoI and its bins to the feature-map grid.
- **Feature map** — a spatial grid of features. The backbone produces one or several for the whole image, and RoIAlign extracts a small one for each RoI.
- **Bilinear interpolation** — estimates a fractional-location feature from neighbouring grid locations.
- **Intersection over union (IoU)** — the overlap area divided by the union area for two regions.
- **Non-maximum suppression (NMS)** — suppresses lower-scoring overlapping detections after box prediction.
- **Mask AP** — average precision for instance masks evaluated using mask overlap.

## Quotes

> The mask branch is a small FCN applied to each RoI

— Introduction, p. 386.

> we avoid any quantization of the RoI boundaries or bins

— RoIAlign, §3, p. 388.

## Open Questions

- How much could joint modelling of body structure improve keypoint predictions beyond the independent targets in §5?
- Would more examples for the rare Cityscapes vehicle classes narrow the observed validation–test gap, and how much of the gap would persist across settings?
- In an imaging study with touching cells, how sensitive would per-instance counts be to errors in the initial region proposals and to the overlap threshold used for box suppression?
