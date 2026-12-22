---
title: Feature Pyramid Networks for Object Detection
type: source
tags: [CNN, CV, feature-pyramid, multi-scale, object-detection, mask-proposal]
created: 2026-11-27
last_updated: 2026-12-20
status: cross-verified
sources: [lin2017fpn]
citation_key: lin2017fpn
doi: "10.1109/CVPR.2017.106"
year: 2017
category: cv
architecture_family: cnn
paradigm: supervised
task: object-detection
venue: "CVPR 2017"
key_innovation: "A top-down pathway and lateral connections produce useful feature maps for predictions at several scales from a single input image scale."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-16
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest b3fb755a + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both text chunks CLEAN on each arm, one GPT supplementary mismatch refuted by a V-round, report _meta/audit-reports/2026-12-16-2356-src-fpn-2016.md
cross_model_verified_on: 2026-12-16
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Feature Pyramid Networks for Object Detection (2017)

## TL;DR

A Feature Pyramid Network (FPN) combines coarse features that are semantically strong, meaning useful for telling what an object is, with finer features that retain spatial detail. From a single image scale, it builds a set of feature maps with strong semantics at every level, for predictions at different object sizes. In the paper's COCO experiments, FPN improves bounding-box proposals and detection, with pronounced gains for small objects in the reported comparisons.

## 🎓 For the newcomer

- **Intuition** — Zooming out can make an object's overall shape easier to recognize, while a closer view preserves the details needed to place its boundary. A convolutional network already produces both kinds of view. FPN passes what the coarse views say about an object's identity back toward the fine ones so a detector can use an appropriate view for each object size.
- **Prerequisites** — [convolution](../concepts/convolution.md) makes spatial feature maps. [ResNet](src-resnet-2015.md) illustrates how a backbone reduces spatial resolution in stages. [Faster R-CNN](src-faster-rcnn-2015.md) separates object proposals from their classification and box refinement.
- **Analogy** — In a spatial epidemiology study, a map at the district level can show a broad pattern while a map at the neighbourhood level preserves local variation. Carrying broad context into the finer view is an analogy for FPN's top-down and lateral paths.
- **Why it mattered** — The same feature extractor supports box proposals, region-based detection and class-agnostic mask proposals from a single input scale. The paper tests these uses separately.

## Background

Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan and Serge Belongie published the conference paper at [CVPR 2017](https://doi.org/10.1109/CVPR.2017.106). The local source used for this page is the [author preprint, arXiv v2, 19 April 2017](https://arxiv.org/abs/1612.03144v2), including Appendix A on p. 9. Page, figure and table locators and all experimental values below refer to v2.

Feature pyramids built on image pyramids compute features independently on several resized versions of the image. A single backbone pass already generates maps at several resolutions, but the authors describe a semantic gap between shallow high-resolution maps and deeper low-resolution ones. SSD starts from a relatively late backbone feature map and adds layers. FPN reuses finer existing backbone maps and enriches them through a top-down pathway (§§1–2, Figs. 1–2).

## Method

### Build the pyramid (§3, pp. 3–4)

The bottom-up pathway uses the last ResNet block at each of four stages. Maps $`C_2,C_3,C_4,C_5`$ have strides of $`4,8,16,32`$ input pixels, respectively. The authors omit conv1 because of its memory footprint. A $`1\times1`$ projection of $`C_5`$ seeds the top-down pathway. At each finer stage, nearest-neighbour upsampling doubles the spatial resolution of the coarser map. The result is added element-wise to a $`1\times1`$ projection of the corresponding bottom-up map. After merging, a $`3\times3`$ convolution on each merged map reduces upsampling aliasing and yields the prediction maps $`P_2`$ through $`P_5`$. Detection uses $`d=256`$ channels at every level, with no nonlinearities in the extra convolutions. These maps support predictions at each level using shared head parameters. ResNet is the experimental backbone, and §3 describes the pyramidal construction as backbone-independent.

### Propose boxes and classify regions (§4, pp. 4–5)

- **Region proposal network (RPN).** A $`3\times3`$ convolution and sibling $`1\times1`$ convolutions predict objectness and box regression at each level. Assign anchor areas $`32^2,64^2,128^2,256^2,512^2`$ to $`P_2`$ through $`P_6`$, respectively, using aspect ratios 1:2, 1:1 and 2:1 at each level. This single scale per level replaces the several anchor scales that the original RPN uses at each position of one map. $`P_6`$ is a stride-2 subsample of $`P_5`$ for the largest RPN anchor. An anchor is positive if it achieves the highest intersection over union (IoU) for a ground-truth box or exceeds 0.7 IoU with any ground-truth box. It is negative if its IoU is below 0.3 for every ground-truth box. These matches associate boxes with levels via anchors.
- **Fast R-CNN.** Assign a region of interest (RoI), with width $`w`$ and height $`h`$ in input pixels, to $`P_k`$ using Eq. (1), $`k=\lfloor k_0+\log_2(\sqrt{wh}/224)\rfloor`$, with $`k_0=4`$. Within the detector's pyramid range, halving the region's linear scale moves the assignment one level finer. The detector uses $`P_2`$ through $`P_5`$. The shared head pools each RoI to $`7\times7`$ and uses two hidden 1,024-dimensional fully connected layers, each followed by ReLU, before the classification and box-regression outputs. These hidden layers are randomly initialized.

### Generate mask proposals (§6 and Appendix A, pp. 8–9)

FPN has $`d=128`$ channels for this task. A sliding $`5\times5`$ head with 512 outputs feeds sibling predictions for a $`14\times14`$ mask and an object score. The head uses $`1\times1`$ convolutions in place of fully connected output layers for dense training and inference. Mask scale is the larger of width and height. The canonical scales $`32,64,128,256,512`$ pixels map to $`P_2`$ through $`P_6`$. A second $`7\times7`$ head covers half-octaves. The nearest scale in log space is used for intermediate objects. For the $`5\times5`$ head, 25% padding makes the corresponding image regions $`40,80,160,320,640`$ pixels across.

At level $`P_k`$, a position predicts the mask of an object whose centre is within $`2^k`$ input pixels of that position. A negative location contributes to object-score training only. Training samples 2048 examples per mini-batch from 16 images, with 128 examples per image and a positive-to-negative ratio of 1:3. The mask loss receives 10 times the score loss weight. The model trains end to end by synchronized SGD on 8 GPUs, starting at 0.03 for a total of 80k mini-batches and dividing the learning rate by 10 after 60k. The image scale is 800 pixels in training and testing, without scale jitter. At inference it scores every position and scale and predicts masks at the 1000 highest-scoring locations without non-maximum suppression or post-processing.

## Results

**Detection setting (§5, pp. 5–8).** COCO has 80 detection categories. The authors train on *trainval35k* (80k train images plus 35k val images) and run ablations on the 5k-image *minival* subset. Backbones are pre-trained on ImageNet1k and fine-tuned on detection. The shorter image side is resized to 800 pixels. Section 5.2 reports 512 sampled RoIs per image in a training mini-batch, with 2000 RoIs per image for training and 1000 for testing.

**Bounding-box proposals (Table 1, p. 6).** ResNet-50 RPN on *minival*. AR is average recall, in the COCO style. Size-specific AR refers to 1000 proposals per image. The C4 and C5 baselines use five anchor scales on their single map.

| RPN configuration | Anchors | AR at 100 | AR at 1000 | Small AR | Medium AR | Large AR |
|---|---:|---:|---:|---:|---:|---:|
| C4 baseline | 47k | 36.1 | 48.3 | 32.0 | 58.7 | 62.2 |
| C5 baseline | 12k | 36.3 | 44.9 | 25.3 | 55.5 | 64.2 |
| FPN | 200k | 44.0 | 56.3 | 44.9 | 63.4 | 66.2 |
| Bottom-up pyramid | 200k | 37.4 | 49.5 | 30.5 | 59.9 | 68.0 |
| Top-down without lateral connections | 200k | 34.5 | 46.1 | 26.5 | 57.4 | 64.7 |
| Finest level only | 750k | 38.4 | 51.3 | 35.1 | 59.7 | 67.6 |

Against C4, FPN adds 8.0 AR points overall at 1000 proposals and 12.9 points for small objects. The bottom-up and finest-level-only variants have higher large-object AR than the full FPN in this table.

**Region-based detection (Tables 2–3, p. 6).** Both experiments use ResNet-50 and *minival*. AP is average precision. COCO AP averages it over several intersection-over-union thresholds, and AP@0.5 uses the single threshold 0.5. Table 2 holds proposals fixed at the FPN RPN in Table 1(c). Table 3 uses consistent backbone architectures for RPN and Fast R-CNN within each Faster R-CNN system.

| Experiment | Configuration | AP@0.5 | COCO AP | Small AP | Medium AP | Large AP |
|---|---|---:|---:|---:|---:|---:|
| Fixed proposals | C4 and conv5 head | 54.7 | 31.9 | 15.7 | 36.5 | 45.5 |
| Fixed proposals | C5 and two FC layers | 52.9 | 28.8 | 11.9 | 32.4 | 43.4 |
| Fixed proposals | FPN | 56.9 | 33.9 | 17.8 | 37.7 | 45.8 |
| Fixed proposals | Bottom-up pyramid | 44.9 | 24.9 | 10.9 | 24.4 | 38.5 |
| Fixed proposals | Top-down without lateral connections | 54.0 | 31.3 | 13.3 | 35.2 | 45.3 |
| Fixed proposals | Finest level only | 56.3 | 33.4 | 17.3 | 37.3 | 45.6 |
| Consistent backbone | Reproduced C4 | 53.1 | 31.6 | 13.2 | 35.6 | 47.1 |
| Consistent backbone | Reproduced C5 | 51.7 | 28.0 | 9.6 | 31.9 | 43.1 |
| Consistent backbone | FPN | 56.9 | 33.9 | 17.8 | 37.7 | 45.8 |

In Table 3, the FPN system gains 2.3 COCO AP points and 3.8 AP@0.5 points over the authors' reproduced C4 system. Large-object AP is 45.8 for FPN and 47.1 for C4. The two systems differ in proposal and detector configurations as well as their feature maps. The baselines are the authors' own ResNet-50 reproductions on *minival*, so the COCO values in the original [Faster R-CNN](src-faster-rcnn-2015.md) paper do not compare directly with them.

**Sharing, detection timing and COCO submission (Tables 4–5 and §§5.2.2–5.2.3, p. 7).** On *minival*, sharing backbone features across RPN and detector changes COCO AP from 33.9 to 34.3 for ResNet-50 and from 35.0 to 35.2 for ResNet-101. With sharing, v2 reports 0.148 s per image for ResNet-50 and 0.172 s for ResNet-101 on a single NVIDIA M40. The Table 3(a) single-scale ResNet-50 runs at 0.32 s. The authors find their Table 5 ResNet-101 model not sufficiently trained with the default schedule. The submitted ResNet-101 model therefore uses a doubled Fast R-CNN schedule at each learning rate, without sharing. They did not evaluate a feature-sharing version of it, for lack of time. Its COCO AP is 35.6 on *minival*, 36.2 on *test-dev* and 35.8 on *test-std*. Table 4's comparison mixes model configurations, backbones and available evaluation splits.

**Class-agnostic mask proposals (Table 6 and §6.1, p. 8).** Evaluation uses the first 5k COCO val images at 1000 proposals per image. All models train on the train split. The times use an NVIDIA M40 except for InstanceFCN, which uses a K40 and a VGG-16 backbone. DeepMask, SharpMask and FPN use ResNet-50. The DeepMask and SharpMask rows are the “zoom” variants, computed with publicly available models. The three compared methods run on image pyramids, and the FPN rows do not.

| Mask proposer | AR | Small AR | Medium AR | Large AR | Time (s) |
|---|---:|---:|---:|---:|---:|
| DeepMask | 37.1 | 15.8 | 50.1 | 54.9 | 0.49 |
| SharpMask | 39.8 | 17.4 | 53.1 | 59.1 | 0.77 |
| InstanceFCN | 39.2 | — | — | — | 1.50 |
| Single $`5\times5`$ head | 43.4 | 32.5 | 49.2 | 53.7 | 0.15 |
| Single $`7\times7`$ head | 43.5 | 30.0 | 49.6 | 57.8 | 0.19 |
| Dual heads | 45.7 | 31.9 | 51.5 | 60.8 | 0.24 |
| Dual heads with doubled mask resolution | 46.7 | 31.7 | 53.1 | 63.2 | 0.25 |
| Also double the training schedule | 48.1 | 32.6 | 54.2 | 65.6 | 0.25 |

Increasing the mask output from $`14\times14`$ to $`28\times28`$ improves AR for the reported dual-head model. Section 6.1 reports degradation at larger mask sizes.

## Figures


1. **Fig. 1 (p. 1).** Four arrangements of features for detection: a featurized image pyramid, a single feature map, the pyramidal feature hierarchy inside a network, and FPN. Source: Lin et al. (2017), *Feature Pyramid Networks for Object Detection*, arXiv v2, Fig. 1.
2. **Fig. 2 (p. 2).** A top-down architecture that predicts at the finest level and the FPN arrangement that predicts independently at every level. Source: Lin et al. (2017), *Feature Pyramid Networks for Object Detection*, arXiv v2, Fig. 2.
3. **Fig. 3 (p. 3).** A top-down and lateral block that merges the two paths by addition. Source: Lin et al. (2017), *Feature Pyramid Networks for Object Detection*, arXiv v2, Fig. 3.
4. **Fig. 4 (p. 8).** FPN mask proposals at the displayed levels $`P_3`$ through $`P_5`$, with canonical object sizes and the image regions covered by each mask. Source: Lin et al. (2017), *Feature Pyramid Networks for Object Detection*, arXiv v2, Fig. 4.

## Key innovation

FPN combines two decisions. The top-down path and lateral projections enrich each spatial scale, and the heads predict independently at those scales. The lateral path carries spatial detail from the corresponding bottom-up stage, while the top-down path brings stronger semantics from deeper stages to every level (§3). In Tables 1–2, removing either path lowers the overall metric in that experimental setting.

## Lineage

- **DeepMask and SharpMask, with no key recorded.** Appendix A says “Our FPN mask generation model inherits many of the ideas and motivations from DeepMask/SharpMask [27, 28]” and that the implementation “remains similar in spirit to DeepMask” (p. 9). It also takes over some of DeepMask's rules. Treating each sliding window as a crop allows the authors “to inherit definitions of positives/negatives from DeepMask”, and “As in DeepMask, we define the scale of a mask as the max of its width and height”. It states a contrast too: those models were trained on image crops and used a densely sampled image pyramid for inference, while the FPN model is trained fully convolutionally on a feature pyramid. References [27] and [28] are Pinheiro et al., *Learning to segment object candidates* (NIPS 2015, DeepMask) and *Learning to refine object segments* (ECCV 2016, SharpMask). The first two statements read as an origin and the adopted rules as a component. All of these statements concern the mask-proposal extension, not the FPN architecture itself. The owner ruled on 2026-12-20 that these statements give neither work a `lineage` key. The ground put to the owner, for all the works ruled this way together, was that each is cited as a part, a comparator, data, a class of methods or an evaluation design, and that where the paper takes over the work's parts the reading as a part wins. On this page's reading, the extension takes over definitions from DeepMask. SharpMask is named only together with DeepMask, and the sentences quoted take no separate part from it. The ruling decides only the sentences recorded for it (`_meta/decisions/0024` § Applied case, 2026-12-20 (second)).
- **RPN and Fast R-CNN, with no key recorded.** Section 4 says that the authors “make minimal modifications to the original systems of [29, 11] when adapting them to our feature pyramid”, and §4.1 says “We adapt RPN by replacing the single-scale feature map with our FPN” (p. 4). Reference [29] is [Faster R-CNN](src-faster-rcnn-2015.md), the paper's source for the RPN, and reference [11] is Girshick, *Fast R-CNN* (ICCV 2015). Here FPN is put into existing detectors, which are, on this page's reading, parts of the systems tested. By the same ruling these sentences give no key.
- **Shared attributions, with no key recorded.** Section 6 describes the mask extension as “following the DeepMask/SharpMask framework”, and says that the second mask head is motivated by the two scales per octave in the image pyramid of [27, 28]. Section 4.2 says the authors “adapt the assignment strategy of region-based detectors” as used on image pyramids in SPPnet and Fast R-CNN (refs. [15, 11]). That sentence names a class of detectors and cites two works, so it gives no key for either.
- **Related designs, with no key recorded.** Section 1 says “Similar architectures adopting top-down and skip connections are popular in recent research [28, 17, 8, 26]” (p. 2). Those designs aim at one high-level map of fine resolution on which predictions are made. FPN makes predictions independently on each level. The sentence places FPN among such designs and claims no derivation from any one of them.
- **Later use.** [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (used-by). Section 5.2.3 of v2 points to the Mask R-CNN work as a subsequent use of FPN. The linked journal article describes adding its instance mask branch to the FPN detector head.

## Connections

- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) — the experimental detector supplies an RPN and a second-stage RoI head. Sections 4.1–4.2 specify how the authors apply them across pyramid levels.
- [src-resnet-2015](src-resnet-2015.md) (uses) — supplies the bottom-up backbone stages used in the experiments.
- [src-u-net-2015](src-u-net-2015.md) (contrasts-with) — also uses upsampling and spatial skips. U-Net joins its two paths by concatenating feature maps, whereas FPN adds them element by element. U-Net's segmentation output is from its fine decoder map, whereas FPN attaches predictions across levels (§2 and Fig. 2).

## Common confusions

- **Image pyramid and feature pyramid.** An image pyramid consists of resized inputs. FPN processes one input scale to build internal maps at multiple spatial resolutions.
- **Feature pyramid and several anchor scales.** The original RPN in [Faster R-CNN](src-faster-rcnn-2015.md) covers object sizes with boxes of several scales on one feature map. FPN covers them with maps of several resolutions, each with one anchor scale.
- **FPN and the backbone.** On this page the backbone is the ResNet that computes the bottom-up maps. FPN adds layers between it and the detector's heads, and is not itself a detector. [Mask R-CNN](src-mask-rcnn-2020.md) calls the combination, for example ResNet-101-FPN, a backbone.
- **Pyramid-level assignment.** RPN uses box-to-anchor IoU matches and the anchors' predefined levels. Fast R-CNN routes an RoI by its size using Eq. (1). Appendix A has a separate mask scale rule based on the maximum side length.
- **Metrics and outputs.** Table 1 measures average recall of candidate boxes, Tables 2–5 measure average precision of class-specific detections, and Table 6 measures average recall of candidate masks. In Tables 2–5, AP@0.5 uses one IoU threshold, while COCO AP averages over several. The masks in Table 6 are class-agnostic proposals and differ from the classified instances in [Mask R-CNN](src-mask-rcnn-2020.md).

## Glossary terms

- **Bottom-up path** — stages of the backbone in the order they are computed.
- **Top-down path** — repeated upsampling from the coarsest, semantically strongest map toward finer resolutions.
- **Lateral connection** — same-resolution link from the bottom-up map into the top-down path. It applies a $`1\times1`$ convolution, and the result is added element-wise.
- **Anchor** — predefined box geometry used to assign labels and parameterize box regression.
- **RoI pooling** — extraction of a fixed-size feature grid from a proposed region.
- **Half-octave** — a step of $`\sqrt{2}`$ in linear scale.

## Quotes

- “We adapt RPN by replacing the single-scale feature map with our FPN.” (§4.1, p. 4)
- “to inherit definitions of positives/negatives from DeepMask.” (Appendix A, p. 9)

## Open Questions

- How much of the scale-specific gain transfers to settings with different object-size distributions and spatial label precision?
- When box proposal recall already improves at small scales, how much additional benefit comes from finer feature resolution in the second stage?
