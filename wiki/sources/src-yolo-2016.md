---
title: "You only look once: unified, real-time object detection (YOLO)"
type: source
tags: [CNN, CV, object-detection, real-time]
created: 2026-06-07
last_updated: 2026-12-27
status: cross-verified
sources: [redmon2016yolo]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-09
citation_key: redmon2016yolo
arxiv_id: "1506.02640"
year: 2016
category: cv
architecture_family: cnn
paradigm: supervised
key_innovation: "Reframes object detection as a single regression problem: one convolutional network maps the full image directly to an S×S×(B∗5+C) tensor of bounding boxes and class probabilities in a single evaluation — base YOLO runs at 45 fps (Fast YOLO 155 fps at more than twice the mAP of other real-time detectors)."
lineage: [erhan2014multibox, girshick2014rcnn, redmon2014multigrasp, szegedy2014googlenet]
task: object-detection
venue: "CVPR 2016, pp. 779–788 (external context, CVF Open Access-verified; the in-hand source is arXiv:1506.02640v5, 9 May 2016, which carries no venue stamp)"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# You Only Look Once: Unified, Real-Time Object Detection (2016)

## TL;DR

YOLO reframes object detection as a **single regression problem**: one convolutional network looks at the full image once and predicts all bounding boxes and class probabilities simultaneously (a 7×7×30 tensor on PASCAL VOC), instead of running a classifier over thousands of candidate regions. Base YOLO runs at 45 frames per second with 63.4 mAP on VOC 2007 (Fast YOLO: 155 fps at 52.7 mAP — more than twice the mAP of other real-time detectors), trading some localization precision (especially on small objects) for speed, fewer background false positives, and better generalization to new domains like artwork.

## 🎓 For the newcomer

- **Intuition** — Detectors before YOLO worked as *pipelines*: some component proposes candidate boxes, a classifier scores each one, and post-processing cleans up the result — every stage trained separately, and the whole thing slow. YOLO's trick: lay a coarse 7×7 grid over the image; make the grid cell that contains an object's *center* "responsible" for detecting it. A single convolutional network reads the **entire image once** and, in one forward pass, outputs for every grid cell: 2 candidate boxes (each with a confidence score) and one set of 20 class probabilities. Detection becomes one regression from pixels to a 7×7×30 number grid — so the whole model can be trained **end-to-end directly on detection performance**, and at test time "you only look once".
- **Prerequisites** — [convolution](../concepts/convolution.md) and convolutional networks ([GoogLeNet](src-googlenet-2014.md) inspired the backbone); object-detection as a task; intersection-over-union (IOU — this paper's all-caps spelling; the same measure is written "IoU" on the [Faster R-CNN](src-faster-rcnn-2015.md) page, each page preserving its paper's own notation) as the box-overlap measure; non-maximum-suppression (NMS); ImageNet pre-training then fine-tuning ([transfer-learning](../concepts/transfer-learning.md)); the two-stage alternative it competes with, [Faster R-CNN](src-faster-rcnn-2015.md).
- **Analogy** *(analogies, not identities)* — Two-stage detection resembles a **screening-then-diagnosis pathway** (see the [Faster R-CNN](src-faster-rcnn-2015.md) page's analogy); YOLO is like replacing the whole pathway with **one jointly-fitted multivariable prediction model** that reads the full patient record once and simultaneously outputs every diagnosis, its location, and a confidence — all components optimized against the single final endpoint (detection performance) rather than stage-wise surrogates. The speed-accuracy trade-off is like a **point-of-care rapid test vs a central-lab assay**: the rapid test is somewhat less precise (YOLO's localization errors), but it answers *in time to act* (45 fps), which is what driving or robotics demands. And YOLO's global view of the image is like judging each finding against the **full covariate profile** instead of in isolation: context suppresses false alarms — YOLO makes less than half the background errors of Fast R-CNN, which, in the paper's words, "can't see the larger context".
- **Why it mattered** — It showed that object detection could run in a single network evaluation at real-time rates with usable accuracy: "Fast YOLO is the fastest general-purpose object detector in the literature and YOLO pushes the state-of-the-art in real-time object detection." It crystallised the **one-stage** detection family (predict boxes directly, no separate proposal stage) as the alternative to the propose-then-classify cascade, and made detection deployable in latency-critical applications *(post-publication context — the 2016 source itself documents only the comparisons and demos described below)*.

## Background

Detection systems of the era "repurpose classifiers to perform detection": deformable parts models (DPM) slide a classifier over evenly spaced positions and scales; R-CNN and its variants generate region proposals, classify each proposed box, then post-process to refine boxes, eliminate duplicates, and rescore. "These complex pipelines are slow and hard to optimize because each individual component must be trained separately."

Fast and Faster R-CNN sped the R-CNN framework up by sharing computation and replacing Selective Search with neural proposals, but "both still fall short of real-time performance." Among research efforts to speed up DPM, "only 30Hz DPM [31] actually runs in real-time" (Sadeghi et al.). Other neural approaches remained pieces of pipelines (Deep MultiBox needs further image-patch classification; OverFeat optimizes for localization, not detection, and "cannot reason about global context"). YOLO's design lineage runs instead through MultiGrasp (Redmon & Angelova), whose grid regression predicted a single graspable region — YOLO generalizes the grid approach to multiple objects, classes, and full bounding boxes.

The paper claims three benefits of unification: (1) speed — no pipeline, one network evaluation; (2) global reasoning — YOLO "sees the entire image during training and test time so it implicitly encodes contextual information about classes as well as their appearance", making less than half the background errors of Fast R-CNN; (3) generalizable representations — trained on natural images and tested on artwork, YOLO outperforms DPM and R-CNN by a wide margin.

## Method

**Grid design.** The input image is divided into an $`S \times S`$ grid. "If the center of an object falls into a grid cell, that grid cell is responsible for detecting that object." Each grid cell predicts $`B`$ bounding boxes and confidence scores for those boxes, with confidence defined formally as $`\Pr(\text{Object}) * \text{IOU}^{\text{truth}}_{\text{pred}}`$ — zero if no object is in the cell, otherwise ideally equal to the IOU between the predicted box and the ground truth. Each bounding box consists of 5 predictions: $`x, y, w, h`$, and confidence; $`(x, y)`$ is the box center relative to the grid cell bounds, $`w, h`$ are relative to the whole image (all normalized to fall between 0 and 1). Each grid cell also predicts $`C`$ conditional class probabilities $`\Pr(\text{Class}_i|\text{Object})`$ — **one set per grid cell, regardless of the number of boxes** $`B`$. At test time,

```math
\Pr(\text{Class}_i|\text{Object}) * \Pr(\text{Object}) * \text{IOU}^{\text{truth}}_{\text{pred}} = \Pr(\text{Class}_i) * \text{IOU}^{\text{truth}}_{\text{pred}} \qquad (1)
```

gives class-specific confidence scores per box. Predictions are encoded as an $`S \times S \times (B * 5 + C)`$ tensor; for PASCAL VOC the paper uses $`S = 7`$, $`B = 2`$, $`C = 20`$, so the final prediction is a $`7 \times 7 \times 30`$ tensor.

**Network.** A convolutional network "inspired by the GoogLeNet model for image classification": 24 convolutional layers followed by 2 fully connected layers, but with $`1 \times 1`$ reduction layers followed by $`3 \times 3`$ convolutions (similar to Lin et al's Network in Network) instead of inception modules. **Fast YOLO** uses 9 convolutional layers instead of 24 (and fewer filters); all other training/testing parameters are identical.

**Training.** The first 20 convolutional layers (plus an average-pooling and a fully connected layer) are pretrained on the ImageNet 1000-class dataset for approximately a week, reaching 88% single-crop top-5 accuracy on the ImageNet 2012 validation set — "comparable to the GoogLeNet models in Caffe's Model Zoo". All training and inference uses the authors' Darknet framework. For detection, four convolutional layers and two fully connected layers with randomly initialized weights are added (citing Ren et al. that adding both conv and connected layers to pretrained networks can improve performance), and input resolution is raised from $`224 \times 224`$ to $`448 \times 448`$ because "[d]etection often requires fine-grained visual information". The final layer uses a linear activation; all other layers use the leaky rectified linear activation

```math
\phi(x) = \begin{cases} x, & \text{if } x > 0 \\ 0.1x, & \text{otherwise} \end{cases} \qquad (2)
```

**Loss.** Sum-squared error, chosen because "it is easy to optimize," with two corrections: (a) since many grid cells contain no object, plain SSE pushes confidences toward zero and can make training diverge early, so box-coordinate loss is up-weighted and no-object confidence loss down-weighted via $`\lambda_{\text{coord}} = 5`$ and $`\lambda_{\text{noobj}} = .5`$; (b) to partially reflect that "small deviations in large boxes matter less than in small boxes", the square root of width and height is predicted rather than the raw values. The full multi-part loss:

```math
\begin{aligned}
&\lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[ (x_i - \hat{x}_i)^2 + (y_i - \hat{y}_i)^2 \right] \\ 
&+ \lambda_{\text{coord}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left[ \left(\sqrt{w_i} - \sqrt{\hat{w}_i}\right)^2 + \left(\sqrt{h_i} - \sqrt{\hat{h}_i}\right)^2 \right] \\ 
&+ \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{obj}} \left(C_i - \hat{C}_i\right)^2 \\ 
&+ \lambda_{\text{noobj}} \sum_{i=0}^{S^2} \sum_{j=0}^{B} \mathbb{1}_{ij}^{\text{noobj}} \left(C_i - \hat{C}_i\right)^2 \\ 
&+ \sum_{i=0}^{S^2} \mathbb{1}_{i}^{\text{obj}} \sum_{c \,\in\, \text{classes}} \left(p_i(c) - \hat{p}_i(c)\right)^2
\end{aligned} \qquad (3)
```

where $`\mathbb{1}_{i}^{\text{obj}}`$ denotes if an object appears in cell $`i`$ and $`\mathbb{1}_{ij}^{\text{obj}}`$ denotes that the $`j`$th box predictor in cell $`i`$ is "responsible" for that prediction. Classification error is penalized only if an object is present in the cell; coordinate error only for the responsible predictor — the one with "the highest current IOU with the ground truth", which over training drives **specialization** between the $`B`$ predictors (each gets better at certain sizes, aspect ratios, or classes, improving overall recall).

**Schedule.** About 135 epochs on the PASCAL VOC 2007 and 2012 training and validation sets (when testing on 2012, VOC 2007 test data is also used for training). Batch size 64, momentum 0.9, decay 0.0005. Learning rate: slowly raised from $`10^{-3}`$ to $`10^{-2}`$ over the first epochs (starting high "often diverges due to unstable gradients"), then $`10^{-2}`$ for 75 epochs, $`10^{-3}`$ for 30 epochs, and $`10^{-4}`$ for 30 epochs. Overfitting countered by a dropout layer (rate = .5) after the first connected layer and data augmentation: random scaling and translations of up to 20% of the original image size, plus exposure and saturation adjustment by up to a factor of 1.5 in HSV space.

**Inference.** One network evaluation per test image; on PASCAL VOC the network predicts 98 bounding boxes per image. The grid enforces spatial diversity, but large objects or objects near multiple cell borders can be multiply detected; non-maximal suppression fixes these multiple detections — "While not critical to performance as it is for R-CNN or DPM, non-maximal suppression adds 2-3% in mAP."

**Limitations (the paper's own §2.4).** Each grid cell predicts only two boxes and can only have one class, limiting nearby objects — "[o]ur model struggles with small objects that appear in groups, such as flocks of birds." It struggles to generalize to objects in new or unusual aspect ratios or configurations; features are relatively coarse after multiple downsamplings; and the loss treats errors identically in small and large boxes, although "[a] small error in a large box is generally benign but a small error in a small box has a much greater effect on IOU." "Our main source of error is incorrect localizations."

## Results

All numbers verbatim from the source (transcribed from the visual PDF renders).

**Real-time systems on PASCAL VOC 2007 (Table 1):**

| Real-Time Detectors | Train | mAP | FPS |
|---|---|---|---|
| 100Hz DPM | 2007 | 16.0 | 100 |
| 30Hz DPM | 2007 | 26.1 | 30 |
| **Fast YOLO** | 2007+2012 | 52.7 | **155** |
| **YOLO** | 2007+2012 | **63.4** | 45 |
| *Less Than Real-Time* | | | |
| Fastest DPM | 2007 | 30.4 | 15 |
| R-CNN Minus R | 2007 | 53.5 | 6 |
| Fast R-CNN | 2007+2012 | 70.0 | 0.5 |
| Faster R-CNN VGG-16 | 2007+2012 | 73.2 | 7 |
| Faster R-CNN ZF | 2007+2012 | 62.1 | 18 |
| YOLO VGG-16 | 2007+2012 | 66.4 | 21 |

Fast YOLO "is the fastest object detection method on PASCAL; as far as we know, it is the fastest extant object detector" — with 52.7% mAP, "more than twice as accurate as prior work on real-time detection." YOLO pushes mAP to 63.4% while staying real-time; the base network runs at 45 fps "with no batch processing on a Titan X GPU", i.e., streaming video with "less than 25 milliseconds of latency." A VGG-16 version of YOLO is more accurate (66.4) but slower than real-time (21 fps). *(The Faster R-CNN frame rates in Table 1 are the YOLO authors' own measurements — "In our tests, their most accurate model achieves 7 fps while a smaller, less accurate one runs at 18 fps"; the Faster R-CNN paper's own timing table reports 5/17 fps — see [src-faster-rcnn-2015](src-faster-rcnn-2015.md). Both Faster R-CNN rows of Table 1 carry the citation [28], the Faster R-CNN paper; the "In our tests" sentence covers only the frame rates, and this page makes no claim about who produced those rows' mAP values.)*

**VOC 2007 error analysis (Figure 4; methodology of Hoiem et al.).** For each category, the top N predictions (N = # objects in that category) are classified as: Correct (correct class, IOU > .5); Localization (correct class, .1 < IOU < .5); Similar (class similar, IOU > .1); Other (class wrong, IOU > .1); Background (IOU < .1 for any object). Averaged across all 20 classes:

| Error type | Fast R-CNN | YOLO |
|---|---|---|
| Correct | 71.6% | 65.5% |
| Localization | 8.6% | 19.0% |
| Similar | 4.3% | 6.75% |
| Other | 1.9% | 4.0% |
| Background | 13.6% | 4.75% |

"Localization errors account for more of YOLO's errors than all other sources combined." Conversely, 13.6% of Fast R-CNN's top detections are background false positives — "Fast R-CNN is almost 3x more likely to predict background detections than YOLO."

**Combining Fast R-CNN and YOLO (Table 2, VOC 2007 test).** Using YOLO to rescore Fast R-CNN's boxes (boost when YOLO predicts a similar box, based on YOLO's probability and the overlap): the best Fast R-CNN (71.8 mAP) gains 3.2 to **75.0 mAP**. Combining Fast R-CNN with other Fast R-CNN versions yields only .3-.6 gains — so the boost "is not simply a byproduct of model ensembling"; rather, the paper says, it comes "precisely because YOLO makes different kinds of mistakes at test time". The combination does not benefit from YOLO's speed (models run separately), though YOLO adds no significant time on top of Fast R-CNN.

| Model | mAP | Combined | Gain |
|---|---|---|---|
| Fast R-CNN | 71.8 | - | - |
| Fast R-CNN (2007 data) | 66.9 | 72.4 | .6 |
| Fast R-CNN (VGG-M) | 59.2 | 72.4 | .6 |
| Fast R-CNN (CaffeNet) | 57.1 | 72.1 | .3 |
| YOLO | 63.4 | **75.0** | **3.2** |

**VOC 2012 (Table 3, comp4 public leaderboard as of November 6th, 2015).** YOLO scores **57.9% mAP** — "lower than the current state of the art, closer to the original R-CNN using VGG-16"; it "struggles with small objects compared to its closest competitors" (8-10% below R-CNN or Feature Edit on `bottle`, `sheep`, `tv/monitor`, but higher on categories like `cat` and `train`). Selected leaderboard rows (mAP): MR_CNN_MORE_DATA 73.9; HyperNet_VGG 71.4; **Fast R-CNN + YOLO 70.7** (the fourth-highest scoring method — a 2.3% boost over Fast R-CNN's 68.4, "boosting it 5 spots up on the public leaderboard"); Faster R-CNN 70.4; Fast R-CNN 68.4; R-CNN VGG BB 62.4; **YOLO 57.9** ("the only real-time detector" on the board); R-CNN 49.6.

**Generalizability: person detection in artwork (Figure 5).** Models trained on natural images (VOC 2012 for Picasso; VOC 2010 for People-Art), tested on artwork:

| Method | VOC 2007 AP | Picasso AP | Picasso best F₁ | People-Art AP |
|---|---|---|---|---|
| YOLO | 59.2 | 53.3 | 0.590 | 45 |
| R-CNN | 54.2 | 10.4 | 0.226 | 26 |
| DPM | 43.2 | 37.8 | 0.458 | 32 |
| Poselets | 36.5 | 17.8 | 0.271 | |
| D&T | - | 1.9 | 0.051 | |

R-CNN "drops off considerably when applied to artwork" (its Selective Search proposals are tuned for natural images, and its classifier "only sees small regions"); DPM holds its AP but starts low; YOLO degrades least — "[a]rtwork and natural images are very different on a pixel level but they are similar in terms of the size and shape of objects".

**Real-time demo (§5).** Connected to a webcam, YOLO maintains real-time performance including image-fetch and display time, functioning "like a tracking system, detecting objects as they move around and change in appearance."

## Figures

> Figure images extracted **2026-06-07** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-yolo-2016/manifest.json`. All 10 PDF pages were read as visual renders at ingest. The manifest's idx-4 file `fig-05-page-8.png` is a **combined capture of PDF p. 8**: it contains BOTH Figure 5 (Picasso PR curves + quantitative table, caption included) and Figure 6's qualitative image grid in one image — the manifest labels it "Figure 6" only (v0.1 wrapper limitation; the manifest is extractor ground-truth and is not hand-edited, so the discrepancy is documented here instead — established at the R6 audit round). Figure 5's quantitative table is also transcribed in `## Results` above. Docling additionally detected 4 tables (not copied into the manifest; v0.1 limitation).

- **Figure 1 — The YOLO Detection System.** "Processing images with YOLO is simple and straightforward. Our system (1) resizes the input image to 448 × 448, (2) runs a single convolutional network on the image, and (3) thresholds the resulting detections by the model's confidence."
  ![Figure 1 — the three-step YOLO detection system](../figures/src-yolo-2016/fig-01-page-1.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — The Model.** "Our system models detection as a regression problem. It divides the image into an S × S grid and for each grid cell predicts B bounding boxes, confidence for those boxes, and C class probabilities. These predictions are encoded as an S × S × (B ∗ 5 + C) tensor."
  ![Figure 2 — the S×S grid, box+confidence predictions, class probability map, final detections](../figures/src-yolo-2016/fig-02-page-2.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — The Architecture.** "Our detection network has 24 convolutional layers followed by 2 fully connected layers. Alternating 1 × 1 convolutional layers reduce the features space from preceding layers. We pretrain the convolutional layers on the ImageNet classification task at half the resolution (224 × 224 input image) and then double the resolution for detection."
  ![Figure 3 — 24 conv layers + 2 FC layers ending in the 7×7×30 output tensor](../figures/src-yolo-2016/fig-03-page-3.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — Error Analysis: Fast R-CNN vs. YOLO.** "These charts show the percentage of localization and background errors in the top N detections for various categories (N = # objects in that category)." Pie charts; values transcribed in `## Results`.
  ![Figure 4 — error-type pie charts for Fast R-CNN vs YOLO](../figures/src-yolo-2016/fig-04-page-6.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — Generalization results.** Caption verbatim from the p. 8 render: "Figure 5: Generalization results on Picasso and People-Art datasets." — panel "(a) Picasso Dataset precision-recall curves."; panel "(b) Quantitative results on the VOC 2007, Picasso, and People-Art Datasets. The Picasso Dataset evaluates on both AP and best F₁ score." The quantitative table is transcribed in `## Results`; the figure occupies the upper portion of the combined p. 8 capture below.
  ![Figure 5 — Picasso PR curves and VOC/Picasso/People-Art quantitative table (upper portion of the combined capture)](../figures/src-yolo-2016/fig-05-page-8.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — Qualitative Results.** "YOLO running on sample artwork and natural images from the internet. It is mostly accurate although it does think one person is an airplane." (Lower portion of the same combined p. 8 capture, file `fig-05-page-8.png` — the extractor's sequential file naming.)
  ![Figure 6 — qualitative detections on artwork and internet images (lower portion of the combined capture)](../figures/src-yolo-2016/fig-05-page-8.png)
  *Source: Redmon et al. (2016), "You Only Look Once: Unified, Real-Time Object Detection", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation

1. **Detection as a single regression** — the pipeline (proposals → classification → post-processing) is replaced by one network mapping pixels directly to a $`7 \times 7 \times 30`$ tensor of boxes and class probabilities, trained end-to-end on a loss that "directly corresponds to detection performance and the entire model is trained jointly." The grid-cell responsibility scheme (an object's center cell detects it) is what makes one-shot, full-image prediction tractable.
2. **Real-time general-purpose detection** — 45 fps (base) / 155 fps (Fast YOLO) with 63.4 / 52.7 mAP on VOC 2007: more than twice the mAP of prior real-time work, while the global full-image view cuts background false positives to about a third of Fast R-CNN's and generalizes better to non-natural domains (artwork).

## Lineage

**Grew out of**

- Erhan, 2014, Scalable object detection using deep neural networks (MultiBox) (`erhan2014multibox`; method; no page here). For: YOLO, a detector that treats detection as one regression from the full image to boxes and class probabilities. Kept: A convolutional network predicts directly where the boxes around objects lie. Changed: The network also names the object in each box, so that it is a complete detector and not one step of a longer procedure. “Both YOLO and MultiBox use a convolutional network to predict bounding boxes in an image but YOLO is a complete detection system.” (PDF p. 5)
- Girshick, 2014, Rich feature hierarchies for object detection (R-CNN) (`girshick2014rcnn`; method; no page here). For: YOLO, a detector that treats detection as one regression from the full image to boxes and class probabilities. Kept: Boxes that may hold an object are proposed and then scored with features from a convolutional network. Changed: Proposing and scoring are joined in one network that is trained as a whole, instead of separate parts one after the other. “YOLO shares some similarities with R-CNN. Each grid cell proposes potential bounding boxes and scores those boxes using convolutional features.” (PDF p. 5)
- Redmon, 2014, Real-time grasp detection using convolutional neural networks (MultiGrasp) (`redmon2014multigrasp`; method; no page here). For: YOLO, a detector that treats detection as one regression from the full image to boxes and class probabilities. Kept: The grid approach to prediction by regression. Changed: From one graspable region in an image with one object to boxes and class probabilities for many objects of many classes. “Our work is similar in design to work on grasp detection by Redmon et al \[27\]. Our grid approach to bounding box prediction is based on the MultiGrasp system for regression to grasps.” (PDF p. 5)
- [GoogLeNet](src-googlenet-2014.md) (`szegedy2014googlenet`; method). For: YOLO, a detector that treats detection as one regression from the full image to boxes and class probabilities. Kept: The design of an image classification network, taken as the example for the detection network. Changed: The inception modules are replaced by 1 × 1 reduction layers followed by 3 × 3 convolutional layers. “Our network architecture is inspired by the GoogLeNet model for image classification \[34\].” (PDF p. 2)

**Source not named**

- Training objective of YOLO (the multi-part sum-squared error loss): no source named.

## Connections

- [src-googlenet-2014](src-googlenet-2014.md) (builds-on) GoogLeNet: The network of YOLO is inspired by GoogLeNet, a network for classifying images; the inception modules of GoogLeNet are replaced by a simpler sequence of small convolutional layers.
- [src-vggnet-2014](src-vggnet-2014.md) (uses) VGGNet: Besides their own network, the authors also train YOLO on the VGG-16 network. That version is more accurate but slower, so the rest of the paper keeps to the faster networks.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (compares-with) Faster R-CNN: YOLO predicts boxes and object classes in one pass, while Faster R-CNN first proposes boxes. In the paper’s test, YOLO ran faster and the VGG-16 version of Faster R-CNN scored higher on detection.
- [convolution](../concepts/convolution.md) (applies) Convolution: YOLO is one convolutional network: its first, convolutional layers draw features from the image, and fully connected layers turn these into boxes and class probabilities.
- object-detection (applies) Object detection: YOLO is a method for object detection: from one look at an image, a single network predicts boxes around the objects and says to which class each belongs.
- [dropout](../concepts/dropout.md) (related) Dropout: YOLO uses dropout after its first fully connected layer, together with altered copies of the training images, to avoid fitting the training data too closely.
- intersection-over-union (related) Intersection over union: YOLO gives each predicted box a confidence score that should equal its overlap with the true box, measured as intersection over union. The same measure decides which predictor is responsible for an object.
- non-maximum-suppression (related) Non-maximum suppression: YOLO can use non-maximum suppression to remove repeated detections, which improves its results somewhat; the paper says that this step is less critical for YOLO than for R-CNN or DPM.
- [transfer-learning](../concepts/transfer-learning.md) (related) Transfer learning: The convolutional layers of YOLO are first trained to classify the images of ImageNet. The network is then converted to a detector by adding new layers.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that sets itself beside this work.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that sets itself beside this work.

## Common confusions

- **One-stage vs two-stage** — YOLO predicts boxes and classes *directly* in one network evaluation; Faster R-CNN first proposes class-agnostic regions, then classifies each. The YOLO paper frames every prior system as a pipeline ("[i]nstead of trying to optimize individual components of a large detection pipeline, YOLO throws out the pipeline entirely and is fast by design").
- **YOLO's B box predictors are not anchor boxes** — each grid cell's two predictors regress box coordinates directly from the image; there are no fixed reference shapes. Contrast [src-faster-rcnn-2015](src-faster-rcnn-2015.md)'s 9 anchors per position (predictions are offsets *relative to* fixed reference boxes). *(Later YOLO versions adopted anchor-style priors — post-publication context, not in this source.)*
- **Confidence vs class probability vs class-specific confidence** — three distinct quantities: box **confidence** $`= \Pr(\text{Object}) * \text{IOU}^{\text{truth}}_{\text{pred}}`$ (per box); **conditional class probabilities** $`\Pr(\text{Class}_i|\text{Object})`$ (one set per *cell*, not per box); their product (Eq. 1) gives the **class-specific confidence score** used at test time.
- **Fast YOLO vs Fast R-CNN** — similar names, opposite families: Fast YOLO is the 9-layer speed variant of one-stage YOLO (155 fps); Fast R-CNN is a two-stage R-CNN variant (0.5 fps end-to-end, since it still waits on Selective Search proposals).
- **"[R]eal-time" has a definition here** — the paper counts a detector as real-time at "30 frames per second or better"; "Less Than Real-Time" systems (including Faster R-CNN at 7-18 fps) are tabulated separately.
- **YOLO = this paper (v1)** — later YOLO versions (v2, v3, …) are different papers with substantially different designs *(post-publication context)*; claims on this page describe only the 2016 original.
- **"Unified" is not a family label** — this paper's "unified" means the separate parts of a detection pipeline merged into one network trained as a whole: "We unify the separate components of object detection into a single neural network" (§2), and "the entire model is trained jointly" on a loss that "directly corresponds to detection performance" (§6). Having no proposal stage is not enough: OverFeat "efficiently performs sliding window detection but it is still a disjoint system" (§3). The [Faster R-CNN](src-faster-rcnn-2015.md) paper also calls its system "a single, unified network for object detection", but there "unified" means a two-stage proposal network and detector that *share features*, still proposing regions first. Read the word by its paper, not as a synonym for one-stage.

## Glossary terms

- **Grid cell responsibility** — the cell containing an object's center is the one responsible for detecting it; within the cell, the box predictor with highest current IOU to the ground truth is "responsible".
- **Confidence score** — $`\Pr(\text{Object}) * \text{IOU}^{\text{truth}}_{\text{pred}}`$: how sure the model is that a box contains *some* object and how accurate it thinks the box is.
- **Conditional class probability** — $`\Pr(\text{Class}_i|\text{Object})`$: per-cell class distribution given that an object is present.
- **Class-specific confidence score** — the Eq. 1 product used at test time; "encode[s] both the probability of that class appearing in the box and how well the predicted box fits the object."
- **One-stage detection** — the broader family label: predicting boxes and classes in a single network evaluation, with no separate proposal stage; [Faster R-CNN](src-faster-rcnn-2015.md) applies it to OverFeat too. Not a synonym for this paper's stronger term **unified detection** ("We unify the separate components of object detection into a single neural network", §2), which also requires one jointly trained network (see Common confusions).
- **Non-maximal suppression (NMS)** — de-duplication of multiple detections of one object; adds 2-3% mAP here.
- **Darknet** — the authors' C framework used for all training and inference.
- **Leaky ReLU** — the $`\phi(x) = x`$ if $`x>0`$, else $`0.1x`$ activation used in all but the final layer.
- **Sum-squared error loss** — the paper's optimization target, patched by $`\lambda_{\text{coord}}=5`$, $`\lambda_{\text{noobj}}=.5`$, and √-width/height to approximate detection performance.

## Quotes

- "We reframe object detection as a single regression problem, straight from image pixels to bounding box coordinates and class probabilities." — p. 1, §1
- "Using our system, you only look once (YOLO) at an image to predict what objects are present and where they are." — p. 1, §1
- "Compared to state-of-the-art detection systems, YOLO makes more localization errors but is less likely to predict false positives on background." — p. 1, Abstract
- "Our main source of error is incorrect localizations." — p. 4, §2.4
- "Fast YOLO is the fastest general-purpose object detector in the literature and YOLO pushes the state-of-the-art in real-time object detection." — p. 8, §6
- "It is mostly accurate although it does think one person is an airplane." — p. 8, Figure 6 caption

## Open Questions

- The two-stage gap: YOLO gives up ~10 mAP against Faster R-CNN VGG-16 for ~6× speed — how much of that gap did later one-stage detectors close, and by which mechanisms (anchors? multi-scale features)? *(Reciprocal of the open question on [src-faster-rcnn-2015](src-faster-rcnn-2015.md).)*
- The loss is an admitted surrogate ("does not perfectly align with our goal of maximizing average precision") — what would a loss that *directly* optimizes mAP look like?
- The grid's spatial constraint (2 boxes, 1 class per cell; 98 boxes total) caps dense scenes — how do later designs detect "flocks of birds" while staying single-stage?
- $`\lambda_{\text{coord}} = 5`$ and $`\lambda_{\text{noobj}} = .5`$ are stated without ablation — how sensitive is training stability/accuracy to them?
- Pretraining at 224×224 then detecting at 448×448: how much does this resolution jump cost, and would pretraining at full resolution help?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-yolo-2016-reverify.md`). All numbers (Table 1/2/3, Fig 4 error analysis, Fig 5 generalizability, loss Eq 3), metadata, figures, and prose re-verified clean. The 6-`## Figures`-blocks-vs-5-manifest-figs item was re-confirmed as the documented benign p.8 combined-capture disposition (not re-flagged). 3 qualifier-fidelity fixes applied (each verified against the extract): (1) §2.2 — "most grid cells contain no object" → "many grid cells…" (source: "many grid cells do not contain any object"; "most" overstated a majority); (2) §2.2 schedule — "starting high diverges" → "starting high often diverges" (restored the source's "often" modal: "our model often diverges due to unstable gradients") and moved the quote boundary to include "often diverges"; (3) §2.4 Limitations — "new or unusual aspect ratios" → "…aspect ratios or configurations" (restored the dropped second failure mode "or configurations"). Status stays `ai-verified`; the four AI-audit fields preserved (qualifier-force restoration, no numeric change).

</details>

