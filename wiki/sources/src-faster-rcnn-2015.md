---
title: "Faster R-CNN: towards real-time object detection with region proposal networks"
type: source
tags: [CNN, CV, object-detection, anchors]
created: 2026-06-07
last_updated: 2026-12-28
status: cross-verified
sources: [ren2015fasterrcnn]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
citation_key: ren2015fasterrcnn
arxiv_id: "1506.01497"
year: 2015
category: cv
architecture_family: cnn
paradigm: supervised
key_innovation: "The Region Proposal Network (RPN): a fully convolutional network that shares the detector's convolutional features and predicts object proposals from multi-scale anchor boxes, making region proposals nearly cost-free (~10 ms/image)."
lineage: [girshick2015fastrcnn, long2015fcn]
task: object-detection
venue: "NIPS 2015 (conference version, the paper's own ref [10]); this page's source is arXiv:1506.01497v3, the extended tech report (Jan 2016)"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks (2015)

## TL;DR

Faster R-CNN replaces the slow, hand-engineered region-proposal step of prior detection pipelines (Selective Search: ~2 s per image on a CPU) with a **Region Proposal Network (RPN)** that shares convolutional features with the Fast R-CNN detector, so proposing "where to look" costs roughly 10 ms per image. The unified network reaches state-of-the-art detection accuracy **at publication** on PASCAL VOC 2007/2012 and MS COCO using only 300 proposals per image, at 5 fps with **VGG-16** *including all steps* — the configuration the Abstract attaches that accuracy claim to. The ZF net runs at 17 fps (Table 5), a speed the paper reports without extending the state-of-the-art claim to it.

## 🎓 For the newcomer

- **Intuition** — The leading object detectors of this era worked in two stages: first, some program suggests a few thousand candidate boxes ("region proposals" — *maybe there's an object here*); second, a neural network classifies each candidate. By 2015 the second stage had become fast (Fast R-CNN shares one convolutional pass across all candidates), which exposed the first stage as the bottleneck: Selective Search, a hand-engineered CPU algorithm, took ~2 seconds per image. The key trick of this paper: the detector's own convolutional feature map already contains the information needed to propose regions — so slide a tiny network over that *same* feature map and, at every position, ask "is there an object near here?" against a small set of **anchor boxes** (9 standard box shapes: 3 sizes × 3 aspect ratios). Because the expensive features are computed once and shared, proposals become nearly free, and the whole system becomes one network.
- **Prerequisites** — [convolution](../concepts/convolution.md) and convolutional feature maps; receptive-field; the pre-training/fine-tuning idea ([transfer-learning](../concepts/transfer-learning.md), ImageNet initialisation); the backbone networks [VGGNet](src-vggnet-2014.md) (VGG-16) and the smaller Zeiler–Fergus (ZF) net; intersection-over-union (IoU) as the box-overlap measure; non-maximum-suppression (NMS).
- **Analogy** *(an analogy, not an identity)* — Two-stage detection resembles a **screening-then-diagnosis** pipeline in epidemiology: a cheap, high-sensitivity screening test flags ~300 "suspicious" regions (the RPN's proposals, each with an objectness score), and a more careful diagnostic work-up (the Fast R-CNN head) classifies each flagged region precisely. Earlier pipelines effectively outsourced the screening to a slow external clinic (Selective Search on a CPU); Faster R-CNN's move is to run the screening **in the same lab on the same specimens** already collected for diagnosis (the shared convolutional features), so screening adds almost no cost. The anchors are like a fixed panel of standardised case definitions (small/medium/large × tall/square/wide) applied identically at every location — the network only has to learn how much each standard definition must be adjusted (regressed) to fit the actual case.
- **Why it mattered** — It replaced the hand-engineered proposal step, usually run on the CPU, with a learned network, and in the paper's own words it "enables a unified, deep-learning-based object detection system to run at near real-time frame rates" (note: the full system is trained by the pragmatic 4-step *alternating* procedure — it is the RPN component that is trained end-to-end). It became one of the most widely used detection systems, its **anchor** mechanism became a standard vocabulary item of object detection, and the **two-stage** (propose-then-classify) paradigm it crystallised dominated detection benchmarks for years *(post-publication context — the 2015 source itself documents only the adoptions on its p. 2 and the 2015 competition results)*. In the ILSVRC and COCO 2015 competitions, Faster R-CNN and the RPN were the basis of several 1st-place entries — in the source's words, "Faster R-CNN and RPN are the basis of several 1st-place entries" in the tracks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation (p.2) — with the 101-layer [ResNet](src-resnet-2015.md) in place of VGG-16.

## Background

Region-based CNN detectors drove the 2014–2015 advances in object detection: R-CNN classifies externally-supplied region proposals ("R-CNN mainly plays as a classifier, and it does not predict object bounds (except for refining by bounding box regression)"), and SPPnet and Fast R-CNN cut its cost by sharing convolutions across proposals. With Fast R-CNN achieving near real-time rates using very deep networks *when ignoring the time spent on region proposals*, proposals became "the test-time computational bottleneck in state-of-the-art detection systems."

The proposal methods themselves were hand-engineered and CPU-bound: Selective Search, "one of the most popular methods," runs at ~2 seconds per image in a CPU implementation; EdgeBoxes, then "the best tradeoff between proposal quality and speed," at 0.2 seconds per image — still as expensive as the entire downstream detection network. The paper concedes that the region-based detectors run on GPUs and the proposal methods on the CPU, "making such runtime comparisons inequitable", and that re-implementing proposals for the GPU "may be an effective engineering solution", but one that "ignores the down-stream detection network and therefore misses important opportunities for sharing computation."

Among deep alternatives, OverFeat is a *one-stage, class-specific* sliding-window pipeline, and MultiBox generates proposals from a network whose k-means-derived 800 anchors are *not* translation invariant and whose proposal and detection networks do not share features. The concurrent DeepMask method learns segmentation proposals. Against this backdrop, the paper proposes "an algorithmic change": computing the proposals with a deep convolutional network that shares its layers with the detector, so that they become "nearly cost-free given the detection network's computation."

## Method

**Architecture.** Faster R-CNN is "a single, unified network for object detection" composed of two modules: (1) the **Region Proposal Network (RPN)**, a deep fully convolutional network that proposes regions, and (2) the **Fast R-CNN detector** that uses them. "Using the recently popular terminology of neural networks with 'attention' [31] mechanisms, the RPN module tells the Fast R-CNN module where to look." Both modules share a common set of convolutional layers — the paper investigates the Zeiler–Fergus (ZF) model (5 shareable conv layers) and VGG-16 (13 shareable conv layers).

**RPN.** A small network slides over the last shared convolutional feature map. Each $`n \times n`$ spatial window ($`n = 3`$; effective receptive field 171 px for ZF, 228 px for VGG) is mapped to a lower-dimensional feature (256-d for ZF, 512-d for VGG, with ReLU following), fed into two sibling fully-connected layers implemented as $`1 \times 1`$ convolutions: a box-regression layer (*reg*, $`4k`$ outputs) and a box-classification layer (*cls*, $`2k`$ scores from a two-class softmax; logistic regression with $`k`$ outputs is noted as an alternative).

**Anchors.** At each sliding position the RPN predicts $`k`$ proposals *relative to* $`k`$ reference boxes — the **anchors** — each centred at the window and associated with a scale and aspect ratio. The default uses 3 scales (box areas $`128^2`$, $`256^2`$, $`512^2`$ pixels) × 3 aspect ratios (1:1, 1:2, 2:1), so $`k = 9`$; for a convolutional feature map of size $`W \times H`$ (typically ~2,400) there are $`WHk`$ anchors. Two properties the paper emphasises:

- **Translation invariance** — translate an object and the same function predicts the translated proposal, up to the network's total stride (footnote 5; 16 pixels here), unlike MultiBox's k-means anchors. This also shrinks the model: the output layer has $`2.8 \times 10^4`$ parameters ($`512 \times (4+2) \times 9`$ for VGG-16) versus MultiBox's $`6.1 \times 10^6`$ ($`1536 \times (4+1) \times 800`$, GoogLeNet-based) — two orders of magnitude fewer (with the feature projection layers counted, one order of magnitude: $`2.4 \times 10^6`$ vs $`27 \times 10^6`$).
- **A pyramid of anchors** — instead of pyramids of images (resize and re-run) or pyramids of filters (multiple filter shapes), multi-scale prediction comes from the regression references themselves: single-scale images, single-scale feature maps, single-size sliding filters.

**Training labels and loss.** Each anchor gets a binary objectness label. Positive: (i) the anchor(s) with the highest IoU with a ground-truth box, *or* (ii) an anchor with IoU > 0.7 with any ground-truth box (condition (i) is kept because "in some rare cases the second condition may find no positive sample"). Negative: an anchor that is not positive and has IoU < 0.3 with all ground-truth boxes. Anchors that are neither do not contribute. The loss for an image follows Fast R-CNN's multi-task loss:

```math
L(\{p_i\},\{t_i\}) = \frac{1}{N_{cls}}\sum_i L_{cls}(p_i, p_i^*) \;+\; \lambda \frac{1}{N_{reg}}\sum_i p_i^* L_{reg}(t_i, t_i^*) \qquad (1)
```

where $`i`$ indexes anchors in a mini-batch, $`p_i`$ is the predicted object probability, $`p_i^*`$ the ground-truth label (1 positive / 0 negative), $`L_{cls}`$ is log loss over two classes, $`L_{reg}(t_i, t_i^*) = R(t_i - t_i^*)`$ with $`R`$ the smooth $`L_1`$ robust loss, and the term $`p_i^* L_{reg}`$ activates regression only for positive anchors. $`N_{cls} = 256`$ (the mini-batch size, counted in anchors), $`N_{reg} \sim 2{,}400`$ (anchor locations), and $`\lambda = 10`$ by default so both terms are "roughly equally weighted" (results are insensitive to $`\lambda`$ across two orders of magnitude — Table 9 — and the paper notes this normalisation "is not required and could be simplified"). Box regression adopts the parameterisation of R-CNN

```math
t_x = (x - x_a)/w_a,\quad t_y = (y - y_a)/h_a,\quad t_w = \log(w/w_a),\quad t_h = \log(h/h_a) \qquad (2)
```

(and likewise $`t^*`$ from the ground-truth box), where $`x, y, w, h`$ are the box centre and dimensions, with subscript $`a`$ for the anchor. Unlike prior RoI-based (Region of Interest) regression on arbitrarily-sized pooled features with shared weights, here the features are of fixed spatial size ($`3 \times 3`$) and $`k`$ separate regressors — one per scale/aspect-ratio — do *not* share weights.

**Training the RPN.** End-to-end by backpropagation and SGD with the "image-centric" sampling of Fast R-CNN: each mini-batch comes from a single image, sampling 256 anchors with a positive:negative ratio of up to 1:1 (padded with negatives if fewer than 128 positives). New layers are initialised from a zero-mean Gaussian (std 0.01); shared layers from an ImageNet-pretrained model — all ZF layers are tuned, and conv3_1-and-up for VGG to conserve memory. Learning rate 0.001 for 60k mini-batches then 0.0001 for the next 20k (PASCAL VOC); momentum 0.9; weight decay 0.0005; implemented in Caffe.

**Sharing features — 4-step alternating training.** Three options are discussed: (i) *alternating training* (used in all experiments); (ii) *approximate joint training* (merged network; ignores the derivative w.r.t. proposal coordinates; "produces close results, yet reduces the training time by about 25-50%"; included in the released Python code); (iii) *non-approximate joint training*, which would need an RoI pooling layer differentiable w.r.t. box coordinates (an "RoI warping" layer), beyond the paper's scope. The pragmatic 4-step algorithm: **1)** train the RPN (ImageNet-initialised, fine-tuned end-to-end); **2)** train a *separate* Fast R-CNN detector on step-1 proposals (also ImageNet-initialised — no sharing yet); **3)** re-initialise RPN training from the detector network, **fix the shared conv layers**, fine-tune only the RPN-specific layers — now they share; **4)** keeping the shared layers fixed, fine-tune only the Fast R-CNN-specific layers.

**Implementation.** Single-scale training/testing with the image's shorter side $`s = 600`$ px; total stride at the last conv layer is 16 px for both ZF and VGG. The paper names two choices that might raise accuracy: an image pyramid, which it rejects as a poor trade of speed for accuracy, and a smaller stride. The anchor hyper-parameters "are *not* carefully chosen for a particular dataset". Predictions larger than the underlying receptive field are allowed ("one may still roughly infer the extent of an object if only the middle of the object is visible"). Cross-image-boundary anchors are ignored during training; if they are kept, "training does not converge." For a typical $`1000 \times 600`$ image there are roughly 20000 ($`\approx 60 \times 40 \times 9`$) anchors, ~6000 per image after ignoring cross-boundary ones (at test time, cross-boundary proposal boxes are clipped to the image). Proposals are de-duplicated with NMS on the *cls* scores at IoU threshold 0.7, leaving ~2000 per image; training uses 2000 RPN proposals, while test-time evaluates fewer (e.g., the top 300).

**Learned proposal sizes (Table 1, ZF net, $`s=600`$)** — each anchor learns to produce proposals of a characteristic average size:

| anchor | 128², 2:1 | 128², 1:1 | 128², 1:2 | 256², 2:1 | 256², 1:1 | 256², 1:2 | 512², 2:1 | 512², 1:1 | 512², 1:2 |
|---|---|---|---|---|---|---|---|---|---|
| proposal | 188×111 | 113×114 | 70×92 | 416×229 | 261×284 | 174×332 | 768×437 | 499×501 | 355×715 |

## Results

All detection numbers are mean Average Precision (mAP, %); PASCAL VOC uses mAP@0.5.

**PASCAL VOC 2007 test, Fast R-CNN + ZF detector, trained on VOC 2007 trainval (Table 2)** — proposals compared at train/test time:

| train-time proposals | test-time proposals | # test proposals | mAP (%) |
|---|---|---|---|
| SS (2000) | SS | 2000 | 58.7 |
| EB (2000) | EB | 2000 | 58.6 |
| RPN+ZF, shared (2000) | RPN+ZF, shared | 300 | **59.9** |

Ablations (same table): unshared RPN+ZF (300) → 58.7; an SS-trained detector tested on RPN proposals: 100 → 55.1, 300 → 56.8, 1000 → 56.3, 6000 without NMS → 55.2; removing *cls* (random-N sampling) → 44.6 (N=100) / 51.4 (N=300) / 55.8 (N=1000); removing *reg* (proposals = raw anchors) → 52.1 (300) / 51.3 (1000); RPN proposals from VGG fed to the ZF detector → 59.2. The paper reads these as: NMS does not harm accuracy; the *cls* scores account for the accuracy of the top-ranked proposals; the high-quality proposals are, the paper suggests, mainly due to the regressed box bounds, and the multi-scale anchors alone are not sufficient.

**PASCAL VOC 2007 test, VGG-16 (Table 3):** SS (07) → 66.9† (†as reported in Fast R-CNN; 68.1 using this paper's repository); SS (07+12) → 70.0; RPN+VGG unshared (07) → 68.5; shared (07) → 69.9; shared (07+12) → **73.2**; shared (COCO+07+12) → **78.8**. ("07+12" = VOC 2007 trainval ∪ VOC 2012 trainval; "COCO" = COCO trainval. At test time SS supplies 2000 proposals per image, the RPN 300.)

**PASCAL VOC 2012 test, VGG-16 (Table 4):** SS (12) → 65.7; SS (07++12) → 68.4; RPN+VGG shared (12) → 67.0; (07++12) → **70.4**; (COCO+07++12) → **75.9**. ("07++12" = VOC 2007 trainval+test ∪ VOC 2012 trainval. Again 2000 proposals for SS and 300 for the RPN.)

**Timing (Table 5; K40 GPU, except SS proposal on CPU; ms):**

| model | system | conv | proposal | region-wise | total | rate |
|---|---|---|---|---|---|---|
| VGG | SS + Fast R-CNN | 146 | 1510 | 174 | 1830 | 0.5 fps |
| VGG | RPN + Fast R-CNN | 141 | **10** | 47 | **198** | **5 fps** |
| ZF | RPN + Fast R-CNN | 31 | **3** | 25 | **59** | **17 fps** |

(For context: SS takes 1–2 s per image, ~1.5 s on average; Fast R-CNN + VGG-16 takes 320 ms on 2000 SS proposals, or 223 ms with SVD-compressed fully-connected layers.)

**Anchor ablation (Table 8, VGG-16, trained on VOC 2007 trainval, VOC 2007 test):** 1 scale 1 ratio: 65.8 (128², 1:1) / 66.7 (256², 1:1); 1 scale 3 ratios: 68.8 (128²) / 67.9 (256²); 3 scales 1 ratio: 69.8; 3 scales 3 ratios: 69.9. Using one anchor per position drops mAP "by a considerable margin of 3-4%"; 3 scales with 1 ratio (69.8%) is "as good as" 3 scales with 3 ratios on this dataset, but both dimensions are kept "to keep our system flexible."

**λ ablation (Table 9, VGG-16, trained on VOC 2007 trainval, VOC 2007 test):** λ = 0.1 → 67.2; 1 → 68.9; 10 → 69.9; 100 → 69.1 — the paper scopes its "impacted just marginally (by ∼ 1%)" claim to λ "within a scale of about two orders of magnitude (1 to 100)" – the λ = 0.1 point lies outside that band, 2.7 below the default.

**One-stage vs two-stage (Table 10, ZF, VOC07):** the two-stage system (RPN+ZF unshared, 300 proposals + Fast R-CNN) reaches 58.7; an OverFeat-style *one-stage* emulation with dense sliding windows (20000, 3 scales × 3 ratios) reaches 53.8 (1-scale features) / 53.9 (5-scale features); the paper gives the gap to the latter as 4.8%, and the one-stage system is slower because it has "considerably more proposals to process."

**Recall-to-IoU (Figure 4):** with proposals cut from 2000 to 300, RPN's recall curve "behaves gracefully" while SS and EB drop more quickly — attributed mainly to the *cls* term; the paper cautions that Recall-to-IoU is only *loosely* related to ultimate detection accuracy (it is "more appropriate" for diagnosing a proposal method than for evaluating it).

**MS COCO (Table 11, VGG-16):** metrics are mAP@0.5 / mAP@[.5, .95] on test-dev unless stated. Fast R-CNN (as published): 35.9 / 19.7; Fast R-CNN (this paper's implementation): 39.3 / 19.3 (38.6 / 18.9 on val); Faster R-CNN trained on COCO train: 42.1 / 21.5 (41.5 / 21.2 on val); trained on COCO trainval: **42.7 / 21.9**. Trained on COCO train like the Fast R-CNN baseline of this paper, Faster R-CNN is +2.8 higher for mAP@0.5 and "**2.2% higher for mAP@[.5, .95]**", indicating "RPN performs excellent for improving the localization accuracy at higher IoU thresholds." COCO training details: 8-GPU implementation; effective mini-batch 8 for RPN (1/GPU; counted in images, not anchors) and 16 for Fast R-CNN (2/GPU); 240k iterations at lr 0.003 then 80k at 0.0003; 4 anchor scales (adding 64²) with 3 aspect ratios, so 12 anchors per position, "mainly motivated by handling small objects"; Fast R-CNN negatives redefined as max-IoU ∈ [0, 0.5) (vs [0.1, 0.5)), which "improves mAP@0.5 on the COCO dataset" (negligible on PASCAL VOC). Testing remains ~200 ms/image with 300 proposals, single scale s = 600.

**COCO → PASCAL transfer (Table 12):** the model trained on COCO trainval only, evaluated directly on VOC 2007 test (no VOC fine-tuning), already reaches 76.1 (possible because COCO's categories are a superset of VOC's; only the 20 VOC categories plus background are scored) — above the VOC07+12-trained 73.2; fine-tuning on VOC raises it to **78.8** (+5.6 from the COCO data), with the best per-category AP on all 20 categories (Table 6); VOC 2012 analogously reaches **75.9**. Test-time speed stays ~200 ms/image.

**Competitions (§ "Faster R-CNN in ILSVRC & COCO 2015 competitions"):** replacing VGG-16 with a 101-layer residual net (ResNet-101) lifts COCO val from 41.5/21.2 to 48.4/27.2; with further improvements He et al. obtained 55.7/34.9 (single model) and 59.0/37.4 (ensemble) on COCO test-dev — 1st place in the COCO 2015 detection competition, and the same system won 1st place in ILSVRC 2015 detection, "surpassing the second place by absolute 8.5%." RPN is also a building block of the 1st-place entries in the ILSVRC 2015 localization and COCO 2015 segmentation tracks.

## Figures

> The images were extracted by a program; its list is `wiki/source-figures/src-faster-rcnn-2015/manifest.json`. The key tables of the paper are given in `## Method` and `## Results`.

- **Figure 1 — three schemes for multi-scale detection.** "Different schemes for addressing multiple scales and sizes. (a) Pyramids of images and feature maps are built, and the classifier is run at all scales. (b) Pyramids of filters with multiple scales/sizes are run on the feature map. (c) We use pyramids of reference boxes in the regression functions." Panel (c) is the anchor idea — the paper's "pyramid of regression references."
  ![Figure 1 — image pyramids vs filter pyramids vs the anchor pyramid](../figures/src-faster-rcnn-2015/fig-01-page-2.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — the unified network.** "Faster R-CNN is a single, unified network for object detection. The RPN module serves as the 'attention' of this unified network." Shows conv layers → feature maps, the RPN producing proposals, and RoI pooling feeding the classifier.
  ![Figure 2 — Faster R-CNN as a single unified network with the RPN as its 'attention'](../figures/src-faster-rcnn-2015/fig-02-page-3.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — the RPN and example detections.** "Left: Region Proposal Network (RPN). Right: Example detections using RPN proposals on PASCAL VOC 2007 test. Our method detects objects in a wide range of scales and aspect ratios." Left panel: the 3×3 sliding window on the conv feature map, the 256-d intermediate layer, the *cls* (2k scores) and *reg* (4k coordinates) sibling layers, and the k anchor boxes.
  ![Figure 3 — RPN architecture (left) and example detections (right)](../figures/src-faster-rcnn-2015/fig-03-page-4.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — proposal recall vs IoU.** "Recall vs. IoU overlap ratio on the PASCAL VOC 2007 test set." Three panels (300 / 1000 / 2000 proposals) comparing SS, EB, RPN ZF, RPN VGG: the RPN curves degrade gracefully as proposals drop from 2000 to 300, while SS and EB fall off faster. From an IoU of about 0.8 upwards the RPN curves lie below that of SS in all three panels.
  ![Figure 4 — Recall vs IoU for SS, EB, RPN-ZF, RPN-VGG at 300/1000/2000 proposals](../figures/src-faster-rcnn-2015/fig-04-page-10.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — VOC 2007 detection examples.** "Selected examples of object detection results on the PASCAL VOC 2007 test set using the Faster R-CNN system. The model is VGG-16 and the training data is 07+12 trainval (73.2% mAP on the 2007 test set). Our method detects objects of a wide range of scales and aspect ratios. Each output box is associated with a category label and a softmax score in [0, 1]. A score threshold of 0.6 is used to display these images. The running time for obtaining these results is 198ms per image, including all steps."
  ![Figure 5 — selected PASCAL VOC 2007 detection examples (VGG-16, 07+12, 73.2% mAP)](../figures/src-faster-rcnn-2015/fig-05-page-12.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — MS COCO detection examples.** "Selected examples of object detection results on the MS COCO test-dev set using the Faster R-CNN system. The model is VGG-16 and the training data is COCO trainval (42.7% mAP@0.5 on the test-dev set). Each output box is associated with a category label and a softmax score in [0, 1]. A score threshold of 0.6 is used to display these images. For each image, one color represents one object category in that image."
  ![Figure 6 — selected MS COCO test-dev detection examples (VGG-16, COCO trainval, 42.7% mAP@0.5)](../figures/src-faster-rcnn-2015/fig-06-page-13.png)
  *Source: Ren et al. (2015), "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation

1. **The RPN with anchors** — region proposals become a *learned, nearly cost-free by-product* of the detector's own convolutional features: a tiny sliding network plus standard reference boxes (9 per position by default) replaces a ~1.5 s external CPU algorithm with ~10 ms of GPU work. The "pyramid of anchors" delivers multi-scale prediction from single-scale inputs and single-size filters, where the "two popular ways" until then were pyramids of images or of filters.
2. **Unification** — proposal and detection merged into one network with shared features (via 4-step alternating training), framed by the authors with the then-"recently popular" attention terminology: the RPN "tells the unified network where to look." This crystallised the **two-stage detection** paradigm (class-agnostic proposals → class-specific detection) that dominated benchmarks in the following years *(post-publication context)*.

## Lineage

**Grew out of**

- Girshick 2015, Fast R-CNN (`girshick2015fastrcnn`; method; no page here). For: Faster R-CNN, the RPN and Fast R-CNN merged into one network. Kept: the whole Fast R-CNN detector, which classifies and refines the proposed regions, and its multi-task loss. Changed: the external region proposal step is replaced by the RPN, and both share their convolutional layers. “We further merge RPN and Fast R-CNN into a single network by sharing their convolutional features” (PDF p. 1)
- Long 2015, Fully convolutional networks for semantic segmentation (FCN) (`long2015fcn`; method; no page here). For: Region Proposal Network (RPN). Kept: a fully convolutional network that takes an image of any size, gives an output at every position and is trained end to end. Changed: it predicts object boxes and objectness scores at each position, and shares its layers with a detector. “An RPN is a fully convolutional network that simultaneously predicts object bounds and objectness scores at each position.” (PDF p. 1)

**Source not named**

- The anchor boxes: called novel, no source named.
- The alternating training scheme: no source named.

**Led to**

- [FPN](src-fpn-2016.md) (method)
- [Mask R-CNN](src-mask-rcnn-2020.md) (method)

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: Faster R-CNN copies two training settings from the AlexNet paper, momentum and weight decay.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The paper also reports Faster R-CNN with ResNet-101, a network from the ResNet paper, in place of VGG-16, and says that the method can benefit from such deeper features. The ResNet paper in turn uses Faster R-CNN to detect objects.
- [src-vggnet-2014](src-vggnet-2014.md) (uses) VGGNet: Faster R-CNN uses VGG-16 to extract image features. Its region proposal network and detector share those features.
- anchor-box (introduces) Anchor box: Faster R-CNN introduces anchor boxes: reference boxes of several sizes and shapes, centred at each position that the network looks at. The proposed regions are described relative to these boxes.
- [convolution](../concepts/convolution.md) (applies) Convolution: The paper's new part, which proposes where objects may be in an image, is a network of convolutions. A small network slides over a map of image features and predicts, at each position, the bounds of possible objects and whether an object is there.
- object-detection (applies) Object detection: Faster R-CNN is a system for object detection: it marks the objects in an image with boxes and gives each box a category with a score.
- intersection-over-union (related) Intersection over union: Faster R-CNN uses intersection over union, a measure of the overlap of two boxes, to decide in training which anchor boxes count as an object and which do not.
- non-maximum-suppression (related) Non-maximum suppression: Some of the regions that Faster R-CNN proposes overlap strongly. Non-maximum suppression reduces this redundancy, using the score of each region.
- [src-fpn-2016](src-fpn-2016.md) (led-to) FPN: A later paper whose core contribution grew out of this one.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (led-to) Mask R-CNN: A later paper whose core contribution grew out of this one.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that takes something from this work into its own.
- [src-deformable-detr-2021](src-deformable-detr-2021.md) (later-work) Deformable DETR: A later paper that sets itself beside this work.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that sets itself beside this work.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that takes something from this work into its own.
- [src-moco-2019](src-moco-2019.md) (later-work) MoCo: A later paper that takes something from this work into its own.
- [src-segment-anything-2023](src-segment-anything-2023.md) (later-work) Segment Anything: A later paper that takes something from this work into its own.
- [src-simsiam-2021](src-simsiam-2021.md) (later-work) SimSiam: A later paper that takes something from this work into its own.
- [src-swav-2020](src-swav-2020.md) (later-work) SwAV: A later paper that takes something from this work into its own.
- [src-yolo-2016](src-yolo-2016.md) (later-work) YOLO: A later paper that sets itself beside this work.

## Common confusions

- **R-CNN vs Fast R-CNN vs Faster R-CNN** — three different papers, one lineage: R-CNN (Girshick et al., 2014) classifies externally proposed regions (refining boxes by bounding-box regression), about 2000 per image with one CNN pass each *(the number and the cost per region are background from the R-CNN and Fast R-CNN papers; this source gives neither figure; it says that region-based CNNs were computationally expensive as first developed, and that sharing convolutions across proposals has drastically reduced the cost)*; Fast R-CNN (Girshick, 2015) computes one shared convolutional pass and pools per-region features (RoI pooling), but still consumes *external* proposals; Faster R-CNN (this paper) makes the proposals themselves a network (RPN) sharing those same features.
- **Anchors vs proposals** — anchors are *fixed reference boxes* (9 per feature-map position by default, 12 in the COCO experiments; never learned); proposals are the *outputs* obtained by classifying and regressing relative to anchors. Removing the regression (proposals = raw anchors) drops the mAP to 52.1 — measured against the 56.8 the paper nominates as "the baseline for the following comparisons" in that ablation series, not against the shared system's 59.9, which is a different configuration (Table 2; the figures are listed under `## Results`).
- **"Attention" here ≠ transformer attention** — the paper says the RPN "tells the unified network where to look" using the "recently popular terminology" of attention; this is an informal gloss for proposal-guided pooling (the paper's ref [31] is attention for speech recognition), not the softmax-weighted QKV [Transformer self-attention](src-transformer-2017.md) of later architectures *(a 2017, post-publication formalism)*.
- **"Translation invariance" here does not mean that the output stays the same** — the paper means that if an object moves in the image, its proposal should move with it, and the same function should be able to predict it in either place. The paper limits this in footnote 5: the network is translation invariant only "up to the network's total stride" (16 pixels on the re-scaled image, §3.3). *(This page's own remark: many texts call an output that moves with the input "equivariant" and keep "invariant" for an output that does not change.)*
- **One-stage vs two-stage** — OverFeat is a *one-stage, class-specific* pipeline: it classifies and regresses sliding windows directly. [YOLO](src-yolo-2016.md) *(a separate paper, not discussed in this source)* is one-stage too, but works without sliding windows: it predicts boxes and classes from the whole image at once, on a coarse grid. Faster R-CNN is a two-stage cascade: class-agnostic proposals first, then adaptively-pooled per-region features for class-specific detection. The paper's controlled one-stage emulation loses 4.8 mAP (Table 10).
- **mAP@0.5 vs mAP@[.5, .95]** — PASCAL VOC's single-threshold metric vs COCO's averaged-over-thresholds metric; the paper reads its gain of 2.2 on mAP@[.5, .95] as a sign that the RPN improves localisation at the stricter, higher IoU thresholds.

## Glossary terms

- **Region Proposal Network (RPN)** — fully convolutional network predicting objectness scores + box refinements at every feature-map position; this paper's core contribution.
- **Anchor (anchor box)** — a fixed reference box of a given scale and aspect ratio centred at a sliding-window position; proposals are parameterised relative to it.
- **Objectness** — "measures membership to a set of object classes vs. background" (footnote 3).
- **Region proposal** — a candidate box likely to contain *some* object, class-agnostic.
- **Two-stage detector** — proposal stage + per-region classification stage (this paper's cascade).
- **IoU (Intersection-over-Union)** — box-overlap ratio used for labelling anchors (positive: the best overlap with an object, or above 0.7 with any; negative: below 0.3 with every object) and for NMS/evaluation.
- **Non-maximum suppression (NMS)** — removing near-duplicate boxes by score within an IoU threshold (0.7 here, ~2000 proposals survive).
- **Image-centric sampling** — mini-batches drawn from a single image (256 anchors, up to 1:1 positive:negative).
- **Translation invariance** — the same proposal function applies at every position (up to the network's total stride); contrasted with MultiBox's k-means anchors.
- **mAP** — mean Average Precision, the detection accuracy metric: the average precision of each object category, averaged over the categories. "@0.5" means that a detection counts only if its IoU with a true box is at least 0.5 *(general background, not spelled out in this source)*. Other pages here often call mAP@[.5, .95] simply "AP". Differences of mAP on this page are in percentage points.

## Quotes

- "the RPN component tells the unified network where to look." — p. 1, Abstract
- "the marginal cost for computing proposals is small (e.g., 10ms per image)." — p. 1, §1
- "Our scheme can be thought of as a pyramid of regression references (Figure 1, c), which avoids enumerating images or filters of multiple scales or aspect ratios." — p. 2, §1
- "These hyper-parameters are *not* carefully chosen for a particular dataset, and we provide ablation experiments on their effects in the next section." — p. 6, §3.3
- "our algorithm allows predictions that are larger than the underlying receptive field. Such predictions are not impossible—one may still roughly infer the extent of an object if only the middle of the object is visible." — p. 6, §3.3
- "the region proposal step is nearly cost-free." — p. 12, §5 Conclusion

## Open Questions

- Approximate joint training ignores the derivative w.r.t. the proposal coordinates — how much does the non-approximate solution (RoI warping) actually buy, and where?
- The one-stage emulation loses 4.8 mAP here — did later one-stage detectors close this gap, and by what mechanisms? (cf. [YOLO](src-yolo-2016.md))
- Anchor hyper-parameters are "not carefully chosen" — how far can learned or data-driven anchor shapes improve on the fixed 3×3 grid?
- The paper notes the loss normalisation ($`N_{cls}`$, $`N_{reg}`$, λ) "is not required and could be simplified" — what do later implementations actually use?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-faster-rcnn-2015-reverify.md`). All numbers (Tables 1–12 + appendix metrics), figures (incl. the Docling-missed Fig 5 transcribed caption), metadata, and prose re-verified clean — zero genuine errors. 1 quote-fidelity fix: the "Why it mattered" line presented "the foundations of the 1st-place winning entries in several tracks" inside quotation marks, but no such verbatim string exists in the source (p.2 says "the basis of several 1st-place entries"; p.11 says "a building block of the 1st-place winning entries"). Reworded to quote p.2 verbatim ("the basis of several 1st-place entries") and name the four tracks, removing the false-verbatim impression. Status stays `ai-verified`; the four AI-audit fields preserved.
- [correction] 2026-08-25 — **the 2026-06-10 entry immediately above carries a false negative assertion; it is corrected HERE BY APPEND and is deliberately left standing unaltered above.** That entry states that the phrase “the foundations of the 1st-place winning entries in several tracks” has **no such verbatim string … in the source**. It does. The string is verbatim in the paper's **Abstract** (p.1): “In ILSVRC and COCO 2015 competitions, Faster R-CNN and RPN are the foundations of the 1st-place winning entries in several tracks.” Measured 2026-08-25 against `raw/converted/src-faster-rcnn-2015.md` — 1 hit for the phrase, against a positive control (`Region Proposal Network`) returning 6, so the zero the 2026-06-10 pass acted on was not reproducible. **The entry's two named alternatives are both real**: p.2 “Faster R-CNN and RPN are the basis of several 1st-place entries [18] in the tracks of ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation”, and p.11 “RPN is also a building block of the 1st-place winning entries in ILSVRC 2015 …”. So the search found two of the three loci and missed the one that decided the question. **What is NOT corrected: the rewording itself stands.** `## TL;DR`'s *Why it mattered* line quotes the p.2 phrasing, which is accurate, so no body edit is owed and no claim on this page is wrong today. What was wrong was the **justification**, and its direction is the point — a **true** quote was recorded as false, so the page gave up a verbatim Abstract sentence for no reason and the log recorded the loss as a fix. **Why it is corrected rather than left**: a confident negative assertion is the highest-risk shape under the five-question mantra (CLAUDE.md §6), and this one landed inside an **audit record** — the one place a later pass reads without re-checking, and under §0 the owner cannot catch it. The cause is not recoverable from the record; what is measurable is only that the assertion was made without a search covering p.1. Central entry: `wiki/log.md` 2026-08-25. Enqueued under §6 trigger (iii), merged into this page's single open row. **Append-only needed no relaxation for this** — it permits appending and forbids rewriting, so nothing here is a precedent for editing any of the 83 grandfathered `## Wiki Log` sections in place; nor does the v0.16 deprecation bar it, which retires this section for **routine** audit events, and a correction pointer anchored to the false statement's own location is not one.
- [correction] 2026-08-28 — **the 2026-06-10 entry above also carries a broader claim that is false, and it is corrected HERE BY APPEND with that entry again left standing unaltered.** It asserts that "All numbers (Tables 1–12 + appendix metrics), figures, metadata, and prose re-verified clean — zero genuine errors." That is wrong twice over, on independent grounds measured 2026-08-28. **(a) There are no "appendix metrics" to have verified**: "Appendix" occurs **0 times** in the paper, against a working positive control, so the entry claims coverage of a section the source does not have. **(b) "Zero genuine errors" was falsified by the vault's own later work** — the 2026-08-25 pass found the false `52.1` vs `59.9` pairing that this re-verification did not, and the 2026-08-25 correction immediately above found a true Abstract quotation recorded as absent. **What this does NOT do**: it does not reopen any specific number. The page's figures were independently re-checked on 2026-08-28 (436 numeric tokens screened against the source; every miss a vault-side date) and a full Gate-2 round the same day returned `verified=70 mismatch=2` with neither mismatch numeric. The defect is the **record**, not the arithmetic: an all-clean assertion in an audit record is read by later passes without re-checking, and under §0 the owner cannot catch it. Treat the 2026-06-10 entry's coverage claims as **unverified** rather than as cleared. Central entry: `wiki/log.md` 2026-08-28.

</details>

