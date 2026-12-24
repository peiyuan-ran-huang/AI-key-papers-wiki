---
title: "Very deep convolutional networks for large-scale image recognition (VGGNet)"
type: source
tags: [CNN, CV, image-classification, depth, small-filters, transfer-learning]
created: 2026-06-06
last_updated: 2026-12-24
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-06-16
audited_by: paper-audit-v0.5.0
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-26
sources: [simonyan2015vgg]
citation_key: simonyan2015vgg
arxiv_id: "1409.1556"
year: 2015
category: cv
architecture_family: cnn
paradigm: supervised
task: image-classification
venue: "ICLR 2015 (International Conference on Learning Representations); arXiv:1409.1556 first posted September 2014, camera-ready v6 April 2015"
key_innovation: "A controlled evaluation of network depth that holds the rest of the design fixed apart from two deliberate comparisons (A-LRN adds LRN at unchanged depth; C and D are both 16 layers but substitute three 1×1 for 3×3), using very small 3×3 convolution filters throughout, showing that pushing depth to 16–19 weight layers yields significant improvement over prior-art configurations — the basis of the 'VGG' team's ILSVRC-2014 entry that won the localisation track (25.3% error) and took 2nd place in classification (7.3% top-5 test error)."
lineage: [lecun1989zipcode, ciresan2011flexible, krizhevsky2012imagenet]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-06-16, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Very Deep Convolutional Networks for Large-Scale Image Recognition (2015)

*Karen Simonyan & Andrew Zisserman (Visual Geometry Group, Department of Engineering Science, University of Oxford; the paper notes Simonyan's then-current affiliation as Google DeepMind). Published as a conference paper at ICLR 2015; arXiv:1409.1556 (v1 September 2014; v6 camera-ready April 2015 — this page's source). The slug year (2014) is the arXiv-appearance year; the frontmatter `year` (2015) is the ICLR publication year — the same deliberate preprint-vs-venue divergence as [src-resnet-2015](src-resnet-2015.md). The paper calls its entry/team "VGG" (after the Oxford Visual Geometry Group); "VGGNet"/"VGG16"/"VGG19" are community names (see Common confusions).*

## TL;DR
VGGNet asks one question with experimental discipline: **what does depth alone buy you?** Holding the rest of the design fixed — with two deliberate exceptions, A-LRN's added LRN at unchanged depth and C-versus-D's 1×1-versus-3×3 at 16 layers — and using tiny **3×3 convolution filters** throughout (stride 1, padding 1; configuration C is the only *filter-size* exception, adding three 1×1 layers) with 2×2 max-pooling, the authors train a ladder of networks from **11 to 19 weight layers** (configurations A–E) and show classification error falls substantially as depth grows (steadily from A to D; the final D→E step is flat or slightly worse in two of Table 3's three settings — see Results) — reaching **23.7% / 6.8% top-1/top-5 validation error** (6.8% top-5 *test*) with an ensemble of just two nets, and **7.0% top-5 test error single-model**, the best single-network result reported in their comparison. The "VGG" team **won the ILSVRC-2014 localisation track (25.3% error) and placed 2nd in classification (7.3%)**. Two further legacies: the demonstration that stacks of small filters beat single large filters (three 3×3 layers see the same 7×7 region — a single 7×7 filter would need "81% more" parameters — while adding two extra nonlinearities), and the public release of the 16- and 19-layer models (the community's "VGG16"/"VGG19"), whose features generalise so well that they became a standard plug-in representation for other vision tasks *(the breadth of that later adoption is post-publication context; the paper's own Appendix B documents the start of it)*.

## 🎓 For the newcomer

- **Intuition.** After [AlexNet](src-alexnet-2012.md) (2012), everyone knew deep ConvNets worked — but its architecture mixed many design choices (big 11×11 first-layer filters, stride 4, two-GPU split, LRN), so nobody could say *which* ingredient mattered. This paper isolates **depth** as the experimental variable: keep the recipe fixed — 3×3 filters throughout (configuration C is the one exception, adding 1×1 filters: “In one of the configurations we also utilise 1×1 convolution filters”, §2.1), the same five-pool skeleton and three fully-connected layers — and simply add more convolutional layers, going from 11 (config A) to 19 (config E). The 3×3 choice is what makes "just add layers" feasible: it is "the smallest size to capture the notion of left/right, up/down, center," and stacking small filters keeps both parameter count and computation under control while inserting extra nonlinearities. The result is clean evidence that depth itself drives accuracy **over the ladder as a whole** — but **not at every single step**, and the paper's own Table 3 shows where it stops: at a fixed scale of 256, D (16 layers) reaches 27.0/8.8 while E (19 layers) is **worse** at 27.3/9.0, and at 384 E is still worse on top-1 (26.9 vs 26.8). Only under scale jittering does E edge D (25.5/8.0 vs 25.6/8.1). So returns do not merely *saturate* at 19 layers on this dataset; the last step is a small **regression** in two of the three evaluation settings.
- **Prerequisites**: [convolution](../concepts/convolution.md) / cnn and the idea of a receptive-field (how much input a unit "sees"), relu, [dropout](../concepts/dropout.md), [softmax](../concepts/softmax.md), stochastic-gradient-descent with momentum and weight-decay, image-classification / ImageNet, and — for the appendices — [transfer-learning](../concepts/transfer-learning.md) (re-using a trained network's features on a new task).
- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *The study design ≈ a dose-response analysis.* The paper's core is epidemiology-shaped: hold all covariates fixed, vary one exposure (depth: 11 → 13 → 16 → 19 layers), and read off the outcome (validation error) at each level. **As an analogy**, Table 3 is a dose-response table — and like a good one, it also reveals where the curve flattens ("the error rate of our architecture saturates when the depth reaches 19 layers").
  - *Stacked small filters ≈ splines instead of a high-order polynomial.* Three 3×3 layers cover the same 7×7 region as one big filter but use $`27C^2`$ rather than $`49C^2`$ parameters (the single 7×7 needs "81% more"), with nonlinearities injected between stages. **As an analogy**, it is like modelling a complex dose-response with a few low-order spline segments rather than one high-order polynomial: the same coverage, fewer degrees of freedom, and a better-behaved fit (the paper frames it as a regularising *decomposition* of the big filter).
  - *Frozen deep features + linear SVM (Appendix B) ≈ a pre-validated risk score reused in a new cohort.* The ILSVRC-trained network is kept fixed and only a simple linear classifier is fitted on each new dataset — **as an analogy**, like carrying an externally derived, validated risk score into a new study and fitting only a simple new model on top of it (the score itself stays untouched — the paper does *no fine-tuning* here), instead of re-deriving the score from scratch in every cohort.
- **Why it mattered.** Within the source: it established that "the representation depth is beneficial for the classification accuracy," that state-of-the-art ImageNet performance is achievable with a "conventional ConvNet architecture (LeCun et al., 1989; Krizhevsky et al., 2012) with substantially increased depth," and it released the two best models publicly. As post-publication context (not a source claim): "VGG16"/"VGG19" became the workhorse backbone of mid-2010s computer vision — [ResNet](src-resnet-2015.md)'s plain baseline is explicitly "mainly inspired by the philosophy of VGG nets," and [Faster R-CNN](src-faster-rcnn-2015.md) built detection on VGG-16 — while VGG's very uniformity made it the standard reference point that later, more parameter-efficient architectures measured themselves against.

## Background
ConvNets had "recently enjoyed a great success in large-scale image and video recognition," enabled by large public datasets (ImageNet), high-performance compute (GPUs, distributed clusters), and the ILSVRC benchmark series — "a testbed for a few generations of large-scale image classification systems," from high-dimensional shallow feature encodings (the ILSVRC-2011 winner) to deep ConvNets (Krizhevsky et al., the ILSVRC-2012 winner) (§1). With ConvNets "becoming more of a commodity," improvement attempts on the AlexNet design included smaller first-layer receptive windows and strides (the best ILSVRC-2013 submissions — Zeiler & Fergus; Sermanet et al./OverFeat) and dense multi-scale training/testing (Sermanet et al.; Howard). This paper targets "another important aspect of ConvNet architecture design — its **depth**": fix the other parameters and "steadily increase the depth of the network by adding more convolutional layers, which is feasible due to the use of very small (3×3) convolution filters in all layers" (§1).

## Method
**Generic architecture (§2.1).** Training input: fixed-size **224×224 RGB** image. "The only preprocessing we do is subtracting the mean RGB value, computed on the training set, from each pixel" (note: a single mean RGB triple — *not* AlexNet's per-pixel mean image; see Common confusions). Convolutions: **3×3** receptive fields throughout ("the smallest size to capture the notion of left/right, up/down, center"), stride 1, padding 1 (spatial resolution preserved); configuration C additionally uses **1×1** filters ("a linear transformation of the input channels (followed by non-linearity)"). Spatial pooling: **five max-pooling layers** (2×2 window, stride 2) following *some* of the conv layers. The conv stack is followed by three fully-connected layers — 4096, 4096, then 1000-way — and a final soft-max; the FC configuration is identical in all networks. All hidden layers use ReLU. **None of the networks (except one) contain Local Response Normalisation**: "such normalisation does not improve the performance on the ILSVRC dataset, but leads to increased memory consumption and computation time" (§2.1) — *this is the source verification of the LRN-abandonment context note on the [AlexNet](src-alexnet-2012.md) page.*

**The configuration ladder (§2.2, Table 1).** Six configurations, differing **principally** in depth — with two documented exceptions: **A-LRN** differs from A by adding an LRN layer rather than by depth, and **C and D are both 16 weight layers**, differing in whether the three extra layers are 1×1 or 3×3 (Table 1). Conv widths start at 64 and double after each max-pool, capped at 512:

| Config | Weight layers | Distinguishing content |
|---|---|---|
| A | 11 (8 conv + 3 FC) | blocks of one or two conv3 layers: 64 / 128 / 256×2 / 512×2 / 512×2 |
| A-LRN | 11 | = A + an LRN layer after the first conv3-64 |
| B | 13 | doubles blocks 1–2: conv3-64×2, conv3-128×2 |
| C | 16 | = B + a **conv1** layer (256/512/512) added to blocks 3–5 |
| D | 16 | = C with those three extra layers as **conv3** instead of conv1 *(the community's "VGG16")* |
| E | 19 | blocks 3–5 hold four conv3 layers each *(the community's "VGG19")* |

**Parameters (Table 2, millions):** A & A-LRN **133** · B **133** · C **134** · D **138** · E **144**. "In spite of a large depth, the number of weights in our nets is not greater than the number of weights in a more shallow net with larger conv. layer widths and receptive fields (144M weights in (Sermanet et al., 2014))."

**Why small filters (§2.3).** A stack of two 3×3 conv layers (no pooling between) has an effective receptive field of **5×5**; three such layers, **7×7**. Versus a single 7×7 layer, the three-layer 3×3 stack (with $`C`$ channels in and out) gains: (1) "three non-linear rectification layers instead of a single one, which makes the decision function more discriminative"; (2) fewer parameters — $`3(3^2C^2) = 27C^2`$ vs $`7^2C^2 = 49C^2`$, "i.e. 81% more" for the 7×7 — "this can be seen as imposing a regularisation on the 7×7 conv. filters, forcing them to have a decomposition through the 3×3 filters (with non-linearity injected in between)." The 1×1 layers of config C "increase the non-linearity of the decision function without affecting the receptive fields" (noting 1×1 convs in Lin et al.'s "Network in Network"). Prior small-filter work (Ciresan et al., 2011) was "significantly less deep" and not evaluated on ILSVRC; **GoogLeNet** (Szegedy et al., 2014), "a top-performing entry of the ILSVRC-2014 classification task, was developed independently of our work" — also very deep (22 weight layers) with small filters, but with a "more complex" topology and more aggressive early downsampling.

**Training (§3.1).** "Generally follows Krizhevsky et al. (2012)" except multi-scale crop sampling: multinomial logistic regression objective, mini-batch gradient descent with momentum; **batch 256, momentum 0.9, weight decay $`5\cdot10^{-4}`$, dropout 0.5 on the first two FC layers; learning rate $`10^{-2}`$**, divided by 10 when validation accuracy stopped improving (decreased 3 times in total); stopped after **370K iterations (74 epochs)**. Despite more parameters and depth than AlexNet, the nets "required less epochs to converge" — conjectured: (a) "implicit regularisation imposed by greater depth and smaller conv. filter sizes"; (b) **pre-initialisation**: config A is shallow enough for random initialisation; deeper nets initialise their first four conv layers and all three FC layers from trained A (intermediate layers random; learning rate not reduced for pre-initialised layers). Random initialisation: normal with zero mean and $`10^{-2}`$ variance, biases 0. (Post-submission note: Glorot & Bengio's procedure makes pre-training unnecessary.) Augmentation: random 224×224 crops (one per image per SGD iteration), random horizontal flipping, and random RGB colour shift (per Krizhevsky et al.).

**Training scale $`S`$ (§3.1).** $`S`$ = smallest side of the isotropically-rescaled training image. Two regimes: **fixed-scale** ($`S=256`$ — the prior-art standard — and $`S=384`$, the latter initialised from the $`S=256`$ weights with learning rate $`10^{-3}`$), and **multi-scale ("scale jittering")**: $`S`$ **randomly sampled** from $`[S_{min}, S_{max}] = [256, 512]`$ per image (the paper says "randomly sampling $`S`$ from a certain range" and does **not** state the distribution) — "training set augmentation by scale jittering," trained for speed by fine-tuning all layers of the corresponding single-scale $`S=384`$ model.

**Testing (§3.2).** The image is rescaled to test scale $`Q`$ (not necessarily $`= S`$); the network is then applied **densely** (following Sermanet et al.): the FC layers are converted to convolutions (first FC → 7×7 conv, last two → 1×1 convs), the resulting fully-convolutional net runs over the whole uncropped image, and the class score map is spatially averaged (sum-pooled); horizontal-flip posteriors are averaged in. Dense evaluation avoids re-computing the network per crop; **multi-crop** evaluation is complementary (different convolution boundary conditions — crops see zero-padding, dense sees real neighbouring content). For reference they also evaluate 50 crops/scale × 3 scales = **150 crops** (comparable to GoogLeNet's 144 over 4 scales), while believing the extra computation "does not justify the potential gains in accuracy" in practice.

**Implementation (§3.3).** Derived from the C++ Caffe toolbox (branched December 2013) with significant modifications: multi-GPU **data parallelism** (batch split across GPUs, gradients averaged synchronously — "the result is exactly the same as when training on a single GPU"), giving a **3.75× speedup on an off-the-shelf 4-GPU system**. "On a system equipped with four NVIDIA Titan Black GPUs, training a single net took 2–3 weeks depending on the architecture."

## Results
**Dataset (§4).** ILSVRC-2012 (used for the 2012–2014 challenges): 1000 classes; **1.3M training / 50K validation / 100K test** images (test labels held out); top-1 and top-5 error, the latter ILSVRC's main criterion. Validation set used as "test set" for most experiments; official test-set entries submitted as the "VGG" team to ILSVRC-2014.

**Single-scale evaluation (§4.1, Table 3).** $`Q = S`$ for fixed-$`S`$; $`Q = 0.5(S_{min}+S_{max}) = 384`$ for jittered:

| Config | train $`S`$ | test $`Q`$ | top-1 val (%) | top-5 val (%) |
|---|---|---|---|---|
| A | 256 | 256 | 29.6 | 10.4 |
| A-LRN | 256 | 256 | 29.7 | 10.5 |
| B | 256 | 256 | 28.7 | 9.9 |
| C | 256 / 384 / [256;512] | 256 / 384 / 384 | 28.1 / 28.1 / 27.3 | 9.4 / 9.3 / 8.8 |
| D | 256 / 384 / [256;512] | 256 / 384 / 384 | 27.0 / 26.8 / 25.6 | 8.8 / 8.7 / 8.1 |
| E | 256 / 384 / [256;512] | 256 / 384 / 384 | 27.3 / 26.9 / **25.5** | 9.0 / 8.7 / **8.0** |

Three findings: **(1)** A-LRN does not improve on A — "we thus do not employ normalisation in the deeper architectures (B–E)"; **(2)** error decreases with depth, 11 → 19 layers; at equal depth, C (1×1 layers) is better than B but worse than D (3×3) — "while the additional non-linearity does help (C is better than B), it is also important to capture spatial context by using conv. filters with non-trivial receptive fields (D is better than C)"; error "saturates when the depth reaches 19 layers, but even deeper models might be beneficial for larger datasets"; a shallow net derived from B by replacing each 3×3 pair with one 5×5 layer measured **7% higher top-1 error** (center crop) than B — "a deep net with small filters outperforms a shallow net with larger filters"; **(3)** training-time scale jittering ($`S \in [256;512]`$) significantly beats fixed-$`S`$ training even at a single test scale.

**Multi-scale evaluation (§4.2, Table 4).** Test-time scale jittering ($`Q`$ over several values, posteriors averaged); fixed-$`S`$ models use $`Q = \{S-32, S, S+32\}`$, jittered models $`Q = \{256, 384, 512\}`$:

| Config | train $`S`$ | top-1 val (%) | top-5 val (%) |
|---|---|---|---|
| B | 256 | 28.2 | 9.6 |
| C | 256 / 384 / [256;512] | 27.7 / 27.8 / 26.3 | 9.2 / 9.2 / 8.2 |
| D | 256 / 384 / [256;512] | 26.6 / 26.5 / **24.8** | 8.6 / 8.6 / **7.5** |
| E | 256 / 384 / [256;512] | 26.9 / 26.7 / **24.8** | 8.7 / 8.6 / **7.5** |

Best single-network validation performance: **24.8% / 7.5%** (D and E, jittered). "On the test set, the configuration E achieves 7.3% top-5 error."

**Multi-crop vs dense (§4.3, Table 5)** ($`S \in [256;512]`$, $`Q = \{256,384,512\}`$): D — dense 24.8/7.5, multi-crop 24.6/7.5, combined **24.4/7.2**; E — dense 24.8/7.5, multi-crop 24.6/7.4, combined **24.4/7.1**. Multi-crop slightly beats dense; their combination beats both (hypothesised: the boundary-condition difference).

**ConvNet fusion (§4.4, Table 6).** The ILSVRC-submission ensemble of **7 networks** (single-scale C/D/E variants + a partly fine-tuned multi-scale D) achieves **7.3% ILSVRC test error**. Post-submission, an ensemble of only the **two** best multi-scale models (D + E): 7.0% test (dense), **6.8% test (multi-crop & dense; 23.7/6.8 val)**. Best single model: 7.1% val error (E, Table 5) / 7.0% test.

**Comparison with the state of the art (§4.5, Table 7).** "In the classification task of ILSVRC-2014 challenge... our 'VGG' team secured the **2nd place** with 7.3% test error using an ensemble of 7 models" (winner: **GoogLeNet, 6.7%** with 7 nets). Post-submission 2-net VGG: 6.8% — "remarkable, considering that our best result is achieved by combining just two models." Single-net: VGG 7.0% test top-5, "outperforming a single GoogLeNet by 0.9%" (GoogLeNet 1-net: 7.9%). Other reference rows (test top-5): Clarifai (ILSVRC-2013 winner) 11.7% without outside data; Zeiler & Fergus 6 nets 14.8%; OverFeat 7 nets 13.6%; Krizhevsky et al. 5 nets 16.4%. "Notably, we did not depart from the classical ConvNet architecture of LeCun et al. (1989), but improved it by substantially increasing the depth."

**Localisation (Appendix A).** The "VGG" team **won the ILSVRC-2014 localisation challenge with 25.3% test error**. Method: config D with the last FC layer predicting bounding boxes (4-D center/width/height), Euclidean loss; two single-scale models ($`S`$=256 and $`S`$=384 — "due to the time constraints," training scale jittering was not used for the submission); **per-class regression (PCR, 4000-D output) beats single-class regression (SCR)** — 34.3 vs 36.4 ground-truth-class localisation error with the first two FC layers fine-tuned — "which differs from the findings of Sermanet et al. (2014)"; fine-tuning **all** layers is better still (33.1) (Table 8, $`S=384`$). Fully-fledged dense evaluation with the Sermanet greedy-merging procedure: 384/384 gives 26.7% test; the fusion of $`S`$=256 and $`S`$=384 models gives **26.9% val / 25.3% test** (Tables 9–10), beating GoogLeNet (26.7%) and the ILSVRC-2013 winner OverFeat (29.9%) — "we got better results with a simpler localisation method, but a more powerful representation."

**Generalisation of the features (Appendix B).** Net-D/Net-E used as **fixed feature extractors** (last FC removed; 4096-D penultimate activations, densely computed, globally average-pooled, L2-normalised, aggregated over scales; linear SVM on top; *no fine-tuning*): PASCAL **VOC-2007 / VOC-2012** image classification mAP: D & E fusion **89.7 / 89.3** (vs prior best 82.4 / 83.2 by Chatfield et al.; Wei et al.'s 90.3 on VOC-2012 used an extended 2000-class pre-training set whose extra 1000 categories are "semantically close to those in VOC datasets," plus "the fusion with an object detection-assisted classification pipeline"). **Caltech-101**: 92.7 ± 0.5 mean class recall — the paper calls this "competitive with" He et al.'s numerically higher 93.4 ± 0.5, noting He et al. "performs significantly worse than our nets on VOC-2007"; **Caltech-256**: **86.2 ± 0.3**, beating the prior state of the art by a large margin (8.6 points over Chatfield et al.'s 77.6). **VOC-2012 action classification**: 79.2 mAP image-only / **84.0** with bounding boxes — state of the art, where "we did not incorporate any task-specific heuristics, but relied on the representation power of very deep convolutional features." Scale aggregation: averaging works for VOC (objects at varied scales), stacking for Caltech (whole-object images). The appendix also lists early external adoptions: detection (Girshick et al. replacing the AlexNet ConvNet with the 16-layer model), semantic segmentation, caption generation, texture/material recognition.

**Paper revisions (Appendix C).** v1 (pre-ILSVRC experiments) → v2 (scale-jittering experiments) → v3 (generalisation experiments; public model release) → v4 (ICLR format; multi-crop) → v6 (camera-ready; shallow-net comparison; VOC action) — useful when reconciling numbers quoted from earlier arXiv versions.

## Figures

The paper has no numbered figures.

## Key innovation
**Depth, isolated and proven — via the 3×3 decomposition.** The paper's contribution is as much methodological as architectural: a **controlled experiment on depth** ("we fix other parameters of the architecture, and steadily increase the depth"), made possible by the **predominantly-3×3** design (config C is the exception, inserting three 1×1 layers) whose parameter cost stays modest as layers stack (133M → 144M across A → E). The small-filter stack is itself the second innovation: replacing large receptive fields with compositions of 3×3 layers adds discriminative nonlinearity and *removes* parameters ($`27C^2`$ vs $`49C^2`$ per 7×7-equivalent stack), reframing filter size as a factorisation/regularisation question. The outcome — 16–19 layer networks winning ILSVRC-2014 localisation and placing 2nd in classification while remaining architecturally "classical" — established depth as a first-class design axis, and the released Net-D/Net-E models turned the finding into community infrastructure *(their subsequent ubiquity is post-publication context)*.

## Lineage

**Grew out of**

- LeCun, 1989, Backpropagation applied to handwritten zip code recognition (`lecun1989zipcode`; method; no page here). For: ConvNet architectures of increasing depth with very small (3 × 3) convolution filters. Kept: The classical convolutional network architecture. Changed: Its depth is substantially increased. “Notably, we did not depart from the classical ConvNet architecture of LeCun et al. (1989), but improved it by substantially increasing the depth.” (PDF p. 8)
- Ciresan, 2011, Flexible, high performance convolutional neural networks (`ciresan2011flexible`; idea; no page here). For: ConvNet architectures of increasing depth with very small (3 × 3) convolution filters. Kept: Design principles of the layer configurations; small convolution filters, which that work had used before. Changed: Much deeper networks, evaluated on the large ILSVRC data. “ConvNet layer configurations are designed using the same principles, inspired by Ciresan et al. (2011); Krizhevsky et al. (2012).” (PDF p. 2)
- [AlexNet](src-alexnet-2012.md) (`krizhevsky2012imagenet`; method). For: ConvNet architectures of increasing depth with very small (3 × 3) convolution filters. Kept: The conventional layout and design principles: stacked convolution layers with rectification, then fully connected layers; also most of the training procedure. Changed: Large first-layer filters are replaced by 3 × 3 filters throughout, and the depth is raised step by step. “ConvNet layer configurations are designed using the same principles, inspired by Ciresan et al. (2011); Krizhevsky et al. (2012).” (PDF p. 2)

**Led to**

- [ResNet](src-resnet-2015.md) (idea)

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (builds-on) AlexNet: VGGNet keeps the layout of AlexNet, convolutional layers followed by three fully connected layers, and generally its training procedure. It uses very small filters throughout, where AlexNet begins with large ones, and makes the network much deeper.
- [src-googlenet-2014](src-googlenet-2014.md) (compares-with) GoogLeNet: VGGNet and GoogLeNet were developed independently, and both rest on very deep networks with small filters. The VGGNet paper calls the layout of GoogLeNet more complex than its own and compares the results of the two in the same image classification challenge.
- dense-evaluation (related) Dense evaluation: At test time VGGNet is run over the whole rescaled image instead of over many cut-out pieces (crops). The paper compares the two ways and finds that they complement each other.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: Fine-tuning serves as a training step in the paper: networks for images at many scales are trained further from a network trained at one scale, and the networks for locating objects start from the classification networks.
- receptive-field (related) Receptive field: The paper explains its small filters by the receptive field, the patch of the input that a filter covers: stacked layers with small filters cover as large a patch as one layer with a large filter, with more non-linear steps and fewer parameters.
- scale-jittering (related) Scale jittering: VGGNet trains on images that are rescaled to randomly chosen sizes, and also averages its answers over several sizes of a test image. The paper reports that both improve the results.
- [transfer-learning](../concepts/transfer-learning.md) (related) Transfer learning: The paper applies its networks, trained on one large image collection, to other image collections: the network weights stay fixed, a late layer supplies the description of an image, and a linear classifier is trained on the new data.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-resnet-2015](src-resnet-2015.md) (led-to) ResNet: A later paper whose core contribution grew out of this one.
- [src-dream-rsi-2026](src-dream-rsi-2026.md) (later-work) Dream-RSI: A later paper that takes something from this work into its own.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (later-work) Faster R-CNN: A later paper that takes something from this work into its own.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that sets itself beside this work.
- [src-stylegan-2019](src-stylegan-2019.md) (later-work) StyleGAN: A later paper that takes something from this work into its own.
- [src-yolo-2016](src-yolo-2016.md) (later-work) YOLO: A later paper that takes something from this work into its own.

## Common confusions
- **"VGG16" is ambiguous in this paper — configs C and D are *both* 16 weight layers.** C contains three 1×1 conv layers; D uses 3×3 throughout and is what the community calls "VGG16" (D outperforms C). "VGG19" = config E. The paper names its nets by configuration letter (A–E), by "VGG" (the Oxford Visual Geometry Group team name), and also as **"Net-D" and "Net-E"** — each occurring **8** times in the source. The strings "VGGNet"/"VGG16"/"VGG19" do not appear in it. *(This read “only ever says A–E and 'VGG'” until 2026-08-26, when a Gate-2 check found the Net-D/Net-E forms; the count was first written here as seven on the strength of a local measurement that was never actually taken, and a round-3 re-verify returned eight — re-measured first-hand on 2026-08-26, both the flow and the layout extraction of the PDF giving eight, at eight distinct offsets, with no hyphen-split or unicode-variant occurrence.)* *(derived observation: checked against the full source text)*.
- **VGG did not win ILSVRC-2014 classification.** GoogLeNet won classification (6.7% ensemble test error); VGG placed **2nd** (7.3%). VGG **won the localisation track** (25.3%). On *single-network* classification, VGG's 7.0% beat a single GoogLeNet's 7.9%. Four different bragging rights — keep them apart.
- **Three look-alike headline numbers: 7.3% / 7.0% / 6.8%.** 7.3% = the official 7-net ILSVRC-2014 submission ensemble (test). 7.0% = **two different results share this number**: the post-submission 2-net ensemble (D+E) with dense-only evaluation (Table 6), *and* the single best net with multi-crop & dense evaluation (Table 7) — the paper's "best result (7.0% test error)" single-net claim is the latter. 6.8% = the post-submission 2-net ensemble with multi-crop & dense evaluation (test). None of these is the val-set 7.5/7.4/7.2/7.1 family in Tables 4–5.
- **VGG's mean subtraction ≠ AlexNet's.** VGG subtracts "the mean RGB value" — one average colour triple — from each pixel; AlexNet subtracts the per-pixel "mean activity over the training set" (a full mean image). Re-implementations regularly conflate the two preprocessing schemes.
- **Small filters ≠ few parameters.** Despite 3×3 filters, VGG has 133–144M parameters — more than twice AlexNet's 60M — because the FC layers (and the 4096-wide fc6 on a 7×7×512 map in particular) dominate the count. The small-filter saving is *per unit of receptive field in the conv stack*, not global.
- **LRN's failure here vs its 1.4%/1.2% gain in AlexNet.** A-LRN vs A shows LRN "does not improve" at this depth/design (29.7/10.5 vs 29.6/10.4) — the source-grounded confirmation of the AlexNet page's post-2012 context note that LRN fell out of use. The two results are not contradictory: different architectures, datasets-era, and training regimes; AlexNet measured its gain within its own design.
- **Scale jittering (training) vs multi-scale evaluation (testing) vs multi-crop.** Three separate techniques: random $`S \in [256,512]`$ at training; averaging posteriors over several $`Q`$ at test; and 150-crop evaluation as an alternative to dense application. Tables 3, 4, and 5 respectively isolate them.
- **"Deeper always better"?** The paper's own claim is calibrated: error *saturates* at 19 layers on ILSVRC ("even deeper models might be beneficial for larger datasets"). The discovery that naively deeper eventually gets *worse* — and the fix — is [ResNet](src-resnet-2015.md)'s story, not this paper's.

## Glossary terms
- **Weight layer** — a parameterised layer (conv or FC); VGG depth counts (11–19) include conv + FC, excluding pooling/softmax.
- **Receptive field / effective receptive field** — the input region a unit depends on; stacked 3×3 layers grow it (two → 5×5, three → 7×7) without large filters.
- **Configuration A–E** — the paper's depth ladder (11, 11+LRN, 13, 16 with 1×1, 16 all-3×3, 19 layers).
- **1×1 convolution** — a per-position linear transform of channels (+ ReLU); adds nonlinearity without enlarging the receptive field.
- **Training scale $`S`$ / test scale $`Q`$** — the smallest image side after isotropic rescaling, at train/test time respectively.
- **Scale jittering** — sampling $`S`$ randomly from $`[256, 512]`$ per training image (multi-scale augmentation).
- **Dense evaluation** — converting FC layers to convolutions and applying the net to the whole uncropped image; class score map spatially averaged.
- **Multi-crop evaluation** — averaging predictions over a grid of crops (here 50/scale × 3 scales = 150); complementary to dense evaluation via different boundary conditions.
- **Pre-initialisation** — initialising deeper configs' first/last layers from trained net A to stabilise optimisation (later found replaceable by Glorot & Bengio initialisation).
- **Feature extractor / transfer learning** — reusing the ILSVRC-trained net's 4096-D penultimate activations with a linear SVM on new datasets, weights frozen.

## Quotes
> Our main contribution is a thorough evaluation of networks of increasing depth using an architecture with very small (3×3) convolution filters, which shows that a significant improvement on the prior-art configurations can be achieved by pushing the depth to 16–19 weight layers. *(Abstract, p.1)*

> ...such normalisation does not improve the performance on the ILSVRC dataset, but leads to increased memory consumption and computation time. *(§2.1, p.2)*

> This can be seen as imposing a regularisation on the 7 × 7 conv. filters, forcing them to have a decomposition through the 3 × 3 filters (with non-linearity injected in between). *(§2.3, p.3)*

> Notably, we did not depart from the classical ConvNet architecture of LeCun et al. (1989), but improved it by substantially increasing the depth. *(§4.5, p.8)*

> Our results yet again confirm the importance of depth in visual representations. *(§5 Conclusion, p.8)*

## Open Questions
- "The error rate of our architecture saturates when the depth reaches 19 layers" (§4.1) — the paper gives **no cause**, adding only that “even deeper models might be beneficial for larger datasets”, which speculates about a remedy rather than naming dataset size as the reason; [src-resnet-2015](src-resnet-2015.md) later showed the deeper obstacle is optimisation (degradation). Worth a comparison note once a concepts page exists.
- Why does per-class regression beat single-class regression for localisation here when Sermanet et al. found the opposite (Appendix A)? The paper flags the difference without resolving it.
- The pre-initialisation trick was obsoleted within the paper's own revision history (Glorot & Bengio init, §3.1 note) — a nice case study in how fast training folklore moved; the init question returns with [src-batchnorm-2015](src-batchnorm-2015.md) (p06).
- **Cross-page reconciliation (vault bookkeeping)**: the AlexNet page's post-2012 LRN context note, once hedged pending this page's ingest, has since been de-hedged: its Common confusions now cites this page's A-LRN result (§2.1/§4.1) as the in-vault source verification, so nothing on this point remains open.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).

</details>

