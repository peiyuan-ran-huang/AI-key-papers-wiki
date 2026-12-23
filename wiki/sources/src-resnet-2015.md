---
title: "Deep residual learning for image recognition (ResNet)"
type: source
tags: [residual-learning, skip-connection, bottleneck, CNN, CV, image-classification]
created: 2026-06-06
last_updated: 2026-12-23
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-09-24
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-24
sources: [he2016resnet]
citation_key: he2016resnet
arxiv_id: "1512.03385"
year: 2016
category: cv
architecture_family: cnn
paradigm: supervised
task: image-classification
venue: "CVPR 2016 (IEEE Conference on Computer Vision and Pattern Recognition)"
key_innovation: "Residual learning — reformulating each block of layers to fit a residual mapping F(x) = H(x) − x added back to its input through a parameter-free identity shortcut (y = F(x) + x) — which eases the optimization of substantially deeper networks, well-addresses the degradation problem, and lets accuracy improve with considerably increased depth (up to 152 layers on ImageNet); a 1202-layer CIFAR-10 net still trains without optimization difficulty but tests worse than the 110-layer one."
lineage: [simonyan2015vgg]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-24, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Deep Residual Learning for Image Recognition (2016)

*Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research). Published at CVPR 2016; preprint arXiv:1512.03385 (submitted 10 December 2015). Won 1st place in the ILSVRC 2015 classification task, and 1st places in ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation (ILSVRC & COCO 2015).*

## TL;DR
ResNet (Residual Network) is a deep convolutional neural network built from **residual learning**: instead of asking a stack of layers to learn a desired mapping $`\mathcal{H}(x)`$ directly, ResNet makes them learn the *residual* $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ and adds the input back through a parameter-free identity "shortcut," so each block computes $`\mathcal{F}(x) + x`$. This simple reformulation makes very deep networks (152 layers on ImageNet, over 1000 on CIFAR-10) much easier to optimize, **well-addressing** the **degradation** problem — where adding layers to a *plain* network *increases* training error. An ensemble of residual nets reached **3.57% top-5 error** on the ImageNet test set, winning 1st place in the ILSVRC 2015 classification competition; the same learned representations also won the detection, localization, and segmentation tracks. Residual / skip connections have since become a near-universal building block of deep networks — including, directly relevant to this wiki, the [Transformer](src-transformer-2017.md) *(this later-adoption breadth is post-2015 context, not a claim of the 2015/2016 source — see "Why it mattered")*.

## 🎓 For the newcomer

- **Intuition.** Stacking more layers *ought* to make a network strictly more capable: a deeper net can always, in principle, imitate a shallower one by setting its extra layers to do nothing (the identity). Yet in practice, plain deep networks get *worse* at the training task past a certain depth — this is the **degradation** problem, and crucially it is **not** overfitting, because the *training* error itself goes up. ResNet's fix is to make "do nothing" the easy default: each block is wired so its layers only have to learn a small *residual* $`\mathcal{F}(x)`$ — the change to add on top of the input $`x`$ — while $`x`$ itself is carried forward unchanged through a **shortcut connection**. If the best thing a block can do is leave its input alone, it just has to drive $`\mathcal{F}(x)`$ toward zero, which is easier than forcing a stack of nonlinear layers to reproduce the identity from scratch. With this, much deeper networks train successfully and gain accuracy from the added depth — up to 152 layers on ImageNet, which the paper calls "8× deeper than VGG nets"; at the extreme, a 1202-layer CIFAR-10 net still trains but tests worse than a 110-layer one.

- **Prerequisites** (each links to a concept/glossary page, existing or to be written): [convolution](../concepts/convolution.md) / cnn (ResNet is a CNN), [batch normalization](../concepts/normalization.md) (used right after every convolution), relu (the nonlinearity), backpropagation and stochastic-gradient-descent, vanishing-gradient (the problem ResNet is often *wrongly* said to solve — see Common confusions), image-classification / ImageNet. Helpful background: VGGNet (the very-deep plain-CNN design ResNet starts from) and why network depth matters.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Residual learning ≈ modelling change-from-baseline instead of the raw outcome.* In a longitudinal analysis you often model the *change* $`\Delta = \text{post} - \text{pre}`$, carrying the baseline value through and estimating only the increment, rather than re-predicting the whole post-treatment value from scratch. The identity shortcut plays the role of the baseline term (passed through with a fixed weight of 1), and $`\mathcal{F}(x)`$ is the estimated increment. **As an analogy**, learning a small deviation around a known reference is more stable than re-deriving the entire quantity — much as an ANCOVA / change-score model that conditions on baseline is often better behaved than modelling the raw follow-up value.
  - *The degradation problem ≈ a richer model fitting the training data* **worse**. In ordinary least squares, adding predictors can never *increase* training-set error — the bigger model contains the smaller as a special case. A deep plain net violates that intuition: the 34-layer plain net has higher *training* error than the 18-layer one, even though it could in principle represent it. **As an analogy**, this is an *optimization / estimation* failure (the solver cannot find the good solution that provably exists), not a bias–variance / overfitting failure — a useful reminder that "worse fit" can come from the fitting procedure, not the model class.
  - *Identity shortcut ≈ an offset term.* Adding $`x`$ back with a fixed coefficient of 1 is **analogous to** putting an *offset* in a regression — a covariate whose coefficient is pinned, not estimated — so the rest of the block only has to model what the offset does not already explain.

- **Why it mattered.** Before ResNet, simply stacking more layers onto a plain network did not reliably help: the paper shows deeper plain nets reaching *higher* training error than shallower ones (56 vs 20 layers on CIFAR-10, 34 vs 18 on ImageNet), so "deeper" stopped automatically meaning "better." Residual connections made much deeper networks trainable, enabling 100-layer and even 1000-layer networks and first places in the ILSVRC 2015 classification task and in the ImageNet detection, ImageNet localization, COCO detection and COCO segmentation tasks of the ILSVRC & COCO 2015 competitions. More durably, the residual / skip connection became one of the most reused ideas in deep learning: it recurs in later vision models and — directly relevant to this wiki — *inside* the **Transformer**, which wraps every sub-layer in a residual connection ($`\text{LayerNorm}(x + \text{Sublayer}(x))`$). *(The breadth of later adoption is post-2015 history, noted as context — not a claim of the 2015/2016 source itself.)*

## Background
Deep convolutional networks had driven a series of breakthroughs in image classification [22, 21], and evidence showed that network **depth** is of crucial importance — the leading ImageNet results all exploited "very deep" models, "with a depth of sixteen [41] to thirty [16]" layers (§1). This raised the question the paper quotes directly: *"Is learning better networks as easy as stacking more layers?"* Two obstacles stood in the way. The first — **vanishing / exploding gradients** [1, 9] — had been "largely addressed" by normalized initialization [23, 9, 37, 13] and intermediate normalization layers (batch normalization [16]), letting networks with tens of layers start converging for SGD with backpropagation (§1).

The second obstacle is the paper's actual target — the **degradation** problem:

> When deeper networks are able to start converging, a *degradation* problem has been exposed: with the network depth increasing, accuracy gets saturated (which might be unsurprising) and then degrades rapidly. Unexpectedly, such degradation is *not caused by overfitting*, and adding more layers to a suitably deep model leads to *higher training error* … *(§1)*

This is counter-intuitive because a deeper model has a *constructed* solution that should do no worse than its shallower counterpart: copy the shallower layers and set the added layers to identity mappings. The degradation result shows that "our current solvers on hand are unable to find solutions that are comparably good or better than the constructed solution (or unable to do so in feasible time)" (§1). ResNet therefore targets this **optimization** difficulty — *not* vanishing gradients, which the authors explicitly argue is unlikely to be the cause here (§4.1; see Common confusions).

The paper situates **residual representations** in prior work (§2): VLAD [18] and Fisher Vectors [30] encode by residual vectors; multigrid and hierarchical-basis preconditioning methods in low-level vision reformulate problems in terms of residuals between scales, and "these solvers converge much faster than standard solvers that are unaware of the residual nature of the solutions." **Shortcut connections** [2, 34, 49] also have a long history: an early MLP practice adds a linear layer from the network input to the output [34, 49]; in [44, 24] a few intermediate layers are directly connected to auxiliary classifiers (addressing vanishing/exploding gradients); and [39, 38, 31, 47] propose methods for centering layer responses, gradients, and propagated errors, implemented by shortcut connections. Notably, "highway networks" [42, 43] are **concurrent** work that also use shortcut connections — but theirs are *data-dependent* and *gated* (with parameters), and "when a gated shortcut is 'closed' (approaching zero), the layers in highway networks represent non-residual functions." ResNet's identity shortcuts are by contrast *parameter-free* and never closed, so all information is always passed through (§2).

## Method
**Residual learning (§3.1).** Let $`\mathcal{H}(x)`$ be the desired underlying mapping for a few stacked layers ($`x`$ = the input to the first of them). Rather than hope the layers approximate $`\mathcal{H}(x)`$, ResNet explicitly lets them approximate a residual function $`\mathcal{F}(x) := \mathcal{H}(x) - x`$, so the original mapping is recast as $`\mathcal{F}(x) + x`$. The hypothesis is that "it is easier to optimize the residual mapping than to optimize the original, unreferenced mapping. To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers" (§1; §3.1 restates this motivation via the degradation problem).

**Identity mapping by shortcuts (§3.2).** A building block (Fig 2) is defined as (Equation 1):

```math
y = \mathcal{F}(x, \{W_i\}) + x
```

where $`\mathcal{F}`$ is the residual mapping to be learned (for the two-layer example, $`\mathcal{F} = W_2\,\sigma(W_1 x)`$ with $`\sigma`$ = ReLU [29] and biases omitted). The shortcut performs **identity** mapping, and its output is added **element-wise** to $`\mathcal{F}`$; the second nonlinearity $`\sigma(y)`$ is applied *after* the addition. Identity shortcuts "introduce neither extra parameter nor computation complexity" (§3.2) — important for fairly comparing plain and residual nets of identical depth, width, and cost. When the dimensions of $`x`$ and $`\mathcal{F}`$ differ (e.g., changing channels), a linear projection $`W_s`$ matches dimensions (Equation 2):

```math
y = \mathcal{F}(x, \{W_i\}) + W_s x
```

but experiments show the parameter-free identity shortcut is *sufficient* for the degradation problem, so $`W_s`$ "is only used when matching dimensions." $`\mathcal{F}`$ can span two or three layers (more is possible); a single-layer $`\mathcal{F}`$ ($`y = W_1 x + x`$) resembles a linear layer and showed no observed advantage. Although stated for fully-connected layers for simplicity, $`\mathcal{F}`$ applies to convolutional layers, with the addition performed channel by channel on two feature maps.

**Network architectures (§3.3).**
- **Plain baseline** (Fig 3, middle): "mainly inspired by the philosophy of VGG nets [41]." Conv layers are mostly $`3{\times}3`$ and follow two rules — (i) same output feature-map size → same number of filters; (ii) feature-map size halved → number of filters doubled (preserving per-layer time complexity). Downsampling is by stride-2 convolutions; the net ends with global average pooling and a 1000-way fully-connected softmax (34 weighted layers). It has **fewer filters and lower complexity than VGG**: the 34-layer baseline has $`3.6`$ billion FLOPs (multiply-adds), "only 18% of VGG-19 (19.6 billion FLOPs)."
- **Residual network** (Fig 3, right): the same plain net plus shortcut connections. Identity shortcuts (Eqn 1) are used directly when input/output dimensions match (solid lines in Fig 3); when dimensions increase (dotted lines) two options are considered — **(A)** identity shortcut with extra **zero-padding** for the increased dimensions (no extra parameter), or **(B)** the projection shortcut (Eqn 2, $`1{\times}1`$ convolutions). Both use stride 2 where shortcuts span two feature-map sizes.

**Architectures for ImageNet (Table 1).** Building blocks are shown in brackets with the number of blocks stacked; in **all five** architectures a $`3{\times}3`$ max-pool with stride 2 follows conv1 (the $`7{\times}7`$) and precedes conv2_x, and downsampling is performed by `conv3_1`, `conv4_1`, `conv5_1` with stride 2:

| layer name | output size | 18-layer | 34-layer | 50-layer | 101-layer | 152-layer |
|---|---|---|---|---|---|---|
| conv1 | 112×112 | 7×7, 64, stride 2 | (same) | (same) | (same) | (same) |
| conv2_x | 56×56 | [3×3, 64; 3×3, 64] ×2 | [3×3, 64; 3×3, 64] ×3 | [1×1, 64; 3×3, 64; 1×1, 256] ×3 | [1×1, 64; 3×3, 64; 1×1, 256] ×3 | [1×1, 64; 3×3, 64; 1×1, 256] ×3 |
| conv3_x | 28×28 | [3×3, 128; 3×3, 128] ×2 | [3×3, 128; 3×3, 128] ×4 | [1×1, 128; 3×3, 128; 1×1, 512] ×4 | [1×1, 128; 3×3, 128; 1×1, 512] ×4 | [1×1, 128; 3×3, 128; 1×1, 512] ×8 |
| conv4_x | 14×14 | [3×3, 256; 3×3, 256] ×2 | [3×3, 256; 3×3, 256] ×6 | [1×1, 256; 3×3, 256; 1×1, 1024] ×6 | [1×1, 256; 3×3, 256; 1×1, 1024] ×23 | [1×1, 256; 3×3, 256; 1×1, 1024] ×36 |
| conv5_x | 7×7 | [3×3, 512; 3×3, 512] ×2 | [3×3, 512; 3×3, 512] ×3 | [1×1, 512; 3×3, 512; 1×1, 2048] ×3 | [1×1, 512; 3×3, 512; 1×1, 2048] ×3 | [1×1, 512; 3×3, 512; 1×1, 2048] ×3 |
| | 1×1 | average pool, 1000-d fc, softmax | (same) | (same) | (same) | (same) |
| **FLOPs** | | $`1.8{\times}10^9`$ | $`3.6{\times}10^9`$ | $`3.8{\times}10^9`$ | $`7.6{\times}10^9`$ | $`11.3{\times}10^9`$ |

**Implementation for ImageNet (§3.4).** Image resized with its shorter side randomly sampled in $`[256, 480]`$ for scale augmentation [41]; a $`224{\times}224`$ crop randomly sampled from an image or its horizontal flip, with the per-pixel mean subtracted; standard colour augmentation [21]. **Batch normalization** [16] is applied right after each convolution and before activation. Weights initialized as in [13]; all plain/residual nets trained from scratch. SGD with mini-batch size 256; learning rate starts at 0.1 and is divided by 10 when the error plateaus; trained for up to $`60{\times}10^4`$ iterations; weight decay 0.0001, momentum 0.9; **no dropout**. Testing uses standard 10-crop testing [21]; for best results, the fully-convolutional form averages scores at multiple scales (shorter side in $`\{224, 256, 384, 480, 640\}`$).

**Deeper bottleneck architectures (§4.1).** For the 50/101/152-layer nets, each residual function $`\mathcal{F}`$ uses a 3-layer **bottleneck** stack — $`1{\times}1`$, $`3{\times}3`$, $`1{\times}1`$ convolutions (Fig 5) — where the $`1{\times}1`$ layers reduce then restore dimensions, leaving the $`3{\times}3`$ a bottleneck with smaller input/output dimensions (both designs have similar time complexity). Parameter-free identity shortcuts are "particularly important for the bottleneck architectures": replacing the identity shortcut with a projection there would double the time complexity and model size, since the shortcut connects to the two high-dimensional ends. The 50-layer ResNet replaces each 2-layer block in the 34-layer net with this 3-layer bottleneck (using option B) → $`3.8`$ billion FLOPs; the 101- and 152-layer ResNets stack more 3-layer blocks. The 152-layer net ($`11.3`$ billion FLOPs) "still has *lower* complexity than VGG-16/19 nets (15.3/19.6 billion FLOPs)."

## Results
**ImageNet classification (§4.1).** Evaluated on ImageNet 2012 (1000 classes; 1.28 million training, 50k validation, 100k test images); top-1 and top-5 error.

**Table 2 — Top-1 error (%), 10-crop testing, ImageNet validation** (here the ResNets have *no extra parameter* vs their plain counterparts):

| | plain | ResNet |
|---|---|---|
| 18 layers | 27.94 | 27.88 |
| 34 layers | 28.54 | **25.03** |

Three observations (Table 2 + Fig 4): **(1)** with residual learning the situation is reversed — the 34-layer ResNet is better than the 18-layer ResNet (by 2.8%; $`27.88 \to 25.03`$), with considerably lower training error that generalizes to validation → the degradation problem is "well addressed in this setting" and accuracy gains *are* obtained from increased depth; **(2)** the 34-layer ResNet reduces top-1 error by **3.5%** (absolute points) compared with plain-34 ($`28.54 \to 25.03`$), verifying residual learning on extremely deep systems; **(3)** the 18-layer plain and residual nets are comparably accurate, but the 18-layer ResNet **converges faster** — when the net is "not overly deep," the SGD solver still finds good solutions for the plain net, and ResNet eases optimization by faster early convergence.

The 34-layer plain net has higher *training* error throughout training, even though the 18-layer plain net's solution space is a subspace of the 34-layer one (degradation). The authors argue this is "*unlikely* to be caused by vanishing gradients": the plain nets are trained with BN (forward signals have non-zero variances) and the backward gradients were verified to "exhibit healthy norms" — so "neither forward nor backward signals vanish." They conjecture that "the deep plain nets may have exponentially low convergence rates" (§4.1).

**Table 3 — Error (%), 10-crop testing, ImageNet validation:**

| model | top-1 err | top-5 err |
|---|---|---|
| VGG-16 [41] | 28.07 | 9.33 |
| GoogLeNet [44] | — | 9.15 |
| PReLU-net [13] | 24.27 | 7.38 |
| plain-34 | 28.54 | 10.02 |
| ResNet-34 A | 25.03 | 7.76 |
| ResNet-34 B | 24.52 | 7.46 |
| ResNet-34 C | 24.19 | 7.40 |
| ResNet-50 | 22.85 | 6.71 |
| ResNet-101 | 21.75 | 6.05 |
| ResNet-152 | **21.43** | **5.71** |

Shortcut options (§4.1): **A** = zero-padding shortcuts for increasing dimensions, all parameter-free; **B** = projection shortcuts for increasing dimensions, others identity; **C** = all shortcuts projections. Results: $`C > B > A`$ by small margins; "the small differences among A/B/C indicate that projection shortcuts are not essential for addressing the degradation problem," so option C is *not* used (to cut memory/time/model size) and **B is the default** for the deeper nets.

**Table 4 — single-model error (%), ImageNet validation** (except † reported on the test set):

| method | top-1 err | top-5 err |
|---|---|---|
| VGG [41] (ILSVRC'14) | — | 8.43† |
| GoogLeNet [44] (ILSVRC'14) | — | 7.89 |
| VGG [41] (v5) | 24.4 | 7.1 |
| PReLU-net [13] | 21.59 | 5.71 |
| BN-inception [16] | 21.99 | 5.81 |
| ResNet-34 B | 21.84 | 5.71 |
| ResNet-34 C | 21.53 | 5.60 |
| ResNet-50 | 20.74 | 5.25 |
| ResNet-101 | 19.87 | 4.60 |
| ResNet-152 | **19.38** | **4.49** |

The 152-layer ResNet has a single-model top-5 validation error of **4.49%**, which "outperforms all previous ensemble results" (§4.1).

**Table 5 — ensembles, top-5 error (%) on the ImageNet test set.** ResNet (ILSVRC'15): **3.57%**. This combined "six models of different depth" (only two 152-layer at the time of submission) and **won 1st place in ILSVRC 2015**.

> **Three look-alike numbers, kept distinct.** **3.57%** = the *ensemble* top-5 error on the *test* set (Table 5). **4.49%** = the *single-model* 152-layer top-5 error on the *validation* set (Table 4). **3.5%** = the *reduction* in top-1 error of ResNet-34 over plain-34 (§4.1). They are three different quantities — conflating them is a common error (see Common confusions).

**CIFAR-10 (§4.2).** Architecture: inputs $`32{\times}32`$ (per-pixel mean subtracted); first layer $`3{\times}3`$ conv; then $`6n`$ layers of $`3{\times}3`$ convs on feature maps of sizes $`\{32, 16, 8\}`$ ($`2n`$ layers each), with filters $`\{16, 32, 64\}`$; subsampling by stride-2 convs; global average pooling, 10-way fc, softmax — $`6n{+}2`$ stacked weighted layers; identity shortcuts only (option A). Training: weight decay 0.0001, momentum 0.9, init [13], BN, no dropout, mini-batch 128 on two GPUs; LR 0.1, ÷10 at 32k and 48k iterations, terminate at 64k (45k/5k train/val split); data augmentation = 4 pixels padded on each side + a $`32{\times}32`$ crop sampled from the padded image or its horizontal flip. The 110-layer net ($`n{=}18`$): an initial LR of 0.1 is "slightly too large to start converging," so they warm up at 0.01 until training error is below 80% (~400 iterations), then return to 0.1.

**Table 6 — classification error (%) on the CIFAR-10 test set:**

| method | # layers | # params | error (%) |
|---|---|---|---|
| Maxout [10] | | | 9.38 |
| NIN [25] | | | 8.81 |
| DSN [24] | | | 8.22 |
| FitNet [35] | 19 | 2.5M | 8.39 |
| Highway [42, 43] | 19 | 2.3M | 7.54 (7.72 ± 0.16) |
| Highway [42, 43] | 32 | 1.25M | 8.80 |
| ResNet | 20 | 0.27M | 8.75 |
| ResNet | 32 | 0.46M | 7.51 |
| ResNet | 44 | 0.66M | 7.17 |
| ResNet | 56 | 0.85M | 6.97 |
| ResNet | 110 | 1.7M | **6.43 (6.61 ± 0.16)** |
| ResNet | 1202 | 19.4M | 7.93 |

The 110-layer ResNet (1.7M params, 6.43% error) is "among the state-of-the-art results" and has *fewer* parameters than FitNet and Highway. The aggressively deep **1202-layer** net ($`n{=}200`$) shows "*no optimization difficulty*" (training error <0.1%), but its test error (7.93%) is *worse* than the 110-layer's — argued to be **overfitting**: the 1202-layer net "may be unnecessarily large (19.4M) for this small dataset" (the authors' hedge, preserved), with no maxout/dropout regularization applied (§4.2).

**Analysis of layer responses (Fig 7).** The standard deviations of layer responses (each $`3{\times}3`$ layer, after BN and before the nonlinearity) are "generally smaller" for ResNets than for plain counterparts, supporting the basic motivation (§3.1) that "the residual functions might be generally closer to zero than the non-residual functions." Deeper ResNets have smaller magnitudes of responses (§4.2).

**Object detection on PASCAL VOC & MS COCO (§4.3; Tables 7–8).** Using Faster R-CNN [32] as the detector and *only* replacing VGG-16 with ResNet-101:
- **PASCAL VOC (mAP %, Table 7):** VGG-16 = 73.2 (VOC07 test, 07+12 training) / 70.4 (VOC12 test, 07++12); ResNet-101 = **76.4 / 73.8**.
- **MS COCO validation set (mAP %, Table 8):** VGG-16: mAP@.5 = 41.5, mAP@[.5, .95] = 21.2; ResNet-101: **48.4 / 27.2**. On COCO's standard metric (mAP@[.5, .95]) this is a **6.0-point** absolute increase ($`21.2 \to 27.2`$) — "a 28% relative improvement, solely contributed by the features learned by the better network" (Appendix A's discussion of Table 8, p.10). The paper states the same point in its section summary as two separate sentences: "which is a 28% relative improvement. This gain is solely due to the learned representations."

**Competition results (abstract / §4.3 / appendices).** Deep residual nets won **1st place in ILSVRC 2015 classification** (3.57% ensemble top-5) and 1st places in **ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation** (ILSVRC & COCO 2015). The appendices report the detection/localization improvement sweeps (box refinement, global context, multi-scale testing) used for the competitions; headline figures: COCO detection ensemble reaches 37.4% mAP@[.5, .95] on test-dev (Table 9); ImageNet localization top-5 error is reduced to **9.0%** on the test set (ensemble; Table 14), a "64% relative reduction" over the ILSVRC'14 winner; ImageNet detection ensemble reaches 62.1% mAP@.5 on the DET test set, winning "by 8.5 points (absolute)" (Table 12). *(The appendix tables A/B/C are summarized here in prose rather than transcribed cell-by-cell — a deliberate ingest scope decision, recorded in `wiki/log.md`'s p04 Tier-1 entry.)*

## Figures
> Figure images extracted **2026-06-06** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`, Docling 2.94.0); manifest: `wiki/source-figures/src-resnet-2015/manifest.json`. Every embedded image was **visually verified** against its caption at backfill time; `raw/` files are extractor ground-truth (never hand-edited). *Extractor-caption note (verified visually)*: the manifest's idx-3 entry carries a **mis-associated caption** ("Table 1 …" — Docling attached the adjacent table's caption to this picture), but the image `raw/fig-04-page-5.png` is in fact **Figure 4** (training curves on ImageNet). The manifest is preserved untouched as extractor ground-truth; the verified mapping is recorded here and in `wiki/log.md`. (Table 1 itself is transcribed as markdown in `## Method` — no image needed.)

- **Figure 1 — the degradation problem on CIFAR-10.** Training error (left) and test error (right) of 20-layer vs 56-layer *plain* networks: the deeper (56-layer) net has *higher* training **and** test error — degradation, not overfitting.
  *Figure omitted in the public edition; see Figure 1 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 1.*
- **Figure 2 — a residual learning building block.** Two weight layers compute $`\mathcal{F}(x)`$; an identity shortcut carries $`x`$ around them; the two are added ($`\mathcal{F}(x) + x`$) and passed through ReLU.
  *Figure omitted in the public edition; see Figure 2 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 2.*
- **Figure 3 — example architectures for ImageNet.** Left: VGG-19 (19.6 billion FLOPs). Middle: a 34-layer plain net (3.6 billion FLOPs). Right: a 34-layer residual net (3.6 billion FLOPs); solid shortcuts are identity, dotted shortcuts increase dimensions.
  *Figure omitted in the public edition; see Figure 3 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 3.*
- **Figure 4 — training on ImageNet.** Thin curves = training error, bold = validation error (center crops). Left: plain-18 vs plain-34 (the deeper plain net is worse — degradation). Right: ResNet-18 vs ResNet-34 (the deeper ResNet is better).
  *Figure omitted in the public edition; see Figure 4 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 4. (Extractor mis-associated this image's manifest caption with Table 1 — see the note above; the image is visually verified as Fig 4.)*
- **Figure 5 — a deeper "bottleneck" building block.** Left: a basic $`3{\times}3 + 3{\times}3`$ block (for ResNet-34). Right: a $`1{\times}1, 3{\times}3, 1{\times}1`$ bottleneck block (for ResNet-50/101/152), reducing then restoring dimensions around the $`3{\times}3`$.
  *Figure omitted in the public edition; see Figure 5 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 5.*
- **Figure 6 — training on CIFAR-10.** Dashed = training error, bold = test error. Left: plain nets (plain-110 error >60%, not displayed). Middle: ResNets (20/32/44/56/110). Right: ResNet-110 vs ResNet-1202.
  *Figure omitted in the public edition; see Figure 6 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 6.*
- **Figure 7 — standard deviations of layer responses on CIFAR-10** (each $`3{\times}3`$ layer, after BN, before nonlinearity), shown in original order (top) and sorted by magnitude (bottom): ResNets have generally smaller responses than plain nets.
  *Figure omitted in the public edition; see Figure 7 in the [original paper](https://arxiv.org/abs/1512.03385).*
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 7.*

## Key innovation
**Residual learning via identity shortcut connections.** Reformulating each block to fit $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ and computing $`\mathcal{F}(x) + x`$ turns "learn the whole mapping" into "learn the deviation from the input." The shortcut that carries $`x`$ forward is a plain **identity** (element-wise addition) that adds "neither extra parameter nor computation complexity", so with identity shortcuts (zero-padding where dimensions increase — the paper's option A) a residual net and its plain counterpart have the same parameters, depth, width and computational cost "(except for the negligible element-wise addition)" — which lets the paper fairly compare them (Table 2, Fig 4), a comparison it says "verifies the effectiveness of residual learning on extremely deep systems". (ResNet-50/101/152 instead use projection shortcuts where dimensions increase, option B.) Two consequences set it apart: (1) the **degradation** problem is well-addressed, so accuracy now *increases* with depth instead of saturating then falling (up to 152 layers on ImageNet and 110 on CIFAR-10), and even a 1202-layer CIFAR net trains without optimization difficulty, though it tests worse than the 110-layer net (7.93% vs 6.43%, which the authors attribute to overfitting); (2) for very deep nets, the **bottleneck** ($`1{\times}1, 3{\times}3, 1{\times}1`$) block keeps the parameter-free shortcut economical. The result is both a competition-winning model family (ResNet-18/34/50/101/152) and a reusable primitive: the residual / skip connection. *(Its later propagation throughout deep learning is post-2015 history, noted as context in "Why it mattered" — not a claim of the source.)*

## Lineage
**Builds on** — ResNet's plain baseline is explicitly "mainly inspired by the philosophy of VGG nets" ([src-vggnet-2014](src-vggnet-2014.md) (builds-on)) which is the one derivation the paper predicates of its classification architecture and the only key in the `lineage:` frontmatter. **Scope of that negative, stated 2026-09-24** (sections read: §1–§4 and Appendices A–C): the appendices attach derivation-flavoured predicates to prior detection and localization systems, among them "our detection method based on the baseline Faster R-CNN [32] system", "We adopt the idea of “Networks on Conv feature maps” (NoC) [33]", "Our box refinement partially follows the iterative localization in [6]", and "Our localization algorithm is based on the RPN framework of [32] with a few modifications". Further sites attach "following", "adopt", "as in" or "motivated by" to procedures and strategies ([40, 41], [33], [8], and the §4.2 CIFAR augmentation of [24]). None of these emits a key. The four quoted sit inside the detection and localization systems built to demonstrate the residual networks on other tasks — the substrate shape that `_meta/decisions/0019` places in the *merely uses* class. Faster R-CNN and the RPN framework are, in addition, named architectures the paper modifies and trains itself, constituents under `_meta/decisions/0024`'s 2026-09-24 applied case; the NoC idea is adopted into that detection system, and the box refinement *follows* a procedure. **Batch normalization was withdrawn from `lineage:` 2026-08-27**: the paper's own sentence is "We adopt batch normalization (BN) [16] right after each convolution and before activation, following [16]" — an ingredient *adopted* and a procedure *followed*, both the *merely uses* class under §2's emission criterion, which excludes a component instantiated off the shelf **however central it is** to making these depths trainable. The relationship is real and is recorded where it belongs, typed `uses` in `## Connections` ([src-batchnorm-2015](src-batchnorm-2015.md) (uses)) — both loci now agree. (Its broader CV context includes the ImageNet-CNN lineage from AlexNet [21] and a contrast with the depth strategy of GoogLeNet [44] — captured in `## Connections` rather than as lineage entries, since "builds on a component / design philosophy" differs from "descends from that architecture.")

**Led to** — within this vault, the residual connection ResNet introduces is reused directly by the **Transformer**, which wraps every sub-layer in $`\text{LayerNorm}(x + \text{Sublayer}(x))`$ and cites ResNet for it ([src-transformer-2017](src-transformer-2017.md) (led-to)). The stage-1 dVAE encoder/decoder of [DALL-E](src-dall-e-2021.md) are convolutional ResNets ([src-dall-e-2021](src-dall-e-2021.md) (led-to)) — cited there via the identity-mappings refinement (He et al. 2016, "Identity mappings in deep residual networks", this paper's follow-up; the distinction is preserved on that page). ResNet is also the standard **encoder backbone** reused by later vision models in this vault: the contrastive self-supervised frameworks [MoCo](src-moco-2019.md) and [SimCLR](src-simclr-2020.md) both use a ResNet-50 as their encoder $`f(\cdot)`$ ([src-moco-2019](src-moco-2019.md) (led-to), [src-simclr-2020](src-simclr-2020.md) (led-to)), and [DiT](src-dit-2023.md)'s adaLN-Zero block uses an identity-init idea that DiT credits to “prior work on ResNets” generically, naming **Goyal et al. [13]** (*Accurate, large minibatch SGD*) as its example rather than this paper ([src-dit-2023](src-dit-2023.md) (relates-to) — **attribution corrected and verb retyped 2026-08-19**; this read “borrows ResNet's zero-initialized-residual (identity-init) trick”, which credits this paper with a technique DiT does not cite it for; DiT cites ResNet [15] twice, once as the convolutional contrast to ViTs and once to describe the prior diffusion U-Net as “comprised primarily of ResNet [15] blocks” — *corrected 2026-09-24 from “DiT cites ResNet only as a performance contrast”*). Its CNN-backbone dominance for vision was eventually displaced by the pure-transformer [ViT](src-vit-2020.md) (a contrast, not a descent — see Connections). Beyond the seed set, residual/skip connections became standard in subsequent CNNs and many later architectures (post-2015 history, noted as context).

## Connections
- [src-vggnet-2014](src-vggnet-2014.md) (builds-on) — the very-deep $`3{\times}3`$-conv "plain" design ResNet starts from and compares against (ResNet-34 baseline = 18% of VGG-19's FLOPs).
- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) — BN is applied right after each convolution and before activation; because these plain nets are BN-trained (BN ensures non-zero forward variance, and the authors verify healthy backward gradient norms), the authors argue the degradation problem is *unlikely* to be caused by vanishing gradients.
- [src-googlenet-2014](src-googlenet-2014.md) (contrasts-with) — a contemporary "go deeper" approach (inception modules) compared in Tables 3–4; a different route to depth than residual learning.
- [src-alexnet-2012](src-alexnet-2012.md) (uses) — the deep-CNN-for-ImageNet origin, but what ResNet takes from it is **procedure, not architecture**: per-pixel mean subtraction, the standard colour augmentation ("The standard color augmentation in [21] is used"), and standard 10-crop testing. **Retyped from `builds-on` 2026-08-26; its justification corrected 2026-08-27** — reference [21] is cited **six** times in the running text, and the two classes are different. **Four** are procedure or convention ("Our implementation for ImageNet follows the practice in [21, 41]", the per-pixel mean subtraction, "The standard color augmentation in [21] is used", and "we adopt the standard 10-crop testing [21]"); **two** are historical credit in the Introduction ("Deep convolutional neural networks [22, 21] have led to a series of breakthroughs for image classification [21, 50, 40]"). Both classes are excluded under §2 — *merely uses* and a framing/credit reference — so no `lineage` key is emitted and the typed verb must not assert one; `## Lineage` above already records this withhold explicitly. (This read "every mention of [21] in the paper is a *we adopt* or *is used*", which the two Introduction citations falsify. The withhold is unaffected — both classes exclude — but the justification was over-broad and is replaced by the count.)
- [src-transformer-2017](src-transformer-2017.md) (led-to) — residual connections are reused inside the Transformer's sub-layers.
- [src-dall-e-2021](src-dall-e-2021.md) (led-to) — DALL-E's stage-1 dVAE encoder/decoder are convolutional ResNets, cited there via the identity-mappings refinement (He et al. 2016, "Identity mappings in deep residual networks", this paper's follow-up).
- [src-moco-2019](src-moco-2019.md) (led-to) — MoCo uses a ResNet as its query/key encoder backbone (the framework is encoder-agnostic, but all experiments use ResNet).
- [src-simclr-2020](src-simclr-2020.md) (led-to) — SimCLR uses a ResNet-50 as its base encoder $`f(\cdot)`$ (encoder-agnostic; all experiments use ResNet-50 and width-scaled variants).
- [src-dit-2023](src-dit-2023.md) (relates-to) — DiT's adaLN-Zero block starts each transformer block as the identity function. **Attribution corrected and verb retyped 2026-08-19**: this read “borrows ResNet's zero-initialized-residual (identity-init) trick”. DiT credits “prior work on ResNets” generically and names **Goyal et al. [13]** as its example; it cites ResNet [15] twice, both on its p.2 — once as the convolutional contrast to ViTs and once to describe the inherited U-Net as “comprised primarily of ResNet [15] blocks” — and never for the identity-init idea. *(Corrected 2026-09-24: this said “only as a performance contrast”.)*
- [src-vit-2020](src-vit-2020.md) (contrasts-with) — the CNN backbone ViT benchmarks against (as "BiT" ResNets) and ultimately displaces as the default vision backbone.
- [residual-connection](../concepts/residual-connection.md) (introduces), skip-connection (uses), bottleneck-block (introduces), degradation-problem (addresses) — supporting concepts.

## Common confusions
- **"ResNet solves the vanishing-gradient problem."** This is the most common misattribution. The paper treats vanishing/exploding gradients as a *separate*, already-"largely addressed" problem (via normalized init + BN), and argues the degradation it targets is "unlikely to be caused by vanishing gradients," explicitly verifying that forward and backward signals do *not* vanish under BN (§1, §4.1). ResNet addresses the **degradation / optimization** problem of deep *plain* nets. (Skip connections *do* also improve gradient flow — a property emphasized more by *later* work — but that is not the original paper's framing.)
- **Original (post-activation) vs pre-activation ResNet.** *This* paper applies the second ReLU *after* the addition ($`\sigma(\mathcal{F}(x) + x)`$). The "pre-activation" identity-mapping variant (BN→ReLU *before* each conv, with a clean identity shortcut) is a **separate, later 2016 paper** ("Identity Mappings in Deep Residual Networks", He et al.) — do not attribute it to this paper.
- **Identity (option A) vs projection (option B/C) shortcuts.** Identity shortcuts are parameter-free (zero-padding for dimension increases); projection shortcuts ($`1{\times}1`$ conv) add parameters. The paper finds "projection shortcuts are not essential for addressing the degradation problem" (the small A/B/C differences). The ResNet-34 comparison of Table 2 / Fig 4 and every CIFAR-10 model use option A; ResNet-50/101/152 use option B (projections only for increasing dimensions); option C is not used after the Table 3 comparison.
- **Basic block vs bottleneck block.** ResNet-18/34 use 2-layer *basic* blocks ($`3{\times}3 + 3{\times}3`$); ResNet-50/101/152 use 3-layer *bottleneck* blocks ($`1{\times}1 + 3{\times}3 + 1{\times}1`$). "ResNet-50" without qualification means the bottleneck variant.
- **3.57% vs 4.49% vs 3.5%.** See the boxed note in Results — ensemble-test top-5, single-model-validation top-5, and the top-1 *reduction*, respectively. Three different quantities.
- **"ResNet" is a family, not one network.** Depths 18/34/50/101/152 on ImageNet and 20–1202 on CIFAR-10 are all "ResNets"; the 152-layer ImageNet model is the headline but not the only one.

## Glossary terms
- **Residual learning / residual function** — learning $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ (the deviation from the input) instead of $`\mathcal{H}(x)`$ directly.
- **Identity shortcut / skip connection** — the parameter-free path that carries $`x`$ around a block and adds it to $`\mathcal{F}(x)`$ (element-wise).
- **Projection shortcut** ($`W_s`$, a $`1{\times}1`$ convolution) — used only to match dimensions when channel count changes (Eqn 2).
- **Residual block (basic)** — 2-layer $`3{\times}3 + 3{\times}3`$ block (ResNet-18/34).
- **Bottleneck block** — 3-layer $`1{\times}1, 3{\times}3, 1{\times}1`$ block that reduces then restores dimensions (ResNet-50/101/152).
- **Degradation problem** — accuracy of *plain* nets saturates and then *worsens* (higher training error) with depth; not overfitting.
- **FLOPs** — floating-point operations (multiply-adds) measuring per-image compute; e.g., 152-layer ResNet = $`11.3{\times}10^9`$.
- **top-1 / top-5 error** — fraction of images whose true label is not the model's single best / not among its 5 best predictions.
- **10-crop testing** — averaging predictions over 10 crops of each test image [21].
- **Global average pooling** — averaging each final feature map to one value before the classifier (replaces large fully-connected layers).

## Quotes
> Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. *(Abstract, p.1)*

> We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. *(Abstract, p.1)*

> Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error … *(§1 Introduction, p.1)*

> To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers. *(§1 Introduction, p.2)*

## Open Questions
- The paper conjectures that deep plain nets "may have exponentially low convergence rates" but leaves "the reason for such optimization difficulties" for future study (§4.1) — what is the actual mechanism behind degradation?
- Why does the 1202-layer net overfit while the 110-layer net does not, and would stronger regularization (maxout/dropout) close the gap? The authors note they deliberately did not pursue this (§4.2).
- **Citation-key reconciliation** (vault bookkeeping, not a paper question): RESOLVED — both `lineage:` keys are now reconciled to their ingested pages' author-based `citation_key`s. `vggnet2014` → `simonyan2015vgg` (2026-06-06, lint-driven maintenance); `batchnorm2015` → `ioffe2015batchnorm` (2026-06-09, after BatchNorm was ingested as p06, `status: cross-verified`, `year: 2015`). The stable graph links in `## Lineage` / `## Connections` use slug wikilinks and were unaffected throughout. **Superseded in part 2026-08-27**: `ioffe2015batchnorm` was withdrawn from `lineage:` altogether (see `## Lineage`), so "both keys" describes the array as it stood in June 2026, not as it stands now — the reconciliation itself happened as recorded.
- **Slug / year divergence** (noted for transparency): this page's `year` is **2016** (CVPR publication, matching the constitution's `he2016resnet` citation-key example), while the slug is `src-resnet-2015` (the arXiv-appearance year). This is a deliberate preprint-vs-venue distinction, not an inconsistency to "fix." (CVPR 2016 as the publication venue is an externally-verified fact — the paper won the CVPR 2016 Best Paper Award — and is **not** stated in the arXiv preprint that is this page's source file; the GPT-5.5 cross-model audit correctly flagged the venue as external to the source, which this note makes explicit.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-09 — `lineage:` citation-key reconciliation: stale provisional key `batchnorm2015` → `ioffe2015batchnorm` (BatchNorm now ingested as p06, `status: ai-verified`; verified against that page's own `citation_key`), completing the same-class fix as the 2026-06-06 `vggnet2014` → `simonyan2015vgg` reconciliation. `last_updated` 2026-06-07 → 2026-06-09; status stays `ai-verified` (bookkeeping fix, not a content change — the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign; the four AI-audit fields are preserved).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-resnet-2015-reverify.md`). All numbers/tables/figures/metadata re-verified clean; 4 quote-fidelity fixes applied, each verified against the visual PDF render (p.2) before editing: (1) Background §1 quote extended to include the source's own hedge parenthetical "(or unable to do so in feasible time)"; (2) newcomer Intuition — "far easier" → "easier" (the paper's unmodified comparative, §1); (3) Method — the "easier to optimize the residual mapping … To the extreme …" passage is verbatim from §1 (sole occurrence, visually confirmed on p.2), not §3.1: attribution corrected to "(§1; §3.1 restates this motivation via the degradation problem)" [orchestrator-added finding — the same passage was mis-attributed in two places]; (4) Quotes — fourth entry locator corrected "§3.1 Residual Learning, p.2–3" → "§1 Introduction, p.2". No numeric, identifier, or attribution-of-authorship changes. Status stays `ai-verified`; the four AI-audit fields are preserved (fixes restore source fidelity; changed spans re-checked verbatim against the source extract + cross-model spot-check logged in the report).
- [maintenance] 2026-06-12 — reciprocal lineage backfill: added [src-dall-e-2021](src-dall-e-2021.md) (led-to) to `## Lineage` (Led to) AND `## Connections`, per this page's existing both-section led-to pattern (cf. the Transformer link). Reciprocates DALL-E's already-audited builds-on (`lineage:` entry `he2016resnet`; that page records the dVAE encoder/decoder as convolutional ResNets, cited via the identity-mappings refinement — He et al. 2016, "Identity mappings in deep residual networks" — the follow-up to this paper; that distinction is carried into the link wording here) — Gate-3 c1ee8292 carried-forward Minor #3 from the p19 iteration. Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the four AI-audit fields preserved (the relationship itself was verified on the descendant page by the p19 Gate 1+3 audits; the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign).
- [maintenance] 2026-06-21 — reciprocal backlink backfill (batched reciprocity pass, /auto-run item 1, drain 1/5): added four `## Connections` entries + an encoder-backbone sentence in `## Lineage` (Led to), linking the four newer vault pages that reference ResNet — [MoCo](src-moco-2019.md) (led-to, ResNet encoder backbone), [SimCLR](src-simclr-2020.md) (led-to, ResNet-50 encoder), [DiT](src-dit-2023.md) (led-to, adaLN-Zero borrows the zero-init-residual identity trick), and [ViT](src-vit-2020.md) (contrasts-with, the CNN backbone ViT benchmarks against and displaces). Each reciprocates an already-audited forward link on the descendant page (MoCo/SimCLR/DiT forward-link builds-on; ViT forward-links contrasts-with — verbs mirrored for reciprocity). Navigational links only; no fact, number, equation, or citation on this page changed. `last_updated` 2026-06-16 → 2026-06-21; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit per the §6 editor-requeue duty (see the pending-verification queue + the re-audit reports).

</details>

