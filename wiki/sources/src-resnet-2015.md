---
title: "Deep residual learning for image recognition (ResNet)"
type: source
tags: [residual-learning, skip-connection, bottleneck, CNN, CV, image-classification]
created: 2026-06-06
last_updated: 2026-12-29
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
sources: [he2016resnet]
citation_key: he2016resnet
arxiv_id: "1512.03385"
year: 2016
category: cv
architecture_family: cnn
paradigm: supervised
task: image-classification
venue: "CVPR 2016 (IEEE Conference on Computer Vision and Pattern Recognition)"
key_innovation: "Residual learning — reformulating each block of layers to fit a residual mapping F(x) = H(x) − x added back to its input through a parameter-free identity shortcut (y = F(x) + x) — which eases the optimization of substantially deeper networks, addresses the degradation problem, and lets accuracy improve with considerably increased depth (up to 152 layers on ImageNet); a 1202-layer CIFAR-10 net still trains without optimization difficulty but tests worse than the 110-layer one."
lineage: [simonyan2015vgg]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Deep Residual Learning for Image Recognition (2016)

*Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun (Microsoft Research). Published at CVPR 2016; preprint arXiv:1512.03385 (submitted 10 December 2015). Won 1st place in the ILSVRC 2015 classification task, and 1st places in ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation (ILSVRC & COCO 2015).*

## TL;DR
ResNet (Residual Network) is a deep convolutional neural network built from **residual learning**: instead of asking a stack of layers to learn a desired mapping $`\mathcal{H}(x)`$ directly, ResNet makes them learn the *residual* $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ and adds the input back through a parameter-free identity "shortcut," so each block computes $`\mathcal{F}(x) + x`$. This simple reformulation makes very deep networks (152 layers on ImageNet, over 1000 on CIFAR-10) easier to optimize and addresses the **degradation** problem — where adding layers to a *plain* network *increases* training error. An ensemble of residual nets reached **3.57% top-5 error** on the ImageNet test set, winning 1st place in the ILSVRC 2015 classification competition; residual nets were also the foundation of the authors' entries that won 1st place in ImageNet detection, ImageNet localization, COCO detection and COCO segmentation. Residual connections (skip connections that *add* the input back) have since become a near-universal building block of deep networks — including, directly relevant to this wiki, the [Transformer](src-transformer-2017.md) *(this later-adoption breadth is post-2015 context, not a claim of the 2015/2016 source — see "Why it mattered")*.

## 🎓 For the newcomer

- **Intuition.** Stacking more layers *ought* to do no harm: a deeper net can always, in principle, imitate a shallower one by setting its extra layers to do nothing (the identity). Yet in practice, plain deep networks get *worse* at the training task past a certain depth — this is the **degradation** problem, and crucially it is **not** overfitting, because the *training* error itself goes up. ResNet's fix is to make "do nothing" the easy default: each block is wired so its layers only have to learn a small *residual* $`\mathcal{F}(x)`$ — the change to add on top of the input $`x`$ — while $`x`$ itself is carried forward unchanged through a **shortcut connection**. If the best thing a block can do is leave its input alone, it just has to drive $`\mathcal{F}(x)`$ toward zero; the authors' hypothesis is that this is easier than fitting the identity with a stack of nonlinear layers (§1). They do not expect real blocks to do nothing: the best mapping is unlikely to be exactly the identity, but if it lies closer to the identity than to a zero mapping, a small change on top of the input should be easier to find than a whole new function (§3.1). With this, much deeper networks train successfully and gain accuracy from the added depth — up to 152 layers on ImageNet, which the paper calls "8× deeper than VGG nets"; at the extreme, a 1202-layer CIFAR-10 net still trains but tests worse than a 110-layer one.

- **Prerequisites**: [convolution](../concepts/convolution.md) / cnn (ResNet is a CNN), [batch normalization](../concepts/normalization.md) (used right after every convolution), relu (the nonlinearity), backpropagation and stochastic-gradient-descent, vanishing-gradient (a different problem from the one this paper sets out to solve — see Common confusions), image-classification / ImageNet. Helpful background: VGGNet (the very-deep plain-CNN design ResNet starts from) and why network depth matters.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Residual learning ≈ modelling change-from-baseline instead of the raw outcome.* In a longitudinal analysis you often model the *change* $`\Delta = \text{post} - \text{pre}`$, carrying the baseline value through and estimating only the increment, rather than re-predicting the whole post-treatment value from scratch. The identity shortcut plays the role of the baseline term (passed through with a fixed weight of 1), and $`\mathcal{F}(x)`$ is the estimated increment. **As an analogy**, the block learns a deviation around a known reference instead of re-deriving the entire quantity. The match is with a change-score model, where the baseline enters with a fixed weight of 1; an ANCOVA is different, because it estimates the coefficient of the baseline.
  - *The degradation problem ≈ a richer model fitting the training data* **worse**. In ordinary least squares, adding predictors can never *increase* training-set error — the bigger model contains the smaller as a special case. A deep plain net violates that intuition: the 34-layer plain net has higher *training* error than the 18-layer one, even though it could in principle represent it. **As an analogy**, this is an *optimization / estimation* failure (the solver cannot find the good solution that provably exists), not a bias–variance / overfitting failure — a useful reminder that "worse fit" can come from the fitting procedure, not the model class.
  - *Identity shortcut ≈ an offset term.* Adding $`x`$ back with a fixed coefficient of 1 is **analogous to** putting an *offset* in a regression — a covariate whose coefficient is pinned, not estimated — so the rest of the block only has to model what the offset does not already explain.

- **Why it mattered.** Before ResNet, simply stacking more layers onto a plain network did not reliably help: the paper shows deeper plain nets reaching *higher* training error than shallower ones (56 vs 20 layers on CIFAR-10, 34 vs 18 on ImageNet), so "deeper" stopped automatically meaning "better." Residual connections made much deeper networks trainable, enabling 100-layer and even 1000-layer networks and first places in the ILSVRC 2015 classification task and in the ImageNet detection, ImageNet localization, COCO detection and COCO segmentation tasks of the ILSVRC & COCO 2015 competitions. More durably, the residual connection became one of the most reused ideas in deep learning: it recurs in later vision models and — directly relevant to this wiki — *inside* the **Transformer**, which wraps every sub-layer in a residual connection ($`\text{LayerNorm}(x + \text{Sublayer}(x))`$). *(The breadth of later adoption is post-2015 history, noted as context — not a claim of the 2015/2016 source itself.)*

## Background
Deep convolutional networks [22, 21] had led to a series of breakthroughs in image classification [21, 50, 40], and evidence showed that network **depth** is of crucial importance — the leading ImageNet results all exploited "very deep" models, "with a depth of sixteen [41] to thirty [16]" layers (§1). This raised the question that the paper asks: *"Is learning better networks as easy as stacking more layers?"* One obstacle to answering it, **vanishing / exploding gradients** [1, 9], had been "largely addressed" by normalized initialization [23, 9, 37, 13] and intermediate normalization layers (batch normalization [16]), letting networks with tens of layers start converging for SGD with backpropagation (§1).

Once deeper networks could start converging, another problem showed, and it is the paper's actual target — the **degradation** problem:

> When deeper networks are able to start converging, a *degradation* problem has been exposed: with the network depth increasing, accuracy gets saturated (which might be unsurprising) and then degrades rapidly. Unexpectedly, such degradation is *not caused by overfitting*, and adding more layers to a suitably deep model leads to *higher training error*, as reported in [11, 42] and thoroughly verified by our experiments. *(§1)*

This is counter-intuitive because a deeper model has a *constructed* solution that should do no worse than its shallower counterpart: copy the shallower layers and set the added layers to identity mappings. The degradation result shows that "our current solvers on hand are unable to find solutions that are comparably good or better than the constructed solution (or unable to do so in feasible time)" (§1). ResNet therefore targets this **optimization** difficulty — *not* vanishing gradients, which the authors explicitly argue is unlikely to be the cause here (§4.1; see Common confusions).

The paper situates **residual representations** in prior work (§2): VLAD [18] encodes by the residual vectors with respect to a dictionary, and the Fisher Vector [30] can be formulated as a probabilistic version of VLAD; multigrid and hierarchical-basis preconditioning methods in low-level vision reformulate problems in terms of residuals between scales, and "these solvers converge much faster than standard solvers that are unaware of the residual nature of the solutions." **Shortcut connections** [2, 34, 49] also have a long history: an early MLP practice adds a linear layer from the network input to the output [34, 49]; in [44, 24] a few intermediate layers are directly connected to auxiliary classifiers (addressing vanishing/exploding gradients); and [39, 38, 31, 47] propose methods for centering layer responses, gradients, and propagated errors, implemented by shortcut connections. Notably, "highway networks" [42, 43] are **concurrent** work that also use shortcut connections — but theirs are *data-dependent* and *gated* (with parameters), and "when a gated shortcut is 'closed' (approaching zero), the layers in highway networks represent non-residual functions." ResNet's identity shortcuts are by contrast *parameter-free* and never closed, so all information is always passed through (§2).

## Method
**Residual learning (§3.1).** Let $`\mathcal{H}(x)`$ be the desired underlying mapping for a few stacked layers ($`x`$ = the input to the first of them). Rather than hope the layers approximate $`\mathcal{H}(x)`$, ResNet explicitly lets them approximate a residual function $`\mathcal{F}(x) := \mathcal{H}(x) - x`$, so the original mapping is recast as $`\mathcal{F}(x) + x`$. The hypothesis is that "it is easier to optimize the residual mapping than to optimize the original, unreferenced mapping. To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers" (§1; §3.1 restates this motivation via the degradation problem). The authors add: "In real cases, it is unlikely that identity mappings are optimal, but our reformulation may help to precondition the problem." If the best function is closer to an identity mapping than to a zero mapping, they argue, it should be easier to find the changes with reference to the identity than to learn the function as a new one (§3.1). That a stack of nonlinear layers can approximate such functions at all is a hypothesis which the paper calls "still an open question" (§3.1, footnote 2).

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

**Architectures for ImageNet (Table 1).** Building blocks are shown in brackets with the number of blocks stacked; in **all five** architectures a $`3{\times}3`$ max-pool with stride 2 follows conv1 (the $`7{\times}7`$) and stands in the table as the first operation of conv2_x (left out of the cells below), and downsampling is performed by `conv3_1`, `conv4_1`, `conv5_1` with stride 2:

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

**Deeper bottleneck architectures (§4.1).** For the 50/101/152-layer nets, each residual function $`\mathcal{F}`$ uses a 3-layer **bottleneck** stack — $`1{\times}1`$, $`3{\times}3`$, $`1{\times}1`$ convolutions (Fig 5) — where the $`1{\times}1`$ layers reduce then restore dimensions, leaving the $`3{\times}3`$ a bottleneck with smaller input/output dimensions (both designs have similar time complexity). The reason for this design is mainly practical, the training time the authors could afford: deeper ResNets without bottlenecks also gain accuracy from depth (as on CIFAR-10) but are less economical, and plain nets with bottlenecks show the degradation problem too (§4.1, footnote 4). Parameter-free identity shortcuts are "particularly important for the bottleneck architectures": replacing the identity shortcut with a projection there would double the time complexity and model size, since the shortcut connects to the two high-dimensional ends. The 50-layer ResNet replaces each 2-layer block in the 34-layer net with this 3-layer bottleneck (using option B) → $`3.8`$ billion FLOPs; the 101- and 152-layer ResNets stack more 3-layer blocks. The 152-layer net ($`11.3`$ billion FLOPs) "still has *lower* complexity than VGG-16/19 nets (15.3/19.6 billion FLOPs)."

## Results
**ImageNet classification (§4.1).** Evaluated on ImageNet 2012 (1000 classes; 1.28 million training, 50k validation, 100k test images); top-1 and top-5 error.

**Table 2 — Top-1 error (%), 10-crop testing, ImageNet validation** (here the ResNets have *no extra parameter* vs their plain counterparts):

| | plain | ResNet |
|---|---|---|
| 18 layers | 27.94 | 27.88 |
| 34 layers | 28.54 | **25.03** |

Three observations (Table 2 + Fig 4): **(1)** with residual learning the situation is reversed — the 34-layer ResNet is better than the 18-layer ResNet (by 2.8%; $`27.88 \to 25.03`$), with considerably lower training error that generalizes to validation → the degradation problem is "well addressed in this setting" and accuracy gains *are* obtained from increased depth; **(2)** the 34-layer ResNet reduces top-1 error by **3.5%** (absolute points) compared with plain-34 ($`28.54 \to 25.03`$), verifying residual learning on extremely deep systems; **(3)** the 18-layer plain and residual nets are comparably accurate, but the 18-layer ResNet **converges faster** — when the net is "not overly deep," the SGD solver still finds good solutions for the plain net, and ResNet eases optimization by faster early convergence.

The 34-layer plain net has higher *training* error throughout training, even though the 18-layer plain net's solution space is a subspace of the 34-layer one (degradation). The authors argue this is "*unlikely* to be caused by vanishing gradients": the plain nets are trained with BN (forward signals have non-zero variances) and the backward gradients were verified to "exhibit healthy norms" — so "neither forward nor backward signals vanish." The 34-layer plain net still reaches competitive accuracy (Table 3), which suggests to them "that the solver works to some extent". They conjecture that "the deep plain nets may have exponentially low convergence rates"; three times as many training iterations did not remove the degradation problem (§4.1, footnote 3).

**Table 3 — Error (%), 10-crop testing, ImageNet validation** (the VGG-16 row is the ResNet authors' own test of that network; ResNet-50/101/152 use option B):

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

Shortcut options (§4.1): **A** = zero-padding shortcuts for increasing dimensions, all parameter-free; **B** = projection shortcuts for increasing dimensions, others identity; **C** = all shortcuts projections. Results: B is slightly better than A, and C marginally better than B; "the small differences among A/B/C indicate that projection shortcuts are not essential for addressing the degradation problem," so the authors do not use option C "in the rest of this paper" (to cut memory, time and model size), and the deeper nets (50, 101 and 152 layers) use **option B**. Option C still appears for the 34-layer net in Table 4.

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

The 152-layer ResNet has a single-model top-5 validation error of **4.49%**, which "outperforms all previous ensemble results" (§4.1); the best of those in Table 5 is BN-inception with 4.82%. That comparison sets an error on the validation set beside errors on the test set. (For BN-inception this table prints 5.81; the batch-normalization paper's own table, on the page [Batch normalization](src-batchnorm-2015.md), prints 5.82.)

**Table 5 — ensembles, top-5 error (%) on the ImageNet test set.** ResNet (ILSVRC'15): **3.57%**. This combined "six models of different depth" (only two 152-layer at the time of submission) and **won 1st place in ILSVRC 2015**.

> **Three look-alike numbers, kept distinct.** **3.57%** = the *ensemble* top-5 error on the *test* set (Table 5). **4.49%** = the *single-model* 152-layer top-5 error on the *validation* set in Table 4. **3.5%** = the *reduction* in top-1 error of ResNet-34 over plain-34 (§4.1). They are three different quantities (see Common confusions). **A fourth, close to the second:** **5.71%** is the top-5 error of the same single 152-layer network on the same validation set in Table 3, under 10-crop testing. The caption of Table 4 names no test procedure; §3.4 says that "for best results" the scores are averaged over several image sizes, which probably explains the lower 4.49% *(this page's inference)*. Compare networks only within one table.

**CIFAR-10 (§4.2).** The aim here is to see how extremely deep networks behave, "not on pushing the state-of-the-art results", so the authors "intentionally use simple architectures". Architecture: inputs $`32{\times}32`$ (per-pixel mean subtracted); first layer $`3{\times}3`$ conv; then $`6n`$ layers of $`3{\times}3`$ convs on feature maps of sizes $`\{32, 16, 8\}`$ ($`2n`$ layers each), with filters $`\{16, 32, 64\}`$; subsampling by stride-2 convs; global average pooling, 10-way fc, softmax — $`6n{+}2`$ stacked weighted layers; identity shortcuts only (option A). Training: weight decay 0.0001, momentum 0.9, init [13], BN, no dropout, mini-batch 128 on two GPUs; LR 0.1, ÷10 at 32k and 48k iterations, terminate at 64k (a schedule chosen on a 45k/5k train/val split); data augmentation = 4 pixels padded on each side + a $`32{\times}32`$ crop sampled from the padded image or its horizontal flip. The reported nets are trained on the training set (50k images) and tested on the test set (10k), each test image in its single original $`32{\times}32`$ view. The 110-layer net ($`n{=}18`$): an initial LR of 0.1 is "slightly too large to start converging," so they warm up at 0.01 until training error is below 80% (~400 iterations), then return to 0.1. Without this warm-up the net starts converging only after several epochs but reaches similar accuracy (footnote 5).

**Table 6 — classification error (%) on the CIFAR-10 test set** (all methods with data augmentation; ResNet-110 was run 5 times and is shown as "best (mean±std)", the other ResNets have one number):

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

The 110-layer ResNet (1.7M params, 6.43% error) is "among the state-of-the-art results". The paper says that it has fewer parameters than "other deep and thin networks such as FitNet [35] and Highway [42]"; in Table 6 that holds for FitNet (2.5M) and the 19-layer Highway net (2.3M), but not for the 32-layer Highway net (1.25M, error 8.80%). The aggressively deep **1202-layer** net ($`n{=}200`$) shows "*no optimization difficulty*" (training error <0.1%), but its test error (7.93%) is *worse* than the 110-layer's — argued to be **overfitting**: the 1202-layer net "may be unnecessarily large (19.4M) for this small dataset" (the authors' hedge, preserved), with no maxout/dropout regularization applied. The authors list this worse test result among the "open problems" of such deep models; stronger regularization "may improve results", which they leave for later study (§4.2).

**Analysis of layer responses (Fig 7).** The standard deviations of layer responses (each $`3{\times}3`$ layer, after BN and before the nonlinearity) are "generally smaller" for ResNets than for plain counterparts, supporting the basic motivation (§3.1) that "the residual functions might be generally closer to zero than the non-residual functions." Deeper ResNets have smaller magnitudes of responses (§4.2).

**Object detection on PASCAL VOC & MS COCO (§4.3; Tables 7–8).** The authors use Faster R-CNN [32] as the detector and replace VGG-16 with ResNet-101, with the same detection implementation for both. (ResNet has no hidden fully-connected layers, so its conv5_x layers and those after them take their part; the batch-normalization layers are kept fixed during fine-tuning, mainly to save memory; Appendix A.)
- **PASCAL VOC (mAP %, Table 7):** VGG-16 = 73.2 (VOC07 test, 07+12 training) / 70.4 (VOC12 test, 07++12); ResNet-101 = **76.4 / 73.8**.
- **MS COCO validation set (mAP %, Table 8; 80k images for training, 40k for evaluation):** VGG-16: mAP@.5 = 41.5, mAP@[.5, .95] = 21.2; ResNet-101: **48.4 / 27.2**. On COCO's standard metric (mAP@[.5, .95]) this is a **6.0-point** absolute increase ($`21.2 \to 27.2`$) — "a 28% relative improvement, solely contributed by the features learned by the better network" (Appendix A's discussion of Table 8, p.10). The paper states the same point in its section summary as two separate sentences: "which is a 28% relative improvement. This gain is solely due to the learned representations."

**Competition results (abstract / §4.3 / appendices).** Deep residual nets won **1st place in ILSVRC 2015 classification** (3.57% ensemble top-5) and 1st places in **ImageNet detection, ImageNet localization, COCO detection, and COCO segmentation** (ILSVRC & COCO 2015). The appendices report the improvements made to the detection system for the competitions (box refinement, global context, and multi-scale testing, which was done for the Fast R-CNN step only; there was no multi-scale training "because of limited time") and describe a separate localization system; headline figures: COCO detection ensemble reaches 37.4% mAP@[.5, .95] on test-dev (Table 9); ImageNet localization top-5 error is reduced to **9.0%** on the test set (ensemble; Table 14), "a 64% relative reduction of error" against the ILSVRC 2014 results; ImageNet detection ensemble reaches 62.1% mAP@.5 on the DET test set (Table 12), winning "by 8.5 points (absolute)" over the second place. *(Of the appendix tables, 9 to 14, only headline figures from Tables 9, 12 and 14 are given here, in prose rather than transcribed cell-by-cell — a deliberate ingest scope decision, recorded in `wiki/log.md`'s p04 Tier-1 entry.)*

## Figures
> Figure images extracted **2026-06-06** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`, Docling 2.94.0); manifest: `wiki/source-figures/src-resnet-2015/manifest.json`. Every embedded image was **visually verified** against its caption at backfill time; `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source. *Extractor-caption note (verified visually)*: the manifest's idx-3 entry carries a **mis-associated label and caption** ("Table 1 …" — Docling attached the adjacent table's caption to this picture), but the image `raw/fig-04-page-5.png` is in fact **Figure 4** (training curves on ImageNet). The manifest is preserved untouched as extractor ground-truth; the verified mapping is recorded here and in `wiki/log.md`. (Table 1 itself is transcribed as markdown in `## Method` — no image needed.)

- **Figure 1 — the degradation problem on CIFAR-10.** Training error (left) and test error (right) of 20-layer vs 56-layer *plain* networks: the deeper (56-layer) net has *higher* training **and** test error — degradation, not overfitting.
  ![Figure 1 — the degradation problem on CIFAR-10](../figures/src-resnet-2015/fig-01-page-1.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — a residual learning building block.** Two weight layers compute $`\mathcal{F}(x)`$; an identity shortcut carries $`x`$ around them; the two are added ($`\mathcal{F}(x) + x`$) and passed through ReLU.
  ![Figure 2 — a residual learning building block](../figures/src-resnet-2015/fig-02-page-2.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — example architectures for ImageNet.** Left: VGG-19 (19.6 billion FLOPs). Middle: a 34-layer plain net (3.6 billion FLOPs). Right: a 34-layer residual net (3.6 billion FLOPs); solid shortcuts are identity, dotted shortcuts increase dimensions.
  ![Figure 3 — example architectures for ImageNet (VGG-19 / 34-layer plain / 34-layer residual)](../figures/src-resnet-2015/fig-03-page-4.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — training on ImageNet.** Thin curves = training error, bold = validation error (center crops). Left: plain-18 vs plain-34 (the deeper plain net is worse — degradation). Right: ResNet-18 vs ResNet-34 (the deeper ResNet is better). The picture is cut at its lower edge, through the axis label "iter. (1e4)".
  ![Figure 4 — training on ImageNet (plain vs ResNet)](../figures/src-resnet-2015/fig-04-page-5.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 4. (Extractor mis-associated this image's manifest caption with Table 1 — see the note above; the image is visually verified as Fig 4.)*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — a deeper "bottleneck" building block.** Left: a basic $`3{\times}3 + 3{\times}3`$ block (for ResNet-34). Right: a $`1{\times}1, 3{\times}3, 1{\times}1`$ bottleneck block (for ResNet-50/101/152), reducing then restoring dimensions around the $`3{\times}3`$.
  ![Figure 5 — basic vs bottleneck building block](../figures/src-resnet-2015/fig-05-page-6.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — training on CIFAR-10.** Dashed = training error, bold = test error. Left: plain nets (plain-110 error >60%, not displayed). Middle: ResNets (20/32/44/56/110). Right: ResNet-110 vs ResNet-1202.
  ![Figure 6 — training on CIFAR-10](../figures/src-resnet-2015/fig-06-page-8.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 7 — standard deviations of layer responses on CIFAR-10** (each $`3{\times}3`$ layer, after BN, before nonlinearity), shown in original order (top) and sorted by magnitude (bottom): ResNets have generally smaller responses than plain nets. The picture is cut at its lower edge, through the axis label "layer index (sorted by magnitude)".
  ![Figure 7 — standard deviations of layer responses on CIFAR-10](../figures/src-resnet-2015/fig-07-page-8.png)
  *Source: He et al. (2016), "Deep Residual Learning for Image Recognition", Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Residual learning via identity shortcut connections.** Reformulating each block to fit $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ and computing $`\mathcal{F}(x) + x`$ turns "learn the whole mapping" into "learn the deviation from the input." The shortcut that carries $`x`$ forward is a plain **identity** (element-wise addition) that adds "neither extra parameter nor computation complexity", so with identity shortcuts (zero-padding where dimensions increase — the paper's option A) a residual net and its plain counterpart have the same parameters, depth, width and computational cost "(except for the negligible element-wise addition)" — which lets the paper fairly compare them (Table 2, Fig 4), a comparison it says "verifies the effectiveness of residual learning on extremely deep systems". (ResNet-50/101/152 instead use projection shortcuts where dimensions increase, option B.) Two consequences set it apart: (1) the **degradation** problem is addressed, so accuracy now *increases* with depth instead of saturating then falling (up to 152 layers on ImageNet and 110 on CIFAR-10), and even a 1202-layer CIFAR net trains without optimization difficulty, though it tests worse than the 110-layer net (7.93% vs 6.43%, which the authors attribute to overfitting); (2) for the 50-, 101- and 152-layer nets, the parameter-free identity shortcut keeps the **bottleneck** ($`1{\times}1, 3{\times}3, 1{\times}1`$) block economical: with a projection in its place, the block's time complexity and model size would double (§4.1). The result is both a competition-winning model family (ResNet-18/34/50/101/152) and a reusable primitive: the residual connection. *(Its later propagation throughout deep learning is post-2015 history, noted as context in "Why it mattered" — not a claim of the source.)*

## Lineage

**Grew out of**

- [VGGNet](src-vggnet-2014.md) (`simonyan2015vgg`; idea). For: residual nets (ResNets). Kept: the design philosophy of VGG nets: stacks of small 3x3 convolutions with simple rules for the number of filters. Changed: fewer filters and lower complexity, many more layers, and identity shortcuts that turn the plain net into a residual one. “Our plain baselines (Fig. 3, middle) are mainly inspired by the philosophy of VGG nets \[41\]” (PDF p. 3)

**Line of research**

- Shortcut connections, that is, connections that skip one or more layers: Bishop 1995; Ripley 1996; Venables and Ripley 1999.

**Source not named**

- The three-layer bottleneck block of the deeper ResNets: no source is given (it is introduced for reasons of training time).

**Led to**

- [Attention Residuals](src-attnres-2026.md) (method)

## Connections

- [src-vggnet-2014](src-vggnet-2014.md) (builds-on) VGGNet: ResNet starts with plain networks inspired by VGG and adds shortcuts that carry information past layers. The paper also compares the resulting networks with VGG in accuracy and complexity.
- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: ResNet follows AlexNet’s practices by subtracting mean pixel values, varying the colours of training images and testing on several crops of each image.
- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: ResNet follows the batch normalization paper by applying its method after each convolution and before activation. The authors point to its use in their plain networks when arguing that fading learning signals are unlikely to explain why deeper versions are hard to train.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) Faster R-CNN: ResNet uses Faster R-CNN as its object detection method and replaces the VGG network inside it with a residual network, to show that the learned features also help in tasks other than classification.
- [src-googlenet-2014](src-googlenet-2014.md) (compares-with) GoogLeNet: ResNet sets its error rates on ImageNet beside those of GoogLeNet. In discussing earlier shortcut connections, it also describes GoogLeNet's inception layer as a shortcut branch together with a few deeper branches.
- bottleneck-block (introduces) Bottleneck block: ResNet introduces the bottleneck block, a changed form of its basic building block, to keep the training time of its deeper networks affordable. The first layer shrinks the signal, the second works on the smaller version, and the third restores the size.
- [residual-connection](../concepts/residual-connection.md) (introduces) Residual connection: ResNet proposes to let a few stacked layers learn only the difference from their input. A shortcut connection carries the input past these layers unchanged and adds it to their output.
- degradation-problem (applies) Degradation problem: The degradation problem is what ResNet sets out to solve: when more layers are added to a plain network that is already deep, its training error rises, although overfitting is not the cause.
- skip-connection (applies) Skip connection: ResNet uses connections that skip one or more layers, an older idea by its own account, in their simplest form: they pass the input on unchanged, without adding parameters.
- [src-lstm-1997](src-lstm-1997.md) (cites) LSTM: The ResNet paper cites Long Short-Term Memory as the reference for gating functions, where it mentions shortcut connections that are fitted with such gates.
- [convolution](../concepts/convolution.md) (related) Convolution: Convolutions are the working layers inside a building block of the paper's networks. In one design, a first convolution shrinks the data, a middle one works on the smaller form, and a last one restores the size.
- [normalization](../concepts/normalization.md) (related) Normalisation: The paper's networks use batch normalisation, a known rescaling step, after each convolution layer. In the networks that the paper calls plain, it keeps the signals from dying out on their way through the layers.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-attnres-2026](src-attnres-2026.md) (led-to) Attention Residuals: A later paper whose core contribution grew out of this one.
- [src-alphafold2-2021](src-alphafold2-2021.md) (later-work) AlphaFold 2: A later paper that takes something from this work into its own.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that takes something from this work into its own.
- [src-dall-e-2021](src-dall-e-2021.md) (later-work) DALL-E: A later paper that takes something from this work into its own.
- [src-deformable-detr-2021](src-deformable-detr-2021.md) (later-work) Deformable DETR: A later paper that takes something from this work into its own.
- [src-deit-2020](src-deit-2020.md) (later-work) DeiT: A later paper that sets itself beside this work.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that takes something from this work into its own.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that takes something from this work into its own.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that mentions this work.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-eagle-2026](src-eagle-2026.md) (later-work) EAGLE: A later paper that takes something from this work into its own.
- [src-efficientnet-2019](src-efficientnet-2019.md) (later-work) EfficientNet: A later paper that takes something from this work into its own.
- [src-fl-field-guide-2021](src-fl-field-guide-2021.md) (later-work) Field guide to federated optimization: A later paper that takes something from this work into its own.
- [src-flamingo-2022](src-flamingo-2022.md) (later-work) Flamingo: A later paper that takes something from this work into its own.
- [src-fpn-2016](src-fpn-2016.md) (later-work) FPN: A later paper that takes something from this work into its own.
- [src-gat-2017](src-gat-2017.md) (later-work) GAT: A later paper that takes something from this work into its own.
- [src-gcn-2016](src-gcn-2016.md) (later-work) GCN: A later paper that takes something from this work into its own.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (later-work) Kimi K3: A later paper that sets itself beside this work.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (later-work) Mask R-CNN: A later paper that takes something from this work into its own.
- [src-medrsi-2026](src-medrsi-2026.md) (later-work) MedRSI: A later paper that takes something from this work into its own.
- [src-moco-2019](src-moco-2019.md) (later-work) MoCo: A later paper that takes something from this work into its own.
- [src-moe-2017](src-moe-2017.md) (later-work) Mixture-of-experts layer: A later paper that takes something from this work into its own.
- [src-muzero-2020](src-muzero-2020.md) (later-work) MuZero: A later paper that takes something from this work into its own.
- [src-ncsn-2019](src-ncsn-2019.md) (later-work) NCSN: A later paper that takes something from this work into its own.
- [src-oncoformer-2026](src-oncoformer-2026.md) (later-work) Oncoformer: A later paper that sets itself beside this work.
- [src-simclr-2020](src-simclr-2020.md) (later-work) SimCLR: A later paper that takes something from this work into its own.
- [src-simsiam-2021](src-simsiam-2021.md) (later-work) SimSiam: A later paper that takes something from this work into its own.
- [src-swav-2020](src-swav-2020.md) (later-work) SwAV: A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that sets itself beside this work.
- [src-t5-2019](src-t5-2019.md) (later-work) T5: A later paper that takes something from this work into its own.
- [src-transformer-2017](src-transformer-2017.md) (later-work) Transformer: A later paper that takes something from this work into its own.
- [src-virtues-2026](src-virtues-2026.md) (later-work) VirTues: A later paper that sets itself beside this work.
- [src-vit-2020](src-vit-2020.md) (later-work) ViT: A later paper that takes something from this work into its own.

## Common confusions
- **"ResNet solves the vanishing-gradient problem."** This is not what the paper claims. It treats vanishing/exploding gradients as a *separate*, already-"largely addressed" problem (via normalized init + BN), and argues the degradation it targets is "unlikely to be caused by vanishing gradients": BN "ensures forward propagated signals to have non-zero variances", and the authors checked that the backward gradients "exhibit healthy norms with BN" (§1, §4.1). ResNet addresses the **degradation / optimization** problem of deep *plain* nets. (Skip connections *do* also improve gradient flow — a property emphasized more by *later* work — but that is not the original paper's framing.)
- **Original (post-activation) vs pre-activation ResNet.** *This* paper applies the second ReLU *after* the addition ($`\sigma(\mathcal{F}(x) + x)`$). The "pre-activation" identity-mapping variant (BN→ReLU *before* each conv, with a clean identity shortcut) is a **separate, later 2016 paper** ("Identity Mappings in Deep Residual Networks", He et al.) — do not attribute it to this paper.
- **Identity (option A) vs projection (option B/C) shortcuts.** Identity shortcuts are parameter-free (zero-padding for dimension increases); projection shortcuts ($`1{\times}1`$ conv) add parameters. The paper finds "projection shortcuts are not essential for addressing the degradation problem" (the small A/B/C differences). The ResNet-34 comparison of Table 2 / Fig 4 and every residual network on CIFAR-10 use option A; ResNet-50/101/152 use option B (projections only for increasing dimensions); option C appears only for ResNet-34 (Tables 3 and 4), never for the deeper nets.
- **Basic block vs bottleneck block.** ResNet-18/34 use 2-layer *basic* blocks ($`3{\times}3 + 3{\times}3`$); ResNet-50/101/152 use 3-layer *bottleneck* blocks ($`1{\times}1 + 3{\times}3 + 1{\times}1`$). "ResNet-50" without qualification means the bottleneck variant.
- **3.57% vs 4.49% vs 3.5%.** See the boxed note in Results — ensemble-test top-5, single-model-validation top-5 of Table 4, and the top-1 *reduction*, respectively. The note also sets the 5.71% of Table 3 apart.
- **Residual connection vs skip connection.** A skip (shortcut) connection is any connection that jumps over layers. A residual connection is the kind that *adds* the carried values to the output of the layers it skipped. Other networks, such as [U-Net](src-u-net-2015.md), place the carried values *beside* the later ones (concatenation). See [residual-connection](../concepts/residual-connection.md). *(The names "residual connection" and "skip connection" are not the paper's; it says "shortcut connection". The comparison with U-Net is wiki context, not from this paper.)*
- **Not the residual of a regression.** There, a residual is the observed minus the fitted value, that is, what the model failed to explain. Here it is the wanted output minus the input, that is, what the block is asked to learn. *(General background.)*
- **"ResNet" is a family, not one network.** Depths 18/34/50/101/152 on ImageNet and 20–1202 on CIFAR-10 are all "ResNets"; the 152-layer ImageNet model is the headline but not the only one.

## Glossary terms
- **Residual learning / residual function** — learning $`\mathcal{F}(x) = \mathcal{H}(x) - x`$ (the deviation from the input) instead of $`\mathcal{H}(x)`$ directly.
- **Shortcut (skip) connection** — a connection that skips one or more layers; in general it may have parameters or gates, and it need not join by addition.
- **Identity shortcut** — ResNet's parameter-free kind: it carries $`x`$ unchanged around a block and adds it to $`\mathcal{F}(x)`$ (element-wise).
- **Projection shortcut** ($`W_s`$, a $`1{\times}1`$ convolution) — a learned map on the shortcut (Eqn 2). The deeper nets use it only where dimensions increase (option B); option C, tested on ResNet-34, uses it on every shortcut.
- **Residual block (basic)** — 2-layer $`3{\times}3 + 3{\times}3`$ block (ResNet-18/34). “Basic” is a later, common name; the paper says “building block”.
- **Bottleneck block** — 3-layer $`1{\times}1, 3{\times}3, 1{\times}1`$ block that reduces then restores dimensions (ResNet-50/101/152).
- **Degradation problem** — accuracy of *plain* nets saturates and then *worsens* (higher training error) with depth; not overfitting.
- **FLOPs** — floating-point operations, a measure of the compute per image. This paper counts one multiply-add as one FLOP (e.g., 152-layer ResNet = $`11.3{\times}10^9`$); other sources may count two.
- **top-1 / top-5 error** — fraction of images whose true label is not the model's single best / not among its 5 best predictions.
- **mAP** — mean average precision, a score for object detection averaged over the classes of objects; higher is better. "@.5" counts a box as found if its overlap with the true box (IoU, intersection over union) is at least 0.5; "@[.5, .95]" averages over overlap limits from 0.5 to 0.95 and is therefore lower. *(Partly general background.)*
- **10-crop testing** — averaging predictions over 10 crops of each test image [21].
- **Global average pooling** — averaging each final feature map to one value before the classifier (here one 1000-way fully-connected layer still follows it on ImageNet, in place of VGG's larger ones).

## Quotes
> Deeper neural networks are more difficult to train. We present a residual learning framework to ease the training of networks that are substantially deeper than those used previously. *(Abstract, p.1)*

> We explicitly reformulate the layers as learning residual functions with reference to the layer inputs, instead of learning unreferenced functions. *(Abstract, p.1)*

> Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error, as reported in [11, 42] and thoroughly verified by our experiments. *(§1 Introduction, p.1)*

> To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers. *(§1 Introduction, p.2)*

## Open Questions
- The paper conjectures that deep plain nets "may have exponentially low convergence rates" but leaves "the reason for such optimization difficulties" for future study (§4.1) — what is the actual mechanism behind degradation?
- Is overfitting, as the authors argue, really why the 1202-layer net tests worse than the 110-layer net at a similar training error, and would stronger regularization (maxout/dropout) close the gap? The authors leave this for future study (§4.2).
- **Slug / year divergence** (noted for transparency): this page's `year` is **2016** (CVPR publication, matching the constitution's `he2016resnet` citation-key example), while the slug is `src-resnet-2015` (the arXiv-appearance year). This is a deliberate preprint-vs-venue distinction, not an inconsistency to "fix." (CVPR 2016 as the publication venue is an externally-verified fact — the paper won the CVPR 2016 Best Paper Award — and is **not** stated in the arXiv preprint that is this page's source file.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-09 — `lineage:` citation-key reconciliation: stale provisional key `batchnorm2015` → `ioffe2015batchnorm` (BatchNorm now ingested as p06, `status: ai-verified`; verified against that page's own `citation_key`), completing the same-class fix as the 2026-06-06 `vggnet2014` → `simonyan2015vgg` reconciliation. `last_updated` 2026-06-07 → 2026-06-09; status stays `ai-verified` (bookkeeping fix, not a content change — the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign; the four AI-audit fields are preserved).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-resnet-2015-reverify.md`). All numbers/tables/figures/metadata re-verified clean; 4 quote-fidelity fixes applied, each verified against the visual PDF render (p.2) before editing: (1) Background §1 quote extended to include the source's own hedge parenthetical "(or unable to do so in feasible time)"; (2) newcomer Intuition — "far easier" → "easier" (the paper's unmodified comparative, §1); (3) Method — the "easier to optimize the residual mapping … To the extreme …" passage is verbatim from §1 (sole occurrence, visually confirmed on p.2), not §3.1: attribution corrected to "(§1; §3.1 restates this motivation via the degradation problem)" [orchestrator-added finding — the same passage was mis-attributed in two places]; (4) Quotes — fourth entry locator corrected "§3.1 Residual Learning, p.2–3" → "§1 Introduction, p.2". No numeric, identifier, or attribution-of-authorship changes. Status stays `ai-verified`; the four AI-audit fields are preserved (fixes restore source fidelity; changed spans re-checked verbatim against the source extract + cross-model spot-check logged in the report).
- [maintenance] 2026-06-12 — reciprocal lineage backfill: added [src-dall-e-2021](src-dall-e-2021.md) (led-to) to `## Lineage` (Led to) AND `## Connections`, per this page's existing both-section led-to pattern (cf. the Transformer link). Reciprocates DALL-E's already-audited builds-on (`lineage:` entry `he2016resnet`; that page records the dVAE encoder/decoder as convolutional ResNets, cited via the identity-mappings refinement — He et al. 2016, "Identity mappings in deep residual networks" — the follow-up to this paper; that distinction is carried into the link wording here) — Gate-3 c1ee8292 carried-forward Minor #3 from the p19 iteration. Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the four AI-audit fields preserved (the relationship itself was verified on the descendant page by the p19 Gate 1+3 audits; the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign).
- [maintenance] 2026-06-21 — reciprocal backlink backfill (batched reciprocity pass, /auto-run item 1, drain 1/5): added four `## Connections` entries + an encoder-backbone sentence in `## Lineage` (Led to), linking the four newer vault pages that reference ResNet — [MoCo](src-moco-2019.md) (led-to, ResNet encoder backbone), [SimCLR](src-simclr-2020.md) (led-to, ResNet-50 encoder), [DiT](src-dit-2023.md) (led-to, adaLN-Zero borrows the zero-init-residual identity trick), and [ViT](src-vit-2020.md) (contrasts-with, the CNN backbone ViT benchmarks against and displaces). Each reciprocates an already-audited forward link on the descendant page (MoCo/SimCLR/DiT forward-link builds-on; ViT forward-links contrasts-with — verbs mirrored for reciprocity). Navigational links only; no fact, number, equation, or citation on this page changed. `last_updated` 2026-06-16 → 2026-06-21; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit per the §6 editor-requeue duty (see the pending-verification queue + the re-audit reports).

</details>

