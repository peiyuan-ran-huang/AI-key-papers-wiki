---
title: "EfficientNet: rethinking model scaling for convolutional neural networks"
type: source
tags: [CNN, CV, efficiency, model-scaling, NAS]
created: 2026-06-07
last_updated: 2026-12-27
status: cross-verified
sources: [tan2019efficientnet]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
citation_key: tan2019efficientnet
arxiv_id: "1905.11946"
year: 2019
category: cv
architecture_family: cnn
paradigm: supervised
key_innovation: "Compound scaling: grow a ConvNet's depth, width, and input resolution together by fixed ratios (depth α^φ, width β^φ, resolution γ^φ with α·β²·γ² ≈ 2) instead of one dimension at a time; applied to a NAS-designed mobile-size baseline (EfficientNet-B0) it yields the B0–B7 family, with B7 reaching state-of-the-art 84.3% ImageNet top-1 while 8.4x smaller and 6.1x faster on inference than the best existing ConvNet (GPipe)."
lineage: [tan2019mnasnet]
task: image-classification
venue: "ICML 2019, PMLR 97 (in-source: p.1 footnote 'Proceedings of the 36th International Conference on Machine Learning, Long Beach, California, PMLR 97, 2019'); the in-hand PDF is arXiv:1905.11946v5, 11 Sep 2020"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks (2019)

## TL;DR

EfficientNet asks a deceptively simple question: when you have more compute, *how* should you grow a ConvNet — deeper, wider, or higher-resolution? The paper shows that scaling any single dimension saturates, and proposes **compound scaling**: grow all three together by fixed ratios ($`d = \alpha^\phi`$, $`w = \beta^\phi`$, $`r = \gamma^\phi`$, with $`\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2`$ so FLOPS grow by $`\approx 2^\phi`$). Applied to a small NAS-designed baseline (EfficientNet-B0), this yields the B0–B7 family: EfficientNet-B7 hits state-of-the-art **84.3% ImageNet top-1 with 66M parameters and 37B FLOPS** — "8.4x smaller and 6.1x faster on inference" than the previous best (GPipe, 557M parameters) — and the paper reports new state-of-the-art accuracy for the family on 5 of 8 transfer datasets with 9.6x fewer parameters on average (two of the five are ties in its table, which compares only results of transfer from ImageNet).

## 🎓 For the newcomer

- **Intuition** — Before this paper, scaling a ConvNet usually meant turning *one* knob: stack more layers (depth, e.g. ResNet-18 → ResNet-200), widen the channels, or feed bigger images. The paper's empirical study shows each single knob saturates ("the accuracy gain quickly saturate after reaching 80%"), and that the knobs *interact*: by the authors' intuition, a bigger image calls for more layers (larger receptive field) and more channels (to capture finer patterns). So scale all three together, in fixed proportion: pick constants α, β, γ once by a small grid search on the *small, cheap* baseline, then raise them to the power φ — your "how much compute do I have" dial. Doubling-compute steps come out as ≈2^φ FLOPS because depth costs linearly but width and resolution each cost quadratically (hence the α·β²·γ² ≈ 2 constraint).
- **Prerequisites** — [convolution](../concepts/convolution.md) and CNN basics; depth/width/resolution vocabulary ([ResNet](src-resnet-2015.md) for depth scaling; [MobileNets](src-mobilenet-2017.md) for scaling by width); neural-architecture-search (NAS, a procedure in which a computer searches for a good network design) for how the B0 baseline was found; FLOPS as a compute measure; [transfer-learning](../concepts/transfer-learning.md) for the §5.3 experiments.
- **Analogy** *(analogies, not identities)* — Compound scaling is like **scaling up a cohort study with a balanced design** rather than maxing one dimension: given twice the budget, you don't just double the sample size — you balance more participants, longer follow-up, and finer measurement granularity, because the design dimensions interact (finer measurements are wasted on too few subjects, like higher resolution wasted on a too-shallow network). The α/β/γ grid search on the small baseline is like **calibrating design ratios in a pilot study** and then applying the same ratios at full scale. And Observation 1's diminishing returns mirror a **flattening power curve**: pouring all resources into one design dimension buys less and less. *Where the analogies break*: what grows here is the network and the size of its input images, not the number of training images; and enlarging one dimension alone still helps, only less and less.
- **Why it mattered** — It offers a principled, reusable recipe in place of one-dimensional or hand-tuned scaling, and shows that *how* you scale matters, not only the architecture: the same compound recipe lifts MobileNets and ResNet too, and the disentangling experiment shows the method alone adds up to 2.5% over single-dimension scaling on the identical baseline. A later paper with a page here, [CLIP](src-clip-2021.md), adapts the idea to enlarge its ResNet image encoders.

## Background

"Scaling up ConvNets is widely used to achieve better accuracy" — ResNet scales from ResNet-18 to ResNet-200 by depth; GPipe reached 84.3% ImageNet top-1 "by scaling up a baseline model four time larger." But "the process of scaling up ConvNets has never been well understood and there are currently many ways to do it": depth (He et al.), width (Zagoruyko & Komodakis / WideResNet), and, increasingly, image resolution (Huang et al./GPipe). "Though it is possible to scale two or three dimensions arbitrarily, arbitrary scaling requires tedious manual tuning and still often yields sub-optimal accuracy and efficiency." A few prior works "have already tried to arbitrarily balance network width and depth, but they all require tedious manual tuning."

On the accuracy side, ImageNet models had grown ever bigger (GoogleNet, the 2014 winner: 74.8% top-1 with about 6.8M parameters, by this paper's account; SENet, the 2017 winner: 82.7% with 145M; GPipe: 84.3% with 557M — "so big that it can only be trained with a specialized pipeline parallelism library"). "We have already hit the hardware memory limit, and thus further accuracy gain needs better efficiency." On the efficiency side, model compression and hand-crafted mobile ConvNets (SqueezeNets, MobileNets, ShuffleNets) existed, and NAS had begun beating hand-crafted mobile designs — "however, it is unclear how to apply these techniques for larger models that have much larger design space and much more expensive tuning cost."

The central question: "is there a principled method to scale up ConvNets that can achieve better accuracy and efficiency?"

## Method

**Problem formulation (§3.1).** A ConvNet is written as $`\mathcal{N} = \bigodot_{i=1...s} \mathcal{F}_i^{L_i}\big(X_{\langle H_i, W_i, C_i\rangle}\big)`$ (Eq. 1) — stage $`i`$ repeats layer $`\mathcal{F}_i`$ $`L_i`$ times over an input of spatial size $`H_i \times W_i`$ with $`C_i`$ channels. Model scaling fixes the layer operators $`\hat{\mathcal{F}}_i`$ of a baseline and searches only the expansion of length ($`L_i`$), width ($`C_i`$), and/or resolution ($`H_i, W_i`$), all layers scaled uniformly with constant ratio. The target is the optimization problem (Eq. 2):

```math
\max_{d,w,r} \; Accuracy\big(\mathcal{N}(d,w,r)\big) \quad \text{s.t.} \quad \mathcal{N}(d,w,r) = \bigodot_{i=1...s} \hat{\mathcal{F}}_i^{d \cdot \hat{L}_i}\big(X_{\langle r\cdot\hat{H}_i,\, r\cdot\hat{W}_i,\, w\cdot\hat{C}_i\rangle}\big), \;\; \text{Memory}(\mathcal{N}) \le \text{target\_memory}, \;\; \text{FLOPS}(\mathcal{N}) \le \text{target\_flops}
```

where $`w, d, r`$ are coefficients for scaling network width, depth, and resolution and $`\hat{\mathcal{F}}_i, \hat{L}_i, \hat{H}_i, \hat{W}_i, \hat{C}_i`$ are the baseline's predefined parameters.

**Single-dimension scaling saturates (§3.2, Figure 3).** Depth: "the accuracy gain of very deep network diminishes: for example, ResNet-1000 has similar accuracy as ResNet-101 even though it has much more layers." Width: citing Zagoruyko and Komodakis (2016), "wider networks tend to be able to capture more fine-grained features and are easier to train. However, extremely wide but shallow networks tend to have difficulties in capturing higher level features"; the paper's own experiments show that "the accuracy quickly saturates when networks become much wider with larger w." Resolution: from 224×224 in early ConvNets to 299×299/331×331, 480×480 (GPipe), and 600×600 in detection — "the accuracy gain diminishes for very high resolutions." Hence **Observation 1**: "Scaling up any dimension of network width, depth, or resolution improves accuracy, but the accuracy gain diminishes for bigger models."

**Dimensions interact (§3.3, Figure 4).** Width scaling under different depth/resolution baselines: with deeper (d=2.0) and higher resolution (r=2.0), "width scaling achieves much better accuracy under the same FLOPS cost" (so the text; Figure 4 itself goes up to r=1.3). **Observation 2**: "In order to pursue better accuracy and efficiency, it is critical to balance all dimensions of network width, depth, and resolution during ConvNet scaling."

**Compound scaling (Eq. 3).** A compound coefficient $`\phi`$ uniformly scales all three dimensions:

```math
\text{depth: } d = \alpha^\phi, \qquad \text{width: } w = \beta^\phi, \qquad \text{resolution: } r = \gamma^\phi \qquad \text{s.t. } \alpha \cdot \beta^2 \cdot \gamma^2 \approx 2, \;\; \alpha \ge 1, \beta \ge 1, \gamma \ge 1
```

α, β, γ are constants from a small grid search; φ is "a user-specified coefficient that controls how many more resources are available." Since "the FLOPS of a regular convolution op is proportional to $`d`$, $`w^2`$, $`r^2`$" and convolutions usually dominate ConvNet cost, scaling by Eq. 3 increases total FLOPS by $`(\alpha \cdot \beta^2 \cdot \gamma^2)^\phi \approx 2^\phi`$ (a footnote notes actual FLOPS "may differ from theoretical value due to rounding").

**The EfficientNet-B0 baseline (§4).** "The effectiveness of model scaling heavily depends on the baseline network," so a new mobile-size baseline is found with multi-objective NAS optimizing $`ACC(m) \times [FLOPS(m)/T]^w`$ with target $`T`$ = 400M FLOPS and $`w = -0.07`$ (an exponent that sets the trade-off between accuracy and FLOPS, not the width coefficient $`w`$) — the same search space as MnasNet (Tan et al., 2019), but "here we optimize FLOPS rather than latency since we are not targeting any specific hardware device." The result is similar to MnasNet, "except our EfficientNet-B0 is slightly bigger due to the larger FLOPS target." Its main building block is **mobile inverted bottleneck MBConv** (Sandler et al., 2018 / Tan et al., 2019), with added **squeeze-and-excitation** optimization (Hu et al., 2018). Architecture (Table 1, verbatim — stage $`i`$, operator, input resolution $`\hat{H}_i \times \hat{W}_i`$, output channels $`\hat{C}_i`$, layers $`\hat{L}_i`$):

| Stage | Operator | Resolution | #Channels | #Layers |
|---|---|---|---|---|
| 1 | Conv3x3 | 224 × 224 | 32 | 1 |
| 2 | MBConv1, k3x3 | 112 × 112 | 16 | 1 |
| 3 | MBConv6, k3x3 | 112 × 112 | 24 | 2 |
| 4 | MBConv6, k5x5 | 56 × 56 | 40 | 2 |
| 5 | MBConv6, k3x3 | 28 × 28 | 80 | 3 |
| 6 | MBConv6, k5x5 | 14 × 14 | 112 | 3 |
| 7 | MBConv6, k5x5 | 14 × 14 | 192 | 4 |
| 8 | MBConv6, k3x3 | 7 × 7 | 320 | 1 |
| 9 | Conv1x1 & Pooling & FC | 7 × 7 | 1280 | 1 |

**Scaling recipe.** STEP 1: fix $`\phi = 1`$ (assume twice more resources), grid-search α, β, γ → best values for B0: **α = 1.2, β = 1.1, γ = 1.15** under α·β²·γ² ≈ 2. STEP 2: fix α, β, γ and scale up with different φ to obtain **EfficientNet-B1 to B7**. Searching α, β, γ directly around a large model could do "even better" but "the search cost becomes prohibitively more expensive on larger models"; this method searches once on the small baseline and reuses the coefficients.

**Training (§5.2).** RMSprop (decay 0.9, momentum 0.9); batch norm momentum 0.99; weight decay 1e-5; initial learning rate 0.256 decayed by 0.97 every 2.4 epochs; SiLU (Swish-1) activation; AutoAugment; stochastic depth with survival probability 0.8. "As commonly known that bigger models need more regularization, we linearly increase dropout … ratio from 0.2 for EfficientNet-B0 to 0.5 for B7." 25K images reserved from the training set as a *minival* set for early stopping; the early-stopped checkpoint is then evaluated on the original validation set.

## Results

All numbers verbatim from the source (transcribed from the visual PDF renders).

**ImageNet (Table 2; single-crop, single-model; "we omit ensemble and multi-crop models …, or models pretrained on 3.5B Instagram images"):** grouped by similar accuracy —

| Model | Top-1 | Top-5 | #Params | #FLOPS |
|---|---|---|---|---|
| **EfficientNet-B0** | 77.1% | 93.3% | 5.3M | 0.39B |
| ResNet-50 | 76.0% | 93.0% | 26M | 4.1B |
| DenseNet-169 | 76.2% | 93.2% | 14M | 3.5B |
| **EfficientNet-B1** | 79.1% | 94.4% | 7.8M | 0.70B |
| ResNet-152 | 77.8% | 93.8% | 60M | 11B |
| DenseNet-264 | 77.9% | 93.9% | 34M | 6.0B |
| Inception-v3 | 78.8% | 94.4% | 24M | 5.7B |
| Xception | 79.0% | 94.5% | 23M | 8.4B |
| **EfficientNet-B2** | 80.1% | 94.9% | 9.2M | 1.0B |
| Inception-v4 | 80.0% | 95.0% | 48M | 13B |
| Inception-resnet-v2 | 80.1% | 95.1% | 56M | 13B |
| **EfficientNet-B3** | 81.6% | 95.7% | 12M | 1.8B |
| ResNeXt-101 | 80.9% | 95.6% | 84M | 32B |
| PolyNet | 81.3% | 95.8% | 92M | 35B |
| **EfficientNet-B4** | 82.9% | 96.4% | 19M | 4.2B |
| SENet | 82.7% | 96.2% | 146M | 42B |
| NASNet-A | 82.7% | 96.2% | 89M | 24B |
| AmoebaNet-A | 82.8% | 96.1% | 87M | 23B |
| PNASNet | 82.9% | 96.2% | 86M | 23B |
| **EfficientNet-B5** | 83.6% | 96.7% | 30M | 9.9B |
| AmoebaNet-C | 83.5% | 96.5% | 155M | 41B |
| **EfficientNet-B6** | 84.0% | 96.8% | 43M | 19B |
| **EfficientNet-B7** | 84.3% | 97.0% | 66M | 37B |
| GPipe | 84.3% | 97.0% | 557M | - |

"Our scaled EfficientNet models consistently reduce parameters and FLOPS by an order of magnitude (up to 8.4x parameter reduction and up to 16x FLOPS reduction) than existing ConvNets." (The table's own ratios run from 2.6x to 8.4x for parameters and from 4.1x to 19x for FLOPS.) Headline cases: B7 matches GPipe's 84.3% with 66M vs 557M parameters; "EfficientNet-B3 achieves higher accuracy than ResNeXt-101 … using 18x fewer FLOPS"; compared to ResNet-50, "EfficientNet-B4 improves the top-1 accuracy from 76.3% to 83.0% (+6.7%) with similar FLOPS" (§1; Table 2 prints 76.0% and 82.9%).

**Compound scaling on existing nets (Table 3, FLOPS / top-1):** MobileNetV1 baseline 0.6B/70.6% → width w=2: 2.2B/74.2%; resolution r=2: 2.2B/72.7%; **compound (d=1.4, w=1.2, r=1.3): 2.3B/75.6%**. MobileNetV2 baseline 0.3B/72.0% → depth d=4: 1.2B/76.8%; w=2: 1.1B/76.4%; r=2: 1.2B/74.8%; **compound: 1.3B/77.4%**. ResNet-50 baseline 4.1B/76.0% → d=4: 16.2B/78.1%; w=2: 14.7B/77.7%; r=2: 16.4B/77.5%; **compound: 16.7B/78.8%** — "compound scaling method improves the accuracy on all these models."

**Real-hardware latency (Table 4; batch 1, single core Intel Xeon CPU E5-2690, average over 20 runs):** ResNet-152 77.8% @ 0.554s vs EfficientNet-B1 78.8% @ 0.098s — **speedup 5.7x**; GPipe 84.3% @ 19.0s vs EfficientNet-B7 84.4% @ 3.1s — **speedup 6.1x** *(both rows disagree with Table 2, and both are noted: Table 4 prints B1 as 78.8% against Table 2's 79.1%, and B7 as 84.4% against Table 2's 84.3% — see Open Questions)*.

**Transfer learning (Table 5; 8 datasets; ImageNet-pretrained checkpoints fine-tuned):** vs best public models (NASNet-A, Inception-v4, and ResNet-152 for Oxford-IIIT Pets; their figures come from Kornblith et al., 2019): EfficientNets "achieve better accuracy with 4.7x average (up to 21x) parameter reduction" — e.g. CIFAR-100: B0 88.1% with 4M params vs NASNet-A 87.5% with 85M (21x); in the table this holds for six datasets, with a tie on Flowers (98.5%) and a slightly lower value on FGVC Aircraft (90.7% vs 90.9%). Vs best reported results (incl. GPipe and DAT; by the table's footnote only results of transfer from ImageNet are compared): EfficientNets "surpass their accuracy in 5 out of 8 datasets, but using 9.6x fewer parameters" — e.g. CIFAR-100: B7 91.7% vs GPipe 91.3%; Flowers: B7 98.8% vs DAT 97.7%; Birdsnap: B7 84.3% vs GPipe 83.6%; Food-101: B7 93.0% = GPipe 93.0% at 64M vs 556M params (8.7x). FGVC Aircraft is a tie too (92.9%, DAT), so three of the five are higher at the printed precision (both averages, 4.7x and 9.6x, are geometric means, and the table gives a ratio against the best reported results for five datasets only); on CIFAR-10, Stanford Cars and Oxford-IIIT Pets EfficientNet is slightly lower. Dataset sizes in Table 6 (e.g. CIFAR-10/100: 50,000 train / 10,000 test; Birdsnap: 47,386/2,443/500 classes; Flowers: 2,040/6,149/102; Food-101: 75,750/25,250/101).

**Disentangling method from architecture (§6, Table 7 / Figure 8 — same B0 baseline, different scaling):** baseline 0.4B/77.3%; scale by depth (d=4): 1.8B/79.0%; by width (w=2): 1.8B/78.9%; by resolution (r=2): 1.9B/79.1%; **compound (d=1.4, w=1.2, r=1.3): 1.8B/81.1%** — "our compound scaling method can further improve accuracy, by up to 2.5%, than other single-dimension scaling methods." (The sentence is about the curves of Figure 8; in Table 7, at 1.8B to 1.9B FLOPS, the gaps are 2.0 to 2.2 percentage points.) The Class Activation Map comparison (Figure 7) shows "the model with compound scaling tends to focus on more relevant regions with more object details, while other models are either lack of object details or unable to capture all objects in the images."

**Validation vs test (Appendix, Table 8):** predictions submitted to the ImageNet 100k test server — val top-1 B0–B7: 77.11, 79.13, 80.07, 81.59, 82.89, 83.60, 83.95, 84.26; test top-1: 77.23, 79.17, 80.16, 81.72, 82.94, 83.69, 84.04, 84.33; val top-5: 93.35, 94.47, 94.90, 95.67, 96.37, 96.71, 96.76, 96.97; test top-5: 93.45, 94.43, 94.98, 95.70, 96.27, 96.64, 96.86, 96.94 — "the test accuracy is very close to the validation accuracy."

## Figures

> The images were extracted by a program; its list, `wiki/source-figures/src-efficientnet-2019/manifest.json`, wrongly calls Figure 5 "Table 3". The paper's tables are given in `## Method` and `## Results` (Tables 5 and 6 in part, Table 2 without its two columns of ratios).

- **Figure 1 — Model Size vs. ImageNet Accuracy.** "All numbers are for single-crop, single-model. Our EfficientNets significantly outperform other ConvNets. In particular, EfficientNet-B7 achieves new state-of-the-art 84.3% top-1 accuracy but being 8.4x smaller and 6.1x faster than GPipe. EfficientNet-B1 is 7.6x smaller and 5.7x faster than ResNet-152. Details are in Table 2 and 4."
  ![Figure 1 — parameters vs ImageNet top-1, EfficientNet curve dominating](../figures/src-efficientnet-2019/fig-01-page-1.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — Model Scaling.** "(a) is a baseline network example; (b)-(d) are conventional scaling that only increases one dimension of network width, depth, or resolution. (e) is our proposed compound scaling method that uniformly scales all three dimensions with a fixed ratio."
  ![Figure 2 — baseline vs width/depth/resolution/compound scaling schematics](../figures/src-efficientnet-2019/fig-02-page-2.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — single-dimension scaling saturates.** "Scaling Up a Baseline Model with Different Network Width (w), Depth (d), and Resolution (r) Coefficients. Bigger networks with larger width, depth, or resolution tend to achieve higher accuracy, but the accuracy gain quickly saturate after reaching 80%, demonstrating the limitation of single dimension scaling. Baseline network is described in Table 1."
  ![Figure 3 — three accuracy-vs-FLOPS curves, one per scaled dimension](../figures/src-efficientnet-2019/fig-03-page-4.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — width scaling under different baselines.** "Scaling Network Width for Different Baseline Networks. Each dot in a line denotes a model with different width coefficient (w). … The first baseline network (d=1.0, r=1.0) has 18 convolutional layers with resolution 224x224, while the last baseline (d=2.0, r=1.3) has 36 layers with resolution 299x299."
  ![Figure 4 — width scaling curves for four depth/resolution combinations](../figures/src-efficientnet-2019/fig-04-page-4.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — FLOPS vs. ImageNet Accuracy.** "Similar to Figure 1 except it compares FLOPS rather than model size."
  ![Figure 5 — FLOPS vs ImageNet top-1 accuracy](../figures/src-efficientnet-2019/fig-05-page-6.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 6 — transfer learning.** "Model Parameters vs. Transfer Learning Accuracy — All models are pretrained on ImageNet and finetuned on new datasets." (Eight panels, one per dataset. The red EfficientNet curve lies above most other models of similar size; GPipe, far to the right, is higher on CIFAR-10 and Oxford-IIIT Pets.)
  ![Figure 6 — parameters vs transfer accuracy across the 8 datasets](../figures/src-efficientnet-2019/fig-06-page-7.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 7 — Class Activation Maps.** "Class Activation Map (CAM) (Zhou et al., 2016) for Models with different scaling methods — Our compound scaling method allows the scaled model (last column) to focus on more relevant regions with more object details. Model details are in Table 7."
  ![Figure 7 — CAM heatmaps: baseline, deeper, wider, higher-resolution, compound](../figures/src-efficientnet-2019/fig-07-page-8.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 8 — scaling methods compared on B0.** "Scaling Up EfficientNet-B0 with Different Methods." (All curves start at the same baseline; beyond it the compound curve lies above the three others.)
  ![Figure 8 — accuracy vs FLOPS for four scaling methods on the same baseline](../figures/src-efficientnet-2019/fig-08-page-8.png)
  *Source: Tan & Le (2019), "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", Fig 8.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation

1. **Compound scaling** — the empirical findings (Observations 1 and 2: every single dimension saturates; the dimensions must be balanced) distilled into one principled recipe: fixed ratios α, β, γ found once on the cheap baseline, one dial φ for resources, FLOPS growing predictably as ≈2^φ. The paper says that earlier work had shown "certain relationship between network width and depth", and goes on, with its own hedge: "to our best knowledge, we are the first to empirically quantify the relationship among all three dimensions of network width, depth, and resolution."
2. **Method × baseline synergy** — because "the effectiveness of model scaling heavily depends on the baseline network," the recipe is paired with a NAS-designed mobile-size baseline (B0: MBConv blocks + squeeze-and-excitation, 400M-FLOPS target), producing a *family* (B0–B7) that reaches better accuracy with far fewer parameters and FLOPS than the ConvNets compared (Figures 1, 5) — while Table 3 shows that the scaling method also lifts MobileNets and ResNet, and Table 7 that on B0 itself it beats scaling a single dimension. The authors name a third cause of the gains, training settings "customized for EfficientNet" (§5.2).

## Lineage

**Grew out of**

- Tan, 2019, MnasNet: platform-aware neural architecture search for mobile (`tan2019mnasnet`; method; no page here). For: EfficientNet, a new baseline network and the family scaled up from it. Kept: The multi-objective architecture search with its search space and optimisation goal; the resulting network is similar to MnasNet. Changed: The search optimises the number of operations (FLOPS) instead of the latency on a device and has a larger target; the network found is then scaled up with the compound method. “Inspired by (Tan et al., 2019), we develop our baseline network by leveraging a multi-objective neural architecture search that optimizes both accuracy and FLOPS” (PDF p. 5)

**Undecided**

- Zoph and Le, 2017, Neural architecture search with reinforcement learning. For: The introduction says that the new baseline network was developed with neural architecture search, and cites this work as one of two for it. Against: The paper names no procedure that it takes over from this work; the search that it describes follows MnasNet.

**Source not named**

- compound scaling method: the paper names no earlier work as its source; it presents the method as following from its own observations on scaling.

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: EfficientNet is trained with batch normalization. The paper also names the technique as one of those that ease the training of very deep networks, although the gain in accuracy from more depth still shrinks.
- [src-mobilenet-2017](src-mobilenet-2017.md) (uses) MobileNets: EfficientNet tries its compound scaling on MobileNets, networks that can be scaled by width, and reports better accuracy than with scaling a single dimension. They are a test case; the baseline of EfficientNet itself is a newly developed network.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The authors test compound scaling on ResNet and report higher accuracy than with single-dimension scaling. They also compare EfficientNet and ResNet on accuracy, size and speed.
- [src-googlenet-2014](src-googlenet-2014.md) (compares-with) GoogLeNet: The paper compares EfficientNet with Inception-v3 and Inception-v4, later versions of the design behind GoogLeNet. EfficientNet achieves similar image recognition accuracy with far fewer parameters.
- neural-architecture-search (applies) Neural architecture search: The authors use neural architecture search to find EfficientNet’s starting design, weighing image recognition accuracy against the number of computing operations.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: The authors test transfer learning by taking EfficientNet models trained on ImageNet and continuing their training on new datasets.
- [src-alexnet-2012](src-alexnet-2012.md) (cites) AlexNet: The EfficientNet paper takes the ImageNet victory of AlexNet as the starting point of the trend towards ever bigger and more accurate convolutional networks, and argues that further gains now need better efficiency.
- [convolution](../concepts/convolution.md) (related) Convolution: EfficientNet is a convolutional network, and the paper studies how such networks should be enlarged: by raising depth, width and image resolution together in fixed proportions, without changing the operations inside the layers.
- image-classification (related) Image classification: EfficientNets are trained on ImageNet, a collection used for image classification. The paper asks how to enlarge convolutional networks so that their accuracy there rises while the computing cost stays within a given limit.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that takes something from this work into its own.
- [src-deit-2020](src-deit-2020.md) (later-work) DeiT: A later paper that sets itself beside this work.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (later-work) Scaling laws for neural language models: A later paper that sets itself beside this work.
- [src-vit-2020](src-vit-2020.md) (later-work) ViT: A later paper that sets itself beside this work.

## Common confusions

- **Compound scaling (the method) vs EfficientNet (the architecture)** — two separable contributions: Figure 8 and Table 7 start from the same B0 and show what the *method* alone adds (by the paper "up to 2.5%" over single-dimension scaling); Tables 2/5 showcase the method × NAS-baseline combination, together with training settings customized for EfficientNet.
- **"Depth multiplier" ≠ depth coefficient d** — the paper's footnote 2: "In some literature, scaling number of channels is called 'depth multiplier', which means the same as our width coefficient w." So MobileNet's α (its width multiplier) maps to *w* here — not to *d* (on this page the letter α stands for the base ratio of depth) — and the generic alternate name "depth multiplier" that the footnote attributes to "some literature" likewise refers to channel scaling (w). See [src-mobilenet-2017](src-mobilenet-2017.md).
- **d/w/r vs α/β/γ vs φ** — d, w, r are the actual per-dimension scaling coefficients; α, β, γ are the *base ratios* fixed by one grid search at φ=1; φ is the only user-facing dial: $`d=\alpha^\phi`$, $`w=\beta^\phi`$, $`r=\gamma^\phi`$.
- **Why α·β²·γ² ≈ 2** — width and resolution cost FLOPS *quadratically* (β², γ²) while depth costs linearly (α); the constraint makes each φ-step approximately double FLOPS (≈2^φ times the baseline's).
- **FLOPS ≠ parameters ≠ latency** — three different budgets: e.g. resolution scaling adds FLOPS but, in a network of this kind, no parameters (general background, not stated in the paper); Table 4 measures real CPU latency separately (B1 5.7x faster than ResNet-152) rather than inferring it from FLOPS.
- **EfficientNet-B0 vs MnasNet** — same search space, but the search for B0 optimized FLOPS, not latency on a device; B0 is "slightly bigger due to the larger FLOPS target" (400M).

## Glossary terms

- **Compound scaling** — uniformly scaling depth, width, and resolution by α^φ, β^φ, γ^φ, with the constants α, β, γ fixed once under α·β²·γ² ≈ 2.
- **Compound coefficient (φ)** — the user-specified resource dial; total FLOPS grow to about 2^φ times the baseline's.
- **Width (w) / depth (d) / resolution (r) coefficients** — per-dimension scaling multipliers on channels / layers / input size.
- **EfficientNet-B0…B7** — the family obtained by scaling the NAS-found B0 with increasing φ. The paper does not list the φ of each model, and FLOPS do not double from one to the next (B1 to B2: 0.70B to 1.0B), so the number in the name should not be read as φ.
- **MBConv** — mobile inverted bottleneck block (from MobileNetV2/MnasNet), B0's main building block, here with squeeze-and-excitation added. The paper names the block and its sources and does not explain it; it is not ResNet's bottleneck block (general background, not stated in the paper).
- **Observation 1 / Observation 2** — the paper's two named empirical findings (single-dimension saturation; the need to balance all three dimensions).
- **minival** — 25K images held out from the ImageNet training set for early stopping.
- **FLOPS** — the compute measure used throughout: here the number of operations that the network needs for one image, not a speed per second and not the cost of training (B0's NAS target: 400M).

## Quotes

- "is there a principled method to scale up ConvNets that can achieve better accuracy and efficiency?" — p. 1, §1
- "carefully balancing network depth, width, and resolution can lead to better performance" — p. 1, Abstract
- "there exists certain relationship between network width and depth, but to our best knowledge, we are the first to empirically quantify the relationship among all three dimensions of network width, depth, and resolution." — p. 2, §1
- "Observation 1 – Scaling up any dimension of network width, depth, or resolution improves accuracy, but the accuracy gain diminishes for bigger models." — p. 4, §3.2
- "Observation 2 – In order to pursue better accuracy and efficiency, it is critical to balance all dimensions of network width, depth, and resolution during ConvNet scaling." — p. 4, §3.3
- "the effectiveness of model scaling heavily depends on the baseline network" — p. 2, §1
- "In particular, our EfficientNet-B7 achieves state-of-the-art 84.3% top-1 accuracy on ImageNet, while being 8.4x smaller and 6.1x faster on inference than the best existing ConvNet." — p. 1, Abstract

## Open Questions

- Several small as-printed numeric variations exist across the source's own tables (transcribed faithfully per table on this page): B1 = 79.1% (Table 2) vs 78.8% (Table 4); B7 = 84.3% (Table 2) vs 84.4% (Table 4); B0 = 77.1%/0.39B (Table 2) vs 77.3%/0.4B (Table 7), while the curves of Figures 3 and 8 start at about 76.1% (read off the plots); B4 = 82.9% (Table 2) vs 83.0% (§1); ResNet-50 = 76.0% (Table 2) vs 76.3% (§1); NASNet-A = 82.7% (Table 2, Figure 1) vs 80.7% (Figure 5); SENet params = 146M (Table 2) vs 145M (§2); GPipe params = 557M (text/Table 2) vs 556M (Figure 1, Table 5); EfficientNet params are lower in Table 5 than in Table 2 (e.g. B0 4M vs 5.3M, B7 64M vs 66M). The differences in accuracy are likely different runs or roundings; these do not explain the lower parameter counts (perhaps Table 5 leaves out the output layer for ImageNet, which is our guess). The source does not reconcile any of them.
- The α·β²·γ² ≈ 2 constraint pins each φ-step to FLOPS-doubling — is the doubling granularity itself optimal, or just convenient?
- α, β, γ are searched once at φ=1 on the small baseline and reused for all φ; the paper concedes searching around a large model can "achieve even better performance" but is too expensive, and says of the optimal d, w, r that "the values change under different resource constraints" (§3.2) — how much accuracy do the fixed ratios cost at B7 scale?
- How much of the B0–B7 frontier comes from the baseline's NAS + MBConv + squeeze-and-excitation versus the scaling recipe? (Table 7 and Figure 8 answer it for the recipe on B0, up to about 4B FLOPS; the decomposition at B7 scale is untested in the source.)
- The paper attributes its gains to "better architectures, better scaling, and better training settings" (SiLU/Swish-1, AutoAugment, stochastic depth, scaled dropout). It isolates the scaling method on B0 (§6), but not the training settings; how much do these contribute?
- Resolution r = 2.5 corresponds to 560×560 in Figure 3 — how does compound scaling carry over to object detection, where resolutions such as 600×600 are widely used (§3.2)?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-efficientnet-2019-reverify.md`). All numbers (Tables 1–8 cell-by-cell), figures, metadata, and prose re-verified clean. 1 quote-fidelity fix: the `## Quotes` entry attributed to "p. 1, Abstract" had the two dimensions transposed — restored to the Abstract's actual order "carefully balancing network **depth, width**, and resolution" (verified against PDF p.1 + extract line 12). The page's two *other* "width, depth" quotes (the §1 "first to empirically quantify" and §3.3 Observation 2) match their own source locations verbatim (source body uses "width, depth"; only the Abstract uses "depth, width") and were correctly left unchanged. Status stays `ai-verified`; the four AI-audit fields preserved.

</details>

