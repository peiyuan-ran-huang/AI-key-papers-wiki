---
title: "MobileNets: efficient convolutional neural networks for mobile vision applications"
type: source
tags: [CNN, CV, efficiency, mobile]
created: 2026-06-07
last_updated: 2026-12-09
status: cross-verified
sources: [howard2017mobilenet]
audit_scope: facts-and-teaching
audited_on: 2026-06-16
audited_by: paper-audit-v0.5.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-06-16
citation_key: howard2017mobilenet
arxiv_id: "1704.04861"
year: 2017
category: cv
architecture_family: cnn
paradigm: supervised
key_innovation: "Builds an entire small, low-latency CNN from depthwise separable convolutions (per-channel filtering + 1×1 pointwise combining — 8 to 9 times less computation than standard 3×3 convolutions) and adds two global hyper-parameters, width multiplier α and resolution multiplier ρ, that smoothly trade accuracy for latency and size."
lineage: []
task: image-classification
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-06-16, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications (2017)

## TL;DR

MobileNets build an ImageNet-class CNN almost entirely out of **depthwise separable convolutions** — a factorized convolution that filters each channel separately and then combines channels with a cheap 1×1 convolution, costing 8-9× less computation than standard 3×3 convolutions. The baseline reaches 70.6% ImageNet accuracy with 4.2M parameters and 569M Mult-Adds (VGG-16: 71.5% with 138M parameters and 15300M Mult-Adds), and two global knobs — **width multiplier α** and **resolution multiplier ρ** — shrink the network smoothly along a log-linear accuracy/computation curve. Effectiveness is demonstrated across object detection, fine-grained recognition, face attributes, geolocalization, and face embeddings.

## 🎓 For the newcomer

- **Intuition** — A standard convolution does two jobs in one expensive step: it *filters* spatial patterns AND *combines* information across all input channels simultaneously (cost: $`D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F`$ — note how kernel size, input channels, and output channels all multiply together). MobileNet's core trick is to split those jobs: a **depthwise convolution** applies a single filter per input channel (spatial filtering only), then a **pointwise 1×1 convolution** linearly combines the channels. Splitting breaks the multiplicative interaction between kernel size and output-channel count, cutting computation to roughly 1/8–1/9 for 3×3 kernels at "only a small reduction in accuracy." Then, because one size never fits all devices, two dials shrink the whole network: α thins every layer's channels, ρ shrinks the input image.
- **Prerequisites** — [convolution](../concepts/convolution.md) and CNN basics ([AlexNet](src-alexnet-2012.md) for the ImageNet context); [batch normalization](src-batchnorm-2015.md) (used after every MobileNet layer); the channel/feature-map vocabulary (depthwise-separable-convolution is this page's own subject); for the application sections, object-detection and [Faster R-CNN](src-faster-rcnn-2015.md)/SSD frameworks; knowledge-distillation for the face-model experiments.
- **Analogy** *(analogies, not identities)* — A standard convolution is like a **fully saturated statistical model** that estimates every spatial-pattern × channel-combination interaction at once; the depthwise separable factorization is like re-specifying it as **main effects plus a simple combination layer** — per-channel effects first (depthwise), then a cheap linear mixer (pointwise 1×1) — drastically fewer parameters for nearly the same fit. The two multipliers are like **pre-specified design knobs in a study budget**: as with the power curve trading sample size against precision, α and ρ trade compute against accuracy along a known, smooth (log-linear) curve, so you pick the operating point your "budget" (latency/memory) affords instead of redesigning ad hoc. And distilling the face classifier is like fitting a **parsimonious clinical risk score calibrated to reproduce a complex model's predictions** rather than re-deriving it from raw outcomes.
- **Why it mattered** — It made *efficiency* (latency and size, not just accuracy) a first-class, quantified design axis: the paper publishes the whole trade-off curve (16 models from α × ρ) rather than one point, and shows the same backbone serving classification, detection, faces, and geolocation. The MobileNet line became a standard family for on-device vision *(post-publication context — the 2017 source itself documents only the comparisons and applications described below)*.

## Background

CNNs had become "ubiquitous in computer vision ever since AlexNet popularized deep convolutional neural networks by winning the ImageNet Challenge: ILSVRC 2012," and "the general trend has been to make deeper and more complicated networks in order to achieve higher accuracy" — but real-world applications (robotics, self-driving car, augmented reality) "need to be carried out in a timely fashion on a computationally limited platform."

Prior small-network approaches split into "compressing pretrained networks or training small networks directly" (compression via product quantization, hashing, pruning/vector-quantization/Huffman coding; factorizations; distillation; low-bit networks). The paper positions MobileNets as a class of architectures "that allows a model developer to specifically choose a small network that matches the resource restrictions (latency, size) for their application," and emphasizes: "MobileNets primarily focus on optimizing for latency but also yield small networks. Many papers on small networks focus only on size but do not consider speed."

The core building block has its own lineage: depthwise separable convolutions were "initially introduced in [26]" (Sifre's rigid-motion scattering PhD work) "and subsequently used in Inception models [13] to reduce the computation in the first few layers"; related lines include Flattened networks, Factorized Networks, Xception (which "demonstrated how to scale up depthwise separable filters to out perform Inception V3 networks"), and SqueezeNet.

## Method

**Depthwise separable convolution (§3.1).** A standard convolutional layer takes a $`D_F \times D_F \times M`$ feature map $`\mathbf{F}`$ and produces a $`D_F \times D_F \times N`$ feature map $`\mathbf{G}`$ (square maps, stride one and padding assumed), parameterized by a kernel $`\mathbf{K}`$ of size $`D_K \times D_K \times M \times N`$:

```math
\mathbf{G}_{k,l,n} = \sum_{i,j,m} \mathbf{K}_{i,j,m,n} \cdot \mathbf{F}_{k+i-1,\, l+j-1,\, m} \qquad (1)
```

with computational cost

```math
D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F \qquad (2)
```

— "the computational cost depends multiplicatively on the number of input channels $`M`$, the number of output channels $`N`$, the kernel size $`D_k \times D_k`$ and the feature map size $`D_F \times D_F`$." Depthwise separable convolution factorizes this into two layers: a **depthwise convolution** applying one filter per input channel,

```math
\hat{\mathbf{G}}_{k,l,m} = \sum_{i,j} \hat{\mathbf{K}}_{i,j,m} \cdot \mathbf{F}_{k+i-1,\, l+j-1,\, m} \qquad (3)
```

(kernel $`\hat{\mathbf{K}}`$ of size $`D_K \times D_K \times M`$; the $`m_{th}`$ filter applied to the $`m_{th}`$ channel) costing

```math
D_K \cdot D_K \cdot M \cdot D_F \cdot D_F \qquad (4)
```

— "extremely efficient relative to standard convolution. However it only filters input channels, it does not combine them to create new features" — followed by a **pointwise 1×1 convolution** that linearly combines the depthwise outputs. Together ("originally introduced in [26]"):

```math
D_K \cdot D_K \cdot M \cdot D_F \cdot D_F + M \cdot N \cdot D_F \cdot D_F \qquad (5)
```

a reduction of

```math
\frac{D_K \cdot D_K \cdot M \cdot D_F \cdot D_F + M \cdot N \cdot D_F \cdot D_F}{D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F} = \frac{1}{N} + \frac{1}{D_K^2}
```

"MobileNet uses 3×3 depthwise separable convolutions which uses between 8 to 9 times less computation than standard convolutions at only a small reduction in accuracy as seen in Section 4." MobileNets use both batchnorm and ReLU nonlinearities for both layers.

**Network structure (§3.2).** All layers are depthwise separable except the first (a full convolution). "All layers are followed by a batchnorm [13] and ReLU nonlinearity with the exception of the final fully connected layer which has no nonlinearity and feeds into a softmax layer for classification." Down-sampling is handled with strided convolution (in the depthwise convolutions and the first layer); a final average pooling reduces spatial resolution to 1 before the FC layer. "Counting depthwise and pointwise convolutions as separate layers, MobileNet has 28 layers." The full body architecture (Table 1, verbatim):

| Type / Stride | Filter Shape | Input Size |
|---|---|---|
| Conv / s2 | 3×3×3×32 | 224×224×3 |
| Conv dw / s1 | 3×3×32 dw | 112×112×32 |
| Conv / s1 | 1×1×32×64 | 112×112×32 |
| Conv dw / s2 | 3×3×64 dw | 112×112×64 |
| Conv / s1 | 1×1×64×128 | 56×56×64 |
| Conv dw / s1 | 3×3×128 dw | 56×56×128 |
| Conv / s1 | 1×1×128×128 | 56×56×128 |
| Conv dw / s2 | 3×3×128 dw | 56×56×128 |
| Conv / s1 | 1×1×128×256 | 28×28×128 |
| Conv dw / s1 | 3×3×256 dw | 28×28×256 |
| Conv / s1 | 1×1×256×256 | 28×28×256 |
| Conv dw / s2 | 3×3×256 dw | 28×28×256 |
| Conv / s1 | 1×1×256×512 | 14×14×256 |
| 5× { Conv dw / s1 ; Conv / s1 } | { 3×3×512 dw ; 1×1×512×512 } | { 14×14×512 ; 14×14×512 } |
| Conv dw / s2 | 3×3×512 dw | 14×14×512 |
| Conv / s1 | 1×1×512×1024 | 7×7×512 |
| Conv dw / s2 | 3×3×1024 dw | 7×7×1024 |
| Conv / s1 | 1×1×1024×1024 | 7×7×1024 |
| Avg Pool / s1 | Pool 7×7 | 7×7×1024 |
| FC / s1 | 1024×1000 | 1×1×1024 |
| Softmax / s1 | Classifier | 1×1×1000 |

**Implementability.** Mult-Add counts alone are not enough — operations must be "efficiently implementable": unstructured sparse matrix operations are "not typically faster than dense matrix operations until a very high level of sparsity." MobileNet puts nearly all computation into dense 1×1 convolutions, implementable directly with highly optimized GEMM without the im2col memory reordering ordinary convolutions need: "MobileNet spends 95% of it's computation time in 1×1 convolutions which also has 75% of the parameters as can be seen in Table 2. Nearly all of the additional parameters are in the fully connected layer."

| Type (Table 2) | Mult-Adds | Parameters |
|---|---|---|
| Conv 1×1 | 94.86% | 74.59% |
| Conv DW 3×3 | 3.06% | 1.06% |
| Conv 3×3 | 1.19% | 0.02% |
| Fully Connected | 0.18% | 24.33% |

**Training.** TensorFlow, RMSprop with asynchronous gradient descent "similar to Inception V3"; but "contrary to training large models we use less regularization and data augmentation techniques because small models have less trouble with overfitting": no side heads or label smoothing, reduced image distortions (smaller crops), and "very little or no weight decay (l2 regularization) on the depthwise filters" since they have so few parameters. All ImageNet models were trained with the same training parameters regardless of size.

**Width multiplier α (§3.3).** Thins the network uniformly at each layer: input channels $`M \to \alpha M`$, output channels $`N \to \alpha N`$; cost becomes

```math
D_K \cdot D_K \cdot \alpha M \cdot D_F \cdot D_F + \alpha M \cdot \alpha N \cdot D_F \cdot D_F \qquad (6)
```

with $`\alpha \in (0, 1]`$, typical settings 1, 0.75, 0.5, 0.25 ($`\alpha = 1`$ is baseline). It reduces computation and parameters "quadratically by roughly $`\alpha^2`$" and "needs to be trained from scratch."

**Resolution multiplier ρ (§3.4).** Applied to the input image (and hence every internal representation), "implicitly set … by setting the input resolution" — 224, 192, 160 or 128; cost becomes

```math
D_K \cdot D_K \cdot \alpha M \cdot \rho D_F \cdot \rho D_F + \alpha M \cdot \alpha N \cdot \rho D_F \cdot \rho D_F \qquad (7)
```

reducing computation "by $`\rho^2`$" (parameters unchanged). Worked example (Table 3, cumulative rows, for a layer with $`D_K = 3`$, $`M = 512`$, $`N = 512`$, $`D_F = 14`$): full convolution 462M Mult-Adds / 2.36M params → depthwise separable 52.3 / 0.27 → +α=0.75: 29.6 / 0.15 → +ρ=0.714: 15.1 / 0.15.

## Results

All numbers verbatim from the source (transcribed from the visual PDF renders). ImageNet figures are accuracy (%); Mult-Adds in millions unless stated; parameters in millions.

**Depthwise separable vs full convolution (Table 4):** Conv MobileNet 71.7% / 4866 / 29.3 vs MobileNet 70.6% / 569 / 4.2 — depthwise separability "only reduces accuracy by 1% on ImageNet" while "saving tremendously on mult-adds and parameters."

**Thinner vs shallower (Table 5):** 0.75 MobileNet (68.4% / 325 / 2.6) vs a Shallow MobileNet with the 5 layers of 14×14×512 separable filters removed (65.3% / 307 / 2.9): "at similar computation and number of parameters … making MobileNets thinner is 3% better than making them shallower."

**Width multiplier (Table 6):** 1.0 MobileNet-224 → 70.6% / 569 / 4.2; 0.75 → 68.4% / 325 / 2.6; 0.5 → 63.7% / 149 / 1.3; 0.25 → 50.6% / 41 / 0.5. "Accuracy drops off smoothly until the architecture is made too small at α = 0.25."

**Resolution multiplier (Table 7):** 224 → 70.6% / 569 / 4.2; 192 → 69.1% / 418 / 4.2; 160 → 67.2% / 290 / 4.2; 128 → 64.4% / 186 / 4.2. "Accuracy drops off smoothly across resolution." Across the 16 α×ρ cross-product models, "results are log linear with a jump when models get very small at α = 0.25" (Figure 4); parameters do not vary with input resolution (Figure 5).

**Against popular models (Table 8, as benchmarked in this paper):**

| Model | ImageNet Accuracy | Million Mult-Adds | Million Parameters |
|---|---|---|---|
| 1.0 MobileNet-224 | 70.6% | 569 | 4.2 |
| GoogleNet | 69.8% | 1550 | 6.8 |
| VGG 16 | 71.5% | 15300 | 138 |

"MobileNet is nearly as accurate as VGG16 while being 32 times smaller and 27 times less compute intensive. It is more accurate than GoogleNet while being smaller and more than 2.5 times less computation." *(These are the MobileNet authors' own benchmark figures — the GoogLeNet and VGG papers report their results in other metrics/protocols; see [src-googlenet-2014](src-googlenet-2014.md) and [src-vggnet-2014](src-vggnet-2014.md).)*

**Smaller comparison (Table 9):** 0.50 MobileNet-160 (60.2% / 76 / 1.32) vs Squeezenet (57.5% / 1700 / 1.25) vs AlexNet (57.2% / 720 / 60): "Reduced MobileNet is 4% better than AlexNet while being 45× smaller and 9.4× less compute than AlexNet. It is also 4% better than Squeezenet at about the same size and 22× less computation."

**Fine-grained recognition (Stanford Dogs, Table 10):** noisy-web-data pretraining then fine-tuning; Inception V3 84% top-1 / 5000 / 23.2 vs 1.0 MobileNet-224 83.3% / 569 / 3.3 (0.75-224: 81.9% / 325 / 1.9; 1.0-192: 81.9% / 418 / 3.3; 0.75-192: 80.5% / 239 / 1.9) — "MobileNet can almost achieve the state of the art results … at greatly reduced computation and size."

**Large-scale geolocalization (PlaNet re-trained on MobileNet, Table 11):** the full Inception-V3-based PlaNet has "52 million parameters and 5.74 billion mult-adds"; the MobileNet version "only 13 million parameters with the usual 3 million for the body and 10 million for the final layer and 0.58 Million mult-adds" *(so printed in the source — see Open Questions)*. Localization accuracy (% of Im2GPS test set within distance):

| Scale | Im2GPS | PlaNet | PlaNet MobileNet |
|---|---|---|---|
| Continent (2500 km) | 51.9% | 77.6% | 79.3% |
| Country (750 km) | 35.4% | 64.0% | 60.3% |
| Region (200 km) | 32.1% | 51.1% | 45.2% |
| City (25 km) | 21.9% | 31.7% | 31.7% |
| Street (1 km) | 2.5% | 11.0% | 11.4% |

"the MobileNet version delivers only slightly decreased performance compared to PlaNet despite being much more compact. Moreover, it still outperforms Im2GPS by a large margin."

**Face attributes (distillation, Table 12):** a 75M-parameter / 1600M-Mult-Adds in-house face attribute classifier (the §4.5 prose figure; Table 12's own Baseline row prints 7.5 million parameters — an internal inconsistency of the source, see Open Questions) is compressed by **distillation** — "training the classifier to emulate the outputs of a larger model instead of the ground-truth labels" — and "the end system not only requires no regularization (e.g. weight-decay and early-stopping), but also demonstrates enhanced performances": 1.0 MobileNet-224 reaches 88.7% mean AP at 568M Mult-Adds (baseline: 86.9% at 1600M); even 0.25 MobileNet-128 holds 86.4% at 15M Mult-Adds — "a similar mean average precision … while consuming only 1% the Multi-Adds."

**Object detection (COCO, Table 13; mAP @ IoU=0.50:0.05:0.95; Billion Mult-Adds):** under both SSD 300 and Faster-RCNN (300/600 input; 300 RPN proposals per image; trained on COCO train+val excluding 8k minival, evaluated on minival):

| Framework / Resolution | Model | mAP | Billion Mult-Adds | Million Parameters |
|---|---|---|---|---|
| SSD 300 | deeplab-VGG | 21.1% | 34.9 | 33.1 |
| SSD 300 | Inception V2 | 22.0% | 3.8 | 13.7 |
| SSD 300 | MobileNet | 19.3% | 1.2 | 6.8 |
| Faster-RCNN 300 | VGG | 22.9% | 64.3 | 138.5 |
| Faster-RCNN 300 | Inception V2 | 15.4% | 118.2 | 13.3 |
| Faster-RCNN 300 | MobileNet | 16.4% | 25.2 | 6.1 |
| Faster-RCNN 600 | VGG | 25.7% | 149.6 | 138.5 |
| Faster-RCNN 600 | Inception V2 | 21.9% | 129.6 | 13.3 |
| Faster-RCNN 600 | Mobilenet | 19.8% | 30.5 | 6.1 |

"For both frameworks, MobileNet achieves comparable results to other networks with only a fraction of computational complexity and model size."

**Face embeddings (FaceNet distillation, Table 14):** FaceNet (83% 1e-4 accuracy / 1600 / 7.5) distilled into MobileNets by "minimizing the squared differences of the output" on training data: 1.0 MobileNet-160 → 79.4% / 286 / 4.9; 1.0 MobileNet-128 → 78.3% / 185 / 5.5; 0.75 MobileNet-128 → 75.2% / 166 / 3.4; 0.75 MobileNet-128 → 72.5% / 108 / 3.8 *(the last two rows carry the same model label with different numbers — so printed in the source; see Open Questions)*.

## Figures

> Figure images extracted **2026-06-07** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-mobilenet-2017/manifest.json`. All 9 PDF pages were read as visual renders at ingest. Two manifest entries used the Tier-3 page-adjacency caption fallback: idx-1 (Figure 2 — image content verified correct at ingest) and idx-5, which the fallback **mislabelled "Table 12"** — the image was verified at ingest to be **Figure 6** (the MobileNet SSD detection example on p. 7); the manifest is extractor ground-truth and is not hand-edited, so the mislabel is documented here instead. Docling additionally detected 16 tables (not copied into the manifest; v0.1 limitation) — all 14 numbered tables are transcribed in `## Method`/`## Results`.

- **Figure 1 — applications.** "MobileNet models can be applied to various recognition tasks for efficient on device intelligence." (Object detection, fine-grain classification, face attributes, landmark recognition around a phone.)
  *Figure omitted in the public edition; see Figure 1 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 1.*
- **Figure 2 — the factorization.** "The standard convolutional filters in (a) are replaced by two layers: depthwise convolution in (b) and pointwise convolution in (c) to build a depthwise separable filter." (Caption adjacency-matched by the extractor; image content verified at ingest.)
  *Figure omitted in the public edition; see Figure 2 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 2.*
- **Figure 3 — layer structure.** "Left: Standard convolutional layer with batchnorm and ReLU. Right: Depthwise Separable convolutions with Depthwise and Pointwise layers followed by batchnorm and ReLU."
  *Figure omitted in the public edition; see Figure 3 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 3.*
- **Figure 4 — accuracy vs computation.** "This figure shows the trade off between computation (Mult-Adds) and accuracy on the ImageNet benchmark. Note the log linear dependence between accuracy and computation." (16 models: α ∈ {1, 0.75, 0.5, 0.25} × resolution ∈ {224, 192, 160, 128}.)
  *Figure omitted in the public edition; see Figure 4 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 4.*
- **Figure 5 — accuracy vs parameters.** "This figure shows the trade off between the number of parameters and accuracy on the ImageNet benchmark. The colors encode input resolutions. The number of parameters do not vary based on the input resolution."
  *Figure omitted in the public edition; see Figure 5 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 5.*
- **Figure 6 — detection example.** "Example objection detection results using MobileNet SSD." *(caption verbatim, including the source's "objection";* the extracted file is named `fig-06-page-7.png` and is mislabelled "Table 12" in the manifest by the Tier-3 adjacency fallback — image content verified to be this figure.)
  *Figure omitted in the public edition; see Figure 6 in the [original paper](https://arxiv.org/abs/1704.04861).*
  *Source: Howard et al. (2017), "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications", Fig 6.*

## Key innovation

1. **An architecture built from depthwise separable convolutions** — not the first use of the factorization (Sifre introduced it; Inception used it in early layers; Xception scaled it), but MobileNet makes it the bulk of the network fabric (26 of the 28 layers — all but the first full convolution and the final fully connected layer) and engineers it for real hardware: ~95% of compute lands in dense 1×1 convolutions that run directly as optimized GEMM with no im2col reordering.
2. **Two global shrinking hyper-parameters with a published trade-off curve** — width multiplier α (≈α² compute/params) and resolution multiplier ρ (≈ρ² compute) define a whole *family* of 16 models on a smooth log-linear accuracy/computation frontier, letting a developer "choose the right sized model for their application based on the constraints of the problem."

## Lineage

**Builds on** — **nothing: `lineage: []`, which asserts that the paper makes no *per-work* derivation claim** (§2 as narrowed by `_meta/decisions/0020`; the field records the paper's own claim, never what this vault holds). MobileNet says three times what it is built from and names **no work** at any of them: "MobileNets are based on a streamlined architecture that uses depthwise separable convolutions" (Abstract), "The MobileNet model is based on depthwise separable convolutions" (§3.1), and "We proposed a new model architecture called MobileNets based on depthwise separable convolutions" (§5). The object is an **operation**, not a work.

**The one sentence that does attach a citation to it — and why it still withholds.** §2 reads "MobileNets are built primarily from depthwise separable convolutions **initially introduced in [26]** and subsequently used in Inception models [13]", ref [26] being Sifre's rigid-motion-scattering PhD thesis. That is the shape §2 admits for *one named artifact whose citations identify who proposed that artifact* — but the artifact here is a **convolution operation the paper instantiates off the shelf**, which the same rule excludes "whether or not they are named" and "however central they are to the system that was built". Under the vault's inverted evidence burden the borderline resolves to **no key**. Recorded rather than left silent, so a reader can check the withholding instead of having to trust it.

**`ioffe2015batchnorm` WITHDRAWN 2026-08-25 — and the enumeration behind it is provable, not grep-bounded.** The bibliography's own back-reference list reads "[13] S. Ioffe and C. Szegedy. Batch normalization … 2015. **1, 3, 7**", so ref [13] is cited on exactly three pages, and all three fall in excluded classes: p.1 (§2) credits *Inception models* — not MobileNet — with having "subsequently used" depthwise separable convolutions; p.3 (§3.2) instantiates the component, "All layers are followed by a batchnorm [13] and ReLU nonlinearity"; and p.7 (§4.6) uses it as a **baseline label**, "MobileNet is compared to VGG and Inception V2 [13]". No site predicates a derivation of MobileNet on Ioffe & Szegedy. The page's own reading of ref [13]'s double duty was accurate and is kept above; only the key it was made to carry was not.

**Cited, but not lineage** — Xception (Chollet, ref [3] — scaling depthwise separable filters), Inception V3 (ref [31] — training methodology, and the PlaNet backbone MobileNet replaces in §4.4), Hinton et al.'s distillation (ref [9]) for the §4.5 face-attribute experiments, and the compression/factorization literature.

**Led to** — the efficient-on-device model family (MobileNetV2/V3 and successors) *(post-publication context — not in this source)*; within the vault, [src-efficientnet-2019](src-efficientnet-2019.md) (led-to) — EfficientNet cites MobileNets as a **width**-scaling precursor (its §2 *Model Scaling* and §3.2 *Width (w)* paragraphs; its §3.2 *Resolution (r)* paragraph cites other work, so MobileNet's own ρ multiplier is **not** among EfficientNet's cited resolution precursors — the "width and resolution" framing this page carried until 2026-08-25 over-attributed the second half) and compound-scales MobileNetV1 in its Table 3 (a forward, post-publication link). **The typed verb is retained deliberately, after EfficientNet's `howard2017mobilenet` key was withdrawn the same day**: this warrant is read off EfficientNet's own text and never off its `lineage:` field, so it is not the circular-warrant class that forced the [src-u-net-2015](src-u-net-2015.md) and Stable-Diffusion retypes. Whether `led-to` is strictly the reciprocal of a `lineage:` edge or an independent forward-influence claim is the open question annotated on [src-gan-2014](src-gan-2014.md), and only the first reading would force a retype here. MobileNet's comparisons position it against [src-vggnet-2014](src-vggnet-2014.md) (contrasts-with) and [src-googlenet-2014](src-googlenet-2014.md) (contrasts-with) (Table 8), and it plugs into [src-faster-rcnn-2015](src-faster-rcnn-2015.md)/SSD as a detection backbone (Table 13).

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) — BN after every layer, a component instantiated off the shelf and **not** an ancestor (typed verb cut with the `lineage:` key on 2026-08-25, Convention 12); ref [13] doubles as the "Inception models" citation in §2's depthwise-separable history and as the "Inception V2" baseline label in §4.6.
- [src-vggnet-2014](src-vggnet-2014.md) (contrasts-with) — "nearly as accurate as VGG16 while being 32 times smaller and 27 times less compute intensive" (Table 8).
- [src-googlenet-2014](src-googlenet-2014.md) (contrasts-with) — more accurate than GoogleNet, smaller, >2.5× less computation (Table 8); the training regime follows the Inception line.
- [src-alexnet-2012](src-alexnet-2012.md) (contrasts-with) — the historical anchor ("ever since AlexNet popularized…"); 0.50 MobileNet-160 beats it by 4% at 45× smaller (Table 9).
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) — one of the two detection frameworks MobileNet is evaluated under (Table 13).
- [src-efficientnet-2019](src-efficientnet-2019.md) (led-to) — EfficientNet cites MobileNets as a **width**-scaling precursor (not a resolution one) and compound-scales MobileNetV1 in its Table 3; post-publication forward link.
- [convolution](../concepts/convolution.md) · depthwise-separable-convolution · object-detection · knowledge-distillation

## Common confusions

- **Depthwise vs pointwise vs depthwise separable** — three terms, one block: *depthwise* convolution = one spatial filter per input channel (no channel mixing); *pointwise* = the 1×1 convolution that mixes channels; *depthwise separable* = the two in sequence, replacing one standard convolution.
- **MobileNet did not invent depthwise separable convolutions** — the paper itself credits Sifre (ref [26]) for the introduction and Inception models for early use; MobileNet's contribution is building (nearly) the whole network from them plus the shrinking hyper-parameters.
- **Width multiplier α vs resolution multiplier ρ** — α thins channels and cuts *both* computation and parameters (≈α²); ρ shrinks the input image and cuts computation (≈ρ²) but **not** parameters (Figure 5's point). For α the paper states the new reduced structure "needs to be trained from scratch"; ρ is simply "implicitly set … by setting the input resolution" (the from-scratch requirement is stated only for α).
- **Mult-Adds ≠ wall-clock speed** — the paper stresses implementability: dense 1×1 convolutions map straight onto optimized GEMM, whereas equal-Mult-Add unstructured sparse ops are usually slower; counting operations is a proxy, not the guarantee.
- **MobileNet (this paper, v1) vs later versions** — MobileNetV2/V3 etc. are different architectures *(post-publication context)*; this page covers only the 2017 original.
- **Distillation here ≠ ordinary fine-tuning** — the face-attribute and FaceNet models are trained to *emulate a larger model's outputs* (not ground-truth labels), which the paper highlights as enabling training from large unlabeled data and removing regularization needs.

## Glossary terms

- **Depthwise separable convolution** — factorized convolution: depthwise (per-channel spatial filter) + pointwise (1×1 channel combination); cost Eq. (5), reduction $`1/N + 1/D_K^2`$.
- **Depthwise convolution** — "a single filter per each input channel (input depth)."
- **Pointwise convolution** — "a simple 1×1 convolution … used to create a linear combination of the output of the depthwise layer."
- **Width multiplier α** — global channel-thinning knob, $`\alpha \in (0,1]`$; cost and parameters shrink ≈α².
- **Resolution multiplier ρ** — input-resolution knob, $`\rho \in (0,1]`$, set implicitly by the input size; computation shrinks ≈ρ².
- **Mult-Adds** — multiply-accumulate operation count, the paper's computation metric.
- **GEMM / im2col** — general matrix multiply; ordinary convolutions need an im2col memory reordering to use it, 1×1 convolutions do not.
- **Distillation** — training a small network to emulate a large network's outputs rather than ground-truth labels.
- **28 layers** — MobileNet's depth counting depthwise and pointwise convolutions separately.

## Quotes

- "MobileNets are based on a streamlined architecture that uses depthwise separable convolutions to build light weight deep neural networks." — p. 1, Abstract
- "MobileNets primarily focus on optimizing for latency but also yield small networks. Many papers on small networks focus only on size but do not consider speed." — p. 1, §2
- "MobileNet uses 3×3 depthwise separable convolutions which uses between 8 to 9 times less computation than standard convolutions at only a small reduction in accuracy as seen in Section 4." — p. 3, §3.1
- "MobileNet spends 95% of it's computation time in 1×1 convolutions which also has 75% of the parameters as can be seen in Table 2." — p. 4, §3.2
- "MobileNet is nearly as accurate as VGG16 while being 32 times smaller and 27 times less compute intensive." — p. 6, §4.2
- "As a next step to help adoption and exploration of MobileNets, we plan on releasing models in Tensor Flow." — p. 8, §5

## Open Questions

- The PlaNet-MobileNet passage prints "0.58 Million mult-adds" where the full PlaNet is given as "5.74 billion mult-adds" — the unit looks inconsistent in the source (a body-scale MobileNet is ~10²–10³ million Mult-Adds elsewhere in the paper); the page transcribes the source verbatim. Worth checking against any later corrected version.
- Table 14's last two rows both read "0.75 MobileNet-128" with different accuracy/Mult-Adds (75.2%/166 vs 72.5%/108) — almost certainly one row's label differs in intent (resolution or width); transcribed verbatim from the source.
- The face-attribute baseline's parameter count is internally inconsistent in the source: the §4.5 prose says "75 million parameters" while Table 12's Baseline row prints 7.5 (million parameters). The page reports the prose figure with this flag. *(Surfaced by the Gate-2 cross-model check.)*
- α and ρ are swept on a fixed grid — could the accuracy/latency frontier be improved by per-layer (non-uniform) width scaling rather than a single global α?
- The paper reports Mult-Adds, not measured latency — how well does the log-linear accuracy/Mult-Adds curve track real on-device latency across hardware?
- Why is making MobileNets thinner 3% better than making them shallower at matched cost (Table 5)? The paper reports the finding without a mechanism.
- Distillation "demonstrates enhanced performances" over the baseline for face attributes (88.7% vs 86.9% mean AP) — when does emulating a teacher beat training on labels directly?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).

</details>

