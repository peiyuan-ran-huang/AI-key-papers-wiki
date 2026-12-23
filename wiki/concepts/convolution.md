---
title: "Convolution"
type: concept
tags: [convolution, CNN, CV, receptive-field, efficiency]
created: 2026-08-29
last_updated: 2026-12-23
status: cross-verified
sources: [krizhevsky2012imagenet, simonyan2015vgg, szegedy2014googlenet, ioffe2015batchnorm, he2016resnet, ronneberger2015unet, ren2015fasterrcnn, howard2017mobilenet, tan2019efficientnet]
audit_scope: facts-and-teaching
audited_on: 2026-08-29
audited_by: opus-fresh-spawn-subagents
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-08-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-29, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Convolution

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` design in which "explorations compound"). It has cleared both AI gates on 2026-08-29 — the **source-grounding gate** and the **teaching/coherence gate** — and so sits at the vault's AI-trust terminal. **Its cross-model guarantee is *inherited*, not freshly run**: `cross_model_verified_by: provenance-chain` means it is carried transitively from the nine cited `cross-verified` pages, and **no independent-model pass was made on this page itself**. Trust here is AI-only; `canonical`, the optional human-review rung above, has not been sought. Every claim in the body is grounded in the nine `sources:` pages, except where a sentence is explicitly flagged in-body as *this page's own reading across those pages*. `## Open questions` states what the nine do not ground; those statements are themselves claims about the sources, and are held to the same standard of truth as the rest. `confidence_in_my_understanding` is capped at `low`: the vault holds no page for LeCun's or the Neocognitron's originating work, so every claim here comes from papers that **use** convolution, and several load-bearing statements rest on a single page.

## TL;DR

A convolution slides a learned kernel over a feature map and produces a new one. [MobileNet](../sources/src-mobilenet-2017.md) is the only page here that writes the operation down: a $`D_F \times D_F \times M`$ input becomes a $`D_F \times D_F \times N`$ output under a kernel of size $`D_K \times D_K \times M \times N`$, at a cost that "depends multiplicatively on the number of input channels $`M`$, the number of output channels $`N`$, the kernel size $`D_k \times D_k`$ and the feature map size $`D_F \times D_F`$." That multiplicative cost is what the design moves on these nine pages answer to — small filters ([VGGNet](../sources/src-vggnet-2014.md)), channel reduction before expensive filters ([GoogLeNet](../sources/src-googlenet-2014.md)), factorising filtering apart from channel-mixing ([MobileNet](../sources/src-mobilenet-2017.md)) and balanced scaling ([EfficientNet](../sources/src-efficientnet-2019.md)) each answer some factor of it — though that grouping is **this page's own reading**, not a claim any of them makes.

## 🎓 For the newcomer

- **Intuition.** A fully-connected layer lets every output look at every input, which for a 224×224×3 image is an enormous number of weights. A convolution instead learns a small kernel — say 3×3 — and applies that same kernel across the image, so what it learns is a *local pattern detector*. (That the kernel does not vary with position is visible in [MobileNet](../sources/src-mobilenet-2017.md)'s equation, whose kernel carries no output-position index; **no page here states the property in words** — see *Open questions*.) [AlexNet](../sources/src-alexnet-2012.md) states the assumption this bakes in: convolutional networks supply "strong and mostly correct assumptions about the nature of images (namely, stationarity of statistics and locality of pixel dependencies)," and so need "far fewer connections and parameters than similarly sized standard feedforward networks."
- **Prerequisites.** cnn (the architecture family built from these layers); receptive-field (how much of the input one unit ends up seeing); relu (the nonlinearity most of these papers put after a convolution — [EfficientNet](../sources/src-efficientnet-2019.md) instead records a "SiLU (Swish-1) activation"); pooling (the other spatial operation, which convolutions can partly replace); [batch normalization](normalization.md) via [BatchNorm](../sources/src-batchnorm-2015.md) (which normalises convolutional layers in a way convolution's own structure dictates).
- **Analogy** (it *illuminates*, it is **not** an identity, and it is **this page's own**, not any source's). A convolution is like applying one standard measuring instrument at every point on a map rather than designing a separate instrument per location: you commit to the instrument being the right one everywhere, and in exchange you carry one instrument instead of thousands. *(Analogy only: none of the nine pages describes convolution this way, no page states the weight-sharing property this analogy leans on — see* Open questions *— and the analogy says nothing about how the kernel is learned.)*
- **Why it matters.** Nearly every design move on these nine pages is a response to what a convolution costs. [MobileNet](../sources/src-mobilenet-2017.md) measures where that cost actually lands: in its network, 1×1 convolutions hold **95%** of the computation time and **75%** of the parameters. Design moves that look unrelated — [VGGNet](../sources/src-vggnet-2014.md)'s uniform 3×3 stacks, [GoogLeNet](../sources/src-googlenet-2014.md)'s 1×1 reductions, [ResNet](../sources/src-resnet-2015.md)'s bottleneck blocks — can be read as buying accuracy against that same budget (again this page's reading, not any paper's framing).

## What a convolution computes

Only [MobileNet](../sources/src-mobilenet-2017.md) states the operation. Its §3.1 sets up a standard convolutional layer taking "a $`D_F \times D_F \times M`$ feature map $`\mathbf{F}`$" to "a $`D_F \times D_F \times N`$ feature map $`\mathbf{G}`$ (square maps, stride one and padding assumed), parameterized by a kernel $`\mathbf{K}`$ of size $`D_K \times D_K \times M \times N`$", computed as

```math
\mathbf{G}_{k,l,n} = \sum_{i,j,m} \mathbf{K}_{i,j,m,n} \cdot \mathbf{F}_{k+i-1,\, l+j-1,\, m}
```

The parenthetical is load-bearing: the equal input and output spatial sizes hold *because* stride one and padding are assumed, and [U-Net](../sources/src-u-net-2015.md) runs the opposite convention (below).

[AlexNet](../sources/src-alexnet-2012.md)'s glossary supplies the two nouns: a **kernel (filter)** is "the learned convolutional weight tensor", and a **feature map** is "the spatial grid of activations it produces."

## What it costs, and what these pages do about it

[MobileNet](../sources/src-mobilenet-2017.md) gives the cost of the layer above as

```math
D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F
```

and states the consequence in words: the cost "depends multiplicatively on the number of input channels $`M`$, the number of output channels $`N`$, the kernel size $`D_k \times D_k`$ and the feature map size $`D_F \times D_F`$." [EfficientNet](../sources/src-efficientnet-2019.md) reaches the same shape from the scaling side — "the FLOPS of a regular convolution op is proportional to $`d`$, $`w^2`$, $`r^2`$" — so width and resolution cost quadratically while depth costs linearly.

Reading across these pages, that cost is the constraint their design sections keep returning to — **this page's own reading again** — while the four responses below are each the cited paper's own:

| Page | The move | The paper's own justification |
|---|---|---|
| [VGGNet](../sources/src-vggnet-2014.md) | uniform **3×3**, stride 1, padding 1 | "the smallest size to capture the notion of left/right, up/down, center" |
| [GoogLeNet](../sources/src-googlenet-2014.md) | **1×1** reductions before 3×3 and 5×5 | "1×1 convolutions are used to compute reductions before the expensive 3×3 and 5×5 convolutions" |
| [ResNet](../sources/src-resnet-2015.md) | **1×1, 3×3, 1×1** bottleneck | the 1×1 layers "reduce then restore dimensions", leaving the 3×3 "a bottleneck with smaller input/output dimensions" |
| [MobileNet](../sources/src-mobilenet-2017.md) | factorise into **depthwise + pointwise** | a depthwise convolution "only filters input channels, it does not combine them to create new features"; the pointwise 1×1 then "linearly combines" them |

**This page's own reading across the rows, not a claim any source makes**: all four moves reduce cost by attacking a *different* factor of the same product — filter size, input channels, output channels, or the channel/spatial coupling itself. No cited page states that generalisation. ([MobileNet](../sources/src-mobilenet-2017.md) does place its own move among prior factorisation work — "Flattened networks, Factorized Networks, Xception" — but relates it to those, not to the other three moves tabulated here.)

[ResNet](../sources/src-resnet-2015.md) adds the accounting at whole-network scale — its 34-layer baseline is "$`3.6`$ billion FLOPs (multiply-adds), 'only 18% of VGG-19 (19.6 billion FLOPs)'" — and a design rule that holds cost flat with depth: "same output feature-map size → same number of filters; feature-map size halved → number of filters doubled (preserving per-layer time complexity)."

## Filter size: the argument, and its one measured counterweight

[VGGNet](../sources/src-vggnet-2014.md) §2.3 is the only page here arguing the small-versus-large filter substitution ([GoogLeNet](../sources/src-googlenet-2014.md) argues filter size too, but about which sizes to run in parallel). A stack of two 3×3 layers has an effective receptive field of **5×5**, three such layers **7×7**; against a single 7×7 layer the stack gains "three non-linear rectification layers instead of a single one, which makes the decision function more discriminative", and costs fewer parameters — $`3(3^2C^2) = 27C^2`$ versus $`7^2C^2 = 49C^2`$, "i.e. 81% more" for the 7×7. The paper reads its own result as regularisation:

> This can be seen as imposing a regularisation on the 7 × 7 conv. filters, forcing them to have a decomposition through the 3 × 3 filters (with non-linearity injected in between). *(§2.3, p.3)*

VGGNet also measures the converse: a shallow net derived from configuration B by replacing each 3×3 pair with one 5×5 layer scored **7% higher top-1 error** (centre crop) than B, supporting "a deep net with small filters outperforms a shallow net with larger filters".

**A tension these pages do not resolve, and this page does not resolve either.** [BatchNorm](../sources/src-batchnorm-2015.md) made the same substitution in the opposite direction and reports it as a *cost increase*: replacing the "$`5\times5`$ convolutional layers ... by two consecutive $`3\times3`$ convolutional layers" "increases the maximum depth of the network by 9 weight layers. Also it increases the number of parameters by 25% and the computational cost is increased by about 30%". The two are not measuring the same thing. VGGNet's is per-filter-bank arithmetic at a constant channel count — "(with $`C`$ channels in and out)" — comparing one 7×7 against three 3×3. BatchNorm's is a network-level measurement of a **5×5**-to-two-3×3 substitution, whose replacement layers are specified as carrying "up to 128 filters"; that page does not say what the widths were beforehand, so this page cannot say whether they changed. **Neither page cites the other on this point, and no reconciling arithmetic appears on any page**; supplying one would be this page's own derivation, so none is given. Note what [BatchNorm](../sources/src-batchnorm-2015.md) does **not** say: it attaches only cost figures to that substitution and reports no accuracy comparison for it, so the two cannot be set against each other on accuracy either.

## The 1×1 convolution: one definition, many uses

[VGGNet](../sources/src-vggnet-2014.md)'s glossary gives the operation itself: a **1×1 convolution** is "a per-position linear transform of channels (+ ReLU); adds nonlinearity without enlarging the receptive field." Seven of the nine pages carry a 1×1 convolution (all but [AlexNet](../sources/src-alexnet-2012.md) and [BatchNorm](../sources/src-batchnorm-2015.md)). Six put it to an articulated purpose; the seventh, [EfficientNet](../sources/src-efficientnet-2019.md), carries one as a bare Table-1 stage with no stated role:

| Page | What the 1×1 does there |
|---|---|
| [VGGNet](../sources/src-vggnet-2014.md) | adds nonlinearity — "a linear transformation of the input channels (followed by non-linearity)" — and "increase the non-linearity of the decision function without affecting the receptive fields" |
| [GoogLeNet](../sources/src-googlenet-2014.md) | channel **dimension reduction** before expensive filters; the reductions "also include the use of rectified linear activation which makes them dual-purpose" |
| [MobileNet](../sources/src-mobilenet-2017.md) | the **pointwise** stage that "linearly combines the depthwise outputs" |
| [Faster R-CNN](../sources/src-faster-rcnn-2015.md) | implements two sibling fully-connected layers — they are "implemented as $`1 \times 1`$ convolutions" |
| [ResNet](../sources/src-resnet-2015.md) | the **projection shortcut** — "$`W_s`$, a $`1{\times}1`$ convolution — used only to match dimensions when channel count changes"; and the outer pair of the bottleneck block |
| [U-Net](../sources/src-u-net-2015.md) | the **classifier head** — "a 1x1 convolution is used to map each 64-component feature vector to the desired number of classes", i.e. "applied per position" |

[GoogLeNet](../sources/src-googlenet-2014.md)'s own page already reconciles the first two design intents rather than leaving them in conflict: Network-in-Network introduced 1×1 convolutions for representational power, VGGNet's config C adds nonlinearity without touching the receptive field, and GoogLeNet uses them "mainly as dimension reduction modules" — "Same operation, different design intent."

**One page bounds the 1×1, and it must not be dropped**: [VGGNet](../sources/src-vggnet-2014.md) measured config C (with 1×1 layers) as better than B but *worse* than D (3×3), concluding "it is also important to capture spatial context by using conv. filters with non-trivial receptive fields (D is better than C)". A 1×1 is not a substitute for a spatial filter.

What no page here supplies is an account of *why* one operation serves all of them; [GoogLeNet](../sources/src-googlenet-2014.md)'s reconciliation records that it does, without explaining it.

## Variants these pages ground

- **Depthwise separable** ([MobileNet](../sources/src-mobilenet-2017.md), the only page that defines it): a **depthwise convolution** applying "a single filter per each input channel (input depth)", then a **pointwise convolution**, "a simple 1×1 convolution ... used to create a linear combination of the output of the depthwise layer." Its cost is $`D_K \cdot D_K \cdot M \cdot D_F \cdot D_F + M \cdot N \cdot D_F \cdot D_F`$, and MobileNet gives the ratio of that to a standard convolution as $`\frac{1}{N} + \frac{1}{D_K^2}`$. **Separately** — the paper does not connect the two statements, and neither does this page — it states that "MobileNet uses 3×3 depthwise separable convolutions which uses between 8 to 9 times less computation than standard convolutions at only a small reduction in accuracy". MobileNet also records that it did not invent the variant: depthwise separable convolutions were "initially introduced in [26]" and "subsequently used in Inception models".
- **Bottleneck (1×1, 3×3, 1×1)** ([ResNet](../sources/src-resnet-2015.md)): the 1×1 layers "reduce then restore dimensions"; parameter-free identity shortcuts are "particularly important for the bottleneck architectures", since a projection shortcut there "would double the time complexity and model size".
- **Up-convolution** ([U-Net](../sources/src-u-net-2015.md)): "upsampling followed by a 2×2 convolution that halves the feature-channel count (learned upsampling)." That page also records the naming bridge — this is "what later literature calls a transposed/deconvolution or learned upsampling; the paper's term is 'up-convolution.'"
- **Separable convolution with a depth multiplier** ([BatchNorm](../sources/src-batchnorm-2015.md)): named once — "our model employed separable convolution with depth multiplier 8 on the first convolutional layer" — and **never defined on that page**. The name is all this vault grounds from it.

## Padding, and what a convolution does to size

[MobileNet](../sources/src-mobilenet-2017.md)'s definition assumes "stride one and padding", so its input and output are the same size. [U-Net](../sources/src-u-net-2015.md) runs the other convention and is the only page here that works through the consequences: it uses "two 3x3 convolutions (unpadded convolutions)", so "the output image is smaller than the input by a constant border width", and in the decoder "the cropping is necessary due to the loss of border pixels in every convolution." The concrete case is a 572×572 input tile yielding a 388×388×2 output map. That page also notes what most later re-implementations do instead — "padded ("same") convolutions so input and output sizes match and no cropping is required" — and defines the term: a **valid (unpadded) convolution** "keeps only positions with full support, shrinking the feature map".

**Note on spelling**: quotations above preserve each page's own notation. [U-Net](../sources/src-u-net-2015.md) writes `3x3` when quoting its paper and `3×3` in its own prose; [Faster R-CNN](../sources/src-faster-rcnn-2015.md) writes `$n \times n$` with $`n = 3`$, and `$1 \times 1$`; [MobileNet](../sources/src-mobilenet-2017.md) writes `3×3` throughout. Normalising them would silently alter quoted source text.

## Common confusions

- **Small filters do not mean few parameters.** [VGGNet](../sources/src-vggnet-2014.md)'s own page says so directly: despite 3×3 filters, VGG carries 133–144M parameters, "more than twice AlexNet's 60M", because the fully-connected layers dominate the count. "The small-filter saving is *per unit of receptive field in the conv stack*, not global."
- **A 1×1 convolution is not a cheap way to get a bigger receptive field.** It does not change the receptive field at all ([VGGNet](../sources/src-vggnet-2014.md)), and that page found config D beat config C, reporting it as "also important to capture spatial context".
- **Fewer multiply-adds is not the same as faster.** [MobileNet](../sources/src-mobilenet-2017.md) is explicit that operations "must be 'efficiently implementable'" — its 1×1 convolutions "map straight onto optimized GEMM, whereas equal-Mult-Add unstructured sparse ops are usually slower; counting operations is a proxy, not the guarantee." [EfficientNet](../sources/src-efficientnet-2019.md) makes the neighbouring distinction: "FLOPS ≠ parameters ≠ latency".
- **Stacking convolutional layers does not improve accuracy without limit, and the failure is not overfitting.** [ResNet](../sources/src-resnet-2015.md) names it: "with the network depth increasing, accuracy gets saturated ... and then degrades rapidly. Unexpectedly, such degradation is *not caused by overfitting*, and adding more layers to a suitably deep model leads to *higher training error*."
- **"The output is the same size as the input" is a convention, not a property.** It holds under [MobileNet](../sources/src-mobilenet-2017.md)'s stated assumption and fails under [U-Net](../sources/src-u-net-2015.md)'s unpadded convolutions. Whenever a cost equation on this page shows $`D_F \cdot D_F`$ on both sides, that assumption is doing the work.
- **Depthwise separable convolution is two operations.** [MobileNet](../sources/src-mobilenet-2017.md): the depthwise stage "only filters input channels, it does not combine them to create new features". The pointwise stage is not an optimisation on top; it is what makes the factorisation equivalent in role.
- **[Faster R-CNN](../sources/src-faster-rcnn-2015.md)'s "translation invariance" is not a claim about convolution.** That page attributes the property to its anchor/proposal function, contrasted with MultiBox's k-means anchors. Reading it as convolution's *translation equivariance* — the property that shifting the input shifts the output the same way, rather than leaving it unchanged — would attach a claim to a page that does not make it.

## Connections

- [src-mobilenet-2017](../sources/src-mobilenet-2017.md) (describes-mechanism-of) — the only page of the nine that writes down the operation, its cost, and a full variant decomposition with an explicit ratio.
- [src-vggnet-2014](../sources/src-vggnet-2014.md) (analyses) — the small-filter/receptive-field argument, the $`27C^2`$ vs $`49C^2`$ arithmetic, and the one measured bound on 1×1.
- [src-googlenet-2014](../sources/src-googlenet-2014.md) (analyses) — 1×1 as dimension reduction, the multi-scale parallel-filter module, and the cost blow-up it answers.
- [src-alexnet-2012](../sources/src-alexnet-2012.md) (motivates) — why a convolutional prior is used at all; supplies the kernel/feature-map vocabulary.
- [src-resnet-2015](../sources/src-resnet-2015.md) (uses) — bottleneck blocks, stride-2 convolutions for downsampling, whole-network FLOP accounting, and the degradation limit.
- [src-u-net-2015](../sources/src-u-net-2015.md) (uses) — valid vs padded convolutions, border loss and cropping, up-convolution.
- [src-faster-rcnn-2015](../sources/src-faster-rcnn-2015.md) (uses) — effective receptive fields (171 px ZF, 228 px VGG), total stride 16 px, and 1×1 convolutions implementing FC layers.
- [src-batchnorm-2015](../sources/src-batchnorm-2015.md) (contrasts-with) — normalising a convolutional layer per feature map, and the one cost measurement that runs against VGGNet's filter arithmetic.
- [src-efficientnet-2019](../sources/src-efficientnet-2019.md) (uses) — how a convolution's FLOPs scale with depth, width and resolution.
- receptive-field (see-also) · cnn (see-also) · pooling (see-also) · relu (see-also) · [normalization](normalization.md) (see-also) · [dropout](dropout.md) (see-also) — supporting concept pages; several are forward references to pages not yet written, which §5b item 5 permits.
- [image-network-designs](../comparisons/image-network-designs.md) (see-also) — a comparison of nine image networks, from AlexNet to Swin.

## Open questions (declared gaps — not grounded in the nine `sources:`)

- **Why one operation serves all of these roles is not explained anywhere here.** [VGGNet](../sources/src-vggnet-2014.md)'s glossary defines the operation and [GoogLeNet](../sources/src-googlenet-2014.md) records that three papers used it with different intent, but no page connects the definition to the uses.
- **Weight sharing and translation equivariance are never stated in words here.** The tokens `weight sharing`, `parameter sharing` and `equivariance` appear on none of the nine pages. [BatchNorm](../sources/src-batchnorm-2015.md) comes closest, and only sideways, as a constraint on how BN must be applied: "to obey the convolutional property ... different elements of the same feature map, at different locations, are normalized in the same way". [AlexNet](../sources/src-alexnet-2012.md)'s "stationarity of statistics and locality of pixel dependencies" is the paper's justification for using convolution, not a statement of the mechanism.
- **No general output-size formula.** No page gives a formula relating input size, kernel size, stride and padding to output size. [U-Net](../sources/src-u-net-2015.md) gives one concrete case (572×572 → 388×388) and [Faster R-CNN](../sources/src-faster-rcnn-2015.md) gives "total stride at the last conv layer is 16 px" as a bare fact. [AlexNet](../sources/src-alexnet-2012.md)'s $`(W - 11)/4 + 1 = 55`$ is labelled on its own page as "*(arithmetic note, not a source claim)*".
- **No general formula for how a receptive field grows.** [VGGNet](../sources/src-vggnet-2014.md)'s glossary *does* define one — "the input region a unit depends on" — but supplies only the 3×3-stack cases (two → 5×5, three → 7×7); [Faster R-CNN](../sources/src-faster-rcnn-2015.md) gives effective receptive fields (171 px, 228 px) without deriving them. Nothing here relates kernel size, stride and depth to receptive-field size in general.
- **No network-level cost budget.** [GoogLeNet](../sources/src-googlenet-2014.md)'s Table 1 gives per-layer parameters and ops, [ResNet](../sources/src-resnet-2015.md) gives whole-network FLOPs, and [MobileNet](../sources/src-mobilenet-2017.md) gives the layer cost — but no page connects filter size, channel count and map size to a network-level budget.
- **Dilated/atrous, grouped, and transposed convolution mechanics are absent.** None of the nine defines them. [AlexNet](../sources/src-alexnet-2012.md) describes splitting kernels across two GPUs without naming the operation, and **no page here connects that to any later term**, so this page does not connect it either. [U-Net](../sources/src-u-net-2015.md) names the transposed-convolution equivalence but does not say how one computes.
- **How MBConv relates to depthwise separable convolution is not grounded.** [EfficientNet](../sources/src-efficientnet-2019.md) names MBConv and its provenance without stating that it contains a depthwise convolution; connecting it to [MobileNet](../sources/src-mobilenet-2017.md)'s decomposition would bridge two pages on an inference neither makes.
- **Convolution's origin is outside this vault.** Four of the nine name LeCun bibliographically — [VGGNet](../sources/src-vggnet-2014.md) quotes "the classical ConvNet architecture of LeCun et al. (1989)" and carries `lecun1989zipcode` as a `lineage:` key, and [GoogLeNet](../sources/src-googlenet-2014.md) records "Since LeNet-5, CNNs followed 'a standard structure'" — but **no page here reproduces LeCun's or the Neocognitron's originating account**. The lineage claim already exists in the vault; the page it points at does not.
- **No page distinguishes this operation from the convolution of signal processing or probability.** The equation above is a sliding weighted sum with **no kernel flip**, which signal processing calls *cross-correlation*; deep-learning practice calls it convolution regardless. None of the nine raises the distinction, and it matters here because a reader arriving from statistics already means the flip-carrying operation by the word. *(Negative-assertion scope evidence: `cross-correlation` and every kernel-flip phrasing were searched across all wiki pages on 2026-08-29 — zero occurrences vault-wide, excluding extractor caches.)*
- **Convolution versus attention as operations is not covered.** No page in this set compares them; [ResNet](../sources/src-resnet-2015.md)'s pointer to ViT is architecture-level displacement, not a claim about the operations.
