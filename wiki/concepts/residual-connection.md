---
title: "Residual connection: adding a block's input back to its output"
type: concept
tags: [residual-learning, skip-connection, CNN, CV, NLP, transformer]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [he2016resnet, ronneberger2015unet, vaswani2017attention, peebles2023dit, chen2026attnres]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Residual connection: adding a block's input back to its output

> **Status: `cross-verified`.** A `concept` page synthesised from the five source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A neural network can be pictured as a chain of layers. In a plain chain, each layer hands on only its own result. A **residual connection** also carries the input of a small group of layers (a **block**) around that block and adds it to the block's result. The block then has to learn only a *change* to its input.

- **What it was made for:** in the ResNet paper (He et al., 2016), a plain image network with 34 layers had a higher *training* error than one with 18 layers. With residual connections, the deeper network was the better one.
- **Where else it is used, among the pages cited here:** around the sub-layers of the Transformer, and in the blocks of DiT, a Transformer that generates images.
- **A look-alike:** U-Net also carries earlier results forward, but it places them *beside* the later ones instead of adding them.
- **A proposed replacement:** Attention Residuals (2026) swaps the fixed sum for a weighted mixture of earlier results.

## 🎓 For the newcomer

- **Intuition.** Think of a text that passes through many editors. In a plain chain, each editor must write out the whole text again, and an editor with nothing to improve can still spoil it. With a residual connection, each editor hands in only a list of changes, and the changes are applied to the text. An editor with nothing to improve hands in an empty list. *(An illustration, this page's own.)*
- **Terms used below** *(short explanations; general background unless a paper is named)*.
  - **Layer**: one step of calculation in the network. Its input and output are lists of numbers.
  - **Parameters**: the numbers inside the layers that training sets.
  - **Training error**: the error on the data from which the network learns. **Validation** and **test** data are kept apart from the learning.
  - **Identity**: the operation that returns its input unchanged.
  - **ReLU**: a simple step that sets negative numbers to zero and leaves the others as they are.
  - **Feature map**: the grid of numbers that a layer of an image network produces. Several such grids lie on top of each other and are called **channels**. See [convolution](convolution.md).
- **Analogy: change from baseline** *(adapted from the ResNet source page; an illustration, not an identity)*. In a longitudinal study you can model the change since baseline instead of the whole follow-up value, and carry the baseline value through. The input plays the part of the baseline, and the block estimates the increment. The input enters like an **offset** in a regression: a term whose coefficient is fixed at 1 and not estimated. The analogy ends here: the "baseline" of a later block is itself the result of earlier blocks, and nothing in the network is a measured change.
- **Why it matters** *(this page's reading)*. The operation is one addition, and yet networks of very different kinds use it: networks for images, for translation, for generating images and for language.

## The addition, in numbers

The [ResNet](../sources/src-resnet-2015.md) paper writes a block as

```math
y = \mathcal{F}(x, \{W_i\}) + x
```

Here $`x`$ is the input, $`\mathcal{F}`$ is what the layers of the block calculate with their parameters $`W_i`$, and $`y`$ is the output. If $`\mathcal{H}(x)`$ is the result that one would like to have, the block learns only the difference $`\mathcal{F}(x) = \mathcal{H}(x) - x`$. This difference is the *residual* that gives the method its name.

A small example with two numbers *(invented for this page)*:

| | Input $`x`$ | The layers calculate | Output if it **replaces** the input | Output if it is **added** to the input |
|---|---|---|---|---|
| A. A small change | (2.0, 1.0) | (0.1, −0.3) | (0.1, −0.3) | (2.1, 0.7) |
| B. No change needed | (2.0, 1.0) | (0.0, 0.0) | (0.0, 0.0) | (2.0, 1.0) |

Row B shows the point. When the layers calculate zeros, the added version hands on its input unchanged. *(The example leaves out the ReLU that follows the addition in ResNet; it would not change these positive numbers.)* In the version that replaces, zeros destroy the input. To hand it on, those layers would have to learn to reproduce it.

Three details belong to the operation as ResNet uses it:

- **It is an addition number by number**, so both lists must have the same size. Where the sizes differ, the paper either fills up the input with zeros or multiplies it by a matrix $`W_s`$ that is learned. The matrix is called a *projection shortcut*.
- **The identity shortcut costs almost nothing.** The authors write that such shortcuts "introduce neither extra parameter nor computation complexity". The projection shortcut does add parameters.
- **A ReLU follows the addition.** In this paper the second ReLU of a two-layer block comes after the sum. A later paper of 2016 describes a variant with a clean identity path; it is a separate work.

## The problem it was made for

The ResNet paper starts from an observation about depth. When more and more layers are added to a plain network, its accuracy stops improving and then falls rapidly. The paper calls this **degradation**. One would suspect overfitting, but in overfitting the training error stays low. Here it rises:

> "Unexpectedly, such degradation is not caused by overfitting, and adding more layers to a suitably deep model leads to higher training error …"

This is surprising, because the deeper network could in principle do at least as well. Copy the shallower network, and let every added layer be an identity. Such a solution exists, but the training procedures of the time did not find one that was comparably good, or not in feasible time. The paper therefore sees a difficulty of *optimisation*, that is, of finding good parameters.

Residual learning is the answer to this. The authors offer it as a hypothesis:

> "To the extreme, if an identity mapping were optimal, it would be easier to push the residual to zero than to fit an identity mapping by a stack of nonlinear layers."

**The test.** The authors trained plain and residual networks of the same depth on ImageNet, a collection of images in 1000 classes. In this comparison each residual network had the same number of parameters as its plain counterpart. The table gives the *top-1 error*: the percentage of validation images for which the network's first guess is wrong.

| Layers | Plain network | Residual network |
|---|---|---|
| 18 | 27.94 | 27.88 |
| 34 | 28.54 | 25.03 |

*(Each image was tested in ten cut-outs, the "10-crop" procedure.)*

- **With 34 layers,** the plain network was worse than the plain network with 18, and its training error was higher throughout the training. The residual network with 34 layers was better than the one with 18, and its training error was considerably lower.
- **With 18 layers,** the two kinds were about equally accurate. The residual network got there faster.

So the gain appeared where the plain network was too deep to train well *(this page's reading)*. On CIFAR-10, a set of small images, the paper also compared how strongly the layers respond. The responses were generally smaller in the residual networks than in the plain ones. The authors take this as support for their idea that the residual functions "might be generally closer to zero than the non-residual functions".

**What it did not do.** More depth did not always help. On CIFAR-10, a residual network with 1202 layers trained without difficulty, to a training error below 0.1%. Its test error was still higher than that of the network with 110 layers: 7.93% against 6.43% (for the latter the paper's table adds 6.61 ± 0.16 in brackets). The authors argue that this *is* overfitting, since the network "may be unnecessarily large (19.4M) for this small dataset"; 19.4M is its number of parameters, 19.4 million. They had used no maxout and no dropout, two methods of regularisation, that is, of protection against overfitting.

## Where it is used

### In the Transformer

A layer of the [Transformer](../sources/src-transformer-2017.md) encoder has two parts, called sub-layers: one for [self-attention](self-attention.md), which lets the tokens (words or pieces of words) of a text take information from each other, and a small network applied to each position. Each part gets its own residual connection. The paper names the ResNet paper as the source (its reference 11):

> "We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]."

As a formula, the output of each sub-layer is $`\text{LayerNorm}(x + \text{Sublayer}(x))`$. The *layer normalisation* rescales the sum *(general background; see [normalization](normalization.md))*. To fit the addition, all sub-layers give vectors of the same length, 512 numbers in the base model. *(The paper gives this purpose itself, in section 3.1: the equal length is there "[t]o facilitate these residual connections".)*

### In DiT: a block that starts by doing nothing

[DiT](../sources/src-dit-2023.md) (Diffusion Transformer) generates images by removing noise step by step. Its blocks also have residual connections, and the version that the authors chose, *adaLN-Zero*, controls them in a special way. Just before each addition, the calculated change is multiplied by scaling factors. The network computes these factors from the noise step and the class of the image, and they are zero when training begins. The scaled change is then zero, so each block starts out as an identity, with the same result as in row B above. Training moves the factors away from zero.

DiT does not credit the ResNet paper itself with this idea. It credits "Prior work on ResNets", with a paper by Goyal et al. as its example, and it points to earlier diffusion models built on U-Net, which use a similar start.

The authors trained four large models that differ in the design of the block. After 400,000 training steps, adaLN-Zero had the best FID, a measure of image quality in which lower is better. Its value was "nearly half that of the in-context model", the design that feeds the class and the noise step in as extra tokens. It also beat *adaLN*, the design that is the same except for the scaling factors and their zero start. The images were made for given classes of ImageNet. In adaLN-Zero the scaling factors and their zero start come together, so the experiment does not separate the effects of the two *(this page's reading)*.

### In U-Net: carried forward, but not added

[U-Net](../sources/src-u-net-2015.md) segments biomedical images: it gives every pixel a class. One half of the network shrinks the image to take in context. The other half enlarges it again to say where things are. On the way, fine detail is lost. U-Net therefore copies feature maps from the first half, crops them, and joins them to the enlarged maps of the same level in the second half.

This is also called a skip connection, but the operation is another one. The copied maps are **concatenated**: placed beside the others as further channels.

| | Residual connection (ResNet) | Skip connection of U-Net |
|---|---|---|
| Operation | adds, number by number | places side by side |
| Distance | short, around one block | long, from the first half of the network to the second |
| Number of channels after joining | unchanged | larger |
| What it is for | make deep networks easier to train | bring back detail, so that the position of things is precise |

Take the two lists of row A above. Adding them gives two numbers, (2.1, 0.7). Placing them side by side gives four, (2.0, 1.0, 0.1, −0.3), and the next layer has to learn how to combine them. *(This page's illustration; in U-Net the two lists would come from the two halves of the network.)*

The paper does not claim the combining of early, detailed maps with later, enlarged ones as its own. It describes this step in its paragraph on the "fully convolutional network" that it builds upon, without saying outright whose step it is.

One network can contain both kinds *(this page's reading)*. The DiT paper describes the U-Net of an earlier image generator as "comprised primarily of ResNet blocks".

## A proposal to replace the sum: Attention Residuals

In a long chain of layers with residual connections, the additions pile up. After three layers, the running result is the start value plus all three changes, each counted once:

```math
h_4 = h_1 + f_1(h_1) + f_2(h_2) + f_3(h_3)
```

Here $`h_1`$ is the start value, and $`f_1`$, $`f_2`$ and $`f_3`$ are what the three layers calculate. *(This holds when nothing follows the addition. In ResNet's own block a ReLU does.)*

The report on [Attention Residuals](../sources/src-attnres-2026.md) (AttnRes; Kimi Team, 2026) starts here. It argues that this fixed sum has two weaknesses in the design that it calls dominant, **PreNorm**. There the normalisation stands *before* each layer and not after the addition *(general background)*. First, the sum grows with depth, so that each single layer counts for less and less. Second, a later layer sees only the total; it cannot pick out one earlier result.

AttnRes replaces the sum by a weighted mixture of the earlier results. The weights are positive and add up to 1 (a [softmax](softmax.md)). Each layer can therefore draw more on some earlier results than on others. The weights also depend on the input, so the mixture can change from input to input. This is the mechanism of [attention](attention.md), used in another direction: it chooses among earlier *layers* for one token (a piece of text), not among the tokens. The full version keeps every earlier result. A cheaper version, Block AttnRes, first sums the results within groups of layers and then weights the group sums.

The authors trained language models of five sizes. At each size, both versions had a lower validation loss (a measure of prediction error) than the model with ordinary residual connections. At the size with 436 million activated parameters, for example, the loss was 1.766 with the ordinary sum, 1.746 with the block version and 1.737 with the full version. *(Activated parameters are those that the model uses for one token, and embeddings are the tables that turn tokens into numbers: two definitions from general background. The counts here leave the embeddings out.)* Another alternative to the ordinary sum in the same table, mHC(-lite), gave losses in the same range. At one size its loss was lower than that of both versions, and at two more sizes lower than that of the block version. The price of AttnRes is extra memory and communication between machines, for which the report describes special engineering.

The authors tested one kind of language model. The source page says that these experiments "do not establish a universal replacement for every residual network". The argument about growth also does not concern the original Transformer, which normalises *after* the addition.

## Common confusions

- **"Residual" as in regression.** In regression, a residual is the observed value minus the fitted value: what the model failed to explain *(general background)*. Here it is the wanted output minus the input: what the block is asked to learn. It is not an error term.
- **"ResNet solved vanishing gradients."** Gradients are the signals that tell each parameter how to change; in deep networks they can shrink to almost nothing *(general background)*. The ResNet paper treats this as a separate problem that was already "largely addressed". It argues that the degradation is "unlikely to be caused by vanishing gradients". The source page adds that skip connections do also improve the flow of gradients, a point that later work stresses more.
- **"Skip connection" and "residual connection" are the same.** The first name is used loosely for both kinds in the table above. Ask whether the earlier values are added or placed side by side.
- **"The shortcut is always free of parameters."** This holds for the identity shortcut. The projection shortcut and the weights of AttnRes need learned parameters. In adaLN-Zero the shortcut itself stays an identity; the scaling acts on the calculated change.
- **"Residual connections were the first shortcuts."** The ResNet paper itself says that shortcut connections have a long history. It also names highway networks, work from the same time, whose shortcuts have a *gate*: a learned control that can close them. ResNet's identity shortcuts are never closed.
- **Counting layers.** The papers do not count alike. ResNet counts layers with weights, 34 in the example above. The Transformer calls a unit of attention and small network *one* layer. AttnRes counts these two as separate layers.

## What the cited pages do not answer

- **Why are deep plain networks hard to train?** The ResNet authors only conjecture that they "may have exponentially low convergence rates", and leave the reason for future study.
- **How much does the connection contribute in a Transformer?** The Transformer page reports variations of the model, for example in the number of attention heads, the size and the dropout (a protection against overfitting). None of the variations in its table removes the residual connections.
- **How much do U-Net's skip connections contribute?** The U-Net page notes that the paper runs no ablation, that is, no experiment that leaves out one part.
- **Where should the normalisation stand?** The original Transformer normalises after the addition. The AttnRes report sees drawbacks in both orders: normalising before the layer lets the sum grow, and normalising after it "distorts gradients". This page does not weigh the two.
- **What does this mean for health data?** U-Net is the only cited paper with biomedical images, and it does not use residual connections in the sense of this page. No cited page tests the addition on health data.

## Connections

- [src-attnres-2026](../sources/src-attnres-2026.md) (grounded-in) Attention Residuals: The report proposes a replacement for the fixed sum: each layer draws on the results of the earlier layers with learned weights that depend on the input, instead of counting every one of them equally.
- [src-dit-2023](../sources/src-dit-2023.md) (grounded-in) DiT: The paper shows a special start: in its image generator, the change is multiplied by factors that are zero when training begins, so that each block at first hands on its input unchanged.
- [src-resnet-2015](../sources/src-resnet-2015.md) (grounded-in) ResNet: The paper is the source for the operation and its purpose: the layers learn only a change, which is added to their input. Deep networks of this kind were easier to train than networks that simply stack layers.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper shows residual connections in a translation model: one runs around each part of every encoder and decoder layer, and all these parts give results of the same length to make the additions easier.
- [src-u-net-2015](../sources/src-u-net-2015.md) (grounded-in) U-Net: The paper is the source for a look-alike: detailed feature maps from the contracting path are cropped and placed beside those of the expansive path. A residual connection adds the values instead.
- [attention](attention.md) (related) Attention: In a Transformer the two work together: attention gathers information from other parts of a sequence, and a residual connection adds the result to what entered the block.
- [convolution](convolution.md) (related) Convolution: In image networks, the block that a residual connection goes around usually consists of convolution layers. Their result must have the same size as the input; otherwise the input is adapted before the addition.
- [encoder-decoder](encoder-decoder.md) (related) Encoder and decoder: Some encoder–decoder networks pass features to the decoder through shortcuts. Residual connections can also appear inside either part, where they add a block's input to its result.
- [normalization](normalization.md) (related) Normalisation: The two stand side by side in many deep networks. Normalisation rescales the numbers either after the addition or before the block; in the second case the running sum itself is not rescaled and can grow from layer to layer.
- [self-attention](self-attention.md) (related) Self-attention: In a Transformer, a residual connection runs around each self-attention step. Self-attention gathers information from the other words, and the residual connection adds it to what the word already carried.
