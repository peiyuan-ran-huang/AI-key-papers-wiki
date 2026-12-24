---
title: "Normalisation: rescaling the numbers inside a network"
type: concept
tags: [normalization, BN, CNN, CV, NLP, transformer, GAN, diffusion]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [ioffe2015batchnorm, he2016resnet, vaswani2017attention, dosovitskiy2021vit, touvron2023llama, karras2019stylegan, peebles2023dit, chen2026attnres]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Normalisation: rescaling the numbers inside a network

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A neural network passes numbers from layer to layer. **Normalisation** is a step inside the network that puts these numbers on a common scale. In its usual form it takes a group of numbers, subtracts their mean and divides by their standard deviation. The variants differ mainly in one point: *which numbers form the group*.

- **Batch normalisation** compares one feature across the examples that are processed together. **Layer normalisation** compares the features within one example.
- **Images or text?** Among the papers cited here, the dividing line is the kind of network and not the kind of data. ResNet, a convolutional network for images, uses batch normalisation. StyleGAN, also convolutional, uses a third kind. The Transformers use layer normalisation or a relative of it, for text and for images alike *(this page's reading)*.
- **After the rescaling** there is usually a second step that stretches and shifts the result with learned numbers. In StyleGAN and DiT, two image generators, this second step carries information: it tells the network what to draw.
- **Why it helps** is disputed. Later work has questioned the main explanation that the paper on batch normalisation gives.

## 🎓 For the newcomer

- **Intuition.** Imagine a chain of laboratories in which each one works with the results of the one before. If the first laboratory keeps changing its units, the next has to adjust its methods again and again. A fixed rule, "report every result as a distance from the mean, in standard deviations", spares it that work. *(An illustration, this page's own.)*
- **Terms used below** *(short explanations; general background unless a paper is named)*.
  - **Example**: one item that the network processes, such as one image or one sentence.
  - **Feature**: one position in the list of numbers that describes an example inside the network.
  - **Mini-batch**: the small group of examples that the network processes together in one step of training.
  - **Parameters**: the numbers inside the network that training sets. **Learned** means set by training.
  - **Gradient**: the signal that tells each parameter in which direction to change. The **learning rate** sets how large each change is.
  - **Feature map**: the grid of numbers that one filter of a convolutional network produces from an image. See [convolution](convolution.md).
  - **Token**: a piece of text, or a small square patch of an image, that a Transformer treats as one unit.
- **Analogy: z-scores** *(the first half is adapted from the source page on batch normalisation; an illustration, not an identity)*. Before a regression, we often standardise a covariate: subtract its mean over all persons and divide by the standard deviation. Batch normalisation does the same to each feature, but inside the model, and again for every mini-batch. Layer normalisation resembles another habit: with a questionnaire, one can express each answer relative to *that person's own* mean over all items. The analogy ends here: the features of a network are not measured variables, and they change while the network learns.
- **Why it matters.** One of the eight cited papers is about this step. The networks of the other seven all contain it in one form or another *(this page's reading)*.

## The operation, in numbers

The [batch normalisation](../sources/src-batchnorm-2015.md) paper (Ioffe and Szegedy, 2015) writes the operation in two steps:

```math
\widehat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma\,\widehat{x} + \beta
```

- **Step 1, normalise.** $`\mu`$ is the mean and $`\sigma^2`$ the variance of the group. $`\epsilon`$ is a small constant for numerical stability.
- **Step 2, scale and shift.** $`\gamma`$ and $`\beta`$ are learned. They are there because step 1 alone could take away something that the network needs. With the right values they "could recover the original activations, if that were the optimal thing to do". (*Activations* are the numbers that a layer hands on.)

The following example *(invented for this page)* shows what the choice of the group does. Three examples have three features each. Step 1 is done once by column and once by row, without $`\epsilon`$. The variance is taken with division by the number of values (here 3), as in the paper's formula for a mini-batch, and not by 3 − 1. *(That layer normalisation uses the same formula, only over another group, is general background; the cited pages give no formula for it.)*

| | Input: features 1, 2, 3 | Batch normalisation (by column) | Layer normalisation (by row) |
|---|---|---|---|
| Example A | 1, 2, 3 | −1.22, −1.22, −1.22 | −1.22, 0, 1.22 |
| Example B | 2, 4, 6 | 0, 0, 0 | −1.22, 0, 1.22 |
| Example C | 3, 6, 9 | 1.22, 1.22, 1.22 | −1.22, 0, 1.22 |

Two things can be read from the table:

- **Each version removes another difference.** By column, the features come onto one scale, and the order A, B, C of the examples remains. By row, the examples come onto one scale. A, B and C become equal, because B is just A times two and C is A times three.
- **Only one version looks at the neighbours.** Put (6, 12, 18) in the place of C, and the batch-normalised values of A change from −1.22 to −0.93. Its layer-normalised values stay as they are.

## Which numbers form the group?

| Name | One mean and one standard deviation for … | Looks at other examples? | Where in the cited pages |
|---|---|---|---|
| **Batch normalisation** | one feature, over the mini-batch | yes, in training | the paper of 2015 |
| … in a convolutional layer | one feature map, over the mini-batch and all positions in the image | yes, in training | the same paper; ResNet |
| **Layer normalisation** | the features within one example | no | Transformer, ViT; with a change, DiT |
| **Instance normalisation** (here *adaptive*, AdaIN) | one feature map of one image | no | StyleGAN |

Be careful with "one example" when the input is a text. It is easy to imagine one mean over the whole sentence, but the cited pages do not say that. They leave open whether each token has a mean of its own.

Other names appear on the cited pages too. Three of them are:

- **RMSNorm** is used by LLaMA, a language model, and in Attention Residuals. The cited pages do not define it. *(General background: it divides the numbers by the square root of their mean square and does not subtract a mean.)*
- **Group normalisation** is part of the ResNets that the ViT paper uses as its baseline. *(General background: it puts the feature maps of one example into groups and normalises each group.)*
- **Local response normalisation** is an older step from AlexNet. It works across neighbouring feature maps at one position and has no learned parameters. The authors of batch normalisation found it "not necessary" once their own step was used.

**Why whole feature maps?** A convolutional layer applies the same filter at every position of the image *(general background)*. The 2015 paper wants the step "to obey the convolutional property", so it treats all positions of a feature map in the same way. For a mini-batch of $`m`$ examples and maps of $`p \times q`$ positions, the group has $`m \cdot p \cdot q`$ numbers. Each feature map gets one $`\gamma`$ and one $`\beta`$.

## Batch normalisation: two modes

In training, the result for one example depends "both on the training example and *the other examples in the mini-batch*". For a finished model this would be odd: the prediction for one patient would depend on who else was in the same batch. The authors state the aim for use:

> "we want the output to depend only on the input, deterministically"

So batch normalisation has two modes:

- **Training:** mean and variance come from the current mini-batch.
- **Use:** mean and variance are fixed numbers, estimated over many training mini-batches. The step is then a plain linear formula. This resembles a growth chart, where a child is compared with a fixed reference population and not with the other children in the waiting room *(this page's illustration)*.

The source page calls it a classic mistake to go on using mini-batch statistics after training. It also notes that these statistics become unreliable when the mini-batch is very small. The paper did not study that case.

Layer normalisation takes its numbers from one example only. It therefore does not need a second mode *(this page's reading)*.

## What the 2015 paper measured

The authors took a version of the Inception network and trained it to sort images into the 1000 classes of ImageNet. They then counted how many training steps each version needed to reach the best accuracy of the original, 72.2% of validation images correct at the first guess.

| Version | Training steps to 72.2% | Best accuracy |
|---|---|---|
| Original, without batch normalisation | 31.0 million | 72.2% |
| Batch normalisation added, nothing else changed | 13.3 million | 72.7% |
| Added, with starting learning rate × 5 and further changes | 2.1 million | 73.0% |
| Added, with starting learning rate × 30 and further changes | 2.7 million | 74.8% |

*(Each image was judged from one cut-out, "single crop".)*

The paper's abstract speaks of "14 times fewer training steps". This belongs to the third row. That version differs from the original in several ways at once. It had a higher learning rate, no dropout, weaker weight regularisation, a faster decay of the learning rate, no local response normalisation, better shuffling and milder distortion of the images. *(Dropout and weight regularisation are protections against overfitting.)* Only the second row isolates the step itself, and there the number of steps falls to less than half. The table counts steps, not computing time.

A fifth version used the sigmoid, an activation function with which deep networks are hard to train. With batch normalisation (and the changes of the third row) it reached 69.8%. Without it, a network with the sigmoid never did better than guessing.

[ResNet](../sources/src-resnet-2015.md) then used batch normalisation after every convolution. Its results also show a limit *(this page's reading)*. On ImageNet, and trained with batch normalisation, a *plain* network with 34 layers still had a higher training error than one with 18. The remedy for that was another one, the [residual-connection](residual-connection.md).

## Images and text: why the difference?

The cited papers use these steps:

| Paper | Kind of network | Works on | Normalisation |
|---|---|---|---|
| [ResNet](../sources/src-resnet-2015.md) | convolutional | images | batch |
| [StyleGAN](../sources/src-stylegan-2019.md) (generator) | convolutional | images | adaptive instance; no batch normalisation |
| [Transformer](../sources/src-transformer-2017.md) | Transformer | text (translation) | layer |
| [LLaMA](../sources/src-llama-2023.md) | Transformer | text | RMSNorm |
| [ViT](../sources/src-vit-2020.md) | Transformer | images, cut into patches | layer |
| [DiT](../sources/src-dit-2023.md) | Transformer | compressed images, cut into patches | layer, steered by a condition |

So "batch for images, layer for text" is too simple. ViT works on images and uses layer normalisation. In these papers the line runs between convolutional networks and Transformers, and not even all convolutional networks here use batch normalisation *(this page's reading)*.

**The reason is mostly not given.** The cited pages do not say why the authors of the Transformer chose layer normalisation. None of them reports an experiment that exchanges the two in the same network. What they do offer is this:

- Batch normalisation in its convolutional form is built around a property of convolution, the same filter at every position.
- Layer normalisation does not depend on the batch. The source page on batch normalisation notes that trouble with very small mini-batches later motivated such batch-independent steps.

ViT keeps the Transformer "as closely as possible", so its layer normalisation came with the design *(the last clause is this page's reading)*.

## Before or after?

A normalisation step can stand at different places. In the 2015 paper it stands between the weights and the activation function, "immediately before the nonlinearity". ResNet does the same.

In a Transformer the question is how it stands to the [residual-connection](residual-connection.md), which adds the input $`x`$ of a sub-layer back to its result:

| Placement | Formula | Used by |
|---|---|---|
| **After** the addition (*post-norm*) | $`\text{LayerNorm}(x + \text{Sublayer}(x))`$ | the Transformer of 2017 |
| **Before** the sub-layer (*pre-norm*) | $`x + \text{Sublayer}(\text{LayerNorm}(x))`$ | ViT; LLaMA, with RMSNorm in place of LayerNorm |

With pre-norm, the path of $`x`$ itself contains no normalisation. ViT therefore adds one more step at the very end *(the "therefore" is this page's reading)*. The LLaMA authors name GPT-3 as their inspiration for pre-norm.

The report on [Attention Residuals](../sources/src-attnres-2026.md) (Kimi Team, 2026) sees a price on both sides. Pre-norm, which it calls the dominant form, “restores a clean identity path yet introduces unbounded magnitude growth”: the sum grows from layer to layer. Post-norm “maintains bounded magnitudes but distorts gradients”. This is the argument with which the authors introduce their own method. The page gives no experiment that compares the two placements directly.

## Normalisation as a steering wheel

In step 2 of the operation, $`\gamma`$ and $`\beta`$ are usually learned once and are then the same for every example. Two image generators change this: they *calculate* the scale and the shift from a condition.

- **StyleGAN** turns random numbers into a picture, for example of a face. It first translates them into a list $`w`$. From $`w`$ it calculates a **style**, one scale and one shift for each feature map. The part that draws the picture starts from a fixed block of learned numbers, not from the random input. After each convolution, the feature map is normalised and then receives the scale and the shift of its style. The normalisation wipes out the previous scale, so each style controls just one convolution, until the next one takes over. The authors remark:

  > "We find it quite remarkable that the synthesis network is able to produce meaningful results even though it receives input only through the styles that control the AdaIN operations."

  The full design also feeds random noise into each layer, for details such as single hairs. The operation itself, *adaptive instance normalisation*, comes from earlier work on style transfer (Huang and Belongie, 2017).
- **DiT** produces an image by removing noise step by step. Each block must know which step it is at and which class of image is wanted. In *adaptive layer normalisation* (adaLN) the network calculates scale and shift from these two pieces of information. Of the first three designs that the authors compared, adaLN needed the least extra calculation. The fourth, *adaLN-Zero*, adds one more set of scales, which start at zero. The authors compared the four designs in their largest type of model, DiT-XL/2, on ImageNet. After 400,000 training steps adaLN-Zero had the best FID, a score of image quality for which lower is better. What it adds to adaLN is the extra scales and their start at zero, not another normalisation. How these zero scales work is explained on the page [residual-connection](residual-connection.md).

Both use the same idea: normalise first, then let the condition set the new scale and shift *(this page's reading)*. The rescaling is then no longer mere housekeeping, but a channel through which information enters.

## Why does it help? Claims, and who makes them

| Explanation | Who says so | How firm |
|---|---|---|
| **A steadier input.** While a network trains, the numbers that a layer receives keep changing their distribution. The authors call this *internal covariate shift*, and normalisation is meant to reduce it. | the 2015 paper | Its main claim, now disputed. In a small network for handwritten digits, the inputs of one typical unit stayed more stable with batch normalisation. |
| **Larger learning rates.** If all weights of a layer are multiplied by a constant, the normalised result stays the same, and "larger weights lead to *smaller* gradients". | the 2015 paper | The invariance follows from the formula. That it stabilises the training is the authors' conclusion. |
| **A little noise.** Each example is mixed with changing neighbours in its mini-batch. This works against overfitting. | the 2015 paper | The authors report it as an observation. They could remove dropout or weaken it. |
| **Signals that do not die out.** Normalisation layers and careful starting values had "largely addressed" the problem of gradients that vanish or explode. | the ResNet paper | Stated as the state of knowledge at the time. |

**The dispute.** The source page on batch normalisation names later work (Santurkar et al., 2018). It argued that the benefit comes mainly from a smoother *loss landscape*, and that less covariate shift is secondary. *(The loss landscape is the error of the network, seen as a surface over its parameters; general background.)* The page marks this debate as lying outside the 2015 paper, and none of the papers cited here settles it.

The experiments above show *that* training went faster in that network. They do not show *why*. The digit experiment shows that the inputs of one typical unit became steadier, but not that this is what speeds up training *(this paragraph is this page's reading)*.

## Common confusions

- **Normalisation and [softmax](softmax.md).** Softmax turns scores into positive weights that add up to 1. Batch and layer normalisation give numbers around zero, positive and negative, before the learned scale and shift.
- **Normalisation and the normal distribution.** Subtracting a mean and dividing by a standard deviation does not change the shape of the distribution within the group. Skewed numbers stay skewed *(general background)*.
- **Standardising a covariate.** This is done once, before the analysis, with numbers from the whole sample. The step described here sits inside the model. In training it is repeated for every mini-batch or every example, and a learned scale and shift follow.
- **Covariate shift and *internal* covariate shift.** The first means that the inputs differ between two settings, for example between the training data and the target population. The second is the 2015 paper's own extension: the inputs of a *layer* drift during training.
- **"Batch" is not a laboratory batch.** Batch normalisation does not correct for differences between plates, sites or scanners. A mini-batch is just a group of training examples *(general background)*.
- **Normalised initialisation.** The ResNet paper mentions this too. It concerns the starting values of the weights and is not a layer in the network.

## What the cited pages do not answer

- **Why layer normalisation in Transformers?** See above: no reason and no direct comparison with batch normalisation is given.
- **What does layer normalisation contribute by itself?** The cited pages report no experiment that removes it. The nearest case is Attention Residuals: without RMSNorm in one part of the new mechanism, the validation loss (a measure of prediction error) was slightly higher. It was 1.743 against 1.737 in the variant called *Full*, and 1.750 against 1.746 in the variant called *Block*. The page gives no measure of uncertainty for these numbers.
- **What exactly is "one example" in a text?** The source page on batch normalisation says, as later context, that layer normalisation works across the features within one example. No cited page spells out whether each token has a mean of its own.
- **Why RMSNorm in LLaMA?** The page names the function and its origin (Zhang and Sennrich, 2019), but no reason and no comparison.
- **What does this mean for health data?** No cited page tests a normalisation step on health data.

## Connections

- [src-attnres-2026](../sources/src-attnres-2026.md) (grounded-in) Attention Residuals: Normalising after the addition keeps values in check but changes the signals that train earlier layers. Normalising before the block gives those signals a direct path, while values can grow across layers.
- [src-batchnorm-2015](../sources/src-batchnorm-2015.md) (grounded-in) Batch normalization: Batch normalisation uses statistics from each batch during training, followed by a learned scale and shift. When the trained model is used, fixed statistics replace the batch statistics.
- [src-dit-2023](../sources/src-dit-2023.md) (grounded-in) DiT: The paper lets a condition set the rescaling: in its image generator, the scale and shift of layer normalisation are calculated from the current noise step and the wanted class instead of being learned directly.
- [src-llama-2023](../sources/src-llama-2023.md) (grounded-in) LLaMA: The paper shows a language model that rescales the input of each part of a layer instead of its output, in order to make training more stable. It uses a normalising function called RMSNorm.
- [src-resnet-2015](../sources/src-resnet-2015.md) (grounded-in) ResNet: The paper uses batch normalisation after each convolution of its image networks. It also shows a limit: among networks that simply stack layers, a deeper one trained this way still had a higher training error.
- [src-stylegan-2019](../sources/src-stylegan-2019.md) (grounded-in) StyleGAN: The paper uses normalisation to steer an image generator: each feature map is first rescaled, and then a style, calculated from the generator's input, sets its new scale and shift.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper is the source for the placement after the addition: the input of each part of a layer is added to its result, and layer normalisation follows, in the encoder as well as in the decoder.
- [src-vit-2020](../sources/src-vit-2020.md) (grounded-in) ViT: The paper is the source for the placement before the block: a Transformer for images, whose design follows the original as closely as possible, applies layer normalisation before every block.
- [softmax](softmax.md) (contrasts-with) Softmax: Both rescale a list of numbers, but for different ends. Softmax turns scores into positive weights that add up to one; normalisation usually centres numbers around zero, so that the next calculation receives them on a steady scale.
- [convolution](convolution.md) (related) Convolution: A convolution applies the same filter at every place of an image. Batch normalisation respects this: it treats all positions of a filter's output alike, with one mean and one scale for the whole map.
- [residual-connection](residual-connection.md) (related) Residual connection: In many deep networks the two stand side by side: the residual connection adds a block's input to its result, and normalisation rescales the numbers either before the block or after the addition.
