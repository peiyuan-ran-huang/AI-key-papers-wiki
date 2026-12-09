---
title: "Batch normalization: accelerating deep network training by reducing internal covariate shift"
type: source
tags: [BN, CNN, CV, normalization, regularization, optimization, internal-covariate-shift]
created: 2026-06-07
last_updated: 2026-10-06
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-06-22
audited_by: paper-audit-v0.6.0
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-26
sources: [ioffe2015batchnorm]
citation_key: ioffe2015batchnorm
arxiv_id: "1502.03167"
year: 2015
category: cv
architecture_family: other
paradigm: supervised
task: image-classification
venue: "arXiv:1502.03167v3 (2 Mar 2015 — this page's source; v1 was 11 Feb 2015). Also published at ICML 2015 (32nd International Conference on Machine Learning) — venue context not stated in the arXiv source file; both the preprint and the venue are 2015, so there is no preprint-vs-venue year divergence (unlike src-vggnet-2014 / src-resnet-2015)."
key_innovation: "Make feature normalization a built-in, differentiable network layer: standardize each activation using the mean and variance of the current training mini-batch, then apply a learned per-feature scale γ and shift β (so the layer can also represent the identity). This reduces 'internal covariate shift' — the drift in a layer's input distribution as the layers below it update — letting networks train with far higher learning rates and far less sensitivity to initialization, often removing the need for Dropout; applied to an Inception variant it matched the baseline ImageNet accuracy with 14× fewer training steps, and a 6-network ensemble reached 4.9% top-5 validation error (4.82% test)."
lineage: [shimodaira2000covariate]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-06-22, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it was edited, or had a problem recorded, after it passed, and until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift (2015)

*Sergey Ioffe, Christian Szegedy (Google Inc.; (contact address given in the paper), (contact address given in the paper)). arXiv:1502.03167v3, 2 Mar 2015 — this page's source; the peer-reviewed version appeared at ICML 2015. The method's name, "Batch Normalization," is the paper's own.*

## TL;DR
Batch Normalization (BN) inserts a **normalization layer** into a deep network: for each activation it subtracts the **mean** and divides by the **standard deviation computed over the current mini-batch**, then applies a **learned per-feature scale $`\gamma`$ and shift $`\beta`$**. The whole transform is differentiable and trained by ordinary backpropagation. Its purpose is to reduce **internal covariate shift** — the constant change in the distribution of each layer's inputs as the layers beneath it update during training. The payoff: networks tolerate **much higher learning rates** without diverging, are **far less sensitive to weight initialization**, and BN's mild stochasticity acts as a **regularizer** that often lets Dropout be removed. Applied to a variant of the Inception network ([GoogLeNet](src-googlenet-2014.md)) on ImageNet, BN matched the baseline accuracy with **14× fewer training steps**; a **6-network ensemble** reached **4.9% top-5 validation error (4.82% test error)**, beating the prior best and exceeding the estimated accuracy of human raters. *(BN's subsequent role as a near-default component of CNNs, and the family of normalization layers it spawned, is post-2015 context — see "Why it mattered".)*

## 🎓 For the newcomer

- **Intuition.** As a deep network trains, every layer's weights keep changing — so the *distribution* of the numbers arriving at the next layer keeps shifting underneath it. The authors call this **internal covariate shift**. It is like trying to master a skill while the rules drift slightly every round: each layer must continually re-adapt, which forces small learning rates and careful initialization, and the problem compounds with depth. BN's fix is simple: at a chosen point in each layer, **standardize** the inputs to roughly zero mean and unit variance using the statistics of the *current mini-batch*, so the next layer always sees a stable distribution. Because blunt standardization could rob a layer of useful range (for instance squashing a sigmoid into its straight middle section), BN also learns two per-feature knobs — a **scale $`\gamma`$ and a shift $`\beta`$** — that let the network re-stretch or even **undo** the normalization if that turns out to be better. Crucially the entire operation is differentiable and lives *inside* the model, so it is trained jointly with everything else.

- **Prerequisites** (each links to a concept/glossary page, existing or to be written): stochastic-gradient-descent and the idea of mini-batch training, covariate-shift (and its internal version internal-covariate-shift), normalization / standardization (zero-mean, unit-variance, "whitening"), activation-function with sigmoid vs relu and the "saturating nonlinearity" / vanishing-gradient problem, weight-initialization, [dropout](../concepts/dropout.md) (the regularizer BN can partly replace), [convolution](../concepts/convolution.md) / cnn, and [Inception / GoogLeNet](src-googlenet-2014.md) (the architecture the ImageNet experiments modify).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *BN's per-mini-batch standardization ≈ standardizing covariates before a regression.* In regression we routinely centre and scale predictors (subtract the mean, divide by the SD) so the optimizer is well-conditioned and coefficients are comparable. BN does the same to each layer's inputs — except recomputed per mini-batch and inserted *inside* the model, so it keeps adapting as training proceeds. **As an analogy** — BN is "standardize your inputs," applied repeatedly and internally rather than once at the start.
  - *Internal covariate shift ≈ covariate shift / non-stationarity between successive "samples."* In epidemiology, *covariate shift* is when the predictor distribution differs between settings (e.g. train vs target population). Here the "setting" feeding a given layer drifts across training iterations because the layers below it keep changing. **As an analogy** — each layer faces a mildly non-stationary input stream, and BN re-stabilizes it each step.
  - *The learned $`\gamma, \beta`$ that restore representational power ≈ keeping a transform invertible so no information is discarded.* Forcing zero-mean/unit-variance could throw away signal a layer needed; setting $`\gamma = \sqrt{\mathrm{Var}[x]}`$ and $`\beta = \mathrm{E}[x]`$ recovers the original activations, so the layer *can* represent the identity. **As an analogy** — it is a reparameterization that can undo itself, so standardization never costs the model expressiveness.
  - *BN as a regularizer ≈ injecting controlled noise / a resampling-style perturbation.* Because each example's normalization depends on the random other members of its mini-batch, the network never sees an example in isolation — a mild stochasticity that curbs overfitting (the paper finds Dropout can be removed or weakened). **As an analogy** — it behaves like a noise-injection / resampling regularizer baked into the forward pass.

- **Why it mattered.** Within the source: BN let the authors train a strong ImageNet model in roughly **1/14 of the steps**, use learning rates up to **30× larger** without divergence, **remove Dropout**, and even train networks with **sigmoid** nonlinearities (normally very hard to train deep) — and a BN ensemble set a **new ImageNet state of the art** (4.9% top-5 validation error). As post-publication context (not a source claim): batch normalization became one of the most widely used building blocks in deep learning — a near-default ingredient of CNNs for years (including [ResNet](src-resnet-2015.md), assembled from convolution→BN→ReLU blocks) — and the starting point for a whole family of normalization layers (Layer / Instance / Group Normalization; the LayerNorm used inside the [Transformer](src-transformer-2017.md)).

## Background
SGD is "simple and effective," but "requires careful tuning of the model hyper-parameters, specifically the learning rate used in optimization, as well as the initial values for the model parameters" (§1). The deep difficulty: "the inputs to each layer are affected by the parameters of all preceding layers – so that small changes to the network parameters amplify as the network becomes deeper" (§1).

The paper borrows a term from the literature: the change in the distribution of a learning system's inputs is **covariate shift** (Shimodaira, 2000), "typically handled via domain adaptation." It then extends the notion "beyond the learning system as a whole, to apply to its parts, such as a sub-network or a layer," and defines **Internal Covariate Shift** as "the change in the distribution of network activations due to the change in network parameters during training" (§1–§2). Reducing it should help, because "it has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened – i.e., linearly transformed to have zero means and unit variances, and decorrelated." Whitening *every* layer's inputs would "take a step towards achieving the fixed distributions of inputs that would remove the ill effects of the internal covariate shift" (§2).

Two obstacles motivate the design (§2). First, normalizing **outside** the optimization breaks it: in a worked example, a layer adds a learned bias $`b`$ and subtracts the activation mean; if the gradient step ignores the mean's dependence on $`b`$, then "$`b`$ will grow indefinitely while the loss remains fixed," and "the model blows up." So the normalization must be **part of** the gradient computation. Second, **full** whitening (computing $`\mathrm{Cov}[x]`$, its inverse square root, and the backprop derivatives) "is expensive" and "not everywhere differentiable." These push the authors to two simplifications: normalize each feature **independently** (not jointly), and use **mini-batch** statistics that participate in backprop.

## Method
**The two simplifications (§3).** Instead of joint whitening, normalize each scalar dimension independently:

```math
\widehat{x}^{(k)} = \frac{x^{(k)} - \mathrm{E}[x^{(k)}]}{\sqrt{\mathrm{Var}[x^{(k)}]}}
```

"where the expectation and variance are computed over the training data set." Because "simply normalizing each input of a layer may change what the layer can represent" — e.g. "normalizing the inputs of a sigmoid would constrain them to the linear regime of the nonlinearity" — each activation gets a learned pair $`\gamma^{(k)}, \beta^{(k)}`$ that scale and shift the normalized value:

```math
y^{(k)} = \gamma^{(k)} \widehat{x}^{(k)} + \beta^{(k)}
```

"These parameters are learned along with the original model parameters." Setting $`\gamma^{(k)} = \sqrt{\mathrm{Var}[x^{(k)}]}`$ and $`\beta^{(k)} = \mathrm{E}[x^{(k)}]`$ "could recover the original activations, if that were the optimal thing to do" — i.e. the BN layer can represent the **identity transform**.

**The Batch Normalizing Transform (Algorithm 1).** Over a mini-batch $`\mathcal{B} = \{x_{1\ldots m}\}`$ of one activation, with $`\epsilon`$ "a constant added to the mini-batch variance for numerical stability":

```math
\mu_{\mathcal{B}} = \frac{1}{m}\sum_{i=1}^{m} x_i \quad\text{(mini-batch mean)}
```

```math
\sigma_{\mathcal{B}}^{2} = \frac{1}{m}\sum_{i=1}^{m}(x_i - \mu_{\mathcal{B}})^2 \quad\text{(mini-batch variance)}
```

```math
\widehat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^{2} + \epsilon}} \quad\text{(normalize)}
```

```math
y_i = \gamma\,\widehat{x}_i + \beta \equiv \mathrm{BN}_{\gamma,\beta}(x_i) \quad\text{(scale and shift)}
```

$`\mathrm{BN}_{\gamma,\beta}(x)`$ "depends both on the training example and *the other examples in the mini-batch*." The transform is differentiable; the paper supplies the chain-rule gradients ($`\partial\ell/\partial\widehat{x}_i`$, $`\partial\ell/\partial\sigma_{\mathcal{B}}^2`$, $`\partial\ell/\partial\mu_{\mathcal{B}}`$, $`\partial\ell/\partial x_i`$, $`\partial\ell/\partial\gamma`$, $`\partial\ell/\partial\beta`$), so "BN transform is a differentiable transformation that introduces normalized activations into the network," and the layers "can continue learning on input distributions that exhibit less internal covariate shift" (§3).

**Training vs inference (§3.1; Algorithm 2).** During training the normalization uses the mini-batch. At inference, "we want the output to depend only on the input, deterministically," so BN uses **population** statistics instead of mini-batch ones:

```math
\widehat{x} = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}}
```

using the moving-averaged mean $`\mathrm{E}[x] = \mathrm{E}_{\mathcal{B}}[\mu_{\mathcal{B}}]`$ and the **unbiased variance estimate** $`\mathrm{Var}[x] = \frac{m}{m-1}\,\mathrm{E}_{\mathcal{B}}[\sigma_{\mathcal{B}}^{2}]`$ "where the expectation is over training mini-batches of size $`m`$ and $`\sigma_{\mathcal{B}}^{2}`$ are their sample variances." Because the mean and variance are then **fixed**, inference-time BN "is simply a linear transform applied to each activation" and "may further be composed with the scaling by $`\gamma`$ and shift by $`\beta`$" — i.e. it can be folded into the adjacent layer. Algorithm 2 lays out the full procedure: add the BN transform to the chosen activations, train, then freeze the population statistics for the inference network.

**Convolutional Batch Normalization (§3.2).** BN is added "immediately before the nonlinearity," normalizing $`x = Wu+b`$. The bias $`b`$ "can be ignored since its effect will be canceled by the subsequent mean subtraction (the role of the bias is subsumed by $`\beta`$ in Alg. 1)," so $`z = g(Wu+b)`$ becomes $`z = g(\mathrm{BN}(Wu))`$. For convolutional layers, "to obey the convolutional property ... different elements of the same feature map, at different locations, are normalized in the same way": all activations of a feature map across a mini-batch *and all spatial locations* are jointly normalized, so for a mini-batch of size $`m`$ and feature maps of size $`p \times q`$ the **effective mini-batch size is $`m' = |\mathcal{B}| = m \cdot pq`$**, and a **single pair $`\gamma^{(k)}, \beta^{(k)}`$ is learned per feature map** (rather than per activation).

**Why BN permits higher learning rates (§3.3).** Large learning rates can scale up parameters and amplify gradients; BN makes backprop "unaffected by the scale of its parameters." For a scalar $`a`$, $`\mathrm{BN}(Wu) = \mathrm{BN}((aW)u)`$, and:

```math
\frac{\partial \mathrm{BN}((aW)u)}{\partial u} = \frac{\partial \mathrm{BN}(Wu)}{\partial u}, \qquad \frac{\partial \mathrm{BN}((aW)u)}{\partial (aW)} = \frac{1}{a}\cdot\frac{\partial \mathrm{BN}(Wu)}{\partial W}
```

so "larger weights lead to *smaller* gradients, and Batch Normalization will stabilize the parameter growth." The authors further *conjecture* BN may make layer Jacobians "have singular values close to 1," which is known to benefit training (Saxe et al., 2013) — explicitly flagged as a conjecture, "an area of further study."

**BN as a regularizer (§3.4).** "When training with Batch Normalization, a training example is seen in conjunction with other examples in the mini-batch, and the training network no longer producing deterministic values for a given training example." The authors "found this effect to be advantageous to the generalization of the network," so that Dropout "can be either removed or reduced in strength."

## Results

### MNIST — internal covariate shift over time (§4.1; Figure 1)
A deliberately simple network: **3 fully-connected hidden layers of 100 activations each**, sigmoid nonlinearity, weights initialized to small random Gaussian values; a final fully-connected layer with **10 activations** and cross-entropy loss; trained for **50000 steps with 60 examples per mini-batch**, with BN added to each hidden layer. The interest is "the comparison between the baseline and batch-normalized networks, rather than achieving the state of the art ... on MNIST (which the described architecture does not)." Figure 1(a): the batch-normalized network "enjoys the higher test accuracy." Figure 1(b,c): for one typical activation of the last hidden layer, the **{15, 50, 85}th percentiles** of the input distribution to the sigmoid evolve far more **stably** with BN than without — the visual evidence of reduced internal covariate shift.

### ImageNet classification (§4.2)
BN is applied to "a new variant of the Inception network (Szegedy et al., 2014)," trained on the ImageNet (LSVRC2012) classification task. The network "contains $`13.6\cdot10^{6}`$ parameters, and, other than the top softmax layer, has no fully-connected layers"; the "main difference to the network described in (Szegedy et al., 2014) is that the $`5\times5`$ convolutional layers are replaced by two consecutive layers of $`3\times3`$ convolutions with up to 128 filters." This network is referred to as *Inception*, trained with momentum SGD, **mini-batch size 32**, **initial learning rate 0.0015**, on a large-scale distributed architecture; networks are evaluated by single-crop **validation accuracy @1** (probability of the correct label out of 1000).

**Modifications to fully exploit BN (§4.2.1).** "Simply adding Batch Normalization to a network does not take full advantage of our method." So the authors also: **increase the learning rate**; **remove Dropout**; **reduce the $`L_2`$ weight regularization by a factor of 5**; **accelerate the learning-rate decay (6× faster)**; **remove Local Response Normalization** ("While Inception and other networks ... benefit from it, we found that with Batch Normalization it is not necessary"); **shuffle training examples more thoroughly** (within-shard shuffling, giving "about 1% improvements in the validation accuracy," consistent with BN-as-regularizer); and **reduce the photometric distortions**.

**Single-network results (§4.2.2; Figures 2 & 3).** The networks compared, all trained on LSVRC2012 and tested on the validation set:
- *Inception* — the network above, initial learning rate 0.0015.
- *BN-Baseline* — Inception with BN before each nonlinearity (no other changes).
- *BN-x5* — Inception + BN + the §4.2.1 modifications, initial learning rate increased ×5 to **0.0075**.
- *BN-x30* — like BN-x5 but initial learning rate **0.045** (30× that of Inception).
- *BN-x5-Sigmoid* — like BN-x5 but with the sigmoid nonlinearity $`g(t)=\frac{1}{1+\exp(-x)}`$ instead of ReLU.

**Figure 3 — training steps required to reach Inception's maximum accuracy (72.2%), and the maximum accuracy each network reaches** (verbatim):

| Model | Steps to 72.2% | Max accuracy |
|---|---|---|
| Inception | $`31.0\cdot10^{6}`$ | 72.2% |
| BN-Baseline | $`13.3\cdot10^{6}`$ | 72.7% |
| BN-x5 | $`2.1\cdot10^{6}`$ | 73.0% |
| BN-x30 | $`2.7\cdot10^{6}`$ | 74.8% |
| BN-x5-Sigmoid | — | 69.8% |

Text findings: "Inception reached the accuracy of 72.2% after $`31\cdot10^{6}`$ training steps." BN-Baseline matches it in "less than half the number of training steps." "BN-x5 needs **14 times fewer steps** than Inception to reach the 72.2% accuracy." BN-x30 trains "somewhat *slower* initially, but allows it to reach a higher final accuracy. It reaches 74.8% after $`6\cdot10^{6}`$ steps, i.e. 5 times fewer steps than required by Inception to reach 72.2%." BN-x5-Sigmoid "achieves the accuracy of **69.8%**," whereas "Without Batch Normalization, Inception with sigmoid never achieves better than **1/1000 accuracy**" (i.e. chance, on 1000 classes).

**Ensemble results (§4.2.3; Figure 4).** "The current reported best results ... are reached by the Deep Image ensemble of traditional models (Wu et al., 2015) and the ensemble model of (He et al., 2015). The latter reports the top-5 error of **4.94%**, as evaluated by the ILSVRC server." With BN: "Here we report a top-5 validation error of **4.9%**, and test error of **4.82%** (according to the ILSVRC server). This improves upon the previous best result, and exceeds the estimated accuracy of human raters according to (Russakovsky et al., 2014)." The ensemble used **6 networks**, each based on BN-x30 and "modified via some of the following: increased initial weights in the convolutional layers; using Dropout (with the Dropout probability of 5% or 10%, vs. 40% for the original Inception); and using non-convolutional, per-activation Batch Normalization with last hidden layers of the model. Each network achieved its maximum accuracy after about $`6\cdot10^{6}`$ training steps." The ensemble prediction "was based on the arithmetic average of class probabilities predicted by the constituent networks."

**Figure 4 — Batch-Normalized Inception vs prior state of the art on the 50000-image validation set** (verbatim; bold = the headline result):

| Model | Resolution | Crops | Models | Top-1 error | Top-5 error |
|---|---|---|---|---|---|
| GoogLeNet ensemble | 224 | 144 | 7 | – | 6.67% |
| Deep Image low-res | 256 | – | 1 | – | 7.96% |
| Deep Image high-res | 512 | – | 1 | 24.88 | 7.42% |
| Deep Image ensemble | variable | – | – | – | 5.98% |
| BN-Inception single crop | 224 | 1 | 1 | 25.2% | 7.82% |
| BN-Inception multicrop | 224 | 144 | 1 | 21.99% | 5.82% |
| BN-Inception ensemble | 224 | 144 | 6 | 20.1% | **4.9%\*** |

\*Figure 4 caption: "BN-Inception ensemble has reached **4.82% top-5 error** on the 100000 images of the test set of the ImageNet as reported by the test server." *(The abstract rounds these to "4.9% top-5 validation error (and 4.8% test error)"; the body reports 4.9% validation / 4.82% test — both are transcribed here as printed, not reconciled.)*

**Appendix — the Inception variant used (Figure 5).** The changes "compared to the GoogLeNet model" are: the $`5\times5`$ convolutional layers "are replaced by two consecutive $`3\times3`$ convolutional layers" — this "increases the maximum depth of the network by 9 weight layers. Also it increases the number of parameters by 25% and the computational cost is increased by about 30%"; "the number $`28\times28`$ inception modules is increased from 2 to 3"; "inside the modules, sometimes average, sometimes maximum-pooling is employed"; "there are no across the board pooling layers between any two Inception modules, but stride-2 convolution/pooling layers are employed before the filter concatenation in the modules 3c, 4e"; and "our model employed separable convolution with depth multiplier 8 on the first convolutional layer." Figure 5 gives the full layer-by-layer architecture table (transcribed selectively here, as it is a large table — the per-module filter counts are in the source figure).

## Figures
> Figure images extracted **2026-06-07** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-batchnorm-2015/manifest.json`. Both embedded images were **visually verified** against their captions and against the page-by-page PDF render at ingest. `raw/` files are extractor ground-truth (never hand-edited). The paper's **Figure 3** and **Figure 4** are *tables* presented with figure captions and are transcribed as markdown in `## Results` (Docling detected them as tables, not images); **Figure 5** (the Inception architecture table) is summarized in `## Results` → appendix.

- **Figure 1 — internal covariate shift on MNIST.** (a) "The test accuracy of the MNIST network trained with and without Batch Normalization, vs. the number of training steps. Batch Normalization helps the network train faster and achieve higher accuracy." (b, c) "The evolution of input distributions to a typical sigmoid, over the course of training, shown as {15, 50, 85}th percentiles. Batch Normalization makes the distribution more stable and reduces the internal covariate shift." Panel (b) "Without BN" shows the percentile bands drifting and oscillating; panel (c) "With BN" shows them stable.
  *Figure omitted in the public edition; see Figure 1 in the [original paper](https://arxiv.org/abs/1502.03167).*
  *Source: Ioffe and Szegedy (2015), "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", Fig 1.*
- **Figure 2 — convergence speed on ImageNet.** "Single crop validation accuracy of Inception and its batch-normalized variants, vs. the number of training steps." The curves (Inception, BN-Baseline, BN-x5, BN-x30, BN-x5-Sigmoid) show the BN variants reaching Inception's accuracy in far fewer steps; the diamond markers denote "Steps to match Inception."
  *Figure omitted in the public edition; see Figure 2 in the [original paper](https://arxiv.org/abs/1502.03167).*
  *Source: Ioffe and Szegedy (2015), "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", Fig 2.*

## Key innovation
**Normalization recast as a built-in, differentiable layer driven by mini-batch statistics, with a learned scale and shift.** Earlier work knew that whitening a network's *inputs* speeds training; BN's contributions are to (1) make that normalization happen at **every** chosen layer, (2) do it cheaply by normalizing each feature **independently** using the **mini-batch mean and variance** rather than full-data joint whitening, (3) make the normalization **part of the model and the gradient** (so the optimizer cannot fight it, unlike the naive "normalize outside the step" approach that blows up), and (4) restore representational power with a **learned per-feature $`\gamma`$ (scale) and $`\beta`$ (shift)** so the layer can recover any distribution, including the identity. The downstream effects — much higher usable learning rates, robustness to initialization, an inherent regularizing effect that lets Dropout be removed or reduced in strength, and even trainability of saturating (sigmoid) nonlinearities — are what made BN a near-universal component. *(That last clause is post-2015 reception, not a claim of the source — see "Why it mattered".)* Headline empirical proof: **14× fewer steps** to match an Inception baseline on ImageNet, and a **4.9% top-5** ensemble that beat the prior best.

## Lineage
**`lineage: [shimodaira2000covariate]` — one ancestor key, settled 2026-08-26 by owner ruling** (superseding the `[]` this field carried from 2026-08-19; the removal of `szegedy2014googlenet` recorded next is untouched by that ruling and still stands). The `szegedy2014googlenet` key that stood here has been **removed**: Inception is the **experimental substrate** BN is demonstrated on, not a work from which BN's contribution derives. The paper frames it that way itself — "**We applied** Batch Normalization to a new variant of the Inception network (Szegedy et al., 2014)", and "**Merely adding** Batch Normalization to a state-of-the-art image classification model yields a substantial speedup in training" — while BN itself is derived in §§2–3 from the whitening literature with no Inception involved. `_meta/decisions/0019` rules exactly this shape: a host artifact on which a separable contribution is *merely demonstrated* falls in the excluded **merely uses** class “**however central they are to the system that was built**”. Centrality is therefore not an argument for the key, and was the reading that put it here. The works this paper cites are sorted below by **the role the paper assigns each one, not by whether they have a vault page** (a target's absence is never a reason — constitution §2) — and since 2026-08-26 **exactly one of them emits**, named first; every other is **withheld**. Read across all eleven pages: the whitening result is **prior state** — "It has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened"; **covariate shift** (Shimodaira, 2000) is the **idea-source of this paper's own titular concept**, and since 2026-08-26 it is **emitted** — the single key in the array above. The paper cites Shimodaira for the notion, then extends that very notion and renames the extension as its own contribution: §​1 "it is said to experience *covariate shift* (Shimodaira, 2000) … However, the notion of covariate shift can be extended beyond the learning system as a whole, to apply to its parts", after which §​2 states "**We define** *Internal Covariate Shift*" — the term in the paper's own title. Until that date this page called it "a framing reference" and withheld the key; the owner's ruling settles that "extends the notion of X (cite)" and "based on the idea of X (cite)" are **the same emitting class**, so the withholding is superseded. The extension sentence is grammatically **passive** ("can be extended"), which `_meta/decisions/0021` makes irrelevant: the discriminator is the work's **role** — idea-source, not an ingredient the method instantiates — and never the predicate's grammar. The key resolves to no vault page, which is a legitimate forward reference and never a reason to withhold (constitution §​2); ReLU (Nair & Hinton, 2010) and careful initialization (Glorot & Bengio, 2010; Saxe et al., 2013) are named as the practices by which the saturation problem "[is] usually addressed" — the alternatives BN displaces; **Dropout** (Srivastava et al., 2014) is the regularizer BN partly *replaces* ("it can be either removed or reduced in strength"), a foil rather than an ancestor; and §5 names one this page previously omitted — the standardization layer of Gülçehre & Bengio (2013), which the paper marks as a similarity with explicit contrast: "our method bears similarity to [it], though the two methods stem from very different goals, and perform different tasks". The prior ImageNet best it overtakes, the ensemble of He et al. (2015), is the "Delving deep into rectifiers" (PReLU) paper — *not* [ResNet](src-resnet-2015.md), which is a different, later He et al. paper (see Common confusions).

**Led to** — within the vault: [src-resnet-2015](src-resnet-2015.md) (led-to) — ResNet (arXiv Dec 2015, after BN) is built from convolution→BN→ReLU blocks, so it directly adopts BN (a forward, post-publication link; the BN paper cannot itself cite ResNet); [src-mobilenet-2017](src-mobilenet-2017.md) (led-to) — MobileNets place a BN after every convolutional layer (both the depthwise and pointwise layers, per their Figure 3), so they directly adopt BN (a forward, post-publication link); [src-simclr-2020](src-simclr-2020.md) (led-to) — SimCLR (2020) requires a *global* BN variant (statistics pooled across all data-parallel devices) so that positive pairs sharing a device cannot leak a shortcut into its contrastive objective (a forward, post-publication link; SimCLR notes non-BN alternatives — cross-device shuffling, or LayerNorm). Beyond the seed set, BN seeded the broader **normalization-layer family** (Layer / Instance / Group Normalization) and the LayerNorm used in the [Transformer](src-transformer-2017.md).

## Connections
- [src-googlenet-2014](src-googlenet-2014.md) (relates-to) — BN's ImageNet **experimental substrate**: the network is a modified Inception/GoogLeNet, which BN normalizes and trains ~14× faster. Typed `relates-to` and **not** `builds-on` since 2026-08-19 — the host a separable technique is demonstrated on is not an ancestor (`_meta/decisions/0019`). The counterpart page is unaffected and was re-checked: [src-googlenet-2014](src-googlenet-2014.md) types this page `led-to`, a forward link rather than a reciprocal `builds-on`, which stays correct.
- [src-resnet-2015](src-resnet-2015.md) (led-to) — ResNet's residual blocks use BN (convolution→BN→ReLU); post-publication forward link.
- [src-transformer-2017](src-transformer-2017.md) (led-to) — BN's normalization idea generalizes to the Transformer's LayerNorm (a *different* normalization axis — see Common confusions); post-publication forward link.
- [src-mobilenet-2017](src-mobilenet-2017.md) (led-to) — MobileNets use BN after every layer (depthwise + pointwise; Figure 3); post-publication forward link.
- [src-simclr-2020](src-simclr-2020.md) (led-to) — SimCLR requires a *global* BN variant (statistics aggregated across all data-parallel devices) to prevent a per-device information-leakage shortcut in its contrastive task (SimCLR §Method; it notes alternatives — cross-device shuffling as in MoCo, or LayerNorm as in CPC v2); post-publication forward link.
- [src-alexnet-2012](src-alexnet-2012.md) (contrasts-with) — AlexNet introduced **Local Response Normalization (LRN)**; BN's §4.2.1 finds LRN "not necessary" once BN is used, effectively superseding it.
- [src-u-net-2015](src-u-net-2015.md) (contrasts-with) — U-Net (also 2015) reduces its batch to a single image with high momentum and predates widespread BN (noted in U-Net's Open Questions); a contrast in how the two papers handle training stability.
- internal-covariate-shift (introduces), normalization (specialises), [dropout](../concepts/dropout.md) (contrasts-with), weight-initialization (reduces-dependence-on), sigmoid (enables-training-of) — supporting concept/glossary pages. *(The `normalization` verb was `introduces` until 2026-08-26, when a Gate-2 cross-model check returned `needs-fix` on it as an over-attribution: this paper introduces **Batch** Normalization, and treats normalization and whitening themselves as prior knowledge — “It has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened”. `specialises` records what the paper actually does to the general idea.)*

## Common confusions
- **Batch Normalization is a *technique / layer*, not a network architecture.** This is why the frontmatter `architecture_family` is `other` rather than `cnn`: BN is demonstrated on *both* a fully-connected MLP (the MNIST experiment, §4.1) and a CNN (the Inception variant, §4.2), and the paper frames it as general — it conjectures application to RNNs as future work. Classifying it as `cnn` would over-narrow the paper's scope.
- **Internal covariate shift ≠ (external) covariate shift.** *Covariate shift* (Shimodaira, 2000) is a mismatch between the input distributions of two settings (e.g. train vs test). *Internal* covariate shift is the paper's extension to *inside* a network: the input distribution of a layer drifting across training iterations because the layers below it change. (Whether reducing ICS is actually *why* BN helps is itself contested post-2015 — see Open Questions.)
- **Training-time BN ≠ inference-time BN.** Training uses the **mini-batch** mean/variance (so a given example's output depends on its batch-mates, i.e. it is stochastic). Inference uses **fixed population** statistics (moving-averaged mean and the unbiased $`\frac{m}{m-1}`$ variance), making it deterministic and foldable into the adjacent linear layer. A classic implementation bug is using batch statistics at inference.
- **Batch Normalization ≠ Local Response Normalization (LRN).** [AlexNet](src-alexnet-2012.md)'s LRN normalizes across nearby *channels* at one location, has no learned parameters and no batch statistics; BN normalizes across the *batch* (and spatial locations, for conv) with learned $`\gamma,\beta`$. The BN paper explicitly drops LRN.
- **Batch Norm ≠ Layer/Instance/Group Norm.** BN normalizes each feature across the batch (and conv locations), so it depends on batch size; the later LayerNorm (used in the [Transformer](src-transformer-2017.md)) normalizes across features *within one example*, independent of the batch. (Post-publication context, flagged as such.)
- **He et al. (2015) here is the PReLU paper, not ResNet.** The ensemble BN overtakes (top-5 4.94%) is "He et al., 2015 — Delving Deep into Rectifiers" (arXiv:1502.01852), a *different* paper from [ResNet](src-resnet-2015.md) (He et al., arXiv:1512.03385, Dec 2015). Same first author, different works and years.
- **The "14× fewer steps" and the "4.9% top-5" are two different results.** The 14× speedup is BN-x5 reaching Inception's 72.2%; the 4.9% top-5 is the **6-network ensemble**. Do not conflate single-network speedup with ensemble accuracy.
- **$`\epsilon`$ is for numerical stability, not a tunable regularizer** — it is added inside the square root of the variance to avoid division by ~0.

## Glossary terms
- **Internal covariate shift** — "the change in the distribution of network activations due to the change in network parameters during training" (§2); the phenomenon BN targets.
- **Batch Normalizing Transform ($`\mathrm{BN}_{\gamma,\beta}`$)** — the per-activation operation: subtract the mini-batch mean, divide by $`\sqrt{\sigma_{\mathcal{B}}^2+\epsilon}`$, then scale by $`\gamma`$ and shift by $`\beta`$ (Algorithm 1).
- **Mini-batch mean / variance ($`\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2`$)** — statistics computed over the current mini-batch and used to normalize during training.
- **$`\gamma`$ (scale) / $`\beta`$ (shift)** — the two learned per-feature parameters that restore representational power (and can recover the identity transform).
- **Population statistics / unbiased variance** — the fixed inference-time mean $`\mathrm{E}_{\mathcal{B}}[\mu_{\mathcal{B}}]`$ and variance $`\frac{m}{m-1}\mathrm{E}_{\mathcal{B}}[\sigma_{\mathcal{B}}^2]`$ used in place of mini-batch statistics.
- **Effective mini-batch size ($`m' = m\cdot pq`$)** — for convolutional BN, the count of normalized values per feature map (mini-batch size × spatial locations).
- **Local Response Normalization (LRN)** — the earlier channel-wise normalization (AlexNet) that BN renders unnecessary.
- **Saturating nonlinearity** — an activation like sigmoid/tanh whose gradient vanishes for large inputs; BN keeps inputs in the non-saturated regime, making such nonlinearities trainable.

## Quotes
> Our method draws its strength from making normalization a part of the model architecture and performing the normalization *for each training mini-batch*. *(Abstract, p.1)*

> We refer to the change in the distributions of internal nodes of a deep network, in the course of training, as *Internal Covariate Shift*. *(§1 Introduction, p.2)*

> Batch Normalization allows us to use much higher learning rates and be less careful about initialization. It also acts as a regularizer, in some cases eliminating the need for Dropout. *(Abstract, p.1)*

> Applied to a state-of-the-art image classification model, Batch Normalization achieves the same accuracy with 14 times fewer training steps, and beats the original model by a significant margin. *(Abstract, p.1)*

> Using an ensemble of batch-normalized networks, we improve upon the best published result on ImageNet classification: reaching 4.9% top-5 validation error (and 4.8% test error), exceeding the accuracy of human raters. *(Abstract, p.1)*

## Open Questions
- **RESOLVED 2026-08-19 — no: `szegedy2014googlenet` was an over-claimed key and has been removed (`lineage: []`).** Surfaced 2026-08-04 while applying the constitution §2 emission criterion, and recorded rather than acted on at the time. **The ruling that settles it is `_meta/decisions/0019`'s textual test**, which the question below anticipates but predates: the criterion applies to what the paper *predicates a derivation of its own work on*, so the second reading below is the right one — Inception is the experimental substrate, and “however central” it is to the system that was built does not convert a host into an ancestor. Kept here rather than deleted so the reasoning stays legible beside the answer; the original text follows. The key rests on §4.2's "We applied Batch Normalization to a new variant of the Inception network (Szegedy et al., 2014)" plus an Appendix documenting that variant's deltas from GoogLeNet — which reads as a *modify-and-extend* claim on the network. But BN's own contribution is derived in §§2–3 from the whitening literature with no Inception involved, so Inception may instead be the **experimental substrate**, and §2's criterion lists an "ingredient … or tool" as a *use* that stays in prose. The two readings differ on whether the criterion applies to the paper's *contribution* or to the *artifact* it builds. This is an **over-claimed-existing-key** question, a different class from the missing-key class the 2026-08-04 remediation batch addressed, so it is left for its own ruling rather than resolved inside that batch; removing a key from a page on the trust line changes the lineage graph and is not a prose fix.
- **Is "internal covariate shift" really the mechanism?** The paper asserts BN works by reducing ICS, but later work (e.g. Santurkar et al., 2018, "How Does Batch Normalization Help Optimization?") argued the benefit comes mainly from *smoothing the loss landscape*, with ICS reduction being secondary. This debate is post-2015 (out of source) and belongs on a future internal-covariate-shift concept page.
- **AlexNet ↔ BatchNorm cross-link reconciliation.** [AlexNet](src-alexnet-2012.md)'s page carries an LRN/BN note that was "kept hedged pending p06"; now that this page (p06) exists, a future maintenance pass should reconcile the two pages' cross-references. This cannot be done in this atomic per-paper ingest commit — the runbook forbids editing another paper's page within one iteration.
- **Batch-size dependence.** BN's statistics degrade for very small mini-batches, which later motivated batch-independent norms (Layer/Group Norm). The paper does not study this regime; when did it become a practical concern, and how do the alternatives compare?
- **Numerical defaults left implicit.** The moving-average momentum for the population statistics and the standard value of $`\epsilon`$ are under-specified here; what conventions became standard downstream? (Placement, by contrast, the paper *does* specify — BN goes immediately before the nonlinearity (§3.2, §4.2); it was the before-vs-after-*activation* choice that was debated downstream.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-batchnorm-2015-reverify.md`). All numbers (Figs 3–4 tables, all hyperparameters, Algorithm 1 + inference/scale-invariance formulas), figures, metadata, and prose re-verified clean. 1 quote-locator fix: the `## Quotes` "We refer to … *Internal Covariate Shift*" entry was attributed to §2 but is in §1 Introduction (visually confirmed on PDF p.2 — the sentence sits in the left column, end of §1; §2 opens with the distinct "We define Internal Covariate Shift as the change in the distribution of network activations…" which the Glossary already cites). One finder-proposed citation-order change ("Glorot & Bengio" → "Bengio & Glorot") was **declined**: the BN paper's in-text form is indeed "Bengio & Glorot, 2010", but the actual cited AISTATS-2010 paper is Glorot-first (Xavier Glorot, Yoshua Bengio), so the page's "Glorot & Bengio, 2010" is the bibliographically-correct order — matching the BN paper's likely-transposed in-text form would have introduced a citation error (academic-integrity). Status stays `ai-verified`; the four AI-audit fields preserved.
- [maintenance] 2026-06-22 — Added a reciprocal `led-to` backlink to [SimCLR](src-simclr-2020.md) (2nd-order reciprocity drain, `_meta/ingest-pipeline/reciprocity-2nd-order-handoff.md` drain 2/4). SimCLR already forward-links to this page — it *requires* a global BN variant (`src-simclr-2020.md` Prerequisites + Method "Global BN" + Connections) — but the reciprocal backlink here was missing. Added `[[src-simclr-2020|led-to]]` to `## Lineage` Led-to + `## Connections`, typed `led-to` (BN is the 2015 ancestor; SimCLR (2020) requires a *global* BN variant — statistics aggregated across all data-parallel devices — to prevent a per-device information-leakage shortcut in its contrastive task; SimCLR §Method also notes non-BN alternatives: cross-device shuffling as in MoCo, or LayerNorm as in CPC v2). Faithfulness note: the link is typed `led-to` to match the page's existing "later paper uses BN" entries (resnet / transformer / mobilenet), and the rationale preserves SimCLR's own "global variant required, with alternatives" framing — BN's necessity is not overstated. Navigational link only; no fact, number, equation, or citation native to this page changed. `last_updated` 2026-06-16 → 2026-06-22; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit per the §6 editor-requeue duty (see the pending-verification queue + the re-audit reports).

</details>

