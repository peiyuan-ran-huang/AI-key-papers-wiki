---
title: "Batch normalization: accelerating deep network training by reducing internal covariate shift"
type: source
tags: [BN, CNN, CV, normalization, regularization, optimization, internal-covariate-shift]
created: 2026-06-07
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [ioffe2015batchnorm]
citation_key: ioffe2015batchnorm
arxiv_id: "1502.03167"
year: 2015
category: ml-methods
architecture_family: other
paradigm: supervised
task: image-classification
venue: "arXiv:1502.03167v3 (2 Mar 2015 — this page's source; v1 was 11 Feb 2015). Also published at ICML 2015 (32nd International Conference on Machine Learning) — venue context not stated in the arXiv source file; both the preprint and the venue are 2015, so there is no preprint-vs-venue year divergence (unlike src-vggnet-2014 / src-resnet-2015)."
key_innovation: "Make feature normalization a built-in, differentiable network layer: standardize each activation using the mean and variance of the current training mini-batch, then apply a learned per-feature scale γ and shift β (so the layer can also represent the identity), in order to reduce 'internal covariate shift', the drift in a layer's input distribution as the layers below it update."
lineage: [lecun1998backprop, wiesler2011loglinear]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift (2015)

*Sergey Ioffe, Christian Szegedy (Google Inc.; (contact address given in the paper), (contact address given in the paper)). arXiv:1502.03167v3, 2 Mar 2015 — this page's source; the peer-reviewed version appeared at ICML 2015. The method's name, "Batch Normalization," is the paper's own.*

## TL;DR
Batch Normalization (BN) inserts a **normalization layer** into a deep network: for each activation it subtracts the **mean** and divides by the **standard deviation computed over the current mini-batch**, then applies a **learned per-feature scale $`\gamma`$ and shift $`\beta`$**. The whole transform is differentiable and trained by ordinary backpropagation. Its purpose is to reduce **internal covariate shift** — the constant change in the distribution of each layer's inputs as the layers beneath it update during training. The payoff: networks tolerate **much higher learning rates** without diverging, need **less careful weight initialization**, and BN's mild stochasticity acts as a **regularizer** that often lets Dropout be removed. Applied to a variant of the Inception network ([GoogLeNet](src-googlenet-2014.md)) on ImageNet, BN together with a higher learning rate and further changes to the training matched the baseline accuracy with **14× fewer training steps** (BN alone: less than half the steps); a **6-network ensemble** reached **4.9% top-5 validation error (4.82% test error)**, beating the prior best and exceeding the estimated accuracy of human raters. *(BN's subsequent role as a near-default component of CNNs, and the family of normalization layers it spawned, is post-2015 context — see "Why it mattered".)*

## 🎓 For the newcomer

- **Intuition.** As a deep network trains, every layer's weights keep changing — so the *distribution* of the numbers arriving at the next layer keeps shifting underneath it. The authors call this **internal covariate shift**. It is like trying to master a skill while the rules drift slightly every round: each layer must continually re-adapt, which forces small learning rates and careful initialization, and the problem compounds with depth. BN's fix is simple: at a chosen point in each layer, **standardize** the inputs to roughly zero mean and unit variance using the statistics of the *current mini-batch*, so that the next layer sees a more stable distribution. Because blunt standardization could rob a layer of useful range (for instance squashing a sigmoid into its straight middle section), BN also learns two per-feature knobs — a **scale $`\gamma`$ and a shift $`\beta`$** — that let the network re-stretch or even **undo** the normalization if that turns out to be better. Crucially the entire operation is differentiable and lives *inside* the model, so it is trained jointly with everything else.

- **Prerequisites**: stochastic-gradient-descent and the idea of mini-batch training, covariate-shift (and its internal version internal-covariate-shift), [normalization](../concepts/normalization.md) / standardization (zero mean, unit variance; *whitening* also removes the correlations between features, which BN leaves out), activation-function with sigmoid vs relu and the "saturating nonlinearity" / vanishing-gradient problem, weight-initialization, [dropout](../concepts/dropout.md) (the regularizer BN can partly replace), [convolution](../concepts/convolution.md) / cnn, and [Inception / GoogLeNet](src-googlenet-2014.md) (the architecture the ImageNet experiments modify).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *BN's per-mini-batch standardization ≈ standardizing covariates before a regression.* In regression we routinely centre and scale predictors (subtract the mean, divide by the SD) so the optimizer is well-conditioned and coefficients are comparable. BN does the same to each layer's inputs — except recomputed per mini-batch and inserted *inside* the model, so it keeps adapting as training proceeds. **As an analogy** — BN is "standardize your inputs," applied repeatedly and internally rather than once at the start.
  - *Internal covariate shift ≈ covariate shift / non-stationarity between successive "samples."* In epidemiology, *covariate shift* is when the predictor distribution differs between settings (e.g. train vs target population). Here the "setting" feeding a given layer drifts across training iterations because the layers below it keep changing. **As an analogy** — each layer faces a mildly non-stationary input stream, and BN re-stabilizes it each step.
  - *The learned $`\gamma, \beta`$ that restore representational power ≈ keeping a transform invertible so no information is discarded.* Forcing zero-mean/unit-variance could throw away signal a layer needed; setting $`\gamma = \sqrt{\mathrm{Var}[x]}`$ and $`\beta = \mathrm{E}[x]`$ recovers the original activations, so the layer *can* represent the identity. **As an analogy** — it is a reparameterization that can undo itself, so standardization never costs the model expressiveness.
  - *BN as a regularizer ≈ injecting controlled noise / a resampling-style perturbation.* Because each example's normalization depends on the random other members of its mini-batch, the network never sees an example in isolation — a mild stochasticity that curbs overfitting (the paper finds Dropout can be removed or weakened). **As an analogy** — it behaves like a noise-injection / resampling regularizer baked into the forward pass.

- **Why it mattered.** Within the source: BN let the authors train a strong ImageNet model in roughly **1/14 of the steps** (with further changes to the training), use learning rates up to **30× larger** without divergence, **remove Dropout**, and even train networks with **sigmoid** nonlinearities (normally very hard to train deep) — and a BN ensemble set a **new ImageNet state of the art** (4.9% top-5 validation error). As post-publication context (not a source claim): batch normalization became one of the most widely used building blocks in deep learning — a near-default ingredient of CNNs for years (including [ResNet](src-resnet-2015.md), assembled from convolution→BN→ReLU blocks) — and the starting point for a whole family of normalization layers (Layer / Instance / Group Normalization; the LayerNorm used inside the [Transformer](src-transformer-2017.md)).

## Background
SGD is "simple and effective," but "requires careful tuning of the model hyper-parameters, specifically the learning rate used in optimization, as well as the initial values for the model parameters" (§1). The deep difficulty: "the inputs to each layer are affected by the parameters of all preceding layers – so that small changes to the network parameters amplify as the network becomes deeper" (§1). Such changes can also push the inputs of a saturating nonlinearity such as the sigmoid into the range where gradients vanish; the paper says this problem is "usually addressed" by ReLU (Nair & Hinton, 2010), careful initialization (Bengio & Glorot, 2010; Saxe et al., 2013) and small learning rates (§1).

The paper borrows a term from the literature: the change in the distribution of a learning system's inputs is **covariate shift** (Shimodaira, 2000), "typically handled via domain adaptation." It then extends the notion "beyond the learning system as a whole, to apply to its parts, such as a sub-network or a layer," and defines **Internal Covariate Shift** as "the change in the distribution of network activations due to the change in network parameters during training" (§1–§2). Reducing it should help, because "it has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened – i.e., linearly transformed to have zero means and unit variances, and decorrelated." Whitening *every* layer's inputs would "take a step towards achieving the fixed distributions of inputs that would remove the ill effects of the internal covariate shift" (§2).

Two obstacles motivate the design (§2, §3). First, normalizing **outside** the optimization breaks it: in a worked example, a layer adds a learned bias $`b`$ and subtracts the activation mean; if the gradient step ignores the mean's dependence on $`b`$, then "$`b`$ will grow indefinitely while the loss remains fixed." In the authors' first experiments "the model blows up" when the normalization parameters are computed outside the gradient step. So the normalization must be **part of** the gradient computation. Second, **full** whitening (computing $`\mathrm{Cov}[x]`$, its inverse square root, and the backprop derivatives) "is expensive" and "not everywhere differentiable." These push the authors to two simplifications: normalize each feature **independently** (not jointly), and use **mini-batch** statistics that participate in backprop.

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

$`\mathrm{BN}_{\gamma,\beta}(x)`$ "depends both on the training example and *the other examples in the mini-batch*." The transform is differentiable; the paper supplies the chain-rule gradients ($`\partial\ell/\partial\widehat{x}_i`$, $`\partial\ell/\partial\sigma_{\mathcal{B}}^2`$, $`\partial\ell/\partial\mu_{\mathcal{B}}`$, $`\partial\ell/\partial x_i`$, $`\partial\ell/\partial\gamma`$, $`\partial\ell/\partial\beta`$), so "BN transform is a differentiable transformation that introduces normalized activations into the network," and the layers "can continue learning on input distributions that exhibit less internal covariate shift" (§3). The normalized values have mean 0 and variance 1 only "as long as the elements of each mini-batch are sampled from the same distribution" and if $`\epsilon`$ is neglected; their joint distribution can still change during training.

**Training vs inference (§3.1; Algorithm 2).** During training the normalization uses the mini-batch. At inference, "we want the output to depend only on the input, deterministically," so BN uses **population** statistics instead of mini-batch ones:

```math
\widehat{x} = \frac{x - \mathrm{E}[x]}{\sqrt{\mathrm{Var}[x] + \epsilon}}
```

using the mean of the mini-batch means, $`\mathrm{E}[x] = \mathrm{E}_{\mathcal{B}}[\mu_{\mathcal{B}}]`$, and the **unbiased variance estimate** $`\mathrm{Var}[x] = \frac{m}{m-1}\,\mathrm{E}_{\mathcal{B}}[\sigma_{\mathcal{B}}^{2}]`$ "where the expectation is over training mini-batches of size $`m`$ and $`\sigma_{\mathcal{B}}^{2}`$ are their sample variances." Because the mean and variance are then **fixed**, inference-time BN "is simply a linear transform applied to each activation" and "may further be composed with the scaling by $`\gamma`$ and shift by $`\beta`$, to yield a single linear transform that replaces" the BN transform. The paper mentions moving averages for another purpose: with them "we can track the accuracy of a model as it trains." Algorithm 2 lays out the full procedure: add the BN transform to the chosen activations, train, then freeze the population statistics for the inference network.

**Convolutional Batch Normalization (§3.2).** BN is added "immediately before the nonlinearity," normalizing $`x = Wu+b`$ rather than the layer input $`u`$, which is likely the output of another nonlinearity, so that fixing its mean and variance "would not eliminate the covariate shift". The bias $`b`$ "can be ignored since its effect will be canceled by the subsequent mean subtraction (the role of the bias is subsumed by $`\beta`$ in Alg. 1)," so $`z = g(Wu+b)`$ becomes $`z = g(\mathrm{BN}(Wu))`$. For convolutional layers, "to obey the convolutional property ... different elements of the same feature map, at different locations, are normalized in the same way": all activations of a feature map across a mini-batch *and all spatial locations* are jointly normalized, so for a mini-batch of size $`m`$ and feature maps of size $`p \times q`$ the **effective mini-batch size is $`m' = |\mathcal{B}| = m \cdot pq`$**, and a **single pair $`\gamma^{(k)}, \beta^{(k)}`$ is learned per feature map** (rather than per activation).

**Why BN permits higher learning rates (§3.3).** Large learning rates can scale up parameters and amplify gradients; BN makes backprop "unaffected by the scale of its parameters." For a scalar $`a`$, $`\mathrm{BN}(Wu) = \mathrm{BN}((aW)u)`$, and:

```math
\frac{\partial \mathrm{BN}((aW)u)}{\partial u} = \frac{\partial \mathrm{BN}(Wu)}{\partial u}, \qquad \frac{\partial \mathrm{BN}((aW)u)}{\partial (aW)} = \frac{1}{a}\cdot\frac{\partial \mathrm{BN}(Wu)}{\partial W}
```

so "larger weights lead to *smaller* gradients, and Batch Normalization will stabilize the parameter growth." The authors further *conjecture* BN may make layer Jacobians "have singular values close to 1," which is known to benefit training (Saxe et al., 2013) — explicitly a conjecture, argued for the simplified case of Gaussian, uncorrelated values and a linear transformation. They add that the "precise effect of Batch Normalization on gradient propagation remains an area of further study."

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
- *BN-x5* — Inception + BN + the §4.2.1 modifications, initial learning rate increased ×5 to **0.0075** ("The same learning rate increase with original Inception caused the model parameters to reach machine infinity").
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

**Figure 4 — Batch-Normalized Inception vs prior state of the art on the 50000-image validation set** (verbatim; bold = the headline result). Unlike Figure 3, which gives accuracy, it gives errors; the top-5 error is the share of images whose correct label is not among the model's five best guesses (general background):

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

**Appendix — the Inception variant used (Figure 5).** The notable changes "compared to the GoogLeNet model include": the $`5\times5`$ convolutional layers "are replaced by two consecutive $`3\times3`$ convolutional layers" — this "increases the maximum depth of the network by 9 weight layers. Also it increases the number of parameters by 25% and the computational cost is increased by about 30%"; "the number $`28\times28`$ inception modules is increased from 2 to 3"; "inside the modules, sometimes average, sometimes maximum-pooling is employed"; "there are no across the board pooling layers between any two Inception modules, but stride-2 convolution/pooling layers are employed before the filter concatenation in the modules 3c, 4e"; and "our model employed separable convolution with depth multiplier 8 on the first convolutional layer." Figure 5 gives the full layer-by-layer architecture table (not transcribed here, as it is a large table).

## Figures
> Figure images extracted **2026-06-07** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-batchnorm-2015/manifest.json`. Both embedded images were **visually verified** against their captions and against the page-by-page PDF render at ingest. `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source. The paper's **Figure 3** and **Figure 4** are *tables* presented with figure captions and are transcribed as markdown in `## Results` (Docling detected them as tables, not images); **Figure 5** (the Inception architecture table) is summarized in `## Results` → appendix.

- **Figure 1 — internal covariate shift on MNIST.** (a) "The test accuracy of the MNIST network trained with and without Batch Normalization, vs. the number of training steps. Batch Normalization helps the network train faster and achieve higher accuracy." (b, c) "The evolution of input distributions to a typical sigmoid, over the course of training, shown as {15, 50, 85}th percentiles. Batch Normalization makes the distribution more stable and reduces the internal covariate shift." Panel (b) "Without BN" shows the percentile lines swinging early in training and then drifting; panel (c) "With BN" shows them much more stable.
  ![Figure 1 — MNIST test accuracy and sigmoid-input percentile evolution, with vs without BN](../figures/src-batchnorm-2015/fig-01-page-6.png)
  *Source: Ioffe and Szegedy (2015), "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — convergence speed on ImageNet.** "Single crop validation accuracy of Inception and its batch-normalized variants, vs. the number of training steps." The curves show BN-Baseline, BN-x5 and BN-x30 reaching Inception's 72.2% in far fewer steps; BN-x5-Sigmoid stays below it (maximum 69.8%). The diamond markers denote "Steps to match Inception."
  ![Figure 2 — Inception vs batch-normalized variants: validation accuracy vs training steps](../figures/src-batchnorm-2015/fig-02-page-7.png)
  *Source: Ioffe and Szegedy (2015), "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Normalization recast as a built-in, differentiable layer driven by mini-batch statistics, with a learned scale and shift.** Earlier work knew that whitening a network's *inputs* speeds training, and some had also whitened activations inside the network (§2); BN's contributions are to (1) build the normalization into the network at each chosen layer, (2) do it cheaply by normalizing each feature **independently** using the **mini-batch mean and variance** rather than full-data joint whitening, (3) make the normalization **part of the model and the gradient** (so the optimizer cannot fight it, unlike the naive "normalize outside the step" approach that blows up), and (4) restore representational power with a **learned per-feature $`\gamma`$ (scale) and $`\beta`$ (shift)** so the layer can still pass its inputs on unchanged (the identity). The downstream effects — much higher usable learning rates, less need for careful initialization, an inherent regularizing effect that lets Dropout be removed or reduced in strength, and even trainability of saturating (sigmoid) nonlinearities — are what made BN a near-universal component. *(That last clause is post-2015 reception, not a claim of the source — see "Why it mattered".)* Headline results: BN with the training changes of §4.2.1 needed **14× fewer steps** to match an Inception baseline on ImageNet, and an ensemble of six networks with **4.9% top-5 validation error** that beat the prior best.

## Lineage

**Grew out of**

- LeCun, 1998, Efficient backprop (`lecun1998backprop`; idea; no page here). For: Batch Normalization. Kept: Inputs of a network are given zero mean and unit variance, because training then converges faster. Changed: The normalization is moved from the network input to the inputs of layers inside the network, uses the statistics of each mini-batch, and gets a learned scale and shift. “It has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened” (PDF p. 2)
- Wiesler, 2011, A convergence analysis of log-linear training (`wiesler2011loglinear`; idea; no page here). For: Batch Normalization. Kept: Training converges faster if the inputs are whitened. Changed: The same whitening is wanted for the inputs of each layer and is then simplified to a normalization per feature and mini-batch. “It has been long known (LeCun et al., 1998b; Wiesler & Ney, 2011) that the network training converges faster if its inputs are whitened” (PDF p. 2)

**Line of research**

- Batch Normalization: earlier ways of whitening the activations inside a network, which change the network itself or the optimization (Wiesler et al., 2014; Raiko et al., 2012; Povey et al., 2014; Desjardins & Kavukcuoglu), named together as the approach whose fault the paper corrects: the training steps can work against the normalization.

## Connections

- [src-googlenet-2014](src-googlenet-2014.md) (uses) GoogLeNet: The authors adapt GoogLeNet’s Inception network by replacing a set of convolutional layers with pairs that use smaller filters. They then add Batch Normalization before each nonlinear step and compare the versions with and without it.
- [src-alexnet-2012](src-alexnet-2012.md) (contrasts-with) AlexNet: AlexNet rescales a filter’s response using other filters’ responses at the same location. Batch Normalization uses each group of training examples, and its authors found they could leave out local response normalization.
- [dropout](../concepts/dropout.md) (contrasts-with) Dropout: Batch Normalization also counters overfitting, although it was made to speed up training. The authors find that dropout, typically used against overfitting, can then be removed or weakened.
- internal-covariate-shift (introduces) Internal covariate shift: This paper gives the name and the definition: the inputs of each layer keep changing their distribution during training because the parameters of the layers before it change.
- [normalization](../concepts/normalization.md) (applies) Normalisation: The method makes normalization part of the network. It uses the average and spread within each group of training examples to standardize inputs, then adjusts their scale and shifts their values.
- [src-transformer-2017](src-transformer-2017.md) (related) Transformer: Both make normalization part of the network. Batch Normalization normalizes layer inputs using each small group of training examples, while the Transformer applies layer normalization after connections that carry information around parts of the network.
- [convolution](../concepts/convolution.md) (related) Convolution: Batch normalization, which rescales values inside a network, has a special form for convolutional layers. All positions of the same feature map, the output of one filter, are rescaled in the same way, in keeping with how convolution works.
- sigmoid (related) Sigmoid: Sigmoid units pass back almost no learning signal when their inputs are far from zero. In the authors’ tests, Inception with sigmoids performed at chance without Batch Normalization and learned successfully with it.
- weight-initialization (related) Weight initialization: Batch Normalization makes it easier to choose starting values because the adjustments made during training depend less on how large those values are.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that takes something from this work into its own.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that takes something from this work into its own.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that takes something from this work into its own.
- [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md) (later-work) Deep learning for diabetic retinopathy: A later paper that takes something from this work into its own.
- [src-efficientnet-2019](src-efficientnet-2019.md) (later-work) EfficientNet: A later paper that takes something from this work into its own.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that takes something from this work into its own.
- [src-moco-2019](src-moco-2019.md) (later-work) MoCo: A later paper that takes something from this work into its own.
- [src-resnet-2015](src-resnet-2015.md) (later-work) ResNet: A later paper that takes something from this work into its own.
- [src-simclr-2020](src-simclr-2020.md) (later-work) SimCLR: A later paper that takes something from this work into its own.
- [src-simsiam-2021](src-simsiam-2021.md) (later-work) SimSiam: A later paper that takes something from this work into its own.
- [src-stylegan-2019](src-stylegan-2019.md) (later-work) StyleGAN: A later paper that mentions this work.

## Common confusions
- **Batch Normalization is a *technique / layer*, not a network architecture.** This is why the frontmatter `architecture_family` is `other` rather than `cnn`: BN is demonstrated on *both* a fully-connected MLP (the MNIST experiment, §4.1) and a CNN (the Inception variant, §4.2), and the paper frames it as general — it names recurrent neural networks as future work. Classifying it as `cnn` would over-narrow the paper's scope.
- **Internal covariate shift ≠ (external) covariate shift.** *Covariate shift* (Shimodaira, 2000) is a mismatch between the input distributions of two settings (e.g. train vs test). *Internal* covariate shift is the paper's extension to *inside* a network: the input distribution of a layer drifting across training iterations because the layers below it change. (Whether reducing ICS is actually *why* BN helps is itself contested post-2015 — see Open Questions.)
- **Training-time BN ≠ inference-time BN.** Training uses the **mini-batch** mean/variance (so a given example's output depends on its batch-mates, i.e. it is stochastic). Inference uses **fixed population** statistics (the averaged mini-batch means and the unbiased variance estimate with its factor $`\frac{m}{m-1}`$), which makes the output deterministic. Using batch statistics at inference is a classic programming mistake (this page's remark, not the paper's).
- **Batch Normalization ≠ Local Response Normalization (LRN).** [AlexNet](src-alexnet-2012.md)'s LRN normalizes across nearby *channels* at one location, has no learned parameters and no batch statistics; BN normalizes across the *batch* (and spatial locations, for conv) with learned $`\gamma,\beta`$. The BN paper drops LRN without explaining it under that name, and it does not name AlexNet, so the details of LRN given here come from outside the paper. Its §2 does, however, reject a kind of normalization that fits this description (the link to LRN is this page's remark, not the paper's): some earlier approaches use statistics "computed over a single training example, or, in the case of image networks, over different feature maps at a given location", which "changes the representation ability of a network by discarding the absolute scale of activations".
- **Batch Normalization ≠ the standardization layer of Gülçehre & Bengio (2013).** The paper itself notes that its method "bears similarity to" that layer, "though the two methods stem from very different goals, and perform different tasks": Batch Normalization aims at a stable distribution of activation values throughout training and is applied before the nonlinearity, while the standardization layer is applied to the output of the nonlinearity (§5).
- **Batch Norm ≠ Layer/Instance/Group Norm.** BN normalizes each feature across the batch (and conv locations), so it depends on batch size; the later LayerNorm (used in the [Transformer](src-transformer-2017.md)) normalizes across features *within one example*, independent of the batch. (Post-publication context, flagged as such.)
- **He et al. (2015) here is the PReLU paper, not ResNet.** The ensemble BN overtakes (top-5 4.94%) is "He et al., 2015 — Delving Deep into Rectifiers" (arXiv:1502.01852), a *different* paper from [ResNet](src-resnet-2015.md) (He et al., arXiv:1512.03385, Dec 2015). Same first author, but different works: both were first posted on arXiv in 2015 (February and December), and ResNet was published at CVPR in 2016.
- **The "14× fewer steps" and the "4.9% top-5" (validation error) are two different results.** The 14× speedup, counted in training steps and not in computing time, is BN-x5 reaching Inception's 72.2%. BN-x5 is BN plus a five times higher learning rate and the other training changes of §4.2.1; BN alone (BN-Baseline) needed less than half the steps, not 1/14. By contrast, the 4.9% top-5 is the **6-network ensemble**. Do not conflate single-network speedup with ensemble accuracy.
- **$`\epsilon`$ is for numerical stability, not a tunable regularizer** — the paper calls it "a constant added to the mini-batch variance for numerical stability" (§3).

## Glossary terms
- **Internal covariate shift** — "the change in the distribution of network activations due to the change in network parameters during training" (§2); the phenomenon BN targets.
- **Batch Normalizing Transform ($`\mathrm{BN}_{\gamma,\beta}`$)** — the per-activation operation: subtract the mini-batch mean, divide by $`\sqrt{\sigma_{\mathcal{B}}^2+\epsilon}`$, then scale by $`\gamma`$ and shift by $`\beta`$ (Algorithm 1).
- **Mini-batch mean / variance ($`\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2`$)** — statistics computed over the current mini-batch and used to normalize during training.
- **$`\gamma`$ (scale) / $`\beta`$ (shift)** — the two learned per-feature parameters that restore representational power (and can recover the identity transform).
- **Population statistics / unbiased variance** — the fixed inference-time mean $`\mathrm{E}_{\mathcal{B}}[\mu_{\mathcal{B}}]`$ and variance $`\frac{m}{m-1}\mathrm{E}_{\mathcal{B}}[\sigma_{\mathcal{B}}^2]`$ used in place of mini-batch statistics.
- **Effective mini-batch size ($`m' = m\cdot pq`$)** — for convolutional BN, the count of normalized values per feature map (mini-batch size × spatial locations).
- **Local Response Normalization (LRN)** — the earlier normalization across channels (AlexNet), which the authors found unnecessary once BN is used.
- **Saturating nonlinearity** — an activation like sigmoid/tanh whose gradient vanishes for inputs far from zero; BN makes it less likely that training gets stuck in that range, so that networks with such nonlinearities can be trained.

## Quotes
> Our method draws its strength from making normalization a part of the model architecture and performing the normalization *for each training mini-batch*. *(Abstract, p.1)*

> We refer to the change in the distributions of internal nodes of a deep network, in the course of training, as *Internal Covariate Shift*. *(§1 Introduction, p.2)*

> Batch Normalization allows us to use much higher learning rates and be less careful about initialization. It also acts as a regularizer, in some cases eliminating the need for Dropout. *(Abstract, p.1)*

> Applied to a state-of-the-art image classification model, Batch Normalization achieves the same accuracy with 14 times fewer training steps, and beats the original model by a significant margin. *(Abstract, p.1)*

> Using an ensemble of batch-normalized networks, we improve upon the best published result on ImageNet classification: reaching 4.9% top-5 validation error (and 4.8% test error), exceeding the accuracy of human raters. *(Abstract, p.1)*

## Open Questions
- **Is "internal covariate shift" really the mechanism?** The paper asserts BN works by reducing ICS, but later work (e.g. Santurkar et al., 2018, "How Does Batch Normalization Help Optimization?") argued that stable input distributions have little to do with the benefit, which they put down to a *smoother loss landscape*. This debate is post-2015 (out of source) and belongs on a future internal-covariate-shift concept page.
- **What the authors left for later (§5).** They name recurrent networks, where vanishing or exploding gradients "may be especially severe", and domain adaptation: whether a network with BN copes more easily with new data, "perhaps with just a recomputation of the population means and variances".
- **Batch-size dependence.** BN's statistics degrade for very small mini-batches, which later motivated batch-independent norms (Layer/Group Norm). The paper requires only a mini-batch size $`m > 1`$ (§3.1) and does not study this regime; when did it become a practical concern, and how do the alternatives compare?
- **Numerical defaults left implicit.** The paper gives neither a value for $`\epsilon`$ nor the weighting of its moving averages; what conventions became standard downstream? (Placement, by contrast, the paper *does* specify — BN goes immediately before the nonlinearity (§3.2, §4.2); it was the before-vs-after-*activation* choice that was debated downstream.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-batchnorm-2015-reverify.md`). All numbers (Figs 3–4 tables, all hyperparameters, Algorithm 1 + inference/scale-invariance formulas), figures, metadata, and prose re-verified clean. 1 quote-locator fix: the `## Quotes` "We refer to … *Internal Covariate Shift*" entry was attributed to §2 but is in §1 Introduction (visually confirmed on PDF p.2 — the sentence sits in the left column, end of §1; §2 opens with the distinct "We define Internal Covariate Shift as the change in the distribution of network activations…" which the Glossary already cites). One finder-proposed citation-order change ("Glorot & Bengio" → "Bengio & Glorot") was **declined**: the BN paper's in-text form is indeed "Bengio & Glorot, 2010", but the actual cited AISTATS-2010 paper is Glorot-first (Xavier Glorot, Yoshua Bengio), so the page's "Glorot & Bengio, 2010" is the bibliographically-correct order — matching the BN paper's likely-transposed in-text form would have introduced a citation error (academic-integrity). Status stays `ai-verified`; the four AI-audit fields preserved.
- [maintenance] 2026-06-22 — Added a reciprocal `led-to` backlink to [SimCLR](src-simclr-2020.md) (2nd-order reciprocity drain, `_meta/ingest-pipeline/reciprocity-2nd-order-handoff.md` drain 2/4). SimCLR already forward-links to this page — it *requires* a global BN variant (`src-simclr-2020.md` Prerequisites + Method "Global BN" + Connections) — but the reciprocal backlink here was missing. Added `[[src-simclr-2020|led-to]]` to `## Lineage` Led-to + `## Connections`, typed `led-to` (BN is the 2015 ancestor; SimCLR (2020) requires a *global* BN variant — statistics aggregated across all data-parallel devices — to prevent a per-device information-leakage shortcut in its contrastive task; SimCLR §Method also notes non-BN alternatives: cross-device shuffling as in MoCo, or LayerNorm as in CPC v2). Faithfulness note: the link is typed `led-to` to match the page's existing "later paper uses BN" entries (resnet / transformer / mobilenet), and the rationale preserves SimCLR's own "global variant required, with alternatives" framing — BN's necessity is not overstated. Navigational link only; no fact, number, equation, or citation native to this page changed. `last_updated` 2026-06-16 → 2026-06-22; status stays `ai-verified`, the five AI-audit fields preserved; drained via a full Gate 1+2+3 re-audit per the §6 editor-requeue duty (see the pending-verification queue + the re-audit reports).

</details>

