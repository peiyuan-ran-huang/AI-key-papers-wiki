---
title: "A style-based generator architecture for generative adversarial networks (StyleGAN)"
type: source
tags: [GAN, generative, AdaIN, style-transfer, disentanglement, FFHQ, image-generation]
created: 2026-06-17
last_updated: 2026-12-28
status: cross-verified
sources: [karras2019stylegan]
citation_key: karras2019stylegan
arxiv_id: "1812.04948"
year: 2019
category: generative
architecture_family: gan
paradigm: generative
key_innovation: "Redesigns the GAN generator with a non-linear mapping network (Z→W) plus per-layer style control via AdaIN and explicit per-pixel noise inputs, yielding unsupervised separation of high-level attributes from stochastic detail and a measurably more disentangled latent space — without changing the discriminator or loss."
lineage: [huang2017adain, karras2017progan, zhang2018lpips]
task: image-generation
venue: "CVPR 2019 (also arXiv:1812.04948)"
params_millions: 26.2
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# A style-based generator architecture for generative adversarial networks (2019)

## TL;DR
StyleGAN keeps the standard GAN training game but **redesigns only the generator**. Instead of feeding the latent code $`z`$ straight into the first layer, it (1) passes $`z`$ through an 8-layer **mapping network** $`f: \mathcal{Z}\to\mathcal{W}`$ to an intermediate latent space $`\mathcal{W}`$, (2) uses learned affine transforms of $`w`$ to set per-layer **styles** that modulate each convolution via **adaptive instance normalization (AdaIN)**, and (3) adds explicit **per-pixel Gaussian noise** at every layer. This architecture automatically and *without supervision* separates high-level attributes (pose, identity) from stochastic detail (freckles, exact hair placement), enables scale-specific **style mixing**, gives a more linear / disentangled latent space (quantified by two new metrics — **perceptual path length** and **linear separability**), improves FID, and ships a new high-quality face dataset, **FFHQ** (70,000 images at $`1024^2`$). The new ideas leave the discriminator and the loss untouched.

## 🎓 For the newcomer

- **Intuition** — A normal GAN generator is a stack of convolutions fed one latent vector at the bottom; that single vector has to carry *everything* about the image. It must also follow the probability density of the training data, and the authors argue that this leads to some degree of unavoidable entanglement of the factors of variation. StyleGAN's trick is to stop injecting the latent at the bottom and instead let it **steer every layer as a "style."** The image is grown from a fixed learned constant; at each resolution a style (derived from the latent) re-scales and re-biases the feature maps, deciding "what this layer looks like." Coarse layers ($`4^2`$–$`8^2`$) set big things (pose, face shape); fine layers ($`64^2`$–$`1024^2`$) set small things (colour, micro-texture). Separately, a stream of random **noise** is added at each layer to paint in details that *should* be random (individual hairs, pores) so the styles don't have to waste capacity inventing pseudo-randomness. The result: you can change one scale and largely leave the others as they were, and the intermediate latent space becomes more linear and less entangled. *(Two words used throughout: a **latent code** is a list of random numbers drawn for each new image; a latent space is **disentangled** when, ideally, each factor of variation, such as pose, has a linear subspace of its own. The paper notes that definitions vary.)*

- **Prerequisites** — [the GAN framework](src-gan-2014.md) (StyleGAN changes only the generator inside the same adversarial game), convolutional networks, and feature-map normalization — contrast with [batch normalization](src-batchnorm-2015.md) (AdaIN is an *instance*-normalization variant: it takes the mean and standard deviation from one feature map of one image, not of a whole mini-batch, and the new scale and bias come from a style). Helpful but not essential, and not yet pages in this vault: **Progressive GAN** (Karras et al. 2017, the paper's own baseline, configuration A), **adaptive instance normalization** for style transfer (Huang & Belongie 2017), and the **Fréchet Inception Distance (FID)**, an image-quality metric that compares a set of generated images with a set of real ones.

- **Analogy (epidemiology / biostatistics — illustration, not an identity)** — The clean split between **style** (global, coherent: pose, identity) and **noise** (inconsequential, per-pixel: freckles, stray hairs) maps onto the **between-subject vs residual (within-subject) variation of a mixed model**. The styles act like the *between-subject* part, which sets one subject's coherent identity; the per-pixel noise channel acts like the *residual* (unstructured, within-subject) term, which absorbs stochastic variation without changing who the subject is. Just as a mixed model would be mis-specified if a stable difference between subjects were left in the residual term, StyleGAN observes that if the network tried to control pose *with the noise*, the discriminator would penalize the spatial inconsistency — so the network learns to route global structure through styles and randomness through noise, unsupervised. A second, smaller analogy: the **truncation trick** (sampling $`w`$ closer to the mean $`\bar w`$) is loosely like **shrinkage toward the mean**: every $`w`$ is pulled toward the average by the same factor, which gives up some sample *diversity* for higher average *quality*. *(Both are intuition aids; the GAN objective is not a mixed-model likelihood and truncation is not a formal shrinkage estimator.)*

- **Why it mattered** — StyleGAN became *the* reference architecture for photorealistic, controllable image synthesis *(post-publication context, not in this source)*. It showed that careful **generator** redesign — borrowing from style-transfer literature — buys you not just better numbers but **interpretable, scale-separated control** and a more disentangled latent space, all for free with respect to the GAN loss. It also gave the community two new disentanglement metrics and FFHQ, which became a widely used face benchmark *(post-publication context, not in this source)*. It seeded a whole line (StyleGAN2, StyleGAN3, and latent-editing research) *(post-publication context, not in this source)*.

## Background

By 2018 GANs ([Goodfellow et al. 2014](src-gan-2014.md)) produced rapidly improving image quality, but their generators were **black boxes**: the origin of stochastic features was poorly understood, the latent space's properties were unclear, and the commonly-shown latent interpolations gave no *quantitative* way to compare generators. Much of the architecture work had focused on the **discriminator** (multiple discriminators, multiresolution discrimination, self-attention), while work on the generator side had mostly focused on the **input latent distribution** (Gaussian mixtures, clustering, convexity); a few had fed parts of the latent to multiple generator layers. In parallel work, Chen et al. "self modulate" a generator with AdaIN similarly to StyleGAN but without an intermediate latent space or noise inputs.

StyleGAN's premise: the requirement that the input latent space $`\mathcal{Z}`$ follow the **probability density of the training data** forces some unavoidable *entanglement* with typical data sets and input distributions (Figure 6) — if a combination of factors (e.g. long-haired males) is missing in the data, the mapping from $`\mathcal{Z}`$ to image features must curve so that it is not sampled. An intermediate latent space $`\mathcal{W}`$, produced by a learned mapping $`f(z)`$, is **free of that constraint**, and the mapping can be adapted to "unwarp" $`\mathcal{W}`$ so that the factors become more linear; the authors posit that training pushes the generator to do so, and test it with their two metrics. Motivated by **style-transfer** literature, the authors re-design the generator to expose this $`\mathcal{W}`$ space and to control synthesis through per-layer styles. They explicitly **do not** modify the discriminator or loss function, so the work is orthogonal to debates about GAN losses and regularization.

## Method

**Mapping network.** Given $`z`$ in the input latent space $`\mathcal{Z}`$, a non-linear mapping $`f: \mathcal{Z}\to\mathcal{W}`$ produces $`w\in\mathcal{W}`$. Both spaces are **512-dimensional**, and $`f`$ is an **8-layer MLP**. Learned affine transformations ("**A**" in Figure 1) then specialize $`w`$ to **styles** $`y=(y_s, y_b)`$ that control AdaIN after each convolution of the synthesis network.

**AdaIN (Eq. 1).** The adaptive instance normalization operation is

```math
\text{AdaIN}(x_i, y) = y_{s,i}\,\frac{x_i - \mu(x_i)}{\sigma(x_i)} + y_{b,i},
```

where each feature map $`x_i`$ is normalized **separately** (to zero mean, unit variance) and then scaled and biased by the corresponding scalar style components. The dimensionality of $`y`$ is therefore **twice the number of feature maps** on that layer. Because the normalization erases the old per-channel statistics, **each style controls exactly one convolution before being overridden by the next AdaIN** — this is what *localizes* a style's effect to one scale.

**Synthesis network.** The synthesis network $`g`$ **omits the traditional input layer** and starts from a **learned constant $`4\times4\times512`$ tensor**. It has **18 layers — two for each resolution from $`4^2`$ to $`1024^2`$** (nine resolutions). The output of the last layer is converted to RGB by a separate $`1\times1`$ convolution. Total trainable parameters: **26.2M** (vs **23.1M** in the traditional generator baseline).

**Noise inputs.** To supply stochastic detail directly, single-channel images of **uncorrelated Gaussian noise** are fed to each layer; the noise image is broadcast to all feature maps via **learned per-feature scaling factors** ("**B**" in Figure 1) and added to the convolution output **before the nonlinearity**. Noise affects only stochastic aspects (hair, silhouettes, parts of the background, eye reflections); global aspects (identity, pose) are unaffected (Figures 4–5). The authors hypothesize the effect stays localized because a fresh set of noise is available at every layer, removing any incentive to synthesize randomness from earlier activations.

**Style mixing and mixing regularization.** During training, a chosen fraction of images are generated from **two latent codes** $`z_1, z_2`$ (→ $`w_1, w_2`$): $`w_1`$ controls styles before a randomly chosen crossover point in the synthesis network, $`w_2`$ after. This **decorrelates adjacent styles**, preventing the network from assuming neighboring styles are correlated. At test time, copying a *subset* of styles from a second source produces scale-specific transfer (Figure 3): **coarse** styles ($`4^2`$–$`8^2`$) carry pose / general hair / face shape / glasses; **middle** ($`16^2`$–$`32^2`$) carry smaller facial features, hairstyle, eyes open/closed; **fine** ($`64^2`$–$`1024^2`$) carry mainly colour scheme and microstructure.

**Truncation trick in $`\mathcal{W}`$ (Appendix B).** Areas of low density in the training data are poorly represented and so likely to be difficult for the generator to learn. Drawing latent vectors from a shrunk sampling space tends to improve average image quality, although some variation is lost. The center of mass is $`\bar w = \mathbb{E}_{z\sim P(z)}[f(z)]`$ (an "average face"); a given $`w`$ is scaled as $`w' = \bar w + \psi(w - \bar w)`$ with $`\psi<1`$. Truncation in $`\mathcal{W}`$ "seems to work reliably even without changes to the loss function", and can be applied **selectively to low resolutions only** so high-resolution detail is unaffected. **All FIDs in the paper are computed *without* truncation**; it is used only for illustrative images (Figures 2 and 10–12 use $`\psi=0.7`$ for $`4^2`$–$`32^2`$; Figure 8 shows the effect of $`\psi`$ itself).

**Disentanglement metrics (Section 4).** Because the recently proposed disentanglement metrics need an encoder, which the paper's baseline GAN lacks (one could be added, but the authors wanted to avoid that), the authors introduce two encoder-free metrics:
- **Perceptual path length** — measures how much the image changes under small latent-space steps; a less-curved (more linear) latent space gives perceptually smoother transitions. Using a VGG16-based perceptual image distance $`d`$ (Zhang et al. 2018), with subdivision $`\epsilon = 10^{-4}`$, the average path lengths are (Eqs. 2–3)

```math
l_{\mathcal{Z}} = \mathbb{E}\!\left[\tfrac{1}{\epsilon^2}\, d\big(G(\text{slerp}(z_1,z_2;t)),\, G(\text{slerp}(z_1,z_2;t+\epsilon))\big)\right],\qquad l_{\mathcal{W}} = \mathbb{E}\!\left[\tfrac{1}{\epsilon^2}\, d\big(g(\text{lerp}(f(z_1),f(z_2);t)),\, g(\text{lerp}(f(z_1),f(z_2);t+\epsilon))\big)\right],
```

where $`z_1,z_2\sim P(z)`$, $`t\sim U(0,1)`$, and $`G`$ is the whole generator ($`G = g\circ f`$ for style-based networks). Interpolation uses **slerp** (spherical) in the normalized space $`\mathcal{Z}`$ and **lerp** (linear) in the un-normalized $`\mathcal{W}`$; images are cropped to the face; the expectation uses **100,000 samples**.

- **Linear separability** — trains auxiliary classifiers for **40 binary CelebA attributes** (same architecture as the discriminator, except that minibatch standard deviation is disabled; trained on CelebA-HQ), generates **200,000** images, keeps the **100,000** most-confidently-classified, fits a **linear SVM** per attribute on the latent point ($`z`$ for traditional, $`w`$ for style-based), and computes the conditional entropy $`H(Y\mid X)`$, where $`X`$ is the class that the SVM predicts and $`Y`$ the class that the pre-trained classifier gives. The final score is $`\exp\!\big(\sum_i H(Y_i\mid X_i)\big)`$ over the 40 attributes (lower = more separable / linear).

**Training (Appendix C).** Built on the official Progressive GAN (Karras et al. 2017) implementation. CelebA-HQ uses the **WGAN-GP** loss; FFHQ uses WGAN-GP for config A and the **non-saturating loss with $`R_1`$ regularization** ($`\gamma=10`$) for configs B–F. Config B also replaces nearest-neighbour up/downsampling by bilinear sampling in both networks, so in the discriminator too. With $`R_1`$, FID kept decreasing for longer, so training was **increased from 12M to 25M images**. Other details: leaky ReLU ($`\alpha=0.2`$), equalized learning rate, the mapping network's learning rate reduced by **two orders of magnitude** ($`\lambda' = 0.01\cdot\lambda`$, because a deeper mapping network tends to make training unstable at high learning rates), weights $`\sim\mathcal{N}(0,1)`$, the constant input initialized to one, biases/noise scales initialized to zero (except the $`y_s`$ biases, initialized to one), progressive growing starting from $`8^2`$ (not $`4^2`$). The networks use **no** batch normalization, spectral normalization, attention, dropout, or pixelwise feature-vector normalization. Training took **~1 week on an NVIDIA DGX-1 with 8 Tesla V100 GPUs**.

## Results

**Configurations A–F and FID (Table 1).** FID (lower is better), computed from 50,000 images drawn from the training set, lowest distance over training:

| Config | Description | CelebA-HQ | FFHQ |
|---|---|---|---|
| **A** | Baseline Progressive GAN [Karras et al. 2017] | 7.79 | 8.04 |
| **B** | + Tuning (incl. bilinear up/down) | 6.11 | 5.25 |
| **C** | + Add mapping and styles | 5.34 | 4.85 |
| **D** | + Remove traditional input | 5.07 | 4.88 |
| **E** | + Add noise inputs | 5.06 | 4.42 |
| **F** | + Mixing regularization | 5.17 | 4.40 |

The full style-based design improves FID substantially over the tuned traditional baseline; the paper reports that the style-based generator (E) improves FID over the traditional generator (B) by **"almost 20%."** *(Calibration note, faithful to the table: on FFHQ the best config is F (4.40); on CelebA-HQ the best is E (5.06) — mixing regularization (F) slightly **raises** CelebA-HQ FID to 5.17. What the paper says for it is that it "decorrelates neighboring styles and enables more fine-grained control over the generated imagery"; on path length and separability F is worse than E, Table 3.)*

**Mixing regularization vs test-time latent mixing (Table 2).** FIDs in FFHQ when stress-testing trained networks by randomizing 1–4 latents and their crossover points (lower is better). Rows are the fraction of training images that used mixing regularization:

| Mixing regularization | 1 latent | 2 | 3 | 4 |
|---|---|---|---|---|
| 0% (config E) | 4.42 | 8.22 | 12.88 | 17.41 |
| 50% | 4.41 | 6.10 | 8.71 | 11.61 |
| 90% (config F) | 4.40 | 5.11 | 6.88 | 9.03 |
| 100% | 4.83 | 5.17 | 6.63 | 8.40 |

Without mixing regularization (0%), FID degrades sharply as more latents are mixed at test time (4.42 → 17.41); higher regularization fractions are far more tolerant (90%: 4.40 → 9.03), confirming that mixing regularization improves robustness to multi-latent mixing.

**Path length & separability (Table 3, FFHQ, lower is better).** Measured in $`\mathcal{Z}`$ for the traditional network, in $`\mathcal{W}`$ for style-based ones:

| Method | Path length (full) | Path length (end) | Separability |
|---|---|---|---|
| B — Traditional generator ($`\mathcal{Z}`$) | 412.0 | 415.3 | 10.78 |
| D — Style-based generator ($`\mathcal{W}`$) | 446.2 | 376.6 | 3.61 |
| E — + Add noise inputs ($`\mathcal{W}`$) | 200.5 | 160.6 | 3.54 |
| + Mixing 50% ($`\mathcal{W}`$) | 231.5 | 182.1 | 3.51 |
| F — + Mixing 90% ($`\mathcal{W}`$) | 234.0 | 195.9 | 3.79 |

Once noise inputs are added (config E onward) $`\mathcal{W}`$ is substantially shorter in **full-path** length than $`\mathcal{Z}`$ — the paper's own scoping, "substantially shorter for our style-based generator **with noise inputs**", and it matters: on config D, which has no noise, the full-path length is 446.2 against $`\mathcal{Z}`$'s 412.0, i.e. *longer*. Every style-based configuration is far more separable than $`\mathcal{Z}`$ (10.78 → 3.51–3.79), indicating a more linear, less entangled representation. The authors note that making the network resistant to style mixing appears to **distort $`\mathcal{W}`$ somewhat** (path length and separability are worse for F than for E). *(Why two path-length columns: the paper cautions the **full-path** metric is "slightly biased in favor of the input latent space $`\mathcal{Z}`$" — a disentangled $`\mathcal{W}`$ may contain off-manifold regions the generator reconstructs badly even between mapped points, whereas $`\mathcal{Z}`$ has no such regions by definition; restricting to path **endpoints** ($`t\in\{0,1\}`$) shrinks $`l_{\mathcal{W}}`$ while leaving $`l_{\mathcal{Z}}`$ unaffected — what the "end" columns show. So $`\mathcal{W}`$'s linearity advantage is, if anything, understated by the full-path numbers.)*

**Effect of mapping-network depth (Table 4, FFHQ).** The number in the method name is the mapping-network depth:

| Method | FID | Path length (full) | Path length (end) | Separability |
|---|---|---|---|---|
| B — Traditional, depth 0 ($`\mathcal{Z}`$) | 5.25 | 412.0 | 415.3 | 10.78 |
| Traditional, depth 8 ($`\mathcal{Z}`$) | 4.87 | 896.2 | 902.0 | 170.29 |
| Traditional, depth 8 ($`\mathcal{W}`$) | 4.87 | 324.5 | 212.2 | 6.52 |
| Style-based, depth 0 ($`\mathcal{Z}`$) | 5.06 | 283.5 | 285.5 | 9.88 |
| Style-based, depth 1 ($`\mathcal{W}`$) | 4.60 | 219.9 | 209.4 | 6.81 |
| Style-based, depth 2 ($`\mathcal{W}`$) | 4.43 | 217.8 | 199.9 | 6.25 |
| F — Style-based, depth 8 ($`\mathcal{W}`$) | 4.40 | 234.0 | 195.9 | 3.79 |

FID, separability, and path length all benefit from a mapping network, for **both** architectures, and deeper mapping networks generally perform better. Strikingly, adding a depth-8 mapping network to a *traditional* generator measured in $`\mathcal{Z}`$ makes separability **much worse** (10.78 → 170.29) while it improves in $`\mathcal{W}`$ (→ 6.52) and FID improves — illustrating that the input latent space $`\mathcal{Z}`$ can be arbitrarily entangled.

**FFHQ dataset (Appendix A).** A new dataset of **70,000 high-quality images at $`1024^2`$**, crawled from Flickr (permissive licences only; "thus inheriting all the biases of that website"), automatically aligned and cropped, with Mechanical Turk used to prune statues/paintings/photos-of-photos. The paper says that it has "vastly more variation" than CelebA-HQ in age, ethnicity and image background, and much better coverage of accessories such as eyeglasses and hats.

**Other datasets (Appendix E), config F FID for 50K images:** LSUN **BEDROOM** 2.65 ($`256^2`$, trained 70M images), **CARS** 3.27 ($`512\times384`$, 46M images), **CATS** 8.53 ($`256^2`$, 70M images). The authors suspect that the BEDROOM results are starting to approach the limits of the training data: in many generated images the worst flaws are severe compression artifacts inherited from the low-quality training data. CARS has much higher-quality training data, and CATS remains difficult because poses, zoom levels and backgrounds vary so much. The noise mainly varies fabrics (BEDROOM), backgrounds and headlamps (CARS), and fur, background and paw positions (CATS); somewhat to the authors' surprise, the wheels of a car never seem to rotate with it.

## Figures

**Coverage: all 12 of the paper's figures (Figures 1–12) were captured.** Every capture below was visually inspected. One quirk, disclosed for fidelity: the page-5 capture for **Figure 4** carried no auto-extracted caption (manifest `fig_label: null`, `caption_quality: low-needs-review`) — its caption is supplied here from the source text and the image content was visually confirmed to be Figure 4. Docling also extracted the paper's 4 data tables, whose numbers are transcribed exactly in **Results** above, with row labels reworded and without the paper's bold type for the best values (the v0.1 manifest does not list tables). The images are taken from the paper and shown here to explain and discuss it: the authors' diagrams, plots and generated samples, and faces from the FFHQ data set, which, according to the paper, the authors collected from Flickr, taking only images under permissive licences.

**Figure 1 — traditional vs style-based generator architecture** (the paper's central diagram):

![Figure 1: traditional vs style-based generator architecture](../figures/src-stylegan-2019/fig-01-page-2.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 1, p.2.* **(a) Traditional**: latent $`z`$ → normalize → fed through the input layer of a feedforward conv stack (PixelNorm, Conv $`3\times3`$) growing $`4^2\to8^2\to\cdots`$. **(b) Style-based**: latent $`z`$ → normalize → **mapping network $`f`$** (8 FC layers) → $`w\in\mathcal{W}`$; the **synthesis network $`g`$** starts from a learned **Const $`4\times4\times512`$**, and at each layer a learned affine transform **A** turns $`w`$ into a style that drives **AdaIN**, while learned per-channel scalings **B** inject the **Noise** after the constant input and after each Conv $`3\times3`$.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 2 — uncurated FFHQ samples (config F):**

![Figure 2: uncurated FFHQ face samples](../figures/src-stylegan-2019/fig-02-page-3.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 2, p.3.* An uncurated set of generated faces from FFHQ, using the truncation trick ($`\psi=0.7`$ for $`4^2`$–$`32^2`$).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 3 — style mixing across scales** (the famous source-A × source-B grid):

![Figure 3: style-mixing grid, coarse/middle/fine styles copied from source B](../figures/src-stylegan-2019/fig-03-page-4.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 3, p.4.* Images generated by copying a subset of styles from **source B** (top row) onto **source A** (left column): **coarse** styles ($`4^2`$–$`8^2`$) bring pose / general hair / face shape / glasses from B; **middle** ($`16^2`$–$`32^2`$) bring smaller facial features, hairstyle, eyes open/closed; **fine** ($`64^2`$–$`1024^2`$) bring mainly colour and microstructure.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 4 — stochastic variation from noise:**

![Figure 4: stochastic variation — generated images, hair zoom-ins under different noise, std-dev maps](../figures/src-stylegan-2019/fig-04-page-5.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 4, p.5.* (a) Two generated images; (b) zoom-ins with different realizations of input noise — overall appearance is near-identical but individual hairs differ; (c) per-pixel standard deviation over 100 noise realizations, highlighting that hair, silhouettes, parts of background, and eye reflections vary while identity and pose do not. *(Caption supplied from source text; the extractor produced no caption for this capture.)*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 5 — effect of noise at different layers:**

![Figure 5: noise applied to all / none / fine / coarse layers](../figures/src-stylegan-2019/fig-05-page-5.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 5, p.5.* (a) Noise in all layers; (b) no noise (a featureless "painterly" look); (c) noise in fine layers only ($`64^2`$–$`1024^2`$); (d) noise in coarse layers only ($`4^2`$–$`32^2`$). Coarse noise causes large-scale hair curling and background features; fine noise brings out finer curls and skin pores. ("Coarse" is wider here than for the styles in Figure 3, where $`16^2`$–$`32^2`$ is called "middle".)
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 6 — why $`\mathcal{Z}`$ is entangled and $`\mathcal{W}`$ can "unwarp" it:**

![Figure 6: feature distribution vs mappings from Z and W](../figures/src-stylegan-2019/fig-06-page-6.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 6, p.6.* (a) A training set where a feature combination (e.g. long-haired males) is missing; (b) forcing the mapping from $`\mathcal{Z}`$ to features to **curve** so the forbidden combination is not sampled; (c) the learned mapping from $`\mathcal{Z}`$ to $`\mathcal{W}`$ is able to "undo" much of that warping.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 7 — FFHQ dataset variety:**

![Figure 7: FFHQ sample faces spanning age, ethnicity, viewpoint, lighting, background](../figures/src-stylegan-2019/fig-07-page-8.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 7, p.8.* A strip of FFHQ faces illustrating variety in age, ethnicity, viewpoint, lighting, and background.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 8 — the truncation trick as a function of $`\psi`$:**

![Figure 8: truncation effect across psi from 1 to -1](../figures/src-stylegan-2019/fig-08-page-8.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 8, p.8.* Faces at $`\psi = 1, 0.7, 0.5, 0, -0.5, -1`$. As $`\psi\to 0`$ all faces converge to the dataset's "mean" face; negative scaling yields the opposite "anti-face," with high-level attributes (viewpoint, glasses, age, colouring, hair length, often gender) often flipping.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 9 — FID and path length over training (configs B and F):**

![Figure 9: FID and perceptual path length curves over training](../figures/src-stylegan-2019/fig-09-page-9.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 9, p.9.* FID (left) and perceptual path length (right) vs number of training images for Traditional (B) and Style-based (F) on FFHQ; the dashed vertical line at **8.4M images** marks reaching full $`1024^2`$ resolution. With $`R_1`$ active, FID keeps slowly decreasing — motivating the 25M-image training length. The authors flag this as a **two-sided observation** (Appendix D): even after full resolution is reached, the *slowly rising path lengths* indicate that "the improvements in FID come at the cost of a more entangled representation" — a stated FID-vs-disentanglement training trade-off they leave open (whether it is unavoidable, or whether shorter path lengths could be encouraged without compromising FID convergence).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figures 10–12 — other datasets (config F):**

![Figure 10: LSUN BEDROOM samples](../figures/src-stylegan-2019/fig-10-page-10.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 10, p.10.* Uncurated LSUN BEDROOM samples at $`256^2`$ (FID 2.65 for 50K images). Figures 10–12 all use the truncation trick ($`\psi=0.7`$ for $`4^2`$–$`32^2`$); the FIDs are computed without it.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 11: LSUN CAR samples](../figures/src-stylegan-2019/fig-11-page-10.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 11, p.10.* LSUN CAR at $`512\times384`$ (FID 3.27).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 12: LSUN CAT samples](../figures/src-stylegan-2019/fig-12-page-11.png)

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 12, p.11.* LSUN CAT at $`256^2`$ (FID 8.53).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation

Redesign the **generator** (only) so the latent is injected as **per-layer styles** rather than at the input: a non-linear **mapping network** produces an intermediate latent space $`\mathcal{W}`$ that is free of the input distribution's constraints and learns to be more disentangled; **AdaIN** lets each style control exactly one convolution's statistics (localizing its effect to one scale); and explicit **per-pixel noise** supplies stochastic detail so styles needn't fake randomness. Together these give **unsupervised separation of high-level attributes from stochastic variation**, scale-specific **style mixing**, and a measurably more linear latent space — all without touching the discriminator or loss. The paper also contributes two encoder-free **disentanglement metrics** (perceptual path length, linear separability) and the **FFHQ** dataset.

## Lineage

**Grew out of**

- Huang, 2017, Arbitrary style transfer in real-time with adaptive instance normalization (AdaIN) (`huang2017adain`; method and idea; no page here). For: style-based generator architecture. Kept: the operation AdaIN, which scales and shifts each feature map by a style that acts in the same way at every place of the image. Changed: the style is computed from a latent vector and not from an example image, and is applied after every convolution of a GAN generator. “Motivated by style transfer literature \[27\], we re-design the generator architecture in a way that exposes novel ways to control the image synthesis process.” (PDF p. 1)
- Karras, 2017, Progressive growing of GANs (Progressive GAN) (`karras2017progan`; method; no page here). For: style-based generator architecture. Kept: the generator network with its convolution layers and feature map counts, progressive growing and the discriminator. Changed: the input layer is removed and replaced by a learned constant; a mapping network, style control at every layer, noise inputs and mixing regularisation are added. “Our baseline configuration (A) is the Progressive GAN setup of Karras et al. \[30\], from which we inherit the networks and all hyperparameters except where stated otherwise.” (PDF p. 2)
- Zhang, 2018, The unreasonable effectiveness of deep features as a perceptual metric (`zhang2018lpips`; method; no page here). For: perceptual path length, one of two new automated metrics; it measures how strongly the image changes when the input of the generator is changed in small steps. Kept: A measure of how different two images look, which is fitted to human judgements of similarity. Changed: The measure is applied step by step along a path between two generated images, and the differences are added up; the sum shows how smoothly one image turns into the other. “As a basis for our metric, we use a perceptually-based pairwise image distance \[65\] that is calculated as a weighted difference between two VGG16 \[58\] embeddings” (PDF p. 6)

**Line of research**

- AdaIN operation: credited to four works together (Huang 2017; Dumoulin 2016; Ghiasi 2017; Dumoulin 2018); only Huang 2017 is also credited alone.

**Source not named**

- mapping network and intermediate latent space: no source named.
- noise injected directly into the network: no source named.
- mixing regularization (scale-specific mixing): called novel, no source named.
- linear separability: no source named.
- FFHQ: no earlier dataset named as its source, only the web site from which the images come.

## Connections

- [src-gan-2014](src-gan-2014.md) (uses) GAN: StyleGAN is a new generator for generative adversarial networks, where a generator and a discriminator that judges its output are trained against each other. The discriminator stays unmodified, and most versions tested on the new face dataset use a loss credited to the GAN paper.
- [src-vggnet-2014](src-vggnet-2014.md) (uses) VGGNet: One of the two new measures, perceptual path length, compares images with an existing perceptual distance. That distance is calculated from the features that the image recognition network VGG16 gives for the two images.
- adaptive-instance-normalization (applies) Adaptive instance normalization: Adaptive instance normalisation is the means by which StyleGAN's new image generator steers the picture. At each layer it standardises every feature map (a grid of signals for one pattern) separately, then rescales and shifts it with values derived from the random input numbers.
- [normalization](../concepts/normalization.md) (applies) Normalisation: Normalisation is the step through which the paper's image generator is controlled. Each internal map of features is first rescaled separately, and then stretched and shifted by values that come from the chosen style.
- [src-batchnorm-2015](src-batchnorm-2015.md) (cites) Batch normalization: The paper states that its networks do not use batch normalisation. Its styles work through another normalisation, in which each feature map (one channel of image features) is normalised separately and then scaled and shifted by the style.
- frechet-inception-distance (related) Fréchet inception distance: The Fréchet inception distance is the measure with which the paper compares the image quality of its generator designs; a lower value is better.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (treated-in) GAN, VAE and diffusion: Sets this work beside others on the same question.
- [src-ddpm-2020](src-ddpm-2020.md) (later-work) DDPM: A later paper that takes something from this work into its own.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that sets itself beside this work.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (later-work) Latent diffusion (Stable Diffusion): A later paper that takes something from this work into its own.

## Common confusions

- **StyleGAN changes the generator, not the GAN game.** The new ideas (configs C–F) leave the discriminator and the loss alone; it is not a new GAN objective. The paper: "We do not modify the discriminator or the loss function in any way". The tuning step before them (config B) did change the sampling in both networks and, on FFHQ, the choice of loss, so the effect of the redesign is read from B onward, not from A.
- **AdaIN ≠ BatchNorm; $`\mathcal{W}`$ ≠ $`\mathcal{Z}`$.** AdaIN normalizes *per instance, per feature map* and then applies a *style*; it is not batch normalization. The **intermediate** latent space $`\mathcal{W}`$ (output of the mapping network) is the less entangled one — *not* the input space $`\mathcal{Z}`$, which must match the data density and so stays entangled to some degree.
- **"Style" here is style-transfer style, not artistic style per se.** It is the spatially-invariant scale/bias statistics (à la AdaIN), computed from $`w`$ rather than from an example image.
- **Styles vs noise do different jobs.** Styles = global, coherent attributes (pose, identity, colour); noise = inconsequential per-pixel stochasticity (hair placement, freckles). Conflating them misses the paper's central separation result.
- **Truncation is cosmetic, not in the metrics.** All reported FIDs are computed **without** the truncation trick; truncation ($`\psi`$) is used only for illustrative images (Figures 2, 8 and 10–12, and the video).
- **Truncation in $`\mathcal{W}`$ is not truncation in $`\mathcal{Z}`$.** Earlier work truncated or shrank the sampling of the input latent vectors. The paper recalls the finding of Brock et al. that only some networks tolerate this, even with orthogonal regularization, and reports that truncating in $`\mathcal{W}`$ seems to work reliably without any change to the loss (Appendix B).
- **The slug year (2019) is the CVPR year.** arXiv v1 (1812.04948) was submitted in **December 2018**; the file read here is arXiv v3 of 29 March 2019. The file does not state its own venue; the arXiv record calls it the CVPR 2019 final version. The vault uses 2019 throughout.

## Glossary terms

- **Mapping network $`f`$** — an 8-layer MLP $`\mathcal{Z}\to\mathcal{W}`$ (both 512-d) that produces the intermediate latent $`w`$; more depth improves separability in $`\mathcal{W}`$ and generally improves path length there (Table 4).
- **Intermediate latent space $`\mathcal{W}`$** — the learned latent space that need not follow the training-data density and can "unwarp" entangled factors; more linear and separable than $`\mathcal{Z}`$.
- **Style $`y=(y_s,y_b)`$** — per-layer scale/bias derived by a learned affine transform of $`w`$, applied via AdaIN.
- **AdaIN (adaptive instance normalization)** — $`\text{AdaIN}(x_i,y)=y_{s,i}\,(x_i-\mu(x_i))/\sigma(x_i)+y_{b,i}`$ (Eq. 1); normalize each feature map, then re-scale/bias by the style.
- **Noise inputs** — per-layer single-channel Gaussian images, scaled per feature and added after each convolution (before the nonlinearity), that supply stochastic detail.
- **Style mixing** — switching from one latent code to another at some layer of the synthesis network, so that different scales take their styles from different sources. **Mixing regularization** — using style mixing on a given percentage of the training images, so that the network does not assume that adjacent styles are correlated.
- **Truncation trick (in $`\mathcal{W}`$)** — sampling $`w' = \bar w + \psi(w-\bar w)`$, $`\psi<1`$, trading variation for average quality.
- **Perceptual path length** — a metric (Eqs. 2–3) of how much the image changes under small latent steps; lower = more linear latent space.
- **Linear separability** — a metric ($`\exp\sum_i H(Y_i\mid X_i)`$ over 40 CelebA attributes) of how well a linear hyperplane separates an attribute in latent space; lower = more disentangled.
- **FFHQ (Flickr-Faces-HQ)** — the paper's new dataset: 70,000 images at $`1024^2`$.

## Quotes

- "We propose an alternative generator architecture for generative adversarial networks, borrowing from style transfer literature." (Abstract, p.1)
- "The new architecture leads to an automatically learned, unsupervised separation of high-level attributes (e.g., pose and identity when trained on human faces) and stochastic variation in the generated images (e.g., freckles, hair), and it enables intuitive, scale-specific control of the synthesis." (Abstract, p.1)
- "We do not modify the discriminator or the loss function in any way, and our work is thus orthogonal to the ongoing discussion about GAN loss functions, regularization, and hyperparameters." (§1, p.1)
- "Our intermediate latent space is free from that restriction and is therefore allowed to be disentangled." (§1, p.1)
- "We find it quite remarkable that the synthesis network is able to produce meaningful results even though it receives input only through the styles that control the AdaIN operations." (§2.1, p.2)

## Open Questions
- Why does mixing regularization (config F) appear to *distort* $`\mathcal{W}`$ somewhat (worse path length/separability than E) while improving control? The authors only hypothesize that mixing makes it harder for $`\mathcal{W}`$ to encode factors spanning multiple scales — worth revisiting against StyleGAN2.
- Is the FID-vs-disentanglement training trade-off (Appendix D — FID keeps improving while path lengths rise, i.e. a more entangled representation) unavoidable, or can shorter path lengths be encouraged without hurting FID convergence? The authors explicitly leave this open.
- The blob-shaped artifacts of StyleGAN images, and details that stay stuck in place while the face moves, are not discussed here. The follow-up paper on StyleGAN2 (arXiv:1912.04958; outside this source) traces the first to the normalization in AdaIN, which it replaces by weight demodulation, and the second to progressive growing, which it gives up — track when StyleGAN2 is ingested.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- **2026-06-20** — [reciprocal-backlink] Added `[[src-stable-diffusion-2022|contrasts-with]]` to `## Connections` (SD reciprocal-backlink pass; resolves one of the two deferred reciprocity Minors from SD Gate-3 `4968a587`). StyleGAN is the GAN-era SOTA the Latent Diffusion / Stable Diffusion paper benchmarks against in its Table 1 (FFHQ, LSUN-Churches) — a benchmark **contrast**, not a `led-to` lineage relation; reciprocates SD's existing forward `contrasts-with` link (SD `## Connections`). Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `61da7be3`** (codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=44, 0 genuine mismatch; the 4 EXTRACTION-SUSPECT items are math-glyph extraction artifacts [`4²`, `ε=10⁻⁴`, `w′=w̄+ψ(w−w̄)`, `λ′=0.01·λ`], all blind-adjudicated resolved-in-favour, reconciliation 4=4) + **Gate 3 `f28a21f7`** (PASS, 0 Critical / 0 Major / 0 Minor). `audited_on` + `cross_model_verified_on` refreshed 2026-06-17 → 2026-06-20; the 5 AI-audit fields preserved; page stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-20-0548-src-stylegan-2019-reaudit.md`, `…-gate3-reaudit.md`.
- **2026-06-21** — [reciprocal-backlink] Added `[[src-dit-2023|contrasts-with]]` to `## Connections` (DiT reciprocal-backlink pass, /auto-run item 1 drain 3/5). DiT (Diffusion Transformer, 2023) benchmarks against **StyleGAN-XL** (Sauer et al. 2022, a later StyleGAN-line member; this original-StyleGAN page is the closest vault anchor) as the prior *overall* class-conditional ImageNet SOTA — a benchmark **contrast** (`contrasts-with`↔`contrasts-with`, symmetric), **not** a `led-to` lineage relation (correctly kept out of `lineage:` / `## Lineage`); reciprocates DiT's existing forward `contrasts-with` link, with all four cross-referenced FIDs (2.27/2.30/3.04/2.41) matching the DiT page exactly. Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `89a09946`** (codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=27, 0 genuine mismatch; the 4 EXTRACTION-SUSPECT items are the same math-glyph extraction artifacts [`4²`, `ε=10⁻⁴`, `w′=w̄+ψ(w−w̄)`, `λ′=0.01·λ`], all blind-adjudicated resolved-in-favour, reconciliation 4=4) + **Gate 3 `41456c24`** (PASS, 0 Critical / 0 Major / 0 Minor). `audited_on` + `cross_model_verified_on` refreshed 2026-06-20 → 2026-06-21, `audited_by` → paper-audit-v0.6.0; the 5 AI-audit fields preserved; page stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-21-2023-src-stylegan-2019-reaudit.md`, `…-2024-…-gate3-reaudit.md`.

</details>

