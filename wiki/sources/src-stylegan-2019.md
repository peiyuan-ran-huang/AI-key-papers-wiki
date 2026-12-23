---
title: "A style-based generator architecture for generative adversarial networks (StyleGAN)"
type: source
tags: [GAN, generative, AdaIN, style-transfer, disentanglement, FFHQ, image-generation]
created: 2026-06-17
last_updated: 2026-12-23
status: cross-verified
sources: [karras2019stylegan]
citation_key: karras2019stylegan
arxiv_id: "1812.04948"
year: 2019
category: generative
architecture_family: gan
paradigm: generative
key_innovation: "Redesigns the GAN generator with a non-linear mapping network (Z→W) plus per-layer style control via AdaIN and explicit per-pixel noise inputs, yielding unsupervised separation of high-level attributes from stochastic detail and a measurably more disentangled latent space — without changing the discriminator or loss."
lineage: [karras2018progan]
task: image-generation
venue: "CVPR 2019 (also arXiv:1812.04948)"
params_millions: 26.2
audit_scope: facts-and-teaching
audited_on: 2026-08-25
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-25
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-25, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A style-based generator architecture for generative adversarial networks (2019)

## TL;DR
StyleGAN keeps the standard GAN training game but **redesigns only the generator**. Instead of feeding the latent code $`z`$ straight into the first layer, it (1) passes $`z`$ through an 8-layer **mapping network** $`f: \mathcal{Z}\to\mathcal{W}`$ to an intermediate latent space $`\mathcal{W}`$, (2) uses learned affine transforms of $`w`$ to set per-layer **styles** that modulate each convolution via **adaptive instance normalization (AdaIN)**, and (3) adds explicit **per-pixel Gaussian noise** at every layer. This architecture automatically and *without supervision* separates high-level attributes (pose, identity) from stochastic detail (freckles, exact hair placement), enables scale-specific **style mixing**, gives a more linear / disentangled latent space (quantified by two new metrics — **perceptual path length** and **linear separability**), improves FID, and ships a new high-quality face dataset, **FFHQ** (70,000 images at $`1024^2`$). The discriminator and loss are left untouched.

## 🎓 For the newcomer

- **Intuition** — A normal GAN generator is a stack of convolutions fed one latent vector at the bottom; that single vector has to carry *everything* about the image, and the network entangles all the factors of variation together. StyleGAN's trick is to stop injecting the latent at the bottom and instead let it **steer every layer as a "style."** The image is grown from a fixed learned constant; at each resolution a style (derived from the latent) re-scales and re-biases the feature maps, deciding "what this layer looks like." Coarse layers ($`4^2`$–$`8^2`$) set big things (pose, face shape); fine layers ($`64^2`$–$`1024^2`$) set small things (colour, micro-texture). Separately, a stream of random **noise** is added at each layer to paint in details that *should* be random (individual hairs, pores) so the styles don't have to waste capacity inventing pseudo-randomness. The result: you can change one scale without disturbing the others, and the latent space becomes far more interpretable.

- **Prerequisites** — [the GAN framework](src-gan-2014.md) (StyleGAN changes only the generator inside the same adversarial game), convolutional networks, and feature-map normalization — contrast with [batch normalization](src-batchnorm-2015.md) (AdaIN is an *instance*-normalization variant: normalize per feature map, then re-scale/bias by a style). Helpful but not essential, and not yet pages in this vault: **Progressive GAN** (Karras et al. 2017, the paper's own baseline "config A"), **adaptive instance normalization** for style transfer (Huang & Belongie 2017), and the **Fréchet Inception Distance (FID)** image-quality metric.

- **Analogy (epidemiology / biostatistics — illustration, not an identity)** — The clean split between **style** (global, coherent: pose, identity) and **noise** (inconsequential, per-pixel: freckles, stray hairs) maps onto the **fixed-effects vs residual-error decomposition of a mixed model**. The styles act like the *systematic / fixed-effect* structure that sets the subject's coherent identity; the per-pixel noise channel acts like the *residual* (unstructured, within-unit error) term that absorbs stochastic variation which must not perturb the systematic mean. Just as a mixed model would be mis-specified if you tried to push genuinely random scatter into the fixed effects, StyleGAN observes that if the network tried to control pose *with the noise*, the discriminator would penalize the spatial inconsistency — so the network learns to route global structure through styles and randomness through noise, unsupervised. A second, smaller analogy: the **truncation trick** (sampling $`w`$ closer to the mean $`\bar w`$) is like **shrinkage toward the mean / winsorizing** — you trade some sample *diversity* (variance) for higher average *quality* (fewer artifacts in the low-density tails), exactly the variance-for-stability trade a shrinkage estimator makes. *(Both are intuition aids; the GAN objective is not a mixed-model likelihood and truncation is not a formal shrinkage estimator.)*

- **Why it mattered** — StyleGAN became *the* reference architecture for photorealistic, controllable image synthesis *(post-publication context, not in this source)*. It showed that careful **generator** redesign — borrowing from style-transfer literature — buys you not just better numbers but **interpretable, scale-separated control** and a more disentangled latent space, all for free with respect to the GAN loss. It also gave the community FFHQ, the standard high-quality face benchmark, and the two disentanglement metrics it introduced are still used *(post-publication context, not in this source)*. It seeded a whole line (StyleGAN2, StyleGAN3, and latent-editing research) *(post-publication context, not in this source)*.

## Background

By 2018 GANs ([Goodfellow et al. 2014](src-gan-2014.md)) produced rapidly improving image quality, but their generators were **black boxes**: the origin of stochastic features was poorly understood, the latent space's properties were unclear, and the commonly-shown latent interpolations gave no *quantitative* way to compare generators. Most architecture work had focused on the **discriminator** (multiple discriminators, multiresolution discrimination, self-attention) or on shaping the **input latent distribution** (Gaussian mixtures, clustering, convexity); a few had fed parts of the latent to multiple generator layers. In parallel work, Chen et al. "self-modulate" a generator with AdaIN similarly to StyleGAN but without an intermediate latent space or noise inputs.

StyleGAN's premise: the requirement that the input latent space $`\mathcal{Z}`$ follow the **probability density of the training data** forces some unavoidable *entanglement* (Figure 6) — if a combination of factors (e.g. long-haired males) is rare/missing in the data, $`\mathcal{Z}`$ must warp to avoid sampling it. An intermediate latent space $`\mathcal{W}`$, produced by a learned mapping $`f(z)`$, is **free of that constraint** and can "unwarp" the factors to be more linear. Motivated by **style-transfer** literature, the authors re-design the generator to expose this $`\mathcal{W}`$ space and to control synthesis through per-layer styles. They explicitly **do not** modify the discriminator or loss function, so the work is orthogonal to debates about GAN losses and regularization.

## Method

**Mapping network.** Given $`z`$ in the input latent space $`\mathcal{Z}`$, a non-linear mapping $`f: \mathcal{Z}\to\mathcal{W}`$ produces $`w\in\mathcal{W}`$. Both spaces are **512-dimensional**, and $`f`$ is an **8-layer MLP**. Learned affine transformations ("**A**" in Figure 1) then specialize $`w`$ to **styles** $`y=(y_s, y_b)`$ that control AdaIN after each convolution of the synthesis network.

**AdaIN (Eq. 1).** The adaptive instance normalization operation is

```math
\text{AdaIN}(x_i, y) = y_{s,i}\,\frac{x_i - \mu(x_i)}{\sigma(x_i)} + y_{b,i},
```

where each feature map $`x_i`$ is normalized **separately** (to zero mean, unit variance) and then scaled and biased by the corresponding scalar style components. The dimensionality of $`y`$ is therefore **twice the number of feature maps** on that layer. Because the normalization erases the old per-channel statistics, **each style controls exactly one convolution before being overridden by the next AdaIN** — this is what *localizes* a style's effect to one scale.

**Synthesis network.** The synthesis network $`g`$ **omits the traditional input layer** and starts from a **learned constant $`4\times4\times512`$ tensor**. It has **18 layers — two for each resolution from $`4^2`$ to $`1024^2`$** (nine resolutions). The output of the last layer is converted to RGB by a separate $`1\times1`$ convolution. Total trainable parameters: **26.2M** (vs **23.1M** in the traditional generator baseline).

**Noise inputs.** To supply stochastic detail directly, single-channel images of **uncorrelated Gaussian noise** are fed to each layer; the noise image is broadcast to all feature maps via **learned per-feature scaling factors** ("**B**" in Figure 1) and added to the convolution output **before the nonlinearity**. Noise affects only stochastic aspects (hair, silhouettes, background, eye reflections); global aspects (identity, pose) are unaffected (Figures 4–5). The authors hypothesize the effect stays localized because a fresh set of noise is available at every layer, removing any incentive to synthesize randomness from earlier activations.

**Style mixing (mixing regularization).** During training, a chosen fraction of images are generated from **two latent codes** $`z_1, z_2`$ (→ $`w_1, w_2`$): $`w_1`$ controls styles before a randomly chosen crossover point in the synthesis network, $`w_2`$ after. This **decorrelates adjacent styles**, preventing the network from assuming neighboring styles are correlated. At test time, copying a *subset* of styles from a second source produces scale-specific transfer (Figure 3): **coarse** styles ($`4^2`$–$`8^2`$) carry pose / general hair / face shape / glasses; **middle** ($`16^2`$–$`32^2`$) carry smaller facial features, hairstyle, eyes open/closed; **fine** ($`64^2`$–$`1024^2`$) carry mainly colour scheme and microstructure.

**Truncation trick in $`\mathcal{W}`$ (Appendix B).** Low-density regions of the latent space are hard to model, so sampling can be biased toward the average for higher quality. The center of mass is $`\bar w = \mathbb{E}_{z\sim P(z)}[f(z)]`$ (an "average face"); a given $`w`$ is scaled as $`w' = \bar w + \psi(w - \bar w)`$ with $`\psi<1`$. Truncation in $`\mathcal{W}`$ "seems to work reliably even without changes to the loss function," and can be applied **selectively to low resolutions only** so high-resolution detail is unaffected. **All FIDs in the paper are computed *without* truncation**; it is used only for illustrative images (Figure 2 uses $`\psi=0.7`$ for $`4^2`$–$`32^2`$).

**Disentanglement metrics (Section 4).** Because existing disentanglement metrics need an encoder (which a GAN lacks), the authors introduce two encoder-free metrics:
- **Perceptual path length** — measures how much the image changes under small latent-space steps; a less-curved (more linear) latent space gives perceptually smoother transitions. Using a VGG16-based perceptual image distance $`d`$ (LPIPS), with subdivision $`\epsilon = 10^{-4}`$, the average path lengths are (Eqs. 2–3)

```math
l_{\mathcal{Z}} = \mathbb{E}\!\left[\tfrac{1}{\epsilon^2}\, d\big(G(\text{slerp}(z_1,z_2;t)),\, G(\text{slerp}(z_1,z_2;t+\epsilon))\big)\right],\qquad l_{\mathcal{W}} = \mathbb{E}\!\left[\tfrac{1}{\epsilon^2}\, d\big(g(\text{lerp}(f(z_1),f(z_2);t)),\, g(\text{lerp}(f(z_1),f(z_2);t+\epsilon))\big)\right],
```

where $`z_1,z_2\sim P(z)`$, $`t\sim U(0,1)`$, $`G = g\circ f`$. Interpolation uses **slerp** (spherical) in the normalized space $`\mathcal{Z}`$ and **lerp** (linear) in the un-normalized $`\mathcal{W}`$; images are cropped to the face; the expectation uses **100,000 samples**.

- **Linear separability** — trains auxiliary classifiers for **40 binary CelebA attributes** (same architecture as the discriminator), generates **200,000** images, keeps the **100,000** most-confidently-classified, fits a **linear SVM** per attribute on the latent point ($`z`$ for traditional, $`w`$ for style-based), and computes the conditional entropy $`H(Y\mid X)`$. The final score is $`\exp\!\big(\sum_i H(Y_i\mid X_i)\big)`$ over the 40 attributes (lower = more separable / linear).

**Training (Appendix C).** Built on the official Progressive GAN (Karras et al. 2017) implementation. CelebA-HQ uses the **WGAN-GP** loss; FFHQ uses WGAN-GP for config A and the **non-saturating loss with $`R_1`$ regularization** ($`\gamma=10`$) for configs B–F. With $`R_1`$, FID kept decreasing for longer, so training was **increased from 12M to 25M images**. Other details: leaky ReLU ($`\alpha=0.2`$), equalized learning rate, the mapping network's learning rate reduced by **two orders of magnitude** ($`\lambda' = 0.01\cdot\lambda`$, because higher rates destabilized deeper mapping nets), weights $`\sim\mathcal{N}(0,1)`$, the constant input initialized to one, biases/noise scales initialized to zero (except the $`y_s`$ biases, initialized to one), progressive growing starting from $`8^2`$ (not $`4^2`$). The networks use **no** batch normalization, spectral normalization, attention, dropout, or pixelwise feature-vector normalization. Training took **~1 week on an NVIDIA DGX-1 with 8 Tesla V100 GPUs**.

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

The full style-based design improves FID substantially over the tuned traditional baseline; the paper reports that the style-based generator (E) improves FID over the traditional generator (B) by **"almost 20%."** *(Calibration note, faithful to the table: on FFHQ the best config is F (4.40); on CelebA-HQ the best is E (5.06) — mixing regularization (F) slightly **raises** CelebA-HQ FID to 5.17 but is kept for its control/disentanglement benefits, not because it minimizes FID everywhere.)*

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

Once noise inputs are added (config E onward) $`\mathcal{W}`$ is substantially shorter in **full-path** length than $`\mathcal{Z}`$ — the paper's own scoping, "substantially shorter for our style-based generator **with noise inputs**", and it matters: on config D, which has no noise, the full-path length is 446.2 against $`\mathcal{Z}`$'s 412.0, i.e. *longer*. Every style-based configuration is far more separable than $`\mathcal{Z}`$ (10.78 → 3.51–3.79), indicating a more linear, less entangled representation. The authors note that making the network resistant to style mixing appears to **distort $`\mathcal{W}`$ somewhat** (slightly worse path length/separability for F vs E). *(Why two path-length columns: the paper cautions the **full-path** metric is "slightly biased in favor of the input latent space $`\mathcal{Z}`$" — a disentangled $`\mathcal{W}`$ may contain off-manifold regions the generator reconstructs badly even between mapped points, whereas $`\mathcal{Z}`$ has no such regions by definition; restricting to path **endpoints** ($`t\in\{0,1\}`$) shrinks $`l_{\mathcal{W}}`$ while leaving $`l_{\mathcal{Z}}`$ unaffected — what the "end" columns show. So $`\mathcal{W}`$'s linearity advantage is, if anything, understated by the full-path numbers.)*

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

**FFHQ dataset (Appendix A).** A new dataset of **70,000 high-quality images at $`1024^2`$**, crawled from Flickr (permissive licences only), automatically aligned and cropped, with Mechanical Turk used to prune statues/paintings/photos-of-photos. More varied than CelebA-HQ in age, ethnicity, viewpoint, lighting, background, and accessories.

**Other datasets (Appendix E), config F FID for 50K images:** LSUN **BEDROOM** 2.65 ($`256^2`$, trained 70M images), **CARS** 3.27 ($`512\times384`$, 46M images), **CATS** 8.53 ($`256^2`$, 70M images).

## Figures

Extracted figures live under `wiki/source-figures/src-stylegan-2019/` (`raw/` = extractor ground-truth; manifest at `wiki/source-figures/src-stylegan-2019/manifest.json`). **Coverage: all 12 of the paper's figures (Figures 1–12) were captured.** Every capture below was visually inspected. Two quirks, disclosed for fidelity: (a) the page-5 capture for **Figure 4** carried no auto-extracted caption (manifest `fig_label: null`, `caption_quality: low-needs-review`) — its caption is supplied here from the source text and the image content was visually confirmed to be Figure 4; (b) some full-page sample-grid figures (notably Figure 2 and Figure 7) were captured as representative crops/strips of the larger grids. Docling also extracted the paper's 4 data tables, which are transcribed verbatim in **Results** above (the v0.1 manifest does not list tables).

**Figure 1 — traditional vs style-based generator architecture** (the paper's central diagram):

*Figure omitted in the public edition; see Figure 1 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), A Style-Based Generator Architecture for Generative Adversarial Networks, Fig. 1, p.2.* **(a) Traditional**: latent $`z`$ → normalize → fed through the input layer of a feedforward conv stack (PixelNorm, Conv $`3\times3`$) growing $`4^2\to8^2\to\cdots`$. **(b) Style-based**: latent $`z`$ → normalize → **mapping network $`f`$** (8 FC layers) → $`w\in\mathcal{W}`$; the **synthesis network $`g`$** starts from a learned **Const $`4\times4\times512`$**, and at each layer a learned affine transform **A** turns $`w`$ into a style that drives **AdaIN**, while learned per-channel scalings **B** inject the **Noise** after each Conv $`3\times3`$.

**Figure 2 — uncurated FFHQ samples (config F):**

*Figure omitted in the public edition; see Figure 2 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 2, p.3.* An uncurated set of generated faces from FFHQ, using the truncation trick ($`\psi=0.7`$ for $`4^2`$–$`32^2`$). (Captured as a representative crop of the full-page grid.)

**Figure 3 — style mixing across scales** (the famous source-A × source-B grid):

*Figure omitted in the public edition; see Figure 3 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 3, p.4.* Images generated by copying a subset of styles from **source B** (top row) onto **source A** (left column): **coarse** styles ($`4^2`$–$`8^2`$) bring pose / general hair / face shape / glasses from B; **middle** ($`16^2`$–$`32^2`$) bring smaller facial features, hairstyle, eyes; **fine** ($`64^2`$–$`1024^2`$) bring mainly colour and microstructure.

**Figure 4 — stochastic variation from noise:**

*Figure omitted in the public edition; see Figure 4 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 4, p.5.* (a) Two generated images; (b) zoom-ins with different realizations of input noise — overall appearance is near-identical but individual hairs differ; (c) per-pixel standard deviation over 100 noise realizations, highlighting that hair, silhouettes, parts of background, and eye reflections vary while identity and pose do not. *(Caption supplied from source text; the extractor produced no caption for this capture.)*

**Figure 5 — effect of noise at different layers:**

*Figure omitted in the public edition; see Figure 5 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 5, p.5.* (a) Noise in all layers; (b) no noise (a featureless "painterly" look); (c) noise in fine layers only ($`64^2`$–$`1024^2`$); (d) noise in coarse layers only ($`4^2`$–$`32^2`$). Coarse noise causes large-scale hair curling and background features; fine noise brings out finer curls and skin pores.

**Figure 6 — why $`\mathcal{Z}`$ is entangled and $`\mathcal{W}`$ can "unwarp" it:**

*Figure omitted in the public edition; see Figure 6 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 6, p.6.* (a) A training set where a feature combination (e.g. long-haired males) is missing; (b) forcing the mapping from $`\mathcal{Z}`$ to features to **curve** so the forbidden combination is not sampled; (c) the learned mapping from $`\mathcal{Z}`$ to $`\mathcal{W}`$ is able to "undo" much of that warping.

**Figure 7 — FFHQ dataset variety:**

*Figure omitted in the public edition; see Figure 7 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 7, p.8.* A strip of FFHQ faces illustrating variety in age, ethnicity, viewpoint, lighting, and background. (Captured as a representative strip of the full-width figure.)

**Figure 8 — the truncation trick as a function of $`\psi`$:**

*Figure omitted in the public edition; see Figure 8 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 8, p.8.* Faces at $`\psi = 1, 0.7, 0.5, 0, -0.5, -1`$. As $`\psi\to 0`$ all faces converge to the dataset's "mean" face; negative scaling yields the opposite "anti-face," with high-level attributes (viewpoint, glasses, age, colouring, hair length, often gender) flipping.

**Figure 9 — FID and path length over training (configs B and F):**

*Figure omitted in the public edition; see Figure 9 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 9, p.9.* FID (left) and perceptual path length (right) vs number of training images for Traditional (B) and Style-based (F) on FFHQ; the dashed vertical line at **8.4M images** marks reaching full $`1024^2`$ resolution. With $`R_1`$ active, FID keeps slowly decreasing — motivating the 25M-image training length. The authors flag this as a **two-sided observation** (Appendix D): even after full resolution is reached, the *slowly rising path lengths* indicate that "the improvements in FID come at the cost of a more entangled representation" — a stated FID-vs-disentanglement training trade-off they leave open (whether it is unavoidable, or whether shorter path lengths could be encouraged without compromising FID convergence).

**Figures 10–12 — other datasets (config F):**

*Figure omitted in the public edition; see Figure 10 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 10, p.10.* LSUN BEDROOM at $`256^2`$ (FID 2.65 for 50K images).

*Figure omitted in the public edition; see Figure 11 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 11, p.10.* LSUN CAR at $`512\times384`$ (FID 3.27).

*Figure omitted in the public edition; see Figure 12 in the [original paper](https://arxiv.org/abs/1812.04948).*

*Source: Karras et al. (2019), …, Fig. 12, p.11.* LSUN CAT at $`256^2`$ (FID 8.53).

## Key innovation

Redesign the **generator** (only) so the latent is injected as **per-layer styles** rather than at the input: a non-linear **mapping network** produces an intermediate latent space $`\mathcal{W}`$ that is free of the input distribution's constraints and learns to be more disentangled; **AdaIN** lets each style control exactly one convolution's statistics (localizing its effect to one scale); and explicit **per-pixel noise** supplies stochastic detail so styles needn't fake randomness. Together these give **unsupervised separation of high-level attributes from stochastic variation**, scale-specific **style mixing**, and a measurably more linear latent space — all without touching the discriminator or loss. The paper also contributes two encoder-free **disentanglement metrics** (perceptual path length, linear separability) and the **FFHQ** dataset.

## Lineage

**Builds on** — its direct baseline ("config A") is **Progressive GAN** (Karras et al., *Progressive Growing of GANs*, ref [30] = arXiv:1710.10196, whose own arXiv comment reads "Final ICLR 2018 version"), which §2.1 inherits from in as many words — "Our baseline configuration (A) is the Progressive GAN setup of Karras et al. [30], from which we inherit the networks and all hyperparameters except where stated otherwise". It is therefore a `lineage:` entry (`karras2018progan`), a **forward reference**: no vault page exists for it yet, which governs only whether the key *resolves*, never whether it is *written* (constitution §2, v0.21). The style mechanism is borrowed from **adaptive instance normalization** in feedforward style transfer (Huang & Belongie 2017, ref [27]) — an operation the paper adopts, not a lineage it claims, so it stays in prose. The frontmatter `lineage:` therefore reads `karras2018progan` **alone**. `goodfellow2014gan` was **withdrawn 2026-08-25**: the bibliography's own back-reference list for ref [22] ("In NIPS, 2014. 1, 3, 9") bounds the search to three sites, and none is a derivation claim with this paper as subject — §1 names the paradigm ("generative adversarial networks (GAN) [22] — have seen rapid improvement recently [30, 45, 5]"), while §2.1 and Appendix C cite it for the **non-saturating loss**, which the paper adopts unchanged and expressly disclaims as a contribution: "Our contributions do not modify the loss function." In that same sentence [44], [51] and [14] stand in identical role and receive no key. The page's former warrant — that StyleGAN "keeps the GAN adversarial game unchanged and modifies only the generator" — was **architectural**, which §2 excludes as a warrant, and it argues the paper *leaves* GAN alone rather than derives from it. [src-gan-2014](src-gan-2014.md) remains linked, untyped.

**Led to** — StyleGAN is the root of the StyleGAN line (StyleGAN2 fixed its characteristic "blob" artifacts by replacing AdaIN with weight demodulation; StyleGAN3 addressed aliasing) and a large body of **latent-space editing / GAN-inversion** work that exploits its disentangled $`\mathcal{W}`$ space *(post-publication context, not in this source)*. *(These successors are not yet pages in this vault.)*

## Connections

- [src-gan-2014](src-gan-2014.md) — the GAN framework whose generator StyleGAN redesigns (discriminator and loss left intact). The trusted GAN page lists StyleGAN among the GAN family's descendants — consistent with this page.
- [src-batchnorm-2015](src-batchnorm-2015.md) (contrasts-with) — AdaIN is an **instance**-normalization variant (normalize each feature map, then apply a style's scale/bias), conceptually adjacent to but distinct from batch normalization; StyleGAN deliberately uses **no** batch normalization.
- [src-vae-2013](src-vae-2013.md) (contrasts-with) — the VAE, the other major latent-variable generative framework; StyleGAN's $`\mathcal{W}`$-space disentanglement is a GAN-side answer to the kind of structured latent space VAEs aim for.
- [src-ddpm-2020](src-ddpm-2020.md) (contrasts-with) — diffusion models, which later overtook GANs for image synthesis; StyleGAN remains the GAN-era high-water mark for controllable face synthesis *(post-publication context, not in this source)*.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (contrasts-with) — the Latent Diffusion Models paper (LDM, later released as Stable Diffusion) treats StyleGAN (and its successor StyleGAN2) as the GAN-era SOTA it benchmarks against in its Table 1 (StyleGAN in the FFHQ, LSUN-Churches and LSUN-Bedrooms blocks, StyleGAN2 in LSUN-Churches): LDM credits its "mode-covering likelihood-based training objective" for better Precision/Recall than GAN baselines (§4.2), though it leaves open how far its partly adversarial two-stage design "misrepresents the data" (§5), while some GANs still *edge* it on raw FID for these narrow datasets. A **benchmark comparison, not a lineage relation** — StyleGAN did not "lead to" LDM; this reciprocates SD's `contrasts-with` forward link (see that page's Table 1 for the FID/Precision/Recall numbers).
- [src-dit-2023](src-dit-2023.md) (contrasts-with) — DiT (Diffusion Transformer, 2023) benchmarks against **StyleGAN-XL** — a later member of the StyleGAN line (Sauer et al. 2022), with this original-StyleGAN page as the closest existing vault anchor — as the prior *overall* class-conditional ImageNet SOTA: DiT reports DiT-XL/2-G beats StyleGAN-XL at 256×256 (FID **2.27** vs **2.30**) but **not** at 512×512 (**3.04** vs StyleGAN-XL's **2.41**, which remains the lower GAN FID there — DiT is SOTA among *diffusion* models at 512×512, not overall). A **benchmark comparison, not a lineage relation** — StyleGAN did not "lead to" DiT; this reciprocates DiT's `contrasts-with` forward link (see that page's ImageNet tables for the full FID/IS/Precision/Recall numbers).
- adaptive-instance-normalization (introduces-use-of) and frechet-inception-distance (evaluated-by) — concept pages not yet written. *(Forward links.)*

## Common confusions

- **StyleGAN changes the generator, not the GAN game.** The discriminator and loss are unchanged; it is not a new GAN objective. "We do not modify the discriminator or the loss function in any way."
- **AdaIN ≠ BatchNorm; $`\mathcal{W}`$ ≠ $`\mathcal{Z}`$.** AdaIN normalizes *per instance, per feature map* and then applies a *style*; it is not batch normalization. The **intermediate** latent space $`\mathcal{W}`$ (output of the mapping network) is the disentangled one — *not* the input space $`\mathcal{Z}`$, which must match the data density and stays entangled.
- **"Style" here is style-transfer style, not artistic style per se.** It is the spatially-invariant scale/bias statistics (à la AdaIN), computed from $`w`$ rather than from an example image.
- **Styles vs noise do different jobs.** Styles = global, coherent attributes (pose, identity, colour); noise = inconsequential per-pixel stochasticity (hair placement, freckles). Conflating them misses the paper's central separation result.
- **Truncation is cosmetic, not in the metrics.** All reported FIDs are computed **without** the truncation trick; truncation ($`\psi`$) is used only for nicer illustrative images.
- **The slug year (2019) is the CVPR year.** arXiv v1 (1812.04948) was submitted **December 2018**; the in-hand source and citation are the **CVPR 2019** final version, so this vault uses year 2019 throughout (no slug/key/year divergence).

## Glossary terms

- **Mapping network $`f`$** — an 8-layer MLP $`\mathcal{Z}\to\mathcal{W}`$ (both 512-d) that produces the intermediate latent $`w`$; its depth measurably improves disentanglement (Table 4).
- **Intermediate latent space $`\mathcal{W}`$** — the learned latent space that need not follow the training-data density and can "unwarp" entangled factors; more linear and separable than $`\mathcal{Z}`$.
- **Style $`y=(y_s,y_b)`$** — per-layer scale/bias derived by a learned affine transform of $`w`$, applied via AdaIN.
- **AdaIN (adaptive instance normalization)** — $`\text{AdaIN}(x_i,y)=y_{s,i}\,(x_i-\mu(x_i))/\sigma(x_i)+y_{b,i}`$ (Eq. 1); normalize each feature map, then re-scale/bias by the style.
- **Noise inputs** — per-layer single-channel Gaussian images, scaled per feature and added after each convolution (before the nonlinearity), that supply stochastic detail.
- **Mixing regularization / style mixing** — training with two latent codes switched at a random crossover point, decorrelating adjacent styles and enabling scale-specific style transfer.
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
- Why does mixing regularization (config F) slightly *distort* $`\mathcal{W}`$ (worse path length/separability than E) while improving control? The authors only hypothesize that mixing makes it harder for $`\mathcal{W}`$ to encode factors spanning multiple scales — worth revisiting against StyleGAN2.
- Is the FID-vs-disentanglement training trade-off (Appendix D — FID keeps improving while path lengths rise, i.e. a more entangled representation) unavoidable, or can shorter path lengths be encouraged without hurting FID convergence? The authors explicitly leave this open.
- The "blob" / texture-sticking artifacts of StyleGAN are not discussed here (they were diagnosed and fixed in StyleGAN2 by replacing AdaIN with weight demodulation) — track when StyleGAN2 is ingested.
- StyleGAN's contribution to *controllable* synthesis remains to be situated among GAN, VAE and diffusion models; the comparison page [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) ([src-gan-2014](src-gan-2014.md), [src-vae-2013](src-vae-2013.md), [src-ddpm-2020](src-ddpm-2020.md)) compares the families.
- Concept pages for **AdaIN / instance normalization** (which [normalization](../concepts/normalization.md) covers in part) and **FID** would let the forward links here resolve.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- **2026-06-20** — [reciprocal-backlink] Added `[[src-stable-diffusion-2022|contrasts-with]]` to `## Connections` (SD reciprocal-backlink pass; resolves one of the two deferred reciprocity Minors from SD Gate-3 `4968a587`). StyleGAN is the GAN-era SOTA the Latent Diffusion / Stable Diffusion paper benchmarks against in its Table 1 (FFHQ, LSUN-Churches) — a benchmark **contrast**, not a `led-to` lineage relation; reciprocates SD's existing forward `contrasts-with` link (SD `## Connections`). Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `61da7be3`** (codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=44, 0 genuine mismatch; the 4 EXTRACTION-SUSPECT items are math-glyph extraction artifacts [`4²`, `ε=10⁻⁴`, `w′=w̄+ψ(w−w̄)`, `λ′=0.01·λ`], all blind-adjudicated resolved-in-favour, reconciliation 4=4) + **Gate 3 `f28a21f7`** (PASS, 0 Critical / 0 Major / 0 Minor). `audited_on` + `cross_model_verified_on` refreshed 2026-06-17 → 2026-06-20; the 5 AI-audit fields preserved; page stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-20-0548-src-stylegan-2019-reaudit.md`, `…-gate3-reaudit.md`.
- **2026-06-21** — [reciprocal-backlink] Added `[[src-dit-2023|contrasts-with]]` to `## Connections` (DiT reciprocal-backlink pass, /auto-run item 1 drain 3/5). DiT (Diffusion Transformer, 2023) benchmarks against **StyleGAN-XL** (Sauer et al. 2022, a later StyleGAN-line member; this original-StyleGAN page is the closest vault anchor) as the prior *overall* class-conditional ImageNet SOTA — a benchmark **contrast** (`contrasts-with`↔`contrasts-with`, symmetric), **not** a `led-to` lineage relation (correctly kept out of `lineage:` / `## Lineage`); reciprocates DiT's existing forward `contrasts-with` link, with all four cross-referenced FIDs (2.27/2.30/3.04/2.41) matching the DiT page exactly. Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `89a09946`** (codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=27, 0 genuine mismatch; the 4 EXTRACTION-SUSPECT items are the same math-glyph extraction artifacts [`4²`, `ε=10⁻⁴`, `w′=w̄+ψ(w−w̄)`, `λ′=0.01·λ`], all blind-adjudicated resolved-in-favour, reconciliation 4=4) + **Gate 3 `41456c24`** (PASS, 0 Critical / 0 Major / 0 Minor). `audited_on` + `cross_model_verified_on` refreshed 2026-06-20 → 2026-06-21, `audited_by` → paper-audit-v0.6.0; the 5 AI-audit fields preserved; page stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-21-2023-src-stylegan-2019-reaudit.md`, `…-2024-…-gate3-reaudit.md`.

</details>

