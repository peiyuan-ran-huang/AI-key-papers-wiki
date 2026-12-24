---
title: "Generative Modeling by Estimating Gradients of the Data Distribution"
type: source
tags: [generative, score-matching, langevin-dynamics, image-generation, inpainting, CNN]
created: 2026-11-28
last_updated: 2026-12-24
status: cross-verified
sources: [song2019ncsn]
citation_key: song2019ncsn
url: "https://proceedings.neurips.cc/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html"
year: 2019
category: generative
architecture_family: cnn
paradigm: generative
key_innovation: "Learns the scores of Gaussian-smoothed data distributions with one noise-conditioned network and samples by running Langevin dynamics from higher to lower noise levels."
lineage: [kirkpatrick1983annealing, neal2001annealed, hyvarinen2005scorematching, vincent2011scorematching, song2019sliced]
task: image-generation
venue: "NeurIPS 2019"
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 67df8a7a + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-1300-src-ncsn-2019.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Generative Modeling by Estimating Gradients of the Data Distribution (2019)

## TL;DR

Yang Song and Stefano Ermon train a network to estimate how the log density of noisy images changes as each pixel changes. They use those estimates to generate images with annealed Langevin dynamics, starting at a large noise level and gradually moving to smaller ones (§4).

## 🎓 For the newcomer

- **Intuition** — At any given noisy image, the network gives a direction of increasing log density for nearby noisy images. Sampling alternates a small move in that direction with a random move. Early steps use estimates for heavily blurred probability distributions, where separate groups of images can be easier to move between. Later steps use estimates for less blurred distributions to recover detail.
- **Prerequisites** — Read about [convolutions](../concepts/convolution.md) and [U-Net](src-u-net-2015.md) for the image network, which is a U-Net variant called RefineNet. The score is the gradient of a log density with respect to the input. Gaussian smoothing spreads probability mass to nearby inputs.
- **Analogy** (biostatistics) — In kernel density estimation, a broad bandwidth can reveal the overall shape of a distribution, while a narrower bandwidth can resolve nearby peaks. Here the noise level plays a similar role in smoothing the density. The network learns its slope, and a stochastic sampler uses those slopes to draw new images.
- **Why it mattered** — The paper demonstrated image generation with a score-matching objective and a separate sampler. The connection to [DDPM](src-ddpm-2020.md) is useful for understanding how denoising objectives and generation across multiple noise levels are related.

## Background

The [NeurIPS 2019 proceedings](https://proceedings.neurips.cc/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html) identify the paper by Yang Song and Stefano Ermon, both at Stanford University in the PDF byline. The conference PDF supplies the main text. The supplemental PDF repeats its 13 pages, and pp. 14–23 add Appendices A–C.

Section 3 identifies two problems with estimating and sampling from the raw data score. If data are confined to a lower-dimensional manifold, the ambient-space score is undefined and the stated full-support condition for consistency fails. Even with full support, sparse observations between modes make scores hard to estimate there and can make Langevin chains mix slowly. In the disjoint-support example of §3.2.2, the log mixture weight is a constant within each support, so the gradient within that support carries no information about that weight. The authors say that this analysis is “largely inspired by” Wenliang et al. (2019) [63], who analyzed the same phenomenon in density estimation with score matching.

## Method

**Score estimation (§§2.1 and 4.1).** For inputs $`x\in\mathbb R^D`$, a score is $`\nabla_x\log p(x)`$. The network outputs a vector of the same dimension. The Noise Conditional Score Network (NCSN) $`s_\theta(x,\sigma)`$ targets $`\nabla_x\log q_\sigma(x)`$, where $`q_\sigma`$ is the distribution obtained by adding independent Gaussian noise with covariance $`\sigma^2 I`$ to data. The standard deviations $`\{\sigma_i\}_{i=1}^{L}`$ form a decreasing geometric sequence. The paper describes two training objectives (§2.1). Denoising score matching estimates the score of noise-perturbed data. Sliced score matching [53] uses random projections to estimate the score of the original, unperturbed data, and requires around four times more computation. The reported NCSN image models use the denoising objective. The networks behind Figs. 1 and 2 use the sliced one.

**Training (§4.2, Eqs. 5–6).** Given a data image $`x`$ and $`\tilde x\sim\mathcal N(x,\sigma^2 I)`$, the conditional perturbation score is $`-(\tilde x-x)/\sigma^2`$. The loss compares the network to this known target.

```math
\ell(\theta;\sigma)\triangleq\frac12\mathbb E_{p_{\mathrm{data}}(x)}\mathbb E_{\tilde x\sim\mathcal N(x,\sigma^2 I)}
\left[\left\|s_\theta(\tilde x,\sigma)+\frac{\tilde x-x}{\sigma^2}\right\|_2^2\right].
```

```math
\mathcal L(\theta;\{\sigma_i\}_{i=1}^{L})\triangleq\frac1L\sum_{i=1}^{L}\lambda(\sigma_i)\ell(\theta;\sigma_i),
\qquad \lambda(\sigma_i)=\sigma_i^2.
```

With sufficient model capacity, the optimum estimates the corresponding **marginal** perturbed-data score at each level, although training targets are computed from a clean/noisy pair. The weight choice uses the authors' empirical observation that the score norm scales approximately as $`1/\sigma`$ near the optimum. The perturbations are drawn during training. The loss itself requires neither a sample from the model nor an adversarial discriminator.

**Generation (§4.3, Algorithm 1).** Start from a fixed prior, such as uniform noise. At each level $`i`$, take $`T`$ updates with $`z_t\sim\mathcal N(0,I)`$.

```math
\alpha_i=\epsilon\,\frac{\sigma_i^2}{\sigma_L^2},
\qquad
\tilde x_t=\tilde x_{t-1}+\frac{\alpha_i}{2}s_\theta(\tilde x_{t-1},\sigma_i)+\sqrt{\alpha_i}\,z_t .
```

Initialize the next level with the final state at the current level. The smallest noise distribution approximates the original data distribution when $`\sigma_L`$ is small. Finite-step sampling with estimated scores is approximate. The authors omit the Metropolis–Hastings update that would correct the finite-step error, and assume that this error is negligible when $`\epsilon`$ is small and $`T`$ is large (§2.2). In Appendix B.3, Algorithm 2 draws a noisy version $`y`$ of the observed image at each level and replaces the known pixels with the corresponding values of $`y`$ after every update. It uses the same hyperparameters as image generation.

**Image network (Appendix A).** The experiments use a 4-cascaded RefineNet, which the authors call “a modern variant of U-Net that also incorporates ResNet designs”. It has pre-activation residual blocks, ELU activations and average pooling in the refinement blocks. Dilated convolutions enlarge the receptive field while keeping the resolution of the feature maps, and they replace all but the first subsampling layer. The proposed CondInstanceNorm++ replaces RefineNet's [batch normalization](src-batchnorm-2015.md) and uses noise-level-specific parameters. It adds a learned multiple of the standardized spatial mean of each feature map to the usual normalized output, to retain information that ordinary instance normalization removes.

## Results

**The toy mixture (§§3.2 and 4.3, Appendix B.1).** The two components have weights $`1/5`$ and $`4/5`$, means $`(-5,-5)`$ and $`(5,5)`$, and identity covariance. In Fig. 3, annealed Langevin dynamics recovers the relative weights in the illustration. Ordinary Langevin dynamics fails to match them within the run. Both methods use the exact score, so the example tests the sampler and not a trained network. Section 4.3 gives the toy noise endpoints as $`\sigma_1=10`$ and $`\sigma_{10}=0.1`$. Appendix B.1 instead prints $`\sigma_1=20`$ and $`\sigma_{10}=1`$ for Fig. 3. Both state $`L=10`$. The reported descriptions leave the actual endpoints for Fig. 3 unresolved.

**Image generation (§5 and Appendix B.2).** The experiments use MNIST, CelebA and CIFAR-10. For CelebA, the authors center-crop to $`140\times140`$ and resize to $`32\times32`$. All images are rescaled so that pixel values lie in $`[0,1]`$. The image sampler uses $`L=10`$, $`\sigma_1=1`$, $`\sigma_{10}=0.01`$, $`T=100`$ and $`\epsilon=2\times10^{-5}`$. Appendix B.2 reports Adam with learning rate 0.001, batch size 128 and 200000 iterations. For CIFAR-10 and CelebA, it reports selecting the checkpoint by lowest FID on 1000 generated images per checkpoint. The reported Table 1 evaluation uses 50000 generated samples. The one-level baseline uses $`\sigma_1=0.01`$ and ordinary Langevin dynamics with $`T=1000`$ and $`\epsilon=2\times10^{-5}`$, and gives poor samples in Figs. 7–8.

**CIFAR-10 generation scores (Table 1).** A dash reproduces the source's missing entry.

| Setting | Model | Inception | FID |
| --- | --- | ---: | ---: |
| Unconditional | PixelCNN [59] | 4.60 | 65.93 |
| Unconditional | PixelIQN [42] | 5.29 | 49.46 |
| Unconditional | EBM [12] | 6.02 | 40.58 |
| Unconditional | WGAN-GP [18] | 7.86 ± .07 | 36.4 |
| Unconditional | MoLM [45] | 7.90 ± .10 | 18.9 |
| Unconditional | SNGAN [36] | 8.22 ± .05 | 21.7 |
| Unconditional | ProgressiveGAN [25] | 8.80 ± .05 | - |
| Unconditional | NCSN (Ours) | 8.87 ± .12 | 25.32 |
| Conditional | EBM [12] | 8.30 | 37.9 |
| Conditional | SNGAN [36] | 8.60 ± .08 | 25.5 |
| Conditional | BigGAN [6] | 9.22 | 14.73 |

NCSN has the highest Inception score among the displayed unconditional models. MoLM and SNGAN report lower unconditional FID values. Section 5 omits quantitative scores for MNIST and CelebA and notes the limited availability and comparability of reported scores on those datasets.

**Inpainting and nearest neighbors (§5 and Appendices B.3 and C).** The paper shows multiple completions of occluded CelebA and CIFAR-10 images. Appendix C also presents generated images with their nearest training examples under two distances. These are qualitative examples.

## Figures

[figure-extract-deferred] The descriptions below use the source captions and, where needed, the paper's text. The note for Fig. 15 also describes the printed panel. No figure images are reproduced.

Source attribution for Figs. 1–17 — Song and Ermon (2019), *Generative Modeling by Estimating Gradients of the Data Distribution*, main paper and Appendix C.

- **Fig. 1** — Sliced score matching loss without added noise and with $`\mathcal N(0,0.0001)`$ perturbations.
- **Fig. 2** — Exact score and learned score, with rectangles indicating close agreement.
- **Fig. 3** — Exact samples and two Langevin sampling methods with exact scores, on the toy mixture.
- **Fig. 4** — Intermediate samples from annealed Langevin dynamics.
- **Fig. 5** — Uncurated MNIST, CelebA and CIFAR-10 samples.
- **Fig. 6** — Inpainting on CelebA and CIFAR-10, with the occluded and original images at opposite ends.
- **Fig. 7** — Uncurated samples from the one-level baseline.
- **Fig. 8** — Intermediate Langevin samples from the one-level baseline.
- **Fig. 9** — Generated images next to their nearest training images by pixel-space $`\ell_2`$ distance.
- **Fig. 10** — Nearest neighbors by $`\ell_2`$ distance in an ImageNet-pretrained Inception V3 feature space.
- **Fig. 11** — Additional MNIST samples.
- **Fig. 12** — Additional CelebA samples.
- **Fig. 13** — Additional CIFAR-10 samples.
- **Fig. 14** — Additional annealed Langevin intermediate samples for CelebA.
- **Fig. 15** — Additional intermediate samples. The caption repeats CelebA, while the rendered panel depicts objects and scenes. Its dataset label is left unresolved.
- **Fig. 16** — Additional CelebA inpainting examples.
- **Fig. 17** — Additional CIFAR-10 inpainting examples.

## Key innovation

One noise-conditioned network jointly estimates the scores of all the smoothed distributions. The sampler then traverses those distributions in descending noise order. Smoothing gives the score estimator and the sampler a way to work across low-density gaps before targeting the least-smoothed distribution.

## Lineage

**Grew out of**

- Kirkpatrick, Gelatt and Vecchi, 1983, Optimization by simulated annealing (`kirkpatrick1983annealing`; idea; no page here). For: annealed Langevin dynamics. Kept: start with a strong disturbance and lower it step by step. Changed: the idea is moved from optimisation to sampling with learned scores of noise-disturbed data. “Our sampling strategy is inspired by simulated annealing \[30, 37\] which heuristically improves optimization for multimodal landscapes.” (PDF p. 2)
- Neal, 2001, Annealed importance sampling (`neal2001annealed`; idea; no page here). For: annealed Langevin dynamics. Kept: sampling by way of a sequence of intermediate distributions. Changed: the intermediate distributions are the data disturbed with less and less noise, and the steps follow learned scores. “Our sampling strategy is inspired by simulated annealing \[30, 37\] which heuristically improves optimization for multimodal landscapes.” (PDF p. 2)
- Hyvärinen, 2005, Estimation of non-normalized statistical models by score matching (`hyvarinen2005scorematching`; method; no page here). For: score-based generative modelling. Kept: score matching as the training objective. Changed: used to estimate the score itself with a network, not to fit an energy-based model, and joined with a sampler to make new data. “We use a neural network trained with score matching \[24\] to learn this vector field from data. We then produce samples using Langevin dynamics” (PDF p. 1)
- Vincent, 2011, A connection between score matching and denoising autoencoders (denoising score matching) (`vincent2011scorematching`; method; no page here). For: joint estimation of the scores of all noise levels. Kept: disturb the data with noise and learn the score of the disturbed distribution. Changed: one network for many noise levels, their objectives added with weights. “We adopt denoising score matching as it is slightly faster and naturally fits the task of estimating scores of noise-perturbed data distributions.” (PDF p. 6)
- Song et al., 2019, Sliced score matching: a scalable approach to density and score estimation (`song2019sliced`; idea; no page here). For: score-based generative modelling. Kept: use of score matching to estimate the score directly. Changed: the estimated score is used to generate data, at many noise levels. “Score matching \[24\] is originally designed for learning non-normalized statistical models based on i.i.d. samples from an unknown data distribution. Following \[53\], we repurpose it for score estimation.” (PDF p. 2)

**Undecided**

- Lin et al., 2017, RefineNet. For: The paper says that it uses the architecture of RefineNet for its score network, and replaces all of that network's batch normalisations with its own form of normalisation. Against: The paper describes this architecture only in the supplement as the choice for its experiments, while its abstract and introduction present a method of training and sampling and name no architecture.

**Source not named**

- Langevin dynamics, named in the abstract as the way samples are made: no source; Welling and Teh 2011 is cited only for the conditions under which it is exact.

**Led to**

- [DDPM](src-ddpm-2020.md) (method)

## Connections

- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The paper trains a ResNet on CIFAR-10 images with and without a little added noise to see how noise affects its estimates of which changes make images more likely.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: The network that estimates the gradients combines the design of U-Net with dilated convolutions. In the experiments this is a RefineNet, which the paper calls a modern variant of U-Net.
- [src-gan-2014](src-gan-2014.md) (compares-with) GAN: The paper reports image samples comparable to those of GANs. Its method learns which changes make an image more likely, while GANs train a generator against a second model that judges its output.
- [src-vae-2013](src-vae-2013.md) (compares-with) VAE: The paper names variational autoencoders as an example of models trained with a substitute for the true objective, which it counts as a limitation. Its own training objective needs no such substitute.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (treated-in) GAN, VAE and diffusion: Sets this work beside others on the same question.
- [src-ddpm-2020](src-ddpm-2020.md) (led-to) DDPM: A later paper whose core contribution grew out of this one.

## Common confusions

- **Data score and parameter score** — Here the derivative is with respect to the image coordinates $`x`$. In parametric likelihood inference, the score is taken with respect to model parameters.
- **Score network and energy-based model** — Score matching was originally designed for learning non-normalized statistical models, and its typical use takes the gradient of an energy-based model (EBM) as the score network. Here the network outputs the score directly, and no model of the density is trained first (§2.1).
- **Training perturbation and generation** — A known Gaussian perturbation supplies supervision on a real training image. During generation the learned scores guide stochastic steps starting from noise.
- **NCSN and DDPM** — NCSN applies repeated Langevin updates at each fixed noise level. [DDPM](src-ddpm-2020.md) learns a reverse transition for each step of a fixed forward corruption chain. The two papers also use the same symbols for different things. Here $`\epsilon`$ is a step-size parameter, $`\alpha_i`$ is the Langevin step size, and the noise falls as $`i`$ rises. In DDPM, $`\epsilon`$ is the Gaussian noise that the network predicts, $`\alpha_t`$ equals $`1-\beta_t`$, and the noise rises with $`t`$.

## Glossary terms

- **Stein score** — Gradient of the log density with respect to the input.
- **NCSN** — Noise Conditional Score Network. One network that takes an image and a noise level and estimates the score of the data smoothed at that level.
- **Denoising score matching** — Training with the score of a known perturbation kernel to estimate the marginal score of smoothed data.
- **Sliced score matching** — Training that uses random projections to estimate the score of the original, unperturbed data.
- **Langevin dynamics** — Repeated small moves along the score, each with added random noise. The ordinary form samples from one target distribution throughout.
- **Annealed Langevin dynamics** — Successive cycles of score-driven and random updates with the target noise level decreasing between cycles.
- **Inception score and FID** — Two scores for generated images. A higher Inception score is better, and a lower FID is better.
- **CondInstanceNorm++** — Noise-conditioned instance normalization with an added term dependent on feature-map means.

## Quotes

- “The framework of score-based generative modeling has two ingredients” — §2, p. 2.
- “our training and sampling methods are decoupled from each other” — §6, p. 9.

## Open Questions

- Which noise endpoints generated Fig. 3, given the different schedules in §4.3 and Appendix B.1?
- How should the largest noise level and spacing be chosen when the modes are farther apart than in the toy example?
- Which score-network architectures would work well outside the image setting that §4.1 studies?
