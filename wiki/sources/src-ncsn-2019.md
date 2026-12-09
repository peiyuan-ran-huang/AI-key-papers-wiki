---
title: "Generative Modeling by Estimating Gradients of the Data Distribution"
type: source
tags: [generative, score-matching, langevin-dynamics, image-generation, inpainting, CNN]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
sources: [song2019ncsn]
citation_key: song2019ncsn
url: "https://proceedings.neurips.cc/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html"
year: 2019
category: generative
architecture_family: cnn
paradigm: generative
key_innovation: "Learns the scores of Gaussian-smoothed data distributions with one noise-conditioned network and samples by running Langevin dynamics from higher to lower noise levels."
lineage: [song2020slicedscore, kirkpatrick1983annealing, neal2001annealed]
task: image-generation
venue: "NeurIPS 2019"
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Generative Modeling by Estimating Gradients of the Data Distribution (2019)

## TL;DR

Yang Song and Stefano Ermon train a network to estimate how the log density of noisy images changes as each pixel changes. They use those estimates to generate images with annealed Langevin dynamics, starting at a large noise level and gradually moving to smaller ones (§4).

## 🎓 For the newcomer

- **Intuition** — At any given noisy image, the network gives a direction of increasing log density for nearby noisy images. Sampling alternates a small move in that direction with a random move. Early steps use estimates for heavily blurred probability distributions, where separate groups of images can be easier to move between. Later steps use estimates for less blurred distributions to recover detail.
- **Prerequisites** — Read about [convolutions](../concepts/convolution.md) and [U-Net](src-u-net-2015.md) for the image network. The score is the gradient of a log density with respect to the input. Gaussian smoothing spreads probability mass to nearby inputs.
- **Analogy** (biostatistics) — In kernel density estimation, a broad bandwidth can reveal the overall shape of a distribution, while a narrower bandwidth can resolve nearby peaks. Here the noise level plays a similar role in smoothing the density. The network learns its slope, and a stochastic sampler uses those slopes to draw new images.
- **Why it mattered** — The paper demonstrated image generation with a score-matching objective and a separate sampler. The connection to [DDPM](src-ddpm-2020.md) is useful for understanding how denoising objectives and generation across multiple noise levels are related.

## Background

The [NeurIPS 2019 proceedings](https://proceedings.neurips.cc/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html) identify the paper by Yang Song and Stefano Ermon, both at Stanford University in the PDF byline. The conference PDF supplies the main text. The Supplemental ZIP contains one file, `full.pdf`, archived here as `src-ncsn-2019_Suppl.pdf`. Its first 13 pages have the same guarded text as the conference PDF, and pp. 14–23 add Appendices A–C.

Section 3 identifies two problems with estimating and sampling from the raw data score. If data are confined to a lower-dimensional manifold, the ambient-space score is undefined and the stated full-support condition for consistency fails. Even with full support, sparse observations between modes make scores hard to estimate there and can make Langevin chains mix slowly. In the disjoint-support example of §3.2.2, the log mixture weight is a constant within each support, so the gradient within that support carries no information about that weight.

## Method

**Score estimation (§§2.1 and 4.1).** For inputs $`x\in\mathbb R^D`$, a score is $`\nabla_x\log p(x)`$. The network outputs a vector of the same dimension. The NCSN $`s_\theta(x,\sigma)`$ targets $`\nabla_x\log q_\sigma(x)`$, where $`q_\sigma`$ is the distribution obtained by adding independent Gaussian noise with covariance $`\sigma^2 I`$ to data. The standard deviations $`\{\sigma_i\}_{i=1}^{L}`$ form a decreasing geometric sequence. The paper describes denoising and sliced score matching and uses the denoising objective for the reported NCSN image models.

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

Initialize the next level with the final state at the current level. The smallest noise distribution approximates the original data distribution when $`\sigma_L`$ is small. Finite-step sampling with estimated scores is approximate (§2.2). In Appendix B.3, Algorithm 2 draws a noisy version $`y`$ of the observed image at each level and replaces the known pixels with the corresponding values of $`y`$ after every update. It uses the same hyperparameters as image generation.

**Image network (Appendix A).** The experiments use a 4-cascaded RefineNet with pre-activation residual blocks, ELU activations, dilated convolutions in place of all but the first subsampling layer, and average pooling in the refinement blocks. The proposed CondInstanceNorm++ normalization uses noise-level-specific parameters. It adds a learned multiple of the standardized spatial mean of each feature map to the usual normalized output, to retain information that ordinary instance normalization removes.

## Results

**The toy mixture (§§3.2 and 4.3, Appendix B.1).** The two components have weights $`1/5`$ and $`4/5`$, means $`(-5,-5)`$ and $`(5,5)`$, and identity covariance. In Fig. 3, annealed Langevin dynamics recovers the relative weights in the illustration. Ordinary Langevin dynamics fails to match them within the run, even with exact scores. Section 4.3 gives the toy noise endpoints as $`\sigma_1=10`$ and $`\sigma_{10}=0.1`$. Appendix B.1 instead prints $`\sigma_1=20`$ and $`\sigma_{10}=1`$ for Fig. 3. Both state $`L=10`$. The reported descriptions leave the actual endpoints for Fig. 3 unresolved.

**Image generation (§5 and Appendix B.2).** The experiments use MNIST, CelebA and CIFAR-10. For CelebA, the authors center-crop to $`140\times140`$ and resize to $`32\times32`$. The image sampler uses $`L=10`$, $`\sigma_1=1`$, $`\sigma_{10}=0.01`$, $`T=100`$ and $`\epsilon=2\times10^{-5}`$. Appendix B.2 reports Adam with learning rate 0.001, batch size 128 and 200000 iterations. For CIFAR-10 and CelebA, it reports selecting the checkpoint by lowest FID on 1000 generated images per checkpoint. The reported Table 1 evaluation uses 50000 generated samples. The one-level baseline uses $`\sigma_1=0.01`$ and ordinary Langevin dynamics with $`T=1000`$ and $`\epsilon=2\times10^{-5}`$, and gives poor samples in Figs. 7–8.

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

[figure-extract-deferred] The descriptions below use the source captions. The note for Fig. 15 also uses the guarded full-page render to identify the printed caption mismatch. No figure images are reproduced.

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

One network shares information across noise levels while learning a distinct score field for each smoothed distribution. The sampler then traverses those distributions in descending noise order. Smoothing gives the score estimator and the sampler a way to work across low-density gaps before targeting the least-smoothed distribution.

## Lineage

- **Builds on** — Section 2.1 explicitly follows Song, Garg, Shi and Ermon's repurposing of score matching for direct score estimation [53], cited as UAI 2019 in the paper and published in [PMLR 115 (2020)](https://proceedings.mlr.press/v115/song20a.html). In §4.3, the authors name [Kirkpatrick, Gelatt and Vecchi's simulated annealing](https://doi.org/10.1126/science.220.4598.671) [30] and [Neal's annealed importance sampling](https://doi.org/10.1023/A:1008923215028) [37] as separate inspirations for their sampler.
- **Other influences and components** — Hyvärinen's score matching [24] and Vincent's denoising variant [61] are objective ingredients. The experimental CNN instantiates and modifies Lin et al.'s RefineNet [32] and Dumoulin et al.'s conditional instance normalization [13] (§4.1 and Appendix A).
- **Led to** — [DDPM](src-ddpm-2020.md) connects its reverse-process parameterization and denoising score matching with a Langevin-like sampler.

## Connections

- [src-ddpm-2020](src-ddpm-2020.md) (relates-to) — Another route from noise to generated images with denoising objectives over many noise levels.
- [src-gan-2014](src-gan-2014.md) (contrasts-with) — Image generation through a score objective and a separate sampling chain versus adversarial training.
- [src-u-net-2015](src-u-net-2015.md) (relates-to) — A reference for dense image prediction and multiscale skip connections in §4.1 and Appendix A.3.

## Common confusions

- **Data score and parameter score** — Here the derivative is with respect to the image coordinates $`x`$. In parametric likelihood inference, the score is taken with respect to model parameters.
- **Training perturbation and generation** — A known Gaussian perturbation supplies supervision on a real training image. During generation the learned scores guide stochastic steps starting from noise.
- **NCSN and DDPM** — NCSN applies repeated Langevin updates at each fixed noise level. The DDPM source page describes a learned reverse transition for each step of a specified forward corruption chain.

## Glossary terms

- **Stein score** — Gradient of the log density with respect to the input.
- **Denoising score matching** — Training with the score of a known perturbation kernel to estimate the marginal score of smoothed data.
- **Annealed Langevin dynamics** — Successive cycles of score-driven and random updates with the target noise level decreasing between cycles.
- **CondInstanceNorm++** — Noise-conditioned instance normalization with an added term dependent on feature-map means.

## Quotes

- “The framework of score-based generative modeling has two ingredients” — §2, p. 2.
- “our training and sampling methods are decoupled from each other” — §6, p. 9.

## Open Questions

- Which noise endpoints generated Fig. 3, given the different schedules in §4.3 and Appendix B.1?
- How should the largest noise level and spacing be chosen when the modes are farther apart than in the toy example?
- Which score-network architectures would work well outside the image setting that §4.1 studies?

