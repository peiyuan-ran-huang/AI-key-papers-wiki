---
title: "Denoising diffusion probabilistic models (DDPM)"
type: source
tags: [diffusion, generative, score-matching, ELBO, markov-chain, image-generation, CIFAR10, LSUN]
created: 2026-06-17
last_updated: 2026-12-29
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
sources: [ho2020ddpm]
citation_key: ho2020ddpm
arxiv_id: "2006.11239"
year: 2020
category: generative
architecture_family: diffusion
paradigm: generative
key_innovation: "Shows that diffusion probabilistic models can generate high-quality images when the network that reverses the noising is trained to predict the added noise with a simplified, reweighted variational bound (L_simple)."
lineage: [vincent2011scorematching, sohldickstein2015diffusion, song2019ncsn, song2020ncsnv2]
task: image-generation
venue: "NeurIPS 2020 (also arXiv:2006.11239)"
params_millions: 35.7
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Denoising diffusion probabilistic models (2020)

## TL;DR
DDPM shows that a **diffusion model** — a latent-variable generative model built from two Markov chains — can produce image samples competitive with, and sometimes better than, GANs. A **fixed forward (diffusion) process** gradually corrupts a real image $`x_0`$ into near-pure Gaussian noise $`x_T`$ over $`T`$ steps by adding a little Gaussian noise at each step; a **learned reverse process** $`p_\theta(x_{t-1}\mid x_t)`$ is trained to undo one noising step at a time, so that running it from $`x_T\sim\mathcal{N}(0,I)`$ back to $`x_0`$ synthesizes a new image. The central practical finding: you need not predict the reverse step's mean directly — reparameterizing the network to **predict the noise $`\epsilon`$ that was added** turns training into a plain mean-squared-error denoising objective ($`L_{\text{simple}}`$, Eq. 14), which the authors call a *weighted* variational bound. The link to score-based models is made one step earlier, for the form of the objective that still carries its weights (Eq. 12): it *resembles* **denoising score matching** (training a network to undo added noise), and because it is one term of the variational bound, optimizing it is **equivalent to variational inference for a sampler that resembles Langevin dynamics** (many small noisy steps towards likelier images). With $`T=1000`$ and a fixed linear noise schedule, an unconditional model reaches an **Inception score of 9.46** and a **FID of 3.17** on CIFAR10, which the authors call state of the art for the unconditional data set (in their table a class-conditional StyleGAN2 has 2.67), plus high-quality $`256\times256`$ LSUN and CelebA-HQ samples.

## 🎓 For the newcomer

- **Intuition** — Imagine slowly dissolving a photo into TV static by stirring in a tiny bit of noise, over and over, until nothing of the original remains. That is the **forward process**, and crucially it is *fixed* — there is nothing to learn in it. Now train a neural network to run the film **backwards**: given a slightly-noisier image, predict the slightly-cleaner one a single step back. If the network can reliably take one small step toward "less noise," then starting from pure static and applying it $`T=1000`$ times produces a brand-new, clean image. The clever simplification that makes it train well: instead of asking the network "what did the cleaner image look like?", ask it "**what noise is mixed into this image?**", meaning *all* the static that separates the current noisy image from the original, not just the last step's worth: because the forward process has a closed form, a noisy image at any level is a shrunken copy of the clean image plus one scaled draw of noise, mixed in one shot (the jump described in the analogy below). The two questions are algebraically linked (from the noisy image and the predicted noise the paper computes the mean of the slightly-cleaner step back, its Eq. 11), but predicting the *noise* turns the training loss into a simple "guess the noise vector" mean-squared error.

- **Prerequisites** — [the variational bound / ELBO](src-vae-2013.md) (DDPM, like a VAE, is a latent-variable model whose training starts from a variational bound on the negative log-likelihood, but its "encoder" is *fixed, not learned*, and its best samples come from a reweighted form of that bound); [U-Net](src-u-net-2015.md) (the denoiser network is a U-Net); the Gaussian distribution and the **reparameterization trick** (writing a noisy sample as a deterministic function of clean data plus scaled noise); and **Markov chains**. Also helpful: **denoising score matching** (Vincent 2011; Song & Ermon's [NCSN](src-ncsn-2019.md), 2019), in which a network learns from noised data in which direction the data become more likely; **Langevin dynamics**, a sampler that takes many small steps in that direction and adds a little noise at each (both explanations are background, not from the paper); and the original diffusion-model paper (**Sohl-Dickstein et al. 2015**, "Deep Unsupervised Learning using Nonequilibrium Thermodynamics") that DDPM refines into a working image generator.

- **Analogy (epidemiology / biostatistics — illustration, not an identity)** — The forward process is a **known, incremental measurement-error model**: at each step it shrinks the current value slightly (by the factor $`\sqrt{1-\beta_t}`$) and adds independent Gaussian noise of a tiny, pre-specified variance $`\beta_t`$, much as a measurement-error model adds known-variance error to a true value (which, however, it does not shrink) — and the learned reverse model is a **denoising / deconvolution estimator** trained to invert that corruption one increment at a time. A sharper analogy for the paper's **closed-form marginal** (Eq. 4): because every step adds *independent* Gaussian noise, the cumulative corruption after $`t`$ steps is itself Gaussian, with mean $`\sqrt{\bar\alpha_t}\,x_0`$ and variance $`1-\bar\alpha_t`$ — the logic by which the variances of independent measurement errors add up, except that here the earlier noise is shrunk along with the image at every step, so that the total variance levels off just below 1 instead of growing without limit. That is exactly why you can jump *directly* to any noise level $`t`$ in one shot (sample $`x_t`$ from $`x_0`$ without simulating all the intermediate steps), which is what makes training cheap. *(Both are intuition aids: the diffusion objective is a variational bound, not a measurement-error likelihood, and the "denoiser" is a learned neural net, not a closed-form estimator.)*

- **Why it mattered** — DDPM **showed that diffusion models can make high-quality images**. Sohl-Dickstein et al. (2015) had introduced them, but — in the paper's own hedged words — "to the best of our knowledge, there has been no demonstration that they are capable of generating high quality samples." DDPM's recipe — $`\epsilon`$-prediction objective + linear noise schedule + U-Net backbone — reached GAN level on unconditional CIFAR10 (a slightly better FID than StyleGAN2 + ADA, 3.17 against 3.26, but a lower Inception score, 9.46 against 9.74) and, on $`256\times256`$ LSUN, reached what the abstract calls "sample quality similar to ProgressiveGAN" (Table 3 still has StyleGAN ahead of it on all three LSUN categories, and StyleGAN2 ahead on the two categories StyleGAN2 reports — Church and Cat; its Bedroom entry is blank), with **non-adversarial, likelihood-based** training (no discriminator; the paper never discusses mode collapse).

## Background

By 2020, deep generative models of every kind — GANs, autoregressive models, normalizing flows, and VAEs — had produced striking image and audio samples, and energy-based modeling and score matching had advanced to images comparable to GANs. **Diffusion probabilistic models** were introduced by Sohl-Dickstein et al. [53] (2015), inspired by considerations from **nonequilibrium thermodynamics**: a parameterized Markov chain trained by variational inference to *reverse* a diffusion process that gradually adds noise to the data until signal is destroyed. They are "straightforward to define and efficient to train, but to the best of our knowledge, there has been no demonstration that they are capable of generating high quality samples."

The paper's main points can be put in three: (1) it **shows that diffusion models can generate high-quality samples**, sometimes better than published results on other generative model types; (2) it shows that a particular ($`\epsilon`$-prediction) parameterization "reveals an equivalence" with **denoising score matching over multiple noise levels** during training and with **annealed Langevin dynamics** during sampling (both as in Song & Ermon's NCSN [55]) — the authors "consider this equivalence to be one of our primary contributions"; and (3) it observes that diffusion models have an inductive bias for **excellent lossy compression** and that their sampling is a kind of **progressive decoding** generalizing autoregressive decoding. The paper is candid about one limitation up front: *"our models do not have competitive log likelihoods compared to other likelihood-based models"* — though the same sentence immediately qualifies that, *"(our models do, however, have log likelihoods better than the large estimates annealed importance sampling has been reported to produce for energy based models and score matching [11, 55])"* — and the majority of their lossless codelengths are spent describing imperceptible image detail (§4.3).

## Method

**Setup.** A diffusion model is a latent-variable model $`p_\theta(x_0):=\int p_\theta(x_{0:T})\,dx_{1:T}`$, where $`x_1,\dots,x_T`$ are latents of the **same dimensionality** as the data $`x_0\sim q(x_0)`$.

**Reverse process (Eq. 1).** The joint $`p_\theta(x_{0:T})`$ — the *reverse process* — is a Markov chain of learned Gaussian transitions starting at $`p(x_T)=\mathcal{N}(x_T;0,I)`$:

```math
p_\theta(x_{0:T}) := p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1}\mid x_t),\qquad p_\theta(x_{t-1}\mid x_t) := \mathcal{N}\big(x_{t-1};\,\mu_\theta(x_t,t),\,\Sigma_\theta(x_t,t)\big)
```

**Forward process (Eq. 2).** What distinguishes diffusion models is that the approximate posterior $`q(x_{1:T}\mid x_0)`$ — the *forward* or *diffusion* process — is **fixed** (not learned) to a Markov chain that gradually adds Gaussian noise according to a variance schedule $`\beta_1,\dots,\beta_T`$:

```math
q(x_{1:T}\mid x_0):=\prod_{t=1}^{T} q(x_t\mid x_{t-1}),\qquad q(x_t\mid x_{t-1}):=\mathcal{N}\big(x_t;\,\sqrt{1-\beta_t}\,x_{t-1},\,\beta_t I\big)
```

**Closed-form marginal (Eq. 4).** A key property: the forward process admits sampling $`x_t`$ at an **arbitrary timestep in closed form**. Using the notation $`\alpha_t:=1-\beta_t`$ and $`\bar\alpha_t:=\prod_{s=1}^{t}\alpha_s`$,

```math
q(x_t\mid x_0)=\mathcal{N}\big(x_t;\,\sqrt{\bar\alpha_t}\,x_0,\,(1-\bar\alpha_t)I\big),
```

so $`x_t(x_0,\epsilon)=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$ for $`\epsilon\sim\mathcal{N}(0,I)`$.

**Variational bound (Eq. 3) and its reduced-variance form (Eq. 5).** Training optimizes the usual variational bound on negative log likelihood, $`\mathbb{E}[-\log p_\theta(x_0)]\le \mathbb{E}_q\big[-\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\big]=:L`$. Rewriting $`L`$ for variance reduction (Appendix A) gives a sum of KL divergences against the **tractable forward-process posteriors**:

```math
\mathbb{E}_q\Big[\underbrace{D_{\mathrm{KL}}\!\big(q(x_T\mid x_0)\,\|\,p(x_T)\big)}_{L_T} + \sum_{t>1}\underbrace{D_{\mathrm{KL}}\!\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)}_{L_{t-1}} \underbrace{{}-\log p_\theta(x_0\mid x_1)}_{L_0}\Big]
```

The forward-process posterior is itself Gaussian (Eqs. 6–7):

```math
q(x_{t-1}\mid x_t,x_0)=\mathcal{N}\big(x_{t-1};\,\tilde\mu_t(x_t,x_0),\,\tilde\beta_t I\big),
```

```math
\tilde\mu_t(x_t,x_0):=\frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,x_0+\frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t,\qquad \tilde\beta_t:=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t
```

Because **all the KL divergences** in this bound compare Gaussians, they can be evaluated in closed form (Rao-Blackwellized) instead of by high-variance Monte Carlo. (The paper's scope is exactly that — "all KL divergences in Eq. (5)". The third term $`L_0=-\log p_\theta(x_0\mid x_1)`$ is *not* a KL, and §3.3 gives it its own discrete decoder.)

**$`L_T`$ (§3.1).** The $`\beta_t`$ are **fixed as constants** (not learned by reparameterization), so $`q`$ has no learnable parameters and $`L_T`$ is a constant during training — ignored.

**Reverse-process variances (§3.2).** Set $`\Sigma_\theta(x_t,t)=\sigma_t^2 I`$ to **untrained, time-dependent constants**. Experimentally, both $`\sigma_t^2=\beta_t`$ and $`\sigma_t^2=\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t`$ had similar results (the first is optimal for $`x_0\sim\mathcal{N}(0,I)`$, the second for $`x_0`$ set deterministically to one point; they are the two extreme choices, corresponding to the upper and the lower bound on the entropy of the reverse process for data with unit variance in each coordinate).

**$`\epsilon`$-prediction parameterization (Eqs. 8–12).** With $`p_\theta(x_{t-1}\mid x_t)=\mathcal{N}(x_{t-1};\mu_\theta(x_t,t),\sigma_t^2 I)`$, the term $`L_{t-1}`$ reduces to $`\mathbb{E}_q\big[\frac{1}{2\sigma_t^2}\|\tilde\mu_t(x_t,x_0)-\mu_\theta(x_t,t)\|^2\big]+C`$ (Eq. 8). The most direct choice is to make $`\mu_\theta`$ predict $`\tilde\mu_t`$. But reparameterizing $`x_t`$ via Eq. 4 and simplifying (Eqs. 9–10) shows $`\mu_\theta`$ must predict $`\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\big)`$. Since $`x_t`$ is an input to the network, this motivates predicting the **noise** $`\epsilon`$ instead, via a function approximator $`\epsilon_\theta`$ (Eq. 11):

```math
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon_\theta(x_t,t)\Big)
```

Sampling $`x_{t-1}\sim p_\theta(x_{t-1}\mid x_t)`$ then computes $`x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\big)+\sigma_t z`$, $`z\sim\mathcal{N}(0,I)`$ — a procedure that "**resembles Langevin dynamics with $`\epsilon_\theta`$ as a learned gradient of the data density**." Under this parameterization, $`L_{t-1}`$ becomes (Eq. 12)

```math
\mathbb{E}_{x_0,\epsilon}\Big[\frac{\beta_t^2}{2\sigma_t^2\,\alpha_t\,(1-\bar\alpha_t)}\,\big\|\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\,t\big)\big\|^2\Big],
```

which **resembles denoising score matching over multiple noise scales** indexed by $`t`$. (There is also the option of predicting $`x_0`$ directly, but the authors "found this to lead to worse sample quality early in our experiments.")

**Training and sampling (Algorithms 1 & 2).** Training repeatedly draws $`x_0\sim q(x_0)`$, a uniform timestep $`t\sim\mathrm{Uniform}(\{1,\dots,T\})`$, and noise $`\epsilon\sim\mathcal{N}(0,I)`$, then takes a gradient step on $`\nabla_\theta\,\|\epsilon-\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\,t)\|^2`$. Sampling starts at $`x_T\sim\mathcal{N}(0,I)`$ and applies the reverse step above for $`t=T,\dots,1`$ (with $`z=0`$ at $`t=1`$), returning $`x_0`$. (Algorithm 2 writes the noise coefficient as $`\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}`$, identical to the $`\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}`$ of Eq. 11 since $`\beta_t=1-\alpha_t`$.)

**Data scaling, decoder, and $`L_0`$ (§3.3, Eq. 13).** Image data — integers in $`\{0,1,\dots,255\}`$ scaled linearly to $`[-1,1]`$ — is given a final **independent discrete decoder** $`p_\theta(x_0\mid x_1)`$ derived from the Gaussian $`\mathcal{N}(x_0;\mu_\theta(x_1,1),\sigma_1^2 I)`$, integrating the Gaussian density over each pixel's $`\pm\frac{1}{255}`$ bin (with $`\pm\infty`$ edges). This makes the variational bound a **lossless codelength of discrete data** without adding noise to the data or incorporating the Jacobian of the scaling operation into the log-likelihood. At the end of sampling, $`\mu_\theta(x_1,1)`$ is displayed noiselessly.

**Simplified training objective (§3.4, Eq. 14).** Although the full variational bound is differentiable, the authors found it beneficial to sample quality (and simpler to implement) to train on

```math
L_{\text{simple}}(\theta):=\mathbb{E}_{t,x_0,\epsilon}\Big[\big\|\epsilon-\epsilon_\theta\big(\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\,t\big)\big\|^2\Big],
```

with $`t`$ uniform between $`1`$ and $`T`$. The paper splits this by $`t`$: the **$`t>1`$** cases are Eq. 12 with the **weighting discarded**, while the **$`t=1`$** case corresponds to $`L_0`$ with the Eq. 13 discrete decoder approximated by a Gaussian density times the bin width, "ignoring $`\sigma_1^2`$ and edge effects". The names can confuse: Eq. 14 has no weights in front of its terms, yet the paper calls it a ***weighted*** variational bound, because dropping the weights that the true bound prescribes (those of Eq. 12) changes how much each term counts. With the noise schedule used here this **down-weights the small-$`t`$ terms** (removing very small amounts of noise) relative to the true bound, so that the network can focus on the more difficult denoising at larger $`t`$; the authors say that this reweighting leads to better sample quality. ($`L_T`$ does not appear because the $`\beta_t`$ are fixed.)

**Experimental configuration (§4).** $`T=1000`$ for all experiments, set without trying other values, so that sampling needs as many network evaluations as in earlier work. The forward variances are constants **increasing linearly from $`\beta_1=10^{-4}`$ to $`\beta_T=0.02`$** — chosen "small relative to data scaled to [−1, 1], ensuring that reverse and forward processes have approximately the same functional form while keeping the signal-to-noise ratio at $`x_T`$ as small as possible" ($`L_T=D_{\mathrm{KL}}(q(x_T\mid x_0)\,\|\,\mathcal{N}(0,I))\approx 10^{-5}`$ bits per dimension). The same condition justifies the Gaussian reverse transitions of Eq. 1: "both processes have the same functional form when $`\beta_t`$ are small" (§2, citing [53]). The reverse process $`\epsilon_\theta`$ is a **U-Net backbone** (similar to an unmasked PixelCNN++, built on a Wide ResNet) with **group normalization**; parameters are shared across time, and the network is told the time step $`t`$ through the **Transformer sinusoidal position embedding** (background: in the Transformer it marks the place of a word in the text), and **self-attention** is used at the $`16\times16`$ feature-map resolution (Appendix B). The CIFAR10 model has **35.7M parameters**; the LSUN/CelebA-HQ models have **114M** (a larger LSUN-Bedroom variant ≈**256M**). Optimizer: Adam, learning rate $`2\times10^{-4}`$ ($`2\times10^{-5}`$ for $`256\times256`$); EMA on weights with decay $`0.9999`$; dropout $`0.1`$ on CIFAR10.

## Results

**Sample quality (§4.1, Table 1).** On unconditional CIFAR10, DDPM with $`L_{\text{simple}}`$ achieves **Inception score 9.46 ± 0.11** and a **FID of 3.17**, state of the art for unconditional CIFAR10 according to the abstract (computed against the training set, standard practice; against the test set it is **5.24**) — better sample quality than most models in the literature, *including class-conditional ones*, though not than all: the class-conditional StyleGAN2 + ADA has 2.67. How the scores were obtained (Appendix B): each final model was trained once, and the scores are reported at the point of training with the lowest FID, on 50000 samples. NLL is measured in bits/dim; "Ours" rows give an upper bound (the variational bound) with the train value in parentheses.

**Table 1 — CIFAR10 results (NLL in bits/dim, lower is better; IS, higher is better; FID, lower is better). Bold as in the paper.**

| Model | IS | FID | NLL Test (Train) |
|---|---|---|---|
| *Conditional* | | | |
| EBM [11] | 8.30 | 37.9 | |
| JEM [17] | 8.76 | 38.4 | |
| BigGAN [3] | 9.22 | 14.73 | |
| StyleGAN2 + ADA (v1) [29] | **10.06** | **2.67** | |
| *Unconditional* | | | |
| Diffusion (original) [53] | | | ≤ 5.40 |
| Gated PixelCNN [59] | 4.60 | 65.93 | 3.03 (2.90) |
| Sparse Transformer [7] | | | **2.80** |
| PixelIQN [43] | 5.29 | 49.46 | |
| EBM [11] | 6.78 | 38.2 | |
| NCSNv2 [56] | | 31.75 | |
| NCSN [55] | 8.87 ± 0.12 | 25.32 | |
| SNGAN [39] | 8.22 ± 0.05 | 21.7 | |
| SNGAN-DDLS [4] | 9.09 ± 0.10 | 15.42 | |
| StyleGAN2 + ADA (v1) [29] | **9.74** ± 0.05 | 3.26 | |
| Ours ($`L`$, fixed isotropic $`\Sigma`$) | 7.67 ± 0.13 | 13.51 | ≤ 3.70 (3.69) |
| **Ours ($`L_{\text{simple}}`$)** | 9.46 ± 0.11 | **3.17** | ≤ 3.75 (3.72) |

**Parameterization / objective ablation (§4.2, Table 2).** Predicting $`\tilde\mu`$ works well *only* when trained on the true variational bound, not on unweighted MSE; **learning** the reverse variances (a parameterized diagonal $`\Sigma_\theta`$) gave **unstable training** and poorer samples than fixed variances; and predicting $`\epsilon`$ performs about as well as predicting $`\tilde\mu`$ when trained on the variational bound **with fixed variances**, but **much better** with the simplified objective — the paper's own scoping, which matters because on the *learned diagonal* $`\Sigma`$ row of the same table $`\tilde\mu`$ scores 7.28±0.10 / 23.69 while $`\epsilon`$ is blank. Blank entries were unstable to train and gave poor samples with out-of-range scores. (In the last row of the table the paper prints a tilde over the first $`\epsilon`$; it marks the row as $`L_{\text{simple}}`$, whose definition in Eq. 14 has none.)

**Table 2 — Unconditional CIFAR10 reverse-process parameterization and objective ablation.**

| Objective | IS | FID |
|---|---|---|
| *$`\tilde\mu`$ prediction (baseline)* | | |
| $`L`$, learned diagonal $`\Sigma`$ | 7.28 ± 0.10 | 23.69 |
| $`L`$, fixed isotropic $`\Sigma`$ | 8.06 ± 0.09 | 13.22 |
| $`\lVert\tilde\mu-\tilde\mu_\theta\rVert^2`$ | — | — |
| *$`\epsilon`$ prediction (ours)* | | |
| $`L`$, learned diagonal $`\Sigma`$ | — | — |
| $`L`$, fixed isotropic $`\Sigma`$ | 7.67 ± 0.13 | 13.51 |
| $`\lVert\epsilon-\epsilon_\theta\rVert^2`$ ($`L_{\text{simple}}`$) | **9.46 ± 0.11** | **3.17** |

**Progressive coding (§4.3).** The train–test NLL gap is **at most 0.03 bits/dim**, comparable to the gaps reported for other likelihood-based models, which the authors read as a sign that the model is not overfitting. Treating $`L_1+\dots+L_T`$ as rate and $`L_0`$ as distortion, the best-sample model has a **rate of 1.78 bits/dim and a distortion of 1.97 bits/dim**, i.e. a root-mean-squared error of **0.95 on a 0–255 scale** — **more than half** the lossless codelength describes imperceptible distortions. The lossless codelengths beat the large estimates reported for energy-based models / score matching via annealed importance sampling, but are **not competitive** with other likelihood-based models. A progressive lossy-compression scheme (Algorithms 3–4) and a progressive-generation view (large-scale features appear first, details last) accompany this — though the authors stress the compression scheme is **only a proof of concept**, depending on minimal random coding that is "not tractable for high dimensional data," and so is "not yet" a practical compression system. The rate–distortion detail is in **Table 4** (e.g. at reverse-process time $`1000`$: rate $`1.77581`$ bits/dim, distortion RMSE $`0.95136`$; at time $`900`$ the rate is already down to $`0.11994`$ and the RMSE at $`12.02277`$; towards time $`100`$ the rate goes to zero and the RMSE rises to $`67.60125`$).

**Connection to autoregressive decoding (§4.3, Eq. 16).** Rewriting the bound as $`L=D_{\mathrm{KL}}(q(x_T)\|p(x_T))+\mathbb{E}_q[\sum_{t\ge1}D_{\mathrm{KL}}(q(x_{t-1}\mid x_t)\|p_\theta(x_{t-1}\mid x_t))]+H(x_0)`$ the authors consider a special case: $`T`$ equal to the number of data coordinates, a forward process that masks out one coordinate at each step, a blank image as the end point and, "for the sake of argument", a fully expressive reverse step. Training this particular diffusion is training an autoregressive model. They therefore interpret the Gaussian diffusion model as "a kind of autoregressive model with a generalized bit ordering that cannot be expressed by reordering data coordinates". Its length need not equal the data dimension ($`T=1000`$ is less than $`32\times32\times3=3072`$), and it "can be made shorter for fast sampling or longer for model expressiveness".

**LSUN $`256\times256`$ (Table 3).** Sample quality similar to ProgressiveGAN according to the abstract; by FID, DDPM is better on Bedroom and Cat and worse on Church, and StyleGAN is better on all three. Scores marked $`^\ast`$ are reported by StyleGAN2 as baselines; others by their respective authors.

**Table 3 — FID scores for LSUN $`256\times256`$ datasets.**

| Model | LSUN Bedroom | LSUN Church | LSUN Cat |
|---|---|---|---|
| ProgressiveGAN [27] | 8.34 | 6.42 | 37.52 |
| StyleGAN [28] | **2.65** | 4.21$`^\ast`$ | 8.53$`^\ast`$ |
| StyleGAN2 [30] | – | **3.86** | **6.93** |
| Ours ($`L_{\text{simple}}`$) | 6.36 | 7.89 | 19.75 |
| Ours ($`L_{\text{simple}}`$, large) | 4.90 | – | – |

**Interpolation (§4.4).** Encoding two images to a shared timestep $`t`$ with $`q`$, linearly interpolating the latents, and decoding with the reverse process yields smooth, plausible interpolations of pose, skin tone, hairstyle, expression, and background — **but not eyewear**, the paper's own stated exception; larger $`t`$ gives coarser, more varied interpolations (novel samples at $`t=1000`$).

## Figures

> **All 19 figures of the paper are embedded.** Each is a crop of a rendered page; the manifest (`wiki/source-figures/src-ddpm-2020/manifest.json`) records the page and the place of each. *(The images are taken from the paper and shown here to explain and discuss it: the authors' diagram, plots and generated samples, and also images from the data sets, for example the training images in the nearest-neighbour panels of Figures 12 and 15.)*

- **Figure 1 — headline samples.** Generated samples on CelebA-HQ $`256\times256`$ (left: a $`2\times2`$ block of high-fidelity faces) and unconditional CIFAR10 (right: a dense grid of $`32\times32`$ samples). The paper's opening qualitative result.
  ![Figure 1 — CelebA-HQ and CIFAR10 generated samples](../figures/src-ddpm-2020/fig-01-page-1.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 1 (p.1).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — the directed graphical model.** The chain $`x_T\to\cdots\to x_t\to x_{t-1}\to\cdots\to x_0`$ with the learned reverse transition $`p_\theta(x_{t-1}\mid x_t)`$ (solid straight arrow, generative direction) and the fixed forward transition $`q(x_t\mid x_{t-1})`$ (dashed curved arrow, noising direction); the thumbnails below the chain (under $`x_T`$, $`x_{t-1}`$ and $`x_0`$; $`x_t`$ carries none) show the denoising trajectory from noise to a clean face. The single most important schematic — the structure underlying all of **Method**.
  ![Figure 2 — the directed graphical model](../figures/src-ddpm-2020/fig-02-page-2.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 2 (p.2).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — LSUN Church samples (FID 7.89).** Two rows of generated church / cathedral exteriors. Some samples carry faint residual stock-photo watermark text (at least one is clearly visible in the source render). *Reading, not a source claim:* the natural explanation is that the model reproduces watermarks present in the LSUN training images, but the paper neither notes the watermarks nor accounts for them.
  ![Figure 3 — LSUN Church samples](../figures/src-ddpm-2020/fig-03-page-6.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 3 (p.6).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 4 — LSUN Bedroom samples (FID 4.90, large model).** Two rows of generated bedroom interiors from the larger LSUN-Bedroom model — at FID 4.90, DDPM's lowest LSUN $`256\times256`$ FID in the paper (Table 3). The paper never sets this beside its CIFAR10 figure, and Appendix B records that the two were computed with different reference implementations — for FID, the original TTUR code on CIFAR10 and code from the StyleGAN2 repository on LSUN — and the data sets differ, so the two numbers do not form a ranking.
  ![Figure 4 — LSUN Bedroom samples](../figures/src-ddpm-2020/fig-04-page-6.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 4 (p.6).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 5 — rate–distortion vs. time.** Three plots for unconditional CIFAR10 (test set): (left) **distortion** (RMSE on a $`[0,255]`$ scale) falls throughout as the number of reverse-process steps $`T-t`$ increases, fastest in the first steps; (middle) **rate** (bits/dim) stays near zero until a sharp rise in the final steps; (right) the **distortion–rate curve** drops steeply in the low-rate region — most bits buy imperceptible detail. Table 4 lists the values at ten time points.
  ![Figure 5 — rate-distortion vs time](../figures/src-ddpm-2020/fig-05-page-7.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 5 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 6 — progressive generation.** Four rows, each showing the predicted $`\hat{x}_0`$ over the course of the reverse process (left = early, right = final), going from a noise-like picture through a blur to a sharp CIFAR10 image. Large-scale features appear first; details appear last.
  ![Figure 6 — CIFAR10 progressive generation](../figures/src-ddpm-2020/fig-06-page-7.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 6 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 7 — shared-latent samples.** When several runs are conditioned on the **same latent** $`x_t`$, the resulting CelebA-HQ $`256\times256`$ samples (so the caption; Appendix D writes "CelebA") share high-level attributes. Appendix D qualifies this: split right after the prior draw at $`x_T`$ ($`t=1000`$), "the samples differ significantly"; split "after more steps", they share "gender, hair color, eyewear, saturation, pose and facial expression". Within each labelled group the bottom-right quadrant is the conditioning $`x_t`$; the other quadrants are independent draws from $`p_\theta(x_0\mid x_t)`$, sharing fewer features the larger $`t`$ is.
  ![Figure 7 — shared-latent CelebA-HQ samples](../figures/src-ddpm-2020/fig-07-page-7.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 7 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 8 — interpolation (500 timesteps).** Left: a schematic contrasting **pixel-space** interpolation (off the image manifold) with **denoised latent-space** interpolation (encode each image to its own latent at the same timestep, $`x_t`$ and $`x'_t`$, interpolate the two, then decode). Right: rows of CelebA-HQ interpolations with columns labelled Source, Rec., $`\lambda=0.1\ldots0.9`$, Rec., Source — smoothly morphing pose, skin tone, hairstyle, and background.
  ![Figure 8 — CelebA-HQ interpolations](../figures/src-ddpm-2020/fig-08-page-8.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 8 (p.8).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 9 — coarse-to-fine interpolations.** A grid whose columns are the interpolation coefficient (Source, Rec., $`\lambda=0.1\ldots0.9`$, Rec., Source) and whose rows are the **number of diffusion steps applied before latent mixing** (1000 steps at top down to 0 steps at bottom). More steps → coarser, more-varied interpolations; 0 steps is plain pixel-space mixing (ghosted blends).
  ![Figure 9 — coarse-to-fine interpolations](../figures/src-ddpm-2020/fig-09-page-16.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 9 (p.16).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 10 — progressive sampling quality over time.** Two plots for unconditional CIFAR10: (left) **Inception Score** rises and (right) **FID** falls as the reverse process proceeds ($`T-t`$ on the x-axis) — sample quality improves sharply over the middle of the reverse process. **Not monotonically**, though: the FID panel *rises* over the first ~100 steps before turning over. The paper's caption claims only "progressive sampling quality over time". The quantitative companion to Figure 6's qualitative view, and like it, plotted on the $`\hat{x}_0`$ prediction.
  ![Figure 10 — progressive sampling quality](../figures/src-ddpm-2020/fig-10-page-16.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 10 (p.16).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 11 — CelebA-HQ generated samples.** A full-page grid of uncurated CelebA-HQ $`256\times256`$ samples.
  ![Figure 11 — CelebA-HQ generated samples](../figures/src-ddpm-2020/fig-11-page-17.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 11 (p.17).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 12 — CelebA-HQ nearest neighbours.** Two panels — (a) **pixel-space** and (b) **Inception-feature-space** nearest neighbours, computed on a $`100\times100`$ crop around the faces. The leftmost column of each row is a generated sample; the remaining columns are its nearest training-set images. Such pictures show whether a sample is a mere copy of a training image. The paper does not discuss this figure itself; §4.3 only points to the nearest-neighbour pictures of Appendix D where it says that its CIFAR10 model is not overfitting.
  ![Figure 12 — CelebA-HQ nearest neighbours](../figures/src-ddpm-2020/fig-12-page-18.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 12 (p.18).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 13 — CIFAR10 generated samples.** A full-page dense grid of unconditional CIFAR10 samples.
  ![Figure 13 — CIFAR10 generated samples](../figures/src-ddpm-2020/fig-13-page-19.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 13 (p.19).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 14 — CIFAR10 progressive generation (extended).** A large grid where each row is a full reverse-process trajectory, progressing left to right to the final sample. As in Figure 6 — of which this is the paper's own "extended samples" version — what is plotted is the **$`\hat{x}_0`$ prediction** at each step, not $`x_t`$ itself; the leftmost columns look like noise although they are predictions and not the Gaussian noise that the chain starts from. *Reading, not a source claim:* at large $`t`$ there is almost nothing in the input from which the image could be predicted.
  ![Figure 14 — CIFAR10 progressive generation (extended)](../figures/src-ddpm-2020/fig-14-page-20.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 14 (p.20).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 15 — CIFAR10 nearest neighbours.** Two panels — (a) pixel-space and (b) Inception-feature-space nearest neighbours; leftmost column generated, remaining columns the closest training images (the CIFAR10 counterpart to Figure 12). §4.3 points to these pictures where it says that the model is not overfitting.
  ![Figure 15 — CIFAR10 nearest neighbours](../figures/src-ddpm-2020/fig-15-page-21.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 15 (p.21).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 16 — LSUN Church generated samples (FID 7.89).** A full-page grid of generated church / cathedral exteriors (a few again show faint residual watermark artifacts).
  ![Figure 16 — LSUN Church generated samples](../figures/src-ddpm-2020/fig-16-page-22.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 16 (p.22).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 17 — LSUN Bedroom generated samples (large model, FID 4.90).** A full-page grid of bedroom interiors from the larger model.
  ![Figure 17 — LSUN Bedroom samples (large)](../figures/src-ddpm-2020/fig-17-page-23.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 17 (p.23).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 18 — LSUN Bedroom generated samples (small model, FID 6.36).** The same scene category from the smaller model, at FID 6.36 against the larger model's 4.90 (Table 3). The paper does not attribute the gap, and its own appendix supplies a confound running the other way: the two differ in filter count (114M vs ≈256M parameters) **and** in training length, and it is the *smaller* model that trained more than twice as long (2.4M vs 1.15M steps).
  ![Figure 18 — LSUN Bedroom samples (small)](../figures/src-ddpm-2020/fig-18-page-24.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 18 (p.24).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 19 — LSUN Cat generated samples (FID 19.75).** A full-page grid of generated cats. Its FID is the highest of the three LSUN categories the paper reports for this model. *Reading, not a source claim:* many samples are visibly malformed, which is consistent with that FID — but the paper's caption asserts only the category and the score, and never ranks the categories by difficulty.
  ![Figure 19 — LSUN Cat generated samples](../figures/src-ddpm-2020/fig-19-page-25.png)
  *Source: Ho et al. (2020), "Denoising Diffusion Probabilistic Models", Fig 19 (p.25).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*


## Key innovation

Take the diffusion-model framework of Sohl-Dickstein et al. (2015) — a *fixed* forward Markov chain that gradually Gaussian-noises the data, and a *learned* reverse Markov chain that denoises it — and make it generate high-quality images through three coupled design choices: (1) **fix** the forward variance schedule and the reverse variances $`\sigma_t^2`$, so that only the mean of the reverse step is learned; (2) reparameterize the reverse mean as **$`\epsilon`$-prediction** — train a U-Net to predict the noise $`\epsilon`$ mixed into $`x_t`$ (the single Eq. 4 draw that separates $`x_t`$ from $`x_0`$, not just one step's increment) rather than the denoised image or the posterior mean; and (3) train on the **simplified objective $`L_{\text{simple}}`$**, a plain $`\|\epsilon-\epsilon_\theta\|^2`$ that the paper calls a *weighted* variational bound because it drops the weights of Eq. 12; with the noise schedule used here this gives less weight to the low-noise steps. (The grouping into three is this page's.) On the side of theory, the paper connects two lines of work: with $`\epsilon`$-prediction, a term of the variational bound (Eq. 12) resembles **denoising score matching** over multiple noise scales, so that optimizing such an objective is **equivalent to variational inference for a sampler that resembles Langevin dynamics**. The empirical payoff: a FID on unconditional CIFAR10 at the level of the best unconditional GAN in the paper's table, with **non-adversarial** training.

## Lineage

**Grew out of**

- Vincent, 2011, A connection between score matching and denoising autoencoders (`vincent2011scorematching`; idea; no page here). For: Training on a weighted variational bound designed according to the connection. Kept: Denoising score matching as the training principle. Changed: Applied over the noise levels of a diffusion process and derived from its variational bound. “reveals an equivalence with denoising score matching over multiple noise levels during training and with annealed Langevin dynamics during sampling (Section 3.2) \[55, 61\].” (PDF p. 2)
- Sohl-Dickstein, 2015, Deep unsupervised learning using nonequilibrium thermodynamics (`sohldickstein2015diffusion`; method; no page here). For: Diffusion probabilistic models that generate high quality samples. Kept: The model class: a fixed chain that gradually adds noise, a learned chain that reverses it, and training on the variational bound. Changed: Forward variances are fixed to constants, the reverse mean predicts the added noise, and a simplified weighted bound is used for training. “This paper presents progress in diffusion probabilistic models \[53\].” (PDF p. 2)
- [NCSN](src-ncsn-2019.md) (`song2019ncsn`; method). For: Training on a weighted variational bound; the noise-predicting parameterization. Kept: Denoising score matching over many noise levels, its loss weighting, and sampling by Langevin-like steps. Changed: Derived as a variational bound of a diffusion model, so the sampler itself is trained and its coefficients follow from the noise schedule. “reveals an equivalence with denoising score matching over multiple noise levels during training and with annealed Langevin dynamics during sampling (Section 3.2) \[55, 61\].” (PDF p. 2)
- Song, 2020, Improved techniques for training score-based generative models (NCSNv2) (`song2020ncsnv2`; idea; no page here). For: A parameterization that makes diffusion models equivalent to denoising score matching with Langevin dynamics. Kept: Denoising score matching over multiple noise levels, with annealed Langevin dynamics for sampling. Changed: Connected to diffusion models: a certain parameterization of the diffusion model reveals an equivalence with this training and sampling. “establishes a connection between diffusion models and denoising score matching over multiple noise levels with annealed Langevin dynamics for sampling \[55, 56\].” (PDF p. 8)

**Source not named**

- Progressive lossy decompression as a generalisation of autoregressive decoding: no work is named as the origin of the scheme, but the paper says that its argument on progressive decoding can be seen in convolutional DRAW (Gregor 2016) and related models (Nichol 2020); minimal random coding is only assumed as a procedure.
- Fixed forward variances and the discrete decoder: own choices, the latter only called similar to earlier ones.

**Led to**

- [Latent diffusion (Stable Diffusion)](src-stable-diffusion-2022.md) (method)

## Connections

- [src-ncsn-2019](src-ncsn-2019.md) (builds-on) NCSN: DDPM connects its training objective to the denoising method used by NCSN, which learns from data at several noise levels. The two methods weight training errors similarly, and DDPM trains its sampler directly.
- [src-stylegan-2019](src-stylegan-2019.md) (uses) StyleGAN: DDPM uses StyleGAN’s code to prepare the LSUN images and compares its image quality with StyleGAN’s. Some StyleGAN scores come from baselines reported by StyleGAN2.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The network is told how far the noising has gone by the Transformer's sine and cosine signal, which there marks the position of a token (a word or piece of a word) in the text. Self-attention is also used inside the network.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: The network that learns to undo the noise is a U-Net with self-attention. A U-Net first contracts the image to capture its context and then expands it again, which allows it to locate things precisely.
- [src-vae-2013](src-vae-2013.md) (compares-with) VAE: Both turn data into hidden variables and learn the way back. In a VAE the first step is learned together with the second; in a diffusion model it is fixed and only adds noise, until almost nothing of the data is left.
- [diffusion-process](../concepts/diffusion-process.md) (applies) Diffusion process: The whole method rests on this idea, taken over from earlier work: noise is added to the data step by step until the signal is destroyed, and a network learns to reverse the steps, so that new samples can be made.
- [src-gan-2014](src-gan-2014.md) (cites) GAN: The paper names GANs as one of the established families of image generators and shows that diffusion models can make images of high quality too. A GAN trains a generator against a second network that tries to tell its output from real data.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (treated-in) GAN, VAE and diffusion: Sets this work beside others on the same question.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (led-to) Latent diffusion (Stable Diffusion): A later paper whose core contribution grew out of this one.
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (later-work) AI virtual cell: A later review that describes this work.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that takes something from this work into its own.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that sets itself beside this work.
- [src-elf-2026](src-elf-2026.md) (later-work) ELF: A later paper that sets itself beside this work.
- [src-weight-space-programming-2026](src-weight-space-programming-2026.md) (later-work) Weight-space programming: A later paper that takes something from this work into its own.

## Common confusions

- **The forward process is FIXED, not learned.** Unlike a VAE's learned encoder, $`q(x_t\mid x_{t-1})`$ has *no learnable parameters* (the $`\beta_t`$ are fixed constants — they *could* be learned by reparameterization, but DDPM chooses not to) — only the reverse process $`p_\theta`$ is trained. This is why $`L_T`$ is a constant and is dropped.
- **$`\epsilon`$-prediction vs $`x_0`$-prediction vs $`\mu`$-prediction.** These are three algebraically-linked parameterizations of the *same* reverse step. Predicting the **noise $`\epsilon`$** is the one that works best with $`L_{\text{simple}}`$; predicting $`x_0`$ directly gave worse sample quality "early in our experiments" (not a Table 2 ablation); predicting the posterior mean $`\tilde\mu`$ only matched $`\epsilon`$-prediction on the *true* variational bound with fixed variances (Table 2). "Predict the noise" ≠ "predict the clean image," even though each can be recovered from the other.
- **$`L_{\text{simple}}`$ is NOT the exact variational bound.** The per-term weights of Eq. 12 are dropped, and for that reason the paper calls $`L_{\text{simple}}`$ a "weighted variational bound"; with the noise schedule used here the small-$`t`$ terms then count less than in the true bound. It gives **better samples but slightly worse codelengths** than the true bound (Table 1: FID 3.17 against 13.51, at most 3.75 against at most 3.70 bits/dim on the test set).
- **$`\alpha_t`$ vs $`\bar\alpha_t`$.** $`\alpha_t:=1-\beta_t`$ is the *single-step* retention; $`\bar\alpha_t:=\prod_{s=1}^{t}\alpha_s`$ is the *cumulative* retention that appears in the closed-form marginal (Eq. 4). Easy to conflate; they play different roles.
- **The sampling noise $`\sigma_t`$ is fixed, not learned.** $`\Sigma_\theta=\sigma_t^2 I`$ uses preset constants ($`\beta_t`$ or $`\tilde\beta_t`$); *learning* it was unstable (Table 2).
- **"Diffusion" names the forward (noising) direction; generation runs the reverse.** The generative model is the *reverse* chain $`p_\theta`$; the "diffusion" is the corruption it learns to undo.
- **Diffusion model vs score-based model.** DDPM (discrete-time, variational/likelihood view) and NCSN (denoising score matching with annealed Langevin sampling, the score view) are *different models*. The paper shows that under the $`\epsilon`$-prediction parameterization DDPM's training objective resembles denoising score matching over multiple noise levels and its sampler resembles annealed Langevin dynamics: "a certain weighted form of denoising score matching is the same as variational inference to train a Langevin-like sampler" (§5). DDPM still differs from NCSN in architecture, forward process, prior and sampler coefficients (Appendix C), and it admits straightforward log-likelihood evaluation (§5).
- **$`T`$ is a design choice, not the data dimension.** Here $`T=1000`$, less than the data dimension ($`32\times32\times3=3072`$ for CIFAR10; far less than $`256\times256\times3`$ for the larger images); the autoregressive-decoding analogy (§4.3) sets $`T`$ = data dimension as a thought experiment. Note where the paper's own "for the sake of argument" hedge sits: not on that choice of $`T`$, but on the *further* assumption it makes alongside it — "taking $`p_\theta(x_{t-1}\mid x_t)`$ to be a fully expressive conditional distribution".

## Glossary terms

- **Diffusion (forward) process $`q`$** — the fixed Markov chain $`q(x_t\mid x_{t-1})=\mathcal{N}(\sqrt{1-\beta_t}\,x_{t-1},\beta_t I)`$ that gradually adds Gaussian noise (Eq. 2); has no learnable parameters.
- **Reverse process $`p_\theta`$** — the learned Markov chain $`p_\theta(x_{t-1}\mid x_t)=\mathcal{N}(\mu_\theta,\Sigma_\theta)`$ that denoises back toward data (Eq. 1).
- **Variance schedule $`\beta_t`$** — the per-step forward noise variances; here linear from $`10^{-4}`$ to $`0.02`$.
- **$`\alpha_t,\ \bar\alpha_t`$** — $`\alpha_t:=1-\beta_t`$ (single-step), $`\bar\alpha_t:=\prod_{s=1}^{t}\alpha_s`$ (cumulative).
- **Closed-form marginal (Eq. 4)** — $`q(x_t\mid x_0)=\mathcal{N}(\sqrt{\bar\alpha_t}\,x_0,(1-\bar\alpha_t)I)`$, letting one sample $`x_t`$ from $`x_0`$ in one step.
- **Forward-process posterior** — $`q(x_{t-1}\mid x_t,x_0)=\mathcal{N}(\tilde\mu_t,\tilde\beta_t I)`$ (Eqs. 6–7); the tractable Gaussian target the reverse step is matched against.
- **$`\epsilon`$-prediction** — parameterizing $`\mu_\theta`$ via a network $`\epsilon_\theta`$ that predicts the added noise (Eq. 11), turning the loss into noise-MSE.
- **Variational bound $`L`$ ($`L_T`$, $`L_{t-1}`$, $`L_0`$)** — the variational bound on negative log-likelihood (Eqs. 3, 5), an upper bound that training minimizes (the negative of the VAE's ELBO); $`L_T`$ constant, $`L_{t-1}`$ the denoising KL terms, $`L_0`$ the negative log-likelihood of the image under the discrete decoder. DDPM's best samples come from a reweighted form of it, $`L_{\text{simple}}`$.
- **$`L_{\text{simple}}`$ (Eq. 14)** — the unweighted $`\mathbb{E}_{t,x_0,\epsilon}\|\epsilon-\epsilon_\theta(\cdot)\|^2`$ objective; the paper's "weighted variational bound", favoring sample quality.
- **Denoising score matching / annealed Langevin dynamics** — the *score* is the direction in which the data density rises most steeply; denoising score matching learns it by having a network undo added noise, and annealed Langevin dynamics samples by many small noisy steps along it, from high noise levels to low ones (background, not explained in the paper). This is the score-based approach (as in NCSN) that DDPM's $`\epsilon`$-prediction objective is shown to connect to (a certain weighted form of denoising score matching); sampling resembles Langevin dynamics with $`\epsilon_\theta`$ as a learned gradient of the data density.
- **Reparameterization $`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon`$** — the trick (from Eq. 4) used to express the noised sample and derive $`L_{\text{simple}}`$.

## Quotes

- "We present high quality image synthesis results using diffusion probabilistic models, a class of latent variable models inspired by considerations from nonequilibrium thermodynamics." (Abstract, p.1)
- "A diffusion probabilistic model (which we will call a 'diffusion model' for brevity) is a parameterized Markov chain trained using variational inference to produce samples matching the data after finite time." (§1, p.2)
- "We obtained our best sample quality results using this parameterization (Section 4.2), so we consider this equivalence to be one of our primary contributions." (§1, p.2)
- "Despite their sample quality, our models do not have competitive log likelihoods compared to other likelihood-based models (our models do, however, have log likelihoods better than the large estimates annealed importance sampling has been reported to produce for energy based models and score matching [11, 55])." (§1, p.2)
- "We have shown that the $`\epsilon`$-prediction parameterization both resembles Langevin dynamics and simplifies the diffusion model's variational bound to an objective that resembles denoising score matching." (§3.2, p.4)
- "We set $`T=1000`$ for all experiments ... We set the forward process variances to constants increasing linearly from $`\beta_1=10^{-4}`$ to $`\beta_T=0.02`$." (§4, p.5)

## Open Questions
- DDPM's log-likelihoods are not competitive with other likelihood-based models, and most codelength is "imperceptible" detail — is the lossy-compression / inductive-bias framing (§4.3) the right lens, or a limitation that later work (improved DDPM with learned variances, variational diffusion models) closes? *(The later work is background, not from the paper.)*
- The reverse variances $`\sigma_t^2`$ are fixed; in the paper's ablation, learning them led to unstable training and poorer samples (§4.2). Later work by Nichol & Dhariwal learned them successfully *(post-publication context, not from the paper)*. What changed?
- $`T=1000`$ sequential sampling steps take time: the paper reports 17 seconds for a batch of 256 CIFAR10 images and 300 seconds for a batch of 128 images of $`256\times256`$, on hardware similar to 8 V100 GPUs, and notes that diffusions "can be made shorter for fast sampling". DDIM and later fast samplers cut the number of steps drastically *(post-publication context, not from the paper)*. How much quality does a shorter chain cost?
- What the authors leave open: a more powerful decoder for the last step (§3.3), and the use of diffusion models for other kinds of data and as parts of other systems (§6). Under *Broader Impact* they name misuse for fake images, the biases of data sets collected from the internet, and possible uses in data compression and representation learning.
- The $`\epsilon`$-prediction ↔ denoising-score-matching equivalence (§3.2) is the conceptual bridge to the later score-SDE framework of Song et al. *(post-publication context, not from the paper)*; a comparison page tying DDPM, NCSN, and score-SDEs together would be valuable.
- For diffusion's place among generative paradigms, see the comparison page [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) ([src-gan-2014](src-gan-2014.md), [src-vae-2013](src-vae-2013.md), src-ddpm-2020).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-20 — figure backfill (continuation of the 2026-06-17 Figure-2 pass): embedded the remaining **18 figures** — Figs 1 and 3–19 — into `## Figures`, bringing coverage to **all 19** of the paper's figures and retiring the manifest's "deferred until a working extraction path exists" caveat. Each crop was captured via the poppler `pdftoppm` (200 DPI) rasterize-then-Pillow-crop fallback (Docling defeated this image-dense PDF at ingest: `docling_parse` `std::bad_alloc`; `pypdfium2` timeout >460s) and **visually verified (Read) against the source page render before its description was written**; `manifest.json` rebuilt to 19 entries with verbatim captions (math glyphs dropped by the PDF text layer — the × sign and the x̂ accent — restored to their canonical printed form, verified against the render; FID values 7.89 / 4.90 / 6.36 / 19.75 cross-checked against Table 3). The original Figure-2 file `fig-01-page-2.png` was renamed `fig-02-page-2.png` for label-based naming consistency. No fact, number, equation, or attribution changed. Non-cosmetic edit to an `ai-verified` page (editor-requeue duty, CLAUDE.md §6): `last_updated` bumped 2026-06-17 → 2026-06-20, the five AI-audit fields preserved, status unchanged (`ai-verified`); a `stale-reverify` entry appended to `_meta/ingest-pipeline/pending-verification-queue.md` (drain via a full re-audit Gate 1+2 + `--gate3`).
- [reaudit] 2026-06-21 — recovery-sweep full re-audit (this session), draining the 2026-06-20 figure-backfill `stale-reverify` entry. **Gate 1+2 `019ee7ff`**: Gate 1 R1–R7 = 0 Critical / 0 Major / 6 non-blocking Minor (incl. the three stale forward-link caveats below + minor calibration/style nits); **R6 figure/caption fidelity = 19/19 figures visually re-verified** against the source PDF render (every crop, description, FID caption 7.89/4.90/6.36/19.75, and the Fig-2 arrow semantics confirmed). Gate 2 codex(gpt-5.5)/MODEL=GPT-5 Codex **VERDICT CLEAN** (verified=45, 0 mismatch, 0 EXTRACTION-SUSPECT, 6 benign not-in-source) — re-verified every FID/IS/NLL/rate–distortion number, the full config (`T=1000`, β-schedule $`10^{-4}\!\to\!0.02`$, params 35.7M/114M/≈256M, Adam lr $`2\!\times\!10^{-4}`$, EMA 0.9999, dropout 0.1, $`16\times16`$ self-attention), `arxiv_id` 2006.11239, and all attributions (Sohl-Dickstein ref [53]; VAE ref [33]; U-Net ref [48]; NCSN refs [55,56]; Vincent ref [61]; Transformer ref [60]; the "$`\epsilon`$-prediction ↔ denoising-score-matching equivalence = one of our primary contributions" claim). **Gate 3 `aacb3894`**: PASS (0 Critical / 3 Major / 2 Minor) — teaching layer accurate, both epidemiology/biostatistics analogies sound and explicitly flagged as analogies, all 11 wikilinks resolve to `ai-verified` pages, no cross-page contradiction. The 3 Majors are exactly the known **stale forward-link caveats** (the "Why it mattered" tutor bullet, the `## Lineage` Led-to line, and the `## Connections` descendants line), now **fixed** — `src-stable-diffusion-2022` and `src-dit-2023` are both `ai-verified`, so the "may not yet exist / are queued" hedges were removed/corrected. No fact, number, equation, citation, or attribution changed. `audited_on` + `cross_model_verified_on` refreshed → 2026-06-21; `last_updated` → 2026-06-21 (the caveat fixes are content edits); five AI-audit fields preserved; status unchanged (`ai-verified`). The `pending-verification-queue.md` entry marked **resolved**. Reports: `_meta/audit-reports/2026-06-21-0334-src-ddpm-2020-reaudit.md`, `_meta/audit-reports/2026-06-21-0335-src-ddpm-2020-gate3-reaudit.md`.
- 2026-10-07 — **`cross-verified → draft`** under the held-trusted Step-6 `rejected` terminal (ADR 0016), on the owner's ruling ② A of 2026-10-06 (`_meta/audit-simplification-manifests/I2.md`: a Step-6 `rejected` gets one disconfirmation attempt, then auto-demotes). The held-trusted drain of queue row 498 ran re-audit #1 (run `20261007T041957Z-6b95ac24`), whose scripted tally is `rejected` 3 Critical / 11 Major / 42 Minor (Critical ≥ 3). The three Criticals: L42 says the paper "reserves the word *unstable* for the learned-variance alternatives it rejects", but the paper also calls a fixed-variance Table 2 row and its own 256×256 models unstable; L173 places Figure 2's thumbnails under x_t, x_{t-1} and x_0 with none under x_T, where the figure has them under x_T, x_{t-1} and x_0 with none under x_t (and the p_θ arrow is straight, not curved); and L264 says the DiT paper "cites ref [19] only historically", which every version of the vault's DiT page contradicts (the DiT PDF itself was not read in this run). All three were confirmed by independent V-rounds, and the one Step-6 disconfirmation attempt upheld all three, while noting that the verdict rests on a count of exactly three and that "if R5-1 were re-banded Major the verdict would fall to needs-fix". Five AI-audit fields stripped. No page cites this one through `lineage:` or `sources:`. Report `_meta/audit-reports/2026-10-07-0544-src-ddpm-2020-reaudit1.md`. Closed by demotion, not by factual clearance; re-promotion goes through a normal audit.

</details>

