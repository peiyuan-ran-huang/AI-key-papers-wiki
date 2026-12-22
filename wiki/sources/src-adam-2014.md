---
title: "Adam: A method for stochastic optimization"
type: source
tags: [optimization, gradients, momentum, learning-rate, CNN]
created: 2026-11-26
last_updated: 2026-12-14
status: cross-verified
sources: [kingma2015adam]
citation_key: kingma2015adam
arxiv_id: "1412.6980"
url: https://arxiv.org/abs/1412.6980v5
year: 2015
venue: ICLR
category: cv
architecture_family: other
paradigm: other
task: stochastic-optimization
key_innovation: "Adam divides a running estimate of the gradient's mean (first moment) by the square root of a running estimate of its uncentered second moment, with corrections for their zero initialization."
lineage: [duchi2011adaptive, tieleman2012rmsprop]
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 3ac3b840 + Claude FIX-1): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-12-14-0603-src-adam-2014.md
cross_model_verified_on: 2026-12-14
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Adam: A Method for Stochastic Optimization (2015)

## TL;DR

Diederik P. Kingma and Jimmy Lei Ba propose Adam, a first-order optimizer for noisy objectives. It uses recent gradients to estimate a direction of travel and the size of the gradients in each parameter coordinate, then corrects the running estimates for their zero start (Algorithm 1, §§1–3).

This page follows the ICLR 2015 paper stamped **arXiv:1412.6980v5, 23 Apr 2015**, including §9. The first arXiv posting was in 2014. [Version-pinned arXiv record](https://arxiv.org/abs/1412.6980v5) · [University of Amsterdam conference record](https://dare.uva.nl/id/a20791d3-1aff-464a-8544-268383c33a75)

## 🎓 For the newcomer

- **Intuition.** Imagine adjusting several model coefficients after each small batch of data. For each coefficient, Adam asks whether its recent gradients agree on a direction and how large those gradients have been. Gradients that alternate in sign can cancel in the direction estimate while still contributing to the squared-gradient average. That combination can produce a smaller update.
- **Prerequisites.** A gradient gives the local slope of a loss with respect to each parameter. A minibatch uses part of the training data to approximate that slope. [Dropout](../concepts/dropout.md) gives a second source of gradient variability in the paper, which applies it to the input features in the IMDB experiment and to the input and fully connected layers in the CNN experiment (§§6.1, 6.3). [Convolution](../concepts/convolution.md) covers the operation in the CNN experiment; the paper itself notes that weight sharing in CNNs results in vastly different gradients in different layers (§6.3). An exponential moving average gives more weight to recent observations.
- **Analogy.** Suppose you fit a large prediction model on successive batches of health records. A coefficient for a rare diagnosis might receive an informative gradient in only some batches. Think of two running summaries for that coefficient, one of signed changes and one of their squared size. The first can distinguish repeated directional evidence from cancellation. The analogy concerns numerical fitting, and the optimizer's gradient history does not quantify a clinical effect or its uncertainty.
- **Why it mattered.** The paper tests the same update rule on a convex classifier, multilayer and convolutional networks, and a variational autoencoder (§6). In the convolutional network the authors find that the second-moment estimate becomes dominated by $`\epsilon`$ and that reducing minibatch variance through the first moment contributes to the speed-up, so the paper does not show the second-moment scaling doing the same work in every model (§6.3).

## Background

The paper minimizes the expected value of a differentiable stochastic scalar objective $`f(\theta)`$. Evaluating a random subset of data or drawing stochastic regularization can change the gradient from step to step. The authors focus on high-dimensional parameter vectors and first-order derivatives (§§1–2). Plain stochastic gradient descent scales the current gradient with a step-size setting. Adam keeps two running vectors that have the same shape as the parameters.

## Method

**Algorithm 1 (p. 2).** Initialize $`m_0=v_0=0`$. At time $`t`$, calculate $`g_t=\nabla_\theta f_t(\theta_{t-1})`$ and update each coordinate. Here $`g_t^2`$ means the elementwise square.

```math
\begin{aligned}
\beta_{1,t}&=\beta_1\lambda^{t-1},\\ 
m_t&=\beta_{1,t}m_{t-1}+(1-\beta_{1,t})g_t,\\ 
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\\ 
\widehat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\\ 
\theta_t&=\theta_{t-1}-\alpha\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\end{aligned}
```

The defaults printed for the tested problems are $`\alpha=0.001`$, $`\beta_1=0.9`$, $`\beta_2=0.999`$, $`\epsilon=10^{-8}`$ and $`\lambda=1-10^{-8}`$. This version uses $`\beta_{1,t}`$ in the running average and the base $`\beta_1`$ in its correction. Section 3 describes the first-moment correction in terms of a lower bound when $`\lambda`$ gives a time-varying coefficient.

**Initialization bias (§3, Eqs. 1–4).** The accumulated weights in the zero-initialized second-moment average sum to $`1-\beta_2^t`$. For a stationary second moment this factor accounts for the discrepancy in expectation. The derivation retains a remainder $`\zeta`$ for a changing second moment. Dividing by $`1-\beta_2^t`$ corrects the zero-start factor. It does not remove minibatch noise or general nonstationarity. The prose at the end of §3 calls for a small $`\beta_2`$ to average over many gradients, while Eq. 1 weights old terms by powers of $`\beta_2`$ and §6.4 discusses slow decay with $`\beta_2`$ close to 1. Read the weighting equation and the stated experimental settings directly.

**Update size (§2.1).** With $`\epsilon=0`$ and a well-defined quotient, a positive rescaling of a coordinate's entire gradient history scales the first moment by the same factor and the second moment by its square. The factors cancel in the normalized step. A fixed nonzero $`\epsilon`$ prevents exact cancellation in general. The paper treats $`\alpha`$ as an approximate scale for the update. It gives two upper bounds: $`|\Delta_t|\le\alpha(1-\beta_1)/\sqrt{1-\beta_2}`$ when $`(1-\beta_1)>\sqrt{1-\beta_2}`$, and $`|\Delta_t|\le\alpha`$ otherwise. “The first case only happens in the most severe case of sparsity: when a gradient has been zero at all timesteps except at the current timestep. For less sparse cases, the effective stepsize will be smaller.” (§2.1)

## Results

The experiments in §6 start the compared optimizers from the same parameter initialization and report the best hyperparameter setting from a grid. These figures track training cost or loss in the stated setups. They do not establish a ranking for held-out prediction.

| Setting and locator | Result and conditions |
|---|---|
| MNIST logistic regression (§6.1, Fig. 1 left) | $`L_2`$-regularized multiclass regression on 784-dimensional images, using minibatches of 128 and an Adam step-size schedule $`\alpha/\sqrt t`$. Adam and Nesterov momentum SGD showed similar convergence, and both were faster than AdaGrad in this comparison. |
| IMDB logistic regression (§6.1, Fig. 1 right) | The bag-of-words features used the 10,000 most frequent words. The figure's IMDB legend identifies the runs with dropout, which the text describes at 50%. Adam converged about as fast as AdaGrad in this setting, ahead of Nesterov momentum SGD. |
| MNIST multilayer network (§6.2, Fig. 2) | The multilayer setup used two fully connected hidden layers with 1000 ReLU units each and a minibatch size of 128. Adam showed faster training progress than SFO by iteration and time on the deterministic-cost comparison. The paper reports SFO as 5–10 times slower per iteration in that comparison. On the dropout comparison Adam made better progress than the plotted first-order alternatives. |
| CIFAR-10 convolutional network (§6.3, Fig. 3) | Over 45 epochs, Adam and momentum SGD eventually reduced training cost faster than AdaGrad. The authors describe Adam's improvement over momentum SGD as marginal in this setup. They report that the second-moment estimate vanishes after a few epochs and is dominated by $`\epsilon`$, so that it approximates the cost geometry poorly in CNNs, and that reducing minibatch variance through the first moment “is more important in CNNs and contributes to the speed-up”. The network has three alternating stages of 5x5 convolution and 3x3 max pooling with stride 2, followed by a fully connected layer of 1000 ReLU units. The minibatch size was 128. |
| VAE bias-correction ablation (§6.4, Fig. 4) | The VAE had one hidden layer with 500 units and a 50-dimensional spherical Gaussian latent variable. The figure compares correction on and off at 10 and 100 epochs across base step sizes, with $`\beta_1`$ rows 0 and 0.9 and $`\beta_2`$ columns 0.99, 0.999 and 0.9999. The authors report early instability without correction at $`\beta_2`$ close to 1. |

**Theoretical claim in this edition (§4, Appendix §9.1).** Regret $`R(T)`$ compares the cumulative cost of the online sequence with the best fixed feasible parameter chosen in hindsight. Theorem 4.1 and Corollary 4.2 state $`O(\sqrt T)`$ cumulative regret and $`O(1/\sqrt T)`$ average regret for online convex losses under their assumptions. Those include bounded gradients and iterate distances, $`\beta_1^2/\sqrt{\beta_2}<1`$, the schedule $`\alpha_t=\alpha/\sqrt t`$, and $`\beta_{1,t}=\beta_1\lambda^{t-1}`$ with $`\lambda\in(0,1)`$. These are the authors' statements for the convex setting. The paper reports nonconvex training separately in §6.2. The final summand's denominator uses $`1-\beta_1`$ in Theorem 4.1 and $`\beta_1`$ in the last display on p. 13. This page records the difference and leaves the full bound untranscribed.

## Figures

[figure-extract-deferred] Descriptions use the printed captions and identified in-figure labels. No curve endpoints are transcribed.

Source for Figs. 1–4: Kingma and Ba (2015), *Adam: A Method for Stochastic Optimization*, arXiv v5.

- **Fig. 1 (p. 6).** The caption identifies logistic-regression training negative log likelihood on MNIST and IMDB. The plot legends distinguish the MNIST methods and identify the IMDB curves with dropout.
- **Fig. 2 (p. 7).** The caption separates the dropout experiment (a) from the deterministic-cost SFO comparison (b). The two plots in (b) use passes over the entire dataset and normalized wall-clock time as their horizontal axes.
- **Fig. 3 (p. 7).** The caption identifies CIFAR-10 training cost for the first three epochs and over 45 epochs. The figure legends distinguish the with-dropout and without-dropout runs of each optimizer.
- **Fig. 4 (p. 8).** The caption compares bias correction (red) with no correction (green) at 10 and 100 epochs. The in-figure labels organize the panels by $`\beta_1`$ and $`\beta_2`$ and label the horizontal axis $`\log_{10}(\alpha)`$.

## Key innovation

The update combines a smoothed **gradient mean** (the first moment, which keeps the gradient's sign), a gradient-scale estimate from **squared gradients**, and **zero-start correction**. Thus a shared $`\alpha`$ can lead to different effective scales in different coordinates. Section 5 distinguishes this ordering from the cited momentum version of RMSProp, which takes momentum on already rescaled gradients. It also shows an AdaGrad limiting correspondence when $`\beta_1=0`$, $`\beta_2`$ approaches one from below, and the step-size scale decays as $`t^{-1/2}`$; the paper adds that this correspondence does not hold when the bias-correction terms are removed.

## Lineage

**Builds on.** Sections 1 and 7 name **AdaGrad** (Duchi, Hazan and Singer, 2011, *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*, `duchi2011adaptive`) and **RMSProp** (Tieleman and Hinton, 2012, *Lecture 6.5 - RMSProp*, `tieleman2012rmsprop`) as the two individually specified sources of design ideas. AdaGrad supplies the motivation for adapting to sparse gradients, and RMSProp supplies the motivation for adapting to changing objectives. Section 5 develops a separate relationship to each. Graves (2013) is cited for a momentum version of RMSProp. Zinkevich (2003) supplies the online convex analysis setting, and the VAE of Kingma and Welling supplies an experimental model.

**Led to.** Adam is a training optimizer in [BERT](src-bert-2018.md). The architecture and training objective belong to BERT, while the optimizer determines how gradient information changes its parameters.

## Connections

- [src-vae-2013](src-vae-2013.md) (used-as-testbed) — the VAE architecture is used in the bias-correction experiment (§6.4).
- [dropout](../concepts/dropout.md) (uses) — dropout adds stochasticity to the training cost used to compare optimizers (§§6.1–6.3).
- [convolution](../concepts/convolution.md) (evaluated-on) — the CNN experiment applies Adam to a model with weight sharing (§6.3).
- [src-bert-2018](src-bert-2018.md) (used-by) — BERT Appendix A.2 provides an example of applying Adam to language-model pretraining.

## Common confusions

- **Raw second moment and sample variance.** Adam averages $`g_t^2`$. A centered variance would also subtract the squared mean. The denominator uses the raw second moment (§§2–3).
- **Initialization bias and research bias.** The correction is for zeros in an optimizer's running averages. Confounding and selection bias concern how data and comparisons identify the research estimand.
- **Nominal step size and realized update.** $`\alpha`$ sets an overall scale. The realized coordinate update also depends on the two moment estimates and $`\epsilon`$ (Algorithm 1).
- **Training loss and convergence guarantee.** The plotted losses describe each run. The regret statement concerns a separate mathematical setting and comparator (§§4, 6).

## Glossary terms

- **Stochastic gradient** — a slope estimate based on a particular realization of a noisy objective.
- **Exponential moving average** — a running average that discounts earlier observations.
- **Raw second moment** — the expected squared value, $`E[g^2]`$.
- **Online regret** — cumulative cost relative to the best fixed feasible choice in hindsight.
- **Sparse gradient** — a gradient vector with many zero coordinates.

## Quotes

- “the name Adam is derived from adaptive moment estimation” (§1, p. 1).
- “our convergence analysis does not apply to non-convex problems” (§6.2, p. 6).

## Open Questions

- For a sparse health-record prediction model, how would Adam and momentum SGD compare under the same tuning budget on both training loss and held-out calibration?
- How do later analyses assess the assumptions and the proof of the online regret bound, including the inconsistent final factor in this edition?
