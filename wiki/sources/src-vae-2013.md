---
title: Auto-encoding variational Bayes (the VAE)
type: source
tags: [VAE, SGVB, ELBO, generative, variational-inference, reparameterization, autoencoder, unsupervised, latent-variable-models]
created: 2026-06-16
last_updated: 2026-12-28
status: cross-verified
sources: [kingma2013vae]
citation_key: kingma2013vae
arxiv_id: "1312.6114"
year: 2013
category: generative
architecture_family: vae
paradigm: generative
key_innovation: "The reparameterization trick — writing a latent sample z ~ q(z|x) as a deterministic function of x and of noise from a fixed distribution (for a Gaussian, z = μ + σ⊙ε with ε ~ N(0,I)) — turns the variational lower bound into a simple, differentiable objective trainable end-to-end by ordinary SGD; paired with a learned 'recognition model' (encoder; a neural network in the VAE) for fast approximate posterior inference (the AEVB algorithm)."
lineage: [hinton1995wakesleep, gregor2014darn]
task: generative-modeling
venue: ICLR 2014
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Auto-Encoding Variational Bayes (2013)

## TL;DR
The VAE (variational autoencoder) is a directed generative model built with neural networks that learns to encode each datapoint into a continuous latent "code" and to generate new data by sampling codes. The paper's two contributions are (1) the **SGVB** (Stochastic Gradient Variational Bayes) estimator together with the **reparameterization trick**, which turn the variational lower bound, whose expectations in general have no analytical solution, into a simple, differentiable objective with an unbiased estimate, optimizable by standard stochastic gradient ascent; and (2) the **AEVB** (Auto-Encoding Variational Bayes) algorithm, which pairs that estimator with a learned **recognition model** (encoder; a neural network in the VAE) so that approximate posterior inference for any new datapoint is a single forward pass — no per-datapoint MCMC or iterative inference loop.

## 🎓 For the newcomer

**Intuition** — You want one model that can do two things: compress an image into a few numbers (a *code*), and generate brand-new images by sampling codes. Training such a model by maximum likelihood requires, for each image, averaging over *all* possible codes that could have produced it — an integral that is already intractable for moderately complicated models, e.g. when a neural network with a nonlinear hidden layer turns the code into the image. The VAE gets around this with two moves:

1. **Amortized inference.** Instead of computing each image's code by an expensive per-image optimization (or MCMC), train a *second* neural network — the **encoder** / "recognition model" $`q_\phi(z|x)`$ — that directly outputs a distribution over codes given the image. The cost of inference is "amortized" across all datapoints because it is captured once in the encoder's weights.
2. **A differentiable lower bound.** Rather than the intractable likelihood, optimize a **lower bound** on it that can be estimated by sampling (today called the ELBO, evidence lower bound; the paper says "variational lower bound"). The obstacle is the random sampling of the code $`z`$ from the encoder: gradients cannot simply be passed back through a sampling step *(the usual explanation today; the paper's own reason is that the usual gradient estimate varies too much, see Background)*. The **reparameterization trick** fixes this: instead of sampling $`z`$ directly from the encoder's Gaussian, sample fresh noise from a fixed distribution, $`\epsilon \sim \mathcal{N}(0, I)`$, and compute $`z = \mu + \sigma \odot \epsilon`$, where $`\mu, \sigma`$ come from the encoder. The randomness is now "outside" the network, so gradients flow straight through $`\mu`$ and $`\sigma`$.

The decoder $`p_\theta(x|z)`$ then reconstructs the image from the code, and the training objective is **reconstruction accuracy minus a penalty** that keeps each image's code distribution close to a simple prior $`\mathcal{N}(0, I)`$. To make a new image, draw a code from this prior and run only the decoder; the encoder is not needed.

**Prerequisites** — variational-inference (approximating an intractable posterior with a tractable family); kl-divergence (the discrepancy measure used both in the bound and as the regularizer); the autoencoder (encode → bottleneck → decode); maximum-likelihood-estimation and map-estimation; monte-carlo-estimation of expectations; the reparameterization-trick and the Gaussian distribution.

**Analogy** *(these are analogies meant to illuminate, not exact identities — an epidemiologist's footholds)*:
- The **KL term as regularizer** ↔ a **shrinkage prior / penalized regression**. Just as ridge or LASSO pulls coefficient estimates toward zero to curb overfitting, the VAE's $`-D_{KL}(q_\phi(z|x)\,\|\,p_\theta(z))`$ term pulls each datapoint's latent code toward the standard-normal prior — preventing the latent space from simply memorising the training data. The whole ELBO (data-fit term minus KL penalty) reads like a **penalized log-likelihood**. (The penalty here acts on the codes. The networks' own coefficients get a separate, ordinary ridge-type penalty in the experiments: weight decay.)
- **Amortized inference** ↔ fitting **one prediction model on the whole sample** rather than running a *separate* iterative estimation (e.g. a separate MCMC run) for every new subject. You learn a function once and apply it to everyone, which is much faster and may cost some accuracy *(general background; the paper does not measure such a loss)*.
- The **reparameterization trick** ↔ a **change of variables that isolates the randomness**, conceptually akin to writing a random quantity as "a deterministic function of the parameters plus noise from a fixed reference distribution" so that derivatives with respect to the parameters become well-defined (the same spirit as a location-scale transform $`z = \mu + \sigma\epsilon`$).

**Why it mattered** — The VAE — together with the contemporaneous, independently developed work of Rezende, Mohamed & Wierstra (2014), which the paper itself cites as making the same connection — showed that directed generative models with continuous latent variables and neural-network components could be trained *with ordinary minibatch gradient methods* (in this paper with one hidden layer, on MNIST and Frey Face). *(The rest of this paragraph is general background, not from the paper.)* It became one of the influential families of deep generative models that emerged in 2013–2014 (another being the [GAN](src-gan-2014.md)), and the reparameterization trick is now a standard tool far beyond generative modelling (stochastic variational inference, Bayesian deep learning). The "encode to a latent, decode from it" template recurs throughout later generative modelling, including latent-space diffusion models.

## Background
The introduction opens with one question: *How can we perform efficient approximate inference and learning with directed probabilistic models whose continuous latent variables and/or parameters have intractable posterior distributions?* Classical **variational Bayes (VB)** approximates the intractable posterior, but the common **mean-field** approach (it takes the approximate posterior to be a product of independent parts) requires analytical solutions of expectations with respect to the approximate posterior, which are themselves intractable in the general case (e.g. when the likelihood $`p_\theta(x|z)`$ is a neural network with a nonlinear hidden layer).

The authors target a setting with two simultaneous difficulties:
1. **Intractability** — the marginal likelihood $`p_\theta(x) = \int p_\theta(z)\,p_\theta(x|z)\,dz`$, the true posterior $`p_\theta(z|x) = p_\theta(x|z)\,p_\theta(z)/p_\theta(x)`$, and the integrals a mean-field VB algorithm would need are *all* intractable. (Intractable posterior ⇒ the EM algorithm cannot be used.)
2. **A large dataset** — so large that batch optimization is too costly; we want updates from small minibatches or single datapoints, for which sampling-based solutions like Monte Carlo EM would in general be too slow, since they run a typically expensive sampling loop per datapoint.

Within this scenario they address three related problems: efficient approximate **ML/MAP estimation** of the parameters $`\theta`$; efficient approximate **posterior inference** of the latent $`z`$ given $`x`$ (useful for coding/representation); and efficient approximate **marginal inference** of $`x`$ (for tasks needing a prior over $`x`$, e.g. denoising, inpainting, super-resolution).

The naïve route fails: the usual (score-function) Monte Carlo gradient of the lower bound with respect to the variational parameters $`\phi`$,

```math
\nabla_\phi \mathbb{E}_{q_\phi(z)}[f(z)] = \mathbb{E}_{q_\phi(z)}\!\left[f(z)\,\nabla_{q_\phi(z)}\log q_\phi(z)\right],
```

**exhibits very high variance** and is impractical for the paper's purposes. (The formula stands as the paper prints it; the inner gradient is to be read as one with respect to $`\phi`$.) The paper proposes a different estimator, which it calls practical; that its gradients vary less is implied by this contrast, not measured in the paper.

## Method

### Problem scenario (§2.1)
Given a dataset $`X = \{x^{(i)}\}_{i=1}^{N}`$ of $`N`$ i.i.d. samples of a (continuous or discrete) variable $`x`$, the data are assumed generated by a two-step random process: a **continuous** latent $`z^{(i)}`$ is drawn from a prior $`p_{\theta^*}(z)`$, then $`x^{(i)}`$ from a conditional $`p_{\theta^*}(x|z)`$. Both densities are assumed to be differentiable almost everywhere with respect to $`\theta`$ and $`z`$. The true parameters $`\theta^*`$ and latent values $`z^{(i)}`$ are unknown. A **recognition model** $`q_\phi(z|x)`$ is introduced as an approximation to the intractable true posterior $`p_\theta(z|x)`$; unlike the approximate posterior in mean-field VB, it is not necessarily factorial (it need not split into independent parts, such as one for each latent variable; the word has nothing to do with a factorial study design). The worked example below nevertheless chooses such a form, as a simplification. From a coding-theory view, $`z`$ is a latent *code*: the paper calls $`q_\phi(z|x)`$ a **probabilistic encoder** (given $`x`$ it produces a distribution over codes $`z`$) and $`p_\theta(x|z)`$ a **probabilistic decoder**. Crucially, $`\phi`$ and $`\theta`$ are learned **jointly**.

### The variational bound (§2.2)
The marginal log-likelihood of a datapoint decomposes (Eq 1) as

```math
\log p_\theta(x^{(i)}) = D_{KL}\!\left(q_\phi(z|x^{(i)})\,\|\,p_\theta(z|x^{(i)})\right) + \mathcal{L}(\theta,\phi;x^{(i)}).
```

Because the KL divergence is non-negative, $`\mathcal{L}(\theta,\phi;x^{(i)})`$ is the **(variational) lower bound** (Eq 2):

```math
\log p_\theta(x^{(i)}) \ge \mathcal{L}(\theta,\phi;x^{(i)}) = \mathbb{E}_{q_\phi(z|x)}\!\left[-\log q_\phi(z|x) + \log p_\theta(x,z)\right],
```

which can equivalently be written (Eq 3) as a reconstruction-minus-KL form:

```math
\mathcal{L}(\theta,\phi;x^{(i)}) = -D_{KL}\!\left(q_\phi(z|x^{(i)})\,\|\,p_\theta(z)\right) + \mathbb{E}_{q_\phi(z|x^{(i)})}\!\left[\log p_\theta(x^{(i)}|z)\right].
```

### The SGVB estimator and AEVB algorithm (§2.3)
Under mild conditions, the random variable $`z \sim q_\phi(z|x)`$ is reparameterized via a differentiable transformation $`g_\phi(\epsilon, x)`$ of an auxiliary noise variable (Eq 4):

```math
\tilde{z} = g_\phi(\epsilon, x) \quad \text{with} \quad \epsilon \sim p(\epsilon).
```

Monte Carlo estimates of expectations under $`q_\phi(z|x)`$ then become expectations under the fixed $`p(\epsilon)`$ (Eq 5), giving the **generic SGVB estimator** $`\tilde{\mathcal{L}}^A \simeq \mathcal{L}`$ (Eq 6):

```math
\tilde{\mathcal{L}}^A(\theta,\phi;x^{(i)}) = \frac{1}{L}\sum_{l=1}^{L}\log p_\theta(x^{(i)}, z^{(i,l)}) - \log q_\phi(z^{(i,l)}|x^{(i)}),
```

with $`z^{(i,l)} = g_\phi(\epsilon^{(i,l)}, x^{(i)})`$ and $`\epsilon^{(l)} \sim p(\epsilon)`$.

When the KL term of Eq 3 can be integrated **analytically** (see Appendix B), only the expected reconstruction error needs sampling. The KL term then acts as a regularizer on $`\phi`$, yielding the **second SGVB estimator** $`\tilde{\mathcal{L}}^B \simeq \mathcal{L}`$, which typically has lower variance (Eq 7):

```math
\tilde{\mathcal{L}}^B(\theta,\phi;x^{(i)}) = -D_{KL}\!\left(q_\phi(z|x^{(i)})\,\|\,p_\theta(z)\right) + \frac{1}{L}\sum_{l=1}^{L}\left(\log p_\theta(x^{(i)}|z^{(i,l)})\right).
```

For a full dataset of $`N`$ points, a **minibatch** estimator over $`M`$ datapoints is (Eq 8):

```math
\mathcal{L}(\theta,\phi;X) \simeq \tilde{\mathcal{L}}^M(\theta,\phi;X^M) = \frac{N}{M}\sum_{i=1}^{M}\tilde{\mathcal{L}}(\theta,\phi;x^{(i)}).
```

The paper reports that the number of samples per datapoint can be set to $`L=1`$ as long as the minibatch size $`M`$ is large enough (e.g. $`M=100`$). **Algorithm 1** (the minibatch AEVB algorithm) then loops: draw a random minibatch $`X^M`$ and noise $`\epsilon \sim p(\epsilon)`$; compute the gradient $`g \leftarrow \nabla_{\theta,\phi}\tilde{\mathcal{L}}^M(\theta,\phi;X^M,\epsilon)`$; update $`\theta,\phi`$ (e.g. SGD or Adagrad) until convergence. The connection to autoencoders is then explicit: in Eq 7 the first term (KL of the approximate posterior from the prior) acts as a **regularizer**, while the second is an **expected negative reconstruction error**.

### The reparameterization trick (§2.4)
The essential trick: it is often possible to express the continuous $`z \sim q_\phi(z|x)`$ as a deterministic $`z = g_\phi(\epsilon, x)`$, where $`\epsilon`$ has an independent marginal $`p(\epsilon)`$. This rewrites an expectation w.r.t. $`q_\phi(z|x)`$ so its Monte Carlo estimate is differentiable w.r.t. $`\phi`$. The canonical **univariate Gaussian** case: for $`z \sim \mathcal{N}(\mu, \sigma^2)`$, a valid reparameterization is $`z = \mu + \sigma\epsilon`$ with $`\epsilon \sim \mathcal{N}(0,1)`$. The paper lists **three basic strategies** for choosing $`g_\phi`$ and $`p(\epsilon)`$: (1) **tractable inverse CDF** (e.g. Exponential, Cauchy, Logistic, Rayleigh, Pareto, Weibull, Reciprocal, Gompertz, Gumbel, Erlang); (2) **location–scale families** (e.g. Laplace, Elliptical, Student's t, Logistic, Uniform, Triangular, Gaussian); (3) **composition** (e.g. Log-Normal, Gamma, Dirichlet, Beta, Chi-Squared, F). For cases where all three fail, the paper points to good approximations of the inverse CDF.

### Worked example: the variational autoencoder (§3)
Let the prior be a centered isotropic Gaussian $`p_\theta(z) = \mathcal{N}(z; 0, I)`$ (no parameters), and let $`p_\theta(x|z)`$ be a multivariate Gaussian (real-valued data) or Bernoulli (binary data) whose parameters are computed from $`z`$ by an MLP (Appendix C). The approximate posterior is taken to be a multivariate Gaussian with **diagonal covariance** (Eq 9), on the assumption that the true posterior is approximately Gaussian with an approximately diagonal covariance:

```math
\log q_\phi(z|x^{(i)}) = \log \mathcal{N}\!\left(z;\, \mu^{(i)},\, \sigma^{2(i)} I\right),
```

whose mean $`\mu^{(i)}`$ and s.d. $`\sigma^{(i)}`$ are outputs of the encoding MLP. (The paper flags the diagonal-covariance form, in footnote 2, as a simplifying choice — *not* a limitation of the method.) Sampling uses $`z^{(i,l)} = \mu^{(i)} + \sigma^{(i)} \odot \epsilon^{(l)}`$, $`\epsilon^{(l)} \sim \mathcal{N}(0, I)`$ (with $`\odot`$ the element-wise product). Because both prior and posterior approximation are Gaussian, the KL term is closed-form, giving the **per-datapoint VAE objective** (Eq 10):

```math
\mathcal{L}(\theta,\phi;x^{(i)}) \simeq \frac{1}{2}\sum_{j=1}^{J}\left(1 + \log\!\left((\sigma_j^{(i)})^2\right) - (\mu_j^{(i)})^2 - (\sigma_j^{(i)})^2\right) + \frac{1}{L}\sum_{l=1}^{L}\log p_\theta(x^{(i)}|z^{(i,l)}),
```

with $`z^{(i,l)} = \mu^{(i)} + \sigma^{(i)} \odot \epsilon^{(l)}`$ and $`\epsilon^{(l)} \sim \mathcal{N}(0, I)`$, where $`J`$ is the latent dimensionality.

### Appendices (B, C)
**Appendix B** derives the closed-form Gaussian KL used above. With prior $`p_\theta(z) = \mathcal{N}(0, I)`$ and Gaussian posterior approximation $`q_\phi(z|x^{(i)})`$, letting $`J`$ be the dimensionality of $`z`$:

```math
-D_{KL}\!\left(q_\phi(z)\,\|\,p_\theta(z)\right) = \frac{1}{2}\sum_{j=1}^{J}\left(1 + \log\!\left((\sigma_j)^2\right) - (\mu_j)^2 - (\sigma_j)^2\right).
```

**Appendix C** specifies the MLP encoders/decoders. The **Bernoulli MLP decoder** (Eq 11) computes $`\log p(x|z) = \sum_{i=1}^{D} x_i \log y_i + (1-x_i)\cdot\log(1-y_i)`$ with $`y = f_\sigma(W_2 \tanh(W_1 z + b_1) + b_2)`$ ($`f_\sigma`$ = element-wise sigmoid). The **Gaussian MLP encoder/decoder** (Eq 12) sets $`\log p(x|z) = \log\mathcal{N}(x; \mu, \sigma^2 I)`$ with $`\mu = W_4 h + b_4`$, $`\log\sigma^2 = W_5 h + b_5`$, $`h = \tanh(W_3 z + b_3)`$; when the network serves as the encoder $`q_\phi(z|x)`$, $`z`$ and $`x`$ are swapped and its weights and biases belong to $`\phi`$. (Appendices D–F give a low-dimensional marginal-likelihood estimator, the Monte Carlo EM baseline, and a "Full VB" derivation that also does variational inference over the parameters $`\theta`$.)

## Results
The authors trained generative models on the **MNIST** and **Frey Face** datasets, comparing learning algorithms by the **variational lower bound** and the **estimated marginal likelihood**. The encoder and decoder had an equal number of hidden units; since the Frey Face data are continuous, its decoder used Gaussian outputs with the means constrained to $`(0,1)`$ via a sigmoidal output activation.

Common experimental settings (values as given in §5; wording condensed):
- **Initialization:** all parameters (variational and generative) drawn from $`\mathcal{N}(0, 0.01)`$.
- **Optimization:** stochastic gradient ascent on the lower bound plus a small weight-decay term corresponding to a prior $`p(\theta) = \mathcal{N}(0, I)`$ — equivalent to approximate MAP estimation. Stepsizes adapted with **Adagrad**, with the Adagrad global stepsize chosen from $`\{0.01, 0.02, 0.1\}`$ based on early training-set performance.
- **Minibatches:** $`M = 100`$, with $`L = 1`$ sample per datapoint.

**Likelihood lower bound (Figure 2).** Encoder and decoder were networks with a single hidden layer, of **500 hidden units** for MNIST and **200 hidden units** for Frey Face (fewer, to prevent overfitting on this considerably smaller dataset); deeper networks are named as future work (§7). AEVB was compared to the **wake-sleep** algorithm across latent dimensionalities $`N_z`$ — $`\{3, 5, 10, 20, 200\}`$ for MNIST and $`\{2, 5, 10, 20\}`$ for Frey Face. The paper calls wake-sleep (Hinton, Dayan, Frey & Neal, 1995), "to the best of our knowledge, the only other on-line learning method in the literature that is applicable to the same general class of continuous latent variable models" (§4). It also grants wake-sleep an advantage, that it "also applies to models with discrete latent variables", and says that it has the same computational complexity per datapoint as AEVB (§4). The reported finding: AEVB **converged considerably faster and reached a better solution in all experiments**, and, notably, *superfluous latent variables did not cause overfitting* — attributed to the regularizing effect of the lower bound. (The estimator variance was small, $`< 1`$, and omitted from the plots. Computation took roughly **20–40 minutes per million training samples** on an Intel Xeon CPU at an effective 40 GFLOPS.)

**Marginal likelihood (Figure 3).** For low-dimensional latent spaces — according to the paper its estimator gives good estimates as long as the sampled space is low-dimensional (fewer than 5 dimensions) and sufficient samples are taken (Appendix D) — the marginal likelihood of the learned models was estimated with an MCMC estimator; here the networks used **100 hidden units and 3 latent variables**, on MNIST. The paper compared the convergence speed of AEVB, wake-sleep and **Monte Carlo EM (MCEM)** with a **Hybrid Monte Carlo (HMC)** sampler, for small ($`N_{train}=1000`$) and large ($`N_{train}=50000`$) training sets; the estimates rest on the first 1000 datapoints of the training and of the test set (Appendix E). The paper's text names no winner here. Read off the figure *(this page's own reading)*: with 50000 training points AEVB is highest on both training and test data for almost the whole run; with 1000 training points AEVB rises fastest at first, but MCEM catches up with it on the training data by the end, and on the test data lies slightly above it from early in the run (before about 10 million samples) onwards. MCEM, not being an on-line algorithm, could not be applied efficiently to the full MNIST dataset.

**Visualisation (Appendix A / Figures 4–5).** With a 2-D latent space, the learned encoder projects high-dimensional data onto a low-dimensional manifold; Figure 4 shows the smoothly varying learned 2-D manifolds for Frey Face and MNIST, and Figure 5 shows random samples from MNIST models across latent dimensionalities.

*(Faithfulness note: the paper presents its quantitative results graphically as convergence curves rather than as a single headline metric; no benchmark "score" beyond these is claimed, so none is reported here.)*

## Figures
Extracted via the Docling sidecar (PDFium / `pypdfium2` backend — the default `docling_parse` backend aborted on pages 10–11 with `std::bad_alloc`). All five figures were captured, each as a single PNG bundling its sub-panels; all captions resolved at high quality (Tier 1). Manifest: `wiki/source-figures/src-vae-2013/manifest.json`.

- **Figure 1** (`raw/fig-01-page-2.png`) — The directed graphical model. Solid lines denote the generative model $`p_\theta(z)\,p_\theta(x|z)`$; dashed lines denote the variational approximation $`q_\phi(z|x)`$ to the intractable posterior $`p_\theta(z|x)`$; $`\phi`$ (variational) and $`\theta`$ (generative) are learned jointly; $`x`$ (shaded) is observed, inside a plate of $`N`$ datapoints. *Source: Kingma & Welling (2013), Auto-Encoding Variational Bayes, Fig 1.*
- **Figure 2** (`raw/fig-02-page-7.png`) — AEVB vs wake-sleep on the variational lower bound $`\mathcal{L}`$ (vertical axis), versus number of training samples evaluated (horizontal axis), across latent dimensionalities $`N_z`$. Top row: MNIST ($`N_z \in \{3,5,10,20,200\}`$); bottom row: Frey Face ($`N_z \in \{2,5,10,20\}`$). AEVB (red) ends higher than wake-sleep (green) in every panel; the caption reports that it also converged considerably faster. *Source: Kingma & Welling (2013), Auto-Encoding Variational Bayes, Fig 2.*
- **Figure 3** (`raw/fig-03-page-8.png`) — AEVB vs wake-sleep vs Monte Carlo EM on the estimated marginal log-likelihood, for $`N_{train}=1000`$ (left) and $`N_{train}=50000`$ (right). Read off the plot: on the right AEVB (red) is highest for almost the whole run, training curve against training curves and test curve against test curves; on the left MCEM (blue) draws level with it on training data and lies slightly above it on test data for most of the run. *Source: Kingma & Welling (2013), Auto-Encoding Variational Bayes, Fig 3.*
- **Figure 4** (`raw/fig-04-page-10.png`) — Learned 2-D data manifolds: (a) Frey Face, (b) MNIST. Linearly spaced coordinates on the unit square were mapped through the Gaussian inverse CDF to latent values $`z`$, then decoded via $`p_\theta(x|z)`$. *Source: Kingma & Welling (2013), Auto-Encoding Variational Bayes, Fig 4.*
- **Figure 5** (`raw/fig-05-page-10.png`) — Random samples from learned MNIST generative models for (a) 2-D, (b) 5-D, (c) 10-D, (d) 20-D latent space. *Source: Kingma & Welling (2013), Auto-Encoding Variational Bayes, Fig 5.*

## Key innovation
Two tightly coupled ideas:
1. **The SGVB estimator + reparameterization trick.** Reparameterizing $`z \sim q_\phi(z|x)`$ as $`z = g_\phi(\epsilon, x)`$ (for the Gaussian case, $`z = \mu + \sigma\odot\epsilon`$, $`\epsilon\sim\mathcal{N}(0,I)`$) makes the variational lower bound a **differentiable** Monte Carlo objective, which the paper offers as the practical alternative to the high-variance naïve gradient, so it can be maximized with ordinary stochastic gradient ascent. The paper notes that Salimans & Knowles (2013) had used a similar reparameterization for exponential-family approximating distributions (§4).
2. **The AEVB algorithm / recognition model.** Learning a **recognition model (encoder)** $`q_\phi(z|x)`$ jointly with the generative model gives **amortized** approximate posterior inference: inference for a new datapoint is one forward pass, eliminating per-datapoint MCMC/iterative schemes. When the recognition model is a neural network, the result is the **variational auto-encoder**.

## Lineage

**Grew out of**

- Hinton, 1995, The wake-sleep algorithm for unsupervised neural networks (`hinton1995wakesleep`; method; no page here). For: Auto-Encoding VB (AEVB) algorithm: learning a recognition model jointly with the generative model. Kept: A second model, the recognition model, learns to guess the hidden causes of an observation while the generative model is trained. Changed: Both models are trained on one common objective, a bound on how probable the data are, instead of on two objectives that, taken together, do not amount to maximising how probable the data are, or a bound on it. “Like our method, the wake-sleep algorithm employs a recognition model that approximates the true posterior. A drawback of the wake-sleep algorithm is that it requires a concurrent optimization of two objective functions, which together do not correspond to optimization of (a bound of) the marginal likelihood.” (PDF p. 6)
- Gregor, 2013, Deep autoregressive networks (DARN) (`gregor2014darn`; idea; no page here). For: Auto-Encoding VB (AEVB) algorithm: learning a recognition model jointly with the generative model. Kept: A probabilistic model of how the data arise is learned with the structure of an auto-encoder: one part turns an observation into hidden variables, the other turns these back into data. Changed: The hidden variables are continuous numbers, where the earlier method applies to hidden variables with only two values. “The recently proposed DARN method \[GMW13\], also learns a directed probabilistic model using an auto-encoding structure, however their method applies to binary latent variables.” (PDF p. 6)

## Connections

- reparameterization-trick (introduces) Reparameterization trick: The paper presents, as a contribution of its own, a way of rewriting its training objective (reparameterization) that yields an estimate which standard gradient methods can optimize.
- amortized-inference (applies) Amortized inference: The paper trains a shared model to estimate a distribution for the hidden variables behind each data point. Reusing that model avoids a separate, costly search for each point.
- autoencoder (applies) Autoencoder: The paper’s autoencoder assigns probabilities to different possible hidden representations of each data point. Its model can also generate new examples that resemble the original data.
- variational-inference (applies) Variational inference: The paper develops a method for large datasets that improves an approximation to a probability distribution that is too hard to calculate directly.
- kl-divergence (related) KL divergence: The paper uses Kullback–Leibler divergence to compare the distribution inferred for the hidden variables with the model’s assumed distribution before seeing the data. Training encourages these distributions to be close while also rewarding good reconstruction.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (treated-in) GAN, VAE and diffusion: Sets this work beside others on the same question.
- [src-adam-2014](src-adam-2014.md) (later-work) Adam: A later paper that takes something from this work into its own.
- [src-dall-e-2021](src-dall-e-2021.md) (later-work) DALL-E: A later paper that takes something from this work into its own.
- [src-ddpm-2020](src-ddpm-2020.md) (later-work) DDPM: A later paper that sets itself beside this work.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that takes something from this work into its own.
- [src-dreamer-2019](src-dreamer-2019.md) (later-work) Dreamer: A later paper that takes something from this work into its own.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-gan-2014](src-gan-2014.md) (later-work) GAN: A later paper that mentions this work.
- [src-ncsn-2019](src-ncsn-2019.md) (later-work) NCSN: A later paper that sets itself beside this work.
- [src-oncoformer-2026](src-oncoformer-2026.md) (later-work) Oncoformer: A later paper that takes something from this work into its own.
- [src-s1-omni-2026](src-s1-omni-2026.md) (later-work) S1-Omni: A later paper that takes something from this work into its own.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (later-work) Latent diffusion (Stable Diffusion): A later paper that takes something from this work into its own.
- [src-world-models-2018](src-world-models-2018.md) (later-work) World Models: A later paper that takes something from this work into its own.

## Common confusions
- **VAE vs ordinary autoencoder.** A plain autoencoder maps each input to a single deterministic code and is trained on reconstruction alone; it does not by itself define a generative model to sample from (the paper names linear autoencoders as a known case with a link to a generative model, §4; the rest of this description is general background). A VAE maps each input to a *distribution* over codes, adds the KL-to-prior regularizer, and is a proper probabilistic generative model you can sample from.
- **VAE vs GAN.** Both are deep generative models from this era, but the VAE has an **explicit** (lower-bounded) likelihood and a stable single-objective gradient training, whereas the [GAN](src-gan-2014.md) is **implicit** (no tractable likelihood) and adversarial. VAE samples are often blurrier; GAN samples sharper but training less stable *(what this point says of training, of sample quality and of the GAN is general background, not from this paper)*.
- **VAE vs diffusion model.** In a VAE the encoder is learned; in a diffusion model such as [DDPM](src-ddpm-2020.md) the noising process that stands in its place is fixed *(from the DDPM page, not from this paper)*. See [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md).
- **Continuous codes, not discrete ones.** The paper sets out its method for continuous latent variables; the data x may be continuous or discrete (§2.1).
- **Two different KL terms.** Eq 1 uses $`D_{KL}(q_\phi(z|x)\,\|\,p_\theta(z|x))`$ (posterior approximation gap), while the trainable bound (Eq 3) contains $`D_{KL}(q_\phi(z|x)\,\|\,p_\theta(z))`$ (encoder-to-**prior**). These are different KL terms; only the latter is the regularizer in the objective.
- **"Variational" ≠ the autoencoder architecture.** The variational machinery (SGVB, the bound, reparameterization) is general (§2); the *variational autoencoder* is just the specific neural-network instantiation in §3. AEVB is the algorithm; "VAE" is that worked example.
- **Reparameterization vs score-function (REINFORCE) gradient.** The naïve high-variance estimator in §2.2 is today called the score-function or likelihood-ratio gradient (score: the slope of the log density with respect to its parameters); the reparameterization (pathwise) gradient is the paper's practical alternative — they are distinct estimators of the same quantity.

## Glossary terms
"ELBO", "amortized inference", "score function", "REINFORCE" and "pathwise" are names in common use today; the paper does not use them.

- **ELBO / variational lower bound** $`\mathcal{L}(\theta,\phi;x)`$ — the lower bound on $`\log p_\theta(x)`$ that is maximized in place of the intractable marginal likelihood.
- **SGVB (Stochastic Gradient Variational Bayes)** — the reparameterization-based, differentiable Monte Carlo estimator of the lower bound (Eqs 6–7).
- **AEVB (Auto-Encoding Variational Bayes)** — the algorithm applying SGVB with a recognition model to i.i.d. data with per-datapoint continuous latents (Algorithm 1).
- **Recognition model / probabilistic encoder** $`q_\phi(z|x)`$ — the learned approximation to the intractable posterior (a neural network in the VAE); gives amortized inference.
- **Probabilistic decoder** $`p_\theta(x|z)`$ — the generative conditional mapping a code back to a data distribution.
- **Reparameterization trick** — writing $`z = g_\phi(\epsilon, x)`$ with $`\epsilon \sim p(\epsilon)`$ (Gaussian: $`z = \mu + \sigma\odot\epsilon`$) to make sampling differentiable.
- **Amortized inference** — replacing per-datapoint inference optimization with a single learned function (the encoder).

## Quotes
- "When a neural network is used for the recognition model, we arrive at the *variational auto-encoder*." (§1 Introduction, p.1)
- "First, we show that a reparameterization of the variational lower bound yields a lower bound estimator that can be straightforwardly optimized using standard stochastic gradient methods." (Abstract, p.1)
- "The KL-divergence term can then be interpreted as regularizing $`\phi`$, encouraging the approximate posterior to be close to the prior $`p_\theta(z)`$." (§2.3, p.4)

## Open Questions
- How does the choice of decoder family (Bernoulli vs Gaussian) interact with the blurriness often ascribed to VAE samples (general background, not from this paper), and how did later work (e.g. discretized/autoregressive decoders) address it?
- In its worked example (§3) the paper fixes the prior to $`\mathcal{N}(0, I)`$; how much do later learnable/structured priors change the picture?
- "Full VB" (Appendix F) does variational inference over the parameters $`\theta`$ too, but experiments are left to future work — what is the practical cost/benefit?
- Quantify the relationship to the independently-developed Rezende, Mohamed & Wierstra (2014) "Stochastic Backpropagation" — what exactly differs?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-17 — reciprocal lineage backfill: added [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (led-to) to `## Connections`. Reciprocates Stable Diffusion / LDM's already-audited `builds-on` (its first-stage KL-regularized autoencoder is the VAE encode/decode template; SD's `lineage:` lists `kingma2013vae`) — Gate-3 `a6f022d8` Minor (reciprocity gap). Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the five AI-audit fields preserved. A `stale-reverify` queue entry was appended per the §6 editor-requeue duty (non-cosmetic edit to a trust-terminal page); the resulting `last_updated` > `cross_model_verified_on` staleness soft-warn is expected and benign.

</details>

