---
title: "Generative adversarial nets (GAN)"
type: source
tags: [GAN, generative, adversarial-training, minimax, deep-learning, image-generation]
created: 2026-06-16
last_updated: 2026-12-28
status: cross-verified
sources: [goodfellow2014gan]
citation_key: goodfellow2014gan
arxiv_id: "1406.2661"
year: 2014
category: generative
architecture_family: gan
paradigm: generative
key_innovation: "Casts generative modelling as a two-player minimax game between a generator G and a discriminator D, so G is trained toward the data distribution (recovered exactly only in the idealised non-parametric limit) from D's gradients alone — no Markov chains, no explicit likelihood, only backpropagation."
lineage: [gutmann2010nce]
task: image-generation
venue: "NIPS 2014 (the conference now called NeurIPS; also arXiv:1406.2661)"
audit_scope: facts-and-teaching
audited_on: 2026-11-02
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-02
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Generative adversarial nets (2014)

## TL;DR
GAN trains two neural networks against each other: a **generator** $`G`$ that turns random noise into fake samples, and a **discriminator** $`D`$ that tries to tell real training data from $`G`$'s fakes. They play a two-player minimax game. At the theoretical optimum, $`G`$ reproduces the true data distribution exactly and $`D`$ is reduced to guessing — outputting $`\tfrac{1}{2}`$ everywhere. When $`G`$ and $`D`$ are multilayer perceptrons, the whole system can be trained with ordinary backpropagation: no Markov chains, no explicit likelihood, no approximate inference.

## 🎓 For the newcomer

- **Intuition** — The paper's own image: $`G`$ is a team of counterfeiters making fake currency, $`D`$ is the police trying to detect it. Each forces the other to improve, until the counterfeits are indistinguishable from real money. Concretely, $`G`$ takes random noise $`z`$ and outputs a sample; $`D`$ looks at a sample and outputs the probability it is real. You train $`D`$ to catch fakes and train $`G`$ to fool $`D`$ — and that competition alone teaches $`G`$ to imitate the data.

- **Prerequisites** — multilayer-perceptron (both $`G`$ and $`D`$ are MLPs here), backpropagation and [dropout](../concepts/dropout.md) (the only training machinery needed), maximum-likelihood (the thing GAN deliberately *avoids* computing), kl-divergence and jensen-shannon-divergence (what the optimal game secretly minimises). *(Some of these may be forward links to pages not yet written.)*

- **Analogy (epidemiology — illustration, not an identity)** — The discriminator can be read as a **case–control classifier**: the paper notes that $`D`$'s training objective “can be interpreted as” maximising the log-likelihood for estimating $`P(Y=y\mid x)`$, where $`Y=1`$ marks a real sample ("case") and $`Y=0`$ a generated one ("control"). At the game's optimum the real and fake distributions coincide, so this classifier can no longer separate the two groups — its discrimination collapses to chance, the way a diagnostic test with **AUC = 0.5** carries no information. So you can read "$`D(x)=\tfrac12`$ everywhere" as "the best possible classifier between real and synthetic data has been driven down to a coin flip." (This is an analogy to fix intuition; with $`D`$ at its optimum, the game's criterion is $`-\log 4 + 2\cdot\mathrm{JSD}(p_{data}\|p_g)`$, a Jensen–Shannon divergence up to a constant, not an ROC analysis.)

- **Why it mattered** — GAN reframed generative modelling as a *game* instead of likelihood maximisation. It trains a sampler without ever writing down the model's density. The paper's §2 places training a “generative machine” to draw samples in earlier work (generative stochastic networks), and cites auto-encoding variational Bayes and stochastic backpropagation as more recent examples of training a generative machine by back-propagating into it (this page adds, from outside the paper, that those methods keep an explicit likelihood bound; see [src-vae-2013](src-vae-2013.md)). What GAN adds is the adversarial game that trains the sampler; among the generative-machine methods §2 cites, the paper draws its no-Markov-chain contrast with GSNs (see Background), while §6 and Table 2 draw it more widely, against Markov-chain-based methods, deep undirected graphical models and generative autoencoders. *Post-publication context, not in this source:* GAN launched the **GAN family** that dominated photorealistic image synthesis for years (DCGAN, StyleGAN, conditional GANs, image-to-image translation); diffusion models later overtook GANs for image generation, but the adversarial idea remains foundational.

## Background

By 2014 the most striking successes of deep learning had involved **discriminative** models, usually mapping a high-dimensional input to a label (image classification, speech recognition) — “primarily” based on backpropagation, dropout, and piecewise-linear units (ReLU/maxout). Deep **generative** models had “less of an impact”, for two reasons the paper names: (1) the difficulty of approximating the **intractable probabilistic computations** that arise in maximum-likelihood estimation and related strategies (§2 gives examples: partition functions, and the Markov-chain Monte Carlo used to approximate them, which mixes poorly); and (2) it was hard to exploit piecewise-linear units in the generative setting.

The Related-work section contrasts GAN with the era's generative approaches: undirected graphical models with latent variables — restricted Boltzmann machines (RBMs) and deep Boltzmann machines (DBMs) — whose partition function and its gradient are intractable “for all but the most trivial instances” (they can be estimated by MCMC), together with **deep belief networks (DBNs)**, which the paper classes separately as “**hybrid models containing a single undirected layer and several directed layers**” that “incur the computational difficulties associated with both undirected and directed models” (§2; this page grouped DBNs with the undirected family until 2026-08-26); criteria like **score matching** and **noise-contrastive estimation (NCE)** that need the density specified up to a normalisation constant (NCE, like GAN, uses a discriminative criterion: “In NCE, as in this work, a discriminative training criterion is employed to fit a generative model”, but there “the generative model itself is used to discriminate generated data from samples a fixed noise distribution” (sic); see Common confusions); and techniques that **train a generative machine** to draw samples rather than define a probability distribution explicitly, with **generative stochastic networks (GSNs)**, which learn one step of a generative Markov chain, as “[p]rominent recent work”. Auto-encoding variational Bayes and stochastic backpropagation are cited as “[m]ore recent examples of training a generative machine by back-propagating into it”. Among these generative-machine works, the paper draws its no-Markov-chain contrast with GSNs (§6 and Table 2 draw it more widely): “the adversarial nets framework **does not require a Markov chain for sampling**”, and because it needs no feedback loops during generation it is “better able to leverage” piecewise-linear units (which have problems with unbounded activation inside feedback loops).

## Method

**Setup.** Define a prior $`p_z(z)`$ on noise variables. The generator $`G(z;\theta_g)`$ is a differentiable function (an MLP with parameters $`\theta_g`$) mapping noise to data space; it implicitly induces a distribution $`p_g`$ over $`x`$. The discriminator $`D(x;\theta_d)`$ is a second MLP outputting a single scalar — $`D(x)`$ is the probability that $`x`$ came from the data rather than from $`p_g`$. Train $`D`$ to assign the correct label to both real examples and samples from $`G`$; simultaneously train $`G`$ to minimise $`\log(1 - D(G(z)))`$.

**The minimax game (Eq. 1).** $`D`$ and $`G`$ play a two-player minimax game with value function

```math
\min_G \max_D V(D,G) = \mathbb{E}_{x\sim p_{data}(x)}\big[\log D(x)\big] + \mathbb{E}_{z\sim p_z(z)}\big[\log\big(1 - D(G(z))\big)\big].
```

(Notation note: the paper writes Equation 1 exactly as $`V(D,G)`$, as here; its surrounding prose sometimes writes $`V(G,D)`$. The argument order is purely notational — the function is the same — and this page follows Eq. 1's $`V(D,G)`$.)

**Training loop (Algorithm 1).** Optimising $`D`$ to completion every step is computationally prohibitive and would overfit on finite data, so training **alternates**: $`k`$ steps of gradient *ascent* on $`D`$, then one step of gradient *descent* on $`G`$. This keeps $`D`$ near its optimum “so long as $`G`$ changes slowly enough” (the paper likens this to how SML/PCD maintains Markov-chain samples across learning steps). In the experiments **$`k=1`$** — the least expensive option. The minibatch updates are, for $`m`$ samples:
- $`D`$ ascends $`\nabla_{\theta_d}\frac{1}{m}\sum_{i=1}^{m}\big[\log D(x^{(i)}) + \log\big(1 - D(G(z^{(i)}))\big)\big]`$
- $`G`$ descends $`\nabla_{\theta_g}\frac{1}{m}\sum_{i=1}^{m}\log\big(1 - D(G(z^{(i)}))\big)`$

Any standard gradient rule works; the authors used **momentum**.

**The non-saturating trick.** *("Non-saturating" is the modern name for this technique; the 2014 paper describes it but coins no label — it only says the original objective "saturates".)* In practice the minimax objective “may not provide sufficient gradient for $`G`$ to learn well”: early in learning, when $`G`$ is poor, $`D`$ can reject its samples with high confidence, and $`\log(1 - D(G(z)))`$ **saturates** (tiny gradient). Rather than minimise $`\log(1 - D(G(z)))`$, one can instead train $`G`$ to **maximise $`\log D(G(z))`$**. This has the same fixed point *of the dynamics of $`G`$ and* $`D`$ but provides much stronger gradients early in learning.

**Theoretical results** (derived in the non-parametric limit — i.e. treating $`G`$, $`D`$ as having infinite capacity, optimising in the space of probability density functions):

- **Proposition 1 (optimal discriminator).** For $`G`$ fixed, the optimal $`D`$ is

```math
D^*_G(x) = \frac{p_{data}(x)}{p_{data}(x) + p_g(x)}.
```

- Substituting $`D^*_G`$ reduces the game to a "virtual" criterion $`C(G) = \max_D V(G,D)`$ (Eq. 4).
- **Theorem 1 (global optimum).** The global minimum of $`C(G)`$ is achieved **if and only if $`p_g = p_{data}`$**, at which point $`C(G) = -\log 4`$. The proof rewrites

```math
C(G) = -\log 4 + KL\!\left(p_{data}\,\Big\|\,\tfrac{p_{data}+p_g}{2}\right) + KL\!\left(p_g\,\Big\|\,\tfrac{p_{data}+p_g}{2}\right) = -\log 4 + 2\cdot \mathrm{JSD}(p_{data}\,\|\,p_g),
```

where $`\mathrm{JSD}`$ is the **Jensen–Shannon divergence**. Since JSD is non-negative and zero only when the two distributions are equal, $`-\log 4`$ is the global minimum and $`p_g = p_{data}`$ is the unique solution.

- **Proposition 2 (convergence).** If $`G`$ and $`D`$ have enough capacity and, at each step, $`D`$ is allowed to reach its optimum given $`G`$ while $`p_g`$ is updated to improve the criterion, then $`p_g`$ converges to $`p_{data}`$ (the proof adds that this holds “with sufficiently small updates of” $`p_g`$). The paper adds that in practice adversarial nets “represent a limited family of $`p_g`$ distributions via the function $`G(z;\theta_g)`$” and optimise $`\theta_g`$ rather than $`p_g`$ itself, and that using a multilayer perceptron for $`G`$ “introduces multiple critical points in parameter space”, so the result is not a guarantee for the networks actually trained; the authors use multilayer perceptrons for their “excellent performance ... in practice”, “despite their lack of theoretical guarantees”.

## Results

**Datasets.** Adversarial nets were trained on “a range of datasets including” **MNIST**, the **Toronto Face Database (TFD)**, and **CIFAR-10**. The generator used a mixture of rectifier-linear and sigmoid activations; the discriminator used **maxout** activations; **dropout** was applied when training the discriminator. Noise was fed only into the bottommost layer of the generator.

**Quantitative evaluation.** Because GAN has no tractable likelihood, the authors estimate the test-set probability under $`p_g`$ by fitting a **Gaussian Parzen window** to samples from $`G`$ and reporting the log-likelihood (with $`\sigma`$ chosen by cross-validation). They explicitly caution this estimator "has somewhat high variance and does not perform well in high dimensional spaces but it is the best method available to our knowledge." The paper credits the procedure to Breuleux et al., notes it was “used for various generative models for which the exact likelihood is not tractable”, and ends the paragraph: “Advances in generative models that can sample but not estimate likelihood directly motivate further research into how to evaluate such models.”

**Table 1 — “Parzen window-based log-likelihood estimates”** (values verbatim; higher = better fit; bold reproduces the paper's own bolding of three numeric cells — the best value in each column, plus both cells of the authors' Adversarial-nets row):

| Model | MNIST | TFD |
|---|---|---|
| DBN [3] | $`138 \pm 2`$ | $`1909 \pm 66`$ |
| Stacked CAE [3] | $`121 \pm 1.6`$ | $`\mathbf{2110 \pm 50}`$ |
| Deep GSN [6] | $`214 \pm 1.1`$ | $`1890 \pm 29`$ |
| Adversarial nets | $`\mathbf{225 \pm 2}`$ | $`\mathbf{2057 \pm 26}`$ |

On MNIST the reported numbers are the mean test-set log-likelihood with standard error across examples; on TFD the standard error is across dataset folds (a different $`\sigma`$ cross-validated per fold). For MNIST the paper compares “against other models of the real-valued (rather than binary) version of dataset”. (Reading note: these are log-likelihoods, so higher = better fit. GAN has the highest MNIST value among these real-valued-MNIST results (225); on TFD its 2057 is second to Stacked CAE's 2110. In the paper, bold marks the best value in each column **and** both numeric cells of the authors' own row, giving exactly three bold cells (2110, 225, 2057); the *row label* is set in the same regular face as every other row, and this page bolded it in error until 2026-08-26, when a Gate-2 round-4 check caught it against the visually-rendered page. The caption itself does not define the convention.)

**Qualitative evaluation.** Figures 2–3 show samples drawn from $`G`$ after training. The authors make **"no claim that these samples are better than samples generated by existing methods"**, only that they "believe" the samples are "at least competitive with the better generative models in the literature" and highlight the framework's potential. Three details the Figure 2 caption stresses: the samples are **fair random draws, not cherry-picked**, and (unlike “most other visualizations of deep generative models”) they are **actual samples**, not conditional means — and the rightmost column of each grid shows the **nearest training example**, evidence that the model has not simply memorised the training set.

**Advantages and disadvantages (§6).** Advantages: no Markov chains ever; only backprop for gradients; no inference during learning; a wide variety of functions can be used; and GANs can represent very sharp, even degenerate distributions (Markov-chain methods need somewhat blurry distributions to mix). Disadvantages: there is **no explicit representation of $`p_g(x)`$**, and $`D`$ must be **kept well-synchronised with $`G`$** — in particular $`G`$ must not be trained too much without updating $`D`$, in order to avoid “the Helvetica scenario”, in which $`G`$ collapses too many values of $`z`$ onto the same $`x`$ and loses the diversity needed to model $`p_{data}`$ (this is what is now called **mode collapse**). Table 2 in the paper summarises these trade-offs against deep directed/undirected graphical models and generative autoencoders.

**Future extensions the paper lists (§7):** conditional generation $`p(x\mid c)`$ by feeding $`c`$ to both $`G`$ and $`D`$; learned approximate inference; approximately modelling all conditionals $`p(x_S\mid x_{\not S})`$ by training a family of conditional models that share parameters; semi-supervised learning, where features from the discriminator or inference net could help classifiers when labelled data are limited; and efficiency improvements via better ways of coordinating $`G`$ and $`D`$ or better distributions to sample $`z`$ from during training.

## Figures

**Coverage: 2 of the paper's 3 figures were captured** by the Docling extractor (Figures 1 and 2). Figure 3 (page 7) was not captured; it is described from the source render below. All three figures and both tables are the authors' own work (Table 1's baseline rows cite [3] and [6]); Figure 2 shows samples on MNIST, TFD and CIFAR-10, Figure 3 on MNIST, and Table 1 reports MNIST and TFD, while Figure 1 is a schematic and Table 2 a conceptual comparison. **Figure 2 does contain third-party dataset imagery**, and this sentence claimed otherwise until 2026-08-26, when a Gate-2 cross-model check caught it: the paper's own caption reads “Rightmost column shows the nearest training example of the neighboring sample, in order to demonstrate that the model has not memorized the training set”, so that column reproduces actual MNIST, TFD and CIFAR-10 images. The arrangement is the authors'; the rightmost-column content is not. **Recorded prominently because a blanket “no third-party imagery” would be wrong for this page.**

**Figure 1 — the adversarial-training schematic** (the paper's central pedagogical diagram):

![Figure 1: adversarial-net training dynamics across four panels](../figures/src-gan-2014/fig-01-page-3.png)

*Source: Goodfellow et al. (2014), Generative Adversarial Nets, Fig 1, p.3.* Four panels (a)→(d). Curves: the **data generating distribution** (black, dotted; the caption writes it $`p_x`$ and later $`p_{data}`$), the **generative distribution** $`p_g`$ (green, solid), and the **discriminator** $`D`$ (blue, dashed). The lower horizontal line is the domain of $`z`$ (sampled uniformly); the line above is part of the domain of $`x`$; upward arrows show the mapping $`x = G(z)`$ contracting/expanding density. (a) a pair near convergence — $`p_g`$ roughly tracks $`p_{data}`$, $`D`$ only partially accurate; (b) $`D`$ trained to its optimum $`D^*(x) = p_{data}(x)/(p_{data}(x)+p_g(x))`$; (c) after a $`G`$ update, $`D`$'s gradient pulls $`G(z)`$ toward more-real regions; (d) after several steps of training, if $`G`$ and $`D`$ have enough capacity, they reach $`p_g = p_{data}`$ and $`D`$ flattens to $`\tfrac12`$ everywhere (the blue dashed line becomes horizontal at $`\tfrac12`$).
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 2 — samples from the trained generator:**

![Figure 2: sample grids on MNIST, TFD and CIFAR-10](../figures/src-gan-2014/fig-02-page-6.png)

*Source: Goodfellow et al. (2014), Generative Adversarial Nets, Fig 2, p.6.* Four sample grids: **a) MNIST** (handwritten digits), **b) TFD** (grayscale faces), **c) CIFAR-10** (fully-connected model), **d) CIFAR-10** (convolutional discriminator + "deconvolutional" generator). In each grid the **rightmost column (yellow-boxed)** is the nearest training example to its neighbour, shown to demonstrate the samples are not memorised. Samples are fair random draws, not cherry-picked.
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 3 (not extracted; described from source p.7):** two separate horizontal strips of MNIST digits obtained by **linearly interpolating between coordinates in $`z`$-space** of the full model — the digits morph smoothly from one class to another (the left strip runs from 1s to 5s, the right from 7s through 9s to 1s). The paper does not interpret the interpolation itself (§5 only groups Figures 2 and 3 as “samples drawn from the generator net after training” that it believes are “at least competitive with the better generative models in the literature”); a common reading is that smooth interpolation suggests the model has not simply memorised training images. *Source: Goodfellow et al. (2014), Generative Adversarial Nets, Fig 3, p.7.*

## Key innovation

**Adversarial training**: pose generative modelling as a minimax game between a generator and a discriminator, and learn the generator entirely from the discriminator's gradients. This sidesteps the two difficulties the paper names (see Background): there is **no partition function and no Markov chain**, and **no explicit density** is ever computed, so no intractable likelihood computation is needed, and with no feedback loops during generation it is “better able to leverage” piecewise-linear units; yet (in the non-parametric limit) the unique global optimum is the generator perfectly matching the data distribution, equivalent to minimising the Jensen–Shannon divergence between $`p_g`$ and $`p_{data}`$.

## Lineage

**Grew out of**

- Gutmann, 2010, Noise-contrastive estimation (`gutmann2010nce`; idea; no page here). For: adversarial nets, a framework for estimating generative models by an adversarial process. Kept: A model that generates data is fitted by means of a task of telling real data from other data. Changed: A second network of its own does the telling apart, and the two networks learn against each other; before, the generative model itself had to do the telling apart, against samples from a fixed source of noise. “In NCE, as in this work, a discriminative training criterion is employed to fit a generative model. However, rather than fitting a separate discriminative model, the generative model itself is used to discriminate generated data from samples a fixed noise distribution.” (PDF p. 2)

**Source not named**

- the adversarial process itself (two models trained against each other as a two-player game): explained by a comparison with counterfeiters and police, no source.

## Connections

- [dropout](../concepts/dropout.md) (applies) Dropout: The paper names dropout as one of the two existing algorithms that suffice to train its two models. In its experiments, dropout was applied in training one of the two, the discriminator.
- [src-vae-2013](src-vae-2013.md) (cites) VAE: The GAN paper cites the variational autoencoder as another way to train a generator by passing error signals back through it. The autoencoder uses a separate network to estimate the hidden factors behind each example.
- jensen-shannon-divergence (related) Jensen-Shannon divergence: With the best possible discriminator, the paper uses Jensen–Shannon divergence to show when the generator’s training objective is lowest. The measure is zero only when the generated and real data follow the same distribution.
- mode-collapse (related) Mode collapse: The paper warns of this failure under the name “Helvetica scenario”: if the generator is trained too much without updating the discriminator, it turns too many different inputs into the same output and loses variety.
- [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md) (treated-in) GAN, VAE and diffusion: Sets this work beside others on the same question.
- [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) (later-work) AI for multi-omics in cancer research: A later review that describes this work.
- [src-dall-e-2021](src-dall-e-2021.md) (later-work) DALL-E: A later paper that mentions this work.
- [src-ddpm-2020](src-ddpm-2020.md) (later-work) DDPM: A later paper that mentions this work.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that sets itself beside this work.
- [src-ncsn-2019](src-ncsn-2019.md) (later-work) NCSN: A later paper that sets itself beside this work.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (later-work) Latent diffusion (Stable Diffusion): A later paper that sets itself beside this work.
- [src-stylegan-2019](src-stylegan-2019.md) (later-work) StyleGAN: A later paper that takes something from this work into its own.

## Common confusions

- **Title — "Nets" vs "Networks":** the paper's own document title (and the published NIPS 2014 version) is "Generative Adversarial **Nets**"; arXiv lists the same paper as "Generative Adversarial **Networks**" (arXiv:1406.2661). Same paper, two title forms.
- **GAN vs VAE vs diffusion:** all three are generative, but GAN is *adversarial and implicit* (it defines $`p_g`$ only through $`G`$, with no explicit density), VAE maximises a variational lower bound on the data likelihood, and diffusion models learn to reverse a noising process. Don't conflate "generative model" with "GAN".
- **The discriminator is not part of the generator:** after training, only $`G`$ is used to generate samples; for that purpose $`D`$ is scaffolding. A common beginner error is to think $`D`$ is part of the final generator. (The paper's §7 does suggest reusing discriminator features for semi-supervised classification.)
- **Two different $`G`$ losses:** the *theoretical* analysis and Algorithm 1 use the minimax loss $`\log(1 - D(G(z)))`$; the paper notes that in practice this “may not provide sufficient gradient” early on and that one “can” instead train $`G`$ to maximise $`\log D(G(z))`$ (later called the **non-saturating** loss), for stronger early gradients. It does not say which loss its experiments used. The paper says the two give “the same fixed point of the dynamics of G and D” but different gradient behaviour.
- **"Helvetica scenario" = mode collapse:** the paper's idiosyncratic name for $`G`$ collapsing many $`z`$ values to one $`x`$. Modern literature calls it mode collapse.
- **GAN vs noise-contrastive estimation (NCE):** both fit a generative model with a discriminative criterion; the paper says “In NCE, as in this work, a discriminative training criterion is employed to fit a generative model”. In NCE “the generative model itself is used to discriminate generated data from samples a fixed noise distribution” (sic), and, as the paper puts it, “Because NCE uses a fixed noise distribution, learning slows dramatically after the model has learned even an approximately correct distribution over a small subset of the observed variables”; GAN trains a *separate* discriminator against a generator that keeps changing.
- **Parzen-window log-likelihood is a proxy, not the true likelihood:** GAN has no tractable likelihood; Table 1's numbers come from a Gaussian-kernel density estimate the authors themselves say has “somewhat high variance” and does not perform well in high-dimensional spaces.

## Glossary terms

- **Generator ($`G`$)** — a network mapping noise $`z\sim p_z`$ to data-space samples; implicitly defines the distribution $`p_g`$.
- **Discriminator ($`D`$)** — a network outputting the probability that an input is real rather than generated.
- **Minimax game / value function $`V(D,G)`$** — the adversarial objective $`G`$ minimises and $`D`$ maximises (Eq. 1).
- **Non-saturating loss** — the alternative generator objective the paper suggests, "maximize $`\log D(G(z))`$" in place of "minimize $`\log(1-D(G(z)))`$" (a later community name; the 2014 paper describes the technique without coining the term).
- **Jensen–Shannon divergence (JSD)** — a symmetric divergence between two distributions (not a distance metric); the optimal GAN game minimises $`2\cdot\mathrm{JSD}(p_{data}\|p_g)`$.
- **Parzen window estimate** — a kernel density estimate used here as a stand-in for the (intractable) model likelihood.
- **Helvetica scenario (mode collapse)** — the paper's own name for the generator producing too little diversity by mapping many noise inputs to the same output; "mode collapse" is the modern term.
- **$`k`$ (discriminator steps)** — the hyperparameter for how many $`D`$-updates per $`G`$-update; $`k=1`$ in the experiments.

## Quotes

- "We propose a new framework for estimating generative models via an adversarial process, in which we simultaneously train two models: a generative model $`G`$ that captures the data distribution, and a discriminative model $`D`$ that estimates the probability that a sample came from the training data rather than $`G`$." (Abstract, p.1)
- "This framework corresponds to a minimax two-player game." (Abstract, p.1)
- "The generative model can be thought of as analogous to a team of counterfeiters, trying to produce fake currency and use it without detection, while the discriminative model is analogous to the police, trying to detect the counterfeit currency." (§1, p.1)
- "There is no need for any Markov chains or unrolled approximate inference networks during either training or generation of samples." (Abstract, p.1)
- "While we make no claim that these samples are better than samples generated by existing methods, we believe that these samples are at least competitive with the better generative models in the literature and highlight the potential of the adversarial framework." (§5, p.6) *(Until 2026-08-26 this quotation stopped after “literature” and closed with a full stop, with no ellipsis — a sentence terminator the source does not have. Restored in full rather than marked with an ellipsis, since the omitted clause carries the authors' own claim.)*

## Open Questions
- How exactly does the practical non-saturating loss change the divergence being minimised (later work argues it is no longer the symmetric JSD)? Worth a concept page once Wasserstein-GAN / f-GAN papers are ingested.
- The "Helvetica scenario" / mode collapse is named but not quantified here — how was it diagnosed and mitigated in later GANs?
- Parzen-window evaluation was later criticised as misleading (Theis et al., 2016); track this when adding evaluation-of-generative-models material.
- Relationship to [src-vae-2013](src-vae-2013.md) and [src-ddpm-2020](src-ddpm-2020.md) as a three-way comparison (GAN vs VAE vs diffusion): see [gan-vs-vae-vs-diffusion](../comparisons/gan-vs-vae-vs-diffusion.md).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-17 — reciprocal lineage backfill: added [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (led-to) to `## Connections`. Reciprocates Stable Diffusion / LDM's already-audited `builds-on` (its perceptual-compression autoencoder uses a patch-based adversarial/GAN loss; SD's `lineage:` lists `goodfellow2014gan`) — Gate-3 `a6f022d8` Minor (reciprocity gap). Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the five AI-audit fields preserved. A `stale-reverify` queue entry was appended per the §6 editor-requeue duty (non-cosmetic edit to a trust-terminal page); the resulting `last_updated` > `cross_model_verified_on` staleness soft-warn is expected and benign.
- 2026-10-15 — **`cross-verified → draft`** under the held-trusted Step-6 `rejected` terminal (ADR 0016), on the owner's ruling A of 2026-10-15 (residual drain session 3, `_meta/audit-simplification-manifests/I5-decisions.md` § Round 10). The recovery sweep's full re-audit of queue row q0230 (Gate 1+2 run `20261015T215211Z-66598934`, audit-id 412aef13) tallied `rejected`: 3 Critical, 5 Major, 23 Minor. The Criticals: L41 calls sampling without an explicit density 'a genuinely new idea in 2014', although the paper's §2 places that idea in earlier work (GSN, AEVB, stochastic backpropagation); L126 calls VAE and DDPM 'likelihood-free', contradicting the trusted VAE and DDPM pages and this page's own Connections; L116 describes Figure 3 as one strip running 1 → 5 → 7, where the figure shows two strips (1 → 5 and 7 → 9 → 1). Independent V-rounds on the rendered PDF confirmed every Critical and Major. The one Step-6 disconfirmation attempt upheld L41 (Critical, wrong attribution) and L126 (Critical), and confirmed L116 as a real error but dissented to Major; `rejected` stands on the wrong-attribution Critical. The five AI-audit fields are stripped. The page is not repaired in this commit; the findings are listed in the report `_meta/audit-reports/2026-10-15-2309-src-gan-2014-reaudit1.md` (git-ignored) and its ledger, for the re-promotion audit. Cascade: one frontmatter citer, `wiki/concepts/dropout.md` (`sources:`), surfaced for re-review in `wiki/log.md`.

</details>

