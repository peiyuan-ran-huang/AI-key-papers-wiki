---
title: "Generative modeling via drifting"
type: source
tags: [generative, drifting, transformer, kernel, image-generation, robotics]
created: 2026-10-05
last_updated: 2026-12-10
status: cross-verified
sources: [deng2026drifting]
citation_key: deng2026drifting
arxiv_id: "2602.04770"
url: "https://lambertae.github.io/projects/drifting/"
year: 2026
category: generative
architecture_family: transformer
paradigm: generative
task: class-conditional-image-generation
venue: "arXiv preprint, v2 (2026-02-06)"
key_innovation: "Train a single-pass generator toward frozen targets supplied by a distribution-dependent drifting field, moving distribution evolution into training rather than iterative inference."
lineage: [sauer2022styleganxl]
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Generative modeling via drifting (2026)

## TL;DR

Drifting Models train a generator by moving its current outputs toward a frozen, drifted target computed from real and generated samples. Iteration occurs in training; generation uses a single network evaluation. The supplied report obtains FID **1.54** in latent space and **1.61** in pixel space on class-conditional ImageNet **256×256**, but small drift alone is not a general guarantee of matching the data distribution. (Abstract; §§3, 5–6.)

Source: Mingyang Deng, He Li, Tianhong Li, Yilun Du and Kaiming He. The printed affiliations are MIT for Deng, both Li authors and He, and Harvard University for Du; these are affiliations, not institutional endorsements. The supplied **28-page v2** is dated **6 February 2026**; arXiv records v1 on **4 February 2026**. [Canonical record](https://arxiv.org/abs/2602.04770) and the [author project page](https://lambertae.github.io/projects/drifting/) matched title, byline, identifier and year at ingest. Local original: src-drifting-2026.pdf, SHA-256 `4c6de150102edf01fdde787a2bc6d20962cd2021769db09e41c4ac7fb4ab852f`. This page covers the entire supplied PDF, including references and Appendices A–C. Local inventory lists no separate supplement; the linked code/demo is not treated as independently ingested evidence.

## 🎓 For the newcomer

**Intuition.** Imagine a cloud of generated examples and a cloud of real examples. For each generated example, estimate attraction toward nearby real examples and repulsion from nearby generated examples. Their difference supplies a direction for changing the generator. When the two distributions match, the ideal field cancels. The final trained network maps fresh noise directly to an example; it does not walk that example along the field during inference. (§§3.1–3.3.)

**Prerequisites.** [Embedding space](../concepts/embedding-space.md) explains why distances between learned features matter. [Softmax](../concepts/softmax.md) turns distance scores into weights. [DDPM](src-ddpm-2020.md) supplies a contrasting example of iterative inference. Here the paper's $`q`$ means the generator's output distribution, rather than DDPM's forward noising process. (§§2–3.)

**Analogy — a teaching analogy, not an epidemiological equivalence.** Think of a simulator producing synthetic patient profiles. During development, compare its simulated cloud with an observed cohort and use the mismatch to adjust the simulator; after fitting, generate a profile in one call. This illustrates training-time adjustment versus inference-time iteration. The paper evaluates images and robotic control, not patients, causal validity, clinical safety or privacy. Attraction/repulsion in feature space would not by itself establish any of those properties. (§§3, 5.)

**Why it mattered.** The report proposes a route to native one-step generation through a drifting-field objective, rather than distilling a multi-step diffusion model or approximating its trajectories. Its reported ImageNet comparison concerns the methods and settings in the February 2026 report, not a continuously updated ranking. The importance is a different training formulation with strong reported single-step results; the authors leave the converse equilibrium guarantee open. (§§1–2, 5–6.)

## Background

A generator $`f`$ maps random input to outputs. The resulting **pushforward distribution** is the distribution of those outputs, $`q=f_{\#}p_\epsilon`$. Matching each output to a preassigned target is different from matching this whole distribution to $`p_{\mathrm{data}}`$. (§§1, 3.1.)

The paper contrasts its method with diffusion/flow models that iterate at inference, GANs with adversarial optimization, VAEs with an ELBO, normalizing flows with invertibility/Jacobian constraints, and moment-matching methods based on MMD. These are the paper's conceptual comparisons, not a claim that every generative method must use many inference steps. (§2.)

Drifting preserves the ability to train iteratively while giving the deployed generator a single-pass form. Its ImageNet implementation uses pretrained feature encoders and, for latent generation, a VAE tokenizer; the captions' “trained from scratch” therefore does not mean that the entire system is trained without pretrained components. (§4; Tables 3, 5–6; Appendix A.)

## Method

**Distribution evolution.** With $`x=f_\theta(\epsilon)`$ and $`\epsilon\sim p_\epsilon`$, the generated distribution is $`q_\theta`$. Training produces a sequence of networks and hence distributions. The idealized sample update is

```math
x_{i+1}=x_i+V_{p,q_i}(x_i).
```

This describes the training-time target construction; a neural optimizer need not exactly realize that sample displacement after a parameter update. Inference evaluates the final generator rather than repeatedly applying this equation. (§§3.1–3.2, Eqs. 1–5.)

**Equilibrium and its direction.** Proposition 3.1 states that anti-symmetry, $`V_{p,q}(x)=-V_{q,p}(x)`$, gives

```math
q=p\ \Longrightarrow\ V_{p,q}(x)=0\quad\text{for all }x.
```

The reverse implication is false for arbitrary fields. Anti-symmetry is a sufficient construction used here, not a proof that all zero-drift states are correct or that optimization converges. The broader framework requires a field that vanishes when the distributions match. (§§3.2–3.3; §6.)

**Frozen-target objective.** The raw-space loss is

```math
\mathcal L=\mathbb E_\epsilon\left[\left\|f_\theta(\epsilon)-\mathop{\mathrm{stopgrad}}\nolimits\!\left(f_\theta(\epsilon)+V_{p,q_\theta}(f_\theta(\epsilon))\right)\right\|^2\right].
```

Although its numerical value equals the expected squared drift, its differentiation is not direct differentiation through that drift: the entire target is frozen. Appendix C.2 writes the output gradient as $`\partial L(x)/\partial x=-2V(x)`$. Generated samples in the batch also serve as negatives, while positives are sampled from real data. (§3.2, Eq. 6; Algorithm 1; Appendix C.2, Eqs. 34–36.)

**Attraction minus repulsion.** For $`y^+\sim p`$ and $`y^-\sim q`$, define

```math
V_p^+(x)=\frac{\mathbb E_p[k(x,y^+)(y^+-x)]}{Z_p(x)},\qquad V_q^-(x)=\frac{\mathbb E_q[k(x,y^-)(y^--x)]}{Z_q(x)},
```

```math
Z_p(x)=\mathbb E_p[k(x,y^+)],\quad Z_q(x)=\mathbb E_q[k(x,y^-)],\quad V_{p,q}(x)=V_p^+(x)-V_q^-(x).
```

The paper uses $`k(x,y)=\exp(-\|x-y\|/\tau)`$ with **unsquared** Euclidean distance and temperature $`\tau`$. This normalized mean-shift construction admits the jointly weighted positive-minus-negative formulation of Eq. 11. Algorithm 2 excludes the generated sample's self-interaction, combines row and column softmax weights through their geometric mean, then forms weighted positive and negative sums. (§3.3, Eqs. 8–12; Appendix A.1.)

**Feature-space matching.** Replace the raw output in the regression loss by $`\phi(x)`$ and drift in that feature space. The target is $`\mathop{\mathrm{stopgrad}}\nolimits(\phi(x)+V(\phi(x)))`$, not the feature of a paired ground-truth image. The stated distribution-matching aim here is $`\phi_{\#}q`$ versus $`\phi_{\#}p`$, the distributions after feature extraction; it is not a proof of matching the original image distributions. Losses use multiple scales and spatial locations. Features are used in training, not inference. Gradients pass through the feature encoder and, when needed, the VAE decoder to reach the generator; stop-gradient freezes the target, not the prediction branch. (§3.4, Eqs. 13–14; §4; Appendix A.4–A.5.)

**Generator and feature encoder.** The image generator is a DiT-style Transformer with class/CFG conditioning, adaLN, in-context tokens, and the architecture changes listed in Appendix A.2. Latent generation maps **32×32×4** noise to SD-VAE latents using patch size **2**; pixel generation maps **256×256×3** noise to pixels using patch size **16**. The feature encoder is a separate training component: the customized MAE uses a convolutional ResNet encoder and a U-Net-style decoder for pretraining. Pixel experiments also use ConvNeXt-V2 features. Thus `architecture_family: transformer` describes the image generator; it does not classify every encoder or the robotic policy architecture. (§4; Appendix A.2–A.4.)

**Implementation details from Appendix A.**

- Random style conditioning uses **32** random indices into a codebook of **64** learnable embeddings; these are summed into conditioning rather than appended as additional sequence tokens. The generator also has **16** in-context tokens. (A.2.)
- The customized MAE masks **2×2** patches independently with **50%** probability, zeroes them rather than removing tokens, and minimizes reconstruction error on masked regions. Classification fine-tuning for the strongest encoder runs **3k** iterations with a classifier/reconstruction mixture, warming its classifier weight from **0** to **0.1** over **1k** iterations. (A.3.)
- Multi-scale features include location vectors, global mean/std, and local mean/std over **2×2** and **4×4** patches, plus an input squared-value summary. Feature and drift magnitudes are normalized from batch statistics, sharing scales across spatial locations. (A.5–A.6.)
- A.6 uses temperatures **{0.02, 0.05, 0.2}**, describes summing normalized fields before Eq. 26, and normalizes drift by its per-dimension root mean square. Table 8 instead describes one loss per temperature and summing losses; this source-internal wording difference is unresolved here. (A.6; Table 8.)
- Real samples are cached in per-class queues of size **128** and a global unconditional queue of size **1000**; the described update pushes **64** new real samples per training step and samples without replacement. The authors call a specialized data loader a more principled solution. (A.8.)
- An epoch is counted from generated samples, with effective batch $`B=N_cN_{\mathrm{neg}}`$. The best latent L/2 configuration reports **1280** generator epochs, **1280** MAE pretraining epochs, $`N_c=128`$, $`N_{\mathrm{pos}}=64`$, $`N_{\mathrm{neg}}=64`$ and $`B=8192`$; pixel L/16 reports **640** generator epochs. This is not a wall-clock or total-training-cost comparison. (§4; Table 8.)

**Classifier-free guidance (CFG).** Positives come from the conditioned class. Extra unconditional real samples are mixed into negatives:

```math
\widetilde q(\cdot\mid c)=(1-\gamma)q_\theta(\cdot\mid c)+\gamma p_{\mathrm{data}}(\cdot\mid\varnothing),\qquad \alpha=\frac{1}{1-\gamma}\geq1.
```

The desired equality $`\widetilde q=p_{\mathrm{data}}(\cdot\mid c)`$ formally yields

```math
q_\theta(\cdot\mid c)=\alpha p_{\mathrm{data}}(\cdot\mid c)-(\alpha-1)p_{\mathrm{data}}(\cdot\mid\varnothing).
```

These are the paper's equilibrium/extrapolation equations, not an unconditional existence guarantee for any requested scale. Footnote 2 says the unconditional negatives should exclude the conditioned class, but the implementation uses the unconditional distribution for simplicity. The network is trained with sampled $`\alpha`$ as input and accepts a chosen $`\alpha`$ at inference, preserving **1 NFE**. The best latent L/2 FID uses $`\alpha=1.0`$; training nevertheless includes a CFG-conditioned regime. (§3.5, Eqs. 15–16; §4; Appendices A.7, B.3.)

**Appendix C: what the derivations establish.** C.1 assumes full support, a finite-dimensional linearly independent density basis, sufficiently diverse probes, and linear independence of the antisymmetric interaction vectors. Under those assumptions, exact zero drift forces matching basis coefficients. Its extension to approximate/general distributions is an identifiability argument, called a heuristic in §3.3; it supplies no general convergence theorem or quantitative approximate-error bound. C.2 relates a special drifting field to an MMD gradient, while distinguishing normalized kernels, drift normalization and the CFG construction. The authors report unsuccessful MMD experiments, not a general impossibility result for MMD. (Appendices C.1–C.2; §§3.3, 6.)

## Results

**Class-conditional ImageNet 256×256.** Tables 5–6 use FID on **50K** generated images, CFG where applicable, and generators trained from scratch rather than distilled. The selected rows below are copied from the report. Latent parameter counts include **generator + decoder**; pixel counts are generator-only. FID↓ and IS↑ are the table's reported metrics, not clinical quality measures. (§5.2; Tables 5–6.)

| Setting / method | Parameters as reported | NFE | FID↓ | IS↑ |
|---|---|---|---|---|
| Latent: Drifting B/2 | 133M+49M | 1 | 1.75 | 263.2 |
| Latent: Drifting L/2 | 463M+49M | 1 | 1.54 | 258.9 |
| Latent: iMeanFlow-XL/2 | 610M+49M | 1 | 1.72 | 282.0 |
| Latent: SiT-XL/2+REPA | 675M+49M | 250×2 | 1.42 | 305.7 |
| Pixel: Drifting B/16 | 134M | 1 | 1.76 | 299.7 |
| Pixel: Drifting L/16 | 464M | 1 | 1.61 | 307.5 |
| Pixel: StyleGAN-XL | 166M | 1 | 2.30 | 265.1 |
| Pixel: SiD2, UViT/1 | – | 512×2 | 1.38 | – |

The latent result is the paper's best FID among its listed single-step comparisons; it is not the best FID among all listed multi-step methods. Likewise, pixel L/16 improves on listed one-step baselines, but the table contains a multi-step **1.38** FID. The report gives pixel Drifting **87G** FLOPs versus StyleGAN-XL **1574G** FLOPs; this comparison is not a measured training-cost or end-to-end deployment-latency comparison. (§5.2; Tables 5–6.)

**Ablation default: latent B/2, 100 generator epochs.** Table 1 reports FID **8.46** for the antisymmetric field, **41.05** for $`1.5V^+-V^-`$, **46.28** for $`V^+-1.5V^-`$, **86.16** for $`2V^+-V^-`$, **112.84** for $`V^+-2V^-`$ and **177.14** for attraction alone. This destructive study supports balanced attraction/repulsion in this setting; it is not a proof that anti-symmetry alone guarantees successful generation. (§5.2; Table 1.)

Table 2's positive-sample sweep reports FID **20.43, 10.39, 8.97, 8.46** at $`N_{\mathrm{pos}}=\{1,16,32,64\}`$, holding $`N_c=64`$ and $`N_{\mathrm{neg}}=64`$. Its negative-sample sweep reports **11.82, 10.16, 9.32, 8.46** with $`(N_c,N_{\mathrm{pos}},N_{\mathrm{neg}})`$ equal to **(512,8,8), (256,16,16), (128,32,32), (64,64,64)**. Positive and negative counts therefore change together in that second sweep; it is not an isolated negative-count experiment. The caption writes $`B=N_cN_{\mathrm{pos}}`$, whereas §4 and Table 8 define effective generated batch using $`N_{\mathrm{neg}}`$; retain this distinction rather than silently fixing the caption. (Table 2, p. 7.)

Table 3 gives **11.05** FID with SimCLR and **8.41** with MoCo-v2. The customized latent-MAE sequence gives **8.46, 7.26, 6.49, 6.30** at widths **256, 384, 512, 640**, each at **192** SSL epochs; width **640** at **1280** SSL epochs yields **4.28**, then classification fine-tuning gives **3.36**. Table 4 moves from the **3.36** B/2 baseline to **2.51** at **320** generator epochs, **1.75** with longer training plus hyperparameter changes at **1280** epochs, and **1.54** with L/2 at **1280** epochs. Encoder pretraining epochs and generator epochs are different quantities. (Tables 3–4.)

**Further appendix results.** Pixel B/16 at **100** generator epochs obtains **32.11** FID with the weaker MAE, **9.35** with the stronger MAE plus classification fine-tuning, and **3.70** after adding ConvNeXt-V2. Table 10 reports **2.19** at **320** epochs, **1.76** at **640**, and **1.61** for L/16 at **640**. Kernel normalization ablations give **8.46** for softmax over both axes, **8.92** over $`y`$ only, and **10.54** without normalization. (Appendices B.1–B.2; Tables 9–11.)

Figure 5 shows an FID/IS tradeoff as CFG changes; its caption places the optimum at **1.0** for L/2 and **1.1** for B/2. Figure 6 retrieves top-**10** nearest ImageNet training images using CLIP cosine similarity and presents examples the authors interpret as visually distinct. This is a qualitative nearest-neighbor analysis, not a comprehensive memorization or privacy test. Figures 11–15 use a different quality-matched setting from Table 5: Drifting L/2 at **CFG=1.5** has **FID 3.01, IS 354.4**, compared with the displayed iMF XL/2 samples at **FID 3.92, IS 348.2**, with **CFG ω=6.0** and interval **[0.2, 0.8]**. Both use **1 NFE**. (Appendices B.3–B.5; figure captions.)

**Robotic control.** Drifting Policy replaces the diffusion-based action generator within the Diffusion Policy evaluation protocol, computing drift on raw control representations without a feature encoder. Table 7 averages success rates over the last **10** checkpoints and compares **100 NFE** versus **1 NFE**. Selected rows illustrate both gains and losses; they are not independent-trial confidence intervals. (§5.3; Table 7.)

| Task / setting | Diffusion Policy, 100 NFE | Drifting Policy, 1 NFE |
|---|---|---|
| Lift / state | 0.98 | 1.00 |
| Can / visual | 0.97 | 0.99 |
| ToolHang / state | 0.30 | 0.38 |
| ToolHang / visual | 0.73 | 0.67 |
| PushT / state | 0.91 | 0.86 |
| BlockPush / phase 2 | 0.11 | 0.16 |
| Kitchen / phase 4 | 0.99 | 0.96 |

**Limits of the reported evidence.** The authors were unable to make ImageNet generation work without a feature encoder, even with a latent VAE. Their toy demonstrations include recovery from an initially collapsed mode, but do not prove universal mode-collapse avoidance. The selected main comparison/ablation tables provide no per-row uncertainty intervals. The paper leaves field/kernel, feature-encoder and generator design choices open; its results do not establish clinical suitability or performance in untested domains. (§§5.1–5.3, 6; Appendix C.)

## Figures

[figure-extract-deferred] No figure crops are embedded. The inventory below summarizes the printed captions and surrounding source text; in-figure labels are identified separately when used. Safe full-page renders for pp. **3, 7, 8, 13, 15, 18, 24** were viewed for equations, tables and the qualitative-comparison protocol. Other figure images are not characterized from unviewed captures. Raster extraction can be backfilled later.

Collective attribution for this deferred inventory: **Source: Deng et al. (2026), Generative Modeling via Drifting, Figures 1–15 and Tables 1–11.**

- **Figure 1, p. 1:** Caption describes training-time evolution of the pushforward distribution and a drifting-field loss that approaches zero at matching distributions.
- **Figure 2, p. 4:** Caption illustrates the difference between positive and negative mean-shift vectors, attracting toward real and repulsing from generated samples.
- **Figure 3, p. 6:** Caption describes a bimodal toy distribution with three initializations, including a collapsed initialization; this is a toy example.
- **Figure 4, p. 6:** Caption describes generated points and declining drift-loss values across training, with a logarithmic loss axis.
- **Figure 5, p. 17:** Caption reports CFG/FID/IS tradeoffs for B/2 and L/2; no curve values are inferred from an unviewed graph.
- **Figure 6, p. 17:** Caption describes top-10 CLIP-based nearest-neighbor retrieval from the ImageNet training set.
- **Figure 7, p. 20; Figure 8, p. 21; Figure 9, p. 22; Figure 10, p. 23:** Each caption identifies an uncurated latent-L/2 sample sheet at CFG **1.0**, FID **1.54**, IS **258.9**. The species/class labels inside those sheets are not caption quotations.
- **Figure 11, p. 24; Figure 12, p. 25; Figure 13, p. 26; Figure 14, p. 27; Figure 15, p. 28:** Captions identify five side-by-side iMF comparisons at the separately reported CFG/IS-matching protocol above. The p. 24 render confirms the left/right model labels and caption settings; no unseen sheet is given a visual-quality judgment.
- **Tables 1–7, pp. 6–8:** Anti-symmetry, sample counts, feature encoders, scaling, latent comparison, pixel comparison and robotics, respectively.
- **Table 8, p. 13:** Training/architecture configurations. Its printed pixel-generator input-size cells say **32×32×4**, despite §4/A.2 specifying **256×256×3** for pixel generation; its block-type row says **bottleneck**, while Table 3/A.3 describe **basic** blocks for the customized MAE. These are source-internal discrepancies, not extraction corrections.
- **Tables 9–10, p. 16; Table 11, p. 17:** Pixel-space ablation/scaling and kernel normalization, respectively. Additional unnumbered appendix tables cover style conditioning, multi-scale features and temperatures. **Algorithms 1–2**, pp. 4/12, specify the training loss and field computation; they are pseudocode, not executed verification.

## Key innovation

The defining idea is a distribution-dependent field whose matched-distribution equilibrium supplies frozen regression targets during training. The deployed generator therefore does not need to traverse a learned denoising/flow trajectory. This is distinct from merely reducing an existing iterative sampler's step count. (§§1–3.)

The feature-space and training-time CFG constructions turn that idea into the reported image-generation system. Their importance is empirical and conditional on encoder/implementation choices; the zero-drift converse remains an open theoretical issue. (§§3.4–5; Appendix C.)

## Lineage

**Array interpretation.** `lineage` records the paper's own per-work derivation claims, not the full set of related work or the vault's coverage. The entire report, including Appendix A's “following/inspired by” sites and Appendix C's MMD discussion, was read for such claims; one is emitted.

**Builds on — style tokens.** Appendix A.2 (p. 12) says: “Inspired by StyleGAN (Sauer et al., 2022), we introduce an additional 32 “style tokens”: each of which is a random index into a codebook of 64 learnable embeddings.” The paper names that work as the inspiration for a component it introduces itself and describes the component's mechanism in its own terms, so `sauer2022styleganxl` is emitted. The cited work is Sauer, Schwarz and Geiger, *StyleGAN-XL: Scaling StyleGAN to large diverse datasets* (SIGGRAPH 2022), which is also a pixel-space baseline in Table 6; it is not Karras et al.'s original StyleGAN. No vault page for StyleGAN-XL exists, so the key is a bibliographic-only forward reference.

**Mean shift — a constituent, so no key.** §3.3, p. 3 says: “We define the following fields inspired by the mean-shift method (Cheng, 1995)”. Figure 2 then names what the field is made of: $`V_p^+`$ “is the mean-shift vector of the positive samples (blue)” and $`V_q^-`$ the mean-shift vector of the negative samples, and Eq. 10 takes their difference. Because the field is built from mean-shift vectors, the cited method is part of the component rather than only its inspiration, so no key is emitted. Appendices C.1 and C.2 treat mean shift as an instance and an interpretation within the paper's own framework; neither makes a separate design-origin claim. The bibliography names Cheng's *Mean shift, mode seeking, and clustering* (1995). (§3.3; Figure 2; Appendices C.1–C.2.)

**Other implemented ingredients.** The report says “We adopt a DiT-style Transformer” (A.2) and “we develop a customized ResNet-style MAE model as the feature encoder for drifting loss” (A.3): named architectures it instantiates and modifies. A.2's “Following (Li & He, 2025), we prepend 16 learnable tokens” and “Following (Yao et al., 2025), we use SwiGLU …” adopt published recipes as generator components. A.8's cached queue is “similar to the queue used in MoCo (He et al., 2020)”, a comparison for an implementation device. §3.2's stop-gradient target is formed “following (Chen & He, 2021; Song & Dhariwal, 2023)”, two works cited together for one recipe. CFG conditioning is adopted (“We follow (Geng et al., 2025b) and adopt CFG-conditioning”, §4), and §3.5's “This follows the spirit of original CFG” describes the paper's own Eq. 16 result rather than deriving it from a named work. None of these is emitted.

**Comparisons and demonstrations.** DDPM/flow models and iMF are contrasts/baselines. The robotics experiment follows Diffusion Policy's protocol and replaces its generator to demonstrate drifting on control; it does not make every protocol component an ancestor of the drifting formulation. Appendix C.2 derives an MMD-related special case and distinguishes the formulations, rather than claiming a per-work extension of a named MMD paper. These relationships remain in prose and Connections. **Led to:** no descendant work is asserted from this source alone.

**Bibliographic note.** The titles and years of Cheng (1995) and Sauer et al. (2022) above are transcribed from this report's reference list, and no DOI is given for either. The main paper's arXiv identifier and author-based citation key were verified against canonical arXiv and the author project page.

## Connections

- [src-ddpm-2020](src-ddpm-2020.md) (contrasts-with) — the report contrasts training-time drift with diffusion's iterative inference; the symbols $`p,q`$ play different roles.
- [src-dit-2023](src-dit-2023.md) (uses-architecture) — a DiT-style image generator is an ingredient; sharing the architecture does not make the drifting objective a diffusion objective.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (uses-tokenizer) — the latent variant uses SD-VAE, while the pixel variant outputs images directly.
- [src-mae-2021](src-mae-2021.md) (uses-objective) — a customized convolutional MAE supplies feature space; it differs from the standard ViT-based MAE.
- [src-moco-2019](src-moco-2019.md) (uses-encoder-or-queue) and [src-simclr-2020](src-simclr-2020.md) (uses-encoder) — representation-learning encoders and queue comparisons, not claimed derivation of the drifting paradigm.
- [softmax](../concepts/softmax.md) (uses) and [embedding-space](../concepts/embedding-space.md) (uses) — distance-based weighting and representation-space geometry support the implemented field.
- [contrastive-learning](../concepts/contrastive-learning.md) (contrasts-with) — the paper relates its positive and negative samples to contrastive representation learning (§2) and its kernel softmax to InfoNCE (§3.3), but here positives and negatives are real and generated samples for distribution matching; see Common confusions.

## Common confusions

- **Training drift versus inference trajectory.** The field constructs training targets; the deployed generator is single-pass. (§3.)
- **Zero drift versus correct distribution.** Matching distributions implies zero drift; reversing that implication needs extra conditions, and general convergence is not established. (§§3.2, 6; C.1.)
- **Loss value versus loss gradient.** Stop-gradient makes the displayed squared-drift value different from directly differentiating the squared field norm. (§3.2; C.2.)
- **One NFE versus one operation.** NFE counts generator evaluations. A latent sample also needs a decoder; the training feature encoder is not an inference component. (Tables 5–6; §3.4.)
- **From scratch versus no pretrained machinery.** The generator is not distilled, but the reported system relies on pretrained encoders/tokenizers. (§4; Table 3.)
- **Pixel generation versus feature-free training.** Outputting pixels removes the latent VAE route, not the feature-space training loss. Raw-space robotics is a separate setting. (§§4, 5.2–5.3.)
- **CFG=1 versus no CFG training.** The best latent inference scale is 1.0, while the generator was trained with sampled CFG strengths. (A.7; B.3.)
- **Contrastive ingredients versus contrastive paradigm.** Positives/negatives and similarity kernels resemble [contrastive learning](../concepts/contrastive-learning.md), and §3.3 says the kernel's softmax “is similar to that of InfoNCE (Oord et al., 2018) in contrastive learning” (p. 4). The shared words do not mean the same thing. In contrastive representation learning a positive is a matching pair of real items (for example two augmented views of one image), a negative is a non-matching item, and τ divides (typically cosine) similarities between learned embeddings. Here a positive is a real data sample, a negative is a generated sample (plus unconditional real samples under CFG), and τ scales an unsquared ℓ2-distance kernel. This page's `paradigm: generative` refers to learning an output distribution, not a representation. (§§2, 3.3, 3.5; Eq. 12.)
- **Toy/nearest-neighbor evidence versus guarantees.** A recovered toy mode and selected distinct nearest neighbors establish neither universal collapse avoidance nor privacy. (§5.1; B.4.)

## Glossary terms

- **Pushforward** — the output distribution induced by applying $`f`$ to random inputs: $`f_{\#}p_\epsilon`$. (Eq. 1.)
- **Drifting field** — a distribution-dependent vector function specifying a desired sample displacement during training. (§3.2.)
- **Anti-symmetry** — exchanging the real/generated distributions changes the field's sign. (Eq. 3.)
- **Positive / negative sample** — real data / generated data in the basic objective; CFG adds unconditional real negatives. (§§3.3, 3.5.)
- **Stop-gradient / sg** — evaluate a target but freeze it for differentiation. (Eq. 6; C.2.)
- **Temperature** — the kernel's distance scale, controlling which samples receive weight. (Eq. 12; A.6.)
- **NFE** — number of neural function evaluations, the paper's sampling-step measure. (§1; Tables 5–7.)
- **MMD** — maximum mean discrepancy, a distribution discrepancy related to a special-case drifting field. (C.2.)
- **CFG conditioning** — feed the selected guidance strength to the generator, with its training objective adjusted by weighted unconditional negatives. (A.7.)

## Quotes

- “the converse implication does not generally hold in theory.” (§6, p. 8.)
- “we were unable to make our method work on ImageNet without a feature encoder.” (§5.2, p. 7; clause quoted verbatim.)

## Open Questions

- Which conditions make approximate zero drift imply distribution matching, with quantitative error bounds and reliable optimization? C.1's non-degeneracy/probe assumptions and heuristic extension need scrutiny.
- How much do the reported gains depend on encoder pretraining, classification fine-tuning and total training compute, rather than only generator NFE? The paper gives no controlled total-cost comparison here.
- Can raw-space image generation work without a feature encoder? The authors explicitly leave that limitation open.
- How should Table 8's pixel input-size/block-type rows, Table 2's batch notation and A.6 versus Table 8's temperature aggregation be reconciled? The supplied text and viewed renders retain these differences.
- How do robotics gains and losses behave across seeds, tasks and deployment timing? Checkpoint averages are not sufficient uncertainty or hardware-latency evidence.
