---
title: "ELF: Embedded Language Flows"
type: source
tags: [NLP, diffusion, flow-matching, generative, embedding-space, self-conditioning, distillation]
created: 2026-10-05
last_updated: 2026-10-20
status: cross-verified
sources: [hu2026elf]
citation_key: hu2026elf
arxiv_id: "2605.10938"
url: "https://arxiv.org/abs/2605.10938v2"
year: 2026
category: generative
architecture_family: transformer
paradigm: generative
key_innovation: "Learns continuous-time flows over language embeddings, using one shared-weight network for intermediate denoising and final-step token decoding rather than supervising token predictions at every denoising time."
lineage: [rombach2022ldm]
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-20
task: language-generation
venue: "arXiv technical report, v2 (2026-06-26)"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# ELF: Embedded Language Flows (2026)

## TL;DR

ELF generates language by iteratively denoising continuous embeddings and converting them to discrete tokens only at the final time step, using the same network in two modes. On the paper's OpenWebText, translation and summarization comparisons, this design gives a strong generation-quality–sampling-budget trade-off; v2 additionally reports progressive distillation for fewer sampling steps. These are benchmark results, not a guarantee of factual text or clinical usefulness.

## 🎓 For the newcomer

- **Intuition.** Instead of repeatedly choosing words while repairing a sentence, ELF first repairs a sequence of continuous vectors. A training-time encoder supplies examples of what clean vectors should look like. The generator starts from noise, refines all target positions, and finally uses its decoding mode to choose tokens. This description concerns the actual sampling state; intermediate token visualizations do not mean the sampler itself repeatedly commits to tokens.
- **Prerequisites.** [embedding space](../concepts/embedding-space.md) (vectors representing tokens in context), [self-attention](../concepts/self-attention.md) (the model can use other positions), [language modeling](../concepts/language-model.md), and [diffusion models](src-ddpm-2020.md). The flow-matching construction is explained under Method; it is not the same training objective as DDPM's noise prediction.
- **Analogy — epidemiology/biostatistics, illustration only.** Imagine generating a synthetic record by refining a whole vector of provisional measurements before converting it into report categories. ELF similarly delays discrete choices until continuous refinement finishes. This is only an analogy for representation and timing: ELF generates text, not patient records, and the paper establishes no causal interpretation, privacy guarantee or clinical validity for those vectors.
- **Why it mattered.** The paper challenges the empirical advantage of discrete diffusion language models in the settings it tests. Its continuous formulation permits image-generation techniques such as guidance to be adapted to language, while sharing denoising and decoding weights. The historical claim here is the paper's proposed direction, not a claim that ELF first invented continuous language diffusion or displaced autoregressive LLMs.

## Background

**Source and identity.** This page covers the supplied 39-page v2 PDF, including references and Appendices A–F. The byline is Keya Hu, Linlu Qiu, Yiyang Lu, Hanhong Zhao, Tianhong Li, Yoon Kim, Jacob Andreas and Kaiming He, with MIT affiliation; Hu and Qiu contribute equally and their order was decided by a coin flip (p. 1). The [canonical arXiv record](https://arxiv.org/abs/2605.10938) and [author repository citation](https://github.com/lillian039/ELF#citation), checked 2026-10-05, agree on title, author order, identifier and year. The arXiv record labels this a technical report and states that v2 adds Appendix B's distillation results; no journal acceptance is asserted here.

The paper contrasts discrete DLMs, which corrupt categorical tokens, with continuous DLMs, which corrupt token representations. Earlier continuous methods vary in their state space, intermediate token supervision and decoder design. ELF combines continuous embedding-space trajectories with continuous-time Flow Matching and a final decoding mode. Appendix A/Table 2 distinguishes training-time per-step token supervision from inference-time projection: absence of the latter alone is not ELF's whole contribution (§§1–2, pp. 1–3; Appendix A, pp. 17–18).

## Method

### Representations and the two training modes

For tokens $`s=[s_1,\ldots,s_L]\in V^L`$, a default frozen pretrained T5-small encoder produces contextual embeddings $`x`$. It is used to encode training targets; unconditional inference starts from noise without this encoder. Conditional inference still needs clean embeddings of its input prefix, so the training-only statement must not be extended to all input processing (§3.1, p. 4; §§3.3–4, p. 6).

The default embedding dimension is 512, projected through a 128-dimensional bottleneck before reaching the model's hidden size. The denoiser uses a Diffusion Transformer architecture with SwiGLU, RMSNorm, RoPE and qk-norm; in-context control tokens replace adaLN-Zero conditioning (Appendix E.1/Table 7, pp. 29–30). `architecture_family: transformer` describes this backbone; `category: generative` and `paradigm: generative` describe the text-generation contribution and objective. NLP is an alternative topical grouping, not an additional frontmatter category.

With Gaussian noise $`\epsilon`$ and $`t\in[0,1]`$, the training interpolant and velocity are

```math
z_t=tx+(1-t)\epsilon,\qquad v=\frac{dz_t}{dt}=x-\epsilon.
```

The network predicts clean embeddings $`x_\theta(z_t,t)`$, converted into $`v_\theta=(x_\theta-z_t)/(1-t)`$. Equation (1) gives the unguided denoising loss:

```math
\mathcal L_{\mathrm{MSE}}=\mathbb E_{t,x,\epsilon}\|v_\theta(z_t,t)-v\|^2
=\mathbb E_{t,x,\epsilon}\frac{1}{(1-t)^2}\|x_\theta(z_t,t)-x\|^2.
```

This expression is for the denoising branch with $`t<1`$. At $`t=1`$ the network switches modes; it does not evaluate this singular denominator. In decoding-mode training, token-wise corruption makes the input nontrivial: $`\tilde z=px+(1-p)\epsilon`$, with per-token $`p`$. The shared network and a learnable unembedding matrix $`W`$ are trained against the original tokens with

```math
\mathcal L_{\mathrm{CE}}=\mathbb E_{\tilde z}[\mathop{\mathrm{CrossEnt}}\nolimits(W x_\theta(\tilde z),s)].
```

There is therefore a decoding operation and an unembedding layer, although there is no *separate decoder network*. Final inference uses decoding mode at $`t=1`$, followed by argmax over token logits. Default training allocates 80% to MSE denoising and 20% to CE decoding; both modes share weights (§§3.1–3.2, pp. 4–5; §4, p. 6).

Appendix C.1 normalizes clean embeddings using estimated OWT means and standard deviations. Denoising times use a logit-normal schedule with $`P_{\mathrm{mean}}=-1.5`$, $`P_{\mathrm{std}}=0.8`$, and noise scale 2. Decoder corruption uses $`(0.8,0.8)`$ and noise scales 5 for OWT and 1 for conditional tasks. Decoder-mode conditioning is still $`t=1`$ even when its training input is corrupted (pp. 21–23).

### Self-conditioning and guidance

In denoising-mode training, an initial prediction $`\hat x'`$ is concatenated with $`z_t`$ with 50% probability, otherwise zeros are concatenated; a linear projection restores the original dimension and gradients through $`\hat x'`$ are stopped. At inference, self-conditioning uses the previous step's prediction, avoiding a second pass merely to obtain that prediction. Decoder mode uses zero self-conditioning (Algorithms 3–5, pp. 22–24).

Ordinary CFG combines conditional and unconditional velocities as $`v_{\mathrm{cfg}}=\omega v(z_t\mid c)+(1-\omega)v(z_t\mid\varnothing)`$. ELF trains the self-conditioning guidance into its network, rather than requiring this pair of passes at every unconditional sampling step. Equation (5)/Algorithm 3 instead regress to a stopped-gradient target:

```math
v_{\mathrm{target}}=x-\epsilon+\left(1-\frac{1}{\omega}\right)
\left(v_\theta^{\mathrm{cfg}}(z_t\mid t,c,\omega)-v_\theta^{\mathrm{cfg}}(z_t\mid t,\varnothing,\omega)\right).
```

At $`\omega=1`$ the extra term vanishes. Training samples guidance scales in $`[0.5,5.0]`$; control-token groups encode time, guidance scale and model mode. **Input-prefix guidance for conditional tasks is different:** Appendix C.2 uses standard conditional/unconditional combination at inference. The single-pass self-conditioning guidance claim is not a universal one-pass claim for conditional generation (§3.3, pp. 5–6; Appendix C, pp. 22–25).

Conditional generation prepends clean input-prefix embeddings, keeps them uncorrupted and attends bidirectionally over prefix and target. Training drops the input condition with 10% probability by zeroing those embeddings. Inference initializes the target from noise and preserves the prefix (§3.3; Appendix C.1).

### Sampling and progressive distillation

ODE sampling numerically integrates $`dz_t/dt=v_\theta(z_t,t)`$. The paper's SDE variant is explicitly an **SDE-inspired approximation**: it reinjects noise and shifts the network's evaluation time toward the noise regime; it is not claimed to be an exact SDE integrator. Algorithm 6 uses $`\alpha=1-\gamma\,dt`$, $`t_{\mathrm{back}}=\alpha t`$ and $`z_{\mathrm{back}}=\alpha z+(1-\alpha)\epsilon`$, then computes $`\hat x`$ there but updates the original state using $`(\hat x-z)/(1-t)`$. With $`\gamma=0`$ this reduces to the ODE update (pp. 5, 24–25).

The time grid starts at 0 and ends at 1, with sorted intermediate draws from the training logit-normal distribution. Each numerical denoising interval calls the network, then a **separate final decoding-mode call** chooses tokens; a reported denoising-step count is not automatically total network evaluations (Algorithms 2/5, pp. 5/24).

**ELF+PD (v2, Appendix B).** For a teacher trajectory from $`z_t`$ to $`z_r`$, Equations (3)–(4) use

```math
\tilde x=z_t+\frac{1-t}{r-t}(z_r-z_t),\qquad
\mathcal L_{\mathrm{distill}}=\mathbb E_{t,x,\epsilon}\|x_\theta(z_t,t)-\tilde x\|^2.
```

The student replaces the denoising loss with this target but retains decoding CE. A **fixed 64-step teacher** is used throughout five rounds: student steps 16, 8, 4, 2, 1, matching respectively 4, 8, 16, 32, 64 teacher substeps per interval. The first student initializes from the teacher; subsequent students initialize from the previous student. This is not a curriculum that replaces the teacher each round. Each round trains for one OWT epoch with 0.1 warmup epoch (pp. 19–20, Table 3).

## Results

### Protocol and model scale

OWT evaluation generates 1,000 samples of length 1024. **Gen. PPL is perplexity of the generated samples under pretrained GPT-2 Large**, and diversity is average unigram entropy; it is not ELF's held-out likelihood/perplexity. The paper does not use validation perplexity, noting that flow-model likelihood evaluation can require additional likelihood-specific training (§4, p. 6, footnote 2).

| Model | Depth | Hidden size | Heads | Generator parameters | OWT training epochs |
|---|---|---|---|---|---|
| ELF-B | 12 | 768 | 12 | 105M | 5 |
| ELF-M | 24 | 1056 | 16 | 342M | 4 |
| ELF-L | 32 | 1280 | 16 | 652M | 3 |

Source: Table 6, p. 30. The default frozen T5-small encoder has 35M parameters (§4); distinguish generator parameters from this encoder and its pretraining. Default ELF-B uses Muon, learning rate 0.002, global batch size 512, constant learning-rate schedule, weight decay 0 and EMA decay 0.9999 (Table 7). The main-text 5-epoch schedule describes the default; Table 6 gives fewer epochs for the larger variants.

### Unconditional generation without distillation

Table 9 reports **mean ± standard error over 6 independent evaluation runs**, seeds 0–5, not 6 independent training runs or confidence intervals. SDE sampling with the time schedule is used:

| Sampling steps | Self-conditioning CFG | Noise reinjection $`\gamma`$ | Gen. PPL ↓ | Entropy ↑ |
|---|---|---|---|---|
| 8 | 3 | 2.0 | 67.32 ± 2.25 | 5.14 ± 0.085 |
| 16 | 3 | 2.0 | 33.66 ± 1.09 | 5.16 ± 0.026 |
| 32 | 3 | 1.5 | 24.08 ± 0.16 | 5.15 ± 0.002 |

Source: Table 9, p. 31; Appendix E.2 specifies these system-comparison settings. The main text reports Gen. PPL 24 at 32 steps (§4.2), while Table 9 gives the precision above; neither replaces the other silently. ELF-B has 105M generator parameters versus around 170M for the DLM baselines (§4.2).

Table 8 estimates effective training tokens: ELF uses **45.2B** (5 × 9.04B); MDLM, Duo, FLM and LangFlow each use **524.3B**, with a listed ratio **11.6×**; MDLM+SDTT and Duo+DCD use **550.5B**, ratio **12.2×**; FMLM uses **576.7B**, ratio **12.8×**. These are source-reported counts/ratios, not independent recalculations. Base counts are estimated from batch size × training steps × sequence length, with extra training added for distillation/flow-map stages. This budget comparison does not establish equal training compute or include a stated accounting of the T5 encoder's pretraining (Appendix E.2, pp. 29/31).

Ablations find favorable trade-offs for pretrained contextual embeddings, shared denoising/decoding, x-prediction, a 128 bottleneck, denoising probability 0.8, in-context conditioning, Muon and the logit-normal sampling schedule. Their interpretation is setting-specific: prediction-target tests use a two-stage frozen encoder/decoder setup, unlike the shared-weight default; x-prediction remains stable at dimensions 512, 768 and 1024, whereas v-prediction degrades at larger dimensions and noise prediction collapses in those tests. Guidance and reinjection strength trade lower Gen. PPL against reduced entropy; scaling improves the frontier, not every individual fixed-guidance number (§4.1; Appendix D, pp. 25–29; Table 10, p. 32).

### Conditional generation

WMT14 German-to-English uses condition length 64 and target length 64 (144M total target tokens); XSum uses condition length 1024 and target length 64 (6M total target tokens). Default ELF-B is trained for 100 epochs on these tasks. Table 1 uses the validation-selected 64-step ODE sampler with self-conditioning CFG 1 and input-condition CFG 2 (§4/§4.3, pp. 6/9).

| Model | Size | De-En BLEU ↑ | XSum ROUGE-1 ↑ | XSum ROUGE-2 ↑ | XSum ROUGE-L ↑ |
|---|---|---|---|---|---|
| AR | 99M | 25.2 | 30.5 ± 0.13 | 10.2 ± 0.11 | 24.4 ± 0.12 |
| MDLM | 99M | 18.4 | 33.4 ± 0.11 | 11.6 ± 0.10 | 25.8 ± 0.10 |
| Duo | 170M (+35M) | 21.3 | 31.4 ± 0.12 | 10.1 ± 0.10 | 25.0 ± 0.12 |
| E2D2 | 99M | 24.8 | 28.4 ± 0.11 | 8.3 ± 0.09 | 22.0 ± 0.10 |
| SeqDiffuSeq | - | 21.3 | 19.3 | 1.7 | 14.1 |
| CDCD | - | 24.9 | - | - | - |
| ELF-B (Ours) | 105M (+35M) | 26.4 | 36.0 ± 0.13 | 12.2 ± 0.11 | 27.8 ± 0.12 |

Source: Table 1, p. 9. The ± terms are SE across XSum evaluation examples where available, a different uncertainty unit from Table 9's evaluation seeds. De-En results are from prior work except Duo, which the authors reproduced; XSum results are reproduced except SeqDiffuSeq, taken from prior work. Sizes marked `-` are unreported here, not zero. Appendix E.5/Table 11 describe different tokenizers, training settings and semi-autoregressive blocks among reproduced baselines; “best” means the displayed comparisons, not all language models or a controlled equal-resource trial.

### Progressive distillation

Table 4 reports the final five-round ELF+PD model on OWT, with SDE-inspired sampling:

| Sampling steps | Gen. PPL ↓ | Entropy ↑ |
|---|---|---|
| 1 | 136.10 | 5.26 |
| 2 | 68.25 | 5.24 |
| 4 | 34.33 | 5.16 |
| 8 | 23.18 | 5.07 |
| 16 | 22.12 | 5.06 |
| 32 | 21.32 | 5.04 |

Source: Table 4, p. 20. The paper reports lower Gen. PPL than its distilled baselines at each listed budget; entropy is not matched across all compared methods. Appendix B.2 uses $`\gamma=1.5`$/self-conditioning CFG 2.5 for 1–8 steps, and $`\gamma=2.0`$/CFG 2.0 for 16–32. Figure 9b estimates **90B** training tokens for ELF+PD, **2.0×** base-model training; this includes extra distillation, unlike the undistilled 45.2B in Table 8.

The curriculum itself exposes metric failure: Table 5's early students at one step have Gen. PPL **4.9**, **1.7**, **30.7**, but entropies **1.72**, **0.64**, **3.60**, respectively, marked degenerate by the paper. Thus a lower Gen. PPL alone can reward collapsed text. After distillation, the paper still reports degradation below 8 steps compared with the 8–32-step frontier; Appendix F.4's one-step example visibly contains repetitions and broken grammar (pp. 20–21/37–39).

### Qualitative evidence and limits

Figure 8's summary reference says Dunfermline climbed to the **top**, while the generated summary says it climbed off the **bottom**. Appendix F.3 also translates **States** as **countries**, and replaces a calf-muscle injury in the summarization reference with a bone injury. These are observations of the paper's displayed outputs, not newly verified claims about the underlying news events. They limit the paper's optimistic semantic-alignment wording: higher BLEU/ROUGE, low Gen. PPL and fluent-looking text are not factual-faithfulness guarantees (p. 9; pp. 34–37). The supplied report evaluates the stated text-generation tasks; it establishes no health-data application or clinical safety result.

## Figures

**[figure-extract-deferred]** No raster crops are embedded and no `figures_manifest` is asserted. The inventory below summarizes printed captions and adjacent source text; in-figure text observations are identified explicitly. Safe full-page renders were viewed for key formula/table/qualitative checks; they are evidence for those observations, not an extracted figure collection.

**Collective attribution:** Hu et al. (2026), *ELF: Embedded Language Flows*, supplied arXiv v2, Figures 1–18, Tables 1–11 and Algorithms 1–6.

| Figure | Source locator | Caption/text topic |
|---|---|---|
| 1 | p. 1 | Overview of Gen. PPL, sampling steps and model/training-budget differences. |
| 2 | p. 2 | Conceptual continuous trajectories, with discretization at the final time. |
| 3 | p. 3 | Training/sampling pipeline and the MSE versus CE modes. |
| 4 | p. 7 | CFG scale versus Gen. PPL and entropy. |
| 5 | p. 7 | Embedding choices, shared/separate decoding and ODE/SDE-inspired samplers. |
| 6 | p. 8 | Model-size scaling of the quality/diversity frontier. |
| 7 | p. 8 | Undistilled/system comparisons and effective training-token budgets. |
| 8 | p. 9 | Qualitative samples and metrics; the top/bottom discrepancy is **in-figure example text**, not caption text. |
| 9 | p. 20 | ELF+PD comparisons, training budget and guidance sweep. |
| 10 | p. 21 | Training corruption, self-conditioning, control tokens and losses. |
| 11 | p. 26 | Prediction targets across embedding dimensions. |
| 12 | p. 26 | Bottleneck dimensions under ODE and SDE-inspired sampling. |
| 13 | p. 27 | Denoising-mode probability. |
| 14 | p. 27 | In-context versus adaLN-Zero conditioning. |
| 15 | p. 27 | Muon versus AdamW. |
| 16 | p. 28 | Time schedule and SDE reinjection strength. |
| 17 | p. 28 | Input-condition CFG for translation/summarization. |
| 18 | p. 33 | Decoded visualizations of intermediate denoising predictions. |

Table inventory: **1** conditional scores (p. 9); **2** continuous-DLM survey (p. 18); **3** PD curriculum and **4** PD scores (p. 20); **5** curriculum/degenerate outputs (p. 21); **6** model sizes and **7** default configuration (p. 30); **8** token budgets and **9** seed-wise uncertainty (p. 31); **10** scale/guidance numbers and **11** reproduced conditional-baseline settings (p. 32). Selected exact numbers appear above; this page does not transcribe every ablation point. Algorithms **1–2** summarize training/inference (p. 5), **3–4** detail the two training modes (pp. 22–23), and **5–6** detail guided inference/samplers (p. 24). All raster backfill is deferred.

## Key innovation

The contribution is the continuous/discrete interface: a flow model learns clean contextual representations along its trajectory, while the same network learns robust final-step token recovery under a distinct CE training mode. That sharing, x-prediction and continuous guidance give a simpler route than adding intermediate token losses or a distinct decoder; Appendix B extends it with distillation rather than making distillation necessary for the original system-level results (§§3–4; Appendix B).

## Lineage

**Builds on — representation idea.** The frontmatter emits `rombach2022ldm` for [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (builds-on): §1 says “Following Latent Diffusion Models (LDM) [61], ELF constructs the continuous embedding space by applying an encoder model to the input discrete tokens” (p. 2). The same paragraph names LDM as the source of the encoder-derived generative space and states the change: “Unlike latent diffusion, ELF does not require a separate decoder and thus introduces no additional component at inference time.” It does not instantiate the cited LDM's image autoencoder or U-Net. Reference [61]'s title, byline and year resolve to the LDM record.

**Prior continuous DLMs, withheld.** The next paragraph says “ELF builds on prior continuous DLMs, but aims for a minimalist design” (p. 2). That clause cites no work, so it names no individual paper to emit. The works cited there as [39, 15, 21] (Diffusion-LM, CDCD and DiffuSeq) are the object of a contrast, not of the derivation: “In contrast to pioneering works on continuous DLMs [39, 15, 21] and many others that employ a per-step discretization loss”. The same paragraph contrasts ELF's high-dimensional latent space with “latent diffusion methods [46, 50, 70], which typically operate in a compressed latent space and rely on a separate decoder”. These works remain recorded here.

**Flow Matching, withheld as the formulation ELF instantiates.** §1 introduces ELF as “a class of continuous DLMs based on Flow Matching [42, 43, 3]” (p. 1), §3.1 says “we formulate the denoising process in the resulting embedding space using Flow Matching [42, 43, 3]”, and §3.2 says “As in standard Flow Matching, ELF employs a single network” (both p. 4). Flow Matching's interpolant and velocity are ELF's own training target, so the cited works describe the formulation ELF runs rather than the source of its contribution; the paper's stated departures from standard Flow Matching are x-prediction and the final decoding step. No key is emitted for [42, 43, 3].

**Ingredients/techniques, not additional array entries.** ELF uses “contextual embeddings from a frozen pretrained T5-small encoder [60]” (§4, p. 6), and “uses a standard Diffusion Transformer architecture [56]” (Appendix E.1, p. 29). Each remaining single-work citation attaches a mechanism ELF takes as given and instantiates, not the idea its contribution comes from:
- x-prediction: “ELF follows recent advances on image generation and instead parameterizes x [37]”, and the loss uses “the relation v(zt, t) = (x − zt)/(1 − t) [37]” (§3.1, p. 4).
- Self-conditioning: “We apply self-conditioning following prior work [10]” (Appendix C, p. 22).
- In-context conditioning: “we adopt in-context conditioning [19]” (Appendix C, p. 23).
- Progressive distillation: “The key idea of progressive distillation [66] is to compress K teacher sampling steps into a single student step”, and “Motivated by this approach, we introduce ELF with progressive distillation (ELF+PD)” (Appendix B, p. 19); ELF+PD applies that mechanism to an ELF teacher.

Training-time guidance cites a group of works together, “training-time CFG techniques [9, 78, 18, 19] previously developed for image generation” (§3.3, p. 6), so it names no single work to emit.

**SDE sampler, withheld.** Appendix C says “The SDE variant is motivated by the SDE associated with Flow Matching [48]” (p. 25), and §3.2 says that SDE “can be derived following [48]” while ELF adopts “a simpler approximation to emulate this behavior” (p. 5). The motivating object is the SDE associated with Flow Matching, for which [48] is the cited derivation; the paper does not name [48]'s work as the sampler's origin, and the sampler approximates rather than contains that SDE. No key is emitted for [48].

**Led to.** No later successor is asserted from this source. ELF+PD is this paper's v2 extension, not a separate successor paper.

## Connections

- [embedding-space](../concepts/embedding-space.md) (uses) — contextual language vectors are the generated state; a convenient continuous space alone does not ensure meaningful or factual text.
- [self-attention](../concepts/self-attention.md) (uses) — bidirectional attention over prefix and target supports conditional generation.
- [src-t5-2019](src-t5-2019.md) (uses) — supplies the default pretrained contextual encoder; encoder use does not itself emit a lineage key.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (builds-on) — the encoder-derived-space idea, with the architectural differences quoted above.
- [src-ddpm-2020](src-ddpm-2020.md) (contrasts-with) — background on diffusion; ELF uses continuous-time Flow Matching rather than the referenced DDPM-style formulation.
- [src-dit-2023](src-dit-2023.md) (uses) — Appendix E.1 identifies the Diffusion Transformer backbone; this connection carries no claim that the DiT page independently validates ELF's results.

## Common confusions

- **Continuous time vs continuous state.** ELF has both. Actual numerical sampling still uses a finite grid; “continuous time” does not mean infinitely many implemented steps.
- **ELF's time direction vs DDPM's.** In ELF, $`t`$ runs from noise to data: $`z_0\sim p_{\text{noise}}`$, $`z_1\sim p_{\text{data}}`$, and decoding happens at $`t=1`$ (§3.1, p. 4). [DDPM](src-ddpm-2020.md) indexes its chain the other way, corrupting a real image $`x_0`$ into near-pure Gaussian noise $`x_T`$. On this page, moving “toward the noise regime” therefore means moving toward smaller $`t`$.
- **No separate decoder vs no decoding.** Tokens are recovered by the shared network's final decoding mode and learned unembedding layer; CE remains part of training.
- **No per-step token supervision vs no token loss.** Intermediate denoising uses the continuous objective; the final decoding mode is trained with token CE.
- **Self-conditioning vs input conditioning.** The former uses an earlier embedding prediction; the latter uses clean source-prefix embeddings. Their guidance implementations and inference costs differ.
- **SDE-inspired vs exact SDE.** The reported stochastic sampler approximates the noise-injection behavior; the paper does not certify exact numerical integration.
- **Low Gen. PPL vs good language modeling.** Gen. PPL scores generated text under a different pretrained model; entropy and semantic errors are essential context. It is neither ELF likelihood nor a factuality score.
- **Embedding generator vs retrieval embedding.** ELF learns to generate representations and decode text, not to certify semantic nearest-neighbor retrieval or clinical measurement validity.
- **Without distillation vs ELF+PD.** The main system comparison does not require extra distillation; Appendix B's lower-step student explicitly does.

## Glossary terms

- **Contextual embedding:** a token representation produced using surrounding sequence information by the encoder.
- **Flow Matching:** regression to a velocity associated with the noise-to-data interpolant used here.
- **x-prediction:** predicting clean embeddings, then converting that prediction into a velocity.
- **Unembedding:** learned projection from the final network representation to vocabulary logits.
- **Self-conditioning:** feeding a prior clean-embedding prediction back as a condition.
- **CFG:** guidance combining conditional/unconditional information; self-conditioning guidance is trained into ELF, while prefix guidance uses the standard inference-time combination.
- **Gen. PPL:** generated-sample perplexity under GPT-2 Large, with lower scores interpreted alongside diversity.
- **Unigram entropy:** the paper's diversity metric, not a test of semantic truth.
- **Progressive distillation:** the teacher-displacement training curriculum reducing student denoising steps while retaining final decoding.

## Quotes

> “The encoder is only used during training” — §3.1, p. 4.

Scope: this describes encoding the generation target; conditional generation separately needs clean embeddings of its input sequence (§3.3, p. 6).

> “it primarily captures the per-step stochastic behavior” — §3.2, p. 5, qualification of the SDE-inspired sampler.

## Open Questions

- Does this quality/diversity trade-off persist at larger language-model scales, longer contexts and broader tasks? The demonstrated scope is OWT, WMT14 De-En and XSum.
- What additional evaluation would measure factual faithfulness rather than fluency or lexical overlap? The displayed semantic errors and early-student collapse show why these metrics alone are insufficient.
- How does total inference cost compare after including decoding, conditional/unconditional prefix-guidance calls, encoders for conditions and hardware effects? Denoising steps alone are incomplete cost accounting.
- How would resource-matched comparisons change after accounting for encoder pretraining, different tokenizers and reproduced-baseline configurations?
- Can few-step distillation preserve both diversity and semantic accuracy? Appendix B reports deterioration below 8 steps and Appendix F.4 supplies visibly imperfect samples.
