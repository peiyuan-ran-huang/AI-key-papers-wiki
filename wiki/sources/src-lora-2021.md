---
title: "LoRA: Low-rank adaptation of large language models"
type: source
tags: [NLP, LLM, transformer, fine-tuning, parameter-efficiency, low-rank, adaptation]
created: 2026-08-03
last_updated: 2026-12-27
status: cross-verified
sources: [hu2021lora]
citation_key: hu2021lora
arxiv_id: "2106.09685"
year: 2021
category: nlp
architecture_family: transformer
paradigm: supervised
task: language-model-adaptation
key_innovation: "Freeze the pre-trained weights and learn only a low-rank product BA as the weight update, cutting trainable parameters by up to 10,000x on GPT-3 175B while adding no inference latency, because BA can be merged back into W."
lineage: [li2018intrinsic, aghajanyan2020intrinsic]
audit_scope: facts-and-teaching
audited_on: 2026-08-03
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-03
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-03, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# LoRA: Low-rank adaptation of large language models

## TL;DR

Adapting a large pre-trained language model to a downstream task normally means fine-tuning **all** of its weights, which produces a new full-size checkpoint per task. LoRA freezes the pre-trained weight matrix $`W_0`$ and represents its update as a **low-rank product**: $`W_0 + \Delta W = W_0 + BA`$, where only $`B`$ and $`A`$ are trained. On GPT-3 175B this **can** reduce trainable parameters by up to **10,000×** and the GPU memory requirement by **3 times** relative to fine-tuning with Adam, while matching or beating full fine-tuning on the benchmarks tested. Crucially, because the update is linear it can be **merged back into $`W`$ before deployment**, so unlike adapter layers LoRA adds **no additional inference latency by construction**. The paper also argues that the learned $`\Delta W`$ appears to have a strikingly low intrinsic rank — on GPT-3, $`r = 1`$ or $`2`$ already works well where the full dimension is 12,288.

> **Note on version.** This page describes **arXiv:2106.09685v2** (16 Oct 2021), the copy in `raw/papers/`, which labels itself "(Version 2)". Its own footnote records that "Compared to V1, this draft includes better baselines, experiments on GLUE, and more on adapter latency", so v1 and v2 differ in content and the distinction is not cosmetic.

## 🎓 For the newcomer

**Intuition.** A large language model is a stack of big matrices. "Fine-tuning" means nudging every number in every one of those matrices until the model does your task. The catch is bookkeeping: if the model has 175 billion numbers, then *every* task you adapt it to costs you another 175-billion-number file. LoRA's observation is that the *nudge itself* — the difference between the fine-tuned matrix and the original — appears to be far simpler than the matrix it modifies. So instead of storing the nudge as a full matrix, store it as a product of two very thin matrices, and train only those. The big model is never touched; it stays frozen and shared.

**Prerequisites.** Matrix **rank** and low-rank decomposition (a $`d \times k`$ matrix written as a $`d \times r`$ times an $`r \times k`$ matrix, with $`r`$ small — this is the whole trick, and the parameter saving is just $`d \times k`$ versus $`r(d+k)`$); [fine-tuning](../concepts/fine-tuning.md); [self-attention](../concepts/self-attention.md), because **this paper** applies LoRA specifically to the attention projection matrices — a scope it chooses and states, not a property of the method ("In principle, we can apply LoRA to any subset of weight matrices in a neural network"); [language-model](../concepts/language-model.md).

**Analogy (this is an analogy, not an identity).** Think of recalibrating a published clinical risk score. You have a model like Framingham or QRISK, fitted on a cohort far larger than anything you can collect locally. You do not refit all its coefficients on your own data — you would not have the events for it. Instead you keep the published model **frozen** and fit a small number of correction terms on top of it, and that handful of parameters carries the local adaptation. You can then hold one frozen model plus many small per-site corrections, rather than a full model per site — which is exactly LoRA's storage argument ("storing 100 adapted models only requires 350GB + 35MB * 100 ≈ 354GB as opposed to 100 * 350GB ≈ 35TB"). *Where the analogy breaks down:* a recalibration is one or two parameters chosen in advance, applied to a single linear predictor, and it can never recover a genuinely refitted model. LoRA's correction is a learned matrix injected into every adapted layer, its rank $`r`$ is an empirical choice rather than a fixed convention, and the paper argues the method converges toward full fine-tuning as $`r`$ rises — "we roughly recover the expressiveness of full fine-tuning by setting the LoRA rank $`r`$ to the rank of the pre-trained weight matrices". So the analogy captures the *frozen-base-plus-small-correction* economics, not the expressiveness.

**Why it mattered.** LoRA cut the hardware barrier to entry — the paper claims "by up to 3 times when using adaptive optimizers" — and made serving many task-specific variants cheap, because the shared frozen backbone is paid for once. Even so, its own GPT-3 example still needs 350GB of VRAM: this widened who could adapt a large model, but it did not bring the job down to commodity hardware. The two properties that carried it were that the correction can be merged away before inference, so it costs nothing at serving time, and that it worked at very low rank. The vault's `[[fine-tuning]]` page does **not** yet cover it: the only parameter-efficient methods grounded there are the adapter layers and gradual unfreezing that T5 compares against and finds inferior to full fine-tuning, and that page records modern PEFT, LoRA included, as a declared gap. That T5 finding is about those methods on that model, not about LoRA.

## Background

The paper opens on a deployment problem rather than an accuracy problem. Pre-train-then-adapt is described as "An important paradigm of natural language processing", and the difficulty is that "As we pre-train larger models, full fine-tuning, which retrains all model parameters, becomes less feasible." Its running example is GPT-3 175B, where "deploying independent instances of fine-tuned models, each with 175B parameters, is prohibitively expensive." Section 6 records that GPT-3 "is the largest single Transformer language model trained to-date with 175B parameters", and that full fine-tuning is hard there "due to the large checkpoint it produces and the high hardware barrier to entry since it has the same memory footprint as pre-training."

§3 is titled "Aren't Existing Solutions Good Enough?" and argues that the two established families each carry a specific cost:

- **Adapter layers** insert small trainable modules between existing layers, and so must be computed *in addition to* the base model. The paper's point is about hardware rather than parameter count: "large neural networks rely on hardware parallelism to keep the latency low, and adapter layers have to be processed sequentially. This makes a difference in the online inference setting where the batch size is typically as small as one." It notes the effect worsens under sharding, "because the additional depth requires more synchronous GPU operations such as AllReduce and Broadcast, unless we store the adapter parameters redundantly many times."
- **Optimizing the prompt / input activations** (prefix tuning) is reported as "difficult to optimize" with performance that "changes non-monotonically in trainable parameters", and it spends sequence budget: "reserving a part of the sequence length for adaptation necessarily reduces the sequence length available to process a downstream task."

The method's direct inspiration is named: "We take inspiration from Li et al. (2018a); Aghajanyan et al. (2020) which show that the learned over-parametrized models in fact reside on a low intrinsic dimension." LoRA's move is to carry that idea from the *weights* to the *update to the weights*: "We hypothesize that the change in weights during model adaptation also has a low 'intrinsic rank'."

## Method

**Setup.** §2 formalizes adaptation as maximizing a conditional language-modeling objective over a dataset of context-target pairs $`Z = \{(x_i, y_i)\}_{i=1,..,N}`$. Full fine-tuning learns a $`\Delta\Phi`$ "whose dimension $`|\Delta\Phi|`$ equals $`|\Phi_0|`$". LoRA instead encodes the increment through a much smaller parameter set $`\Theta`$ with $`|\Theta| \ll |\Phi_0|`$, and reports that on GPT-3 175B "the number of trainable parameters $`|\Theta|`$ can be as small as 0.01% of $`|\Phi_0|`$".

**The reparametrization.** For a pre-trained weight matrix $`W_0 \in \mathbb{R}^{d \times k}`$, the update is constrained to a low-rank decomposition $`W_0 + \Delta W = W_0 + BA`$, with $`B \in \mathbb{R}^{d \times r}`$, $`A \in \mathbb{R}^{r \times k}`$, and "the rank $`r \ll \min(d, k)`$". $`W_0`$ is frozen and receives no gradient; only $`A`$ and $`B`$ train. The modified forward pass (Eq. 3) is

```math
h = W_0 x + \Delta W x = W_0 x + BAx
```

**Initialization and scaling.** "We use a random Gaussian initialization for $`A`$ and zero for $`B`$, so $`\Delta W = BA`$ is zero at the beginning of training." The output is then scaled by $`\frac{\alpha}{r}`$, where $`\alpha`$ "is a constant in $`r`$". The paper is explicit that this is a convenience rather than a tuned hyperparameter: "When optimizing with Adam, tuning $`\alpha`$ is roughly the same as tuning the learning rate if we scale the initialization appropriately. As a result, we simply set $`\alpha`$ to the first $`r`$ we try and do not tune it."

**Relation to full fine-tuning.** LoRA is presented as a generalization of full fine-tuning rather than a restriction of it: "when applying LoRA to all weight matrices and training all biases, we roughly recover the expressiveness of full fine-tuning by setting the LoRA rank $`r`$ to the rank of the pre-trained weight matrices." The contrast drawn is that "adapter-based methods converges to an MLP and prefix-based methods to a model that cannot take long input sequences."

**No inference latency.** Because the update is linear, "we can explicitly compute and store $`W = W_0 + BA`$ and perform inference as usual", and switching tasks means "subtracting $`BA`$ and then adding a different $`B'A'`$". The paper states this "guarantees that we do not introduce any additional latency during inference compared to a fine-tuned model by construction".

**Where LoRA is applied — and the scope the paper puts on it.** The Transformer self-attention module has four weight matrices $`W_q, W_k, W_v, W_o`$ and the MLP module two. LoRA flags a notational move here that matters for the arithmetic below: "We treat $`W_q`$ (or $`W_k`$, $`W_v`$) as a single matrix of dimension $`d_{model} \times d_{model}`$, even though the output dimension is usually sliced into attention heads." The per-head $`W_q`$, $`W_k`$ and $`W_v`$ projections of [the original Transformer](src-transformer-2017.md) are therefore collapsed into one matrix per type per layer — LoRA's convention, not Vaswani et al.'s. The paper restricts itself deliberately, and says so: "We limit our study to only adapting the attention weights for downstream tasks and freeze the MLP modules (so they are not trained in downstream tasks) both for simplicity and parameter-efficiency", and states: "We leave the empirical investigation of adapting the MLP layers, LayerNorm layers, and biases to a future work." In most experiments "we only apply LoRA to $`W_q`$ and $`W_v`$". The trainable-parameter count is $`|\Theta| = 2 \times \hat{L}_{LoRA} \times d_{model} \times r`$, "where $`\hat{L}_{LoRA}`$ is the number of weight matrices we apply LoRA to". Note that this counts **weight matrices, not layers** — for GPT-3 with $`W_q`$ and $`W_v`$ adapted across all 96 layers it is 192, not 96, which is what makes the 18M budget below come out right.

Two further scope statements bound the whole paper: "While our proposal is agnostic to training objective, we focus on language modeling as our motivating use case", and, of the method section, "The principles outlined here apply to any dense layers in deep learning models, though we only focus on certain weights in Transformer language models in our experiments as the motivating use case."

**Stated limitations.** Beyond the deferred MLP/LayerNorm/bias study, §4.2 records a batching limitation: "it is not straightforward to batch inputs to different tasks with different $`A`$ and $`B`$ in a single forward pass, if one chooses to absorb $`A`$ and $`B`$ into $`W`$ to eliminate additional inference latency", though it notes one can decline to merge the weights where latency is not critical.

## Results

All experiments use **NVIDIA Tesla V100**; the Table 1 latency study uses an **NVIDIA Quadro RTX8000**.

**Efficiency on GPT-3 175B.** The paper states a general bound for "a large Transformer trained with Adam" — VRAM reduced "by up to 2/3 if $`r \ll d_{model}`$" — and then reports the GPT-3 175B instance separately: VRAM during training drops "from 1.2TB to 350GB". With $`r = 4`$ and only the query and value projections adapted, "the checkpoint size is reduced by roughly 10,000× (from 350GB to 35MB)". Training is "a 25% speedup ... compared to full fine-tuning"; footnote 5 gives the underlying throughputs as **32.5 tokens/s per V100 GPU** for full fine-tuning against **43.1 tokens/s per V100 GPU** for LoRA.

**Adapter latency (Table 1, GPT-2 medium, milliseconds, averaged over 100 trials).** The caption carries a source typo, reproduced here as printed — "Infernece latency of a single forward pass". **Read the parameter row with the caption's own restriction**: it states that "$`|\Theta|`$" denotes the number of trainable parameters **in adapter layers**, so the figure governs the two adapter rows only. The `Fine-Tune/LoRA` row is the no-adapter baseline, one row for both. The paper does not say why it is shared, but LoRA merges $`BA`$ into $`W`$ before inference, so at serving time it runs the same computation as a fine-tuned model — which is the basis of the no-additional-latency claim quoted above. It is *not* a LoRA run at 0.5M or 11M parameters; GPT-2 medium LoRA is 0.35M (Table 3, below).

| Batch / Seq / $`\|\Theta\|`$ | Fine-Tune/LoRA | Adapter$`^L`$ | Adapter$`^H`$ |
|---|---|---|---|
| 32 / 512 / 0.5M | 1449.4±0.8 | 1482.0±1.0 (+2.2%) | 1492.2±1.0 (+3.0%) |
| 16 / 256 / 11M | 338.0±0.6 | 354.8±0.5 (+5.0%) | 366.3±0.5 (+8.4%) |
| 1 / 128 / 11M | 19.8±2.7 | 23.9±2.1 (+20.7%) | 25.8±2.2 (+30.3%) |

The penalty is small at large batch and long sequence and large in the short-sequence online case — which is precisely the argument §3 makes.

**GLUE (Table 2), selected rows.** RoBERTa-base FT uses 125.0M trainable parameters for an average of 86.4; RoBERTa-base LoRA uses **0.3M** for **87.2**. RoBERTa-large FT: 355.0M → 88.9; LoRA 0.8M → 89.0. DeBERTa-XXL FT: 1500.0M → 91.1; LoRA **4.7M** → **91.3**. Metrics are "overall (matched and mismatched) accuracy for MNLI, Matthew's correlation for CoLA, Pearson correlation for STS-B, and accuracy for other tasks."

**E2E NLG Challenge (Table 3).** All **M** figures are trainable-parameter counts. GPT-2 M: FT 354.92M → BLEU 68.2; LoRA **0.35M** → BLEU **70.4±.1**. GPT-2 L: FT 774.03M → BLEU 68.5; LoRA 0.77M → BLEU 70.4±.1.

**GPT-3 175B (Table 4).** The caption fixes the metrics: "the logical form validation accuracy on WikiSQL, validation accuracy on MultiNLI-matched, and Rouge-1/2/L on SAMSum" — so each SAMSum triple below is ROUGE-1/2/L. Full fine-tuning uses 175,255.8M trainable parameters and scores WikiSQL 73.8 / MNLI-m 89.5 / SAMSum 52.0/28.0/44.5. LoRA at **4.7M** scores 73.4 / 91.7 / 53.8/29.8/45.9, and at 37.7M scores 74.0 / 91.6 / 53.4/29.2/45.1. That same caption states the fluctuations explicitly — "The results on WikiSQL have a fluctuation around ±0.5%, MNLI-m around ±0.1%, and SAMSum around ±0.2/±0.2/±0.1 for the three metrics" — and §5.5's body gives their basis: "Due to the high training cost, we only report the typical standard deviation for a given task over random seeds, as opposed to providing one for every entry."

The paper also notes a non-monotonicity in the *baselines*: "We observe a significant performance drop when we use more than 256 special tokens for prefix-embedding tuning or more than 32 special tokens for prefix-layer tuning", and marks the explanation as unresolved — "While a thorough investigation into this phenomenon is out-of-scope for this work, we suspect that having more special tokens causes the input distribution to shift further away from the pre-training data distribution."

**Which matrices to adapt (Table 5).** At a fixed budget of 18M parameters ("roughly 35MB if stored in FP16") across all 96 layers of GPT-3, adapting $`W_q`$ alone at $`r=8`$ gives WikiSQL 70.4, $`W_k`$ 70.0, $`W_v`$ 73.0, $`W_o`$ 73.2; the pairs $`W_q,W_k`$ at $`r=4`$ give 71.4 and $`W_q,W_v`$ give **73.7**; all four at $`r=2`$ also give 73.7. The conclusion drawn: "even a rank of four captures enough information in $`\Delta W`$ such that it is preferable to adapt more weight matrices than adapting a single type of weights with a larger rank."

**Rank (Table 6).** For $`W_q, W_v`$ on WikiSQL: $`r=1`$ → 73.4, $`r=2`$ → 73.3, $`r=4`$ → 73.7, $`r=8`$ → 73.8, $`r=64`$ → 73.5. For $`W_q`$ alone the same sweep runs 68.8 / 69.6 / 70.5 / 70.4 / 70.0. The caption reports the result as a surprise: "To our surprise, a rank as small as one suffices for adapting both $`W_q`$ and $`W_v`$ on these datasets while training $`W_q`$ alone needs a larger $`r`$." The paper immediately bounds the claim in a footnote: "However, we do not expect a small $`r`$ to work for every task or dataset. Consider the following thought experiment: if the downstream task were in a different language than the one used for pre-training, retraining the entire model (similar to LoRA with $`r = d_{model}`$) could certainly outperform LoRA with a small $`r`$."

**How $`\Delta W`$ relates to $`W`$ (Table 7, 48th layer of GPT-3).** With $`\|W_q\|_F = 61.95`$: at $`r=4`$, $`\|U^\top W_q V^\top\|_F`$ is **0.32** when $`U,V`$ come from $`\Delta W_q`$, **21.67** from $`W_q`$'s own top directions, and **0.02** from a random matrix, with $`\|\Delta W_q\|_F = 6.91`$. At $`r=64`$ the three are 1.90 / 37.71 / 0.33, with $`\|\Delta W_q\|_F = 3.57`$. Three conclusions are drawn: $`\Delta W`$ correlates with $`W`$ more than a random matrix does; "instead of repeating the top singular directions of $`W`$, $`\Delta W`$ only amplifies directions that are not emphasized in $`W`$"; and "the amplification factor is rather huge: 21.5 ≈ 6.91/0.32 for $`r = 4`$."

**Combining LoRA with prefix tuning (Appendix E, Table 15).** §1 claims LoRA "is orthogonal to many prior methods and can be combined with many of them, such as prefix-tuning", and Appendix E is the worked example — with **both** outcomes reported. LoRA+PE "significantly outperforms both LoRA and prefix-embedding tuning on WikiSQL", reaching **76.2**, the highest WikiSQL figure in the paper — but at **302.1M** trainable parameters, roughly 64× the 4.7M configuration the efficiency argument rests on. That ratio is the price of the *top* row rather than of combining: the cheapest LoRA+PE row in the same table already reaches 75.0 at 37.8M, against 73.8 and 74.0 for pure LoRA at 37.7M, with 151.1M and 302.1M buying a further 0.9 and 1.2 points. On the other dataset the paper reports a ceiling effect: "On MultiNLI, the combination of LoRA+PE doesn't perform better than LoRA, possibly because LoRA on its own already achieves performance comparable to the human baseline". The second combination fails to help: "LoRA+PL performs slightly worse than LoRA even with more trainable parameters." The paper supplies a reason: "We attribute this to the fact that prefix-layer tuning is very sensitive to the choice of learning rate and thus makes the optimization of LoRA weights more difficult in LoRA+PL."

**Fine-tuning versus few-shot (Appendix A, Table 8).** GPT-3 few-shot scores MNLI-m 40.6 and RTE 69.0; GPT-3 fine-tuned scores 89.5 and 85.4. The RTE few-shot number is taken from the GPT-3 paper; for MNLI-matched, "we use two demonstrations per class and six in-context examples in total."

## Figures

`[figure-extract-deferred]` — no raster extraction was run, so `figures_manifest` is omitted and this single line names the source of all figures, since no image is reproduced: *Source: Hu et al. (2021), "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685v2, Figures 1–8.*

**Provenance is kept three-way separate**, because the categories carry different evidential weight here: **(a)** verbatim figure-caption text, **(b)** verbatim in-figure label/annotation text, and **(c)** direct visual reading of a rendered page image. Only Figure 1 was read visually; Figures 2–8 are described from caption text and, where quoted, in-figure label text, and are **not** individually render-verified.

- **Figure 1** — Caption (a), verbatim: "Our reparametrization. We only train $`A`$ and $`B`$." Read visually, (c), from a `pdftoppm -r 170` render of page 1: a lower input bar labelled **x** (b) feeds two parallel paths that rejoin at a **+** and produce the upper output bar **h** (b). The left path is a blue block labelled "Pretrained Weights" with "$`W \in \mathbb{R}^{d \times d}`$" (b); the right path is two stacked orange trapezoids, the lower labelled "$`A = \mathcal{N}(0, \sigma^2)`$" and the upper "$`B = 0`$" (b), narrowing to a waist marked **r** (b), with **d** (b) marking the input width. The trapezoid shapes render the dimensional squeeze visually: wide in, narrow at $`r`$, wide out.
- **Figure 2** — Caption (a): "GPT-3 175B validation accuracy vs. number of trainable parameters of several adaptation methods on WikiSQL and MNLI-matched. LoRA exhibits better scalability and task performance." Two panels; in-figure axis labels (b) read "Validation Accuracy" and "log10 # Trainable Parameters", with a method legend (b) listing Fine-Tune, PrefixEmbed, PrefixLayer, Adapter(H) and LoRA.
- **Figure 3** — Caption (a): "Subspace similarity between column vectors of $`A_{r=8}`$ and $`A_{r=64}`$ for both $`\Delta W_q`$ and $`\Delta W_v`$. The third and the fourth figures zoom in on the lower-left triangle in the first two figures. The top directions in $`r = 8`$ are included in $`r = 64`$, and vice versa."
- **Figure 4** — Caption (a): "Left and Middle: Normalized subspace similarity between the column vectors of $`A_{r=64}`$ from two random seeds, for both $`\Delta W_q`$ and $`\Delta W_v`$ in the 48-th layer. Right: the same heat-map between the column vectors of two random Gaussian matrices."
- **Figure 5** (Appendix B) — Caption (a): "Percentage slow-down of inference latency compared to the no-adapter ($`r = 0`$) baseline."
- **Figures 6, 7** (Appendix H.1) — the per-layer versions of the Figure 3 / Figure 4 analyses. H.1: "See Figure 6 and Figure 7 for how the results presented in Figure 3 and Figure 4 generalize to other layers."
- **Figure 8** (Appendix H.3) — a *different* analysis, not a per-layer one. Caption (a): "Normalized subspace similarity between the singular directions of $`W_q`$ and those of $`\Delta W_q`$ with varying $`r`$ and a random baseline. $`\Delta W_q`$ amplifies directions that are important but not emphasized in $`W`$. $`\Delta W`$ with a larger $`r`$ tends to pick up more directions that are already emphasized in $`W`$." It is the visual counterpart to Table 7 and §7.3, and its axes are singular-direction indices — there is no layer axis.

**Render caveat.** `pdftoppm` emitted "No display font for 'Symbol'" and "No display font for 'ArialUnicode'" on this PDF. The Figure 1 labels quoted above were legible in the render, but any glyph in those two fonts may be substituted or dropped, so this render is **not** a safe oracle for a claim resting on an unusual symbol.

## Key innovation

Constraining the weight *update* — not the weight — to be low rank, and making that constraint pay twice. It buys the parameter reduction directly ($`r(d+k)`$ trainable numbers instead of $`dk`$), and, because the resulting $`\Delta W = BA`$ is an ordinary matrix of the same shape as $`W_0`$, it can be folded into the frozen weights before deployment. That second property is what separates LoRA from adapter layers, which change the computation graph's depth and therefore cannot be folded away. The empirical finding that $`r`$ can be as small as 1 or 2 on GPT-3, where $`d_{model}`$ is 12,288, is what turned the idea from a reasonable trade-off into a large one.

## Lineage

**Grew out of**

- Li 2018, Measuring the Intrinsic Dimension of Objective Landscapes (`li2018intrinsic`; idea; no page here). For: LoRA (Low-Rank Adaptation). Kept: the finding that over-parametrised models reside on a low intrinsic dimension. Changed: moved from the learned model to the change in weights during adaptation, as a hypothesis of low intrinsic rank that the method is made from. “We take inspiration from Li et al. (2018a); Aghajanyan et al. (2020) which show that the learned over-parametrized models in fact reside on a low intrinsic dimension.” (PDF p. 2)
- Aghajanyan 2020, Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning (`aghajanyan2020intrinsic`; idea; no page here). For: LoRA (Low-Rank Adaptation). Kept: the idea that a large pre-trained language model has a low intrinsic dimension, so that adapting it needs only a small subspace. Changed: moved from the dimension of the model to the rank of the change in weights, and turned into a trainable low-rank product BA beside the frozen weights. “We take inspiration from Li et al. (2018a); Aghajanyan et al. (2020) which show that the learned over-parametrized models in fact reside on a low intrinsic dimension.” (PDF p. 2)

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: The paper uses Adam to train with LoRA. Freezing the original weights saves memory because Adam needs to keep training information only for weights being updated.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: LoRA is tried on GPT-2 for tasks of generating text. The paper also measures on GPT-2 how much slower a model runs when adapter layers are added to it.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: GPT-3 is the largest model on which LoRA is tried, and the paper's main example of the problem: storing a separately fine-tuned copy of so large a model for every task is hardly feasible.
- [src-roberta-2019](src-roberta-2019.md) (uses) RoBERTa: LoRA is tried on pre-trained RoBERTa models and compared there with full fine-tuning and with adapter layers on tasks of language understanding.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: LoRA is applied to language models with the Transformer architecture: it adds small trainable matrices beside the frozen weight matrices of their attention modules.
- [few-shot](../concepts/few-shot.md) (contrasts-with) Few-shot learning: Few-shot learning steers a model by a few examples in its prompt; LoRA trains added weights on task data. The paper reports that fine-tuning clearly outperforms few-shot learning on GPT-3, also on small datasets.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: LoRA is a way of adapting a pre-trained model to a task. Full fine-tuning updates all weights; LoRA keeps them frozen and trains only small added matrices whose product stands for the change in the weights.
- [src-bert-2018](src-bert-2018.md) (cites) BERT: The paper names BERT, together with GPT-2, as the start of the practice that LoRA makes cheaper: train a large language model on general text first, then fine-tune it on data for one task.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: In the experiments LoRA changes only weight matrices of the self-attention modules, those that produce queries, keys, values and outputs. The paper says that the method can be applied to any subset of weight matrices.
- [src-aging-biology-benchmark-2026](src-aging-biology-benchmark-2026.md) (later-work) Open benchmark for AI in aging biology: A later paper that takes something from this work into its own.
- [src-computable-patient-journeys-2026](src-computable-patient-journeys-2026.md) (later-work) Computable patient journeys: A later paper that takes something from this work into its own.
- [src-jev-2026](src-jev-2026.md) (later-work) Jev: A later paper that sets itself beside this work.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that takes something from this work into its own.
- [src-llm-kg-completion-2023](src-llm-kg-completion-2023.md) (later-work) LLMs for knowledge graph completion: A later paper that takes something from this work into its own.
- [src-memorybank-2023](src-memorybank-2023.md) (later-work) MemoryBank: A later paper that takes something from this work into its own.
- [src-open-medical-vlm-2026](src-open-medical-vlm-2026.md) (later-work) MedGemma: A later paper that takes something from this work into its own.

## Common confusions

- **The figure's $`d \times d`$ is not the method's shape.** Figure 1 draws "$`W \in \mathbb{R}^{d \times d}`$", but §4.1 defines the general case $`W_0 \in \mathbb{R}^{d \times k}`$ with $`B \in \mathbb{R}^{d \times r}`$ and $`A \in \mathbb{R}^{r \times k}`$. The square figure is the illustrative case, not a constraint.
- **"10,000×" and "3×" measure different things.** The 10,000× is the *checkpoint / trainable-parameter* reduction (350GB → 35MB at $`r=4`$, adapting only $`W_q`$ and $`W_v`$). The 3× is the *GPU memory* figure, stated in §4.2 as a VRAM reduction "by up to 2/3"; the GPT-3 175B instance reported alongside it is 1.2TB → 350GB, which is a slightly larger cut than that bound. "[Reduced] … by up to 2/3" and "reduced by 3 times" are the same claim in two phrasings, not two results.
- **LoRA does not always beat full fine-tuning entry-by-entry.** On Table 4's WikiSQL, LoRA at 4.7M scores 73.4 against fine-tuning's 73.8; it is LoRA at 37.7M that reaches 74.0. The paper's "matches or exceeds" is defensible only against its own stated fluctuation of ±0.5% on that dataset, which it reports in the caption. Read the fluctuations with the table.
- **The rank result is bounded by the paper itself.** "A rank as small as one suffices" is a finding about $`W_q, W_v`$ on WikiSQL and MultiNLI, not a universal claim; footnote 6 explicitly declines to expect small $`r`$ to work for every task, and sketches a cross-language downstream task as a "thought experiment" where retraining the whole model "could certainly outperform LoRA with a small $`r`$".
- **Two amplification numbers, both the paper's.** §7.3 computes "21.5 ≈ 6.91/0.32 for $`r = 4`$"; Appendix H.4 describes the same quantity as "as large as 20" and "a very large factor 20". H.4 is rounding, not reporting a second measurement. H.4 also gives the $`r=64`$ factor as "only around 2", and explains the gap rather than leaving it hanging: at $`r=64`$ "most directions learned in $`\Delta W`$ … are not being amplified by much", which the paper reads as *further* evidence that the intrinsic rank needed is low.
- **$`\Delta`$ here is U+2206 INCREMENT, not U+0394 Greek capital delta.** The source uses the increment sign throughout (68 occurrences); anyone grepping the PDF for the Greek letter will get zero hits.
- **A source inconsistency in §7.2, preserved.** The prose says the experiment adapts "$`\{W_q, W_k, W_v, W_c\}`$" while Table 6's own row label reads "$`W_q, W_k, W_v, W_o`$". All four independent text extractors agree on both spellings, so this is the source's own slip, not an extraction artifact; $`W_o`$ is named in §4.2 and defined in the paper's "Terminologies and Conventions" paragraph at the end of §1, while $`W_c`$ is defined nowhere in the paper.
- **Four further source typos are reproduced verbatim** and are not page errors: "Infernece" (Table 1 caption), "instrisic" (§4.1, where §7.2 spells the same word "intrinsic"), "deign" for *design* (§5.1), and "comtenporary" (§6).
- **Adapter$`^H`$ and Adapter$`^L`$ are different designs, not sizes.** Adapter$`^H`$ is Houlsby et al. (2019)'s original, two adapter layers per Transformer block; Adapter$`^L`$ is Lin et al. (2020)'s, one per block plus a LayerNorm. Adapter$`^P`$ (Pfeiffer et al., 2021) and Adapter$`^D`$ (AdapterDrop) are two more. Rows in Table 2 that share a label are told apart in two different ways, not one: the three duplicated *adapter* pairs differ by parameter count, but the two `RoB_large (LoRA)` rows are **both** 0.8M and differ by the **†** marker, which flags the restricted Houlsby-comparable setup — 89.0 without it, 88.6 with it. (`*` marks numbers taken from prior work.)

## Glossary terms

- **Rank** — the number of linearly independent rows or columns of a matrix; the smallest $`r`$ for which the matrix can be written as a product of a $`d \times r`$ and an $`r \times k`$ matrix.
- **Low-rank decomposition** — writing an approximation of a $`d \times k`$ matrix as $`BA`$ with $`B \in \mathbb{R}^{d \times r}`$, $`A \in \mathbb{R}^{r \times k}`$, $`r`$ small; it costs $`r(d+k)`$ numbers instead of $`dk`$.
- **Intrinsic rank / intrinsic dimension** — the paper's term, usually kept in quotation marks, for the far smaller effective dimensionality an over-parametrized model's weights or updates appear to occupy.
- **$`d_{model}`$** — "the input and output dimension size of a Transformer layer"; 12,288 for GPT-3 175B.
- **$`W_q, W_k, W_v, W_o`$** — "the query/key/value/output projection matrices in the self-attention module".
- **$`\alpha`$** — the LoRA scaling constant; $`\Delta W x`$ is scaled by $`\alpha / r`$.
- **Frobenius norm ($`\|\cdot\|_F`$)** — the square root of the sum of squared entries of a matrix; the size measure used throughout §7.3.
- **Grassmann distance** — the basis for the normalized subspace-similarity measure $`\phi(\cdot) \in [0,1]`$ of Eq. 4, "where 1 represents a complete overlap of subspaces and 0 a complete separation".
- **VRAM** — the GPU's own memory, the binding constraint the 1.2TB → 350GB figure refers to.

## Quotes

> "We propose Low-Rank Adaptation, or LoRA, which freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture, greatly reducing the number of trainable parameters for downstream tasks." (Abstract)

> "We hypothesize that the change in weights during model adaptation also has a low 'intrinsic rank', leading to our proposed Low-Rank Adaptation (LoRA) approach." (§1)

> "a very low rank (i.e., $`r`$ in Figure 1 can be one or two) suffices even when the full rank (i.e., $`d`$) is as high as 12,288, making LoRA both storage- and compute-efficient." (§1)

> "large neural networks rely on hardware parallelism to keep the latency low, and adapter layers have to be processed sequentially." (§3)

> "This scaling helps to reduce the need to retune hyperparameters when we vary $`r`$." (§4.1)

> "we do not introduce any additional latency during inference compared to a fine-tuned model by construction." (§4.1)

> "However, we do not expect a small $`r`$ to work for every task or dataset." (§7.2, footnote 6)

> "instead of repeating the top singular directions of $`W`$, $`\Delta W`$ only amplifies directions that are not emphasized in $`W`$." (§7.3)

> "This suggests that the low-rank adaptation matrix potentially amplifies the important features for specific downstream tasks that were learned but not emphasized in the general pre-training model." (§7.3)

> "While we focused on Transformer language models, the proposed principles are generally applicable to any neural networks with dense layers." (§8)

## Open Questions

- **What does LoRA do to the MLP layers?** The paper freezes them and says so plainly, deferring "the empirical investigation of adapting the MLP layers, LayerNorm layers, and biases to a future work". Every result on this page is therefore an attention-only result.
- **Is the low-rank finding a property of the method or of these tasks?** The evidence for $`r = 1`$ or $`2`$ comes from WikiSQL and MultiNLI on GPT-3. The GPT-2 replication in §H.2 does **not** extend it: it reports "The optimal rank for GPT-2 Medium is between 4 and 16 depending on the metric used, which is similar to that for GPT-3 175B", and Table 18's caption opens on a contrast but draws similarity from it — "Unlike on GPT-3 where $`r = 1`$ suffices for many tasks, here the performance peaks at $`r = 16`$ for validation loss and $`r = 4`$ for BLEU, suggesting the GPT-2 Medium has a similar intrinsic rank for adaptation compared to GPT-3 175B". §H.2 closes on an open question that is almost this bullet's own: "Note that the relationship between model size and the optimal rank for adaptation is still an open question." Table 18 also declares a confound — "some of our hyperparameters are tuned on $`r = 4`$ … and thus might not be optimal for other choices of $`r`$". Footnote 6 supplies the paper's own counterexample sketch (a different-language downstream task), so the boundary is acknowledged but not measured.
- **Which matrices to adapt is still a heuristic.** §8 lists this as open: "We mostly depend on heuristics to select the weight matrices to apply LoRA to. Are there more principled ways to do it?"
- **Two further directions the paper names.** §8 also asks "how are features learned during pre-training transformed to do well on downstream tasks?", and observes that "the rank-deficiency of $`\Delta W`$ suggests that $`W`$ could be rank-deficient as well".
- **The $`W_c`$ / $`W_o`$ inconsistency in §7.2 is unresolved in the source.** This page preserves both spellings rather than harmonising them; a reader wanting certainty about which four matrices were adapted should note that Table 6's label and §4.2 both say $`W_o`$.
- **No vault page yet grounds the adapter and prefix-tuning baselines.** Houlsby et al. (2019) and Li & Liang (2021) are the two methods LoRA argues against, and both are out-of-vault, so a reader cannot currently follow the other side of that argument inside this wiki.
- **v1 versus v2.** This page describes v2 throughout. The v1 results differ by the paper's own account, so any claim here should be attributed to v2 specifically.
