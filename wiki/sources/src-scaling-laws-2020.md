---
title: "Scaling laws for neural language models"
type: source
tags: [NLP, LLM, scaling-laws, power-law, transformer, language-modeling, compute-optimal, overfitting, sample-efficiency]
created: 2026-08-02
last_updated: 2026-10-06
status: cross-verified
sources: [kaplan2020scaling]
audit_scope: facts-and-teaching
audited_on: 2026-08-03
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-03
citation_key: kaplan2020scaling
arxiv_id: "2001.08361"
year: 2020
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-modeling
key_innovation: "That the cross-entropy test loss of a Transformer language model falls as a smooth power law in each of three scale factors — non-embedding parameter count N, dataset size D, and optimally-allocated compute C_min — over as much as eight orders of magnitude, while depending only weakly on architectural shape; and that combining these laws with a critical-batch-size correction yields a quantitative prescription for how to spend a fixed compute budget, namely overwhelmingly on model size, stopping well short of convergence."
lineage: [radford2019gpt2, radford2018gpt]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-03, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Scaling laws for neural language models

## TL;DR

Kaplan, McCandlish and colleagues (Johns Hopkins + OpenAI) measure how the cross-entropy loss of a Transformer language model changes as three things are scaled: the number of non-embedding parameters `N`, the dataset size `D`, and the training compute `C`. Each, when it alone is the bottleneck, produces a straight line on a log-log plot — a **power law** — and the abstract reports "some trends spanning more than seven orders of magnitude". Architectural shape (depth vs width, number of attention heads, feed-forward width) barely matters by comparison: "Within reasonable limits, performance depends very weakly on other architectural hyperparameters such as depth vs. width."

The paper then does something more than curve-fitting. It writes down closed-form equations combining the factors — `L(N, D)` for overfitting, `L(N, S)` for training time — fits their handful of constants, and uses them to *predict* how a fixed compute budget should be split. The answer is lopsided: for a billion-fold increase in compute, Figure 3 allocates ">1,000,000x Model Size", "100x Batch Size" and "<10x Serial Steps". Because larger models are more sample-efficient, the compute-optimal strategy is to train a very large model and stop well short of convergence — "stopping significantly before convergence."

Two cautions the page carries throughout. First, the paper is **empirical**: Appendix C opens "At present we do not have a solid theoretical understanding for any of our proposed scaling laws." Second, the paper reports its own **breakdown point**: §6.3 derives a contradiction between two of its own laws at roughly `C* ∼ 10^4` PF-days and `N* ∼ 10^12` parameters, "though the numerical values are highly uncertain".

## 🎓 For the newcomer

**Intuition.** Suppose you want a better language model and you can spend more of three things: parameters, data, and compute. The natural expectation is that the returns are unpredictable and architecture-specific — that you must simply try designs and see. This paper's finding is the opposite. Plot loss against any one of the three on log-log axes, with the other two made non-limiting, and you get a straight line. A straight line on log-log axes *is* a power law, and a power law is extrapolatable: measure a few small models, and you can predict the loss of a much larger one you have not built. That predictability, not any single number, is the paper's product.

**Prerequisites.** [language-model](../concepts/language-model.md) (a model scoring or generating text), the [Transformer](src-transformer-2017.md) architecture, cross-entropy loss (here in **nats**, the natural-log unit, not bits), and the idea of a power law `y = (x_c/x)^α`. Nothing about attention internals is needed — one of the paper's own findings is that those details matter little for this question.

**Analogy (this is an analogy, not an identity).** A dose–response curve. In pharmacoepidemiology you can often fit a simple functional form relating dose to effect, and then interpolate — or cautiously extrapolate — to doses you never administered, without a mechanistic account of the receptor biology. These scaling laws work the same way: they relate "dose" (parameters, tokens, FLOP) to "response" (loss) with a two-constant form, and the authors are explicit that the mechanism is missing (Appendix C, quoted above). The analogy also carries the right warning: extrapolating a dose–response curve far beyond the observed range is exactly where it fails, and §6.3 identifies where these curves must fail. Where the analogy breaks down: a dose–response curve usually saturates at a biological ceiling that is known in advance, whereas here the authors say they "see no sign that our models are approaching" the minimum loss `L_min`, and can only bound it as `L_min > 0` "since the entropy of natural language is non-zero".

**Why it mattered.** If loss is predictable from scale, then scaling becomes a *plan* rather than a gamble — you can decide how big a model to build, and how much data to collect, before spending the money. The paper's own conclusion is blunt: "Big models may be more important than big data." The vault's [GPT-3](src-gpt-3-2020.md) page is a natural descendant in this collection, though this paper predates it and makes no claim about that influence.

## Background

The paper opens on the observation that language is a natural domain for studying scale — "the world's text provides a wealth of data for unsupervised learning via generative modeling" — and that deep learning had recently seen rapid progress in language modeling, citing among others [RNSS18] ([GPT-1](src-gpt-1-2018.md)) and [DCLT18] ([BERT](src-bert-2018.md)) as approaching human-level performance on many specific tasks, and [RWC+19] ([GPT-2](src-gpt-2-2019.md)) for the composition of coherent multi-paragraph prompted text samples.

Against that background the question it poses is deliberately narrow. Rather than asking which architecture is best, it asks how loss depends on scale, "focusing on the Transformer architecture [VSP+17, LSP+18]". The stated reason for choosing language is measurement range: "The high ceiling and low floor for performance on language tasks allows us to study trends over more than seven orders of magnitude in scale."

The critical-batch-size machinery the paper leans on in §5 and §6 is not its own: it is taken from [MKAT18] (the gradient-noise-scale work), which the paper credits with the argument "that there is a critical batch size `B_crit` for training" and that the gradient noise scale predicts it.

## Method

**Models and objective.** Decoder-only Transformers [LSP+18, RNSS18] are the primary subject; LSTMs and Universal Transformers [DGV+18] are also trained for comparison. Training optimizes "the autoregressive log-likelihood (i.e. cross-entropy loss) averaged over a 1024-token context, which is also our principal performance metric". Tokenization is byte-pair encoding [SHB15] with vocabulary size `n_vocab = 50257`; context `n_ctx = 1024` except where noted.

**The definition of `N` is load-bearing.** Model size means *non-embedding* parameters:

```math
N \approx 2 d_\text{model} n_\text{layer} (2 d_\text{attn} + d_\text{ff}) = 12 n_\text{layer} d_\text{model}^2
```

with the standard `d_attn = d_ff/4 = d_model` (Eq 2.1), "where we have excluded biases and other sub-leading terms". Vocabulary and positional embedding parameters are deliberately excluded, and the paper states the payoff plainly: "we will see that this produces significantly cleaner scaling laws." Figure 6 is the evidence — including embeddings, performance appears to depend on depth as well as parameter count; excluding them, "the performance of models with different depths converge to a single trend."

**Compute accounting.** A forward pass costs roughly `C_forward ≈ 2N + 2 n_layer n_ctx d_model` add-multiply operations (Eq 2.2), "where the factor of two comes from the multiply-accumulate operation". Accounting for the backward pass as "approximately twice the compute as the forwards pass", the paper defines the estimated non-embedding compute as **`C ≈ 6N` floating point operators per training token**, and total `C = 6NBS` for batch size `B` and `S` parameter updates. Compute is quoted in **PF-days**, where "one PF-day = 10^15 × 24 × 3600 = 8.64 × 10^19 floating point operations".

**Training procedure.** Adam [KB14], a fixed `2.5 × 10^5` steps, batch size 512 sequences of 1024 tokens — §2.2 prefixes this "Unless otherwise noted"; models over 1B parameters used Adafactor [SS18] "due to memory constraints". The learning-rate schedule, which §2.2 qualifies the same way, was "a 3000 step linear warmup followed by a cosine decay to zero", and the paper reports "that results at convergence were largely independent of learning rate schedule". §4.2 adds 10% dropout and early stopping for the `L(N, D)` experiments.

**Data.** WebText2 extends the WebText dataset of [RWC+19]: outbound Reddit links with at least 3 karma, the original through December 2017 and the extension adding "January to October 2018". "The text of the new links was extracted with the Newspaper3k python library." Size: "20.3M documents containing 96 GB of text and 1.62 × 10^10 words (as defined by wc)", yielding `2.29 × 10^10` tokens after tokenization, of which `6.6 × 10^8` are reserved as a test set. Footnote 7 adds the conversion: "the WebText2 dataset has 1.4 tokens per word and 4.3 characters per token." Additional held-out test distributions are Books Corpus [ZKZ+15], Common Crawl [Fou], English Wikipedia, and a collection of publicly-available Internet Books.

**Sweep ranges** (§3): model size 768 to 1.5 billion non-embedding parameters; dataset size 22 million to 23 billion tokens; shape varied in depth, width, attention heads and feed-forward dimension; context length 1024 for most runs; batch size `2^19` for most runs, varied to measure the critical batch size. Shapes run from `(n_layer, d_model) = (2, 128)` up to billion-parameter models, whose own shapes range from `(6, 4288)` to `(207, 768)`.

**The critical-batch-size correction** (§5.1) is what makes the compute trends clean. From [MKAT18], steps `S` and examples processed `E = BS` satisfy `(S/S_min − 1)(E/E_min − 1) = 1` at any fixed loss (Eq 5.1), which defines `B_crit(L) ≡ E_min/S_min` (Eq 5.2). Training *at* `B_crit` "requir[es] `2S_min` training steps and processing `E = 2E_min` data examples". The paper then defines the two adjusted quantities used throughout §6:

```math
S_\text{min}(S) \equiv \frac{S}{1 + B_\text{crit}(L)/B} \qquad (5.4) \qquad\qquad C_\text{min}(C) \equiv \frac{C}{1 + B/B_\text{crit}(L)} \qquad (5.5)
```

A footnote answers the obvious objection about why they did not simply train at `B_crit` from the start: "it depends not only on the model but also on the target value of the loss we wish to achieve, and so is a moving target."

## Results

**The three single-factor laws** (§1.2, with the fitted constants also tabulated in Appendix A Table 5). None of the three is unconditional — §1.2 attaches a **regime premise** to each, quoted here with its law:

*"For models with a limited number of parameters, trained to convergence on sufficiently large datasets":*

```math
L(N) = (N_c/N)^{\alpha_N};\quad \alpha_N \sim 0.076,\ N_c \sim 8.8 \times 10^{13}\ \text{(non-embedding parameters)} \qquad (1.1)
```

*"For large models trained with a limited dataset with early stopping":*

```math
L(D) = (D_c/D)^{\alpha_D};\quad \alpha_D \sim 0.095,\ D_c \sim 5.4 \times 10^{13}\ \text{(tokens)} \qquad (1.2)
```

*"When training with a limited amount of compute, a sufficiently large dataset, an optimally-sized model, and a sufficiently small batch size (making optimal use of compute)":*

```math
L(C_\text{min}) = (C_c^\text{min}/C_\text{min})^{\alpha_C^\text{min}};\quad \alpha_C^\text{min} \sim 0.050,\ C_c^\text{min} \sim 3.1 \times 10^{8}\ \text{(PF-days)} \qquad (1.3)
```

Table 5 additionally lists a sixth pair absent from §1.2 — `α_C = 0.057`, `C_c = 1.6 × 10^7` PF-days — the "naive" fixed-batch-size compute trend of Eq 3.3, which the paper explicitly does *not* recommend for extrapolation (footnote 3: "it is the trend with `C_min` that should be used to make predictions").

**Range of validity, stated by the authors**: "These relations hold across eight orders of magnitude in `C_min`, six orders of magnitude in `N`, and over two orders of magnitude in `D`." The constants are not fundamental — they "depend on the vocabulary size and tokenization and hence do not have a fundamental meaning" — and the numerical values are tied to WebText2.

**What the exponents mean concretely.** The paper supplies its own worked example: "doubling the number of parameters yields a loss that is smaller by a factor `2^(−α_N) = 0.95`." A 5% loss reduction per doubling is the whole of the celebrated effect.

**Critical batch size** (Eq 1.4 / 5.3): `B_crit(L) = B_*/L^(1/α_B)` with `α_B ∼ 0.21`. Figure 10 fits `B_crit = 2.1 × 10^8 tokens · L^(−4.8)` and reports that "the critical batch size approximately doubles for every 13% decrease in loss". `B_crit` is found to be "independent of model size, and only depends on the loss `L`".

**Shape independence** (§3.1, Figure 5). Holding `N` fixed, "The loss varies only a few percent over a wide range of shapes." Aspect ratio "can vary by a factor of 40 while only slightly impacting performance; an `(n_layer, d_model) = (6, 4288)` reaches a loss within 3% of the `(48, 1600)` model used in [RWC+19]." Figure 5's in-figure annotation quantifies the trade: "22% additional compute compensates for 1% loss increase."

**Overfitting** (§4). The joint form is

```math
L(N, D) = \left[\left(\frac{N_c}{N}\right)^{\frac{\alpha_N}{\alpha_D}} + \frac{D_c}{D}\right]^{\alpha_D} \qquad (1.5)
```

fit with **Table 2**: `α_N = 0.076`, `α_D = 0.103`, `N_c = 6.4 × 10^13`, `D_c = 1.8 × 10^13`. Overfitting depends on the combination `N^(α_N/α_D)/D ∼ N^0.74/D`, giving the summary rule "every time we increase the model size 8x, we only need to increase the data by roughly 5x to avoid a penalty". Taking the seed-to-seed loss variation as "roughly 0.02", the paper's requirement "to avoid overfitting when training to within that threshold of convergence" is

```math
D \gtrsim (5 \times 10^3)\, N^{0.74} \qquad (4.4)
```

so "models smaller than 10^9 parameters can be trained with minimal overfitting on the 22B token WebText2 dataset, but our largest models will encounter some mild overfitting." The paper qualifies the rule: "Note however that this does not typically represent maximally compute-efficient training." The fit fails at the extreme small-data end: for the runs reduced by a factor of 1024, "to about 2 × 10^7 tokens", "an epoch consists of only 40 parameter updates", and the paper speculates only cautiously — "Perhaps such a tiny dataset represents a different regime for language modeling".

**Training time** (§5.2). `L(N, S_min) = (N_c/N)^(α_N) + (S_c/S_min)^(α_S)` (Eq 1.6 / 5.6), fit with **Table 3**: `α_N = 0.077`, `α_S = 0.76`, `N_c = 6.5 × 10^13`, `S_c = 2.1 × 10^3`. The paper is candid about fit quality: "Though the fits are imperfect, we believe they are quite compelling given the simplicity of Equation (5.6)."

**Compute allocation** (§6, Appendix A Table 6). Empirically `N(C_min) ∝ (C_min)^0.73` (Eq 6.1) and `S_min ∝ (C_min)^0.03` (Eq 6.2), the latter so small that "our results may even be consistent with an exponent of zero". Table 6 gives the prefactors: `N_opt = N_e · C_min^(p_N)` with `p_N = 0.73`, `N_e = 1.3 · 10^9` params; `p_B = 0.24`, `B_e = 2.0 · 10^6` tokens; `p_S = 0.03`, `S_e = 5.4 · 10^3` steps; `p_D = 0.27`, `D_e = 2 · 10^10` tokens. Figure 14 reports the same in words: optimal model size increases "by 5x for each 10x increase in compute", with data examples processed "growing relatively modestly by only 2x".

The allocation is also *predicted* rather than merely fitted. From `α_C^min ≡ 1/(1/α_S + 1/α_B + 1/α_N)` (Eq 6.4) the paper derives `≈ 0.054`, "in excellent agreement with the exponent of Figure 13" (Appendix B's Eq B.7 gives `≈ 0.052` from the same expression — see `## Common confusions`), and `N(C_min) ∝ (C_min)^(α_C^min/α_N) ≈ (C_min)^0.71` (Eq 6.5), "which also matches the scaling of Figure 14 to within a few percent."

**Sub-optimal model sizes are cheap** (Figure 12): "Models between 0.6x and 2.2x the optimal size can be trained with a 20% larger compute budget."

**Comparisons.** Against LSTMs (Figure 7), "the LSTMs perform as well as Transformers for tokens appearing early in the context, but cannot match the Transformer performance for later tokens." Against recurrent (Universal) Transformers, those "re-use parameters, and so perform slightly better as a function of `N`, at the cost of additional compute per-parameter."

**Generalization** (§3.2.2, Figure 8). Tested on Books Corpus, Common Crawl, Wikipedia and Internet Books while trained only on WebText2, "generalization depends almost exclusively on the in-distribution validation loss, and does not depend on the duration of training or proximity to convergence."

**The paper's own predicted breakdown** (§6.3). Overfitting control requires `D ∝ N^0.74 ∝ C_min^0.54` (Eq 6.6), but single-epoch compute-efficient training supplies data only as `D(C_min) ≈ 4 × 10^10 tokens (C_min/PF-Day)^0.26` (Eq 6.7) — "It appears to imply that compute-efficient training will eventually run into a problem with overfitting, even if the training process never re-uses any data!" The two loss trends therefore intersect at

```math
C^* \sim 10^4\ \text{PF-Days},\quad N^* \sim 10^{12}\ \text{parameters},\quad D^* \sim 10^{12}\ \text{tokens},\quad L^* \sim 1.7\ \text{nats/token} \qquad (6.8)
```

"though the numerical values are highly uncertain, varying by an order or magnitude in either direction depending on the precise values of the exponents from the power-law fits". The authors offer two readings and mark the second as speculation: the plain one, that "our scaling laws break down at or before we reach this point, which is still many orders of magnitude away in both compute and model size"; and the conjecture that `L*` "would provide a rough estimate for the entropy-per-token of natural language".

## Figures

`[figure-extract-deferred]` — no raster extraction was run for this page. The paper contains **24 figures** (Figures 1–15 in the main body, Figures 16–24 in Appendix D) and **6 tables**; the arXiv Comments field reads "19 pages, 15 figures", matching the main body's extent.

*Source for all figures described below: Kaplan, McCandlish, Henighan, Brown, Chess, Child, Gray, Radford, Wu & Amodei (2020), "Scaling Laws for Neural Language Models", arXiv:2001.08361, Figures 1–24.*

**Provenance discipline — three distinct sources are kept separate below, because they are not interchangeable:** (a) **verbatim figure-caption text**, (b) **verbatim in-figure label/annotation text** (strings rendered inside the plots — axis labels, legend entries, callouts), and (c) **direct visual reading** of a rendered page image (`pdftoppm -r 170`), which is the least independently checkable and is flagged wherever it carries weight. Pages 4, 5, 12, 15 and 20 were rendered and read; the remaining figures are described from source text alone.

- **Figure 1** — the paper's headline three-panel plot: test loss against compute (PF-days), dataset size (tokens), and parameters (non-embedding). Caption (a): "Language modeling performance improves smoothly as we increase the model size, datasetset size, and amount of compute used for training. For optimal performance all three factors must be scaled up in tandem. Empirical performance has a power-law relationship with each individual factor when not bottlenecked by the other two." *(The caption's "datasetset" is verbatim — a typo in the source, reproduced here rather than silently corrected.)*
- **Figure 2** (read visually, (c)) — two panels of training curves, loss against tokens processed and against compute. Caption (a): "models ranging in size from 10^3 to 10^9 parameters (excluding embeddings)". In-figure labels (b): "Larger models require **fewer samples** to reach the same performance"; "Compute-efficient training stops far short of convergence".
- **Figure 3** (read visually, (c)) — a stacked-area chart of how a billion-fold compute increase should be allocated. In-figure labels (b): ">1,000,000x Model Size", "100x Batch Size", "<10x Serial Steps", "Optimal model size increases very quickly", "Data requirements grow relatively slowly", "Minimum serial steps increases negligibly".
- **Figure 4** (read visually, (c)) — left, loss vs dataset size at six model sizes; right, loss vs estimated `S_min`. The left legend (b) lists parameter counts "708M, 302M, 85M, 3M, 25M, 393.2K" — in that order, which is the source's own ordering and not ascending.
- **Figure 5** — loss increase against feed-forward ratio, aspect ratio and attention-head dimension. In-figure labels (b): "A wide range of architectures achieve similar performance"; "22% additional compute compensates for 1% loss increase".
- **Figure 6** — test loss vs parameter count, with embeddings (left) and without (right). Caption (a): "Only models with fewer than 2 layers or with extreme depth-to-width ratios deviate significantly from the trend."
- **Figure 7** — LSTMs vs Transformers. In-figure labels (b): "LSTM plateaus after <100 tokens", "Transformer improves through the whole context", "Transformers asymptotically outperform LSTMs due to improved use of long contexts". *This figure's caption in the text layer is the bare string "Figure 7" with no caption sentence following it; the descriptive text above is in-figure annotation, not a caption.*
- **Figure 8** — generalization to other data distributions (WebText2 test, Internet Books, Books, Wikipedia, Common Crawl).
- **Figure 9** — early-stopped `L(N, D)` vs parameters, and the overfitting ratio against `N^(α_N/α_D)/D`.
- **Figure 10** (read visually, (c)) — critical batch size vs WebText2 train loss. Legend (b): "Empirical B_crit, N = 3M", "Empirical B_crit, N = 85M", "B_crit = 2.1 × 10^8 tokens · L^(−4.8)", "Noise Scale Measurement".
- **Figure 11** — loss vs parameters at fixed compute budget and at fixed step count.
- **Figure 12** (read visually, (c)) — excess compute and excess steps against deviation from the optimal model size. In-figure labels (b): "Models between 0.6x and 2.2x the optimal size can be trained with a 20% larger compute budget"; "Our framework does not capture early training dynamics". Caption (a): "Note that this equation should not be trusted for very large models, as it is only valid in the power-law region of the learning curve, after initial transient effects."
- **Figure 13** (read visually, (c)) — test loss vs compute with two fitted power laws. Legend (b): "L = (C_min/2.3 · 10^8)^(−0.050)" and "L = (C/2.0 · 10^7)^(−0.057)". Caption (a): "The conspicuous lump at 10^(−5) PF-days marks the transition from 1-layer to 2-layer networks; we exclude 1-layer networks in the power-law fits."
- **Figure 14** — optimal model size and adjusted step count vs compute. In-figure labels (b): "N=(1.3 · 10^9) C_min^0.73", "N=(1.6 · 10^9) C^0.88", "S_min=(5.4 · 10^3) C_min^0.03".
- **Figure 15** — the projected intersection of `L(C_min)` and `L(D)`. In-figure label (b): "The intersection point is sensitive to the precise power-law parameters".
- **Figures 16–24** (Appendix D) — early-stopping step vs the extent of overfitting, and train/test loss across dataset subsamples (16); recurrent vs standard Transformers (17); fits to Eq 5.1 across many loss values (18); minimum serial steps vs model size (19); per-token loss vs position in the context and vs training step (20); per-token loss vs model size (21); learning-rate schedule comparisons (22); an alternative `L(N)` fit (23); and evaluations of ~1.5-billion-parameter models across datasets (24). Described from caption text only; not individually verified against a render.

## Key innovation

Two things, and the second is the one that is easy to miss.

The first is the **measurement**: that language-model loss is a power law in `N`, `D` and `C_min` over an enormous dynamic range, and that model *shape* is nearly irrelevant next to model *scale*. This is what "scaling laws" has come to mean.

The second is the **prescription**. By combining `L(N, S_min)` with the critical-batch-size correction from [MKAT18], the paper converts descriptive curves into a decision rule for spending a compute budget — and then checks that rule two independent ways, empirically (Eq 6.1, `N ∝ C_min^0.73`) and theoretically from the exponents alone (Eq 6.5, `≈ C_min^0.71`). The counter-intuitive output is that convergence is the wrong target: "When working within a fixed compute budget C but without any other restrictions on the model size N or available data D, we attain optimal performance by training very large models and stopping significantly short of convergence."

## Lineage

**Builds on.** **`vaswani2017attention` REMOVED from `lineage:` 2026-08-21.** The [Transformer](src-transformer-2017.md) [VSP+17] is the architecture whose scaling is **measured**, which is not a derivation of this paper's own work on it: §1 says the study is “focusing on the Transformer architecture” and §2 that “We primarily train decoder-only [LSP+18, RNSS18] Transformer [VSP+17] models, though we also train LSTM models and Universal Transformers [DGV+18] for comparison” — the LSTM is trained on the same footing, which is what shows the Transformer here to be the experimental substrate rather than an ancestor. `## Connections` already said as much while typing the link `builds-on` (“this paper measures how its loss scales rather than modifying it”); the verb is retyped `relates-to` with this removal. Page existence is not involved either way: a target's absence governs only whether a key *resolves*, never whether it is *written* (constitution §2, `_meta/decisions/0019`). Continuing: the decoder-only variant is credited to [LSP+18, RNSS18], the latter being [GPT-1](src-gpt-1-2018.md). The dataset and one reference model come from [GPT-2](src-gpt-2-2019.md) [RWC+19]: WebText2 is "an extended version of the WebText dataset described in [RWC+19]", and the shape-independence result is benchmarked against "the (48, 1600) model used in [RWC+19]". The entire §5–§6 batch-size apparatus rests on [MKAT18].

**Led to.** The paper itself points forward — it conjectures the relations "will apply to other generative modeling tasks with a maximum likelihood loss", and names concrete targets: "it will be interesting to test these relations on other domains, such as images, audio, and video models, and perhaps also for random network distillation". It is equally explicit about the limit of that reach: "At this point we do not know which of our results depend on the structure of natural language data, and which are universal". The vault's [GPT-3](src-gpt-3-2020.md) page is a natural descendant in this collection, but *this* source says nothing about GPT-3 (which postdates it), so no claim about that influence is made here on the strength of this paper; the relation is recorded in `## Connections` as a forward link, not asserted as lineage from within this source.

**A contemporaneous disagreement worth recording.** §7 notes that [HNA+17] "found super-linear scaling of dataset size with model size, whereas we find a sub-linear scaling" — a direct, explicitly-flagged conflict with prior work, on the very question of how fast data must grow.

## Connections

- [src-transformer-2017](src-transformer-2017.md) (relates-to) — the architecture under study; this paper measures how its loss scales rather than modifying it.
- [src-gpt-2-2019](src-gpt-2-2019.md) (builds-on) — supplies WebText (extended here to WebText2) and the `(48, 1600)` reference model.
- [src-gpt-1-2018](src-gpt-1-2018.md) (builds-on) — cited jointly with [LSP+18] for the decoder-only Transformer language model.
- [language-model](../concepts/language-model.md) (relates-to) — the object being scaled; the loss studied here is exactly the autoregressive likelihood objective that page describes; Kaplan §2 identifies it as "the autoregressive log-likelihood", i.e. the cross-entropy loss.
- [src-gpt-3-2020](src-gpt-3-2020.md) (relates-to) — the vault's next-largest language model page. The verb is deliberately *relates-to* rather than *led-to*: GPT-3 postdates this paper, so this source cannot and does not establish the influence. The reverse direction was checked during this page's audit — the GPT-3 page does cite this work as the framework behind its scale decision — but that is GPT-3's claim about this paper, not this paper's about GPT-3, so the verb stands.
- [src-efficientnet-2019](src-efficientnet-2019.md) (contrasts-with) — §7 engages it directly: EfficientNet "advocates scaling depth and width exponentially (with different coefficients)", whereas this paper finds "that the precise architectural hyperparameters are unimportant compared to the overall scale of the language model."
- [self-supervised-learning](../concepts/self-supervised-learning.md) (relates-to) — the vault's term for the label-free training objective used here; the paper's own phrase is "unsupervised learning via generative modeling".
- [src-bert-2018](src-bert-2018.md) (relates-to) — a *weak* link: [DCLT18] appears in this paper only in the introduction's list of recent state-of-the-art models, not as a method this work builds on. No stronger claim is made.

## Common confusions

- **The paper reports several *different* fitted values for the same-named exponents, and which one is correct depends on which fit produced it.** `α_D` is `0.095` in Eq 1.2 and Appendix A Table 5 (fitting `L(D)` alone) but `0.103` in Table 2 (fitting the joint `L(N, D)`). `N_c` is `8.8 × 10^13` in Eq 1.1/Table 5, `6.4 × 10^13` in Table 2, and `6.5 × 10^13` in Table 3. `α_N` is `0.076` in Eq 1.1, Table 2 and Table 5, but `0.077` in Table 3. The paper flags this itself: "the parameters differ very slightly from those obtained in Section 3, as here we are fitting the full `L(N, D)` rather than just `L(N, ∞)` or `L(∞, D)`." A citation of "α_D = 0.095" is therefore incomplete without naming the fit it came from.
- **`α_C^min ≈ 0.050` and `≈ 0.054` are both in the paper, and they are not the same kind of number.** `0.050` is the *empirical* fit (Eq 1.3, Table 5); `0.054` is *predicted* from the other three exponents via `α_C^min ≡ 1/(1/α_S + 1/α_B + 1/α_N)` (Eq 6.4). The same split applies to the famous compute-optimal model-size exponent: **`0.73` is empirical** (Eq 6.1, Table 6) while **`0.71` is the theoretical prediction** (Eq 6.5). The paper presents their closeness as a *success* of the framework, so collapsing the two loses the point. A **third** value exists for the same quantity: Appendix B's Eq B.7 gives `≈ 0.052` from the identical expression. §6.2 states that the Eq 6.3–6.5 derivation is carried out in detail in Appendix B, and Appendix B opens by noting that "all values of C, S, and α_C are adjusted for training at the critical batch size B_crit", with the "adj" label left off — so Appendix B's `α_C` is this same batch-adjusted exponent. Substituting Table 5's `α_S = 0.76`, `α_B = 0.21`, `α_N = 0.076` gives `0.0520`; the `0.71` above follows from `0.054` (`0.054/0.076 = 0.71`), not from `0.052`. The paper does not comment on the difference, and no explanation is offered here.
- **Figure 13's fitted constants do not match Appendix A Table 5's.** Figure 13's legend reads `L = (C_min/2.3 · 10^8)^(−0.050)` and `L = (C/2.0 · 10^7)^(−0.057)`, while Table 5 tabulates `C_c^min = 3.1 × 10^8` and `C_c = 1.6 × 10^7` PF-days. The exponents agree and the two functional forms are algebraically equivalent — `(C/a)^(−α) = (a/C)^α` — so the disagreement is confined to the scale constants. **The paper does not comment on the difference, and no explanation is offered here**; both values are recorded as they appear. (Verified by reading a rendered image of page 15 and of page 20, not from a text extract.)
- **The paper gives two different single-epoch data-vs-compute fits, and they disagree in both terms.** §6.3's Eq 6.7 gives `D(C_min) ≈ 4 × 10^10 tokens · (C_min/PF-Day)^0.26`, while Appendix A Table 6's `D_opt` row — which the table labels *1 epoch* — gives `p_D = 0.27` with `D_e = 2 · 10^10` tokens. Same quantity, same declared single-epoch regime — but the two disagree in **both** terms: a 2x gap in the scale constant, and `0.26` against `0.27` in the exponent. Unlike the Figure 13 case above, the exponents here do *not* agree, so this disagreement is **not** confined to the scale constant. **The paper does not comment on the difference, and no explanation is offered here**; both values are recorded as they appear.
- **`B_* ∼ 2 × 10^8` and `B_* = 2.1 × 10^8` are the same constant at different precision** — Eqs 1.4 and 5.3 write it with "∼"/"≈", while Table 5 and Figure 10 give `2.1 × 10^8`. This one *is* just rounding, unlike the Figure 13 case above.
- **"Seven orders of magnitude" and "six orders of magnitude" are different claims about different things.** The abstract says the trends span "more than seven orders of magnitude" and §1 says the study covers "more than seven orders of magnitude in scale", whereas the *Smooth power laws* bullet in §1.1 says the individual power laws span "more than six orders of magnitude". §1.2 is more precise still: "eight orders of magnitude in `C_min`, six orders of magnitude in `N`, and over two orders of magnitude in `D`" — note that `D` spans only about two.
- **`N` excludes embeddings, and the laws do not hold without that exclusion.** This is not a bookkeeping convention but a condition of the result: Figure 6 shows the trend is "somewhat obscured" using total parameter count, and only "converge[s] to a single trend" once embeddings are removed. A parameter count quoted from a model card is usually the *total*, so it is not the `N` of these equations. *(That last point is this page's own practical note — "model card" does not appear in the 2020 paper.)*
- **The compute-optimal advice is about *training* cost only, and assumes data is not the binding constraint.** Eq 1.3's premises are explicit — "a sufficiently large dataset, an optimally-sized model, and a sufficiently small batch size". The paper never analyses inference cost — what makes a very large under-trained model expensive to serve — and does not fold it into the optimum. Appendix B.4 remarks in passing that "Using a smaller model is useful when accounting for the cost inference" *(verbatim — the missing "of" is the source's own typo)*, offered as a reason one might deliberately train *below* the compute-optimal size; it is not quantified anywhere.
- **These are laws about cross-entropy loss, not about capability.** The paper says so in its Discussion: "it will be important to investigate whether continued improvement on the loss translates into improvement on relevant language tasks. Smooth quantitative change can mask major qualitative improvements: 'more is different'."
- **Loss is in nats, not bits.** `L*  ∼ 1.7 nats/token` (Eq 6.8) is not comparable to a bits-per-character figure without conversion, and the paper's own footnote 7 supplies the tokens-per-word (1.4) and characters-per-token (4.3) factors. The second of those is the token-to-character factor; the paper does not give the nats-to-bits conversion.

## Glossary terms

- **Power law** — a relation `y = (x_c/x)^α`, a straight line on log-log axes. `α` is the exponent (how fast `y` falls); `x_c` is a scale constant which here, the paper stresses, has no fundamental meaning.
- **Nat** — the natural-logarithm unit of information. The paper's losses are "the cross entropy loss in nats". *(The conversion 1 nat = 1/ln 2 ≈ 1.44 bits is standard background, not stated in this paper.)*
- **PF-day** — one petaflop/s sustained for a day: "10^15 × 24 × 3600 = 8.64 × 10^19 floating point operations".
- **Non-embedding parameters (`N`)** — parameters excluding the vocabulary embedding matrix and positional embeddings; `N ≈ 12 n_layer d_model^2`.
- **Critical batch size (`B_crit`)** — from [MKAT18]; the batch size at which "training at the critical batch size provides a roughly optimal compromise between time and compute efficiency". Below it, larger batches cost little extra compute; above it, returns diminish.
- **`C_min` / `S_min`** — compute and step counts *adjusted* to what they would have been at a batch size far below / far above `B_crit` (Eqs 5.5 and 5.4 respectively). The paper's cleanest trends are stated in these adjusted quantities, not raw `C` and `S`.
- **Compute-efficient frontier** — the locus of (model size, steps) choices that reach a given loss for the least compute; the subject of Appendix B.

## Quotes

> "We study empirical scaling laws for language model performance on the cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude." — Abstract

> "Larger models are significantly more sample-efficient, such that optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence." — Abstract

> "Model performance depends most strongly on scale, which consists of three factors: the number of model parameters `N` (excluding embeddings), the size of the dataset `D`, and the amount of compute `C` used for training. Within reasonable limits, performance depends very weakly on other architectural hyperparameters such as depth vs. width." — §1.1

> "The precise numerical values of `N_c`, `C_c^min`, and `D_c` depend on the vocabulary size and tokenization and hence do not have a fundamental meaning." — §1.2

> "At present we do not have a solid theoretical understanding for any of our proposed scaling laws. The scaling relations with model size and compute are especially mysterious." — Appendix C

> "One might interpret these relations as analogues of the ideal gas law, which relates the macroscopic properties of a gas in a universal way, independent of most of the details of its microscopic consituents." — §8 *(the misspelling "consituents" is verbatim)*

> "Our results strongly suggest that larger models will continue to perform better, and will also be much more sample efficient than has been previously appreciated. Big models may be more important than big data." — §8

## Open Questions

- **The scale constants have no theory behind them, and the authors say so.** Appendix C's first caveat is that no theoretical understanding exists for any of the laws, and that "Without a theory or a systematic understanding of the corrections to our scaling laws, it's difficult to determine in what circumstances they can be trusted." Every extrapolation in the paper inherits that caveat.
- **`B_crit(L)` is explicitly not trusted outside the measured range** — "We are not especially confident in the prediction of `B_crit(L)` for values of the loss far outside the range we have explored" — which matters because the whole compute-allocation argument runs through `B_crit`.
- **The compute estimate omits context-length terms.** Appendix C: `C ≈ 6NBS` "did not include contributions proportional to `n_ctx`", so "our scalings with compute may be confounded in practice in the regime of very large `n_ctx`, specifically where `n_ctx ≳ 12 d_model`" — that is, the caveat bites when the context length outgrows twelve times the model width.
- **Regularization and data augmentation were not explored** — "Improvements in these could alter our results, quantitatively or qualitatively." The small-data fits are acknowledged as poor, and the paper separately notes it did not optimize the dropout probability while varying dataset and model size.
- **Hyperparameters beyond learning rate may be unexamined confounders** — "we may have neglected to tune some hyperparameter (e.g. intialization scale or momentum) that have an important effect on scaling" (verbatim, including the misspelling "intialization").
- **Higher learning rates for short, non-converged runs were never tested** — Appendix C's final caveat: "The optimal choice of learning rate is sensitive to the target loss. When training close to convergence, it may be necessary to use a smaller learning rate to avoid divergences. But when conducting a short training run (eg due to compute limitations), it may be possible to use a larger learning rate. We did not experiment with higher learning rates for training runs that did not proceed to convergence." (verbatim, including the source's "eg".) The direction the authors flag is a *larger* rate, and it bears on the paper's own prescription to stop "significantly short of convergence" — the regime in which higher learning rates went untested.
- **`L*` as an entropy estimate is offered as a conjecture, not a result.** Whether the §6.3 intersection has "a deeper meaning" is explicitly speculative, and the values in Eq 6.8 vary "by an order or magnitude in either direction" with the fitted exponents.
- **Vault-internal**: [MKAT18] (McCandlish et al., the gradient-noise-scale / critical-batch-size work) is load-bearing for §5–§6 but is not a vault page. Ingesting it would let `## Lineage` resolve a currently-unresolvable dependency. Not actioned here — outside this iteration's write scope.
- **Vault-internal** *(resolved during audit)*: the [GPT-3](src-gpt-3-2020.md) page does assert a relationship to this work in the opposite direction, citing it as the predictive framework behind its scale decision. That page was read during the audit — the parallel-ingest lane guard restricts *commits*, not reads — and it corroborates rather than conflicts with this page, so no `## Knowledge Conflict` block is owed. Adding the reciprocal link to that page is deferred to the post-merge step, since a lane must not commit an edit to another paper's page.
