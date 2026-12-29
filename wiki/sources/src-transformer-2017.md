---
title: "Attention is all you need (the Transformer)"
type: source
tags: [attention, self-attention, transformer, NLP, machine-translation, seq2seq]
created: 2026-06-06
last_updated: 2026-12-29
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
sources: [vaswani2017attention]
citation_key: vaswani2017attention
arxiv_id: "1706.03762"
year: 2017
category: nlp
architecture_family: transformer
paradigm: supervised
task: machine-translation
venue: "NIPS 2017 (the conference is now called NeurIPS)"
key_innovation: "Performs sequence transduction with attention mechanisms alone (self-attention within each sequence, encoder-decoder attention between the two), dispensing with recurrence and convolution entirely; reported state-of-the-art BLEU at publication on WMT 2014 English-German, and among single models on English-French."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Attention Is All You Need (2017)

*Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin (Google Brain · Google Research · University of Toronto). NIPS 2017 (the conference is now called NeurIPS), Long Beach, CA, USA. arXiv:1706.03762; this page is written from version 7 there, dated 2 August 2023. Equal contribution; the paper notes the author listing order is random.*

## TL;DR
The Transformer is a sequence-to-sequence (encoder–decoder) neural network that relies **entirely on attention** — it removes the recurrent (RNN/LSTM) and convolutional layers that the dominant translation models of the day depended on. Because attention relates every position to every other position in a constant number of sequential steps, training parallelizes far better than recurrence, which must process tokens one after another. It set a new state-of-the-art BLEU score on WMT 2014 English→German (28.4) and a new **single-model** state-of-the-art on English→French (41.8, per the abstract and Table 2; the abstract and §6.1 scope the EN-FR claim to single models, while the Table 2 caption and §7 state it without that qualifier). Both scores are those of the paper's **big** model. By the authors' estimate, its training cost was a small fraction of that of the best earlier systems on English→French; on English→German it was well below that of the earlier ensembles, but not below that of the earlier single models for which the paper gives a cost (see the notes under Table 2). The Transformer became the architectural foundation for essentially all modern large language and multimodal models (the latter is post-2017 development, not a claim of the 2017 paper itself — see "Why it mattered").

## 🎓 For the newcomer

- **Intuition.** Older translation models (RNNs/LSTMs) read a sentence one word at a time, carrying a running summary forward (the best of them already added attention between the output and the input) — which is inherently sequential (so slow to train), and makes long-range dependencies hard to learn because the path a signal must travel between two distant words is long. The Transformer instead lets **every word look directly at every other word in one step** and decide how much to "pay attention" to each. (In the **decoder** a *mask* limits this on purpose: each position may attend only to positions at or before it, so the model cannot look ahead to words it has not yet generated — see `## Method`.) The step that makes this work is *self-attention*: for each position, the model forms a **query**, compares it against a **key** at every position to get a relevance weight, and returns a weighted average of the **values**. The paper stacks such layers, adds a small feed-forward network at each position, attention from the output to the input, and a signal for word order, and translates with no recurrence or convolution at all — hence the title. ("Word" is said here for simplicity; the model's units are pieces of words, see the next item.)

- **Prerequisites**: [attention](../concepts/attention.md), [self-attention](../concepts/self-attention.md), [softmax](../concepts/softmax.md), [embedding-space](../concepts/embedding-space.md), [encoder-decoder](../concepts/encoder-decoder.md) (sequence-to-sequence), [residual-connection](../concepts/residual-connection.md), [layer normalization](../concepts/normalization.md), feed-forward-network. In plain words (general background, not from this paper): a *residual connection* adds what goes into a sub-layer to what comes out of it, so that the sub-layer only has to learn a change; *layer normalization* rescales the numbers inside the network to a common mean and spread. Note the unit: this paper's inputs are **sub-word tokens** (byte-pair for EN-DE, word-piece for EN-FR), not whole words, which is why the embedding prerequisite is [embedding-space](../concepts/embedding-space.md) rather than a per-word embedding page. Helpful background: what an RNN/LSTM is and why its sequential nature limits parallelism.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Attention ≈ inverse-variance weighting of evidence.* Attention returns a **weighted average** of value vectors, where each weight is how well a query matches a key. **As an analogy**, this echoes inverse-variance weighting in a meta-analysis, where each study's estimate is weighted by its precision — except here the weights are *content-dependent* (query–key similarity) and *recomputed for every position*, rather than fixed by sampling variance. What the model *learns* are the projections (for the queries, keys and values, plus an output projection applied after the heads are combined); the attention weights depend only on the queries and keys (and, in the decoder, on the mask), and are calculated afresh for every input, never stored as trained parameters.
  - *Multi-head attention ≈ several analyses of the same data, each with other covariates.* The model splits into `h = 8` "heads" in the **base** model (16 in the **big** one), each attending through a different learned lens (subspace), then concatenates the results. **As an analogy**, this is like fitting several models to the same full data set at once, each looking at it through different derived variables, and then combining what they show — the paper's own Figure 4 shows two heads "apparently involved in anaphora resolution" (tracking which earlier word a pronoun points back to), and its Figure 5 shows heads exhibiting "behaviour that seems related to the structure of the sentence". It is not a stratified analysis: heads do not divide the data. Every head sees every position it is allowed to see, and what differs between heads is the learned projection of the representation.
  - *Positional encoding ≈ adding an order/time covariate.* Self-attention is otherwise *order-blind* (it sees an unordered bag of tokens). Positional encodings inject sequence order, **analogous to** adding visit-order or calendar-time as a covariate so a model with no inherent notion of sequence can still use position. One difference: a covariate gets a column of its own, while here the position signal is added, number by number, to the embedding.

- **Why it mattered.** By replacing recurrence with attention, the Transformer broke the sequential training bottleneck — training could now be massively parallelized on GPUs/TPUs, which in turn made it practical to scale models and data by orders of magnitude. It is the architectural ancestor of the models that define modern AI: BERT, the GPT series, T5 (NLP); Vision Transformer / ViT (images); CLIP (vision–language). Modern image generation builds on it too: the Diffusion Transformer (DiT) is made of transformer blocks, and the original Stable Diffusion (2022) puts attention layers into a convolutional network. *(This paragraph is established post-2017 history, not a claim made by the 2017 source itself; the paper names no single predecessor it builds on.)*

## Background
The dominant sequence-transduction models of the time, the abstract says, were complex recurrent or convolutional networks with an encoder and a decoder, and the best performing ones also connected the two through an attention mechanism (§1 cites Bahdanau et al., 2014 [2], and Kim et al., 2017 [19], for attention in such models). Recurrent models, in the paper's own words, "typically factor computation along the symbol positions of the input and output sequences," generating a sequence of hidden states $`h_t`$ as a function of the previous state $`h_{t-1}`$ and the input for position $`t`$ (§1). This is **inherently sequential**, which "precludes parallelization within training examples" and becomes critical at longer sequence lengths.

A parallel line of work — the Extended Neural GPU [16], ByteNet [18], and ConvS2S [9] — used convolutions to compute hidden representations in parallel, but in these models the number of operations needed to relate two arbitrary positions grows with their distance (linearly for ConvS2S, logarithmically for ByteNet), making distant dependencies harder to learn (§2). The Transformer reduces this to a **constant number of operations**, "albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention" (§2).

The paper's central novelty claim (§2):

> To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution.

Note the careful hedging ("To the best of our knowledge") and the precise scope: first *transduction* model, relying *entirely* on self-attention, without *sequence-aligned* RNNs or convolution. The conclusion repeats the claim without the hedge: "the first sequence transduction model based entirely on attention" (§7).

## Method
The Transformer keeps the standard encoder–decoder shape: the encoder maps an input sequence $`(x_1, \dots, x_n)`$ to continuous representations $`\mathbf{z} = (z_1, \dots, z_n)`$; the decoder then generates the output sequence $`(y_1, \dots, y_m)`$ one element at a time, **auto-regressively**, consuming its previously generated symbols as additional input (§3).

**Encoder and decoder stacks (§3.1).**
- **Encoder:** a stack of $`N = 6`$ identical layers. Each layer has two sub-layers — (1) multi-head **self-attention**, (2) a position-wise fully connected **feed-forward network**. A residual connection [11] wraps each sub-layer, followed by layer normalization [1]: the output of each sub-layer is $`\text{LayerNorm}(x + \text{Sublayer}(x))`$. All sub-layers and the embedding layers produce outputs of dimension $`d_{\text{model}} = 512`$.
- **Decoder:** also a stack of $`N = 6`$ identical layers, with a **third** sub-layer that performs multi-head attention over the encoder stack's output. The decoder's self-attention is **masked** (future positions set to $`-\infty`$ before the softmax) so that, combined with offsetting the output embeddings by one position, "predictions for position $`i`$ can depend only on the known outputs at positions less than $`i`$" — preserving the auto-regressive property.

**Scaled Dot-Product Attention (§3.2.1).** Queries and keys have dimension $`d_k`$, values dimension $`d_v`$. The attention is, for matrices $`Q, K, V`$ (Equation 1):

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

The $`\tfrac{1}{\sqrt{d_k}}`$ factor is the paper's modification to ordinary dot-product attention. The authors give the reason as a **conjecture, not an established mechanism**, and the page preserves their hedge: "We suspect that for large values of $`d_k`$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients" (§3.2.1) — so they are rescaled. (Footnote 4: if the components of $`q`$ and $`k`$ are independent with mean 0 and variance 1, their dot product $`q \cdot k = \sum_{i=1}^{d_k} q_i k_i`$ has mean 0 and variance $`d_k`$ — motivating the $`\sqrt{d_k}`$ scale.) Additive attention [2] and dot-product attention — which the paper also names **multiplicative** attention — have similar theoretical complexity, but dot-product attention is "much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code." The conjecture above is not free-standing: it explains an effect §3.2.1 reports as observed, that "additive attention outperforms dot product attention without scaling for larger values of $`d_k`$" [3].

**Multi-Head Attention (§3.2.2).** Rather than one attention over $`d_{\text{model}}`$-dimensional keys/values/queries, the model linearly projects them $`h`$ times with different learned projections to $`d_k`$, $`d_k`$, $`d_v`$ dimensions, attends in parallel, concatenates, and projects again:

```math
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O, \quad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
```

with $`W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}`$, $`W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}`$, $`W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}`$, $`W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}`$. The paper uses $`h = 8`$ heads with $`d_k = d_v = d_{\text{model}}/h = 64`$ **in the base model** (the **big** model uses $`h = 16`$ — Table 3's `big` row and this page's own glossary entry; Table 3's caption makes a blank cell equal to the base value, but this page writes 64 only where the paper prints it, so it is stated here for the base model only); because each head's dimension is reduced, "the total computational cost is similar to that of single-head attention with full dimensionality." Its stated benefit: "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions" (§3.2.2).

**Three uses of attention (§3.2.3):** (1) encoder–decoder attention — decoder queries attend over all encoder output positions; (2) encoder self-attention — every position attends to all positions of the previous encoder layer; (3) masked decoder self-attention — each position attends to all decoder positions up to and including itself.

**Position-wise feed-forward network (§3.3).** Applied to each position separately and identically (Equation 2):

```math
\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
```

with input/output dimension $`d_{\text{model}} = 512`$ and inner dimension $`d_{ff} = 2048`$ (equivalently, two convolutions with kernel size 1).

**Embeddings and softmax (§3.4).** Learned token embeddings of dimension $`d_{\text{model}}`$; the two embedding layers and the pre-softmax linear transformation **share the same weight matrix** (cf. [30]), and in the embedding layers the weights are multiplied by $`\sqrt{d_{\text{model}}}`$.

**Positional encoding (§3.5).** Since there is no recurrence or convolution, position information is injected by adding sinusoidal positional encodings (same dimension $`d_{\text{model}}`$) to the input embeddings:

```math
PE_{(pos, 2i)} = \sin\!\left(pos / 10000^{2i/d_{\text{model}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\!\left(pos / 10000^{2i/d_{\text{model}}}\right)
```

where $`pos`$ is the position and $`i`$ the dimension; wavelengths form a geometric progression from $`2\pi`$ to $`10000 \cdot 2\pi`$. The authors chose this function because they "hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $`k`$, $`PE_{pos+k}`$ can be represented as a linear function of $`PE_{pos}`$," and because it "may allow the model to extrapolate to sequence lengths longer than the ones encountered during training." Learned positional embeddings gave "nearly identical results" (Table 3, row E).

**Why self-attention (§4).** Compared on three desiderata — total computational complexity per layer, parallelizable computation (minimum sequential operations), and path length between long-range dependencies:

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
|---|---|---|---|
| Self-Attention | $`O(n^2 \cdot d)`$ | $`O(1)`$ | $`O(1)`$ |
| Recurrent | $`O(n \cdot d^2)`$ | $`O(n)`$ | $`O(n)`$ |
| Convolutional | $`O(k \cdot n \cdot d^2)`$ | $`O(1)`$ | $`O(\log_k(n))`$ |
| Self-Attention (restricted) | $`O(r \cdot n \cdot d)`$ | $`O(1)`$ | $`O(n/r)`$ |

*(Table 1: $`n`$ = sequence length, $`d`$ = representation dimension, $`k`$ = convolution kernel size, $`r`$ = neighborhood size in restricted self-attention, which is not the decoder's mask: the mask hides later positions, the restriction far ones. The path length given for convolutions holds for dilated ones, whose kernels skip positions; with contiguous kernels, §4 says, a stack of $`O(n/k)`$ layers is needed.)* Self-attention connects all positions with a constant number of sequential operations and the shortest possible maximum path length ($`O(1)`$), and, in terms of computational complexity, is faster than a recurrent layer when $`n < d`$, "which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations." **The paper does not stop there, and neither should this page**: the very next sentence of §4 turns to the cost, and it is the origin of the restricted row in the table above — "To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size $`r`$ in the input sequence centered around the respective output position. This would increase the maximum path length to $`O(n/r)`$. We plan to investigate this approach further in future work." So the $`O(n^2 \cdot d)`$ complexity is a limitation on long inputs — implied by that proposed remedy rather than stated as a limitation in the paper's own words — and the restricted variant is an unevaluated proposal rather than a result: the paper reports no experiment using it. §4 carries a second concession this page would otherwise drop: "Separable convolutions [6], however, decrease the complexity considerably, to $`O(k \cdot n \cdot d + n \cdot d^2)`$. Even with $`k = n`$, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model." So against that one named alternative the paper claims no per-layer complexity advantage at all.

**Training (§5).** WMT 2014 English–German (~4.5 million sentence pairs, byte-pair encoding [3], shared source–target vocabulary of ~37 000 tokens) and English–French (36M sentences, 32 000 word-piece vocabulary [38]); each batch ≈ 25 000 source and ≈ 25 000 target tokens, "batched together by approximate sequence length". Hardware: one machine with 8 NVIDIA P100 GPUs — base models ~0.4 s/step for 100 000 steps (12 hours); big models 1.0 s/step for 300 000 steps (3.5 days). Optimizer: Adam [20] with $`\beta_1 = 0.9`$, $`\beta_2 = 0.98`$, $`\epsilon = 10^{-9}`$, and the warmup learning-rate schedule (Equation 3) with $`warmup\_steps = 4000`$:

```math
lrate = d_{\text{model}}^{-0.5} \cdot \min\!\left(step\_num^{-0.5},\; step\_num \cdot warmup\_steps^{-1.5}\right)
```

Regularization: residual dropout $`P_{drop} = 0.1`$ (base) and label smoothing $`\epsilon_{ls} = 0.1`$ — the latter "hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score." §5.4 applies dropout at **two** sites, not one: "We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks."

> **⚠️ Source-internal inconsistency (transcribed, not resolved).** §5.4 opens "We employ three types of regularization during training:" and then labels **two** — *Residual Dropout* and *Label Smoothing*. The paper names no third type there. Relatedly, §6.3 refers to "the dropout, both attention and residual (section 5.4)", though §5.4 labels no separately-named attention dropout. Both are recorded here as the source has them: this page does not supply a third type, does not adjust the count, and does not decide what "attention" refers to.

## Results
**Machine translation (§6.1; Table 2).** Numbers are transcribed verbatim from Table 2 (BLEU on newstest2014; training cost in FLOPs — the authors' **estimate** rather than a measurement, and on the two **Transformer** rows (‡) **one** cost figure covering **both** language pairs; see the two notes under the table):

| Model | EN-DE BLEU | EN-FR BLEU | EN-DE cost (FLOPs) | EN-FR cost (FLOPs) |
|---|---|---|---|---|
| ByteNet [18] | 23.75 | — | — | — |
| Deep-Att + PosUnk [39] | — | 39.2 | — | $`1.0 \times 10^{20}`$ |
| GNMT + RL [38] | 24.6 | 39.92 | $`2.3 \times 10^{19}`$ | $`1.4 \times 10^{20}`$ |
| ConvS2S [9] | 25.16 | 40.46 | $`9.6 \times 10^{18}`$ | $`1.5 \times 10^{20}`$ |
| MoE [32] | 26.03 | 40.56 | $`2.0 \times 10^{19}`$ | $`1.2 \times 10^{20}`$ |
| Deep-Att + PosUnk Ensemble [39] | — | 40.4 | — | $`8.0 \times 10^{20}`$ |
| GNMT + RL Ensemble [38] | 26.30 | 41.16 | $`1.8 \times 10^{20}`$ | $`1.1 \times 10^{21}`$ |
| ConvS2S Ensemble [9] | 26.36 | **41.29** | $`7.7 \times 10^{19}`$ | $`1.2 \times 10^{21}`$ |
| Transformer (base model) | 27.3 | 38.1 | **$`3.3 \times 10^{18}`$** ‡ | ‡ |
| Transformer (big) | **28.4** | **41.8** | $`2.3 \times 10^{19}`$ ‡ | ‡ |

> **‡ One cost figure, spanning both language pairs.** In the source, each Transformer row's training cost is a **single cell spanning both cost columns** — a shape a markdown table cannot reproduce, hence the marker. So $`3.3 \times 10^{18}`$ and $`2.3 \times 10^{19}`$ are *not* EN-DE-only figures. A dash in this table means *not reported*. One figure can serve both pairs because the estimate multiplies training time, number of GPUs and an assumed capacity per GPU (§6.1), and §5.2 gives one schedule for each model size: base 100 000 steps or 12 hours, big 300 000 steps or 3.5 days, on one machine with 8 P100 GPUs. For the big model the paper states the same 3.5 days for English→French (abstract) and for English→German (§6.1). (That this is the reason for the single cell is this page's reading; the paper does not comment on it.)
>
> **⚠️ The FLOPs column is estimated; the BLEU column beside it is measured.** §6.1: "We estimate the number of floating point operations used to train a model by multiplying the training time, the number of GPUs used, and an estimate of the sustained single-precision floating-point capacity of each GPU"; footnote 5 pins the assumed capacities — "We used values of 2.8, 3.7, 6.0 and 9.5 TFLOPS for K80, K40, M40 and P100, respectively." Three of those four GPUs (K80, K40, M40) are not the P100 the Transformer ran on. The paper does not say why it lists four capacities and never names any competitor's hardware, so the natural reading — that the other three price *competitors'* published runs — is this page's inference rather than the paper's statement. (FLOPs, as in the table's heading, count operations; TFLOPS are trillions of operations *per second*, a speed.) What the column shows depends on the model. The **base** model ($`3.3 \times 10^{18}`$) lies below every earlier system with a reported cost, on both language pairs; the earlier single models range from $`9.6 \times 10^{18}`$ to $`1.5 \times 10^{20}`$, so at the bottom of that range the gap is smaller than tenfold. For the **big** model ($`2.3 \times 10^{19}`$), which holds the headline scores, it depends on the pair. On EN-FR it lies below every earlier system. On EN-DE it lies below the two ensembles with a reported cost ($`7.7 \times 10^{19}`$ and $`1.8 \times 10^{20}`$), but it equals GNMT + RL and lies above MoE ($`2.0 \times 10^{19}`$) and ConvS2S ($`9.6 \times 10^{18}`$). The caption's "at a fraction of the training cost" does not make this distinction, and the paper nowhere says that the big model's EN-DE cost is not below that of the earlier single models; that is this page's reading of Table 2. An estimate, in any case, does not carry the evidential weight of a measurement.

The big model set a new state of the art: 28.4 BLEU on EN-DE, "improving over the existing best results, including ensembles, by over 2 BLEU" (abstract); and, **still on EN-DE**, the base model "surpasses all previously published models and ensembles, at a fraction of the training cost of any of the competitive models" (§6.1). **The language-pair scope is load-bearing and is the paper's own**: that sentence sits inside §6.1's English-to-German paragraph, and read unscoped it is false against this page's own Table 2 above, where the base model's 38.1 on EN-FR is exceeded by every earlier system with a value for that pair, the lowest being Deep-Att + PosUnk at 39.2. The paper confines the ensembles claim the same way: its EN-FR paragraph says the *big* model outperformed "all of the previously published single models" (no ensemble claim at all; an *ensemble* combines the predictions of several separately trained models), and §7 says "In the former task our best model outperforms even all previously reported ensembles" — former task = EN-DE, best model = big. Inference used beam search (beam size 4, length penalty $`\alpha = 0.6`$ [38], both "chosen after experimentation on the development set"; max output length = input length + 50, "but terminate early when possible"); base results come from a single model obtained by averaging the last 5 checkpoints (saved states of one training run), "which were written at 10-minute intervals", big results the last 20. The big EN-FR model used $`P_{drop} = 0.1`$ instead of 0.3.

> **⚠️ Source-internal inconsistency (transcribed, not resolved).** The abstract and Table 2 give the big model's English→French BLEU as **41.8**; the §6.1 running text instead states "our big model achieves a BLEU score of 41.0, outperforming all of the previously published single models, at less than 1/4 the training cost of the previous state-of-the-art model." This discrepancy is in the paper itself (arXiv version 7), and that continuation is the paper's only EN-FR cost comparison stated as a ratio in the running text (Table 2 gives the per-model training-cost FLOPs behind it). Per academic-integrity rules this page records both values exactly as they appear and does not silently choose one; the abstract/Table value (41.8) is used as the headline because two of the three locations agree on it.

**Model variations (§6.2; Table 3, EN-DE development set newstest2013, no checkpoint averaging).** Unlisted cells are identical to the base model. The caption carries a third restriction, load-bearing for any reader tempted to compare these figures with a perplexity reported anywhere else: "Listed perplexities are per-wordpiece, according to our byte-pair encoding, and should not be compared to per-word perplexities."

| Row | N | d_model | d_ff | h | d_k | d_v | P_drop | ε_ls | steps | PPL (dev) | BLEU (dev) | params ×10⁶ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 6 | 512 | 2048 | 8 | 64 | 64 | 0.1 | 0.1 | 100K | 4.92 | 25.8 | 65 |
| (A) | | | | 1 | 512 | 512 | | | | 5.29 | 24.9 | |
| (A) | | | | 4 | 128 | 128 | | | | 5.00 | 25.5 | |
| (A) | | | | 16 | 32 | 32 | | | | 4.91 | 25.8 | |
| (A) | | | | 32 | 16 | 16 | | | | 5.01 | 25.4 | |
| (B) | | | | | 16 | | | | | 5.16 | 25.1 | 58 |
| (B) | | | | | 32 | | | | | 5.01 | 25.4 | 60 |
| (C) | 2 | | | | | | | | | 6.11 | 23.7 | 36 |
| (C) | 4 | | | | | | | | | 5.19 | 25.3 | 50 |
| (C) | 8 | | | | | | | | | 4.88 | 25.5 | 80 |
| (C) | | 256 | | | 32 | 32 | | | | 5.75 | 24.5 | 28 |
| (C) | | 1024 | | | 128 | 128 | | | | 4.66 | 26.0 | 168 |
| (C) | | | 1024 | | | | | | | 5.12 | 25.4 | 53 |
| (C) | | | 4096 | | | | | | | 4.75 | 26.2 | 90 |
| (D) | | | | | | | 0.0 | | | 5.77 | 24.6 | |
| (D) | | | | | | | 0.2 | | | 4.95 | 25.5 | |
| (D) | | | | | | | | 0.0 | | 4.67 | 25.3 | |
| (D) | | | | | | | | 0.2 | | 5.47 | 25.7 | |
| (E) positional embedding instead of sinusoids |  |  |  |  |  |  |  |  |  | 4.92 | 25.7 |  |
| big | 6 | 1024 | 4096 | 16 | | | 0.3 | | 300K | **4.33** | **26.4** | 213 |

Key reads (§6.2): rows (A) change the number of heads together with the key and value dimensions, "keeping the amount of computation constant"; there single-head attention is "0.9 BLEU worse than the best setting," but quality also drops with too many heads (A); reducing $`d_k`$ hurts quality, suggesting "determining compatibility is not easy and that a more sophisticated compatibility function than dot product may be beneficial" (B) — that second conjunct is a concession about the paper's own central design choice, and is reported nowhere else on this page; bigger models are better and dropout helps avoid over-fitting (C, D); learned vs sinusoidal positional encodings are "nearly identical" (E).

**English constituency parsing (§6.3; Table 4, WSJ Section 23 F1).** A 4-layer Transformer ($`d_{\text{model}} = 1024`$) trained on the WSJ Penn Treebank (~40K sentences, 16K-token vocabulary) and in a semi-supervised setting with "the larger high-confidence and BerkleyParser corpora" [37] *(sic — the paper's own spelling)*, ~17M sentences, 32K-token vocabulary; inference used beam size 21, length penalty $`\alpha = 0.3`$, and a maximum output length of input length + **300** (the parsing counterpart of the + 50 used for translation, above). The paper "performed only a small number of experiments" on the Section 22 development set to select "the dropout, both attention and residual (section 5.4), learning rates and beam size" — §5.4 itself labels only *Residual Dropout* and *Label Smoothing*, so what "attention" names there is not stated (see the §5.4 note under `## Method`) — with all other parameters unchanged from the EN–DE base model:

| Parser | Training | WSJ 23 F1 |
|---|---|---|
| Vinyals & Kaiser el al. [sic] (2014) [37] | WSJ only, discriminative | 88.3 |
| Petrov et al. (2006) [29] | WSJ only, discriminative | 90.4 |
| Zhu et al. (2013) [40] | WSJ only, discriminative | 90.4 |
| Dyer et al. (2016) [8] | WSJ only, discriminative | 91.7 |
| Transformer (4 layers) | WSJ only, discriminative | 91.3 |
| Zhu et al. (2013) [40] | semi-supervised | 91.3 |
| Huang & Harper (2009) [14] | semi-supervised | 91.3 |
| McClosky et al. (2006) [26] | semi-supervised | 92.1 |
| Vinyals & Kaiser el al. [sic] (2014) [37] | semi-supervised | 92.1 |
| Transformer (4 layers) | semi-supervised | 92.7 |
| Luong et al. (2015) [23] | multi-task | 93.0 |
| Dyer et al. (2016) [8] | generative | 93.3 |

*("el al." in the two Vinyals & Kaiser rows is the published paper's own typo, transcribed here rather than silently corrected.)*

§6.3 states the task's own constraints first: "the output is subject to strong structural constraints and is significantly longer than the input", and "RNN sequence-to-sequence models have not been able to attain state-of-the-art results in small-data regimes [37]". Despite "the lack of task-specific tuning," the Transformer beat all previously reported models except the Recurrent Neural Network Grammar [8], and outperformed the Berkeley-Parser even when trained only on the 40K-sentence WSJ set (§6.3).

> **⚠️ Source-internal tension (transcribed, not resolved).** §6.3's exception clause — "with the exception of the Recurrent Neural Network Grammar [8]" — does not sit easily beside this page's own Table 4 above, where Luong et al. (2015) [23] reports **93.0** F1 against the Transformer's 92.7: higher, and not the RNNG. The paper's sentence is recorded here as written, because §0's academic-integrity rule forbids editing this page to say the Transformer did *not* beat those models when the source says it did. A per-training-regime reading reconciles the two: 92.7 is the Transformer's **semi-supervised** result and does beat every semi-supervised row (91.3, 91.3, 92.1, 92.1), while Luong is **multi-task** and Dyer's 93.3 is **generative** — different regimes, hence arguably outside the comparison class the sentence intends. That reconciliation is this page's reading, not the paper's, which names the RNNG as the sole exception.

## Figures
> Figure images extracted **2026-06-06** via the vetted Docling sidecar (`.claude/skills/paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`, Docling 2.94.0); manifest: `wiki/source-figures/src-transformer-2017/manifest.json`. Every embedded image was **visually verified** against its caption at backfill time; `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source. *Extractor note*: Docling exported Figure 2's two panels as separate files — both are embedded under the single Figure 2 entry.

- **Figure 1 — the model architecture.** The encoder (left) and decoder (right) stacks, each drawn as one layer marked "N×" (§3.1 gives $`N = 6`$); the decoder's masked self-attention, encoder–decoder attention, and the input/output embeddings with added positional encodings.
  ![Figure 1 — the Transformer model architecture](../figures/src-transformer-2017/fig-01-page-3.png)
  *Source: Vaswani et al. (2017), "Attention Is All You Need", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — (left) Scaled Dot-Product Attention; (right) Multi-Head Attention.** The left panel shows MatMul → Scale → (optional Mask) → SoftMax → MatMul; the right shows V, K and Q each passing through $`h`$ Linear projections, then $`h`$ scaled dot-product attentions running in parallel, then Concat and a final Linear.
  ![Figure 2 (left panel) — Scaled Dot-Product Attention](../figures/src-transformer-2017/fig-02-page-4.png)
  ![Figure 2 (right panel) — Multi-Head Attention](../figures/src-transformer-2017/fig-03-page-4.png)
  *Source: Vaswani et al. (2017), "Attention Is All You Need", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — long-distance dependency in encoder self-attention (layer 5 of 6).** Many heads attend from the verb ‘making’ to its distant dependency, completing the phrase ‘making...more difficult’.
  ![Figure 3 — long-distance dependency in encoder self-attention](../figures/src-transformer-2017/fig-04-page-13.png)
  *Source: Vaswani et al. (2017), "Attention Is All You Need", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — two heads "apparently involved in anaphora resolution" (layer 5 of 6).** Attention from the word "its" is very sharp.
  ![Figure 4 — anaphora resolution attention heads](../figures/src-transformer-2017/fig-05-page-14.png)
  *Source: Vaswani et al. (2017), "Attention Is All You Need", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — heads whose behaviour "seems related to the structure of the sentence" (layer 5 of 6).** Two different heads clearly learned different tasks.
  ![Figure 5 — sentence-structure-related attention heads](../figures/src-transformer-2017/fig-06-page-15.png)
  *Source: Vaswani et al. (2017), "Attention Is All You Need", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
Sequence transduction built on **attention alone** (multi-head attention, with position-wise feed-forward layers between), with **no recurrence and no convolution**. Two consequences set it apart from its predecessors: (1) every pair of positions is connected with an $`O(1)`$ maximum path length and $`O(1)`$ sequential operations, so training parallelizes across positions instead of being serialized like an RNN; and (2) multi-head attention lets the model attend to several representation subspaces at once. The scaled dot-product ($`1/\sqrt{d_k}`$) and sinusoidal positional encodings support this design: the first is the authors' remedy for the "extremely small gradients" of the softmax that they *suspect* at large $`d_k`$ (§3.2.1, which reports no measurement of it); the second supplies the token order that attention alone cannot see, and learned positions gave "nearly identical results" (§3.5).

## Lineage

**No parent**: The paper credits a line of research, not single works.

**Line of research**

- Attention between encoder and decoder: said to mimic the typical mechanism of sequence-to-sequence models such as Wu 2016 (GNMT), Bahdanau 2014 and Gehring 2017 (ConvS2S).
- The overall encoder-decoder structure, which the Transformer follows: Cho 2014, Bahdanau 2014 and Sutskever 2014.
- Self-attention within one sequence: named as used successfully before by Cheng 2016, Parikh 2016, Paulus 2017 and Lin 2017; the paper does not say from which of them it takes it.

**Source not named**

- Dot-product attention, called identical to the paper's own algorithm except for the scaling factor, is named without a reference.
- Multi-head attention: no source is named; it is presented as the authors' own step.

**Led to**

- [GAT](src-gat-2017.md) (idea)
- [GPT-1](src-gpt-1-2018.md) (method)
- [BERT](src-bert-2018.md) (method)
- [GPT-2](src-gpt-2-2019.md) (method)
- [T5](src-t5-2019.md) (method)
- [DETR](src-detr-2020.md) (method)
- [ViT](src-vit-2020.md) (method)
- [Swin Transformer](src-swin-2021.md) (method)
- [DALL-E](src-dall-e-2021.md) (method)
- [Latent diffusion (Stable Diffusion)](src-stable-diffusion-2022.md) (method)
- [Segment Anything](src-segment-anything-2023.md) (method)
- [scGPT](src-scgpt-2024.md) (method)
- [Mamba](src-mamba-2023.md) (method)
- [Gemma 2](src-gemma-2-2024.md) (method)
- [LifeClock](src-ehrformer-lifeclock-2025.md) (method)
- [TranscriptFormer](src-transcriptformer-2026.md) (method)
- [Oncoformer](src-oncoformer-2026.md) (method)
- [Attention Residuals](src-attnres-2026.md) (idea)

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: The Transformer is trained with the Adam optimizer. The authors combine it with a learning rate that rises at the start of training and falls afterwards.
- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (uses) Bahdanau attention: The Transformer's decoder looks up information in the encoder's output in the way typical of earlier sequence-to-sequence models, for which the paper names the work of Bahdanau and co-authors among others. It also compares the additive attention of that work with dot-product attention, which it calls faster in practice.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The Transformer puts a residual connection around every sub-layer: what goes into the sub-layer is added to what comes out. The paper takes this connection from ResNet as a part.
- [src-seq2seq-2014](src-seq2seq-2014.md) (uses) Seq2Seq: The Transformer follows the encoder-decoder structure, for which the paper names the sequence-to-sequence work of Sutskever and co-authors among others: one part reads the input, the other writes the output step by step. It puts self-attention in place of the recurrent layers commonly used there.
- [src-moe-2017](src-moe-2017.md) (compares-with) Mixture-of-experts layer: The mixture-of-experts translation model is one of the systems beside which the paper sets the Transformer in its table of translation quality and training cost. The paper also names its conditional computation as an earlier way to more efficient recurrent models.
- multi-head-attention (introduces) Multi-head attention: Multi-head attention was proposed by the authors of this paper. Several attention functions run in parallel, each on its own projection of the input, and their results are joined, so that the model can attend to different kinds of information at once.
- [attention](../concepts/attention.md) (applies) Attention: Attention, which computes an output as a weighted sum of values, is what the whole architecture rests on. Earlier models mostly used it together with a recurrent network; the Transformer relies on it alone to connect input and output.
- [cross-attention](../concepts/cross-attention.md) (applies) Cross-attention: In the decoder, one step searches the encoder's output: the questions come from the decoder, the material to be searched from the encoder. This links output to input, in the way typical of earlier models that turn one sequence into another.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: The Transformer keeps the division into an encoder and a decoder and builds both from layers of attention. Its decoder also directs attention to what the encoder has produced.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: The Transformer uses self-attention to build input and output representations by relating positions within each sequence. This takes the place of recurrent and convolutional layers.
- [src-lstm-1997](src-lstm-1997.md) (cites) LSTM: The Transformer paper cites long short-term memory as an established recurrent approach to modeling sequences.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The Transformer first turns each piece of text into a learned list of numbers, its embedding. It then adds information about the position of the piece in the sequence.
- [normalization](../concepts/normalization.md) (related) Normalisation: The Transformer uses layer normalization to rescale values after a residual connection.
- positional-encoding (related) Positional encoding: The Transformer uses sine and cosine waves to encode where tokens occur in the sequence, giving the model information about their order.
- [residual-connection](../concepts/residual-connection.md) (related) Residual connection: The Transformer places a residual connection around every sub-layer, the smaller units that make up its layers, in the encoder as well as in the decoder.
- [softmax](../concepts/softmax.md) (related) Softmax: The Transformer uses softmax in two places: to turn comparison scores into the weights of its attention step, and to turn its output into probabilities for the next piece of text.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-attnres-2026](src-attnres-2026.md) (led-to) Attention Residuals: A later paper whose core contribution grew out of this one.
- [src-bert-2018](src-bert-2018.md) (led-to) BERT: A later paper whose core contribution grew out of this one.
- [src-dall-e-2021](src-dall-e-2021.md) (led-to) DALL-E: A later paper whose core contribution grew out of this one.
- [src-detr-2020](src-detr-2020.md) (led-to) DETR: A later paper whose core contribution grew out of this one.
- [src-ehrformer-lifeclock-2025](src-ehrformer-lifeclock-2025.md) (led-to) LifeClock: A later paper whose core contribution grew out of this one.
- [src-gat-2017](src-gat-2017.md) (led-to) GAT: A later paper whose core contribution grew out of this one.
- [src-gemma-2-2024](src-gemma-2-2024.md) (led-to) Gemma 2: A later paper whose core contribution grew out of this one.
- [src-gpt-1-2018](src-gpt-1-2018.md) (led-to) GPT-1: A later paper whose core contribution grew out of this one.
- [src-gpt-2-2019](src-gpt-2-2019.md) (led-to) GPT-2: A later paper whose core contribution grew out of this one.
- [src-mamba-2023](src-mamba-2023.md) (led-to) Mamba: A later paper whose core contribution grew out of this one.
- [src-oncoformer-2026](src-oncoformer-2026.md) (led-to) Oncoformer: A later paper whose core contribution grew out of this one.
- [src-scgpt-2024](src-scgpt-2024.md) (led-to) scGPT: A later paper whose core contribution grew out of this one.
- [src-segment-anything-2023](src-segment-anything-2023.md) (led-to) Segment Anything: A later paper whose core contribution grew out of this one.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (led-to) Latent diffusion (Stable Diffusion): A later paper whose core contribution grew out of this one.
- [src-swin-2021](src-swin-2021.md) (led-to) Swin Transformer: A later paper whose core contribution grew out of this one.
- [src-t5-2019](src-t5-2019.md) (led-to) T5: A later paper whose core contribution grew out of this one.
- [src-transcriptformer-2026](src-transcriptformer-2026.md) (led-to) TranscriptFormer: A later paper whose core contribution grew out of this one.
- [src-vit-2020](src-vit-2020.md) (led-to) ViT: A later paper whose core contribution grew out of this one.
- [src-ad-pd-ehr-subtyping-2026](src-ad-pd-ehr-subtyping-2026.md) (later-work) Subtyping Alzheimer's and Parkinson's disease from health records: A later paper that takes something from this work into its own.
- [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) (later-work) AI for multi-omics in cancer research: A later review that describes this work.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (later-work) The AI Scientist: A later paper that takes something from this work into its own.
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (later-work) AI virtual cell: A later review that describes this work.
- [src-almanac-copilot-2024](src-almanac-copilot-2024.md) (later-work) Almanac Copilot: A later paper that takes something from this work into its own.
- [src-alphafold2-2021](src-alphafold2-2021.md) (later-work) AlphaFold 2: A later paper that takes something from this work into its own.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (later-work) AMIE: A later paper that takes something from this work into its own.
- [src-blip-2022](src-blip-2022.md) (later-work) BLIP: A later paper that takes something from this work into its own.
- [src-chinchilla-2022](src-chinchilla-2022.md) (later-work) Chinchilla: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that takes something from this work into its own.
- [src-ddpm-2020](src-ddpm-2020.md) (later-work) DDPM: A later paper that takes something from this work into its own.
- [src-deformable-detr-2021](src-deformable-detr-2021.md) (later-work) Deformable DETR: A later paper that takes something from this work into its own.
- [src-deit-2020](src-deit-2020.md) (later-work) DeiT: A later paper that takes something from this work into its own.
- [src-delphi-2m-2025](src-delphi-2m-2025.md) (later-work) Delphi-2M: A later paper that takes something from this work into its own.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that takes something from this work into its own.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that takes something from this work into its own.
- [src-e5-2022](src-e5-2022.md) (later-work) E5: A later paper that takes something from this work into its own.
- [src-embedding-inversion-2023](src-embedding-inversion-2023.md) (later-work) Embedding inversion: A later paper that takes something from this work into its own.
- [src-embeddinggemma-2-2026](src-embeddinggemma-2-2026.md) (later-work) EmbeddingGemma 2: A later paper that takes something from this work into its own.
- [src-esmfold-2023](src-esmfold-2023.md) (later-work) ESMFold: A later paper that takes something from this work into its own.
- [src-evo2-2026](src-evo2-2026.md) (later-work) Evo 2: A later paper that sets itself beside this work.
- [src-fl-field-guide-2021](src-fl-field-guide-2021.md) (later-work) Field guide to federated optimization: A later paper that takes something from this work into its own.
- [src-flamingo-2022](src-flamingo-2022.md) (later-work) Flamingo: A later paper that takes something from this work into its own.
- [src-flashattention-2022](src-flashattention-2022.md) (later-work) FlashAttention: A later paper that takes something from this work into its own.
- [src-geneformer-2023](src-geneformer-2023.md) (later-work) Geneformer: A later paper that takes something from this work into its own.
- [src-genie-2024](src-genie-2024.md) (later-work) Genie: A later paper that takes something from this work into its own.
- [src-gpt-3-2020](src-gpt-3-2020.md) (later-work) GPT-3: A later paper that takes something from this work into its own.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that takes something from this work into its own.
- [src-ijepa-2023](src-ijepa-2023.md) (later-work) I-JEPA: A later paper that takes something from this work into its own.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (later-work) Kimi K3: A later paper that takes something from this work into its own.
- [src-llama-2023](src-llama-2023.md) (later-work) LLaMA: A later paper that takes something from this work into its own.
- [src-llava-2023](src-llava-2023.md) (later-work) LLaVA: A later paper that takes something from this work into its own.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that takes something from this work into its own.
- [src-llm-memory-survey-2026](src-llm-memory-survey-2026.md) (later-work) Survey of memory for large language models: A later review that describes this work.
- [src-logos-2026](src-logos-2026.md) (later-work) LOGOS: A later paper that takes something from this work into its own.
- [src-lora-2021](src-lora-2021.md) (later-work) LoRA: A later paper that takes something from this work into its own.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that takes something from this work into its own.
- [src-massnet-2026](src-massnet-2026.md) (later-work) MassNet: A later paper that takes something from this work into its own.
- [src-mochiagent-2026](src-mochiagent-2026.md) (later-work) MoChiAgent: A later paper that takes something from this work into its own.
- [src-mteb-2022](src-mteb-2022.md) (later-work) MTEB: A later paper that mentions this work.
- [src-panda-2023](src-panda-2023.md) (later-work) PANDA: A later paper that takes something from this work into its own.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.
- [src-prism2-2026](src-prism2-2026.md) (later-work) PRISM2: A later paper that takes something from this work into its own.
- [src-programmable-protein-design-2026](src-programmable-protein-design-2026.md) (later-work) Programmable design of functional proteins: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that takes something from this work into its own.
- [src-rag-2020](src-rag-2020.md) (later-work) RAG: A later paper that takes something from this work into its own.
- [src-roberta-2019](src-roberta-2019.md) (later-work) RoBERTa: A later paper that takes something from this work into its own.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (later-work) Scaling laws for neural language models: A later paper that takes something from this work into its own.
- [src-scbasecount-2026](src-scbasecount-2026.md) (later-work) scBaseCount: A later paper that takes something from this work into its own.
- [src-self-consistency-2022](src-self-consistency-2022.md) (later-work) Self-consistency: A later paper that takes something from this work into its own.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (later-work) Sentence-BERT: A later paper that takes something from this work into its own.
- [src-tabpfn-2023](src-tabpfn-2023.md) (later-work) TabPFN: A later paper that takes something from this work into its own.
- [src-uce-2026](src-uce-2026.md) (later-work) UCE: A later paper that takes something from this work into its own.
- [src-virtues-2026](src-virtues-2026.md) (later-work) VirTues: A later paper that takes something from this work into its own.
- [src-weight-space-programming-2026](src-weight-space-programming-2026.md) (later-work) Weight-space programming: A later paper that takes something from this work into its own.

## Common confusions
- **"Transformer" the architecture vs "transformers" the library.** This paper defines the architecture; the popular Hugging Face *transformers* library is a later, separately authored software package that implements many such models. *(Post-2017 context, not a claim of this paper.)*
- **Transformer vs BERT vs GPT.** The Transformer (2017) is the *base architecture* with both an encoder and a decoder. [BERT](src-bert-2018.md) later uses only the **encoder** (bidirectional, self-supervised pretraining); the [GPT](src-gpt-1-2018.md) series uses only the **decoder** (left-to-right). **"Only the decoder" means something more specific than it sounds, and the difference matters here**: this page's `## Method` defines the decoder as *three* sub-layers, the third attending over the encoder stack — so a decoder-only model cannot simply keep all three. GPT "keeps only the decoder's masked self-attention + feed-forward stack; it **drops the encoder and the encoder–decoder cross-attention** of the original Transformer" (as [GPT-1's page](src-gpt-1-2018.md) puts it). Without that, the two statements read in sequence leave a decoder sub-layer attending to an encoder that does not exist. Conflating "Transformer" with any one of its descendants is a common error. *(What BERT and GPT do is history after 2017, not a claim of this paper.)*
- **Self-attention vs attention in general.** Attention (e.g., [Bahdanau 2014](src-bahdanau-attention-2014.md)) predates this paper; in §1's words it was used "in conjunction with a recurrent network" in "all but a few cases [27]". **Self-attention** itself also predates the paper: §2 reports that it "has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22]". The novelty the paper claims is narrower: to the authors' knowledge, the Transformer is the first *transduction* model to rely on it (a sequence attending to itself) *entirely*, without *sequence-aligned* recurrence or convolution (§2). A word on names: what the paper calls "encoder-decoder attention" is today mostly called [cross-attention](../concepts/cross-attention.md), a term the paper does not use.
- **Additive vs dot-product attention.** The paper uses scaled **dot-product** attention, not additive attention [2]. (Dot-product attention without the scaling is what the paper also calls **multiplicative** attention.) The two kinds have similar theoretical cost but dot-product is faster in practice. Unscaled, additive attention does outperform it at large $`d_k`$ (§3.2.1, citing [3]); the $`1/\sqrt{d_k}`$ factor is the authors' response, and their stated target is not the gap itself but the mechanism they **suspect** produces it (large dot products pushing the softmax into small-gradient regions — "to counteract this effect"). The paper reports no experiment testing whether the scaling closes the gap.
- **Parallel training vs step-by-step output.** In training, all positions of a sentence are processed at once. When the trained model translates, the encoder still reads the whole input at once, but the decoder writes one token after another (§3), and §7 names making "generation less sequential" as a goal.
- **The 41.8 vs 41.0 EN-FR BLEU.** A within-source discrepancy (see Results) — not a transcription error in this page.

## Glossary terms
- **Query / Key / Value (Q/K/V)** — the three inputs to an attention function; the weights come from what the paper calls a **compatibility function** of the query with each key (here, the scaled dot product) and are applied to the values. They need not share an origin: in the decoder's encoder–decoder attention the queries come from the decoder while the keys and values come from the encoder's output (§3.2.3).
- **Scaled dot-product attention** — $`\text{softmax}(QK^\top/\sqrt{d_k})V`$; the authors **suspect** the $`1/\sqrt{d_k}`$ keeps the softmax out of the region where its gradients are extremely small (§3.2.1 offers this as a conjecture, not an established mechanism).
- **Multi-head attention** — several attention layers ("heads") run in parallel, each over its own learned projection of the queries, keys and values, then concatenated and projected once more; the paper's own one-line gloss is "several attention layers running in parallel" (Fig. 2). This paper employs $`h = 8`$ for the base model and $`h = 16`$ for the big one, and ablates $`h \in \{1, 4, 16, 32\}`$ in Table 3 row (A).
- **Self-attention** — attention where queries, keys, and values all come from the same sequence.
- **Positional encoding** — any signal added to embeddings to supply the order of the **tokens** in the sequence (§3.5's own unit, and this paper's tokens are sub-word pieces, not words). §3.5: "There are many choices of positional encodings, learned and fixed [9]." This paper selects a **sinusoidal** variant; Table 3 row (E) shows a *learned* variant performing nearly identically.
- **$`d_{\text{model}}`$ / $`d_{ff}`$** — model (embedding) dimension 512 / feed-forward inner dimension 2048 (base model).
- **Label smoothing** ($`\epsilon_{ls} = 0.1`$) — in training, the correct token is given a little less than full probability and the rest is spread over the others (general background); in this paper it hurts perplexity but improves accuracy and BLEU (§5.4).
- **Perplexity (PPL)** — a language-model quality measure, lower being better; loosely, how many equally likely continuations the model is choosing among at each step *(general background)*. Here it scores the translation model on the development set. Table 3's values are **per-wordpiece**, computed over this paper's byte-pair vocabulary, and its caption warns they "should not be compared to per-word perplexities" — a restriction worth carrying whenever this figure is set beside a perplexity from another paper, since papers differ in the unit they report and do not always state it (this last remark is the page's own).
- **Sequence transduction** — the paper's own term, which it does not define; in general use, turning one sequence into another, for example a sentence into its translation *(general background)*. It is the term used in this page's `key_innovation`, `## Background` and `## Key innovation`; the TL;DR uses the plainer "sequence-to-sequence" instead.
- **BLEU** — the automatic metric of translation quality used here (higher is better); it compares the output with reference translations *(general background)*.
- **F1** — the parsing-accuracy metric used in Table 4 (higher is better); it combines precision and recall *(general background)*.
- **Byte-pair encoding / word-piece** — sub-word tokenisation: instead of one symbol per word, the vocabulary holds frequent character sequences, so a rare word is spelled out of smaller pieces *(general background)*. This paper uses byte-pair encoding for EN-DE (a shared ~37 000-token vocabulary) and word-piece for EN-FR (32 000). Table 3, which is EN-DE, therefore counts its perplexities per sub-word unit; its caption says "per-wordpiece, according to our byte-pair encoding".
- **Dropout** ($`P_{drop}`$) — in training only, a randomly chosen share of the numbers inside the network is set to zero, against over-fitting *(general background)*; see [dropout](../concepts/dropout.md). The base model uses a share of 0.1 (§5.4).
- **Beam search** — while the output is written, the few best partial outputs (4 for translation, 21 for parsing) are carried forward instead of the single best one; the *length penalty* keeps longer outputs from being ranked down only for their length *(general background; the values are in §6.1 and §6.3)*.
- **Warmup schedule** — learning rate rises linearly for the first `warmup_steps` (4000) then decays as the inverse square root of the step number.

## Quotes
> We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. *(Abstract, p.1)*

> To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution. *(§2 Background, p.2)*

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this. *(§3.2.2, p.5)*

## Open Questions
- Why does translation quality *drop* with too many heads (Table 3 row A, h = 32: BLEU 25.4 vs base 25.8; h = 16 ties the base)? The paper observes it and gives no explanation; rows (A) keep the amount of computation constant, so more heads also means smaller heads.
- The sinusoidal vs learned positional encodings gave "nearly identical results" on the translation development set — does the hoped-for length-extrapolation benefit of sinusoids actually materialize? (Later literature revisits this.)
- How exactly does the residual-connection borrowing from ResNet interact with layer normalization placement (pre-norm vs post-norm)? The original uses post-norm; this became a known training-stability topic afterward.

**The paper's own stated program (§7), reported here rather than only the threads this vault added.** The authors close with a cluster of plans spread over three sentences, grouped here as three. (1) "apply them to other tasks" and "extend the Transformer to problems involving input and output modalities other than text" — the first half was already partly discharged, the paper having applied the model to another *text* task, constituency parsing, as its abstract, its §6.3 and this page's `## Results` all record; what remained is the extension to other modalities; (2) "investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video" — the §4 proposal above, still unevaluated at publication; and (3) "Making generation less sequential is another research goals of ours" *(sic — the paper's own grammar)*. All are quoted from §7's final substantive paragraph; a short code-availability paragraph follows it.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-transformer-2017-reverify.md`). 5 fidelity fixes applied, all verified against the visual PDF render before editing: (1) TL;DR — restored the paper's own "single-model" qualifier on the EN-FR 41.8 SOTA claim (abstract: "establishes a new single-model state-of-the-art BLEU score of 41.8"; Tier-1 Q7 claim calibration); (2) `## Lineage` Led-to + `## Connections` — added the missing reciprocal [src-gpt-2-2019](src-gpt-2-2019.md) (led-to) (GPT-2's page records builds-on the Transformer; GPT-2 was ingested after this page's last lineage update); (3) §3.5 paraphrase — restored the paper's "hypothesized" hedge for the relative-position rationale (§3.5: "We chose this function because we hypothesized it would allow…"); (4) Open Questions — corrected the too-many-heads example from "h = 16/32" to "h = 32" (Table 3 row A, visually verified: h=16 → BLEU 25.8 ties base; only h=32 → 25.4 drops); (5) Glossary "Warmup schedule" — added "linearly" (§5.3: "increasing the learning rate linearly"). No numeric, identifier, or attribution changes; figures and all table transcriptions re-verified clean. Status stays `ai-verified`; the four AI-audit fields are preserved (fixes restore source fidelity — they introduce no new factual claims; changed spans re-checked verbatim against the source extract + cross-model spot-check logged in the report).
- [maintenance] 2026-06-12 — reciprocal lineage backfill: added [src-dall-e-2021](src-dall-e-2021.md) (led-to) to `## Lineage` (Led to, the multimodal/generative-transformer group, alongside CLIP/DiT — `## Connections` deliberately unchanged, per this page's direct-descendants-only pattern there). Reciprocates DALL-E's already-audited builds-on (its stage-2 prior is a transformer, citing "Vaswani et al., 2017"; `lineage:` entry `vaswani2017attention`) — Gate-3 c1ee8292 carried-forward Minor #1 from the p19 iteration. Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the four AI-audit fields preserved (the relationship itself was verified on the descendant page by the p19 Gate 1+3 audits; the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign).
- [maintenance] 2026-06-17 — reciprocal lineage backfill: added [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (led-to) to `## Lineage` (Led to, the multimodal/generative-transformer group, chronologically between DALL-E 2021 and DiT 2023 — `## Connections` deliberately unchanged, per this page's direct-descendants-only pattern there). Reciprocates Stable Diffusion / LDM's already-audited `builds-on` (its cross-attention conditioning uses the Transformer's scaled dot-product attention `softmax(QKᵀ/√d)V`; SD's `lineage:` lists `vaswani2017attention`) — Gate-3 `a6f022d8` Minor (reciprocity gap). Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the five AI-audit fields preserved. A `stale-reverify` queue entry was appended per the §6 editor-requeue duty; the resulting `last_updated` > `cross_model_verified_on` staleness soft-warn is expected and benign.
- [demote] 2026-08-02 — status `cross-verified` → `draft` (§4 reverse transition; the five AI-audit fields stripped per §4's table for the entering status). **Reason: a confirmed, unclearable factual error in `## Connections`.** A `stale-reverify` drain of this page (queue entry enqueued 2026-08-01) ran a full Gate 1+2 re-audit — 7 D-rounds, 10 V-rounds, 1 codex Gate-2 pass — and returned **`rejected`**. The forcing finding (C1) was that `[[positional-encoding|introduces]]` asserted origination the paper itself refutes: §3.5 reads *"There are many choices of positional encodings, learned and fixed [9]"*, and the paper separately writes *"We also experimented with using learned positional embeddings [9] instead"*, attributing both the general mechanism and the learned variant to prior work ([9] = Gehring et al., arXiv:1705.03122v2, May 2017). Under `.claude/skills/paper-audit/SKILL.md` L110 (§"Severity classification"), a **wrong attribution — the class enumerated as `"first to…"`, author/lab/year** — is Critical and forces the `rejected` row of the §4.2 verdict calculus. The runbook's mandated single disconfirmation attempt (Step 6, `rejected` row) was run adversarially as two independent parallel cross-model arms; **both returned `confirmed`** — the verdict was not refuted. A second Critical (C2, a dropped item from the §6.3 verbatim list of tuned quantities) was verified to fall **outside** the forcing class and did no work in the verdict.
- [demote] 2026-08-02 — **both Criticals were fixed before the demote, deliberately** (owner-chosen sequence: fix, then demote, so the eventual re-audit starts from a corrected version rather than a known-defective one — commit `9805c31`). C1's verb is now `uses` with an in-body gloss; C2's "learning rates" is restored. **The fixes do not rescind the demote**: under the Substantive-clearance invariant a stance/terminology change requires a *fresh Gate-1 substantive re-audit* to re-clear, which has not been run — so the page cannot rest at or above `cross-verified`, where §0 says the owner cannot independently catch what remains. It lands at `draft`, which is also where `/paper-lint` Check 19 fires for its citers.
- [demote] 2026-08-02 — **terminal reached via the held-trusted exception (ADR 0016)**, not the fresh-ingest exit. This page entered the drain already at `cross-verified`, so Step 6's `rejected` terminal (`paused_reason = rejected_<id>`, land at `draft` with nothing stripped) does not apply — that terminal is written for a page that never held trust and therefore has no trust fields to strip and no citers resting on it. This page had both. `paused_reason = reverify_demote_p11` is set in `_meta/ingest-pipeline/state.yml`; the queue entry records the demote outcome per the queue's own invariant; **26 citing pages are cascade-flagged** — recorded in the central `wiki/log.md`, with no per-page marker on the citers (runbook L40: a citer is neither archived nor reverse-transitioned, so it falls outside this section's retained use; Check 19 resolves them from frontmatter).

</details>

