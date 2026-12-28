---
title: "Attention"
type: concept
tags: [attention, self-attention, cross-attention, transformer, NLP, CV, softmax]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [vaswani2017attention, dosovitskiy2021vit, devlin2019bert, bahdanau2015neural]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Attention

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the four `sources:` pages. A scope note is declared in *Open questions*: these sources define and use attention but do not give a standalone historical survey of the mechanism. One earlier work that the [Transformer](../sources/src-transformer-2017.md) paper cites, [Bahdanau attention](../sources/src-bahdanau-attention-2014.md), is among the four and is cited directly; a general history of attention is not grounded here.

## TL;DR
Attention is a **soft, similarity-weighted lookup**: a **query** vector is compared against a set of **key** vectors, the resulting similarities are turned into weights by a [softmax](softmax.md), and those weights average the corresponding **value** vectors. It is the operation at the core of the [Transformer](../sources/src-transformer-2017.md) and of most of its descendants — [self-attention](self-attention.md) (queries, keys, values from the *same* sequence) and [cross-attention](cross-attention.md) (queries from one sequence, keys/values from another) are both specialisations of this one mechanism.

## 🎓 For the newcomer
- **Intuition.** Imagine you have a question (a **query**) and a pile of labelled notes, each note having a short topic tag (a **key**) and some content (a **value**). Attention answers the query by (1) scoring how well the query matches each note's tag, (2) converting those scores into a set of weights that sum to 1 (the [softmax](softmax.md) step), and (3) returning a *weighted blend* of the notes' contents — paying most attention to the notes whose tags best match the query. The [Transformer](../sources/src-transformer-2017.md) makes this the core operation of the whole model. The problem it addresses (per the Transformer page): older recurrent models (RNNs/LSTMs) processed a sequence one position at a time, carrying a running summary forward, which is inherently sequential and makes a signal travel a long path between two distant positions. **Self-attention** instead lets every position relate directly to every other position (in the decoder, only to itself and earlier ones) in a constant number of steps — the property the [Transformer](../sources/src-transformer-2017.md) claims for its self-attention layers, and one that does **not** hold for [Bahdanau attention](../sources/src-bahdanau-attention-2014.md), where the decoder draws on the states of a recurrent encoder and the positions of the source sentence still relate to one another through that recurrent chain.
- **Prerequisites.** [softmax](softmax.md) (turns raw similarity scores into weights that sum to 1); [embedding-space](embedding-space.md) (queries, keys, and values are all vectors); [self-attention](self-attention.md) and [cross-attention](cross-attention.md) (the two specialisations — which differ only in *where* the queries, keys, and values come from); [the Transformer](../sources/src-transformer-2017.md) (where this vault's definition of scaled dot-product attention lives).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). The [Transformer](../sources/src-transformer-2017.md) page's own analogy applies directly: attention returns a **weighted average** of value vectors where each weight reflects how well a query matches a key — which echoes **inverse-variance weighting of evidence** in a meta-analysis, where each study's estimate is weighted by its precision. The crucial difference (flagged on that page): here the weights are *content-dependent* (query–key similarity) and *recomputed for every position*, rather than being fixed by sampling variance. What the model *learns* is the projections that produce the queries, keys and values, and one more applied to the joined outputs of the parallel attention runs (the 'heads', see below); the attention weights themselves are calculated afresh for every input, never stored as trained parameters. (Analogy only: there is no estimand or sampling-variance model — it is a structural parallel to a similarity-weighted lookup, not a statistical estimator.)
- **Why it matters.** Attention is the operation that much of modern AI is built on. The [Transformer](../sources/src-transformer-2017.md) showed that a sequence-to-sequence model could be built without recurrence or convolution, with attention as the only operation that moves information between positions — and that design became the foundation of the language, vision-transformer, multimodal, and generative-transformer families in this vault. The [Vision Transformer](../sources/src-vit-2020.md) carries the same self-attention to image patches; [BERT](../sources/src-bert-2018.md) uses bidirectional self-attention for language understanding. (The breadth of that downstream impact is post-2017 history, not a claim of any single source.)

```mermaid
flowchart TB
  Q["One query: the question"] --> S["Compare: one score per note"]
  K["Keys: the notes' tags"] --> S
  S --> W["Softmax: weights that sum to 1"]
  W --> O["Output: weighted average of the values"]
  V["Values: the notes' contents"] --> O
```

*An arrow means that what stands at its start goes into the step or result at its end. The drawing shows attention for a single query; the same steps apply to every query. Drawn from the description in this section and the formula of the [Transformer](../sources/src-transformer-2017.md). Left out: how the scores are calculated (the Transformer uses a scaled dot product, [Bahdanau attention](../sources/src-bahdanau-attention-2014.md) a small network), that Bahdanau attention has no separate keys and values, the learned projections, the mask that hides later positions in the decoder, and the several heads that run in parallel.*

## What it is — scaled dot-product attention
This vault grounds the general definition in the [Transformer](../sources/src-transformer-2017.md), which formalises **scaled dot-product attention**. For matrices of queries $`Q`$, keys $`K`$, and values $`V`$ (queries and keys of dimension $`d_k`$, values of dimension $`d_v`$), the operation is (the Transformer's Equation 1):

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

Reading the formula left to right: $`QK^\top`$ computes the dot-product similarity between every query and every key; dividing by $`\sqrt{d_k}`$ rescales those similarities; the softmax turns each query's row of similarities into weights summing to 1; and multiplying by $`V`$ returns, for each query, a weighted average of the value vectors.

The $`\tfrac{1}{\sqrt{d_k}}`$ factor is the Transformer's specific modification to ordinary dot-product attention. The paper's reasoning is offered as a **conjecture, not an established mechanism**, and the source's hedge is preserved here: "**We suspect that** for large values of $`d_k`$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients" (§3.2.1) — so they are scaled down — motivated by the observation that if the components of a query and a key are independent with mean 0 and variance 1, their dot product has mean 0 and variance $`d_k`$. The Transformer page also notes that additive attention and dot-product attention have similar theoretical complexity, but dot-product attention is "much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code." The conjecture is not free-standing, though: it explains an effect §3.2.1 reports as **observed** — that "additive attention outperforms dot product attention without scaling for larger values of $`d_k`$" — and the paper reports no experiment testing whether the scaling closes that gap.

The [Vision Transformer](../sources/src-vit-2020.md) reuses the same operation essentially unchanged, writing the per-head attention weights as $`A = \text{softmax}(qk^\top/\sqrt{D_h})`$ over an input sequence and returning $`A\,v`$ — the same scaled-dot-product form applied to image-patch tokens rather than word tokens (its $`D_h`$ is the per-head dimension, the role $`d_k`$ plays in the Transformer).

## Multi-head attention
Rather than performing a single attention over full-dimensional queries/keys/values, the [Transformer](../sources/src-transformer-2017.md) runs attention $`h`$ times in parallel, each with different learned linear projections to lower-dimensional subspaces, then concatenates the outputs and projects once more:

```math
\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O, \quad \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
```

The Transformer's **base model** uses $`h = 8`$ heads with each head's key/value dimension reduced to $`d_{\text{model}}/h = 64`$ (the **big** model uses $`h = 16`$; the 64 is stated here for the base model only), so "the total computational cost is similar to that of single-head attention with full dimensionality." Its stated benefit: multi-head attention "allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this." The [ViT](../sources/src-vit-2020.md) uses the same multi-head construction (it *typically* sets the per-head dimension to $`D/k`$ to keep compute and the number of parameters constant as the number of heads $`k`$ changes).

## How the vault's sources use attention
The four source pages show attention in different settings, all with the same basic shape (scores, then weights, then a weighted average):

- **[Bahdanau attention](../sources/src-bahdanau-attention-2014.md) — attention *alongside* recurrence, before the Transformer.** The earliest of these four papers. It keeps a recurrent encoder–decoder and replaces its single fixed-length context vector with a **per-target-word** context vector: a softmax-weighted sum over all encoder annotations, whose weights come from a jointly-trained feedforward alignment model. Its scorer is a **single-layer MLP, not the scaled dot product** this page's definition uses, and it has **no separate keys and values** — so the *shape* of the operation (score → softmax → weighted average) is present while that specific form is not.
- **[The Transformer](../sources/src-transformer-2017.md) — attention as the core of the whole model.** The Transformer page is explicit that **attention as a mechanism predates the Transformer**: the dominant 2017 sequence-transduction models were recurrent or convolutional encoder–decoder networks, and the best of them already connected encoder and decoder through an attention mechanism (the page cites Bahdanau et al., 2014: [Bahdanau attention](../sources/src-bahdanau-attention-2014.md)). The Transformer's contribution was not inventing attention but building a model that relies on it throughout — "to the best of our knowledge … the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution." It uses attention in **three** places: encoder–decoder attention (decoder queries attend over all encoder output positions — what later work calls [cross-attention](cross-attention.md)), encoder self-attention, and masked decoder self-attention.
- **[ViT](../sources/src-vit-2020.md) — self-attention applied to image patches.** The Vision Transformer cuts an image into a grid of fixed-size patches (16×16 pixels in the models that give the paper its title), embeds each patch as a token, and feeds the sequence to a standard Transformer encoder, so that self-attention lets **every patch directly attend to every other patch from the first layer** — giving global context immediately, in contrast to a CNN's locally-growing receptive field. The page reports that the learned "attention distance" (its analogue of a CNN receptive field) is highly variable across heads in the low layers — some heads attend globally, some locally — and increases with depth.
- **[BERT](../sources/src-bert-2018.md) — bidirectional self-attention.** BERT is a Transformer *encoder* whose self-attention is **bidirectional**: every token attends to context on *both* its left and right. The BERT page contrasts this with OpenAI GPT, where (in the GPT Transformer's constrained self-attention) "every token can only attend to previous tokens" — i.e. left-to-right only. BERT's motivating intuition, which the paper states as an intuition and not as a result, is that a deep bidirectional model is strictly more powerful than a left-to-right one; BERT's masked-language-model objective is the device that allows training a deep bidirectional model without a token being able to "see itself."

## Common confusions
- **Attention vs self-attention.** Self-attention is the *special case* of attention where the queries, keys, and values are all projected from the **same** sequence (the [Transformer](../sources/src-transformer-2017.md) page defines self-attention exactly this way). "Attention" is the general operation; [self-attention](self-attention.md) is one way of wiring it.
- **Attention vs cross-attention.** [cross-attention](cross-attention.md) is the case where queries come from one sequence and keys/values from *another* (the Transformer's encoder–decoder attention). Same formula, different sources for Q vs K/V.
- **Attention is not unique to the Transformer.** Attention predates the Transformer: [Bahdanau attention](../sources/src-bahdanau-attention-2014.md) used it *alongside* a recurrent model, replacing the encoder–decoder's single fixed-length context vector with a per-target-word context vector computed as a softmax-weighted sum over all encoder annotations. The novelty that the Transformer paper claims, to its authors' knowledge, is a transduction model that relies *entirely* on self-attention, not attention itself.
- **Additive vs dot-product attention.** This vault's definition is the **scaled dot-product** form. The Transformer page notes additive attention is an alternative with similar theoretical cost, but dot-product attention is faster in practice; the "scaled" qualifier (the $`1/\sqrt{d_k}`$ factor) is the Transformer's specific addition.

## Connections

- [src-bahdanau-attention-2014](../sources/src-bahdanau-attention-2014.md) (grounded-in) Bahdanau attention: In this translation network, each output word gets a fresh summary of the source sentence. The decoder combines the encoded source information using weights from a neural network trained with the rest of the system.
- [src-bert-2018](../sources/src-bert-2018.md) (grounded-in) BERT: The paper contrasts two ways of using attention: in BERT, each piece of text can use the context on its left and on its right, while in GPT it can use only the context on its left.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper is the source for the basic formula: a query is compared with the key, or label, of every entry, and the scores become weights for averaging the entries' values. Several such steps run in parallel.
- [src-vit-2020](../sources/src-vit-2020.md) (grounded-in) ViT: The paper applies attention to images: it cuts a picture into small patches and treats them like words in a sentence, so that information from the whole picture can be combined even in the lowest layers.
- [cross-attention](cross-attention.md) (includes) Cross-attention: Cross-attention is the special case in which one sequence reads from another: the queries come from the first, the keys and values from the second. A translation can thus consult the original sentence.
- [self-attention](self-attention.md) (includes) Self-attention: Self-attention is the special case in which a sequence consults itself: queries, keys and values all come from the same sentence or image, so that each element can gather information from the others.
- [softmax](softmax.md) (includes) Softmax: Softmax is one of the building blocks of attention. It turns the raw scores, which say how well a query matches each key, into positive weights that add up to one and can be used for averaging.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **A full pre-Transformer history of attention.** One earlier work is grounded first-hand, [Bahdanau attention](../sources/src-bahdanau-attention-2014.md). The gap that remains is the rest of it: these sources provide no standalone account of attention's origins, its variants, or its earlier uses beyond that one paper, so a general "history of attention" is **not grounded here**.
- **Attention variants outside these pages.** Additive attention is grounded by the Bahdanau page; other variants (e.g. local, sparse or axial attention patterns, which the ViT page mentions in passing as prior vision work but does not document in detail) are not grounded by these four pages.
- **Self-attention and cross-attention in detail.** This page treats both only as specialisations of attention; [self-attention](self-attention.md) and [cross-attention](cross-attention.md) develop them further.
- **Attention in generative / diffusion / other multimodal models** (e.g. the conditioning attention in latent diffusion, or attention inside other architectures in the vault) is exhibited on those pages but not grounded by *these four* sources.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [attention](attention.md) forward-reference from cross-attention. Source-grounded in vaswani2017attention, dosovitskiy2021vit, devlin2019bert; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `13980fa1aada`) + Gate-3 teaching/coherence **passed** (gate3-id `9eef73225750`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-attention-nonsource-audit.md`.

</details>

