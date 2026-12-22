---
title: "Attention"
type: concept
tags: [attention, self-attention, cross-attention, transformer, NLP, CV, softmax]
created: 2026-06-23
last_updated: 2026-12-10
status: cross-verified
sources: [vaswani2017attention, dosovitskiy2021vit, devlin2019bert, bahdanau2015neural]
audit_scope: facts-and-teaching
audited_on: 2026-08-23
audited_by: paper-audit-v0.10.1
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-08-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-23, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Attention

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` "compound the answer back" design); it cleared the non-source audit path (source-grounding gate + Gate 3). Every claim is grounded in the four `sources:` pages. A scope note is declared in *Open questions*: these sources define and use attention but do not give a standalone historical survey of the mechanism. One predecessor the [Transformer](../sources/src-transformer-2017.md) page credits at second hand now has a `cross-verified` page of its own here — [Bahdanau attention](../sources/src-bahdanau-attention-2014.md), added to `sources:` — so that one paper is cited directly; a general history of attention is still not grounded.

## TL;DR
Attention is a **soft, similarity-weighted lookup**: a **query** vector is compared against a set of **key** vectors, the resulting similarities are turned into weights by a [softmax](softmax.md), and those weights average the corresponding **value** vectors. It is the single operation underlying the [Transformer](../sources/src-transformer-2017.md) and its descendants — [self-attention](self-attention.md) (queries, keys, values from the *same* sequence) and [cross-attention](cross-attention.md) (queries from one sequence, keys/values from another) are both specialisations of this one mechanism.

## 🎓 For the newcomer
- **Intuition.** Imagine you have a question (a **query**) and a pile of labelled notes, each note having a short topic tag (a **key**) and some content (a **value**). Attention answers the query by (1) scoring how well the query matches each note's tag, (2) converting those scores into a set of weights that sum to 1 (the [softmax](softmax.md) step), and (3) returning a *weighted blend* of the notes' contents — paying most attention to the notes whose tags best match the query. The [Transformer](../sources/src-transformer-2017.md) makes this the core operation of the whole model. The problem it addresses (per the Transformer page): older recurrent models (RNNs/LSTMs) processed a sequence one position at a time, carrying a running summary forward, which is inherently sequential and makes a signal travel a long path between two distant positions. **Self-attention** instead lets every position relate directly to every other position in a constant number of steps — the property the [Transformer](../sources/src-transformer-2017.md) claims for its self-attention layers, and one that does **not** hold for [Bahdanau attention](../sources/src-bahdanau-attention-2014.md), where attention is added to a recurrent encoder and the positions still relate through that chain.
- **Prerequisites.** [softmax](softmax.md) (turns raw similarity scores into weights that sum to 1); [embedding-space](embedding-space.md) (queries, keys, and values are all vectors); [self-attention](self-attention.md) and [cross-attention](cross-attention.md) (the two specialisations — which differ only in *where* the queries, keys, and values come from); [the Transformer](../sources/src-transformer-2017.md) (where this vault's definition of scaled dot-product attention lives).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). The [Transformer](../sources/src-transformer-2017.md) page's own analogy applies directly: attention returns a **weighted average** of value vectors where each weight reflects how well a query matches a key — which echoes **inverse-variance weighting of evidence** in a meta-analysis, where each study's estimate is weighted by its precision. The crucial difference (flagged on that page): here the weights are *content-dependent* (query–key similarity) and *recomputed for every position*, rather than being fixed by sampling variance. What the model *learns* is the projections that produce the queries and keys; the weights themselves are calculated afresh for every input, never stored as trained parameters. (Analogy only: there is no estimand or sampling-variance model — it is a structural parallel to a similarity-weighted lookup, not a statistical estimator.)
- **Why it matters.** Attention is the operation modern AI is built on. The [Transformer](../sources/src-transformer-2017.md) showed an entire sequence-to-sequence model could be built from attention alone — no recurrence, no convolution — and that design became the foundation of the language, vision-transformer, multimodal, and generative-transformer families in this vault. The [Vision Transformer](../sources/src-vit-2020.md) carries the same self-attention to image patches; [BERT](../sources/src-bert-2018.md) uses bidirectional self-attention for language understanding. (The breadth of that downstream impact is post-2017 history, not a claim of any single source.)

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

The Transformer's **base model** uses $`h = 8`$ heads with each head's key/value dimension reduced to $`d_{\text{model}}/h = 64`$ (the **big** model uses $`h = 16`$; the oracle's Table 3 leaves that row's $`d_k`$/$`d_v`$ blank, so the 64 is the base model's), so "the total computational cost is similar to that of single-head attention with full dimensionality." Its stated benefit: multi-head attention "allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this." The [ViT](../sources/src-vit-2020.md) uses the same multi-head construction (it *typically* sets the per-head dimension to $`D/k`$ to keep compute roughly constant as the number of heads $`k`$ changes).

## How the vault's sources use attention
The four source pages exhibit attention in different settings, all the same underlying operation:

- **[Bahdanau attention](../sources/src-bahdanau-attention-2014.md) — attention *alongside* recurrence, before the Transformer.** The earliest of these four papers. It keeps a recurrent encoder–decoder and replaces its single fixed-length context vector with a **per-target-word** context vector: a softmax-weighted sum over all encoder annotations, whose weights come from a jointly-trained feedforward alignment model. Its scorer is a **single-layer MLP, not the scaled dot product** this page's definition uses, and it carries **no query/key/value split** — so the *shape* of the operation (similarity → softmax → weighted average of values) is present while that specific form is not.
- **[The Transformer](../sources/src-transformer-2017.md) — attention as the whole model, and where it predates the Transformer.** The Transformer page is explicit that **attention as a mechanism predates the Transformer**: the dominant 2017 sequence-transduction models were recurrent or convolutional encoder–decoder networks, and the best of them already connected encoder and decoder through an attention mechanism (the page cites Bahdanau et al., 2014 — now [a page in this vault](../sources/src-bahdanau-attention-2014.md)). The Transformer's contribution was not inventing attention but building the *entire* model from it — "to the best of our knowledge … the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution." It uses attention in **three** places: encoder–decoder attention (decoder queries attend over all encoder output positions — what later work calls [cross-attention](cross-attention.md)), encoder self-attention, and masked decoder self-attention.
- **[ViT](../sources/src-vit-2020.md) — self-attention applied to image patches.** The Vision Transformer cuts an image into a grid of fixed-size patches (16×16 pixels in the default model), embeds each patch as a token, and feeds the sequence to a standard Transformer encoder, so that self-attention lets **every patch directly attend to every other patch from the first layer** — giving global context immediately, in contrast to a CNN's locally-growing receptive field. The page reports that the learned "attention distance" (its analogue of a CNN receptive field) is highly variable across heads in the low layers — some heads attend globally, some locally — and increases with depth.
- **[BERT](../sources/src-bert-2018.md) — bidirectional self-attention.** BERT is a Transformer *encoder* whose self-attention is **bidirectional**: every token attends to context on *both* its left and right. The BERT page contrasts this with OpenAI GPT, where (in the GPT Transformer's constrained self-attention) "every token can only attend to previous tokens" — i.e. left-to-right only. BERT's central argument is that this jointly-bidirectional conditioning is more powerful than a left-to-right model for understanding tasks; its masked-language-model objective is the device that allows training a deep bidirectional model without a token being able to "see itself."

## Common confusions
- **Attention vs self-attention.** Self-attention is the *special case* of attention where the queries, keys, and values are all projected from the **same** sequence (the [Transformer](../sources/src-transformer-2017.md) page defines self-attention exactly this way). "Attention" is the general operation; [self-attention](self-attention.md) is one way of wiring it.
- **Attention vs cross-attention.** [cross-attention](cross-attention.md) is the case where queries come from one sequence and keys/values from *another* (the Transformer's encoder–decoder attention). Same formula, different sources for Q vs K/V.
- **Attention is not unique to the Transformer.** Attention predates the Transformer: [Bahdanau attention](../sources/src-bahdanau-attention-2014.md) used it *alongside* a recurrent model, replacing the encoder–decoder's single fixed-length context vector with a per-target-word context vector computed as a softmax-weighted sum over all encoder annotations. The Transformer's novelty was relying on attention *entirely* — not introducing attention itself.
- **Additive vs dot-product attention.** This vault's definition is the **scaled dot-product** form. The Transformer page notes additive attention is an alternative with similar theoretical cost, but dot-product attention is faster in practice; the "scaled" qualifier (the $`1/\sqrt{d_k}`$ factor) is the Transformer's specific addition.

## Connections
- [src-transformer-2017](../sources/src-transformer-2017.md) (introduces) — scaled dot-product attention, multi-head attention, and the three uses of attention; also records that attention predates it (Bahdanau et al., 2014).
- [self-attention](self-attention.md) (see-also) — the same-sequence specialisation of this mechanism.
- [src-bahdanau-attention-2014](../sources/src-bahdanau-attention-2014.md) (see-also) — the earliest use of the mechanism among this page's sources: attention alongside a recurrent encoder–decoder, with an MLP scorer rather than the scaled dot product. Reciprocal with that page's `[[attention|relates-to]]` link.
- [cross-attention](cross-attention.md) (see-also) — the cross-sequence specialisation (queries from one sequence, keys/values from another).
- [softmax](softmax.md) (relies-on) — the step that turns query–key similarities into weights that sum to 1.
- [src-vit-2020](../sources/src-vit-2020.md) (see-also) — self-attention applied to image-patch tokens.
- [src-bert-2018](../sources/src-bert-2018.md) (see-also) — bidirectional self-attention for language understanding.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **A full pre-Transformer history of attention — narrowed, not closed.** One predecessor is now grounded first-hand instead of by attribution: [Bahdanau attention](../sources/src-bahdanau-attention-2014.md) has its own page and is a `sources:` entry here. The gap that remains is the rest of it — these sources still provide no standalone account of attention's origins, its variants, or its earlier uses beyond that one paper, so a general "history of attention" is **still not grounded here**.
- **Attention variants outside these pages.** Additive attention is mentioned by the Transformer page only as a contrast; other variants (e.g. local/sparse/axial attention patterns, which the ViT page mentions in passing as prior vision work but does not document in detail) are not grounded by these four pages.
- **The `[[self-attention]]` vs `[[cross-attention]]` split.** This page treats both as specialisations of attention; each now has its own dedicated concept page ([self-attention](self-attention.md), [cross-attention](cross-attention.md)) that develops it further.
- **Attention in generative / diffusion / other multimodal models** (e.g. the conditioning attention in latent diffusion, or attention inside other architectures in the vault) is exhibited on those pages but not grounded by *these four* sources.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [attention](attention.md) forward-reference from cross-attention. Source-grounded in vaswani2017attention, dosovitskiy2021vit, devlin2019bert; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `13980fa1aada`) + Gate-3 teaching/coherence **passed** (gate3-id `9eef73225750`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-attention-nonsource-audit.md`.

</details>

