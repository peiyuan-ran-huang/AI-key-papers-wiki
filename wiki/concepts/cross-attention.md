---
title: "Cross-attention"
type: concept
tags: [cross-attention, attention, self-attention, transformer, multimodal]
created: 2026-06-23
last_updated: 2026-08-23
status: cross-verified
sources: [vaswani2017attention, li2022blip, alayrac2022flamingo, bahdanau2015neural]
audit_scope: facts-and-teaching
audited_on: 2026-08-23
audited_by: paper-audit-v0.10.1
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-08-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-23, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Cross-attention

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` "compound the answer back" design); it cleared the non-source audit path (source-grounding gate + Gate 3). Every claim is grounded in the four `sources:` pages. A notable terminology gap is declared in *Open questions*: the source this page's later works build on ([the Transformer](../sources/src-transformer-2017.md)) calls the mechanism **"encoder–decoder attention"** (§3.2.3), while "cross-attention" is the term used by [BLIP](../sources/src-blip-2022.md) and [Flamingo](../sources/src-flamingo-2022.md); the earlier [Bahdanau](../sources/src-bahdanau-attention-2014.md) paper describes its own mechanism as implementing "a mechanism of attention in the decoder" (§3.1).

## TL;DR
Cross-attention is attention in which the **queries come from one sequence** and the **keys and values come from a *different* sequence** — in contrast to **self-attention**, where queries, keys, and values all come from the same sequence. It is the mechanism by which one stream of information *reads from* another: the [Transformer](../sources/src-transformer-2017.md) decoder attends to the encoder's output, and multimodal models let text attend to visual features — [BLIP](../sources/src-blip-2022.md) inserts cross-attention layers into its text transformer, and [Flamingo](../sources/src-flamingo-2022.md) inserts **gated** cross-attention into a frozen language model.

## 🎓 For the newcomer
- **Intuition.** Attention is a soft look-up: a **query** vector is compared (dot-product similarity) against a set of **key** vectors; the resulting similarities, passed through a softmax, become weights used to average the corresponding **value** vectors. In **self**-attention the queries, keys, and values are all computed from one sequence (a sentence attends to itself). In **cross**-attention the queries come from one sequence but the keys/values come from *another* — so one sequence pulls in information from the other. That is exactly what you need when a text decoder must "look at" an encoded source sentence, or when a language model must "look at" an image.
- **Prerequisites.** [attention](attention.md) and [self-attention](self-attention.md) (the base mechanism and its same-sequence form); [softmax](softmax.md) (turns similarities into weights); [the Transformer](../sources/src-transformer-2017.md) (where the mechanism is defined); [embedding-space](embedding-space.md) (queries/keys/values are vectors).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Cross-attention is like a **fuzzy/probabilistic join between two tables**: each row of table A (a query) is matched against every row of table B (keys) by a similarity score, the scores are normalised to weights, and A's row receives a weighted average of B's columns (values). A self-attention layer joins a table to *itself*; a cross-attention layer joins table A to a *different* table B. The [Transformer](../sources/src-transformer-2017.md) page's own analogy — attention ↔ inverse-variance weighting of evidence — applies here too: the softmax weights play the role of relevance weights on the value rows. (Analogy only: there is no estimand or variance model — it is a structural parallel to a similarity-weighted lookup, not a statistical procedure. The match is also not on a fixed join key: the weights come from the content of the query and key vectors themselves, and are recomputed for every input.)
- **Why it matters.** Cross-attention is a standard way to **condition** one modality or sequence on another. It is what lets a sequence-to-sequence model translate, and — central to this vault — what lets a frozen or jointly-trained text model *see*: it is the bridge mechanism in both [BLIP](../sources/src-blip-2022.md) and [Flamingo](../sources/src-flamingo-2022.md) (see [the VLM design comparison](../comparisons/vision-language-model-designs.md)).

## The mechanism — self-attention vs cross-attention
Both use the same scaled dot-product attention the [Transformer](../sources/src-transformer-2017.md) defines:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

What differs is **where Q, K, V come from**:
- **Self-attention** — Q, K, and V are all projected from the **same** sequence (the Transformer page defines self-attention as "attention where queries, keys, and values all come from the same sequence").
- **Cross-attention** — Q is projected from **one** sequence; K and V from **another**. In the [Transformer](../sources/src-transformer-2017.md)'s encoder–decoder attention the queries come from the decoder, while the keys and values come from the encoder's output (§3.2.3).

## Origin — the earlier instance in this vault, and the one this page's later sources build on
**Earlier in this vault** — [Bahdanau attention](../sources/src-bahdanau-attention-2014.md). Its `α_ij` weights score a *decoder* state against *encoder* annotations: attention relating two **different** sequences, which is precisely the relation this page is about. Two things it is *not*, both taken from that page: its scorer `a(s_{i-1}, h_j) = v_a^⊤ tanh(W_a s_{i-1} + U_a h_j)` is a **single-layer MLP, not a scaled dot product**, and it has **no query/key/value split** — so neither half of the definition this page opens with is present in that paper. **No descent is asserted here.** Whether the Transformer's construction descends specifically from Bahdanau's is not something this vault's sources establish; that page types its own link to this one as *relates-to*, deliberately neither *introduces* nor *led-to*, and that restraint is kept here rather than quietly upgraded.

**The instance this page's later sources build on** is the [Transformer](../sources/src-transformer-2017.md)'s **encoder–decoder attention** (one of its three uses of attention, alongside encoder self-attention and masked decoder self-attention). The decoder stack adds a *third* sub-layer that performs multi-head attention over the encoder stack's output: the decoder's queries attend over **all encoder output positions**. This is structurally exactly what later papers call cross-attention — though, as noted above, the term the Transformer page carries for it, from §3.2.3, is "encoder–decoder attention." Attention as a mechanism predates the Transformer (Bahdanau et al. used attention alongside RNNs); the Transformer's contribution was to build the whole model out of attention.

## Cross-attention in multimodal models — BLIP and Flamingo
The two vision-language papers here both use cross-attention to inject **visual** information into a **text** model, but in structurally different places:

- **[BLIP](../sources/src-blip-2022.md) — cross-attention as an integral part of a jointly-trained model.** BLIP's image-grounded text encoder/decoder injects visual information by inserting **one cross-attention (CA) layer between the self-attention (SA) layer and the feed-forward network (FFN)** in each transformer block. Across BLIP's three modes, all parameters are shared *except* the self-attention layers — the embedding, **cross-attention**, and FFN layers function similarly in encoding and decoding. (For the NLVR² task, each block even gets *two* cross-attention layers, one per input image.) Here cross-attention is built into a model that is **jointly pre-trained** with its three objectives.
- **[Flamingo](../sources/src-flamingo-2022.md) — gated cross-attention bolted into a *frozen* language model.** Flamingo freezes a pretrained language model and inserts new **GATED XATTN-DENSE** layers between its blocks, where the **queries come from the language tokens and the keys/values from the visual tokens**. The novelty is a **`tanh(α)` gate with α initialised to 0**, which makes each inserted layer start as a *no-op* — so at initialisation the conditioned model is exactly the original LM, "improving training stability and final performance." Ablations compare it against **VANILLA XATTN** and a **GRAFTING** approach and find GATED XATTN-DENSE works best; removing the zero-init gate drops the **overall** score by 4.2% and causes instability.

The contrast is instructive: BLIP's cross-attention is part of a model trained together; Flamingo's is a *gated insertion* that protects a frozen model — the gate is the real innovation, not cross-attention itself.

## Common confusions
- **Cross-attention vs self-attention.** Same formula, different sources: self = Q,K,V from one sequence; cross = Q from one, K/V from another. This is the single most important distinction.
- **GATED XATTN-DENSE vs ordinary cross-attention ([Flamingo](../sources/src-flamingo-2022.md)).** The novelty is the **0-initialised `tanh` gate** (and the dense feed-forward), which makes the inserted layer start as an identity so the frozen LM is "kept intact at initialization" — *not* cross-attention per se, which long predates Flamingo.
- **"Encoder–decoder attention" = "cross-attention."** The [Transformer](../sources/src-transformer-2017.md) page's term and the later term name the same mechanism; do not treat them as different things.
- **Cross-attention is not unique to multimodality.** The Transformer's own use of it is text→text (the decoder reading the encoder output), and the earlier [Bahdanau](../sources/src-bahdanau-attention-2014.md) instance is text→text too; the multimodal uses (BLIP, Flamingo) are the same mechanism applied across modalities.

## Connections
- [attention](attention.md) (builds-on) — cross-attention is a specific form of the attention mechanism (the parent concept).
- [self-attention](self-attention.md) (contrasts-with) — the sibling form; self-attention draws Q, K, V from one sequence, cross-attention draws Q from one sequence and K/V from another.
- [src-transformer-2017](../sources/src-transformer-2017.md) (introduces) — encoder–decoder attention, the instance this page's later sources build on, plus the scaled dot-product formula and the self-attention contrast.
- [src-blip-2022](../sources/src-blip-2022.md) (builds-on) — cross-attention layers inserted between SA and FFN in a jointly-trained vision-language model.
- [src-flamingo-2022](../sources/src-flamingo-2022.md) (builds-on) — gated cross-attention (GATED XATTN-DENSE) inserted into a frozen LM.
- [vision-language-pretraining](vision-language-pretraining.md) (see-also) — the pretraining *paradigm* these models belong to; cross-attention is how BLIP and Flamingo inject vision into text within it.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (see-also) — the design comparison; cross-attention is the BLIP and Flamingo bridge mechanism.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **The term "cross-attention" itself.** None of the four `sources:` pages documents when or by whom "cross-attention" became the standard name; the [Transformer](../sources/src-transformer-2017.md) page uses "encoder–decoder attention." Who coined the term is **not answerable** from these sources.
- **No standalone formal definition.** Each page defines the mechanism within its own architecture; a general boxed definition of cross-attention is not grounded by a dedicated source.
- **Cross-attention in other architectures** (e.g. the conditioning mechanism in [latent diffusion](../sources/src-stable-diffusion-2022.md)) is exhibited elsewhere in the vault but its cross-attention details are not grounded by the four `sources:` pages here. One case is **not** a gap and is named so it is not re-filed as one: [Flamingo](../sources/src-flamingo-2022.md)'s **Perceiver Resampler** learns latent queries that cross-attend to the visual features, which that page does ground.
- **Multi-head cross-attention** is not treated here as a distinct topic. Only [the Transformer](../sources/src-transformer-2017.md) page treats multi-head attention at all; that BLIP's and Flamingo's cross-attention layers are multi-head is this page's inference from their transformer substrate, not something those pages state. It is certainly *not* the case for [Bahdanau](../sources/src-bahdanau-attention-2014.md), whose scorer is a single-layer MLP with no query/key/value split. (The **additive vs dot-product** contrast, by contrast, *is* covered — in *Origin* above and in that page's own Common confusions.)

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[cross-attention]]` forward-reference from [BLIP](../sources/src-blip-2022.md), [Flamingo](../sources/src-flamingo-2022.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). Synthesised from three `ai-verified` source pages via grounding extraction + the five-question mantra; the scaled-dot-product formula matches [the Transformer](../sources/src-transformer-2017.md) page's notation. Terminology gap (Transformer says "encoder–decoder attention", not "cross-attention"; coinage unknown) declared in *Open questions*. Verbatim blockquotes omitted (paraphrase + `wikilink`) to eliminate byte-match risk on a fresh draft. Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `335871f878a5`) + Gate-3 teaching/coherence **passed** (gate3-id `a1dde7e14977`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-cross-attention-nonsource-audit.md`.

</details>

