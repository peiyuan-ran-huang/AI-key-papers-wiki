---
title: "Cross-attention"
type: concept
tags: [cross-attention, attention, self-attention, transformer, multimodal]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [vaswani2017attention, li2022blip, alayrac2022flamingo, bahdanau2015neural]
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Cross-attention

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims about the papers are drawn from the four `sources:` pages. A notable terminology gap is declared in *Open questions*: the [Transformer](../sources/src-transformer-2017.md) paper calls the mechanism **"encoder–decoder attention"** (§3.2.3), while "cross-attention" is the term used by [BLIP](../sources/src-blip-2022.md) and [Flamingo](../sources/src-flamingo-2022.md); the earlier [Bahdanau](../sources/src-bahdanau-attention-2014.md) paper describes its own mechanism as implementing "a mechanism of attention in the decoder" (§3.1).

## TL;DR
Cross-attention is attention in which the **queries come from one sequence** and the **keys and values come from a *different* sequence** — in contrast to **self-attention**, where queries, keys, and values all come from the same sequence. It is the mechanism by which one stream of information *reads from* another: the [Transformer](../sources/src-transformer-2017.md) decoder attends to the encoder's output, and some models for images and text let the text attend to visual features — [BLIP](../sources/src-blip-2022.md) inserts cross-attention layers into its text transformer, and [Flamingo](../sources/src-flamingo-2022.md) inserts **gated** cross-attention into a frozen language model.

## 🎓 For the newcomer
- **Intuition.** In the Transformer's form, attention is a soft look-up: a **query** vector is compared (dot-product similarity) against a set of **key** vectors; the resulting similarities, passed through a softmax, become weights used to average the corresponding **value** vectors. In **self**-attention the queries, keys, and values are all computed from one sequence (a sentence attends to itself). In **cross**-attention the queries come from one sequence but the keys/values come from *another* — so one sequence pulls in information from the other. A text decoder can use this to "look at" an encoded source sentence, and a language model to "look at" an image, which an image encoder has first turned into a sequence of vectors.
- **Prerequisites.** [attention](attention.md) and [self-attention](self-attention.md) (the base mechanism and its same-sequence form); [softmax](softmax.md) (turns similarities into weights); [the Transformer](../sources/src-transformer-2017.md) (where the formula used below is defined); [embedding-space](embedding-space.md) (queries/keys/values are vectors).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Cross-attention is like a **fuzzy/probabilistic join between two tables**: each row of table A (a query) is matched against every row of table B (keys) by a similarity score, the scores are normalised to weights, and A's row receives a weighted average of the contents of B's rows (values). A self-attention layer joins a table to *itself*; a cross-attention layer joins table A to a *different* table B. The [Transformer](../sources/src-transformer-2017.md) page's own analogy — attention ↔ inverse-variance weighting of evidence — applies here too: the softmax weights play the role of relevance weights on the value rows. (Analogy only: there is no estimand or variance model — it is a structural parallel to a similarity-weighted lookup, not a statistical procedure. The match is also not on a fixed join key: the weights come from the content of the query and key vectors themselves, and are recomputed for every input.)
- **Why it matters.** Cross-attention is one way to let one sequence or modality draw on another. It lets the decoder of a translation model consult the whole encoded source sentence for every word that it writes, and in [BLIP](../sources/src-blip-2022.md) and [Flamingo](../sources/src-flamingo-2022.md) cross-attention layers bring the image into the text model (see [the VLM design comparison](../comparisons/vision-language-model-designs.md)).

## The mechanism — self-attention vs cross-attention
In the [Transformer](../sources/src-transformer-2017.md), both use the same scaled dot-product attention:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
```

$`Q`$, $`K`$ and $`V`$ are the matrices of queries, keys and values, and $`d_k`$ is the dimension of the queries and keys. What differs is **where Q, K, V come from**:
- **Self-attention** — Q, K, and V are all projected from the **same** sequence (the Transformer page defines self-attention as "attention where queries, keys, and values all come from the same sequence").
- **Cross-attention** — Q is projected from **one** sequence; K and V from **another**. In the [Transformer](../sources/src-transformer-2017.md)'s encoder–decoder attention the queries come from the decoder, while the keys and values come from the encoder's output (§3.2.3).

```mermaid
flowchart TB
  subgraph S["Self-attention"]
    A1["Sequence A"] -->|"queries"| M1["Compare queries with keys;<br/>from this, a weighted<br/>average of the values"]
    A1 -->|"keys and values"| M1
    M1 --> R1["One result per element of A,<br/>drawn from A itself"]
  end
  subgraph C["Cross-attention"]
    A2["Sequence A"] -->|"queries"| M2["Compare queries with keys;<br/>from this, a weighted<br/>average of the values"]
    B2["Sequence B"] -->|"keys and values"| M2
    M2 --> R2["One result per element of A,<br/>drawn from B"]
  end
```

*An arrow means that what stands at its start supplies what stands at its end, by way of learned projections where the arrow carries a name. The two halves differ only in where the keys and values come from. In the [Transformer](../sources/src-transformer-2017.md), whose decoder uses both, A is on the decoder's side and B is the output of the encoder; in [Flamingo](../sources/src-flamingo-2022.md), A is the text and B the visual tokens. Left out: the scaling and the softmax that turn the comparison into weights (see [attention](attention.md)), the use of several heads, and the entries that a query may not see (left half: in the self-attention of the Transformer's decoder, later positions of A; right half: in Flamingo, all images but the one just before the text).*

## Two earlier instances — Bahdanau attention and the Transformer
**Earlier: [Bahdanau attention](../sources/src-bahdanau-attention-2014.md).** A small network scores a *decoder* state against each *encoder* annotation, and a softmax turns the scores into the weights `α_ij`: attention relating two **different** sequences, which is precisely the relation this page is about. Two things it is *not*, both taken from that page: its scorer `a(s_{i-1}, h_j) = v_a^⊤ tanh(W_a s_{i-1} + U_a h_j)` is a **single-layer MLP, not a scaled dot product**, and it has **no separate keys and values**: the same annotation is projected for the scoring and averaged unprojected. What it shares with the definition above is that one sequence reads from another. The Transformer paper says that its encoder–decoder attention mimics the typical mechanism of earlier sequence-to-sequence models. It names three works as examples; Bahdanau's paper is one of them and is not singled out as the source.

**In the [Transformer](../sources/src-transformer-2017.md)** the mechanism is called **encoder–decoder attention** (one of its three uses of attention, alongside encoder self-attention and masked decoder self-attention). The decoder stack adds a *third* sub-layer that performs multi-head attention over the encoder stack's output: the decoder's queries attend over **all encoder output positions**. Later work calls this cross-attention. Attention as a mechanism predates the Transformer (Bahdanau et al. used attention alongside RNNs); what the Transformer paper claims as new, to its authors' knowledge, is a sequence-to-sequence model that relies entirely on self-attention to represent its input and output, without sequence-aligned RNNs or convolution.

## Cross-attention in multimodal models — BLIP and Flamingo
The two vision-language papers here both use cross-attention to inject **visual** information into a **text** model, but in structurally different places:

- **[BLIP](../sources/src-blip-2022.md) — cross-attention as an integral part of a jointly-trained model.** BLIP's image-grounded text encoder/decoder injects visual information by inserting **one cross-attention (CA) layer between the self-attention (SA) layer and the feed-forward network (FFN)** in each transformer block. The text encoder and the text decoder share all parameters *except* the self-attention layers, because the embedding, **cross-attention**, and FFN layers "function similarly between encoding and decoding tasks"; in the text-only mode the cross-attention layers are not used. (For NLVR², a task on pairs of images, each block of the image-grounded text encoder gets two cross-attention layers, one per image, whose outputs are merged.) Like Flamingo (next point), BLIP adds these layers to a text model that was already trained (BERT), but it goes on training the whole, **jointly** with three objectives.
- **[Flamingo](../sources/src-flamingo-2022.md) — gated cross-attention bolted into a *frozen* language model.** Flamingo freezes a pretrained language model and inserts new **GATED XATTN-DENSE** layers between its blocks, where the **queries come from the language tokens and the keys/values from the visual tokens**. In these layers, each text token attends directly only to the image just before it; earlier images reach it indirectly, through the language model's self-attention. What sets these layers apart is a learnable **`tanh(α)` gate with α initialised to 0**, which makes each inserted layer start as a *no-op* — so at initialisation the model's output is exactly that of the original LM, "improving training stability and final performance." In ablations on the smallest model (Flamingo-3B, 4 examples, development benchmarks), GATED XATTN-DENSE works better than **VANILLA XATTN** and a **GRAFTING** approach; without the zero-initialised gate the **overall** score falls by 4.2 points (from 70.7), and training becomes unstable.

The contrast: in BLIP, the cross-attention layers are trained together with the rest of the model; in Flamingo, they are new trainable layers inside a language model that stays frozen, and the gate lets them start without effect. Flamingo's other trainable bridge, the **Perceiver Resampler**, uses cross-attention as well: learned queries cross-attend to the visual features (the keys and values also include the learned queries themselves) and condense them into a fixed number of visual tokens.

## Common confusions
- **Cross-attention vs self-attention.** In the Transformer, same formula, different sources: self = Q,K,V from one sequence; cross = Q from one, K/V from another.
- **GATED XATTN-DENSE vs ordinary cross-attention ([Flamingo](../sources/src-flamingo-2022.md)).** What sets it apart is the **0-initialised `tanh` gate** (and the dense feed-forward), which makes the inserted layer start as an identity so the frozen LM is "kept intact at initialization" — *not* cross-attention per se, which the Transformer already used in 2017.
- **"Encoder–decoder attention" is cross-attention.** It is the [Transformer](../sources/src-transformer-2017.md) paper's name for the case in which a decoder reads the encoder's output.
- **Cross-attention is not unique to multimodality.** The Transformer's own use of it is text→text (the decoder reading the encoder output), and the earlier [Bahdanau](../sources/src-bahdanau-attention-2014.md) instance is text→text too; the multimodal uses (BLIP, Flamingo) are the same mechanism applied across modalities.

## Connections

- [src-bahdanau-attention-2014](../sources/src-bahdanau-attention-2014.md) (grounded-in) Bahdanau attention: The paper describes a case in which one sequence reads from another: while writing a translation, the decoder scores the encoded words of the source sentence and forms a weighted sum of them.
- [src-blip-2022](../sources/src-blip-2022.md) (grounded-in) BLIP: The paper shows cross-attention as a built-in part of a model for images and text: an extra layer in each block of the text encoder brings in the visual information, and the text decoder shares these layers.
- [src-flamingo-2022](../sources/src-flamingo-2022.md) (grounded-in) Flamingo: The paper shows how cross-attention can be added to a finished language model: new layers let the text consult the image, and a gate that starts at zero leaves the model's output unchanged when training begins.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper describes the mechanism as encoder-decoder attention: the queries come from the decoder, which generates the output, and the keys and values from the encoder, so that every output position can consult the whole input.
- [attention](attention.md) (kind-of) Attention: Cross-attention is one form of attention. The general mechanism averages information according to how well it matches a query; in cross-attention, the query comes from one sequence and the information from another.
- [softmax](softmax.md) (includes) Softmax: In standard cross-attention, softmax turns a query’s matches with entries in another sequence into positive weights that add up to one.
- [self-attention](self-attention.md) (contrasts-with) Self-attention: Both can use the same weighting calculation. Cross-attention draws information from another sequence, while self-attention draws it from the same sequence as the query.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Models of images and language differ in how they join the two. Cross-attention is one of the possible bridges; others place images and texts in one shared space or translate image features for the language model.
- [vision-language-pretraining](vision-language-pretraining.md) (related) Vision-language pretraining: Vision-language pretraining teaches a model from pairs of images and texts. Cross-attention is one way to bring the image into the text part of such a model; other designs only compare the two.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **The term "cross-attention" itself.** None of the four `sources:` pages documents when or by whom "cross-attention" became the standard name; the [Transformer](../sources/src-transformer-2017.md) paper says "encoder–decoder attention." Who coined the term is **not answerable** from these sources.
- **No standalone formal definition.** Each page defines the mechanism within its own architecture; a general boxed definition of cross-attention is not grounded by a dedicated source.
- **Cross-attention in other architectures** is not treated here. The four `sources:` pages do not describe the conditioning mechanism in [latent diffusion](../sources/src-stable-diffusion-2022.md), and the Flamingo page mentions the learned queries of DETR and the Perceiver only briefly.
- **Several heads.** In the [Transformer](../sources/src-transformer-2017.md), this step is multi-head attention. The BLIP and Flamingo pages do not say how many heads their cross-attention layers have.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[cross-attention]]` forward-reference from [BLIP](../sources/src-blip-2022.md), [Flamingo](../sources/src-flamingo-2022.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). Synthesised from three `ai-verified` source pages via grounding extraction + the five-question mantra; the scaled-dot-product formula matches [the Transformer](../sources/src-transformer-2017.md) page's notation. Terminology gap (Transformer says "encoder–decoder attention", not "cross-attention"; coinage unknown) declared in *Open questions*. Verbatim blockquotes omitted (paraphrase + `wikilink`) to eliminate byte-match risk on a fresh draft. Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `335871f878a5`) + Gate-3 teaching/coherence **passed** (gate3-id `a1dde7e14977`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-cross-attention-nonsource-audit.md`.

</details>

