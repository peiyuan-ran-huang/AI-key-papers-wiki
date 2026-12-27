---
title: "Vision-language pretraining (VLP)"
type: concept
tags: [vision-language-pretraining, VLP, VLM, multimodal, pretraining, contrastive, generative]
created: 2026-06-23
last_updated: 2026-12-24
status: cross-verified
sources: [radford2021clip, li2022blip, alayrac2022flamingo, liu2023llava]
audit_scope: facts-and-teaching
audited_on: 2026-07-22
audited_by: paper-audit-v0.10.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-22
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. It passed its last audit on 2026-07-22, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Vision-language pretraining (VLP)

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. It is the **conceptual / paradigm** page — *what VLP is and how the field's understanding evolved* — and is deliberately **complementary** to the [VLM design comparison](../comparisons/vision-language-model-designs.md) page, which is the side-by-side *design taxonomy*. Where the broader VLP literature (pre-2021 models, BLIP-2, etc.) is not grounded by a vault page, that gap is **declared** in *Open questions*.

## TL;DR
Vision-language pretraining is, in [BLIP](../sources/src-blip-2022.md)'s own words, **pre-training on large-scale image–text pairs to improve downstream vision-language tasks**. The core insight is that *natural language is a richer, more scalable supervisory signal for vision than fixed category labels*. The vault grounds three design families of it — dual-encoder contrastive ([CLIP](../sources/src-clip-2021.md)), a jointly-trained unified mixture ([BLIP](../sources/src-blip-2022.md)), and a frozen-encoder bridge to a pretrained LLM ([Flamingo](../sources/src-flamingo-2022.md), [LLaVA](../sources/src-llava-2023.md)) — and a recurring split over *data strategy* (scale vs clean vs interleave vs synthesise) and *objective* (contrastive vs generative).

## 🎓 For the newcomer
- **Intuition.** Classic vision models are trained to predict one of a *fixed* list of categories (e.g. ImageNet's 1000 classes). Vision-language pretraining instead trains on huge collections of **images paired with their text** (captions, alt-text), so the supervisory signal is open-ended language rather than a closed label set. A model pretrained this way learns to *connect* pixels and words, and can then transfer to many downstream tasks — classifying images by *describing* the classes in words, retrieving images from text, captioning, answering questions, even chatting about an image. The field then split over *how* to build such a model and *where to get the data*.
- **Prerequisites.** [contrastive-learning](contrastive-learning.md) (CLIP's objective); [cross-attention](cross-attention.md) (the bridge in BLIP and Flamingo); [in-context-learning](in-context-learning.md) / [instruction-tuning](instruction-tuning.md) (Flamingo's and LLaVA's adaptation routes); [embedding-space](embedding-space.md) (the shared image–text space).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Using captions instead of fixed labels is like **phenotyping from free-text clinical notes instead of from rigid ICD codes**: the free text carries far more, and more flexible, information than a closed code set, so a model supervised by it generalises to questions the fixed coding never anticipated. And a VLP "foundation" pretrained once on web-scale image–text and then transferred to many specific tasks is structurally like **building a richly-characterised reference resource (a biobank) once and reusing it across many downstream studies**. (Analogy only: there is no estimand or coding system here — it is a structural parallel about *richer supervision* and *reuse*, not a claim about clinical data.)
- **Why it matters.** VLP is the foundation of modern multimodal AI — the four papers here are its backbone, and their components recur downstream (a frozen, contrastively-pretrained vision encoder underpins both [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md)). For the owner's `health-bio` bridge, the **frozen-encoder + small-trainable-bridge** pattern is the most directly transferable: reuse a frozen, validated imaging or text foundation model and fit only a light connector.

## What VLP is — and a label-vs-paradigm caveat
Only [BLIP](../sources/src-blip-2022.md) uses the term "vision-language pre-training" (VLP) explicitly — its title is *Bootstrapping Language-Image Pre-training*, and its glossary defines VLP as *pre-training on large-scale image-text pairs to improve downstream vision-language tasks*. The other three exhibit the paradigm **without that label**: [CLIP](../sources/src-clip-2021.md) calls itself *contrastive language-image pre-training*; [Flamingo](../sources/src-flamingo-2022.md) calls itself a *Visual Language Model (VLM)*; [LLaVA](../sources/src-llava-2023.md) is a *large multimodal model (LMM)*. So "VLP" is best read as the **paradigm** (pre-train at the vision-language intersection), and "VLM"/"LMM" as the **models** that result. The concept page uses VLP for the paradigm throughout.

## The conceptual throughline (complementary to the design comparison)
The four papers trace an evolving answer to *how to connect vision and language*:

1. **The insight.** Natural language is a richer, more scalable supervisory signal for vision than a fixed label set (the premise [CLIP](../sources/src-clip-2021.md) acts on).
2. **Scale the web (CLIP, 2021).** Earlier work had already learned from images paired with text, on far smaller collections. CLIP, a simplified version of ConVIRT, contrastively pretrains on **400M** noisy web (image, text) pairs; the result transfers zero-shot to most tasks and is competitive with supervised baselines. But CLIP only **scores** image–text compatibility — it cannot generate language.
3. **The generation question.** How to move from *matching/scoring* to *producing* language about images? Two answers arrived almost simultaneously in 2022.
4. **Unify one model (BLIP, 2022).** Train one **mixture of encoder-decoder (MED)** that both understands and generates, with three joint objectives — and **clean the data**: BLIP argues noisy web text is suboptimal and introduces **CapFilt** (a captioner generates synthetic captions, a filter removes noisy ones).
5. **Bridge pretrained giants (Flamingo, 2022; LLaVA, 2023).** Reuse a frozen pretrained vision encoder and a pretrained large language model, learning only a small connector (Flamingo keeps the LM frozen; LLaVA fine-tunes it in a second stage) — Flamingo via gated [cross-attention](cross-attention.md) trained on **interleaved** web data, adapting by [few-shot prompting](in-context-learning.md); LLaVA via a single linear projection, adapting by [instruction tuning](instruction-tuning.md) on GPT-4-**synthesised** data.

(For the side-by-side architecture/objective/data table, see the [VLM design comparison](../comparisons/vision-language-model-designs.md) — this page is the paradigm narrative, that page is the taxonomy.)

## The objective spectrum
VLP objectives run from purely contrastive to purely generative:
- **Contrastive only** — [CLIP](../sources/src-clip-2021.md): a symmetric image–text contrastive objective ([contrastive-learning](contrastive-learning.md)).
- **Three objectives jointly** — [BLIP](../sources/src-blip-2022.md): image–text contrastive (ITC) + image–text matching (ITM, understanding) + language modeling (LM, generation).
- **Generative only** — [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md): an autoregressive next-text-token objective conditioned on the visual input.

## The data-strategy split
A recurring theme is that *where the training data comes from* is as much a contribution as the architecture:
- **Scale (CLIP)** — 400M noisy web (image, text) pairs.
- **Clean (BLIP)** — CapFilt bootstraps a noisy corpus with a learned captioner + filter.
- **Interleave (Flamingo)** — image-and-text *interleaved* web pages (M3W, ~43M pages) plus paired data; ablations show the interleaved data is essential (removing it drops performance by >17%).
- **Synthesise (LLaVA)** — 158K instruction-following examples generated by a language-only GPT-4 from COCO captions + bounding boxes.

## Understanding vs generation — the defining capability split
The single sharpest conceptual divide in VLP is whether a model can *generate* language or only *score* it:
- [CLIP](../sources/src-clip-2021.md) **cannot generate** — it is limited to choosing among the concepts in a given zero-shot classifier. [Flamingo](../sources/src-flamingo-2022.md) makes the same point about contrastive models generally: they crucially lack the ability to generate language.
- [BLIP](../sources/src-blip-2022.md) **unifies** understanding and generation in one model (its decoder mode writes captions/answers).
- [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md) **generate** free-form text (few-shot answers; chat).

This is why adding a decoder (BLIP) or a pretrained-LM bridge (Flamingo, LLaVA) is what unlocks captioning, open-ended VQA, and dialogue.

## Common confusions
- **VLP vs unimodal pretraining.** VLP uses *text* as the supervisory signal (open-ended) rather than a *fixed label set* — the limitation [CLIP](../sources/src-clip-2021.md) explicitly sets out to escape.
- **VLP (the paradigm) vs a VLM/LMM (a model).** VLP is the pre-training recipe; "VLM" (Flamingo) and "LMM" (LLaVA) are specific trained models. Only BLIP labels the paradigm "VLP."
- **Contrastive vs generative VLP.** Contrastive objectives ([CLIP](../sources/src-clip-2021.md)) align embeddings (great for retrieval/classification, no generation); generative objectives produce text. [BLIP](../sources/src-blip-2022.md) does both at once.
- **CLIP "cannot generate" follows from its training goal** — the authors first tried to predict captions and changed to matching because it was more efficient. The paper names the missing generation as a limitation. It also reports strong zero-shot transfer and more robustness under distribution shift, and links the robustness only tentatively to the small amount of training data specific to one distribution.
- **"Frozen" ≠ "untrained"** — Flamingo/LLaVA's frozen vision (and, for Flamingo, language) components are *pretrained*, then held fixed while the bridge (and, for LLaVA, the LLM in Stage 2) is trained.

## Connections

- [src-blip-2022](../sources/src-blip-2022.md) (grounded-in) BLIP: The paper defines vision-language pretraining as training on many image-text pairs to improve later tasks. It adds a model that both understands and writes text, and a method that writes new captions for web images and removes poor ones.
- [src-clip-2021](../sources/src-clip-2021.md) (grounded-in) CLIP: CLIP is the source for learning by matching: an image encoder and a text encoder learn from a very large set of image-text pairs which belong together. New tasks can then be described in words, without training for each data set.
- [src-flamingo-2022](../sources/src-flamingo-2022.md) (grounded-in) Flamingo: Flamingo adds layers that let a frozen language model draw on information from images. The resulting model can handle a new vision task from a few examples without further tuning for that task.
- [src-llava-2023](../sources/src-llava-2023.md) (grounded-in) LLaVA: The paper shows a simple bridge: a linear layer passes image features on to a language model. This layer and the language model are then trained further on instructions about images that were generated with GPT-4.
- [contrastive-learning](contrastive-learning.md) (related) Contrastive learning: Contrastive learning is one of the training goals used here: images and texts that belong together are pulled close, others are pushed apart. This lets a model match the two, but does not teach it to write text.
- [cross-attention](cross-attention.md) (related) Cross-attention: Cross-attention is one way to join the two sides: while the model works on the text, it can look up those parts of the image that matter. BLIP and Flamingo bring images into the text this way.
- [in-context-learning](in-context-learning.md) (related) In-context learning: In-context learning is one way to put such a pretrained model to work: Flamingo takes on a new task after seeing a few examples of images and texts in its input, and none of its weights change.
- [instruction-tuning](instruction-tuning.md) (related) Instruction tuning: Instruction tuning can follow the pretraining: a model that links images and text is trained further on examples of instructions and answers, as LLaVA is, so that it responds to requests about an image.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Set side by side, CLIP, BLIP, Flamingo and LLaVA show the main ways of building a model by this kind of pretraining, and what each design can do: only match images with texts, or also write.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **Pre-CLIP / pre-2021 VLP is not grounded.** VD-ViLBERT, LXMERT, UNITER and OSCAR are mentioned in passing or in result tables. **ALBEF** is one of the two works that BLIP grew out of (the other is BERT), and the BLIP page says what was taken from it. **None of the five has a vault page**, and the MLM-based region-feature VLP paradigm they represent is not described.
- **BLIP-2's Q-Former** — named by [LLaVA](../sources/src-llava-2023.md) as a more sophisticated bridge and by the BLIP page as the successor of BLIP — is **not in the vault**; it is a further design that the [design comparison](../comparisons/vision-language-model-designs.md) flags as a future addition.
- **ALIGN and SimVLM** appear only as comparison baselines (no vault pages); **CoCa** is a further post-2021 VLP model not covered by these four sources (no vault page).
- **The deep pre-2021 history** of "language to supervise vision" (Mori 1999; Joulin 2016; Visual N-Grams; VirTex; ICMLM; ConVIRT) is only sketched by CLIP's background.
- **Video-language pretraining**, **VLP scaling laws**, and **health/biomedical VLP** are not grounded here (the `health-bio` batch is the planned bridge).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[vision-language-pretraining]]` forward-reference from [BLIP](../sources/src-blip-2022.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). The **paradigm/concept** counterpart to the design-comparison page (taxonomy): defines VLP (BLIP's own definition), the label-vs-paradigm asymmetry (only BLIP labels it "VLP"), the CLIP→BLIP/Flamingo→LLaVA throughline, the objective spectrum, and the scale/clean/interleave/synthesise data split. Synthesised from four `ai-verified` source pages via grounding extraction + the five-question mantra; pre-2021 VLP history + BLIP-2/CoCa/ALIGN gaps declared. Verbatim blockquotes omitted (paraphrase + `wikilink`). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — fixed the round-1 needs-fix findings, then promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path. Round-2 independent re-audit: source-grounding **passed** (grounding-id `07b461d3a69c`) + Gate-3 teaching/coherence **passed** (gate3-id `e2426467902d`); cross-model **inherited as `provenance-chain`**. Report (both rounds): `_meta/audit-reports/2026-06-25-vision-language-pretraining-nonsource-audit.md`.

</details>

