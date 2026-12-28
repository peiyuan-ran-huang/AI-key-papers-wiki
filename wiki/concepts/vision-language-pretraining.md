---
title: "Vision-language pretraining (VLP)"
type: concept
tags: [vision-language-pretraining, VLP, VLM, multimodal, pretraining, contrastive, generative]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [radford2021clip, li2022blip, alayrac2022flamingo, liu2023llava]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Vision-language pretraining (VLP)

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. It is the **conceptual / paradigm** page — *what VLP is, shown on four papers* — and is deliberately **complementary** to the [VLM design comparison](../comparisons/vision-language-model-designs.md) page, which is the side-by-side *design taxonomy*. Some things that the four source pages do not cover, or only touch on, are listed in *Open questions*.

## TL;DR
Vision-language pretraining is **pre-training on large-scale image–text pairs to improve downstream vision-language tasks** (the definition in the glossary of this wiki's [BLIP](../sources/src-blip-2022.md) page). The starting idea, as CLIP puts it to use, is that text can serve as a scalable training signal for vision that is not tied to a fixed list of categories. The four source pages show three design families of it — dual-encoder contrastive ([CLIP](../sources/src-clip-2021.md)), a jointly-trained unified mixture ([BLIP](../sources/src-blip-2022.md)), and a frozen-encoder bridge to a pretrained LLM ([Flamingo](../sources/src-flamingo-2022.md), [LLaVA](../sources/src-llava-2023.md)) — and a recurring split over *data strategy* (scale vs clean vs interleave vs synthesise) and *objective* (contrastive vs generative).

## 🎓 For the newcomer
- **Intuition.** Classic vision models are trained to predict one of a *fixed* list of categories (e.g. ImageNet's 1000 classes). Vision-language pretraining instead trains on huge collections of **images paired with their text** (captions, alt-text), so the supervisory signal is open-ended language rather than a closed label set. A model pretrained this way learns to *connect* pixels and words, and, depending on its design, can then be used for tasks such as classifying images by *describing* the classes in words, retrieving images from text, captioning, answering questions, even chatting about an image. The four papers differ in *how* to build such a model and *where to get the data*.
- **Prerequisites.** [contrastive-learning](contrastive-learning.md) (CLIP's objective); [cross-attention](cross-attention.md) (the bridge in BLIP and Flamingo); [in-context-learning](in-context-learning.md) / [instruction-tuning](instruction-tuning.md) (Flamingo's and LLaVA's adaptation routes); [embedding-space](embedding-space.md) (the shared image–text space).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Using captions instead of fixed labels is like **phenotyping from free-text clinical notes instead of from rigid ICD codes**: the free text is not limited to a closed code set, so a model can be asked about things that the codes never covered; but it is also noisier, and the answers may be poor. And a VLP "foundation" pretrained once on web-scale image–text and then transferred to many specific tasks is structurally like **building a richly-characterised reference resource (a biobank) once and reusing it across many downstream studies**. (Analogy only: there is no estimand or coding system here — it is a structural parallel about *open-ended supervision* and *reuse*, not a claim about clinical data.)
- **Why it matters.** The four papers show how a model can learn from images and text together, and how trained parts can be reused: [LLaVA](../sources/src-llava-2023.md) takes over CLIP's own image encoder, while [Flamingo](../sources/src-flamingo-2022.md) uses a different one, trained with CLIP's contrastive loss. Which design suits a given health task is an open question (see the [VLM design comparison](../comparisons/vision-language-model-designs.md)).

## What VLP is — and a label-vs-paradigm caveat
Of the four source pages, only that of [BLIP](../sources/src-blip-2022.md) uses the term "vision-language pre-training" (VLP); the paper itself speaks, for example, of a loss "widely-used for VLP". The pages of the other three show the paradigm **without that label**: [CLIP](../sources/src-clip-2021.md) calls itself *contrastive language-image pre-training*; [Flamingo](../sources/src-flamingo-2022.md) calls itself a *Visual Language Model (VLM)*; [LLaVA](../sources/src-llava-2023.md) is a *large multimodal model (LMM)*. So "VLP" is best read as the **paradigm** (pre-train at the vision-language intersection), and "VLM"/"LMM" as the **models** that result. The concept page uses VLP for the paradigm throughout.

## The conceptual throughline (complementary to the design comparison)
The four papers give different answers to *how to connect vision and language*:

1. **The starting idea.** Text can train an image model without a fixed list of categories (the premise [CLIP](../sources/src-clip-2021.md) acts on).
2. **Scale the web (CLIP, 2021).** Earlier work had already learned from images paired with text, on far smaller collections. CLIP, a simplified version of ConVIRT, contrastively pretrains on **400M** noisy web (image, text) pairs; without further training it did better than a supervised baseline (a linear classifier on the features of a ResNet-50) on 16 of 27 data sets; it was weak on specialised, complex or abstract tasks, such as satellite images or counting. But CLIP only **scores** image–text compatibility — it cannot generate language.
3. **The generation question.** How to move from *matching/scoring* to *producing* language about images? Models that write text about images existed already, but by BLIP's account they had not been used successfully for finding images by text and texts by image. Two of the papers here, both of 2022, take up generation in different ways.
4. **Unify one model (BLIP, 2022).** Train one **mixture of encoder-decoder (MED)** that both understands and generates, with three joint objectives — and **clean the data**: BLIP argues noisy web text is suboptimal and introduces **CapFilt** (a captioner generates synthetic captions, a filter removes noisy ones).
5. **Bridge pretrained giants (Flamingo, 2022; LLaVA, 2023).** Reuse a frozen pretrained vision encoder and a pretrained large language model, and connect them with new layers (Flamingo keeps the LM frozen; LLaVA fine-tunes it in a second stage) — Flamingo via a Perceiver Resampler and gated [cross-attention](cross-attention.md) trained on **interleaved** web data and on paired data, adapting by [few-shot prompting](in-context-learning.md); LLaVA via a single linear projection, first trained alone on image-text pairs, followed by [instruction tuning](instruction-tuning.md) on GPT-4-**synthesised** data.

(For the side-by-side architecture/objective/data table, see the [VLM design comparison](../comparisons/vision-language-model-designs.md) — this page is the paradigm narrative, that page is the taxonomy.)

## The objective spectrum
In these four papers the training goals run from purely contrastive to purely generative:
- **Contrastive only** — [CLIP](../sources/src-clip-2021.md): a symmetric image–text contrastive objective ([contrastive-learning](contrastive-learning.md)).
- **Three objectives jointly** — [BLIP](../sources/src-blip-2022.md): image–text contrastive (ITC) and image–text matching (ITM), both for understanding, + language modeling (LM, generation).
- **Generative only** — [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md): an autoregressive next-text-token objective conditioned on the visual input. Their image encoders had been trained contrastively beforehand.

## The data-strategy split
The four papers also differ in *where the training data comes from*:
- **Scale (CLIP)** — 400M noisy web (image, text) pairs.
- **Clean (BLIP)** — CapFilt bootstraps a noisy web corpus with a learned captioner + filter, both first tuned on the human-annotated pairs of COCO.
- **Interleave (Flamingo)** — image-and-text *interleaved* web pages (M3W, ~43M pages) plus images and short videos paired with text. In a test with the smallest model (3B, 4 examples), leaving out the interleaved pages lowered an overall score over five development benchmarks from 70.7 to 53.4; leaving out the image-text pairs lowered it to 60.9.
- **Synthesise (LLaVA)** — 158K instruction-following examples generated by a language-only GPT-4 from COCO captions + bounding boxes. They serve the second stage of the chat model; before it, the connecting layer alone is trained on 595K image-text pairs filtered from the data set CC3M.

## Understanding vs generation — a split in capability
A clear divide between these four models is whether a model can *generate* language or only *score* it:
- [CLIP](../sources/src-clip-2021.md) **cannot generate** — it is limited to choosing among the concepts in a given zero-shot classifier. [Flamingo](../sources/src-flamingo-2022.md) makes the same point about contrastive models generally: they crucially lack the ability to generate language.
- [BLIP](../sources/src-blip-2022.md) **unifies** understanding and generation in one model (its decoder mode writes captions).
- [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md) **generate** free-form text (few-shot answers; chat).

To write captions or free answers, a model needs a part that produces text: a decoder in BLIP, a pretrained language model in Flamingo and LLaVA.

## Common confusions
- **VLP vs training on fixed labels.** VLP uses *text* as the supervisory signal (open-ended) rather than a *fixed label set* — the limitation [CLIP](../sources/src-clip-2021.md) sets out to escape. A model can also learn from images alone without labels (*general background*; see [contrastive-learning](contrastive-learning.md)).
- **VLP (the paradigm) vs a VLM/LMM (a model).** VLP is the pre-training recipe; "VLM" (Flamingo) and "LMM" (LLaVA) are names for kinds of models.
- **Contrastive vs generative VLP.** Contrastive objectives ([CLIP](../sources/src-clip-2021.md)) align embeddings (suited to retrieval and classification, no generation); generative objectives produce text. [BLIP](../sources/src-blip-2022.md) does both at once.
- **CLIP scores given texts and does not write its own.** The authors first tried to predict captions and changed to matching because it was more efficient. The paper names the missing generation as a limitation.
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

## Open questions (gaps — not covered, or only touched on, in the four `sources:`)
- **Earlier models are not explained.** VD-ViLBERT, LXMERT, UNITER and OSCAR are mentioned in passing or in result tables of the BLIP page. **ALBEF** appears there also as the work whose image-text contrastive loss BLIP follows and from which it takes its way of choosing hard negatives.
- **BLIP-2's Q-Former** is only mentioned: [LLaVA](../sources/src-llava-2023.md) names it as a more sophisticated bridge, and the BLIP page says in one clause that BLIP-2, the successor of BLIP, uses it to join frozen image encoders to frozen language models.
- **ALIGN and SimVLM** are named but not explained: ALIGN as a baseline, as an example of a contrastive model and as training data of Flamingo; SimVLM as a baseline and as an example of an encoder-decoder.
- **The earlier history** of training vision with language (Mori 1999; Joulin 2016; Visual N-Grams; VirTex; ICMLM; ConVIRT) is only sketched by CLIP's background.
- **Learning from video and text**, and **how results grow with size**, are only touched on in the four pages. For uses in medicine see [medical-imaging-ai](medical-imaging-ai.md).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[vision-language-pretraining]]` forward-reference from [BLIP](../sources/src-blip-2022.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). The **paradigm/concept** counterpart to the design-comparison page (taxonomy): defines VLP (BLIP's own definition), the label-vs-paradigm asymmetry (only BLIP labels it "VLP"), the CLIP→BLIP/Flamingo→LLaVA throughline, the objective spectrum, and the scale/clean/interleave/synthesise data split. Synthesised from four `ai-verified` source pages via grounding extraction + the five-question mantra; pre-2021 VLP history + BLIP-2/CoCa/ALIGN gaps declared. Verbatim blockquotes omitted (paraphrase + `wikilink`). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — fixed the round-1 needs-fix findings, then promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path. Round-2 independent re-audit: source-grounding **passed** (grounding-id `07b461d3a69c`) + Gate-3 teaching/coherence **passed** (gate3-id `e2426467902d`); cross-model **inherited as `provenance-chain`**. Report (both rounds): `_meta/audit-reports/2026-06-25-vision-language-pretraining-nonsource-audit.md`.

</details>

