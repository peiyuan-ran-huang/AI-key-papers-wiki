---
title: "Vision-language model designs: dual-encoder vs jointly-trained mixture vs frozen-LLM bridge"
type: comparison
tags: [multimodal, vision-language, VLP, VLM, LMM, CLIP, BLIP, Flamingo, LLaVA, contrastive, cross-attention, instruction-tuning]
created: 2026-06-23
last_updated: 2026-09-23
status: cross-verified
sources: [radford2021clip, li2022blip, alayrac2022flamingo, liu2023llava]
compares: [src-clip-2021, src-blip-2022, src-flamingo-2022, src-llava-2023]
audit_scope: facts-and-teaching
audited_on: 2026-09-23
audited_by: paper-audit-v0.13.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-09-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-23, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Vision-language model designs: dual-encoder vs jointly-trained mixture vs frozen-LLM bridge

> **Status: `cross-verified`.** This is the vault's first `type: comparison` page. It cleared the non-source audit path (source-grounding gate + Gate 3) to reach `cross-verified`. Every claim here is drawn from the four `cross-verified` source pages it `compares:` — it adds no facts beyond them. Numbers and quotes live on those pages; this page is the *map between* them.

## TL;DR
Between 2021 and 2023, the field converged on connecting vision and language, but split on *how*. **[CLIP](../sources/src-clip-2021.md)** (2021) puts an image encoder and a text encoder into one shared embedding space and only **scores** how well an image and a caption match — superb for classification and retrieval, but it cannot write a sentence. **[BLIP](../sources/src-blip-2022.md)** (2022) trains **one** model end-to-end that can encode *and* decode, so it both understands and generates. **[Flamingo](../sources/src-flamingo-2022.md)** (2022) and **[LLaVA](../sources/src-llava-2023.md)** (2023) take a different route: reuse a big pretrained vision model and a big pretrained language model, keep the expensive parts **frozen**, and learn only a small **bridge** between them — Flamingo via gated cross-attention plus few-shot prompting (both giants stay frozen), LLaVA via a single linear projection plus instruction fine-tuning (which unfreezes the language model in its second stage). The throughline is that CLIP-style web-scale image–text alignment came first, and the later designs are three answers to the question "now how do we get from *matching* to *generating and following instructions*?"

## 🎓 For the newcomer

- **Intuition.** The core problem is connecting two very different things — pixels and words — into one model. There are three broad strategies, and this page is a map of them.
  1. **Two separate towers, one shared space (CLIP).** Train one network to turn images into vectors and another to turn text into vectors, so that an image and its true caption land at nearby points. You can then *compare* any image to any text by distance. This is powerful for "which of these labels fits this picture?" but the model has no machinery to *produce* language — it can only pick among texts you give it.
  2. **One model that both reads and writes (BLIP).** Build a single model whose text side can run in an "encoder" mode (good for matching/understanding) *or* a "decoder" mode (good for writing captions), sharing most of its weights, and train the whole thing at once. Now one model covers both understanding tasks (retrieval, question-answering) and generation tasks (captioning).
  3. **Freeze two giants, learn a small bridge (Flamingo, LLaVA).** Pretraining a huge vision model and a huge language model is enormously expensive, and each already "knows" a great deal. Start by freezing the pretrained components and training a connector that lets the language model "see"; Flamingo keeps both backbones frozen, while LLaVA later updates its language model too. Flamingo's connector is a set of **gated cross-attention** layers slipped inside the frozen language model; LLaVA's connector is a single **linear projection** that turns image features into a few "tokens" the language model reads. (Flamingo keeps both giants frozen throughout; LLaVA freezes both only while it aligns the projection, then *unfreezes the language model* to fine-tune it on instruction data — see the table.) The pay-off is a fluent language model that can now talk about images.
- **An analogy grounded in the owner's field** (it *illuminates*, it is **not** an identity): think of the three designs as three ways to combine two **already-validated instruments** — say a validated imaging-biomarker pipeline and a validated text-based risk tool.
  - *Dual-encoder (CLIP)* ≈ harmonising both instruments onto **one common measurement scale** so their outputs become directly comparable — you can now ask "how close is this image to this description?", but the scale itself does not generate new readings.
  - *Jointly-trained mixture (BLIP)* ≈ **re-fitting one integrated model** that does several analyses at once, sharing structure across them — more capable and unified, but you paid to train the whole thing.
  - *Frozen-LLM bridge (Flamingo / LLaVA)* ≈ reusing two validated instruments largely **as-is** and fitting only a small **linking/calibration model** between them, spending your limited degrees of freedom mostly on the connection (LLaVA later also refines the language instrument itself). (This is exactly the analogy the [Flamingo](../sources/src-flamingo-2022.md) and [LLaVA](../sources/src-llava-2023.md) pages use for their own bridges.)
- **Why this comparison matters.** These four papers are the spine of how modern multimodal AI was built, and they recur as components: a frozen, contrastively-pretrained vision encoder underpins both Flamingo and LLaVA — LLaVA reuses CLIP's *actual* ViT-L/14 image tower, while Flamingo uses an NFNet trained with CLIP's contrastive loss (a CLIP-*style* encoder, not CLIP's own model). Seeing them side by side makes clear that "vision-language model" is not one thing — the design choice (shared space vs unified model vs frozen-bridge; contrastive vs generative; prompt vs fine-tune) determines what each can and cannot do.

## The comparison at a glance

All cells are grounded in the four `compares:` pages; see each source page for the verbatim numbers.

| Dimension | [CLIP](../sources/src-clip-2021.md) (2021) | [BLIP](../sources/src-blip-2022.md) (2022) | [Flamingo](../sources/src-flamingo-2022.md) (2022) | [LLaVA](../sources/src-llava-2023.md) (2023) |
|---|---|---|---|---|
| **Design family** | Dual-encoder, contrastive | Jointly-trained unified mixture (MED) | Frozen-LLM bridge (gated cross-attention) | Frozen-LLM bridge (linear projection + instruction tuning) |
| **Vision side** | Image encoder — ResNet *or* ViT, trained from scratch | ViT, initialised from ImageNet-pretrained ViT | **Frozen** NFNet-F6 (435M), contrastively pretrained with the CLIP loss | **Frozen** CLIP ViT-L/14 |
| **Language side** | A Transformer text encoder (63M params at base scale; width scales up with the vision encoder), trained from scratch | A BERT-based text transformer (3 modes), initialised from BERT₍base₎ | **Frozen** Chinchilla LM (1.4B / 7B / 70B) | Vicuna LLM (frozen in Stage 1; **un**frozen in Stage 2) |
| **Cross-modal bridge** | A **shared embedding space** (cosine similarity) | **Cross-attention** layers inside the image-grounded modes of one model | **Perceiver Resampler** (→ 64 visual tokens) + **GATED XATTN-DENSE** gated cross-attention inserted into the frozen LM | A **single trainable linear projection** W |
| **Training objective(s)** | Image-text contrastive (symmetric cross-entropy over similarity) | Three jointly: contrastive (ITC) + matching (ITM) + language-modeling (LM) | One generative objective: autoregressive next-text-token, conditioned on the visual input | Autoregressive next-token over the assistant's answer (instruction tuning) |
| **What's trained vs frozen** | Both encoders trained from scratch; nothing frozen | The whole MED trained end-to-end (encoders initialised, not frozen) | Vision **and** LM frozen; only the Resampler + gated cross-attention trained | Vision frozen throughout; Stage 1 trains only W; Stage 2 trains W + LLM |
| **Can it generate text?** | **No** — it scores image–text compatibility, "limited to choosing from only those concepts in a given zero-shot classifier" | **Yes** — the image-grounded text *decoder* (LM mode) writes captions/answers | **Yes** — generates free-form text | **Yes** — generates chat responses |
| **Adapt to a new task by** | Zero-shot text-prompt classifier synthesis, or a linear probe (no per-task training for zero-shot) | Task-specific **fine-tuning** (retrieval / captioning / VQA each finetuned) | **Few-shot in-context prompting** — no weight updates | **Instruction fine-tuning** (weight updates), then chat |
| **Data strategy** | **Scale**: 400M noisy web (image, text) pairs (WIT) | **Clean the data**: CapFilt bootstraps a noisy web corpus with a captioner + a filter | Web-scraped **interleaved** image/video-text (M3W ~43M pages) + paired data | **Synthesise** data: 158K instruction examples written by a language-only GPT-4 from COCO captions + boxes |
| **Headline strength** | Zero-shot classification, retrieval, and robustness to distribution shift | SOTA across retrieval **and** captioning **and** VQA (understanding + generation in one model) | Few-shot SOTA across 16 image/video tasks; beats fine-tuned SOTA on 6 of 16 with 32 examples | Multimodal chat / instruction-following; ScienceQA SOTA 92.53% (ensembled with GPT-4) |

## The three designs

### 1. Dual-encoder, contrastive — CLIP
[CLIP](../sources/src-clip-2021.md) trains an image encoder and a text encoder **jointly but separately** to predict which caption goes with which image across 400M web pairs, learning a shared multimodal embedding space where matching pairs sit close together. After pretraining, its text encoder acts as a *hypernetwork*: feed it the names of a dataset's classes ("a photo of a {label}.") and it synthesises a zero-shot classifier — no per-dataset training. This makes CLIP excellent at classification, retrieval, and — notably — **robustness to natural distribution shift**.

The defining limitation is the flip side of the design: because there is no decoder, CLIP **cannot generate language**. It can only *score* how well an image matches texts it is given; the page is explicit that it "is still limited to choosing from only those concepts in a given zero-shot classifier" and cannot caption. Everything that follows on this page is, in part, an answer to "how do we add generation?"

### 2. Jointly-trained unified mixture — BLIP
[BLIP](../sources/src-blip-2022.md) answers the generation question by building **one** model — the **Multimodal mixture of Encoder-Decoder (MED)** — whose text transformer can run as a unimodal encoder (for contrastive alignment), an image-grounded text encoder (for matching), or an image-grounded text **decoder** (for writing captions). All three modes share parameters except the self-attention layers (where the bidirectional-vs-causal difference lives), and the model is pretrained end-to-end with all three objectives at once (ITC + ITM + LM). Because it has a decoder, one BLIP model transfers to **both** understanding tasks (retrieval, VQA) and generation tasks (captioning).

BLIP's second idea is about *data*, and it explicitly inverts CLIP's "scale the noisy web" thesis: it argues "the noisy web text is suboptimal" and introduces **CapFilt**, where the model cleans its own training data — a *captioner* writes fresh synthetic captions for web images and a decoupled *filter* discards captions (web or synthetic) that don't match the image. The cleaned corpus then trains a new model. So where CLIP differs from its predecessors mainly in scale, BLIP differs in *data quality* and *architectural unification*.

### 3. Frozen-LLM bridge — Flamingo and LLaVA
The third strategy reuses two expensive pretrained giants — a vision encoder and a large language model — keeping the costly vision encoder **frozen** and learning only a small connector so the language model can "see" (Flamingo keeps the LM frozen too; LLaVA fine-tunes the LM in a second stage). This is where a real language model (with all its reasoning and fluency) first enters the picture; both members reuse a frozen, contrastively-pretrained vision encoder — LLaVA literally uses CLIP's ViT-L/14, while Flamingo uses an NFNet trained with the CLIP loss (a CLIP-*style* encoder, not CLIP's own model) — but they bridge to the LM very differently.

- **[Flamingo](../sources/src-flamingo-2022.md) (gated cross-attention + few-shot prompting).** Flamingo freezes both an NFNet vision encoder and the Chinchilla LM, then learns two bridges: a **Perceiver Resampler** that compresses a variable image/video feature map into a fixed **64 visual tokens**, and **GATED XATTN-DENSE** — gated cross-attention layers inserted *between* the frozen LM's layers, where a learnable `tanh(α)` gate initialised to **0** makes each new layer start as a no-op (so the model begins exactly as the original LM and improves smoothly). Trained on **interleaved** image/video-text web pages, Flamingo adapts to new tasks by **few-shot in-context prompting** — putting a few (image, answer) examples in the prompt, with no weight updates — directly porting GPT-3's recipe to vision.
- **[LLaVA](../sources/src-llava-2023.md) (linear projection + instruction tuning).** LLaVA is deliberately minimalist: a **frozen CLIP ViT-L/14** feeds a **single trainable linear projection** that turns image features into tokens the **Vicuna** LLM reads. It is trained in two stages — Stage 1 trains only the projection (everything else frozen) to align features, then Stage 2 fine-tunes the projection **and** the LLM on **158K instruction-following examples generated by a language-only GPT-4** (from COCO captions + bounding boxes). LLaVA's paper explicitly names Flamingo's gated cross-attention (and BLIP-2's Q-Former) as the more sophisticated alternatives it deliberately forgoes.

The Flamingo↔LLaVA contrast is the sharpest within this family, and the two source pages cross-link it both ways: **bridge** (gated cross-attention vs one linear layer), **adaptation** (few-shot prompting with no updates vs instruction fine-tuning that updates weights), and **what stays frozen** (Flamingo keeps the LM frozen; LLaVA unfreezes it in Stage 2).

## How they differ on the axes that matter

- **Generate vs only score.** The single biggest divide. CLIP scores; BLIP, Flamingo, and LLaVA generate. Adding a decoder (BLIP) or using a pretrained LM (Flamingo, LLaVA) is what unlocks captioning, open-ended VQA, and chat.
- **Train-from-scratch/jointly vs freeze-and-bridge.** CLIP trains both towers from scratch; BLIP trains one unified model end-to-end (from initialised encoders); Flamingo keeps both backbones frozen and trains its bridge; LLaVA freezes its vision encoder, trains only the projection in Stage 1, and updates both projection and language model in Stage 2. For Flamingo, freezing reduces training cost and preserves pretrained knowledge — Flamingo's ablations show that *un*freezing the LM actually *hurts* (catastrophic forgetting) — at the cost, Flamingo notes, of classification lagging pure contrastive models.
- **Prompt vs fine-tune for a new task.** Flamingo adapts with **no weight updates** (in-context examples); CLIP's zero-shot mode also needs no per-task training (just a text prompt); BLIP and LLaVA **update weights** (task fine-tuning / instruction tuning). "Few-shot in-context learning" (Flamingo) and "instruction tuning" (LLaVA) are genuinely different mechanisms, easily conflated.
- **Data: scale vs clean vs interleave vs synthesise.** CLIP scales noisy web pairs; BLIP cleans them (CapFilt); Flamingo harvests **interleaved** image-text web pages (which its ablations show are essential to few-shot ability); LLaVA **synthesises** instruction data with a stronger model (GPT-4). The data strategy is as much a contribution as the architecture in BLIP and LLaVA.
- **Lineage.** CLIP predates the other three designs. BLIP contrasts its unified model and data cleaning with encoder-style, noisy-web-scaling systems such as CLIP; Flamingo and LLaVA both reuse a frozen, contrastively-pretrained vision encoder (LLaVA, CLIP's own ViT-L/14; Flamingo, a CLIP-loss-pretrained NFNet — *not* CLIP's model). BLIP (Jan 2022) and Flamingo (Apr 2022) are near-simultaneous **contemporaries**, not ancestor/descendant. LLaVA (2023) ports language-side **instruction tuning** into the multimodal space.

## When to use which (as a practical reading)

- **You need classification / retrieval / a similarity score, or zero-shot labels with no training** → the **CLIP** (dual-encoder) design. CLIP's vision tower is also the component you would *freeze and reuse* inside the frozen-bridge designs — LLaVA uses CLIP's ViT-L/14 directly, and Flamingo a CLIP-loss-trained encoder (BLIP, by contrast, uses an ImageNet-pretrained ViT).
- **You need one model that both understands and generates (retrieval + captioning + VQA) and can afford to pretrain it** → the **BLIP** (jointly-trained mixture) design, especially where data quality can be improved by filtering/synthesis.
- **You have strong pretrained vision and language models and want a capable generative VLM cheaply, adapting by prompting** → the **Flamingo** (frozen + gated cross-attention + few-shot) design, particularly for interleaved or video inputs.
- **You want an open, reproducible instruction-following visual chatbot** → the **LLaVA** (frozen encoder + linear projection + instruction tuning) design — the minimalist recipe that much later open multimodal-LLM work built on.

*(Beyond these four: the cited LLaVA source page describes [GPT-4V](../sources/src-gpt-4v-2023.md) as a closed-model, explored-only counterpart; it is contextual here, not an architectural cell in this four-paper comparison.)*

## Connections
- [CLIP](../sources/src-clip-2021.md) — the dual-encoder contrastive comparator; LLaVA reuses CLIP's frozen vision tower, while Flamingo freezes a separate NFNet trained with CLIP's contrastive loss. BLIP contrasts with CLIP's encoder-style approach and noisy-web scaling.
- [src-blip-2022](../sources/src-blip-2022.md) (contrasts-with) — the jointly-trained unified-mixture design; inverts CLIP's data thesis (clean, don't just scale).
- [src-flamingo-2022](../sources/src-flamingo-2022.md) (contrasts-with) — the frozen-LLM gated-cross-attention design with few-shot in-context adaptation.
- [src-llava-2023](../sources/src-llava-2023.md) (contrasts-with) — the frozen-LLM linear-projection design with instruction-tuning adaptation; the sharpest contrast is Flamingo vs LLaVA *within* the frozen-bridge family.
- [src-gpt-4v-2023](../sources/src-gpt-4v-2023.md) (contrasts-with) — the closed-model, explored-only counterpart described by the cited LLaVA page; contextual rather than a design cell here.
- [Transformer](../sources/src-transformer-2017.md) — Transformer architectures recur on the language side of these designs; CLIP also permits a ResNet vision tower, Flamingo uses an NFNet CNN vision encoder, and LLaVA uses a linear projection as its bridge.
- [contrastive-learning](../concepts/contrastive-learning.md), [cross-attention](../concepts/cross-attention.md), [in-context-learning](../concepts/in-context-learning.md), [instruction-tuning](../concepts/instruction-tuning.md), [vision-language-pretraining](../concepts/vision-language-pretraining.md) — related concept pages (now authored in `wiki/concepts/`).

## Common confusions
- **CLIP vs BLIP** (similar names, opposite data theses). CLIP = dual-encoder, contrastive only, no generation, *scale* the noisy web. BLIP = one mixture model with a decoder, three objectives, *clean* the web (CapFilt).
- **"Frozen-LLM bridge" is two different bridges.** Flamingo's bridge is gated cross-attention inserted into the LM; LLaVA's is a single linear projection. They also differ on adaptation (prompt vs fine-tune) and on whether the LM stays frozen (Flamingo yes; LLaVA unfreezes it in Stage 2).
- **Few-shot in-context prompting (Flamingo) ≠ instruction tuning (LLaVA).** The former places examples in the prompt with **no** weight updates; the latter **fine-tunes** on instruction data. Both differ again from CLIP's zero-shot text-prompt classifier synthesis.
- **"Frozen" ≠ "untrained."** Flamingo keeps its pretrained vision encoder and language model frozen while training the bridge. LLaVA keeps its vision encoder frozen; it trains the projection in Stage 1 and both projection and language model in Stage 2.
- **BLIP (2022) ≠ BLIP-2 (2023).** The Q-Former bridge LLaVA contrasts itself against is **BLIP-2's**, a successor not covered by the [BLIP](../sources/src-blip-2022.md) page.
- **Generation capability is not "better," it is different.** CLIP's lack of a decoder is by design; its natural-language-supervised training is what underpins its strong zero-shot transfer and robustness under distribution shift, and the generative designs trade that contrastive focus for open-ended output.

## Open Questions
- A fuller taxonomy could add a *fifth* axis — BLIP-2's Q-Former as a learned-query bridge intermediate between Flamingo's gated cross-attention and LLaVA's linear projection — once a BLIP-2 page is ingested.
- Owner-facing (health-research bridge): which design family transfers best to a particular health task remains an open question. The CLIP source page reports weak zero-shot results on specialised tasks including lymph-node tumour detection, while cautioning about that evaluation; the LLaVA source page flags hallucination risk in medical uses. A dedicated health-domain comparison should evaluate task-specific performance and validation before recommending a frozen-bridge recipe.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item F). The vault's first `type: comparison` page. Synthesises the encoder-only vs jointly-trained-mixture vs frozen-LLM-bridge taxonomy across four `ai-verified` source pages ([CLIP](../sources/src-clip-2021.md), [BLIP](../sources/src-blip-2022.md), [Flamingo](../sources/src-flamingo-2022.md), [LLaVA](../sources/src-llava-2023.md)), the taxonomy named in the BLIP page's own Open-Questions Owner-TODO ("encoder-only vs mixture vs frozen-LLM-bridge VLP designs"). No facts beyond those four pages; numbers/quotes are not duplicated here (they live on the source pages). Cannot reach `ai-verified` yet — the comparison-page audit path is deferred by the constitution (§7), so the page stays at `draft` (the designed state for a synthesised cross-page exploration). Adversarial per-paper grounding check (4 fresh-spawn Opus subagents, one per cited page) confirmed no misattribution before commit.
- 2026-06-25 — fixed the round-1 needs-fix findings, then promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path. Round-2 independent re-audit: source-grounding **passed** (grounding-id `8da1f0001815`) + Gate-3 teaching/coherence **passed** (gate3-id `0a1e71a69a27`); cross-model **inherited as `provenance-chain`**. Report (both rounds): `_meta/audit-reports/2026-06-25-vision-language-model-designs-nonsource-audit.md`.

</details>

