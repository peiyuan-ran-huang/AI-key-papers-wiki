---
title: "Instruction tuning"
type: concept
tags: [instruction-tuning, visual-instruction-tuning, fine-tuning, multimodal, LLM]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [liu2023llava, brown2020gpt3, raffel2020t5]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Instruction tuning

> **Status: `cross-verified`, but it has little to rest on: read this caveat first.** This `concept` page is **thinly grounded**: it cites **no dedicated text-domain instruction-tuning paper**. The concept is grounded almost entirely through [LLaVA](../sources/src-llava-2023.md)'s *visual* instruction tuning, plus a future-direction seed in [GPT-3](../sources/src-gpt-3-2020.md) and a comparison of input formats with [T5](../sources/src-t5-2019.md). The general, text-domain notion of instruction tuning is therefore **named but not substantively grounded** by any source this page cites — so this page is deliberately hedged and its large gaps are declared in *Open questions*. It passed its checks **on this deliberately thin grounding**; grounding it on a paper about instruction tuning for text would be the natural enrichment and would warrant a re-audit.

## TL;DR
Instruction tuning is **fine-tuning a pretrained model's weights on (instruction, response) data** so it learns to follow user instructions — distinguished from [in-context learning](in-context-learning.md) by the fact that **weights are updated**. This page grounds it through [LLaVA](../sources/src-llava-2023.md)'s *visual instruction tuning*: instruction-tuning a vision-capable model on (image, instruction, response) data, using instruction-following data **synthesised by a language-only GPT-4**. The general text-domain version (FLAN-T5, OPT-IML, etc.) is named by LLaVA but not grounded by any source of this page.

## 🎓 For the newcomer
- **Intuition.** A base language model is trained only to predict the next token, so its habit is to *continue* a text, which is not always the same as *doing what you ask*. Instruction tuning works on this by **fine-tuning** the model on many examples of the form *(instruction → desired response)* — e.g. "Summarise this passage." paired with a good summary. After this, the model should follow instructions better; in LLaVA's own test the gain was large. The key word is *fine-tuning*: unlike [showing examples in the prompt](in-context-learning.md) (which changes no weights), instruction tuning **updates the model's weights**. [LLaVA](../sources/src-llava-2023.md) carries this recipe into vision: instruction-tune a model on *(image, instruction, response)* triples so it can answer free-form questions about images.

```mermaid
flowchart LR
    A["Language model:<br/>continues a text"]
    B["Further training on pairs:<br/>an instruction and<br/>a suitable answer"]
    C["Same model with<br/>changed weights: follows<br/>instructions better"]
    A --> B
    B --> C
```

*The arrows show the order. For images, as in [LLaVA](../sources/src-llava-2023.md), each training example also holds an image, and the training starts from a language model that was already tuned on instructions in text (Vicuna). Left out: how the pairs are made, and the earlier stage in which LLaVA only fits the image features to the language model.*

- **Prerequisites.** [fine-tuning](fine-tuning.md) (updating weights on task data — the mechanism instruction tuning *is*); [language-model](language-model.md); [in-context-learning](in-context-learning.md) (the no-weight-update alternative, easily confused with it); [LLaVA](../sources/src-llava-2023.md) (the example on which this page rests).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Instruction tuning is like taking an already-trained general model and **re-fitting it on a curated set of *task-formatted* exemplars** so its outputs follow a desired *behaviour/format* — comparable to adapting a general predictive model by supervised fine-tuning on worked "request → correctly-formatted answer" examples until producing that format becomes its default. [In-context learning](in-context-learning.md) is the *no-refit* counterpart (supply examples at prediction time). (Analogy only: there is no estimand and a Transformer's training is not regression refitting — it is a structural parallel to "re-fit to change default behaviour," not a statistical procedure.)
- **Why it matters.** Instruction tuning is, per [LLaVA](../sources/src-llava-2023.md)'s framing, the recipe that turned large language models into models that follow instructions (it names InstructGPT/ChatGPT, FLAN-T5 and OPT-IML); LLaVA's contribution was being what it calls the *first attempt* to extend it to the **vision-language** setting, with general-purpose visual assistants as the goal. It is the weight-*updating* counterpart to [in-context learning](in-context-learning.md) and one of the points on which vision-language models differ ([the design comparison](../comparisons/vision-language-model-designs.md)).

## What is grounded — LLaVA's visual instruction tuning
[LLaVA](../sources/src-llava-2023.md) describes itself as the *first attempt* to extend instruction tuning to the language-image multimodal space, toward a general-purpose visual assistant. The concrete, grounded pieces:

- **Definition (visual instruction tuning):** instruction-tuning a vision-capable model on **(image, instruction, response)** data so it follows user instructions about images.
- **It is fine-tuning, not prompting.** LLaVA's instruction tuning **updates weights**, unlike [Flamingo](../sources/src-flamingo-2022.md)'s few-shot in-context prompting (no weight updates). The contrast in these words is drawn by [the LLaVA page](../sources/src-llava-2023.md) of this wiki; the paper itself says of Flamingo and other large multimodal models that they "are not explicitly tuned with vision-language instruction data".
- **The data is GPT-4-synthesised.** Because the GPT-4 of the time was *language-only*, LLaVA encodes each image *symbolically* (its captions + bounding boxes) and prompts GPT-4 to generate **158K** unique language-image instruction-following samples — **58K** conversations, **23K** detailed descriptions, **77K** complex-reasoning examples.
- **Two stages, only the second of which is instruction tuning.** *Stage 1* (feature alignment) freezes both the visual encoder and the LLM and trains **only the projection matrix** — this aligns image features with the word-embedding space and is **not** instruction tuning. *Stage 2* (instruction tuning) keeps the visual encoder frozen but **updates both the projection and the LLM** on the 158K instruction data. (That is the chatbot; for the science questions of ScienceQA, stage 2 trains on that data set instead.)
- **It matters quantitatively.** Removing instruction tuning collapses LLaVA's LLaVA-Bench (COCO) relative score from 85.1 to 21.5 (Table 4 ablation; the paper speaks of an improvement "by over 50 points").
- **Not the same as visual *prompt* tuning.** LLaVA notes visual instruction tuning improves *instruction-following*, whereas visual prompt tuning targets *parameter-efficiency* of adaptation.

## What the other two sources contribute (only obliquely)
- **[GPT-3](../sources/src-gpt-3-2020.md) — a future-direction seed, flagged as post-source context.** GPT-3 names "learning the objective function from humans" and "fine-tuning with reinforcement learning" as promising future directions; the page adds, as context beyond the paper, that InstructGPT is GPT-3 trained further to follow instructions. GPT-3 itself was **never fine-tuned in that paper** — every result is zero-/one-/few-shot — so it grounds the *contrast* (in-context, no updates) and the *seed*, not instruction tuning itself.
- **[T5](../sources/src-t5-2019.md) — a similar *format*, not instruction tuning.** T5 puts a short task prefix such as `translate English to German:` in front of its input. This looks like instruction-formatted data, but the likeness is **this page's own observation**. [The T5 page](../sources/src-t5-2019.md) does **not** use the term "instruction tuning", and says nothing of such a method or of a descent from T5.

## Common confusions
- **Instruction tuning (updates weights) vs [in-context learning](in-context-learning.md) (no updates).** The defining contrast, shown concretely by [LLaVA](../sources/src-llava-2023.md) (instruction-tuned, updates weights) vs [Flamingo](../sources/src-flamingo-2022.md) (few-shot prompting, no updates).
- **Visual instruction tuning (LLaVA) vs text instruction tuning (the general notion).** This page grounds only the *visual* specialisation; the general text-domain paradigm (FLAN-T5, OPT-IML, and the open efforts built on LLaMA such as Alpaca and Vicuna) is **named by LLaVA but not grounded by any source of this page**.
- **LLaVA Stage 1 (alignment) vs Stage 2 (instruction tuning).** Stage 1 trains only the projection (alignment, *not* instruction tuning); Stage 2 instruction-tunes the projection + LLM. Skipping Stage 1 hurts (LLaVA reports ScienceQA dropping 5.11 points), but Stage 2 is the instruction-tuning step.
- **Instruction tuning vs ordinary task-specific fine-tuning** (weakly grounded). The boundary — instruction-*formatted* data with explicit natural-language instructions vs task-prefixed input/output pairs ([T5](../sources/src-t5-2019.md)-style) — is **not** formally defined by any source of this page; treat the distinction cautiously.

## Connections

- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: In the paper GPT-3 is used without any further training. For the future it names learning the goal of training from people, and fine-tuning with rewards, as promising directions.
- [src-llava-2023](../sources/src-llava-2023.md) (grounded-in) LLaVA: The paper extends instruction tuning to images: a language model connected to an image part is trained further on conversations in which questions about an image are asked and answered.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: T5 casts its tasks as text input and text output. A prefix added to the input tells the model which task to perform.
- [fine-tuning](fine-tuning.md) (kind-of) Fine-tuning: Instruction tuning is a special form of fine-tuning: an already trained model is trained further on pairs of request and suitable answer, so that it learns to follow instructions.
- [in-context-learning](in-context-learning.md) (contrasts-with) In-context learning: Both can make a model follow instructions. Instruction tuning trains the model further and so changes it; in-context learning leaves it unchanged and relies on instructions or examples in the input.
- [preference-optimisation](preference-optimisation.md) (contrasts-with) Preference optimisation: Instruction tuning can teach a model from examples of suitable answers. Preference optimisation uses feedback about which answers are preferred, often collected by comparing responses.
- [prompting](prompting.md) (contrasts-with) Prompting: Instruction tuning trains a model on examples of requests and suitable answers. Prompting directs the trained model through the input it receives.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Instruction tuning is one of the points on which models for images and text differ: some are trained further on instructions about images, others learn a new task only from examples in the input.

## Open questions (declared gaps — this page is thinly grounded)
- **No dedicated source on instruction tuning for text among this page's `sources:`.** LLaVA names language-domain predecessors as prior art — **FLAN-T5, InstructGPT/ChatGPT, OPT-IML**, and the open efforts built on **LLaMA** (**Alpaca, Vicuna, GPT-4-LLM**) — but none of them is **among this page's `sources:`**, so the general concept's definition here is **indirect** and `confidence` stays capped at `low`.
- **"Who introduced instruction tuning?" is not answerable** from these sources. LLaVA claims *visual* instruction tuning (its own, hedged "first attempt"); the text-domain originator is not grounded (five-question-mantra hedge).
- **Multi-task instruction tuning** — the idea from the broader field (e.g. FLAN) that instruction-tuning on *many* tasks improves zero-shot generalisation to *unseen* tasks — is not grounded by any source of this page (LLaVA is tuned on three types of instruction-following data about images, and its page says nothing about unseen tasks).
- **RLHF is out of scope.** Reinforcement learning from human feedback is mentioned only in passing (GPT-3's future-direction seed; the LLaVA page names InstructGPT/ChatGPT but says nothing of RLHF); its relationship to instruction tuning is not grounded.
- **The instruction-vs-task-fine-tuning boundary and instruction-data format conventions** (chat templates, system prompts) are not formally grounded.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft`, `confidence: low` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[instruction-tuning]]` forward-reference from [LLaVA](../sources/src-llava-2023.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). **Deliberately thin + heavily hedged**: the vault has no dedicated instruction-tuning paper, so the concept is grounded essentially only through LLaVA's *visual* instruction tuning + a GPT-3 future-direction seed + a T5 precursor-format note; the general text-domain paradigm is named-but-not-grounded and confined to declared gaps (five-question-mantra hedge → `confidence: low`). Verbatim blockquotes omitted (paraphrase + `wikilink`). Flagged for re-grounding when a FLAN/InstructGPT page is ingested. Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `5a9e85e5d969`) + Gate-3 teaching/coherence **passed** (gate3-id `b7586aafd2a7`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-instruction-tuning-nonsource-audit.md`.
- 2026-07-02 — **stale-caveat reconcile** (`/auto-run` s2→main merge-reconcile, item 3 of 3). The top status blockquote still declared `status: draft` / "rests at `draft` until … `/paper-audit --gate3` clears it", but this page reached `ai-verified` on 2026-06-25 (non-source provenance-chain path). Corrected the blockquote's status claim to `ai-verified` and reframed the closing clause (Gate 3 already cleared; a dedicated FLAN/InstructGPT source remains the natural enrichment) — **`confidence: low` and the entire thin-grounding caveat preserved** (both still true; no grounded claim, number, citation, or `[[link]]` changed). `last_updated` → 2026-07-02. Non-cosmetic edit to an `ai-verified` page → `stale-reverify` appended to `pending-verification-queue.md` (editor-requeue duty, §6); drained via the non-source type-aware `--reverify` (source-grounding gate) + `--gate3`.
- 2026-07-02 — **stale-reverify drained → re-affirmed `ai-verified`** (`/auto-run` merge-reconcile; drains the item-3 edit above). Non-source type-aware re-audit: the **source-grounding gate** (`--reverify`, oracled on the cited `ai-verified` source pages — **not** a genuine Gate 2; cross-model stays inherited `provenance-chain`) → **PASSED (0 Critical / 0 Major)**; **Gate 3** teaching/coherence → **PASSED**. Confirmed the corrected blockquote faithfully reflects the page's actual `ai-verified` status and the `confidence: low` thin-grounding caveat remains intact. `audited_on` + `cross_model_verified_on` → 2026-07-02 (`cross_model_verified_by` stays `provenance-chain`). Report `_meta/audit-reports/2026-07-02-instruction-tuning-reverify.md`. **No grounded claim / number / citation / `[[link]]` changed.**

</details>

