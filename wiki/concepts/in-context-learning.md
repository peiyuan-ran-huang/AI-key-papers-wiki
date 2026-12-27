---
title: "In-context learning"
type: concept
tags: [in-context-learning, few-shot, zero-shot, prompting, language-model, multimodal]
created: 2026-06-23
last_updated: 2026-12-24
status: cross-verified
sources: [brown2020gpt3, alayrac2022flamingo, radford2019gpt2]
audit_scope: facts-and-teaching
audited_on: 2026-07-21
audited_by: paper-audit-v0.10.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. It passed its last audit on 2026-07-21, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# In-context learning

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The grounded body draws on the three `sources:` pages; mechanistic theory and post-2020 developments are **declared** as gaps in *Open questions*, not filled from outside.

## TL;DR
In-context learning (ICL) is the ability of a (large) pretrained model to perform a task by **conditioning on instructions and/or worked examples placed in its input context**, within a single forward pass, with **no gradient updates and no weight changes**. [GPT-3](../sources/src-gpt-3-2020.md) coined the term and demonstrated it systematically across zero-, one-, and few-shot settings; [GPT-2](../sources/src-gpt-2-2019.md) is the zero-shot precursor; [Flamingo](../sources/src-flamingo-2022.md) ports the idea to vision-language (a few image–text examples in the prompt, no weight updates).

## 🎓 For the newcomer
- **Intuition.** Normally, to teach a model a new task you collect labelled data and *retrain* it (update its weights). In-context learning is different: you leave the trained model **frozen** and simply *show it the task in its prompt* — either a plain instruction ("Translate to French:") or a few worked examples ("sea otter → loutre de mer; cheese → …") — and it produces the answer in one forward pass. Nothing about the model changes; the "learning" happens entirely inside that single pass, by reading the context. Larger models do this strikingly better.
- **Prerequisites.** [language-model](language-model.md) (a model trained to predict the next token); [GPT-3](../sources/src-gpt-3-2020.md) (where the term is defined); [few-shot](few-shot.md) / [zero-shot](zero-shot.md) (the evaluation settings); [prompting](prompting.md) (how the task is specified in the input).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). In-context learning is like applying an **already-fitted model to a new task by supplying a few worked exemplars at prediction time** — the model's coefficients are not re-estimated; the new examples act as context that steers the prediction. **Fine-tuning**, by contrast, is like **re-fitting the model's coefficients** on the new task's data. So the ICL-vs-fine-tuning split mirrors *prediction from a fixed fitted model* versus *re-estimating the model*. (Analogy only: a Transformer's forward pass is not a regression prediction, and there is no estimand — it is a structural parallel to "use vs re-fit," not a statistical claim.)
- **Why it matters.** ICL is the property that made one frozen general model usable for *many* tasks with no per-task training — the central surprise of [GPT-3](../sources/src-gpt-3-2020.md). It reframed "adapt the model" as "describe the task in the prompt," and (via [Flamingo](../sources/src-flamingo-2022.md)) carried straight into multimodal models. It stands opposite [instruction-tuning](instruction-tuning.md), the weight-*updating* alternative — the contrast that [vision-language-model-designs](../comparisons/vision-language-model-designs.md) draws between Flamingo and LLaVA.

## The definitional core — no weight updates
All three pages converge on the same defining property: the task is specified through the **input context**, and the model performs it with **no gradient updates, no fine-tuning, no parameter or architecture change**. [GPT-3](../sources/src-gpt-3-2020.md) describes ICL as the *inner loop* that occurs within the forward pass on each sequence, and stresses that its "learning" curves involve no gradient updates — only increasing numbers of demonstrations given as conditioning. [GPT-2](../sources/src-gpt-2-2019.md) showed task performance "without any parameter or architecture modification." [Flamingo](../sources/src-flamingo-2022.md)'s headline few-shot results likewise involve no weight updates — the examples are placed in the prompt.

## The zero-/one-/few-shot spectrum (GPT-3)
[GPT-3](../sources/src-gpt-3-2020.md) defines three in-context settings on a spectrum (all *without* weight updates), distinct from fine-tuning:
- **Zero-shot** — instruction only (the most convenient but most challenging setting).
- **One-shot** — instruction + a single demonstration (singled out as closest to how tasks are often communicated to humans).
- **Few-shot** — instruction + K demonstrations in the context window (typically 10–100, bounded by the context length).

A key empirical finding: the **gap between zero-, one-, and few-shot performance grows with model capacity** — larger models are more proficient meta-learners (better in-context learners). GPT-3 frames this within a **meta-learning** picture: pretraining develops broad skills (the *outer loop*); in-context learning applies them per-sequence at inference (the *inner loop*).

## The precursor and the multimodal extension
- **[GPT-2](../sources/src-gpt-2-2019.md) — the zero-shot precursor.** GPT-2 demonstrated that a large language model can perform downstream tasks **zero-shot**, with task capacity improving as model size grows (log-linearly across tasks). [GPT-3](../sources/src-gpt-3-2020.md) retroactively names GPT-2's approach as what it calls "in-context learning." Note the GPT-2 page's own warning: GPT-2's headline result is **zero-shot** — do not attribute "few-shot" to it (though its translation experiment, seeding the prompt with example pairs, is a structural precursor).
- **[Flamingo](../sources/src-flamingo-2022.md) — in-context learning made multimodal.** Flamingo ports GPT-3's in-context few-shot recipe to vision-language: interleave a few support (image, text) examples in the prompt, then the query image — **no weight updates**. Strikingly, with only 32 task-specific examples it beats the fine-tuned state of the art on 6 of 16 benchmarks.

## Common confusions
- **In-context learning (no weight updates) vs fine-tuning (weight updates).** This is the load-bearing distinction. ICL specifies the task in the prompt and runs forward passes only; fine-tuning updates the model on labelled data.
- **In-context learning vs [instruction-tuning](instruction-tuning.md).** Different mechanisms: ICL changes *no* weights (the task is in the prompt), whereas fine-tuning does. [Flamingo](../sources/src-flamingo-2022.md) is an example of the first: it takes on a new task from a few examples in the prompt, with **no weight updates**. LLaVA is an example of the second (see [vision-language-model-designs](../comparisons/vision-language-model-designs.md)). The two are easily conflated because both let a model "follow instructions."
- **GPT-3's "few-shot" ≠ classical few-shot learning.** Here "few-shot" means *no gradient updates* — demonstrations are just text in the prompt. In most prior ML usage (e.g. MAML), few-shot learning adapts *weights* on a few examples.
- **The "learning" may be task *recognition*.** [GPT-3](../sources/src-gpt-3-2020.md) is explicit (§5) that few-shot performance spans a spectrum from learning a task de novo at inference to *recognising* a task pattern seen during pretraining — the paper deliberately does not resolve which.

## Connections

- [src-flamingo-2022](../sources/src-flamingo-2022.md) (grounded-in) Flamingo: Flamingo demonstrates in-context learning for image and video tasks. It puts worked examples before the new image or video in the input, then predicts an answer for the new case.
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (grounded-in) GPT-2: The paper shows a language model doing tasks that are only indicated in its input, without any change to the model. For translation, the input contained pairs of English and French sentences as examples.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper is the source for the term in-context learning: the model picks up a task while it reads its input, from an instruction or a few worked examples, and is not trained any further.
- [fine-tuning](fine-tuning.md) (contrasts-with) Fine-tuning: Both adapt a trained model to a task. In-context learning leaves the model unchanged and explains the task through instructions or examples in the input; fine-tuning continues the training and changes the model.
- [instruction-tuning](instruction-tuning.md) (contrasts-with) Instruction tuning: Both let a model follow instructions. In-context learning leaves the model unchanged and works through the input; instruction tuning trains the model further on examples of requests and answers.
- [prompting](prompting.md) (contrasts-with) Prompting: These are easily confused: in-context learning is what the model does, picking up a task from its input without being trained again; prompting is what the user does, writing the task into that input.
- [few-shot](few-shot.md) (related) Few-shot learning: Few-shot learning uses a small number of examples. In-context learning is one way to do it, by giving the examples as input to an already trained model.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: In-context learning is one of the points on which models for images and text differ: some take on a new task from examples in the input, others are trained further on instructions.
- [vision-language-pretraining](vision-language-pretraining.md) (related) Vision-language pretraining: Some models that were first trained on images together with text can then be given a new task through a few examples in the input. In-context learning is one way to adapt such models.

## Open questions (declared gaps — not grounded in the three `sources:`)
- **No mechanistic explanation is grounded.** Why ICL works (induction heads, implicit Bayesian inference, mesa-optimisation) is post-2020/2022 research outside these three `sources:`; GPT-3 leaves the "learning vs recognising" question open.
- **Instruction tuning is not formally defined or contrasted by these three pages.** The ICL-vs-instruction-tuning distinction here is drawn from the pages [instruction-tuning](instruction-tuning.md) and [vision-language-model-designs](../comparisons/vision-language-model-designs.md) rather than from these `sources:`.
- **Chain-of-thought prompting** (a major post-GPT-3 ICL development) is not explained on any of these three `sources:` pages; the GPT-3 page only names it as a later paper that grew out of GPT-3. It has its own [src-cot-2022](../sources/src-cot-2022.md) page (referenced by the [GPT-4V](../sources/src-gpt-4v-2023.md) page), outside these three sources.
- **Failure modes and prompt sensitivity.** [Flamingo](../sources/src-flamingo-2022.md) notes ICL is sensitive to the demonstrations and scales poorly beyond the low-data regime, but a systematic analysis is not grounded here.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). Resolves the `[[in-context-learning]]` forward-reference from [GPT-3](../sources/src-gpt-3-2020.md), [Flamingo](../sources/src-flamingo-2022.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). Synthesised from three `ai-verified` source pages via grounding extraction + the five-question mantra; the no-weight-update property is the grounded definitional core. Verbatim blockquotes omitted (paraphrase + `wikilink`) to eliminate byte-match risk on a fresh draft. Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `06463a467c18`) + Gate-3 teaching/coherence **passed** (gate3-id `87d628944ef1`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-in-context-learning-nonsource-audit.md`.

</details>

