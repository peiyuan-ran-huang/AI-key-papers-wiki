---
title: "Zero-shot learning"
type: concept
tags: [zero-shot, NLP, CV, multimodal, language-model, prompting, transfer-learning]
created: 2026-06-23
last_updated: 2026-07-20
status: cross-verified
sources: [radford2019gpt2, brown2020gpt3, radford2021clip]
audit_scope: facts-and-teaching
audited_on: 2026-07-20
audited_by: paper-audit-v0.8.1
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-20, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Zero-shot learning

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` "compound the answer back" design); it cleared the non-source audit path (source-grounding gate + Gate 3). Every claim is grounded in the three `sources:` pages. A notable terminology subtlety is declared in *Open questions*: the three sources use "zero-shot" in **two related but distinct senses** (NLP task transfer vs vision dataset/task transfer), and CLIP explicitly flags that its usage differs from the *classic* computer-vision meaning (generalising to unseen object categories) — which none of these three pages define from the original source.

## TL;DR
Zero-shot learning means performing a task with **no task-specific training examples** — the task is specified at inference (typically in natural language) and the model is applied directly, with no fine-tuning and no weight updates. [GPT-2](../sources/src-gpt-2-2019.md) demonstrated zero-shot task transfer in NLP (one frozen language model doing tasks it was never explicitly trained for); [GPT-3](../sources/src-gpt-3-2020.md) formalised "zero-shot" as one end of a zero-/one-/[few-shot](few-shot.md) spectrum; and [CLIP](../sources/src-clip-2021.md) brought the recipe to vision, building an image classifier *out of class-name text* and matching the original ResNet-50's ImageNet accuracy without using any of the 1.28 million labelled training examples it was trained on.

## 🎓 For the newcomer

- **Intuition.** Normally, to make a model do a task you collect labelled examples of that task and train (or fine-tune) on them. Zero-shot learning skips that step entirely: you take an already-trained model, *describe* the task — for a language model, by writing a prompt like appending `TL;DR:` to get a summary; for [CLIP](../sources/src-clip-2021.md), by writing out the candidate class names as text — and the model does the task **without ever seeing a labelled example of it**. The problem it addresses is the cost and brittleness of needing a fresh labelled dataset for every new task or category.
- **Prerequisites.** [language-model](language-model.md) (a model trained to predict the next token, which lets a task be posed as text); [prompting](prompting.md) (how the task is specified in the input); [few-shot](few-shot.md) and [in-context-learning](in-context-learning.md) (the neighbouring settings zero-shot is contrasted against — zero-shot is the *no-examples* extreme); [embedding-space](embedding-space.md) (for CLIP, where images and text are matched); [CLIP](../sources/src-clip-2021.md), [GPT-2](../sources/src-gpt-2-2019.md), [GPT-3](../sources/src-gpt-3-2020.md) (the three grounding papers).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Zero-shot use is like applying an **already-fitted general model to a new population or outcome without re-fitting it** — the transportability ideal, where a model developed on a broad reference sample is used directly in a new setting with no recalibration. The GPT-2 page makes exactly this analogy: a model doing a task it was never explicitly trained for is *analogous to* taking a model fitted on a broad reference population and applying it directly to a new setting without recalibration. For CLIP, the analogy shifts slightly: synthesising a classifier from class names is like writing **case definitions in words** and assigning each subject to the definition it best matches, instead of fitting a new model per outcome. (Analogy only: a Transformer's forward pass is not a regression prediction, and there is no estimand or recalibration step — it is a structural parallel to "apply a fixed model" versus "re-fit per task," not a statistical claim.)
- **Why it matters.** Zero-shot is the capability that lets a *single* frozen model serve *many* tasks with no per-task data collection or training. [GPT-2](../sources/src-gpt-2-2019.md) reframed NLP transfer from fine-tune-per-task toward one prompted model; [GPT-3](../sources/src-gpt-3-2020.md) made zero-shot one calibrated point on a spectrum and showed it strengthens with scale; [CLIP](../sources/src-clip-2021.md) carried the paradigm into computer vision and found that its zero-shot classifiers are markedly more robust to natural distribution shift than equivalent-accuracy supervised ImageNet models. It is a foundational thread linking the three papers.

## What "zero-shot" means across the three sources

All three pages share the core: **no task-specific training examples**, the model applied directly. But they instantiate it differently.

- **[GPT-2](../sources/src-gpt-2-2019.md) — zero-shot task transfer in NLP.** GPT-2's central claim is that a large enough language model, trained on a large and diverse enough corpus (WebText), begins to perform downstream NLP tasks **zero-shot** — "without any parameter or architecture modification" and no task-specific fine-tuning. The task is specified in natural language: e.g. appending `TL;DR:` after an article induces summarisation. The mechanism the paper proposes is *unsupervised multitask learning* — because the web naturally contains demonstrations of tasks (translations in bilingual text, question–answer pairs, summaries after "TL;DR"), a model trained only to predict the next token implicitly learns to *do* those tasks. GPT-2 (1.5B parameters) set state of the art on **7 of 8** language-modeling datasets in a zero-shot setting (while still underfitting WebText) and reached **55 F1** on CoQA reading comprehension — matching or exceeding 3 of 4 baselines that used 127,000+ training examples. A key finding: zero-shot capability improves **log-linearly with model capacity**.

- **[GPT-3](../sources/src-gpt-3-2020.md) — zero-shot as one end of a spectrum.** GPT-3 defines zero-shot (0S) explicitly as one of four evaluation conditions, contrasted with fine-tuning. Zero-shot gives the model only a natural-language instruction (no demonstrations); the paper calls it the setting that "provides maximum convenience" but is "also the most challenging," and notes it can be "unfairly hard" even for humans. It sits alongside [one-shot and few-shot](few-shot.md) (instruction + 1 / + K demonstrations), all *without weight updates*. A central empirical result: the **gap between zero-, one-, and few-shot performance often grows with model capacity** — so on many tasks zero-shot lags few-shot, and that gap widens for larger models. GPT-3 also records a vocabulary subtlety (footnote 1): "zero-shot transfer" had been used as an *ambiguous* prior term for this kind of adaptation, which is one reason the paper adopts the [in-context-learning](in-context-learning.md) / meta-learning vocabulary instead.

- **[CLIP](../sources/src-clip-2021.md) — zero-shot image classification from text.** CLIP trains an image encoder and a text encoder jointly so that an image and its true caption land close in a shared [embedding space](embedding-space.md). After pre-training, it builds a classifier **out of words alone**: embed candidate descriptions ("a photo of a {label}") for each class, embed the test image, and predict whichever description is most similar — the text encoder acts as a *hypernetwork* synthesising the classifier weights. This requires no per-dataset training, so the same frozen model is evaluated zero-shot across 30+ datasets. Most famously, the best CLIP model reaches **76.2% top-1 on ImageNet zero-shot**, matching the original ResNet-50 "without needing to use any of the 1.28 million training examples it was trained on." CLIP also found zero-shot classifiers are far more robust to natural distribution shift than equivalent-accuracy supervised models (closing the robustness gap by up to 75%).

## How the task is specified — prompts and class names

In all three, the task replaces labelled examples with a **text specification**:
- For [GPT-2](../sources/src-gpt-2-2019.md) and [GPT-3](../sources/src-gpt-3-2020.md), a natural-language prompt (an instruction, or a hint like `TL;DR:`). GPT-2 showed that removing the `TL;DR:` hint drops summarisation quality, so the natural-language hint *invokes* the task behaviour.
- For [CLIP](../sources/src-clip-2021.md), the class names become the candidate texts; CLIP's "[prompt engineering](prompting.md)" is the craft of writing better class descriptions ("A photo of a {label}." improves ImageNet accuracy by 1.3% over the bare label; an 80-prompt ensemble adds a further 3.5%).

## Common confusions

- **CLIP's "zero-shot" ≠ classic computer-vision zero-shot learning.** The CLIP page is explicit: in computer vision, zero-shot learning *historically* meant generalising to unseen **object categories** (the page attributes this older meaning to Lampert et al., 2009); CLIP instead uses the term "in a broader sense" — generalisation to unseen **datasets**, as a proxy for unseen **tasks**. Do not conflate the two senses. (The original Lampert-2009 definition is not grounded from its own source here — see *Open questions*.)
- **Zero-shot ≠ no training at all.** Zero-shot refers to *no task-specific* examples. The underlying models are heavily pre-trained: GPT-2/GPT-3 on web-scale text, CLIP on 400 million (image, text) pairs with massive compute. The CLIP page also concedes its development repeatedly queried full validation sets, "unrealistic for true zero-shot scenarios."
- **Zero-shot vs [few-shot](few-shot.md) / [in-context-learning](in-context-learning.md).** Zero-shot gives *no* demonstrations (instruction only); few-shot places K worked examples in the prompt. In [GPT-3](../sources/src-gpt-3-2020.md) both are *in-context* (no weight updates) — zero-shot is the no-examples extreme of that spectrum.
- **GPT-2's headline result is zero-shot, not few-shot.** Don't attribute "few-shot" to GPT-2 — its headline results are zero-shot. (Its translation experiment does seed the prompt with example `english = french` pairs, a structural precursor to few-shot, but the paper frames its results as zero-shot and never uses the term "few-shot.")
- **Zero-shot is not "free" of failure.** CLIP states plainly that there remain "many, many, tasks where CLIP's zero-shot performance is near chance level"; the tasks it calls "quite weak" are specialised/complex/abstract ones — satellite imagery, lymph-node tumour detection, counting, traffic-sign recognition, distance-to-car — "for several of which" performance is "near random". GPT-3 calls zero-shot its "most challenging" setting. A *distinct* CLIP weakness is truly out-of-distribution data — zero-shot MNIST reaches 88% yet is beaten by "logistic regression on raw pixels", which CLIP treats as showing how easily its hope that "all data will be effectively in-distribution" is violated; that is a different failure mode from near-chance performance, not an instance of it. Zero-shot capability is uneven across tasks, not a blanket competence.

## Connections
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (introduces) — zero-shot task transfer in NLP from a large, diversely-trained language model, no fine-tuning, task specified in natural language.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (builds-on) — formalises zero-shot as one of the zero-/one-/few-shot in-context settings; the zero-to-few-shot gap widens with scale.
- [src-clip-2021](../sources/src-clip-2021.md) (builds-on) — zero-shot image classification by synthesising a classifier from class-name text; brings the GPT-style zero-shot paradigm to vision.
- [few-shot](few-shot.md) (contrasts-with) — the with-examples neighbour; zero-shot is the no-examples extreme of the same spectrum.
- [in-context-learning](in-context-learning.md) (see-also) — the broader frame [GPT-3](../sources/src-gpt-3-2020.md) adopts; zero-shot is the instruction-only inner-loop setting.
- [prompting](prompting.md) (see-also) — zero-shot tasks are specified by a prompt (NLP) or class-name text (CLIP).
- [language-model](language-model.md) (see-also) — the GPT-line zero-shot results rest on the autoregressive language-model objective.

## Open questions (declared gaps — not grounded in the three `sources:`)
- **Classic CV zero-shot learning is not defined from its own source.** The CLIP page *references* the older "generalise to unseen object categories" meaning (attributing it to Lampert et al., 2009) only to distinguish CLIP's broader usage; the original formulation and its attribute-based methods are not grounded by any of these three pages.
- **A single unified formal definition.** Each paper defines zero-shot within its own setting (NLP task transfer vs vision dataset/task transfer); a general boxed definition spanning both is not grounded by a dedicated source.
- **Why "zero-shot transfer" was an ambiguous term.** [GPT-3](../sources/src-gpt-3-2020.md)'s footnote flags the prior term as ambiguous (motivating the in-context-learning vocabulary) but the full history of competing prior usages is not grounded here.
- **Zero-shot in other vault architectures.** Whether and how other models (e.g. DALL·E, the later multimodal models) exhibit zero-shot behaviour is not grounded by *these three* pages.
- **Mechanism.** *Why* a next-token-prediction model acquires zero-shot task ability (beyond GPT-2's "naturally occurring demonstrations" framing) is not mechanistically explained by these sources; it overlaps the [in-context-learning](in-context-learning.md) page's declared mechanism gap.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [zero-shot](zero-shot.md) forward-reference from in-context-learning. Source-grounded in radford2019gpt2, brown2020gpt3, radford2021clip; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `2ec03d038743`) + Gate-3 teaching/coherence **passed** (gate3-id `79836836c67b`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-zero-shot-nonsource-audit.md`.

</details>

