---
title: "Prompting"
type: concept
tags: [prompting, NLP, language-model, zero-shot, few-shot, in-context-learning, transfer-learning]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [brown2020gpt3, radford2019gpt2, raffel2020t5]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Prompting

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the three `sources:` pages. A terminology caveat is declared up front and in *Open questions*: this page uses **"prompting"** as an umbrella name for a family of techniques the sources describe under their own labels (natural-language task specification, in-context demonstrations, task-name prefixes). The [GPT-3](../sources/src-gpt-3-2020.md) page says that the paper's evaluation protocol is what is **now** called prompting. Whether the three papers use the word themselves is not recorded on their pages.

## TL;DR
Prompting is steering a model's behaviour through the **input text** rather than through weight updates: you describe the task, show some worked examples, or both, inside the model's input, and it produces the answer. [GPT-2](../sources/src-gpt-2-2019.md) showed that a large language model begins to perform tasks **zero-shot** when the task is specified in natural language (e.g. appending `TL;DR:` to induce a summary), "without any parameter or architecture modification"; [GPT-3](../sources/src-gpt-3-2020.md) studied this systematically on a zero-/one-/few-shot spectrum (an instruction alone, an instruction with one worked example, or a number of worked examples, for some tasks with an instruction as well) with **no gradient updates**; and [T5](../sources/src-t5-2019.md) uses an explicit **task-name prefix** in the input text (e.g. `"translate English to German: …"`) — though T5, unlike GPT-2 and GPT-3, still **fine-tunes** its weights, so its prefix is an input-format convention rather than a no-weight-update prompt.

## 🎓 For the newcomer

- **Intuition.** The usual way to make a model do a task is to *change the model*: collect labelled examples and update its weights ([fine-tuning](fine-tuning.md)). Prompting is the opposite idea — leave the model as-is and *change the input*. You write the task into the text the model reads: sometimes just a plain-language description ("Translate to French:"), sometimes a short hint (GPT-2's `TL;DR:` after an article asks for a summary), sometimes a few worked examples pasted in, with or without an instruction ([GPT-3](../sources/src-gpt-3-2020.md)'s few-shot setting). The model then continues the text; nothing inside it changes. The problem it addresses is the cost and rigidity of per-task training: if one frozen model can be re-aimed at a new task just by rewriting its input, that task needs no large new labelled dataset, at most some worked examples, and no new round of weight updates. How well this works differs a lot from task to task.

- **Prerequisites** (each links to its page): [language model](language-model.md) (a model trained to predict the next token, which is what "reads" the prompt); [in-context-learning](in-context-learning.md) (the closely-related capability — performing a task by conditioning on instructions/examples in the context, no weight changes); [zero-shot](zero-shot.md) and [few-shot](few-shot.md) (the settings prompts are evaluated in); [fine-tuning](fine-tuning.md) (the weight-updating alternative prompting is defined against); [GPT-2](../sources/src-gpt-2-2019.md), [GPT-3](../sources/src-gpt-3-2020.md), and [T5](../sources/src-t5-2019.md) (the three source papers that ground this page).

- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). Prompting is like steering an **already-fitted statistical model with the *query* you pose to it** rather than re-estimating its coefficients. The [GPT-2](../sources/src-gpt-2-2019.md) page makes this parallel itself: specifying a task in natural language is *analogous to* "asking different estimands of a single rich joint model, instead of building a bespoke model for each question." A few-shot prompt then resembles **briefing an experienced analyst with a couple of worked exemplars at the top of the worksheet** — the training (the analyst's expertise; the model's pre-training) already happened, and the examples merely *specify* what you now want. The contrast class, fine-tuning, is like **re-fitting the model's coefficients** on the new task's data. (Analogy only: a Transformer's forward pass is not a regression prediction and there is no estimand or likelihood being maximised at prompt time — it is a structural parallel between "use vs re-fit," not a statistical procedure.)

- **Why it matters.** Prompting lets a single large pre-trained model be used for many tasks. [GPT-2](../sources/src-gpt-2-2019.md) showed that a large language model can begin to do tasks that are described in its *input text*, without further training for them, though the paper calls its zero-shot performance "still far from use-able" for practical applications; the [GPT-3](../sources/src-gpt-3-2020.md) paper tested a much larger model on more than two dozen NLP datasets with **no gradient updates**, and the model performed strongly on many of them while clearly struggling on others. On this page's reading, this made prompting / in-context learning a systematic way to use and measure a large model (the GPT-3 page calls the resulting zero-/one-/few-shot evaluation protocol exactly what is "now simply called *prompting*"). [T5](../sources/src-t5-2019.md)'s text-to-text format is a related idea, inspired in part by GPT-2 — phrase every task as text-in/text-out, which T5 marks with a short task name in front of the input. *(The breadth of later prompting practice — instruction-following chat models, chain-of-thought, etc. — is post-2020 context beyond these three sources; see Open questions.)*

## What prompting is — steering via the input, not the weights
The defining move across all three papers is that the task is conveyed through the **text the model is given**. The [GPT-2](../sources/src-gpt-2-2019.md) page frames a single task as estimating $`p(\text{output}\mid\text{input})`$ and a general system as modelling $`p(\text{output}\mid\text{input}, \text{task})`$ — where, crucially, **language itself can specify the task, input, and output as one sequence of symbols** (the GPT-2 page gives the example sequence `(translate to french, english text, french text)`), an idea that the paper illustrates with McCann et al. (2018). On *this page's reading*, this is the thought behind prompting: the task descriptor lives in the input alongside the data.

How the descriptor is written varies:

| What stands in the input | Example | Paper | Weights trained further for that task? |
|---|---|---|---|
| A short hint after the text | `TL;DR:` after an article, to get a summary | [GPT-2](../sources/src-gpt-2-2019.md) | No |
| Example pairs | Pairs written as `english sentence = french sentence`, to get a translation | [GPT-2](../sources/src-gpt-2-2019.md) | No |
| An instruction alone (zero-shot) | A sentence that says what to do | [GPT-3](../sources/src-gpt-3-2020.md) | No |
| An instruction and one worked example (one-shot) | The same sentence with one solved case | [GPT-3](../sources/src-gpt-3-2020.md) | No |
| Several worked examples, for some tasks with an instruction (few-shot) | Typically 10 to 100 solved cases | [GPT-3](../sources/src-gpt-3-2020.md) | No |
| The name of the task in front of the text | `translate English to German: That is good.` | [T5](../sources/src-t5-2019.md) | Yes: the prefix marks a task that T5 is fine-tuned on |

*Six ways of telling a model what to do, as three papers use them. The names in brackets are those of GPT-3; the GPT-2 paper calls both of its ways zero-shot. Left out: how well each one works, which differs from task to task, and the conditions, which stand in the sections below.*

The critical contrast — preserved with the sources' own force — is that for GPT-2 and GPT-3 **no weights change at prompt time**: [GPT-3](../sources/src-gpt-3-2020.md) is applied "without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction"; [GPT-2](../sources/src-gpt-2-2019.md) performs tasks "without any parameter or architecture modification." [T5](../sources/src-t5-2019.md) is the exception that sharpens the definition: T5 *does* fine-tune (it trains all parameters on each downstream task), so its task prefix is an **input-format convention**, not a no-weight-update prompt — see *Common confusions*.

## How the vault's sources use it

- **[GPT-2](../sources/src-gpt-2-2019.md) — zero-shot task specification in natural language.** GPT-2's central claim is that a sufficiently large language model, trained on enough varied text, begins to perform downstream tasks **zero-shot** — the task is specified in the input and the frozen model responds, with no fine-tuning and no architecture change. Web text naturally contains demonstrations of tasks (the paper shows translations sitting in English articles). The paper's speculation is that a model trained to predict the next word over such text will begin to learn to *do* those tasks. Concretely: appending `TL;DR:` after an article invokes summarisation behaviour (without that hint the average ROUGE score, which measures overlap with summaries written by people, falls by 6.4 points; even with it, the summaries score on average only just above three sentences picked at random); a translation prompt is seeded with example pairs of the form `english sentence = french sentence`, and a question-answering prompt with example question–answer pairs. The GPT-2 page flags that the paper itself **never uses the term "few-shot"** and frames its results as zero-shot — though this seeding with example pairs in two experiments is noted there as a structural precursor to few-shot.

- **[GPT-3](../sources/src-gpt-3-2020.md) — the zero-/one-/few-shot prompting spectrum.** GPT-3 takes up GPT-2's idea and studies it in three in-context settings, all *without* weight updates and all contrasted with fine-tuning:
  - **Zero-shot** — instruction only (most convenient, but "the most challenging setting", sometimes "unfairly hard" even for humans).
  - **One-shot** — instruction + a single demonstration (singled out because it "most closely matches the way in which some tasks are communicated to humans").
  - **Few-shot** — K demonstrations in the context window, for some tasks with an instruction as well ("typically set … in the range of 10 to 100", bounded by the context length $`n_{ctx} = 2048`$).

  A central empirical finding is that this ability **often improves with scale**: the gap between zero-, one-, and few-shot performance "often grows with model capacity", which the paper reads with care, as "perhaps suggesting that larger models are more proficient meta-learners" (models that pick up a task from the text they are given). Smaller models gain from worked examples on many tasks too. The GPT-3 page says that the paper's evaluation protocol is what is **now** called *prompting*; the terms that it gives as the paper's own are "in-context learning" and "few-shot learning".

- **[T5](../sources/src-t5-2019.md) — the explicit task-name prefix.** T5 casts **every** task into a unified text-to-text form: feed text prefixed with the task name, generate text. Its examples are exactly task-prefix prompts — `"translate English to German: That is good."` → `"Das ist gut."`; an MNLI example becomes `"mnli premise: … hypothesis: …"` → `"entailment"`. The crucial qualification (preserved at full force): T5 reaches its results by **fine-tuning** (it found that fine-tuning *all* parameters beats parameter-efficient alternatives), so its prefix specifies the task in the input but is paired with weight updates — it is not the frozen-model, no-gradient-update prompting of GPT-2 and GPT-3.

## Common confusions
- **Prompting vs [fine-tuning](fine-tuning.md).** Prompting steers a (typically frozen) model through its input text; fine-tuning updates the model's weights on task-specific data. The [GPT-3](../sources/src-gpt-3-2020.md) page is built around this contrast — GPT-3 is applied "without any gradient updates or fine-tuning".
- **Prompting vs [in-context-learning](in-context-learning.md).** Closely related but not identical framings: *prompting* names how the task is specified in the input (instruction, tag, prefix, or worked examples); *in-context learning* is the model's capability of performing the task by conditioning on that context within a forward pass, with no weight updates. They are easily conflated because few-shot prompting and in-context learning describe the same GPT-3 phenomenon from two angles (input-side vs capability-side). For the capability framing, see the [in-context-learning](in-context-learning.md) page.
- **T5's task prefix is *not* a no-weight-update prompt.** Unlike [GPT-2](../sources/src-gpt-2-2019.md)/[GPT-3](../sources/src-gpt-3-2020.md), [T5](../sources/src-t5-2019.md) *fine-tunes* its weights for each downstream task; the `"translate English to German: …"` prefix is the input format of a fine-tuned model, not a frozen-model prompt. Do not read T5's prefixes as evidence that T5 performs tasks without weight updates.
- **GPT-2's "zero-shot" ≠ GPT-3's "few-shot".** GPT-2's results are zero-shot (task specified by a prompt, no labelled examples for most tasks; in translation and question answering the prompt does hold example pairs); of these papers it is [GPT-3](../sources/src-gpt-3-2020.md) that studies "few-shot" prompts, with a number of demonstrations in the input. The [GPT-2](../sources/src-gpt-2-2019.md) page warns explicitly against attributing "few-shot" to GPT-2.
- **GPT-3's "few-shot" means *no gradient updates*.** Demonstrations are just text in the prompt; this differs from some other few-shot methods (e.g. the meta-learning method MAML), which adapt the *weights* on a few examples — a confusion noted on the [GPT-3](../sources/src-gpt-3-2020.md) and [in-context-learning](in-context-learning.md) pages.
- **"Prompting" is an umbrella name here.** The GPT-3 page says that the paper's evaluation protocol is what is now called prompting; whether the three papers use the word themselves is not recorded on their pages. Treat "prompting" here as the umbrella name, and the per-paper terms (zero-shot task specification, in-context demonstrations, task prefix) as the grounded vocabulary.

## Connections

- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (grounded-in) GPT-2: The paper shows that a language model can be steered by a hint in its input: with the text TL;DR added after an article, it writes something like a summary, and nothing in the model is changed.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper is the source for three ways to put a task to an unchanged model: a written instruction alone, an instruction with one worked example, or a handful of worked examples.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: The paper is the source for a short text in front of the input that names the task, such as translating English to German. Unlike a model that is only prompted, T5 is also trained further on each task.
- [fine-tuning](fine-tuning.md) (contrasts-with) Fine-tuning: Prompting directs a trained model through its input. Fine-tuning adapts the model by training it further.
- [in-context-learning](in-context-learning.md) (contrasts-with) In-context learning: These are easily confused: prompting is what the user does, writing the task into the input. In-context learning is what the model does: picking up the task from that input without being trained again.
- [instruction-tuning](instruction-tuning.md) (contrasts-with) Instruction tuning: Prompting writes a request into the input and leaves the model as it is. Instruction tuning trains the model further on many pairs of request and answer, so that it follows such requests better.
- [few-shot](few-shot.md) (related) Few-shot learning: A prompt can show a language model a few worked examples of a task. This is one way to do few-shot learning with a trained model.
- [zero-shot](zero-shot.md) (related) Zero-shot learning: A prompt can describe a task so that a trained language model can attempt it without worked examples or further training.

## Open questions (declared gaps — not grounded in the three `sources:`)
- **The word "prompting" itself.** Whether the three papers use "prompting" as a term of their own is not recorded on their pages; the [GPT-3](../sources/src-gpt-3-2020.md) page says only that the paper's protocol is what is now called prompting. When and by whom "prompting" became the standard name is **not answerable** from these sources.
- **Prompt engineering and prompt sensitivity.** The three pages report single effects of a prompt's form (GPT-2's average summary score falls without the `TL;DR:` hint; on one dataset, LAMBADA, a fill-in-the-blank format helps GPT-3 when several examples are shown and hurts with one). How the choice and the order of examples affect results, and systematic methods for designing prompts, are not treated.
- **Instruction tuning** — adapting models to follow natural-language instructions via weight updates — is not treated as a method on these three pages; see [instruction-tuning](instruction-tuning.md).
- **Chain-of-thought and other advanced prompting** (reasoning-step prompts, retrieval-augmented prompts, tool-use prompts) are not treated as prompting techniques by these three pages.
- **Multimodal prompting** (prompting with images, e.g. interleaved image-text few-shot prompts) is not grounded by these three text-only sources; see [in-context-learning](in-context-learning.md).
- **Mechanism.** *Why* a frozen model can be steered by its input — and whether few-shot prompting *learns* a task or *recognises* one seen in pre-training — is left open even by [GPT-3](../sources/src-gpt-3-2020.md) itself (§5), and no mechanistic account is grounded by these pages.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [prompting](prompting.md) forward-reference from in-context-learning. Source-grounded in brown2020gpt3, radford2019gpt2, raffel2020t5; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `f215af25bbfa`) + Gate-3 teaching/coherence **passed** (gate3-id `a3bc34b76e27`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-prompting-nonsource-audit.md`.

</details>

