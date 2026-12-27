---
title: "Language models as zero-shot planners: extracting actionable knowledge for embodied agents"
type: source
tags: [zero-shot-planning, LLM, planning, embodied-agents, prompting, in-context-learning, grounding, GPT-3, Codex, VirtualHome, robotics]
created: 2026-07-01
last_updated: 2026-12-24
status: cross-verified
sources: [huang2022zeroshot]
citation_key: huang2022zeroshot
arxiv_id: "2201.07207"
year: 2022
category: agent
architecture_family: other
paradigm: other
key_innovation: "Showing that a large frozen pre-trained LLM (e.g. GPT-3 175B, Codex), given a single in-context example and no training, can decompose a high-level task ('make breakfast') into a sensible mid-level action plan ('open fridge'), and introducing a training-free inference-time procedure — semantic action translation to admissible actions + autoregressive trajectory correction + dynamic example selection — that raises plan executability in VirtualHome from ~18% to ~79%, at some cost in human-judged correctness."
lineage: []
task: embodied-action-planning
venue: "arXiv:2201.07207 (v2, 8 Mar 2022; cs.LG)"
audit_scope: facts-and-teaching
audited_on: 2026-11-02
audited_by: paper-audit-v0.19.2
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-02
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language Models as Zero-Shot Planners: Extracting Actionable Knowledge for Embodied Agents (2022)

## TL;DR
This paper asks whether the **world knowledge already inside a large language model** can be turned into **action plans for an embodied agent** — with **no training**. The answer is a qualified yes: prompted with a *single* fixed example, a large enough LLM (GPT-3 175B, Codex) can **decompose a high-level task** ("make breakfast") into a plausible **mid-level plan** ("open fridge", "grab milk", …). But those free-form plans usually **cannot be executed** in a simulated household environment (VirtualHome), because the produced phrases do not map to the environment's admissible actions. The authors add a **training-free, inference-time procedure** with three ingredients — (1) **semantic action translation** (map each generated phrase to the closest *admissible* action via sentence-embedding cosine similarity), (2) **autoregressive trajectory correction** (interleave generation and translation so later steps condition on already-admissible actions), and (3) **dynamic example selection** (pick the most similar demonstration as the prompt example). Together these raise **executability from 18% to 79%** (Vanilla Codex 12B → Translated Codex 12B), **without touching model weights**. The catch: this **trades off against correctness** (as judged by humans) — plans become runnable but less faithful to the task — a drop the paper's own limitations section calls “considerable”. The paper is an early, influential demonstration that LLMs can serve as **zero-shot planners** for embodied agents.

## 🎓 For the newcomer

- **Intuition** — A large language model has read a huge amount of text about how people do everyday things, so in principle it "knows" that making breakfast involves opening the fridge, grabbing food, and so on. This paper checks whether you can *get that knowledge out as a step-by-step plan a robot could follow*, **without training the model on any robot data**. You just show it one example ("here's a task and its steps") and ask it to write the steps for a new task. It works surprisingly well — the plans *read* sensibly — **but** the robot's simulator only understands a fixed menu of allowed actions ("walk to X", "grab Y"), and the model's free-form sentences ("microwave the chocolate milk") often aren't on that menu, so they **can't actually be run**. The fix combines three tricks. First, translation: for each sentence the model writes, find the *closest* allowed action on the menu (by comparing meaning, using text embeddings), and substitute it. Second, do this step-by-step, feeding each corrected action back into the prompt. Third, instead of always showing the same example, show the worked example whose task is most similar to the new one. Together they raise the fraction of runnable plans from ~18% to ~79%; the paper credits the jump to all three, and for Codex the first two alone reach only ~51%. The price is a drop in how often the plans are judged *correct* — one the paper itself calls “considerable” (roughly 10 percentage points for Codex): the plans run, but more often miss the point of the task.
- **Prerequisites** — [language model](../concepts/language-model.md) (predicts the next token); [prompting](../concepts/prompting.md), [in-context learning](../concepts/in-context-learning.md), [few-shot](../concepts/few-shot.md) and [zero-shot](../concepts/zero-shot.md) (steering a *frozen* model by what you put in its prompt, with **no weight updates** — [GPT-3, Brown et al. 2020](src-gpt-3-2020.md)); [embedding space](../concepts/embedding-space.md) and cosine similarity (representing a phrase as a vector so "closeness of meaning" is a number — used here to pick the nearest allowed action, via a Sentence-BERT/[RoBERTa](src-roberta-2019.md) model). Helpful context: what an **embodied / interactive environment** is (a simulator an agent acts in), here **VirtualHome**.
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **Semantic action translation ↔ mapping messy free-text to a controlled vocabulary.** In health data, a free-text field ("heart attack", "MI", "myocardial infarct") must be mapped to a *standardized code* in a controlled terminology (ICD/SNOMED/Read) before analysis. The Translation LM does the embodied-robotics version: it takes the model's free-form phrase and snaps it to the nearest entry in a fixed menu of *admissible* actions, by embedding-similarity nearest-match. *(Disanalogy to flag: clinical coding is usually rule/ontology-based and audited; here the "coding" is unsupervised nearest-neighbour in embedding space, which can silently pick a wrong-but-close action.)*
  - **Zero-shot use of a pre-trained LLM ↔ reusing a validated instrument rather than re-deriving it.** Rather than fitting a bespoke planner on robot demonstrations, the paper *reuses knowledge already in* the LLM — much as an epidemiologist applies an existing validated risk score to a new cohort instead of training a new model from scratch. *(Disanalogy: a validated score has known performance in the target population; here the LLM's "planning skill" is exactly what's being measured, not assumed.)*
  - **The executability–correctness trade-off ↔ a sensitivity/specificity–style tension.** Making plans *executable* (always parseable and runnable) while keeping them *correct* (faithful to the task) pulls in two directions — improving one metric costs the other, reminiscent of the way tightening one operating point of a diagnostic test can worsen another. *(This is a loose framing analogy, not a formal ROC relationship.)*
- **Why it mattered** — *Within this paper:* it was an early, clean demonstration that a **frozen LLM already contains actionable, sequential "how-to" knowledge** that can be extracted **zero-shot** for embodied planning, and that the main obstacle (grounding free-form text to admissible actions) can be tackled at inference time with embeddings, without any additional training — the models stay frozen, and the annotated VirtualHome demonstrations serve only as prompt examples, never as training data. *External context, not claimed in this 2022 paper:* it became one of the foundational works of the **"LLMs as planners / agents"** line — a precursor cited alongside [ReAct](src-react-2022.md), SayCan, and the broader LLM-agent literature that this vault's `agent` batch collects; the *decompose-then-ground* pattern recurs throughout later LLM-agent planning work.

## Background

By late 2021, large language models pre-trained on massive text corpora ([GPT-2](src-gpt-2-2019.md), [GPT-3](src-gpt-3-2020.md), [T5](src-t5-2019.md), Codex) were known to internalize substantial **world knowledge**, and the largest of them ([GPT-3](src-gpt-3-2020.md)) had been shown to perform **in-context learning** — solving tasks from a prompt with no gradient updates ([Brown et al. 2020](src-gpt-3-2020.md), who introduced the term). Prior work had mostly probed this knowledge for **single-step, linguistic** facts (e.g. "language models as knowledge bases?"). Separately, a large body of embodied-AI work grounded natural language in interactive environments, but typically by **parsing instructions with hand-designed rules** or by **training instruction-following agents on domain-specific demonstrations** — approaches that need many rules or considerable annotated data, and that were usually evaluated on tasks generated from a handful of templates rather than the diverse activities of daily life.

This paper sits at the intersection: it asks whether the **sequential, actionable knowledge** needed to *accomplish open-ended human activities* can be extracted from a **frozen** LLM, **without any additional training**, and whether that knowledge can be made to satisfy an interactive environment's constraints. It uses the **VirtualHome** environment (Puig et al. 2018), which simulates realistic household activities via programs of verb–object actions and had previously been driven by *supervised training from scratch* on human-annotated data. A concurrent work (Li et al. 2022) validated a similar hypothesis but **fine-tuned GPT-2** on demonstrations; in contrast, this paper investigates the knowledge *already present* in LLMs and evaluates on **free-form human-activity tasks** with **no training**.

## Method

The setup uses **two frozen language models** and no weight updates anywhere:

- **Planning LM** ($`\text{LM}_P`$) — a **causal / autoregressive** LLM (e.g. GPT-3, Codex, GPT-2, GPT-Neo) that *generates* action plans.
- **Translation LM** ($`\text{LM}_T`$) — a **BERT-style masked LM** with a Sentence-BERT objective (default: **Sentence-RoBERTa**) used to *embed* phrases so semantic similarity can be computed.

VirtualHome programs are sequences of steps written as `[action] ⟨arg⟩(idx)`, drawing on **42 atomic actions** (e.g. `walk`, `open`); the paper defines a **bidirectional mapping** between each atomic action's program form and a natural-language form (e.g. "walk to living room" ↔ `[WALK] ⟨living_room⟩(1)`), so only natural-language text is ever exposed to the LMs. The final method combining all components is called **"Translated LM"** (e.g. *Translated GPT-3*, *Translated Codex*); the naive baseline is **"Vanilla LM"**.

**Baseline: querying the LLM for a plan (§3.1).** Prepend one demonstration (a task name + its annotated plan) to the query task and let the Planning LM complete the plan by temperature + nucleus sampling. To choose among $`k`$ sampled plans without probing the environment, pick the plan with the **highest mean token log-probability**:

```math
X^* = \arg\max_{X_i}\; \tfrac{1}{n_i}\sum_{j=1}^{n_i} \log p_\theta(x_{i,j}\mid x_{i,\lt j}) \qquad (1)
```

where $`\theta`$ parameterizes the Planning LM and $`X_i=(x_{i,1},\dots,x_{i,n_i})`$. Only **one** sample is allowed to be evaluated per task (repeated trial-and-error would amount to privileged probing of the environment).

The three components that make plans executable:

1. **Admissible Action Parsing by Semantic Translation (§3.2).** Free-form phrases often don't map to admissible actions (wrong format, unrecognized objects, lexical ambiguity like "open TV" vs "switch on TV"). Instead of hand-written rules, translate each predicted phrase $`\hat a`$ to the environment action $`a_e`$ whose **sentence embedding** is most similar, by cosine similarity:

```math
C(f(\hat a), f(a_e)) := \frac{f(\hat a)\cdot f(a_e)}{\lVert f(\hat a)\rVert\,\lVert f(a_e)\rVert} \qquad (2)
```

where $`f`$ is the Translation LM's embedding (mean-pooled last-layer hidden states over the phrase's tokens).

2. **Autoregressive Trajectory Correction (§3.3).** Rather than translating the whole plan after the fact (which compounds errors), **interleave** generation and translation: at each step, sample $`k`$ single-action candidates from the Planning LM, then select the admissible action maximizing a combined score:

```math
\arg\max_{a_e}\ \max_{\hat a}\; C(f(\hat a), f(a_e)) + \beta\cdot P_\theta(\hat a) \qquad (3)
```

where $`\beta`$ weights the Planning LM's mean-log-prob term $`P_\theta`$. The chosen **admissible** action is appended back into the prompt, so all subsequent steps condition on admissible actions. This also gives **early termination**: stop if the max combined score falls below a threshold $`\epsilon`$ (out-of-distribution / infeasible action), or if >50% of a step's samples are 0-length.

3. **Dynamic Example Selection (§3.4).** Instead of a single fixed prompt example for every query, select the demonstration task $`T^*`$ whose name is **most similar to the query task** $`Q`$ (again by Translation-LM embedding similarity, $`C(f(T),f(Q))`$), and use its plan $`E^*`$ as the in-context example — weak supervision at inference time, with no gradients.

Pseudocode is given as **Algorithm 1** (Generating Action Plans from Pre-Trained Language Models). Note the Translation LM is a **different** LM from the Planning LM (using one model for both is left to future work).

## Results

**Environment & evaluation.** VirtualHome via the **ActivityPrograms** knowledge base (Puig et al. 2018): **2821** annotated entries, **292** distinct high-level tasks, from which **88** held-out tasks are randomly sampled for evaluation and the remaining **204** used as the demonstration set. Two axes are measured:
- **Executability** — whether a plan parses and satisfies the environment's common-sense pre/post-conditions (e.g. you must open the fridge before grabbing from it); averaged across all **88 tasks and 7 VirtualHome scenes**.
- **Correctness** — judged by **human evaluation** on Amazon Mechanical Turk (§A.2): for each method, **10 annotators** answer Yes/No on whether each of the 88 plans completes the task; reported as a percentage with the **standard error of the mean across the 10 annotators** in parentheses. A match-based proxy, **LCS** (longest common subsequence vs human programs, normalized), is used for the remaining analyses (the empirical max LCS *between different human programs* for the same task is **0.489**).

The action bank used for translation contains **47522** allowed action steps (all admissible atomic-action + argument combinations), with embeddings pre-computed.

**Main results — Table 1 (human-evaluated correctness + executability + LCS).** Correctness shows ±SEM across 10 annotators. *(In the `pdftotext -layout` extract the "OUR FINAL METHODS" block's model labels are displaced one row from their values; the row–value alignment below is reconstructed and cross-checked against Table 2's identical executability/LCS figures — Translated Codex 12B = 78.57%/24.72%, Translated GPT-3 175B = 73.05%/24.09%.)*

| Method | Executability | LCS | Correctness (±SEM) |
|---|---|---|---|
| Vanilla GPT-2 117M | 18.66% | 3.19% | 15.81% (4.90%) |
| Vanilla GPT-2 1.5B | 39.40% | 7.78% | 29.25% (5.28%) |
| Vanilla Codex 2.5B | 17.62% | 15.57% | 63.08% (7.12%) |
| Vanilla GPT-Neo 2.7B | 29.92% | 11.52% | 65.29% (9.08%) |
| Vanilla Codex 12B | 18.07% | 16.97% | 64.87% (5.41%) |
| Vanilla GPT-3 13B | 25.87% | 13.40% | 49.44% (8.14%) |
| Vanilla GPT-3 175B | 7.79% | 17.82% | 77.86% (6.42%) |
| Human | 100.00% | N/A | 70.05% (5.44%) |
| Fine-tuned GPT-3 13B | 66.07% | 34.08% | 64.92% (5.96%) |
| **Translated Codex 12B** (ours) | **78.57%** | 24.72% | 54.88% (5.90%) |
| **Translated GPT-3 175B** (ours) | **73.05%** | 24.09% | 66.13% (8.38%) |

Key readings: (i) **large Vanilla LLMs are barely executable** — Vanilla GPT-3 175B is only **7.79%** executable, yet its plans' **correctness (77.86%) surpasses even human-written plans (70.05%)** — a comparison the paper conditions on the LLM writing free-form text “without imposed syntactic constraints”, whereas the humans wrote their plans in a graphical programming interface that “enforces strict syntax and a chosen set of atomic action vocabulary, which limit the expressivity and the completeness of their answers” (§4.1). (ii) The **headline result: executability 18% → 79%** — Vanilla Codex 12B (18.07%) → Translated Codex 12B (78.57%), with no weight changes. (iii) The **trade-off**: translation *lowers* correctness (Translated Codex 12B correctness 54.88% < Vanilla Codex 12B 64.87%). (iv) Smaller models (GPT-2) show *deceptively* high executability by ignoring the task and repeating the demonstration example (confirmed by their low LCS).

**Ablation — Table 2 (removing each of the three components).**

| Method | Executability | LCS |
|---|---|---|
| Translated Codex 12B | 78.57% | 24.72% |
| – w/o Action Translation | 31.49% | 22.53% |
| – w/o Dynamic Example | 50.86% | 22.84% |
| – w/o Trajectory Correction | 55.19% | 24.43% |
| Translated GPT-3 175B | 73.05% | 24.09% |
| – w/o Action Translation | 36.04% | 24.31% |
| – w/o Dynamic Example | 60.82% | 22.92% |
| – w/o Trajectory Correction | 40.10% | 24.98% |

**Removing action translation causes the most significant executability drop** of the three components (Codex 78.57→31.49; GPT-3 73.05→36.04), which the paper reads as “showing the importance of action translation in extracting executable action plans from LLMs” — a claim about executability, not a ranking of the components on every metric. (The paper states that “leaving out any of the three components would all lead to decreased performance in both executability and LCS”, naming one exception: Translated GPT-3 w/o Trajectory Correction gains slightly in LCS but drops considerably in executability. Its own Table 2 above shows a second LCS exception: Translated GPT-3 w/o Action Translation, 24.31% vs 24.09%.)

**Grounding — % of plans that are BOTH executable AND correct (Figure 4, §5.2).** A plan is "correct" if **≥70%** of annotators agree. Human plans are **100% executable, of which 65.91% are deemed correct**. Model values (transcribed from Figure 4, which reports numbers not in any table): Vanilla GPT-2 0.1B **0.0%**, Vanilla GPT-2 1.5B **1.14%**, Vanilla Codex 12B **4.55%**, Vanilla GPT-3 13B **2.27%** (labelled "GPT-3 12B" inside the figure), Vanilla GPT-3 175B **6.82%**, **Translated Codex 12B 27.27%**, **Translated GPT-3 175B 35.23%**. Translation greatly improves grounding, but a **large gap to human 65.91% remains**.

**Effect of the Translation LM (Table 3, §5.3).** Comparing Sentence-BERT / Sentence-RoBERTa size variants vs an averaged-GloVe baseline: the *empirical* finding is **no significant difference in executability/LCS across the BERT and RoBERTa variants**, while **averaged GloVe embeddings perform significantly worse**. For the BERT/RoBERTa no-difference pattern the paper offers a *hypothesis* rather than a further measured result — that “any language models trained on reasonably large datasets should be capable of the single-step action phrase translation considered in this work”. The GloVe result is reported separately, as an observation, not as part of that hypothesis: “However, simply using average GloVe embeddings would lead to significantly reduced performance.” *(Table 3’s per-configuration values are not transcribed here — executability, LCS and parameter counts alike — because the `-layout` extract displaces its rows and an exact per-row transcription would risk an error. Only the final row of each Planning-LM block (Sentence RoBERTa (large)) reaches this page, as the Table 1 final-method rows.)*

**Following step-by-step instructions (Table 4, §5.4).** When *how-to* instructions are added to the prompt (an easier setting), Translated Codex 12B reaches **78.57% executability / 32.87% LCS** and Translated GPT-3 175B **74.15% / 31.05%**, close to a **Supervised LSTM** baseline (LCS **34.00%**) — without any fine-tuning. The LSTM figure is a **crude reference only**: its training code is not publicly released and a different train/test split was likely used (the numbers are quoted from Puig et al. 2018), and its executability is not reported.

**Program length (Table 5, §5.5).** To show the method isn't just generating trivially-short (hence executable) plans: Vanilla GPT-2 1.5B avg length **4.24** (exec 39.40%), Vanilla Codex 12B **7.22** (18.07%), Vanilla GPT-3 175B **9.716** (7.79%), Translated Codex 12B **7.13** (78.57%), Translated GPT-3 175B **7.36** (73.05%), Human **9.66** (100.00%). The translated methods keep reasonable length while being highly executable.

## Figures

*Figures deferred (text-first), consistent with the `agent`-batch precedent ([CoT](src-cot-2022.md), [self-consistency](src-self-consistency-2022.md), [ToT](src-tot-2023.md), [Self-Refine](src-self-refine-2023.md)).* The paper has **6 figures**: **Fig 1** (executability-vs-correctness scatter + sample plans by different models + an example environment execution — the headline "18%→79%" story; the scatter's per-model points are the Table 1 executability/correctness values, transcribed above); **Fig 2** (the method schematic: causal-LLM planning → translation to admissible action → autoregressive generation — **no quantitative result values**; its panels do carry numbered example steps (“Step 1: Grab razor Step 2: Wash razor Step 3: Switch on razor”), so a bare “no numbers” would be literally false); **Fig 3** (a VirtualHome execution visualization of two generated programs — **no quantitative result values**); **Fig 4** (a bar chart of "% of Executable & Correct Plans" — its values are **not** in any table, so they are **transcribed verbatim in `## Results`** above); **Fig 5** (an example step-by-step-instruction prompt, paired with Table 4 — **no quantitative result values**; its numbered steps (“Step 1” … “Step 9”) are prompt text); **Fig 6** (a screenshot of the human-evaluation interface, a Google Forms questionnaire — **no quantitative result values**, though the questionnaire is rasterized so this rests on the caption rather than on the PDF text layer). **Deferring the FIGURES loses no quantitative content** — Figure 4’s bar values are the only figure-only result values, and they are transcribed verbatim in `## Results` above. **That is a claim about the figures and must not be read as a claim about the whole paper.** Table 3’s per-configuration executability/LCS values are deliberately **not** transcribed anywhere on this page — `## Results` defers them because the `-layout` extract displaces its rows — and only the final row of each Planning-LM block (Sentence RoBERTa (large)) reaches the page, as the Table 1 final-method rows (Translated Codex 78.57/24.72, Translated GPT-3 73.05/24.09); the other **eight** pairs appear nowhere here. *(This sentence read “every result number lives in the inline Tables 1/2/4/5 or the Figure-4 transcription above” until 2026-08-27, which was false of exactly those eight pairs; a Gate-2 re-verification caught it. The deferral itself is legitimate — asserting completeness on top of it was not.)* No `figures_manifest`.

## Key innovation

**A frozen LLM as a zero-shot planner, made executable at inference time.** Two linked ideas: (1) *empirical* — large pre-trained causal LLMs, with **no training** and a single in-context example, already contain enough actionable knowledge to decompose high-level human tasks into sensible mid-level action plans; (2) *methodological* — the gap between free-form LLM text and an environment's admissible actions can be substantially narrowed **without any gradients or model modification**, using a second frozen LM as a **semantic translator** (embedding-similarity nearest-match), applied **autoregressively** (so each step conditions on already-grounded actions) and paired with **dynamically-selected** in-context examples. The result — executability from ~18% to ~79% purely at inference, at the price of “some drop in correctness”, which the paper reads as “indicating a promising step, but requiring more research on the topic” — makes it an early instance of the *decompose-then-ground* pattern *(external context, not claimed in this 2022 paper: the pattern recurs in later LLM-agent planning work; the paper itself cites concurrent work, Li et al. 2022, testing a similar hypothesis by fine-tuning GPT-2)*. The paper is careful to report the **executability–correctness trade-off** rather than a single headline metric, and to attribute smaller models' apparent executability to a **failure mode** (repeating the demonstration instead of solving the task).

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- Semantic translation of the plans into admissible actions: no source given.

## Connections

- [src-bert-2018](src-bert-2018.md) (uses) BERT: The paper tries sentence-embedding versions of BERT in its procedure. They turn phrases into representations the procedure can compare to match each generated phrase to an allowed action.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: The paper tries GPT-2 as a model for writing action plans. Most of its executable plans are incorrect, often because they repeat the example or omit necessary steps.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: The paper shows GPT-3 one example task with its plan and then a new household task, and GPT-3 writes a plan without further training. The paper's procedure then turns these plans into actions that a simulated home allows.
- [src-roberta-2019](src-roberta-2019.md) (uses) RoBERTa: The paper uses Sentence-RoBERTa to represent both the language model’s phrases and the actions the simulated home allows. It compares those representations to match each phrase to the closest allowed action.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (uses) Sentence-BERT: The paper takes a ready-made encoder trained by the Sentence-BERT method as its translation model. The encoder's embeddings serve to match the language model's phrases to allowed actions and to choose the example task most similar to the new one.
- [src-lstm-1997](src-lstm-1997.md) (compares-with) LSTM: The paper compares its language models’ translated plans with published results for an LSTM trained on human annotations. The plans come close to that baseline in how well they match human-written programs.
- [src-cot-2022](src-cot-2022.md) (contrasts-with) Chain-of-thought prompting: Both prompt a ready-made language model with worked examples (in this paper a single one) so that it writes out a series of steps. In chain-of-thought prompting they are steps of reasoning; in this paper they are actions for an agent in a simulated home.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The paper's procedure turns the language model's free-text steps and the allowed actions into sentence embeddings, whose similarity can be measured. It then picks the allowed action with the most similar embedding, measured by cosine similarity.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-react-2022](src-react-2022.md) (later-work) ReAct: A later paper that sets itself beside this work.

## Common confusions

- **"Zero-shot planner" does not mean zero examples in the prompt.** The Planning LM is prompted with **one** demonstration (task + plan); "zero-shot" here means **no training / no fine-tuning** on the target task or environment — the knowledge is extracted from the frozen model. (In [GPT-3](src-gpt-3-2020.md)'s shot-taxonomy — see [zero-shot](../concepts/zero-shot.md) and [few-shot](../concepts/few-shot.md) — prompting with one demonstration is technically *one-shot*; this paper's *zero-shot* is the orthogonal **no-training** sense, not a claim about the number of in-context examples.) (Dynamic example selection still picks *one* in-context example, just a task-specific one.)
- **Two different LMs, two different jobs.** The **Planning LM** (causal, e.g. GPT-3) *generates* the plan; the **Translation LM** (masked, Sentence-BERT/RoBERTa) *embeds phrases* to find the nearest admissible action. They are not the same model (§3.2 footnote — unifying them is left to future work).
- **Executability ≠ correctness.** A plan can be highly *executable* (parses + satisfies environment constraints) yet *incorrect* (doesn't accomplish the task), and vice versa. Small models look executable mainly by **repeating the demonstration example**; large Vanilla LLMs are *correct* but rarely executable. The method improves executability but **reduces** correctness — the paper reports both deliberately.
- **The improvement is at inference time only.** "18% → 79%" comes from the translation/correction/selection procedure on a **frozen** model's outputs — no gradients, no parameter changes, no extra training data. (The trained baselines are the exception: *Fine-tuned GPT-3 13B* (Table 1) and the *Supervised LSTM* (Table 4), which *are* trained.)
- **"Mid-level" grounding, not sensorimotor control.** The plans are mid-level actions like "grab cup"; the paper assumes a *low-level controller* exists to execute them and does **not** address navigation/manipulation at the motor level (§7 limitation).
- **VirtualHome ≠ the real world.** Results are in a household **simulator**; some correctness loss is attributed to the environment's limited expressivity (it may not support every action a task needs), and the model uses no visual/observation feedback.

## Glossary terms

- **Planning LM ($`\text{LM}_P`$)** — the causal/autoregressive text-completion LLM that generates action plans (GPT-3, Codex, GPT-2, GPT-Neo).
- **Translation LM ($`\text{LM}_T`$)** — the masked, Sentence-BERT-style LM (default Sentence-RoBERTa) whose embeddings map a free-form phrase to the nearest **admissible** environment action by cosine similarity.
- **Admissible action** — an action in the environment's fixed, enumerable menu (here 47522 allowed action steps built from 42 atomic actions + arguments); free-form LLM phrases must be translated into one to be executable.
- **Executability** — fraction of plans that parse and satisfy the environment's common-sense pre/post-conditions (averaged over 88 tasks × 7 scenes).
- **Correctness** — human-judged: 10 MTurk annotators answer Yes/No on whether each plan completes its task; the reported metric is the Yes-rate averaged across all tasks and annotators (with the standard error of the mean across the 10 annotators). Separately, for the grounding metric a plan counts as "correct" if ≥70% of annotators agree.
- **LCS** — longest common subsequence between a generated and a human program (normalized), a scalable proxy for correctness; empirical human–human max ≈ 0.489.
- **Autoregressive trajectory correction** — interleaving generation and translation so each generated step is grounded to an admissible action before the next step is produced.
- **Dynamic example selection** — choosing the most similar demonstration task (by embedding similarity to the query) as the in-context example, giving weak inference-time supervision.

## Quotes

- "we surprisingly find that if pre-trained LMs are large enough and prompted appropriately, they can effectively decompose high-level tasks into mid-level plans without any further training." (Abstract)
- "we improve executability of action plans from 18% to 79% ... without any invasive modifications to model parameters or any extra gradient or internal information beyond what is returned from the model's forward pass." (§1 Introduction)
- "Instead of developing a set of rules to transform the free-form text into admissible action steps, we propose to again leverage world knowledge learned by language models to semantically translate the action." (§3.2)
- "The conducted human evaluation reveals a trade-off between executability and correctness but shows a promising sign towards extracting actionable knowledge from language models." (Abstract)

## Open Questions

- **The grounding bottleneck is unsupervised nearest-match.** Action translation is embedding cosine-similarity to a fixed action bank — it can snap a phrase to a *close-but-wrong* admissible action, and it needs the admissible set to be enumerable. How well does the *decompose-then-ground* recipe transfer to environments with very large or continuous action spaces (the paper notes sampling/projection as options but doesn't test them)?
- **Executability vs correctness — can both be had?** The method buys executability by *losing* correctness. Is the trade-off fundamental to "translate to the nearest allowed action", or an artefact of VirtualHome's limited expressivity and the lack of environment feedback?
- **No perception, no feedback.** The agent never observes the environment; plans assume one instance per object class and can't do tasks like "stack two plates on the right side of a cup". How much of the remaining gap to human grounding (65.91%) is closed by adding observation/feedback (a direction later agent work — e.g. ReAct, SayCan — pursues)?
- **Relevance to the owner's domain (bridge note):** The core reusable idea is **grounding free-form model output to a controlled vocabulary by embedding nearest-match** — structurally identical to mapping free-text clinical terms / exposures / outcomes to standardized codes (ICD/SNOMED/Read, or drug names → ATC) via sentence-embedding similarity. A Zero-Shot-Planners-style pipeline (LLM proposes candidate codings → embed → snap to the nearest entry in a controlled ontology → keep a human/rule check) could assist code-mapping or phenotype-definition tasks. **Caveat (this paper's own lesson):** unsupervised nearest-match trades *coverage/executability* for *fidelity/correctness* — it will confidently map to a wrong-but-close code — so for anything analysis-bearing the "translation" step needs an external check (an ontology rule, a second reviewer), not just cosine similarity. A candidate `wiki/concepts/` bridge page: "grounding free-form text to a controlled vocabulary by embedding nearest-match (from Zero-Shot Planners to clinical coding)."

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **Ingested** from `raw/papers/src-zero-shot-planners-2022.pdf` → `draft` (category `agent`, architecture `other`, paradigm `other`). The fifth `agent`-batch (batch 2) page, immediate successor to [Self-Refine](src-self-refine-2023.md) and an early anchor of the "LLMs as planners / embodied agents" line ([CoT](src-cot-2022.md) / [Self-Consistency](src-self-consistency-2022.md) / [ToT](src-tot-2023.md) are prompting-method peers). `citation_key` `huang2022zeroshot` (first author Wenlong Huang, UC Berkeley; `arxiv_id` 2201.07207 verified from the PDF p.1 margin "arXiv:2201.07207v2 [cs.LG] 8 Mar 2022" + arXiv abs title-match); `year` `2022`. **Venue left arXiv-only** — ICML-2022 NOT asserted (unconfirmed by arXiv Comments / OpenAlex / DBLP / Semantic Scholar at ingest; five-question-mantra hedge). `lineage: [brown2020gpt3, liu2019roberta]` — GPT-3 in-context learning is the enabling capability + one Planning LM; Sentence-RoBERTa is the default Translation LM. Figures deferred (text-first, per the agent-batch precedent) — the paper's 6 figures carry no lost quantitative content: Figure 4's "% executable AND correct" values (the only figure-only numbers) are transcribed verbatim in `## Results`. Tier-1 light review 8/8 pass (the Table-1 "OUR FINAL METHODS" `-layout` row displacement reconstructed and cross-checked against Table 2).
- 2026-07-01 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `0348p41z`; report `_meta/audit-reports/2026-07-01-0348-src-zero-shot-planners-2022.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 + V-round → **0 Critical / 0 Major / 9 Minor** → first-pass **passed** on substance (R1 independently re-rendered PDF p.9 and confirmed the Table-1 displacement reconstruction: Translated Codex 12B 78.57/24.72/54.88(±5.90), Translated GPT-3 175B 73.05/24.09/66.13(±8.38)). The 9 Minor = precision/coherence polish (zero numbers touched), fixed in **FIX-1**: reframe the Table-3 §5.3 finding from "stated conclusion" to the paper's *hypothesis*; add the Supervised-LSTM caveats (crude reference / code not released / different split likely / executability not reported); name both trained baselines in the inference-time-only confusion; soften "strongest Planning LM" to "largest, highest Vanilla correctness 77.86%"; un-mislabel GPT-2 as external in `## Lineage`; move the in-context-learning attribution to the GPT-3 era; "right of a cup"→"right side of a cup"; add the GPT-3 shot-taxonomy bridge to the zero-shot confusion. Gate 2 = genuine cross-model GPT-5 (`codex exec -m gpt-5.5`, smoke `MODEL=GPT-5`) → **`verified=93 mismatch=0 extraction-suspect=3 not-in-source=6` → CLEAN**. The 3 EXTRACTION-SUSPECT (the two Table-1 `-layout`-displaced rows + the ε early-termination glyph-drop) were **blind-adjudicated** by a context-less Opus witness against the PDF render → all legibility-clear, **resolved-in-favour** (Table-1 displacement triple-confirmed: ingest reconstruction + Gate-1 R1 fresh render + Gate-2 blind adjudication). The 6 NOT-IN-SOURCE all expected (external context / analogy / workflow metadata). Final verdict **passed** (0C/0M residual).
- 2026-07-01 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `0357p41z`; report `_meta/audit-reports/2026-07-01-0357-src-zero-shot-planners-2022-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) all **pass**, 0 Critical / 0 Major residual. The 1 Gate-3 Minor (Lens A): the `## Glossary terms` "Correctness" gloss "fraction of plans" was loose vs the source's "correctness averaged across all tasks and all annotators" — **FIX-1** tightened it (Yes-rate averaged across tasks/annotators + SEM; grounding-metric ≥70% agree; prose-only, no source number touched). Lens B + Lens C returned 0 findings; both independently confirmed the `[[src-react-2022|ReAct]]` link is a correctly-labelled forward reference (Convention 12), and Lens C confirmed the GPT-3-coins-the-ICL-term attribution against both the GPT-3 and GPT-2 pages. No contradiction with any trusted page (no `## Knowledge Conflict` block). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling reached by AI audit alone (§0; `canonical` = an optional later human-review step).

</details>

