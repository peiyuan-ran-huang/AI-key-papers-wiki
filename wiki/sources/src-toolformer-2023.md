---
title: "Toolformer: Language models can teach themselves to use tools"
type: source
tags: [NLP, agent, tool-use, self-supervised, LLM, API, zero-shot]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [schick2023toolformer]
citation_key: schick2023toolformer
arxiv_id: "2302.04761"
year: 2023
category: agent
architecture_family: transformer
paradigm: self-supervised
task: tool-use
venue: "arXiv:2302.04761 (v1, 9 Feb 2023; cs.CL; no publication venue stamped in source)"
key_innovation: "A self-supervised method in which a language model, given only a handful of human-written demonstrations per API, annotates a plain-text corpus with candidate tool calls, keeps only the calls whose results measurably reduce its own next-token loss, and finetunes on them — so the model itself learns when, which, and how to call external tools (QA, calculator, Wikipedia search, machine translation, calendar) without task-specific supervision."
lineage: [wang2021gptj, parisi2022talm]
audit_scope: facts-and-teaching
audited_on: 2026-07-01
audited_by: paper-audit-v0.7.1
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-01, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# Toolformer: Language models can teach themselves to use tools

## TL;DR

Toolformer (Schick et al., 2023) is a 6.7B-parameter GPT-J language model finetuned to teach *itself* to use external tools through simple, text-based API calls. The core idea is a self-supervised loop: using in-context learning, the model proposes candidate API calls at many positions in a plain-text corpus, executes them, and **keeps only the calls whose returned results reduce the model's own loss on the following tokens**; it is then finetuned on this filtered, API-call-augmented data. With only a handful of demonstrations per tool — a question-answering system, a calculator, a Wikipedia search engine, a machine-translation system, and a calendar — Toolformer decides on its own when and how to call which tool. It substantially improves zero-shot performance, often matching or beating the ~25×-larger GPT-3 (175B) on tasks such as LAMA, math word problems, and temporal reasoning, **without degrading core language-modeling ability**.

## 🎓 For the newcomer

**Intuition.** A big language model is great at fluent text but bad at things a pocket calculator or a search box does trivially: exact arithmetic, up-to-date facts, today's date, translating rare languages. Toolformer's insight is to let the model *learn on its own* when reaching for such a tool would help — not by hand-labelling thousands of examples, but by a clever self-check: "if I had inserted this API call here, would the tool's answer have made the *next words of the real text* easier for me to predict?" If yes, keep the call and train on it; if no, throw it away. After training on these self-filtered examples (mined from millions of documents), the model just *knows* to call the calculator when it sees a sum, or the search engine when it needs a fact.

**Prerequisites.** [Language model](../concepts/language-model.md), [self-supervised learning](../concepts/self-supervised-learning.md), [in-context learning](../concepts/in-context-learning.md), [zero-shot](../concepts/zero-shot.md), [fine-tuning](../concepts/fine-tuning.md), [prompting](../concepts/prompting.md), and the idea of **perplexity / cross-entropy loss** as a measure of how "surprised" a model is by the next token.

**Analogy (this is an analogy, not a claim from the paper).** The filtering step is like building a **validation sub-sample to auto-code a large dataset** in epidemiology: you write a small number of gold-standard demonstrations (how a code/label should be applied), use them to machine-annotate a huge corpus (millions of records / documents), then **retain only the annotations that improve predictive fit** and discard the rest — here "improve predictive fit" is operationalised as *reducing the model's loss on the subsequent real text* rather than matching an external label. It is also reminiscent of **screening candidate predictors** by whether each one lowers out-of-sample prediction error: many API calls are proposed, only the loss-reducing ones survive.

**Why it mattered.** Toolformer showed that tool use in LLMs need not depend on large human-annotated corpora (as in WebGPT/LaMDA) or on task-specific tool use (as in PaL/TALM): a model can *bootstrap* general, task-agnostic tool use from its own signal. This self-supervised "learn to call tools" recipe became a reference point for the later line of tool-augmented and function-calling agents (e.g., [Gorilla](src-gorilla-2023.md), [ToolGen](src-toolgen-2024.md)).

## Background

Large language models achieve strong zero- and few-shot results, but the paper stresses several **limitations that further scaling only partially fixes**: inability to access up-to-date information on recent events, a related tendency to hallucinate facts, difficulty with low-resource languages, a lack of arithmetic precision, and no awareness of the progression of time.

A natural fix is to give the model external **tools** (search engines, calculators, calendars). But the paper argues prior approaches fall into two camps, each limiting:
- **Heavy human supervision** — e.g., internet-augmented dialogue and LaMDA-style systems rely on large amounts of human annotation.
- **Task-specific tool use** — e.g., PaL (Gao et al., 2022) and TALM (Parisi et al., 2022) tie tool use to particular tasks via tailored prompting/finetuning, hindering broad adoption.

Toolformer targets two **desiderata** to escape both camps:
1. Tool use should be learned in a **self-supervised** way, *without* large human annotation (partly because what a *human* finds useful may differ from what a *model* finds useful).
2. The LM should **not lose any of its generality** and should decide for itself *when and how* to use *which* tool — not be tied to specific tasks.

The approach reuses the idea of using large LMs with in-context learning to **generate whole datasets from scratch**, then applies a self-supervised filter to decide which generated API calls actually help.

## Method

Toolformer converts an ordinary plain-text dataset into one **augmented with API calls**, then finetunes on it. Inputs and outputs of every tool must be representable as **text sequences**, so API calls can be inserted inline with special marker tokens.

**Notation.** An API call is a tuple $`c = (a_c, i_c)`$ where $`a_c`$ is the API name and $`i_c`$ its input. With a returned result $`r`$, the linearized forms are:

```math
e(c) = {\texttt{<}\texttt{API>}}\; a_c(i_c)\; {\texttt{<}\texttt{/API>}} \qquad e(c, r) = {\texttt{<}\texttt{API>}}\; a_c(i_c) \to r\; {\texttt{<}\texttt{/API>}}
```

In practice the tokens `[`, `]`, and `->` stand in for `<API>`, `</API>`, and `→`, so no vocabulary change is needed.

The augmentation runs in **three steps** (Figure 2):

**1. Sampling API calls.** For a text $`x = x_1,\dots,x_n`$, each API gets a hand-written prompt $`P(x)`$ (examples in Appendix A.2) that encourages the model $`M`$ to annotate $`x`$ with calls. The probability of *starting* a call at position $`i`$ is $`p_i = p_M(\texttt{<API>} \mid P(x), x_{1:i-1})`$. Keep positions with $`p_i > \tau_s`$ (sampling threshold); if more than $`k`$, keep the top $`k`$. For each kept position, sample up to $`m`$ candidate calls.

**2. Executing API calls.** Each candidate call $`c_i`$ is executed to get a text response $`r_i`$. How is tool-specific: another neural network, a Python script, a retrieval system, etc.

**3. Filtering API calls (the self-supervised core).** Let $`L_i(z)`$ be the weighted cross-entropy loss $`M`$ assigns to the tokens $`x_i,\dots,x_n`$ when prefixed with $`z`$, using weights $`w_j`$. Define:

```math
L_i^{+} = L_i\big(e(c_i, r_i)\big) \qquad L_i^{-} = \min\big(L_i(\varepsilon),\; L_i(e(c_i, \varepsilon))\big)
```

where $`\varepsilon`$ is the empty sequence. $`L_i^{+}`$ is the loss when the model is given *both* the call and its result; $`L_i^{-}`$ is the *better* of doing no call at all or doing the call but withholding the result. A call is kept only if it reduces the loss by at least a filtering threshold $`\tau_f`$:

```math
L_i^{-} - L_i^{+} \geq \tau_f
```

Intuitively: **a call is helpful iff seeing its input *and output* makes the following real text easier to predict** than not calling (or calling without the answer).

The kept calls are interleaved back into the original text, producing the augmented dataset $`\mathcal{C}^{*}`$. Crucially, apart from the inserted calls $`\mathcal{C}^{*}`$ contains the **exact same text** as the original $`\mathcal{C}`$, so finetuning $`M`$ on $`\mathcal{C}^{*}`$ exposes it to the same content — it just additionally learns *when and how* to call tools, from its own feedback. The weighting function is $`w_t = \tilde{w}_t / \sum_{s \in \mathbb{N}} \tilde{w}_s`$ with $`\tilde{w}_t = \max(0,\, 1 - 0.2\cdot t)`$, so calls are encouraged near where their information helps.

**Inference / decoding.** Regular greedy decoding until $`M`$ produces the `→` token (signalling it expects an API response); decoding is then interrupted, the API is called, and the response plus `</API>` are inserted before continuing. One modification: the model starts an API call whenever `<API>` is among the **$`k`$ most likely** tokens (not only the single most likely); $`k=1`$ is plain greedy decoding, and they use **$`k=10`$** to increase the model's disposition to call APIs. At most **one API call per input** (to avoid loops).

**Tools (five).** (i) **Question answering** — Atlas (Izacard et al., 2022), a retrieval-augmented LM finetuned on Natural Questions (Atlas-large for building the dataset, the larger Atlas-xxl at inference); (ii) **Calculator** — a Python script supporting only the four basic arithmetic operations, results rounded to two decimals; (iii) **Wikipedia search** — a BM25 retriever indexing the KILT Wikipedia dump; (iv) **Machine translation** — the 600M-parameter NLLB model (200 languages, source auto-detected via a fastText classifier, target always English); (v) **Calendar** — returns the current date, takes no input.

**Base model & data.** $`M`$ = pretrained **GPT-J** with **6.7B parameters** (the paper's stated count; the model is publicly released as "GPT-J-6B"); dataset $`\mathcal{C}`$ = a subset of **CCNet**. Default hyperparameters: $`\tau_s = 0.05`$, $`\tau_f = 1.0`$, top $`k=5`$ positions, $`m=5`$ samples per position; for the calculator and machine-translation tools (which apply only to a small subset) $`\tau_s = 0.0`$, $`k=20`$, $`m=10`$, $`\tau_f=0.5`$. Finetuning: batch size 128, learning rate $`1\times10^{-5}`$, linear warmup over the first 10% of training. Training details (Appendix B): up to 25k examples per API, max sequence length 1,024, DeepSpeed ZeRO-3, **8× NVIDIA A100 40GB GPUs** with BF16, up to 2k steps, evaluating perplexity every 500 steps on a 1,000-example CCNet dev set.

## Results

All experiments are **prompted zero-shot** (models instructed in natural language, *no* in-context examples). Baselines: **GPT-J** (no finetuning), **GPT-J + CC** (GPT-J finetuned on $`\mathcal{C}`$ with *no* API calls), **Toolformer** (GPT-J finetuned on $`\mathcal{C}^{*}`$), and **Toolformer (disabled)** (same weights as Toolformer but API calls turned off at decoding). For most tasks they additionally compare to **OPT (66B)** and **GPT-3 (175B)** (the original `davinci`), ~10× and ~25× larger than the GPT-J-based models. Numbers below were transcribed from the visually-rendered PDF (the `-layout` text extract column-displaced every results table).

**LAMA (fact completion; Table 3), reported on SQuAD / Google-RE / T-REx:**

| Model | SQuAD | Google-RE | T-REx |
|---|---|---|---|
| GPT-J | 17.8 | 4.9 | 31.9 |
| GPT-J + CC | 19.2 | 5.6 | 33.2 |
| Toolformer (disabled) | 22.1 | 6.3 | 34.9 |
| **Toolformer** | **33.8** | **11.5** | **53.5** |
| OPT (66B) | 21.6 | 2.9 | 30.1 |
| GPT-3 (175B) | 26.8 | 7.0 | 39.8 |

Toolformer improves on the best same-size baseline by **+11.7 / +5.2 / +18.6** points and beats the much larger OPT and GPT-3; it asks the QA tool in **98.1%** of cases (Wikipedia search is disabled here to avoid an unfair advantage, since LAMA derives from Wikipedia).

**Math word problems (Table 4), on ASDiv / SVAMP / MAWPS:**

| Model | ASDiv | SVAMP | MAWPS |
|---|---|---|---|
| GPT-J | 7.5 | 5.2 | 9.9 |
| GPT-J + CC | 9.6 | 5.0 | 9.3 |
| Toolformer (disabled) | 14.8 | 6.3 | 15.0 |
| **Toolformer** | **40.4** | **29.4** | **44.0** |
| OPT (66B) | 6.0 | 4.9 | 7.9 |
| GPT-3 (175B) | 14.0 | 10.0 | 19.8 |

Enabling API calls **more than doubles** performance on every task and clearly beats OPT and GPT-3; the calculator is used for **97.9%** of examples. (Toolformer disabled already beats the base models, which the authors attribute to finetuning on many calculator examples improving the model's own arithmetic.)

**Question answering (Table 5), on WebQS / NQ / TriviaQA:**

| Model | WebQS | NQ | TriviaQA |
|---|---|---|---|
| GPT-J | 18.5 | 12.8 | 43.9 |
| GPT-J + CC | 18.4 | 12.2 | 45.6 |
| Toolformer (disabled) | 18.9 | 12.6 | 46.7 |
| **Toolformer** | **26.3** | **17.7** | **48.8** |
| OPT (66B) | 18.6 | 11.4 | 45.7 |
| GPT-3 (175B) | 29.0 | 22.6 | 65.9 |

Toolformer beats all same-size baselines (relying on Wikipedia search **99.3%** of the time) but **falls short of GPT-3 (175B)** — the authors cite the simplicity of their search engine and Toolformer's inability to *interact* with it (e.g., reformulate a query or browse multiple results).

**Multilingual QA (Table 6), MLQA — Spanish (Es) / German (De) / Hindi (Hi) / Vietnamese (Vi) / Chinese (Zh) / Arabic (Ar):**

| Model | Es | De | Hi | Vi | Zh | Ar |
|---|---|---|---|---|---|---|
| GPT-J | 15.2 | **16.5** | 1.3 | 8.2 | **18.2** | **8.2** |
| GPT-J + CC | 15.7 | 14.9 | 0.5 | 8.3 | 13.7 | 4.6 |
| Toolformer (disabled) | 19.8 | 11.9 | 1.2 | 10.1 | 15.0 | 3.1 |
| **Toolformer** | **20.6** | 13.5 | **1.4** | **10.6** | 16.8 | 3.7 |
| OPT (66B) | 0.3 | 0.1 | 1.1 | 0.2 | 0.7 | 0.1 |
| GPT-3 (175B) | 3.4 | 1.1 | 0.1 | 1.7 | 17.7 | 0.1 |
| GPT-J (All En) | 24.3 | 27.0 | 23.9 | 23.3 | 23.1 | 23.6 |
| GPT-3 (All En) | 24.7 | 27.2 | 26.1 | 24.9 | 23.6 | 24.0 |

Using the MT tool helps across languages (used for **63.8%–94.9%** of examples, except Hindi at only **7.3%**), but Toolformer does **not consistently** beat vanilla GPT-J: finetuning on CCNet *deteriorates* performance for some languages (a distribution-shift effect). OPT and GPT-3 are surprisingly weak here — they often fail to answer in English despite being instructed to. The bottom two "All En" rows (context *and* question given in English) act as an upper bound where GPT-3 leads.

**Temporal reasoning (Table 7), TEMPLAMA / DATESET:**

| Model | TEMPLAMA | DATESET |
|---|---|---|
| GPT-J | 13.7 | 3.9 |
| GPT-J + CC | 12.9 | 2.9 |
| Toolformer (disabled) | 12.7 | 5.9 |
| **Toolformer** | **16.3** | **27.3** |
| OPT (66B) | 14.5 | 1.3 |
| GPT-3 (175B) | 15.5 | 0.8 |

Toolformer leads on both, but with a twist: on **TEMPLAMA** the calendar tool is used only **0.2%** of the time (gains come mostly from Wikipedia search and QA), whereas on **DATESET** — where knowing today's date is essential — the improvement is *fully* attributable to the calendar tool, used for **54.8%** of examples. (DATESET is a new dataset the authors introduce, Appendix D: 500 randomly chosen "current dates" filled into 7 query templates (Table 11), generating 9,400 date questions total.)

**Language modeling (Table 8), perplexity (lower is better) on WikiText / CCNet:**

| Model | WikiText | CCNet |
|---|---|---|
| GPT-J | **9.9** | 10.6 |
| GPT-J + CC | 10.3 | **10.5** |
| Toolformer (disabled) | 10.3 | **10.5** |

The key point: training on $`\mathcal{C}^{*}`$ (with API calls) does **not** raise perplexity versus training on $`\mathcal{C}`$ when calls are disabled at inference (Toolformer disabled ties GPT-J + CC) — so tool ability comes **at no cost to core language modeling**.

**Decoding ablation (Table 9), effect of $`k`$ on T-REx / WebQS** (All = overall; AC = subset where the model *did* call; NC = remaining; % = share calling an API):

| $`k`$ | T-REx All | AC | NC | % | WebQS All | AC | NC | % |
|---|---|---|---|---|---|---|---|---|
| 0 | 34.9 | – | 34.9 | 0.0 | 18.9 | – | 18.9 | 0.0 |
| 1 | 47.8 | 53.0 | 44.3 | 40.3 | 19.3 | 17.1 | 19.9 | 8.5 |
| 3 | 52.9 | 58.0 | 29.0 | 82.8 | 26.3 | 26.5 | 6.6 | 99.3 |
| 10 | **53.5** | 54.0 | 22.5 | 98.1 | 26.3 | 26.4 | – | 100.0 |

Higher $`k`$ makes the model call APIs more (from 40.3%/8.5% at $`k=1`$ to 98.1%/100% at $`k=10`$). Interestingly, at $`k=1`$ the model is somewhat **calibrated**: performance on examples where it declines to call (44.3, 19.9) exceeds the no-call average (34.9, 18.9) — it tends to call precisely where it would otherwise do badly — though this calibration is lost at higher $`k`$.

**Scaling (Figure 4).** Applying the approach to smaller GPT-2-family models (124M, 355M, 775M, 1.6B) plus GPT-J shows the ability to usefully leverage tools **emerges only at around 775M parameters**; below that, models perform similarly with and without tools. (One exception the paper notes: the Wikipedia-search tool, used mostly for the QA benchmarks, is exploited even by smaller models — hypothesized to be because that API is *comparably easy to use*.) Even for the largest model, a large gap persists between predictions with vs without API calls.

**Data quality (Table 10, qualitative).** Examples of CCNet text augmented with calls, sorted by the filtering score $`L_i^{-} - L_i^{+}`$: high scores **typically** correspond to intuitively useful calls, low/negative scores to unhelpful ones — validating the loss-reduction criterion. The authors note some unfiltered "noise" can even be beneficial, forcing the finetuned model not to blindly trust every call.

## Figures

Two of the paper's four figures were extracted as raster images (Figures 2 and 4). Figure 1 ("Exemplary predictions of Toolformer") and Figure 3 ("An exemplary prompt $`P(x)`$") are inline text/prompt boxes rather than graphical figures and were not captured; their content is described in **Method** and the API-call examples above.

**Figure 2 — Key steps of the approach** (`raw/fig-01-page-2.png`). A left-to-right pipeline: *LM Dataset* → **1 Sample API Calls** → **2 Execute API Calls** → **3 Filter API Calls** → *LM Dataset with API Calls*, illustrated on a question-answering example. Input $`x_{1:i-1}`$ = "Pittsburgh is also known as", $`x_{i:n}`$ = "the Steel City". Step 1 samples two candidate calls ($`c_i^1`$ = "What other name is Pittsburgh known by?", $`c_i^2`$ = "Which country is Pittsburgh in?"); step 2 executes them ($`r_i^1`$ = "Steel City", $`r_i^2`$ = "United States"); step 3 keeps only the loss-reducing call — the first satisfies $`L_i(c_i^1 \to \text{Steel City}) < \min(\dots)`$ (shown in green, kept) while the second fails the inequality (shown in red, filtered out). The result $`x^{*}`$ interleaves the kept call inline. *Source: Schick et al. (2023), Toolformer: Language Models Can Teach Themselves to Use Tools, Fig 2 (p.2).*

**Figure 4 — Scaling behaviour** (`raw/fig-02-page-9.png`). Three side-by-side line plots (LAMA, Math Benchmarks, QA Benchmarks), each plotting average performance (y) against model parameters in millions (x, 0–~6000) for GPT-2-family models and GPT-J. Two lines per panel — **Toolformer** (blue) and **Toolformer (disabled)** (red) — plus a horizontal dotted line for **GPT-3**. In all panels the blue (tools-enabled) curve rises above the red (tools-disabled) curve once models pass ~775M parameters, and the gap between them stays wide even at the largest size. *Source: Schick et al. (2023), Toolformer: Language Models Can Teach Themselves to Use Tools, Fig 4 (p.9).*

## Key innovation

The single most important contribution is a **self-supervised recipe for general, model-decided tool use**: rather than annotate tool-use data by hand or prompt for a specific task, the model annotates a corpus with candidate API calls via in-context learning and keeps only the calls that **reduce its own next-token loss** on the subsequent real text — a perplexity-based filter that requires no external labels and no task-specific tailoring. Finetuning on the surviving calls yields a model that independently decides *when*, *which*, and *how* to call a tool. Toolformer's aim is to meet both of the paper's desiderata at once — tool use that is **self-supervised** (no large human annotation) and that **preserves the LM's generality** (the model itself decides when, which, and how to call a tool) — which the paper argues prior approaches did not achieve (human-supervision-heavy methods such as WebGPT/LaMDA, or task-specific ones such as PaL/TALM). It demonstrates that a 6.7B model can thereby match or exceed a 25×-larger GPT-3 on tool-amenable tasks.

## Lineage

**Grew out of**

- Wang, 2021, GPT-J-6B (`wang2021gptj`; weights; no page here). For: Toolformer, a model trained to decide which APIs to call. Kept: The trained language model GPT-J. Changed: It is trained further on text into which filtered API calls have been inserted. “learning to use tools, Toolformer, which is based on a pretrained GPT-J model (Wang and Komatsuzaki, 2021) with 6.7B parameters” (PDF p. 2)
- Parisi, 2022, TALM (`parisi2022talm`; method; no page here). For: learning to use tools in a self-supervised way: the LM annotates a dataset with API calls, a loss filters them, and the LM is finetuned on them. Kept: A language model learns to use tools with a similar training goal, without people marking the right calls. Changed: The model learns this in general, while it goes on predicting ordinary text, and not only when it is tuned for one particular task. “Perhaps most closely related to our work ... is TALM (Parisi et al., 2022), an approach that ... uses a similar self-supervised objective for teach- ... ing a model to use a calculator and a search engine,” (PDF p. 10)

**Line of research**

- Using large language models with in-context learning to generate entire datasets from scratch (first step of the approach): Schick & Schütze 2021, Honovich 2022 (Unnatural Instructions), Wang 2022 (Self-Instruct).

**Source not named**

- Self-supervised loss that keeps only the API calls that help to predict later tokens: no source is named. The paper calls the training goal of TALM similar, but does not say that TALM filters calls in this way.

**Led to**

- [ToolGen](src-toolgen-2024.md) (method)

## Connections

- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: The approach of Toolformer is also applied to smaller models of the GPT-2 family, to see how the size of a language model affects its ability to gain from tools.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: Toolformer credits the GPT-3 paper for in-context learning. It shows a language model a few examples of tool calls so the model can suggest calls to add to the training text.
- [src-react-2022](src-react-2022.md) (compares-with) ReAct: Toolformer groups ReAct with methods that give the model examples in a task-specific prompt. Toolformer learns when and how to use tools through self-supervised training.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: Toolformer makes its training data by in-context learning: the language model is shown a few examples of tool calls written by people and then adds possible calls to a large collection of text.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: Toolformer uses a training score to identify which suggested tool calls help. This lets it learn to use tools without extensive human labelling.
- [tool-use](../concepts/tool-use.md) (applies) Tool use: The paper teaches a language model to call outside programs. It finds out which of these calls help the model to predict the text that follows, and then trains the model further on the useful ones.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-toolgen-2024](src-toolgen-2024.md) (led-to) ToolGen: A later paper whose core contribution grew out of this one.
- [src-agent-skills-2026](src-agent-skills-2026.md) (later-work) Agent skills for large language models: A later review that describes this work.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (later-work) The AI Scientist: A later paper that takes something from this work into its own.
- [src-gorilla-2023](src-gorilla-2023.md) (later-work) Gorilla: A later paper that sets itself beside this work.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that sets itself beside this work.
- [src-memgpt-2023](src-memgpt-2023.md) (later-work) MemGPT: A later paper that takes something from this work into its own.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that mentions this work.

## Common confusions

- **"Self-supervised" ≠ "no demonstrations".** Toolformer still needs a *handful* of human-written demonstrations per API to seed the sampling prompts. What is self-supervised is the **filtering/labelling**: which calls to keep is decided by the model's own loss, not by human labels.
- **The filter rewards loss reduction, not factual correctness.** A call is kept iff its result makes the *following real text* easier to predict (lower perplexity), not iff the tool returns a "correct" answer. Usually these align, but not always (the paper shows occasional useful "noise").
- **Toolformer (disabled) is not a separate model.** It is the *same finetuned weights* as Toolformer, with API calling switched off at decode time — used to separate gains from *finetuning on tool data* vs from *actually calling tools at inference*.
- **"At most one API call per input" and "no tool chaining" are limitations, not the design goal.** The single-call restriction is a decoding safeguard against loops; the inability to feed one tool's output into another is a genuine limitation (calls are sampled independently, so no chained examples exist in training data).
- **GPT-J's parameter count.** The paper states GPT-J has **6.7B** parameters; the model is publicly released under the name "GPT-J-6B" (the page reports the paper's figure verbatim).
- **GPT-2 model sizes differ from the [GPT-2](src-gpt-2-2019.md) page — both are correct.** Toolformer's scaling experiment (Figure 4) labels the four GPT-2-family models **124M / 355M / 775M / 1.6B** (the OpenAI *released-checkpoint* recounts), whereas the [GPT-2](src-gpt-2-2019.md) page reports **117M / 345M / 762M / 1542M** from the GPT-2 paper's own Table 2. These are the **same four models** under two reporting conventions — neither is an error; each page transcribes the counts stated by its own source.
- **$`\tau_s`$ vs $`\tau_f`$.** Two different thresholds: $`\tau_s`$ (sampling) decides *where* to consider a call; $`\tau_f`$ (filtering) decides *whether a call is kept* based on loss reduction.
- **Toolformer is broader than retrieval-augmented generation (RAG).** Two of its five tools — the Atlas question-answering system and the BM25 Wikipedia search — *are* retrievers, so Toolformer overlaps with RAG; but the contribution is different in kind: rather than always retrieving, the model **learns for itself when (and which) tool to call**, and several of its tools (calculator, calendar, machine translation) are not retrieval at all. The novelty is the self-supervised *decision to call a tool*, not retrieval per se.

## Glossary terms

- **API call (linearized)** — a tool invocation written inline as text, $`\texttt{<API>}\,a_c(i_c)\to r\,\texttt{</API>}`$, using special marker tokens so it can be interleaved with ordinary text.
- **Self-supervised loss filtering** — keeping a candidate call only if $`L_i^{-} - L_i^{+} \geq \tau_f`$, i.e., it reduces the model's weighted cross-entropy loss on the subsequent tokens.
- **$`\mathcal{C}`$ / $`\mathcal{C}^{*}`$** — the original plain-text corpus (a CCNet subset) and its API-call-augmented version.
- **GPT-J** — the 6.7B-parameter autoregressive (decoder-only transformer) LM used as the base model.
- **CCNet** — the web-crawl-derived language-modeling corpus used for training and augmentation.
- **LAMA** — a benchmark of cloze-style factual completions (SQuAD / Google-RE / T-REx subsets here).
- **Atlas** — the retrieval-augmented LM (finetuned on Natural Questions) used as the question-answering tool.
- **NLLB** — the 600M multilingual (200-language) machine-translation model used as the translation tool.
- **BM25** — the classical bag-of-words retrieval function used for the Wikipedia search tool.
- **DATESET** — a new template-generated dataset (introduced in this paper) of date-arithmetic questions requiring the current date.

## Quotes

> "In this paper, we show that LMs can teach themselves to use external tools via simple APIs and achieve the best of both worlds. We introduce Toolformer, a model trained to decide which APIs to call, when to call them, what arguments to pass, and how to best incorporate the results into future token prediction."

> "The use of tools should be learned in a self-supervised way without requiring large amounts of human annotations. This is important not only because of the costs associated with such annotations, but also because what humans find useful may be different from what a model finds useful."

> "an API call is helpful to M if providing it with both the input and the output of this call makes it easier for the model to predict future tokens, compared to not receiving the API call at all, or receiving only its input."

> "One such limitation is the inability of Toolformer to use tools in a chain (i.e., using the output of one tool as an input for another tool)." *(from §7 Limitations)*

## Open Questions

- **Tool chaining and interactivity.** The paper flags both as future work — could the sampling/filtering be extended to *sequences* of interdependent calls (e.g., calendar → QA), and to interactive tools (search-query reformulation, browsing)? How much of the GPT-3 gap on QA (Table 5) is attributable to the non-interactive search tool?
- **Iterating the bootstrap.** The method is sample-inefficient (>1M documents → only a few thousand useful calculator calls). Would iteratively re-applying the approach (bootstrapping on the improved model, as in related self-training) close that gap?
- **Cost-aware calling.** Toolformer ignores the compute/latency cost of a call when deciding to make it — how would a cost-penalised filter change tool selection?
- **Sensitivity to input phrasing (a §7 limitation).** The paper reports that Toolformer-trained models are *often sensitive to the exact wording of their input* when deciding whether or not to call an API — an unsurprising inheritance of LMs' general prompt-sensitivity. How robust is the learned call/no-call decision to paraphrase, and could the sampling/filtering step be made more phrasing-invariant?
- **Multilingual regression.** Why does finetuning on (English-heavy) CCNet *hurt* some languages (Table 6)? Is this specific to the corpus, or intrinsic to the augmentation?
- **Emergence threshold.** Tool-use ability emerges ~775M parameters (Figure 4) — is this threshold tool-dependent, and does it shift with better base models or richer demonstrations?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — [ingest] draft created (paper-ingest, lane s1). Identifiers verified two independent paths (PDF p.1 byline + arXiv): a1 Timo Schick (Meta AI Research; co-authors Dwivedi-Yu/Dessì/Raileanu/Lomeli/Zettlemoyer/Cancedda/Scialom), arXiv 2302.04761v1 [cs.CL] 9 Feb 2023, title exact-match. citation_key schick2023toolformer, year 2023 (arXiv v1; no venue stamped in source — later NeurIPS-2023 acceptance NOT asserted, faithful-to-source per reflexion2023/mae2021 precedent). 13-section page + tutor layer; every result table `-layout`-displaced in the extract → all numbers visually verified vs rendered PDF pp.5/6/7/8/9 + appendix Table 11 p.17. Tier-1 8/8 pass. Figures: 2 of 4 extracted (Fig 2 pipeline, Fig 4 scaling), both render-verified; Fig 1/3 are text/prompt boxes.
- 2026-07-01 — [paper-audit gate1+2] **passed (22aa5877)** — report `_meta/audit-reports/2026-07-01-2228-src-toolformer-2023.md`. Gate 1 (7 fresh-spawn opus D-rounds R1–R7): **0 Critical / 3 Major / ~8 Minor → needs-fix**; each Major got a blind Opus V-round on a different evidence path → **all 3 REAL** (R1 DATESET "9,400 templates"→7 templates generating 9,400 date questions, per rendered Table 11 Size-total; R7 omitted 5th §7 limitation [wording-sensitivity of the call/no-call decision] added; R5 GPT-2 param cross-page discrepancy [124/355/775M/1.6B released-checkpoint vs GPT-2-page 117/345/762/1542M Table-2] → reconciliation note, **no number changed**). FIX-1 (11 edits + 1 Lineage/Connections coherence harmonization) → blind fresh-spawn opus refuter **11/11 FAITHFUL, 0 unfaithful, no number altered**. Genuine Gate-2 codex(gpt-5.5)/GPT-5 (`codex exec --sandbox danger-full-access -m gpt-5.5`): **match=27 / 0 genuine mismatch / 0 extraction-suspect** — all result tables T2–T9 independently MATCH (corroborating the visual-render number check); the sole codex flag ID2 was a brief-gloss artifact ("FAIR" appeared only in the verification brief, never on the page; page asserts no affiliation, attributes only "Schick et al., 2023") → adjudicated not-a-page-mismatch vs the title-page render (paper says "Meta AI Research").
- 2026-07-01 — [promote] draft → audit-passed. Wrote the 5 AI-audit fields (audit_scope=facts-and-teaching / audited_on / audited_by=paper-audit-v0.7.1 / cross_model_verified_by=codex(gpt-5.5) / cross_model_verified_on); stripped the `## __ingest_review` block; index.md + log.md synced. Edit-conflict guard: page SHA-256 prefix 22aa587730054ad9 (sole writer).
- 2026-07-01 — [paper-audit gate3] **passed (0bc6a34c)** — report `_meta/audit-reports/2026-07-01-2252-src-toolformer-2023.md`. Gate 3 (3 blind fresh-spawn opus lenses, each re-read page+sources from disk, blind to the Gate-1+2 verdict and to each other): **0 Critical / 0 Major / 4 Minor → passed**. Lens A teaching-accuracy + analogy soundness (2 Minor), Lens B link/lineage resolution (2 Minor), Lens C cross-page coherence (**0 — clean**; 9/9 cross-page claims consistent/reconciled, no `## Knowledge Conflict` needed). Analogies verified flagged + caveated; all 17 wikilinks + both `lineage` keys resolve (Gorilla/ToolGen are valid forward-links per Convention 12; p49/p50 queued this lane); GPT-2 param-reconciliation note confirmed honest vs `src-gpt-2-2019`, ReAct contrast faithful vs `src-react-2022`. **FIX-2** (3 non-blocking teaching/cosmetic edits — L34 "millions"→documents; L40 "task-specific tool use" not "prompting"; L213/214 dropped redundant pipe aliases) applied, **no number/identifier/attribution altered**; B-Mn2 (lineage-frontmatter genealogical reading) documented no-fix (rationale already in prose L202).
- 2026-07-01 — [promote] audit-passed → ai-verified (gate3-id 0bc6a34c). Cleared the **AI-trust terminal** (§0): Gate 1 (adversarial) + Gate 2 (cross-model codex/GPT-5) + Gate 3 (teaching/coherence) all passed. PRESERVED the 5 AI-audit fields (unchanged, all 2026-07-01); `last_updated` 2026-07-01 = `audited_on` = `cross_model_verified_on` (no staleness flag); index.md + log.md synced.

</details>

