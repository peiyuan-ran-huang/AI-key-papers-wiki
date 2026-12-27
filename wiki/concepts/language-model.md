---
title: "Language model"
type: concept
tags: [language-model, NLP, LLM, transformer, pretraining, self-supervised, autoregressive, MLM, zero-shot, few-shot]
created: 2026-06-23
last_updated: 2026-12-24
status: cross-verified
sources: [radford2018gpt, radford2019gpt2, brown2020gpt3, devlin2019bert, raffel2020t5]
audit_scope: facts-and-teaching
audited_on: 2026-07-21
audited_by: paper-audit-v0.10.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. It passed its last audit on 2026-07-21, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language model

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the five `sources:` pages ([GPT-1](../sources/src-gpt-1-2018.md), [GPT-2](../sources/src-gpt-2-2019.md), [GPT-3](../sources/src-gpt-3-2020.md), [BERT](../sources/src-bert-2018.md), [T5](../sources/src-t5-2019.md)). The most important distinction the page draws — **autoregressive / left-to-right** language modelling (the GPT line) vs **masked / bidirectional** language modelling ([BERT](../sources/src-bert-2018.md)) — is itself a source-grounded claim (the BERT paper frames its masked LM precisely against the "unidirectional" left-to-right LM of OpenAI GPT).

## TL;DR
A language model assigns probabilities to text. In this vault, two concrete training objectives instantiate that idea: an **autoregressive** model factorises the joint probability of a token sequence and predicts each next token from the tokens before it (the [GPT-1](../sources/src-gpt-1-2018.md) / [GPT-2](../sources/src-gpt-2-2019.md) / [GPT-3](../sources/src-gpt-3-2020.md) line, a left-to-right [Transformer](../sources/src-transformer-2017.md) decoder); a **masked** language model hides a fraction of the tokens and predicts each one from *both-sided* context ([BERT](../sources/src-bert-2018.md), a bidirectional Transformer encoder). Both objectives are **self-supervised** — the "label" is just the text itself — which is why they can be trained on essentially unlimited unlabelled corpora and then [fine-tuned](fine-tuning.md) (or, for the largest autoregressive models, prompted) for downstream tasks.

## 🎓 For the newcomer

- **Intuition.** A language model is a model of *what text is likely*. The dominant way to build one is to turn ordinary text into a prediction game with no human labelling required: hide part of the text and train the model to fill it back in. The two flavours in this vault differ in *what* is hidden. An **autoregressive** model always hides "the next word" and must predict it from everything to its left — exactly the setup a next-word predictor (and a text *generator*) needs (the GPT papers). A **masked** model instead blanks out scattered words in the middle and predicts each from the words on *both* sides — better for *understanding* a sentence you already have in full ([BERT](../sources/src-bert-2018.md)'s "fill-in-the-blank" trick). Because the answer is always already in the text, you never need labelled examples to train the model — that is the self-supervision that makes web-scale pre-training possible.

- **Prerequisites** (each links to an existing vault page): [self-supervised-learning](self-supervised-learning.md) (the LM objective *is* a self-supervised objective — the label comes from the data itself); [the Transformer](../sources/src-transformer-2017.md) (every model on this page is a Transformer — the GPT line is its decoder, BERT its encoder, T5 its full encoder-decoder); [self-attention](self-attention.md) and [attention](attention.md) (the mechanism the Transformer is built from); [softmax](softmax.md) (the output over the vocabulary is a softmax); [fine-tuning](fine-tuning.md) (how a pre-trained LM is adapted to a task); [embedding-space](embedding-space.md) (tokens live as vectors). Helpful onward concepts: [in-context-learning](in-context-learning.md), [prompting](prompting.md), [zero-shot](zero-shot.md), [few-shot](few-shot.md).

- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). The two LM objectives map loosely onto two ways of **imputing a missing value**. *Autoregressive* modelling is like a **forward-only sequential fill-in**: predict each value using only the values "earlier" in the sequence, never looking ahead. *Masked* modelling is like **imputing a value from all the other observed variables at once** — the full-conditional view, conditioning on context on both sides (the BERT page itself draws this masked-LM ↔ imputation parallel, and contrasts both-sided vs forward-only conditioning). This is an analogy only: a language model is learning a single shared distribution over token sequences, not completing one dataset, and it deliberately *creates* the missingness (masking / next-token splitting) purely as a training signal.

- **Why it matters.** "Train a model only to predict text, then reuse it everywhere" is the organising idea behind the modern NLP papers in this vault. [GPT-1](../sources/src-gpt-1-2018.md) showed that *generatively pre-training* a Transformer LM and then fine-tuning it beat task-specific architectures on 9 of 12 tasks. [BERT](../sources/src-bert-2018.md) showed that a *bidirectional* masked LM, fine-tuned, set new state of the art on eleven NLP tasks. [T5](../sources/src-t5-2019.md) reframed *every* task as text-to-text so one LM could do them all. [GPT-2](../sources/src-gpt-2-2019.md) and [GPT-3](../sources/src-gpt-3-2020.md) showed that scaling an autoregressive LM lets it perform tasks *without* fine-tuning — zero-shot, then few-shot via [in-context learning](in-context-learning.md). The language model is thus the common substrate beneath all of them.

## What a language model is (the autoregressive objective)

The cleanest definition in the sources is [GPT-2](../sources/src-gpt-2-2019.md)'s framing of language modelling as **unsupervised distribution estimation**: factorise the joint probability of a token sequence autoregressively (its Eq. 1):

```math
p(x) = \prod_{i=1}^{n} p(s_n \mid s_1, \dots, s_{n-1})
```

*(Transcribed as the GPT-2 page records it: the source prints the product over $`i=1`$ to $`n`$ but writes the body with subscript $`n`$ — an overloaded index in the original; the intended meaning is the standard chain-rule factorisation $`\prod_i p(s_i \mid s_{<i})`$.)* [GPT-1](../sources/src-gpt-1-2018.md) states the same objective as the training likelihood it maximises over an unlabelled corpus $`\mathcal{U}`$, with a fixed context window $`k`$:

```math
L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)
```

In words: an **autoregressive** language model predicts each token given the tokens **before** it. Architecturally the GPT line realises this with a [Transformer](../sources/src-transformer-2017.md) **decoder** using **masked** self-attention, so that — as the [GPT-1](../sources/src-gpt-1-2018.md) page describes it — each token attends only to earlier tokens (left-to-right). The output is a [softmax](softmax.md) over the vocabulary; GPT-1 writes it as $`P(u) = \text{softmax}(h_n W_e^\top)`$, reusing the token-embedding matrix $`W_e`$.

A key property the sources emphasise: this objective is **self-supervised** — the supervisory signal is just "the next token," extracted from the raw text, so no labels are needed. [GPT-1](../sources/src-gpt-1-2018.md) calls its pre-training "generative" (the GPT-1 page notes the autoregressive LM objective is also a form of self-supervision); [GPT-3](../sources/src-gpt-3-2020.md)'s frontmatter and text classify the same family as `self-supervised`. (Autoregressive language modelling is thus one form of [self-supervised-learning](self-supervised-learning.md); masked language modelling is another.)

## The masked / bidirectional alternative (BERT)

[BERT](../sources/src-bert-2018.md) instantiates a *different* language-model objective. Instead of predicting the next token left-to-right, it pre-trains a **bidirectional** Transformer **encoder** with a **masked language model (MLM)**: randomly hide **15%** of the WordPiece tokens and predict each hidden token from **both** its left and right context. (Of the chosen 15%, the position is replaced by the `[MASK]` token 80% of the time, a random token 10%, and left unchanged 10% — to reduce the pre-train/fine-tune mismatch.) BERT predicts **only** the masked positions, not the whole input.

The BERT page is explicit about *why* a standard left-to-right LM cannot simply be made bidirectional: "bidirectional conditioning would allow each word to indirectly 'see itself'," letting the model trivially predict the target — the masking is the device that sidesteps this. BERT's motivating intuition, which the paper gives as an intuition and not as a result, is that a **deep bidirectional** model is strictly more powerful than the **left-to-right** (unidirectional) pre-training used by OpenAI GPT, and than the *shallow concatenation* of independent left-to-right and right-to-left models used by ELMo. This is the central source-grounded contrast of this page: **autoregressive / left-to-right (GPT)** vs **masked / bidirectional (BERT)** — same Transformer family, opposite directionality, opposite specialisation (generation vs understanding). BERT also adds a second pre-training task, **next-sentence prediction**, but that is a sentence-pair objective layered on top of the masked LM, not a third kind of language model.

## How the objective is reused — fine-tuning, text-to-text, and prompting

The sources show three ways a pre-trained language model is turned into a task-doer:

- **Fine-tuning** ([GPT-1](../sources/src-gpt-1-2018.md), [BERT](../sources/src-bert-2018.md)). Initialise from the pre-trained LM, add one small output layer, and update the parameters on labelled task data. GPT-1 keeps the LM objective *on* as an auxiliary term during fine-tuning ($`L_3 = L_2 + \lambda L_1`$, $`\lambda = 0.5`$); BERT fine-tunes *all* parameters with just one added layer. This is the [fine-tuning](fine-tuning.md) paradigm.
- **Text-to-text** ([T5](../sources/src-t5-2019.md)). Cast *every* task as "text in → text out" with a task-name prefix, so a single encoder-decoder Transformer, one maximum-likelihood loss, and one decoder serve all tasks. In T5's own controlled study, the **denoising** (BERT-style span-corruption) objective beat the plain left-to-right **LM** objective in *every* architecture it tested, and the encoder-decoder structure beat the decoder-only "language model" structure — a within-paper, apples-to-apples comparison of objectives and architectures.
- **In-context learning / prompting** ([GPT-2](../sources/src-gpt-2-2019.md), [GPT-3](../sources/src-gpt-3-2020.md)). For a large enough *autoregressive* LM, specify the task in natural language and let the frozen model continue — **no parameter or architecture modification**. [GPT-2](../sources/src-gpt-2-2019.md) (1.5B parameters) does this **zero-shot**, setting state of the art on 7 of 8 language-modelling datasets at publication while still underfitting its corpus. [GPT-3](../sources/src-gpt-3-2020.md) (175B) does it **few-shot**: an instruction plus a handful of in-context demonstrations, with **no gradient updates**, the adaptation happening entirely inside one forward pass — the capability the GPT-3 page names [in-context learning](in-context-learning.md) and that the zero-/few-shot interface is now (post-2020) simply called [prompting](prompting.md). The zero-to-few-shot gap *widens* with model size (larger models are better in-context learners).

## Common confusions
- **Autoregressive LM vs masked LM.** The single most important distinction on this page. An autoregressive ([GPT-1](../sources/src-gpt-1-2018.md)/[GPT-2](../sources/src-gpt-2-2019.md)/[GPT-3](../sources/src-gpt-3-2020.md)) model predicts the *next* token from *previous* tokens only (left-to-right, a Transformer **decoder**). A masked ([BERT](../sources/src-bert-2018.md)) model predicts a *blanked-out* token from *both-sided* context (bidirectional, a Transformer **encoder**), and predicts *only* the masked positions — which is why the BERT page notes MLM converges slightly slower than a left-to-right model (but begins to outperform it almost immediately) — the price of bidirectionality.
- **"Language model" is not one fixed architecture.** The GPT line uses a decoder only, BERT an encoder only. [T5](../sources/src-t5-2019.md) is an encoder-decoder trained with a denoising objective, and its page keeps the name "language model" for the decoder-only structure with which it is compared (see *Open questions*).
- **Self-supervised, not unsupervised in the loose sense.** The LM objective generates its own labels from the text (next token, or masked token). The sources variously call this "unsupervised" pre-training ([GPT-1](../sources/src-gpt-1-2018.md)'s framing / [GPT-2](../sources/src-gpt-2-2019.md)'s title) and "self-supervised" (the [GPT-3](../sources/src-gpt-3-2020.md)/[BERT](../sources/src-bert-2018.md)/[T5](../sources/src-t5-2019.md) frontmatter `paradigm`); both name the same "no human labels" property — see [self-supervised-learning](self-supervised-learning.md).
- **Fine-tuning vs prompting are different ways to *use* an LM.** [GPT-1](../sources/src-gpt-1-2018.md) and [BERT](../sources/src-bert-2018.md) *fine-tune* (update weights per task); [GPT-2](../sources/src-gpt-2-2019.md)/[GPT-3](../sources/src-gpt-3-2020.md) headline *prompting* with a frozen model (no weight update). GPT-2 *can* still be fine-tuned, but that is not its claim.
- **Zero-shot ([zero-shot](zero-shot.md)) vs few-shot ([few-shot](few-shot.md)).** GPT-2's headline is **zero-shot** (task specified by a prompt, no labelled examples). GPT-3 popularises **few-shot** (a handful of in-context demonstrations). Do not attribute "few-shot" to GPT-2 — the GPT-2 paper frames its results as zero-shot and never uses the term "few-shot."

## Connections

- [src-bert-2018](../sources/src-bert-2018.md) (grounded-in) BERT: The paper is the source for the second kind of language model: some words of a text are hidden, and the model learns to predict them from the words on both sides, not only from those before.
- [src-gpt-1-2018](../sources/src-gpt-1-2018.md) (grounded-in) GPT-1: The paper is the source for using a language model in two stages: it first learns from a large amount of raw text, and is then trained further on labelled examples of one particular task.
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (grounded-in) GPT-2: The paper is the source for what a language model is: a model that can give any text a probability, built up piece by piece. It also shows such a model doing tasks for which it was not explicitly trained.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper reports that a very large language model can take on a task from a written instruction or a few worked examples in its input, without being trained any further.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: The paper is the source for a comparison of two training goals: predicting a text from beginning to end, or restoring parts that are missing or damaged. The second gave better results on later tasks.
- [ehr-foundation-model](ehr-foundation-model.md) (related) EHR foundation model: Language models and health-record foundation models can both learn by predicting what comes next. In a health-record model the sequence can include diagnoses, test results, or clinical notes.
- [encoder-decoder](encoder-decoder.md) (related) Encoder and decoder: A language model can be built with an encoder, a decoder, or both. These parts determine how the network processes input and produces output.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: Fine-tuning is one way to put a language model to use: its training is continued on examples of one task, starting from what it has already learned from large amounts of text.
- [in-context-learning](in-context-learning.md) (related) In-context learning: In-context learning is an ability of large language models: they pick up a task from an instruction or a few examples in the text they are given, without being trained again.
- [prompting](prompting.md) (related) Prompting: Prompting is a way to use a finished language model without changing it: the task is written into the text that the model reads, and the model's continuation serves as the answer.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: Language models are usually trained by self-supervised learning: the words that have to be predicted come from the text itself, so nobody has to label the training data by hand.

## Open questions (declared gaps — not grounded in the five `sources:`)
- **A general formal definition of "language model."** Each source defines the objective inside its own architecture (autoregressive likelihood in GPT-1/GPT-2; masked-token prediction in BERT). A single, source-independent boxed definition of "language model" (e.g. covering n-gram or pre-neural LMs) is **not** grounded by these five pages.
- **The term "large language model" / "LLM."** None of these five pages is documented as coining or defining "LLM" as a term; the abbreviation appears in this page's `tags:` as a descriptor, not as a source-attributed claim. Its history is **not answerable** from these sources. (`LLM` is not yet a vault page.)
- **Encoder-decoder *as* a language model.** [T5](../sources/src-t5-2019.md) trains an encoder-decoder with a denoising objective and also benchmarks a decoder-only "language model" variant; whether "language model" should name the *encoder-decoder denoiser itself* (vs only the autoregressive/masked objectives) is a framing these sources do not settle.
- **Tokenisation and the probability-of-text foundations** are described *within* the individual source pages and are referenced here only in passing. For tokenisation (byte-level BPE, WordPiece/SentencePiece), see [tokenization](tokenization.md). For power-law scaling, see [scaling-laws](scaling-laws.md).
- **Decoding / generation procedures** (greedy, top-$`k`$, beam search) are used by the source papers but are not a topic this concept page grounds; they are not yet vault pages.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [language-model](language-model.md) forward-reference from in-context-learning, instruction-tuning. Source-grounded in radford2018gpt, radford2019gpt2, brown2020gpt3, devlin2019bert, raffel2020t5; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `ff941aabc73d`) + Gate-3 teaching/coherence **passed** (gate3-id `7253bd897207`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-language-model-nonsource-audit.md`.

</details>

