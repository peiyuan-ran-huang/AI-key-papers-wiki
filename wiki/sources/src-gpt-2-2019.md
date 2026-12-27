---
title: "Language models are unsupervised multitask learners (GPT-2)"
type: source
tags: [GPT, NLP, transformer, language-model, zero-shot, generative, scaling, decoder-only, webtext]
created: 2026-06-09
last_updated: 2026-12-24
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-11-03
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-03
sources: [radford2019gpt2]
citation_key: radford2019gpt2
url: "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf"
year: 2019
category: nlp
architecture_family: transformer
paradigm: generative
task: language-modeling
venue: "OpenAI (2019)"
key_innovation: "Shows that a single large autoregressive Transformer language model (1.5B params) trained on a large, diverse web corpus (WebText) begins to learn to perform many NLP tasks in a zero-shot setting — no fine-tuning or task-specific architecture — with performance improving log-linearly with model capacity."
lineage: [vaswani2017attention, radford2018gpt]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Language Models are Unsupervised Multitask Learners (2019)

*Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever (OpenAI). OpenAI, 2019 (the PDF itself carries no date and names no venue, so neither a month nor a publication status is recorded here; the paper makes preliminary code for the small model available, footnote 5). The largest model is named **GPT-2** in the paper.*

## TL;DR
GPT-2 is a scaled-up [GPT](src-gpt-1-2018.md)-style autoregressive [Transformer](src-transformer-2017.md) language model (a **decoder**-style stack by inheritance from GPT-1; the paper itself never calls GPT-2 a decoder — §2.3 describes "a Transformer (Vaswani et al., 2017) based architecture" that "largely follows the details of the OpenAI GPT model") whose central claim is that a sufficiently large LM, trained on a large and *diverse* enough corpus (**WebText** — 8M+ web documents, 40 GB), begins to perform downstream NLP tasks **zero-shot** — with **no parameter or architecture modification** and no task-specific fine-tuning. The task is simply specified in natural language (e.g., append `TL;DR:` to get a summary). The largest model, **GPT-2 (1.5B parameters)**, sets state of the art on **7 of 8** language-modeling datasets in a zero-shot setting (while still *underfitting* WebText), reaches **55 F1** on CoQA reading comprehension (matching/exceeding 3 of 4 baselines that used 127,000+ training examples), and performance improves **log-linearly with model capacity**. It is the bridge between GPT-1's fine-tuning paradigm and the few-shot prompting of [GPT-3](src-gpt-3-2020.md) *(the GPT-3/ChatGPT lineage is post-2019 context, not a claim of the paper — see "Why it mattered")*.

## 🎓 For the newcomer

- **Intuition.** [GPT-1](src-gpt-1-2018.md) showed you could pre-train a language model then *fine-tune* it (adjust its weights) for each task. GPT-2's bolder bet: if you make the model big enough and train it on enough *varied* text, it learns so much about language that you can just **ask it to do a task in plain words** — no weight changes at all. Because web text naturally contains demonstrations of tasks (the paper shows translations sitting in English articles), the paper's speculation is that a model trained to predict the next word over that text will begin to learn to *do* those tasks. Architecturally it largely follows GPT-1's left-to-right Transformer (a decoder-style stack — the vault's description via GPT-1; the paper does not call GPT-2 a decoder), with a few modifications, just much larger (up to **1.5 billion** parameters) and trained on a large, quality-filtered web corpus.

- **Prerequisites**: [GPT-1](src-gpt-1-2018.md) (the model GPT-2 scales up), [the Transformer](src-transformer-2017.md) (GPT-2 is a decoder-style stack of it, by inheritance from GPT-1), [language-model](../concepts/language-model.md) (autoregressive / next-token prediction), [self-attention](../concepts/self-attention.md), [tokenization](../concepts/tokenization.md) (byte-level BPE), [zero-shot](../concepts/zero-shot.md), [transfer-learning](../concepts/transfer-learning.md). Helpful background: what "zero-shot" means (no task-specific training examples) and how a prompt conditions a language model.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Zero-shot task transfer ≈ applying one general model off-the-shelf to a new population without re-fitting.* GPT-2 performing a task it was never explicitly trained for is **analogous to** taking a model fitted on a broad reference population and applying it directly to a new setting *without* recalibration — the *transportability* ideal. (GPT-1's headline method, by contrast, fine-tunes per task; its zero-shot behaviour was an analysis, not the method.)
  - *Specifying the task in natural language ≈ posing a different query to one flexible model rather than fitting a separate model per question.* Prompting with `TL;DR:` or `translate to french` is **analogous to** asking different estimands of a single rich joint model, instead of building a bespoke model for each question.
  - *Capacity → log-linear performance ≈ a dose–response relationship.* The abstract's "increasing it [the capacity of the language model] improves performance in a log-linear fashion across tasks" is **analogous to** a dose–response relationship — on the whole, more capacity ("dose") yields more capability ("response"), here roughly linearly in the log of size. It is not a clean monotonic curve: the paper calls its own experiments "much noisier across tasks" (§5), and on CBT common nouns the largest model scores slightly below the 762M one (93.30 vs 93.45, Table 3).

- **Why it mattered.** GPT-2 reframed transfer in NLP from *fine-tune-per-task* (GPT-1, BERT) toward *one big model, prompted* — suggesting (the paper's own word is "suggests") that scale and data diversity unlock surprising zero-shot capability, and that this capability improves with model size (log-linearly in the abstract's words, though the paper calls its scaling results "much noisier across tasks"). This "scaling" insight set the agenda for [GPT-3](src-gpt-3-2020.md) (which pushed to 175B parameters and few-shot in-context learning) and, downstream, the instruction-tuned chat models. GPT-2 was also an early flashpoint for AI-release norms (OpenAI initially staged the 1.5B model's release over concerns about misuse). *(The GPT-3 and instruction-tuned-model framing is later context and the staged release is outside-paper context; the source claims neither, and its only release statement is that preliminary code for the small model is available, footnote 5.)*

## Background
The dominant approach to NLP (and ML generally) was supervised learning on task-specific datasets — producing "narrow experts" that are "brittle and sensitive to slight changes in the data distribution" and task specification (§1). The paper's stated *suspicion* (its own hedge) is that single-task training on single-domain data is a major *contributor* to the lack of generalization, and it would like "to move towards more general systems which can perform many tasks – eventually without the need to manually create and label a training dataset for each one".

The paper connects two threads (§1): (1) the pre-training-then-transfer trend — word vectors → contextual RNN representations → "recent work suggests that task-specific architectures are no longer necessary and transferring many self-attention blocks is sufficient" (citing [Radford et al., 2018](src-gpt-1-2018.md) and [Devlin et al., 2018](src-bert-2018.md)); and (2) work that "demonstrated the promise of language models to perform specific tasks" (commonsense reasoning, sentiment) with minimal/no supervision. §2 (Approach) then frames learning a single task as estimating $`p(\text{output}\mid\text{input})`$, and a general system as modelling $`p(\text{output}\mid\text{input}, \text{task})`$ — where, crucially, language itself can specify the task, input, and output as one sequence of symbols (e.g., the sequence `(translate to french, english text, french text)`), an idea the paper illustrates with McCann et al. (2018): "as exemplified in McCann et al. (2018), language provides a flexible way to specify tasks, inputs, and outputs all as a sequence of symbols". Because the supervised objective is the same as the unsupervised LM objective evaluated on a subset of the sequence, "the global minimum of the unsupervised objective is also the global minimum of the supervised objective" — so language modeling is, in principle, able to learn the tasks of McCann et al. (2018) (tasks written as formatted sequences like the one above) "without the need for explicit supervision of which symbols are the outputs to be predicted". The paper calls this a "slightly toy setting": the problem "instead becomes whether we are able to, in practice, optimize the unsupervised objective to convergence", and preliminary experiments found that sufficiently large LMs can perform multitask learning "in this toy-ish setup but learning is much slower than in explicitly supervised approaches". The paper calls the move from that well-posed setup to the messiness of "language in the wild" "a large step", and offers learning tasks from natural text only as its speculation (see `## Method`). Among earlier findings the paper calls one "inspirational to our work": "the observation of Liu et al. (2018) that a model trained to generate Wikipedia articles also learned to translate names between languages" (§5). It does not say that its model or method was taken from there.

## Method
**Core idea (§2).** Language modelling as unsupervised distribution estimation: factorize the joint probability of a sequence of symbols autoregressively (Eq. 1):

```math
p(x) = \prod_{i=1}^{n} p(s_n \mid s_1, \dots, s_{n-1})
```

*(Transcribed verbatim: the source prints the product over $`i = 1`$ to $`n`$ but writes the body with subscript $`n`$ — i.e. $`p(s_n \mid s_1, \dots, s_{n-1})`$ — an overloaded index in the original; the intended meaning is the standard chain-rule factorization $`\prod_i p(s_i \mid s_{<i})`$.)*

The paper's speculation (§2) is that a language model with sufficient capacity "will begin to learn to infer and perform the tasks demonstrated in natural language sequences in order to better predict them"; if it can, it is "in effect, performing **unsupervised multitask learning**". It tests this "by analyzing the performance of language models in a zero-shot setting on a wide variety of tasks" — **zero-shot** meaning, in §1's words, "without any parameter or architecture modification."

**Training data — WebText (§2.1).** A new web scrape emphasizing document quality: all outbound links from **Reddit** that received at least **3 karma** ("a heuristic indicator for whether other users found the link interesting, educational, or just funny"), giving **45 million links**. After extracting text (Dragnet + Newspaper extractors), de-duplicating, and heuristic cleaning, WebText contains **slightly over 8 million documents** for **40 GB of text**. Wikipedia documents were **removed** ("since it is a common data source for other datasets and could complicate analysis due to overlapping training data with test evaluation tasks"). This preliminary version excludes links created after **December 2017**.

**Input representation — byte-level BPE (§2.2).** Byte Pair Encoding operating on **bytes** (base vocabulary of **256**) rather than Unicode code points, so the model can assign a probability to *any* string. BPE is prevented from merging across character categories (with an exception for spaces) to avoid wasting vocabulary on punctuation-variant duplicates of common words.

**Model (§2.3).** A "[Transformer](src-transformer-2017.md) … based architecture" (decoder-style by inheritance from GPT-1; §2.3 does not say "decoder") that "largely follows the details of the OpenAI GPT model ([Radford et al., 2018](src-gpt-1-2018.md))" with modifications:
- **Layer normalization moved to the input** of each sub-block (pre-activation style, cf. He et al. 2016), plus an **additional layer norm after the final self-attention block**.
- A **modified initialization** accounting for residual accumulation with depth: residual-layer weights are scaled at initialization by $`1/\sqrt{N}`$, where $`N`$ is the number of residual layers.
- **Vocabulary expanded to 50,257**; **context size increased from 512 to 1024** tokens; **batch size 512**.

**Four model sizes (§3, Table 2)** — trained with approximately log-uniformly spaced sizes:

| Parameters | Layers | $`d_{\text{model}}`$ |
|---|---|---|
| 117M | 12 | 768 |
| 345M | 24 | 1024 |
| 762M | 36 | 1280 |
| **1542M** | **48** | **1600** |

*(Bold marks GPT-2's row here and in the language-modeling table below, plus the one column there, 1BW, where the prior SOTA beats it, and only GPT-2's row label in the summarization table; this is the page's emphasis, not a copy of the paper's own bolding.)*

The **117M** model is equivalent to the original [GPT](src-gpt-1-2018.md); the **345M** model matches the largest [BERT](src-bert-2018.md); the largest, **1542M (≈1.5B)**, is **GPT-2** — "over an order of magnitude more parameters than GPT." Each model's learning rate was tuned for best perplexity on a 5% held-out WebText sample; **all four still underfit WebText**.

## Results
All results are **zero-shot** (no training or fine-tuning), transcribed verbatim from the source (Tables 2–4 visually verified against the source PDF; Tables 3–4 required de-displacement from a `pdftotext -layout` row-shift artifact).

**Language modeling (§3.1; Table 3, zero-shot).** GPT-2 (1542M) sets SOTA on **7 of the 8** LM datasets in a zero-shot setting (all but the One Billion Word Benchmark, which the paper says is "likely due to a combination of it being both the largest dataset and having some of the most destructive pre-processing - 1BW's sentence level shuffling removes all long-range structure"). Per-model results:

| Model | LAMBADA (PPL) | LAMBADA (ACC) | CBT-CN (ACC) | CBT-NE (ACC) | WikiText2 (PPL) | PTB (PPL) | enwik8 (BPB) | text8 (BPC) | WikiText103 (PPL) | 1BW (PPL) |
|---|---|---|---|---|---|---|---|---|---|---|
| prior SOTA | 99.8 | 59.23 | 85.7 | 82.3 | 39.14 | 46.54 | 0.99 | 1.08 | 18.3 | **21.8** |
| 117M | 35.13 | 45.99 | 87.65 | 83.4 | 29.41 | 65.85 | 1.16 | 1.17 | 37.50 | 75.20 |
| 345M | 15.60 | 55.48 | 92.35 | 87.1 | 22.76 | 47.33 | 1.01 | 1.06 | 26.37 | 55.72 |
| 762M | 10.87 | 60.12 | 93.45 | 88.0 | 19.93 | 40.31 | 0.97 | 1.02 | 22.05 | 44.575 |
| **1542M (GPT-2)** | **8.63** | **63.24** | **93.30** | **89.05** | **18.34** | **35.76** | **0.93** | **0.98** | **17.48** | 42.16 |

(Invertible de-tokenizers, removing tokenization/pre-processing artifacts, gave "gains of 2.5 to 5 perplexity"; the paper says they "can be thought of as a simple form of domain adaptation".) Large gains appear on small datasets (Penn Treebank, WikiText-2) and long-range-dependency datasets (LAMBADA, CBT). GPT-2 remains "significantly worse than prior work" on 1BW.

**Children's Book Test (§3.2).** New SOTA: **93.3%** on common nouns, **89.1%** on named entities (validation set, since one CBT test book is in WebText).

**LAMBADA (§3.3).** GPT-2 improves SOTA **perplexity** from **99.8 → 8.6**; it also increases the **accuracy of LMs on this test** from **19% → 52.66%** (note: 19% was the prior *LM* accuracy, Dehghani et al. 2018 — *not* the overall SOTA accuracy, which was 59.23%, Hoang et al. 2018, under a restricted-prediction setting). With a stop-word filter (approximating the constraint "that the word must be the final of the sentence") accuracy reaches **63.24%** — improving the overall SOTA on this task by **4%**. The previous SOTA used "a different restricted prediction setting where the outputs of the model were constrained to only words that appeared in the context"; for GPT-2 "this restriction is harmful rather than helpful since 19% of answers are not in context". The paper uses "a version of the dataset without preprocessing".

**Winograd Schema Challenge (§3.4).** GPT-2 improves SOTA accuracy by **7%**, reaching **70.70%**. The text names both scorings but does not say which one the 70.70% uses; on Figure 3, which plots both full and partial scoring, 70.70% is the partial-scoring curve at 1542M, and the full-scoring curve ends lower (about 67, read from the figure) but still above the SOTA line. The dataset is small (only 273 examples), so the paper recommends "reading Trichelair et al. (2018) to help contextualize this result".

**Reading comprehension — CoQA (§3.5).** Greedy decoding (conditioned on the document, conversation history, and a final `A:` token) reaches **55 F1** on the dev set — matching or exceeding **3 of 4** baseline systems *without using the 127,000+ manually collected QA pairs* they were trained on. The supervised SOTA (a BERT-based system) nears the **89 F1** of humans. "[S]ome inspection of its answers and errors suggests GPT-2 often uses simple retrieval based heuristics" (e.g., answer a *who* question with a name from the document).

**Summarization — CNN/Daily Mail (§3.6; Table 4, ROUGE F1).** Induced by appending `TL;DR:` then top-$`k`$ ($`k=2`$) sampling 100 tokens; the paper uses "the first 3 generated sentences in these 100 tokens as the summary":

| Method | R-1 | R-2 | R-L | R-AVG |
|---|---|---|---|---|
| Bottom-Up Sum (SOTA) | 41.22 | 18.68 | 38.34 | 32.75 |
| Lede-3 | 40.38 | 17.66 | 36.62 | 31.55 |
| Seq2Seq + Attn | 31.33 | 11.81 | 28.83 | 23.99 |
| **GPT-2 TL;DR:** | 29.34 | 8.27 | 26.58 | 21.40 |
| Random-3 | 28.78 | 8.63 | 25.52 | 20.98 |
| GPT-2 no hint | 21.58 | 4.03 | 19.47 | 15.03 |

The paper's qualitative verdict has two halves: "[W]hile qualitatively the generations resemble summaries, as shown in Table 14, they often focus on recent content from the article or confuse specific details" (such as how many cars were involved in a crash). On the commonly reported ROUGE 1,2,L metrics GPT-2's summaries "only begin to approach the performance of classic neural baselines" and "just barely outperforms selecting 3 random sentences" (in Table 4 it is above Random-3 on R-1, R-L and R-AVG but below it on R-2, 8.27 vs 8.63); removing the `TL;DR:` hint drops the aggregate metric by **6.4 points** — showing the natural-language hint *invokes* task-specific behavior.

**Translation (§3.7).** Seeded with example pairs of the format `english sentence = french sentence`: **5 BLEU** on WMT-14 En→Fr, "slightly worse than a word-by-word substitution with a bilingual lexicon inferred in previous work on unsupervised word translation"; **11.5 BLEU** on Fr→En, which "outperforms several unsupervised machine translation baselines" but "is still **much worse** than the **33.5 BLEU** of the current best unsupervised machine translation approach" (current at publication) — the Fr→En result is notable since non-English pages were deliberately filtered from WebText.

**Question answering — Natural Questions (§3.8).** As in translation, the model's context is seeded with example question–answer pairs, which helps it infer the dataset's short-answer style. GPT-2 answers **4.1%** of questions correctly (exact match). The paper's comparison point is the smallest model, which does not exceed the **1.0%** accuracy of a simple baseline returning the most common answer for each question type; GPT-2 answers "**5.3 times** more questions correctly". It reaches **63.1%** accuracy on the **1%** of questions it is most confident in. Still "much, much, worse" than the 30–50% of dedicated open-domain QA systems.

**Generalization vs memorization (§4; Table 6).** 8-gram overlap analysis (via Bloom filters) shows common LM test sets have **1–6% overlap** with WebText train (average **3.2%**), against an average **5.9%** overlap with their *own* training sets; "for most datasets we do not notice significantly larger overlaps than those already existing between standard training and test sets" (the paper names no exceptions; reading Table 6, only WikiText-2, 1.63% vs 0.66%, and text8, 3.94% vs 2.34%, overlap more with WebText train than with their own training split). Per task (§4): for the Winograd Schema Challenge only 10 schemata had any 8-gram overlap with WebText train, 2 of them spurious, and of the remaining 8 only 1 "appeared in any contexts that gave away the answer"; for CoQA about 15% of news-domain documents are already in WebText and the model performs about 3 F1 better on these (a gain of about 0.5–1.0 F1 across the 5 domains), though no CoQA training questions or answers are in WebText because CoQA was released after WebText's link cutoff; on LAMBADA the average overlap is 1.2%, and excluding every example with any overlap shifts perplexity from 8.6 to 8.7 and accuracy from 63.2% to 62.9%. The paper's summary: "our analysis suggests that data overlap between WebText training data and specific evaluation datasets provides a small but consistent benefit to reported results." WebText train and test perplexity improve together with model size (Figure 4), which the paper says "suggests even GPT-2 is still underfitting on WebText in many ways". Its appendix also reports "some memorizing behavior in GPT-2 on longer strings that are repeated many times in the dataset such as famous quotes or speeches" (§8.2; conditioned on the opening of the Gettysburg Address, which occurs about 40 times in WebText, an argmax decode recovers the speech), and adds a robustness caveat (§8.4): the model is "capable of handling out of distribution contexts, but the quality of these samples is generally lower."

## Figures
> Figure images extracted **2026-06-09** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`) from the **full 24-page source PDF** — the manifest's `source_pdf` is `raw/papers/src-gpt-2-2019.pdf`. **Backend note:** Docling's *default* `docling_parse` backend cannot convert this file — it dies with `std::bad_alloc` while preprocessing the appendix sample-generation pages (pp. 20–24), which combine very heavy generated-text sample tables with pathological *recursive-dictionary* PDF structures (poppler floods `Found recursive dicts` warnings on this file), exhausting Docling's page-bitmap preprocessing memory; because the whole conversion then aborts, `--no-abort-on-error` cannot simply skip the bad pages. The extractor was therefore run with `--pdf-backend pypdfium2` (the PDFium engine), which parses those pages cleanly and processes the **real PDF in full** — so `source_pdf` faithfully references `raw/papers/src-gpt-2-2019.pdf` (the manifest also records `pdf_backend: pypdfium2`). All **five** figures (Figs 1–4 on pp. 2/5/6/9; Fig 5 on p. 13) carry Docling Tier-1 captions and were **visually verified** against their captions. Docling also detected 11 tables (not copied to the manifest; v0.1 limitation) — Tables 2–4 are transcribed in `## Method`/`## Results`, Table 6 is summarised (two of its cell pairs) in `## Results` §4, and Table 5 (the 30 most confident Natural Questions answers) is not transcribed.

- **Figure 1 — Zero-shot task performance of WebText LMs as a function of model size** (p.2). Four panels — Reading Comprehension (CoQA, F1), Translation (WMT-14 Fr-En, BLEU), Summarization (CNN/Daily Mail, avg ROUGE-1,2,L), Question Answering (Natural Questions, accuracy) — performance generally rising with model size (117M → 1542M; the Summarization panel is roughly flat above 345M), with baseline reference lines.
  ![Figure 1 — four zero-shot task panels, performance rising with model size, vs baselines](../figures/src-gpt-2-2019/fig-01-page-2.png)
  *Source: Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — Performance on the Children's Book Test as a function of model capacity** (p.5). Common-nouns and named-entities accuracy curves both improving with model size (common nouns dip slightly at the last step, 93.45 → 93.30 in Table 3); in the paper's words, performance "closes the majority of the gap to human performance on this test".
  ![Figure 2 — CBT accuracy vs model size, approaching human performance](../figures/src-gpt-2-2019/fig-02-page-5.png)
  *Source: Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — Performance on the Winograd Schema Challenge as a function of model capacity** (p.6). Full-scoring and partial-scoring accuracy curves rising above the SOTA reference line with model size.
  ![Figure 3 — Winograd Schema accuracy vs model size (full vs partial scoring)](../figures/src-gpt-2-2019/fig-03-page-6.png)
  *Source: Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — Performance of LMs trained on WebText as a function of model size** (p.9). WebText train and test perplexity both decreasing with size (train slightly below test) — the curves track together, which the paper says "suggests even GPT-2 is still underfitting on WebText in many ways".
  ![Figure 4 — WebText train vs test perplexity decreasing with model size](../figures/src-gpt-2-2019/fig-04-page-9.png)
  *Source: Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — CDF of percentage 8-gram overlap with the WebText training set** (p.13, Appendix A). Empirical CDF for the WebText test set ("real") and for GPT-2's generated samples ("conditioned on WebText test set", top-*k* truncated sampling, *k* = 40). Most samples have <1% overlap (over 30% have none), whereas the test set's median overlap is 2.6% — generations overlap with training text *less* than held-out real text does; in the paper's words the analysis suggests "GPT-2 repeats text from the training set less often then the baseline rate of held-out articles" (§8.2, which also reports memorizing of strings repeated many times in WebText, such as famous speeches) (cf. the §4 8-gram analysis, where common LM benchmarks' test sets average 3.2% overlap with WebText train vs 5.9% with their own training splits).
  ![Figure 5 — empirical CDF of 8-gram overlap with WebText: the samples curve (blue) sits above the real test-set curve (orange), i.e. lower overlap](../figures/src-gpt-2-2019/fig-05-page-13.png)
  *Source: Radford et al. (2019), "Language Models are Unsupervised Multitask Learners", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Zero-shot task transfer from a large, diversely-trained language model — no fine-tuning, no task-specific architecture.** Where [GPT-1](src-gpt-1-2018.md) pre-trained then fine-tuned per task, GPT-2 shows that scaling the same Transformer LM (to 1.5B parameters) and training on a large, diverse web corpus (WebText) makes the model begin to learn to perform many tasks *directly*, with the task specified in natural language (a prompt). The supporting pieces: byte-level BPE (so any string is model-able), WebText (quality-filtered via Reddit karma), and a few architectural modifications (layer normalization moved to each sub-block's input; a $`1/\sqrt{N}`$ residual-weight init scaling, which "accounts for the accumulation on the residual path with model depth"). The headline empirical finding is that capacity drives capability — performance improves **log-linearly with model size** — an observation later scaling work built on (post-2019 context). The paper's own verdict is measured (§6): on reading comprehension GPT-2 "is competitive with supervised baselines in a zero-shot setting", but on tasks such as summarization, "while it is qualitatively performing the task, its performance is still only rudimentary according to quantitative metrics", and "in terms of practical applications, the zero-shot performance of GPT-2 is still far from use-able." It adds that "[T]here are undoubtedly many practical tasks where the performance of GPT-2 is still no better than random", and that even on question answering and translation "language models only begin to outperform trivial baselines when they have sufficient capacity."

## Lineage

**Grew out of**

- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: GPT-2, a Transformer language model. Kept: The Transformer, a type of neural network, is kept as the basis of the model. Changed: The paper uses the design of the earlier OpenAI GPT model with a few modifications, among them a larger amount of text that the model can take in at once. “We use a Transformer (Vaswani et al., 2017) based architecture for our LMs.” (PDF p. 4)
- [GPT-1](src-gpt-1-2018.md) (`radford2018gpt`; method). For: GPT-2, a Transformer language model. Kept: the details of the GPT architecture, a Transformer used as a language model. Changed: layer normalisation moved and one added, a modified initialisation, larger vocabulary, context and model size; the model is used without fine-tuning. “The model largely follows the details of the OpenAI GPT model (Radford et al., 2018)” (PDF p. 4)

**Source not named**

- WebText: the idea of using links that people shared on a social platform as a filter for quality is given without a source.

**Led to**

- [T5](src-t5-2019.md) (idea)
- [GPT-3](src-gpt-3-2020.md) (method)
- [Delphi-2M](src-delphi-2m-2025.md) (method)

## Connections

- [src-gpt-1-2018](src-gpt-1-2018.md) (builds-on) GPT-1: GPT-2 keeps most details of the first GPT, a Transformer trained as a language model, and changes a few of them, such as where the layers are normalised. The new model is used on tasks directly, without further training for each task.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: GPT-2 builds on the Transformer’s attention-based design to create a language model trained on web text.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: The paper sets the size of one of its models beside BERT, names a system based on BERT as the best supervised one on a reading test, and leaves open whether GPT-2 can make up for reading text in one direction only.
- [src-seq2seq-2014](src-seq2seq-2014.md) (compares-with) Seq2Seq: GPT-2's summaries of news articles are measured against those of a Seq2Seq model, one of the classic neural systems whose scores GPT-2 only begins to approach.
- [language-model](../concepts/language-model.md) (applies) Language model: GPT-2 is a language model: it is trained to predict text from the text before it. The paper asks whether such a model, if large enough and trained on varied text, begins to perform other tasks as well.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: The paper tries its language models on tasks such as question answering, summarisation and translation in a zero-shot setting: the model is not trained or changed for the task, and only the text it is given shows what is wanted.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: GPT-2 uses self-attention as part of its Transformer architecture. The paper adds a normalisation step after the final self-attention block.
- [tokenization](../concepts/tokenization.md) (related) Tokenization: GPT-2 splits text into pieces using byte pair encoding adapted to work on bytes. This lets the model assign a probability to any text represented in Unicode.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-delphi-2m-2025](src-delphi-2m-2025.md) (led-to) Delphi-2M: A later paper whose core contribution grew out of this one.
- [src-gpt-3-2020](src-gpt-3-2020.md) (led-to) GPT-3: A later paper whose core contribution grew out of this one.
- [src-t5-2019](src-t5-2019.md) (led-to) T5: A later paper whose core contribution grew out of this one.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that takes something from this work into its own.
- [src-dall-e-2021](src-dall-e-2021.md) (later-work) DALL-E: A later paper that mentions this work.
- [src-dpo-2023](src-dpo-2023.md) (later-work) DPO: A later paper that takes something from this work into its own.
- [src-elf-2026](src-elf-2026.md) (later-work) ELF: A later paper that takes something from this work into its own.
- [src-embedding-inversion-2023](src-embedding-inversion-2023.md) (later-work) Embedding inversion: A later paper that sets itself beside this work.
- [src-flashattention-2022](src-flashattention-2022.md) (later-work) FlashAttention: A later paper that takes something from this work into its own.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that sets itself beside this work.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that mentions this work.
- [src-lora-2021](src-lora-2021.md) (later-work) LoRA: A later paper that takes something from this work into its own.
- [src-mochiagent-2026](src-mochiagent-2026.md) (later-work) MoChiAgent: A later paper that takes something from this work into its own.
- [src-programmable-protein-design-2026](src-programmable-protein-design-2026.md) (later-work) Programmable design of functional proteins: A later paper that takes something from this work into its own.
- [src-rag-2020](src-rag-2020.md) (later-work) RAG: A later paper that sets itself beside this work.
- [src-roberta-2019](src-roberta-2019.md) (later-work) RoBERTa: A later paper that takes something from this work into its own.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (later-work) Scaling laws for neural language models: A later paper that takes something from this work into its own.
- [src-self-consistency-2022](src-self-consistency-2022.md) (later-work) Self-consistency: A later paper that takes something from this work into its own.
- [src-toolformer-2023](src-toolformer-2023.md) (later-work) Toolformer: A later paper that takes something from this work into its own.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that takes something from this work into its own.

## Common confusions
- **GPT-2 vs GPT-1: zero-shot vs fine-tuning.** GPT-1 *fine-tunes* ([fine-tuning](../concepts/fine-tuning.md): updates weights) for each task; GPT-2's headline result is **zero-shot** — the same frozen model performs tasks specified by a natural-language prompt, "without any parameter or architecture modification." (GPT-2 *can* still be fine-tuned, but that is not the paper's claim.)
- **GPT-2 vs GPT-3: zero-shot vs few-shot.** GPT-2's headline results are **zero-shot** (the task is specified by a prompt, but no labelled examples are given for most tasks). [GPT-3](src-gpt-3-2020.md) later popularizes **few-shot [in-context learning](../concepts/in-context-learning.md)** (a handful of examples placed in the prompt; see [few-shot](../concepts/few-shot.md) and [prompting](../concepts/prompting.md)). Don't attribute "few-shot" to GPT-2 — though note its translation (§3.7) and question-answering (§3.8) experiments do seed the prompt with example pairs (`english sentence = french sentence`; question–answer pairs), a structural precursor to few-shot; the paper itself never uses the term "few-shot" and frames its results as zero-shot.
- **GPT-2 did not invent telling a model its task as part of the input.** The paper makes no such claim: it says that a model conditioned on both the input and the task "has been variously formalized in multitask and meta-learning settings", and names McCann et al. (2018) as an example of specifying tasks in language (§2).
- **"GPT-2" = the 1.5B model specifically.** The paper trains four sizes (117M/345M/762M/1542M); "GPT-2" names the **largest (1542M ≈ 1.5B)**. The 117M model equals the original GPT; the 345M matches the largest BERT.
- **Byte-level BPE ≠ character-level or word-level.** GPT-2's tokenizer operates on **bytes** (base vocab 256), so it can assign a probability to any Unicode string. The paper calls BPE in general "a practical middle ground between character and word level language modeling" (§2.2). Its byte-level version needs a base vocabulary of only 256 instead of the "over 130,000" a code-point BPE would need, and in the paper's words lets it "combine the empirical benefits of word-level LMs with the generality of byte-level approaches".
- **WebText ≠ Common Crawl.** WebText is a *quality-filtered* scrape (outbound Reddit links with ≥3 karma), deliberately different from a raw Common Crawl dump; Wikipedia was removed to avoid evaluation-data contamination.
- **Same architecture family as BERT, opposite use.** Both descend from the Transformer, but GPT-2 is a left-to-right **decoder**-style model (the vault's term, by inheritance from GPT-1) used **generatively/zero-shot**; BERT is a bidirectional **encoder** fine-tuned discriminatively.

## Glossary terms
- **GPT-2** — the 1.5B-parameter (1542M) largest model of this paper; an autoregressive Transformer LM (decoder-only by inheritance from GPT-1's design).
- **Zero-shot task transfer** — performing a task with no task-specific training examples and no weight updates; the task is specified in the input (e.g., a prompt).
- **WebText** — the paper's training corpus: text from 8M+ outbound-Reddit-link documents (≥3 karma), 40 GB, Wikipedia removed.
- **Byte-level BPE** — Byte Pair Encoding over raw bytes (base vocabulary 256), able to represent any string; final vocab 50,257.
- **Unsupervised multitask learning** — the paper's framing, stated as its speculation: a language model with sufficient capacity, trained only to predict text, will begin to learn to perform the tasks demonstrated within that text. ("Unsupervised" is the paper's word, as in "unsupervised distribution estimation" (§2); the vault's [self-supervised-learning](../concepts/self-supervised-learning.md) page files the same kind of next-word-prediction objective, in GPT-1, under *self-supervised* learning. The two words name one objective here, not two methods.)
- **TL;DR: trick** — appending `TL;DR:` after an article to induce summarization behavior from the LM (a natural-language task hint).
- **Log-linear scaling** — performance improving roughly linearly in the logarithm of model size across tasks.
- **Context size** — the maximum sequence length (increased from 512 in GPT-1 to 1024 here).

## Quotes
> We demonstrate that language models begin to learn these tasks without any explicit supervision when trained on a new dataset of millions of webpages called WebText. *(Abstract, p.1)*

> Our largest model, GPT-2, is a 1.5B parameter Transformer that achieves state of the art results on 7 out of 8 tested language modeling datasets in a zero-shot setting but still underfits WebText. *(Abstract, p.1)*

> We demonstrate language models can perform down-stream tasks in a zero-shot setting – without any parameter or architecture modification. *(§1 Introduction, p.2)*

> The capacity of the language model is essential to the success of zero-shot task transfer and increasing it improves performance in a log-linear fashion across tasks. *(Abstract, p.1)*

## Open Questions
- GPT-2 "still underfits WebText" even at 1.5B parameters (Figure 4) — how far does the log-linear scaling continue? (Revisit with [GPT-3](src-gpt-3-2020.md), which scales to 175B and adds few-shot prompting.)
- Zero-shot translation emerges (11.5 BLEU Fr→En) despite non-English pages being filtered out of WebText — how much cross-lingual signal leaks through "naturally occurring demonstrations"? The paper finds only ~10 MB of French in WebText.
- Where is the ceiling with fine-tuning? The paper writes that "it is not clear where the ceiling is with finetuning" and plans to investigate fine-tuning on benchmarks such as decaNLP and GLUE, "especially since it is unclear whether the additional training data and capacity of GPT-2 is sufficient to overcome the inefficiencies of uni-directional representations demonstrated by BERT" (§6).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-09 — figure backfill: **Figure 5** (appendix 8-gram-overlap CDF, p.13) added — extracted via the vetted Docling sidecar from a **pp. 1–13 subset** (the full 24-page PDF crashes Docling with `std::bad_alloc` on pp. 20–24 — heavy generated-text tables plus poppler-confirmed recursive-dictionary structures). Manifest regenerated by the extractor (5 figures, all Tier-1 captions; Fig 5 image **visually verified** against its caption + the source PDF p.13); `## Figures` note updated + a Figure-5 block added; the resolved Open-Questions backfill note removed. **Residual (documented limitation):** the manifest `source_pdf` still references a transient subset path (`(local working file)`), not `raw/papers/src-gpt-2-2019.pdf` — a literal real-PDF value would require an extraction the Docling crash blocks, and the manifest is never hand-edited (Convention 11); the subset is reproducible from the real PDF (pp. 1–13). Status stays `ai-verified`; no factual content changed beyond adding a previously-missing, source-verbatim, visually-verified figure; the four AI-audit fields are preserved.
- [maintenance] 2026-06-09 — **`source_pdf` provenance resolved** (supersedes this day's earlier residual, above). The figure extraction was re-run on the **real full 24-page PDF** by teaching the vetted extractor an optional `--pdf-backend` pass-through (`extract-figures.py` → `0.4-aikp.2`, L3-QC'd with two isolated counterfactual subagents) and invoking `--pdf-backend pypdfium2`: the PDFium engine parses the recursive-dict appendix pages that crash the default `docling_parse` backend, so Docling now converts the whole document. The manifest was regenerated by the extractor (never hand-edited, Convention 11): `source_pdf` = `raw/papers/src-gpt-2-2019.pdf`, `pdf_backend: pypdfium2`, `wrapper_version: 0.4-aikp.2`; the same 5 figures with identical bboxes and page numbers, all Tier-1 captions (Fig 5's caption is now slightly *more* faithful — `top-k`, not the prior `topk`); Fig 5 image re-verified visually. No paper-fact, number, or figure content changed; status stays `ai-verified`, the four AI-audit fields preserved; the `## Figures` note updated accordingly.
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-gpt-2-2019-reverify.md`). All numbers (Tables 2–4 cell-by-cell, CBT/LAMBADA/Winograd/CoQA/translation/QA metrics, Fig 5 caption), figures, and metadata re-verified clean. 5 fidelity fixes applied, each verified against PDF/extract: (1) Background — restored the source's hedge + weaker term: "argues … major cause" → "*suspicion* … major *contributor*" (§1: "Our suspicion is that … a major contributor to the lack of generalization"); (2) §3.3 LAMBADA — corrected a claim-calibration error that labelled the 19% prior-LM accuracy as "SOTA": separated SOTA *perplexity* (99.8→8.6) from the *LM accuracy* increase (19%→52.66%) and noted the actual SOTA accuracy was 59.23% (Hoang et al. 2018), while keeping the verified "+4% overall SOTA" for the 63.24% stop-word-filter result; (3) §3.1 — "Largest gains" → "Large gains" (source: "Large improvements are noticed on small datasets"); (4) §3.8 QA — restored the source's third comma "much, much, worse"; (5) Quotes #3 — em-dash → en-dash to match the source's U+2013 (verified by byte-dump of the extract). `src-gpt-3-2020` forward-links (6 sections) left intact (accepted bootstrap forward-reference pattern — GPT-3 is queued p17). Status stays `ai-verified`; the four AI-audit fields preserved (qualifier/claim-calibration restoration, no numeric or new-claim change).
- [maintenance] 2026-06-12 — reciprocal lineage backfill: added [src-dall-e-2021](src-dall-e-2021.md) (led-to) to `## Lineage` (Led to) AND `## Connections`, per this page's existing both-section led-to pattern (cf. the GPT-3 link). Reciprocates DALL-E's already-audited builds-on (`lineage:` entry `radford2019gpt2`; that page records GPT-2 as the cited scaled-autoregressive-transformer evidence for text — "text (Radford et al., 2019)" — plus the BPE-encoded-caption pipeline) — Gate-3 c1ee8292 carried-forward Minor #2 from the p19 iteration. Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the four AI-audit fields preserved (the relationship itself was verified on the descendant page by the p19 Gate 1+3 audits; the resulting `last_updated` > `audited_on` staleness soft-warn is expected and benign).
- [maintenance] 2026-06-12 — log-order anomaly RESOLVED by reorder (this 2026-06-12 entry replaces its own earlier version, which had recorded the now-superseded plan to leave the anomaly documented-not-reordered): the `## Wiki Log` entries on this page were physically reordered to strict ascending chronological order, correcting the 2026-06-10 re-verification batch's artifact (it had prepended its `2026-06-10` Fable 5 entry *above* the two `2026-06-09` entries). The reorder is byte-exact — every moved entry's verified numbers/identifiers/quotes/wording is unchanged (academic-integrity ABSOLUTE); only entry order changed, and git history preserves the prior order. The two `2026-06-09` entries kept their relative order, so the "source_pdf provenance resolved" entry's "supersedes this day's earlier residual, above" reference stays correct. Done under explicit owner authorization for a one-time, deliberate relaxation of the `## Wiki Log` append-only convention, applied across all same-batch pages (alexnet, batchnorm, bert, efficientnet, faster-rcnn, googlenet, gpt-1, u-net, yolo, and this page) — see `wiki/log.md` 2026-06-12 for the authoritative batch record. No factual content changed; status stays `ai-verified`.
- 2026-10-07 — **`cross-verified → draft`** under the held-trusted Step-6 `rejected` terminal (ADR 0016), on the owner's ruling C of 2026-10-07 (`_meta/audit-simplification-manifests/I2.md`; ruling ② A of 2026-10-06 governs this page, and ruling C adds ① A's step of writing the checked repair set into the draft). The held-trusted drain of queue row 510 ran re-audit #1 (run `20261007T205218Z-8886b5a3`), whose scripted tally is `rejected` 2 Critical / 7 Major / 33 Minor. It is `rejected` on the class clause, not on the count: Critical R3-3 is a wrong "first to…" attribution. `## Connections` typed the zero-shot link `[[zero-shot|introduces]] (to this lineage)`, but GPT-1 had already analysed its pre-trained model's zero-shot behaviour, and this paper makes no origination claim. The other Critical, R1-1 (numeric, no class), set the paper's "5.3 times" against the 1.0% baseline when its comparator is the smallest model. An independent V-round confirmed both, the severity round gave R3-3 its final band, and the one Step-6 disconfirmation attempt upheld both. Five AI-audit fields stripped. Eight trusted pages cite this one through `lineage:` or `sources:` and are cascade-flagged in `wiki/log.md`. Report `_meta/audit-reports/2026-10-07-2153-src-gpt-2-2019-reaudit1.md`. Closed by demotion, not by factual clearance; re-promotion goes through a normal draft audit.

</details>

