---
title: "ToolGen: Unified Tool Retrieval and Calling via Generation"
type: source
tags: [NLP, agent, tool-use, retrieval, LLM, fine-tuning, generative-retrieval]
created: 2026-07-02
last_updated: 2026-12-28
status: cross-verified
sources: [wang2025toolgen]
citation_key: wang2025toolgen
arxiv_id: "2410.03439"
year: 2025
category: agent
architecture_family: transformer
paradigm: supervised
task: tool-retrieval-and-calling
venue: "ICLR 2025 (arXiv:2410.03439; v1 4 Oct 2024, in-hand v3 29 Mar 2025, ICLR camera-ready stamped 'Published as a conference paper at ICLR 2025' on every page; cs.CL). Slug year = 2024 (arXiv v1); citation_key/frontmatter year = 2025 (venue), per the react/lats/bert preprint-vs-venue precedent."
key_innovation: "Tool-as-token: each of ~47k real-world tools is added to the LLM's vocabulary as one unique 'virtual' token (atomic indexing, embedding initialised as the average embedding of the tool name), so tool retrieval and tool calling both become ordinary next-token generation — no separate retriever, no listing tools in the prompt. A three-stage finetune (tool memorization → retrieval training → end-to-end agent-tuning) on Llama-3-8B, with constrained beam search restricting outputs to the tool-token set, matches or beats dedicated retrievers and agent baselines while driving tool-name hallucination to zero."
lineage: [hao2023toolkengpt, schick2023toolformer]
audit_scope: facts-and-teaching
audited_on: 2026-07-02
audited_by: paper-audit-v0.7.1
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-02
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-02, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# ToolGen: Unified Tool Retrieval and Calling via Generation (2025)

## TL;DR

ToolGen (Wang et al., ICLR 2025) makes an LLM **call tools by generating them**: every one of ~47,000 real-world APIs is added to the model's vocabulary as a single unique **"virtual" token**, so both *retrieving* the right tool and *invoking* it collapse into ordinary next-token prediction — eliminating the separate retriever and the need to list candidate tools in the prompt. Built on **Llama-3-8B** (vocabulary expanded 128,256 → 175,241 by adding **46,985** tool tokens), ToolGen is trained in **three stages** — *tool memorization* (tool documentation → tool token, 8 epochs), *retrieval training* (query → tool token, 1 epoch, giving the "ToolGen Retriever"), and *end-to-end agent-tuning* (interaction trajectories → the "ToolGen Agent"). At inference, **constrained beam search** restricts generation to the valid tool-token set. On the ToolBench benchmark ToolGen, as a *single* model, matches or surpasses dedicated retrieval systems (best or near-best NDCG across In-Domain and Multi-Domain settings) and beats GPT-3.5 / ToolLlama on end-to-end task completion (best average Solvable Pass Rate **54.19** with ground-truth tools and **53.28** with a retriever), while **hallucinating no nonexistent tools (0.00) under constrained decoding**.

## 🎓 For the newcomer

**Intuition.** To make an LLM use software tools (APIs), the usual recipe is two separate steps: a *retriever* first searches a big catalogue for the handful of tools that look relevant to your request, then those tool descriptions are pasted into the model's prompt so it can pick one and fill in the arguments. This is clumsy at scale — there are tens of thousands of tools (too many to list in a prompt), the retriever is a separate, weaker model that can fetch the wrong candidates, and the hand-off between "search" and "use" loses information. ToolGen's idea is to **give the model its own private word for each tool**. Just as a language model already has one token for common words, ToolGen adds one brand-new token per tool to the vocabulary. Now "finding the right tool" is just *generating that tool's token* (the model already knows how to generate tokens), and "calling the tool" is generating the token and then the arguments — all in one continuous stream of text, with no external retriever and nothing listed in the prompt.

**Prerequisites.** [Language model](../concepts/language-model.md) and **next-token prediction**; [fine-tuning](../concepts/fine-tuning.md) (ToolGen uses full-parameter supervised finetuning); **tokenization / vocabulary** (how text is split into tokens, and what it means to *add* a token); [tool/API calling](src-gorilla-2023.md) and the idea of a **retriever** (given a query, fetch the most relevant documents from a large index — here the baselines use BM25, a BERT-based retriever, and embedding similarity); **beam search** (a decoding strategy that keeps several candidate continuations); and the notion of **generative retrieval** — a recent idea where a model *generates a document's identifier* directly instead of comparing embeddings.

**Analogy (this is an analogy, not a claim from the paper).** Think of the standard retrieve-then-call pipeline as a clinician who, for every prescription, first **searches a drug formulary** for candidate medicines and then writes the order — two steps, and the search can surface the wrong drugs. ToolGen instead behaves like a clinician who has the formulary's **coding system memorised**: each tool has a unique **registry code** (like an ICD-10 diagnosis code or an ATC drug code) — but read that code here only as an *opaque unique label*, because ToolGen's atomic token carries **no internal structure**, whereas a real ICD-10/ATC code is itself hierarchical (its characters encode a diagnostic/therapeutic hierarchy, which actually resembles ToolGen's *hierarchical* or *semantic* indexing more than its *atomic* one). With that caveat, naming the right entity is a single symbol rather than a description, and the "look-up" and the "order" happen in one motion. A second, narrower analogy: **constrained beam search** is like a structured data-entry form with a **controlled-vocabulary dropdown** — because the interface physically cannot accept a code that is not in the codebook, an "impossible" (nonexistent) tool can never be entered, which is why ToolGen's hallucination rate is exactly zero under this constraint.

**Why it mattered.** ToolGen pushed tool-use from a *pipeline* (retriever + LLM) toward a *single unified model*, showing that a model can hold knowledge of tens of thousands of tools **inside its parameters** and act on them generatively, with no retrieval step at inference and — under constrained decoding — no hallucinated tools. It brings the "generative retrieval" idea (generate an identifier instead of searching embeddings) into the LLM-agent tool-use line, and is a natural counterpoint to the retriever-plus-generator pipeline of [Gorilla](src-gorilla-2023.md) and the self-supervised, few-tool approach of [Toolformer](src-toolformer-2023.md).

## Background

To let an LLM act as an agent in the real world, the dominant approach couples **tool retrieval** with **tool execution**: because a tool set `D` can be very large (`|D| = N` in the tens of thousands), it is impractical to place all tools in the context, so a retriever `R` first narrows `D` down to a small relevant subset `D_{k,R} = R(q, k, D)` (with `|D_{k,R}| ≪ N`), which is concatenated with the query `q` to form the prompt (Qin et al., 2023, "ToolLLM"/ToolBench; Patil et al., 2023, [Gorilla](src-gorilla-2023.md)). The paper argues this pipeline has two structural weaknesses: (1) retrievers are usually **small encoders** (e.g. BERT-based) that fail to fully capture the semantics of complex tools and queries; and (2) **separating retrieval from execution** introduces inefficiency and potential misalignment between the stages (error propagation from a wrong retrieval), because the LLM never truly "knows" the tools — it only reads retrieved descriptions.

A parallel line represents **actions as tokens** to turn action prediction into generation: RT-2 (Brohan et al., 2023) emits tokens for robot actions; Self-RAG (Asai et al., 2023) uses special tokens to decide when to retrieve; and — closest to ToolGen — **ToolkenGPT** (Hao et al., 2023) introduces tool-specific tokens ("toolkens") to trigger tool use on a *frozen* model. Separately, **generative retrieval** (the Neural Corpus Indexer, Wang et al., 2022, and others) has models generate a relevant document's identifier directly rather than comparing dense embeddings. ToolGen unifies these threads: represent every tool as a unique vocabulary token, and train one LLM so that both *retrieving* and *calling* tools are next-token generation, integrable with chain-of-thought and ReAct-style reasoning.

## Method

**Preliminaries / notation.** Given a query `q` and a tool set $`D = \{d_1, \dots, d_N\}`$, a standard agent iterates a four-step loop per turn: generate a plan $`p_i`$, select a tool $`d_{s_i}`$, determine parameters $`c_i`$, and collect feedback $`f_i`$, until a final answer $`a`$. The full trajectory is $`Traj = [\,q,\ R(q,D),\ (p_1, d_{s_1}, c_1, f_1),\ \dots,\ (p_t, d_{s_t}, c_t, f_t),\ a\,]`$. ToolGen removes the explicit retriever $`R`$ from this loop.

**Tool virtualization (atomic indexing).** Each tool is mapped to a **unique new token** by expanding the LLM's vocabulary; the token set is $`T = \{\mathrm{Index}(d) \mid \forall d \in D\}`$, where `Index` maps a tool to its token. The embedding of each tool token is **initialised as the average embedding of the tool's name**, giving a semantically meaningful starting point. This *atomic* indexing (one token per tool) is contrasted with three alternatives (Appendix D): **semantic** (map the tool to its natural-language name, which tokenizes into several sub-tokens), **numeric** (a fixed-length digit string, e.g. `0 0 0 1 2 8`, one sub-token per digit), and **hierarchical** (a digit path from iterative 10-way clustering).

**Three-stage training** (Figure 2). Building on a pretrained LLM, ToolGen is finetuned in three successive stages:

1. **Tool memorization** — finetune with each tool's *description* as input and its *token* as output, so the model associates a token with its documentation. Loss: $`\mathcal{L}_{\text{tool}} = -\sum_{d \in D} \log p_\theta(\mathrm{Index}(d) \mid d_{\text{doc}})`$. Trained for **8 epochs**.
2. **Retrieval training** — finetune with user *queries* as input and the relevant tool *tokens* as output, linking the query space to the tool-token space. Loss: $`\mathcal{L}_{\text{retrieval}} = -\sum_{q \in Q}\sum_{d \in D_q} \log p_{\theta'}(\mathrm{Index}(d) \mid q)`$, where $`\theta'`$ are the parameters after memorization and $`D_q`$ the tools relevant to `q`. Trained for **1 epoch**, producing the **ToolGen Retriever**.
3. **End-to-end agent-tuning** — finetune on agent-task **trajectories**, producing the **ToolGen Agent**. Following Agent-Flan (Chen et al., 2024c) rather than single-round ReAct, each inference step is **decomposed into three conversational turns**: the model first generates a *Thought*, is prompted to generate the *Action* token (whose documentation is then fetched so the model knows which arguments to specify), and finally generates the *arguments*. The trajectory is $`Traj = [\,q, (p_1, \mathrm{Index}(d_{s_1}), c_1, f_1), \dots, (p_t, \mathrm{Index}(d_{s_t}), c_t, f_t), a\,]`$; relevant tools are no longer required in the prompt.

**Inference — constrained beam search.** During generation the model could emit action tokens outside the valid tool-token set. ToolGen prevents this with **constrained beam search**: a *trie* of valid tool-token id sequences is built, and at each beam step the logits of all infeasible next-tokens are masked out (Algorithm 1, Appendix E). This applies to both retrieval and the end-to-end agent, sharply reducing hallucination. For semantic indexing, constrained beam search introduces a length bias toward tools with more sub-tokens; for **atomic** indexing, "hallucination and bias do not exist even with constrained decoding (not beam search) because each tool is represented by a single token" (Appendix E.2).

**Base model & hyperparameters (§4.1, §5.1).** Foundation model **Llama-3-8B** (Dubey et al., 2024), vocabulary size **128,256**; atomic indexing adds **46,985** tool tokens → final vocabulary **175,241**. Training uses the Llama-3 chat template, a **cosine** learning-rate scheduler with **3% warm-up**, maximum learning rate **4 × 10⁻⁵**, **Deepspeed ZeRO 3** across **4 × A100** GPUs. End-to-end finetuning: context length truncated to **6,144**, total batch size **512**, with **Flash-Attention**. ToolGen sets a maximum of **16 turns** (allowing 5 rounds of actions + 1 final answer round) vs ToolLlama's **6-turn** limit. A **retry mechanism** regenerates a turn at higher temperature when the model tries to "give up" or says "I'm sorry" (Appendix G). A general-instruction variant, **ToolGen-Instruct**, mixes OpenHermes-2.5 data 50:50 into each stage (Appendix F).

**Dataset.** Experiments use **ToolBench** (Qin et al., 2023), a real-world benchmark of **more than 16k tool collections**, each containing several APIs, for a **total of 47k unique APIs**; ToolGen treats **each API as a tool** (one token per API). Following the data split of Qin et al. (2023), **200k (query, relevant API) pairs** are divided into three categories — **I1** (single-tool queries) **87,413**, **I2** (intra-category multi-tool queries) **84,815**, and **I3** (intra-collection multi-tool instructions) **25,251** instances. Per-stage training-sample counts (Appendix K, Table 12): tool memorization **49,936**; retrieval training I1 **194,086** / I2 **222,783** / I3 **72,833** / All **489,702**; end-to-end agent-tuning **183,336**.

## Results

Every number below was transcribed from the **visually-rendered PDF pages** — the `-layout` text extract column-displaced every results table (Tables 1–5), so no figure is quoted from the raw extract. Retrieval is scored by **NDCG@1/3/5**; end-to-end tasks by **SoPR** (Solvable Pass Rate — % of solvable queries solved) and **SoWR** (Solvable Win Rate — % of answers beating a reference model, GPT-3.5), both under **StableToolBench** (Guo et al., 2024), which selects solvable queries and uses GPT-4 to simulate outputs for failed tools; SoPR/SoWR are each evaluated three times and reported as means.

**Table 1 — Tool retrieval (NDCG, In-Domain and Multi-Domain).** ToolGen (a single next-token-prediction model) is best or highly competitive across both settings. Selected rows (verbatim):

| Setting / Model | I1 @1 | @3 | @5 | I2 @1 | @3 | @5 | I3 @1 | @3 | @5 |
|---|---|---|---|---|---|---|---|---|---|
| *In-Domain* — ToolRetriever | 80.50 | 79.55 | 84.39 | 71.18 | 64.81 | 70.35 | 70.00 | 60.44 | 64.70 |
| *In-Domain* — IterFeedback* | 90.70 | 90.95 | 92.47 | 89.01 | 85.46 | 87.10 | 91.74 | 87.94 | 90.20 |
| *In-Domain* — **ToolGen** | 89.17 | 90.85 | 92.67 | 91.45 | 88.79 | 91.13 | 87.00 | 85.59 | 90.16 |
| *Multi-Domain* — ToolRetriever | 72.31 | 70.30 | 74.99 | 64.54 | 57.91 | 63.61 | 52.00 | 39.89 | 42.92 |
| *Multi-Domain* — **ToolGen** | 87.67 | 88.84 | 91.54 | 83.46 | 86.24 | 88.84 | 79.00 | 79.80 | 84.79 |

In-Domain, ToolGen outperforms ToolRetriever by a large margin on every metric and even surpasses the multi-model **IterFeedback** system in several cases (e.g. I1 NDCG@5 92.67 > 92.47, and all three I2 metrics: 91.45/88.79/91.13 > 89.01/85.46/87.10). Baselines marked `*` (Long-Context LLM, Re-Invoke, IterFeedback) were copied from their original papers and reported In-Domain only; for ToolGen In-Domain the generation space is allowed to include *all* tokens — a harder setting than the domain-restricted baselines. In Multi-Domain (larger search space) ToolGen remains best among the trained models.

**Table 2 — Indexing methods (Multi-Domain retrieval NDCG).** Across the four indexing schemes, **Semantic** indexing gives the best retrieval NDCG (e.g. I1 89.17 / 91.29 / 93.29), with **Atomic** a close second (I1 87.67 / 88.84 / 91.54). The paper attributes semantic's edge to alignment with the LLM's pretraining data, but notes this advantage diminishes as data grows, and that combining constrained beam search with semantic indexing causes a length bias (§E.2).

**Table 3 — Ablation (tool-retrieval NDCG).** Removing **retrieval training** is catastrophic (I1 NDCG@1 collapses **87.67 → 10.17**; I2 83.46 → 5.52; I3 79.00 → 3.00) — it is *the* crucial stage, since it directly aligns queries to tool tokens. Removing **tool memorization** causes only a minor drop (I1 @1 → 84.00) though it aids generalization (Appendix J). Removing **constraining** (constrained beam search) is negligible for retrieval (I1 @1 unchanged at 87.67) but matters for end-to-end hallucination.

**Table 4 — End-to-end evaluation (SoPR / SoWR, unseen instructions).** In both settings ToolGen has the best *average* SoPR and SoWR (verbatim):

| Setting / Model | SoPR I1 | I2 | I3 | Avg | SoWR I1 | I2 | I3 | Avg |
|---|---|---|---|---|---|---|---|---|
| *G.T.* — GPT-3.5 | 56.60 | 47.80 | 54.64 | 50.91 | – | – | – | – |
| *G.T.* — ToolLlama | 55.93 | 48.27 | 52.19 | 52.78 | 50.31 | 53.77 | 31.15 | 47.88 |
| *G.T.* — **ToolGen** | 61.35 | 49.53 | 43.17 | **54.19** | 51.53 | 57.55 | 31.15 | **49.70** |
| *R.* — GPT-3.5 | 51.43 | 41.19 | 34.43 | 45.00 | 53.37 | 53.77 | 37.70 | 50.60 |
| *R.* — ToolLlama | 54.60 | 49.96 | 51.37 | 51.55 | 49.08 | 61.32 | 31.15 | 49.70 |
| *R.* — **ToolGen** | 56.13 | 52.20 | 47.54 | **53.28** | 50.92 | 62.26 | 34.42 | **51.51** |

"G.T." = ground-truth tools supplied (for ToolGen, injected as a planning-phase prefix `I am using the following tools: [tool tokens]`); "R." = retriever setting (baselines use ToolRetriever; ToolGen uses **no external retriever**, generating tool tokens directly). GPT-3.5's SoWR is "–" in the G.T. block because SoWR is win-rate *against GPT-3.5* (the reference model). ToolLlama surpasses ToolGen on some individual cells, but ToolGen leads on both averages in both settings.

**Table 5 — End-to-end by indexing method (constrained decoding removed).** **Atomic** achieves the best end-to-end SoPR (avg **55.00**, vs Semantic 51.87, Hierarchical 45.50, Numeric 35.45); on SoWR the atomic and semantic methods are close (Atomic avg 47.58, Semantic 47.88). The paper attributes atomic's end-to-end win to its lower hallucination — hence atomic is chosen for ToolGen even though semantic scored marginally higher on pure retrieval (Table 2).

**Hallucination (Figure 4).** Proportion of generated tool actions that name a **nonexistent** tool: ToolGen with constrained decoding = **0.00**. Without the constraint, ToolGen generates **7.28%** nonexistent-tool tokens with atomic indexing and **8.31%** with semantic indexing (numeric 0.49%, hierarchical 3.51%). ToolLlama and GPT-3.5, even when given **five ground-truth tools** in the prompt, still hallucinate (ToolLlama 0.36%, GPT-3.5 2.35%); with **no tools specified** in the prompt, ToolLlama produces **54.45%** (>50%) nonexistent tool names. ToolGen, with constrained decoding, "does not hallucinate at all due to its design."

**General ability (Appendix F, Table 6, 3-shot).** Full tool-specific finetuning causes **catastrophic forgetting**: averaged over six NLP benchmarks (ARC-C/E, CommonsenseQA, HellaSwag, WinoGrande, GSM8K), Llama-3 scores **63.76** but plain ToolGen drops to **26.94** (near-random). Mixing in general instruction data recovers this: **ToolGen-Instruct** reaches **67.40** (vs Llama-3-Instruct 71.65) and improves end-to-end performance by ~3–5 points (Table 7).

**Generalization (Appendix H/I/J).** With Qwen2.5 bases (1.5B/3B/7B/14B, Appendix H, Figure 8), performance improves with size but plateaus at ~7B; larger models do not show better generalization to unseen tools. On unseen tools (Table 9), the ToolGen Agent *underperforms* ToolLlama, indicating weaker task-completion generalization; the tool-memorization stage is shown to matter more for generalization as retrieval-data volume shrinks (Tables 8, 10, 11).

## Figures

*Figure raster extraction is deferred for this page (text-first, consistent with the agent-batch precedent p37–p49); the quantitative content of the results figures is transcribed in ## Results. Each figure is described below with a source-attribution caption. Source for all: Wang et al. (2025), ToolGen: Unified Tool Retrieval and Calling via Generation (ICLR 2025).*

- **Figure 1 — Retrieval-based methods vs ToolGen (p.2).** A 2×2 comparison laid out top-vs-bottom: the **top row** is previous methods — a Retrieval Task (a ToolRetriever embeds the query and does similarity search to surface candidate tools) and an Agent Task (ToolLlama selects from tools listed in the prompt); the **bottom row** is ToolGen doing both — retrieving by *generating tool tokens* directly and completing the agent task with no external retriever. *Source: Wang et al. (2025), Fig 1.*
- **Figure 2 — The ToolGen framework (p.4).** Tool virtualization (tools → virtual tokens via numeric/hierarchical/semantic/atomic indexing) followed by the three-stage training pipeline: tool memorization (documentation → token) → retrieval training (query → token, giving the ToolGen Retriever) → pipeline/agent training on trajectories (giving the ToolGen Agent). *Source: Wang et al. (2025), Fig 2.*
- **Figure 3 — Sub-tokens per tool by indexing method (p.7).** Box-plot distribution: **Atomic** is always a single token; **Numeric** is fixed-length; **Semantic** and **Hierarchical** vary, with semantic having long-tail outliers (up to ~35 sub-tokens). Illustrates atomic's efficiency (fewer generated tokens, lower inference time). *Source: Wang et al. (2025), Fig 3.*
- **Figure 4 — Hallucination rates across models (p.10).** Bar chart of the fraction of generated actions naming nonexistent tools: ToolGen w/ constrained decoding 0.00; unconstrained atomic 7.28, semantic 8.31, numeric 0.49, hierarchical 3.51; ToolLlama (w/ 5 GT tools) 0.36; ToolLlama w/o tools 54.45; GPT-3.5 2.35. *Source: Wang et al. (2025), Fig 4.*
- **Figure 5 — Vocabulary-expansion methods compared (Appendix A, p.16).** Real prompt examples from ToolkenGPT, Toolformer, and ToolGen; ToolkenGPT and Toolformer must *describe available tools in the prompt*, whereas ToolGen does not require tools to be mentioned. *Source: Wang et al. (2025), Fig 5.*
- **Figures 6–10 (appendix, pp.17–26).** A real tool/API example (Fig 6); end-to-end inference walk-through with constrained decoding (Fig 7); Qwen2.5 model-size scaling (Fig 8); and dataset examples for tool memorization / retrieval training / end-to-end agent-tuning (Figs 9–10). *Source: Wang et al. (2025), Figs 6–10.*

## Key innovation

**Representing each tool as one atomic vocabulary token, so tool retrieval and tool calling both become next-token generation in a single model.** Instead of a retriever-plus-LLM pipeline, ToolGen expands the LLM's vocabulary with ~47k tool-specific "virtual" tokens (embeddings warm-started from each tool's name), then teaches the model — via *tool memorization → retrieval training → end-to-end agent-tuning* — to generate the correct tool token(s) from a query and to invoke tools by generating their token followed by arguments, with **constrained beam search** guaranteeing every generated action is a real tool. This (a) removes the external retriever and the need to list tools in the prompt, (b) folds retrieval and execution into one training objective (no cross-stage misalignment), and (c) drives tool-name hallucination to zero under constrained decoding — a distinctly different mechanism from Toolformer's self-supervised, few-tool loss-filtering and from Gorilla's retriever-aware finetuning of API *text*.

## Lineage

**Grew out of**

- Hao, 2023, ToolkenGPT: augmenting frozen language models with massive tools via tool embeddings (`hao2023toolkengpt`; idea; no page here). For: ToolGen, a framework that integrates tool retrieval and execution into the LLM's generative process using virtual tokens. Kept: Tools are represented by tokens of their own, added to the vocabulary of the language model, which calls a tool by producing its token. Changed: All parameters of the model are trained so that it knows each tool, and the token also serves to find the right tool among a very large number. “ToolkenGPT (Hao et al., 2023) introduces tool-specific tokens to trigger tool usage, a concept closest to our approach.” (PDF p. 3)
- [Toolformer](src-toolformer-2023.md) (`schick2023toolformer`; method). For: ToolGen, a framework that integrates tool retrieval and execution into the LLM's generative process using virtual tokens. Kept: A language model is trained further, so that it calls tools while it writes. Changed: The method is made for a very large collection of tools, and the tools no longer have to be listed in the text given to the model. “Previous work include Toolformer and ToolkenGPT, already employed vocabulary expansion for tool learning. The main difference between our work and the others is: previous studies primarily demonstrate that through SFT (in Toolformer) or adding new tool tokens with pre-computed embeddings (in ToolKenGPT), LLMs can learn to use a very small number of tools.” (PDF p. 16)

**Line of research**

- Generative retrieval, where a model generates the identifier of a document instead of searching for it, for the use of one token per tool: Wang 2022, Sun 2023, Kishore 2023, Mehta 2023, Chen 2023.

**Source not named**

- The three-stage training process: no source is named for the stages of tool memorization and retrieval training.

## Connections

- [src-toolformer-2023](src-toolformer-2023.md) (builds-on) Toolformer: Like Toolformer, ToolGen trains a language model further so that it calls tools while it writes. It handles a much larger collection and can choose a tool even when the prompt omits the list of available tools.
- [src-flashattention-2022](src-flashattention-2022.md) (uses) FlashAttention: ToolGen uses FlashAttention to save memory. FlashAttention computes attention exactly while reducing data movement within the graphics card.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: ToolGen starts from a pretrained Llama 3 model, a later version of LLaMA. The study trains its ToolLlama-3 baseline on ToolBench using the same base model.
- [src-react-2022](src-react-2022.md) (uses) ReAct: ToolGen adapts ReAct’s pattern by giving the thought, the action and the inputs for that action separate turns in the conversation.
- [src-gorilla-2023](src-gorilla-2023.md) (compares-with) Gorilla: Gorilla stands for the usual way that ToolGen wants to replace: a separate search step first finds fitting tools, then the language model uses them. ToolGen's model names the tool itself by producing its token, without a search step.
- [src-gpt-3-2020](src-gpt-3-2020.md) (compares-with) GPT-3: The paper uses GPT-3.5, a later version of GPT-3, as one of the baselines against which it measures ToolGen; ToolGen reaches the higher average score.
- [src-reflexion-2023](src-reflexion-2023.md) (compares-with) Reflexion: Agents that improve by reflecting in words on feedback, as Reflexion does, are set apart from ToolGen, which is tested without such feedback. The authors see no conflict: the two could be combined.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: ToolGen fine-tunes all the parameters of a pretrained language model in three stages. The model learns about the tools, learns to select a tool for a request, and learns to use tools to complete tasks.
- [tool-use](../concepts/tool-use.md) (applies) Tool use: ToolGen lets a language model call outside tools while it writes. Each tool becomes a unique token, a unit of the model's vocabulary, and knowledge of the tools is stored in the model itself.
- [src-cot-2022](src-cot-2022.md) (cites) Chain-of-thought prompting: The ToolGen authors suggest combining their method with chain-of-thought reasoning, in which a model writes out intermediate steps before giving its answer.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.

## Common confusions

- **A "tool token" is a brand-new *virtual* vocabulary token, not the tool's natural-language name.** With atomic indexing each tool = one added token whose embedding is warm-started from the average embedding of the tool name; "retrieval" is *generating that token*, not embedding-similarity search over names.
- **ToolGen vs ToolkenGPT (the closest prior work).** Both add tool-specific tokens, but ToolkenGPT keeps the base model **frozen** and uses **few-shot prompting** for **13–300** simple tools (and still lists tools in the prompt); ToolGen does **full-parameter finetuning** for **47k** real-world flexible-parameter tools and needs no tools in the prompt.
- **Semantic indexing wins *retrieval* (Table 2) but Atomic wins *end-to-end* (Table 5) and is what ToolGen uses.** The decision is driven by end-to-end SoPR and by atomic's near-zero hallucination (under constrained decoding — see item below) — not by the pure-retrieval NDCG on which semantic is slightly ahead.
- **SoPR ≠ SoWR.** SoPR (Solvable Pass Rate) is the % of solvable queries solved; SoWR (Solvable Win Rate) is the % of answers that *beat a reference model* (GPT-3.5). In the G.T. block GPT-3.5's SoWR is "–" because it is the reference.
- **In-Domain vs Multi-Domain retrieval.** These are two different *train-and-evaluate* settings, not one model under two search spaces: **In-Domain** models are trained and evaluated within a single domain (the retrieval search space is restricted to that domain, ToolBench's setting), whereas **Multi-Domain** models are trained on the *combined* all-domain data and evaluated over the full tool set across all three domains at once (harder, more realistic) — so the In-Domain and Multi-Domain numbers come from differently-trained checkpoints (Table 1 caption, §4.1).
- **"ToolLlama" here = ToolLlama-3.** For a fair comparison the authors re-finetuned **Llama-3** (ToolGen's own base) on ToolBench, calling it ToolLlama-3, and refer to it as "ToolLlama" throughout — distinct from the original **ToolLlama-2** (Llama-2 based).
- **"47k unique APIs" vs "16k tool collections."** A ToolBench *tool collection* contains several APIs; ToolGen treats **each API as a tool** (one token per API), so the 47k tool-token count comes from the API level, not the collection level. (The paper adds 46,985 tokens, matching ≈47k.)
- **Hallucination = 0 only *with constrained decoding*.** Unconstrained, atomic ToolGen still emits ~7.28% nonexistent-tool tokens; the zero rate is a property of the trie-masked beam search, not of the token representation alone (though atomic avoids the length-bias that constrained decoding causes for semantic indexing).
- **Full tool-finetuning erases general ability.** Plain ToolGen scores near-random (26.94 avg) on general NLP benchmarks; only the instruction-data-mixed **ToolGen-Instruct** recovers general competence (67.40). ToolGen is a *specialised* tool agent, not a general assistant, unless instruction data is mixed in.

## Glossary terms

- **Virtual tool token (atomic indexing)** — a unique new vocabulary token added per tool, embedding initialised as the average embedding of the tool name; one token per tool.
- **Tool memorization** — training stage 1: tool documentation → tool token, so the model associates each token with its tool.
- **Retrieval training** — training stage 2: user query → relevant tool token(s), producing the ToolGen Retriever.
- **End-to-end agent-tuning** — training stage 3: finetuning on interaction trajectories (Thought → Action-token → Arguments, decomposed across three turns), producing the ToolGen Agent.
- **Constrained beam search** — decoding that masks out logits of infeasible next-tokens using a trie of valid tool-token sequences, guaranteeing generated actions are real tools (zero hallucination for atomic indexing).
- **Generative retrieval** — the paradigm of generating a document/tool identifier directly instead of dense-embedding similarity search; ToolGen applies it to tools.
- **SoPR / SoWR** — Solvable Pass Rate (% of solvable queries solved) and Solvable Win Rate (% of answers beating a reference model, GPT-3.5), both under StableToolBench.
- **NDCG** — Normalized Discounted Cumulative Gain, the ranking metric for tool retrieval (accounts for relevance and rank position).
- **ToolBench / ToolLlama** — the tool benchmark (Qin et al., 2023; >16k tool collections, 47k APIs) and its retriever-plus-LLM agent baseline.
- **ToolGen-Instruct** — the variant mixing OpenHermes-2.5 general-instruction data 50:50 into each stage, recovering general ability lost to tool-specific finetuning.

## Quotes

> "We introduce ToolGen, a paradigm shift that integrates tool knowledge directly into the LLM's parameters by representing each tool as a unique token. This enables the LLM to generate tool calls and arguments as part of its next token prediction capabilities, seamlessly blending tool invocation with language generation."

> "In ToolGen, we virtualize tools by mapping each tool to a unique new token through a method we call atomic indexing. In this approach, each tool is assigned a unique token by expanding the LLM's vocabulary. The embedding for each tool token is initialized as the average embedding of its corresponding tool name, ensuring a semantically meaningful starting point for each tool."

> "In the G.T. setting, ToolGen achieves the best average SoPR score of 54.19, outperforming GPT-3.5 and ToolLlama, with SoWR also highest for ToolGen at 49.70. In the Retriever setting, ToolGen maintains its lead with an average SoPR of 53.28 and SoWR of 51.51."

> "ToolGen, with constrained decoding, does not hallucinate at all due to its design." (§5.4; Figure 4 shows 0.00, vs >50% for ToolLlama with no tools in the prompt.)

## Open Questions

- **Adding / updating tools is hard.** ToolGen bakes tools into the vocabulary and weights, so genuinely new tools (or tools whose usage scenario changed) cannot be used without retraining — the paper concedes this (Appendix B) and points to continual-learning / constrained-optimization for generative retrieval as possible fixes. How practical is it to keep a 47k-token tool vocabulary current in a fast-changing API ecosystem?
- **Weaker generalization to unseen tools.** On unseen tools the ToolGen Agent underperforms ToolLlama (Table 9). Is the tool-as-token representation inherently worse at zero-shot transfer to tools never seen in stages 2–3, and can the memorization stage be scaled to close this gap?
- **Catastrophic forgetting.** Plain ToolGen collapses to near-random on general NLP tasks (26.94 avg); only ToolGen-Instruct recovers it. What is the cost/quality trade-off of the 50:50 instruction mix, and does it scale to broader agentic use?
- **Vocabulary-scaling limits.** 46,985 tool tokens expand the vocabulary by ~37%. How does the approach behave at hundreds of thousands or millions of tools — does the softmax over a huge tool-token set, or the trie for constrained decoding, become a bottleneck?
- **Atomic vs semantic trade-off.** Semantic indexing wins retrieval NDCG but loses end-to-end and has a constrained-decoding length bias; atomic wins end-to-end and hallucination. Is there an indexing scheme (or a hybrid) that captures semantic's retrieval quality without atomic's cold-start on unseen tools?
- **Integration with reasoning / RL.** The paper claims compatibility with chain-of-thought, ReAct, and RL/feedback methods (Reflexion-style) but leaves the integration to future work. How much do those add on top of ToolGen's unified generation?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-02 [ingest] draft created from `raw/papers/src-toolgen-2024.pdf` (arXiv:2410.03439); Tier-1 light review 8/8 pass, 0 blocking.
- 2026-07-02 [audit gate1+2] `/paper-audit` → needs-fix → passed (audit-id 3293ed80; report `_meta/audit-reports/2026-07-02-0140-src-toolgen-2024.md`). Gate 1: 7 fresh-spawn Opus D-rounds R1–R7 + V-rounds (C1 "DSI = Wang et al. 2022" method-name misattribution CONFIRMED on an independent arXiv/ar5iv bibliography path — the citation is the Neural Corpus Indexer, not DSI; C2 "6.7B GPT-J" candidate DISCONFIRMED — source-grounded via the ai-verified Toolformer page, kept). Gate 2: codex/GPT-5 cross-model CLEAN — 0 genuine mismatch (20 EXTRACTION-SUSPECT = all results-table cells, `-layout`-displaced; 4-witness blind adjudication over PDF pp.7/8/9/10 all resolved-in-favour, reconciliation 20=20). FIX corrected 1 Critical (DSI → Neural Corpus Indexer / DSI++) + 2 Major (mislinked Connections bullet removed; In-/Multi-Domain rewritten as differently-trained checkpoints) + 3 fixable Minor; re-verified 0 Critical / 0 Major; **no number altered**.
- 2026-07-02 [promote] draft → audit-passed (Gate 1+2 cleared).
- 2026-07-02 [audit gate3] `/paper-audit --gate3` → passed (gate3-id 8a196240; report `_meta/audit-reports/2026-07-02-0210-src-toolgen-2024-gate3.md`). Three blind fresh-spawn Opus lenses: **A** teaching-accuracy 0C/0M/2 Minor — both applied (A1: the ICD-10/ATC registry-code analogy is caveated as an *opaque unique label*, since the atomic token carries no internal hierarchy whereas real ICD-10/ATC codes are hierarchical — closer to hierarchical/semantic indexing; A2: "near-zero hallucination" qualified "(under constrained decoding — see item below)" to align with Common-confusions #8); **B** links-lineage 0C/0M/0 Minor CLEAN (14 wikilinks resolve to ai-verified targets, `## Connections` exactly 6 bullets, Gorilla reciprocal forward-link confirmed on disk); **C** cross-page coherence 0C/0M/1 transparency Minor, no fix — "removes … the retrieval hand-off Gorilla still relies on" is defensible framing of Gorilla's retriever-plus-generator pipeline (contradicts no trusted-page fact; page's own Lineage already hedges "can consult a retrieved document"); **no `## Knowledge Conflict` block needed**. Combined 0 Critical / 0 Major → **passed**.
- 2026-07-02 [promote] audit-passed → ai-verified (Gate 3 cleared; gate3-id 8a196240). **p50 ToolGen COMPLETE — lane s1 (p46–p50) done.** §0 triple + cross-model guarantee satisfied: Gate 1 (7-round adversarial + V-rounds) + Gate 2 (genuine GPT-5 cross-model, CLEAN) + Gate 3 (teaching / coherence / lineage, passed).

</details>

