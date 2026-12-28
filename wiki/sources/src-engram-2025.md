---
title: "ENGRAM: Effective, lightweight memory orchestration for conversational agents"
type: source
tags: [agent, memory, retrieval, RAG, LLM, episodic-memory, semantic-memory, procedural-memory, LOCOMO]
created: 2026-07-07
last_updated: 2026-12-28
status: cross-verified
sources: [patel2025engram]
citation_key: patel2025engram
arxiv_id: "2511.12960"
year: 2025
category: agent
architecture_family: other
paradigm: other
key_innovation: "A deliberately minimal long-term memory layer for conversational agents that types each turn into episodic, semantic, or procedural records through a single router, then answers by retrieving per-type top-k dense (cosine) neighbours, merging them with simple set operations and truncating to a fixed budget (K=25) — matching or beating far more complex graph/scheduler memory systems on the LoCoMo benchmark, and surpassing a full-context baseline on LongMemEval, while using a small fraction of the tokens."
lineage: [tulving1972episodic, cohen1980amnesia]
task: long-horizon-conversational-memory
venue: "arXiv preprint (2511.12960; cs.MA). arXiv v1 17 Nov 2025; in-hand PDF = v2, 3 Feb 2026. No formal peer-reviewed venue is stamped on this PDF; an anonymized reproducibility repository is provided (anonymous.4open.science). Authors: Daivik Patel & Shrenik Patel (Rutgers University; equal contribution)."
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# ENGRAM: Effective, Lightweight Memory Orchestration for Conversational Agents (2025)

## TL;DR
ENGRAM is a **deliberately simple long-term memory system** for LLM chat agents. Instead of the elaborate machinery (knowledge graphs, multi-stage retrieval pipelines, operating-system-style schedulers) that recent memory systems have adopted, ENGRAM does three plain things: (1) it **types** every conversation turn into one or more of **three memory stores** — **episodic** (events in time), **semantic** (stable facts/preferences), and **procedural** (instructions/workflows) — using a single **router**; (2) it turns each turn into a small structured record plus a dense **embedding** and persists it in a local **SQLite** database; and (3) at query time it retrieves the **top-k** most similar records **per store** by cosine similarity, merges and deduplicates them, truncates to a fixed budget (**K=25**), and hands that compact evidence set to the answering model (gpt-4o-mini) as context. Despite the simplicity, ENGRAM reports **state-of-the-art overall accuracy on LoCoMo** (a multi-session conversational-QA benchmark) — an LLM-as-a-Judge score of **77.55** under a shared backbone and prompt — and on **LongMemEval** it **exceeds a full-context baseline by ~15 absolute points** (71.40 vs 56.20) while using only **≈1% of the tokens** (~1.0–1.2K vs 101K). The paper's thesis: careful memory *typing* plus *straightforward dense retrieval* is enough, challenging the field's trend toward architectural complexity.

## 🎓 For the newcomer

- **Intuition.** A chatbot only "knows" what fits inside its **context window**; once a conversation runs long, the earliest turns fall off the edge and are forgotten. One fix is to keep *everything* in the window ("full context"), but that is slow, expensive, and the model tends to lose track of key details buried in a huge prompt (a failure the field calls "lost in the middle"). ENGRAM's answer is to **not** keep the raw transcript. Instead, as the conversation happens it **sorts** each thing said into three labelled boxes — a **diary of events** (episodic), a **notebook of stable facts and preferences** (semantic), and a **how-to list of instructions** (procedural) — storing each as a short structured note plus a numeric "meaning fingerprint" (an **embedding**). When you later ask a question, ENGRAM turns the question into its own fingerprint and pulls only the handful of most-similar notes **from each box**, combines them, keeps the best 25, and gives just those to the model. The surprise of the paper is that this plain recipe **scores higher overall than much fancier memory systems** on one benchmark (LoCoMo), and on a longer one (LongMemEval) beats giving the model the whole history while using only about 1% of the tokens (the word pieces a model reads).
- **Prerequisites.** [Large language models](../concepts/language-model.md) and their fixed context window; [embedding vectors](../concepts/embedding-space.md) and **cosine similarity** (how "nearest-neighbour" dense retrieval finds relevant notes); [prompting](../concepts/prompting.md) and the related but distinct [in-context learning](../concepts/in-context-learning.md) (ENGRAM's router and extractors are **prompts to a language model**, probably gpt-4o-mini; no training is described); **retrieval-augmented generation (RAG)** as the natural comparison point (retrieve raw text chunks vs. ENGRAM's typed, distilled records); and the cognitive-science distinction between **episodic / semantic / procedural** memory (Tulving, 1972; Cohen & Squire, 1980) that ENGRAM borrows.
- **Analogy (this is an analogy, not an identity).** Think of how you might structure a patient record rather than re-reading the entire raw chart at every visit: an **encounter/event log** (episodic — what happened and when), a **problem list and stable attributes** (semantic — diagnoses, allergies, preferences), and **care protocols** (procedural — how a given workup is done). ENGRAM's three stores map onto that separation, and its per-store retrieval is like querying the right *table* instead of one giant free-text notes field. Its top-k dense retrieval is loosely like **nearest-neighbour matching on an embedding**, in the spirit of matching the *k* most similar records (as in covariate-distance or propensity-score matching) — you pull the closest cases, not every case. And its fixed K=25 budget echoes the parsimony instinct of feeding a model a compact, high-signal subset rather than dumping in every variable — though the mechanism differs: here, within the tested range of K from 20 to 60, more evidence keeps *raising* accuracy (just at rising token cost, per the Appendix A.2 K-scaling), so K=25 is a return-on-context knee, not an overfitting guard. (These are analogies for the *typed-separation* and *nearest-neighbour-retrieval* ideas — ENGRAM does not implement clinical records or statistical matching literally.)
- **Why it mattered.** Memory research for LLM agents had been drifting toward heavier and heavier machinery — graph databases, OS-style memory schedulers, multi-stage pipelines — which are hard to reproduce and analyse. ENGRAM is a **"simplicity as a result"** paper: it reports, on LoCoMo under a single fixed backbone, that a compact **typed-memory + dense-retrieval** layer can be **more accurate overall than those elaborate systems, with a smaller evidence budget than most of the baselines** (on average 916 tokens per question, against 1177 for mem0, 1593 for memOS and 2308 for zep; langmem uses only 168). The paper calls itself "closest to recent memory modules aimed at practical deployment"; one of the systems it is compared with is [Mem0](src-mem0-2025.md). It sets itself apart from multi-layer schedulers and heavy graph construction, and cites [MemGPT](src-memgpt-2023.md) among the system-level approaches that treat memory as a resource to be scheduled. The authors hope that it will serve the community as "a transparent, reproducible baseline".

## Background
LLMs are embedded in personal assistants, tutoring systems, and productivity tools, all of which demand **long-horizon consistency**: remembering prior interactions, respecting user preferences, and grounding reasoning in past events (the paper cites Baddeley & Hitch, 1974 on working memory). Unlike humans, an LLM "resets" once input falls outside its context window, producing brittle behaviours — forgetting, contradictions, or reliance on pre-training (Liu et al., 2023, "lost in the middle"). Prior work extended the [Transformer](src-transformer-2017.md) (Vaswani et al., 2017) to increase effective context length (e.g. Transformer-XL, Longformer), but the paper argues these do **not obviate the need for external memory**.

The paper's framing is that contemporary memory systems have converged on **increasingly elaborate architectures** — knowledge graphs, multi-stage retrieval pipelines, or operating-system-style schedulers — which add engineering complexity and many degrees of freedom, hurting reproducibility and analysis. ENGRAM argues for a different point on the design spectrum: a **compact memory layer that is intentionally simple yet sufficient** for state-of-the-art accuracy. Related work spans non-parametric retrieval (knowledge kept in a searchable store outside the model, not the statistical sense of the word: kNN-LMs, RAG/REALM — Khandelwal et al., 2020; Lewis et al., 2020; Guu et al., 2020; large-scale retrieval-pretraining, Borgeaud et al., 2022), graph-based memory structures (Anokhin et al., 2024; Li et al., 2024), and system-level approaches treating memory as a schedulable resource ([MemGPT](src-memgpt-2023.md), Packer et al., 2023; MemOS, Li et al., 2025).

## Method
In the paper's words, ENGRAM "learns a mapping" $`f : \mathcal{C} \mapsto \mathcal{M}`$ that transforms a dialogue $`\mathcal{C}`$ into a durable memory state $`\mathcal{M}`$ able to answer later questions. (What the paper describes is building the memory from the dialogue; it describes no training of model weights.)

**Problem setup (§3.1).** A dialogue is a sequence of turns $`\mathcal{C} = \{x_t\}_{t=1}^{T}`$, where each turn $`x_t = (s_t, u_t, \tau_t)`$: $`s_t \in \{A, B\}`$ is the speaker identity, $`u_t \in \mathcal{U}`$ is the turn text (drawn from the space of natural language), and $`\tau_t \in \mathbb{R}_+`$ is a temporal marker. Questions $`q \in \mathcal{U}`$ are posed after the conversation has unfolded.

**Routing and storage (§3.2).** A single **router** decides which of the three stores a turn should update, emitting a compact **three-bit mask** $`r(u_t) \in \{0,1\}^3 \Rightarrow b_t = (b_t^{\text{epi}}, b_t^{\text{sem}}, b_t^{\text{pro}})`$. When the router outputs a one for type $`k \in \{\text{epi}, \text{sem}, \text{pro}\}`$, the turn is written to that store: a lightweight **extractor** converts the turn into a structured record, and an **encoder** $`g : \mathcal{U} \to \mathbb{R}^d`$ produces an embedding $`e \in \mathbb{R}^d`$. Each record therefore has an interpretable field set (e.g. text, timestamp) plus a dense vector for similarity search. Records are persisted in **SQLite** together with their embeddings. (The router and each type's extractor are **prompts to a language model**, printed in Appendix D. The paper does not name the model for these steps; it is probably gpt-4o-mini, the backbone held fixed in the LoCoMo comparison. No training is described.)

**Typed memory stores (§3.3).** Records are organised into three typed stores — episodic $`m^{\text{epi}}`$, semantic $`m^{\text{sem}}`$, procedural $`m^{\text{pro}}`$ — with schemas

```math
m^{\text{epi}} = (t, \sigma, \delta, e), \quad m^{\text{sem}} = (f, \delta, e), \quad m^{\text{pro}} = (t, c, \delta, e)
```

where $`t`$ is a concise title, $`\sigma`$ a short summary, $`\delta`$ a temporal anchor, $`e \in \mathbb{R}^d`$ the embedding; for semantic records $`f`$ is a fact string, and for procedural records $`c`$ is normalized content (possibly multi-step instructions). The full memory state is $`\mathcal{M} = (\mathcal{M}_{\text{epi}}, \mathcal{M}_{\text{sem}}, \mathcal{M}_{\text{pro}})`$, each $`\mathcal{M}_k`$ a finite sequence of records. Episodic memory encodes events unfolding in time, semantic memory preserves stable facts/preferences, and procedural memory retains instructions/workflows (Tulving, 1972; Cohen & Squire, 1980). Typed separation "constrains extraction, reduces competition at retrieval, and exposes structure."

**Dense retrieval (§3.4).** A query $`q`$ is embedded as $`e_q = g(q)`$. For each store $`k`$ and record $`m \in \mathcal{M}_k`$, ENGRAM computes **cosine similarity** and selects the top-k items within that store; results are then merged, deduplicated across stores, and truncated to a fixed budget:

```math
R_k(q) = \text{TopK}\{\, \text{score}(q,m) : m \in \mathcal{M}_k \,\}, \qquad \tilde{R}(q) = \text{Truncate}_K\!\big(\text{Dedup}\big(\textstyle\bigcup_k R_k(q)\big)\big)
```

The truncation budget is **K=25**, described as an intentional choice motivated by the ablation in Appendix A.2 (see Results). $`\tilde{R}(q)`$ is the final set passed to answer generation.

**Answer generation (§3.5).** Retrieved memories are organised into **speaker-specific banks** to handle multi-speaker dialogues: for a query about speakers A and B, the system produces $`\tilde{R}(q,A)`$ and $`\tilde{R}(q,B)`$. Each record is serialized as $`\ell(m) = \delta(m) : \text{text}(m)`$ (aligning the temporal anchor with the content). A fixed, non-learned **Template** function deterministically assembles the final prompt

```math
P(q) = \text{Template}\big(q,\ \{\ell(m)\}_{m \in \tilde{R}(q,A)},\ \{\ell(m)\}_{m \in \tilde{R}(q,B)}\big)
```

which is passed to the language model to produce the answer $`\hat{a} = \text{LLM}(P(q))`$. Separating speaker banks keeps evidence properly attributed and avoids conflating voices.

## Results
Unless stated otherwise, the LLM backbone is held **fixed at gpt-4o-mini** across all systems, and the LLM-as-a-Judge is scored **three times** over the full test set with **mean ± one standard deviation** reported.

**Benchmarks (§4.1).**
- **LoCoMo** (Maharana et al., 2024): long-term multi-session dialogues built via a human–machine pipeline (personas + event graphs) with human edits for consistency. The released benchmark has **10 dialogues**, each averaging **≈600 turns** and **≈16K tokens** across **up to 32 sessions**. QA is labelled into **five categories** — single-hop, multi-hop, temporal, commonsense/world-knowledge, and adversarial/unanswerable — and, following common practice, the **adversarial/unanswerable** items are **excluded** from QA metrics (four categories reported).
- **LongMemEval** (Wu et al., 2025): evaluates five abilities — information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention — over **500 curated questions** in length-configurable histories. ENGRAM uses **LongMemEval$`_S`$** (**≈115K tokens per problem**, described as exceeding LoCoMo by over 7×).

**Metrics (§4.2).** Token-level **F1** and **BLEU-1/2 (B1)** as lexical-fidelity diagnostics (after deterministic normalization: Unicode NFKC, lower-casing, article/punctuation removal, whitespace compaction, numeric canonicalization, ISO-8601 temporal resolution); an **LLM-as-a-Judge** (using **gpt-4o-mini** as judge) as the **principal correctness measure**; and per-question retrieval latency plus end-to-end latency. F1/B1 are explicitly treated as complementary — they reward surface overlap and are insensitive to factual inversions.

**LoCoMo — accuracy (Table 1).** ENGRAM attains the **highest overall LLM-as-Judge score, 77.55** (± 0.13), "under a shared backbone and prompt." Per category (ENGRAM's LLM-as-Judge scores):

| Category | ENGRAM LLM-as-Judge | Notable baseline |
|---|---|---|
| single-hop | **79.90** ± 0.12 | memOS 78.32; mem0 73.65 |
| multi-hop | **79.79** ± 0.06 | memOS 63.70; openai 59.82 |
| open-domain | **72.92** ± 0.17 | memOS 54.56; langmem 49.56 |
| temporal | 70.79 ± 0.19 | **memOS 72.68** (leads); mem0 53.34 |
| overall | **77.55** ± 0.13 | memOS 72.99; mem0 64.73 |

ENGRAM leads overall and on single-hop, multi-hop, and open-domain; on **temporal**, all baselines are beaten **except memOS (72.68 vs ENGRAM 70.79)**. These gains come with a **smaller evidence budget** (reported as "Chunk/Mem Tok"), on average **916 tokens** for ENGRAM — described as "more than a 35% decrease in memory tokens when compared to almost all of the other baselines." (By the overall rows of Table 1 this holds against memOS, zep and openai; against mem0, with 1177 tokens, the decrease is about 22%, and langmem uses fewer tokens than ENGRAM, 168. This page's arithmetic.) ENGRAM's **F1/B1 scores appear lower** (e.g. overall F1 21.08, B1 13.31) despite leading LLM-as-Judge, which the paper attributes to some responses being longer; F1/B1 are used only as complementary diagnostics.

**Ablation — typed routing (§5.1, Appendix A, Table 4).** Removing typed routing (collapsing all turns into one undifferentiated store) drops overall LoCoMo performance to **46.56%**. Among single-store variants (Table 4), the **Episodic-Only** store is best overall (**66.60%**), then **Semantic-Only** (**61.56%**), then **Procedural-Only** (**55.06%**); no single store comes within 10 absolute points of ENGRAM's overall **77.55%**.

**LoCoMo — latency (Table 2).** ENGRAM's median (p50) **search time is 0.603 s** and **total time 1.487 s**, alongside LLM-as-Judge **77.55**. Relative to the full-context control (median total **9.940 s**, **72.60 J**), ENGRAM is **≈85% faster** while also more accurate. It is not the fastest system in the table: openAI (0.524 s), mem0 (0.718 s), zep (1.347 s) and all but one of the 14 settings of plain retrieval-augmented generation (0.748 to 1.461 s) have shorter median total times, with lower overall LLM-as-Judge scores (52.81, 64.73, 42.29, and 36.09 to 60.45). Because LoCoMo dialogues mostly fit modern windows, full-context is a strong model-specific reference for "best case" access to history, "though not a strict upper bound due to distraction and lost-in-the-middle effects."

**Scaling — LongMemEval$`_S`$ (§5.3, Table 3).** Using the identical LoCoMo-validated configuration, ENGRAM attains overall LLM-as-Judge **71.40%**, surpassing the **full-context** control (**56.20%**) while consuming only **≈1.0–1.2K tokens per query versus 101K** — an **≈99% token reduction**. Per question type (Full-context → ENGRAM):

| Question type | Full-context (101K tok) | ENGRAM (1.0–1.2K tok) |
|---|---|---|
| single-session-preference | 23.33% | 93.33% |
| single-session-assistant | 92.86% | 87.50% |
| temporal-reasoning | 37.59% | 55.64% |
| multi-session | 39.10% | 60.15% |
| knowledge-update | 79.49% | 74.36% |
| single-session-user | 82.86% | 97.14% |
| **Overall J** | **56.20%** | **71.40%** |

(The +15-point headline is 71.40 − 56.20 ≈ 15 absolute points.)

**K-value scaling (Appendix A.2).** As K increases from **20 → 60**, LLM-as-Judge rises monotonically **75.65 → 80.43**, but the average retrieved-token budget grows **767 → 4196** (the paper calls this a 4.6× increase; 4196/767 is about 5.5, and 4.6 is the ratio to the 916 tokens at K=25). The values plotted in Figure 2 for K = 20, 25, 30, 40 and 60 are 75.65, 77.55, 77.91, 78.32 and 80.43% and 767, 916, 1,098, 2,512 and 4,196 tokens. The **knee is at K≈25**: relative to K=20, moving to K=25 yields **+1.90 J for only 149 tokens**, while K=30 adds just **+0.36 J for +182 tokens**. Improvement per 1k tokens added: **12.8** (20→25), **1.98** (25→30), **0.29** (30→40), **1.25** (40→60) J-points/1k tokens — so **K=25 maximizes return on context**, "justifying our choice for K in Section 3." For an application that puts peak accuracy above cost, the paper names K=60 as best.

## Figures
`[figure-extract-deferred]` — raster figure extraction is deferred for this ingest. The paper's figures are conceptual/architecture diagrams and a scaling plot whose numeric content is already transcribed in `## Results`; each is described below **from the source text — verbatim figure captions and, where quoted, verbatim in-figure text labels — not from visual interpretation of the diagram images, except the arrows and the position of the panels of Figure 1 and the values plotted in Figure 2, which are read from the page image.** No `figures_manifest` is attached; a later backfill may rasterize and embed them.

Collective attribution (no image reproduced): *Source: Patel & Patel (2025), "ENGRAM: Effective, Lightweight Memory Orchestration for Conversational Agents," Figures 1–3.*

- **Figure 1 (p.2) — System overview of ENGRAM.** Caption (verbatim): "Turns are routed into typed stores, embedded, persisted, and later retrieved with semantic search before being passed as context to an answering model. The diagram highlights both the memory creation stage (routing and extraction) and the retrieval stage (top-k selection, aggregation, and prompt injection). Numbers (1)–(5) mark the main components and are referenced below." In-figure labels (verbatim) and arrows: a *Memory Creation* panel (Conversation → Memory Router (1) → Episodic / Semantic / Procedural **Extractors** → matching **Memory Stores** (2)), and below it a *Memory Retrieval* panel (Query → **Embedding** → per-type Episodic/Semantic/Procedural **Top-k** (3), which also draw on the **Database** → **Aggregation**, **Rank + Truncation** (4) → **Prompt Injection** (5) → Output Context).
- **Figure 2 (p.12, Appendix A.2) — K-value scaling** (two panels; the paper prints no numbered caption line for it, only its (a)/(b) sub-captions, so the number is inferred from the paper's Figure 1 / Figure 3 numbering; it is the K-value study referenced by Appendix A.2). Sub-captions (verbatim): **(a)** "Accuracy increases with K (knee at K≈25)"; **(b)** "Context cost grows steeply beyond K=30". Panel titles (verbatim in-figure labels): "Performance vs K-Value" (axis *LLM-as-a-Judge Score (%)*) and "Memory Tokens vs K-Value" (axis *Average Token Amount*); the plotted values (75.65 → 80.43 J; 767 → 4196 tokens across K = 20–60) are transcribed in `## Results`.
- **Figure 3 (p.15, Appendix C) — End-to-end ENGRAM QA walkthrough.** Caption (verbatim, abridged): "The diagram illustrates how turns are first routed into typed stores (episodic/semantic/procedural), normalized, and embedded then—at query time—how the query is embedded and used to retrieve per-type top-k neighbors by cosine similarity (default K=25), followed by aggregation and deduplication. Finally, retrieved, timestamped records are serialized into a fixed prompt template and passed to the answering model (gpt-4o-mini)." It shows a concrete example ("What are the names of Audrey's dogs?"), retrieved evidence snippets with similarity scores, and ENGRAM's answer vs. gold answer; in-figure component labels (verbatim) name **text-embedding-3-small** (embedding) and **gpt-4o-mini** (answering model).

## Key innovation
**Simplicity as the result: typed memory + straightforward dense retrieval, nothing more.** ENGRAM's contribution is a demonstration that three canonical memory types (episodic/semantic/procedural), a single router emitting a three-bit mask, and per-type top-k cosine retrieval with set-based merge/dedup and a fixed K=25 truncation budget — with **gpt-4o-mini** as the fixed backbone and no training described — suffice to reach **state-of-the-art overall accuracy on LoCoMo** and to **beat a full-context baseline on LongMemEval using ~1% of the tokens**. The claim is deliberately against the grain of the field's move toward knowledge graphs, OS-style schedulers, and multi-stage pipelines: typed separation "reduces competition at retrieval", and typed writes together with dense set aggregation act, in the authors' reading, as an information bottleneck that surfaces high-signal evidence at extreme horizons.

## Lineage

**Grew out of**

- Tulving, 1972, Episodic and semantic memory (`tulving1972episodic`; idea; no page here). For: ENGRAM, a lightweight memory system with three memory types, a single router and a single retriever. Kept: the division of memory into kinds: episodic memory for events in time, semantic memory for stable facts. Changed: moved from human memory to a store for conversations: each kind becomes a database store with its own record form, filled by a router and searched separately. “semantic memory preserves stable facts or preferences, and procedural memory retains instructions or workflows (Tulving, 1972; Cohen & Squire, 1980).” (PDF p. 3)
- Cohen, 1980, Preserved learning and retention of pattern-analyzing skill in amnesia (`cohen1980amnesia`; idea; no page here). For: ENGRAM, a lightweight memory system with three memory types, a single router and a single retriever. Kept: the division of memory into kinds, with procedural memory for how something is done. Changed: moved from human memory to a store for conversations: each kind becomes a database store with its own record form, filled by a router and searched separately. “semantic memory preserves stable facts or preferences, and procedural memory retains instructions or workflows (Tulving, 1972; Cohen & Squire, 1980).” (PDF p. 3)

**Source not named**

- The single router that decides for each message which of the three stores it goes to: no source given.
- The typed records with normalized JSON schemas and embeddings, kept in a local database: no source given.

**Led to**

- [ENGRAM-R](src-engram-r-2025.md) (method)

## Connections

- [src-mem0-2025](src-mem0-2025.md) (compares-with) Mem0: ENGRAM is compared with Mem0, which extracts, consolidates and retrieves important information from conversations. ENGRAM sorts memories into types and searches each type separately.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: Retrieval-augmented generation is one of ENGRAM's baselines. It too gives a language model text found by dense search; the paper describes it as working without persistent stores, whereas ENGRAM keeps typed memory records in a database.
- [src-generative-agents-2023](src-generative-agents-2023.md) (contrasts-with) Generative agents: Both put retrieved memories into a language model’s prompt. Generative Agents ranks experiences by relevance, recency and importance, while ENGRAM searches three types of conversational memory by similarity.
- [src-memorybank-2023](src-memorybank-2023.md) (contrasts-with) MemoryBank: Both give language models long-term conversational memory. MemoryBank stores dialogue records, event summaries and personality assessments, while ENGRAM sorts memories into past events, facts and procedures and searches each type separately.
- [agent-memory](../concepts/agent-memory.md) (applies) Agent memory: ENGRAM is a memory system of this kind. It keeps events, stable facts or preferences, and instructions as three separate types of memory, and uses a single component to fetch records from them.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: Every memory is stored with an embedding, a list of numbers made for similarity search. A question is turned into the same kind of list, and the memories whose lists are most similar to it are retrieved from each store.
- [prompting](../concepts/prompting.md) (related) Prompting: Several steps of ENGRAM are written instructions to a language model: one chooses the memory types for a message, others turn the message into a record of its type, and one asks for the answer from the retrieved memories.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.
- [src-engram-r-2025](src-engram-r-2025.md) (led-to) ENGRAM-R: A later paper whose core contribution grew out of this one.

## Common confusions
- **LoCoMo (benchmark) vs LongMemEval (benchmark).** Two different suites: LoCoMo is the "breadth" panel where ENGRAM is compared against many memory systems; LongMemEval is a longer-horizon "depth" stress test where ENGRAM is compared only against a full-context control.
- **"Open domain" (Table 1) = "commonsense/world knowledge" (§4.1).** LoCoMo's fourth *reported* QA category is named "commonsense/world knowledge" in the paper's formal five-category definition (§4.1) but "open domain" in the results tables (Table 1, Table 4) and "open-domain" in the results prose; this page follows the paper's own dual naming — they are the same category. (The fifth category, adversarial/unanswerable, is the one excluded from the QA metrics, leaving four reported.)
- **Baseline scores are ENGRAM's own re-measurements, not the baselines' published numbers.** Table 1's mem0/memOS/langmem/zep/openai scores are reported **under a shared gpt-4o-mini backbone and prompt**. The paper attaches this condition to its best overall score in §5.1 and to its state-of-the-art claim at the start of §7; the abstract, the introduction, the discussion and the closing paragraph state the claim without it. (This page's advice: read the claim with the condition, not as an absolute leaderboard claim.) The row "openai" is one of the compared methods, not the shared gpt-4o-mini backbone itself; the paper's list of baselines (§4.3) does not describe it.
- **"SOTA on LoCoMo" = highest *overall* LLM-as-Judge.** memOS still **leads the temporal category (72.68 vs ENGRAM 70.79)**; ENGRAM leads overall and on the other three reported categories.
- **Top-K "20" (Table 1 column) vs the K=25 truncation budget.** §3.4 and Appendix A.2 state that the chosen **final truncation budget is K=25** (the caption of Figure 3 gives K=25 for the per-type search instead), yet Table 1's "Top-K" column and Table 2's "K" column show **20** for ENGRAM (and several baselines). The headline result matches K=25: Appendix A.2 gives 77.55 and 916 tokens at K=25, the same as ENGRAM's overall row in Table 1, and 75.65 and 767 tokens at K=20. The paper does not explain what the 20 stands for (see Open Questions).
- **Low F1/BLEU-1 does not by itself mean wrong answers.** ENGRAM leads LLM-as-Judge (the principal correctness metric) but has the lowest overall F1 and B1 of the six systems in Table 1. These two reward only surface-level wording overlap; the paper attributes the low values to some responses being longer and treats F1/B1 as complementary diagnostics.
- **Episodic / semantic / procedural is a cognitive-science taxonomy (analogy, borrowed).** The three types come from human-memory theory (Tulving, 1972; Cohen & Squire, 1980); ENGRAM adopts the *labels and separation*, not a claim of neural equivalence.
- **The paper describes no training.** The router and extractors are prompts to a language model, probably gpt-4o-mini; the "router" is not a learned classifier (Appendix D shows the prompt). Hence `paradigm: other`.
- **Full-context is not a strict upper bound.** Even though it sees the whole history, distraction and "lost-in-the-middle" effects mean it can be beaten (ENGRAM beats it on LongMemEval and on LoCoMo J).
- **ENGRAM is not Engram.** A different work called Engram, discussed in [a survey of LLM memory](src-llm-memory-survey-2026.md), is a lookup memory built into the model. This ENGRAM keeps records in a database outside the model.
- **Semantic memory vs semantic search.** Semantic memory is one of the three stores (stable facts and preferences). Semantic search means search by similarity of meaning, through embeddings, and runs over all three stores.

## Glossary terms
- **ENGRAM** — the memory system: typed extraction (episodic/semantic/procedural) + single router + dense per-type top-k retrieval with set-based merge/dedup and K=25 truncation.
- **Episodic / semantic / procedural memory** — the three typed stores: events-in-time, stable facts/preferences, instructions/workflows respectively.
- **Router** — the component emitting a three-bit mask $`r(u_t) \in \{0,1\}^3`$ deciding which store(s) a turn updates.
- **Extractor** — a (prompted) function converting a turn into a normalized typed record.
- **Encoder $`g`$** — the embedding function $`g : \mathcal{U} \to \mathbb{R}^d`$ producing the dense vector for each record and each query.
- **$`K`$ (truncation budget)** — the upper limit (K=25) on the final merged, deduplicated evidence set passed to the answering model.
- **LoCoMo** — a multi-session conversational-QA benchmark (10 dialogues, ~600 turns & ~16K tokens each, up to 32 sessions; five QA categories, adversarial excluded).
- **LongMemEval / LongMemEval$`_S`$** — a longer-horizon interactive-memory benchmark (500 questions, five abilities); the $`S`$ scale is ~115K tokens per problem.
- **LLM-as-a-Judge** — a separate LLM (gpt-4o-mini) grading semantic correctness; ENGRAM's principal metric, reported mean ± 1 SD over three runs.
- **F1 / BLEU-1 (B1)** — lexical-overlap diagnostics, reported alongside but not the primary correctness measure.

## Quotes
- "[W]e argue for a different point on the design spectrum: a compact memory layer that is intentionally simple yet sufficient to deliver state-of-the-art accuracy and reliable performance." (§1 Introduction, p.1)
- "ENGRAM attains state-of-the-art results on the LoCoMo benchmark ... and exceeds the full-context baseline by 15 absolute points on LongMemEval ... while using only ≈1% of the tokens." (Abstract, p.1)
- "careful memory typing and straightforward dense retrieval suffice to deliver state-of-the-art long-term consistency." (§7 Conclusion, p.9)

## Open Questions
- **What does the 20 in the tables stand for?** Tables 1 and 2 print 20 for ENGRAM, while the headline score and token count are those of a final budget of K=25 (Appendix A.2). Is 20 perhaps the number taken from each store before merging? The paper does not say.
- **How robust is the minimal router?** The router is intentionally minimal, so (the paper's own limitation) complex utterances spanning multiple categories "may require soft routing or overlapping writes." How much accuracy is lost on such turns, and would a learned router help?
- **Judge bias.** Correctness is graded by gpt-4o-mini as the LLM-as-Judge (and gpt-4o-mini is also the answering backbone). The paper flags judge bias as a limitation; how sensitive are the rankings to the judge model/prompt, and to using the same model family for answering and judging?
- **Text-only and English-centric.** The paper calls the current formulation text-only and English-centric; extending it to multilingual and multimodal settings would need type-aware encoders and language-specific extractors (paper's stated limitation).
- **Editing, decay and privacy.** The authors leave control over stored memories (editing, redaction, temporal decay, privacy constraints) and budgets that adapt to the query or the memory type to future work (§6, §7).
- **Catastrophic dense-retrieval misses.** Effectiveness depends on dense-retrieval quality; paraphrased facts outside the embedder's neighbourhood can be missed and propagate directly to answers (paper's stated limitation).
- **Typed separation vs cross-type interactions.** ENGRAM's central typed-separation design has a stated trade-off the paper flags: typed separation "improves interpretability but may under-represent cross-type interactions that benefit from joint modeling" (e.g. procedural steps conditioned on evolving episodic context); the paper points to fine-tuning explicit memory interfaces as a complementary path (Modarressi et al., 2024). How much do such cross-type dependencies cost ENGRAM in practice, and would the paper's own suggested "lightweight cross-type re-ranking" recover them? (Paper's stated limitation — the downside of the typing that ## Key innovation presents only with its upside.)
