---
title: "Are we ready for an agent-native memory system?"
type: source
tags: [LLM, agent, memory, evaluation, benchmark, retrieval, RAG]
created: 2026-07-07
last_updated: 2026-12-28
status: cross-verified
sources: [zhou2026agentmemory]
citation_key: zhou2026agentmemory
arxiv_id: "2606.24775"
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "A data-management framework that decomposes agent memory into four modules (representation & storage, extraction, retrieval & routing, maintenance) and, under one unified testbed, benchmarks 12 memory systems plus 2 baselines end to end across 5 workloads / 11 datasets, with single-module ablations of selected systems."
lineage: []
task: agent-memory-evaluation
venue: "arXiv preprint (cs.CL)"
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Are we ready for an agent-native memory system? (2026)

## TL;DR
A systematic experimental study that reframes LLM-agent memory as a **data-management system** rather than an opaque add-on, decomposing it into four modules — representation & storage, extraction, retrieval & routing, and maintenance — and benchmarking **12 representative memory systems plus two reference baselines** across **five workloads spanning 11 datasets**. The central finding: **no single memory architecture dominates across all scenarios**; effectiveness depends on how well the memory structure matches the workload's bottleneck, and **localized maintenance is more cost-efficient than global reorganization**.

## 🎓 For the newcomer

- **Intuition** — When an [LLM](../concepts/language-model.md)-based *agent* runs for a long time (many conversation turns, many tool calls), it needs to remember things beyond its short "context window": user preferences, past events, intermediate results. The software that stores, updates, and fetches that information is the agent's **memory system**. Many such systems have appeared, but they have been judged mainly by a final task score (e.g., did the agent answer correctly?). This paper objects that this treats a memory system as a "monolithic black box", like grading a machine only by its final output while ignoring how it works inside. Instead, the authors describe all memory systems by the same four parts and test in two ways. They compare whole systems on several workloads, for accuracy, retrieval quality, robustness to updates, long-run stability, and operational cost. Then, with two or three systems for each part and on one or two test sets, they change one part at a time.

- **Prerequisites** — [language-model](../concepts/language-model.md) (the model the agent is built on); [prompting](../concepts/prompting.md) (how information is fed into the model's context each turn) and [in-context-learning](../concepts/in-context-learning.md) (the model's ability to then *use* that in-context information to perform a task, with no weight updates); [embedding-space](../concepts/embedding-space.md) (dense vectors used for "semantic" retrieval); the memory-system predecessors this paper engages — [MemGPT](src-memgpt-2023.md) (a.k.a. Letta) and [Mem0](src-mem0-2025.md) are both benchmarked here (they appear in the evaluated roster / Table 2), while [MemoryBank](src-memorybank-2023.md) is cited only as the §1 "Stream-and-Reflection" archetype, not itself in the evaluated set. Helpful background: Retrieval-Augmented Generation (RAG), typically a *stateless, read-only* retrieval step, which the paper explicitly distinguishes from a memory system.

- **Analogy (flagged as an analogy, grounded in epidemiology / data science)** — Think of an agent memory system as a **longitudinal data pipeline for a cohort study**. The four modules map roughly onto (i) the *data model / schema* (how records are stored — flat text vs a relational/graph structure), (ii) *case ascertainment / phenotyping* (how raw observations are turned into structured records), (iii) *query & record-linkage* (retrieving the right records for a question), and (iv) *data curation / versioning* (handling corrections, deduplication, and retiring stale records). The paper's core methodological complaint — that judging a memory system only by an end-to-end score (F1, BLEU) hides where it fails — is the same instinct an epidemiologist has when refusing to trust a single summary estimate without auditing each pipeline stage (measurement error, selection, confounding, missing-data handling). One failure that the paper names, *"hallucinations of the past"* (a system returning a fact that was true earlier but has since been updated), is loosely analogous to **using an outdated exposure status** — a record correct at baseline but no longer valid, causing misclassification. These are illustrative parallels, not identities: nothing here involves causal estimation or bias formulas.

- **Why it mattered** — Agent memory had grown into a "highly fragmented landscape that lacks systematic evaluation from a data management perspective". By supplying a shared four-module vocabulary, a unified testbed, and per-module ablations, the paper lets practitioners reason about *why* one memory design beats another on a given workload, and gives a checklist of empirical trade-offs (structure vs cost, compression vs recoverability, planning a search vs adding a reflection step to it) for choosing a memory architecture.

## Background

The paper situates itself against the rapid evolution of memory for LLM agents "from simple retrieval-augmented mechanisms into a data management system that supports persistent information storage, retrieval, update, consolidation, and dynamic lifecycle governance." Agent frameworks rely on external memory systems (the paper names Mem0, Letta, Zep, and A-MEM) to "actively write, update, index, and route relevant context back into the reasoning loop"; a poorly designed memory architecture can cause "factual contradictions, catastrophic forgetting, or unacceptable latencies during continuous execution" (§1).

The authors identify four limitations of existing evaluations (§1–2):
1. They **fail to evaluate many representative architectures** under unified workloads (e.g., MemoChat, MemTree, and LightMem "have not been included in prior evaluations"); database-community efforts limit scope to "a few chatbot-centric datasets (e.g., LoCoMo and LongMemEval only)."
2. They predominantly rely on **single-sided, end-to-end task-success metrics (e.g., F1 and BLEU)** rather than isolating multi-dimensional indicators like evidence-level retrieval fidelity, dynamic-update robustness under conflicting knowledge, and long-horizon stability.
3. They **rarely measure operational costs** (index construction time, query latency) that matter for production.
4. They **treat memory systems as monolithic black boxes** rather than decomposing them into data-management modules.

The paper limits itself to "memory-centric systems, rather than task-specific agent frameworks where memory is an auxiliary module" (§1). It also draws two scope boundaries (§2): agent memory is distinguished from **RAG** (which "typically operates as a stateless, read-only retrieval primitive") and from **context engineering** ("the broader practice of curating the finite LLM context window at each inference turn"); and its workloads differ from traditional database **OLTP/OLAP** because access is "often semantic rather than purely predicate-based," contents "evolve under continuous and potentially conflicting observations," and workloads are "highly heterogeneous in both access pattern and granularity."

## Method

**The four-module framework.** The paper formalizes an agent memory system as a tuple of four modules $`\mathcal{M}_{sys} = \langle \mathcal{R}, \mathcal{S}, \mathcal{Q}, \mathcal{U} \rangle`$ (§2, Table 1; $`\mathcal{M}`$ alone stands for the agent memory itself), each governing a distinct phase of the memory lifecycle:

- **$`\mathcal{R}`$ — Memory Representation and Storage:** a mapping defining logical and physical format. Logical representation spans "simple primitives (discrete tokens, continuous vectors) to complex topologies (knowledge graphs, trees, and composites)"; physical storage spans "transient registers, specialized single-engine databases, or multi-engine backends."
- **$`\mathcal{S}`$ — Memory Extraction:** how "heterogeneous input streams (e.g., multi-turn dialogues, tool logs) are transformed into logical memory primitives via pipelines such as raw sequence concatenation, schema-free semantic extraction, or schema-constrained structured extraction."
- **$`\mathcal{Q}`$ — Memory Retrieval and Routing:** a function identifying relevant memory subsets for a query context, spanning "native attention-based retrieval, semantic $`K`$-nearest neighbor search, topological subgraph traversal, autonomous agentic routing via LLM planning, and multi-stage hybrid execution."
- **$`\mathcal{U}`$ — Memory Maintenance:** lifecycle policies decomposed into three sub-operations — "(a) Conflict Resolution and Versioning ... (b) Capacity Management ... (c) Semantic Consolidation."

**Memory types.** Along the temporal axis, short-term memory holds "the volatile state of an ongoing session" while long-term memory "persists across sessions"; along the functional axis, long-term memory divides into kinds such as episodic (past events), semantic (abstracted factual knowledge), procedural (reusable action strategies), and user preferences (§2).

**Taxonomy (§3, Table 1).** For each module the paper builds a structured taxonomy of representative component methods, grouping systems into **three** families: **Sequential Context**, **Structural Topological**, and **Multi-Paradigm Hybrid**. The legends of Figures 7 and 11 add a **fourth** category, **Reference Baselines**, which is **not** a Table 1 system family — it groups the two reference baselines, Long Context and Embedding RAG. Four archetypal architectures are named in §1:
1. **Stream-and-Reflection Memory System** (e.g., MemoryBank) — timestamped memory streams periodically summarized into higher-level reflections.
2. **Hierarchical Tiered Memory System** (e.g., MemGPT) — memory in multiple levels with explicit movement (eviction, promotion) across tiers, separating core memory from archival storage.
3. **Knowledge Graph Memory System** (e.g., Mem0's graph variant, Zep) — entities, relations, and temporal evolution in structured (e.g., temporal knowledge graph) form, often with entity disambiguation and conflict resolution.
4. **Composite Hybrid Memory System** (e.g., A-MEM) — schema-aware memory objects routed across multiple storage substrates, separating runtime state (e.g., KV caches) from long-term storage (vector, graph, keyword indexes).

The four types and the three families are two different groupings: Figure 1 labels the tiered type "Structural Topological", but Table 1 lists Letta (MemGPT) under Multi-Paradigm Hybrid.

**Testbed.** End-to-end evaluations run "under a unified and fair testbed (e.g., unified time-overhead traces)" across five benchmark workloads and 11 datasets, over 12 representative memory systems, from five perspectives: task effectiveness (RQ1), retrieval fidelity (RQ2), dynamic update robustness (RQ3), long-horizon stability (RQ4), and operational cost (RQ5). Component analysis (§5) generates "controlled variants that modify one module at a time" to isolate each module's contribution (M1–M4). Code: `github.com/OpenDataBox/MemoryData`; taxonomy list: `github.com/OpenDataBox/awesome-agent-memory`.

## Results

> **Faithfulness note.** Values below are transcribed **verbatim** from the paper's running text (the observation paragraphs, which the paper numbers up to O11, and the Finding boxes, which quote the figures) and from Table 2. Many of this paper's numbers live in dense multi-panel charts (Figures 7–12) whose text extraction was imperfect; only prose-stated and cleanly-tabulated numbers are reproduced here. The paper introduces Findings 1, 3, 7, and 9 with "suggests", 4 and 8 with "indicates", and 2, 5, and 6 with "shows". Values and names said to come from Figure 7, 8a, 9, 10, 11, or 12 were read from the page rendered as a picture.

**Systems evaluated.** The study reports **12 representative memory systems and two reference baselines (Long Context and Embedding RAG)** across five workloads / 11 datasets. The LongMemEval panels of Figure 7 show the 12 by name: **MemAgent, Mem0, MemoChat, Cognee, Zep (labelled "Zep Local" there), MemTree, Letta (a.k.a. MemGPT), LightMem, SimpleMem, MemOS, MemoryOS, and A-MEM**; its LoCoMo and DB-Bench panels leave out MemAgent. Table 1's taxonomy lists 14 entries: these 12, MEM1, and Mem0's graph variant (Mem0$`^g`$). Different research questions use different subsets (RQ1: 12 systems; RQ2 and RQ5: 8 systems; RQ3 update-robustness: 11 systems; RQ4: 12 systems).

### RQ1 — Overall Effectiveness (§4.1)
Setting: 12 systems + 2 baselines on three end-to-end workloads — **LoCoMo** (long-conversation QA; unweighted mean of category-level Exact Match (EM) and Answer F1 over four-category queries), **LongMemEval** (multi-session; Substring EM, ROUGE-L F1, ROUGE-L Recall, and GPT-5.4-based LLM Judge Accuracy from MemoryAgentBench), and **DB-Bench** (procedural DB-operation execution from LifelongAgentBench; EM and Task Success Rate).

- **Observation (Cross-Workload Effectiveness):** "No single memory system dominates all workloads." The leading systems shift: on LongMemEval, "Zep reaches **48.0** LLM Judge Accuracy and Cognee attains **35.3** ROUGE-L F1"; on LoCoMo exactness, "MemOS reaches **11.5** Exact Match (EM)"; on DB-Bench, "Long Context achieves **48.20** EM and MemoChat reaches **55.40** Task Success Rate." Among methods with full workload coverage, "MemoryOS and MemOS remain closest to the frontier overall." **Text and figure disagree on DB-Bench:** in Figure 7 (g, h) the highest bar in both panels is Letta, with 61.6 EM and 61.6 Task Success Rate; the text does not mention it.
- **Observation (Beyond Exact Match):** EM stays informative for short canonical answers "but it becomes insufficient when correctness depends on paraphrastic synthesis or executable success"; on DB-Bench "Long Context achieves the best Exact Match (EM), but MemoChat attains a substantially higher Task Success Rate" (Figure 7 shows Letta above both, see the note above).
- **Finding 1 (Workload-Aligned Memory):** "strong agent memory is not defined by a single universal representation, but by how well it supports the dominant workload bottleneck."

### RQ2 — Memory Retrieval Fidelity (§4.2)
Setting: 8 systems on LoCoMo (source-level gold evidence); metrics Recall@K (a hit requires that the top-K retrieved source groups contain the annotated gold evidence) and Recall@10 over six evidence-distance-gap bins (1–5 to 26–31).

- **Observation (Structured Evidence Expansion):** "SimpleMem achieves the highest Recall@1 (**39.0**), but A-MEM and MemTree become clearly stronger at larger retrieval budgets, reaching **69.5/85.9** and **59.7/80.5** on Recall@5/@10, respectively" (in Figure 8a SimpleMem has 64.6 at Recall@5, which is above MemTree's value). A-MEM and MemTree also remain "much more stable as the evidence distance gap increases", while "the flat Embedding RAG baseline drops sharply after the shortest-gap bin." The paper says that this pattern suggests that strong memory retrieval "is not mainly a top-1 ranking problem, but an evidence-completion problem."
- **Finding 2 (Evidence-Centric Memory Organization):** retrieval quality "depends more on how a system organizes evidence for later reconstruction than on how well it ranks one relevant memory first."

### RQ3 — Memory Evolution Robustness (§4.3)
Two sub-experiments: (1) Update Robustness (Table 2, 11 systems on LongMemEval Knowledge Update + Temporal Reasoning, and LoCoMo Temporal) and (2) Backbone Robustness Ablation (Figure 9, "6 representative memory settings under 4 LLM backbones" on LoCoMo; the figure shows five settings).

**Table 2 — Robustness over Memory Update Settings** (transcribed verbatim; columns: LoCoMo Temporal [Exact Match, Answer F1]; LongMemEval Knowledge Update [Substring EM, ROUGE-L F1]; LongMemEval Temporal Reasoning [Substring EM, ROUGE-L F1]):

| Method | LoCoMo Exact Match | LoCoMo Answer F1 | Know.Update Substr. EM | Know.Update ROUGE-L F1 | Temporal Reason. Substr. EM | Temporal Reason. ROUGE-L F1 |
|---|---|---|---|---|---|---|
| Long Context | 8.1 | 26.9 | 20.0 | 18.0 | 12.0 | 24.0 |
| Embedding RAG | 1.6 | 7.9 | 20.0 | 17.8 | 10.7 | 22.7 |
| Mem0 | 3.2 | 6.0 | 15.6 | 17.1 | 10.7 | 22.4 |
| MemoChat | 2.4 | 15.4 | 8.9 | 12.9 | 10.7 | 25.3 |
| Cognee | 4.0 | 28.1 | 37.8 | 34.0 | 18.7 | 35.8 |
| Zep | 4.8 | 18.1 | 44.4 | 36.8 | 13.3 | 30.5 |
| MemTree | 5.6 | 18.6 | 31.1 | 30.6 | 8.0 | 29.9 |
| Letta (MemGPT) | 0.0 | 7.1 | 17.8 | 5.7 | 12.0 | 8.8 |
| LightMem | 4.0 | 20.1 | 15.6 | 20.2 | 12.0 | 28.6 |
| SimpleMem | 4.4 | 8.1 | 6.7 | 7.4 | 8.0 | 22.6 |
| MemOS | 8.9 | 28.0 | 28.9 | 30.5 | 12.0 | 31.1 |
| MemoryOS | 3.2 | 22.7 | 35.6 | 32.2 | 16.0 | 31.6 |
| A-MEM | 4.8 | 17.7 | 26.7 | 22.8 | 8.0 | 22.5 |

- **Observation (Temporal State Externalization):** "Zep leads Knowledge Update with **44.4** Substring EM and **36.8** ROUGE-L F1"; "Cognee leads Temporal Reasoning with **18.7** Substring EM and **35.8** ROUGE-L F1"; "MemOS attains the highest LoCoMo Exact Match (EM) at **8.9** while Cognee attains the highest Answer F1 at **28.1**." Cognee, MemOS, and MemoryOS "remain closest to the frontier overall."
- **Observation (Backbone Robustness):** "Backbone variation changes absolute answer quality more than it changes which memory pipeline remains effective." "MemOS remains the strongest memory-based configuration at **32.2, 41.2, 38.6, and 41.2**" (Answer F1 with Qwen3-8B, DeepSeek-Chat, GPT-5.4-mini, and GPT-5.4); "the only notable reversal is local, where A-MEM overtakes MemTree under GPT-5.4-mini and GPT-5.4."
- **Finding 3 (Temporal Update Fidelity):** "reliable post-update behavior is a pipeline-level design problem rather than a pure model-capacity problem."

### RQ4 — Long Horizon Memory Stability (§4.4)
Setting: 12 systems across 3 benchmarks (Figure 10a leaves out Mem0 and Cognee; Figures 10b and 10c leave out MemAgent) — LongBench (Accuracy over Short/Medium/Long context buckets), LongMemEval (ROUGE-L F1 over history-session-count bins), LoCoMo (Answer F1 over evidence-distance-gap bins).

- **Observation (Long-Horizon Evidence Preservation):** on LongBench, "SimpleMem stays nearly unchanged from the Short to Medium buckets (**35.2 to 34.9** Accuracy), whereas Long Context drops from **42.6 to 19.0**" (in the Long bucket of Figure 10a, read off the axis, Long Context is higher again, at about 27, SimpleMem is at about 30, and Embedding RAG is highest, at about 36); on LoCoMo, "Embedding RAG falls from **37.1 to 7.4** Answer F1 as the evidence gap widens," while graph-/consolidated-memory systems (Cognee, MemOS, MemoryOS) "remain substantially higher."
- **Finding 4 (Horizon-Structured Memory):** as horizon grows, "the main challenge shifts from storing more history to choosing the right abstraction over it."

### RQ5 — Memory Operation Cost (§4.5)
Setting: 8 systems, unified time-overhead traces. Metrics: (1) Utility–latency trade-off (Avg. Operation Latency/Query = construction time + query time; Normalized Utility = mean of six min–max normalized answer-quality metrics from LoCoMo + LongMemEval) and (2) cross-workload Outlier-Filtered Avg. Total Latency/Query on three benchmarks (Figure 11b, which leaves out Cognee).

- **Observation (Localized Maintenance):** among memory-augmented systems, LightMem and MemTree "occupy the strongest efficiency frontier", with "LightMem reaching **48.3** Normalized Utility at **3.67 s** Avg. Operation Latency/Query and MemTree reaching **63.5** at **15.9 s**; both are clearly more efficient than MemoChat (**28.0** at **15.4 s**), Mem0 (**21.4** at **35.9 s**), and A-MEM (**57.7** at **17.9 s**)." Higher-utility structured systems move markedly to the expensive side: "MemoryOS reaches **82.0** Normalized Utility only at **28.6 s**, while Cognee and Zep exceed **84** utility only after **116.5 s** and **155.1 s**." On LongBench latency: "LightMem remains at **17.3 s** and MemTree at **116.7 s**, whereas Mem0, MemoChat, MemoryOS, and A-MEM rise to **374.2, 460.2, 490.0, and 552.1 s**, respectively" (Figure 11b shows Zep far higher still, at 2867 s, which the text does not mention).
- **Finding 5 (Operational Scaling Rule):** "efficiency is governed by maintenance scope rather than structure alone."

### Fine-grained component ablations (§5)

*(This page's own note, not a statement of the paper.)* Compare the scores below only within one table or figure, not with those of RQ1 and not from one of these tests to another. The same system can have quite different scores on the same test set and measure. On LoCoMo, LightMem has an Exact Match of 9.3 in Figure 7 but 24.2 in Table 3; the Long Context baseline has an Answer F1 of 32.8 in Figure 7 but 21.3 in Figure 12; and MemoChat has an Answer F1 of 33.5 or 34.4 in Table 4 but 16.6 at its default setting in Figure 12. The paper does not explain these differences.

**M1 — Representation & Storage (Table 3).** "LightMem User-Only Raw achieves the best result on all four metrics" (LoCoMo EM/Ans. F1 = **24.2 / 38.9**; LongMemEval Substr. EM / ROUGE-L F1 = **26.0 / 31.4**), while "User-Only Compressed remains close on LoCoMo (Ans. F1: **38.6** vs. **38.9**; EM: **23.6** vs. **24.2**) but drops sharply on LongMemEval (Substring EM: **10.7** vs. **26.0**)." **Finding 6 (Representation Granularity):** "preserving usable evidence matters more than making memory more compact or more structured."

**M2 — Extraction (Table 4).** "MemoChat Heuristic Topic improves LongMemEval over LLM Topic (**10.7 vs. 7.3** Substr. EM; **18.6 vs. 15.9** ROUGE-L F1) while keeping LoCoMo nearly unchanged (**23.0/33.5 vs. 22.5/34.4** EM/Ans. F1)"; "MemOS Fast Memorize far exceeds Fine Memorize on LoCoMo (**25.5 vs. 2.5** EM; **40.8 vs. 5.0** Ans. F1) despite lower LongMemEval scores (**20.7 vs. 22.3** Substr. EM; **26.1 vs. 30.2** ROUGE-L F1)"; "LightMem Hybrid Raw slightly improves LoCoMo over User-Only Raw (**25.5 vs. 24.2** EM; **39.7 vs. 38.9** Ans. F1) with nearly unchanged LongMemEval results (**25.3 vs. 26.0** Substr. EM; both **31.4** ROUGE-L F1)" (Hybrid Raw takes the raw text of both the user's and the assistant's turns). **Finding 7 (Late Filtering Principle):** extraction "should preserve context at write time rather than aggressively filter details."

**M3 — Retrieval & Routing (Table 5; Ans. F1 and recall on LoCoMo, Substr. EM and ROUGE-L F1 on LongMemEval).** "A-MEM achieves its best performance with Hybrid-Balanced, reaching **24.6** Ans. F1 and **27.5** Substr. EM, compared with **23.0 and 24.3** under Hybrid Sparse-Leaning" (here "hybrid" means a mix of dense and sparse search: Hybrid-Balanced "uses a moderate dense–sparse fusion", Sparse-Leaning "increases the sparse contribution"); "SimpleMem achieves its best performance with Planning Only, reaching **20.7** Ans. F1, **90.6** Strict Rec., **21.7** Substr. EM, and **27.9** ROUGE-L F1, above both No Planning and Planning + Reflect." **Finding 8 (Retrieval Strategy Guidance):** "retrieval quality improves most from targeted structure rather than added complexity"; "once a route is already specified, extra reflection brings limited benefit."

**M4 — Maintenance (Figure 12; LoCoMo only).** "MemoryOS (Conservative-Merge), improves over default MemoryOS from **23.2 to 23.5** in Ans. F1 and from **22.4 to 22.8** in Substr. EM, whereas delaying flushes lowers the same system to **20.6/19.5**, and forcing single-topic summaries in MemoChat also underperforms its default setting at **16.2/16.8** versus **16.6/18.4**; Long Context remains highest on Substr. EM at **23.7**." **Finding 9 (Maintenance Design Principle):** memory maintenance "works best under a balanced update regime."

### Six headline questions (§1)
1. **Effective across workloads?** "No single memory architecture dominates all scenarios. Composite hybrid systems lead on conversational QA, while graph-based methods excel in single-hop factual recall but struggle with temporal reasoning."
2. **Retrieve stored evidence accurately?** "Explicit query planning and balanced hybrid search maximize contextual relevance," but "retrieval accuracy degrades significantly as the temporal distance between the evidence and the query increases."
3. **Robust under dynamic updates?** "Graph-based methods handle knowledge updates most reliably, whereas popular fact-extraction plugins and append-only stores struggle with targeted overwrites. Systems lacking lifecycle management return stale facts, leading to 'hallucinations of the past'."
4. **Stable over long horizons?** "Many append-only memory stores suffer from catastrophic degradation ... raw long-context retrieval still outperforms most memory-backed approaches" for time-dependent queries.
5. **Operational costs?** "Highly structured systems incur orders-of-magnitude higher index construction time and query latency than lightweight stores, yet do not consistently deliver proportional accuracy gains."
6. **When do components go wrong?** "Each layer of abstraction (e.g., compression, summarization, and fact extraction) progressively discards information ... fine-grained LLM-based extraction can yield modest precision gains but substantially degrade multi-hop reasoning ... conservative memory consolidation serves as the best default maintenance strategy."

This page's own reading, not a statement of the paper: Table 2 gives a mixed picture on answers 1 and 4. Cognee, a graph-based system, leads LongMemEval Temporal Reasoning. There, 7 of the 11 memory systems also have a higher ROUGE-L F1 than Long Context, and 3 of the 11 a higher Substring EM; on LoCoMo Temporal, Long Context is indeed ahead of most.

## Figures


**Provenance discipline (per skill):** the descriptions below are drawn from the source **text** — verbatim figure captions (the `Figure N:` / `Table N:` blocks) and, where quoted, verbatim in-figure panel labels (strings rendered inside the diagrams). They are NOT from visual interpretation of the diagram images, except where a figure is said to have been read as a picture (Figures 7, 8a, 9, 10, 11, and 12). Panel identifiers such as "(a)", "(b)", "1", "2", "3" are **in-figure labels**; the caption of Figure 10 uses "(a)", "(b)", and "(c)" too.

Collective attribution (no image reproduced): *All figures and tables — Zhou et al. (2026), "Are We Ready For An Agent-Native Memory System?", arXiv:2606.24775.*

- **Figure 1** (caption): "Typical Execution Workflows of Agent Memory." In-figure panel labels: "(a) Structural Topological (Streaming Logs)", "(b) Structural Topological (Hierarchical Tiers)", "(c) Structural Topological (Knowledge Graph)", "(d) Multi-Paradigm Hybrid Memory System" — the four archetypal architectures.
- **Figure 2** (caption): "Memory Representation Methods." In-figure labels: "1 Token-Level Sequence" (with "(a) Explicit Discrete Text Token", "(b) Implicit Continuous Vector Token"), "2 Graph & Tree-Based Topology" (with "(a) Temporal Knowledge Graph", "(b) Hierarchical Tree Structures"), "3 Heterogeneous Composite Representation".
- **Figure 3** (caption): "Memory Storage Methods." In-figure labels: "1 Transient In-Context Register", "2 Specialized Single-Engine", "3 Heterogeneous Multi-Engine".
- **Figure 4** (caption): "Memory Extraction Methods." In-figure labels: "1 Raw Sequence Concatenation", "2 Schema-Free Semantic Extraction", "3 Schema-Constrained Structured Extraction".
- **Figure 5** (caption): "Memory Retrieval Methods." In-figure labels: "1 Native Attention-Based Retrieval", "2 Semantic-Based Dense Retrieval", "3 Topological Subgraph Traversal", "4 Autonomous Agentic Routing", "5 Multi-Stage Hybrid Execution" (with "(a) Sequential Hybrid Routing", "(b) Parallel Ensemble Retrieval").
- **Figure 6** (caption): "Memory Maintenance Methods." In-figure labels: "1 Timestamp-Based Multi-Versioning", "2 Capacity-Driven Physical Eviction", "3 LLM-Driven Semantic Consolidation", "4 Continuous Parametric Optimization".
- **Figure 7** (caption): "Effectiveness of Memory Systems over LoCoMo, MemoryAgentBench (LongMemEval), LifeLongAgentBench (DB-Bench)." (8 bar-chart panels; the quoted RQ1 values are transcribed in `## Results`.)
- **Figure 8** (caption): "Retrieval Results of Memory Systems over LoCoMo." In-figure labels: "(a) Recall@k", "(b) Recall@k vs. Evidence Distance Gap".
- **Figure 9** (caption): "Ablation of LLM Backbones." (LoCoMo Answer F1 and Recall under 4 LLM backbones.)
- **Figure 10** (caption): "(a) Context-length robustness on LongBench; (b) Session-history growth on LongMemEval; (c) Temporal evidence-distance drift on LoCoMo."
- **Figure 11** (caption): "Operation Cost of Memory Systems." In-figure labels: "(a) Cost-Effectiveness Frontier", "(b) Three-Benchmark Operation Latency".
- **Figure 12** (caption): "Ablation of Maintenance Strategies." In-figure labels: "(a) LoCoMo: Answer F1", "(b) LoCoMo: Substring EM".
- **Table 1** (caption): "Taxonomy and Characteristics of Agent Memory Systems." — the master taxonomy mapping each named system to its Representation & Storage / Extraction / Retrieval & Routing / Maintenance methods.
- **Table 2** (caption): "Robustness over Memory Update Settings." — transcribed in full in `## Results` (RQ3).
- **Table 3** (caption): "Ablation of Representation and Storage Mechanisms."
- **Table 4** (caption): "Ablation of Memory Extraction Strategies."
- **Table 5** (caption): "Ablation of Retrieval and Routing Mechanisms."

## Key innovation

Two linked contributions. **(1) A data-management reframing of agent memory** into a formal four-module tuple $`\mathcal{M}_{sys} = \langle \mathcal{R}, \mathcal{S}, \mathcal{Q}, \mathcal{U} \rangle`$ (representation & storage, extraction, retrieval & routing, maintenance), with a structured taxonomy of the design choices inside each module — moving from "monolithic black box" evaluation to module-level analysis. **(2) A unified testbed** that supports both end-to-end benchmarking (12 systems + 2 baselines, 5 workloads, 11 datasets, five evaluation dimensions RQ1–RQ5) and **controlled single-module ablations** (M1–M4) that change one module at a time to attribute performance to specific design decisions. The empirical payoff is a set of nine findings; the abstract stresses that "no single architecture dominates across all scenarios" and that "localized maintenance is more cost-efficient than global reorganization."

## Lineage

**No parent**: This paper evaluates existing systems and does not present them as its own.

**Source not named**

- The four-module decomposition and its taxonomy: the paper presents them as its own. For the "data systems perspective" from which it defines the four modules it cites two works, Li, 2024, LLM for Data Management, and Wu, 2026, Memory in the LLM Era; it does not say that the modules were taken from them.
- The study design (end-to-end questions plus one-module-at-a-time variants): no source named.

## Connections

- [src-mem0-2025](src-mem0-2025.md) (evaluates) Mem0: Mem0, which extracts separate factual statements from conversations and stores them, is one of the memory systems this study tests, among other things on questions about updated facts, on questions about time, and for the time its operations take.
- [src-memgpt-2023](src-memgpt-2023.md) (evaluates) MemGPT: MemGPT, listed under the name Letta, is one of the memory systems this study tests. It stands for the tiered type: a core memory kept apart from archival storage, with explicit movement between the tiers.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: The study sets agent memory systems apart from retrieval-augmented generation (RAG), which typically looks up passages in a fixed collection to support a single generation step, and runs a simple form of RAG as a baseline in its tests.
- [agent-memory](../concepts/agent-memory.md) (applies) Agent memory: Agent memory is what the paper studies. It divides such memory into parts, for storing, extracting, finding and maintaining information, and examines it in systematic experiments.
- [language-model](../concepts/language-model.md) (applies) Language model: The memory systems tested serve agents driven by large language models. One experiment exchanges only the language model behind the memory system, and finds that this changes the ranking of the memory systems only modestly.
- [src-memorybank-2023](src-memorybank-2023.md) (cites) MemoryBank: MemoryBank is the example this paper gives for its first class of agent memory: experiences are kept as a time-stamped stream and summarised periodically into higher-level reflections.
- [src-generative-agents-2023](src-generative-agents-2023.md) (related) Generative agents: Generative Agents keeps a record of an agent’s experiences and generates higher-level reflections. This study describes a class of memory systems that also combine a stream of experiences with reflections.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: In the taxonomy’s dense retrieval category, queries and stored memories are represented as vectors in the same space. This lets the system fetch memories whose vectors are closest to the query.

## Common confusions

- **Agent memory system vs RAG.** The paper is explicit (§2): RAG "typically operates as a stateless, read-only retrieval primitive" over a static corpus for a single generation step; an agent memory system is "a persistent and updatable infrastructure ... [that] governs the full long-term memory lifecycle."
- **Agent memory system vs context engineering.** Context engineering "curat[es] the finite LLM context window at each inference turn"; a memory system manages agent-specific state over time, "rather than merely packing the current context window."
- **Agent memory vs traditional database (OLTP/OLAP).** Memory access is "often semantic rather than purely predicate-based," contents "evolve under continuous and potentially conflicting observations," and workloads are "highly heterogeneous."
- **EM vs downstream success.** One system can have the higher Exact Match and another the higher Task Success Rate (on DB-Bench, Long Context has 48.2 EM and 48.2 Task Success Rate, MemoChat 36.8 and 55.4; Figure 7) — exact output matching "does not fully capture whether memory supports successful execution."
- **MemOS is not MemoryOS.** These are two *distinct* evaluated systems with near-identical names and different results (e.g., Exact Match on LoCoMo's temporal questions, 8.9 vs 3.2 in Table 2). This naming space is a cluster of easily-confused "Mem*" names (Mem0, MemOS, MemoryOS, MemoryBank, MemAgent, MEM1, MemoChat, MemTree) — read them carefully.
- **"Reflection" has two meanings here.** In the Stream-and-Reflection type (e.g., MemoryBank) a reflection is a higher-level summary that is written back into the memory. In "Planning + Reflect" (Table 5) it is an extra step, on top of planning, when SimpleMem searches its memory. The finding that "extra reflection brings limited benefit" concerns only the second.
- **Short-term vs long-term; episodic vs semantic vs procedural memory** — the temporal and functional axes (§2) are distinct organizing dimensions, not synonyms.

## Glossary terms

- **Agent memory** — the persistent data-management object $`\mathcal{M}`$ that maintains cumulative state beyond a single inference step and makes it accessible to the agent during future reasoning/action.
- **Representation & Storage ($`\mathcal{R}`$)** — logical format (tokens / vectors / graphs / trees / composites) plus physical backend (registers / single-engine DB / multi-engine).
- **Extraction ($`\mathcal{S}`$)** — turning raw input streams into logical memory primitives (raw concatenation, schema-free, schema-constrained).
- **Retrieval & Routing ($`\mathcal{Q}`$)** — selecting relevant memory (attention-based, dense semantic, subgraph traversal, agentic routing, multi-stage hybrid).
- **Maintenance ($`\mathcal{U}`$)** — lifecycle policies: conflict resolution & versioning, capacity management (eviction), semantic consolidation.
- **Temporal knowledge graph** — graph memory encoding entities, relations, and their temporal validity (e.g., Zep, Mem0's graph variant).
- **"Hallucinations of the past"** — the paper's term for a system returning stale facts because it lacks lifecycle management to retire superseded information.
- **Long Context (baseline)** — the model is given the long text itself, without a memory system *(general background; the paper does not define it)*.
- **Exact Match and Substring EM** — the first asks whether the answer equals the expected one, the second whether the expected text occurs in the answer; the two should not be compared with each other *(general background; the paper does not define them)*.
- **Normalized Utility** — RQ5 metric: mean of six min–max normalized answer-quality metrics from LoCoMo and LongMemEval.
- **Evidence distance gap** — session distance between a query's final session and its earliest supporting evidence (RQ2/RQ4 binning).

## Quotes

- "no single architecture dominates across all scenarios; instead, effectiveness depends heavily on how well the memory structure aligns with the workload bottleneck." (Abstract)
- "we reveal cost-performance trade-offs under realistic workloads, showing localized maintenance is more cost-efficient than global reorganization." (Abstract)
- "Systems lacking lifecycle management return stale facts, leading to 'hallucinations of the past'." (§1 Introduction)
- "we study agent memory as a standalone data management object and system infrastructure, with explicit attention to how it is represented, stored, retrieved, updated, and maintained under real agent workloads." (§2 Preliminaries)
- "strong agent memory is not defined by a single universal representation, but by how well it supports the dominant workload bottleneck." (§4.1, Finding 1)

## Open Questions

- Why does the text on DB-Bench name Long Context (Exact Match) and MemoChat (Task Success Rate) as leaders although Figure 7 shows Letta highest on both? The paper does not say.
- The paper reports GPT-5.4 and GPT-5.4-mini among its answer backbones and GPT-5.4-based LLM Judge Accuracy; these model identities post-date this reader's knowledge and are transcribed verbatim from the source.
- Full grids of Tables 3, 4, and 5 (only prose-quoted cells are reproduced here) — worth backfilling from a clean extraction or the released testbed.
- The abstract says that the code is publicly available (`github.com/OpenDataBox/MemoryData`), the conclusion that the authors "will also release the testbed and evaluation framework"; reproducibility of the reported numbers depends on both.
- How far do small differences hold, such as the 0.3 and 0.4 points by which Conservative-Merge improves MemoryOS? The paper has no section on its own limitations and gives no intervals or repeated runs; the only group sizes it prints are those of the LongMemEval bins in Figure 10b (n = 9, 24, 30, and 12). It names language models only for the backbone comparison (Figure 9) and as the judge. It counts five workloads and 11 datasets without listing them; its experiments name LoCoMo, LongMemEval, DB-Bench, and LongBench. Two of its authors (Zhiyu Li and Feiyu Xiong, MemTensor) are also authors of MemOS, one of the systems compared; the paper does not comment on this.
