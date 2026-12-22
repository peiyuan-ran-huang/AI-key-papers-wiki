---
title: "Are we ready for an agent-native memory system?"
type: source
tags: [LLM, agent, memory, evaluation, benchmark, retrieval, RAG]
created: 2026-07-07
last_updated: 2026-12-09
status: cross-verified
sources: [zhou2026agentmemory]
citation_key: zhou2026agentmemory
arxiv_id: "2606.24775"
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "A data-management framework that decomposes agent memory into four modules (representation & storage, extraction, retrieval & routing, maintenance) and, under one unified testbed, systematically benchmarks 12 memory systems plus 2 baselines across 5 workloads / 11 datasets with both end-to-end and single-module ablation evaluation."
lineage: []
task: agent-memory-evaluation
venue: "arXiv preprint (cs.CL)"
audit_scope: facts-and-teaching
audited_on: 2026-07-07
audited_by: paper-audit-v0.8.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-07-07
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-07-07, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Are we ready for an agent-native memory system? (2026)

## TL;DR
A systematic experimental study that reframes LLM-agent memory as a **data-management system** rather than an opaque add-on, decomposing it into four modules — representation & storage, extraction, retrieval & routing, and maintenance — and benchmarking **12 representative memory systems plus two reference baselines** across **five workloads spanning 11 datasets**. The central finding: **no single memory architecture dominates across all scenarios**; effectiveness depends on how well the memory structure matches the workload's bottleneck, and **localized maintenance is more cost-efficient than global reorganization**.

## 🎓 For the newcomer

- **Intuition** — When an [LLM](../concepts/language-model.md)-based *agent* runs for a long time (many conversation turns, many tool calls), it needs to remember things beyond its short "context window": user preferences, past events, intermediate results. The software that stores, updates, and fetches that information is the agent's **memory system**. Many such systems have appeared, but people have mostly judged them only by a final task score (e.g., did the agent answer correctly?). This paper argues that is like grading a machine only by its final output while ignoring how it works inside. Instead, the authors break every memory system into four standard parts and test each part separately, on many workloads, measuring not just accuracy but also retrieval quality, robustness to updates, long-run stability, and operational cost.

- **Prerequisites** — [language-model](../concepts/language-model.md) (the model the agent is built on); [prompting](../concepts/prompting.md) (how information is fed into the model's context each turn) and [in-context-learning](../concepts/in-context-learning.md) (the model's ability to then *use* that in-context information to perform a task, with no weight updates); [embedding-space](../concepts/embedding-space.md) (dense vectors used for "semantic" retrieval); the memory-system predecessors this paper engages — [MemGPT](src-memgpt-2023.md) (a.k.a. Letta) and [Mem0](src-mem0-2025.md) are both benchmarked here (they appear in the evaluated roster / Table 2), while [MemoryBank](src-memorybank-2023.md) is cited only as the §1 "Stream-and-Reflection" archetype, not itself in the evaluated set. Helpful background: Retrieval-Augmented Generation (RAG), a *stateless, read-only* retrieval step the paper explicitly distinguishes from a memory system.

- **Analogy (flagged as an analogy, grounded in epidemiology / data science)** — Think of an agent memory system as a **longitudinal data pipeline for a cohort study**. The four modules map roughly onto (i) the *data model / schema* (how records are stored — flat text vs a relational/graph structure), (ii) *case ascertainment / phenotyping* (how raw observations are turned into structured records), (iii) *query & record-linkage* (retrieving the right records for a question), and (iv) *data curation / versioning* (handling corrections, deduplication, and retiring stale records). The paper's core methodological complaint — that judging a memory system only by an end-to-end score (F1, BLEU) hides where it fails — is the same instinct an epidemiologist has when refusing to trust a single summary estimate without auditing each pipeline stage (measurement error, selection, confounding, missing-data handling). Their vivid failure mode, *"hallucinations of the past"* (a system returning a fact that was true earlier but has since been updated), is loosely analogous to **using an outdated exposure status** or **immortal-time bias** — a record correct at baseline but no longer valid, causing misclassification. These are illustrative parallels, not identities: nothing here involves causal estimation or bias formulas.

- **Why it mattered** — Agent memory had proliferated into a "fragmented landscape" of incompatible systems evaluated in incompatible ways. By supplying a shared four-module vocabulary, a unified testbed, and per-module ablations, the paper lets practitioners reason about *why* one memory design beats another on a given workload, and gives a checklist of empirical trade-offs (structure vs cost, compression vs recoverability, planning vs reflection) for choosing a memory architecture.

## Background

The paper situates itself against the rapid evolution of memory for LLM agents "from simple retrieval-augmented mechanisms into a data management system that supports persistent information storage, retrieval, update, consolidation, and dynamic lifecycle governance." Agent frameworks rely on external memory systems (the paper names Mem0, Letta, Zep, and A-MEM) to "actively write, update, index, and route relevant context back into the reasoning loop"; a poorly designed memory architecture can cause "factual contradictions, catastrophic forgetting, or unacceptable latencies during continuous execution" (§1).

The authors identify four limitations of existing evaluations (§1–2):
1. They **fail to evaluate many representative architectures** under unified workloads (e.g., MemoChat, MemTree, and LightMem "have not been included in prior evaluations"); database-community efforts limit scope to "a few chatbot-centric datasets (e.g., LoCoMo and LongMemEval only)."
2. They rely on **single-sided, end-to-end task-success metrics (e.g., F1 and BLEU)** rather than isolating multi-dimensional indicators like evidence-level retrieval fidelity, dynamic-update robustness under conflicting knowledge, and long-horizon stability.
3. They **rarely measure operational costs** (index construction time, query latency) that matter for production.
4. They **treat memory systems as monolithic black boxes** rather than decomposing them into data-management modules.

The paper also draws two scope boundaries (§2): agent memory is distinguished from **RAG** (which "typically operates as a stateless, read-only retrieval primitive") and from **context engineering** ("the broader practice of curating the finite LLM context window at each inference turn"); and its workloads differ from traditional database **OLTP/OLAP** because access is "often semantic rather than purely predicate-based," contents "evolve under continuous and potentially conflicting observations," and workloads are "highly heterogeneous in both access pattern and granularity."

## Method

**The four-module framework.** The paper formalizes an agent memory system as a tuple of four modules $`M = \langle R, S, Q, U \rangle`$ (§2, Table 1), each governing a distinct phase of the memory lifecycle:

- **$`R`$ — Memory Representation and Storage:** a mapping defining logical and physical format. Logical representation spans "simple primitives (discrete tokens, continuous vectors) to complex topologies (knowledge graphs, trees, and composites)"; physical storage spans "transient registers, specialized single-engine databases, or multi-engine backends."
- **$`S`$ — Memory Extraction:** how "heterogeneous input streams (e.g., multi-turn dialogues, tool logs) are transformed into logical memory primitives via pipelines such as raw sequence concatenation, schema-free semantic extraction, or schema-constrained structured extraction."
- **$`Q`$ — Memory Retrieval and Routing:** a function identifying relevant memory subsets for a query context, spanning "native attention-based retrieval, semantic $`K`$-nearest neighbor search, topological subgraph traversal, autonomous agentic routing via LLM planning, and multi-stage hybrid execution."
- **$`U`$ — Memory Maintenance:** lifecycle policies decomposed into three sub-operations — "(a) Conflict Resolution and Versioning ... (b) Capacity Management ... (c) Semantic Consolidation."

**Memory types.** Along the temporal axis, short-term memory holds "the volatile state of an ongoing session" while long-term memory "persists across sessions"; along the functional axis, long-term memory divides into episodic (past events), semantic (abstracted factual knowledge), procedural (reusable action strategies), and user preferences (§2).

**Taxonomy (§3, Table 1).** For each module the paper builds a structured taxonomy of representative component methods, grouping systems into **three** families: **Sequential Context**, **Structural Topological**, and **Multi-Paradigm Hybrid**. The evaluation figures' legends (Figs 7–12) add a **fourth** category, **Reference Baselines**, which is **not** a Table 1 system family — it groups the no-memory/full-context reference conditions those charts plot against. (Until 2026-08-27 this sentence listed all four as Table 1 families.) Four archetypal architectures are named in §1:
1. **Stream-and-Reflection Memory System** (e.g., MemoryBank) — timestamped memory streams periodically summarized into higher-level reflections.
2. **Hierarchical Tiered Memory System** (e.g., MemGPT) — memory in multiple levels with explicit movement (eviction, promotion) across tiers, separating core memory from archival storage.
3. **Knowledge Graph Memory System** (e.g., Mem0, Zep) — entities, relations, and temporal evolution in structured (e.g., temporal knowledge graph) form, often with entity disambiguation and conflict resolution.
4. **Composite Hybrid Memory System** (e.g., A-MEM) — schema-aware memory objects routed across multiple storage substrates, separating runtime state (e.g., KV caches) from long-term storage (vector, graph, keyword indexes).

**Testbed.** End-to-end evaluations run "under a unified and fair testbed (e.g., unified time-overhead traces)" across five benchmark workloads and 11 datasets, over 12 representative memory systems, from five perspectives: task effectiveness (RQ1), retrieval fidelity (RQ2), dynamic update robustness (RQ3), long-horizon stability (RQ4), and operational cost (RQ5). Component analysis (§5) generates "controlled variants that modify one module at a time" to isolate each module's contribution (M1–M4). Code: `github.com/OpenDataBox/MemoryData`; taxonomy list: `github.com/OpenDataBox/awesome-agent-memory`.

## Results

> **Faithfulness note.** Values below are transcribed **verbatim** from the paper's running text (the O1–O11 observation paragraphs and Finding boxes, which quote the figures) and from Table 2. Many of this paper's numbers live in dense multi-panel bar charts (Figures 7–12) whose text extraction was imperfect; only prose-stated and cleanly-tabulated numbers are reproduced here. See `## Figures` and the ingest-review block. **The exact roster of the "12 systems" is partly inferred — see the auditor note.**

**Systems evaluated.** The study reports **12 representative memory systems and two reference baselines (Long Context and Embedding RAG)** across five workloads / 11 datasets. Table 1's taxonomy catalogues these named systems: **MemoChat, Mem0, MEM1, MemAgent, MemTree, Zep, Cognee, LightMem, SimpleMem, MemOS, MemoryOS, A-MEM, and Letta (a.k.a. MemGPT)**. Different research questions use different subsets (RQ1: 12 systems; RQ2 and RQ5: 8 systems; RQ3 update-robustness: 11 systems; RQ4: 12 systems).

### RQ1 — Overall Effectiveness (§4.1)
Setting: 12 systems + 2 baselines on three end-to-end workloads — **LoCoMo** (long-conversation QA; unweighted mean of category-level Exact Match (EM) and Answer F1 over four-category queries), **LongMemEval** (multi-session; Substring EM, ROUGE-L F1, ROUGE-L Recall, and GPT-5.4-based LLM Judge Accuracy from MemoryAgentBench), and **DB-Bench** (procedural DB-operation execution from LifelongAgentBench; EM and Task Success Rate).

- **Observation (Cross-Workload Effectiveness):** "No single memory system dominates all workloads." The leading systems shift: on LongMemEval, "Zep reaches **48.0** LLM Judge Accuracy and Cognee attains **35.3** ROUGE-L F1"; on LoCoMo exactness, "MemOS reaches **11.5** Exact Match (EM)"; on DB-Bench, "Long Context achieves **48.20** EM and MemoChat reaches **55.40** Task Success Rate." Among methods with full workload coverage, "MemoryOS and MemOS remain closest to the frontier overall."
- **Observation (Beyond Exact Match):** EM stays informative for short canonical answers "but it becomes insufficient when correctness depends on paraphrastic synthesis or executable success"; on DB-Bench "Long Context achieves the best Exact Match (EM), but MemoChat attains a substantially higher Task Success Rate."
- **Finding 1 (Workload-Aligned Memory):** "strong agent memory is not defined by a single universal representation, but by how well it supports the dominant workload bottleneck."

### RQ2 — Memory Retrieval Fidelity (§4.2)
Setting: 8 systems on LoCoMo (source-level gold evidence); metrics Recall@K and Recall@10 over six evidence-distance-gap bins (1–5 to 26–31).

- **Observation (Structured Evidence Expansion):** "SimpleMem achieves the highest Recall@1 (**39.0**), but A-MEM and MemTree become clearly stronger at larger retrieval budgets, reaching **69.5/85.9** and **59.7/80.5** on Recall@5/@10, respectively," while "the flat Embedding RAG baseline drops sharply after the shortest-gap bin." Retrieval "is not mainly a top-1 ranking problem, but an evidence-completion problem."
- **Finding 2 (Evidence-Centric Memory Organization):** retrieval quality "depends more on how a system organizes evidence for later reconstruction than on how well it ranks one relevant memory first."

### RQ3 — Memory Evolution Robustness (§4.3)
Two sub-experiments: (1) Update Robustness (Table 2, 11 systems on LongMemEval Knowledge Update + Temporal Reasoning, and LoCoMo Temporal) and (2) Backbone Robustness Ablation (Figure 9, "6 representative memory settings under 4 LLM backbones" on LoCoMo).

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
- **Observation (Backbone Robustness):** "Backbone variation changes absolute answer quality more than it changes which memory pipeline remains effective." "MemOS remains the strongest memory-based configuration at **32.2, 41.2, 38.6, and 41.2**" (Answer F1 across the four backbones); "the only notable reversal is local, where A-MEM overtakes MemTree under GPT-5.4-mini and GPT-5.4."
- **Finding 3 (Temporal Update Fidelity):** "reliable post-update behavior is a pipeline-level design problem rather than a pure model-capacity problem."

### RQ4 — Long Horizon Memory Stability (§4.4)
Setting: 12 systems across 3 benchmarks — LongBench (Accuracy over Short/Medium/Long context buckets), LongMemEval (ROUGE-L F1 over history-session-count bins), LoCoMo (Answer F1 over evidence-distance-gap bins).

- **Observation (Long-Horizon Evidence Preservation):** on LongBench, "SimpleMem stays nearly unchanged from the Short to Medium buckets (**35.2 to 34.9** Accuracy), whereas Long Context drops from **42.6 to 19.0**"; on LoCoMo, "Embedding RAG falls from **37.1 to 7.4** Answer F1 as the evidence gap widens," while graph-/consolidated-memory systems (Cognee, MemOS, MemoryOS) "remain substantially higher."
- **Finding 4 (Horizon-Structured Memory):** as horizon grows, "the main challenge shifts from storing more history to choosing the right abstraction over it."

### RQ5 — Memory Operation Cost (§4.5)
Setting: 8 systems, unified time-overhead traces. Metrics: (1) Utility–latency trade-off (Avg. Operation Latency/Query = construction time + query time; Normalized Utility = mean of six min–max normalized answer-quality metrics from LoCoMo + LongMemEval) and (2) cross-workload Outlier-Filtered Avg. Total Latency/Query on three benchmarks.

- **Observation (Localized Maintenance):** on the efficiency frontier, "LightMem reaching **48.3** Normalized Utility at **3.67 s** Avg. Operation Latency/Query and MemTree reaching **63.5** at **15.9 s**; both are clearly more efficient than MemoChat (**28.0** at **15.4 s**), Mem0 (**21.4** at **35.9 s**), and A-MEM (**57.7** at **17.9 s**)." Higher-utility structured systems move markedly to the expensive side: "MemoryOS reaches **82.0** Normalized Utility only at **28.6 s**, while Cognee and Zep exceed **84** utility only after **116.5 s** and **155.1 s**." On LongBench latency: "LightMem remains at **17.3 s** and MemTree at **116.7 s**, whereas Mem0, MemoChat, MemoryOS, and A-MEM rise to **374.2, 460.2, 490.0, and 552.1 s**, respectively."
- **Finding 5 (Operational Scaling Rule):** "efficiency is governed by maintenance scope rather than structure alone."

### Fine-grained component ablations (§5)

**M1 — Representation & Storage (Table 3).** "LightMem User-Only Raw achieves the best result on all four metrics" (LoCoMo EM/Ans. F1 = **24.2 / 38.9**; LongMemEval Substr. EM / ROUGE-L F1 = **26.0 / 31.4**), while "User-Only Compressed remains close on LoCoMo (Ans. F1: **38.6** vs. **38.9**; EM: **23.6** vs. **24.2**) but drops sharply on LongMemEval (Substring EM: **10.7** vs. **26.0**)." **Finding 6 (Representation Granularity):** "preserving usable evidence matters more than making memory more compact or more structured."

**M2 — Extraction (Table 4).** "MemoChat Heuristic Topic improves LongMemEval over LLM Topic (**10.7 vs. 7.3** Substr. EM; **18.6 vs. 15.9** ROUGE-L F1) while keeping LoCoMo nearly unchanged (**23.0/33.5 vs. 22.5/34.4** EM/Ans. F1)"; "MemOS Fast Memorize far exceeds Fine Memorize on LoCoMo (**25.5 vs. 2.5** EM; **40.8 vs. 5.0** Ans. F1) despite lower LongMemEval scores (**20.7 vs. 22.3** Substr. EM; **26.1 vs. 30.2** ROUGE-L F1)"; "LightMem Hybrid Raw slightly improves LoCoMo over User-Only Raw (**25.5 vs. 24.2** EM; **39.7 vs. 38.9** Ans. F1)." **Finding 7 (Late Filtering Principle):** extraction "should preserve context at write time rather than aggressively filter details."

**M3 — Retrieval & Routing (Table 5).** "A-MEM achieves its best performance with Hybrid-Balanced, reaching **24.6** Ans. F1 and **27.5** Substr. EM, compared with **23.0 and 24.3** under Hybrid Sparse-Leaning"; "SimpleMem achieves its best performance with Planning Only, reaching **20.7** Ans. F1, **90.6** Strict Rec., **21.7** Substr. EM, and **27.9** ROUGE-L F1, above both No Planning and Planning + Reflect." **Finding 8 (Retrieval Strategy Guidance):** "retrieval quality improves most from targeted structure rather than added complexity"; "once a route is already specified, extra reflection brings limited benefit."

**M4 — Maintenance (Figure 12).** "MemoryOS (Conservative-Merge), improves over default MemoryOS from **23.2 to 23.5** in Ans. F1 and from **22.4 to 22.8** in Substr. EM, whereas delaying flushes lowers the same system to **20.6/19.5**, and forcing single-topic summaries in MemoChat also underperforms its default setting at **16.2/16.8** versus **16.6/18.4**; Long Context remains highest on Substr. EM at **23.7**." **Finding 9 (Maintenance Design Principle):** memory maintenance "works best under a balanced update regime."

### Six headline questions (§1)
1. **Effective across workloads?** "No single memory architecture dominates all scenarios. Composite hybrid systems lead on conversational QA, while graph-based methods excel in single-hop factual recall but struggle with temporal reasoning."
2. **Retrieve stored evidence accurately?** "Explicit query planning and balanced hybrid search maximize contextual relevance," but "retrieval accuracy degrades significantly as the temporal distance between the evidence and the query increases."
3. **Robust under dynamic updates?** "Graph-based methods handle knowledge updates most reliably, whereas popular fact-extraction plugins and append-only stores struggle with targeted overwrites. Systems lacking lifecycle management return stale facts, leading to 'hallucinations of the past'."
4. **Stable over long horizons?** "Many append-only memory stores suffer from catastrophic degradation ... raw long-context retrieval still outperforms most memory-backed approaches" for time-dependent queries.
5. **Operational costs?** "Highly structured systems incur orders-of-magnitude higher index construction time and query latency than lightweight stores, yet do not consistently deliver proportional accuracy gains."
6. **When do components go wrong?** "Each layer of abstraction (e.g., compression, summarization, and fact extraction) progressively discards information ... fine-grained LLM-based extraction can yield modest precision gains but substantially degrade multi-hop reasoning ... conservative memory consolidation serves as the best default maintenance strategy."

## Figures


**Provenance discipline (per skill):** the descriptions below are drawn from the source **text** — verbatim figure captions (the `Figure N:` / `Table N:` blocks) and, where quoted, verbatim in-figure panel labels (strings rendered inside the diagrams). They are NOT from visual interpretation of the diagram images. Panel identifiers such as "(a)", "(b)", "1", "2", "3" are **in-figure labels**, not caption text.

Collective attribution: *All figures and tables — Zhou et al. (2026), "Are We Ready For An Agent-Native Memory System?", arXiv:2606.24775.*

- **Figure 1** (caption): "Typical Execution Workflows of Agent Memory." In-figure panel labels: "(a) Structural Topological (Streaming Logs)", "(b) Structural Topological (Hierarchical Tiers)", "(c) Structural Topological (Knowledge Graph)", "(d) Multi-Paradigm Hybrid Memory System" — the four archetypal architectures.
- **Figure 2** (caption): "Memory Representation Methods." In-figure labels: "(a) Explicit Discrete Text Token", "(b) Implicit Continuous Vector Token", "3 Heterogeneous Composite Representation" (given as the truncated "3 Composite" until 2026-08-27; the words reach this page through flattened layout text, which orders them "Heterogeneous 3 Composite Representation", so the badge position is reconstructed rather than read off a render) (with sub-panels "(a) Temporal Knowledge Graph", "(b) Hierarchical Tree Structures").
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

Two linked contributions. **(1) A data-management reframing of agent memory** into a formal four-module tuple $`M = \langle R, S, Q, U \rangle`$ (representation & storage, extraction, retrieval & routing, maintenance), with a structured taxonomy of the design choices inside each module — moving from "monolithic black box" evaluation to module-level analysis. **(2) A unified testbed** that supports both end-to-end benchmarking (12 systems + 2 baselines, 5 workloads, 11 datasets, five evaluation dimensions RQ1–RQ5) and **controlled single-module ablations** (M1–M4) that change one module at a time to attribute performance to specific design decisions. The empirical payoff is a set of nine actionable findings, headlined by "no single architecture dominates" and "localized maintenance is more cost-efficient than global reorganization."

## Lineage

**Builds on — nothing: `lineage: []`, which asserts that the paper makes no *per-work* derivation claim** (§2 as narrowed by `_meta/decisions/0020`). All three keys were withdrawn on 2026-08-25. **The old heading contained its own refutation**: it read "the memory systems **it evaluates** and the framing it extends", and a system a paper evaluates is §2's *measured against* class. This is a benchmarking study; it has **two** sentence-initial "Based on" sentences — the abstract's "**Based on these findings**, we identify promising directions towards building truly agent-native memory systems" and §1's "**Based on our experimental results and in-depth analysis**, we distill a set of insightful findings" (this page said "only" until 2026-08-27). **Both take the paper's own results as their object, so `lineage: []` is unaffected** — what was wrong is the count, not the conclusion. The first, whose object is the paper's own results.
- [src-memgpt-2023](src-memgpt-2023.md) — MemGPT / Letta (ref [25]), the hierarchical tiered (OS-inspired) memory design, **evaluated here** as "Letta (MemGPT)" and appearing as a system row in the results tables.
- [src-mem0-2025](src-mem0-2025.md) — Mem0 (ref [5]), the production knowledge-graph / fact-extraction memory, **a central system across every RQ** — i.e. one of the benchmarked systems, not an ancestor.
- [src-memorybank-2023](src-memorybank-2023.md) — MemoryBank (ref [39]) has one prose site, §1's taxonomy: "(1) **Stream-and-Reflection Memory System (e.g., MemoryBank [39])** maintains experiences as timestamped memory streams…" — an example naming a class of system, which this page's own `## Connections` already recorded as "cited only as the §1 'Stream-and-Reflection' archetype, **not** part of the evaluated roster".

**The page contradicted itself, and the `## Connections` half was right.** The same two relations that `## Lineage` typed `builds-on` were typed [src-memgpt-2023](src-memgpt-2023.md) (evaluates) and [src-mem0-2025](src-mem0-2025.md) (evaluates) in `## Connections`, described there as "the two vault memory pages this study directly **benchmarks**". All three `builds-on` verbs here were **cut** with the keys (Convention 12); the `evaluates` typing stands.

**Led to** — (forward-looking) a call for "truly agent-native memory systems", plus a *promised* release of the testbed and evaluation framework (as of the preprint only the code repo is public). Related vault siblings: the 2025 memory-orchestration papers ENGRAM (arXiv 2511.12960) and ENGRAM-R (arXiv 2511.12987).

## Connections

- [src-memgpt-2023](src-memgpt-2023.md) (evaluates) · [src-mem0-2025](src-mem0-2025.md) (evaluates) — the two vault memory pages this study directly benchmarks (as "Letta (MemGPT)" and Mem0, both in Table 2). [src-memorybank-2023](src-memorybank-2023.md) — MemoryBank (ref [39]) is cited only as the §1 "Stream-and-Reflection" archetype, **not** part of the evaluated roster (the `builds-on` verb was cut here too on 2026-08-25, with the `lineage:` key).
- [src-generative-agents-2023](src-generative-agents-2023.md) (contrasts-with) — Generative Agents pioneered the memory-stream + reflection idea that this paper's "Stream-and-Reflection" archetype generalizes; note it is **not** directly cited by this paper (link is a conceptual sibling, not a citation).
- [prompting](../concepts/prompting.md) — how retrieved memory is injected back into the agent's context each turn; [in-context-learning](../concepts/in-context-learning.md) — the capability by which the model then *uses* that injected context (no weight updates).
- [embedding-space](../concepts/embedding-space.md) — the dense-vector substrate underlying "Semantic-Based Dense Retrieval".
- [language-model](../concepts/language-model.md) — the backbone the memory systems wrap; RQ3's backbone ablation varies exactly this.

## Common confusions

- **Agent memory system vs RAG.** The paper is explicit (§2): RAG "typically operates as a stateless, read-only retrieval primitive" over a static corpus for a single generation step; an agent memory system is "a persistent and updatable infrastructure ... [that] governs the full long-term memory lifecycle."
- **Agent memory system vs context engineering.** Context engineering "curat[es] the finite LLM context window at each inference turn"; a memory system manages agent-specific state over time, "rather than merely packing the current context window."
- **Agent memory vs traditional database (OLTP/OLAP).** Memory access is "often semantic rather than purely predicate-based," contents "evolve under continuous and potentially conflicting observations," and workloads are "highly heterogeneous."
- **EM vs downstream success.** Exact Match can be highest for a system that nonetheless has a lower Task Success Rate (e.g., Long Context vs MemoChat on DB-Bench) — exact output matching "does not fully capture whether memory supports successful execution."
- **MemOS is not MemoryOS.** These are two *distinct* evaluated systems with near-identical names and different results (e.g. LoCoMo Exact Match 8.9 vs 3.2 in Table 2). This naming space is a cluster of easily-confused "Mem*" names (Mem0, MemOS, MemoryOS, MemoryBank, MemAgent, MEM1, MemoChat, MemTree) — read them carefully.
- **Short-term vs long-term; episodic vs semantic vs procedural memory** — the temporal and functional axes (§2) are distinct organizing dimensions, not synonyms.

## Glossary terms

- **Agent memory** — the persistent data-management object $`M`$ that maintains cumulative state beyond a single inference step and makes it accessible to the agent during future reasoning/action.
- **Representation & Storage ($`R`$)** — logical format (tokens / vectors / graphs / trees / composites) plus physical backend (registers / single-engine DB / multi-engine).
- **Extraction ($`S`$)** — turning raw input streams into logical memory primitives (raw concatenation, schema-free, schema-constrained).
- **Retrieval & Routing ($`Q`$)** — selecting relevant memory (attention-based, dense semantic, subgraph traversal, agentic routing, multi-stage hybrid).
- **Maintenance ($`U`$)** — lifecycle policies: conflict resolution & versioning, capacity management (eviction), semantic consolidation.
- **Temporal knowledge graph** — graph memory encoding entities, relations, and their temporal validity (e.g., Zep, Mem0).
- **"Hallucinations of the past"** — the paper's term for a system returning stale facts because it lacks lifecycle management to retire superseded information.
- **Normalized Utility** — RQ5 metric: mean of six min–max normalized answer-quality metrics from LoCoMo and LongMemEval.
- **Evidence distance gap** — session distance between a query's final session and its earliest supporting evidence (RQ2/RQ4 binning).

## Quotes

- "no single architecture dominates across all scenarios; instead, effectiveness depends heavily on how well the memory structure aligns with the workload bottleneck." (Abstract)
- "we reveal cost-performance trade-offs under realistic workloads, showing localized maintenance is more cost-efficient than global reorganization." (Abstract)
- "Systems lacking lifecycle management return stale facts, leading to 'hallucinations of the past'." (§1 Introduction)
- "we study agent memory as a standalone data management object and system infrastructure, with explicit attention to how it is represented, stored, retrieved, updated, and maintained under real agent workloads." (§2 Preliminaries)
- "strong agent memory is not defined by a single universal representation, but by how well it supports the dominant workload bottleneck." (§4.1, Finding 1)

## Open Questions

- Which exact 12 systems constitute the RQ1/RQ4 evaluation set? Table 1 names **14** systems — MemoChat, Mem0, MEM1, MemAgent, MemTree, Zep, **Mem0_g**, Cognee, LightMem, SimpleMem, MemOS, MemoryOS, A-MEM, Letta — with `Mem0` and `Mem0_g` as **distinct** entries, both citing [5] (this Open Question said **13** until 2026-08-27, a count that collapsed that pair; `Mem0_g` is the plain-ASCII rendering of a subscript the extract flattens). Table 2 (11 systems) omits both MemAgent and MEM1. **The correction withdraws this question's own arithmetic rather than replacing it**: it previously reasoned "the likely 12 = all named except MEM1", which works from 13 and not from 14, and no substitute inference is offered here because none is supported. The set must be confirmed against the published figures, as this question already said.
- The paper reports GPT-5.4 / GPT-5.4-mini as answer backbones and GPT-5.4-based LLM Judge Accuracy; these model identities post-date this reader's knowledge and are transcribed verbatim from the source.
- Full grids of Tables 3, 4, and 5 (only prose-quoted cells are reproduced here) — worth backfilling from a clean extraction or the released testbed.
- The paper promises to "release the testbed and evaluation framework"; reproducibility of the reported numbers depends on that release (`github.com/OpenDataBox/MemoryData`).
