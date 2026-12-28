---
title: "Reuse, Don't Recompute: Efficient Large Reasoning Model Inference via Memory Orchestration"
type: source
tags: [LRM, CoT, agent, memory, retrieval, reasoning, efficiency]
created: 2026-07-07
last_updated: 2026-12-28
status: cross-verified
sources: [patel2025engramr]
citation_key: patel2025engramr
arxiv_id: "2511.12987"
year: 2025
category: agent
architecture_family: other
paradigm: other
key_innovation: "An inference-time memory-orchestration layer, sitting strictly outside frozen model weights, that re-renders typed retrieved memories into compact, provenance-anchored 'Fact Cards' and forces the reasoning model to cite them by explicit identifier, which cuts chain-of-thought tokens; together with the retrieval it inherits from ENGRAM it uses far fewer input and chain-of-thought tokens than full context on two long-horizon benchmarks, with overall accuracy slightly below full context on one (LoCoMo) and well above it on the other (LongMemEval_S)."
lineage: [patel2025engram]
task: efficient-long-horizon-reasoning
venue: "NeurIPS 2025 Workshop on Efficient Reasoning (arXiv preprint, cs.MA)"
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reuse, Don't Recompute: Efficient Large Reasoning Model Inference via Memory Orchestration (2025)

## TL;DR
ENGRAM-R is an **inference-time memory layer** for large reasoning models (LRMs) that sits *outside* the model weights: it retrieves typed memories of a long dialogue, re-renders them into compact, provenance-anchored **"Fact Cards"**, and forces the model to **cite those cards by explicit identifier** rather than re-narrating evidence. The paper's claim is that for long-horizon tasks with recurring facts, models should "think less" by *reusing* structured memory instead of recomputing chains of thought — "reuse beats recompute." On the **LoCoMo** benchmark it reports an **85% reduction in input tokens and 75% reduction in reasoning tokens versus full context while maintaining high accuracy** (its Table 1: 77.5% with full context, 75.6% with ENGRAM-R; up on multi-hop and temporal questions, down on single-hop and open-domain ones); on the multi-session + temporal slice of **LongMemEval$`_S`$** it reports **similar efficiency with substantial accuracy gains (38.0% to 59.8% overall)**.

## 🎓 For the newcomer

- **Intuition** — A "reasoning" LLM answers hard questions by writing out a long internal train of thought (chain-of-thought), and often by sampling several such attempts. That is expensive: it burns tokens and time. But in a long conversation, much of what the model needs to "reason about" was already established earlier ("the user moved to Seattle in 2024"). Re-deriving those facts every time is wasteful. ENGRAM-R keeps a compact, organised **memory** of the conversation; when a question comes in, it fetches only the handful of relevant facts, rewrites each into a short **Fact Card** stamped with a label and a date or other sign of origin, and tells the model: *answer briefly and cite the card labels you used* (e.g. "A lives in Seattle [E1]"). Because the model is handed short, pre-digested, citable evidence instead of the whole transcript, it reads far less and reasons far less. In the paper's tests the answers became better on some kinds of question and worse on others.

- **Prerequisites** — [language-model](../concepts/language-model.md) (the LRM backbone that does the answering); [in-context-learning](../concepts/in-context-learning.md) (the principle that a frozen model is steered purely by what is placed in its context, with no weight updates — here the context holds mainly retrieved *evidence*, beside instructions and one worked example); [prompting](../concepts/prompting.md) (how the retrieved evidence + citation instructions are assembled into the model's input); [embedding-space](../concepts/embedding-space.md) (the dense vectors used for cosine-similarity retrieval of memories); [chain-of-thought (CoT)](src-cot-2022.md) (the reasoning-trace method whose token cost this paper aims to cut) and [self-consistency](src-self-consistency-2022.md) (a test-time-scaling method — sample many drafts — the paper contrasts against). The paper directly extends its own base memory system, [ENGRAM](src-engram-2025.md) (a sibling paper by the same authors).

- **Analogy (flagged as an analogy, grounded in epidemiology / data science)** — Think of the full conversation transcript as a stack of **raw longitudinal records** (every clinic note, every visit). Handing a statistician the whole raw stack to re-read and re-summarise for every question is like the "full-context" baseline. ENGRAM-R instead behaves like a good **analysis-ready dataset with a data dictionary**: raw records are curated into a small set of atomic, de-duplicated, **provenance-stamped derived variables** ("relocation event, 2024 [E1]"), and every reported result must **cite the exact source variable it used** — an audit trail, like requiring each number in a manuscript to trace to a specific table cell. Its fixed retrieval budget ($`K=25`$ memories) is loosely like the **bounded sampling** of a **nested case-control design** — working from a fixed-size subset rather than the entire cohort (a *budget* parallel only: the retrieval step ranks records by relevance, unlike the matched/random control selection of a real nested case-control study). These are illustrative parallels, not identities: nothing here involves causal estimation, sampling weights, or bias formulas — the "memory" is a software cache, and the "citation" is an internal evidence label, not a bibliographic reference.

- **Why it mattered** — "Thinking longer" (longer chains, more sampled drafts — *test-time scaling*) had become a default recipe for better LRM answers, but it inflates latency and token cost. This workshop paper argues the complementary lever is to **compress the evidence surface** rather than restructure the chain: typed, reusable memory plus enforced citation lets an LRM "reach correctness sooner, with fewer tokens, lower latency, and tighter budgets." The authors call the mechanism **model-agnostic and auditable** (they test it with one answering model). It needs no retraining, and by reducing test-time compute it is meant to ease deployment in resource-constrained settings (edge devices, NGOs, education).

## Background

**The problem.** LRMs improve accuracy through **test-time scaling (TTS)** — generating longer chains of thought or sampling multiple solutions — but "at steep costs in tokens and latency." A naive way to give a model the full history of a long dialogue is to pass the entire conversation as input; this "guarantees recall but scales poorly: tokens grow linearly with turns, often exceeding context limits," and TTS strategies "amplify cost further, inflating both latency and token budget" (§3.1). The paper's premise: "many tasks (especially those with recurring entities, facts, and routines) don't require recomputing long chains each time" (§1).

**Prior work (§2).** Long-term memory for language models spans (i) **non-parametric retrieval** — dense/lexical retrieval coupling frozen models with external text (REALM, kNN-LM, RAG; "frozen" is this paper's summary word, while [the RAG paper](src-rag-2020.md) trains its query encoder and its generator), and retrieval-pretrained / nearest-neighbor approaches (RETRO); (ii) **structured/graph memory** capturing entities and relations for multi-hop reasoning (AriGraph, GraphReader); and (iii) **system-level abstractions** treating memory as a schedulable resource with paging and lifecycle management (MemGPT, MemOS). The paper notes these designs "extend capacity but typically return verbose snippets, leaving models to repeatedly re-narrate evidence." In parallel, efficiency-oriented LRM work (Skeleton-of-Thought, Chain-of-Draft) "restructure[s] reasoning to reduce redundancy"; ENGRAM-R positions itself as **complementary** — "rather than restructuring the chain itself, we compress the evidence surface."

## Method

ENGRAM-R extends the authors' base **ENGRAM** memory architecture ([ENGRAM](src-engram-2025.md), ref [16]) into "a full efficiency layer for LRMs." The system "sits strictly outside the model weights"; model weights remain **frozen** and interventions act only at inference time.

### The base ENGRAM pipeline (recapped, Appendix A)
A dialogue is $`C = \{x_t\}_{t=1}^{T}`$ with $`x_t = (s_t, u_t, \tau_t)`$ — speaker $`s_t \in \{A, B\}`$, utterance $`u_t`$, timestamp $`\tau_t`$. ENGRAM maintains a **typed memory state** $`\mathcal{M} = (\mathcal{M}_{\text{epi}}, \mathcal{M}_{\text{sem}}, \mathcal{M}_{\text{pro}})`$ (episodic / semantic / procedural). Its five stages, numbered as in Appendix A (in the main text's reading of Figure 1, mark (3) covers retrieval and aggregation, (4) the Fact Cards and (5) the prompt):

1. **Routing** — a lightweight router maps each utterance to a 3-bit decision $`r(u_t) \in \{0,1\}^3`$ indicating whether to update the episodic, semantic, and/or procedural store.
2. **Extraction & embedding** — selected content is normalised into a type-specific record and paired with a dense embedding $`e \in \mathbb{R}^d`$; records + vectors persist in a relational store (SQLite). Typed schemas: $`m^{\text{epi}} = (t, \sigma, \delta, e)`$ (event title, summary, time anchor, embedding), $`m^{\text{sem}} = (f, \delta, e)`$ (fact string, time anchor, embedding), $`m^{\text{pro}} = (t, c, \delta, e)`$ (procedure title, content, time anchor, embedding).
3. **Typed retrieval** — at query time, retrieve top-$`k`$ candidates within each store by cosine similarity (Appendix A.5; Eq. 1 in §3.1 writes the whole search in one step, over all of $`\mathcal{M}`$, and calls the result $`\tilde{R}(q)`$).
4. **Aggregation** — merge per-type candidates, deduplicate, and truncate to a fixed evidence budget $`K`$, which gives $`\tilde{R}(q)`$; the paper defaults to **$`K = 25`$** (a knee point from a K-sweep ablation in the ENGRAM paper).
5. **Prompt construction** — serialise the selected records and inject them as context to the answering LLM.

### ENGRAM-R's two extensions (§3.2)
ENGRAM-R changes only the **representation and control of the retrieved set**, leaving routing, storage, and retrieval unchanged:

1. **Aggregation → Fact Card Rendering.** Each retrieved record $`m \in \tilde{R}(q)`$ is re-rendered into a compact **Fact Card** $`\phi(m) = \big[\text{id}(m),\ \text{claim}(m),\ \text{anchor}(m)\big]`$ — a stable identifier (e.g. `[E1]`, `[E2]`), a minimal canonical claim distilled from the record, and a timestamp/provenance anchor. The retrieved set becomes a new evidence state $`F(q) = \{\, \phi(m) \mid m \in \tilde{R}(q)\,\}`$: "a set of atomic, non-redundant claims tied to explicit provenance," compressing multi-sentence snippets into "concise, verifiable evidence units."
2. **Prompt Construction → Controlled Citation.** The answering model is conditioned on the Fact Cards, not raw text: $`P(q) = \text{Template}\big(q,\, F(q)\big)`$, where the template requires answers to cite card IDs. (The prompt printed in Appendix D also has a slot "MEMORY CONTEXT (rich information)" beside the "CITATION FACTS" and tells the model to use that rich context; the paper does not say how this fits.) Formally the generated answer $`\hat{a}`$ must satisfy $`\hat{a} \Rightarrow \{\, [E_i] \mid \phi(m_i) \in F(q) \,\}`$ — "any citation in $`\hat{a}`$ must correspond to a valid Fact Card in the retrieved set." This "bounds reasoning length by preventing the model from re-describing evidence, while also making outputs auditable."

Together, "Fact Cards and controlled citation reframe ENGRAM from a generic memory module into an efficiency layer for LRMs."

### Experimental setup (§4)
- **Backbone (frozen LRM):** `gpt-oss-20b` — "a strong open-source LRM with competitive chain-of-thought capabilities." The **memory layer** itself runs on `gpt-4o-mini` — "a non-reasoning, intentionally fast and lightweight model," conserving reasoning for the QA stage.
- **Two settings compared:** (1) **Full-Context baseline** — the complete dialogue history per query with unconstrained reasoning; (2) **ENGRAM-R** — dense retrieval truncated to budget $`K`$, condensed into Fact Cards.
- **Metrics (§4.3):** **Quality** via an **LLM-as-Judge** protocol (an independent LLM renders a binary semantic-correctness decision given question, gold answer, and prediction); **Efficiency** decomposed into *input tokens* (prompt + retrieved evidence), *reasoning tokens* (chain-of-thought generated), and *latency* (end-to-end wall-clock per query, reported at p50 and p95).

## Results

> **Faithfulness note.** All numbers below are transcribed **verbatim** from the source and were cross-checked against the PDF render of the tables (pp. 5–6, 12–13), because the text layer displaces table columns. **A genuine source inconsistency exists** between Table 1 (main) and Table 5 (appendix) for two ENGRAM-R LoCoMo judge-accuracy cells (open-domain and overall) — both are reported below exactly as printed and are *not* reconciled (see `## Open Questions`). The paper prints most differences in judge accuracy with a % sign; all of them are percentage points.

### LoCoMo (Table 1, §5.1)
The abstract's headline: ENGRAM-R "reduces input tokens by 85% and reasoning tokens by 75% versus full context while maintaining high accuracy." The body §5.1 states it "consistently reduces inputs by **≈89%** across categories and shrinks reasoning token usage by **≈72%**," with accuracy "maintained or improved precisely where long-range composition matters most: **multi-hop (+2.5%)** and **temporal (+1.9%)**." Single-hop shows a "slight decrease" (84.7 to 79.1). The largest difference appears in open-domain questions (64.6 to 57.2), where, the authors write, "having access to broader background knowledge would potentially be useful".

**Table 1 — LoCoMo results** (input tokens, reasoning tokens, LLM judge %):

| Category | Setting | Input tokens | Reasoning tokens | LLM judge (%) |
|---|---|---|---|---|
| Single-hop | Full-Context | 15,614,211 | 698,845 | 84.7 |
| Single-hop | ENGRAM-R | 1,802,531 | 199,718 | 79.1 |
| Multi-hop | Full-Context | 5,187,624 | 300,631 | 72.0 |
| Multi-hop | ENGRAM-R | 602,634 | 81,035 | 74.5 |
| Temporal | Full-Context | 5,786,564 | 271,193 | 67.3 |
| Temporal | ENGRAM-R | 686,947 | 74,337 | 69.2 |
| Open-domain | Full-Context | 1,783,304 | 65,319 | 64.6 |
| Open-domain | ENGRAM-R | 201,366 | 23,334 | 57.2 |
| Overall | Full-Context | 28,371,703 | 1,335,988 | 77.5 |
| Overall | ENGRAM-R | 3,293,478 | 378,424 | 75.6 |

### LongMemEval$`_S`$ (Table 2, §5.2)
On the LongMemEval$`_S`$ slice (multi-session + temporal reasoning categories; ≈115K tokens per problem), "full-context accuracy is low despite unbounded inputs." ENGRAM-R delivers "a **+21.8% overall accuracy improvement** alongside **≈96% fewer input tokens** and **≈78% fewer reasoning tokens**," with gains "incredibly evident in both the **multi-session (+30.1)** and **temporal reasoning (+13.5)** categories."

**Table 2 — LongMemEval$`_S`$ results:**

| Category | Setting | Input tokens | Reasoning tokens | LLM judge (%) |
|---|---|---|---|---|
| Multi-session | Full-Context | 13,741,996 | 94,915 | 36.8 |
| Multi-session | ENGRAM-R | 631,083 | 20,920 | 66.9 |
| Temporal | Full-Context | 13,741,916 | 154,180 | 39.1 |
| Temporal | ENGRAM-R | 602,173 | 33,831 | 52.6 |
| Overall | Full-Context | 27,483,912 | 245,125 | 38.0 |
| Overall | ENGRAM-R | 1,233,256 | 54,301 | 59.8 |

### Latency (Table 3, §5.3)
Relative to full-context, ENGRAM-R "reduces median total latency during QA time by **≈68% on LoCoMo** and **≈81% on LongMemEval$`_S`$**," with tail (p95) improvements "on a similar magnitude." The memory search stage is fast — "p50 times of ≤ 1.04 s." (Seconds; dashes = search latency not applicable to the full-context baseline.)

**Table 3 — Search and total inference latency (s):**

| Dataset | Setting | Search p50 | Search p95 | Total p50 | Total p95 |
|---|---|---|---|---|---|
| LoCoMo | Full-Context | – | – | 7.89 | 17.16 |
| LoCoMo | ENGRAM-R | 1.04 | 2.67 | 2.56 | 7.43 |
| LongMemEval$`_S`$ | Full-Context | – | – | 9.62 | 21.47 |
| LongMemEval$`_S`$ | ENGRAM-R | 0.72 | 1.18 | 1.88 | 5.54 |

### Architecture ablation: ENGRAM Base vs ENGRAM-R (Tables 4–5, Appendix B)
This ablation "isolates the contribution of the fact cards and citation enforcement layer," holding everything else fixed (same backbone LRM, router, typed stores, dense retriever, and budget $`K=25`$), on LoCoMo. Moving from ENGRAM Base to ENGRAM-R "nearly halves reasoning tokens overall (**−47.8%**)," "with small changes in input size and a modest improvement in judge accuracy (**+1.1%**)"; the largest quality gains are "**multi-hop (+7.9%)** and **temporal reasoning (+7.7%)**." The "open-domain slice is the notable exception: while reasoning tokens shrink by ≈46%, accuracy drops (**−17.3%**)"; the authors find this consistent with a need for broad background that the typed stores do not capture or that benefits from wider context. Input tokens rise slightly against ENGRAM Base (3,112,497 to 3,293,478 overall): the authors speak of trading "a small, predictable increase in input tokens" for "a large, robust decrease in generated reasoning". *(This page's reading of Tables 1, 4 and 5: on LoCoMo the large input saving against full context is already there in the base system; what the two new parts cut is reasoning tokens.)*

**Table 4 — LoCoMo Results: ENGRAM Base:**

| Category | Input tokens | Reasoning tokens | Judge (%) |
|---|---|---|---|
| single-hop | 1,743,554 | 380,007 | 78.3 |
| multi-hop | 597,306 | 170,232 | 66.6 |
| temporal reasoning | 571,784 | 130,740 | 61.5 |
| open-domain | 199,853 | 42,998 | 71.5 |
| overall | 3,112,497 | 723,997 | 73.5 |

**Table 5 — LoCoMo Results: ENGRAM-R:**

| Category | Input tokens | Reasoning tokens | Judge (%) |
|---|---|---|---|
| single-hop | 1,802,531 | 199,718 | 79.1 |
| multi-hop | 602,634 | 81,035 | 74.5 |
| temporal reasoning | 686,947 | 74,337 | 69.2 |
| open-domain | 201,366 | 23,334 | 54.2 |
| overall | 3,293,478 | 378,424 | 74.6 |

> **Internal-inconsistency note (verbatim, not reconciled).** Tables 1 and 5 report the *same* ENGRAM-R LoCoMo experiment with **identical input/reasoning token counts**, but two judge-accuracy cells disagree: **open-domain 57.2 (Table 1) vs 54.2 (Table 5)** and **overall 75.6 (Table 1) vs 74.6 (Table 5)**. Both are transcribed exactly as printed. The appendix's own reported deltas (open-domain −17.3%, overall +1.1%) are internally consistent with Table 5's values (71.5→54.2 = −17.3; 73.5→74.6 = +1.1), whereas the main-text +2.5/+1.9 deltas match Table 1's multi-hop/temporal cells; the open-domain/overall discrepancy is left as a source-level flag (both values verified against the PDF render).

### HealthBench (Table 6, Appendix C — practical application §5.5)
A "deployment-style scenario in healthcare" using the **HealthBench** benchmark (subset restricted to multi-turn inputs: *context-seeking*, *complex-responses*, *health-data*). HealthBench "is not designed as a long-context memory stress test" — histories are much shorter than the 10k–100k-token conversations of the main benchmarks — so the paper "expect[s] smaller efficiency deltas." ENGRAM-R "reduces reasoning tokens overall by roughly **≈24%**," input tokens "slightly increase (**+8% overall**)," and "accuracy remains at parity overall (**35.8% → 35.7%**), with a notable improvement on **health-data (+2.3%)**" and what the authors call mild drops on the other two categories. They explain the extra input by the fixed overhead of rendering the cards when the context is already short, and expect accuracy near parity "if typed evidence remains sufficient". They read the drops as a sign that in compact settings broader context can occasionally help, and suggest a hybrid policy with a small untyped backfill, which they do not test.

**Table 6 — HealthBench results:**

| Category | Setting | Input tokens | Reasoning tokens | LLM judge (%) |
|---|---|---|---|---|
| context-seeking | Full-Context | 111,429 | 413,653 | 37.4 |
| context-seeking | ENGRAM-R | 121,085 | 271,356 | 35.4 |
| complex-responses | Full-Context | 120,964 | 310,730 | 32.9 |
| complex-responses | ENGRAM-R | 133,423 | 246,423 | 32.4 |
| health-data | Full-Context | 95,817 | 327,982 | 37.2 |
| health-data | ENGRAM-R | 100,392 | 282,136 | 39.5 |
| overall | Full-Context | 328,210 | 1,052,365 | 35.8 |
| overall | ENGRAM-R | 354,900 | 799,915 | 35.7 |

### Summary (§5.4) and limitations (§6)
ENGRAM-R "consistently delivers order-of-magnitude input compression and large reductions in reasoning tokens," translating to "significant drops in both median and tail latency during the answering stage." Stated **limitations**: (i) *coverage vs. compactness* — "an aggressive evidence budget can miss rare but decisive facts; conservative budgets blunt efficiency" (budget selection is task-dependent, motivating a *dynamic budget*); (ii) *staleness and drift* — without refresh policies "models may confidently cite obsolete cards"; (iii) *evaluation bias* — "LLM-as-judge captures semantic agreement but is not perfect" (a *potential* mitigation *may include* blinded human evaluation on LLM-graded samples). As future work the paper suggests adaptive budgets and routing (a small learned controller that sets per-query budgets under a global compute cap), temporal consistency checking (lightweight solvers that sanity-check card sets before answering), and cross-modal and multilingual memory (cards that admit visual or tabular anchors).

## Figures


**Provenance discipline (per skill):** the caption and the labels below are quoted from the source **text**; the order of the boxes and arrows was checked against the rendered page (PDF p. 2). Panel identifiers "(1)"–"(5)" appear in the caption itself, which reads "Numbers (1)–(5) mark the main components and are referenced below", as well as inside the diagram.

Collective attribution (no image reproduced): *All figures and tables — Patel & Patel (2025), "Reuse, Don't Recompute: Efficient Large Reasoning Model Inference via Memory Orchestration", arXiv:2511.12987.*

- **Figure 1** (caption): "System overview of ENGRAM-R. Dialogue turns are routed into typed stores (episodic, semantic, procedural), embedded, and retrieved at query time. Retrieved items are re-rendered into compact Fact Cards, which provide atomic, anchored claims for direct citation. This design bounds input size, shortens reasoning, and enables LRMs to achieve efficient long-horizon inference. Numbers (1)–(5) mark the main components and are referenced below." In-figure labels include the two phases "Memory Creation" (Conversation → Memory Router → Episodic / Semantic / Procedural Extractors → typed stores → Database) and "Memory Retrieval" (Query → Embedding → per-store Top-k, fed from the Database → Rank + Truncation → Fact Card Rendering `[E1] … [E2] … [E3] …` → Prompt Injection), which leads to the Output Context.
- **Table 1** (caption): "LoCoMo results: input tokens, reasoning tokens, and judge accuracy across QA categories. ENGRAM-R yields large efficiency gains while improving multi-hop and temporal accuracy." — transcribed in `## Results`.
- **Table 2** (caption): "LongMemEval$`_S`$ results: compact typed evidence improves efficiency and accuracy on very long histories." — transcribed in `## Results`.
- **Table 3** (caption): "Search and total inference latency (seconds). We report median (p50) and tail (p95) latencies across datasets. Dashes indicate that search latency is not applicable in the full-context baseline." — transcribed in `## Results`.
- **Table 4** (caption): "LoCoMo Results: ENGRAM Base." — transcribed in `## Results`.
- **Table 5** (caption): "LoCoMo Results: ENGRAM-R." — transcribed in `## Results`.
- **Table 6** (caption): "HealthBench results: input tokens, reasoning tokens, and judge accuracy. ENGRAM-R rows are shaded light gray." — transcribed in `## Results`.

## Key innovation

Two linked extensions to an existing memory pipeline turn it from a "verbose context dump into a bounded, auditable evidence substrate":

1. **Fact Card rendering** — retrieved memories are re-rendered into atomic, provenance-anchored triples $`\phi(m) = [\text{id}, \text{claim}, \text{anchor}]`$ instead of injected as raw multi-sentence snippets, so the model does not need to "re-narrate evidence it already 'has'".
2. **Controlled citation** — the answering model is *required* to reference evidence by explicit card identifiers (`[E1]`, `[E2]`), making every justification traceable and preventing the model from re-describing evidence — which "bounds reasoning length."

The distinctive framing is that **external memory is repurposed as an *efficiency* lever, not merely a recall lever** — "spending less compute to reach the same (or higher) fidelity" — realised entirely at inference time, outside the frozen model weights. The authors call it model-agnostic and auditable; their experiments use one answering model.

## Lineage

**Grew out of**

- [ENGRAM](src-engram-2025.md) (`patel2025engram`; method). For: ENGRAM-R. Kept: routing of dialogue turns, typed episodic, semantic and procedural stores, dense retrieval per type, fixed evidence budget. Changed: retrieved records are rewritten as compact Fact Cards, and the answering model must cite them by identifier. “We extend the ENGRAM memory architecture \[16\] into a full efficiency layer for LRMs.” (PDF p. 3)

**Source not named**

- Compact fact card representations: the paper names no source for them.
- Explicit citation control: the paper names no source for it.

## Connections

- [src-engram-2025](src-engram-2025.md) (builds-on) ENGRAM: ENGRAM-R keeps the routing, storage and retrieval of ENGRAM, which files dialogue turns as episodic, semantic or procedural records and looks up the closest ones. It adds two steps: records become compact Fact Cards, and the model must cite them.
- [src-cot-2022](src-cot-2022.md) (compares-with) Chain-of-thought prompting: Chain-of-thought prompting has a model write out intermediate reasoning steps. The authors say that long chains raise cost and delay; ENGRAM-R lets the model reuse stored evidence, so that it needs less redundant reasoning.
- [src-memgpt-2023](src-memgpt-2023.md) (compares-with) MemGPT: MemGPT treats memory as an operating system does, moving information between the model's limited context and outside storage. The authors say that such designs typically return wordy passages; ENGRAM-R rewrites what is retrieved into compact, traceable cards.
- [src-self-consistency-2022](src-self-consistency-2022.md) (compares-with) Self-consistency: Self-consistency samples several reasoning paths and keeps the most consistent answer. The authors name it as a strategy that raises cost and delay; ENGRAM-R instead retrieves stored evidence, so that the model need not work everything out again.
- [agent-memory](../concepts/agent-memory.md) (applies) Agent memory: The paper presents a memory for language models that stores past interactions and knowledge as records of different kinds. It brings back a small selection, rewritten as short fact cards that the model can cite.
- [language-model](../concepts/language-model.md) (applies) Language model: ENGRAM-R is made for large reasoning models, language models that work through long chains of thought. One such model answers the questions with unchanged weights, while a lightweight, non-reasoning language model runs the memory layer.
- [prompting](../concepts/prompting.md) (applies) Prompting: ENGRAM-R steers the model through its prompt: retrieved evidence is inserted as short Fact Cards, and the instructions require the model to cite cards by their identifiers and to keep its reasoning brief.
- [src-agent-native-memory-2026](src-agent-native-memory-2026.md) (related) Agent-native memory system: Both works concern memory for systems built on language models. ENGRAM-R proposes one memory layer that sits outside the model's weights, while the agent memory study tests a range of memory systems.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: Memory records and questions are turned into vectors, and the records whose vectors are most similar to that of the question are retrieved. ENGRAM-R takes this step over unchanged from the earlier ENGRAM system.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: The weights of the answering model stay frozen. The retrieved evidence reaches it through the prompt, which also shows one worked example of the short, citing style of reasoning that is wanted.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.

## Common confusions

- **ENGRAM vs ENGRAM-R.** ENGRAM (the base system, ref [16]) is a memory system for conversational agents; **ENGRAM-R adds only two things** — Fact Card rendering + controlled citation — turning it into an *efficiency layer for LRMs*. Routing, storage, and retrieval are **unchanged**; only the representation and control of the retrieved set differ. The 73.5 for "ENGRAM Base" in Table 4 was measured with `gpt-oss-20b` as the answering model; it is not the 77.55 of the [ENGRAM paper](src-engram-2025.md), where gpt-4o-mini answered.
- **Input tokens vs reasoning tokens.** *Input tokens* = prompt + retrieved evidence (context compression); *reasoning tokens* = chain-of-thought tokens the model generates (inference cost). ENGRAM-R reports reductions in **both** against full context on the long-horizon benchmarks (on HealthBench, and against ENGRAM Base on LoCoMo, input tokens *increase* slightly while reasoning tokens still fall). The counts in the tables are totals over the questions of a category, not per question *(this page's reading: the overall input-token rows are exactly the sums of the category rows)*. They describe the answering step; the paper gives no count of the tokens that the memory layer uses to write memories.
- **Fact-Card citation vs bibliographic citation.** The `[E1]`/`[E2]` identifiers are internal **evidence-provenance labels** the model must reference to justify claims — an auditability constraint, not academic references. A label shows which card the model named; it does not prove that the answer rests on that card or that the card is still true *(this page's reading; the paper itself warns that models may cite obsolete cards)*.
- **Memory orchestration vs plain RAG.** Plain RAG looks up passages in a given collection *(general background)*; ENGRAM and ENGRAM-R first write the dialogue into typed stores and then search these. Verbose snippets are not special to RAG: the paper says that earlier memory designs, too, typically return them, and that its own base system's retrieved set contains them. ENGRAM-R re-renders retrieval into atomic, citable Fact Cards and *enforces* citation, "reducing the need for redundant reasoning."
- **Outside-the-weights layer vs a trained/fine-tuned model.** No weights are changed — the LRM is **frozen** and all interventions are inference-time; ENGRAM-R introduces no training paradigm.
- **One model, or two?** ENGRAM-R uses *two distinct models* with different jobs: the frozen **`gpt-oss-20b`** is the LRM that actually answers the questions, while the lightweight, non-reasoning **`gpt-4o-mini`** runs the memory layer — not a single model doing both.
- **"Multi-hop" belongs to LoCoMo, not LongMemEval$`_S`$.** Both benchmarks have a *temporal* category, but *multi-hop* is a **LoCoMo** QA category; LongMemEval$`_S`$'s evaluated slice is **multi-session + temporal reasoning** (the paper's abstract loosely writes "multi-hop slice of the LongMemEval benchmark" — see `## Open Questions`).
- **LongMemEval vs LongMemEval$`_S`$.** The paper uses **LongMemEval$`_S`$** (the "S" configuration, ≈115K tokens per problem) and only its **multi-session + temporal reasoning** slice — not the full LongMemEval benchmark or all its ability categories.

## Glossary terms

- **Large Reasoning Model (LRM)** — an LLM that answers by generating extended chains of thought and/or sampling multiple solutions.
- **Test-time scaling (TTS)** — improving accuracy by spending more inference-time compute (longer chains, more samples); the cost lever ENGRAM-R seeks to reduce.
- **Fact Card** — a compact rendered memory unit $`\phi(m) = [\text{id}, \text{claim}, \text{anchor}]`$: a stable identifier, a minimal canonical claim, and a provenance/timestamp anchor.
- **Controlled citation** — the constraint that the model must justify claims by referencing valid Fact-Card identifiers, not by paraphrasing evidence.
- **Typed memory (episodic / semantic / procedural)** — three separated stores that reduce "competition during retrieval" (events vs stable facts vs procedures).
- **Evidence budget $`K`$** — the fixed number of memories retained after aggregation/truncation; default $`K = 25`$.
- **LLM-as-Judge** — an independent LLM that renders a binary semantic-correctness verdict given the question, gold answer, and prediction; the paper's quality metric.
- **LoCoMo** — a benchmark of long, multi-session two-speaker dialogues (10 dialogues, each averaging 600 turns and ≈16K tokens, across up to 32 sessions) with five QA categories (single-hop, multi-hop, temporal, open-domain, adversarial; adversarial excluded here).
- **LongMemEval$`_S`$** — the ≈115K-token configuration of LongMemEval (500 curated questions in extended chat histories); the paper reports its multi-session + temporal reasoning categories.
- **HealthBench** — a clinically-relevant QA benchmark; the paper uses a multi-turn-input subset (context-seeking, complex-responses, health-data) as a deployment-style scenario with shorter inputs, not as a long-context stress test.

## Quotes

- "We argue that memory is a core ingredient for efficient reasoning: when evidence already exists, models should 'think less' by reusing structured memory instead of recomputing derivations." (Abstract)
- "We present ENGRAM-R, an inference-time memory layer that integrates typed retrieval with compact fact card representations and explicit citation control." (Abstract)
- "On the LoCoMo benchmark, ENGRAM-R reduces input tokens by 85% and reasoning tokens by 75% versus full context while maintaining high accuracy." (Abstract)
- "We argue that the right lever is not more thought, but less redundant thought." (§1 Introduction)
- "For many real deployments, reuse beats recompute." (§1 Introduction)
- "We operationalize this with a memory-orchestrated inference layer that sits strictly outside the model weights." (§1 Introduction)
- "any citation in $`\hat{a}`$ must correspond to a valid Fact Card in the retrieved set." (§3.2)

## Open Questions

- **Abstract vs body headline (LoCoMo).** The abstract states **85% input / 75% reasoning** token reduction; §5.1 states **≈89% / ≈72%** (and the Table-1 Overall row computes to ≈88.4% / ≈71.7%). Both are transcribed as printed; the abstract's rounder figures do not obviously derive from any simple table aggregation — worth reconciling against the authors' intended computation.
- **Abstract's "multi-hop slice" wording (LongMemEval$`_S`$).** The abstract calls the evaluated slice "a multi-hop slice of the LongMemEval benchmark", but LongMemEval has **no** *multi-hop* category — its abilities are information extraction, multi-session, temporal, knowledge-updates, and abstention; *multi-hop* is a **LoCoMo** category. The paper's own §4.1 and Table 2 report the **multi-session + temporal reasoning** categories (which this page's TL;DR, Results, and glossary follow). The abstract's loose "multi-hop" is recorded here as a source imprecision, not adopted.
- **Table 1 vs Table 5 open-domain / overall judge accuracy.** Same experiment, identical token counts, but **57.2 vs 54.2** (open-domain) and **75.6 vs 74.6** (overall). A source-level inconsistency (verified against the PDF render on both pages); which value is canonical is unresolved. Three printed overall reasoning-token totals also differ slightly from the sums of their rows (Table 2: 245,125 against 249,095 and 54,301 against 54,751; Table 4: 723,997 against 723,977); the reported savings hardly change.
- **One answering model.** All experiments use `gpt-oss-20b` as the model that answers. The authors call the mechanism model-agnostic; whether the savings and the accuracy carry over to other reasoning models is not tested.
- **Reproducibility.** Appendix A.8 links an anonymous code repository (`anonymous.4open.science/r/engram-r-7F5A`); whether a de-anonymised release exists was not checked. The choice of $`K = 25`$ rests on a sweep in the [ENGRAM paper](src-engram-2025.md), run with another answering model.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-07 — [ingest] Draft created from arXiv:2511.12987 (v3 extract, `2 Mar 2026`; vault slug-year **2025** = v1 preprint, `2025-11-17`, per the preprint-year convention). Primary oracle = pdftotext extract (`(local working file)`, whole paper incl. appendices + references); **all six tables** (LoCoMo, LongMemEval$`_S`$, latency, ENGRAM-Base/ENGRAM-R ablation, HealthBench) independently verified against the PDF render (pp. 5–6, 12–13) because `-layout` column-displaced every table. citation_key resolved `engramr2025` → **patel2025engramr** (a1 = Daivik Patel, Rutgers, byline-verified; model-name shortword keeps it distinct from sibling p72 `patel2025engram`). Frontmatter enums (`category: agent`, `architecture_family: other`, `paradigm: other`) are five-question-mantra judgment calls (rationale recorded in the Gate-1+2 audit report). Figures on the `[figure-extract-deferred]` branch (single conceptual schematic; no figures_manifest). Tier-1 review **8/8 pass**. status: **draft**.
- 2026-07-07 — [promote] `draft` → `audit-passed`. Gate 1 (7-round adversarial, Workflow `wf_7e2c8fc8-36d`) + Gate 2 (cross-model codex gpt-5.5) **passed** — audit-id `d25ca09c`: 0 Critical, 1 Major + 6 genuine faithfulness Minors, all **fixed before promotion** (8 edits) and re-verified. The Major: the TL;DR mislabelled the LongMemEval$`_S`$ slice "multi-hop" → fixed to **multi-session + temporal** (triply D-reported R2/R4/R7; all three V-rounds Confirm). Gate-2 **CLEAN** (verified=236; the 1 codex "mismatch" is a false-positive on the vault-metadata `citation_key` line; 6 extraction-suspect all resolved-in-favour vs the PDF render, reconciliation 6==6). 5 AI-audit fields written; `__ingest_review` block stripped. Report `_meta/audit-reports/2026-07-07-1554-src-engram-r-2025.md`.
- 2026-07-07 — [paper-audit] Gate 3 (teaching / analogy / link+lineage / coherence) **passed** — gate3-id `548eba80` (independent fresh-spawn Opus auditor). 0 Critical / 0 Major / 4 Minor, **all 4 fixed**: 2 dangling `__ingest_review` pointers (consequence of this run's own strip), a "once ingested" forward-ref slip (worktree blind-spot), the nested-case-control sub-analogy's selection-mechanism precision (epidemiologist owner), and a CoT/self-consistency "Builds on" coherence reframe. Tutor layer accurate, epi analogy sound + flagged, all 8 wikilinks resolve to `cross-verified` (`[[src-engram-2025]]` = disciplined forward-ref, no ingestion-status claim), no cross-page contradiction (Q8 = none). Report `_meta/audit-reports/2026-07-07-1612-src-engram-r-2025-gate3.md`.
- 2026-07-07 — [promote] `audit-passed` → `cross-verified` (gate3-id `548eba80`). The five AI-audit fields PRESERVED; `index.md` synced. **p73 (ENGRAM-R) COMPLETE** — full §0 triple + cross-model pipeline clean end-to-end (Gate 1 R1–R7 0C / 1M-fixed / 6Mn-fixed via Workflow wf_7e2c8fc8-36d, Major triply-V-confirmed; Gate 2 genuine GPT-5 Codex verified=236, 0 genuine mismatch, reconciliation 6==6; Gate 3 0C / 0M / 4Mn-fixed).

</details>

