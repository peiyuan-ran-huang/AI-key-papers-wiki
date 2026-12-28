---
title: "Memory for Large Language Models"
type: source
tags: [NLP, LLM, memory, survey, attention, recurrence, retrieval, test-time-training, MoE]
created: 2026-10-04
last_updated: 2026-12-28
status: cross-verified
sources: [zhoubian2026memory]
citation_key: zhoubian2026memory
arxiv_id: "2607.25380"
year: 2026
category: nlp
architecture_family: other
paradigm: other
task: model-level-memory-taxonomy
venue: "arXiv preprint, 2607.25380v1, submitted 28 July 2026 (cs.CL)"
key_innovation: "Organize model-level LLM memory by representation, update dynamics and persistence, then distinguish the write and access mechanisms that connect attention, recurrent states, writable parameters and addressable stores."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Memory for Large Language Models (2026)

## TL;DR

Zhoubian, Zhang, Kharlamov and Tang present a survey of **model-level memory**, organized along **representation** (implicit/explicit), **update dynamics** (offline/online) and **persistence** (short-term/long-term). Their main distinction is between information retained as part of forward computation and storage operated through a separately controllable memory interface. The contribution is a taxonomy and synthesis of architectural trade-offs, rather than a new trained model or a comparative experimental benchmark.

## 🎓 For the newcomer

- **Intuition.** Ask three separate questions: Where is the information held? When can it change? How long can it influence an answer? An attention cache, a compressed recurrent state and a writable memory module can all retain information, but offer different fidelity, access and update control.
- **Prerequisites.** [Language models](../concepts/language-model.md), [self-attention](../concepts/self-attention.md), [embeddings](../concepts/embedding-space.md) and [fine-tuning](../concepts/fine-tuning.md). [Mamba](src-mamba-2023.md) gives a concrete example of recurrent state-based sequence processing.
- **Analogy — epidemiology, not an identity.** A clinician's immediate working recollection, a compressed longitudinal patient summary and an explicitly maintained clinical register support different uses of past information. Keeping a larger register does not guarantee that the right fact will be retrieved; compressing a history may retain broad trends while losing an important detail. This loosely illustrates the trade-offs the survey draws between recall fidelity, scalability and compression (§VII), without equating neural memory with human memory or a clinical database.
- **Why it mattered.** The survey connects long-context modeling, efficient recurrence, inference-time adaptation and architectural lookup memory through one vocabulary. It helps explain why a larger nominal context window, more stored entries or more parameters alone does not establish a stronger memory capability (§§II–VI).

## Background

The paper argues that memory has become an architectural design dimension, with studies often separated into attention caching, recurrent sequence states, test-time adaptation, retrieval and conditional parameter routing (§I). Its scope is narrower than all information storage in an AI system. Agent-level or prompt-based memory maintained through external orchestration is excluded unless storage, access or updates are instantiated within, or tightly coupled to, the model architecture (§II-D). Ordinary fixed base weights are also outside the representation discussion, although they encode knowledge (§II-A).

The distinctions are **the authors' organizing lens**, not a universal naming standard. The axes are intended as a conceptual framework rather than rigid bins; Table I assigns each system its primary mechanism and warns that a model can exhibit multiple features within an axis. A survey across architecture families is classified here as `architecture_family: other` and `paradigm: other`; these fields do not describe a newly proposed hybrid network.

## Method

### Taxonomy and update mechanisms

| Axis | Distinction in this survey | Important qualification |
|---|---|---|
| Representation (§II-A) | Implicit information is coupled to forward computation; explicit storage has independently controllable access or update semantics. | A KV cache remains implicit in this vocabulary even though its tensors are physically stored. Explicit memory can be parametric. |
| Update dynamics (§II-B) | Offline memory is updated during a distinct training phase and fixed at inference; online memory can change during inference. | Online does not imply gradient descent: a recurrent state transition or cache admission also qualifies. |
| Persistence (§II-C) | Short-term memory is typically bounded by a local window, segment or inference episode; long-term memory sustains information or its influence over extended contexts, sometimes across sessions. | Long-term does not necessarily mean cross-session persistence or a large uncompressed store. Effective horizon depends on compression, retention and access. |

Table II adds **five non-exclusive update-rule groups**, a secondary lens rather than a fourth primary axis:

1. **Optimization-based writing:** optimize designated parameters or fast weights, with risks of drift, instability and objective mismatch.
2. **State-transition updates:** modify recurrent state through a learned recurrence, delta rule, projection or filtering step; compression and interference remain concerns.
3. **Signal-gated writing or routing:** surprise, uncertainty, prediction error or utility controls a write, admission or expensive access path. Its listed risks are calibration, threshold sensitivity and delayed relevance.
4. **Admission, eviction and consolidation:** decide what is retained, compressed, removed or rewritten; loss may be irreversible and retrieval biased.
5. **Objective-induced or structural updates:** auxiliary objectives, architectural schedules, layer replacement or offline construction shape memory behavior rather than per-instance online writes, with risks of rigidity, objective mismatch and limited test-time adaptability.

### Implicit memory (§III)

**Attention** acts as content-addressable working memory: autoregressive inference appends token-derived key–value representations and uses attention to access them. Sparse and local–global attention restrict access; streaming windows and attention sinks retain selected anchors while evicting much of the history. The paper distinguishes access sparsity, selective emphasis/admission and retention structure, rather than equating all of them with new persistent storage.

**Recurrent sequence memory** compresses history into a state propagated through computation. The survey covers RNNs, linear attention, state-space models and delta/projection/filtering variants, as well as hierarchical or multiple states and attention–recurrence hybrids. Fixed-state compression saves storage but can lose fine-grained information or suffer interference; some variants allocate additional hierarchical capacity. An indefinitely processable stream does not imply exact recall of every past token.

### Explicit memory (§IV)

- **Writable parameters and slots.** Dedicated fast weights, test-time updated modules and latent memory pools separate memory updates from the full backbone. The survey distinguishes gradient-based writes from forward-only slot updates. It also reports a cited analysis [72] arguing that a broad class of inner-loop updates in test-time training (TTT) with key–value binding can be reformulated as learned linear attention. The survey states that this does not invalidate the memory interpretation of TTT-style modules, but suggests that only variants with a clearly designated, autonomously updated storage substrate should be treated as explicit memory in its main taxonomy (§IV-A).
- **Datastores and lookup banks.** Independently maintained context–target pairs, editable key–value banks, readable token banks and hashed slots provide addressable storage. Activation-retrieval systems such as Memorizing Transformers and LongMem are discussed as a boundary class rather than placed among Table I's core representatives (§IV-B).
- **Conditional parameter memory.** The authors interpret sparsely routed MoE experts as persistent, selectively addressed parameter blocks (§IV-C). Selecting a transformation is distinct from looking up an individually stored memory entry.
- **Multiple timescales.** Fast-adapting memory and more stable components can have different update schedules. This offers a way to manage stability versus plasticity, while creating coupled optimization and lifecycle questions (§IV-D–E).

### Hybrid design, systems and evaluation (§V)

The survey separates static allocation of attention and recurrence from adaptive control: its AMOR example gates whether attention refinement runs, whereas HAM gates whether a token is admitted to a sparse KV cache (§V-A). It reviews cache quantization, paging, recurrent snapshots and periodic cache consolidation as memory-management strategies. These alter storage and access efficiency; they do not automatically turn working memory into an independently persistent store (§V-B).

Evaluation spans long-context retrieval, distributed-document reasoning, forgetting/interference, consistency of updates, retrieval latency and resource use (§V-C). Named benchmark examples include Needle-in-a-Haystack, LongBench, RULER, L-Eval and SCROLLS (§V-C), plus ∞Bench in Fig. 2's evaluation label. The authors call for controlled, multidimensional diagnostics that separate memory improvements from context/parameter scaling and dataset overlap (§VI-F); this is a proposed evaluation agenda, not an evaluation suite run by this paper.

## Results

**Survey outputs, not newly measured model scores.** The supplied report synthesizes mechanisms and limitations; its tables classify methods or compare survey scope, rather than report a new head-to-head experiment.

Selected Table I placements, preserving the paper's categories:

| System | Representation | Update dynamics | Persistence | Main paradigm printed in Table I |
|---|---|---|---|---|
| Transformer (KV Cache) | Implicit | Online | Short-Term | KV-based Attention |
| Mamba / Mamba-2 | Implicit | Online | Long-Term | State Space Recurrence |
| Next-Latent Prediction | Implicit | Offline | Long-Term | Latent Belief-State Induction |
| kNN-LM | Explicit | Offline | Long-Term | Retrieval-Augmented |
| Switch Transformer | Explicit | Offline | Long-Term | Conditional Parameter (Sparse MoE) |
| MEMORYLLM | Explicit | Online | Long-Term | Persistent Latent Memory Pool |
| Titans | Explicit | Online | Long-Term | Parametric with Test-Time Training |
| Engram | Explicit | Offline | Long-Term | Hashed Lookup Slots |

These are representative placements, not independently re-established properties of the cited systems. In particular, Mamba's `Long-Term` here denotes an extended effective horizon, while §III-D explicitly notes the difficulty of persistent memory across sessions.

The synthesis's central trade-off is: token-level attention ensures high-fidelity recall at the expense of scalability; recurrent sequence memory offers compressed, long-horizon views but faces interference; explicit memory enhances temporal persistence while introducing complexities in update stability and addressing (§VII). Elsewhere the survey also notes possible information loss under recurrent compression (§III-C) and drift among the risks of optimization-based writing (Table II). The conclusion does not establish one universally best memory design. Table III positions the survey as complementary to agent-, lifecycle- and cognition-centered accounts.

**Read-source scope.** The complete supplied 20-page v1 PDF, including Tables I–III and references, was read through the annotation-safe extract. The source router lists only the main PDF for this slug; no separate scientific supplement is named in the report or on the inspected arXiv abstract listing. This records the inspected scope rather than claiming a census of all external artifacts. No cited implementations or notebooks were executed, and the individual cited studies were not scientifically audited in this ingest.

## Figures

**[figure-extract-deferred]** No standalone figure captures are embedded or claimed as visually verified. The following inventory comes from the annotation-safe source text, distinguishing captions from diagram labels; raster extraction is deferred. Source for all four figures and three tables: Zhoubian, Zhang, Kharlamov and Tang (2026), *Memory for Large Language Models*, arXiv:2607.25380v1.

- **Figure 1, p. 2:** the caption presents the conceptual shift from implicit computational memory to explicit architectural memory. The accompanying diagram's agent/harness and vector-database labels are broad motivation, not grounds for overriding §II's narrower model-level scope.
- **Figure 2, p. 3:** a taxonomy/content map. Its tree places the three axes under a Taxonomy branch (§II), alongside sibling branches for implicit mechanisms, explicit mechanisms, system/evaluation topics and future directions.
- **Figure 3, p. 7:** captioned overview of implicit memory via computation dynamics; diagram labels distinguish attention, sparse/selective/structured memory and recurrent sequence memory. Extracted graphical equations are not transcribed as if their typography had been checked.
- **Figure 4, p. 10:** captioned overview of explicit memory via addressable/adaptive storage; labels distinguish parameterized modules, lookup, conditional expert routing and update timescales.
- **Table I, p. 4:** representative method classifications; selected rows are reproduced in Results. An annotation-safe render of this table page was viewed to check row and group alignment; this does not establish visual coverage of the four figures.
- **Table II, p. 5:** update-rule groups, mechanisms, examples and risks, summarized in Method.
- **Table III, p. 6:** comparison of other surveys' scopes and organizing lenses; a conceptual positioning table, not a performance comparison.

## Key innovation

The contribution is a **mechanism-centered vocabulary**: storage form, update timing and effective persistence are separated, and write/access rules explain why systems with similar labels can behave differently. It connects attention and recurrence with autonomously writable or addressable storage without reducing every kind of AI memory to a vector database or to longer context.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Source not named**

- the three axes (representation, update dynamics, persistence): no source is given for them; the paper sets its taxonomy beside five earlier surveys and calls them complementary.

## Connections

- [src-lstm-1997](src-lstm-1997.md) (reviews) LSTM: The survey presents the LSTM as an early form of memory inside a network: it extends how far back a recurrent network can remember by letting gates control the flow of information.
- [src-mamba-2023](src-mamba-2023.md) (reviews) Mamba: The survey describes Mamba as a memory that is part of the computation: what has been read is compressed into a state of limited size, updated selectively with each new piece of text, which saves space but can lose detail.
- [src-transformer-2017](src-transformer-2017.md) (reviews) Transformer: The survey explains the attention of the Transformer as a short-term memory: earlier words are kept as keys and values and looked up when needed, within a window of fixed length.
- [src-agent-native-memory-2026](src-agent-native-memory-2026.md) (contrasts-with) Agent-native memory system: The survey classifies memory inside language models by how long it retains information. The agent-memory study tests storage outside the model and calls memory long-term when it persists across sessions.
- [src-engram-2025](src-engram-2025.md) (contrasts-with) ENGRAM: Two different works share a name. This ENGRAM stores typed records of a conversation in a database outside the model; the Engram discussed in the survey is a lookup memory inside the model.
- [src-engram-r-2025](src-engram-r-2025.md) (contrasts-with) ENGRAM-R: ENGRAM-R retrieves stored facts to save a reasoning model from repeating work. It operates outside the model’s weights, while the similarly named Engram discussed in the survey retrieves information from storage built into the model.
- [src-memgpt-2023](src-memgpt-2023.md) (contrasts-with) MemGPT: Both are about memory for language models. MemGPT leaves the model as it is and moves information between its limited reading window and outside storage; the survey is about memory built into the model and leaves such outside systems aside.
- [src-rag-2020](src-rag-2020.md) (contrasts-with) RAG: RAG gives a text generator a searchable index of Wikipedia as a second memory. The survey deals with memory built into the model and sets it apart from systems that search outside collections of documents.
- [agent-memory](../concepts/agent-memory.md) (contrasts-with) Agent memory: The paper covers memory that sits inside the language model itself or arises while it runs. It leaves out agent memory, which relies on external software around the model.
- [src-kimi-k3-2026](src-kimi-k3-2026.md) (related) Kimi K3: Kimi K3 is a language model built on Kimi Delta Attention. The survey describes this mechanism as a compact memory that is revised with every new piece of text instead of storing all of it.
- [src-moe-2017](src-moe-2017.md) (related) Mixture-of-experts layer: Both deal with networks in which a learned router switches on only a few specialised parts for each input: the MoE paper proposes such a layer, while the survey reads these parts as a stored memory that is addressed selectively.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: The survey treats attention as the standard example of implicit memory, which arises while a model computes. The model can look up information from earlier text within a fixed window, and this memory is typically discarded when processing ends.

## Common confusions

- **Explicit tensor versus explicit-memory semantics.** A physically stored KV tensor is still implicit under this paper's interface criterion.
- **Online versus gradient-trained.** State propagation and cache updates can be online without changing model weights.
- **Long-term versus session-independent.** An extended effective horizon is not a promise that information survives sessions or can be recalled exactly.
- **Explicit versus non-parametric.** A designated writable parameter subset can count as explicit memory.
- **MoE versus lookup.** Routing to a learned transformation and addressing a stored entry are distinct mechanisms.
- **Two MEMORYLLM names.** The survey separates the online self-updatable latent pool [44] from the context-free, feed-forward lookup-oriented MemoryLLM [50] (§IV-B-e).
- **Engram versus ENGRAM.** Reference [10]'s model-integrated hashed lookup is not the already-ingested conversational-agent paper or its ENGRAM-R follow-up, both linked above. Reference [10] is *Conditional memory via scalable lookup: A new axis of sparsity for large language models*, arXiv:2601.07372.
- **More memory versus better memory.** Nominal context length, storage volume and parameter count do not by themselves establish usable recall, stable updates or favorable resource trade-offs.

## Glossary terms

- **Implicit memory:** historical information retained and accessed as part of forward computation.
- **Explicit memory:** designated storage operated with independently controllable access or update semantics; may be parametric.
- **KV cache:** saved token-derived keys and values used during autoregressive attention.
- **Recurrent state:** a compressed history propagated by successive state transitions.
- **Fast weights:** parameters updated on a faster timescale to store recent information.
- **Memory admission/eviction:** decisions to include or remove entries from a memory substrate.
- **Consolidation:** processing or rewriting stored representations to improve retention or efficiency.
- **Stability–plasticity trade-off:** learning new information while retaining earlier useful information.
- **Effective horizon:** the span over which retained information can still influence computation, not merely how long bytes remain allocated.

## Quotes

- “memory is not a directly observable scalar quantity” — §V-C, p. 16.
- “no single memory paradigm satisfies all computational desiderata” — §VII, p. 18.

## Open Questions

- How should autonomy of read/write control be measured in borderline activation-retrieval and test-time-learning mechanisms (§IV)?
- Can a unified theory quantify retention fidelity, interference robustness and compression efficiency rather than rely on context or parameter counts (§VI-A)?
- Which signals predict future relevance well enough to govern admission, eviction and writes under distribution shift (§VI-C–D)?
- How should controlled diagnostics separate architectural gains from conventional scaling and dataset overlap (§VI-F)?
- How can writable long-term components remain stable and useful across episodes without continual full retraining (§VI-B)?
