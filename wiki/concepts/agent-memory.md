---
title: "Agent memory"
type: concept
tags: [LLM, agent, memory, long-term-memory, retrieval, context-window, forgetting, evaluation]
created: 2026-12-23
last_updated: 2026-12-27
status: cross-verified
sources: [park2023generative, packer2023memgpt, zhong2023memorybank, chhikara2025mem0, patel2025engram, patel2025engramr, zhou2026agentmemory, zhoubian2026memory]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Agent memory

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`. The facts come from those pages; a grouping, an example or a comparison marked as this page's own is not a claim of any source.

## TL;DR

A language model can use only the text that fits into its context window, and that window has a fixed size. Agent memory is the software around the model that keeps information outside the window and brings a small part of it back when it is needed. This page asks how six such systems store, find, update and forget information, and what their tests show.

- **Storing.** Some systems keep a dated diary in plain language. Others keep short facts, a graph of people and things, or several separate stores.
- **Finding.** All six search, at least in part, by similarity of meaning. Generative Agents adds two other signals: how recent and how important a memory is.
- **Updating.** In MemGPT and Mem0 the language model itself decides what to change. Mem0 can add, enrich or remove a fact.
- **Forgetting.** On this page the word covers different things: moving text out of the window, ranking a memory lower, letting it fade, deleting it, or marking it as no longer valid.
- **What the tests show.** A benchmark study of 12 systems found that “no single architecture dominates across all scenarios”. Whether a memory system beats simply giving the model the whole history differs between the papers, and even between two tests in one paper.

## 🎓 For the newcomer

- **Intuition.** Imagine a chat that goes on for months. The model sees only the last part of it. If you said in the first week that you are a vegetarian, that sentence may no longer be in view. A memory system writes such things down, and looks them up before the model answers.
- **An analogy, and only an analogy.** A clinician does not reread the whole chart at every visit. They keep a short problem list, update it, and open the full record when a question needs it. A memory system also separates a small part in view from a large part in storage. The likeness ends there: it does not say that the system chooses well.
- **Terms used below** (general background, unless a paper is named).
  - **Language model**: see [language-model](language-model.md). The text that it receives is the prompt; see [prompting](prompting.md).
  - **Agent**: a system built around a language model that works in many steps, for example over many turns of a conversation or by calling tools; see [ai-research-agent](ai-research-agent.md). In Generative Agents the simulated characters are the agents.
  - **Token**: a small piece of text, often a word or part of a word. The size of a window is counted in tokens.
  - **Context window**: the number of tokens that the model can take in at once.
  - **Embedding**: a list of numbers that stands for a text, made so that texts with a similar meaning tend to lie close together. This is not guaranteed; see [embedding-space](embedding-space.md).
  - **Cosine similarity**: a measure of how closely two such lists point in the same direction.
  - **Full context**: the comparison in which the model is given the whole history instead of a selection.
  - **LLM judge**: a language model (LLM stands for large language model) that grades whether an answer is correct. Its grade can be wrong.
  - **Reasoning model**: in the ENGRAM-R paper, a language model that writes out long chains of thought, or tries several solutions, before it answers.
- **Why not a larger window?** The MemGPT paper gives two reasons. The cost of attention, the central calculation in these models (general background), grows with the square of the length of the text. And it cites work in which models recalled the beginning and the end of a long text far better than the middle. The Mem0 paper adds that a longer window only delays the problem, because a relationship that develops over weeks or months will in the end outgrow any window.

## Eight papers

| Paper | Kind of paper | What this page takes from it |
|---|---|---|
| [Generative Agents](../sources/src-generative-agents-2023.md) (Park et al., 2023) | System: 25 simulated characters in a small town | A diary of experiences, and reflection on it |
| [MemGPT](../sources/src-memgpt-2023.md) (Packer et al., 2023) | System: chat and long documents | Moving text in and out of the window |
| [MemoryBank](../sources/src-memorybank-2023.md) (Zhong et al., 2023) | System: a memory mechanism, shown in a companion chatbot | A forgetting curve |
| [Mem0](../sources/src-mem0-2025.md) (Chhikara et al., 2025) | System: long conversations | Short facts that the model adds, updates and deletes |
| [ENGRAM](../sources/src-engram-2025.md) (Patel and Patel, 2025) | System: long conversations | Three separate stores and a simple search |
| [ENGRAM-R](../sources/src-engram-r-2025.md) (Patel and Patel, 2025) | Extension of ENGRAM for reasoning models | Short cards that the answer must cite |
| [Zhou et al.](../sources/src-agent-native-memory-2026.md) (2026) | Benchmark study of 12 memory systems | The four modules, and a comparison under one set-up |
| [Zhoubian et al.](../sources/src-llm-memory-survey-2026.md) (2026) | Survey of memory inside the model | The border of this topic |

In the six systems, storing a memory does not change the weights of the language model. The weights are the numbers that the model learned in training (general background). The memory stays outside the model, and what is found reaches the model as text in its prompt.

## Four parts of a memory system

Zhou et al. divide a memory system into four modules: representation and storage, extraction, retrieval and routing, and maintenance. This page borrows the four modules as its headings. It decided itself where each example belongs.

### 1. Storage: what form does a memory have?

- **A diary.** Generative Agents keeps a “memory stream”. Each entry has a description in plain language, the time when it was made and the time when it was last used.
- **Levels.** MemGPT separates what is in the window, called main context, from what is outside it, called external context. One part of the main context is a small block of key facts. The external context holds all messages (recall storage) and other texts, such as documents (archival storage).
- **A diary with summaries.** MemoryBank keeps dated conversations. It also keeps summaries of each day, a summary of all days, and a portrait of the user's personality.
- **Short facts.** Mem0 answers questions from compact facts that it has taken from the conversation, not from the conversation itself. A variant called Mem0g also stores a graph: people, places and things are the points, and their relations are the lines.
- **Three stores.** ENGRAM keeps events (episodic memory), stable facts and preferences (semantic memory) and instructions (procedural memory) apart. The names come from research on human memory. ENGRAM takes over the labels and the separation, and does not claim that the system works like a brain.

### 2. Extraction: what is written down?

In Generative Agents the basic entry is an observation, an event that the character perceives. From time to time the model also looks at its recent entries, asks itself questions about them and writes down conclusions. These are called reflections. They are stored in the same stream and can be found again like any other entry. The character's plans for what to do next are stored there too.

In MemGPT all messages are saved automatically, and the model decides what else to save. In Mem0 the model reads each new pair of messages, together with a summary and some recent messages, and extracts the facts worth keeping. In ENGRAM a router, which is a prompt to a language model, decides for each turn of the conversation which of the three stores should be updated. In the third module of Zhou et al., routing means something else: it is part of finding the memories that fit a question.

### 3. Retrieval: how is the right memory found?

- **Similarity of meaning.** The question, or in MemoryBank the current context of the conversation, is turned into an embedding and compared with the stored embeddings. MemoryBank and ENGRAM work in this way, and so does the search in MemGPT's archival storage. Mem0 uses such a search with each new fact, to find similar stored facts before it decides what to change; its paper does not spell out how the basic system searches when a question is asked. ENGRAM searches each of its three stores by cosine similarity, merges the results and keeps a fixed small number of records (25 in the paper's description).
- **Similarity and two other signals.** Generative Agents gives each memory three scores, brings them to the same scale and adds them up. *Relevance* is the similarity to the present situation. *Recency* falls with the time since the memory was last retrieved. *Importance* is a mark from 1 to 10 that the model gives when the memory is made.
- **Search by the model itself.** In MemGPT the model calls a search function when it decides that it needs something. It can search several times and turn the pages of the results.
- **Search in a graph.** Mem0g finds the people and things named in the question and follows their relations. It also compares the question with each stored relation.

ENGRAM-R leaves the storage and the search of ENGRAM as they are. It changes what the model receives. Each memory found is rewritten as a short card with a label, one claim and a date or origin, and the answer has to name the labels that it used.

### 4. Maintenance: how is a memory updated or forgotten?

Suppose that a user says in spring that they live in Leeds, and in autumn that they have moved to York. *(This example is invented.)* If both sentences are stored and nothing connects them, a search may return Leeds. The systems deal with change in different ways.

| System | What happens to older or outdated information |
|---|---|
| Generative Agents | A memory that has not been used for a long time gets a lower recency score, so it is less likely to be selected. The stream itself is described as “a comprehensive record of an agent's experience”. |
| MemGPT | When the window is nearly full, the model is warned and can save what matters. When it is full, old messages leave the window and a summary takes their place. The messages stay in recall storage. The model can also edit the block of key facts. |
| MemoryBank | Memories fade with time. Each recall makes a memory last longer and less likely to be forgotten. This part is optional. The cited page does not say whether a forgotten memory is physically removed. |
| Mem0 | For each new fact, the model compares similar stored facts and chooses one of four operations: add, update, delete, or do nothing. Delete is meant for a memory that the new information contradicts. |
| Mem0g | An outdated relation is marked as invalid and is not physically deleted. The history remains available for questions about time. |

**The forgetting curve of MemoryBank.** The paper takes its idea from the Ebbinghaus forgetting curve, a description of how people forget. It uses the formula

```math
R = e^{-t/S}
```

Here $`R`$ is the share that is retained, $`t`$ is the time since the memory was learned, $`S`$ is the strength of the memory, and $`e`$ is a constant, about 2.718. The strength starts at 1. Each time the memory is recalled, $`S`$ grows by 1 and $`t`$ goes back to 0. *(This page's own calculation:)* after one unit of time, $`R`$ is about 0.37 with $`S = 1`$ and about 0.61 with $`S = 2`$. The authors call this “an exploratory and highly simplified memory updating model”.

## What the tests show

The numbers in this section come from different models, questions and judges. They can be compared only within one paper.

### Does memory help?

**Generative Agents.** One hundred participants ranked how believable the answers of the characters were. The rankings were turned into ratings, where higher is better. The full system reached 29.89. Without reflection it was 26.88, without reflection and planning 25.64, and without any memory 21.21. Answers written by human crowdworkers reached 22.95. The crowdworkers were not experts and the simulation covered only two days; the authors call for longer runs and stronger human comparisons. The ratings measure how believable the answers were, not how accurate the memories were. *(The last sentence is this page's reading.)*

**MemGPT.** The test, called Deep Memory Retrieval, asked about something said in an earlier chat session. An LLM judge graded the answers. With GPT-4 alone, 32.1% were correct, and with MemGPT around the same model 92.5%. With GPT-3.5 Turbo the share rose from 38.7% to 66.9%.

**MemoryBank.** People scored the answers to 194 questions about ten days of invented conversations. The three versions that were scored all had the memory system. The results do not separate the effect of forgetting from that of storage and retrieval, so they do not show whether the forgetting curve helps.

### Is memory better than the whole history?

Three papers compare their system with full context and use an LLM judge. Such a judge can be wrong. The ENGRAM paper names judge bias as a limitation; its judge, GPT-4o-mini, is also the model that gives the answers. The ENGRAM-R paper writes that an LLM judge “is not perfect”. The table gives the overall judge scores in percent. Each row is a comparison inside one paper. The rows should not be compared with each other.

| Paper and test | Full context | With the memory system |
|---|---|---|
| Mem0, on LoCoMo | 72.90 | Mem0 66.88; Mem0g 68.44 |
| ENGRAM, on LoCoMo | 72.60 | 77.55 |
| ENGRAM, on LongMemEval-S | 56.20 | 71.40 |
| ENGRAM-R, on LoCoMo | 77.5 | 75.6 (another table of the paper gives 74.6) |
| ENGRAM-R, on two question types of LongMemEval-S (multi-session and temporal reasoning) | 38.0 | 59.8 |

LoCoMo is a set of ten long conversations with questions. The conversations were built by a human–machine pipeline and edited by people. All three papers left out one type of its questions, called adversarial or unanswerable. LongMemEval-S has much longer histories, about 115,000 tokens per problem. The answers came from GPT-4o-mini in the Mem0 and ENGRAM papers, and from gpt-oss-20b in the ENGRAM-R paper. Another model might give another result. *(The last sentence is this page's reading.)*

- **Accuracy.** Full context was better in the LoCoMo tests of Mem0 and ENGRAM-R, and worse in the other three rows. ENGRAM did not win on every type of question either. On the LongMemEval-S questions about facts that had changed (*knowledge update*), full context scored 79.49% and ENGRAM 74.36%. The ENGRAM-R paper also compares ENGRAM-R with the original ENGRAM on LoCoMo, with the same answering model: 74.6 against 73.5. Both are below the 77.5 of full context in that paper.
- **Cost.** On these long conversations, all three papers report large savings at the time when a question is answered. In the Mem0 paper, 95% of the answers came within 1.44 seconds with Mem0, and within 17.117 seconds with full context. In the LongMemEval-S test, ENGRAM gave the model about 1,000 to 1,200 tokens per question instead of 101,000. These figures describe the answering of a question. The memory systems also call a model to write the memory during the conversation, a step that full context does not have. The Mem0 paper presents its system as a compromise between quality and cost, not as more accurate than full context.

**One system, two scores.** The ENGRAM paper also tested Mem0 on LoCoMo and reports an overall judge score of 64.73 for it. The Mem0 paper reports 66.88. The authors of ENGRAM measured the other systems again, with one shared model and prompt. GPT-4o-mini gave the answers in both papers, but the judges differed: GPT-4o-mini in the ENGRAM paper, and in the Mem0 paper a “more capable” model that is not named. The two papers also describe the size of the conversations differently: about 26,000 tokens each in the Mem0 paper and about 16,000 in the ENGRAM paper. This page cannot tell which difference explains the gap. In this page's reading, the case shows why numbers from two papers should not be ranked, even when the name of the test is the same.

### One study of many systems

Zhou et al. tested 12 memory systems on 11 data sets, together with two simpler methods for comparison (*baselines*). In one, Long Context, the model is given the long text itself, much like full context above. The other, Embedding RAG, is a search by embeddings. Not every system was in every test. Of the six systems on this page, MemGPT and Mem0 took part.

- **No overall winner.** The best system changed with the task. The authors write: “strong agent memory is not defined by a single universal representation, but by how well it supports the dominant workload bottleneck.”
- **Changed facts.** On the knowledge-update questions of LongMemEval, the score for finding the expected words in the answer was 44.4 for Zep, a graph-based system. It was 20.0 for Long Context, 17.8 for MemGPT (listed there as Letta) and 15.6 for Mem0.
- **Against the whole history.** The authors sum up that, for questions that depend on time, giving the model the long text still did better than most memory systems. Their table shows this on LoCoMo, but not on LongMemEval. There, 7 of 11 memory systems scored higher than the long text on one measure, and 3 of 11 on the other. *(The counts are this page's.)* On another test, LongBench, the accuracy with the long text fell from 42.6 to 19.0 between the short and the medium group of texts. One memory system, SimpleMem, stayed almost the same (35.2 and 34.9).
- **Shortening has a price.** In one system, LightMem, the user's messages were stored either raw or compressed. On LoCoMo the results were close (38.9 and 38.6 for one score, Answer F1). On LongMemEval the compressed version reached 10.7 instead of 26.0 on another score, Substring Exact Match.
- **Cost.** LightMem reached a combined quality score of 48.3 with 3.67 seconds per query, building the memory included. Zep passed 84, but only at 155.1 seconds. The combined score is the mean of six quality measures, each rescaled between its lowest and highest value. It is not a percentage of correct answers.
- **Upkeep.** The authors conclude that limited, local upkeep is more cost-efficient than reorganising the whole memory.

## What can go wrong

- **The memory is there but is not found.** Characters in Generative Agents sometimes failed to retrieve the right memory, or found only a part of it. In the test with documents, MemGPT often stopped searching before it had seen all the results. The ENGRAM paper warns that a fact can be missed when it is worded differently. The ENGRAM-R paper warns that a tight limit on the records given to the model can miss rare but decisive facts.
- **The memory is embellished.** Characters in Generative Agents sometimes added invented details to a true memory.
- **The memory is out of date.** Zhou et al. write: “Systems lacking lifecycle management return stale facts, leading to 'hallucinations of the past'.” The ENGRAM-R paper warns that, without rules for refreshing, “models may confidently cite obsolete cards”. A cited label shows which card the model named. It does not show that the answer rests on that card, or that the card is still true. *(The last two sentences are this page's reading.)*
- **Detail is lost.** Zhou et al. find that each step of compression, summary or fact extraction discards some information.
- **A false memory is planted.** The authors of Generative Agents name “memory hacking” as an open risk: someone convinces the character that an invented event took place.

## Common confusions

- **Memory and a larger window.** A memory system does not enlarge the window. With MemGPT the model still sees only what fits. The paper speaks of an illusion of more context.
- **Memory and retrieval-augmented generation (RAG).** In RAG, a system looks up text and gives it to the model. Zhou et al. say that RAG “typically operates as a stateless, read-only retrieval primitive”. A memory system in their sense is also written to and updated over time.
- **Memory and context engineering.** For Zhou et al., context engineering is the broader practice of choosing what stands in the window at each step. A memory system also manages the agent's information over time.
- **Agent memory and memory inside the model.** Zhoubian et al. survey the second: for example, the stored values of attention and special parts of the network. They leave out memory that is managed by software outside the model, unless it is closely tied to the model. Such outside memory is the subject of this page.
- **“Long-term”.** For Zhou et al., long-term memory persists across sessions. For Zhoubian et al., it means that information keeps its influence over a long stretch, and this need not outlast a session.
- **Mem0 and Mem0g.** In their introduction, Zhou et al. name Mem0g as an example of a graph memory, and their table of systems lists Mem0 and Mem0g separately. In the Mem0 paper, the basic system stores facts as text, and the graph belongs to Mem0g.
- **ENGRAM and Engram.** The survey by Zhoubian et al. discusses a different work called Engram, a lookup table built into a model. It is not the conversation memory on this page.
- **Not used and deleted.** A memory with a low score is still stored. A deleted fact is gone. For questions about the past, and for checking an error later, this difference matters. *(This page's reading.)*

## What the cited pages do not answer

- Which design is best for a real use outside these tests. Zhou et al. report which kinds of system led on which tasks: for example, graph-based systems handled changed facts most reliably. They found no overall winner.
- Whether a forgetting curve works better than a simpler rule, such as keeping the most recent memories.
- How often Mem0 deletes or changes a fact wrongly. The paper reports no such rate.
- How ENGRAM corrects or removes a stored record. The cited page describes how records are written and found.
- How a user can see, correct or erase what a system has stored about them.
- Whether such memory is safe and useful in clinical care. ENGRAM-R was tested on part of HealthBench, a set of health questions, and its accuracy, graded by an LLM judge, was about the same as with full context (35.7% and 35.8%). The text given to the model became about 8% longer, and the text of its reasoning about 24% shorter. The histories there are short, so this is not a test of long memory.

## Connections

- [src-agent-native-memory-2026](../sources/src-agent-native-memory-2026.md) (grounded-in) Agent-native memory system: The paper divides agent memory into how it is represented and stored, extracted, found and routed, and maintained. Its evaluation found that different designs worked best in different settings.
- [src-engram-2025](../sources/src-engram-2025.md) (grounded-in) ENGRAM: The paper is the source for a memory with three separate stores: one for events, one for stable facts and preferences, one for instructions. A simple search takes the entries closest to the question from each store and merges them.
- [src-engram-r-2025](../sources/src-engram-r-2025.md) (grounded-in) ENGRAM-R: The paper is the source for memory cards: every memory that is found is rewritten as a short claim with a label and a date or origin, and the answer has to name the labels that it relies on.
- [src-generative-agents-2023](../sources/src-generative-agents-2023.md) (grounded-in) Generative agents: The paper describes simulated characters that keep a plain-language record of their experiences, retrieve entries by recency, importance and relevance, and form broader reflections.
- [src-llm-memory-survey-2026](../sources/src-llm-memory-survey-2026.md) (grounded-in) Survey of memory for large language models: The survey is the source for the border of the topic: it treats memory built into the language model and leaves out memory for agents that is run by software around the model.
- [src-mem0-2025](../sources/src-mem0-2025.md) (grounded-in) Mem0: Mem0 checks each candidate fact against what it remembers. The language model decides whether to add a memory, expand an existing one, remove one that the new information contradicts, or make no change.
- [src-memgpt-2023](../sources/src-memgpt-2023.md) (grounded-in) MemGPT: MemGPT models its memory on a computer’s main memory and disk. It uses functions to move information between what the language model can read at once and a store outside that space.
- [src-memorybank-2023](../sources/src-memorybank-2023.md) (grounded-in) MemoryBank: The paper is the source for a memory that fades: following a curve from psychology, memories weaken with time, and each recall makes them last longer. It also keeps summaries of past events and a portrait of the user.
- [embedding-space](embedding-space.md) (related) Embedding space: An agent memory can search for entries whose numerical representations are close to that of the query. The search can still miss a relevant entry if its representation lies farther away.
- [language-model](language-model.md) (related) Language model: A language model can take in only a limited amount of information at once. Agent memory can keep selected information outside that immediate input and bring it back when needed.
- [prompting](prompting.md) (related) Prompting: An agent can put retrieved memories in the prompt, where the language model can use them to answer without being retrained.
- [text-embedding-and-retrieval](text-embedding-and-retrieval.md) (related) Text embedding and retrieval: An agent memory can use text embeddings to find relevant entries by comparing a search query with stored notes in a shared space of numerical representations.
- [tool-use](tool-use.md) (related) Tool use: A language model can manage its memory by calling tools: it writes a request to search, save or change an entry, and a program outside the model carries it out.
