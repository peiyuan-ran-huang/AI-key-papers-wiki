---
title: "Exploring Super-agent Design: Towards a More Autonomous Agent System"
type: source
tags: [agent, LLM, event-driven, multi-agent, context-management]
created: 2026-11-24
last_updated: 2026-11-24
status: draft
sources: [qiao2026superagent]
citation_key: qiao2026superagent
url: https://x.com/DeepSeekHarness/status/2116857257245987236
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "A persistent Router preserves continuity across channels while task-isolated Workers execute concurrently and receive follow-up events through subscriptions."
lineage: []
task: agent orchestration
venue: DeepSeek Harness design article on X
author: Yujia Qiao
source_manifest_sha256: 8767d2ce46eb6815874bf2fefae08ad0478e85a0db7cffbe5a959ebac464bf3c
source_extract_sha256: 2fb315362c5ee541e5c0c4eb9264b08caf1a4948eae7fb0ef176eeaebcdc0d83
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Exploring Super-agent Design: Towards a More Autonomous Agent System (2026)

The DeepSeek Harness account published this English machine translation of a Chinese article. The acknowledgements credit Yujia Qiao with implementing the system and writing the article, and describe it as shared work by the DeepSeek Harness team (L182:C56178, L182:C133891). The year follows the timestamp encoded in the English post's status ID. The exact publication date of the underlying article remains unverified. [Twitter's Snowflake implementation](https://raw.githubusercontent.com/twitter-archive/snowflake/snowflake-2010/src/main/scala/com/twitter/service/snowflake/IdWorker.scala)

This draft uses the owner-supplied browser capture admitted in ADR 0031. `L…:C…` locators use the capture's 1-based HTML line and 0-based column. Publisher-response byte equivalence and HTTP status remain unverified.

## TL;DR

Qiao describes how an always-online agent can keep one conversation across channels while doing several tasks in separate execution contexts. A persistent Router handles coordination and user interaction. Task-specific Workers do the work, and subscriptions send follow-up events directly to them. Preliminary synthetic tests measure scheduling and routing behaviour under simplified workloads.

## 🎓 For the newcomer

- **Intuition**. When several tasks share one chat and execution loop, a long operation can delay replies and unrelated details can crowd the same context. The Router keeps track of the conversation and delegates each task to a separate Worker.
- **Prerequisites**. A [language model](../concepts/language-model.md) works from the information in its current context. [ReAct](src-react-2022.md) illustrates how a model alternates reasoning and tool actions within a task loop.
- **Analogy**. Imagine a study coordinator receiving updates from different clinical sites. The coordinator keeps the study-wide picture, while each site team works through its own cases and sends back decisions that need coordination. A follow-up about an assigned case can go straight to the relevant team. This analogy describes division of responsibility.
- **Why it mattered**. The article frames the design problem around human attention and context continuity as people move from supervising individual steps to making decisions across several ongoing tasks.

## Background

The design aims for continuous interaction across work channels, productive concurrency across tasks, proactive responses to relevant events, and persistent operation with recovery. One session can see every event but serializes work and mixes task context. Independent sessions can run concurrently but provide weaker cross-task and cross-channel continuity. These constraints motivate the division between Router and Worker layers (§§1–2, L182:C56641–C69859).

## Method

### Two logical layers

The long-lived Router keeps global context, dispatches tasks and handles all external communication. Each Worker has an isolated context and execution tools dedicated to its task. It reports key conclusions to the Router. The design permits a layer to contain more than one session. The team used a single long-lived LLM session for its Router and considers moving some Router logic into code. Events that queue during one inference turn can be batched in the next (§2, L182:C67561–C76569).

### Triggers, subscriptions and recall

- **Filtering**. Deterministic admission policies screen the event stream. Candidate events that need semantic judgement go to a model applying prompted policies (§3.1, L182:C79742–C82568).
- **Routing**. Related Triggers form a Thread. The Router cold-starts new work and coordinates across tasks. Code passes follow-up Triggers directly to the Workers subscribed to a Thread. Subscriptions are many-to-many. The Router can see events while only evaluating and dispatching unsubscribed ones (§3.2, L182:C82951–C86471).
- **Context**. Inline & Spill places likely useful context in the prompt and leaves references to other material. Chain of Recall uses IDs of related Triggers, Threads and Workers as links. Recalling one object exposes summaries and IDs for the next hop (§3.3, L182:C87347–C92831).
- **Acting ahead**. The design proposes spending background compute on work that environmental signals suggest may be useful. The system surfaces results when they prove useful (§3.4, L182:C93270–C95064).

### Interaction, execution and recovery

- **Full-duplex interaction**. An asynchronous `start()` returns a `Started` notice while a tool runs. Completion arrives as a new event, and `stop()` can end a background command. New input can be handled after the current inference step. The article says that DeepSeek Harness had implemented this asynchronous mechanism and had yet to enable it by default. The Router adjusts reply detail to the communication channel (§4, L182:C95525–C101435).
- **Compute, state and execution environments**. Elastic containers can run the loop while persistent storage retains session state. Separate endpoints keep their own execution environments and expose on-demand execution. The proposed arrangement accommodates personal machines and cloud environments (§5, L182:C102197–C108693).
- **Watchdog**. A separately scheduled session checks infrastructure health and uses model judgement to assess Worker progress or goal drift. It can retry transient failures and assist maintainers in diagnosing faults (§6, L182:C109175–C110955).

## Results

### Scheduling ablation (§7.1)

Four designs ran on a stream of group chat and GitHub CI messages. Each run included about 300 messages and about 20 work requests. Each design ran 5 times. The task tool simulated coding work by consuming time, so the outcome measures scheduling and coordination. Completion time runs from work request to result message (L182:C112336, L182:C119020).

| Design | Task completion time p50 / p95 (min) | Cache-read tokens per run (all sessions) |
| --- | --- | --- |
| Super-agent | 12.4/15.7 | 23.2M |
| Super-agent without Pass-through | 12.6/15.5 | 31.8M |
| Single Session with Subagent tool, neutral prompt | 20.4/29.5 | 6.1M |
| Single Session with Subagent tool, delegation prompt | 13.8/29.0 | 10.8M |

Table transcribed from L182:C115376–C118293. The neutral prompt delegated in none of the 5 runs. The delegation-first prompt delegated in 4 of the 5 runs. The two-level design used more cache-read tokens than either single-session comparator. Removing pass-through yielded similar completion times, about 30% more Router decisions per run and about 37% more total cache-read tokens for this workload (L182:C119252–C120471).

### Router batching (§7.2)

The test used a real Router model and mock Worker models. As the arrival rate of Triggers requiring a decision rose from about 1 to about 40 per minute, average batch size rose from 1.0 to 2.8 and time per request rose from 2.5 s to 3.9 s. Amortized inference time per decision fell from 6.4 s to 1.6 s. One decision can require several model requests, so the two timing measures have different denominators (L182:C121305–C122742).

The article describes these tests as indicative. They used synthetic workloads and simplified environments. The measurements address routing and scheduling under the stated conditions, with coding quality and production-scale reliability left open (L182:C111531, L182:C112336, L182:C123803–C125645).

## Figures

[figure-extract-deferred] Raster embedding is deferred. All 13 caption-to-JPEG pairs are in the draft-only archive. The descriptions below use the source captions. The two experiment images were also viewed through their validated raster paths.

| Figure | Caption-based description | Capture locator |
| --- | --- | --- |
| 1 | One task continues across an IM discussion and a GitHub pull request review. | L182:C60443 |
| 2 | A group-chat report leads to an unsolicited pull request in the team's example. | L182:C61061 |
| 3 | Architecture overview aligned to sections 2–6. | L182:C65789 |
| 4 | The Router handles coordination and interaction while isolated Workers execute concurrently. | L182:C68640 |
| 5 | Programmatic filtering precedes semantic judgement. | L182:C82568 |
| 6 | Consecutive Triggers within the same work conversation constitute a Thread. | L182:C84338 |
| 7 | The Router dispatches the initial event and follow-ups pass straight to the subscribed Worker. | L182:C86189 |
| 8 | Recall expands through the IDs of related objects. | L182:C92015 |
| 9 | The system opens a pull request in the background while a group discusses the problem. | L182:C95064 |
| 10 | An asynchronous loop accepts new messages while its tools run. | L182:C97780 |
| 11 | The Agent Loop reaches separate execution environments on demand and persists state separately. | L182:C108693 |
| 12 | Cumulative arrivals and completions across the four designs, mean of 5 runs. Message intervals and work durations were scaled by 1/4. Model call times kept their original scale. | L182:C114892 |
| 13 | Batch size, request time and amortized decision time at different Trigger arrival rates. | L182:C122507 |

Figure attribution. Yujia Qiao, *Exploring Super-agent Design: Towards a More Autonomous Agent System*, English translation published by DeepSeek Harness on X.

## Key innovation

The architecture makes task isolation a system choice. A Router preserves the shared view and dispatches work, while subscribed Workers handle their own event streams. This shifts session management away from the people using the agent.

## Lineage

The article draws on classic computing ideas including fast and slow paths, caching, speculative execution and compute–storage separation. It names Anthropic's *Decoupling the brain from the hands* as a parallel design aimed at a different deployment setting (§5.2, L182:C106384). The article adapts the conventional ReAct loop and discusses the architectural relationship at the method level.

## Connections

- [Related method — ReAct](src-react-2022.md). Its interleaving of reasoning and actions describes a task loop. Qiao considers how to schedule asynchronous tools and many such loops at the system level.
- [Related design — MemGPT](src-memgpt-2023.md). Both use ideas from computing to manage limited context. Here Chain of Recall follows explicit references among work objects and sessions.

## Common confusions

- **Router vs Worker**. The Router dispatches and owns external communication. Workers execute individual tasks in isolated contexts and send back conclusions.
- **Request time vs decision time**. A request is one model call. A routing decision can span several calls, and a call can process several queued Triggers.
- **Design article vs reference implementation**. The article describes architectural ideas, reports preliminary tests and gives internal examples. The released prototype implements parts of the design and has its own scope (L182:C56387, L182:C133097). [Publisher's prototype README](https://raw.githubusercontent.com/deepseek-ai/dsh-superagent-prototype/main/README.md)

## Glossary terms

- **Trigger**. A semi-structured environmental event, such as a review comment or a CI result.
- **Thread**. A stream of related Triggers that Workers can subscribe to.
- **Pass-through**. Direct routing of follow-up events to subscribed Workers.
- **Inline & Spill**. Put likely useful data in the prompt and retain references to other material outside it.
- **Chain of Recall**. Multi-hop context retrieval by following IDs embedded in recalled work objects.
- **Watchdog**. An independent control loop for infrastructure failures and stalled or drifting tasks.

## Quotes

- “The experiments use synthetic workloads and simplified environments” (§7, L182:C111531).
- “A decision can span several LLM requests” (§7.2, L182:C121305).

## Open Questions

- What workload and task coupling justify sharding the Router, and how much continuity does sharding cost?
- How should separate agent instances collaborate across distinct permissions and context boundaries?
- How should maintainers test longer-term recall and security across environments, and how do they let users intervene during work?
- The browser archive is approved for draft reading. A later formal audit needs separately applicable source and disclosure authority.

