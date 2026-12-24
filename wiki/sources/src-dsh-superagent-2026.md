---
title: "Exploring Super-agent Design: Towards a More Autonomous Agent System"
type: source
tags: [agent, LLM, event-driven, multi-agent, context-management]
created: 2026-11-24
last_updated: 2026-12-24
status: cross-verified
sources: [qiao2026superagent]
citation_key: qiao2026superagent
url: https://x.com/DeepSeekHarness/status/2116857257245987236
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "A persistent Router preserves continuity across channels while task-isolated Workers execute concurrently and receive follow-up events through subscriptions."
lineage: [yao2023react, anthropic2026decoupling]
task: agent-orchestration
venue: DeepSeek Harness design article on X
author: Yujia Qiao
source_manifest_sha256: 8767d2ce46eb6815874bf2fefae08ad0478e85a0db7cffbe5a959ebac464bf3c
source_extract_sha256: 2fb315362c5ee541e5c0c4eb9264b08caf1a4948eae7fb0ef176eeaebcdc0d83
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: paper-audit-v0.26.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0031 § 2026-12-20 audit addendum p187, approval 13 and ADR 0032 (mixed authorship: Codex ingest 586bad7a + Claude pre-audit step FIX-0, FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-21-0140-src-dsh-superagent-2026.md
cross_model_verified_on: 2026-12-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Exploring Super-agent Design: Towards a More Autonomous Agent System (2026)

The DeepSeek Harness account published this English machine translation of a Chinese article. The acknowledgements credit Yujia Qiao with implementing the system and writing the article, and say that the article is based on shared work by the DeepSeek Harness team (L182:C56178, L182:C133891). The year 2026 is derived from the English post's status ID, 2116857257245987236, whose encoded timestamp is 2026-11-01 11:37:54 UTC. The decoding follows [Twitter's Snowflake implementation](https://raw.githubusercontent.com/twitter-archive/snowflake/snowflake-2010/src/main/scala/com/twitter/service/snowflake/IdWorker.scala). The exact publication date of the underlying article remains unverified.

This page uses the owner-supplied browser capture admitted in ADR 0031. `L…:C…` locators use the capture's 1-based HTML line and 0-based column. The capture is a page saved from a browser, so it does not establish the bytes or the HTTP status of the publisher's own response.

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

The long-lived Router keeps global context, dispatches tasks and handles all external communication. Each Worker has an isolated context and a full set of execution tools, and is dedicated to a single task. It reports key conclusions to the Router (§3.2, L182:C86471). The design permits a layer to contain more than one session, and a Worker can be an Agent Team itself. The team used a single long-lived LLM session for its Router and says that, together with subscription, pass-through and Chain of Recall, it is already enough for a team of its current size. The article adds that some of the Router layer's logic may not need an LLM at all. Events that queue during one inference turn are processed together in the next. This lowers the amortized inference time per decision up to a point, which depends on the context length and on how many Triggers (events from the environment, such as messages or CI results) the model can handle accurately in one turn (§2, L182:C67561–C76569).

### Triggers, subscriptions and recall

- **Filtering**. Deterministic admission policies screen the event stream. Candidate events that need semantic judgement go to a model applying prompted policies (§3.1, L182:C79742–C82568).
- **Routing**. Consecutive events on the same GitHub pull request, IM topic or email chain form a Thread. The Router cold-starts new work and coordinates across tasks. Code passes follow-up Triggers directly to the Workers subscribed to a Thread. Subscriptions are many-to-many. The Router can still see every event, but it only evaluates and dispatches new events that have no subscriber yet (§3.2, L182:C82951–C86471).
- **Context**. Inline puts information likely to be needed soon directly into the context window. Spill keeps full information outside the window when it exceeds the budget or is rarely used, and leaves only a reference or summary in the window. Chain of Recall uses IDs of related Triggers, Threads and Workers as links. Recalling one object exposes summaries and IDs for the next hop (§3.3, L182:C87347–C92831).
- **Acting ahead**. The design proposes spending background compute on work that environmental signals suggest may be useful. The system surfaces results when they prove useful (§3.4, L182:C93270–C95064).

### Interaction, execution and recovery

- **Full-duplex interaction**. An asynchronous `start()` returns a `Started` notice while a tool runs. Completion arrives as a new event, and `stop()` can end a background command. New input can be handled after the current inference step. The article says that DeepSeek Harness had implemented this asynchronous mechanism and had yet to enable it by default. The Router adjusts reply detail to the communication channel (§4, L182:C95525–C101435).
- **Compute, state and execution environments**. Elastic containers can run the loop while persistent storage retains session state. Separate endpoints keep their own execution environments and expose on-demand execution. The proposed arrangement accommodates personal machines and cloud environments (§5, L182:C102197–C108693). It implicitly assumes that the cloud and the endpoints trust each other (§8.4, L182:C129905).
- **Watchdog**. A separately scheduled session checks infrastructure health and uses model judgement to assess Worker progress or goal drift. It fixes anomalies promptly and keeps rechecking transient external failures until they are resolved. Maintainers can ask it in natural language why something failed (§6, L182:C109175–C110955).

## Results

### Scheduling ablation (§7.1)

Four designs ran on a stream of group chat and GitHub CI messages. Each run had about 300 messages, of which about 20 were work requests. Each design ran 5 times. The task tool simulated coding work by consuming time, so the outcome measures scheduling and coordination. Completion time runs from work request to result message (L182:C112336, L182:C119020).

| Design | Task completion time p50 / p95 (min) | Cache-read tokens per run (all sessions) |
| --- | --- | --- |
| Super-agent | 12.4/15.7 | 23.2M |
| Super-agent without Pass-through | 12.6/15.5 | 31.8M |
| Single Session with Subagent tool, neutral prompt | 20.4/29.5 | 6.1M |
| Single Session with Subagent tool, delegation prompt | 13.8/29.0 | 10.8M |

Table transcribed from L182:C115376–C118293. The neutral prompt delegated in none of the 5 runs. The delegation-first prompt delegated in 4 of the 5 runs. The two-level design used more cache-read tokens than either single-session comparator. Removing pass-through yielded similar completion times, about 30% more Router decisions per run and about 37% more total cache-read tokens for this workload (L182:C119252–C120471). The caption of Figure 12 says that message intervals and work durations were scaled by 1/4 and that model call times were not scaled (L182:C114892). The table and its note do not mention a scaling (L182:C115376–C119020).

### Router batching (§7.2)

The test used a real Router model and mock Worker models. As the arrival rate of Triggers requiring a decision rose from about 1 to about 40 per minute, average batch size rose from 1.0 to 2.8 and time per request rose from 2.5 s to 3.9 s. Amortized inference time per decision fell from 6.4 s to 1.6 s. One decision can require several model requests, so the two timing measures have different denominators (L182:C121305–C122742).

### Limits stated in the article (§§7–8)

- **Experiments**. They use synthetic workloads and simplified environments. The article adds that “parts of the setup could be more rigorous, so the results below are indicative only” (§7, L182:C111531). The end-to-end experiment measures scheduling and coordination, not the ability to execute individual tasks (§7.1, L182:C112336).
- **Scale**. The system can stay relatively simple largely because the team has, at this stage, simplified both the engineering design and the scenarios it supports. When and how finely to shard the Router layer, and when peer Workers should communicate directly, still need testing (§§8–8.1, L182:C123803–C124736).
- **Memory**. The Router layer with Chain of Recall mainly handles retrieval of recent tasks and session history. Once the system has run for months or longer, long-term memory becomes the main bottleneck (§8.1, L182:C125645).
- **Context boundaries**. The article discusses a single Super-agent instance and assumes that all information within its scope is gathered in one global context (§8.3, L182:C128243). How agents that share no underlying context can communicate and collaborate securely and reliably still has to be worked out (§8.3, L182:C128806).
- **Security and privacy**. Unless these are handled well, a Super-agent “can only work within a very small, trusted scope” (§8.4, L182:C129548). If a server-side intrusion or a prompt injection compromises the cloud-hosted Agent Loop, every endpoint device connected to it could be taken over (§8.4, L182:C129905). Credentials can leak even if the cloud is never compromised (§8.4, L182:C130555).

## Figures

[figure-extract-deferred] Raster embedding is deferred. All 13 caption-to-JPEG pairs are in the pinned archive. The descriptions below use the source captions.

| Figure | Caption-based description | Capture locator |
| --- | --- | --- |
| 1 | One task continues across an IM discussion and a GitHub pull request review. | L182:C60443 |
| 2 | The agent monitors a public group chat, finds a bug without being @-mentioned and opens a pull request to fix it. | L182:C61061 |
| 3 | Architecture overview aligned to sections 2–6. | L182:C65789 |
| 4 | The Router handles coordination and interaction while isolated Workers execute concurrently. | L182:C68640 |
| 5 | Programmatic filtering precedes semantic judgement. | L182:C82568 |
| 6 | Consecutive Triggers within the same work conversation constitute a Thread. | L182:C84338 |
| 7 | The Router dispatches the initial event and follow-ups pass straight to the subscribed Worker. | L182:C86189 |
| 8 | Recall expands through the IDs of related objects. | L182:C92015 |
| 9 | The Super-agent has already opened a pull request with a fix in the background while the group is still discussing a solution. | L182:C95064 |
| 10 | An asynchronous loop accepts new messages while its tools run. | L182:C97780 |
| 11 | The Agent Loop reaches separate execution environments on demand and persists state separately. | L182:C108693 |
| 12 | Cumulative arrivals and completions across the four designs, mean of 5 runs. Message intervals and work durations were scaled by 1/4. Model call times kept their original scale. | L182:C114892 |
| 13 | Batch size, request time and amortized decision time at different Trigger arrival rates. | L182:C122507 |

Source: Yujia Qiao (2026), *Exploring Super-agent Design: Towards a More Autonomous Agent System*, Figs 1–13, English translation published by DeepSeek Harness on X.

## Key innovation

The architecture makes task isolation a system choice. A Router preserves the shared view and dispatches work, while subscribed Workers handle their own event streams. This shifts session management away from the people using the agent.

## Lineage

**Grew out of**

- [ReAct](src-react-2022.md) (`yao2023react`; method). For: Super-agent: one continuous agent and its system architecture, made of five modules (two-level architecture; event-driven design; full-duplex multi-channel interaction; separated compute, state and environments; Watchdog). Kept: The ReAct loop, in which the model calls a tool and goes on with the result that the tool returns, is kept. Changed: The agent no longer waits for a tool to finish: tools are started and stopped in the background, so that the exchange with users can continue. “we replace time-consuming command and tool calls with asynchronous start() and stop() calls, turning the loop into an asynchronous ReAct loop.” (place not located)
- Anthropic, 2026, Decoupling the brain from the hands (`anthropic2026decoupling`; idea; no page here). For: Super-agent: one continuous agent and its system architecture, made of five modules (two-level architecture; event-driven design; full-duplex multi-channel interaction; separated compute, state and environments; Watchdog). Kept: a stateless harness, session logs stored outside it, and execution environments connected on demand. Changed: aimed at the personal machines people use every day: supports Bring Your Own Machine through a daemon on each device, beside cloud environments. “Anthropic's 'Decoupling the brain from the hands' takes the same approach: the harness stays stateless, session logs are stored outside it, and execution environments are connected on demand through a unified interface. The difference is the target scenario.” (place not located)

**Source not named**

- Two-level architecture (Router and Worker layers): no source named; the article only sets it apart from "a typical Agent Team", a general pattern without a work.
- Event-driven design: Fast Path / Slow Path, Inline and Spill, locality and speculative execution are credited to computer systems and compiler optimization in general, no work named.
- Separating compute, state and environments: compute-storage separation is credited to computer systems in general, no work named.
- Watchdog: an independent control loop outside the main system; no source named.

## Connections

- [src-react-2022](src-react-2022.md) (builds-on) ReAct: The article changes the ReAct loop, in which a model alternates between thinking and acting, into an asynchronous one: slow tool calls run in the background and report back as new events, so the agent can respond to people meanwhile.
- [src-memgpt-2023](src-memgpt-2023.md) (contrasts-with) MemGPT: Both keep information outside the model's limited context window and let the model fetch it when needed. MemGPT moves data between memory levels modelled on an operating system; the super-agent follows identifiers that link events, threads and work sessions.
- [src-metagpt-2023](src-metagpt-2023.md) (contrasts-with) MetaGPT: Both organise several agents, but differently. MetaGPT breaks one complex task into subtasks for agents with different roles, which work one after another; the super-agent hands whole tasks to separate workers, which run at the same time without sharing their context.

## Common confusions

- **Super-agent vs Agent Team**. An Agent Team usually breaks one complex task into steps and coordinates the roles that work on them. In a Super-agent, the Router layer only dispatches tasks and tracks how they relate at a high level, and “does not break down individual tasks” (§2.1, L182:C70920). The two can be combined, because a Worker can be an Agent Team itself (§2.2, L182:C76569).
- **Router vs Worker**. The Router dispatches and owns external communication. Workers execute individual tasks in isolated contexts and send back conclusions.
- **Worker vs subagent**. In the single-session designs that the article tested, the model decides whether to delegate work to a subagent. In the two-level design the Router does not execute work itself, and each Worker receives only messages from the Threads it subscribes to (§7.1, L182:C119252). A Worker can itself create subagents (§2.2, L182:C76569).
- **Request time vs decision time**. A request is one model call. A routing decision can span several calls, and a call can process several queued Triggers.
- **Design article vs prototype**. The article discusses architectural ideas and “is not an introduction to existing features of DeepSeek Harness” (L182:C56387). Parts of the design are implemented in the plugin dsh-superagent-prototype, which is “only a prototype for validating the technical approach, not an official DeepSeek product” (L182:C133097). The article also mentions an internal Super-agent instance, which it says is already running continuously (§9, L182:C131246). The team's internal Super-agent instance is “built on these ideas and on DeepSeek Harness” (§9, L182:C131246).

## Glossary terms

- **Super-agent**. An agent, with its system architecture, that is one continuous entity, keeps its context across sessions and works on several complex tasks at once without the tasks interfering with each other (L182:C59049).
- **Trigger**. A semi-structured environmental event, such as a review comment or a CI result.
- **Thread**. A stream of consecutive events on the same GitHub pull request, IM topic or email chain (§3.2, L182:C83543). Workers can subscribe to it.
- **Pass-through**. Direct routing of follow-up events to subscribed Workers.
- **Inline & Spill**. Put information likely to be needed soon in the context window. Keep content that exceeds the budget or is rarely used outside it, and leave a reference or summary in the window.
- **Chain of Recall**. Multi-hop context retrieval by following IDs embedded in recalled work objects.
- **Watchdog**. An independent control loop for infrastructure failures and stalled or drifting tasks.

## Quotes

- “The experiments use synthetic workloads and simplified environments, and parts of the setup could be more rigorous, so the results below are indicative only.” (§7, L182:C111531)
- “A decision can span several LLM requests, because the Router may reason over several steps or recall context through tool calls before it dispatches, so the time per decision can exceed the time per request.” (§7.2, L182:C121305)

## Open Questions

- What workload and task coupling justify sharding the Router, and how much continuity does sharding cost?
- How should separate agent instances collaborate across distinct permissions and context boundaries (§8.3, L182:C128806)?
- How can the system keep long-term memory once it has run for months or longer (§8.1, L182:C125645)?
- How can an agent use an endpoint's credentials without ever seeing them, while still recalling context from many different environments (§8.4, L182:C130555)?
- How can users intervene step by step on key details without losing the efficiency of autonomous background work (§8.2, L182:C127085)?
