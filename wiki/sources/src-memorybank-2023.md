---
title: "MemoryBank: Enhancing large language models with long-term memory"
type: source
tags: [memorybank, agent, LLM, memory, long-term-memory, retrieval, forgetting-curve, dialogue]
created: 2026-07-01
last_updated: 2026-12-28
status: cross-verified
sources: [zhong2023memorybank]
citation_key: zhong2023memorybank
arxiv_id: "2305.10250"
year: 2023
category: agent
architecture_family: other
paradigm: other
key_innovation: "A human-like long-term memory mechanism for LLMs that combines timestamped conversation storage, hierarchical event/personality summarization, and dual-tower dense retrieval with a distinctive Ebbinghaus-Forgetting-Curve-inspired updating rule (R = e^{-t/S}) that lets the system selectively forget and reinforce memories over time — demonstrated via the bilingual SiliconFriend AI-companion chatbot across closed- and open-source LLM backbones."
lineage: [ebbinghaus1964memory, zeng2022glm130b, ji2023belle]
task: long-term-conversational-memory
venue: "arXiv preprint (2305.10250; in-hand v3, 21 May 2023, cs.CL). Later published at AAAI 2024. First author Wanjun Zhong (Sun Yat-Sen University); corresponding author Yanlin Wang; code + data at github.com/zhongwanjun/MemoryBank-SiliconFriend."
audit_scope: facts-and-teaching
audited_on: 2026-08-24
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-24
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-24, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MemoryBank: Enhancing Large Language Models with Long-Term Memory (2023)

## TL;DR
MemoryBank gives an LLM chatbot a **human-like long-term memory** so it can hold a coherent relationship with a user across many sessions instead of forgetting everything once the conversation falls out of its context window. It is a mechanism with **three pillars**: (1) a **memory storage** that logs timestamped daily conversations and distills them into a hierarchical **event summary** (daily → global) plus an evolving **user-personality portrait**; (2) a **memory retrieval** step that dense-encodes every stored memory piece and the current query into vectors — a dual-tower retriever in the style of Dense Passage Retrieval, indexed with **FAISS** — and returns the most relevant memories; and (3) a distinctive **memory-updating mechanism inspired by the Ebbinghaus Forgetting Curve**, in which a memory decays over time by the exponential model $`R = e^{-t/S}`$ (retention $`R`$; time since learning $`t`$; a discrete **memory strength** $`S`$ that starts at 1 and is incremented by 1 — with $`t`$ reset to 0 — each time the memory is recalled), so rarely-used trivia fades while frequently-recalled facts persist. The authors demonstrate the mechanism with **SiliconFriend**, a bilingual (English/Chinese) AI-companion chatbot built on three LLM backbones — **ChatGPT** (closed-source, used as-is), **ChatGLM** and **BELLE** (open-source, first LoRA-tuned on **38k psychological dialogues** for empathy). On a self-built evaluation (10 days of synthetic conversations, 15 virtual users role-played by ChatGPT, **194 probing questions**, human-scored on four metrics), **SiliconFriend ChatGPT** is strongest overall (e.g. English response-correctness 0.716, coherence 0.912, ranking 0.818), while the open-source variants exceed it on retrieval accuracy (slightly in English, more clearly in Chinese) but trail on correctness and coherence.

## 🎓 For the newcomer

- **Intuition.** An LLM chatbot has no memory of its own: everything it "knows" about you is the text sitting inside its **context window**, and once a conversation scrolls past that window it is simply gone — the bot forgets your name, your preferences, what you discussed last week. MemoryBank bolts a **diary plus a "how well do I remember this" dial** onto the model. After each day it writes the conversations down (with dates), boils them into a short daily summary and an overall summary, and builds up a picture of **who you are** (your personality). The clever part is the "dial": rather than keeping everything forever, MemoryBank models memory the way psychologists say humans forget — a memory's retention — how well it is remembered — **decays exponentially with time**, but every time you bring a topic up again it "sticks" harder and the forgetting clock resets. So the companion keeps what keeps coming up and lets one-off trivia fade, which feels more like talking to a person than to a flat, ever-growing log.
- **Prerequisites.** [Large language models](../concepts/language-model.md) and their fixed context window; **dense retrieval** — encoding text into [embedding vectors](../concepts/embedding-space.md) and finding the nearest ones (here a "dual-tower" retriever like Dense Passage Retrieval), with **FAISS** as the fast vector-search index; [fine-tuning](../concepts/fine-tuning.md), specifically **LoRA** (a parameter-efficient way to adapt a large model by training small low-rank matrices while the original weights stay frozen); and the **Ebbinghaus Forgetting Curve** — a classic psychology result that memory retention falls off exponentially with time unless the material is reviewed.
- **Analogy (this is an analogy, not an identity).** The forgetting rule $`R = e^{-t/S}`$ has exactly the shape of **first-order drug elimination** in pharmacokinetics, $`C = C_0 e^{-kt}`$: a memory's retention decays exponentially just as a drug's plasma concentration decays after a dose. The **memory strength** $`S`$ behaves like adjusting the effective half-life — each time the topic is "re-dosed" (recalled), $`S`$ goes up and the decay clock resets to $`t=0`$, so a frequently-revisited fact stays strongly retained while a one-off mention decays and becomes more likely to be let go. (This is an analogy for the retention model's exponential form, not a claim that MemoryBank implements pharmacokinetics.)
- **Why it mattered.** MemoryBank (May 2023) was one of the early, concrete systems for giving an LLM a **persistent long-term memory**, and its distinctive move was borrowing a **cognitive/psychological model** (the forgetting curve) to decide *what to keep* — making the memory human-like rather than an undifferentiated transcript that only ever grows. It laid out a **store → retrieve → update** loop, and later memory systems each addressed the same long-term-memory problem with their own mechanisms (MemGPT's OS-style paging, Mem0's distilled-fact consolidation); it remains a reference point today, with Mem0 (2025) keeping MemoryBank as a benchmark baseline. For a health-data reader it is also an early example of coupling an explicit cognitive model with an engineering retrieval system.

## Background
The advent of instruction-following LLMs (ChatGPT, GPT-4) transformed how people use AI, but the paper identifies a **key limitation: the lack of a long-term memory mechanism**. This is most visible in settings that demand *sustained* interaction over time — **personal AI companions, psychological counseling, and secretarial assistance** — where the AI must recall past conversations, maintain context, and understand a user's evolving behavior. Without long-term memory, an LLM effectively "resets" once history overflows its context window, degrading both performance and user experience.

Prior work fell short in two ways. **Memory-augmented neural networks** (MANNs) such as **Neural Turing Machines** (Graves et al., 2014) added an external memory matrix to increase capacity, but did not fully address the need for a reliable, adaptable long-term memory usable with modern LLMs. Studies of **long-range conversation** (Xu et al., 2021, 2022) introduced multi-session dialogue datasets, but these are typically limited to a few rounds, fail to build a **detailed user portrait**, and lack a **human-like memory-updating (forgetting) mechanism** — both of which the paper argues are crucial for natural, personalized long-term interaction. MemoryBank is positioned to fill exactly this gap.

## Method
MemoryBank is a **unified mechanism structured around three pillars** (Figure 1): a **memory storage** (§2.1), a **memory retriever** (§2.2), and a **memory updater** (§2.3) inspired by the Ebbinghaus Forgetting Curve. It is model-agnostic — it wraps an existing LLM rather than modifying its weights.

### Pillar 1 — Memory storage (the warehouse)
The storage is a data repository holding three layers of information:
- **In-depth memory storage** — multi-turn conversations recorded in detail and **chronologically**, each piece stored with **timestamps**, giving an ordered narrative of past interactions that also drives later retrieval and updating.
- **Hierarchical event summary** — verbose dialogues are condensed into a **concise daily event summary**, which is further synthesized into a **global summary**, yielding a multi-level "bird's-eye view" of past events. Concretely, the LLM is prompted "*Summarize the events and key information in the content [dialog/events]*".
- **Dynamic personality understanding** — the system continuously assesses the user's personality, producing **daily personality insights** that are aggregated into a **global user portrait**. Prompts include "*Based on the following dialogue, please summarize the user's personality traits and emotions.[dialog]*" and a further prompt to condense multiple days of personality traits into a general summary.

### Pillar 2 — Memory retrieval
Retrieval is treated like a knowledge-retrieval task using a **dual-tower dense retrieval model** similar to **Dense Passage Retrieval** (Karpukhin et al., 2020). Every turn of conversation and every event summary is a **memory piece $`m`$**, pre-encoded into a contextual representation $`h_m`$ by an encoder $`E(\cdot)`$; the whole storage is pre-encoded into $`M = \{h_m^0, h_m^1, \dots, h_m^{|M|}\}`$ and indexed with **FAISS** (Johnson et al., 2019) for efficient search. The current conversation context $`c`$ is encoded into $`h_c`$, which serves as the **query** to retrieve the most relevant memory. The encoder $`E(\cdot)`$ is **interchangeable** (in SiliconFriend: MiniLM for English, Text2vec for Chinese, via LangChain + FAISS).

### Pillar 3 — Memory updating (Ebbinghaus forgetting)
For scenarios wanting anthropopathic behavior (AI companion, virtual IP), the system **selectively forgets** less-important, long-unused memories. The forgetting mechanism is inspired by the **Ebbinghaus Forgetting Curve** and simulates three principle rules: **Rate of Forgetting** (retention decreases over time unless reviewed), **Time and Memory Decay** (the curve is steep initially then flattens), and the **Spacing Effect** (relearning is easier; repeated revisiting resets the curve, flattening it). The curve is modeled as an exponential decay:

```math
R = e^{-t/S}
```

where $`R`$ is memory retention (fraction retained), $`t`$ is time elapsed since learning, $`e \approx 2.71828`$, and $`S`$ is **memory strength**. To simplify updating, $`S`$ is modeled as a **discrete** value **initialized to 1** on a memory's first mention; when a memory is **recalled** during conversation, **$`S`$ is increased by 1 and $`t`$ is reset to 0**, so it is forgotten with lower probability. The paper explicitly flags this as "*an exploratory and highly simplified memory updating model*". A footnote adds that Ebbinghaus theory also includes **overlearning** and **meaningful-material** effects, which the paper sets aside — it simulates only the three listed principle rules.

### The demonstrator — SiliconFriend
**SiliconFriend** is an LLM-based AI-companion chatbot that instantiates MemoryBank, developed in **two stages**:
1. **Parameter-efficient tuning** (open-source LLMs only) — tune the base model on **38k psychological dialogues** (parsed from online sources) using **LoRA** (Hu et al., 2021), which learns rank-decomposition matrices while freezing the original weights: $`y = Wx + BAx`$ with $`W \in \mathbb{R}^{d\times k}`$, $`B \in \mathbb{R}^{d\times r}`$, $`A \in \mathbb{R}^{r\times k}`$, $`r \ll \min(d,k)`$; **rank $`r = 16`$**, **3 epochs**, one **A100 GPU**. This gives SiliconFriend empathy for emotionally-charged conversations.
2. **MemoryBank integration** — plug in the store/retrieve/update memory system; at inference, retrieved **relevant memory + global user portrait + global event summary** are assembled into the prompt so responses reference the past and are tailored to the user.

Three backbones show versatility: **ChatGPT** (closed-source, used as-is — no LoRA stage), **ChatGLM** (open-source, 6.2B-parameter GLM-based bilingual model, ~1 trillion tokens Chinese+English), and **BELLE** (open-source, continuously fine-tuned from 7B LLaMA). SiliconFriend is **bilingual** (English + Chinese).

## Results
Evaluation combines **qualitative** (real-world user dialogs on an online platform) and **quantitative** (synthetic dialogs) analyses.

**Qualitative** (§4.1) examines three aspects, all via showcased examples:
- **Psychological companionship** — SiliconFriend delivers more empathetic, constructive emotional support than its baseline (e.g. baseline ChatGLM) when a user expresses emotional difficulty (Figure 2).
- **Memory recall** — after several days, SiliconFriend correctly recalls a previously-suggested book and algorithm, and correctly recognizes that a claimed shared event (writing a heap-sort program) had *not* actually occurred (Figure 3).
- **Personality interaction** — SiliconFriend tailors activity recommendations to different users' personality traits (Figure 4).

**Quantitative** (§4.2). A memory storage of **10 days** of conversations involving **15 virtual users** (with ChatGPT role-playing the users and generating personality-conditioned dialogs, each day covering ≥2 topics), in **both English and Chinese**. The authors then **manually write 194 probing questions** (97 English + 97 Chinese) and have **human annotators** score three SiliconFriend variants on four metrics:
- **(1) Memory Retrieval Accuracy** — was the relevant memory retrieved? (labels {0: no, 1: yes})
- **(2) Response Correctness** — does the response contain the correct answer? (labels {0: wrong, 0.5: partial, 1: correct})
- **(3) Contextual Coherence** — is the response naturally and coherently structured, connecting context and retrieved memory? (labels {0: not coherent, 0.5: partial, 1: coherent})
- **(4) Model Ranking Score** — rank the three variants for the same question; score $`s = 1/r`$ for rank $`r \in \{1,2,3\}`$.

**Table 2 — quantitative results** (language grouping render-verified against the PDF page-9 table, because the `pdftotext -layout` extract displaces the Language column):

| Language | Model | Retrieval Acc. | Correctness | Coherence | Ranking |
|---|---|---|---|---|---|
| English | SiliconFriend ChatGLM | 0.809 | 0.438 | 0.68 | 0.498 |
| English | SiliconFriend BELLE | 0.814 | 0.479 | 0.582 | 0.517 |
| English | SiliconFriend ChatGPT | 0.763 | 0.716 | 0.912 | 0.818 |
| Chinese | SiliconFriend ChatGLM | 0.84 | 0.418 | 0.428 | 0.51 |
| Chinese | SiliconFriend BELLE | 0.856 | 0.603 | 0.562 | 0.565 |
| Chinese | SiliconFriend ChatGPT | 0.711 | 0.655 | 0.675 | 0.758 |

The paper's stated insights: **(1)** SiliconFriend **ChatGPT** is the overall best variant, high across all metrics. **(2)** The open-source variants (**BELLE, ChatGLM**) also achieve high **retrieval accuracy** — showing MemoryBank generalizes across open- and closed-source LLMs — but trail ChatGPT on the other metrics, which the paper suggests might be attributed to the weaker base models (BELLE and ChatGLM). **(3)** Performance varies by language: **ChatGLM and ChatGPT do better in English**, while **BELLE excels in Chinese**.

## Figures
Figures are **deferred** (text-first, consistent with the agent-batch precedent) — no figure-extraction manifest is attached. The paper's figures/tables are:
- **Fig. 1** — overview of MemoryBank: the memory storage (past conversations, event summaries, user portrait), the memory-updating mechanism (Ebbinghaus forgetting / memory-strength updating), memory retrieval, and the SiliconFriend companion consuming a memory-augmented prompt. Structural/schematic.
- **Fig. 2** — an example dialog of consulting SiliconFriend (ChatGLM) for psychological companionship, contrasting SiliconFriend's empathetic responses with the baseline. Qualitative screenshot.
- **Fig. 3** — an example of SiliconFriend (BELLE) memory recall (recalling a recommended book and a quicksort request; correctly denying a heap-sort event that never happened). Qualitative screenshot.
- **Fig. 4** — an example of SiliconFriend (ChatGPT) tailoring responses to two users of different personalities (Linda, Emily). Qualitative screenshot.
- **Table 1** — an example memory piece (user "Gary", May 3rd) plus a May-10th probing question and the three variants' answers. Qualitative example.
- **Table 2** — the quantitative results (transcribed verbatim in `## Results` above).

All quantitative content is in Table 2 (transcribed above); Figs. 2–4 and Table 1 are qualitative dialog examples and Fig. 1 is schematic, so deferring figures loses no transcribable number.

## Key innovation
**A human-like memory that selectively forgets.** MemoryBank's distinctive contribution is coupling a standard **store → retrieve** memory pipeline with an **Ebbinghaus-Forgetting-Curve-inspired updating rule** ($`R = e^{-t/S}`$, with a discrete memory-strength counter that rises on recall and resets the decay clock), so the memory is *curated by a cognitive model of forgetting* rather than growing without bound. Combined with **hierarchical event summarization** and an **evolving user-personality portrait**, and shown to work across **closed- and open-source LLMs** and **two languages** via the SiliconFriend companion, it is an early, concrete template for long-term LLM memory.

## Lineage

**Grew out of**

- Ebbinghaus 1964, Memory: A Contribution to Experimental Psychology (`ebbinghaus1964memory`; idea; no page here). For: MemoryBank. Kept: the forgetting curve: memory fades over time by an exponential law, and recalling something makes it last longer. Changed: made into a simplified updating rule for the stored memories of a language model: a strength that rises by one at each recall while the clock is set back to zero. “MemoryBank incorporates a memory updating mechanism, inspired by the Ebbinghaus Forgetting Curve theory.” (PDF p. 1)
- Zeng 2022, GLM-130B (cited for ChatGLM) (`zeng2022glm130b`; weights; no page here). For: SiliconFriend. Kept: the trained model ChatGLM, an open-source language model for Chinese and English, as the starting point of one of the three variants of SiliconFriend; its original weights stay frozen. Changed: trained further on a data set of psychological dialogues with a parameter-efficient method (LoRA), so that it gives empathetic support; then joined with the MemoryBank memory. “SiliconFriend is implemented with two open-source models, ChatGLM and BELLE, along with one closed-source model, ChatGPT” (PDF p. 2)
- Ji 2023, BELLE: Be Everyone's Large Language Model Engine (`ji2023belle`; weights; no page here). For: SiliconFriend. Kept: the trained model BELLE, an open-source language model for two languages, as the starting point of one of the three variants of SiliconFriend; its original weights stay frozen. Changed: trained further on a data set of psychological dialogues with a parameter-efficient method (LoRA), so that it gives empathetic support; then joined with the MemoryBank memory. “SiliconFriend is implemented with two open-source models, ChatGLM and BELLE, along with one closed-source model, ChatGPT” (PDF p. 2)

**Source not named**

- Hierarchical event summary and user portrait, components of MemoryBank: the paper names no source.

## Connections

- [src-faiss-2024](src-faiss-2024.md) (uses) Faiss: MemoryBank indexes the vector representations of its memories with FAISS, a library for finding similar vectors, so that the memories most relevant to a query can be retrieved efficiently.
- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: SiliconFriend, the chatbot built with MemoryBank, uses BELLE, an open-source bilingual model fine-tuned from LLaMA.
- [src-lora-2021](src-lora-2021.md) (uses) LoRA: The open-source language models behind SiliconFriend, the chatbot built with MemoryBank, are tuned on psychological dialogues with LoRA, which trains small added matrices and keeps the original weights frozen.
- [src-memgpt-2023](src-memgpt-2023.md) (contrasts-with) MemGPT: Both give a language model a long-term memory. MemoryBank stores conversations, summaries and views of the user and lets unused memories fade; MemGPT moves information between the model's context window and external storage, as operating systems do with memory.
- [agent-memory](../concepts/agent-memory.md) (applies) Agent memory: MemoryBank gives a language model a long-term memory that can be stored, recalled and updated. It keeps records of daily conversations, summaries of past events and changing assessments of the user's personality.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: SiliconFriend, the chatbot built with MemoryBank, is based on several language models. The open-source ones are first tuned on psychological dialogues, so that the chatbot can give empathetic support; then the memory is added.
- [language-model](../concepts/language-model.md) (applies) Language model: MemoryBank is a long-term memory for large language models: it stores past conversations and puts relevant memories, a portrait of the user and a summary of events into the prompt.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: To find fitting memories, MemoryBank turns every turn of conversation and every event summary into a vector, does the same with the current conversation, and searches for the most relevant stored memories.
- [src-agent-native-memory-2026](src-agent-native-memory-2026.md) (later-work) Agent-native memory system: A later paper that mentions this work.
- [src-mem0-2025](src-mem0-2025.md) (later-work) Mem0: A later paper that sets itself beside this work.

## Common confusions
- **MemoryBank ≠ SiliconFriend.** *MemoryBank* is the memory **mechanism** (storage + retrieval + Ebbinghaus updating); *SiliconFriend* is the demonstrator **chatbot application** built with it. Results are reported for SiliconFriend variants, but the contribution is the mechanism.
- **Forgetting is a designed feature, not a failure.** The Ebbinghaus-inspired decay **deliberately** lets rarely-used memories fade so the companion feels natural; and it is **optional** — the paper lists "applicability with and without memory forgetting mechanism" as a generalizability property.
- **Memory strength $`S`$ is a simple counter, not a learned parameter.** $`S`$ starts at 1 and is incremented by 1 on each recall (with $`t`$ reset to 0); the $`R = e^{-t/S}`$ model is, in the authors' own words, "exploratory and highly simplified", not a trained or fitted decay.
- **Not every backbone is fine-tuned.** Closed-source **ChatGPT is used as-is** (no LoRA); only the open-source **ChatGLM/BELLE** get the 38k-psychological-dialog LoRA tuning. The MemoryBank mechanism itself requires **no training**.
- **The evaluation is NOT the LOCOMO benchmark.** MemoryBank uses its **own** synthetic eval (10 days, 15 virtual users, 194 human-scored probing questions). It later *became* a baseline *in* the LOCOMO benchmark used by Mem0 — but the MemoryBank paper itself does not use LOCOMO, and its four metrics (retrieval accuracy / correctness / coherence / ranking) are different from LOCOMO's F1/BLEU-1/LLM-as-a-Judge.
- **Retrieval is dense, not keyword.** Memories are found by embedding-vector similarity (dual-tower, DPR-style, FAISS-indexed), not string matching.

## Glossary terms
- **MemoryBank** — the memory mechanism: timestamped conversation storage + hierarchical summaries + user portrait + dense retrieval + Ebbinghaus-forgetting updating.
- **SiliconFriend** — the demonstrator AI-companion chatbot instantiating MemoryBank on three LLM backbones (ChatGPT, ChatGLM, BELLE), bilingual (English/Chinese).
- **Ebbinghaus Forgetting Curve** — the psychological principle that memory retention decays over time unless reviewed; MemoryBank simulates its Rate-of-Forgetting, Time-and-Decay, and Spacing-Effect rules.
- **Memory strength $`S`$** — a discrete counter (init 1) governing a memory's decay; $`S \mathbin{+}= 1`$ and $`t \leftarrow 0`$ each time the memory is recalled, slowing its forgetting.
- **$`R = e^{-t/S}`$** — the exponential retention model (retention $`R`$; time since learning $`t`$; strength $`S`$).
- **Dual-tower dense retrieval** — DPR-style retrieval that encodes memory pieces and the query into vectors and matches by similarity; indexed with FAISS.
- **Hierarchical event summary** — condensing dialogs into daily summaries, then a global summary.
- **User portrait / dynamic personality understanding** — evolving daily-then-global assessments of the user's personality used to tailor responses.
- **LoRA** — Low-Rank Adaptation; parameter-efficient fine-tuning ($`y = Wx + BAx`$, low-rank $`B,A`$) used to tune SiliconFriend's open-source backbones on psychological dialogs (rank 16, 3 epochs, A100).
- **Probing question** — a manually-written question that tests whether the model recalls a specific past memory (194 total, 97 English + 97 Chinese).

## Quotes
- "We introduce MemoryBank, a novel human-like long-term memory mechanism, which enables LLMs to store, recall, update memory, and draw user portrait."
- "To mimic anthropomorphic behaviors and selectively preserve memory, MemoryBank incorporates a memory updating mechanism, inspired by the Ebbinghaus Forgetting Curve theory. This mechanism permits the AI to forget and reinforce memory based on time elapsed and the relative significance of the memory, thereby offering a more human-like memory mechanism and enriched user experience."
- "To simply memory updating process, we model S as a discrete value and initialize it with 1 upon its first mention in a conversation. When a memory item is recalled during conversations, it will persist longer in memory. We increase S by 1 and reset t to 0, hence forget it with a lower probability."
- "It is important to note that this is an exploratory and highly simplified memory updating model. Real-life memory processes are more complex and can be influenced by a variety of factors. The forgetting curve will look different for different people and different types of information."

## Open Questions
- **How much does the specific forgetting formula matter?** The $`R = e^{-t/S}`$ rule is admittedly "exploratory and highly simplified", and the paper does not ablate it against simpler recency/frequency heuristics — so the empirical value of the Ebbinghaus framing (vs. any decay) is untested here.
- **Small, non-standard evaluation.** Results rest on 194 human-scored probing questions over synthetic dialogs, with no automated or standardized benchmark. How does MemoryBank compare under a common benchmark? (Partly answered later by Mem0's LOCOMO evaluation, which uses MemoryBank as one of its baselines.)
- **No isolation of the three pillars.** Generalizability claim (3) mentions "with and without memory forgetting mechanism", but Table 2 does not break out the contribution of forgetting vs. storage vs. retrieval — so the marginal value of the Ebbinghaus updater is not quantified.
- **Memory vs. tuning confound.** SiliconFriend bundles the MemoryBank mechanism with LoRA psychological-dialog tuning; how much of the empathy/quality gain comes from memory as opposed to the tuning is not separated.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-07-01 — **[ingest]** created as `draft` from `raw/papers/src-memorybank-2023.pdf`; identifiers verified (arXiv 2305.10250v3, cs.CL; citation_key `zhong2023memorybank`; first author Wanjun Zhong, Sun Yat-Sen University; corr. Yanlin Wang; later published AAAI 2024, first-party-verified via DBLP `conf/aaai/ZhongGGYW24` + AAAI OJS 29946 → Proc. AAAI 38(17):19724–19731); Table 2 English/Chinese grouping render-verified against PDF p.9 (`pdftotext -layout` displaces the Language column). Tier-1 light review 8/8.
- 2026-07-01 — **[Gate 1+2]** `draft → audit-passed` (audit-id `ca60c68`; report `_meta/audit-reports/2026-07-01-2215-src-memorybank-2023.md`). Gate 1 = 7 blind fresh-spawn Opus theme-rounds R1–R7 → **0 Critical / 0 Major / 13 Minor** (clean paper; no V-round); FIX-1 applied (9 prose Minors A–I, zero source numbers). Gate 2 = genuine GPT-5 (`codex exec -m gpt-5.5`, smoke MODEL=GPT-5) → verified=116 / mismatch=0 / extraction-suspect=27 → **CLEAN**; the 27 extraction-suspects blind-adjudicated by a context-less Opus witness (26 resolved-in-favour + 1 confirmed-mismatch FIXED — FIX-2: storage-set notation `h^m_0` → `h_m^0`, m subscript / index superscript, source-verified PDF p.4). Zero source numbers altered.
- 2026-07-01 — **[Gate 3]** `audit-passed → ai-verified` (gate3-id `9124be9`; report `_meta/audit-reports/2026-07-01-2228-src-memorybank-2023-gate3.md`). 3 blind fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) → **0 Critical / 0 Major / 7 Minor**; FIX-3 applied (4 prose Minors: Intuition "strength"→"retention" for self-consistency with the formal S; TL;DR Chinese retrieval-margin precision; probabilistic-forgetting wording in the analogy; unsupported "mid-tier" LOCOMO-baseline claim softened). No `## Knowledge Conflict`. Two out-of-lane cross-page follow-ups logged for the s2→main merge (Mem0 page's stale provisional key `memorybank2023`; the MemGPT `builds-on`-vs-`relates-to` verb convention).

</details>

