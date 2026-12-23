---
title: "Lineage of language-model agents: which works say that they build on which"
type: lineage
tags: [agent, LLM, reasoning, tool-use, memory, prompting, NLP]
created: 2026-12-23
last_updated: 2026-12-23
status: cross-verified
sources: [wei2022chain, wang2023selfconsistency, yao2023tree, hao2023rap, huang2022zeroshot, yao2023react, zhou2024lats, shinn2023reflexion, schick2023toolformer, patil2023gorilla, wang2025toolgen, zeng2026omicos, park2023generative, packer2023memgpt, chhikara2025mem0, patel2025engram, patel2025engramr, shao2024storm, jiang2024costorm]
root_family: other
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Lineage of language-model agents: which works say that they build on which

> **Status: `cross-verified`.** A `lineage` page synthesised from the nineteen source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

This page takes nineteen works on reasoning, tools, memory and agents built around language models, and asks one narrow question: which of them say, in their own words, that they build on which earlier work?

- **Six arrows can be drawn.** Four of them join two of the nineteen works: Tree of Thoughts to chain-of-thought prompting, LATS to Tree of Thoughts, Co-STORM to STORM, and ENGRAM-R to ENGRAM. The other two lead to works outside the nineteen.
- **Many links are of another kind.** One work uses another as a part, compares itself with it, or shares a goal with it. ReAct is an example: Reflexion and LATS both use it, but the words quoted from them do not say that their own idea came from it.
- **The tree is not exhaustive.** It covers nineteen works, and it leaves out links that the quoted words do not clearly support. A missing arrow does not mean that two works are unrelated.

## 🎓 For the newcomer

- **Intuition.** Papers on this topic mention each other all the time. A mention can mean very different things: "we use this", "we did better than this", "others also work on this", or "our idea comes from this". Only the last one is drawn as an arrow here.
- **Prerequisites.** A [language model](../concepts/language-model.md) continues a text. Its input text is the **prompt** ([prompting](../concepts/prompting.md)). A prompt with a few worked examples is a [few-shot](../concepts/few-shot.md) prompt. The model's **weights** are the numbers set by training. A model is **frozen** when these numbers are left as they are, and it is **fine-tuned** when it is trained further ([fine-tuning](../concepts/fine-tuning.md)). An **agent** is, on this page, a system built around a language model that works through a task in several steps and may act on something outside the model, such as a search engine. A **tool** is a program outside the model that the model can call. *(The explanations of agent and tool are this page's working definitions.)*
- **Analogy** *(an illustration, not an identity)*. Think of the methods section of a cohort study. "We measured diet with the questionnaire of X" names an instrument. "We compared our estimate with that of Y" names a comparator. "Our design extends the design of Z" names a predecessor. All three are citations, but only the third says where the design came from. The analogy breaks in one place: a methods section is expected to name its instruments, while a paper need not say in clear words where an idea came from. If it says nothing, that is only weak evidence that there was no such source.
- **Why it matters.** An arrow tells you where the authors say an idea came from. It does not tell you that the later work is better, or how much the borrowed idea contributed.

## The nineteen works in one line each

*The five groups are this page's reading.*

| Group | Work | What it does |
|---|---|---|
| Reasoning | [Chain-of-thought prompting](../sources/src-cot-2022.md) (2022) | puts worked examples with written-out steps into the prompt, so that the model writes steps before its answer |
| Reasoning | [Self-consistency](../sources/src-self-consistency-2022.md) (2023) | samples many chains of steps for one question and takes the most frequent final answer |
| Reasoning | [Tree of Thoughts](../sources/src-tot-2023.md) (2023) | searches through a tree of partial solutions; the model itself judges how promising each one is |
| Reasoning | [RAP](../sources/src-rap-2023.md) (2023) | lets one model propose steps and also predict the situation after each step, and plans with a tree search |
| Acting | [Zero-shot planners](../sources/src-zero-shot-planners-2022.md) (2022) | turns a task such as "make breakfast" into a list of actions for a simulated household |
| Acting | [ReAct](../sources/src-react-2022.md) (2023) | lets the model write thoughts and actions in one stream and read what each action returns |
| Acting | [LATS](../sources/src-lats-2023.md) (2024) | runs a tree search over reasoning and actions; where the task gives feedback, each new state is scored after it |
| Acting | [Reflexion](../sources/src-reflexion-2023.md) (2023) | after a failed attempt, writes down what went wrong and reads this note at the next attempt |
| Tools | [Toolformer](../sources/src-toolformer-2023.md) (2023) | fine-tunes a model on calls to five tools that it proposed and filtered itself |
| Tools | [Gorilla](../sources/src-gorilla-2023.md) (2023) | fine-tunes a model to write correct calls to programming interfaces for machine-learning models |
| Tools | [ToolGen](../sources/src-toolgen-2024.md) (2025) | gives each of about 47,000 programming interfaces a token of its own, so that choosing a tool means writing its token |
| Tools | [OmicOS](../sources/src-omicos-2026.md) (2026) | gives an agent a bounded set of checked methods for omics data |
| Memory | [Generative Agents](../sources/src-generative-agents-2023.md) (2023) | gives simulated characters a diary, reflection on it, and plans |
| Memory | [MemGPT](../sources/src-memgpt-2023.md) (2023) | lets the model move text between its limited input window and an outside store |
| Memory | [Mem0](../sources/src-mem0-2025.md) (2025) | keeps short facts from a conversation, which the model adds, updates or deletes |
| Memory | [ENGRAM](../sources/src-engram-2025.md) (2025) | sorts what is said into three stores and searches them in a simple way |
| Memory | [ENGRAM-R](../sources/src-engram-r-2025.md) (2025) | rewrites the memories that were found as short cards, which the answer must cite |
| Research and writing | [STORM](../sources/src-storm-2024.md) (2024) | researches a topic through simulated interviews, then drafts an outline and an article with citations |
| Research and writing | [Co-STORM](../sources/src-co-storm-2024.md) (2024) | lets several simulated experts and a moderator discuss a topic while the user listens or joins in |

Years are those given on the source pages. Self-consistency, ReAct, LATS and ToolGen appeared as preprints one year before the year shown.

Three of the nineteen works are models that were fine-tuned: Toolformer, Gorilla and ToolGen. ReAct works mainly with a frozen model, and its paper also reports experiments with fine-tuning. The other fifteen steer existing models through prompts and the software around them.

Most of these methods are explained, with what their tests show, in [llm-reasoning](../concepts/llm-reasoning.md), [tool-use](../concepts/tool-use.md) and [agent-memory](../concepts/agent-memory.md). This page only asks about descent.

## How to read the tree

An arrow runs **from the later work to the earlier work it builds on**. It is drawn only where a source page gives the paper's own words, and those words say clearly that the new work, or an idea in it, extends, generalizes, builds on or was inspired by one named earlier work. "Following" a work counts only where it tells where a design came from, not where a form or a set-up is adopted.

No arrow is drawn for these cases:

- the paper uses the earlier work as a part, a tool or a set-up;
- the paper compares itself with the earlier work;
- the paper credits a group of works together, or a general type of method;
- the source page describes the link, but gives no clear sentence from the paper.

Several source pages list works under "builds on" that have no arrow here. This means only that the words quoted there do not clearly meet the rule above. It is not a finding that the source page is wrong.

## The tree

```mermaid
graph BT
  ToT["Tree of Thoughts (2023)"] --> CoT["Chain-of-thought prompting (2022)"]
  LATS["LATS (2024)"] --> ToT
  Reflexion["Reflexion (2023)"] --> ICPI["In-context policy iteration (Brooks et al., 2022)"]
  CoSTORM["Co-STORM (2024)"] --> STORM["STORM (2024)"]
  CoSTORM --> Qu["Utterance intents (Qu et al., 2019)"]
  ENGRAMR["ENGRAM-R (2025)"] --> ENGRAM["ENGRAM (2025)"]
  SC["Self-consistency (2023)"]
  RAP["RAP (2023)"]
  ZSP["Zero-shot planners (2022)"]
  ReAct["ReAct (2023)"]
  Toolformer["Toolformer (2023)"]
  Gorilla["Gorilla (2023)"]
  ToolGen["ToolGen (2025)"]
  OmicOS["OmicOS (2026)"]
  GA["Generative Agents (2023)"]
  MemGPT["MemGPT (2023)"]
  Mem0["Mem0 (2025)"]
```

The works of Brooks et al. and Qu et al. are not among the nineteen. They appear because an arrow ends there, and this page has not looked for their own ancestors.

## The six arrows and their sentences

| From (later work) | To (earlier work) | What is credited | The paper's words, as the source page gives them |
|---|---|---|---|
| [Tree of Thoughts](../sources/src-tot-2023.md) | [Chain-of-thought prompting](../sources/src-cot-2022.md) | The approach as a whole | "'Tree of Thoughts' (ToT), which generalizes over the popular 'Chain of Thought' approach to prompting language models" (Abstract) |
| [LATS](../sources/src-lats-2023.md) | [Tree of Thoughts](../sources/src-tot-2023.md) | How partial solutions are scored | "Inspired by ToT, we repurpose pθ into a value function" (§4.2) |
| [Reflexion](../sources/src-reflexion-2023.md) | Brooks et al. (2022) | The memory component | "This adaption was inspired by Brooks et al. [3], who suggest a policy iteration approach using in-context learning." (§3.1) |
| [Co-STORM](../sources/src-co-storm-2024.md) | [STORM](../sources/src-storm-2024.md) | The design of the simulated experts | "Following STORM (Shao et al., 2024), which uses perspective-guided question asking to improve the question diversity and quality, Co-STORM personalizes simulated experts with different expertise to represent different perspectives." (§3.4) |
| [Co-STORM](../sources/src-co-storm-2024.md) | Qu et al. (2019) | The label for the purpose of each turn | "Inspired by the utterance intent taxonomy for information-seeking conversations proposed by Qu et al. (2019), we associate each agent utterance $`u_i`$ with an agent intent type $`a_i`$" (§3.1) |
| [ENGRAM-R](../sources/src-engram-r-2025.md) | [ENGRAM](../sources/src-engram-2025.md) | The memory system as a whole | "We extend the ENGRAM memory architecture [16] into a full efficiency layer for LRMs" (§3; LRMs are large reasoning models, explained below) |

### From a chain to a tree to a tree with feedback

LATS, Tree of Thoughts and chain-of-thought prompting form the only path of two arrows on this page.

- **Tree of Thoughts to chain-of-thought prompting.** Chain-of-thought prompting writes one chain of steps. Tree of Thoughts treats a problem as a tree of partial solutions. The model proposes next steps and judges them, and a search rule decides where to go on. In its source page's words, a chain is "a ToT branch with no exploration".
- **LATS to Tree of Thoughts.** In the quoted sentence, pθ is the language model, and a value function is a score of how promising a state is. LATS takes over the idea that the model itself gives this score. The paper states the difference too: "Our key distinction from ToT is that we obtain this value after obtaining the environmental feedback". Environmental feedback is what comes back from outside the model, for example the result of an action.

### Reflexion and in-context policy iteration

A *policy* says what action to take in a given state. *In-context learning* means that a model picks up a task from the text in its prompt, while its weights stay as they are ([in-context-learning](../concepts/in-context-learning.md)). The arrow concerns one component. Reflexion gives the agent a memory that supplies additional context, and the paper says that this adaptation was inspired by Brooks et al. In Reflexion, the memory holds the agent's written notes on its earlier failures. The model's weights are not changed.

### Co-STORM: two credits in one paper

- **To STORM.** STORM asks questions from several perspectives. Co-STORM gives the perspectives to simulated experts. The word "expert" changes its meaning on the way: in STORM the expert answers questions that a simulated writer asks from a given perspective, while in Co-STORM each expert has a perspective and both asks and answers. In both systems the experts are prompted language models, not people.
- **To Qu et al.** Co-STORM labels each turn of an agent with its purpose, for example a new question or a possible answer. The paper names the taxonomy of Qu et al. as its inspiration. It does not state that its own four labels are taken from there.

### ENGRAM-R and ENGRAM

LRM stands for *large reasoning model*, a language model that writes long chains of steps or tries several solutions before it answers. ENGRAM-R leaves the storage and the search of ENGRAM unchanged. It changes the form in which the memories that were found reach the model, and requires the answer to cite them. Both papers are by the same authors.

*This page's reading:* the six credits differ in size. Two concern the later work as a whole (Tree of Thoughts and ENGRAM-R). Four concern one part of it: a score, a memory component, the design of the experts, a labelling scheme.

## Links left out of the works above

The five works with an outgoing arrow have other close links that are not arrows. Where a reason is not attributed to a source page, it is this page's reading.

- **Tree of Thoughts.** Its page also lists self-consistency under "builds on". The words it gives for this do not credit an idea. Self-consistency is a baseline. The paper says that four methods, self-consistency and chain-of-thought prompting among them, "can be seen as" special cases of Tree of Thoughts, which describes the new method and names no source. One of the ways of judging is called "similar in spirit" to a step-wise form of self-consistency, and a likeness is weaker than a credit.
- **LATS.** "We follow the ReAct instantiation" (§4.1) says that LATS adopts ReAct's form of thoughts and actions. Self-consistency supplies one term of the score: "an additional heuristic based on self-consistency (Wang et al., 2022)" (§4.2). It is used as a part. For the self-reflection, the paper credits two works together, Reflexion and Self-Refine. The tree search itself is adapted from Monte Carlo Tree Search, a search algorithm that grows a decision tree step by step and weighs trying new branches against following good ones. What is adapted is the algorithm. The paper says that this step was "inspired by its success in model-based reinforcement learning (Silver et al., 2017)". The citation there is for the success of the algorithm, not for the work that LATS starts from.
- **Reflexion.** "We explore various Actor models, including Chain of Thought [26] and ReAct [30]." (§3.1) The Actor is the part that acts. Both works are exchangeable parts here.
- **Co-STORM.** The paper also uses STORM as a baseline, takes over its way of writing the final report in the automatic evaluation, and applies the same filter to search results. These are uses and not further credits.
- **ENGRAM-R.** Its page describes chain-of-thought prompting and self-consistency as methods whose cost the paper wants to lower, not as ancestors.

## Why fourteen works have no outgoing arrow

Where a reason below is not attributed to a source page, it is this page's reading.

**Reasoning**

- **Chain-of-thought prompting.** The paper describes its method as "a simple method motivated by two ideas". The page shows that these are two types of approach, written-out reasons and few-shot prompting, and not two named works. The paper also says that "our work generalizes such domain-specific primitives to natural language". The object there is again a type of approach, the running of small programs step by step.
- **Self-consistency.** This is the closest case on this page. The paper writes: "We propose a new decoding strategy, self-consistency, to replace the naive greedy decoding used in chain-of-thought prompting." (Abstract) *Greedy decoding* means that the model always takes the most probable next token, a token being a small piece of text. The source page calls chain-of-thought prompting the "direct parent". This page reads the sentence more narrowly: it names the step that is replaced. The rest of chain-of-thought prompting, its prompts with worked examples, stays in the method as a part. The paper's title says that self-consistency "improves" chain-of-thought reasoning, which states what the method does to the other one. A reader who takes title and sentence together as a claim of descent would draw a seventh arrow here.
- **RAP.** Its page lists chain-of-thought prompting and self-consistency as works that it builds on, but quotes no sentence of the paper that says so. The paper describes its planning as "based on Monte Carlo Tree Search", an algorithm. Tree of Thoughts is named as concurrent work.

**Acting**

- **ReAct.** Its page calls Inner Monologue (Huang et al., 2022b) the closest prior closed-loop system, that is, a system in which what happens in the environment is fed back to the model. It gives these words of the paper: "which ReAct builds on". The quoted words do not name the work, and the page does not give the full sentence, so no arrow is drawn. Inner Monologue is a different paper from the zero-shot planners, which the same page cites as Huang et al., 2022a. The page also lists chain-of-thought prompting, self-consistency and the zero-shot planners under "builds on", without a sentence of the paper that says so.
- **Zero-shot planners.** The page finds that the paper uses GPT-3 and other models as frozen tools. The sentence "We adopt the same approach to query LLMs" (§3.1) concerns how the model is prompted.

**Tools**

- **Toolformer.** Its page lists GPT-3 under "builds on" and says that the paper reuses the idea of letting a large model generate data sets from examples in the prompt. It does not quote the paper's sentence. It also lists the model that was fine-tuned, a line of works on making data sets with language models, and TALM, "perhaps the most closely related" prior work.
- **Gorilla.** The page finds two places where the paper cites Toolformer. Both name it together with other works, and the paper describes its own aim as being "in contrast". LLaMA is the model that is fine-tuned, which makes it a part.
- **ToolGen.** Its page lists Toolformer, Gorilla and ToolkenGPT (Hao et al., 2023) under "builds on" and calls ToolkenGPT the closest prior work. It explains these links in its own words and quotes no sentence of the paper for them.
- **OmicOS.** Its page lists ReAct as a work that it builds on, because the running loop of OmicOS has the same pattern of reasoning, acting and observing. The words quoted from the paper, "coupling reasoning with action selection, tool use, environment interaction and iterative correction", describe agents in general and name no work.

**Memory**

- **Generative Agents.** The page quotes two sentences that come close. "Extending prior work [80], these social behaviors are emergent rather than pre-programmed" (p. 6) cites one work, Social Simulacra, but speaks of the behaviours seen in the simulation. "This paper extends these ideas to craft an agent architecture" (p. 4) follows a sentence on two approaches together. The source page leaves open whether the first sentence is a credit. This page does not decide it either and draws no arrow.
- **MemGPT.** The paper writes: "The design of the external memory of MemGPT builds upon much prior work augmenting LLMs with relevant inputs from external retrievers", followed by six references (§4). This credits a line of work together. A second sentence, "MemGPT builds upon these improvements in context length", again names no single work. Another source of inspiration is the memory management of computer operating systems, which is a type of system and not one work.
- **Mem0.** Its page lists MemGPT under "builds on". The concrete loan that it describes concerns the evaluation: the prompt for the language model that grades the answers adapts elements of a prompt released by the MemGPT authors. The page quotes no sentence that credits MemGPT for the memory system.
- **ENGRAM.** Its page finds no sentence in which the paper says that it builds on one named work. Mem0 is a baseline, and MemGPT is cited together with another work as an example of a type of system.

**Research and writing**

- **STORM.** Its page finds that no sentence in the paper says that STORM derives from or extends a named work. "Building upon these hypotheses" (§1) refers to the paper's own hypotheses.

## Common confusions

- **Used often is not the same as credited as a source.** Reflexion and LATS both work with ReAct. No arrow ends at ReAct on this page, because the quoted words describe it as a part or as a form that is followed.
- **"Following" can mean two things.** Co-STORM's sentence "Following STORM" explains where the design of its experts comes from, so there is an arrow. LATS's "We follow the ReAct instantiation" names a form that is adopted, so there is none. The same holds for a footnote in which Co-STORM applies a filter "Following Shao et al. (2024)". *(This distinction is this page's reading, and it is a narrow one.)*
- **The same topic does not mean descent.** All four works in the tool group are about models that call outside programs, but no arrow on this page starts or ends at one of them.
- **Not every work here is an agent.** The Tree of Thoughts page calls that work a reasoning framework and not an autonomous agent. The page on chain-of-thought prompting says that the paper has no agent framing. The STORM page notes that the paper does not use the word "agent" for STORM.
- **ENGRAM and ENGRAM-R are two works.** ENGRAM-R adds two steps to ENGRAM: the short cards and the duty to cite them.

## What this page does not answer

- It does not place other works on agents, such as HuggingGPT, MemoryBank, Self-Refine or CAMEL.
- It does not trace the ancestors of the works of Brooks et al. and Qu et al.
- It does not say how much any credited idea contributed to a system's results, or which system is best.
- It relies on what the source pages report of each paper. A paper may contain a clear sentence that its page does not quote; such a link would be missing here. This matters most where a page lists a work under "builds on" without such a sentence, for example on the pages of ReAct, RAP, Toolformer, ToolGen, OmicOS and Mem0.

## Connections

- [llm-reasoning](../concepts/llm-reasoning.md) (see-also), [tool-use](../concepts/tool-use.md) (see-also) and [agent-memory](../concepts/agent-memory.md) (see-also): most of these methods explained, with what their tests show.
- [transformer-lineage](transformer-lineage.md) (see-also): the same question for the Transformer family.
- [ai-research-agent](../concepts/ai-research-agent.md) (see-also): agents for research tasks.
- [prompting](../concepts/prompting.md) (see-also) and [fine-tuning](../concepts/fine-tuning.md) (see-also): two ways in which works on this page steer or change a model.
