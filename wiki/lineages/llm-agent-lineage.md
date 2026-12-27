---
title: "Lineage of language-model agents: what each of nineteen works grew out of"
type: lineage
tags: [agent, LLM, reasoning, tool-use, memory, prompting, NLP]
created: 2026-12-23
last_updated: 2026-12-27
status: cross-verified
sources: [wei2022chain, wang2023selfconsistency, yao2023tree, hao2023rap, huang2022zeroshot, yao2023react, zhou2024lats, shinn2023reflexion, schick2023toolformer, patil2023gorilla, wang2025toolgen, zeng2026omicos, park2023generative, packer2023memgpt, chhikara2025mem0, patel2025engram, patel2025engramr, shao2024storm, jiang2024costorm]
root_family: other
audit_scope: facts-and-teaching
audited_on: 2026-12-24
audited_by: paper-audit-v0.28.1; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-24
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Lineage of language-model agents: what each of nineteen works grew out of

> **Status: `cross-verified`.** A lineage page synthesised from the nineteen source pages in its `sources:`. Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

This page takes nineteen works on reasoning, tools, memory and agents built around language models, and asks one question of each: out of which earlier works did its core contribution grow?

- **There are 43 arrows.** Only twelve join two of the nineteen works. The other 31 lead to works outside them, some of these far from computer science: studies of human reasoning, memory and learning, and works on writing and note-taking.
- **If only descendants among the nineteen works are counted, chain-of-thought prompting has the most.** Self-consistency, Tree of Thoughts and ReAct each grew out of it. LATS joins these three in one method, with a tree search like that of RAP and written notes on failed attempts like those of Reflexion.
- **The works on tools, on memory and on writing hang together less.** Among the four works on tools, one arrow joins two (ToolGen, like Toolformer, trains a model further so that it calls tools, but for a very large collection). In the memory group one work continues another (ENGRAM-R continues ENGRAM), and in the writing group Co-STORM continues STORM.
- **Two works have no arrow:** the zero-shot planners and Mem0. Their papers name only parts that they use or join.
- **A missing arrow does not mean that two works are unrelated.** It means that the later paper does not show that its core grew out of this one earlier work. If a paper credits an idea to three or more works in the same words, they count as a line of research, and as a rule none of them gets an arrow.

## 🎓 For the newcomer

- **Intuition.** Papers on this topic mention each other all the time. A mention can mean very different things: "we use this", "we did better than this", "others also work on this", or "our contribution was made out of this". Only the last one is drawn as an arrow here, whether the paper says it outright or its text shows it in another way.
- **Prerequisites.** A [language model](../concepts/language-model.md) continues a text. Its input text is the **prompt** ([prompting](../concepts/prompting.md)). A prompt with a few worked examples is a [few-shot](../concepts/few-shot.md) prompt. The model's **weights** are the numbers set by training. A model is **frozen** when these numbers are left as they are, and it is **fine-tuned** when it is trained further ([fine-tuning](../concepts/fine-tuning.md)). An **agent** is, on this page, a system built around a language model that works through a task in several steps and, as a rule, acts on something outside the model on the way, such as a search engine. A **tool** is a program outside the model that the model can call. A **programming interface** (API) is the fixed form in which one program asks another to do something, and such a request is a **call**. A **token** is one of the units, a word or a piece of a word, in which a language model reads and writes. *(The explanations of agent, tool, programming interface and call are this page's working definitions. Those of weights, token and, further below, embodied agents are general background, not taken from the cited pages.)*
- **Analogy** *(an illustration, not an identity)*. Think of the methods section of a cohort study. "We measured diet with the questionnaire of X" names an instrument. "We compared our estimate with that of Y" names a comparator. "Our design extends the design of Z" names a predecessor. All three are citations, but only the third says where the design came from. The analogy breaks in one place: a methods section is expected to name its instruments, while a paper need not say in clear words where an idea came from. If it says nothing, that is only weak evidence that there was no such source.
- **Why it matters.** The arrows show where the central contribution of a paper comes from, as far as the paper itself shows it. They do not say that the later work is better, or how much the earlier work contributed.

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
| Acting | [LATS](../sources/src-lats-2023.md) (2024) | runs a tree search over reasoning and actions; where the task gives feedback, the model scores each new situation only once this feedback has come in |
| Acting | [Reflexion](../sources/src-reflexion-2023.md) (2023) | after a failed attempt, writes down what went wrong and reads this note at the next attempt |
| Tools | [Toolformer](../sources/src-toolformer-2023.md) (2023) | fine-tunes a model on calls to five given tools; the model proposed the calls itself, and only those that helped it to predict the text were kept |
| Tools | [Gorilla](../sources/src-gorilla-2023.md) (2023) | fine-tunes a model to write correct calls to programming interfaces for machine-learning models |
| Tools | [ToolGen](../sources/src-toolgen-2024.md) (2025) | gives each of about 47,000 programming interfaces a token of its own (one new unit in the vocabulary in which the model writes), so that choosing a tool means writing its token |
| Tools | [OmicOS](../sources/src-omicos-2026.md) (2026) | gives an agent a bounded set of checked methods for omics data |
| Memory | [Generative Agents](../sources/src-generative-agents-2023.md) (2023) | gives simulated characters a diary, reflection on it, and plans |
| Memory | [MemGPT](../sources/src-memgpt-2023.md) (2023) | lets the model move text between its limited input window and an outside store |
| Memory | [Mem0](../sources/src-mem0-2025.md) (2025) | keeps short facts from a conversation, which the model adds, updates or deletes |
| Memory | [ENGRAM](../sources/src-engram-2025.md) (2025) | sorts what is said into three stores and searches them in a simple way |
| Memory | [ENGRAM-R](../sources/src-engram-r-2025.md) (2025) | rewrites the memories that were found as short cards, which the answer must cite |
| Research and writing | [STORM](../sources/src-storm-2024.md) (2024) | researches a topic through simulated interviews, then drafts an outline and an article with citations |
| Research and writing | [Co-STORM](../sources/src-co-storm-2024.md) (2024) | lets several simulated experts and a moderator discuss a topic while the user listens or joins in |

Years are those given on the source pages. Self-consistency, ReAct, LATS and ToolGen appeared as preprints one year before the year shown.

Three of the nineteen works train a model further. Toolformer and Gorilla are such models; ToolGen is a way of training that its paper shows on several models. ReAct works mainly with a frozen model, and its paper also reports experiments with fine-tuning. The other fifteen steer existing models through prompts and the software around them.

Most of these methods are explained, with what their tests show, in [llm-reasoning](../concepts/llm-reasoning.md), [tool-use](../concepts/tool-use.md) and [agent-memory](../concepts/agent-memory.md). This page only asks about descent.

## How to read the tree

An arrow runs **from the later work to an earlier work out of which its core grew**. So the arrows point back in time, while those of a causal diagram usually run forward. The later paper itself has to show this, in its own words. It does not always say outright that it took something; it may, for example, describe its own method as an earlier one with a part changed. An arrow is also drawn where the paper calls an earlier work the closest to its own, or says that this work does the same as what the paper offers as new, and names what it does differently, as long as its text shows what is kept; a likeness alone is not enough. Examples are the arrows from chain-of-thought prompting to Nye et al. (2021), from LATS to RAP, from Toolformer to TALM, and from ToolGen to Toolformer. Two readers (two AI models from different makers) judged each case separately and had to agree: the first read the whole paper, the second its opening and the passages that the first had picked out. Where they differed, both judged again with both arguments in view. Every arrow repeats one that the page of the later work already gives, with a quotation; this page decides none of its own.

**Which of several cited works counts.** If a paper credits the same thing to one or two works in the same words, each of them can be a source. If it credits it to three or more works in the same words, they stand for a line of research, and none of them gets an arrow, even if the paper says that it builds on them. There are two exceptions. If the paper gives one of these works a clause or sentence to itself that says what this work did or gave, the work is judged by itself, also inside a longer list. And if a paper takes over a method by its name and cites three or more works for it, the earliest one whose title carries that name counts as its source.

Each arrow has a kind:

- **method**: an earlier design or procedure is kept and changed;
- **weights**: an existing trained model is trained further, and the result is the new model;
- **idea**: the design is new, but the central thought comes from the earlier work.

A dashed box is a work that has no page in this wiki. This page has not looked for the ancestors of such works. The ancestors of GPT-3 and LLaMA, which stand outside the nineteen, are given on their own pages.

## The tree

```mermaid
graph LR
  wei2022chain["Chain-of-thought prompting (2022)"]
  wang2023selfconsistency["Self-consistency (2023)"]
  yao2023tree["Tree of Thoughts (2023)"]
  hao2023rap["RAP (2023)"]
  huang2022zeroshot["Zero-shot planners (2022)"]
  yao2023react["ReAct (2023)"]
  zhou2024lats["LATS (2024)"]
  shinn2023reflexion["Reflexion (2023)"]
  schick2023toolformer["Toolformer (2023)"]
  patil2023gorilla["Gorilla (2023)"]
  wang2025toolgen["ToolGen (2025)"]
  zeng2026omicos["OmicOS (2026)"]
  park2023generative["Generative Agents (2023)"]
  packer2023memgpt["MemGPT (2023)"]
  chhikara2025mem0["Mem0 (2025)"]
  patel2025engram["ENGRAM (2025)"]
  patel2025engramr["ENGRAM-R (2025)"]
  shao2024storm["STORM (2024)"]
  jiang2024costorm["Co-STORM (2024)"]
  nye2021scratchpads["Scratchpads (Nye et al., 2021)"]
  ling2017rationale["Ling et al. (2017)"]
  brown2020gpt3["GPT-3 (2020)"]
  cobbe2021verifiers["Cobbe et al. (2021)"]
  stanovich2000individual["Stanovich and West (2000)"]
  newell1959gps["Newell, Shaw and Simon (1959)"]
  newell1972problem["Newell and Simon (1972)"]
  kocsis2006uct["Kocsis and Szepesvári (2006)"]
  coulom2006mcts["Coulom (2006)"]
  huang2022monologue["Inner Monologue (2022)"]
  jiang2023flare["FLARE (2023)"]
  brooks2022icpi["Brooks et al. (2022)"]
  wang2021gptj["GPT-J (2021)"]
  touvron2023llama["LLaMA (2023)"]
  wang2022selfinstruct["Self-Instruct (2022)"]
  hao2023toolkengpt["ToolkenGPT (2023)"]
  bredikhin2022muon["MUON (2022)"]
  zeng2024omicverse["OmicVerse (2024)"]
  virshup2024anndata["anndata (2024)"]
  yang2026skillopt["SkillOpt (2026)"]
  park2022simulacra["Social Simulacra (2022)"]
  patterson1988raid["Patterson et al. (1988)"]
  khattab2023dsp["Khattab et al. (2023)"]
  wu2021books["Wu et al. (2021)"]
  tulving1972episodic["Tulving (1972)"]
  cohen1980amnesia["Cohen and Squire (1980)"]
  ram1991questions["Ram (1991)"]
  rohman1965prewriting["Rohman (1965)"]
  buzan1974noting["Buzan (1974)"]
  parisi2022talm["TALM (2022)"]
  nussbaum2008discourse["Nussbaum (2008)"]
  wei2022chain --> nye2021scratchpads
  wei2022chain --> ling2017rationale
  wei2022chain --> brown2020gpt3
  wei2022chain --> cobbe2021verifiers
  wang2023selfconsistency --> wei2022chain
  wang2023selfconsistency --> stanovich2000individual
  yao2023tree --> wei2022chain
  yao2023tree --> newell1959gps
  yao2023tree --> newell1972problem
  yao2023tree --> wang2023selfconsistency
  hao2023rap --> kocsis2006uct
  hao2023rap --> coulom2006mcts
  yao2023react --> wei2022chain
  yao2023react --> huang2022monologue
  zhou2024lats --> wang2023selfconsistency
  zhou2024lats --> yao2023tree
  zhou2024lats --> yao2023react
  zhou2024lats --> hao2023rap
  zhou2024lats --> shinn2023reflexion
  shinn2023reflexion --> brooks2022icpi
  schick2023toolformer --> wang2021gptj
  schick2023toolformer --> parisi2022talm
  patil2023gorilla --> touvron2023llama
  patil2023gorilla --> wang2022selfinstruct
  wang2025toolgen --> hao2023toolkengpt
  wang2025toolgen --> schick2023toolformer
  zeng2026omicos --> bredikhin2022muon
  zeng2026omicos --> zeng2024omicverse
  zeng2026omicos --> virshup2024anndata
  zeng2026omicos --> yang2026skillopt
  park2023generative --> park2022simulacra
  park2023generative --> khattab2023dsp
  park2023generative --> wu2021books
  packer2023memgpt --> patterson1988raid
  packer2023memgpt --> jiang2023flare
  patel2025engram --> tulving1972episodic
  patel2025engram --> cohen1980amnesia
  patel2025engramr --> patel2025engram
  shao2024storm --> ram1991questions
  shao2024storm --> rohman1965prewriting
  jiang2024costorm --> buzan1974noting
  jiang2024costorm --> nussbaum2008discourse
  jiang2024costorm --> shao2024storm
  classDef outside stroke-dasharray: 4 3
  class nye2021scratchpads,ling2017rationale,cobbe2021verifiers,stanovich2000individual,newell1959gps,newell1972problem,kocsis2006uct,coulom2006mcts,huang2022monologue,jiang2023flare,brooks2022icpi,wang2021gptj,wang2022selfinstruct,hao2023toolkengpt,bredikhin2022muon,zeng2024omicverse,virshup2024anndata,yang2026skillopt,park2022simulacra,patterson1988raid,khattab2023dsp,wu2021books,tulving1972episodic,cohen1980amnesia,ram1991questions,rohman1965prewriting,buzan1974noting,parisi2022talm,nussbaum2008discourse outside
```

The zero-shot planners and Mem0 have no arrow and are drawn alone. For a work without a page here, the year is that of this wiki's list of outside works. It can differ by a year from the one in the citing paper: RAP cites Coulom's work as 2007. Four of these works appeared as preprints before the year shown: MUON and anndata in 2021, Khattab et al. in 2022 and OmicVerse in 2023. The work of Patterson et al. appeared as a technical report in 1987.

## The 43 arrows

| From | To | Kind |
|---|---|---|
| [Chain-of-thought prompting](../sources/src-cot-2022.md) | [GPT-3](../sources/src-gpt-3-2020.md) | method |
| [Chain-of-thought prompting](../sources/src-cot-2022.md) | `nye2021scratchpads` | idea |
| [Chain-of-thought prompting](../sources/src-cot-2022.md) | `ling2017rationale` | idea |
| [Chain-of-thought prompting](../sources/src-cot-2022.md) | `cobbe2021verifiers` | idea |
| [Self-consistency](../sources/src-self-consistency-2022.md) | [Chain-of-thought prompting](../sources/src-cot-2022.md) | method |
| [Self-consistency](../sources/src-self-consistency-2022.md) | `stanovich2000individual` | idea |
| [Tree of Thoughts](../sources/src-tot-2023.md) | [Chain-of-thought prompting](../sources/src-cot-2022.md) | method |
| [Tree of Thoughts](../sources/src-tot-2023.md) | `newell1959gps` | idea |
| [Tree of Thoughts](../sources/src-tot-2023.md) | `newell1972problem` | idea |
| [Tree of Thoughts](../sources/src-tot-2023.md) | [Self-consistency](../sources/src-self-consistency-2022.md) | idea |
| [RAP](../sources/src-rap-2023.md) | `kocsis2006uct` | method |
| [RAP](../sources/src-rap-2023.md) | `coulom2006mcts` | method |
| [ReAct](../sources/src-react-2022.md) | [Chain-of-thought prompting](../sources/src-cot-2022.md) | idea |
| [ReAct](../sources/src-react-2022.md) | `huang2022monologue` | idea |
| [LATS](../sources/src-lats-2023.md) | [Self-consistency](../sources/src-self-consistency-2022.md) | method |
| [LATS](../sources/src-lats-2023.md) | [Tree of Thoughts](../sources/src-tot-2023.md) | idea |
| [LATS](../sources/src-lats-2023.md) | [ReAct](../sources/src-react-2022.md) | method |
| [LATS](../sources/src-lats-2023.md) | [RAP](../sources/src-rap-2023.md) | method |
| [LATS](../sources/src-lats-2023.md) | [Reflexion](../sources/src-reflexion-2023.md) | method |
| [Reflexion](../sources/src-reflexion-2023.md) | `brooks2022icpi` | idea |
| [Toolformer](../sources/src-toolformer-2023.md) | `wang2021gptj` | weights |
| [Toolformer](../sources/src-toolformer-2023.md) | `parisi2022talm` | method |
| [Gorilla](../sources/src-gorilla-2023.md) | [LLaMA](../sources/src-llama-2023.md) | weights |
| [Gorilla](../sources/src-gorilla-2023.md) | `wang2022selfinstruct` | method |
| [ToolGen](../sources/src-toolgen-2024.md) | `hao2023toolkengpt` | idea |
| [ToolGen](../sources/src-toolgen-2024.md) | [Toolformer](../sources/src-toolformer-2023.md) | method |
| [OmicOS](../sources/src-omicos-2026.md) | `bredikhin2022muon` | method |
| [OmicOS](../sources/src-omicos-2026.md) | `zeng2024omicverse` | method |
| [OmicOS](../sources/src-omicos-2026.md) | `virshup2024anndata` | method |
| [OmicOS](../sources/src-omicos-2026.md) | `yang2026skillopt` | method |
| [Generative Agents](../sources/src-generative-agents-2023.md) | `park2022simulacra` | idea |
| [Generative Agents](../sources/src-generative-agents-2023.md) | `khattab2023dsp` | idea |
| [Generative Agents](../sources/src-generative-agents-2023.md) | `wu2021books` | idea |
| [MemGPT](../sources/src-memgpt-2023.md) | `patterson1988raid` | idea |
| [MemGPT](../sources/src-memgpt-2023.md) | `jiang2023flare` | idea |
| [ENGRAM](../sources/src-engram-2025.md) | `tulving1972episodic` | idea |
| [ENGRAM](../sources/src-engram-2025.md) | `cohen1980amnesia` | idea |
| [ENGRAM-R](../sources/src-engram-r-2025.md) | [ENGRAM](../sources/src-engram-2025.md) | method |
| [STORM](../sources/src-storm-2024.md) | `ram1991questions` | idea |
| [STORM](../sources/src-storm-2024.md) | `rohman1965prewriting` | idea |
| [Co-STORM](../sources/src-co-storm-2024.md) | [STORM](../sources/src-storm-2024.md) | method |
| [Co-STORM](../sources/src-co-storm-2024.md) | `buzan1974noting` | idea |
| [Co-STORM](../sources/src-co-storm-2024.md) | `nussbaum2008discourse` | idea |

The works without a page here are:

| Key | Work (no page here) |
|---|---|
| `bredikhin2022muon` | Danila Bredikhin, Ilia Kats, Oliver Stegle (2022). *MUON: multimodal omics analysis framework* |
| `brooks2022icpi` | Ethan Brooks, Logan Walls, Richard L. Lewis et al. (2022). *Large Language Models can Implement Policy Iteration* |
| `buzan1974noting` | Tony Buzan (1974). *Noting (chapter 4 of Use Both Sides of Your Brain)* |
| `cobbe2021verifiers` | Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian et al. (2021). *Training Verifiers to Solve Math Word Problems* |
| `cohen1980amnesia` | Neal J. Cohen, Larry R. Squire (1980). *Preserved Learning and Retention of Pattern-Analyzing Skill in Amnesia: Dissociation of Knowing How and Knowing That* |
| `coulom2006mcts` | Rémi Coulom (2006). *Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search* |
| `hao2023toolkengpt` | Shibo Hao, Tianyang Liu, Zhen Wang et al. (2023). *ToolkenGPT: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings* |
| `huang2022monologue` | Wenlong Huang, Fei Xia, Ted Xiao et al. (2022). *Inner Monologue: Embodied Reasoning through Planning with Language Models* |
| `jiang2023flare` | Zhengbao Jiang, Frank F. Xu, Luyu Gao et al. (2023). *Active Retrieval Augmented Generation* |
| `khattab2023dsp` | Omar Khattab, Keshav Santhanam, Xiang Lisa Li et al. (2023). *Demonstrate-Search-Predict: Composing retrieval and language models for knowledge-intensive NLP* |
| `kocsis2006uct` | Levente Kocsis, Csaba Szepesvári (2006). *Bandit Based Monte-Carlo Planning* |
| `ling2017rationale` | Wang Ling, Dani Yogatama, Chris Dyer et al. (2017). *Program Induction by Rationale Generation: Learning to Solve and Explain Algebraic Word Problems* |
| `newell1959gps` | Allen Newell, J. C. Shaw, Herbert A. Simon (1959). *Report on a General Problem-Solving Program* |
| `newell1972problem` | Allen Newell, Herbert A. Simon (1972). *Human problem solving* |
| `nussbaum2008discourse` | E. Michael Nussbaum (2008). *Collaborative discourse, argumentation, and learning: Preface and literature review* |
| `nye2021scratchpads` | Maxwell Nye, Anders Johan Andreassen, Guy Gur-Ari et al. (2021). *Show Your Work: Scratchpads for Intermediate Computation with Language Models* |
| `parisi2022talm` | Aaron Parisi, Yao Zhao, Noah Fiedel (2022). *TALM: Tool Augmented Language Models* |
| `park2022simulacra` | Joon Sung Park, Lindsay Popowski, Carrie J. Cai et al. (2022). *Social Simulacra: Creating Populated Prototypes for Social Computing Systems* |
| `patterson1988raid` | David A. Patterson, Garth Gibson, Randy H. Katz (1988). *A case for redundant arrays of inexpensive disks (RAID)* |
| `ram1991questions` | Ashwin Ram (1991). *A Theory of Questions and Question Asking* |
| `rohman1965prewriting` | D. Gordon Rohman (1965). *Pre-Writing: The Stage of Discovery in the Writing Process* |
| `stanovich2000individual` | Keith E. Stanovich, Richard F. West (2000). *Individual differences in reasoning: Implications for the rationality debate?* |
| `tulving1972episodic` | Endel Tulving (1972). *Episodic and semantic memory* |
| `virshup2024anndata` | Isaac Virshup, Sergei Rybakov, Fabian J. Theis et al. (2024). *anndata: Access and store annotated data matrices* |
| `wang2021gptj` | Ben Wang, Aran Komatsuzaki (2021). *GPT-J-6B: A 6 Billion Parameter Autoregressive Language Model* |
| `wang2022selfinstruct` | Yizhong Wang, Yeganeh Kordi, Swaroop Mishra et al. (2022). *Self-Instruct: Aligning Language Models with Self-Generated Instructions* |
| `wu2021books` | Jeff Wu, Long Ouyang, Daniel M. Ziegler et al. (2021). *Recursively Summarizing Books with Human Feedback* |
| `yang2026skillopt` | Yifan Yang, Ziyang Gong, Weiquan Huang et al. (2026). *SkillOpt: Executive Strategy for Self-Evolving Agent Skills* |
| `zeng2024omicverse` | Zehua Zeng, Yuqing Ma, Lei Hu et al. (2024). *OmicVerse: a framework for bridging and deepening insights across bulk and single-cell sequencing* |

## The stories that the arrows tell

*The grouping is this page's reading.*

### 1. Reasoning in written steps

**Where chain-of-thought prompting comes from.** The method joins two things that existed apart: models that write out the steps to an answer, and prompts that show a task by a few examples.

- **To Ling et al. (2017).** From this work come the steps in ordinary words that lead to the answer. Its authors trained a model from scratch to write them.
- **To Cobbe et al. (2021).** The same kind of steps, now on a language model that already existed and was fine-tuned. Chain-of-thought prompting needs no further training and no large collection of written solutions. If the model is large enough, a few examples in the prompt are enough.
- **To Nye et al. (2021).** There, a model wrote down the intermediate results of a computer program step by step before the final result. Chain-of-thought prompting puts such steps into ordinary language, so that they are no longer tied to programs. Among the works in which a model works through a program, the paper calls this one perhaps the closest to its own.
- **To [GPT-3](../sources/src-gpt-3-2020.md).** From this work comes the prompt with a few worked examples, given to an unchanged model. In chain-of-thought prompting each example also shows the steps before the answer.

**What grew out of it.**

- **Self-consistency to chain-of-thought prompting.** The prompt stays the same, but another part of the method is replaced: instead of one chain of steps, many are sampled, and the most frequent final answer is taken.
- **Self-consistency to Stanovich and West (2000).** From this work on how people reason comes the thought that a hard question can usually be solved in several ways that all lead to the right answer. Self-consistency makes a procedure for language models out of it.
- **Tree of Thoughts to chain-of-thought prompting.** The written intermediate steps are kept. The single chain becomes a tree: several next steps are proposed, the model itself judges them, and the search can go back.
- **ReAct to chain-of-thought prompting.** The written reasoning is kept, and it now alternates with actions and with what each action returns.

### 2. Searching instead of writing straight on

- **Tree of Thoughts to Newell, Shaw and Simon (1959), and to Newell and Simon (1972).** These early works describe problem solving as a search through a tree of partial solutions, guided by rules of thumb. In Tree of Thoughts the partial solutions are pieces of text, and one language model both proposes and judges them.
- **Tree of Thoughts to self-consistency.** The language model is asked several times, and a vote among its answers decides. In self-consistency the vote is on the final answers of complete chains. Tree of Thoughts can also take a vote on the way, on which partial solution to pursue. The paper calls this similar in spirit to self-consistency applied step by step, and it names self-consistency among the methods that inspired it.
- **RAP to Coulom (2006), and to Kocsis and Szepesvári (2006).** Both works stand for *Monte Carlo Tree Search*, a way of planning that grows a tree of possible steps. The second gives the rule that weighs untried paths against paths that already look good. RAP lets a language model propose the next steps, because they cannot all be listed, and lets the same model predict what follows from each.
- **LATS to RAP.** The planning by Monte Carlo Tree Search with a language model is kept. The paper does not say that it took this from RAP; it says that RAP, too, uses Monte Carlo Tree Search, and names the difference. Where the task has an environment that answers, LATS tries the steps out there, so that the model does not have to predict what would happen. This works only where the search can go back to an earlier state.

### 3. Acting and learning from what comes back

- **ReAct to Inner Monologue (Huang et al., 2022).** From this work on *embodied* agents (agents with a real or simulated body, such as robots) comes the closed loop: the model acts, gets feedback, and words in between lead to the next action. In Inner Monologue, as the ReAct paper describes it, these words are limited to the state of the environment and to what still has to be done to reach the goal. In ReAct they are the model's own free reasoning, for example about goals and plans.
- **LATS to ReAct.** LATS keeps the mixture of thoughts, actions and observations. One line of them becomes a search over many possible lines, held in a tree.
- **LATS to Tree of Thoughts.** The language model is asked to score how promising a state is. Where there is feedback from the environment, LATS asks for this score only after it has come in.
- **LATS to self-consistency.** The thought is kept that what is sampled several times is more likely to be right. LATS applies it to single actions and makes it one of the two terms of its score; the other is the model's own judgement from the point above.
- **LATS to Reflexion.** After a failed attempt, the language model writes down what went wrong and what would have been better, and later attempts read this note. In LATS the notes also go to the part that scores the branches of the search.
- **Reflexion to Brooks et al. (2022).** A *policy* says what action to take in a given state. Brooks et al. improve a policy through the text in the model's input and not through its weights ([in-context-learning](../concepts/in-context-learning.md)). In Reflexion this text holds the agent's own notes on its failed attempts, kept in a memory.

### 4. Teaching a model to use tools

- **Toolformer to GPT-J (Wang and Komatsuzaki, 2021).** Toolformer is this trained model, trained further on text into which calls to tools have been inserted.
- **Toolformer to TALM (Parisi et al., 2022).** The Toolformer paper calls TALM perhaps the work closest to its own. In both, a language model learns to use tools without people marking the right calls. The paper names the difference: TALM was tried only on models that are tuned for one particular task. Toolformer learns the use of tools in general.
- **Gorilla to [LLaMA](../sources/src-llama-2023.md).** Gorilla is the LLaMA model with 7 billion weights, fine-tuned on pairs of an instruction and the matching call to a programming interface.
- **Gorilla to Self-Instruct (Wang et al., 2022).** A language model writes the training instructions from a few examples. For Gorilla, GPT-4 writes them, from three examples and the documentation of the interface, and only for calls to such interfaces.
- **ToolGen to ToolkenGPT (Hao et al., 2023).** Each tool becomes a token of its own, and the model calls the tool by writing the token. ToolGen trains the whole model to know its tools, and it uses the token also to find the right tool among very many.
- **ToolGen to Toolformer.** The ToolGen paper says that both Toolformer and ToolkenGPT already enlarged the vocabulary of a language model so that it can use tools, and that this was shown for a very small number of tools. (The Toolformer paper itself says that its vocabulary stays as it was.) Like Toolformer, ToolGen trains the model further so that it calls tools while it writes, but for a very large collection, and the tools no longer have to be listed in the prompt.

**OmicOS** is a tool environment for biology. Three of its four roots are in the software of that field, and the fourth is a work on agents. None of them is one of the other works on tools on this page.

- **To OmicVerse (Zeng et al., 2024).** The earlier package, which gathers methods for omics data under one roof, is the base. OmicOS extends it to a second version. So far 231 of the 694 methods of this version have an entry made for agents, with search terms and at least one worked example; only about 106 of these also state in full what they need and what they produce.
- **To anndata (Virshup et al., 2024), and to MUON (Bredikhin et al., 2022).** These two define the data objects in which such measurements are kept, one kind at a time or several kinds side by side. OmicOS keeps the way they are used and leaves the data on disk, so that not everything has to fit into the computer's working memory.
- **To SkillOpt (Yang et al., 2026).** SkillOpt works in a loop: an agent proposes changes to a written instruction and keeps only those that raise its score. OmicOS uses this loop to turn whole software packages into instructions for agents.

### 5. Giving a model a memory

- **Generative Agents to Social Simulacra (Park et al., 2022).** There a language model already invented the members of a small society. They had no memory. Generative Agents gives them one, with reflection and plans.
- **Generative Agents to Khattab et al. (2023), and to Wu et al. (2021).** From the first comes the store of knowledge out of which passages are fetched into the prompt; in Generative Agents it becomes a diary that grows with every experience. From the second comes the condensing of a long text step by step; in Generative Agents memories are drawn together into more general thoughts, which go back into the diary.
- **MemGPT to Patterson et al. (1988).** Memory is arranged in tiers, a limited main memory and a large store outside it. The paper describes this as the way of traditional operating systems and cites this work for it, although the title of the work speaks of disk arrays. In MemGPT the main memory is the text that the model has in view, and the model itself moves information between it and the outside store. For the central idea, moving data between the two, the paper credits operating systems and cites no work.
- **MemGPT to FLARE (Jiang et al., 2023).** The paper says that the design of its outside memory builds on earlier work that gives language models texts from a search, and it cites six works together for this. After them it names this one in a sentence of its own: there the language model itself decides, while it writes, when to look something up, and what. In MemGPT, too, the model decides by itself to search its memory, by function calls, and it also changes what is stored there.
- **ENGRAM to Tulving (1972), and to Cohen and Squire (1980).** The paper cites these two studies of human memory together for three kinds of it: memory of events, of facts, and of how something is done. ENGRAM makes a separate store of each kind for what is said in a conversation.
- **ENGRAM-R to ENGRAM.** The sorting, the stores and the search stay as they are. The memories that were found are rewritten as short cards, and the answer has to cite them. The aim is to spare *large reasoning models*, which write long chains of steps before they answer, some of this work.

### 6. Research and writing

- **STORM to Rohman (1965).** Rohman calls the time of discovery before the writing *pre-writing*. STORM lets language models carry out this stage: they research the topic by asking questions and draw up an outline.
- **STORM to Ram (1991).** Answers raise new questions, so asking goes on in rounds. STORM turns this into a simulated conversation between a writer and an expert.
- **Co-STORM to STORM.** The questions from several perspectives and the report with citations are kept. The fixed procedure becomes a live conversation, in which a moderator steers and the user can join.
- **Co-STORM to Buzan (1974).** From this work comes the mind map, a branching overview of a topic. In Co-STORM the system keeps it up to date while the conversation goes on.
- **Co-STORM to Nussbaum (2008).** From this work on learning comes the thought that people understand a topic better when they discuss it with each other. A group of human experts is hard to bring together for every topic, so Co-STORM lets several language models hold the discussion.

*This page's reading:* the arrows to works on how people solve problems, remember, learn, ask or write are all of the kind *idea*. As the later papers use them, these earlier works describe how people think or work, or give them a technique for it, and the later work turned this into a procedure for a language model.

## Links without an arrow

Each entry names a link that a reader might expect, or that the papers themselves make much of. The reasons come from the wiki's working records, which are not part of this edition and note for each paper what it says about its sources; the linked pages do not repeat all of them, so this section cannot be checked in full against those pages.

**The two works without any arrow**

- **Zero-shot planners.** The paper takes finished parts: language models that it questions through prompts, and a ready-made model that turns sentences into rows of numbers, so that their meanings can be compared. For its own step, the translation of a plan into allowed actions, it names no source.
- **Mem0.** The paper uses a ready-made language model as a part. It names no source for the way in which Mem0 extracts and updates its facts. From MemGPT it takes something else: elements of the prompt for the model that grades the answers in the evaluation.

**Credited to a group of works**

- **Toolformer and Self-Instruct.** The first step of Toolformer takes up the idea of letting a language model write a whole data set. The paper credits this idea to three works together, Self-Instruct among them, so there is no arrow. Gorilla names Self-Instruct by itself, so there is one.
- **MemGPT and retrieval.** The paper says that the design of its outside memory builds on much earlier work, and it cites six works on retrieval together for it, [RAG](../sources/src-rag-2020.md) among them. These six have no arrow. FLARE, which the paper names after them in a sentence of its own that says what it does, has one.
- **ToolGen and generative retrieval.** For the use of one token per tool the paper also points to five works together, in which a model writes the identifier of a document instead of searching for it.
- **Tree of Thoughts and planning with language models.** The paper says that its approach extends existing ways of planning. Just before, it cites seven works together for plans that language models propose, the zero-shot planners and ReAct among them, so none of them gets an arrow for this.

**Used as a part, compared, or only close**

- **Tree of Thoughts** has much in common with a work by Xie et al. (2023), which also searches a tree of steps that the model judges itself. The paper calls that work very relevant and similar, and names one difference. But it does not call it the closest to its own, and it offers the judging by the model itself as its own new step. So its text shows a likeness and not something that is kept, and there is no arrow. This is a borderline case.
- **LATS** joins several earlier pieces. Some of them, and one work that inspired it, have no arrow of their own.
  - *Chain-of-thought prompting.* For tasks without feedback LATS uses this way of prompting as it is, so there is no arrow.
  - *Self-Refine.* The paper cites this work beside Reflexion for the written notes on failed attempts, and it names self-refinement among the methods that it joins. But what LATS keeps, a written note on a failed attempt that later attempts read, is the way of Reflexion. Self-Refine improves an answer by the feedback of the model itself. So only Reflexion has an arrow.
  - *The search method.* Monte Carlo Tree Search is central to LATS. The arrow to RAP stands for the use of this search with a language model. For the search method itself, which is older, there is no arrow: the paper cites a review article for it, and a review is not the source of a method that it did not introduce.
  - *AlphaZero.* The paper also says that the success of the search in AlphaZero, a program that plays board games, inspired it. That is a reason to use the search, not the place it comes from.
  - *The rule for the next path.* One piece of the search, the rule that chooses which path to follow next, is credited to Kocsis and Szepesvári (2006). LATS uses this rule unchanged and does not name it where the paper says what is new. A piece that is used as it is can have an arrow only if the paper names it there as something that the new work is, is made of or is trained by. RAP, which has an arrow to the same work, is a different case: it cites it for Monte Carlo Tree Search as a whole, names this search in its abstract as the basis of its planning, and adapts it to a language model.
- **Reflexion** can work with chain-of-thought prompting or with ReAct as the part that acts. Both are used as they are and can be exchanged for one another.
- **RAP** names Tree of Thoughts as work done at the same time. It uses chain-of-thought prompting as a method to compare itself with.
- **Toolformer** uses GPT-3's way of prompting as it is, to produce the training data.
- **MemGPT** lets the model manage its memory by function calls, that is, by starting small programs by itself. For the progress in this ability the paper cites Toolformer together with a second work, AgentBench. What it presents as its own contribution is the memory in layers that is managed with this ability, so there is no arrow.
- **Gorilla** describes Toolformer mainly to say how it differs from it.
- **ToolGen** starts from the trained model Llama 3. There is no arrow, because the paper offers a method, which it shows on several models, and not one new model. It also takes over ReAct's alternation of thoughts and actions and splits each step into three turns, similar to a further work, Agent-Flan (Chen et al., 2024). The paper does not name this format where it says what is new, so there is no arrow for this either.
- **OmicOS** cites ReAct and Gorilla. Its runtime also works in a loop of model answer, tool call and result, but the paper cites ReAct only for language-model agents in general, together with other works. Nothing is said to be taken from Gorilla.
- **ENGRAM** compares itself with Mem0 and cites MemGPT as an example of a type of system.
- **Co-STORM** labels each turn of its simulated speakers with its purpose. The paper says that a list of such purposes by Qu et al. (2019) inspired this. It is a detail of the system that the paper does not name among its contributions.

## Common confusions

- **Used often is not the same as being an ancestor.** Reflexion and LATS both work with ReAct. LATS turns ReAct into something new, a search over many of its runs, so there is an arrow. Reflexion can put ReAct in or leave it out, so there is none.
- **The same topic does not mean descent.** All four works in the tool group are about models that call outside programs, but only one arrow joins two of them, from ToolGen to Toolformer. MemGPT, which is about memory, lets its model call programs and cites Toolformer for this ability, but no arrow leads from it to Toolformer.
- **Not every work here is an agent.** The Tree of Thoughts page calls that work a reasoning framework and not an autonomous agent. The page on chain-of-thought prompting says that the paper has no agent framing. STORM is a borderline case: it fits the working definition above, but its page notes that the paper does not use the word "agent" for it.
- **The word "expert" changes its meaning** from STORM to Co-STORM. In STORM the expert answers questions that a simulated writer asks from a given perspective. In Co-STORM each expert has a perspective and both asks and answers. In both systems the experts are prompted language models, not people.
- **The "zero-shot" planners do get an example.** A zero-shot prompt usually gives an instruction and no worked example ([zero-shot](../concepts/zero-shot.md)). In the name of the zero-shot planners the word says only that no model is trained for the task. Their prompt does hold one worked example, which in the terms of the GPT-3 paper is *one-shot* prompting ([few-shot](../concepts/few-shot.md)).
- **"Reflection" means two things here.** In Generative Agents it is a more general thought drawn from many memories. In Reflexion and LATS it is a note on a failed attempt: what went wrong, and what to do better.
- **ENGRAM and ENGRAM-R are two works.** ENGRAM-R adds two steps to ENGRAM: the short cards and the duty to cite them.

## What this page does not answer

- It does not place other works on agents, such as HuggingGPT, MemoryBank, Self-Refine or CAMEL.
- It shows descendants only among the nineteen works. Some of them, ReAct for example, have further descendants in this wiki; these are listed on the page of each work.
- It does not say how much any earlier work contributed to a system's results, or which system is best.
- It does not say that its rules are the only possible ones. The rules that decide what gets an arrow are this wiki's own, and other reasonable rules would give a somewhat different tree.
- It shows what the papers say about their sources, not everything that is historically true. An influence that a paper does not mention cannot appear here.

## Connections

- [src-cot-2022](../sources/src-cot-2022.md) (grounded-in) Chain-of-thought prompting: From the paper come the prompt whose examples show the steps before the answer, and the four earlier works that this idea goes back to.
- [src-self-consistency-2022](../sources/src-self-consistency-2022.md) (grounded-in) Self-consistency: From the paper comes the step from one chain of reasoning to many, with the most frequent answer taken, and its root in a study of how people reason.
- [src-tot-2023](../sources/src-tot-2023.md) (grounded-in) Tree of Thoughts: From the paper come the search through a tree of written partial solutions and its three roots, chain-of-thought prompting, self-consistency and early work on human problem solving.
- [src-rap-2023](../sources/src-rap-2023.md) (grounded-in) RAP: The paper shows how a known planning method, Monte Carlo Tree Search, is adapted to a language model that also predicts what follows from each step.
- [src-zero-shot-planners-2022](../sources/src-zero-shot-planners-2022.md) (grounded-in) Language models as zero-shot planners: The paper shows which finished parts the planners use, and that no source is named for the translation of a plan into allowed actions.
- [src-react-2022](../sources/src-react-2022.md) (grounded-in) ReAct: From the paper comes the stream in which reasoning and actions alternate, with its two roots: written reasoning and the closed loop of an earlier embodied agent.
- [src-lats-2023](../sources/src-lats-2023.md) (grounded-in) LATS: The paper shows how four earlier methods are joined in one search over reasoning and actions, what is changed in each of them, and how this search differs from the similar one of RAP.
- [src-reflexion-2023](../sources/src-reflexion-2023.md) (grounded-in) Reflexion: From the paper comes the memory of written notes on failed attempts, and the earlier work on improving behaviour through the input that inspired it.
- [src-toolformer-2023](../sources/src-toolformer-2023.md) (grounded-in) Toolformer: The paper shows that Toolformer is an existing language model, trained further on text into which calls to tools were inserted, and which earlier method comes closest to it.
- [src-gorilla-2023](../sources/src-gorilla-2023.md) (grounded-in) Gorilla: The paper shows that Gorilla is a fine-tuned LLaMA model, and from which method it takes training instructions written by a language model.
- [src-toolgen-2024](../sources/src-toolgen-2024.md) (grounded-in) ToolGen: From the paper come the use of one token for each tool, for finding as well as for calling it, and the two earlier works on tool use from which it sets out.
- [src-omicos-2026](../sources/src-omicos-2026.md) (grounded-in) OmicOS: The paper shows which software for omics data OmicOS extends, and from which work on agents it takes the loop that improves written instructions.
- [src-generative-agents-2023](../sources/src-generative-agents-2023.md) (grounded-in) Generative agents: From the paper come the diary, the reflections on it and the plans of simulated characters, and the three works whose ideas are carried further.
- [src-memgpt-2023](../sources/src-memgpt-2023.md) (grounded-in) MemGPT: From the paper come the use of function calls to manage a memory and the central idea of moving data between a main memory and a store outside it. The paper credits this idea to operating systems.
- [src-mem0-2025](../sources/src-mem0-2025.md) (grounded-in) Mem0: The paper shows that no source is named for the way in which Mem0 keeps its facts up to date, and that only a prompt for the evaluation is adapted from MemGPT.
- [src-engram-2025](../sources/src-engram-2025.md) (grounded-in) ENGRAM: From the paper come the separate stores for kinds of memory and the two studies of human memory from which this division is taken.
- [src-engram-r-2025](../sources/src-engram-r-2025.md) (grounded-in) ENGRAM-R: The paper shows what is kept of ENGRAM and what is added: short cards for the memories that were found, and the duty to cite them.
- [src-storm-2024](../sources/src-storm-2024.md) (grounded-in) STORM: From the paper come the research by simulated conversation before writing starts, and its two roots in work on writing and on asking questions.
- [src-co-storm-2024](../sources/src-co-storm-2024.md) (grounded-in) Co-STORM: The paper shows how the fixed procedure of STORM becomes a conversation that the user can join, with a mind map that keeps the overview, and which work on learning by discussion it follows.
- [llm-reasoning](../concepts/llm-reasoning.md) (treats) Reasoning in large language models: Reasoning in written steps is one of the subjects: the works are followed from a single chain of steps to many chains, to a tree of steps and to a search with feedback.
- [tool-use](../concepts/tool-use.md) (treats) Tool use: Letting a language model call outside programs is one of the subjects: the works are followed back to the models, training methods and software out of which they were made.
- [agent-memory](../concepts/agent-memory.md) (treats) Agent memory: Memory for a language model is one of the subjects: how an agent stores what it learned and finds it again, and which of these designs go back to studies of human memory.
- [prompting](../concepts/prompting.md) (related) Prompting: Chain-of-thought prompting, from which several of these works grew, is a way of writing the prompt: its examples show the steps before the answer.
- [in-context-learning](../concepts/in-context-learning.md) (related) In-context learning: Reflexion improves an agent through the text in its input and not through further training. This is the ability that in-context learning describes.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: Toolformer, Gorilla and ToolGen train a language model further for the use of tools; most of the other works leave the model unchanged.
- [ai-research-agent](../concepts/ai-research-agent.md) (related) AI research agents: Systems built around a language model that carry out steps of a research project are treated there. STORM, which gathers sources, and OmicOS, which runs analyses, do related work.
- [transformer-lineage](transformer-lineage.md) (related) Transformer lineage: The descent of the language models themselves is followed there. Two of them matter here: chain-of-thought prompting extends the way of prompting of the GPT-3 paper, and Gorilla is a LLaMA model that was trained further.
