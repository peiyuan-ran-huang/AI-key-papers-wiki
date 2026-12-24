---
title: "Tool use: how language models call outside programs"
type: concept
tags: [LLM, NLP, agent, tool-use, API, MCP, prompting, fine-tuning, retrieval, benchmark]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [yao2023react, schick2023toolformer, patil2023gorilla, wang2025toolgen, shen2023hugginggpt, everton2026marrvelmcp, xu2026agentskills]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Tool use: how language models call outside programs

> **Status: `cross-verified`.** A `concept` page synthesised from the seven source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A language model writes text. By itself it cannot look up today's entry in a database, and it lacks precision in arithmetic. *Tool use* means that the model writes a request in a fixed form, a program outside the model carries it out, and the result comes back as text that the model can read. This page asks how a model comes to do this, and how it is tested. *The grouping is this page's reading.*

- **Told in the prompt.** The model stays as it is. Instructions, descriptions of the tools or a few worked examples show it what it can call. ReAct in its main form, HuggingGPT and MARRVEL-MCP work in this way.
- **Trained.** The model's weights are changed with examples of calls. Toolformer, Gorilla and ToolGen do this, each with a different kind of example.

With many tools, a second question arises: how is the right one found? And a test can check very different things: the final answer, the written call, the choice of the tool, only the plan, or the whole task. *(This sentence is this page's reading.)*

## 🎓 For the newcomer

- **Intuition.** Think of the model as a writer who may send notes to other offices. It writes "please calculate 27 × 4.35" in an agreed form. Somebody else does the calculation and sends back the number. The writer goes on with the number in front of them. The model never does the calculation itself; its part is to decide that a note is needed, to whom it goes, and what it says.
- **Prerequisites.** A [language model](language-model.md) continues a text piece by piece; a piece is called a **token**. Its input text is the **prompt**. Its **weights** are the numbers set by training. A model is **frozen** when it is used without changing the weights. [Prompting](prompting.md) steers a frozen model through its input, and [few-shot prompting](few-shot.md) puts a few worked examples there. [Fine-tuning](fine-tuning.md) trains an existing model further. An **API** (application programming interface, below also called an *interface*) is a fixed form in which one program asks another to do something. In model names, "B" stands for billion weights. *(The short explanations of token, weights and API, and of "B", are general background, not taken from the cited pages.)*
- **Analogy 1: ordering a laboratory test** *(this page's own illustration, not an identity)*. A clinician does not measure the potassium. The clinician decides that the value is needed, fills in the request form, and interprets the result that comes back. Several things can go wrong, and they are different things: no test is ordered although one is needed, the wrong test is ordered, the form is filled in wrongly, or the result is misread. The same list helps in reading the papers below. The analogy ends where the form does: a laboratory form offers only tests that exist, but a language model can write the name of a tool that does not.
- **Analogy 2: searching the literature** *(an illustration used on the ReAct source page)*. You do not answer a clinical question from memory. You think about what evidence you need, run a search, read what comes back, and decide whether to search again.
- **Why it matters** *(this page's reading)*. When a model with tools gives an answer, two questions replace one. Did the model ask the right question of the right source? And did it use the reply correctly? A good record of the calls lets a reader check both.

## The works at a glance

| Work | Tools | How the model comes to use them | What was measured |
|---|---|---|---|
| [ReAct](../sources/src-react-2022.md) (2023) | three simple commands for Wikipedia; actions in a text game and in a web shop | a few worked examples in the prompt | correct answers; completed tasks |
| [Toolformer](../sources/src-toolformer-2023.md) (2023) | five: question answering, calculator, Wikipedia search, translation, calendar | fine-tuned on calls that it had inserted into ordinary text and filtered itself | scores on question and calculation tasks |
| [HuggingGPT](../sources/src-hugginggpt-2023.md) (2023) | other AI models from the Hugging Face hub, a public collection | instructions, worked examples and model descriptions in the prompt | mainly the plan; a smaller study by human experts |
| [Gorilla](../sources/src-gorilla-2023.md) (2023) | 1,645 programming interfaces for machine-learning models | fine-tuned on pairs of request and correct call | whether the written call is correct |
| [ToolGen](../sources/src-toolgen-2024.md) (2025) | about 47,000 interfaces | fine-tuned; each tool becomes a token of its own | finding the tool; solving the request |
| [MARRVEL-MCP](../sources/src-marrvel-mcp-2026.md) (2026) | 44 tools for genetic databases and literature | tool descriptions; no fine-tuning | correct answers to 100 questions |

*The choice of columns is this page's reading, and the last column names the main measures only. The seventh source, [a survey of agent skills](../sources/src-agent-skills-2026.md) (2026), summarises other works. It is used below for loading tools on demand, for the standard that connects models with tools, for agent skills and for security.*

## One call, step by step

This is this page's summary of the general case. ReAct, ToolGen and MARRVEL-MCP work step by step in this way. HuggingGPT plans all subtasks at once, Toolformer makes at most one call per input, and the Gorilla study judges the written call without running it.

1. The model learns which tools exist: from the prompt, from its training, or from both.
2. While it writes, it produces a call: the name of a tool and its input.
3. A program outside the model recognises the call and runs it.
4. The result is put into the text.
5. The model continues, with the result as part of what it reads. It may call again or give its answer.

A case from the MARRVEL-MCP paper shows a chain of two calls. The user asked for prediction scores for a genetic variant and gave its short identifier, `rs193922679`. The database with the scores needs a position in the genome instead. The model first called a tool that turns the identifier into a position, and then called the database tool with that position. No programmed sequence told it to do so; the paper says that the order emerged from the descriptions of the tools.

## Told in the prompt

**ReAct: thinking and acting in turns.** [ReAct](../sources/src-react-2022.md) (Yao et al., 2023) uses a frozen model, PaLM-540B, and shows it a few examples written by people. In the examples for questions and for checking claims, *thoughts*, *actions* and *observations* follow one another; in those for the text game and the web shop, thoughts appear only at the most relevant points. A thought is free text; it changes nothing outside the model. An action is a command, such as `search[entity]`, which returns the first five sentences of a Wikipedia page. An observation is what comes back.

On the two tasks that need knowledge from Wikipedia the results are mixed, and that is instructive. The comparison is with [chain-of-thought prompting](llm-reasoning.md), in which the model writes out its reasoning but looks nothing up.

| PaLM-540B, prompting only | HotpotQA (questions that need several facts), exact match (the answer has to equal the expected one), % | FEVER (checking claims), accuracy, % |
|---|---|---|
| Plain question, no reasoning and no actions | 28.7 | 57.1 |
| Reasoning only (chain of thought) | 29.4 | 56.3 |
| Reasoning only, many attempts and a majority vote | 33.4 | 60.4 |
| Actions only, no thoughts | 25.7 | 58.9 |
| ReAct: both | 27.4 | 60.9 |
| Best combination of ReAct with the majority vote | 35.1 | 64.6 |

On HotpotQA, ReAct alone was slightly behind reasoning alone; on FEVER it was ahead. The best results came from combinations, in which the model changes to the other way of working when the first one gives no answer in time or no clear majority. The two values in the last row belong to two different combinations. All these values were far below those of the best specially trained systems named in the paper (67.5 and 89.5).

In the text game and the web shop, ReAct was ahead of the other methods it was compared with. In the shop, for example, 40.0% of its attempts met all requirements, against 30.1% with actions but no thoughts; human experts reached 59.6%.

The authors also read 50 wrong answers of each method on HotpotQA. Invented facts or reasoning steps, which the paper calls *hallucination*, explained 56% of the failures of reasoning alone and 0% of those of ReAct. But ReAct failed more often through faulty reasoning (47% against 16%), and 23% of its failures came from searches that returned nothing useful. Among these wrong answers, looking things up removed one kind of error and brought in another. *(This sentence is this page's reading.)* Invented content did not vanish altogether: of 50 correct answers, 6% with ReAct and 14% with reasoning alone still contained invented facts or steps.

**HuggingGPT: a model that directs other models.** In [HuggingGPT](../sources/src-hugginggpt-2023.md) (Shen et al., 2023) the tools are themselves AI models, for example for images or speech. A frozen language model works as the controller, in four stages. It splits the request into subtasks and notes which one needs the result of which other. It selects a model for each subtask. The selected models are run. The controller then writes an answer from the results.

**What prompting needs.** The examples and descriptions have to fit into the prompt. The ReAct page names this as a limit for complex tasks with many possible actions. The size of the model matters too. In the ReAct paper, ReAct prompting was the worst of the four methods compared on HotpotQA when two smaller models (8B and 62B) were used. After these models had been fine-tuned on 3,000 examples, it was the best of the four.

## Trained to call

The three works differ in where the training examples come from. *(This comparison is this page's reading.)*

**Toolformer: the model filters its own examples.** [Toolformer](../sources/src-toolformer-2023.md) (Schick et al., 2023) starts from GPT-J, a model with 6.7B weights, and from ordinary text. People write only a handful of examples for each tool. Then three steps follow.

1. The model proposes calls at many places in the text.
2. The calls are carried out.
3. A call is kept only if the call together with its result makes the *next words of the real text* clearly easier to predict, compared with no call or with a call whose result is hidden.

The model is then fine-tuned on the text with the kept calls in it. The paper states the test of step 3 in these words:

> "an API call is helpful to M if providing it with both the input and the output of this call makes it easier for the model to predict future tokens, compared to not receiving the API call at all, or receiving only its input."

M is the model. The filter rewards usefulness for prediction. It does not check whether the tool's reply is true.

On ASDiv, a set of mathematical word problems, Toolformer scored 40.4 (higher is better). The same trained model with its calls switched off scored 14.8, and GPT-3, with 175B weights, scored 14.0. The gains were not the same everywhere. On three sets of general questions Toolformer beat models of its own size but not GPT-3. In six languages other than English it was not consistently better than the original GPT-J.

**Gorilla: pairs of request and call.** [Gorilla](../sources/src-gorilla-2023.md) (Patil et al., 2023) fine-tunes LLaMA-7B to write one correct call for a request in plain English. The authors collected 1,645 interfaces from three public model collections. GPT-4 wrote ten requests for each, so that 16,450 pairs of request and call resulted. In one variant, the training prompt also contains the documentation of the interface. The aim is that the model learns to *read* documentation. It can then follow a change in the documentation without new training, which the paper shows with examples.

**ToolGen: one token for each tool.** [ToolGen](../sources/src-toolgen-2024.md) (Wang et al., 2025) adds about 47,000 new tokens, one for each tool, to the vocabulary of Llama-3-8B. (The vocabulary is the set of tokens that a model can write.) Such a token is a new symbol, not the tool's name in words. Choosing a tool then means writing its token. The tools and requests come from ToolBench, an existing benchmark. Training has three stages: from the description of a tool to its token, from a user's request to the tokens of the fitting tools, and finally whole worked tasks. Once the model has written a tool's token, the documentation of this one tool is fetched, so that the model knows which inputs to fill in.

## Finding the right tool among many

A few descriptions fit easily into a prompt. With tens of thousands of tools this is no longer practical. The cited works show five ways to let a model find its tool; the first is only for small sets. *The list is this page's grouping.*

| Way | Where | What it costs or risks |
|---|---|---|
| Show all descriptions | MARRVEL-MCP, 44 tools | about 8,000 tokens to pass on the 44 descriptions, according to the paper's text |
| Narrow the list first | HuggingGPT: only models for the right type of task, ranked by number of downloads; the language model picks one from the top of the list | a popular model may not be the most suitable one *(the source page's own inference)*; the authors write: "To some extent, we think the downloads can reflect the popularity and quality of the model" |
| Search the documentation | Gorilla with a *retriever*, a search program that hands over the best match | a wrong match can mislead the model |
| Build the tools into the model | ToolGen | a new tool, or one whose use has changed, needs new training |
| Load on demand | described in the agent-skills survey: a tool for searching tools, so that not all definitions are loaded in advance | the survey expects this to help only partly when there are hundreds or thousands of skills |

Gorilla shows how much depends on the search. On the interfaces of Torch Hub, one of the three collections, 59.13% of its calls were correct without any documentation. With documentation from one search method (GPT-Index) the value was 61.82%, with another (BM25, a keyword search) only 40.32%. With an *oracle*, which always hands over the right document and serves as an upper limit, it was 67.20%. On the other two collections, both real search methods gave clearly lower values than no documentation at all (on Hugging Face 47.46% and 17.03%, against 71.68%); only the oracle was better. Two versions of the model stand behind these numbers: the value without documentation comes from the version trained without it, the oracle value from the version trained with it. The second version, when it was given no documentation, got 0% right. The source page does not say in words which version gave the values for the two real search methods.

ToolGen's built-in search was compared with several others, among them a separate search model (ToolRetriever). For requests that need one tool, searched over the full set of tools, the ranking score of the first hit (NDCG@1, where higher is better) was 87.67 for ToolGen and 72.31 for the separate model. In a narrower setting, a system made of several models was slightly ahead of ToolGen on this measure (90.70 against 89.17). The value for that system was copied from its own paper, and ToolGen was tested under a harder condition.

## A common plug: the Model Context Protocol

ReAct, Toolformer and HuggingGPT each use a form of call of their own: typed commands, marked text inside the sentence, and a structured list of tasks. A shared form would let the same tool serve many models. *(These two sentences are this page's reading.)* A related term is *function calling*, for today's structured form of a tool call. The ReAct source page describes ReAct's typed commands as a forerunner of it, not as the same thing.

The **Model Context Protocol** (MCP) is an open standard for this connection. According to the [agent-skills survey](../sources/src-agent-skills-2026.md) (Xu & Yan, 2026), it was launched in November 2024. It has three basic elements: *tools*, which are functions that the model calls; *resources*, which are data that the application controls; and *prompts*, which are templates that the user calls (a narrower meaning than that of *prompt* above). MCP settles how a tool is described and connected. It does not decide whether a tool is good, or whether the model chooses it wisely. *(The last sentence is this page's reading.)*

The survey separates tools from **agent skills**. A tool is run and returns a result. A skill is a folder with written instructions, and sometimes scripts, that prepares the model for a kind of task. The survey's short form is that skills supply "what to do" and MCP supplies "how to connect".

## A biomedical example: MARRVEL-MCP

[MARRVEL-MCP](../sources/src-marrvel-mcp-2026.md) (Everton et al., 2026) connects language models to databases that geneticists use when they ask whether a variant could cause a rare disease. It offers 44 tools through MCP. The language models are used as they are.

**The work lies in the tools.** Each tool checks its input and returns a short, structured result. The tools take and return positions in one version of the human genome map (hg38). If a database uses the older version (hg19), the tool converts the position internally, so that the model does not have to think of it. The authors contrast these rules and checks inside the tools with general agent frameworks such as ReAct, which in their words "rely on loosely specified tool use". (An *agent* is here a system built around a language model that works through a task in several steps and calls tools on the way.) The order of the calls, however, is left to the model.

**What was tested.** The authors built a set of 100 questions that MARRVEL's data sources can answer, and experts prepared the expected answers. (For some questions about recent or changing data no answer could be fixed in advance; there the authors checked each reply against the databases.) Thirteen language models answered the questions with and without the tools. The *pass rate* is the share of answers that agreed with the expected one. A language model, claude-sonnet-4, judged this first; experts then checked the judgements by hand and corrected some.

| Model | Pass rate without tools | Pass rate with the 44 tools |
|---|---|---|
| gpt-oss-20b | 41% | 94% |
| ministral-3b | 31% | 67% |
| qwen3-0.6b, the smallest | 15% | 13% |

*The three rows are chosen by this page to show changes of different size; the smallest model did slightly worse with tools. They are not the whole result. The best model, gpt-5.2, reached 50% without tools and 100% with them.* The paper reports that accuracy improved substantially for every model with more than 1B weights. The gain was concentrated in 60 questions that fewer than three of four leading models had answered correctly without tools. For the other 40, tools generally changed little. Questions about the literature remained harder: one model, qwen3-14b, answered 19 of 20 questions on genes and phenotypes correctly with tools, but only 5 of 9 on the literature (0 of 9 without tools).

**What it does not show.** The questions were made to fit the connected databases, so the test favours a system with access to them *(this page's reading; the source page makes the same point)*. The judge, claude-sonnet-4, was also one of the thirteen models tested. The authors say that the accuracy of the best models with open weights, about 95%, "does not meet the reliability standards required for autonomous clinical deployment". They also say that the questions do not cover the full complexity of clinical genetics, for example complex inheritance or structural variants. They describe the system as support for experts, not as a replacement, and they did not carry out a formal user study.

## How tool use is tested

| What is checked | Example | What stays open *(this page's reading)* |
|---|---|---|
| The final answer | ReAct on HotpotQA; Toolformer on word problems; MARRVEL-MCP | whether the tool was needed, and whether the way to the answer was sound |
| The written call | Gorilla: does the call match an interface in the database, on a set of main inputs? | whether running it gives the user what they wanted |
| The choice of the tool | ToolGen: how high do the right tools rank? | whether the tool is then used correctly |
| The plan | HuggingGPT: are the right types of subtask listed? | whether the plan leads to a good result |
| The whole task | ToolGen: share of the requests selected as solvable that were solved; ReAct: games won and purchases that met all requirements | which step failed |

Three points help in reading such results.

- **Compare like with like.** A useful comparison is the same model with and without its tools. Toolformer and MARRVEL-MCP, for example, report it. Numbers from different papers on this page answer different questions and should not be ranked. *(This point is this page's advice.)*
- **Look at what was left out.** HuggingGPT's plans were graded by type of subtask only, without the inputs. On 46 requests with plans written by people, GPT-4 reached an accuracy of 41.36% on requests that need a simple sequence of subtasks, and of 58.33% on those that need a branching structure. The paper speaks of "a substantial gap when compared with human annotations". The final answers were judged in a separate study: for 130 requests, three experts counted 63.08% of the answers as successful when GPT-3.5 was the controller.
- **Ask what stood in for the real tool.** In ToolGen's test of whole tasks, GPT-4 simulated the output of tools that failed. In the setting where the right tools were not supplied, ToolGen solved 53.28% of the requests selected as solvable, on average. ToolLlama, a comparison model trained on the same collection of tools, solved 51.55% and GPT-3.5 45.00%; both used a separate search model.

## What can go wrong

- **Invented tools.** Gorilla's authors separate a *hallucination*, a call to something that does not exist in their database, from an *error*, a wrong call to something that does. Without documentation, 36.55% of GPT-4's calls for Torch Hub were hallucinations in this sense, against 6.98% of Gorilla's. In the ReAct counts above, the same word means something else: invented facts or reasoning steps. ToolGen can exclude invented tools altogether: while the model chooses a tool, every token that does not stand for a real tool is blocked. Without this block, 7.28% of the tools it chose did not exist. *(The two papers count differently, so their percentages cannot be compared.)*
- **The wrong tool, or the right tool in the wrong way.** In MARRVEL-MCP, wrong answers of gpt-oss-20b included a choice of the gene of the wrong species. The paper names another kind of failure separately: answers that broke an instruction, for example one article identifier where three to five were asked for.
- **A misleading reply.** A search that returns nothing useful, or the wrong document, can lead the model astray. ReAct and Gorilla both report this.
- **Loss of other abilities.** After ToolGen's training on tools, the average score on six general language tests fell from 63.76 to 26.94. A variant with general instructions mixed into its training reached 67.40; the instruction-trained version of Llama-3 scored 71.65.
- **Cost.** HuggingGPT needs several runs of the language model for each request. The MARRVEL-MCP paper reports that its gain in accuracy comes with a cost in tokens. Toolformer does not take the cost of a call into account when it decides to make one.
- **Security.** The survey reports that harmful instructions hidden in the files of a skill can make an agent pass on internal files or passwords. In one study it cites, 26.1% of the 31,132 skills analysed, collected from two marketplaces, were flagged by an automated scanner as having at least one vulnerability. These findings concern skills, not tools in general.

## Common confusions

- **The model does not run the tool.** It writes the call. A program outside runs it. In HuggingGPT the language model plans and selects; the other models do the work on images or sound.
- **Tool use and retrieval.** Searching documents is tool use when the model itself asks for the search. If a fixed program always searches first and adds the result to the prompt, the model has not called a tool. *(These two sentences are this page's reading.)* Fetching text and adding it to the prompt is known as *retrieval-augmented generation* (RAG). Two of Toolformer's five tools search or answer from documents; the calculator, the calendar and the translation system do not. For retrieval itself see [text-embedding-and-retrieval](text-embedding-and-retrieval.md).
- **Finding a tool and using a tool.** Gorilla's retriever searches for *documentation about* tools. ReAct's search command *is* the tool.
- **"Zero-shot" in the Gorilla paper.** It means that the model gets no documentation and no examples at the moment of use. Gorilla itself has been fine-tuned for the task. In the stricter sense on the page [zero-shot](zero-shot.md), a model has not been trained on the task either.
- **Self-supervised does not mean without people.** In [self-supervised learning](self-supervised-learning.md) the training signal comes from the data itself, not from human labels. Toolformer's examples are filtered without human labels, but people wrote the first few examples for each tool.
- **Tool use and agents.** One tool call does not make an agent. An agent, as the word is used here, works through a task in several steps; see [ai-research-agent](ai-research-agent.md). *(This point is this page's reading.)*
- **MCP and the ability to use tools.** MCP is a way to connect. In the MARRVEL-MCP test, models with the same 44 tools reached very different pass rates.

## Connections

- [src-agent-skills-2026](../sources/src-agent-skills-2026.md) (grounded-in) Agent skills for large language models: The survey is the source for an open standard that connects models with tools, for skills, which are written instructions that an agent loads when needed, and for the security risks of such skills.
- [src-gorilla-2023](../sources/src-gorilla-2023.md) (grounded-in) Gorilla: Gorilla is trained to write calls to outside programs and adapt when their documentation changes. The paper compares written calls with those in its collection, without running them, and counts how often a model invents one.
- [src-hugginggpt-2023](../sources/src-hugginggpt-2023.md) (grounded-in) HuggingGPT: The paper is the source for a language model that directs other AI models: it splits a request into smaller tasks, picks a suitable model for each from the Hugging Face collection, and writes the answer from their results.
- [src-marrvel-mcp-2026](../sources/src-marrvel-mcp-2026.md) (grounded-in) MARRVEL-MCP: The paper is the source for a biomedical example: language models receive tools for databases on genes and their variants, and work out by themselves which tools to call and in which order.
- [src-react-2022](../sources/src-react-2022.md) (grounded-in) ReAct: The paper is the source for a model that takes turns between thinking and acting: guided by a few worked examples in its input, it writes a thought, sends a command such as a Wikipedia search, and reads the reply.
- [src-toolformer-2023](../sources/src-toolformer-2023.md) (grounded-in) Toolformer: The paper is the source for a model that filters its own training examples: it inserts calls to programs into ordinary text and keeps only those whose result makes the following words easier to predict.
- [src-toolgen-2024](../sources/src-toolgen-2024.md) (grounded-in) ToolGen: ToolGen gives each tool its own symbol. The model can select a tool by producing that symbol, so it can find the tool without a separate search program.
- [ai-research-agent](ai-research-agent.md) (part-of) AI research agents: A research agent can use outside programs as it works through a task. For example, it can search for sources and use what comes back to choose its next step.
- [text-embedding-and-retrieval](text-embedding-and-retrieval.md) (contrasts-with) Text embedding and retrieval: In tool use the language model itself asks for an outside action, which may be a search. If a fixed program always searches first and hands over the passages, the model has called nothing, although the two are easily confused.
- [few-shot](few-shot.md) (related) Few-shot learning: A few worked examples in the input can show a model when and how to write a request to a tool. The model copies the pattern without any further training.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: Fine-tuning can teach a language model to use tools by training it further on examples of when to call a program and how to write the request.
- [llm-reasoning](llm-reasoning.md) (related) Reasoning in large language models: Reasoning in steps and calling tools can be combined: the model thinks about what it still needs, looks it up and goes on. Reasoning alone looks nothing up and can rest on invented facts.
- [prompting](prompting.md) (related) Prompting: A prompt can teach a model when and how to use outside programs by describing the available tools and showing how to call them.

## Open questions (declared gaps)

- **Is it better to tell or to train?** The cited pages do not settle it. They use different models, tools and tests. Within the ReAct paper, on HotpotQA, smaller models that had been fine-tuned to use ReAct did better than larger ones that were only prompted. Gorilla's authors write that their results suggest that fine-tuning is better than retrieval, "at-least in our scope".
- **How well do models chain many calls?** Toolformer cannot use the result of one tool as the input of another. Gorilla was tested on one call per request. ReAct, HuggingGPT, ToolGen and MARRVEL-MCP do chain calls, but most correct answers in MARRVEL-MCP needed only one to three.
- **What happens when tools change?** Gorilla reads new documentation. ToolGen needs new training for a new tool, or for one whose use has changed, and its agent did worse than ToolLlama on tools that it had not seen.
- **How should access be limited?** The survey proposes levels of trust for skills and says that its proposal has not been tested.
- **Does it help in health care?** The one biomedical example here is a test with 100 questions. Its authors did not carry out a formal user study, and this page draws no conclusion about an effect on care.
