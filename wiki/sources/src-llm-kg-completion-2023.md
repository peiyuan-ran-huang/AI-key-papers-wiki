---
title: "Exploring large language models for knowledge graph completion"
type: source
tags: [NLP, LLM, knowledge-graphs, instruction-tuning]
created: 2026-11-25
last_updated: 2026-12-24
status: cross-verified
sources: [yao2025kgcompletion]
citation_key: yao2025kgcompletion
arxiv_id: "2308.13916"
url: "https://arxiv.org/abs/2308.13916v5"
year: 2025
category: nlp
architecture_family: transformer
paradigm: supervised
task: knowledge-graph-completion
key_innovation: "KG-LLM turns graph-completion tasks into factual question-and-answer pairs for instruction-tuning language models."
lineage: [chen2022kgs2s, du2022glm, saxena2022kgt5, touvron2023llama]
audit_scope: facts-and-teaching
audited_on: 2026-12-10
audited_by: paper-audit-v0.23.0; claude-code (claude-opus-5-5)
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 0935db7c + Claude FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-10
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Exploring large language models for knowledge graph completion (2025)

## TL;DR

KG-LLM converts knowledge graph triples into questions and expected text responses, then instruction-tunes language models on examples from the graph. The reported gains depend on the task and evaluation set. On the 100-example entity-prediction subset, GPT-4 has the highest reported Hits@1 (Sections III–IV, Tables II–V).

**Source version.** Liang Yao, Jiazhen Peng, Chengsheng Mao and Yuan Luo. The admitted source is the five-page [arXiv v5 manuscript](https://arxiv.org/abs/2308.13916v5), stamped 13 February 2025. The arXiv record reports acceptance at ICASSP 2025. The results below are from the v5 PDF. Page locators count PDF pages from the first page.

## 🎓 For the newcomer

- **Intuition** — A knowledge graph stores facts as links between named things. Turn a missing or questionable link into a short question the model can answer in words. Teaching the model with worked examples helps it give answers in the expected form (Section III, Fig. 1).
- **Prerequisites** — [Prompting](../concepts/prompting.md) turns the graph task into a question. [Instruction tuning](../concepts/instruction-tuning.md) adapts a pretrained model with example questions and responses.
- **Analogy** — In an epidemiology data dictionary, a concept might have a recorded link to a clinical coding category. Asking a model to suggest a missing category is analogous to predicting a missing entity. Checking whether a proposed concept–category link belongs in the dictionary is analogous to triple classification. The suggested link still calls for checking against the authoritative dictionary.
- **Why it mattered** — The authors present the work, to the best of their knowledge, as the first study to systematically investigate large language models for knowledge graph completion tasks. They report state-of-the-art results in triple classification and relation prediction, and find that fine-tuning relatively smaller models (e.g., LLaMA-7B, ChatGLM-6B) can outperform recent ChatGPT and GPT-4; their ChatGPT and GPT-4 comparisons use the 100-example subsets (Section I, p. 1; Section IV.A, p. 2).

## Background

A knowledge graph is a multi-relational graph whose entities are nodes and whose relations are edges. The paper writes an edge as a triple $`(h, r, t)`$, with head entity $`h`$, relation $`r`$ and tail entity $`t`$. Knowledge graph completion asks about the plausibility of triples missing from the graph (Section I, p. 1).

The paper describes most knowledge graph embedding models as relying solely on structural information from observed triples (Section I), and the structure-based methods it reviews as using only the structural information found in triples (Section II.A). It places KG-LLM alongside approaches that use textual entity descriptions, including KG-BERT [13], and earlier sequence-to-sequence formulations KGT5 [30] and KG-S2S [31] (Sections I–II, pp. 1–2).

## Method

**Three prompt tasks (Section III.A, Fig. 1).**

| Task | Information given | Requested output |
| --- | --- | --- |
| Triple classification | A complete $`(h, r, t)`$ | A text response indicating whether the triple is correct |
| Relation prediction | $`h`$ and $`t`$ plus relation options | The relation, with the paper's example output phrased as a completed fact |
| Entity (link) prediction | One entity and $`r`$ | A response completing the missing head or tail |

The paper illustrates the tasks with the triple $`(\text{Steve Jobs}, \text{founded}, \text{Apple Inc.})`$. In entity prediction the prompt changes according to which end of the triple is missing (Section III.A, p. 2).

**Adaptation (Section III.B, p. 2).** The authors form prompt–response pairs using training triples and use P-tuning v2 for ChatGLM-6B and LoRA for LLaMA versions 1 and 2. KG-ChatGLM-6B and KG-LLaMA denote the tuned models. For the neighbor-conditioned entity-prediction setup, the prompts for both training and testing include $`K = 5`$ neighboring entities sampled for the given entity, excluding the target entity.

## Results

**Benchmarks (Table I, p. 2).** Printed counts for the full datasets follow. The authors randomly selected 100 test examples each from FB13 and YAGO3-10 because access to GPT-4 was limited. They report the subsets as FB13-100 and YAGO3-10-100 (Section IV.A). The paper reports using the same entity and relation descriptions as KG-BERT [13] (Section IV.A).

| Dataset | Entities | Relations | Train | Dev | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| WN11 | 38,696 | 11 | 112,581 | 2,609 | 10,544 |
| FB13 | 75,043 | 13 | 316,232 | 5,908 | 23,733 |
| WN18RR | 40,943 | 11 | 86,835 | 3,034 | 3,134 |
| YAGO3-10 | 123,182 | 37 | 1,079,040 | 5,000 | 5,000 |

**Triple classification (Tables II–III, p. 3 and Section IV.B, pp. 3–4).** In Table II the paper scores the generated responses with affirmative and negative word rules. On WN11 and FB13 the reported accuracies for KG-LLaMA2-13B are 96.6% and 90.7%, with an average of 93.7%. KG-BERT(a) has 93.5%, 90.4% and 91.9% respectively. On the manually scored FB13-100 subset, Table III reports 0.94 for both GPT-4 and KG-LLaMA-13B, 0.93 for KG-LLaMA-7B and 0.90 for ChatGPT.

**Entity prediction (Table IV, p. 3 and Section IV.B, p. 4).** The paper averages head and tail predictions for Hits@1 and treats an LLM response as correct if it contains the label words. The table reports the following selected rows. A dash denotes a score left unreported in the source table.

| Model | WN18RR | YAGO3-10 | YAGO3-10-100 |
| --- | ---: | ---: | ---: |
| KGLM | 0.3050 | – | – |
| KG-LLaMA2-13B | 0.2682 | 0.0949 | 0.16 |
| KG-LLaMA2-13B + 5 Neighbors | 0.3151 | 0.1330 | 0.22 |
| ChatGPT | – | – | 0.22 |
| GPT-4 | – | – | 0.24 |

**Relation prediction (Table V, p. 3).** KG-LLaMA-7B reaches 0.7028 Hits@1 on full YAGO3-10 and 0.71 on YAGO3-10-100. KG-BERT(b) has 0.6816 on the full set. On the subset, KGT5 has 0.60, GPT-4 has 0.56 and ChatGPT has 0.39. GPT-4 and ChatGPT are reported for the subset.

Table VI gives two illustrative inputs and their outputs (p. 4). Some untuned models hedge or give unrelated text. The tuned variants shown often yield shorter responses closer to the benchmark label. The examples illustrate output behavior under those prompts.

## Figures

[figure-extract-deferred] The raster is deferred. The description uses the printed caption, in-figure labels and Section III.A.

- **Fig. 1 (p. 3)** traces one input triple through the labels “Triple Classification,” “Relation Prediction,” and “Entity Prediction.” The labels show how the task determines the question format and expected output.

Source: Yao et al. (2025), *Exploring Large Language Models for Knowledge Graph Completion*, Fig. 1, arXiv v5.

## Key innovation

The paper applies one instruction-tuning approach to three kinds of graph-completion question. It supplies names or descriptions as text and demonstrates adding graph context by placing sampled neighbor names directly in the entity-prediction prompt (Section III, Fig. 1).

## Lineage

**Grew out of**

- Chen, 2022, Knowledge is flat: a seq2seq generative framework for various knowledge graph completion (KG-S2S) (`chen2022kgs2s`; idea; no page here). For: Knowledge Graph LLM (KG-LLM), a framework that treats triples as text and tunes a large language model on them. Kept: Filling gaps in a knowledge graph (a network of facts) is treated as a text task: one sequence of words goes in, another comes out. Changed: Larger and more capable language models take the place of the relatively small ones used before. “Similar to this work, KGT5 \[30\] and KG-S2S \[31\] treat KG completion as sequence-to-sequence tasks. However, the pre-trained language models used in these studies are relatively small.” (PDF p. 2)
- Du, 2022, GLM: General language model pretraining with autoregressive blank infilling (ChatGLM-6B) (`du2022glm`; weights; no page here). For: the tuned models KG-LLaMA and KG-ChatGLM-6B. Kept: the trained language model ChatGLM-6B. Changed: tuned further on prompts and answers made from the triples of a knowledge graph. “We perform instruction tuning with open LLMs (LLaMA \[21\] and ChatGLM \[22\]) on these sequences for predicting the plausibility of a triple or a candidate entity/relation.” (PDF p. 1)
- Saxena, 2022, Sequence-to-sequence knowledge graph completion and question answering (KGT5) (`saxena2022kgt5`; idea; no page here). For: Knowledge Graph LLM (KG-LLM), a framework that treats triples as text and tunes a large language model on them. Kept: Filling gaps in a knowledge graph (a network of facts) is treated as a text task: one sequence of words goes in, another comes out. Changed: Larger and more capable language models take the place of the relatively small ones used before. “Similar to this work, KGT5 \[30\] and KG-S2S \[31\] treat KG completion as sequence-to-sequence tasks. However, the pre-trained language models used in these studies are relatively small.” (PDF p. 2)
- [LLaMA](src-llama-2023.md) (`touvron2023llama`; weights). For: the tuned models KG-LLaMA and KG-ChatGLM-6B. Kept: the trained language models LLaMA, versions 1 and 2. Changed: tuned further on prompts and answers made from the triples of a knowledge graph. “We perform instruction tuning with open LLMs (LLaMA \[21\] and ChatGLM \[22\]) on these sequences for predicting the plausibility of a triple or a candidate entity/relation.” (PDF p. 1)

**Line of research**

- Testing ChatGPT and GPT-4 on completing knowledge graphs, by which the study says it is inspired: Xie 2023 (LambdaKG), Zhu 2023 (LLMs for knowledge graph construction and reasoning) and Wei 2023 (KICGPT), cited as [32]–[34].

**Source not named**

- Instruction tuning, by which the models are trained: no source is given.

## Connections

- [src-llama-2023](src-llama-2023.md) (builds-on) LLaMA: The KG-LLaMA models of this paper are LLaMA models, of the first and the second version, that were trained further on questions and answers made from the facts of a knowledge graph. Untuned LLaMA serves as a comparison and does much worse.
- [src-lora-2021](src-lora-2021.md) (uses) LoRA: The paper uses LoRA to adapt LLaMA to knowledge graphs. LoRA leaves the trained weights of a model unchanged and trains only small added matrices, so that far fewer numbers have to be learned.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: The study sets its approach with large language models apart from smaller ones like BERT, and tests it against earlier systems for completing knowledge graphs that were built on BERT.
- [src-t5-2019](src-t5-2019.md) (compares-with) T5: KGT5, a version of T5, fills gaps in a knowledge graph by turning one text into another, as this study does. The study compares its results with those of KGT5 and notes that the language model used there is relatively small.
- [instruction-tuning](../concepts/instruction-tuning.md) (applies) Instruction tuning: KG-LLM applies instruction tuning to knowledge graphs, which store facts as links between two things. Trained language models are trained further on questions about such facts together with the right answers, so that they can judge or complete a fact.
- [prompting](../concepts/prompting.md) (applies) Prompting: KG-LLM turns each task on a knowledge graph into a prompt: a possible fact becomes a simple question in words, for example whether a statement is true, and the reply of the language model is read as the prediction.

## Common confusions

- **Relation vs. entity prediction.** Relation prediction supplies both entities and requests the edge type. Entity prediction supplies the edge type and one entity and requests the missing endpoint (Section III.A).
- **Prompt format vs. tuning.** Prompt formatting defines the input and target text. Instruction tuning adapts the pretrained model on graph examples. The paper also runs its prompts through ChatGPT and GPT-4 as comparisons (Sections III–IV.A).
- **Full benchmark vs. subset.** FB13-100 and YAGO3-10-100 are sampled evaluation sets. Their scores apply to the sampled examples and scoring procedures. Table II prints percentage accuracy, while Table III prints accuracy as a proportion (Section IV, Tables II–III).

## Glossary terms

- **Triple** — a head entity, relation and tail entity, written $`(h, r, t)`$ (Section I).
- **Knowledge graph completion** — evaluating possible missing graph triples, including predicting their missing relation or entity (Sections I, III.A).
- **Hits@1** — a top-answer correctness measure. For link prediction the paper averages across head and tail predictions and scores LLM text by whether it contains the label words (Section IV.B).

## Quotes

- “we treat entities, relations, and triples as textual sequences” (Section I, p. 1).
- “K = 5 neighboring entities (excluding the target entity)” (Section III.B, p. 2).

## Open Questions

- The authors propose first selecting the top $`n`$ candidate entities with a structural method such as TransE and then ranking them with an LLM (Section V, p. 4). How much does this improve over the neighbor-conditioned model on the same splits?
- Wiki question prompted by Section IV.B. How often would an answer containing the label words change classification under a scorer that checked the full meaning of the response?
