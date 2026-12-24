---
title: "Text embedding and retrieval: from text to vectors to grounded answers"
type: concept
tags: [NLP, text-embedding, retrieval, vector-search, ANN, RAG, contrastive, benchmark, privacy]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [reimers2019sbert, wang2022e5, chen2024m3embedding, muennighoff2023mteb, malkov2020hnsw, douze2026faiss, lewis2020rag, morris2023inversion]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Text embedding and retrieval: from text to vectors to grounded answers

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

A computer can look for a text by the words in it. It can also turn each text into a list of numbers, an **embedding**, and look for the lists that lie closest to that of the question. This page asks how text becomes such numbers, how millions of them are searched, and how the texts found support the answer of a language model. *The division into steps is this page's reading.*

- **Embed.** Sentence-BERT gives each sentence its own vector, so that it is computed once and used again. E5 learns from about 270 million pairs of texts that belong together. BGE-M3 can compare texts in three ways with one model.
- **Test.** The MTEB benchmark found "that no particular text embedding method dominates across all tasks".
- **Search.** HNSW and other methods in the Faiss library find close vectors without comparing the question with every stored one. The price is that some true neighbours can be missed.
- **Ground.** Retrieval-augmented generation (RAG) gives the passages found to a language model, which writes the answer.
- **Protect.** Turning a text into an embedding does not by itself make it anonymous. In one study, short texts could often be rebuilt from their embeddings, word for word.

## 🎓 For the newcomer

- **Intuition.** Imagine a map on which every text has a place, and texts with a related meaning lie near each other. A question gets a place on the same map, and the search looks at what lies around it. A real embedding needs far more than the two numbers of a map: the text embeddings used as test data in the Faiss paper have 768 numbers each. Nothing guarantees that near means related; the model has to be trained for it, and training for one purpose may not serve another.
- **Terms used below** *(short explanations; general background unless a paper is named)*.
  - **Vector**: a list of numbers of fixed length. **Embedding**: a vector that a trained model gives to a text; see [embedding-space](embedding-space.md).
  - **Cosine similarity**: a measure of how closely two vectors point in the same direction. The RAG paper uses a related measure, the *inner product*.
  - **Token**: a word or a piece of a word. **Weights**: the numbers inside a model that training sets.
  - **Query**: the text that one searches with, for example a question. **Passage** or **document**: a text in the collection.
  - **Encoder**: the model, or part of a model, that turns a text into a vector. **Index**: the stored vectors, arranged so that they can be searched.
  - **Language model**: a model trained to predict text; those meant here also write it. See [language-model](language-model.md). **Fine-tuning**: further training of an existing model; see [fine-tuning](fine-tuning.md).
  - **Benchmark**: a fixed set of tests on which different models are compared.
  - **nDCG@10**: a score for the first ten results of a search. It is higher when relevant texts stand near the top. Some papers give it from 0 to 1, others from 0 to 100.
- **Analogy: two case files or two score sheets** *(adapted from the Sentence-BERT source page; an illustration, not an identity)*. You want to find the two most similar patients among 10,000. A clinician could read two files side by side and judge them with great care, but would have to do so for every pair. Or each patient is first reduced to one standard sheet of values, and the sheets are compared. The second way is fast because each file is read once, but the sheet loses details that only a side-by-side reading would show. The analogy ends here: the values on the sheet are learned by the model, and nobody can say what a single one means.
- **Why it matters** *(this page's reading)*. When a system answers from a collection of documents, it can go wrong at each step: the embedding may not fit the task, the search may miss a passage, the passage may be wrong, or the model may not follow it. Knowing the steps helps to find the one that failed.

## The works at a glance

| Work | Kind | Step |
|---|---|---|
| [Sentence-BERT](../sources/src-sentence-bert-2019.md) (Reimers & Gurevych, 2019) | model | one vector for each sentence |
| [E5](../sources/src-e5-2022.md) (Wang et al., 2022) | model | training on text pairs from the web |
| [BGE-M3](../sources/src-bge-m3-2024.md) (Chen et al., 2024) | model | three ways of comparing, many languages |
| [MTEB](../sources/src-mteb-2022.md) (Muennighoff et al., 2023) | benchmark | testing embeddings on many tasks |
| [HNSW](../sources/src-hnsw-2016.md) (Malkov & Yashunin, 2020) | search method | finding near vectors through a layered graph |
| [Faiss](../sources/src-faiss-2024.md) (Douze et al., 2026) | software library | a toolbox of search and compression methods |
| [RAG](../sources/src-rag-2020.md) (Lewis et al., 2020) | model | writing answers with retrieved passages |
| [Vec2Text](../sources/src-embedding-inversion-2023.md) (Morris et al., 2023) | attack | rebuilding a text from its embedding |

*HNSW, MTEB and Faiss are given with the year of the journal or conference; the first versions of these papers appeared online in 2016, 2022 and 2024.*

## Step 1: from text to vector

### One vector per sentence: Sentence-BERT

[BERT](../sources/src-bert-2018.md) is a pretrained model that reads text. It can judge how similar two sentences are if it gets both together, a set-up that the Sentence-BERT paper calls a **cross-encoder**. This is accurate, but each judgement holds for one pair only. To find the most similar pair among 10,000 sentences, BERT needs about 50 million runs, or about 65 hours on one graphics processor.

[Sentence-BERT](../sources/src-sentence-bert-2019.md) (SBERT) reads each sentence alone and gives it one vector. The model then runs once per sentence, and comparing the finished vectors is cheap. With SBERT, the same task takes about 5 seconds.

A shortcut would be to average the output of BERT, but such vectors do badly when they are compared by cosine similarity. On seven tests of sentence similarity, averaged BERT output reached an average score of 54.81, below the 61.32 of averaged GloVe word vectors, an older and simpler method. (The score is a rank correlation with the reference values, times 100.) SBERT therefore trains BERT further. Two sentences go through the same network, and the training task is to say how they relate: does one follow from the other, do they contradict each other, or neither? About a million pairs labelled by people were used. After training, this classifier is thrown away and only the vectors are kept. Two SBERT models trained on these pairs alone reached 74.89 and 76.55 on the same tests.

Speed has a price. SBERT cannot compare two sentences word by word. In a test with arguments on a topic that was not in the training data, it was about 7 points of rank correlation below BERT. In a test where the topics were known from training, the two were almost level.

### Learning from pairs on the web: E5

Labelled pairs are scarce. [E5](../sources/src-e5-2022.md) uses pairs that already exist, for example a post and a comment on it, a question and an upvoted answer, a title and its abstract. The authors collected about 1.3 billion such pairs. They trained a first model on all of them and kept a pair only if this model ranked it among the best two when compared with one million random passages. About 270 million pairs remained.

The training rule is [contrastive](contrastive-learning.md). For each query, the model has to give the matching passage a higher score than the passages of the other pairs in the same training *batch*, the group of examples handled together, here 32,768 pairs. This first stage uses no labels made by people. An optional second stage fine-tunes the model on three labelled data sets.

The paper tests search on 15 data sets of the BEIR benchmark. The yardstick is **BM25**, an older formula that scores a text by the query words in it.

| Average nDCG@10 over 15 BEIR data sets | Score |
|---|---|
| BM25 | 41.7 |
| E5, first stage only: small / base / large | 40.8 / 42.9 / 44.2 |
| E5 after fine-tuning: small / base / large | 46.0 / 48.7 / 50.0 |

The authors write that, to the best of their knowledge, this is the first reported result in which an unsupervised model (here: one trained without labels made by people) beats BM25 on this benchmark. It holds for the base and large models, not for the small one, and for the average: in that comparison BM25 was still best on 5 of the 15 data sets. The fine-tuned values include two data sets that were also used in the fine-tuning.

### Three ways to compare: BGE-M3

One vector for a whole text is only one possibility. [BGE-M3](../sources/src-bge-m3-2024.md), which its paper calls M3-Embedding, gives three kinds of output from one model. Its authors state support for more than 100 languages and for texts of up to 8,192 tokens.

| Way | What the model gives for a text | How two texts are compared |
|---|---|---|
| Dense | one vector | how close the two vectors are |
| Sparse, or lexical | a weight for each token | the weights of the tokens that both texts share |
| Multi-vector | one vector for each token | each query token with its best match in the document |

Which way is best depends on the texts. The table shows average nDCG@10 in two tests of the paper. The multi-vector way ranks the best 200 dense results again, because it is costly; "All" ranks the same 200 by a weighted sum of the three scores, with weights that the authors chose for each of the two tests.

| Test | Dense | Sparse | Multi-vector | All |
|---|---|---|---|---|
| MIRACL: search in 18 languages | 69.2 | 53.9 | 70.5 | 71.5 |
| MLDR: long documents in 13 languages | 52.5 | 62.2 | 57.6 | 65.0 |

The authors note that differences in performance between languages "are not thoroughly discussed".

## Step 2: is the embedding good?

A model that is good at one task can be weak at another. [MTEB](../sources/src-mteb-2022.md) brings together 58 data sets in 8 types of task, among them search, grouping texts by topic, and judging how similar two sentences are. The authors tested 33 models. Two of them show the pattern:

| Model | Search (nDCG@10, average of 15 data sets) | Sentence similarity (rank correlation times 100, average of 10 data sets) |
|---|---|---|
| SGPT-5.8B-msmarco | 50.25 | 78.10 |
| ST5-XXL | 42.24 | 82.63 |

Both columns are averages over English data sets. The first model was the best of those tested at search, the second at sentence similarity. The authors speak of a split of the field into models for search and models for similarity. In search, a question has to meet a document, a text of another kind; in a similarity task, both texts are of the same kind.

Two cautions help in reading such a table. The overall average of the benchmark gives more weight to the tasks with many data sets, so the score for the task at hand says more *(advice of the MTEB source page)*. And the authors did not correct for data that a model had already seen in its training. They believe that this matters little when enough data sets are averaged; the paper does not measure it.

## Step 3: searching among millions of vectors

The simple way is to compare the query with every stored vector. This is exact, but the work grows in step with the size of the collection. **Approximate** search accepts a small number of errors in exchange for speed. Its quality is measured by **recall**: the share of the true nearest vectors that the search finds.

**HNSW: a graph in layers.** In [HNSW](../sources/src-hnsw-2016.md) each vector is linked to vectors near it. Every vector is in the bottom layer. Chance decides whether it is also in higher layers, and the higher the layer, the fewer vectors it holds. A search starts at the top, moves from neighbour to neighbour towards the query, and goes one layer down when it can get no closer. In the bottom layer it searches more thoroughly. One setting decides how many candidates are kept in view, and so trades speed against recall. HNSW is a data structure, not a neural network, and nothing in it is trained.

**Faiss: a toolbox.** [Faiss](../sources/src-faiss-2024.md) is a library with many methods, HNSW among them. Its paper describes two main tools. *Compression* stores a short code in place of the full vector; this saves memory and makes the distances less exact. *Non-exhaustive search* visits only a part of the collection. One form of it, the inverted file (IVF), sorts the vectors into clusters in advance and looks only into the clusters nearest to the query.

There is no best index for every case. The authors write "that there exists a choice between a dozen index types, and the optimal one usually depends on the problem's constraints". Their rule of thumb is that graphs suit collections typically below 1 million vectors when memory is not limited; where the vectors must be compressed even to fit into memory, inverted files are "the only option". The rule is not strict *(this page's reading)*: the RAG system described below used HNSW for 21 million passages.

**High recall does not mean relevant results.** Recall tells whether the search found the nearest vectors. Whether these belong to useful texts depends on the embedding. The Faiss paper calls the first "an intermediate goal".

## Step 4: grounding an answer

A language model keeps what it learned in its weights. The [RAG](../sources/src-rag-2020.md) paper names three costs: such models cannot easily extend or revise this memory, give no simple insight into their predictions, and may produce invented statements, called *hallucinations*. RAG adds a second memory, a searchable collection of texts.

1. **Prepare.** Wikipedia (December 2018) was cut into 21 million passages of 100 words. Each passage was embedded once and stored in a Faiss index that uses HNSW.
2. **Search.** The question is embedded by an encoder of its own, and the passages with the highest scores are fetched.
3. **Write.** Each passage is joined with the question and given to BART, a model that generates text. What it writes with each passage is weighted by the score of that passage.

The encoder for the question and the text generator learn together from inputs and expected outputs, for example questions and answers. In this training nobody tells them directly which passage was the right one. (The *retriever*, the part that searches, had been trained before on questions with known answers, among them Natural Questions, the first test below.) The embeddings of the passages stay fixed.

What the paper reports:

- **More correct answers.** On Natural Questions, a set of general questions, one version of RAG (RAG-Sequence) gave the exact expected answer in 44.5% of cases. Two versions of a large model that looked nothing up (T5-11B) reached 34.5% and 36.6%, and an earlier system that also searched (DPR) 41.5%. On another set, WebQuestions, its lead over the better T5 version was small (45.2% against 44.7%).
- **More factual text.** People compared 452 pairs of generated quiz questions. RAG (in another version, RAG-Token) was judged more factual in 42.7% of them, and BART without retrieval in 7.1%. In the other half, both were good, both were poor, or the judges had no majority.
- **A memory that can be exchanged.** The authors asked who held an office, always in the same form of words, for 82 world leaders who had changed between 2016 and 2018. With the matching version of Wikipedia the model was right in 70% (2016) and 68% (2018) of cases. With the version of the other year it was right in 12% and 4%.

Grounding has limits. The authors say that Wikipedia, or any other source, "will probably never be entirely factual and completely devoid of bias". And the answer does not always come from the passages: on Natural Questions, RAG was right in 11.8% of the cases in which no retrieved passage contained the correct answer. The authors count this as a strength, since a system that only copies answers from passages would get 0% here. It also means that such an answer cannot be checked against the passages. *(The last sentence is this page's reading.)*

## Do words still count?

Three of the cited papers show cases where matching words holds its own. *The selection is this page's; the results come from different tests and cannot be compared with each other.*

- The E5 paper asks whether BM25 can now be replaced and answers: likely "not yet". BM25 is simple, efficient and easy to interpret, and the authors see more work ahead for unusual domains, long documents and exact word matches.
- In the BGE-M3 paper, BM25 with the word splitter of the search software Lucene reached 64.1 on the long documents of MLDR (53.6 with the splitter used by the model). The model's own sparse way reached 62.2, and all three ways together 65.0.
- In the RAG paper, BM25 was the best retriever for FEVER, a test of checking claims. The authors suggest that such claims centre on names of people and things. On the other tasks, the trained retriever was better.

## A warning: embeddings can give the text away

Some data owners send only embeddings, not the texts, to an outside service that stores them. One might think that this protects the content. [Morris et al.](../sources/src-embedding-inversion-2023.md) (2023) tested this. Their method, Vec2Text, guesses a text, embeds the guess with the same embedding model, compares the result with the target vector and corrects the guess, again and again. The attacker needs to be able to call the embedding model, but does not need to see inside it. In the experiments, the method was also trained on texts with their embeddings from that model.

| Embedding model and texts | Share of texts rebuilt exactly |
|---|---|
| GTR-base, Wikipedia passages of 32 tokens | 92.0% |
| OpenAI ada-002, passages of up to 32 tokens | 60.9% |
| OpenAI ada-002, passages of up to 128 tokens | 8.0% |

*(All three values are for the strongest search, with 50 rounds of correction. Each attack was tested on the kind of text that it had been trained on; on other collections, longer texts were rebuilt less well.)*

A text that is not rebuilt exactly is not safe. The authors say that with longer texts the method "still is able to get many of the words".

The authors also tried clinical notes from the MIMIC-III data set, cut to 32 tokens and embedded with GTR. The notes had been de-identified, and invented names had been put in; only notes with at least one name were used. From the embeddings, the method recovered 89% of the full names and 26% of the notes exactly. These were not real patients' names. The result still shows that names in a short note can survive in its embedding. *(The last sentence is this page's reading.)*

The authors conclude:

> "These results imply that text embeddings present the same threats to privacy as the text from which they are computed, and embeddings should be treated with the same precautions as raw data."

Adding a little random noise to the vectors helped in one test: the search score hardly fell (nDCG@10, here from 0 to 1, went from 0.302 to 0.296), while the overlap of the rebuilt text with the original (BLEU, from 0 to 100) fell from 80.372 to 10.334. With ten times more noise, the search no longer worked (0.002). The authors call a small amount of noise a possible defence against "naive" attacks. The attack in this test made only 10 rounds of correction and had not been trained on noisy vectors, and coarser facts, such as the clinical area, might still be inferred.

## Common confusions

- **Embedding model, index and language model are three parts.** The first turns text into vectors, the second finds near vectors, the third writes. Faiss does not make embeddings; it searches those that it is given.
- **"Sparse" in BGE-M3 is not BM25.** Both compare shared terms. BGE-M3 learns the weight of each token; BM25 is a fixed formula without training.
- **Similar is not the same as relevant.** A question and its answer may share few words and say different things. A model trained to find similar sentences may therefore be weak at search. *(The first sentence is this page's reading; the MTEB paper reports that models geared towards similarity did badly at search.)*
- **RAG then and now.** In the 2020 paper, RAG is a recipe for training a retriever and a generator together. The RAG source page notes that the word is now often used for a search step added when a model is used.
- **Bi-encoder and cross-encoder.** A *bi-encoder* embeds query and document separately; SBERT, E5 and the retriever of RAG do this. A *cross-encoder* reads both together and leaves no vector that could be used again. The Sentence-BERT paper uses only the second word.

## What the cited pages do not answer

- **Which embedding suits clinical text?** No cited page reports a test of search over clinical notes.
- **How should documents be cut into passages?** RAG used 100 words; no cited page compares other ways for RAG.
- **Is each statement in an answer supported by the passages?** The RAG page reports correct answers and human judgements, but no count of supported statements.
- **How safe are embeddings of longer texts?** The attack was tested on texts of up to 128 tokens. The authors did not study longer ones.

## Connections

- [src-bge-m3-2024](../sources/src-bge-m3-2024.md) (grounded-in) BGE-M3: The paper is the source for three ways to compare a question with a text using one model: by one overall list of numbers for each, by the weights of the words they share, or piece by piece.
- [src-e5-2022](../sources/src-e5-2022.md) (grounded-in) E5: The paper is the source for learning from pairs of texts found on the web, such as a question and an upvoted answer: the model learns to tell texts that belong together from texts that do not, without human labels.
- [src-embedding-inversion-2023](../sources/src-embedding-inversion-2023.md) (grounded-in) Embedding inversion: The paper is the source for the warning that an embedding can give its text away: a method that guesses and corrects step by step rebuilt most short texts exactly and recovered names from clinical notes.
- [src-faiss-2024](../sources/src-faiss-2024.md) (grounded-in) Faiss: The paper is the source for the two main tools of a fast search: storing the lists of numbers in a shortened form, and looking at only a part of the collection. Which method is best depends on the case.
- [src-hnsw-2016](../sources/src-hnsw-2016.md) (grounded-in) HNSW: The paper is the source for a fast, approximate search through a network of points in layers: the search starts in the upper layer, moves to ever closer points, and then goes on in the layer below.
- [src-mteb-2022](../sources/src-mteb-2022.md) (grounded-in) MTEB: The paper is the source for testing embeddings on many kinds of task. It found no method that was best everywhere: models made for judging how similar two sentences are did badly at search.
- [src-rag-2020](../sources/src-rag-2020.md) (grounded-in) RAG: The paper is the source for grounding an answer: a search fetches passages, and a language model uses them when it writes. The collection can be exchanged to update what the system knows.
- [src-sentence-bert-2019](../sources/src-sentence-bert-2019.md) (grounded-in) Sentence-BERT: The paper is the source for giving each sentence a list of numbers of its own, which can be compared very quickly. The older way reads two sentences together and has to start again for every pair.
- [embedding-space](embedding-space.md) (includes) Embedding space: An embedding space is what this kind of search is built on: every text gets a place in it as a list of numbers, and the search looks at what lies near the place of the question.
- [tool-use](tool-use.md) (contrasts-with) Tool use: Searching a collection counts as tool use only when the language model itself asks for the search. If a fixed program always searches first and hands over the passages, the model has called nothing.
- [agent-memory](agent-memory.md) (related) Agent memory: An agent memory often has to search its stored entries by meaning. Text embedding and retrieval is one way to do this: it finds, among many entries, the few that fit the present question.
- [contrastive-learning](contrastive-learning.md) (related) Contrastive learning: Contrastive learning is a common way to train a model that turns texts into numbers: it learns to give a question and its matching text a higher score than the same question and other texts.
