---
title: "MTEB: Massive text embedding benchmark"
type: source
tags: [benchmark, embeddings, NLP, evaluation, retrieval, clustering, STS, multilingual, leaderboard]
created: 2026-09-24
last_updated: 2026-12-28
status: cross-verified
sources: [muennighoff2023mteb]
audit_scope: facts-and-teaching
audited_on: 2026-09-24
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-24
citation_key: muennighoff2023mteb
arxiv_id: "2210.07316"
doi: "10.18653/v1/2023.eacl-main.148"
year: 2023
category: nlp
architecture_family: other
paradigm: other
key_innovation: "A single, extensible, open-source benchmark that evaluates any text-embedding model on 8 embedding task types (bitext mining, classification, clustering, pair classification, reranking, retrieval, STS, summarization) over 58 datasets and 112 languages through one simple API and a public leaderboard, and whose benchmarking of 33 models shows that no single text embedding method dominates across all tasks."
lineage: [thakur2021beir]
task: text-embedding-evaluation
venue: "EACL 2023 (Proceedings of the 17th Conference of the European Chapter of the ACL, doi:10.18653/v1/2023.eacl-main.148). In-hand PDF is arXiv:2210.07316v3 (19 Mar 2023, cs.CL); v1 13 Oct 2022. This page is built from the v3 text; the EACL camera-ready text and pagination were not checked against it. The page slug uses 2022, the arXiv v1 year; year is the EACL publication year."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-24, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MTEB: Massive Text Embedding Benchmark (2023)

## TL;DR
MTEB is a benchmark, not a model. It gathers 58 existing and newly built datasets into 8 **embedding task types**, bitext mining, classification, clustering, pair classification, reranking, retrieval, semantic textual similarity (STS) and summarization, covering 112 languages, and runs them all through one open-source evaluation library with a public leaderboard. Benchmarking 33 embedding models on it, the authors find that **no particular text embedding method dominates across all tasks**: the model that is best at STS is not the best at retrieval, and vice versa.

## 🎓 For the newcomer

- **Intuition.** A *text embedding* turns a sentence or paragraph into a fixed-length vector of numbers; a well-trained embedding model places texts with similar meaning close together. Those vectors are then used for many jobs: finding documents that answer a query (retrieval), grouping texts by topic (clustering), deciding whether two sentences say the same thing (pair classification, STS), and so on. Before MTEB, embedding models were usually scored on a small set of datasets from a *single* task, most often STS, and the paper notes that STS "is known to poorly correlate with other real-world use cases". A model could look excellent on STS and still be weak at search. MTEB's trick is simply breadth plus standardisation: one API that accepts any model that turns a list of texts into one vector per text, the same evaluation code for everyone, 8 task types and 58 datasets, and one leaderboard. Its headline result is a negative one, and useful for that: no single embedding model wins everywhere.
- **Prerequisites.** [Embedding spaces](../concepts/embedding-space.md) and cosine similarity (most MTEB tasks score embeddings directly with cosine similarity or another distance; classification trains a logistic-regression classifier on the embeddings, clustering fits k-means to them, and pair classification picks the best decision threshold); [contrastive learning](../concepts/contrastive-learning.md) (the paper notes that most recent fine-tuned embedding models "use a contrastive loss objective to perform supervised fine-tuning on positive and negative text pairs"); [Sentence-BERT](src-sentence-bert-2019.md) (the paper credits SBERT with showing that extra fine-tuning of a transformer gives competitive embeddings; MTEB's MPNet and MiniLM models are SBERT-style fine-tunes); [the Transformer](src-transformer-2017.md) (the paper calls transformers "the foundation of most recent embedding models") and [BERT](src-bert-2018.md) (the base of several of the models tested); [transfer learning](../concepts/transfer-learning.md) (MTEB tests how well one embedding model transfers to many downstream tasks).
- **Analogy (this is an analogy, not an identity).** Judging an embedding model on STS alone is like validating a new risk score in a single cohort on a single outcome: it may discriminate well there and fail badly in another population or for another endpoint. MTEB is closer to an **external-validation panel across many cohorts and outcomes**: the same pre-specified metric per task, applied to many datasets, reported per task rather than only as one pooled number. The analogy also carries MTEB's own caveat. A pooled score over unequal numbers of datasets per task is weighted towards the tasks with the most datasets, just as a pooled estimate is dominated by the largest strata (the paper lists task imbalance as a limitation).
- **Why it mattered.** MTEB was released as open-source code with a public leaderboard that accepts new submissions, so that embedding models could be compared on one shared, reproducible protocol instead of on each author's own pipeline. Its evaluation of 33 models showed large differences between tasks and, in the paper's words, "highlights the bifurcation of the field" into models for **asymmetric** retrieval and models for **symmetric** similarity, as well as trade-offs between score, speed and embedding size. The authors "hope our work makes selecting the right embedding model easier". For a health-research reader, the page's own suggestion is to use MTEB's per-task results, not the single average, when choosing a model for a concrete job, for example retrieval over clinical notes versus clustering of free-text reports.

## Background
The paper opens with its starting problem: "Text embeddings are commonly evaluated on a small set of datasets from a single task not covering their possible applications to other tasks." It gives SimCSE and SBERT as examples of models that "solely evaluate on STS and classification tasks", leaving their transfer to search or clustering an open question (for SBERT this is MTEB's summary; the SBERT paper also evaluates on an argument-similarity task and on a Wikipedia-sections triplet task), and notes that implementation details such as pre-processing or hyperparameters "may influence the results", so that it is unclear "whether performance improvements simply come from a favorable evaluation pipeline."

**Prior benchmarks** (Section 2.1). The yearly SemEval datasets, which are STS datasets, are "commonly used as the go-to benchmark for text embeddings"; SentEval aggregates multiple STS datasets but "focuses on fine-tuning classifiers on top of embeddings" and "lacks tasks like retrieval or clustering, where embeddings are directly compared without additional classifiers"; USEB consists mostly of reranking tasks and so "does not cover tasks like retrieval or classification"; and the "recently released" BEIR benchmark "has become the standard for the evaluation of embeddings for zero-shot information retrieval." MTEB positions itself as unifying datasets from these different embedding tasks into one framework, incorporating SemEval STS datasets and BEIR "alongside a variety of other datasets from various tasks".

**Embedding models** (Section 2.2). Word-embedding models such as Glove (the paper's spelling) map each word to a vector, often followed by an averaging layer, and lack context awareness. Transformers add context through self-attention; BERT's output can be averaged into a text embedding; and the paper states that SBERT, building on InferSent, "demonstrated it to be beneficial to perform additional fine-tuning of the transformer for competitive embedding performance." Most recent fine-tuned embedding models "use a contrastive loss objective to perform supervised fine-tuning on positive and negative text pairs".

## Method
MTEB is a benchmark design and an evaluation of existing models; it introduces no new model.

**Desiderata** (Section 3.1). (a) *Diversity*: 8 tasks "with up to 15 datasets each"; of the 58 datasets, 10 are multilingual, covering 112 languages; sentence-level and paragraph-level datasets are both included. (b) *Simplicity*: a simple API for "any model that given a list of texts can produce a vector for each list item with a consistent shape." (c) *Extensibility*: a new dataset for an existing task needs "a single file that specifies the task and a Hugging Face dataset name"; a new task needs a task interface and an evaluator. (d) *Reproducibility*: versioning at dataset and software level, with JSON result files for all results in the paper released alongside the benchmark.

**The 8 task types and their main metrics** (Section 3.2). As the paper describes each task, the model under test is used only to embed texts; no task description fine-tunes it. Two tasks fit a small model on top of the embeddings, a logistic-regression classifier (classification) and a mini-batch k-means model (clustering), and pair classification selects the best binary threshold on embedding distances; the other tasks score the embeddings directly. The paper's contrast with SentEval counts clustering, like retrieval, among tasks "where embeddings are directly compared without additional classifiers"; k-means is fitted, but it is not a classifier.

| Task | What is evaluated | Main metric |
|---|---|---|
| Bitext mining | For each sentence in one language, find its best match ("The matches are commonly translations") in a second set, by cosine similarity | F1 (accuracy, precision, recall also computed) |
| Classification | A logistic-regression classifier with 100 maximum iterations is trained on train-set embeddings and scored on the test set | Accuracy (average precision and F1 also provided) |
| Clustering | A mini-batch k-means model, batch size 32, k = number of labels, trained on the embeddings | V-measure |
| Pair classification | Assign a (typically binary: duplicate / paraphrase) label to a text pair from their embedding distance, using the best binary threshold | Average precision based on cosine similarity |
| Reranking | Rank a list of relevant and irrelevant references for a query by cosine similarity | MAP (MRR@k also computed) |
| Retrieval | Rank a corpus for each query by cosine similarity; datasets and evaluation reused from BEIR | nDCG@10 |
| STS | Correlate embedding similarities of sentence pairs with continuous ground-truth similarity scores | Spearman correlation based on cosine similarity |
| Summarization | Score each machine summary by its closest (e.g. highest cosine similarity) human summary embedding, then correlate with human assessments | Spearman correlation based on cosine similarity |

**Text-length categories** (Section 3.3). Datasets are grouped as *sentence to sentence* (S2S), *paragraph to paragraph* (P2P; MTEB "imposes no limit on the input length, leaving it up to the models to truncate if necessary") and *sentence to paragraph* (S2P, a few retrieval datasets). Several clustering tasks exist in both S2S (titles only) and P2P (title plus content) versions. Some clustering datasets (arXiv, bioRxiv, medRxiv, and the P2P versions of Reddit and StackExchange) were custom-made for MTEB (Appendix A.1).

**Evaluation protocol** (Section 4.1). Test splits are used for all datasets except MSMARCO, where the dev split is used following BEIR. Models are grouped into *self-supervised* methods (Glove, Komninos, BERT, SimCSE-BERT-unsup) and *supervised* methods: transformer encoders (coCondenser, Contriever, LaBSE, SimCSE-BERT-sup, SPECTER, GTR, ST5, MPNet, MiniLM), transformer decoders (SGPT bi-encoders, i.e. models that embed each text separately; OpenAI's cpt-text models via the OpenAI Embeddings API) and one non-transformer context-aware model (LASER, LSTM-based). For SGPT-msmarco models, which use different special tokens for queries and documents, the query representation is used for non-retrieval tasks.

## Results
**Scale of the study.** The abstract reports benchmarking of 33 models; the conclusion describes "close to 5,000 experiments on over 30 different models". Table 1 reports per-task averages of the main metric on the **MTEB English subsets**, over 56 datasets across 7 task columns (bitext mining does not appear in Table 1; multilingual bitext results are in the paper's Table 12):

| Model | Class. (12) | Clust. (11) | PairClass. (3) | Rerank. (4) | Retr. (15) | STS (10) | Summ. (1) | Avg. (56) |
|---|---|---|---|---|---|---|---|---|
| Glove | 57.29 | 27.73 | 70.92 | 43.29 | 21.62 | 61.85 | 28.87 | 41.97 |
| Komninos | 57.65 | 26.57 | 72.94 | 44.75 | 21.22 | 62.47 | 30.49 | 42.06 |
| BERT | 61.66 | 30.12 | 56.33 | 43.44 | 10.59 | 54.36 | 29.82 | 38.33 |
| SimCSE-BERT-unsup | 62.50 | 29.04 | 70.33 | 46.47 | 20.29 | 74.33 | 31.15 | 45.45 |
| SimCSE-BERT-sup | 67.32 | 33.43 | 73.68 | 47.54 | 21.82 | 79.12 | 23.31 | 48.72 |
| MPNet | 65.07 | 43.69 | 83.04 | 59.36 | 43.81 | 80.28 | 27.49 | 57.78 |
| MPNet-multilingual | 67.91 | 38.40 | 80.81 | 53.80 | 35.34 | 80.73 | 31.57 | 54.71 |
| OpenAI Ada Similarity | 70.44 | 37.52 | 76.86 | 49.02 | 18.36 | 78.60 | 26.94 | 49.52 |
| SGPT-5.8B-msmarco | 68.13 | 40.35 | 82.00 | 56.56 | 50.25 | 78.10 | 24.75 | 58.81 |
| GTR-XL | 67.11 | 41.51 | 86.13 | 55.96 | 47.96 | 77.80 | 30.21 | 58.42 |
| GTR-XXL | 67.41 | 42.42 | 86.12 | 56.65 | 48.48 | 78.38 | 30.64 | 58.97 |
| ST5-XXL | 73.42 | 43.71 | 85.06 | 56.43 | 42.24 | 82.63 | 30.08 | 59.51 |

(Selected rows of Table 1; the full table has 31 model rows. Numbers are transcribed verbatim.)

**Per-task findings** (Section 4.2), as the paper states them:
- **No model wins all seven English tasks**: "No model claims the state-of-the-art in all seven English tasks", and "there remains a large gap between self-supervised and supervised methods".
- **Scale**: "performance strongly correlates with model size" (Figure 3), and "A majority of MTEB tasks are dominated by multi-billion parameter models."
- **Classification**: "ST5 models dominate the classification task across most datasets"; "ST5-XXL has the highest average performance, 3% ahead of the best non-ST5 model, OpenAI Ada Similarity."
- **Clustering**: "Despite being almost 50x smaller, the MPNet embedding model is on par with the ST5-XXL state-of-the-art on Clustering." The authors suggest this may reflect the variety of datasets MPNet and MiniLM were fine-tuned on.
- **Pair classification**: "GTR-XL and GTR-XXL have the strongest performance"; models rank "significantly differently" on pair classification and STS despite their similar framing.
- **Reranking**: MPNet and MiniLM perform strongly; on SciDocsRR they do far better than bigger models, "likely due to parts of SciDocsRR being included in their training data." The authors state that they "ignore overlap of MTEB datasets with model training datasets in MTEB scores" and that "As long as enough datasets are averaged, we believe these effects to be insignificant".
- **Retrieval**: SGPT-5.8B-msmarco is the best embedding model on the BEIR subset in MTEB (and, the paper adds, on the full BEIR benchmark); the larger 7.1B BLOOM-based SGPT "performs significantly weaker, which is likely due to the multilinguality of BLOOM"; models geared towards STS (SimCSE, ST5, SGPT-nli) "perform badly on retrieval tasks."
- **STS and summarization**: retrieval models (GTR, SGPT-msmarco) perform badly on STS, while ST5-XXL has the highest STS performance. The authors read this as "the bifurcation of the field into separate embedding models for retrieval (asymmetric) and similarity (symmetric) use cases".

**Efficiency** (Section 4.3, Figure 4). Plotting score against speed groups the models into three clusters: word-embedding models for *maximum speed*, where the paper says "Glove taking the lead on both performance and speed" (in Table 1, Komninos's English average, 42.06, is slightly above Glove's, 41.97); a *maximum performance* cluster of highly performant but slow models, where, depending on the task, GTR-XXL, ST5-XXL or SGPT-5.8B "may be the right choice" (SGPT-5.8B's high-dimensional embeddings need more storage); and a *speed and performance* middle cluster led by the fine-tuned MPNet and MiniLM models.

**Multilinguality** (Section 4.4, Figure 5). MTEB has 10 multilingual datasets, across bitext mining, classification and STS. *Bitext mining*: LaBSE "performs strongly across a wide array of languages", while LASER2 "shows high variance across different languages". *Classification and STS*: the multilingual MPNet "provides the overall strongest performance"; SGPT-BLOOM-7B1-msmarco "provides state-of-the-art performance on languages like Hindi, Portuguese, Chinese or French", which it saw extensively during pre-training, but "is not much ahead of the much cheaper MPNet"; and, in these two tasks, "LASER2 performs consistently worse than other models".

## Figures
No figure images were extracted for this page (extraction failed). Each entry restates the figure's **caption text** (one body-text note is labelled as such). No image is reproduced.

- **Figure 1** (Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 1) — caption: "An overview of tasks and datasets in MTEB. Multilingual datasets are marked with a purple shade."
- **Figure 2** (Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 2) — caption: "Similarity of MTEB datasets. We use the best model on MTEB STS (ST5-XXL, see Table 1) to embed 100 samples for each dataset. Cosine similarities between the averaged embeddings are computed and visualized." (Body text, not caption: "Similarities across 56 MTEB datasets are visualized in Figure 2.")
- **Figure 3** (Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 3) — caption: "MTEB performance scales with model size." The caption adds that the smallest SGPT variant underperforms GTR and ST5 variants of similar size, and: "This may be due to the bias-only fine-tuning SGPT employs, which catches up with full fine-tuning only as model size and thus the number of bias parameters increases (Muennighoff, 2022)."
- **Figure 4** (Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 4) — caption: "Performance, speed, and size of produced embeddings (size of the circles) of different embedding models. Embedding sizes range from 1.2 kB (Glove / Komninos) to 16.4 kB (SGPT-5.8B) per example. Speed was benchmarked on STS15 using 1x Nvidia A100 80GB with CUDA 11.6."
- **Figure 5** (Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 5) — caption: "MTEB multilingual performance. Bitext mining is dominated by LaBSE, while classification and STS results are mixed." The caption's last sentence says SGPT-BLOOM-7B1-msmarco tends to perform well on the languages BLOOM was pre-trained on, such as Chinese, French and Portuguese.
- **Figure 6** (Appendix; Source: Muennighoff et al. (2023), MTEB: Massive Text Embedding Benchmark, Fig 6) — caption: "Pearson correlations across model and task results. Left: Size variants of the same architecture show high correlations. Right: Performance on clustering and reranking correlates strongest, while summarization and classification show weaker correlation with other tasks."

## Key innovation
MTEB's contribution is **breadth under one standardised protocol**: 8 embedding task types, 58 datasets and 112 languages behind a single interface (any model that, given a list of texts, returns one vector per text), open-source code and a public leaderboard. Each earlier benchmark covered a narrow slice: SemEval datasets for STS, SentEval for STS plus classifiers fine-tuned on top of embeddings (without retrieval or clustering), USEB mostly reranking, BEIR zero-shot retrieval. By evaluating the same models across all of them, MTEB turned a scattered set of single-task claims into a comparison that shows where each model is strong and weak. Its main empirical finding is that "no particular text embedding method dominates across all tasks", which the authors say "suggests that the field has yet to converge on a universal text embedding method and scale it up sufficiently to provide state-of-the-art results on all embedding tasks".

## Lineage

**Grew out of**

- Thakur, 2021, BEIR: a heterogenous benchmark for zero-shot evaluation of information retrieval models (`thakur2021beir`; method; no page here). For: MTEB, the Massive Text Embedding Benchmark. Kept: The retrieval task: the publicly available BEIR datasets together with the way they are scored. Changed: Retrieval becomes one of eight embedding tasks in a common framework that also covers classification, clustering, similarity and others. “MTEB incorporates SemEval datasets (STS11 - STS22) and BEIR alongside a variety of other datasets from various tasks to provide a holistic performance review of text embedding models.” (PDF p. 2)

**Line of research**

- Semantic textual similarity task: the yearly SemEval similarity data sets (Agirre et al. 2012, 2013, 2014, 2015, 2016).

**Led to**

- [C-Pack](src-c-pack-2023.md) (method)

## Connections

- [src-bert-2018](src-bert-2018.md) (evaluates) BERT: MTEB tests BERT by averaging its outputs over a text to form an embedding. It also tests a supervised SimCSE model based on BERT.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (evaluates) Sentence-BERT: MTEB tests the Sentence-BERT approach through versions of MPNet and MiniLM fine-tuned to produce text embeddings.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: Embeddings are what MTEB measures: a model turns each text into a vector. In the similarity task, for instance, sentences with a similar meaning should come to lie close together.
- [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md) (applies) Text embedding and retrieval: The paper offers a broad common test for text embeddings, which turn texts into lists of numbers. It finds that models geared towards judging how similar two texts are do badly at retrieval, that is, at finding texts.
- [src-t5-2019](src-t5-2019.md) (cites) T5: Two families of models that MTEB tests, GTR and ST5, are based on the encoder part of T5; they differ from each other only in the data on which they were fine-tuned.
- [src-transformer-2017](src-transformer-2017.md) (cites) Transformer: MTEB names the Transformer as the foundation of most recent embedding models: through self-attention it lets a language model take the context into account.
- [src-rag-2020](src-rag-2020.md) (related) RAG: Both use embeddings to find relevant documents. RAG retrieves documents from a dense vector index, and MTEB tests how well embedding models match queries to documents.
- [contrastive-learning](../concepts/contrastive-learning.md) (related) Contrastive learning: MTEB describes how many fine-tuned embedding models learn from matching and nonmatching text pairs. It gives SGPT bi-encoders as an example of contrastive fine-tuning.
- [transfer-learning](../concepts/transfer-learning.md) (related) Transfer learning: Some of the models that MTEB tests are pre-trained language models that were afterwards fine-tuned to give embeddings. In the classification task their finished embeddings are used to train a simple classifier.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: MTEB uses the term for BEIR, which it calls the standard for testing embeddings in zero-shot search, and it takes over data and scoring from BEIR for its own retrieval task.
- [src-c-pack-2023](src-c-pack-2023.md) (led-to) C-Pack: A later paper whose core contribution grew out of this one.
- [src-e5-2022](src-e5-2022.md) (later-work) E5: A later paper that takes something from this work into its own.
- [src-embedding-inversion-2023](src-embedding-inversion-2023.md) (later-work) Embedding inversion: A later paper that mentions this work.
- [src-embeddinggemma-2-2026](src-embeddinggemma-2-2026.md) (later-work) EmbeddingGemma 2: A later paper that takes something from this work into its own.

## Common confusions
- **A benchmark, not a model.** MTEB trains no embedding model; "MTEB score" is a model's result on the benchmark. The classification and clustering tasks do fit small models (a logistic-regression classifier; mini-batch k-means) on top of the embeddings, which is part of the evaluation, not a new embedding method.
- **"Average" is English-only and task-imbalanced.** Table 1's "Avg." is over 56 datasets (the MTEB English subsets), and because it averages over datasets, tasks with many datasets (retrieval 15, classification 12, clustering 11) weigh far more than summarization (1). The paper flags this bias itself (Appendix B).
- **58 vs 56 datasets; 33 vs "over 30" models.** 58 is the full benchmark; 56 is the count of English subsets in Table 1. The body text also says Figure 2 covers "56 MTEB datasets", without saying whether they are the same 56. The abstract says 33 models; the conclusion says "over 30".
- **Symmetric vs asymmetric tasks.** In the paper's words, "Retrieval tasks are unique in that there are two distinct types of texts: Queries and documents ("asymmetric"), while other tasks only have a single type of text ("symmetric")". By this definition reranking, although it starts from a query, counts as symmetric (the page's reading; the sentence does not name reranking), and one retrieval dataset (QuoraRetrieval) is described as "largely symmetric"; there, SGPT-5.8B-nli outperforms SGPT-5.8B-msmarco. The paper says the STS-versus-retrieval results highlight what it calls "the bifurcation of the field"; together with its remark that STS "is known to poorly correlate with other real-world use cases", this is a reason not to judge a model's search performance from its STS score alone.
- **STS vs pair classification.** Both compare two texts, but STS correlates with a continuous ground-truth similarity score (Spearman), while pair classification predicts a label that is typically binary (average precision); the paper finds models rank "significantly differently" on the two.
- **Leaderboard vs paper.** The public leaderboard accepts new submissions; the numbers on this page are the paper's own (Table 1), not leaderboard values.
- **Not uniformly zero-shot (the page's own reasoning; the paper does not frame MTEB this way).** Whether an MTEB score is zero-shot depends on the task and the model. Most tasks score a model's embeddings directly, but classification trains a logistic-regression classifier on each dataset's training split, so its scores are not zero-shot in the sense of no task-specific training examples. Separately, some evaluated models were trained on data MTEB also evaluates on: the paper says GTR "fine-tunes on MSMARCO", which is also an MTEB retrieval dataset (evaluated on its dev split), and it attributes MPNet and MiniLM's strong SciDocsRR results "likely" to training-data overlap, which the authors "ignore" in MTEB scores. That is in-domain training by particular models, not a property of the benchmark as a whole.
- **Bi-encoder scoring only.** MTEB's API takes models that produce "a vector for each list item", so each text is embedded separately and its reranking is cosine reranking of separately embedded texts; a cross-encoder that reads a query and a document together (see [Sentence-BERT](src-sentence-bert-2019.md)) is outside what this interface measures. ("Bi-encoder" and "cross-encoder" are this page's reading-aid terms; the paper names SGPT "BiEncoders" and notes that using cross-encoders for such applications "is often intractable".)

## Glossary terms
- **Text embedding** — a fixed-length vector representation of a text, compared by a similarity function such as cosine similarity.
- **Bitext mining** — for each sentence in one language, finding its best-matching sentence in another language by embedding similarity; the matches are commonly translations (main metric F1).
- **V-measure** — the clustering score used by MTEB; it measures how well the found clusters agree with the gold labels, and it does not depend on the names given to clusters, so permuting cluster labels does not change it.
- **nDCG@10** — normalised discounted cumulative gain over the top 10 ranked documents; MTEB's main retrieval metric.
- **MAP** — mean average precision; MTEB's main reranking metric.
- **S2S / P2P / S2P** — sentence-to-sentence, paragraph-to-paragraph and sentence-to-paragraph dataset categories.
- **Symmetric / asymmetric task** — in MTEB, retrieval is the one asymmetric task (queries versus documents); all other tasks are symmetric (a single type of text).
- **BEIR** — a retrieval benchmark that, in the paper's words, "has become the standard for the evaluation of embeddings for zero-shot information retrieval"; MTEB reuses its datasets and evaluation for its retrieval task.
- **Bi-encoder** — a model that embeds each text on its own, so texts can be compared by vector similarity; the kind of model MTEB's API evaluates (a reading-aid term here; the paper uses it for SGPT "BiEncoders").

## Quotes
- "MTEB spans 8 embedding tasks covering a total of 58 datasets and 112 languages." (Abstract)
- "We find that no particular text embedding method dominates across all tasks." (Abstract)
- "STS is known to poorly correlate with other real-world use cases" (Section 1)
- "No model claims the state-of-the-art in all seven English tasks." (Section 4.2)
- "This highlights the bifurcation of the field into separate embedding models for retrieval (asymmetric) and similarity (symmetric) use cases" (Section 4.2)

## Open Questions
- **Limitations the paper lists (Appendix B).** (1) *Long documents*: "very long documents are still missing"; the longest datasets have "a few hundred words", and "longer text sizes could be relevant for use cases like retrieval". (2) *Task imbalance*: summarization has a single dataset, so average scores are biased towards retrieval, classification and clustering; the authors hope to add datasets to "currently underrepresented tasks like summarization or pair classification". (3) *Multilinguality*: "retrieval and clustering are English-only", so SGPT-BLOOM-7B1-msmarco, which is geared towards multilingual retrieval, "cannot be comprehensively benchmarked in MTEB"; there are also no code datasets. (4) *Additional modalities*: "extensive benchmarking of text embeddings as inputs for other modalities" is left to future work.
- **Training-data contamination.** The authors "ignore overlap of MTEB datasets with model training datasets in MTEB scores", explaining that "Our scale of experiments and that of model pre-training make controlling for data contamination challenging"; they attribute MPNet and MiniLM's strong SciDocsRR results as "likely due to" such overlap and "believe these effects to be insignificant" when enough datasets are averaged. How large the effect is across the whole benchmark is not measured in the paper.
- **Health-domain transfer (the page's own question).** MTEB includes BIOSSES ("100 sentence pairs from the biomedical field") and bioRxiv/medRxiv clustering; its retrieval datasets are described only by reference to BEIR, and none of the datasets the paper names is built on clinical notes or EHR text; how well MTEB rankings predict performance on clinical retrieval or clustering is an open question for health-data use.
