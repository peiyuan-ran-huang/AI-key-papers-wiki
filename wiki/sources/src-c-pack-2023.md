---
title: "C-Pack: packed resources for general Chinese embeddings (C-MTEB, C-MTP, BGE)"
type: source
tags: [NLP, BERT, transformer, text-embedding, contrastive, retrieval, benchmark, MTEB, C-MTEB, dataset, Chinese, pretraining, fine-tuning]
created: 2026-09-25
last_updated: 2026-12-24
status: cross-verified
sources: [xiao2023cpack]
citation_key: xiao2023cpack
arxiv_id: "2309.07597"
doi: "10.1145/3626772.3657878"
year: 2023
category: nlp
architecture_family: transformer   # taxonomy bucket for the BGE models: §3.3 "Our models are based on the BERT-like architecture [15]" ([15] = Devlin et al., BERT). The paper releases a benchmark and a dataset as well; the enum describes the model family it trains.
paradigm: contrastive   # taxonomy bucket for BGE's headline training stage: §3.4 "general purpose fine-tuning" on C-MTP (unlabeled) "via contrastive learning". The recipe has three stages — MAE-style pre-training on plain text, contrastive learning on C-MTP (unlabeled), then task-specific fine-tuning on C-MTP (labeled) — see Open Questions Q1.
task: [text-embedding, retrieval, benchmark]
venue: "SIGIR '24 (Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval, July 14–18, 2024, Washington, DC, USA), pp. 641–649, DOI 10.1145/3626772.3657878. arXiv 2309.07597 v1 14 Sep 2023; the ingested PDF is arXiv v5 (24 Sep 2024)."
key_innovation: A released package for general Chinese text embedding — a 35-dataset, 6-task benchmark (C-MTEB), a ~100M-pair weakly-supervised plus ~838K-pair labelled training set (C-MTP), and a family of BERT-like embedding models (BGE) trained by an open three-stage recipe (MAE-style pre-training, large-batch contrastive learning, instruction-based multi-task fine-tuning), which the authors report as outperforming prior Chinese embeddings on C-MTEB at release.
lineage: [muennighoff2023mteb]
audit_scope: facts-and-teaching
audited_on: 2026-09-25
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-25
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-25, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# C-Pack: Packed Resources For General Chinese Embeddings (2023)

## TL;DR
C-Pack, from the Beijing Academy of AI with co-authors at Renmin University, HuggingFace, USTC and the University of Montreal, is a **package of resources** for general-purpose Chinese text embeddings rather than a single new method. It releases four things (Figure 1): **C-MTEB**, a benchmark of 35 public Chinese datasets across 6 task types, built as "a Chinese extension of MTEB"; **C-MTP**, a training set of about 100 million text pairs mined from web and other public Chinese text and filtered for relatedness, plus 838,465 labelled pairs; **BGE** (BAAI General Embeddings), embedding models in three sizes (24M, 102M, 326M parameters); and the **training recipe** used to build them. In the paper's Table 2, BGE (large) has the highest C-MTEB average (63.96) among the models compared, though not the highest Clustering score. English BGE models trained with the same recipe are reported in Table 5, where BGE (large) has the highest MTEB average among the models listed (64.23).

## 🎓 For the newcomer

**Intuition.** A *text embedding* model turns any piece of text into one fixed-length list of numbers, so that texts with related meaning land close together. That is what powers semantic search: embed every document once, then embed the query and return the nearest documents. Building a good *general-purpose* embedding model needs three things at once: a large, diverse **training set** of text pairs that belong together; a **benchmark** that tests many different uses, not just search; and well-trained **models** that others can reuse. For Chinese, the paper says there were "neither well-prepared training resources nor suitable benchmarks to evaluate the generality", and "a shortage of competitive models" (a shortage, not an absence: the paper compares BGE against earlier Chinese embedding models). C-Pack supplies all three, plus the training code.

The BGE models are trained in three stages (Figure 2, bottom). First, a BERT-like encoder is **pre-trained** on plain Chinese text with a reconstruction task, so that its summary vector is good at carrying a text's content. Second, it is trained with **contrastive learning** on the ~100 million mined pairs: each text must pick out its paired text from among the other texts in a very large batch (the batch size goes up to 19,200). Third, it is **fine-tuned** on the smaller, higher-quality labelled pairs, with a short task instruction added to each query so the model can tell tasks apart.

**Prerequisites.**
- [embedding-space](../concepts/embedding-space.md) — what it means for texts to be "close" as vectors.
- [contrastive-learning](../concepts/contrastive-learning.md) — the principle of the second stage: pull matching pairs together, push non-matching ones apart.
- [src-bert-2018](src-bert-2018.md) — the paper describes BGE as "based on the BERT-like architecture [15]".
- [fine-tuning](../concepts/fine-tuning.md) — the third stage.
- [src-e5-2022](src-e5-2022.md) — an earlier English embedding recipe the paper cites among "well-known works" and as a baseline.
- **MTEB**, **NDCG@10**, **in-batch negatives** — see `## Glossary terms`.

**Analogy** *(an analogy, not a claim from the paper)*. C-MTEB is to embedding models roughly what a **standardised multi-outcome validation suite** is to clinical risk scores. Instead of reporting one model on one cohort and one outcome, every model is run through the same fixed collection of datasets, grouped by the kind of task (retrieval, similarity, classification…), with one pre-declared main metric per task and a shared evaluation pipeline, and the scores on all 35 datasets are then averaged into one overall score.

Where the analogy breaks:
1. **The datasets were not collected for the benchmark.** C-MTEB repurposes 35 public datasets that were "independently curated"; a validation suite would usually be assembled with a common protocol from the start.
2. **The overall score is an unweighted average across datasets**, so task types with more datasets (classification has 9, pair classification 2) weigh more in it. The paper states the averaging rule ("The embedding's overall generality is measured by the average performance of all datasets in C-MTEB") but does not discuss this weighting.
3. **There is no held-out "external" population.** The same public datasets are used by everyone who submits to the leaderboard.

**Why it mattered.** *In-source*: the paper states that "there are neither well-prepared training resources nor suitable benchmarks to evaluate the generality" for Chinese embeddings, and reports that at release BGE outperformed "all prior Chinese text embeddings on C-MTEB by more than +10%" (abstract; see Open Questions Q2 on what that figure is relative to). The authors also report adoption: "according to the up-to-date statics (2024-04)", "more than 20 million downloads from HuggingFace since its release on 2023-08"; separately, "nearly 5,000 stars on GitHub" and, "So far", "over 100 submissions on C-MTEB". These are the authors' own figures; only the downloads sentence carries the date.

*Beyond the source, flagged as such*: nothing in this paper can establish what later work did with it, and no claim about later adoption is made here.

## Background

§1 sets up the problem. Text embeddings support "web search, question answering, and retrieval-augmented language modeling", and "Text embeddings are critical to connect LLMs with these external modules". But "learning general-purpose text embeddings is much more challenging than task-specific ones", and the paper names three factors:
- **Data** — "it may take more than hundreds of millions of training instances [22, 40, 53]", collected "from a wide range of sources", and "properly cleaned".
- **Training** — "a well-suited backbone encoder and an appropriate training recipe"; "it needs embedding-oriented pre-training to prepare the text encoder [16], contrastive learning with sophisticated negative sampling to improve the embedding's discriminability [43], and instruction-based fine-tuning [7, 50]".
- **Benchmark** — "BEIR [51] provides a collection of 18 to evaluate the embedding's general performances on different retrieval tasks" (the noun after "18" is missing in the source), and "Later, MTEB [35] proposes a more holistic evaluation of embeddings and extends BEIR. It integrates 56 datasets".

The gap for Chinese: prior work "such as Contriever [22], E5 [53], GTR [40], and OpenAI Text Embedding [37]" is mostly "dedicated to the English-centric scenarios", and "there are neither well-prepared training resources nor suitable benchmarks to evaluate the generality" for Chinese. Footnote 1 adds: "This situation has been substantially improved since our work."

§2 (Related Work) revisits these factors in four items, splitting training into two — large, diverse training data ("few of the curated datasets are made public available before C-Pack"), scaled-up models, an optimised training recipe, and benchmarks — and says of benchmarks that "no such works were done for the Chinese community before. By introducing C-MTEB, this limitation has been substantially conquered."

## Method

C-Pack has four parts (Figure 1): the benchmark C-MTEB (§3.1), the training data C-MTP (§3.2), the model class BGE (§3.3) and the training recipe (§3.4). The abstract says "C-Pack includes three critical resources" (C-MTP, C-MTEB, BGE) and then adds the training methods; Figure 1's caption says "4 critical resources".

### C-MTEB — the benchmark (§3.1, Figures 2–3)

"The benchmark is established as a Chinese extension of MTEB." It collects "a total of 35 public datasets related to the evaluation of Chinese text embeddings", grouped into "6 groups of evaluation tasks: retrieval, re-ranking, STS (semantic textual similarity), classification, pair classification, and clustering". Figure 2 lists them by group: Classification 9, Clustering 4, Reranking 4, Retrieval 8, STS 8, Pair CLF 2 (which sum to 35). The retrieval group includes CmedqaRetrieval, MedicalRetrieval and CovidRetrieval, and the reranking group CMedQAv1 and CMedQAv2.

Task definitions and main metrics, as the paper states them:
- **Retrieval** — "For each query, it finds the Top-k similar documents within the corpus … we use the setting from BEIR [51], using NDCG@10 as the main metric."
- **Re-ranking** — test queries with "their candidate documents (1 positive plus N negative documents)"; "The MAP score is used as the main metric."
- **STS** — "Following the original setting in Sentence-BERT [46], the Spearman's correlation is computed with the given label".
- **Classification** — "re-uses the logistic regression classifier from MTEB [35], where the average precision is used as the main metric."
- **Pair-classification** — "The relationship is predicted by embedding similarity, where the average precision is used as the main metric."
- **Clustering** — "Following the original setting in MTEB [35], it uses the mini-batch k-means method for the evaluation, with batch size equal to 32 and k equal to the number of labels within the mini-batch. The V-measure score is used as the main metric."

Aggregation: "the embedding's capability on each task is measured by the average performance of all datasets for that task. The embedding's overall generality is measured by the average performance of all datasets in C-MTEB." Figure 3 shows the evaluation code; results "can be directly submitted to the C-MTEB leaderboard".

### C-MTP — the training data (§3.2, Table 1, Figure 4)

C-MTP has two parts:
- **C-MTP (unlabeled)** — "100 millions of paired texts" mined from web and public corpora. The paper's "primary source of data comes from open web corpora", of which "The most representative one is the Wudao corpus"; from it the authors "extract structures, like (title, body), (sub-title, passage), to form a text pair"; further pairs come from "Zhihu, Baike, news websites" (for example "(question, answer), (paraphrase titles), (paraphrase answers)") and from other public Chinese data: "CSL (scientific literature), Amazon-Review-Zh (topic and its reviews), Wiki Atomic Edits (paraphrases), CMRC (machine reading comprehension), XLSUM-Zh (summarization), etc." Figure 2 labels this part "C-MTP (16 sources, 100M pairs)".
- **C-MTP (labeled)** — integrated labelled datasets: "T²-Ranking [60], DuReader [20, 42], mMARCO [8], CMedQA-v2[65], multi-cpr[31], NLI-Zh, cmnli[62] and ocnli[62]. There are 838,465 paired texts in total". §3.2's overview calls this "about 1 million paired texts"; Table 1 gives "838K".

**Cleaning the unlabeled pairs** — "a compound data cleaning strategy". First, "general filtering, which removes non-textual, duplicated, and malicous content". Second, "semantic filtering": "we make use a third-party model: Text2Vec-Chinese to score the strength of relation for each text pair. We empirically choose a threshold of 0.43, and drop the samples whose scores are below the threshold. With such an operation, there are 100 million text pairs filtered from the unlabeled corpora." The paper's evidence for the filter is that "it effectively removes the irrelevant text pairs when manually reviewing samples and leads to strong empirical performances"; it reports no ablation of the filter.

**Table 1 — Composition of C-MTP** (transcribed from the rendered page):

| dataset | C-MTP (unlabeled) | C-MTP (labeled) |
|---|---|---|
| source | Wudao, Zhihu, Baike, CSL, XLSUM-Zh, Amazon-Review-Zh, CMRC, etc. | T²-Ranking, mMARCO-Zh, DuReader, NLI-Zh, etc. |
| size | 100*M* | 838*K* |

The paper also curates an English counterpart "with the same method, which consists of 200M text pairs" (§1).

### BGE — the models (§3.3)

"Our models are based on the BERT-like architecture [15], which go through three-stage of training". Three sizes: "large (with 326M parameters), base (with 102M parameters), and small (with 24M parameters)". Table 2 lists their embedding dimensions as 1024, 768 and 512. §1 also notes that BGE "can also be fine-tuned with additional data", and §3.3 that "the fine-tuned model may bring forth a much better performance for its application, compared with its original model in BGE, and the fine-tuned models from other general pre-trained encoders, like BERT" — a claim stated as "empirically verified" without a table.

### The training recipe (§3.4)

"Our training recipe has three main components: 1) pre-training with plain texts, 2) contrastive learning with C-MTP (unlabeled), and 3) multi-task learning with C-MTP (labeled)."

**Stage 1 — pre-training.** On the Wudao corpora, "We leverage the MAE-style approach presented in RetroMAE [30, 58]": "The polluted text is encoded into its embedding, from which the clean text is recovered on top of a light-weight decoder":

```math
\min.\ \sum_{x \in X} -\log \mathrm{Dec}(x \mid \mathbf{e}_{\tilde{X}}),\quad \mathbf{e}_{\tilde{X}} \leftarrow \mathrm{Enc}(\tilde{X}).
```

"(Enc, Dec indicate the encoding and decoding operations, $`X`$, $`\tilde{X}`$ indicate the clean and polluted text.)"

**Stage 2 — general purpose fine-tuning (contrastive).** "The pre-trained model is fine-tuned on C-MTP (unlabeled) via contrastive learning, where it is learned to discriminate the paired texts from their negative samples":

```math
\min.\ \sum_{(p,q)} -\log \frac{e^{\langle \mathbf{e}_p, \mathbf{e}_q\rangle/\tau}}{e^{\langle \mathbf{e}_p, \mathbf{e}_q\rangle/\tau} + \sum_{Q'} e^{\langle \mathbf{e}_p, \mathbf{e}_{q'}\rangle/\tau}}.
```

"($`p`$ and $`q`$ are the paired texts, $`q' \in Q'`$ is a negative sample, $`\tau`$ is the temperature)." Negatives: "Instead of mining hard negative samples on purpose, we purely rely on in-batch negative samples [25] and resort to a big batch size (as large as 19,200)". §4.2 adds how: "we use a compound strategy of gradient checkpointing and cross-device embedding sharing [18], which results in a maximum batch size of 19,200."

**Stage 3 — task-specific fine-tuning.** On C-MTP (labeled), whose tasks "are of different types, whose impacts can be mutually contradicted", two strategies are used:
- **Instructions.** "we leverage instruction-based fine-tuning [7, 50] … For each text pair $`(p, q)`$, a task specific instruction $`I_t`$ is attached to the query side: $`q' \leftarrow q + I_t`$. The instruction is a verbal prompt, which specifies the nature of the task, e.g., "search relevant passages for the query"."
- **Hard negatives.** "in addition to the in-batch negative samples, one hard negative sample $`q'`$ is mined for each text pair $`(p, q)`$. The hard negative sample is mined from the task's original corpus, following the ANN-style sampling strategy in [61]."

The paper gives no learning rates, temperature value, training steps or hardware for any stage.

## Results

All numbers are from the ingested arXiv v5, read from the rendered pages; the PDF's text layer displaces Tables 2–5.

### Baselines (§4)

"Text2Vec-Chinese base and large; Luotuo; M3E base and large; multilingual E5 [53] and OpenAI text embedding ada 002." (The paper cites the multilingual E5 models to [53], its E5 reference.)

### Table 2 — Performance of various models on C-MTEB

| model | Dim | Retrieval | STS | Pair CLF | CLF | Re-rank | Cluster | Average |
|---|---|---|---|---|---|---|---|---|
| Text2Vec (base) | 768 | 38.79 | 43.41 | 67.41 | 62.19 | 49.45 | 37.66 | 48.59 |
| Text2Vec (large) | 1024 | 41.94 | 44.97 | 70.86 | 60.66 | 49.16 | 30.02 | 48.56 |
| Luotuo (large) | 1024 | 44.40 | 42.79 | 66.62 | 61.0 | 49.25 | 44.39 | 50.12 |
| M3E (base) | 768 | 56.91 | 50.47 | 63.99 | 67.52 | 59.34 | 47.68 | 57.79 |
| M3E (large) | 1024 | 54.75 | 50.42 | 64.30 | 68.20 | 59.66 | **48.88** | 57.66 |
| Multi. E5 (base) | 768 | 61.63 | 46.49 | 67.07 | 65.35 | 54.35 | 40.68 | 56.21 |
| Multi. E5 (large) | 1024 | 63.66 | 48.44 | 69.89 | 67.34 | 56.00 | 48.23 | 58.84 |
| OpenAI-Ada-002 | 1536 | 52.00 | 43.35 | 69.56 | 64.31 | 54.28 | 45.68 | 53.02 |
| BGE (small) | 512 | 63.07 | 49.45 | 70.35 | 63.64 | 61.48 | 45.09 | 58.28 |
| BGE (base) | 768 | 69.53 | 54.12 | 77.50 | 67.07 | 64.91 | 47.63 | 62.80 |
| BGE (large) | 1024 | **71.53** | **54.98** | **78.94** | **68.32** | **65.11** | 48.39 | **63.96** |

(Bold as printed.) The paper's readings (§4.1):
- "our models outperform existing Chinese text embeddings by large margins … The biggest improvements are on the retrieval task followed by STS, pair classification, and re-ranking." On classification and clustering: "Although the advantages for classification and clustering tasks are not as obvious, our performances are still on par or slightly better than the other most competitive models."
- Scaling: "the average performance improves from 58.28 to 63.96, when the embedding model is expanded from small to large", and "our small model is still empirically competitive despite its highly reduced model size, where the average performance is even higher than the large-scale option of many existing models."

**The Clustering column is the exception to "all aspects".** §1 says "BGE outperforms all previously Chinese text embedding models on all aspects of C-MTEB by large margins", but Table 2's own bold mark in the Cluster column is on M3E (large), 48.88, above BGE (large)'s 48.39 and every other BGE size. Classification is led by a small margin (68.32 for BGE (large) vs 68.20 for M3E (large)). §4.1's narrower wording ("on par or slightly better" for classification and clustering) is the one the table supports for classification; for clustering, "on par" fits and "slightly better" does not.

### Table 3 — Ablation of the training data, C-MTP, and the training recipe

| model | Dim | Retrieval | STS | Pair CLF | CLF | Re-rank | Cluster | Average |
|---|---|---|---|---|---|---|---|---|
| M3E (large) | 1024 | 54.75 | 50.42 | 64.30 | 68.20 | 59.66 | 48.88 | 57.66 |
| OpenAI-Ada-002 | 1536 | 52.00 | 43.35 | 69.56 | 64.31 | 54.28 | 45.68 | 53.02 |
| BGE-*pretrain* | 1024 | 63.90 | 47.71 | 61.67 | **68.59** | 60.12 | 47.73 | 59.00 |
| BGE w.o. pre-train | 1024 | 62.56 | 48.06 | 61.66 | 67.89 | 61.25 | 46.82 | 58.62 |
| BGE w.o. Instruct | 1024 | 70.55 | 53.00 | 76.77 | 68.58 | 64.91 | **50.01** | 63.40 |
| BGE-*finetune* | 1024 | **71.53** | **54.98** | **78.94** | 68.32 | **65.11** | 48.39 | **63.96** |

What the rows are, in the paper's words (§4.2):
- **BGE-*pretrain*** — the model after training on C-MTP (unlabeled), "called the intermediate checkpoint". (The name is the paper's; it refers to the output of stage 2, not of the stage-1 pre-training.)
- **BGE-*finetune*** — the model after further fine-tuning on C-MTP (labeled), "the final checkpoint". Its row is identical to BGE (large) in Table 2.
- **BGE w.o. pre-train** — "we replace the pre-trained text encoder with the widely used Chinese-RoBERTa", compared against BGE-*pretrain*.
- **BGE w.o. Instruct** — the final stage without instructions, compared against BGE-*finetune*.

The paper's readings:
- C-MTP (unlabeled): "Compared with other baselines like Text2Vec, M3E, and OpenAI text embedding, BGE-pretrain already achieves a higher average performance", with "a major impact on the embedding's retrieval quality", while "BGE-pretrain's performance is close to the baselines on the rest of the aspects, like STS and Clustering."
- C-MTP (labeled): "a jump in average performance from 59.0 (BGE-pretrain) to 63.96 (BGE-finetune)", and "Knowing that the text pairs in C-MTP (labeled) are mainly gathered from retrieval and NLI tasks, the most notable improvements are achieved on closely related tasks, namely retrieval, re-ranking, STS, and pair classification."
- Pre-training: "the using of pre-trained text encoder notably improves the retrieval capability, while preserving similar performances on other perspectives" (63.90 vs 62.56 retrieval; averages 59.00 vs 58.62).
- Instructions: the original method "gives rise to better average performance" (63.96 vs 63.40), with "more significant empirical advantages on retrieval, STS, pair classification, and re-rank". Table 3 also shows "w.o. Instruct" higher on Cluster (50.01 vs 48.39) and CLF (68.58 vs 68.32).

### Table 4 — Impact of batch size

| Task \ Batch Size | 256 | 2,048 | 19,200 |
|---|---|---|---|
| Retrieval | 57.25 | 60.96 | **63.90** |
| STS | 46.16 | 46.60 | **47.71** |
| Pair CLF | **62.02** | 61.91 | 61.67 |
| CLF | 65.71 | 67.42 | **68.59** |
| Re-rank | 58.59 | 59.98 | **60.12** |
| Cluster | **49.52** | 49.04 | 47.73 |
| Average | 56.43 | 57.92 | **59.00** |

The paper: "we observe consistent improvement in embedding quality with the expansion of batch size … The most notable improvement is achieved in retrieval performance. This is likely due to the fact that retrieval is usually performed over a large database, where embeddings need to be highly discriminative." The *average* rises at each step, but not every task does: Pair CLF and Cluster are highest at batch size 256. The 19,200 column is identical, cell for cell, to Table 3's BGE-*pretrain* row (this page's comparison; the caption does not say which checkpoint Table 4 reports). The text writes the middle setting as "bz: 256, 2028, 19,200"; the table header reads 2,048.

### Table 5 — Performance of English Models on MTEB

| Model Name | Dim. | Average | Retrieval | Cluster | Pair CLF | Re-rank | STS | Summarize | CLF |
|---|---|---|---|---|---|---|---|---|---|
| GTE (large) | 1024 | 63.13 | 52.22 | **46.84** | 85.00 | 59.13 | 83.35 | 31.66 | 73.33 |
| GTE (base) | 768 | 62.39 | 51.14 | 46.2 | 84.57 | 58.61 | 82.3 | 31.17 | 73.01 |
| E5 (large) | 1024 | 62.25 | 50.56 | 44.49 | 86.03 | 56.61 | 82.05 | 30.19 | 75.24 |
| Instructor-XL | 768 | 61.79 | 49.26 | 44.74 | 86.62 | 57.29 | 83.06 | 32.32 | 61.79 |
| E5 (base) | 768 | 61.5 | 50.29 | 43.80 | 85.73 | 55.91 | 81.05 | 30.28 | 73.84 |
| GTE (small) | 384 | 61.36 | 49.46 | 44.89 | 83.54 | 57.7 | 82.07 | 30.42 | 72.31 |
| OpenAI Ada 002 | 1536 | 60.99 | 49.25 | 45.9 | 84.89 | 56.32 | 80.97 | 30.8 | 70.93 |
| E5 (small) | 384 | 59.93 | 49.04 | 39.92 | 84.67 | 54.32 | 80.39 | 31.16 | 72.94 |
| ST5 (XXL) | 768 | 59.51 | 42.24 | 43.72 | 85.06 | 56.42 | 82.63 | 30.08 | 73.42 |
| MPNet (base) | 768 | 57.78 | 43.81 | 43.69 | 83.04 | 59.36 | 80.28 | 27.49 | 65.07 |
| SGPT Bloom (7.1B) | 4096 | 57.59 | 48.22 | 38.93 | 81.9 | 55.65 | 77.74 | **33.60** | 66.19 |
| BGE (small) | 384 | 62.17 | 51.68 | 43.82 | 84.92 | 58.36 | 81.59 | 30.12 | 74.14 |
| BGE (base) | 768 | 63.55 | 53.25 | 45.77 | 86.55 | 58.86 | 82.4 | 31.07 | 75.53 |
| BGE (large) | 1024 | **64.23** | **54.29** | 46.08 | **87.12** | **60.03** | **83.11** | 31.61 | **75.97** |

(Bold as printed.) "At the time of public release, our English BGE models achieved the state-of-the-art performance on the English MTEB benchmark [35] across its 56 datasets … we were able to notably advance the prior SOTA by an absolute 1.1 points in total average" — 64.23 against GTE (large)'s 63.13. The English BGE (small) has embedding dimension 384 here, against 512 for the Chinese BGE (small) in Table 2. The Instructor-XL row prints the same value, 61.79, for both Average and CLF; it is reproduced as printed.

The E5 rows here differ from the E5 paper's own MTEB averages as the vault's [src-e5-2022](src-e5-2022.md) page reports them (E5 large, base, small: 62.25, 61.5, 59.93 here; 61.4, 60.4, 58.9 in that paper's v2 Table 3). C-Pack does not say which E5 checkpoints or which MTEB version it evaluated, and neither source explains the difference; both are reproduced as printed.

## Figures
> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`); manifest: `wiki/source-figures/src-c-pack-2023/manifest.json`. The paper has **four** figures; Docling captured **three** (Figures 1, 2 and 4 — the manifest's file `fig-03-page-5.png` is Figure 4). **Figure 3 is a code listing and was not captured**; it is described below from the rendered PDF page (p.4) viewed at audit resolution, and no image of it is reproduced. Docling additionally detected 5 tables (Tables 1–5); the tables on this page follow the rendered PDF pages, not Docling.

- **Figure 1 — the four resources.** "Figure 1: C-Pack presents 4 critical resources to support general Chinese embedding: C-MTEB (comprehensive evaluation benchmark), C-MTP (massive training data), BGE (powerful pre-trained models), the entire-suite of training recipe."
  ![Figure 1 — a box labelled "General Chinese Text Embedding" with lines to five application icons above it (a chart, a magnifying glass over "Facts", speech bubbles, a globe with a search bar, a group of people); below a dashed line, four labelled boxes "C-MTEB", "C-MTP", "BGE" and "Recipe" with icons, an arrow pointing up to the central box, and the label "C-Pack"](../figures/src-c-pack-2023/fig-01-page-1.png)
  *Source: Xiao et al. (2023), "C-Pack: Packed Resources For General Chinese Embeddings", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The five application icons carry no caption labels in the figure; which applications they stand for is not stated.

- **Figure 2 — overview.** "Figure 2: Overview of C-Pack. C-MTEB is a benchmark for Chinese text embeddings. C-MTP is a large-scale Chinese embedding training dataset. BGE are state-of-the-art Chinese embedding models. The training recipe is shown at the bottom."
  ![Figure 2 — left: "C-MTEB (6 tasks, 35 datasets)" with dashed groups "Classisication (9 datasets)", "Clustering (4 datasets)", "Reranking (4 datasets)", "Retrieval (8 datasets)", "STS (8 datasets)" and "Pair CLF (2 datasets)", each listing dataset names; right: "C-MTP (16 sources, 100M pairs)" listing Wudao Corpora, Science Literature, Community QA (e.g., Zhihu), Wiki-Atomic-Edit, AmazonReviews-Zh "and 11 others", and "BGE (3 models)" listing BGE (large), BGE (base), BGE (small); bottom: a pipeline Web Corpora → Pre-Trained Model → C-MTP (unlabeled) → Intermediate Model → C-MTP (labeled) → Final Model, with stage labels "Pre-Training", "Massive Weakly Supervised Learning" and "Supervised Fine-tuning"](../figures/src-c-pack-2023/fig-02-page-3.png)
  *Source: Xiao et al. (2023), "C-Pack: Packed Resources For General Chinese Embeddings", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  Read precisely: the in-figure group title is spelled "Classisication" in the source. The in-figure label "16 sources" appears only in the figure; the text lists sources with "etc." and does not give a count. The pipeline labels call the second stage "Massive Weakly Supervised Learning", which §3.4 calls "General purpose fine-tuning".

- **Figure 3 — evaluation pipeline** *(not captured; described from the rendered p.4)*. "Figure 3: The evaluation pipeline of C-MTEB." The figure is an 11-line Python listing. Its in-figure code lines include "from C_MTEB import FlagDRESModel, ChineseTaskList", "model = C_MTEB.FlagDRESModel(model_name_or_path='bge')", "for task in C_MTEB.ChineseTaskList:", "evaluation = MTEB(tasks=[task])" and "evaluation.run(model, output_folder=f"zh_results/")". The quotations are in-figure code text, not caption text.
  *Source: Xiao et al. (2023), "C-Pack: Packed Resources For General Chinese Embeddings", Fig 3.*

- **Figure 4 — creating C-MTP.** "Figure 4: Creation of C-MTP."
  ![Figure 4 — a document icon labelled "Extraction" with arrows to four pair types "(Title, Body)", "(Question, Answer)", "(Paraphrase Answer)" and "(Topic, Review)", a brace leading to a funnel labelled "Filtering", and an arrow into a cylinder labelled "C-MTP"](../figures/src-c-pack-2023/fig-03-page-5.png)
  *Source: Xiao et al. (2023), "C-Pack: Packed Resources For General Chinese Embeddings", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The figure shows extraction and one filtering step; the text describes two filtering steps (general, then semantic filtering with Text2Vec-Chinese).

## Key innovation

1. **A package, not a method.** The contribution is the release of matched resources — benchmark, training data, models and recipe — for a language that, the paper says, lacked "well-prepared training resources" and "suitable benchmarks". The paper states: "Both Chinese and English datasets are the largest public release of training data for text embeddings" (abstract).
2. **C-MTEB**, a 35-dataset, 6-task Chinese benchmark with fixed per-task metrics and a shared evaluation pipeline, "established as a Chinese extension of MTEB".
3. **C-MTP**, ~100M mined pairs cleaned by a relevance-score threshold (Text2Vec-Chinese, 0.43), plus 838,465 labelled pairs, used in different training stages.
4. **An integrated recipe.** RetroMAE-style pre-training, contrastive learning with in-batch negatives at batch size up to 19,200, then instruction-prefixed multi-task fine-tuning with one mined hard negative per pair. Table 3 ablates the pre-training and the instructions; Table 4 the batch size.

## Lineage

**Grew out of**

- [MTEB](src-mteb-2022.md) (`muennighoff2023mteb`; method). For: C-MTEB. Kept: A benchmark that joins many datasets under several kinds of task for embeddings, with its evaluation settings. Changed: Chinese datasets collected and sorted into six kinds of task, with its own test pipeline. “The benchmark is established as a Chinese extension of MTEB.” (PDF p. 2)

**Source not named**

- C-MTP: the procedure for extracting and filtering text pairs has no named source.
- BGE: the paper does not say whether the encoders start from existing weights.

## Connections

- [src-mteb-2022](src-mteb-2022.md) (builds-on) MTEB: C-MTEB is a Chinese extension of MTEB, a benchmark that tests text embeddings on many kinds of task at once. It keeps MTEB's way of scoring classification and clustering and uses Chinese datasets.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: BGE uses a BERT-like architecture and pre-trains its text encoder specifically to produce embeddings.
- [src-mae-2021](src-mae-2021.md) (uses) MAE: The text model of C-Pack is first trained with RetroMAE, an earlier method for text in the style of the masked autoencoder (MAE): a damaged text is turned into numbers, from which a light decoder recovers the clean text.
- [src-roberta-2019](src-roberta-2019.md) (uses) RoBERTa: In one test the authors start BGE from a Chinese version of RoBERTa, a BERT model with improved training, instead of from their own pre-trained encoder. The comparison shows that their own pre-training helps in searching for texts.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (uses) Sentence-BERT: C-MTEB borrows Sentence-BERT’s scoring method for sentence similarity. It ranks sentence pairs by the similarity of their embeddings and measures how closely that ranking agrees with the reference judgements.
- [src-e5-2022](src-e5-2022.md) (compares-with) E5: E5 is another family of general text-embedding models, also trained on a very large collection of text pairs. The paper measures BGE against E5 in English and against its multilingual version in Chinese.
- [src-t5-2019](src-t5-2019.md) (compares-with) T5: Sentence-T5, a version of T5 that turns sentences into embeddings, is one of the models beside which the English BGE models are set. Of T5 itself the paper says that a general model gives better embeddings after special pretraining.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: Contrastive learning is one of the three stages in which BGE is trained: the model learns to tell the text that belongs to a given text from other texts that do not.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: BGE turns each text into a vector, a list of numbers that stands for its meaning, so that texts can be compared by the similarity of their vectors.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: After contrastive training on a large collection of unlabelled text pairs, BGE is fine-tuned for specific tasks using a smaller, higher-quality labelled collection.
- [src-bge-m3-2024](src-bge-m3-2024.md) (later-work) BGE-M3: A later paper that takes something from this work into its own.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (later-work) On-premise medical AI agents: A later paper that takes something from this work into its own.

## Common confusions

1. **C-Pack, C-MTEB, C-MTP, BGE.** C-Pack is the package; C-MTEB the benchmark; C-MTP the training data; BGE ("BAAI General Embeddings") the models. The arXiv listing's abstract names the model family "C-TEM" where the v5 PDF's abstract says "BGE" (see Open Questions Q2).
2. **C-MTP (unlabeled) vs C-MTP (labeled).** The unlabeled part (~100M pairs) is mined from web and public text and filtered automatically; the labeled part (838,465 pairs) comes from existing datasets, of which the paper says "most of the data is curated from human annotation". They are used in different stages: the unlabeled part in contrastive learning, the labeled part in task-specific fine-tuning.
3. **"BGE-pretrain" is not the output of the pre-training stage.** In Table 3, BGE-*pretrain* is "the intermediate checkpoint" produced after contrastive training on C-MTP (unlabeled) — the second stage. The first stage is the MAE-style (masked auto-encoder) pre-training on plain text, taken from RetroMAE, whose effect is ablated by "BGE w.o. pre-train". The paper also calls stage 2 "General purpose fine-tuning", although it trains on the unlabeled pairs.
4. **"Instruction-based fine-tuning" here is not instruction tuning of a chat model.** In C-Pack, a short task instruction $`I_t`$ (for example "search relevant passages for the query") is attached to the *query* side of each training pair while an embedding model is trained with a contrastive loss; the model produces vectors, not responses. *(Reading aid, not from the paper:)* the vault's [instruction-tuning](../concepts/instruction-tuning.md) page describes a different use of the word — fine-tuning a pretrained model's weights on (instruction, response) data so it learns to follow user instructions.
5. **"All aspects" vs the table.** §1's "outperforms … on all aspects of C-MTEB by large margins" is broader than Table 2 supports: M3E (large) has the best Cluster score (48.88 vs BGE (large)'s 48.39). §4.1 itself says classification and clustering are only "on par or slightly better".
6. **Bigger batches help on average, not on every task.** In Table 4, Pair CLF and Cluster are best at batch size 256; only the average and four of the six tasks rise to 19,200.
7. **Chinese and English BGE are different models.** Table 2's BGE (small) has dimension 512 and is scored on C-MTEB; Table 5's English BGE (small) has dimension 384 and is scored on MTEB. The same names and the same recipe do not make them the same models.
8. **"Parameters" for BGE are the paper's own figures.** §1 and §3.3 give 24M / 102M / 326M for small / base / large. These are not derived here from any other model's size.
9. **Filtering here is a threshold on a third-party model's score.** C-MTP's semantic filter drops a pair if Text2Vec-Chinese scores its relatedness "below the threshold" of 0.43. *(Reading aid, not from the paper:)* this differs from filters that use the model being trained to judge its own training data.

## Glossary terms
- **Text embedding** — "By representing texts with latent semantic vectors, text embedding can support various applications" (§1).
- **C-MTEB** — "Chinese Massive Text Embedding Benchmark"; 35 datasets, 6 task types.
- **C-MTP** — "Chinese Massive Text Pairs"; ~100M unlabeled + 838,465 labeled pairs.
- **BGE** — "BAAI General Embeddings"; small (24M), base (102M), large (326M).
- **MTEB** — the benchmark C-MTEB extends; the paper says it "integrates 56 datasets" (§1).
- **NDCG@10** — the retrieval main metric (§3.1, "the setting from BEIR [51]"). *(Reading aid, not from the paper:)* normalised discounted cumulative gain over the top 10 results.
- **MAP** — the re-ranking main metric (§3.1). *(Reading aid:)* mean average precision.
- **V-measure** — the clustering main metric (§3.1).
- **In-batch negatives** — "we purely rely on in-batch negative samples [25]". *(Reading aid, not from the paper:)* the other pairs in the same batch act as negatives.
- **Hard negative** — in stage 3, "one hard negative sample $`q'`$ is mined for each text pair", "from the task's original corpus, following the ANN-style sampling strategy in [61]".
- **Temperature τ** — "$`\tau`$ is the temperature"; *(reading aid, from the loss as written:)* it divides the similarity scores in the contrastive loss. The paper gives no value.
- **Cross-device embedding sharing** — with gradient checkpointing, the "compound strategy" that gives "a maximum batch size of 19,200" [18].
- **Semantic filtering** — dropping mined pairs whose Text2Vec-Chinese relatedness score is below 0.43.
- **RetroMAE-style pre-training** — encode a "polluted text" into an embedding and recover the clean text with a light-weight decoder.
- **Instruction ($`I_t`$)** — "a verbal prompt, which specifies the nature of the task", attached to the query side in stage 3.

## Quotes
- The gap: "there are neither well-prepared training resources nor suitable benchmarks to evaluate the generality." (§1)
- The benchmark's relation to MTEB: "The benchmark is established as a Chinese extension of MTEB." (§1)
- The headline, as printed in the v5 PDF abstract: "Our models outperform all prior Chinese text embeddings on C-MTEB by more than +10% upon the time of the release." (Abstract)
- On the filter: "Despite the simplicity, we find that it effectively removes the irrelevant text pairs when manually reviewing samples and leads to strong empirical performances for the models trained on C-MTP (unlabeled)." (§3.2)
- On negatives: "Instead of mining hard negative samples on purpose, we purely rely on in-batch negative samples [25] and resort to a big batch size (as large as 19,200) to improve the discriminativeness of the embedding." (§3.4)
- On labelled data: "This indicates that a mixture of high-quality and diversified labeled data is able to bring forth substantial and comprehensive improvements for a pre-trained embedding model." (§4.2)
- On the English models: "At the time of public release, our English BGE models achieved the state-of-the-art performance on the English MTEB benchmark [35] across its 56 datasets." (§4.1)

## Open Questions

**Q1 — `paradigm: contrastive` is a taxonomy call.** BGE's recipe has three stages: MAE-style pre-training on plain text (a reconstruction objective), contrastive learning on C-MTP (unlabeled) — which Figure 2 labels "Massive Weakly Supervised Learning" — and supervised, instruction-prefixed fine-tuning on C-MTP (labeled), whose loss is not written out but which keeps "in-batch negative samples" and adds mined hard negatives. The enum admits one value. `contrastive` is chosen because it names the stage trained on the 100M pairs and the one contrastive loss the paper writes out; `self-supervised` is not the paper's word for any stage (it calls the stage-2 training "weakly supervised"), and `supervised` fits stage 3 only.

**Q2 — what the "+10%" is relative to, and a version difference in the abstract.** The v5 PDF's abstract says BGE outperforms "all prior Chinese text embeddings on C-MTEB by more than +10% upon the time of the release". The abstract shown on the arXiv listing when fetched on 2026-09-25 reads instead "by up to +10%" and names the model family "C-TEM". Which version that listing text belongs to was not established. The paper does not say whether "+10%" is absolute or relative, which baseline it is measured against, or which C-MTEB scores it uses. *This page's own arithmetic, not a figure from the paper:* in Table 2, BGE (large)'s average (63.96) exceeds the best other average listed (Multi. E5 (large), 58.84) by 5.12 points. The "+10%" is reproduced as printed and not reconciled here.

**Q3 — small inconsistencies in the source, reproduced as printed.** The §4.2 text gives the middle batch size as "2028"; Table 4's header reads "2,048". §1 says "BEIR [51] provides a collection of 18 to evaluate …" with the noun missing, and the vault's E5 page reports BEIR as "a collection of 19 information retrieval datasets". §1 ends "we conclude our work in Section ??". §3.2 calls the labelled data "about 1 million paired texts" and then gives 838,465. Table 5 prints 61.79 as both Instructor-XL's Average and its CLF score. Table 5's STS column prints BGE (large)'s 83.11 in bold, although GTE (large) has 83.35 in the same column. §3.4 uses the symbol $`q'`$ for three different things: a stage-2 negative sample, the instruction-augmented query ($`q' \leftarrow q + I_t`$), and the stage-3 hard negative. §2's list of "well-known works" cites "E5 [52]", but reference [52] is SimLM; E5 is reference [53], as §1 cites it. None of these is corrected here.

**Q4 — which checkpoint does Table 4 report?** Table 4's 19,200 column equals Table 3's BGE-*pretrain* row in every cell, which suggests the batch-size ablation was run at the intermediate (stage-2) checkpoint; the caption and text do not state this, so it remains this page's inference.

**Q5 — how much did the relevance filter matter?** The semantic filter's threshold (0.43) was chosen "empirically", and its only reported evaluation is manual review of samples plus the overall performance of models trained on the filtered data. No ablation of the filter, or of the threshold, is reported.

**Q6 — self-reported, time-bound adoption figures.** The download, star and submission counts, and the description of C-MTEB as "the most popular and authoritative benchmark for Chinese text embeddings", are the authors' own statements about their project. Only the download count is dated ("(2024-04)"); the star count is undated and the submission count is introduced with "So far".

