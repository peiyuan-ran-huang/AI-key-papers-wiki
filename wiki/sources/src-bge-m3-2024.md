---
title: "M3-Embedding (BGE-M3): multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation"
type: source
tags: [NLP, transformer, text-embedding, retrieval, dense-retrieval, sparse-retrieval, multi-vector, knowledge-distillation, multilingual, long-document, contrastive, fine-tuning]
created: 2026-09-25
last_updated: 2026-12-28
status: cross-verified
sources: [chen2024m3embedding]
citation_key: chen2024m3embedding
arxiv_id: "2402.03216"
doi: "10.18653/v1/2024.findings-acl.137"
year: 2024
category: nlp
architecture_family: transformer   # taxonomy bucket: §3.3 the text encoder is "an XLM-RoBERTa (Conneau et al., 2020a) model adapted by RetroMAE (Xiao et al., 2022) method"; App. B.1 names the checkpoint huggingface.co/FacebookAI/xlm-roberta-large.
paradigm: contrastive   # taxonomy bucket: every stage trains with an InfoNCE-form loss (§3.3, Eq. 2) — stage 1 "in the basic form of contrastive learning", stage 2 with self-knowledge distillation added. See Open Questions Q1.
task: [text-embedding, retrieval]
venue: "Findings of the Association for Computational Linguistics: ACL 2024 (Bangkok, Thailand and virtual meeting), pp. 2318–2335, DOI 10.18653/v1/2024.findings-acl.137. arXiv 2402.03216 v1 5 Feb 2024; the ingested PDF is arXiv v5 (12 Dec 2025)."
key_innovation: One text-embedding model (M3-Embedding, built on XLM-RoBERTa) that supports more than 100 working languages, inputs up to 8,192 tokens, and three retrieval functions at once — dense, lexical (sparse) and multi-vector — trained jointly by "self-knowledge distillation", in which the combined score of the three functions serves as the teacher for each of them.
lineage: [conneau2020xlmr]
audit_scope: facts-and-teaching
audited_on: 2026-09-25
audited_by: paper-audit-v0.14.0
cross_model_verified_by: codex(gpt-6-sol)
cross_model_verified_on: 2026-09-25
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-09-25, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# M3-Embedding (BGE-M3): multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation

## TL;DR
M3-Embedding, from BAAI and the University of Science and Technology of China, is a single text-embedding model that the paper describes as versatile in three ways: **multi-linguality** ("more than 100 working languages", with both same-language and cross-language retrieval), **multi-functionality** (it produces the scores for three retrieval methods at once: dense, lexical/sparse and multi-vector), and **multi-granularity** (inputs "from short sentences to long documents of up to 8,192 tokens"). Its main training idea is **self-knowledge distillation**: a weighted sum of the three retrieval scores is used as a teacher signal for each of the three. The paper also optimises batching so that long inputs can still be trained with large batches, and curates training data from three sources, including 1.2 billion unsupervised text pairs. On MIRACL (18 languages), MKQA (25 languages, cross-lingual) and MLDR (13 languages, long documents), the combination of all three retrieval methods ("All") has the highest average score among the models the paper compares.

## 🎓 For the newcomer

**Intuition.** A search system can compare a query with a document in different ways. **Dense retrieval** squeezes each text into one vector and compares the two vectors. **Lexical (sparse) retrieval** looks at which terms the query and document share (in the paper "a term is corresponding to a token") and how important each shared term is — the classic keyword-search idea. **Multi-vector retrieval** keeps one vector per token and matches every query token against its best-matching document token. Usually each of these needs its own model. M3-Embedding computes all three from the same encoder's output (that one forward pass serves all three is this page's reading of §3.2, where every score is computed from the same hidden states), and on the paper's benchmarks combining the three scores gives a higher average score than any one alone — though not in every language. It trains the three together by letting their combined score act as a "teacher" that each individual score is pulled towards. The paper calls this self-knowledge distillation. Here the teacher is built from the model's own three scores, whereas the knowledge distillation the paper cites uses soft labels "from another ranking model".

**Prerequisites.**
- [embedding-space](../concepts/embedding-space.md) — what it means to represent a text as a vector and compare vectors.
- [contrastive-learning](../concepts/contrastive-learning.md) — the training principle behind every stage: score the matching passage higher than non-matching ones.
- [softmax](../concepts/softmax.md) — the teacher and student scores in the distillation loss are passed through a softmax (Eq. 5).
- [fine-tuning](../concepts/fine-tuning.md) — the second training stage, on labelled and synthetic data.
- **Knowledge distillation**, **InfoNCE**, **nDCG@10**, **Recall@100** — see `## Glossary terms`.

**Analogy** *(an analogy, not a claim from the paper)*. Think of three different screening tests for the same condition — say a questionnaire, a blood marker and an imaging score — run on the same patient in one visit. A **combined score** from all three is usually more accurate than any single test. Self-knowledge distillation is like re-calibrating each single test against the combined score, so that each test on its own gets closer to what the combination would say.

Where the analogy breaks:
1. **The three "tests" share one body.** All three scores come from the same network's outputs, so improving one changes the shared representation the others use. In the analogy the three tests are physically separate.
2. **The combined score is not a gold standard.** It is a weighted sum of the three scores with fixed weights (Eq. 3), not an independent reference measurement; the paper's justification is "the principle of ensemble learning".
3. **The weights are chosen by hand.** The training weights are set to $`w_1=1`$, $`w_2=0.3`$, $`w_3=1`$ (§3.3), and the paper uses different weights for retrieval on different benchmarks.

**Why it mattered.** *In-source*: the paper argues that existing embedding models were limited in three ways at once — "most of the embedding models are tailored only for English", "the existing embedding models are usually trained for one single retrieval functionality", and "most of the embedding models can only support short inputs" — and presents M3-Embedding as addressing all three. The authors state that "The model, code, and data is publicly available" (footnote 1, github.com/FlagOpen/FlagEmbedding).

*Beyond the source, flagged as such*: nothing in this paper can establish what later work did with it, and no claim about later adoption is made here.

## Background

§1 states the three limitations quoted above. §2 reviews three lines of prior work:
- **General text embeddings.** Progress is attributed to pre-trained language models, to contrastive learning, "especially the improvement of negative sampling", and to "the exploitation of knowledge distillation". The paper lists "Contriever (Izacard et al., 2022), LLM-Embedder (Zhang et al., 2023a), E5 (Wang et al., 2022), BGE (Xiao et al., 2023), SGPT (Muennighoff, 2022), and Open Text Embedding (Neelakantan et al., 2022)" as impactful methods.
- **Neural retrieval.** Dense retrieval, where the encoder's outputs "are aggregated (e.g., via [CLS] or mean-pooling)"; multi-vector retrieval, "which applies fine-grained interactions for the text encoder's outputs"; and lexical retrieval, where embeddings "can also be transformed into term weights". The paper states: "Typically, the above retrieval methods are realized by different embedding models. To the best of our knowledge, no existing method is able to unify all these functionalities."
- **Multi-linguality.** Multilingual encoders (mBERT, mT5, XLM-R), multilingual datasets (MIRACL, mMARCO, Mr. TyDi, MKQA) and multilingual embedding models (mDPR, mContriever, mE5), with "the notable gap with English models and the huge imbalance between different languages".

## Method

The formal goal (§3): given a query $`q`$ in language $`x`$, retrieve a document $`d`$ in language $`y`$ from corpus $`D^y`$: $`d^y \leftarrow fn^*(q^x, D^y)`$, where $`fn^*`$ is dense, lexical or multi-vector retrieval and $`y`$ may equal $`x`$.

### Training data (§3.1, Tables 7–8)

Three sources, "applied to different training stages":
1. **Unsupervised data** — "rich-semantic structures, e.g., title-body, title-abstract, instruction-output, etc." extracted from Wikipedia, S2ORC, xP3, mC4, CC-News and "the well-curated data from MTP (Xiao et al., 2023)", plus parallel sentences from the translation datasets NLLB and CCMatrix. "The raw data is filtered to remove potential bad contents and low-relevance samples. In total, it brings in 1.2 billion text pairs of 194 languages and 2655 cross-lingual correspondences."
2. **Fine-tuning data from labelled corpora** — 8 English datasets (HotpotQA, TriviaQA, NQ, MS MARCO, COLIEE, PubMedQA, SQuAD, and NLI data from SimCSE), 7 Chinese datasets (DuReader, mMARCO-ZH, T2-Ranking, LawGPT, CMedQAv2, NLI-zh, LeCaRDv2), and for other languages the training data of Mr. TyDi and MIRACL.
3. **Synthetic data (MultiLongDoc)** — lengthy articles sampled from Wikipedia, Wudao and mC4; paragraphs chosen at random; "Then we use GPT-3.5 to generate questions based on these paragraphs. The generated question and the sampled article constitute a new text pair". Appendix A.2 gives the prompt.

**Table 8 — Specification of training data** (transcribed from the rendered p.15):

| Part | Data source | Language | Size |
|---|---|---|---|
| Unsupervised | MTP | EN, ZH | 291.1M |
| Unsupervised | S2ORC, Wikipeida | EN | 48.3M |
| Unsupervised | xP3, mC4, CC-News | Multi-Lingual | 488.4M |
| Unsupervised | NLLB, CCMatrix | Cross-Lingual | 391.3M |
| Unsupervised | CodeSearchNet | Text-Code | 344.1K |
| Unsupervised | Total | – | 1.2B |
| Fine-tuning | MS MARCO, HotpotQA, NQ, NLI, etc. | EN | 1.1M |
| Fine-tuning | DuReader, T²-Ranking, NLI-zh, etc. | ZH | 386.6K |
| Fine-tuning | MIRACL, Mr.TyDi | Multi-Lingual | 88.9K |
| Fine-tuning | MultiLongDoc | Multi-Lingual | 41.4K |

("Wikipeida" as printed.) MultiLongDoc (Table 7) covers 13 languages with 41,434 training, 2,600 dev and 3,800 test examples and a 493,709-document corpus in total; its "Avg. Length of Docs" is 4,737 (Table 7 gives no unit).

### The three retrieval functions (§3.2)

- **Dense.** The normalized hidden state of "[CLS]": $`e_q = norm(\mathbf{H_q}[0])`$, likewise $`e_p`$; score $`s_{dense} \leftarrow \langle e_p, e_q\rangle`$.
- **Lexical.** For each term $`t`$ ("a term is corresponding to a token in our work"), a weight $`w_{q_t} \leftarrow \text{Relu}(\mathbf{W}_{lex}^T \mathbf{H_q}[i])`$ with $`\mathbf{W}_{lex} \in \mathcal{R}^{d\times 1}`$. "If a term t appears multiple times in the query, we only retain its max weight." Score: $`s_{lex} \leftarrow \sum_{t\in q\cap p}(w_{q_t} * w_{p_t})`$ over the terms the query and passage share.
- **Multi-vector.** $`E_q = norm(\mathbf{W}_{mul}^T \mathbf{H_q})`$, $`E_p = norm(\mathbf{W}_{mul}^T \mathbf{H_p})`$, $`\mathbf{W}_{mul} \in \mathbb{R}^{d\times d}`$. "Following ColBert (Khattab and Zaharia, 2020), we use late-interaction": $`s_{mul} \leftarrow \frac{1}{N}\sum_{i=1}^{N}\max_{j=1}^{M} E_q[i]\cdot E_p^T[j]`$, with $`N`$ and $`M`$ the query and passage lengths.

**Hybrid retrieval.** Candidates are retrieved by each method ("the multi-vector method can be exempted from this step due to its heavy cost"), then re-ranked by

```math
s_{rank} \leftarrow w_1\cdot s_{dense} + w_2\cdot s_{lex} + w_3\cdot s_{mul} \quad (1)
```

"where the values of $`w_1`$, $`w_2`$ and $`w_3`$ depend on the downstream scenario."

### Self-knowledge distillation (§3.3)

Each function is trained with the InfoNCE loss

```math
\mathcal{L}_{s(\cdot)} = -\log\frac{\exp(s(q,p^*)/\tau)}{\sum_{p\in\{p^*,P'\}}\exp(s(q,p)/\tau)} \quad (2)
```

where $`p^*`$ and $`P'`$ are the positive and negative samples. The paper argues that "The training objectives of different retrieval methods can be mutually conflicting", and that, "based on the principle of ensemble learning (Bühlmann, 2012)", the three predictions "can be integrated as a more accurate relevance score given their heterogeneous nature". The steps:
- Integrated score: $`s_{inter} \leftarrow w_1\cdot s_{dense} + w_2\cdot s_{lex} + w_3\cdot s_{mul}`$ (3).
- Loss without distillation: $`\mathcal{L} \leftarrow (\lambda_1\cdot\mathcal{L}_{dense} + \lambda_2\cdot\mathcal{L}_{lex} + \lambda_3\cdot\mathcal{L}_{mul} + \mathcal{L}_{inter})/4`$ (4).
- Distillation: "we simply employ the integration score $`s_{inter}`$ as the teacher", with $`\mathcal{L}'_* \leftarrow -p(s_{inter}) * \log p(s_*)`$ (5), where "$`p(\cdot)`$ is the softmax activation" and $`s_*`$ is any of $`s_{dense}`$, $`s_{lex}`$, $`s_{mul}`$; then $`\mathcal{L}' \leftarrow (\lambda_1\cdot\mathcal{L}'_{dense} + \lambda_2\cdot\mathcal{L}'_{lex} + \lambda_3\cdot\mathcal{L}'_{mul})/3`$ (6).
- Final loss: $`\mathcal{L}_{final} \leftarrow (\mathcal{L} + \mathcal{L}')/2`$.

The paper motivates the teacher idea with prior work: "the training quality of embedding model can benefit from knowledge distillation, which takes advantage of fine-grained soft labels from another ranking model (Hofstätter et al., 2021)".

**Two-stage training (Figure 2).** "In the first place, the text encoder (an XLM-RoBERTa (Conneau et al., 2020a) model adapted by RetroMAE (Xiao et al., 2022) method) is pre-trained with the massive unsupervised data, where only the dense retrieval is trained in the basic form of contrastive learning. The self-knowledge distillation is applied to the second stage, where the embedding model is fine-tuned to establish the three retrieval functionalities." Because "The random initialization of $`\mathbf{W}_{lex}`$ led to poor $`s_{lex}`$ accuracy and high $`\mathcal{L}_{lex}`$ at the beginning of the training", the paper sets $`w_1=1`$, $`w_2=0.3`$, $`w_3=1`$, $`\lambda_1=1`$, $`\lambda_2=0.1`$ and $`\lambda_3=1`$ during training. Labelled and synthetic data are used in the second stage, "where hard negative samples are introduced for each query following the ANCE method (Xiong et al., 2020)".

### Efficient batching (§3.4, Figure 3, App. B.3)

Large batches give many in-batch negatives, but long inputs limit batch size. The paper's measures:
- training data is "grouped by sequence length", and each mini-batch is sampled from one group, which "significantly reduces sequence padding";
- "the random seed is always fixed" when sampling for different GPUs, for load balance;
- long-sequence mini-batches are split into sub-batches encoded one at a time with gradient checkpointing (Chen et al., 2016), and the embeddings are gathered. Of this split-batch step the paper says: "This method can significantly increase the batch size. For example, when processing text with a length of 8192, the batch size can be increased by more than 20 times.";
- embeddings from different GPUs are broadcast, "which notably expands the scale of in-bath negative samples" ("in-bath" as printed).

**Table 10** (maximum batch size per device, transcribed from the rendered p.16) compares training without and with split-batch only: without split-batch 262 / 25 / 6 at max length 1024 / 4096 / 8192; with split-batch 855 / 258 / 130. Length grouping (less padding) and cross-GPU broadcasting (more in-batch negatives) are not part of that comparison.

**MCLS (Multi-CLS)** — for users without long-document data or compute: "we insert a "[CLS]" for each 256 tokens", and the document embedding is "obtained by averaging the last hidden states of all CLS tokens" (App. B.2). It is applied "during inference" without extra training.

### Implementation details (App. A.1, B.1)

- **RetroMAE adaptation of the encoder:** "a further pre-trained XLM-RoBERTa" (footnote 8: xlm-roberta-large), max position extended to 8192; data from Pile, Wudao and mC4, "184 million text samples from these sources, covering 105 languages"; learning rate $`7\times10^{-5}`$, batch size 32 with gradient accumulation over 16 steps, 32 A100 (40GB) GPUs, 20,000 steps.
- **Unsupervised pre-training:** max length 512 (query) and 8192 (passage); learning rate $`5\times10^{-5}`$, warmup ratio 0.1, weight decay 0.01; 25,000 steps; batch sizes by length range (Table 9: from 67,200 for lengths 0–500 down to 9,984 for 7000–8192); 96 A800 (80GB) GPUs.
- **Fine-tuning:** 7 negatives per query; batch sizes from 1,152 (0–500) down to 192 (7000–8192) (Table 9); "approximately 6000 steps to perform warm-up on dense embedding, sparse embedding and multi-vectors", then unified training with self-knowledge distillation; 24 A800 (80GB) GPUs.
- **Long-text shuffling:** to stop the model relying on the first sentences of long texts, the text is divided into three segments whose order is shuffled, "with a probability of 0.2%".

## Results

All numbers are from the ingested arXiv v5, read from the rendered pages. The baselines are BM25 (using the XLM-RoBERTa tokenizer, "To make the BM25 and M3 more comparable"), mDPR, mContriever, mE5$`_{large}`$, E5$`_{mistral-7b}`$ and OpenAI's Text-Embedding-3-Large ("OpenAI-3"), with further long-document baselines in Tables 3–4.

**Evaluation settings (§4.1–4.3).** Dense retrieves top-1000 candidates with Faiss; Sparse retrieves top-1000 with Lucene; Multi-vec re-ranks the top-200 dense candidates; Dense+Sparse re-ranks the union of the dense and sparse top-1000 with $`w=(1, 0.3, 0)`$; All re-ranks the top-200 dense candidates with $`w=(1, 0.3, 1)`$. MKQA uses the same weights. MLDR uses $`w=(0.2, 0.8, 0)`$ for Dense+Sparse and $`w=(0.15, 0.5, 0.35)`$ for All.

### Table 1 — Multi-lingual retrieval on the MIRACL dev set (nDCG@10)

| Model | Avg | ar | bn | en | es | fa | fi | fr | hi | id | ja | ko | ru | sw | te | th | zh | de | yo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 31.9 | 39.5 | 48.2 | 26.7 | 7.7 | 28.7 | 45.8 | 11.5 | 35.0 | 29.7 | 31.2 | 37.1 | 25.6 | 35.1 | 38.3 | 49.1 | 17.5 | 12.0 | 56.1 |
| mDPR | 41.8 | 49.9 | 44.3 | 39.4 | 47.8 | 48.0 | 47.2 | 43.5 | 38.3 | 27.2 | 43.9 | 41.9 | 40.7 | 29.9 | 35.6 | 35.8 | 51.2 | 49.0 | 39.6 |
| mContriever | 43.1 | 52.5 | 50.1 | 36.4 | 41.8 | 21.5 | 60.2 | 31.4 | 28.6 | 39.2 | 42.4 | 48.3 | 39.1 | 56.0 | 52.8 | 51.7 | 41.0 | 40.8 | 41.5 |
| mE5$`_{large}`$ | 66.6 | 76.0 | 75.9 | 52.9 | 52.9 | 59.0 | 77.8 | 54.5 | 62.0 | 52.9 | 70.6 | 66.5 | 67.4 | 74.9 | 84.6 | 80.2 | 56.0 | 56.4 | 78.3 |
| E5$`_{mistral-7b}`$ | 63.4 | 73.3 | 70.3 | 57.3 | 52.2 | 52.1 | 74.7 | 55.2 | 52.1 | 52.7 | 66.8 | 61.8 | 67.7 | 68.4 | 73.9 | 74.0 | 54.0 | 54.1 | 79.7 |
| OpenAI-3 | 54.9 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| M3 Dense | 69.2 | 78.4 | 80.0 | 56.9 | 56.1 | 60.9 | 78.6 | 58.3 | 59.5 | 56.1 | 72.8 | 69.9 | 70.1 | 78.7 | 86.2 | 82.6 | 62.7 | 56.7 | 81.8 |
| M3 Sparse | 53.9 | 67.1 | 68.9 | 43.8 | 38.6 | 45.1 | 65.4 | 35.3 | 48.2 | 48.9 | 56.1 | 61.5 | 44.5 | 57.9 | 79.1 | 70.9 | 36.1 | 32.5 | 70.0 |
| M3 Multi-vec | 70.5 | 79.6 | 81.0 | 59.3 | 57.8 | 62.0 | 80.1 | 59.4 | 61.5 | 58.3 | 74.5 | 71.2 | 71.2 | 79.1 | 87.9 | 83.0 | 63.7 | 58.0 | 82.4 |
| M3 Dense+Sparse | 70.4 | 79.6 | 80.7 | 58.8 | 58.1 | 62.3 | 79.7 | 58.0 | 62.9 | 58.3 | 73.9 | 71.2 | 69.8 | 78.5 | 87.2 | 83.1 | 63.5 | 57.7 | 83.3 |
| M3 All | **71.5** | **80.2** | **81.5** | **59.6** | **59.7** | **63.4** | **80.4** | **61.2** | **63.3** | **59.0** | **75.2** | **72.1** | **71.7** | **79.6** | **88.1** | **83.7** | **64.9** | **59.8** | **83.5** |

(Bold as printed: the whole All row.) OpenAI-3 has only an average. The paper's readings (§4.1): Dense "not only outperforms other baseline methods in the average performance, but also maintains a consistent empirical advantage in most of individual languages"; compared with E5$`_{mistral-7b}`$, "which leverages a much larger Mistral-7B model as the text encoder and specifically trained with English data, our method is able to produce a similar result in English and notably higher results in the other languages"; Sparse "outperforms the typical BM25 methods in all languages"; "the collaboration of all three methods (All) brings forth the best performance."

### Table 2 — Cross-lingual retrieval on MKQA (Recall@100), average row

Queries in 25 non-English languages retrieve passages from the English Wikipedia corpus ("the well-processed corpus offered by the BEIR").

| | BM25 | mDPR | mContriever | mE5$`_{large}`$ | E5$`_{mistral-7b}`$ | OpenAI-3 | Dense | Sparse | Multi-vec | Dense+Sparse | All |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Avg | 39.9 | 60.6 | 67.9 | 70.9 | 70.1 | 69.5 | 75.1 | 45.3 | 75.3 | 75.3 | **75.5** |

Only the average row is reproduced here. The paper says the collaboration of methods leads "to the best empirical performance of cross-lingual retrieval", and adds that "the performance gaps are not as significant as MIRACL, where competitive baselines like E5$`_{mistral-7b}`$ is able to produce similar or even better results on some of the testing languages. However, the baselines are prone to bad performances in many other languages, especially the low-resource languages, such as ar, km, he, etc." *This page's own count from Table 2, not a figure from the paper:* a baseline scores higher than M3 All in 10 of the 25 languages (E5$`_{mistral-7b}`$ in da, de, es, fr, it, nl, pl, pt and sv; mE5$`_{large}`$ in ru), and the best baseline ties M3 All in hu and no. The paper also notes that Sparse "performs badly compared with other methods" here, "because there are only very limited co-existed terms for cross-lingual retrieval".

### Table 3 — Multilingual long-document retrieval on the MLDR test set (nDCG@10)

| Model | Max Length | Avg | ar | de | en | es | fr | hi | it | ja | ko | pt | ru | th | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 8192 | 53.6 | 45.1 | 52.6 | 57.0 | 78.0 | 75.7 | 43.7 | 70.9 | 36.2 | 25.7 | 82.6 | 61.3 | 33.6 | 34.6 |
| mDPR | 512 | 23.5 | 15.6 | 17.1 | 23.9 | 34.1 | 39.6 | 14.6 | 35.4 | 23.7 | 16.5 | 43.3 | 28.8 | 3.4 | 9.5 |
| mContriever | 512 | 31.0 | 25.4 | 24.2 | 28.7 | 44.6 | 50.3 | 17.2 | 43.2 | 27.3 | 23.6 | 56.6 | 37.7 | 9.0 | 15.3 |
| mE5$`_{large}`$ | 512 | 34.2 | 33.0 | 26.9 | 33.0 | 51.1 | 49.5 | 21.0 | 43.1 | 29.9 | 27.1 | 58.7 | 42.4 | 15.9 | 13.2 |
| E5$`_{mistral-7b}`$ | 8192 | 42.6 | 29.6 | 40.6 | 43.3 | 70.2 | 60.5 | 23.2 | 55.3 | 41.6 | 32.7 | 69.5 | 52.4 | 18.2 | 16.8 |
| text-embedding-ada-002 | 8191 | 32.5 | 16.3 | 34.4 | 38.7 | 59.8 | 53.9 | 8.0 | 46.5 | 28.6 | 20.7 | 60.6 | 34.8 | 9.0 | 11.2 |
| jina-embeddings-v2-base-en | 8192 | - | - | - | 37.0 | - | - | - | - | - | - | - | - | - | - |
| M3 Dense | 8192 | 52.5 | 47.6 | 46.1 | 48.9 | 74.8 | 73.8 | 40.7 | 62.7 | 50.9 | 42.9 | 74.4 | 59.5 | 33.6 | 26.0 |
| M3 Sparse | 8192 | 62.2 | 58.7 | 53.0 | 62.1 | 87.4 | 82.7 | 49.6 | 74.7 | 53.9 | 47.9 | 85.2 | 72.9 | 40.3 | 40.5 |
| M3 Multi-vec | 8192 | 57.6 | 56.6 | 50.4 | 55.8 | 79.5 | 77.2 | 46.6 | 66.8 | 52.8 | 48.8 | 77.5 | 64.2 | 39.4 | 32.7 |
| M3 Dense+Sparse | 8192 | 64.8 | 63.0 | 56.4 | **64.2** | **88.7** | **84.2** | **52.3** | **75.8** | 58.5 | 53.1 | **86.0** | **75.6** | 42.9 | **42.0** |
| M3 All | 8192 | **65.0** | **64.7** | **57.9** | 63.8 | 86.8 | 83.9 | 52.2 | 75.5 | **60.1** | **55.7** | 85.4 | 73.8 | **44.7** | 40.0 |
| Dense-w.o.long | 8192 | 41.2 | 35.4 | 35.2 | 37.5 | 64.0 | 59.3 | 28.8 | 53.1 | 41.7 | 29.8 | 63.5 | 51.1 | 19.5 | 16.5 |
| Dense-w.o.long (MCLS) | 8192 | 45.0 | 37.9 | 43.3 | 41.2 | 67.7 | 64.6 | 32.0 | 55.8 | 43.4 | 33.1 | 67.8 | 52.8 | 27.2 | 18.2 |

(Bold as printed.) The paper's readings (§4.3): "M3 (Sparse) turns out to be a more effective method for long document retrieval, which achieves another about 10 points improvement over the dense method" (62.2 vs 52.5); multi-vector "brings 5.1+ points improvement over M3 (Dense)" (57.6 vs 52.5); the combination "leads to a remarkable average performance of 65.0". Removing the long-document data from fine-tuning ("w.o. long"), the dense method "can still outperform the majority of baselines, which indicates that its empirical advantage has been well established during the pre-training stage", and "MCLS can significantly improve the performance of document retrieval without training (41.2 → 45.0)".

### Table 4 — NarrativeQA (nDCG@10)

| Model | Max Length | nDCG@10 |
|---|---|---|
| mDPR | 512 | 16.3 |
| mContriever | 512 | 23.3 |
| mE5$`_{large}`$ | 512 | 24.2 |
| E5$`_{mistral-7b}`$ | 8192 | 49.9 |
| text-embedding-ada-002 | 8191 | 41.1 |
| text-embedding-3-large | 8191 | 51.6 |
| jina-embeddings-v2-base-en | 8192 | 39.4 |
| M3 Dense | 8192 | 48.7 |
| M3 Sparse | 8192 | 57.5 |
| M3 Multi-vec | 8192 | 55.4 |
| M3 Dense+Sparse | 8192 | 60.1 |
| M3 All | 8192 | **61.7** |

NarrativeQA is "only for English". The paper says "we can make a similar observation as MLDR", and that "with the growth of sequence length, our method gradually expands its advantage over baseline methods (Figure 5)".

### Tables 5–6 — Ablations on the MIRACL dev set (nDCG@10)

| Table 5 | Dense | Sparse | Multi-vec |
|---|---|---|---|
| M3-w.skd | 69.2 | 53.9 | 70.5 |
| M3-w.o.skd | 68.7 | 36.7 | 69.3 |

"M3-w.o.skd" disables distillation and trains "each retrieval method … independently". The paper: M3-w.skd "is able to achieve better performances than the ablation method in all settings, i.e., Dense, Sparse, Multi-vec. Notably, the impact is more pronounced for sparse retrieval. Such a result also reflects the incompatibility between dense and sparse retrieval methods." *This page's reading of Appendix Table 14, not a statement from the paper:* "all settings" holds for the three averages; per language, M3-w.o.skd's Dense is higher in one language (zh: 63.0 vs 62.7).

| Table 6 — Model (Dense) | MIRACL |
|---|---|
| Fine-tune | 60.5 |
| RetroMAE + Fine-tune | 66.1 |
| RetroMAE + Unsup + Fine-tune | 69.2 |

"Fine-tuning indicates the direct fine-tuning from XLM-RoBERTA"; the other rows add the RetroMAE step and then unsupervised pre-training. The paper: "RetroMAE can significantly improve the retrieval performance, and pre-training on unsupervised data can further enhance the retrieval quality of the embedding model."

### Table 11 — BM25 with different tokenizers (App. C.2)

| Method | Tokenizer | MIRACL | MKQA | MLDR |
|---|---|---|---|---|
| BM25 | Analyzer | 38.5 | 40.9 | 64.1 |
| BM25 | XLM-R | 31.9 | 39.9 | 53.6 |
| M3 (Sparse) | XLM-R | 53.9 | 45.3 | 62.2 |
| M3 (All) | XLM-R | 71.5 | 75.5 | 65.0 |

The main tables use BM25 with the XLM-R tokenizer. With Lucene's analyzer, BM25 is stronger, and the appendix states: "In long document retrieval (MLDR), M3's sparse doesn't surpass BM25 but achieves competitive performance. This suggests that BM25 remains a highly competitive baseline model." The paper motivates the XLM-R choice by latency: "on the MLDR dataset, the tokenizer of XLM-RoBERTa produces 1056 unique terms per article, while Lucene's analyzer generates 1451 unique terms, which is over 37% more and will increase retrieval latency".

### Limitations stated by the paper

- "the generalizability of our approach to diverse datasets and real-world scenarios needs to be further investigated."
- "processing extremely long documents could pose challenges in terms of computational resources and model efficiency", and performance "on very long documents or documents exceeding the specified token limit needs to be further investigated."
- "we claim support for more than 100 working languages in M3-Embedding. However, the potential variations in performance across different languages are not thoroughly discussed."
- Ethics section: "due to the uneven distribution of training data for different languages, the model's performance may vary across languages, which could potentially be seen as discriminatory or unfair." It also notes: "Because our model will be publicly avaliable, it is influenced by the inherent impacts of open-source model." ("avaliable" as printed).

## Figures
> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`); manifest: `wiki/source-figures/src-bge-m3-2024/manifest.json`. The paper has **five** figures and Docling captured all five; each capture was viewed and matches the rendered PDF page. Figure 4's caption was matched by page adjacency (the manifest records a Tier-3 fallback); the caption quoted below is from the rendered p.16. Docling also detected 15 tables; the tables on this page follow the rendered PDF pages, not Docling.

- **Figure 1 — the three kinds of versatility.** "Figure 1: Characters of M3-Embedding."
  ![Figure 1 — three dashed groups above a bar labelled "M3-Embedding": "Multi-Linguality" (100+ Languages, Multi-Lingual, Cross-Lingual), "Multi-Functionality" (Dense Retrieval, Sparse Retrieval, Multi-Vec Retrieval) and "Multi-Granularity" (Sentence-Level, Passage-Level, Doc-Level (≤8192))](../figures/src-bge-m3-2024/fig-01-page-1.png)
  *Source: Chen et al. (2024), "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", Fig 1. Image source: [arXiv:2402.03216v5](https://arxiv.org/abs/2402.03216v5). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 2 — two-stage training.** "Figure 2: Multi-stage training process of M3-Embedding with self-knowledge distillation."
  ![Figure 2 — left: "Pre-Training" on "1.2 Billion multilingual unsupervised data", where the M3 encoder embeds a Query and an Answer and only a "dense score" is computed; right: "Fine-Tuning" on "Labled data (EN, ZH, Mul)" and "Synthetic data (Long)", where the Query and Answer each yield dense, multi-vector and lexical outputs, giving "dense", "multi-vec" and "lex" scores that are combined into an "inter score"](../figures/src-bge-m3-2024/fig-02-page-4.png)
  *Source: Chen et al. (2024), "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", Fig 2. Image source: [arXiv:2402.03216v5](https://arxiv.org/abs/2402.03216v5). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*
  "Labled" is the source's spelling (in-figure text).

- **Figure 3 — efficient batching.** "Figure 3: Efficient Batching. (Data is grouped and sampled by length. Gradient-checkpointing and cross-GPU broadcasting are enabled to save memory.)"
  ![Figure 3 — training data grouped into length buckets labelled 128, 1024, 4096 and 8192; a die and a "Sampling" arrow pick one bucket; the sampled data forms Batch A, Batch B and Batch C, each sent by "Split-batch" to a GPU, with "broadcast" arrows between the GPUs; a small red segment marks padding in batches A and C](../figures/src-bge-m3-2024/fig-03-page-5.png)
  *Source: Chen et al. (2024), "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", Fig 3. Image source: [arXiv:2402.03216v5](https://arxiv.org/abs/2402.03216v5). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*

- **Figure 4 — the unsupervised data.** "Figure 4: Language and sequence length distribution of unsupervised data"
  ![Figure 4 — two pie charts; left, by language: English 43.9%, Chinese 20.5%, Spanish 6.1%, German 4.0%, Russian 3.0%, Italian 2.9%, French 2.7%, Arabic 1.8%, Turkish 1.8%, Portuguese 1.7%, Hindi 1.1%, "183 Others" 10.4%; right, by length: 0-1000 63.9%, 1000-2000 25.7%, 2000-3000 5.9%, 3000-4000 2.0%, 4000-5000 0.9%, >5000 1.6%](../figures/src-bge-m3-2024/fig-04-page-16.png)
  *Source: Chen et al. (2024), "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", Fig 4. Image source: [arXiv:2402.03216v5](https://arxiv.org/abs/2402.03216v5). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*
  Eleven named languages plus "183 Others" make 194, matching §3.1's "194 languages". The figure's length bins carry no unit; App. A.1 describes the plotted length distribution as "(the number of tokens)".

- **Figure 5 — NarrativeQA by input length.** "Figure 5: NarrativeQA with variant sequence length."
  ![Figure 5 — bar chart of nDCG@10 by maximum sequence length for jina-embeddings-v2-base-en vs M3-Embedding (Dense): 128: 19.6 vs 19.3; 512: 21.3 vs 22.8; 4096: 22.2 vs 37.2; 8192: 39.4 vs 48.7](../figures/src-bge-m3-2024/fig-05-page-16.png)
  *Source: Chen et al. (2024), "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", Fig 5. Image source: [arXiv:2402.03216v5](https://arxiv.org/abs/2402.03216v5). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*
  Read precisely: at length 128 the baseline is slightly higher (19.6 vs 19.3); M3 Dense leads at the other three lengths. By this page's arithmetic its lead is 1.5 at 512, 15.0 at 4096 and 9.3 at 8192: largest at 4096 and smaller at 8192, so it does not grow at every step. §4.3's own summary is that "with the growth of sequence length, our method gradually expands its advantage over baseline methods (Figure 5)". The figure compares M3 with jina-embeddings-v2-base-en only.

## Key innovation
1. **One model, three retrieval functions.** Dense, lexical and multi-vector scores come from the same encoder's outputs, and the paper states that, to its knowledge, "no existing method is able to unify all these functionalities."
2. **Self-knowledge distillation.** The weighted sum of the three scores is the teacher for each (Eqs. 3–6). Table 5 shows its largest effect on the sparse function (53.9 vs 36.7).
3. **Efficient batching for long inputs.** Length-grouped sampling reduces padding and cross-GPU broadcasting enlarges the pool of in-batch negatives; split-batches with gradient checkpointing raise the per-device batch size at length 8192 from 6 to 130 (Table 10, which compares without and with split-batch only).
4. **Data curation.** 1.2 billion unsupervised pairs in 194 languages, labelled fine-tuning data, and GPT-3.5-generated long-document questions (MultiLongDoc).

## Lineage

**Grew out of**

- Conneau 2020, Unsupervised cross-lingual representation learning at scale (XLM-RoBERTa) (`conneau2020xlmr`; weights; no page here). For: M3-Embedding, the text embedding model. Kept: the pre-trained multilingual text encoder (xlm-roberta-large) and its tokenizer. Changed: longer input (8192 tokens), further pre-training, contrastive pre-training on text pairs, fine-tuning for three retrieval functions. “We adopt a further pre-trained XLM-RoBERTa \[8\] as the foundational model. We extend the max position to 8192 and update the model via the RetroMAE (Xiao et al., 2022) method.” (PDF p. 14)

**Line of research**

- Sparse or lexical retrieval from term weights: Gao et al. 2021a; Lin and Ma 2021; Dai and Callan 2020; Luan et al. 2021.
- Dense retrieval with text embeddings: Karpukhin et al. 2020; Xiong et al. 2020; Neelakantan et al. 2022; Wang et al. 2022; Xiao et al. 2023, cited together.
- Knowledge distillation for text embeddings: Hofstätter et al. 2021; Ren et al. 2021; Zhang et al. 2021a, cited together in the section on related work.

**Source not named**

- InfoNCE loss, the basic training objective of the model: no reference.
- Grouping by sequence length and splitting into sub-batches: no source apart from gradient checkpointing.
- Lexical weights from a linear layer on the output embeddings: no source at the place where the method is described.

## Connections

- [src-c-pack-2023](src-c-pack-2023.md) (uses) C-Pack: The part of M3-Embedding’s training data that carries no human labels includes text pairs from a dataset that C-Pack introduced. M3-Embedding also lists C-Pack’s BGE model among earlier embedding methods.
- [src-faiss-2024](src-faiss-2024.md) (uses) Faiss: M3-Embedding uses the Faiss library in its experiments: the embeddings of the text collection are put into an index, and Faiss searches it for the best candidates for each query.
- [src-gpt-3-2020](src-gpt-3-2020.md) (uses) GPT-3: Part of the training data of BGE-M3 is synthetic: GPT-3.5, a later version of GPT-3, writes questions about paragraphs taken from long documents.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (uses) Knowledge distillation (the 2015 paper): M3-Embedding is trained with an adapted form of knowledge distillation: the combined score of its own three search methods acts as the teacher, and each single method learns from it.
- [src-mae-2021](src-mae-2021.md) (uses) MAE: Before the main training, the text encoder of M3-Embedding is adapted with RetroMAE, a method that uses a masked autoencoder, as MAE does for pictures, for models that search texts. A test in the paper shows that this step helps.
- [src-roberta-2019](src-roberta-2019.md) (uses) RoBERTa: M3-Embedding starts from XLM-RoBERTa, a later version of RoBERTa, as its text encoder and trains it further. It also takes over the way in which that model cuts text into pieces.
- [src-t5-2019](src-t5-2019.md) (uses) T5: M3-Embedding draws part of its unsupervised training text from the multilingual corpus mC4 and cites the T5 paper for it. The T5 paper itself presents C4, a large collection of clean English text.
- [src-e5-2022](src-e5-2022.md) (compares-with) E5: M3-Embedding compares its search performance with mE5large, a multilingual version of E5.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: M3-Embedding trains its search methods to give matching texts higher scores than nonmatching ones. In the initial stage on unlabelled data, basic contrastive learning trains only the dense retrieval method.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: M3-Embedding represents texts from different languages in a shared space, allowing it to search within and across languages. Its dense search method scores how closely the representations of the query and the text match.
- [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md) (applies) Text embedding and retrieval: The paper offers a model that turns text into embeddings, numbers by whose similarity relevant answers to a question can be found. This one model supports several ways of searching.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: Fine-tuning is the second training stage of M3-Embedding: on labelled and synthetic data the pre-trained model learns its three retrieval functions, with its own combined score as the teacher.
- [softmax](../concepts/softmax.md) (related) Softmax: M3-Embedding applies softmax to each search method’s scores during training and uses the methods’ combined score as the teaching signal.

## Common confusions

1. **"BGE-M3" and "M3-Embedding".** The paper's own name for the model is M3-Embedding. The page slug uses BGE-M3, the name under which the model was registered in the vault's reading list.
2. **"Sparse" here means learned lexical weights, not BM25.** M3's sparse function learns a weight for each token from the encoder's output (§3.2). BM25 is a separate, untrained baseline. The two differ in results too: M3 Sparse beats BM25 with the same tokenizer on all three benchmarks, but BM25 with Lucene's analyzer scores higher on MLDR (64.1 vs 62.2, Table 11).
3. **Self-knowledge distillation is not ordinary knowledge distillation.** In the usual setting (the paper cites Hofstätter et al., 2021) a separate "another ranking model" supplies soft labels. Here the teacher is $`s_{inter}`$, a weighted sum of the same model's own three scores.
4. **"Multi-lingual" and "cross-lingual" are different tasks.** MIRACL (Table 1) retrieves passages in the query's own language; MKQA (Table 2) retrieves English passages for queries in 25 other languages.
5. **The combined method is re-ranking, not a fourth index.** "All" and "Dense+Sparse" re-rank candidates already retrieved by Dense (and, for Dense+Sparse, Sparse) using Eq. (1); Multi-vec is itself used only to re-rank the top-200 dense candidates "considering its heavy cost".
6. **"Best on average" is not "best in every language".** On MKQA, a baseline is higher than M3 All in 10 of 25 languages (see Table 2 above); the paper says baselines can produce "similar or even better results on some of the testing languages".
7. **MCLS is an inference-time trick, and it is not multi-vector retrieval.** It needs no long-document fine-tuning: it inserts a [CLS] token every 256 tokens and averages their hidden states (App. B.2) into one dense embedding. Multi-vector retrieval instead keeps one vector per token and scores by late interaction (§3.2).
8. **The two training stages use different parts of the model.** Stage 1 trains only the dense function; the sparse and multi-vector functions are established in stage 2, which is why $`\mathbf{W}_{lex}`$ starts from random initialisation there.
9. **Two training stages, three settings in the ablation.** Training has two stages (unsupervised pre-training of the dense function, then fine-tuning with self-knowledge distillation; Figure 2). Table 6's multi-stage ablation compares three settings — "Fine-tune", "RetroMAE + Fine-tune" and "RetroMAE + Unsup + Fine-tune" — because the RetroMAE adaptation of the encoder comes before both stages.

## Glossary terms
- **Dense retrieval** — "the normalized hidden state of the special token "[CLS]"" represents each text; relevance is the inner product (§3.2).
- **Lexical (sparse) retrieval** — relevance from the shared terms' learned weights, $`s_{lex} \leftarrow \sum_{t\in q\cap p}(w_{q_t} * w_{p_t})`$ (§3.2).
- **Multi-vector retrieval / late interaction** — one vector per token; relevance averages, over query tokens, each token's best match in the passage (§3.2, following ColBERT).
- **Self-knowledge distillation** — using $`s_{inter}`$, the weighted sum of the model's own three scores, as the teacher for each score (§3.3).
- **Knowledge distillation** — *(reading aid, not from the paper:)* training a model to match another model's soft output distribution rather than only hard labels. The paper describes it as taking "advantage of fine-grained soft labels from another ranking model".
- **InfoNCE** — the loss of Eq. (2): the negative log-probability, under a softmax with temperature $`\tau`$, that the positive passage wins against the negatives; training minimises it (§3.3: "the training process is conducted to minimize the InfoNCE loss").
- **In-batch negatives** — *(reading aid, not from the paper:)* the other passages in the same batch serve as negatives for a query; §3.4 says the batch is kept large, "introducing a huge amount of in-batch negatives".
- **MCLS** — "Multi-CLS": multiple [CLS] tokens inserted into a long document, averaged into one embedding (App. B.2).
- **nDCG@10** — *(reading aid, not from the paper:)* a ranking score over the top 10 results that rewards putting relevant documents near the top. Used for MIRACL, MLDR and NarrativeQA.
- **Recall@100** — *(reading aid, not from the paper:)* the share of relevant passages found in the top 100 results. Used for MKQA "Following the previous study (Izacard et al., 2022)".
- **MultiLongDoc** — the paper's synthetic long-document fine-tuning set, questions generated by GPT-3.5 (§3.1, Table 7).
- **MLDR** — "Multilingual Long-Doc Retrieval", "curated by the multilingual articles from Wikipedia, Wudao and mC4 (see Table 7)" (§4.3).

## Quotes
- The gap: "Typically, the above retrieval methods are realized by different embedding models. To the best of our knowledge, no existing method is able to unify all these functionalities." (§2)
- The teacher: "In this place, we simply employ the integration score $`s_{inter}`$ as the teacher, where the loss function of each retrieval method is modified" (§3.3)
- On the sparse function's start: "The random initialization of $`\mathbf{W}_{lex}`$ led to poor $`s_{lex}`$ accuracy and high $`\mathcal{L}_{lex}`$ at the beginning of the training." (§3.3)
- On BM25: "This suggests that BM25 remains a highly competitive baseline model." (App. C.2)
- On languages: "we claim support for more than 100 working languages in M3-Embedding. However, the potential variations in performance across different languages are not thoroughly discussed." (Limitations)

## Open Questions

**Q1 — `paradigm: contrastive` is a taxonomy call.** Both stages minimise an InfoNCE-form loss (Eq. 2): stage 1 trains the dense function "in the basic form of contrastive learning" on unsupervised pairs, and stage 2 adds the distillation terms (Eqs. 5–6) on labelled and synthetic data. The enum admits one value; `contrastive` names the loss every stage shares. The encoder's earlier RetroMAE adaptation (App. B.1) is a separate step the paper takes from Xiao et al. (2022); calling it reconstruction-based is this page's reading of that reference's title, "RetroMAE: Pre-training retrieval-oriented language models via masked auto-encoder".

**Q2 — how much does the sparse function's weight matter?** The retrieval weights change by benchmark ($`w=(1, 0.3, 1)`$ for MIRACL/MKQA, $`(0.15, 0.5, 0.35)`$ for MLDR), and the paper says they "depend on the downstream scenario". It reports no sensitivity analysis of these weights.

**Q3 — small inconsistencies in the source, reproduced as printed.** XLM-RoBERTa is cited as "Conneau et al., 2020a" in §3.3 and "Conneau et al., 2020b" in §4.4, and the reference list contains the same paper twice. §4.2 cites the BEIR corpus as "(?)", and §3.1 lists "LawGPT(?)" without a reference. Figure 2 prints "Labled data". Table 7's column is headed "#cropus", and Table 8 prints "Wikipeida". Table 8 lists CodeSearchNet (Text-Code, 344.1K) among the unsupervised data, which the §3.1 text does not name. §3.1 cites Raffel et al. (2019), the T5 paper, for mC4. None of these is corrected here.

**Q4 — which version.** The ingested PDF is arXiv v5 (12 Dec 2025). Numbers here are v5's; the ACL Findings version (pp. 2318–2335) was not compared with it.

**Q5 — the unsupervised language mix.** Figure 4 shows English (43.9%) and Chinese (20.5%) as the largest shares of the unsupervised data, and the Limitations and Ethics sections both flag uneven per-language performance. The paper does not report per-language results beyond the languages in MIRACL, MKQA and MLDR.

