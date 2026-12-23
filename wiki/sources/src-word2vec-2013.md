---
title: "Efficient estimation of word representations in vector space (Word2Vec)"
type: source
tags: [NLP, CBOW, skip-gram, embeddings, word-vectors, distributed-representations, hierarchical-softmax, log-linear, analogy]
created: 2026-08-01
last_updated: 2026-12-09
status: cross-verified
sources: [mikolov2013word2vec]
audit_scope: facts-and-teaching
audited_on: 2026-08-02
audited_by: paper-audit-v0.10.1
cross_model_verified_by: codex(gpt-5.6-sol)
cross_model_verified_on: 2026-08-02
citation_key: mikolov2013word2vec
arxiv_id: "1301.3781"
year: 2013
category: nlp
architecture_family: other   # taxonomy bucket by elimination, and a positive fit: §3 is titled "New Log-linear Models" and the defining move is that "the non-linear hidden layer is removed". §Enums offers no `log-linear`/`shallow` bucket; `rnn-lstm` would be wrong (the RNNLM is a *baseline* this paper compares against, not this architecture) and `hybrid` would wrongly imply a mix of the listed families.
paradigm: self-supervised   # vault bucket, not the paper's word: the training signal is the corpus's own tokens (predict the middle word from its context, or the context from the middle word) with no human labels. "Self-supervised" appears nowhere in this paper; the bucket matches how this vault classifies the same objective class on src-bert-2018.
task: word-representation-learning
key_innovation: "Two shallow log-linear architectures — CBOW and continuous Skip-gram — that learn distributed word vectors by removing the non-linear hidden layer whose N × D × H term dominates neural-network-language-model cost, trading per-example representational power for the ability to train on far more data; introduced together with the Semantic-Syntactic Word Relationship test set that scores the resulting vectors by offset arithmetic plus a cosine nearest-neighbour lookup."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-08-02, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Efficient estimation of word representations in vector space (Word2Vec)

## TL;DR

Mikolov, Chen, Corrado and Dean (Google) propose two deliberately shallow architectures for learning distributed word vectors — **CBOW** and the **continuous Skip-gram** — whose defining move is to remove the **non-linear hidden layer** that dominates the training cost of neural network language models. The paper frames this openly as a cost/quality trade: "we decided to explore simpler models that might not be able to represent the data as precisely as neural networks, but can possibly be trained on much more data efficiently."

To measure the result they introduce the **Semantic-Syntactic Word Relationship test set** — "Overall, there are 8869 semantic and 10675 syntactic questions" — answered by simple vector arithmetic followed by a cosine nearest-neighbour lookup, and scored on **exact match** ("synonyms are thus counted as mistakes"). On 783M training words at 300 dimensions, Skip-gram reaches 50.0% semantic / 55.9% syntactic / 53.3% total, against CBOW's 15.5 / 53.1 / 36.1 (Table 4). The abstract's headline efficiency claim is that "it takes less than a day to learn high quality word vectors from a 1.6 billion words data set" — which architecture that timing belongs to is not stated in the abstract; see *Common confusions*.

Two attributions this page is deliberate about, because both are routinely assigned to this paper in secondary sources: the `vector("King") - vector("Man") + vector("Woman")` ≈ *Queen* example is **cited here to reference [20]** (Mikolov, Yih & Zweig, NAACL HLT 2013), not claimed as new; and **negative sampling appears nowhere in this paper** — these models use hierarchical softmax over a Huffman tree, and the paper's own §7 points forward to a separate "upcoming NIPS 2013 paper [21]" for follow-up work.

## 🎓 For the newcomer

**Intuition.** Older NLP systems treated a word as an arbitrary index in a vocabulary list — word #4,182 and word #4,183 are simply two different numbers, with no sense in which either is *closer* to the other than to word #900,000. The paper's aim is to give every word a list of a few hundred real numbers (a "vector") such that words used in similar contexts land near each other. The trick for learning those numbers without anyone labelling anything: slide a window along ordinary text and set up a guessing game. **CBOW** hides the middle word and asks the model to guess it from the surrounding words. **Skip-gram** does the reverse — it shows the middle word and asks the model to guess the surrounding ones. Getting good at the guessing game forces the numbers to encode what a word means in use. The paper's contribution is not the guessing game itself but making it *cheap*: earlier models pushed the context through a large non-linear hidden layer, and that layer is where, in the paper's words, "most of the complexity" went. Delete it, and you can afford to read billions of words instead of millions.

**Prerequisites.** [embedding-space](../concepts/embedding-space.md) (the vector space these word vectors live in) · [softmax](../concepts/softmax.md) (the output normalisation, here in its hierarchical Huffman-tree form) · [language-model](../concepts/language-model.md) (the NNLM and RNNLM baselines the paper measures itself against) · [self-supervised-learning](../concepts/self-supervised-learning.md) (the label-free training signal, in this vault's terms — not the paper's).

**Analogy — flagged as an analogy, not a claim from the paper.** The evaluation works by *differences*: `vector("biggest") − vector("big")` is meant to isolate the superlative relation, and adding it to `vector("small")` should land near *smallest*. An epidemiologist can read that the way they read a **contrast** in a regression — a difference designed to isolate one dimension of variation while the rest is meant to stay fixed. **Where the analogy stops, and it stops hard:** a regression contrast is defined against a model with an estimand, identification assumptions, and a standard error. The word offset has none of these. It is an empirical direction in a space fitted only to make the guessing game go well; nothing guarantees that the "rest" is actually held fixed, and the paper reports no uncertainty on any of these accuracies. That caution is this page's, addressed to an epidemiologist reader — the paper makes no such claim either way.

**Why it mattered.** The paper's own closing expectation is modest and, in hindsight, understated: "We also expect that high quality word vectors will become an important building block for future NLP applications." What followed — the combination of a cheap training recipe and the §7 release (the training code, and "more than 1.4 million vectors that represent named entities, trained on more than 100 billion words" — §7 reports no release of general word vectors) making dense word representations a default component rather than a research curiosity — is **external knowledge, flagged here as unverified against the present source**. The paper states the expectation quoted above and nothing about how it was received.

## Background

The paper opens on the limits of treating words as atomic units. "Many current NLP systems and techniques treat words as atomic units - there is no notion of similarity between words, as these are represented as indices in a vocabulary." That choice has real merits — "simplicity, robustness and the observation that simple models trained on huge amounts of data outperform complex systems trained on less data" — and N-gram language models can now be trained "on virtually all available data (trillions of words [3])".

But scaling the simple approach runs out: for automatic speech recognition "the performance is usually dominated by the size of high quality transcribed speech data (often just millions of words)", and in machine translation "the existing corpora for many languages contain only a few billions of words or less". Hence: "there are situations where simple scaling up of the basic techniques will not result in any significant progress, and we have to focus on more advanced techniques."

The advanced technique is distributed representations [10], with neural network language models significantly outperforming N-gram models [1, 27, 17]. The paper positions itself against the state of the art of the time: "As far as we know, none of the previously proposed architectures has been successfully trained on more than a few hundred of millions of words, with a modest dimensionality of the word vectors between 50 - 100."

The direct antecedent is a two-step recipe from the first author's earlier work [13, 14]: "the word vectors are first learned using neural network with a single hidden layer. The word vectors are then used to train the NNLM. Thus, the word vectors are learned even without constructing the full NNLM. In this work, we directly extend this architecture, and focus just on the first step where the word vectors are learned using a simple model."

Two comparators are set aside up front. Latent Semantic Analysis (LSA) is dismissed on evidence — neural distributed representations "perform significantly better than LSA for preserving linear regularities among words [20, 31]" — and Latent Dirichlet Allocation (LDA) on cost: it "becomes computationally very expensive on large data sets".

The paper also records, in §1.1, the prior observation it builds the evaluation on: "Using a word offset technique where simple algebraic operations are performed on the word vectors, it was shown for example that vector(”King”) - vector(”Man”) + vector(”Woman”) results in a vector that is closest to the vector representation of the word Queen [20]." **Note the citation** — this is presented as prior work, not as this paper's finding.

## Method

### The cost model

Following [18], the paper defines model cost as "the number of parameters that need to be accessed to fully train the model", and makes training complexity proportional to

```math
O = E \times T \times Q \qquad (1)
```

where "E is number of the training epochs, T is the number of the words in the training set and Q is defined further for each model architecture. Common choice is E = 3 − 50 and T up to one billion." All models use stochastic gradient descent and backpropagation [26].

### The two baselines, and where their cost sits

**Feedforward NNLM** [1] — input, projection, hidden, output layers. `N` previous words are encoded 1-of-V (`V` = vocabulary size); the input is projected to a projection layer `P` of dimensionality `N × D` via a shared projection matrix. Per-example cost:

```math
Q = N \times D + N \times D \times H + H \times V \qquad (2)
```

For "a common choice of N = 10", the projection layer "might be 500 to 2000, while the hidden layer size H is typically 500 to 1000 units". The dominating term is `H × V`, but that one is avoidable — via hierarchical softmax [25, 23, 18] or by "avoiding normalized models completely" [4, 9]. The paper attaches its figure to the first route specifically: "with binary tree representations of the vocabulary, the number of output units that need to be evaluated can go down to around log2(V)". Once it is avoided, "most of the complexity is caused by the term N × D × H". **That residual term is the paper's target.**

**RNNLM** [15] — no projection layer, and the word representations `D` share the hidden layer's dimensionality `H`:

```math
Q = H \times H + H \times V \qquad (3)
```

Again `H × V` reduces to `H × log2(V)` by hierarchical softmax, leaving `H × H` dominant.

**Hierarchical softmax as used here.** The vocabulary is "represented as a Huffman binary tree", following the observation that word frequency works well for obtaining classes in neural net LMs [16]. Huffman trees "assign short binary codes to frequent words", so where "balanced binary tree would require log2(V) outputs to be evaluated, the Huffman tree based hierarchical softmax requires only about log2(Unigram perplexity(V))". Concretely, "when the vocabulary size is one million words, this results in about two times speedup in evaluation". The paper is careful that this is a real but non-decisive gain *for the baselines* — "this is not crucial speedup for neural network LMs as the computational bottleneck is in the N × D × H term", which withholds importance without denying the 2× — and that it becomes decisive only for the new hidden-layer-free models, which "depend heavily on the efficiency of the softmax normalization".

**Parallel training.** Models are implemented on DistBelief [6], running "multiple replicas of the same model in parallel", each synchronising gradients through a centralised parameter server, using "mini-batch asynchronous gradient descent with an adaptive learning rate procedure called Adagrad [7]". §2.3 notes that under this framework "it is common to use one hundred or more model replicas" (what §4.4 actually used for the reported runs is 50 to 100 — see *Results*).

### The two new architectures

**Continuous Bag-of-Words (CBOW).** Like the feedforward NNLM with the non-linear hidden layer removed *and*, verbatim, "the projection layer is shared for all words (not just the projection matrix); thus, all words get projected into the same position (their vectors are averaged)". It is a bag of words because "the order of words in the history does not influence the projection". Crucially it also looks forward: "we have obtained the best performance on the task introduced in the next section by building a log-linear classifier with four future and four history words at the input, where the training criterion is to correctly classify the current (middle) word."

```math
Q = N \times D + D \times \log_2(V) \qquad (4)
```

**Continuous Skip-gram.** The inverse objective: "instead of predicting the current word based on the context, it tries to maximize classification of a word based on another word in the same sentence" — each current word feeds a log-linear classifier with a continuous projection layer, predicting "words within a certain range before and after the current word". Increasing the range improves quality but costs more, and distant words are down-weighted *by sampling*: "we give less weight to the distant words by sampling less from those words in our training examples."

```math
Q = C \times (D + D \times \log_2(V)) \qquad (5)
```

where `C` is the maximum distance. The sampling procedure, verbatim: "if we choose C = 5, for each training word we will select randomly a number R in range < 1; C >, and then use R words from history and R words from the future of the current word as correct labels. This will require us to do R × 2 word classifications, with the current word as input, and each of the R + R words as output." The `< 1; C >` interval notation is the paper's own. **"In the following experiments, we use C = 10."**

### Training settings

For Tables 2 and 4, "we used three training epochs with stochastic gradient descent and backpropagation. We chose starting learning rate 0.025 and decreased it linearly, so that it approaches zero at the end of the last training epoch." The switch to one epoch is announced at the end of §4.3 — "For experiments reported further, we used just one training epoch (again, we decrease the learning rate linearly so that it approaches zero at the end of training)" — so it governs §4.4 onward, not §4.3's own Table 3 comparison. Note what this does *not* settle: the three-epoch sentence names only Tables 2 and 4, so Table 3's own epoch count is never stated by the paper and should not be inferred from either regime. The paper's stated reason: "Training a model on twice as much data using one epoch gives comparable or better results than iterating over the same data for three epochs, as is shown in Table 5, and provides additional small speedup."

### How the vectors are evaluated

A *question* is two word pairs sharing a relationship. To answer "What is the word that is similar to *small* in the same sense as *biggest* is similar to *big*?", the method computes `X = vector("biggest") − vector("big") + vector("small")`, then searches "in the vector space for the word closest to X measured by cosine distance", discarding the input question words from the search.

The scoring rule is strict and the paper says so: "Question is assumed to be correctly answered only if the closest word to the vector computed using the above method is exactly the same as the correct word in the question; synonyms are thus counted as mistakes. This also means that reaching 100% accuracy is likely to be impossible, as the current models do not have any input information about word morphology."

**Test-set construction.** Five semantic and nine syntactic relationship types (Table 1). Pairs were listed manually, then "a large list of questions is formed by connecting two word pairs" — e.g. "we made a list of 68 large American cities and the states they belong to, and formed about 2.5K questions by picking two word pairs at random". Scope limit, stated: "We have included in our test set only single token words, thus multi-word entities are not present (such as New York)."

**Table 1 — the fourteen relationship types** (cell contents transcribed verbatim; the text layer for this table is column-displaced under `pdftotext -layout`, so every row was re-derived and confirmed against a second extraction path). Two things markdown cannot carry are noted rather than silently dropped: the source splits each word pair across **two** columns under `Word Pair 1` / `Word Pair 2`, joined here with a `·` that is the page's own separator; and the source table carries a horizontal rule after the `Man-Woman` row.

| Type of relationship | Word Pair 1 | Word Pair 2 |
|---|---|---|
| Common capital city | Athens · Greece | Oslo · Norway |
| All capital cities | Astana · Kazakhstan | Harare · Zimbabwe |
| Currency | Angola · kwanza | Iran · rial |
| City-in-state | Chicago · Illinois | Stockton · California |
| Man-Woman | brother · sister | grandson · granddaughter |
| Adjective to adverb | apparent · apparently | rapid · rapidly |
| Opposite | possibly · impossibly | ethical · unethical |
| Comparative | great · greater | tough · tougher |
| Superlative | easy · easiest | lucky · luckiest |
| Present Participle | think · thinking | read · reading |
| Nationality adjective | Switzerland · Swiss | Cambodia · Cambodian |
| Past tense | walking · walked | swimming · swam |
| Plural nouns | mouse · mice | dollar · dollars |
| Plural verbs | work · works | speak · speaks |

Caption, verbatim: "Examples of five types of semantic and nine types of syntactic questions in the Semantic-Syntactic Word Relationship test set."

*Structure note:* that rule marks the boundary the caption counts — the five rows at and above `Man-Woman` are the semantic types, the nine below are the syntactic ones.

## Results

> **Transcription note.** Tables 1, 3, 4, 5, 6 and 8 are column-displaced in this PDF's text layer when read with `pdftotext -layout` (Tables 2 and 7 render cleanly there) (row labels and numeric columns are emitted out of alignment). Every table below was re-derived and then confirmed cell-for-cell against a **second, independent extraction path** (`pdftotext -raw`, which uses content-stream order rather than geometric layout). Two internal cross-checks corroborate the reconstruction: Table 4's "Our NNLM / 100 / 6B" row (34.2 / 64.5 / 50.8) matches Table 6's "NNLM / 100 / 6B" row exactly, and Table 4's CBOW and Skip-gram rows (300-d, 783M) match Table 5's "3 epoch" rows exactly.

**Table 2 — CBOW accuracy on a *subset* of the test set, from models whose own vocabulary is also restricted.** The 30k restriction applies on **both** sides, which is easy to miss: the models were trained with a cut-down vocabulary — "we have first evaluated models trained on subsets of the training data, with vocabulary restricted to the most frequent 30k words" (§4.2) — *and* the questions were filtered to match, per the caption, "Only questions containing words from the most frequent 30k words are used". This 30k is a sub-experiment scope and does not conflict with the 1 million-word vocabulary of §4.2's full Google News corpus; the two numbers describe different scopes. Rows are word-vector dimensionality; columns are training-set size.

| Dimensionality / Training words | 24M | 49M | 98M | 196M | 391M | 783M |
|---|---|---|---|---|---|---|
| 50 | 13.4 | 15.7 | 18.6 | 19.1 | 22.5 | 23.2 |
| 100 | 19.4 | 23.1 | 27.8 | 28.7 | 33.4 | 32.2 |
| 300 | 23.2 | 29.2 | 35.3 | 38.6 | 43.7 | 45.9 |
| 600 | 24.0 | 30.1 | 36.5 | 40.8 | 46.6 | 50.4 |

The paper's reading: "after some point, adding more dimensions or adding more training data provides diminishing improvements. So, we have to increase both vector dimensionality and the amount of the training data together." It adds the cost symmetry: "Given Equation 4, increasing amount of training data twice results in about the same increase of computational complexity as increasing vector size twice."

**Table 3 — architecture comparison at matched data and 640 dimensions.** Training data is "several LDC corpora … described in detail in [18] (320M words, 82K vocabulary)". This is also where the evaluation-side 30k restriction of Table 2 is lifted: "In the further experiments, we use full set of questions in the new Semantic-Syntactic Word Relationship test set, i.e. unrestricted to the 30k vocabulary." The third column is a separate, external test set, and the paper gives its scope: it "focuses on syntactic similarity between words". The RNNLM comparison point "took about 8 weeks to train on a single CPU"; the NNLM used the same 640 hidden units under DistBelief "using a history of 8 previous words (thus, the NNLM has more parameters than the RNNLM, as the projection layer has size 640 × 8)".

| Model Architecture | Semantic Accuracy [%] | Syntactic Accuracy [%] | MSR Word Relatedness Test Set [20] |
|---|---|---|---|
| RNNLM | 9 | 36 | 35 |
| NNLM | 23 | 53 | 47 |
| CBOW | 24 | 64 | 61 |
| Skip-gram | 55 | 59 | 56 |

The paper's own summary matches these cells and is worth keeping at its stated scope: the RNN vectors "perform well mostly on the syntactic questions"; the NNLM vectors "perform significantly better than the RNN"; "The CBOW architecture works better than the NNLM on the syntactic tasks, and about the same on the semantic one. Finally, the Skip-gram architecture works slightly worse on the syntactic task than the CBOW model (but still better than the NNLM), and much better on the semantic part of the test than all the other models."

**Table 4 — against publicly available word vectors** ("Full vocabularies are used").

| Model | Vector Dimensionality | Training words | Semantic | Syntactic | Total |
|---|---|---|---|---|---|
| Collobert-Weston NNLM | 50 | 660M | 9.3 | 12.3 | 11.0 |
| Turian NNLM | 50 | 37M | 1.4 | 2.6 | 2.1 |
| Turian NNLM | 200 | 37M | 1.4 | 2.2 | 1.8 |
| Mnih NNLM | 50 | 37M | 1.8 | 9.1 | 5.8 |
| Mnih NNLM | 100 | 37M | 3.3 | 13.2 | 8.8 |
| Mikolov RNNLM | 80 | 320M | 4.9 | 18.4 | 12.7 |
| Mikolov RNNLM | 640 | 320M | 8.6 | 36.5 | 24.6 |
| Huang NNLM | 50 | 990M | 13.3 | 11.6 | 12.3 |
| Our NNLM | 20 | 6B | 12.9 | 26.4 | 20.3 |
| Our NNLM | 50 | 6B | 27.9 | 55.8 | 43.2 |
| Our NNLM | 100 | 6B | 34.2 | 64.5 | 50.8 |
| CBOW | 300 | 783M | 15.5 | 53.1 | 36.1 |
| Skip-gram | 300 | 783M | 50.0 | 55.9 | 53.3 |

**Training corpus — read this per table, and inside Tables 4 and 7 per row.** Neither a section nor a whole table is reliably the right unit: §4.3 spans two corpora, Table 4 mixes three situations in one grid, and Table 7 states a corpus for one row only.

- **Table 2** — the Google News corpus of §4.2, in subsets: "We have used a Google News corpus for training the word vectors. This corpus contains about 6B tokens. We have restricted the vocabulary size to 1 million most frequent words."
- **Table 3** — a different corpus: "The training data consists of several LDC corpora and is described in detail in [18] (320M words, 82K vocabulary)", chosen "to provide a comparison to a previously trained recurrent neural network language model that took about 8 weeks to train on a single CPU".
- **Table 4 — mixed.** Its caption is "Comparison of publicly available word vectors … and word vectors from our models". So: the `Our NNLM` rows (6B) and the `CBOW` / `Skip-gram` rows (783M) are the authors' own, on Google News; the two `Mikolov RNNLM` rows at 320M carry the size of Table 3's **LDC** corpus, so that corpus is *not* confined to Table 3; and for the six remaining third-party rows (Collobert-Weston 660M, Turian 37M ×2, Mnih 37M ×2, Huang 990M) **this paper never states a corpus** — the paper gives download links for some of them (footnote 2), but no corpora. Nothing here should be read as saying those six were trained on Google News.
- **Table 5** — 783M and 1.6B. The paper does not name the corpus for this table; that these are Google News subsets is an inference from the 3-epoch rows being numerically identical to Table 4's Google News CBOW/Skip-gram rows, not something stated.
- **Table 6** — stated outright: "the results of several models trained on the **Google News 6B** data set".
- **Table 7** — the paper states a training corpus only for its own Skip-gram entry, the "50M words provided in [32]" (§4.5); it gives no corpus for the other rows.
- **Table 8** — no corpus of its own; its caption sources it to "the best word vectors from Table 4 (Skip-gram model trained on 783M words with 300 dimensionality)".

A constraint that is easily lost, and equally easily over-applied: the paper's single-CPU remark is **restrictive**, picking out those of its own models that were trained on one CPU — "Next, we evaluated our models trained using one CPU only and compared the results against publicly available word vectors. The comparison is given in Table 4." It therefore does not reach the third-party rows, and cannot be assumed to reach any of the `Our NNLM` rows either: Table 4 lists no training times at all, and §4.4 reports the DistBelief results for models "trained on the Google News 6B data set" — the corpus of all three `Our NNLM` rows, where the one-CPU CBOW and Skip-gram rows are 783M. The single-CPU timings the paper gives for the models it proposes are for CBOW and Skip-gram: "The CBOW model was trained on subset of the Google News data in about a day, while training time for the Skip-gram model was about three days." (The paper's other single-CPU figure, §4.3's 8-week RNNLM quoted above, is for a previously trained model, not one of these.) The qualifier demonstrably cannot stretch to the `Our NNLM` **100-dimensional** row: it carries the same three accuracies as Table 6's NNLM row (34.2 / 64.5 / 50.8), whose training time is listed there as `14 × 180` days × CPU cores — a DistBelief run, not one CPU.

**Table 5 — three epochs versus one epoch** (full Semantic-Syntactic set).

| Model | Vector Dimensionality | Training words | Semantic | Syntactic | Total | Training time [days] |
|---|---|---|---|---|---|---|
| 3 epoch CBOW | 300 | 783M | 15.5 | 53.1 | 36.1 | 1 |
| 3 epoch Skip-gram | 300 | 783M | 50.0 | 55.9 | 53.3 | 3 |
| 1 epoch CBOW | 300 | 783M | 13.8 | 49.9 | 33.6 | 0.3 |
| 1 epoch CBOW | 300 | 1.6B | 16.1 | 52.6 | 36.1 | 0.6 |
| 1 epoch CBOW | 600 | 783M | 15.4 | 53.3 | 36.2 | 0.7 |
| 1 epoch Skip-gram | 300 | 783M | 45.6 | 52.2 | 49.2 | 1 |
| 1 epoch Skip-gram | 300 | 1.6B | 52.2 | 55.1 | 53.8 | 2 |
| 1 epoch Skip-gram | 600 | 783M | 56.7 | 54.5 | 55.5 | 2.5 |

The conclusion drawn: "Training a model on twice as much data using one epoch gives comparable or better results than iterating over the same data for three epochs … and provides additional small speedup."

**Table 6 — DistBelief distributed training on Google News 6B.** Caption note, verbatim: "Note that training of NNLM with 1000-dimensional vectors would take too long to complete." §4.4 records "We used 50 to 100 model replicas during the training", and flags the cost figures as approximate: "The number of CPU cores is an estimate since the data center machines are shared with other production tasks, and the usage can fluctuate quite a bit."

| Model | Vector Dimensionality | Training words | Semantic | Syntactic | Total | Training time [days x CPU cores] |
|---|---|---|---|---|---|---|
| NNLM | 100 | 6B | 34.2 | 64.5 | 50.8 | 14 x 180 |
| CBOW | 1000 | 6B | 57.3 | 68.9 | 63.7 | 2 x 140 |
| Skip-gram | 1000 | 6B | 66.1 | 65.1 | 65.6 | 2.5 x 125 |

A caveat the paper attaches to this table: "due to the overhead of the distributed framework, the CPU usage of the CBOW model and the Skip-gram model are much closer to each other than their single-machine implementations."

**Table 7 — Microsoft Research Sentence Completion Challenge.** The task "consists of 1040 sentences, where one word is missing in each sentence and the goal is to select word that is the most coherent with the rest of the sentence, given a list of five reasonable choices". The prior state of the art was "a combination of recurrent neural networks that currently holds the state of the art performance of 55.4% accuracy on this benchmark [19]". The Skip-gram entry is a 640-dimensional model trained on the 50M words provided with the task; sentences are scored by "using the unknown word at the input, and predict[ing] all surrounding words in a sentence"; "[t]he final sentence score is then the sum of these individual predictions", and "[u]sing the sentence scores, we choose the most likely sentence".

| Architecture | Accuracy [%] |
|---|---|
| 4-gram [32] | 39 |
| Average LSA similarity [32] | 49 |
| Log-bilinear model [24] | 54.8 |
| RNNLMs [19] | 55.4 |
| Skip-gram | 48.0 |
| Skip-gram + RNNLMs | 58.9 |

**Read this table at the paper's own scope**, which is candid about the standalone result: "While the Skip-gram model itself does not perform on this task better than LSA similarity, the scores from this model are complementary to scores obtained with RNNLMs, and a weighted combination leads to a new state of the art result 58.9% accuracy (59.2% on the development part of the set and 58.7% on the test part of the set)."

**Table 8 — qualitative relationship examples**, produced with "the best word vectors from Table 4 (Skip-gram model trained on 783M words with 300 dimensionality)".

| Relationship | Example 1 | Example 2 | Example 3 |
|---|---|---|---|
| France - Paris | Italy: Rome | Japan: Tokyo | Florida: Tallahassee |
| big - bigger | small: larger | cold: colder | quick: quicker |
| Miami - Florida | Baltimore: Maryland | Dallas: Texas | Kona: Hawaii |
| Einstein - scientist | Messi: midfielder | Mozart: violinist | Picasso: painter |
| Sarkozy - France | Berlusconi: Italy | Merkel: Germany | Koizumi: Japan |
| copper - Cu | zinc: Zn | gold: Au | uranium: plutonium |
| Berlusconi - Silvio | Sarkozy: Nicolas | Putin: Medvedev | Obama: Barack |
| Microsoft - Windows | Google: Android | IBM: Linux | Apple: iPhone |
| Microsoft - Ballmer | Google: Yahoo | IBM: McNealy | Apple: Jobs |
| Japan - sushi | Germany: bratwurst | France: tapas | USA: pizza |

The paper does not oversell this table — it grades it: "accuracy is quite good, although there is clearly a lot of room for further improvements (note that using our accuracy metric that assumes exact match, the results in Table 8 would score only about 60%)." Several cells are visibly wrong — `big - bigger → small: larger` (the relation calls for *smaller*), `copper - Cu → uranium: plutonium` (a full element name where the relation calls for a symbol — contrast `Zn` and `Au` in the same row), and `Microsoft - Ballmer → IBM: McNealy` (that McNealy led Sun Microsystems, not IBM, is external knowledge — unlike the two preceding cells, whose wrongness is readable off the table's own relation column) among them — which is consistent with that ~60% figure. This page does not claim to enumerate every error in the table, and the paper itself does not single out individual cells.

**One further reported improvement**, method-level rather than architectural: "By using ten examples instead of one to form the relationship vector (we average the individual vectors together), we have observed improvement of accuracy of our best models by about 10% absolutely on the semantic-syntactic test." And an additional use, reported qualitatively with no number: "we have observed good accuracy for selecting out-of-the-list words, by computing average vector for a list of words, and finding the most distant word vector."

**Stated limitations and open scope.** (i) Exact-match scoring means "reaching 100% accuracy is likely to be impossible, as the current models do not have any input information about word morphology" — the paper's hedge is "likely to be", not a flat impossibility — and synonyms count as errors. (ii) The test set contains single-token words only. (iii) On the sentence-completion task Skip-gram alone is beaten by LSA similarity. (iv) Table 8's qualitative wins correspond to only about 60% under the paper's own metric. (v) Whether the paper's headline metric tracks downstream usefulness is put as a belief, not a finding — "we believe that usefulness of the word vectors for certain applications should be positively correlated with this accuracy metric" (§4.1). The paper does not test that correlation: §4.5 does evaluate Skip-gram on a downstream task, but never relates performance there to Semantic-Syntactic accuracy, so the hypothesised link is asserted rather than measured. The forward-looking claims are marked as expectation rather than result: "We believe that word vectors trained on even larger data sets with larger dimensionality will perform significantly better", and "it should be possible to train the CBOW and Skip-gram models even on corpora with one trillion words, for basically unlimited size of the vocabulary" — a *possibility* claim, not something demonstrated here.

**Follow-up work reported in §7** (after the initial version of the paper). Single-machine multi-threaded C++ code was released for both architectures, with training speed "in the order of billions of words per hour for typical hyperparameter choices" — "significantly higher than reported earlier in this paper". Also: "We also published more than 1.4 million vectors that represent named entities, trained on more than 100 billion words. Some of our follow-up work will be published in an upcoming NIPS 2013 paper [21]."

## Figures

`[figure-extract-deferred]` — raster extraction into `wiki/source-figures/` was deliberately deferred for this page. The Docling sidecar was attempted twice (default backend, then `pypdfium2` with an extended timeout) and produced no capture on either run; rather than block ingest, the sole figure is described from a **viewed page render** instead. **Provenance, stated precisely because the two sources are not interchangeable:** the figure was **viewed** as a rendered image of PDF page 5, and the wording below draws on the **verbatim figure caption**, on **verbatim in-figure label text** (the column headers and box labels rendered within the diagram), and on **direct visual reading of the render** (arrow topology and counts, panel arrangement and panel-title placement, where label text sits relative to its box, box emptiness, and the width of the window drawn). Render-derived claims are the least independently checkable of the three, and are flagged as such where they carry weight. Nothing below is inferred from a filename, a page number, or the caption alone. A later backfill can rasterise and embed this figure.

*Collective attribution for the deferred figure (no image is reproduced on this page):* Source: Mikolov et al. (2013), *Efficient Estimation of Word Representations in Vector Space*, Fig 1.

- **Figure 1** (p. 5) — the two proposed architectures, side by side. Caption, verbatim: "New model architectures. The CBOW architecture predicts the current word based on the context, and the Skip-gram predicts surrounding words given the current word." In-figure label text, verbatim: each panel carries the three column headers `INPUT`, `PROJECTION`, `OUTPUT`; the CBOW panel's boxes are labelled `w(t-2)`, `w(t-1)`, `w(t+1)`, `w(t+2)` on the input side and `w(t)` on the output side, with `SUM` labelling the single projection box; the Skip-gram panel's input box is labelled `w(t)` and its four output boxes `w(t-2)`, `w(t-1)`, `w(t+1)`, `w(t+2)`; the panels are titled `CBOW` and `Skip-gram` beneath. (From the render: these `w(…)` strings are printed *beside* the boxes — left of the input column, right of the output column — not inside them, and the boxes themselves render empty. `SUM` sits immediately above the projection box it labels.) Described from the render rather than from label text: the two panels are topological inverses of each other — in CBOW four arrows converge from the context boxes onto the `SUM` box and one arrow leaves it for `w(t)`; in Skip-gram one arrow leaves `w(t)` for the projection box and four arrows fan out from it to the context boxes. The Skip-gram projection box carries **no** `SUM` label, there being a single input to project. Note also, from the render, that the diagram shows **four** context words, two either side — fewer than the eight-word context at which the paper says CBOW "obtained the best performance". Skip-gram's `C = 10` is a different kind of quantity, a *maximum* distance from which an `R` is drawn per training word, so ±2 lies inside the range Skip-gram actually samples. See *Common confusions*.

## Key innovation

**Deleting the non-linear hidden layer**, and taking the consequences seriously. The paper's cost analysis (Eqs. 2–3) localises what it calls "most of the complexity" in `N × D × H` (feedforward) or `H × H` (recurrent); both terms exist only because of a hidden layer. CBOW and Skip-gram remove it, reducing the per-example cost to `N × D + D × log2(V)` and `C × (D + D × log2(V))` respectively — at which point the hierarchical-softmax term, previously not the bottleneck, becomes the thing that matters, which is why the Huffman-tree formulation is load-bearing here rather than incidental. The second half of the contribution is evaluative: the Semantic-Syntactic Word Relationship test set turns "are these vectors good?" from a matter of eyeballing nearest-neighbour tables — which the paper describes as the prior norm in neutral terms, and contrasts itself against rather than criticising: "previous papers typically use a table showing example words and their most similar words, and understand them intuitively. Although it is easy to show that word France is similar to Italy and perhaps some other countries, it is much more challenging when subjecting those vectors in a more complex similarity task" (§4) — into a scored task with an exact-match rule over 8869 semantic + 10675 syntactic questions. (The paper states those two counts but never their total, so no summed figure is quoted here as if it were the paper's.)

## Lineage

**Builds on.** None of the following predecessor works currently has a vault page, so the `lineage:` frontmatter is empty; the ancestors are named honestly in prose here rather than forced into a frontmatter edge.

- **Bengio, Ducharme & Vincent (2003), "A neural probabilistic language model" [1]** — the feedforward NNLM whose architecture (input / projection / hidden / output) supplies the layer this paper deletes.
- **Mikolov, Deoras, Povey, Burget & Černocký (2011) [18]** — the paper defines model cost "Similar to [18]" (§2, quoted under *Method*), and Table 3's 320M-word LDC training corpus is the one "described in detail in [18]".
- **Mikolov (2007) [13] and Mikolov et al. (2009) [14]** — the direct antecedent, stated as such: "we directly extend this architecture, and focus just on the first step where the word vectors are learned using a simple model."
- **Mikolov et al. (2010), RNNLM [15]** — the recurrent language-model architecture this paper compares against. The paper does not itself attach [15] to Table 3's RNNLM row: it says the RNN vectors there are "as used in [20]", and it attaches no reference number to the "previously trained recurrent neural network language model that took about 8 weeks to train on a single CPU" that motivated the comparison.
- **Mikolov, Yih & Zweig (2013), "Linguistic Regularities in Continuous Space Word Representations" [20]** — the origin of the word-offset evaluation idea *and* of the `King − Man + Woman ≈ Queen` example, and the source of the MSR Word Relatedness test set used as the third column of Table 3 — a set the paper says "focuses on syntactic similarity between words", so that column is narrower than its "Word Relatedness" name suggests. Listed as prior work the paper builds its evaluation on, **not** as something this paper introduces.
- **Hinton, McClelland & Rumelhart (1986) [10]** and **Rumelhart, Hinton & Williams (1986) [26]** — distributed representations, and backpropagation.
- Supporting components: Morin & Bengio (2005) [25] and Mnih & Hinton (2009) [23] for hierarchical softmax; Mikolov et al. (2011) [16] for frequency-based classing; Dean et al. (2012) DistBelief [6]; Duchi, Hazan & Singer (2011) Adagrad [7].

**Led to.** §7 points to the immediate successor itself: "Some of our follow-up work will be published in an upcoming NIPS 2013 paper [21]". The *identity* of [21] is in the paper — its reference list gives it in full: "T. Mikolov, I. Sutskever, K. Chen, G. Corrado, and J. Dean. Distributed Representations of Words and Phrases and their Compositionality. Accepted to NIPS 2013." What is **not** in the paper is anything about that work's *contents*. **That [21] is where the negative-sampling objective commonly bundled under the "word2vec" label appears is external knowledge, flagged here as unverified against the present source** — negative sampling is nowhere in this one. Neither that paper nor later embedding work (GloVe, fastText) is currently a vault page, so no descent beyond this is asserted here.

## Connections

- [embedding-space](../concepts/embedding-space.md) (relates-to) — this paper is the vault's first source for *learned word* embeddings as an object of study in their own right. The [embedding-space](../concepts/embedding-space.md) page currently records the word-embedding lineage and the analogy-arithmetic property as a **declared gap**; this page partly closes it. That page has not been edited here — cross-page reconciliation is out of this ingest's write scope.
- [softmax](../concepts/softmax.md) (builds-on) — the output layer, in its hierarchical Huffman-tree form; §2.1 is explicit that the new architectures "depend heavily on the efficiency of the softmax normalization".
- [language-model](../concepts/language-model.md) (relates-to) — the NNLM and RNNLM baselines are language models; these two architectures are **not trained as** language models. Their training objective is a single word-classification decision, and the paper files them under §3 "New Log-linear Models" rather than with the §2 architectures it does call language models. That boundary is the paper's own terminology, not a vault-wide definition: the [language-model](../concepts/language-model.md) page counts BERT's masked LM as a language model on an objective-based criterion, and declares a general definition of the term ungrounded. The paper puts the separation in its own terms, describing the [13, 14] recipe it extends: "the word vectors are learned even without constructing the full NNLM. In this work, we directly extend this architecture, and focus just on the first step where the word vectors are learned using a simple model" (§1.2). The distinction is about the **training objective**, not about what a trained model can afterwards be made to do: §4.5 scores whole sentences with a trained Skip-gram model and chooses the most likely one (see *Results*, Table 7). The verb is deliberately *relates-to*, not *builds-on*.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (relates-to) — the vault's term for the label-free objective used here; the paper does not use it (see the `paradigm` frontmatter comment).
- [src-transformer-2017](src-transformer-2017.md) (relates-to) — a *weak* link, stated at its limit: the Transformer, like the vault's later language models, consumes learned token embeddings, but this vault's sources do not establish that its embedding layer descends specifically from this paper. No stronger claim is made here, and the verb is deliberately *relates-to* rather than *led-to* for that reason.
- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (contrasts-with) — the neighbouring early-NLP root in this vault (its slug says 2014, its frontmatter `year` says 2015), and a useful contrast in ambition: Bahdanau et al. restructure *how a sequence model reads a sentence*; this paper discards sequence modelling almost entirely and keeps only the by-product, the word vectors.

## Common confusions

- **The paper never calls its models "word2vec".** The string appears exactly once in the whole document — inside footnote 4's URL, "The code is available at https://code.google.com/p/word2vec/". "Word2Vec" is the name of the released *toolkit*, and its later adoption as the name for the *models* is external knowledge, flagged here as unverified against the present source. This page carries it in the title and slug because that is the name the field uses, not because the paper does.
- **`King − Man + Woman ≈ Queen` is not this paper's result.** §1.1 introduces it with an explicit citation to [20] (Mikolov, Yih & Zweig, NAACL HLT 2013) — "it was shown for example that …[20]". This paper's own contribution on that front is to *maximise* the accuracy of such operations and to build the test set that measures them: "we try to maximize accuracy of these vector operations by developing new model architectures that preserve the linear regularities among words."
- **No negative sampling, and no frequent-word subsampling.** The phrase "negative sampling" does not occur anywhere in this paper (0 occurrences, checked against the full text). Training here uses **hierarchical softmax over a Huffman tree** — which, given the paper's "Huffman trees assign short binary codes to frequent words", amounts to a chain of binary decisions down a tree (that gloss is this page's, drawn from the binary-code sentence), not the [softmax](../concepts/softmax.md) normalisation over the whole vocabulary that the name might suggest; avoiding that sum over `V` is the point. That negative sampling and subsampling belong to the follow-up NIPS 2013 paper [21], and that secondary accounts routinely attribute them to this one, are external to the in-hand source: §7 flags [21] as forthcoming and the reference list gives its authors and title, but neither says a word about its contents; §7 says of the released code only that it covers "both the continuous bag-of-words and skip-gram architectures".
- **"Less than a day … 1.6 billion words" — the abstract does not name the architecture.** Table 5 gives the only 1.6B-word timings: 1-epoch CBOW at 300 dimensions takes **0.6** days, and 1-epoch Skip-gram at 300 dimensions takes **2** days. The abstract's claim is therefore consistent with CBOW and not with Skip-gram at that setting. Pairing the claim with a specific row is *this page's* reading of Table 5, not a statement the paper makes; the abstract itself simply does not say which model it means.
- **Figure 1's window is illustrative, not the experimental setting.** The diagram shows two context words either side (`w(t-2)`, `w(t-1)`, `w(t+1)`, `w(t+2)`). The text reports best CBOW performance with "four future and four history words", and the Skip-gram experiments use `C = 10` — though `C` is a *maximum* from which an `R` is drawn per training word, so the figure's ±2 is a legitimate Skip-gram draw and the mismatch is CBOW's alone. Nothing in the figure or its caption claims to depict the experimental configuration; the mismatch is noted here only because the diagram is so often reproduced as if it did — external knowledge, flagged here as unverified against the present source.
- **Skip-gram is not uniformly better than CBOW.** In Table 3, CBOW leads on syntactic accuracy (64 vs 59); Skip-gram's advantage is semantic and large (55 vs 24). In Table 6 at 1000 dimensions, CBOW again leads syntactically (68.9 vs 65.1) while Skip-gram leads semantically (66.1 vs 57.3) and on total (65.6 vs 63.7). The paper's summary sentence — Skip-gram "works slightly worse on the syntactic task than the CBOW model" — sits in §4.3 and is written about Table 3; it should not be read as extending to Table 6, even though Table 6 happens to point the same way.
- **Tables 3 and 4 are not comparable with each other, and Table 2 is not comparable with any of them.** Table 2 is doubly restricted — a 30k training vocabulary *and* a 30k-filtered question set — so its accuracies sit on a different scale from the later Semantic-Syntactic results (Tables 3–6), which use the full question set. Of the rest: Table 3 uses 640-dimensional vectors on 320M LDC words; Table 4's own CBOW and Skip-gram rows use 300 dimensions on 783M Google News words (the table as a whole spans 20–640 dimensions and 37M–6B words); and within Table 4 the "Our NNLM" rows are trained on **6B** words while the CBOW and Skip-gram rows are trained on **783M**. So Table 4's Skip-gram total (53.3) exceeding Our NNLM 100-d (50.8) is not a like-for-like comparison — it uses less than one-seventh the data. Table 6 matches the *data* (all three at 6B) but not the dimensionality: its NNLM is 100-dimensional against 1000 for CBOW and Skip-gram, because, as its caption says, "training of NNLM with 1000-dimensional vectors would take too long to complete". The comparison matched on **both** axes is Table 3 — all four architectures at 640 dimensions on the same 320M words.
- **The sentence-completion "state of the art" is an ensemble.** Skip-gram alone scores 48.0 on Table 7, below Average LSA similarity (49) and well below RNNLMs (55.4). The 58.9 headline is "Skip-gram + RNNLMs", a weighted combination — the paper says so plainly. That the number is often repeated without the qualifier is external knowledge, flagged here as unverified against the present source.
- **No venue is asserted on this page.** The in-hand PDF (v3, stamped `arXiv:1301.3781v3 [cs.CL] 7 Sep 2013`) carries no venue banner, and the arXiv record's *Comments* and *Journal reference* fields are both empty. This paper is very widely cited as an ICLR 2013 Workshop contribution, but neither authority in hand states it, so the `venue` field is omitted rather than guessed. `year: 2013` is unambiguous either way — arXiv v1 is 16 Jan 2013 and v3 is 7 Sep 2013.

## Glossary terms

- **Distributed representation** — a word encoded as a dense vector of real numbers spread across many dimensions, rather than as a single index; the property that makes similarity between words expressible at all.
- **CBOW (Continuous Bag-of-Words)** — predicts the current (middle) word from the averaged projections of its surrounding context words. "Bag-of-words" because, in the paper's words, "the order of words in the **history** does not influence the projection"; "continuous" because the context is represented by continuous distributed vectors rather than discrete counts.
- **Continuous Skip-gram** — predicts surrounding words from the current word, within a randomly-sampled range up to `C`.
- **Projection layer** — the shared matrix mapping 1-of-V word indices to `D`-dimensional vectors. In CBOW the *layer itself* is shared, so context vectors are averaged into one position; in the NNLM only the *matrix* is shared and the projections are concatenated.
- **`Q`** — the paper's computational complexity *per training example*, defined separately for each architecture (Eqs. 2–5). It is **not** the quantity the paper's own definitional sentence describes: "the number of parameters that need to be accessed to fully train the model" is the whole-training cost `O = E × T × Q`, where `E` is epochs and `T` the training-set words. The two differ by a factor of `E × T`.
- **`C` and `R`** — `C` is the Skip-gram maximum context distance; `R` is drawn randomly in `< 1; C >` per training word, giving `R` history and `R` future words as labels and `R × 2` classifications.
- **Hierarchical softmax** — a tree-structured output layer that evaluates about `log2(V)` nodes instead of all `V` output units.
- **Huffman tree** — the specific binary tree used here, assigning short codes to frequent words, reducing the evaluated-output count further to about `log2(Unigram perplexity(V))`.
- **Word offset technique** — evaluating relational structure by vector subtraction and addition followed by a cosine nearest-neighbour lookup; from [20], not from this paper.
- **Semantic-Syntactic Word Relationship test set** — the analogy benchmark introduced here: 8869 semantic + 10675 syntactic questions over 5 + 9 relationship types.
- **DistBelief** — the distributed training framework [6] used for the large runs (the paper calls it only "a large-scale distributed framework called DistBelief"; the Google association is inferable from the authors' affiliation but is never stated); **Adagrad** [7] is the adaptive learning-rate procedure used with it.
- **NNLM / RNNLM** — the feedforward and recurrent neural network language models serving as baselines.

## Quotes

> "We propose two novel model architectures for computing continuous vector representations of words from very large data sets. … We observe large improvements in accuracy at much lower computational cost, i.e. it takes less than a day to learn high quality word vectors from a 1.6 billion words data set." — Abstract

> "Many current NLP systems and techniques treat words as atomic units - there is no notion of similarity between words, as these are represented as indices in a vocabulary." — §1

> "As far as we know, none of the previously proposed architectures has been successfully trained on more than a few hundred of millions of words, with a modest dimensionality of the word vectors between 50 - 100." — §1.1

> "Using a word offset technique where simple algebraic operations are performed on the word vectors, it was shown for example that vector(”King”) - vector(”Man”) + vector(”Woman”) results in a vector that is closest to the vector representation of the word Queen [20]." — §1.1

> "we decided to explore simpler models that might not be able to represent the data as precisely as neural networks, but can possibly be trained on much more data efficiently." — §3

> "Question is assumed to be correctly answered only if the closest word to the vector computed using the above method is exactly the same as the correct word in the question; synonyms are thus counted as mistakes." — §4.1

> "It can be seen that after some point, adding more dimensions or adding more training data provides diminishing improvements. So, we have to increase both vector dimensionality and the amount of the training data together." — §4.2

> "While the Skip-gram model itself does not perform on this task better than LSA similarity, the scores from this model are complementary to scores obtained with RNNLMs, and a weighted combination leads to a new state of the art result 58.9% accuracy" — §4.5

> "Using the DistBelief distributed framework, it should be possible to train the CBOW and Skip-gram models even on corpora with one trillion words, for basically unlimited size of the vocabulary." — §6

> "We also expect that high quality word vectors will become an important building block for future NLP applications." — §6

## Open Questions

- **No uncertainty is reported anywhere.** Every accuracy in Tables 2–7 is reported as a single point estimate, with no interval, no repeated seeds, and no statement of run-to-run variability; the paper does not say how many runs each figure represents. Several of the paper's comparisons turn on differences of one or two points (Table 5's `1 epoch CBOW 300/1.6B` at 36.1 versus `1 epoch CBOW 600/783M` at 36.2, for instance). Whether such gaps are stable is not something this paper's evidence can settle.
- **The test set is the paper's own, and the evaluation is the paper's own.** The Semantic-Syntactic Word Relationship set is introduced *and* used here, and at least one design choice was made by performance on it — CBOW's input configuration (§3.1's "we have obtained the best performance on the task introduced in the next section by building a log-linear classifier with four future and four history words at the input"). The only external element of the Table 3 architecture comparison is the MSR Word Relatedness test set [20]; the paper's one evaluation on a fully external benchmark is the Microsoft Research Sentence Completion Challenge [32] (§4.5, Table 7), where Skip-gram alone is beaten by previously published baselines. The paper does not discuss the introduce-and-use coupling as such, though it does hedge how far the metric reaches: "we believe that usefulness of the word vectors for certain applications should be positively correlated with this accuracy metric" (§4.1).
- **Why Skip-gram is semantically stronger is not explained, and its syntactic standing is unstable.** Skip-gram leads on semantic accuracy in every setting the paper reports for both architectures. The syntactic direction is not stable: CBOW leads at 640 dimensions on 320M words (Table 3) and at 1000 dimensions on 6B words (Table 6), while Skip-gram leads at every 300- and 600-dimension setting on 783M and 1.6B words (Tables 4 and 5). No mechanism is offered for either, and the paper's summary sentence is written about the Table 3 comparison.
- **The "one trillion words" claim is a possibility, never tested.** §6 states it as something that "should be possible" under DistBelief; no run at that scale is reported.
- **`lineage:` is empty because none of the antecedents ([1], [10], [13], [14], [15], [18], [20], [26]) is yet a vault page.** If any is ingested later, this page's lineage should be revisited — [20] in particular, since it owns the word-offset evaluation and the `King − Man + Woman` example that this page is at pains to attribute correctly.
- **The [embedding-space](../concepts/embedding-space.md) page's declared gap is now partly closed by this page**. Reconciling it is outside this ingest's write scope and is deferred.
- **No venue could be verified** (see *Common confusions*). If the ICLR 2013 Workshop association is later confirmed against an authoritative record, the `venue` field can be added.
