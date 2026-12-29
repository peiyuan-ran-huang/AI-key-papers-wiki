---
title: "Sentence-BERT: sentence embeddings using siamese BERT-networks (SBERT)"
type: source
tags: [NLP, BERT, transformer, sentence-embedding, semantic-search, siamese, triplet, STS, retrieval, fine-tuning]
created: 2026-08-19
last_updated: 2026-12-29
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
sources: [reimers2019sbert]
citation_key: reimers2019sbert
arxiv_id: "1908.10084"
year: 2019
category: nlp
architecture_family: transformer   # taxonomy bucket for the model actually trained: SBERT is pretrained BERT / RoBERTa (both transformers, §2 "a pre-trained transformer network (Vaswani et al., 2017)") with a pooling layer added and the weights fine-tuned. The siamese/triplet structure is a *training arrangement* over two copies (three for triplets) of that transformer with tied weights, not a different architecture family, and the comparison baselines it beats (InferSent's BiLSTM, average GloVe) are not what this paper trains.
paradigm: supervised   # taxonomy bucket; the paper never labels its own paradigm. The enum admits one value and the headline recipe is supervised: SBERT is fine-tuned on SNLI + MultiNLI, 570,000 + 430,000 labelled sentence pairs, with a 3-way softmax classifier and cross-entropy (§3.1), and the STSb variant regresses on gold similarity scores with MSE. The third objective (triplet) is metric learning on data the paper itself calls "weakly labeled" (§4.4), which is the one arm that pulls toward `contrastive` — see §Open Questions Q1.
task: [sentence-embedding, semantic-textual-similarity]
venue: "EMNLP-IJCNLP 2019, pp. 3982–3992 (this page rests on arXiv v1 of 27 Aug 2019)"
key_innovation: Fine-tuning a pretrained BERT/RoBERTa inside a siamese (or triplet) network with a pooling layer, so each sentence gets an independent fixed-size embedding comparable by cosine similarity — turning the search for the most similar pair in a collection from a quadratic number of cross-encoder inferences into a linear number of encodings plus cheap vector arithmetic.
lineage: [schroff2015facenet, devlin2019bert, liu2019roberta]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (2019)

## TL;DR
BERT scores a *pair* of sentences by feeding both through the network at once, which makes it accurate but unusable for search or clustering: comparing all pairs in a collection of 10,000 sentences needs about 50 million inference passes, roughly 65 hours on a V100. Sentence-BERT (SBERT) fine-tunes the same pretrained BERT (or RoBERTa) inside a **siamese** network with a pooling layer, so every sentence becomes one fixed-size vector that can be compared by cosine similarity — the same task drops to about **5 seconds**. Fine-tuned on natural-language-inference data, the resulting embeddings also beat the previous best sentence-embedding methods on the seven-task STS average.

## 🎓 For the newcomer

**Intuition.** There are two ways to ask "how similar are these two sentences?".

The first is to hand *both* sentences to one model together and let it read them jointly. That is what BERT does, and it is very accurate, because the model can compare the sentences word against word while it reads. The catch is that the answer only exists for that *one specific pair*. If you want to find the most similar pair inside a pile of 10,000 sentences, you must re-run the model on every possible pairing — about 50 million runs. Nothing is reusable.

The second way is to convert each sentence, **on its own**, into a single fixed-length list of numbers (a *vector*; the paper writes its length as $`n`$ and never fixes a value), such that sentences with similar meaning end up as nearby vectors. Now the expensive model runs **once per sentence** rather than once per pair. Comparing two vectors afterwards is arithmetic so cheap it is essentially free. Finding the closest pair among 10,000 sentences becomes 10,000 model runs (~5 seconds) plus a similarity computation (~0.01 seconds).

The obvious thing to try is to take BERT's output and just average it into one vector per sentence. The paper's first finding is that **this does not work**: averaged BERT output scores *worse on average across these benchmarks* than averaging plain GloVe word vectors, a much older and simpler method. (The paper's own wording is "often worse", and Table 1 bears the hedge out: averaged BERT is ahead in one of the seven columns, SICK-R, and behind in the other six. Its `[CLS]` variant is behind in all seven.) So the trick is not merely "get a vector out of BERT" — it is *training* BERT so that the vector it produces is meaningful under cosine similarity.

That is what SBERT does. It shows the network **two sentences at a time through two identical copies of itself** (identical because they literally share one set of weights — this is what "siamese" means), turns each into a vector, and then trains on a task whose answer depends on both vectors. The training signal comes from natural-language inference data: roughly a million sentence pairs (570,000 + 430,000) labelled as *entailment*, *contradiction* or *neutral*. The classifier that predicts the label sees both vectors and the difference between them. The paper explains that this difference measures how far apart the two vectors are, “ensuring that similar pairs are closer and dissimilar pairs are further apart” (§6).

**Prerequisites.**
- [attention](../concepts/attention.md) and [self-attention](../concepts/self-attention.md) — the mechanism inside the transformer layers SBERT inherits.
- [src-bert-2018](src-bert-2018.md) — the pretrained model SBERT modifies; SBERT starts from its weights and “only fine-tune[s]” them (§2).
- [src-transformer-2017](src-transformer-2017.md) — the architecture BERT is built from.
- [softmax](../concepts/softmax.md) — used for the 3-way classification objective.
- **Cosine similarity** — the measure used to compare two sentence vectors (see `## Glossary terms`).
- **Siamese network** — one set of weights applied to two inputs, so both are mapped into the *same* vector space (see `## Glossary terms`).

**Analogy** *(this is an analogy, not a claim from the paper)*. In epidemiology, suppose you want to find, among 10,000 patients, the two whose clinical presentations are most alike.

The BERT approach is like a clinician who must sit down with **two full case files side by side** and deliver a judgement. Their judgement is excellent — they notice that this patient's chest pain and that patient's chest pain differ subtly in character. But it only answers that one comparison, and to rank all pairs you would book about 50 million consultations.

The SBERT approach is like first reducing each patient to a **standardised score vector** — a fixed panel of derived measures computed the same way for everyone — and then comparing patients by how close their vectors are. You pay the expensive extraction once per patient, and every comparison afterwards is arithmetic.

Two places the analogy breaks down, and they matter:
1. **The panel is learned, not designed.** A clinical score is chosen by domain experts; SBERT's dimensions are fitted from labelled data. As a general point, not from the paper, such a dimension has no name or meaning that was chosen beforehand.
2. **The cheaper method really is worse at the hard cases, and the paper measures it.** In the argument-similarity evaluation, where judging similarity requires comparing *reasoning* and not just topic, the joint-reading cross-encoder beats SBERT by about 7 points when tested on an unseen topic (`## Results`, Table 3). On this evaluation, independent encoding does not recover everything joint reading sees — the speed is bought, not free. The paper leaves the ceiling open rather than closed: it says the cross-topic task "appears to require more than just two topics for training to work on-par with BERT".

**Why it mattered.** *In-source*: because each sentence is encoded independently, an embedding can be computed once and used again for every later comparison. On search the paper notes that "by using optimized index structures, finding the most similar Quora question can be reduced from 50 hours to a few milliseconds (Johnson et al., 2017)" — and it releases code, named in its own footnote 1 as `https://github.com/UKPLab/sentence-transformers`.

*Beyond the source, and flagged as such*: nothing in a 27 Aug 2019 preprint can establish what it later became, so the following is **not** a claim Reimers & Gurevych make. [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) builds its default Translation LM on the Sentence-BERT objective, i.e. uses an SBERT-style encoder as a drop-in similarity component. Any wider statement about adoption would need a citation database this vault does not hold.

Note the direction of the contribution carefully: SBERT did not invent the sentence-embedding task (InferSent and Universal Sentence Encoder precede it, and the paper benchmarks against both), nor the siamese structure — it showed that **fine-tuning a pretrained transformer** inside that structure beat the alternatives while taking under 20 minutes to train.

## Background

By 2019 BERT had set state-of-the-art results on sentence-pair regression tasks such as semantic textual similarity. The paper describes BERT's setup for these tasks as a **cross-encoder**: "Two sentences are passed to the transformer network and the target value is predicted" (§1). The two sentences are separated by a special `[SEP]` token, multi-head attention is applied "over 12 (base-model) or 24 layers (large-model)", and the output goes to "a simple regression function to derive the final label" (§2).

The paper's stated problem is that this construction does not scale to tasks defined over a *collection* rather than a pair. Its worked example: in a collection of $`n = 10\,000`$ sentences, finding the most similar pair requires $`n(n-1)/2 = 49\,995\,000`$ inference computations, "about 65 hours" on "a modern V100 GPU" (§1). A second example is given for scale: answering a single new query against "the over 40 million existent questions of Quora" as pairwise comparison "would require over 50 hours".

Researchers had already been feeding single sentences through BERT to obtain a fixed-size vector, either by averaging the output layer ("known as BERT embeddings") or by taking the output of the first token (the `[CLS]` token) — both options offered by the bert-as-a-service repository. The paper states that, "Up to our knowledge, there is so far no evaluation if these methods lead to useful sentence embeddings" (§2), and its Table 1 supplies one.

Prior sentence-embedding work the paper positions itself against:
- **Skip-Thought** (Kiros et al., 2015) — "trains an encoder-decoder architecture to predict the surrounding sentences".
- **InferSent** (Conneau et al., 2017) — uses labelled SNLI and MultiNLI data "to train a siamese BiLSTM network with max-pooling over the output", and was shown to "consistently" outperform unsupervised methods like SkipThought.
- **Universal Sentence Encoder** (Cer et al., 2018) — "trains a transformer network and augments unsupervised learning with training on SNLI".
- **Poly-encoders** (Humeau et al., 2019) — also targets the cross-encoder's run-time cost. The paper credits it first — "This idea works for finding the highest scoring sentence in a larger collection." — and then notes two drawbacks: "the score function is not symmetric and the computational overhead is too large for use-cases like clustering, which would require $`O(n^2)`$ score computations".

The paper marks its own departure from earlier sentence-embedding methods: "Previous neural sentence embedding methods started the training from a random initialization. In this publication, we use the pre-trained BERT and RoBERTa network and only fine-tune it" (§2). XLNet was also tested, but "it led in general to worse results than BERT".

## Method

**The addition to BERT is a pooling layer.** SBERT "adds a pooling operation to the output of BERT / RoBERTa to derive a fixed sized sentence embedding" (§3). Three pooling strategies are tried: the output of the `CLS`-token, the **mean** of all output vectors (MEAN), and a max-over-time of the output vectors (MAX). **The default configuration is MEAN.**

**The training arrangement is siamese or triplet.** To fine-tune, the paper creates siamese and triplet networks (citing Schroff et al., 2015) "to update the weights such that the produced sentence embeddings are semantically meaningful and can be compared with cosine-similarity". The two network copies have **tied weights** — Figure 1's caption states this explicitly. Which structure is used "depends on the available training data", and three objective functions are defined:

**Classification objective function.** The two sentence embeddings $`u`$ and $`v`$ are concatenated with the element-wise difference $`|u - v|`$ and multiplied with a trainable weight $`W_t \in \mathbb{R}^{3n \times k}`$:

```math
o = \mathrm{softmax}(W_t(u, v, |u - v|))
```

"where $`n`$ is the dimension of the sentence embeddings and $`k`$ the number of labels. We optimize cross-entropy loss." This is the structure in Figure 1.

**Regression objective function.** The cosine similarity between $`u`$ and $`v`$ is computed (Figure 2), with **mean-squared-error loss** as the objective.

**Triplet objective function.** Given an anchor sentence $`a`$, a positive sentence $`p`$ and a negative sentence $`n`$, "triplet loss tunes the network such that the distance between $`a`$ and $`p`$ is smaller than the distance between $`a`$ and $`n`$", minimising

```math
\max(\lVert s_a - s_p \rVert - \lVert s_a - s_n \rVert + \epsilon,\; 0)
```

with $`s_x`$ the sentence embedding for $`a/n/p`$, $`\lVert \cdot \rVert`$ a distance metric and margin $`\epsilon`$. (The paper uses the letter $`n`$ for three things: the number of sentences in §1, the length of an embedding and the negative sentence in §3.) "Margin $`\epsilon`$ ensures that $`s_p`$ is at least $`\epsilon`$ closer to $`s_a`$ than $`s_n`$." The paper uses **Euclidean distance** and sets $`\epsilon = 1`$.

**Training details (§3.1).** SBERT is trained on the combination of SNLI and MultiNLI. SNLI is "a collection of 570,000 sentence pairs annotated with the labels contradiction, eintailment [sic], and neutral"; MultiNLI "contains 430,000 sentence pairs and covers a range of genres of spoken and written text". SBERT is fine-tuned "with a 3-way softmax-classifier objective function for **one epoch**", using **batch-size 16**, the **Adam** optimizer with **learning rate 2e−5**, and "a linear learning rate warm-up over 10% of the training data". Default pooling is MEAN.

**At inference the classifier is discarded.** The paper is explicit that the concatenation mode "is only relevant for training the softmax classifier. At inference, when predicting similarities for the STS benchmark dataset, only the sentence embeddings $`u`$ and $`v`$ are used in combination with cosine-similarity" (§6).

**Smart batching (§7).** For faster embedding computation the authors implement a batching strategy where "sentences with similar lengths are grouped together and are only padded to the longest element in a mini-batch", which "drastically reduces computational overhead from padding tokens".

## Results

All numbers below are transcribed verbatim from the paper. Correlations are Spearman's rank correlation $`\rho`$ unless stated otherwise; the paper reports STS performance "by convention as $`\rho \times 100`$".

**Why Spearman and not Pearson**: the authors cite their own earlier finding (Reimers et al., 2016) that "Pearson correlation is badly suited for STS", and repeat in §4.3 that it "has some serious drawbacks and should be avoided for comparing STS systems".

**One rule governs every score below that compares two sentence embeddings.** It does not cover the BERT cross-encoder rows of Tables 2 and 3: there BERT reads both sentences together and a regression on its output gives the score. Nor does it cover the row of Misra et al. in Table 3, or Table 5, which is scored by a classifier. For Table 4 the paper does not say which distance decides what is "closer"; the training for it uses Euclidean distance. For comparing embeddings, the paper declines the learned regression functions that state-of-the-art methods often use, since these "work pair-wise and due to the combinatorial explosion those are often not scalable if the collection of sentences reaches a certain size", and states: "Instead, we always use cosine-similarity to compare the similarity between two sentence embeddings." It also records a robustness check: "We ran our experiments also with negative Manhatten [sic] and negative Euclidean distances as similarity measures, but the results for all approaches remained roughly the same."

### Table 1 — Unsupervised STS (no STS-specific training data)

| Model | STS12 | STS13 | STS14 | STS15 | STS16 | STSb | SICK-R | Avg. |
|---|---|---|---|---|---|---|---|---|
| Avg. GloVe embeddings | 55.14 | 70.66 | 59.73 | 68.25 | 63.66 | 58.02 | 53.76 | 61.32 |
| Avg. BERT embeddings | 38.78 | 57.98 | 57.98 | 63.15 | 61.06 | 46.35 | 58.40 | 54.81 |
| BERT CLS-vector | 20.16 | 30.01 | 20.09 | 36.88 | 38.08 | 16.50 | 42.63 | 29.19 |
| InferSent - Glove | 52.86 | 66.75 | 62.15 | 72.77 | 66.87 | 68.03 | 65.65 | 65.01 |
| Universal Sentence Encoder | 64.49 | 67.80 | 64.61 | 76.83 | 73.18 | 74.92 | 76.69 | 71.22 |
| SBERT-NLI-base | 70.97 | 76.53 | 73.19 | 79.09 | 74.30 | 77.03 | 72.91 | 74.89 |
| SBERT-NLI-large | 72.27 | 78.46 | 74.90 | 80.99 | 76.25 | 79.23 | 73.75 | 76.55 |
| SRoBERTa-NLI-base | 71.54 | 72.49 | 70.80 | 78.74 | 73.69 | 77.77 | 74.46 | 74.21 |
| SRoBERTa-NLI-large | 74.53 | 77.00 | 73.18 | 81.85 | 76.82 | 79.10 | 74.29 | 76.68 |

*(The 57.98 appearing at both STS13 and STS14 for "Avg. BERT embeddings" is the source's own value at both cells, confirmed by two independent extractors. The row label "InferSent - Glove" is spelled with a lowercase "l" in Table 1 and as "InferSent - GloVe" in Tables 2 and 3; both are reproduced as printed.)*

**The headline negative result.** "Averaging the BERT embeddings achieves an average correlation of only 54.81, and using the CLS-token output only achieves an average correlation of 29.19. Both are worse than computing average GloVe embeddings" (61.32).

**The positive result, in the paper's own words.** "Using the described siamese network structure and fine-tuning mechanism substantially improves the correlation, outperforming both InferSent and Universal Sentence Encoder substantially." This is §4.1's own verdict on its own table and it belongs beside the two concessions below, not behind them.

**The one loss.** "The only dataset where SBERT performs worse than Universal Sentence Encoder is SICK-R" (76.69 against SBERT-NLI-large's 73.75), for which the paper points to USE's broader training data — "news, question-answer pages and discussion forums" — "which appears to be more suitable to the data of SICK-R", while "SBERT was pre-trained only on Wikipedia (via BERT) and on NLI data". (BERT itself was pretrained on a corpus of books as well as on Wikipedia, see [src-bert-2018](src-bert-2018.md).)

**RoBERTa buys little.** "While RoBERTa was able to improve the performance for several supervised tasks, we only observe minor difference between SBERT and SRoBERTa for generating sentence embeddings."

### Table 2 — Supervised STS (STS benchmark test set)

STSb comprises 8,628 sentence pairs from captions, news and forums, split train 5,749 / dev 1,500 / test 1,379. "BERT systems were trained with 10 random seeds and 4 epochs"; the text adds that all systems were trained with 10 random seeds. The two SBERT-NLI rows under "Not trained for STS" were fine-tuned on NLI data only. The SBERT and SRoBERTa rows trained on STSb use the regression objective for that step: "We use the training set to fine-tune SBERT using the regression objective function. At prediction time, we compute the cosine-similarity between the sentence embeddings."

| Model | Spearman |
|---|---|
| **Not trained for STS** | |
| Avg. GloVe embeddings | 58.02 |
| Avg. BERT embeddings | 46.35 |
| InferSent - GloVe | 68.03 |
| Universal Sentence Encoder | 74.92 |
| SBERT-NLI-base | 77.03 |
| SBERT-NLI-large | 79.23 |
| **Trained on STS benchmark dataset** | |
| BERT-STSb-base | 84.30 ± 0.76 |
| SBERT-STSb-base | 84.67 ± 0.19 |
| SRoBERTa-STSb-base | 84.92 ± 0.34 |
| BERT-STSb-large | 85.64 ± 0.81 |
| SBERT-STSb-large | 84.45 ± 0.43 |
| SRoBERTa-STSb-large | 85.02 ± 0.76 |
| **Trained on NLI data + STS benchmark data** | |
| BERT-NLI-STSb-base | 88.33 ± 0.19 |
| SBERT-NLI-STSb-base | 85.35 ± 0.17 |
| SRoBERTa-NLI-STSb-base | 84.79 ± 0.38 |
| BERT-NLI-STSb-large | 88.77 ± 0.46 |
| SBERT-NLI-STSb-large | 86.10 ± 0.13 |
| SRoBERTa-NLI-STSb-large | 86.15 ± 0.35 |

**Read this table for what it concedes.** Where the task *is* a supervised pair-scoring benchmark and the cost of joint reading is affordable, the BERT cross-encoder is the stronger model in three of Table 2's four BERT-vs-SBERT pairings: 88.77 against SBERT's 86.10 in the large NLI+STSb setting, and likewise at NLI+STSb-base and STSb-large. The fourth runs the other way — SBERT-STSb-base 84.67 against BERT-STSb-base 84.30. The paper's own summary of the two-step strategy is that first training on NLI then on STSb "leads to a slight improvement of 1-2 points", and that this "had an especially large impact for the BERT cross-encoder, which improved the performance by 3-4 points". It also states: "We do not observe a significant difference between BERT and RoBERTa."

### Table 3 — Argument Facet Similarity (AFS)

The AFS corpus (Misra et al., 2016) annotated 6,000 sentential argument pairs from social-media dialogs on three controversial topics — gun control, gay marriage and death penalty — "on a scale from 0 ('different topic') to 5 ('completely equivalent')". SBERT is fine-tuned here with the regression objective.

**Read the column headers before the numbers.** Table 3's caption defines them, and they are not the page-wide default: `r` is the **average Pearson** correlation and `ρ` the **average Spearman's rank** correlation — "Average Pearson correlation r and average Spearman's rank correlation ρ on the Argument Facet Similarity (AFS) corpus". This is the one table on this page that states otherwise against the convention set above. The SVR row's `-` is the source's own.

**The two evaluation setups, and why there are two.** The 10-fold rows follow Misra et al.'s own protocol, and the paper states its limitation in its own voice: "A drawback of this evaluation setup is that it is not clear how well approaches generalize to different topics." The cross-topic rows exist to answer that: "Two topics serve for training and the approach is evaluated on the left-out topic. We repeat this for all three topics and average the results."

"To be considered similar, arguments must not only make similar claims, but also provide a similar reasoning. Further, the lexical gap between the sentences in AFS is much larger. Hence, simple unsupervised methods as well as state-of-the-art STS systems perform badly on this dataset (Reimers et al., 2019)."

| Model | r | ρ |
|---|---|---|
| **Unsupervised methods** | | |
| tf-idf | 46.77 | 42.95 |
| Avg. GloVe embeddings | 32.40 | 34.00 |
| InferSent - GloVe | 27.08 | 26.63 |
| **10-fold Cross-Validation** | | |
| SVR (Misra et al., 2016) | 63.33 | - |
| BERT-AFS-base | 77.20 | 74.84 |
| SBERT-AFS-base | 76.57 | 74.13 |
| BERT-AFS-large | 78.68 | 76.38 |
| SBERT-AFS-large | 77.85 | 75.93 |
| **Cross-Topic Evaluation** | | |
| BERT-AFS-base | 58.49 | 57.23 |
| SBERT-AFS-base | 52.34 | 50.65 |
| BERT-AFS-large | 62.02 | 60.34 |
| SBERT-AFS-large | 53.82 | 53.10 |

**This is the paper's clearest statement of its own limitation.** In 10-fold cross-validation SBERT is "nearly on-par with BERT", but in the cross-topic setup "we observe a performance drop of SBERT by about 7 points Spearman correlation". **Read that drop against BERT, not against SBERT's own 10-fold row**: it is the SBERT-vs-BERT gap *within* the cross-topic block (base 57.23 − 50.65 = 6.58; large 60.34 − 53.10 = 7.24). SBERT's own fall from its 10-fold rows is much larger (74.13 → 50.65) and is not what this sentence measures. The paper's explanation is mechanical rather than incidental: "BERT is able to use attention to compare directly both sentences (e.g. word-by-word comparison), while SBERT must map individual sentences from an unseen topic to a vector space such that arguments with similar claims and reasons are close. This is a much more challenging task, which appears to require more than just two topics for training to work on-par with BERT."

### Table 4 — Wikipedia sections triplets (Dor et al., 2018)

Trained with the **triplet objective** for one epoch on "about 1.8 Million training triplets" and evaluated on **222,957** test triplets from a distinct set of Wikipedia articles. The metric is accuracy: "Is the positive example closer to the anchor than the negative example?" The dataset is built on Dor et al.'s assumption "that sentences in the same section are thematically closer than sentences in different sections", giving "weakly labeled sentence triplets". The model of Dor et al. in the table is a BiLSTM trained with triplet loss, which SBERT "clearly outperforms".

| Model | Accuracy |
|---|---|
| mean-vectors | 0.65 |
| skip-thoughts-CS | 0.62 |
| Dor et al. | 0.74 |
| SBERT-WikiSec-base | 0.8042 |
| SBERT-WikiSec-large | 0.8078 |
| SRoBERTa-WikiSec-base | 0.7945 |
| SRoBERTa-WikiSec-large | 0.7973 |

### Table 5 — SentEval transfer tasks

SentEval (Conneau and Kiela, 2018) uses the sentence embeddings as **features for a logistic regression classifier**, trained in a 10-fold cross-validation setup. The scores are the prediction accuracy on the test fold, in percent, not correlations. The seven tasks are MR (sentiment of movie reviews), CR (sentiment of customer reviews), SUBJ (whether a sentence is subjective), MPQA (polarity of opinions in news text), SST (the Stanford Sentiment Treebank with two labels), TREC (type of question) and MRPC (the Microsoft Research Paraphrase Corpus).

| Model | MR | CR | SUBJ | MPQA | SST | TREC | MRPC | Avg. |
|---|---|---|---|---|---|---|---|---|
| Avg. GloVe embeddings | 77.25 | 78.30 | 91.17 | 87.85 | 80.18 | 83.0 | 72.87 | 81.52 |
| Avg. fast-text embeddings | 77.96 | 79.23 | 91.68 | 87.81 | 82.15 | 83.6 | 74.49 | 82.42 |
| Avg. BERT embeddings | 78.66 | 86.25 | 94.37 | 88.66 | 84.40 | 92.8 | 69.45 | 84.94 |
| BERT CLS-vector | 78.68 | 84.85 | 94.21 | 88.23 | 84.13 | 91.4 | 71.13 | 84.66 |
| InferSent - GloVe | 81.57 | 86.54 | 92.50 | 90.38 | 84.18 | 88.2 | 75.77 | 85.59 |
| Universal Sentence Encoder | 80.09 | 85.19 | 93.98 | 86.70 | 86.38 | 93.2 | 70.14 | 85.10 |
| SBERT-NLI-base | 83.64 | 89.43 | 94.39 | 89.86 | 88.96 | 89.6 | 76.00 | 87.41 |
| SBERT-NLI-large | 84.88 | 90.07 | 94.52 | 90.33 | 90.66 | 87.4 | 75.94 | 87.69 |

*(The TREC column is printed to one decimal place while every other column carries two; reproduced as printed.)*

"SBERT is able to achieve the best performance in 5 out of 7 tasks. The average performance increases by about 2 percentage points compared to InferSent as well as the Universal Sentence Encoder."

"Even though transfer learning is not the purpose of SBERT, it outperforms other state-of-the-art sentence embeddings methods on this task."

**A scope caveat the paper states itself, in its own voice, before reporting these numbers**: "The purpose of SBERT sentence embeddings are not to be used for transfer learning for other tasks. Here, we think fine-tuning BERT as described by Devlin et al. (2018) for new tasks is the more suitable method, as it updates all layers of the BERT network." The paper qualifies that itself in the very next sentence: "However, SentEval can still give an impression on the quality of our sentence embeddings for various tasks."

**The apparent contradiction with Table 1, and the paper's resolution.** Averaged BERT embeddings score badly on STS (Table 1) yet decently on SentEval (Table 5). The paper attributes this to the evaluation setup, not to the embeddings changing: "For the STS tasks, we used cosine-similarity… Cosine-similarity treats all dimensions equally. In contrast, SentEval fits a logistic regression classifier to the sentence embeddings. This allows that certain dimensions can have higher or lower impact on the classification result." Its conclusion covers both settings. For similarity measures, average BERT embeddings and the CLS output "return sentence embeddings that are infeasible to be used with cosine-similarity or with Manhatten [sic] / Euclidean distance." For transfer learning, "they yield slightly worse results than InferSent or Universal Sentence Encoder."

"The only dataset where SBERT is significantly worse than Universal Sentence Encoder is the TREC dataset." Its explanation — "Universal Sentence Encoder was pre-trained on question-answering data, which appears to be beneficial for the question-type classification task of the TREC dataset."

### Table 6 — Ablation study

Each configuration is trained with 10 different random seeds and the performances averaged. The NLI column uses the classification objective on SNLI + MultiNLI, and the source scopes it to the base model — "For the classification objective function, we train SBERT-base on the SNLI and the Multi-NLI dataset"; the STSb column uses the regression objective on the STSb training set. Both are evaluated on the **development** split of STSb, by cosine similarity and Spearman correlation. Concatenation scores are reported with MEAN pooling only.

| | NLI | STSb |
|---|---|---|
| **Pooling Strategy** | | |
| MEAN | 80.78 | 87.44 |
| MAX | 79.07 | 69.92 |
| CLS | 79.80 | 86.62 |
| **Concatenation** | | |
| $`(u, v)`$ | 66.04 | - |
| $`(\lvert u - v \rvert)`$ | 69.78 | - |
| $`(u * v)`$ | 70.54 | - |
| $`(\lvert u - v \rvert, u * v)`$ | 78.37 | - |
| $`(u, v, u * v)`$ | 77.44 | - |
| $`(u, v, \lvert u - v \rvert)`$ | 80.78 | - |
| $`(u, v, \lvert u - v \rvert, u * v)`$ | 80.44 | - |

Findings, in the paper's own framing: with the classification objective on NLI data "the pooling strategy has a rather minor impact. The impact of the concatenation mode is much larger." InferSent and Universal Sentence Encoder both use $`(u, v, |u-v|, u*v)`$, "However, in our architecture, adding the element-wise $`u * v`$ decreased the performance." **"The most important component is the element-wise difference $`|u - v|`$."** With the regression objective, by contrast, "the pooling strategy has a large impact. There, the MAX strategy perform significantly worse than MEAN or CLS-token strategy" (69.92 against 87.44), which the paper flags as "in contrast to (Conneau et al., 2017), who found it beneficial for the BiLSTM-layer of InferSent to use MAX instead of MEAN pooling".

### Table 7 — Computational efficiency

Sentences per second; higher is better. Measured on "a server with Intel i7-5820K CPU @ 3.30GHz, Nvidia Tesla V100 GPU, CUDA 9.2 and cuDNN", using the STS benchmark sentences. The implementations differ and the paper says so: average GloVe is computed "using a simple for-loop with python dictionary lookups and NumPy", "InferSent is based on PyTorch", Universal Sentence Encoder is the TensorFlow Hub version (`universal-sentence-encoder-large/3`, footnote 5) "which is based on TensorFlow", and "SBERT is based on PyTorch".

| Model | CPU | GPU |
|---|---|---|
| Avg. GloVe embeddings | 6469 | - |
| InferSent | 137 | 1876 |
| Universal Sentence Encoder | 67 | 1318 |
| SBERT-base | 44 | 1378 |
| SBERT-base - smart batching | 83 | 2042 |

"On CPU, InferSent is about 65% faster than SBERT. This is due to the much simpler network architecture." On GPU, "SBERT with smart batching is about 9% faster than InferSent and about 55% faster than Universal Sentence Encoder." Smart batching itself "achieves a speed-up of 89% on CPU and 48% on GPU", and "Average GloVe embeddings is obviously by a large margin the fastest method to compute sentence embeddings".

## Figures
> Figure images extracted **2026-08-19** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.2`); manifest: `wiki/source-figures/src-sentence-bert-2019/manifest.json`. Both figures carry Docling Tier-1 ("high"-quality) captions, and each embedded image was **visually verified** against its caption at ingest. `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source; the captions were diffed against the **PDF text layer**, not against the manifest — both are verbatim. Docling additionally detected **7** tables, matching the paper's Tables 1–7, which are transcribed in `## Results`; the manifest records this under `extraction_caveats` with the string "not yet copied to manifest; **v0.1 limitation**". That version token is the wrapper's own hardcoded caveat text and does **not** describe the wrapper that ran here, which reports `wrapper_version: 0.4-aikp.2`; the two readings of that token are recorded rather than adjudicated here: it may be a stale hardcode, or it may be the script's own `v0.N` vintage convention — the same file comments changes as `v0.2:` and `v0.4:` — under which it reads "a limitation dating from v0.1". Either way the script lives in a governance path this lane does not edit.

- **Figure 1 — SBERT with the classification objective.** "SBERT architecture with classification objective function, e.g., for fine-tuning on SNLI dataset. The two BERT networks have tied weights (siamese network structure)."
  ![Figure 1 — Sentence A and Sentence B each pass through a BERT box then a pooling box, producing u and v; both feed a concatenation box labelled (u, v, |u-v|), which feeds a Softmax classifier](../figures/src-sentence-bert-2019/fig-01-page-3.png)
  *Source: Reimers & Gurevych (2019), "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", Fig 1. Image source: [arXiv:1908.10084v1](https://arxiv.org/abs/1908.10084v1). Licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*
  Read precisely: the diagram draws **two separate BERT boxes**, one per sentence. That they share one set of weights is asserted in the caption and is **not** depicted by any drawn element — no arrow, brace or shared block links the two boxes.

- **Figure 2 — SBERT at inference.** "SBERT architecture at inference, for example, to compute similarity scores. This architecture is also used with the regression objective function."
  ![Figure 2 — the same two-branch structure, but u and v feed a cosine-sim(u, v) box whose output is annotated with the range -1 … 1](../figures/src-sentence-bert-2019/fig-02-page-3.png)
  *Source: Reimers & Gurevych (2019), "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", Fig 2. Image source: [arXiv:1908.10084v1](https://arxiv.org/abs/1908.10084v1). Licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The image was extracted from the paper's PDF by an automated tool (cropped to the figure) and was not otherwise edited.*
  The two branches below the top box are identical to Figure 1's; the difference is entirely in what sits above them — `cosine-sim(u, v)` with an annotated output range of `-1 … 1`, in place of the concatenation and softmax classifier. The figure shows the arrangement without the classifier: above the two embeddings there is only the cosine similarity, which has no weights to learn (this page's remark).

## Key innovation

Two ideas, which the paper combines.

1. **Put a pretrained transformer inside a siamese network and fine-tune it.** Sentence embeddings and siamese training both predate this paper — InferSent is a siamese BiLSTM trained on the same NLI data. What was new is starting from **pretrained** BERT/RoBERTa rather than random initialisation. The paper states the consequence directly: "This reduces significantly the needed training time: SBERT can be tuned in less than 20 minutes, while yielding better results than comparable sentence embedding methods."

2. **Make the number of model runs linear when all pairs of a collection are compared.** Because each sentence is encoded independently, the cost of finding the most similar pair among $`n`$ sentences falls from $`O(n^2)`$ cross-encoder inferences to $`n`$ encodings plus $`O(n^2)`$ *vector* comparisons — and the second term is cheap enough to be near-free (~0.01 seconds for $`n = 10\,000`$). The paper's own figures for $`n = 10\,000`$: about 65 hours with BERT, about 5 seconds with SBERT. Search is a different task: for one new query against a stored collection, BERT needs one run for each stored sentence, SBERT one run for the query, and the vectors can be compared with the help of an optimized index.

A third contribution is a negative result: **averaging BERT's output layer, or taking its `[CLS]` vector, produces sentence embeddings that are worse on average than averaged GloVe vectors under cosine similarity** (Table 1). This is what the paper supplies where §2 notes that, to the authors' knowledge, no such evaluation existed.

## Lineage

**Grew out of**

- Schroff, 2015, FaceNet: A unified embedding for face recognition and clustering (`schroff2015facenet`; method; no page here). For: Sentence-BERT (SBERT). Kept: networks with shared weights that are trained on pairs or triplets of examples so that distances between their outputs carry meaning (siamese and triplet networks). Changed: applied to pretrained BERT networks and sentences. “we create siamese and triplet networks (Schroff et al., 2015) to update the weights such that the produced sentence embeddings are semantically meaningful and can be compared with cosine-similarity.” (PDF p. 3)
- [BERT](src-bert-2018.md) (`devlin2019bert`; method and weights). For: Sentence-BERT (SBERT). Kept: the pretrained BERT network, whose output is pooled into a sentence vector. Changed: a pooling step is added and two or three copies with tied weights are fine-tuned so that sentence vectors can be compared directly. “(SBERT), a modification of the pretrained BERT network that use siamese and triplet network structures to derive semantically meaningful sentence embeddings” (PDF p. 1)
- [RoBERTa](src-roberta-2019.md) (`liu2019roberta`; weights). For: SRoBERTa. Kept: the pretrained RoBERTa network. Changed: pooling and fine-tuning in a siamese or triplet structure, as for BERT. “In this publication, we use the pre-trained BERT and RoBERTa network and only ﬁne-tune it to yield useful sentence embeddings.” (PDF p. 3)

**Source not named**

- The pooling step (mean of the output vectors as default) and the classification objective over (u, v, |u - v|) are given without a source; for pooling, the related work mentions that others had already averaged the outputs of BERT, and for the objective the paper only compares its classifier inputs with those of InferSent and Universal Sentence Encoder.

## Connections

- [src-bert-2018](src-bert-2018.md) (builds-on) BERT: SBERT is the pretrained BERT network with a pooling step added, fine-tuned in copies that share their weights, so that every sentence gets a vector of its own. BERT itself, which reads two sentences together, is also the comparison.
- [src-roberta-2019](src-roberta-2019.md) (builds-on) RoBERTa: SRoBERTa, the paper's variant with RoBERTa, starts from the pretrained RoBERTa network in place of BERT and is fine-tuned in the same way. The authors saw only minor differences between the two for sentence vectors.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: The authors use Adam to adjust SBERT’s weights during fine-tuning.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: SBERT works with the Transformer architecture by way of BERT, which the paper describes as a pre-trained transformer network made of stacked transformer layers. It sees an advantage of such networks in their efficiency on graphics processors.
- [src-lstm-1997](src-lstm-1997.md) (compares-with) LSTM: The paper compares its method, built from transformer layers, with two methods built on LSTM networks. It does better than both, InferSent on sentence similarity and the model of Dor et al. on Wikipedia sections; with sentences of similar length grouped together it is slightly faster than InferSent on graphics processors, but slower on ordinary processors.
- [text-embedding-and-retrieval](../concepts/text-embedding-and-retrieval.md) (applies) Text embedding and retrieval: The paper presents a model that turns each sentence into an embedding, a list of numbers of fixed length that reflects the meaning of the sentence.
- [src-rag-2020](src-rag-2020.md) (related) RAG: Both use BERT-based models to produce separate vectors for similarity search. SBERT uses sentence vectors to find or group similar sentences, and RAG uses vectors to retrieve documents that provide context for generating text.
- [attention](../concepts/attention.md) (related) Attention: Attention comes up where the paper explains a limit of SBERT. With it, BERT can compare two sentences directly, word by word, whereas SBERT has to turn each sentence into numbers on its own.
- [softmax](../concepts/softmax.md) (related) Softmax: In one training setup, SBERT combines the two sentence vectors with their differences. A softmax classifier uses those values to assign a label such as contradiction or entailment.
- [src-autogen-2023](src-autogen-2023.md) (later-work) AutoGen: A later paper that takes something from this work into its own.
- [src-c-pack-2023](src-c-pack-2023.md) (later-work) C-Pack: A later paper that takes something from this work into its own.
- [src-e5-2022](src-e5-2022.md) (later-work) E5: A later paper that mentions this work.
- [src-mteb-2022](src-mteb-2022.md) (later-work) MTEB: A later paper that studies or tests this work.
- [src-omicos-2026](src-omicos-2026.md) (later-work) OmicOS: A later paper that takes something from this work into its own.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (later-work) On-premise medical AI agents: A later paper that takes something from this work into its own.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that sets itself beside this work.
- [src-scbasecount-2026](src-scbasecount-2026.md) (later-work) scBaseCount: A later paper that takes something from this work into its own.
- [src-storm-2024](src-storm-2024.md) (later-work) STORM: A later paper that takes something from this work into its own.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that takes something from this work into its own.

## Common confusions

1. **SBERT is not a new pretrained model.** It is pretrained BERT (or RoBERTa) plus a pooling layer, fine-tuned. §2: "we use the pre-trained BERT and RoBERTa network and only fine-tune it". The paper is loose with the word: in the caption of Table 2 and in §4.1 it also calls the training on NLI data pretraining. That step is further training with labels, which this page calls fine-tuning.

2. **"Siamese" does not mean two networks.** It means *one* set of weights applied twice. Figure 1 draws two BERT boxes; its caption states "The two BERT networks have tied weights (siamese network structure)."

3. **Bi-encoder vs cross-encoder is the whole point.** A cross-encoder reads both sentences together and outputs a score for that pair; a bi-encoder encodes each sentence separately into a reusable vector. The paper uses the term "cross-encoder" for BERT's setup (§1); **"bi-encoder" is not this paper's word** and is supplied here as a reading aid (see `## Glossary terms`). The trade is accuracy for reusability, and the paper measures both directions.

4. **SBERT is not uniformly better than BERT; its advantage over the BERT cross-encoder is cost, when many sentences are compared with each other or a new one with a large collection.** For a single pair the paper reports no saving. The comparison also depends on what "BERT" means. Against the sentence vectors taken from BERT without fine-tuning (Table 1), SBERT is clearly ahead. Against the BERT cross-encoder on STSb (Table 2), SBERT is behind in three of four pairings, for example 86.10 against 88.77 (large, trained on NLI and STSb), and ahead in one. On cross-topic AFS (Table 3) it is behind by about 7 points. Reading only Table 1 gives the wrong impression.

5. **"BERT embeddings" in Table 1 means averaged output, not SBERT.** The rows "Avg. BERT embeddings" (54.81) and "BERT CLS-vector" (29.19) are the naive baselines the paper argues against, not any system it proposes.

6. **The softmax classifier is a training device, not part of the model you deploy.** §6: at inference "only the sentence embeddings $`u`$ and $`v`$ are used in combination with cosine-similarity". The concatenation mode $`(u, v, |u-v|)`$ and the weight $`W_t`$ exist only during classification-objective training.

7. **The element-wise difference is not decoration.** The ablation ranks it as "the most important component"; dropping to plain $`(u, v)`$ costs 14.74 points on the STSb development set (80.78 → 66.04).

8. **The 7 STS tasks and SentEval's 7 tasks are different sevens.** Table 1's are STS12–STS16, STSb and SICK-R; Table 5's are MR, CR, SUBJ, MPQA, SST, TREC and MRPC. The coincidence of count is not a correspondence.

9. **Fine-tuning on NLI does not make SBERT an inference model.** The NLI labels are a *training signal*; the deployed artefact is an embedding function. The paper reports that earlier work (Conneau et al., 2017; Cer et al., 2018) found "that the SNLI datasets are suitable for training sentence embeddings".

10. **Fast search is not the same as good search.** The paper gives times for finding similar sentences and for clustering, but no score for how good the results of a search or a clustering are. Its quality tests are on sentence similarity, argument similarity, section triplets and classification.

## Glossary terms
- **Sentence embedding** — a fixed-size vector representing a whole sentence, such that (the aim) semantically similar sentences lie close together. The paper's own gloss, in footnote 2: "With semantically meaningful we mean that semantically similar sentences are close in vector space."
- **Siamese network** — one network with one set of weights applied to two inputs, so both land in the same vector space. Cited to Schroff et al. (2015) together with triplet networks.
- **Cross-encoder** — the paper's term for BERT's pair setup: both sentences are fed in together and a target value is predicted for that pair. Accurate, but produces nothing reusable.
- **Bi-encoder** — the complementary arrangement SBERT uses: each sentence encoded independently, compared afterwards. *(The paper uses "cross-encoder" explicitly; the matching term "bi-encoder" is standard in the later literature and is supplied here as a reading aid rather than quoted from this source.)* It is not the same as *siamese*: a bi-encoder may use two different encoders, as the retriever of [RAG](src-rag-2020.md) does, while the branches of SBERT share one set of weights.
- **Pooling** — collapsing BERT's per-token output vectors into one sentence vector. Three strategies evaluated: MEAN (default), MAX, CLS.
- **Cosine similarity** — the measure used to compare sentence embeddings in Tables 1, 2, 3 and 6 (not for the BERT cross-encoder rows). It treats all dimensions equally, while the classifier behind Table 5 can give them different weight; the paper names this as the reason why averaged BERT does badly in Table 1 and decently in Table 5.
- **Triplet loss** — anchor/positive/negative objective with margin $`\epsilon`$; here Euclidean distance and $`\epsilon = 1`$.
- **STS (semantic textual similarity)** — the task family of scoring how similar two sentences are; STS12–STS16 are SemEval tasks, STSb the STS benchmark, SICK-R the SICK relatedness dataset.
- **SNLI / MultiNLI** — the natural-language-inference corpora used for fine-tuning; 570,000 and 430,000 sentence pairs respectively, labelled entailment / contradiction / neutral.
- **SentEval** — an evaluation toolkit that trains a logistic regression classifier on frozen sentence embeddings across transfer tasks.
- **Smart batching** — grouping similar-length sentences so padding is minimised; 89% CPU and 48% GPU speed-up.
- **Spearman's rank correlation ($`\rho`$)** — the STS metric used here, chosen over Pearson on the authors' own prior finding.

## Quotes
- On the cost that motivates the paper: "Finding the most similar pair in a collection of 10,000 sentences requires about 50 million inference computations (~65 hours) with BERT." (Abstract)
- On what SBERT is: "a modification of the pretrained BERT network that use siamese and triplet network structures to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity." (Abstract)
- On the gain: "This reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds with SBERT, while maintaining the accuracy from BERT." (Abstract; Tables 2 and 3 above show where the BERT cross-encoder stays ahead)
- The negative result: "As we will show, this common practice yields rather bad sentence embeddings, often worse than averaging GloVe embeddings (Pennington et al., 2014)." (§1)
- The evaluation gap the paper fills: "Up to our knowledge, there is so far no evaluation if these methods lead to useful sentence embeddings." (§2)
- The departure from prior work: "Previous neural sentence embedding methods started the training from a random initialization. In this publication, we use the pre-trained BERT and RoBERTa network and only fine-tune it to yield useful sentence embeddings." (§2)
- On training cost: "SBERT can be tuned in less than 20 minutes, while yielding better results than comparable sentence embedding methods." (§2)
- The ablation's headline: "The most important component is the element-wise difference $`|u - v|`$." (§6)
- The self-imposed scope limit: "The purpose of SBERT sentence embeddings are not to be used for transfer learning for other tasks." (§5)
- The measured limitation: "However, in the cross-topic evaluation, we observe a performance drop of SBERT by about 7 points Spearman correlation." (§4.3)
- "We evaluated the quality on various common benchmarks, where it could achieve a significant improvement over state-of-the-art sentence embeddings methods." (§8)
- The conclusion's scoped negative: "We showed that BERT out-of-the-box maps sentences to a vector space that is rather unsuitable to be used with common similarity measures like cosine-similarity." (§8)
- On RoBERTa: "Replacing BERT with RoBERTa did not yield a significant improvement in our experiments." (§8)

## Open Questions

**Q1 — `paradigm: supervised` is a taxonomy call, not a claim the paper makes.** The paper never labels its own paradigm. The enum admits exactly one value (§Enums), and three objectives compete for it. The classification objective — the headline recipe, and the one used for every SBERT-NLI row in Tables 1, 2 and 5 — trains on SNLI + MultiNLI, roughly a million **labelled** pairs (570,000 + 430,000, the page's own sum of two figures the paper states separately), with a 3-way softmax and cross-entropy; the regression objective fits gold STSb similarity scores with MSE. Both are plainly supervised. The triplet objective is the dissenting arm: it is metric learning, which shares the pull-close/push-apart geometry of the `contrastive` bucket though not its usual softmax-over-similarities loss, and the vault's `contrastive` pages ([src-simclr-2020](src-simclr-2020.md), [src-moco-2019](src-moco-2019.md), [src-clip-2021](src-clip-2021.md)) are augmentation- or pairing-based methods that use no class labels, while SBERT's main recipe is trained on labelled pairs. The paper also calls the Wikipedia triplet data "weakly labeled" itself (§4.4), i.e. labelled, not unlabelled. `supervised` is therefore the best single value, and the residue is recorded here rather than hidden. *Vault-page names in this paragraph are as of 2026-08-19 on this ingest lane; a sibling lane can add pages carrying either value.*

**Q2 — `venue` comes from the publisher's record, not from the PDF.** The v1 PDF carries the arXiv stamp `arXiv:1908.10084v1 [cs.CL] 27 Aug 2019` and **no** venue banner — unlike some preprints in this vault, whose running header states a submission target. The ACL Anthology lists the paper with the same title and authors in the proceedings of EMNLP-IJCNLP 2019 (November 2019, pages 3982–3992, DOI 10.18653/v1/D19-1410; https://aclanthology.org/D19-1410/, read on 2026-12-29), and the arXiv record carries the comment "Published at EMNLP 2019". All statements on this page rest on arXiv v1; the published version was not compared with it.

**Q3 — §1's "11.7 points" and "5.5 points" reconcile against SRoBERTa, not SBERT.** §1 states "SBERT achieves an improvement of 11.7 points compared to InferSent and 5.5 points compared to Universal Sentence Encoder" on the seven STS tasks. Against Table 1's Avg. column those match **SRoBERTa-NLI-large** (76.68 − 65.01 = 11.67; 76.68 − 71.22 = 5.46). The best *SBERT* row, SBERT-NLI-large at 76.55, gives 11.54 and 5.33. The SentEval figures in the following sentence ("2.1 and 2.6 points") do reconcile against SBERT-NLI-large (87.69 − 85.59 = 2.10; 87.69 − 85.10 = 2.59). Recorded, not corrected: these are the authors' own numbers and the academic-integrity rule forbids editing a page toward a recomputation. The most likely reading is that "SBERT" in the sentence with the 11.7 and 5.5 points is a family name that also covers SRoBERTa.

**Q4 — Table 7's CPU claim uses the smart-batching row.** "On CPU, InferSent is about 65% faster than SBERT" reconciles as 137 / 83 = 1.65, i.e. against `SBERT-base - smart batching`. Against the plain `SBERT-base` row (44) the ratio is 3.11, which would be "211% faster". The paper's sentence does not name which row it means. Recorded so no later pass files this as an arithmetic error.

**Q5 — what a `## Figures` reader cannot get from the two figures.** Both are schematics; the only number in them is the output range of cosine similarity in Figure 2, −1 … 1. The results on this page come from the text and the seven tables. There is no figure whose visual content this page relies on, so the figure-reading hazards that dominate other pages in this vault do not arise here.

**Q6 — the source's own misspellings are reproduced, never repaired.** The paper writes "eintailment" (its only spelling of that label — the correct form appears nowhere in the document), "Semantic Textual Semilarity" once in §2, and "Manhatten" at all three of its occurrences. Where this page quotes them it marks them `[sic]`; where it writes in its own voice it spells them correctly. A future pass must not "fix" the quotations.
