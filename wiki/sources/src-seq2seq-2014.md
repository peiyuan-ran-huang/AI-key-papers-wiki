---
title: "Sequence to sequence learning with neural networks (Seq2Seq)"
type: source
tags: [NLP, RNN, LSTM, encoder-decoder, machine-translation]
created: 2026-11-26
last_updated: 2026-12-28
status: cross-verified
sources: [sutskever2014seq2seq]
citation_key: sutskever2014seq2seq
url: "https://papers.nips.cc/paper_files/paper/2014/hash/5a18e133cbf9f257297f410bb7eca942-Abstract.html"
year: 2014
venue: "Advances in Neural Information Processing Systems 27 (NIPS 2014)"
category: nlp
architecture_family: rnn-lstm
paradigm: supervised
task: machine-translation
key_innovation: "A deep LSTM encodes a variable-length source sentence into a fixed-size vector, and a separate deep LSTM uses that vector to generate a variable-length translation."
lineage: [hochreiter1997lstm, kalchbrenner2013translation, cho2014rnnencdec]
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-14
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Sequence to Sequence Learning with Neural Networks (2014)

## TL;DR

Ilya Sutskever, Oriol Vinyals, and Quoc V. Le trained two deep LSTMs end to end on paired English and French sentences. The first compresses the source into a single vector, and the second generates the translation one word at a time. On the WMT’14 English-to-French test set, their best direct system scored **34.81** BLEU against the phrase-based baseline’s **33.30**. A separate experiment scored **36.5** by reranking the baseline’s candidates (§1, Tables 1 and 2).

## 🎓 For the newcomer

- **Intuition.** Read the whole sentence, keep a fixed-size summary, then write the translation from that summary and the words already written. The model learns when to stop by predicting an end-of-sentence token. Reading the English words in reverse brings the start of the source sentence close to the start of the translation in the computation (§2).
- **Prerequisites.** [Long short-term memory](src-lstm-1997.md) explains the recurrent memory cell. [Embeddings](../concepts/embedding-space.md) explain how words can be represented as vectors. [softmax](../concepts/softmax.md) turns the decoder’s scores into probabilities over its next-word choices.
- **Analogy.** Consider a clinical registry that reduces a patient’s variable-length visit history to a fixed set of longitudinal features before a downstream model uses them. Both designs make the downstream stage depend on what survives the summary. Here the summary is learned from translation pairs, and the downstream model produces a sequence.
- **Why it mattered.** An ensemble of the same end-to-end neural architecture handled the variable lengths of both texts and exceeded a mature phrase-based baseline on this benchmark. The fixed-size interface also gives a concrete point of comparison for attention-based translation (§§1–2, 4, Table 1).

## Background

The task maps an ordered source sequence to a target sequence of potentially different length. Word correspondences can be non-monotonic across languages, so the two sequences cannot generally be handled as aligned input–output pairs at each time step. The paper situates its approach alongside Kalchbrenner and Blunsom’s sentence-vector model [18], Cho et al.’s RNN encoder–decoder [5], and Bahdanau et al.’s attention-based translation [2] (§§1, 2, 4).

## Method

**Encoder and decoder (§2, Eq. 1).** A recurrent encoder reads $`(x_1,\ldots,x_T)`$ and represents it by its last hidden state $`v`$. The decoder starts from $`v`$ and models the probability of a target sequence of length $`T'`$ as

```math
p(y_1,\ldots,y_{T'}\mid x_1,\ldots,x_T)
= \prod_{t=1}^{T'} p(y_t\mid v,y_1,\ldots,y_{t-1}).
```

Each factor is a softmax over the target vocabulary. Both sequences use an end-of-sentence token, `<EOS>`. In the experiments, the encoder and decoder are separate LSTMs. Reversing the words in the source at training and test time leaves the target in its original order (§§1–2). The authors hypothesize that the reversal improves optimization by reducing the minimum time lag for some source–target correspondences. They report that the average distance between corresponding words stays unchanged (§3.3).

**Data and training (§§3.1–3.5).** The selected parallel training subset contains **12M sentences**, comprising **304M English words** and **348M French words**. The source and target vocabularies contain **160,000** and **80,000** frequent words, respectively. Other words map to `UNK`. The reported configuration uses **4** layers with **1000** cells at each layer and **1000**-dimensional word embeddings. The paper reports **380M** parameters per model, including **64M** recurrent connections. Training maximizes the mean log probability of the reference translation given its source. The authors use stochastic gradient descent without momentum, a batch size of **128**, and gradient norm clipping at **5**. The learning rate starts at **0.7**, is halved every half epoch after **5** epochs, and training lasts **7.5** epochs.

**Two ways to translate (§3.2, Eq. 2).** Direct decoding uses approximate left-to-right beam search. At each step it extends partial translations with vocabulary words and retains the highest-scoring prefixes up to the beam width. Appending `<EOS>` moves a hypothesis to the completed set. In the rescoring experiment, the phrase-based system supplies a **1000-best** list. Each candidate gets the even average of its original score and its LSTM log probability.

## Results

The paper reports cased BLEU on the tokenized WMT’14 English-to-French test set, labeled `ntst14` in Tables 1 and 2 (§3.6). Higher scores indicate better agreement with the reference translations under this scoring procedure.

**Table 1.** Direct decoding and reported comparisons.

| Method | Test BLEU |
| --- | ---: |
| Bahdanau et al. [2] | 28.45 |
| Phrase-based baseline [29] | 33.30 |
| Single forward LSTM, beam size 12 | 26.17 |
| Single reversed LSTM, beam size 12 | 30.59 |
| Ensemble of 5 reversed LSTMs, beam size 1 | 33.00 |
| Ensemble of 2 reversed LSTMs, beam size 12 | 33.27 |
| Ensemble of 5 reversed LSTMs, beam size 2 | 34.50 |
| Ensemble of 5 reversed LSTMs, beam size 12 | 34.81 |

**Table 2.** SMT comparisons and rescoring the baseline’s 1000-best lists.

| Method | Test BLEU |
| --- | ---: |
| Phrase-based baseline [29] | 33.30 |
| Cho et al. [5] | 34.54 |
| Prior state of the art [9], under the paper’s scoring procedure | 37.0 |
| Rescoring with one forward LSTM | 35.61 |
| Rescoring with one reversed LSTM | 35.85 |
| Rescoring with 5 reversed LSTMs | 36.5 |
| Oracle rescoring | ∼45 |

**Reversal and vocabulary.** Section 3.3 reports test perplexity of **5.8** before reversal and **4.7** after reversal, with decoded BLEU of **25.9** and **30.6**, respectively. Table 1 reports its own beam-size-12 pair, **26.17** and **30.59**. The **34.81** direct result includes penalties when the French reference contains words outside the model’s **80,000**-word target vocabulary (§1). Table 3 shows examples of long model translations alongside their references, including model outputs with `UNK` where the references contain proper names.

**Length and representations.** Figure 3 and Table 3 support the authors’ observation that the reversed-source LSTM could translate long sentences in this test set. Figure 2 offers qualitative examples of sentence vectors sensitive to word order and relatively insensitive to changing active voice to passive (§§3.7–3.8). The examples illustrate behavior on selected phrases.

## Figures

[figure-extract-deferred] Raster export deferred. Descriptions draw on captions and identified diagram or plot labels, checked on the guarded PDF renders.

Source: Sutskever et al. (2014), *Sequence to Sequence Learning with Neural Networks*, Figs. 1–3.

- **Fig. 1 (p. 2).** The caption names source `ABC` and target `WXYZ`. The diagram labels show the source-side read order `A`, `B`, `C`, `<EOS>`, and the target-side predictions ending with `<EOS>`. The caption describes source reversal. Section 2 gives the experiment-specific example $`c,b,a\mapsto\alpha,\beta,\gamma`$ for the original source $`a,b,c`$.
- **Fig. 2 (p. 6).** The caption identifies two-dimensional PCA projections of the LSTM hidden states. The left plot’s labels swap who admires, loves or respects whom. The right plot’s labels include active and passive sentences about giving a card. Section 3.8 interprets the plots as qualitative evidence about word order and voice.
- **Fig. 3 (p. 7).** Both plots compare LSTM and baseline BLEU. The left axis orders test sentences by length, with ticks labeled by sequence length. The caption reports only a minor degradation on the longest sentences. The right axis orders sentences by average word frequency rank.

## Key innovation

A fixed-dimensional handoff between separate deep LSTMs allows the source and target sequences to have different lengths. Reversing the source words is a second, experimentally important choice: it changes the path from early source words to early target words while preserving the target order (§§2, 3.3).

## Lineage

**Grew out of**

- [LSTM](src-lstm-1997.md) (`hochreiter1997lstm`; method). For: general end-to-end approach to sequence learning (one LSTM reads, another writes). Kept: the LSTM, a recurrent network that keeps information over long distances in a sequence. Changed: two deep LSTMs are joined: one turns the input sequence into a vector, the other writes the output sequence from it. “In this paper, we show that a straightforward application of the Long Short-Term Memory (LSTM) architecture \[16\] can solve general sequence to sequence problems.” (PDF p. 2)
- Kalchbrenner and Blunsom, 2013, Recurrent continuous translation models (`kalchbrenner2013translation`; idea; no page here). For: general end-to-end approach to sequence learning (one LSTM reads, another writes). Kept: the idea of mapping an input sentence into one vector and from there back to a sentence. Changed: LSTMs take the place of the convolutional network that loses the order of the words. “closely related to Kalchbrenner and Blunsom \[18\], who were the first to map the input sentence into a vector and then back to a sentence, although they map sentences to vectors using convolutional neural networks, which lose the ordering of the words.” (PDF p. 8)
- Cho, 2014, Learning phrase representations using RNN encoder-decoder for statistical machine translation (`cho2014rnnencdec`; method; no page here). For: general end-to-end approach to sequence learning (one LSTM reads, another writes). Kept: One recurrent network (a network that reads word by word) turns the input sentence into a list of numbers of fixed length, and a second one turns this into the output sentence. Changed: An LSTM, a recurrent network that copes better with long sequences, is used, and the aim is no longer mainly to add the network to an existing statistical translation system. “Our approach is closely related to Kalchbrenner and Blunsom \[18\] who were the first to map the entire input sentence to vector, and is very similar to Cho et al. \[5\].” (PDF p. 2)

**Line of research**

- recurrent neural network language models: the decoding LSTM is described as such a model conditioned on the input sequence (Rumelhart 1986, Mikolov 2010, Sundermeyer 2010, cited together).

**Source not named**

- reversing the words of the source sentence: presented as the paper's own finding, no source.
- several layers of LSTM (deep LSTM): no source is given.

**Led to**

- [Bahdanau attention](src-bahdanau-attention-2014.md) (method)

## Connections

- [src-lstm-1997](src-lstm-1997.md) (builds-on) LSTM: The method is made of LSTMs, networks that can learn links over long stretches of a sequence: one LSTM turns the input sequence into a vector, a second one writes the output sequence from that vector.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: The paper's method consists of two such parts. One network turns the input sequence into a list of numbers of fixed length, and a second network produces the output sequence from that list.
- [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) (led-to) Bahdanau attention: A later paper whose core contribution grew out of this one.
- [src-gpt-2-2019](src-gpt-2-2019.md) (later-work) GPT-2: A later paper that sets itself beside this work.
- [src-t5-2019](src-t5-2019.md) (later-work) T5: A later paper that takes something from this work into its own.
- [src-transformer-2017](src-transformer-2017.md) (later-work) Transformer: A later paper that takes something from this work into its own.

## Common confusions

- **Forward and reversed.** Table 1’s labels refer to the order of words read by the source encoder. Target generation proceeds left to right in both configurations (§§2, 3.2–3.3).
- **Direct decoding and rescoring.** The direct model generates its own candidates. The **36.5** result selects among candidates already proposed by the SMT system (Tables 1–2).
- **Encoder–decoder and attention.** The name describes division of work between an input reader and an output generator. In this paper, the decoder conditions on a single fixed-size source vector. In [Bahdanau attention](src-bahdanau-attention-2014.md), the decoder forms a separate context for each target word.

## Glossary terms

- **Encoder–decoder** · A model in which one component encodes the input and a second generates the output conditioned on that representation (§2).
- **Beam search** · Approximate decoding that retains a limited number of partial sequences at each generation step (§3.2).
- **`<EOS>`** · A special token marking the end of a sentence and completing a decoded hypothesis (§§2, 3.2).
- **BLEU** · The automatic translation metric used for the paper’s cased, tokenized evaluation (§3.6, ref. [24]).

## Quotes

- “a vector of a fixed dimensionality” (Abstract, p. 1).
- “the problem’s minimal time lag is greatly reduced” (§3.3, p. 4, line break joined).

## Open Questions

- How much does the reversal benefit depend on the alignment patterns of English and French? The authors offer a time-lag explanation while acknowledging that it is incomplete (§3.3).
- How much would reversal help a standard RNN? The authors describe this as a conjecture that they did not verify experimentally (§5).
- In an adaptation to longitudinal clinical data, which aspects of visit order would a fixed-size representation need to preserve for the target task? This is an application question outside the translation experiment.
