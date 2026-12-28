---
title: "Neural machine translation by jointly learning to align and translate (Bahdanau attention)"
type: source
tags: [NLP, RNN, attention, alignment, encoder-decoder, machine-translation, softmax]
created: 2026-07-29
last_updated: 2026-12-28
status: cross-verified
sources: [bahdanau2015neural]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
citation_key: bahdanau2015neural
arxiv_id: "1409.0473"
year: 2015
venue: "ICLR 2015"
category: nlp
architecture_family: rnn-lstm   # taxonomy bucket, not a claim about the unit: §Enums offers no plain `rnn`, and this model is squarely recurrent. Its recurrent unit is explicitly NOT LSTM (it is Cho et al. 2014a's gated hidden unit) — see Method and Common confusions.
paradigm: supervised
task: machine-translation
key_innovation: "Replaces the encoder–decoder's single fixed-length context vector with a per-target-word context vector computed as a softmax-weighted sum over all encoder annotations, where the weights come from a jointly-trained feedforward alignment model — the soft-alignment mechanism the paper describes as implementing 'a mechanism of attention in the decoder'."
lineage: [graves2013generating, cho2014rnnencdec, sutskever2014seq2seq]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Neural machine translation by jointly learning to align and translate (Bahdanau attention)

## TL;DR

Bahdanau, Cho and Bengio **conjecture that** the **fixed-length context vector** is **a** bottleneck in RNN encoder–decoder neural machine translation, and remove it. Instead of compressing the whole source sentence into one vector `c`, their model (**RNNsearch**) computes a *distinct* context vector `c_i` for every target word `y_i`, as a weighted sum of encoder annotations `h_j`. The weights `α_ij` are produced by a single-layer feedforward **alignment model** trained jointly with everything else, so the model learns *where to look* by backpropagation rather than by a separate alignment step. On WMT'14 English-to-French, RNNsearch beats the comparable RNNencdec baseline in Table 1. On how that advantage varies with length, the paper's own summary is: "The improvement is more apparent with longer sentences, but can be observed with sentences of any length." The paper describes this mechanism, in its own words, as "a mechanism of attention in the decoder". Note that the paper does not claim the idea of aligning an output symbol to an input symbol as its own: §6.1 credits Graves (2013) with "a similar approach" in handwriting synthesis, and distinguishes this work from it (see *Method*).

## 🎓 For the newcomer

**Intuition.** The earlier "encoder–decoder" design reads a whole source sentence and squeezes it into a single fixed-size vector of numbers; the decoder then writes the translation from that one vector alone. The longer the sentence, the more has to be crammed into the same fixed space. The authors suspected that this makes long sentences hard to translate, and in their tests the scores of the basic encoder–decoder they compared against did drop sharply on long sentences. This paper's fix: let the encoder keep *one vector per source word* instead of one per sentence, and let the decoder, at each word it produces, compute a fresh weighted blend of those per-word vectors. The blending weights are not stored parameters: a small network, the alignment model, computes them afresh for every output word of every sentence, and what is learned in training is that network, together with the rest of the model. So when the model emits the French word for "Area", it can weight the English word "Area" most heavily, even if that word sits several positions away.

**Prerequisites.** [attention](../concepts/attention.md) · [softmax](../concepts/softmax.md) (the weights `α_ij` are a softmax over alignment scores) · recurrent neural networks and the [encoder-decoder](../concepts/encoder-decoder.md) framing.

**Analogy — flagged as an analogy, not a claim from the paper.** The context vector `c_i = Σ_j α_ij h_j` is a *weighted average*, and the weights are re-estimated for every target word rather than fixed once for the whole sentence. An epidemiologist can read the shape of that expression the way they read a weighted mean, where each source position contributes in proportion to its weight. **Where the analogy stops:** unlike inverse-probability or standardisation weights, `α_ij` is not derived from a sampling or treatment-assignment model and has no estimand behind it — it is calculated afresh for each input by an alignment model trained with the rest of the network to raise the log-probability of correct translations. (That caution is this page's, addressed to an epidemiologist reader; the paper does not discuss causal or design interpretations at all, so it neither makes nor denies such a claim.) The paper does offer a probabilistic reading of its own (see *Method*): it describes `c_i` as an "expected annotation" where the expectation is over possible alignments — but that expectation is over the model's own soft alignments, not over any sampling distribution.

**Why it mattered.** It removed what the authors conjectured was a structural bottleneck, rather than tuning around one. The alignment weights are also *inspectable*: plotting `α_ij` as a matrix (Figure 3) shows which source positions were weighted most heavily as each output word was generated — the paper's own reading is that this reveals "which positions in the source sentence were considered more important" (§5.2.1). What came after is not in this paper; one later step is on a page of this wiki: [the Transformer](src-transformer-2017.md) (2017) keeps an attention mechanism and discards the recurrence around it.

## Background

Neural machine translation was, at the time of writing, "a newly emerging approach to machine translation, recently proposed by Kalchbrenner and Blunsom (2013), Sutskever et al. (2014) and Cho et al. (2014b)". Unlike traditional phrase-based statistical systems built from many separately-tuned sub-components, it trains a single large network end-to-end.

Most such models were **encoder–decoders** (Sutskever et al., 2014; Cho et al., 2014a). The encoder reads the source `x = (x_1, …, x_{T_x})` into hidden states via `h_t = f(x_t, h_{t-1})` (Eq. 1) and produces a single vector `c = q({h_1, …, h_{T_x}})`; Sutskever et al. used an LSTM for `f` and simply took `c = h_T`. The decoder then factorises the translation probability into ordered conditionals `p(y) = Π_{t=1}^{T} p(y_t | {y_1, …, y_{t-1}}, c)` (Eq. 2), with each conditional modelled as `g(y_{t-1}, s_t, c)` (Eq. 3).

The paper's stated concern is that the network "needs to be able to compress all the necessary information of a source sentence into a fixed-length vector", which "may make it difficult for the neural network to cope with long sentences, especially those that are longer than the sentences in the training corpus". It grounds that concern in prior empirical work: "Cho et al. (2014b) showed that indeed the performance of a basic encoder–decoder deteriorates rapidly as the length of an input sentence increases."

A footnote records the paper's own calibration of what "state of the art" means here: "We mean by the state-of-the-art performance, the performance of the conventional phrase-based system without using any neural network-based component."

## Method

The proposed architecture pairs a **bidirectional RNN encoder** (§3.2) with a **decoder that searches the source while decoding** (§3.1).

**Decoder.** Each conditional becomes

```math
p(y_i \mid y_1, \ldots, y_{i-1}, \mathbf{x}) = g(y_{i-1}, s_i, c_i) \qquad (4)
```

with RNN hidden state `s_i = f(s_{i-1}, y_{i-1}, c_i)`. The paper stresses the contrast with Eq. (2): "here the probability is conditioned on a distinct context vector `c_i` for each target word `y_i`."

The context vector is a weighted sum over the encoder's annotations:

```math
c_i = \sum_{j=1}^{T_x} \alpha_{ij} h_j \qquad (5)
```

```math
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})} \qquad (6)
```

where `e_ij = a(s_{i-1}, h_j)` is an **alignment model** that "scores how well the inputs around position j and the output at position i match", based on the decoder state `s_{i-1}` just before emitting `y_i` and the `j`-th annotation `h_j`.

Two design points the paper makes explicitly:

- The alignment model `a` is "a feedforward neural network which is jointly trained with all the other components". Concretely it is, in the paper's own phrase, "a single-layer multilayer perceptron": $`a(s_{i-1}, h_j) = v_a^\top \tanh(W_a s_{i-1} + U_a h_j)`$ (Appendix A.1.2). Because $`U_a h_j`$ does not depend on $`i`$, it can be pre-computed to reduce cost. **The two appendix sections state its dimensions differently** — A.1.2 writes $`W_a \in \mathbb{R}^{n \times n}`$, $`U_a \in \mathbb{R}^{n \times 2n}`$, $`v_a \in \mathbb{R}^{n}`$, while the detailed model description in A.2.2 writes $`v_a \in \mathbb{R}^{n'}`$, $`W_a \in \mathbb{R}^{n' \times n}`$, $`U_a \in \mathbb{R}^{n' \times 2n}`$. The primed form is the consistent one, since A.2.3 defines $`n'`$ as the alignment model's own hidden size (1000); this is a paper-internal inconsistency, not a transcription choice made here.
- "unlike in traditional machine translation, the alignment is not considered to be a latent variable. Instead, the alignment model directly computes a soft alignment, which allows the gradient of the cost function to be backpropagated through." That gradient trains the alignment model and the translation model jointly. The paper distinguishes its mechanism from the similar approach of Graves (2013) for handwriting synthesis: there "the modes of the weights of the annotations only move in one direction", which the paper calls "a severe limitation" for translation, where "(long-distance) reordering is often needed" (§6.1).

The paper also offers a probabilistic reading: the weighted sum can be understood "as computing an expected annotation, where the expectation is over possible alignments", with `α_ij` the probability that target word `y_i` is aligned to (or translated from) source word `x_j`.

**The attention framing, in the paper's own words** (§3.1): "Intuitively, this implements a mechanism of attention in the decoder. The decoder decides parts of the source sentence to pay attention to. By letting the decoder have an attention mechanism, we relieve the encoder from the burden of having to encode all information in the source sentence into a fixed-length vector."

**Encoder.** A bidirectional RNN (BiRNN; Schuster and Paliwal, 1997). The forward RNN reads $`x_1`$ to $`x_{T_x}`$ giving $`(\overrightarrow{h}_1, \ldots, \overrightarrow{h}_{T_x})`$; the backward RNN reads in reverse giving $`(\overleftarrow{h}_1, \ldots, \overleftarrow{h}_{T_x})`$. The annotation for word $`x_j`$ is the concatenation of the two. The paper states this twice, in two different notations: §3.2 prints $`h_j = [\overrightarrow{h}_j^\top ; \overleftarrow{h}_j^\top]^\top`$ — a horizontal bracket, semicolon-separated, carrying three transpose marks — and adds that the annotation "contains the summaries of both the preceding words and the following words"; Appendix A.2.1's Eq. (7) instead prints a bracketed two-row column stack, $`h_i = \left[ {\overrightarrow{h}_i \atop \overleftarrow{h}_i} \right]`$, with no transpose marks and with subscript $`i`$ in place of $`j`$. The paper notes that "due to the tendency of RNNs to better represent recent inputs, the annotation $`h_j`$ will be focused on the words around $`x_j`$."

**Recurrent unit.** The activation `f` is the **gated hidden unit** of Cho et al. (2014a), not LSTM — footnote 7 states that "by a 'hidden unit', we always mean the gated hidden unit". The paper describes it as "similar to a long short-term memory (LSTM) unit proposed earlier by Hochreiter and Schmidhuber (1997)" and notes "it is therefore possible to use LSTM units instead of the gated hidden unit described here, as was done in a similar context by Sutskever et al. (2014)". Update gates `z_i` and reset gates `r_i` are computed with a logistic sigmoid; the decoder output uses a deep output with a single maxout hidden layer (Goodfellow et al., 2013; Pascanu et al., 2014), and a softmax turns it into a probability for each possible word.

**Model size** (Appendix A.2.3, restated here as a list rather than quoted; the paper's own sentence opens "For all the models used in this paper", and that scope qualifier is the paper's, not an inference). Hidden layer `n` = 1000 (in RNNsearch 1000 for each direction of the encoder, so an annotation has 2`n` components); word-embedding dimensionality `m` = 620; maxout hidden layer in the deep output `l` = 500; hidden units in the alignment model `n'` = 1000.

**Data and training.** WMT'14 English–French, from Europarl (61M words), news commentary (5.5M), UN (421M) and two crawled corpora of 90M and 272.5M words — "totaling 850M words", reduced to **348M words** "following the procedure described in Cho et al. (2014a)" using "the data selection method by Axelrod et al. (2011)". The paper states that "we do not use any monolingual data other than the mentioned parallel corpora", adding that "it may be possible to use a much larger monolingual corpus to pretrain an encoder". Development set = news-test-2012 and news-test-2013 concatenated; test set = news-test-2014, "which consists of 3003 sentences not present in the training data". A shortlist of the **30,000** most frequent words per language was used; everything else maps to `[UNK]`. No lowercasing or stemming.

Training used minibatch SGD with Adadelta (Zeiler, 2012; `ε = 10⁻⁶`, `ρ = 0.95`), minibatch of **80 sentences**, for "approximately 5 days" per model (Table 2 gives 108 to 113 hours for four of them and 252 hours, about ten and a half days, for RNNsearch-50⋆); the gradient's L2 norm was clipped to at most 1. Recurrent weight matrices were initialised as random orthogonal matrices; `W_a` and `U_a` from a Gaussian with mean 0 and variance `0.001²`; `V_a` and all biases at zero; all other weights from a Gaussian with mean 0 and variance `0.01²`. Decoding used beam search.

Two model families were trained, each at two length caps (up to 30 and up to 50 words): the baseline **RNNencdec** (Cho et al., 2014a) and the proposed **RNNsearch**.

## Results

**Table 1 — BLEU on the WMT'14 test set** (transcribed verbatim; verified against the rendered PDF page because the text layer for this table is mis-ordered).

| Model | All | No UNK◦ |
|---|---|---|
| RNNencdec-30 | 13.93 | 24.19 |
| RNNsearch-30 | 21.50 | 31.44 |
| RNNencdec-50 | 17.82 | 26.71 |
| RNNsearch-50 | 26.75 | 34.16 |
| RNNsearch-50⋆ | 28.45 | 36.15 |
| Moses | 33.30 | 35.63 |

Caption, verbatim: "BLEU scores of the trained models computed on the test set. The second and third columns show respectively the scores on all the sentences and, on the sentences without any unknown word in themselves and in the reference translations. Note that RNNsearch-50⋆ was trained much longer until the performance on the development set stopped improving. (◦) We disallowed the models to generate [UNK] tokens when only the sentences having no unknown words were evaluated (last column)."

**What the paper claims from this, stated at its own scope.** "in all the cases, the proposed RNNsearch outperforms the conventional RNNencdec"; and "the performance of the RNNsearch is as high as that of the conventional phrase-based translation system (Moses), when only the sentences consisting of known words are considered" — the paper marks that comparison as "a significant achievement, considering that Moses uses a separate monolingual corpus (418M words) in addition to the parallel corpora we used to train the RNNsearch and RNNencdec". **Note the scope carefully:** the parity claim is made for the *No UNK* column (RNNsearch-50⋆ 36.15 vs Moses 35.63), not for *All*, where Moses (33.30) remains ahead of RNNsearch-50⋆ (28.45). The abstract, the introduction and the conclusion say "comparable" (the introduction: "comparable, or close") without repeating that restriction; the abstract's wording is "comparable to the existing state-of-the-art phrase-based system". Footnote 1 — attached in §2 Background, not to the abstract — states the paper's own meaning for the term: "the performance of the conventional phrase-based system without using any neural network-based component". Reading that footnote as governing the abstract's use of the same phrase is this page's inference, not something the paper states.

**Length robustness.** From Figure 2 and §5.1: RNNencdec's score "dramatically drops as the length of the sentences increases", while "both RNNsearch-30 and RNNsearch-50 are more robust to the length of the sentences. RNNsearch-50, especially, shows no performance deterioration even with sentences of length 50 or more." In the plot only RNNsearch-50 stays level: RNNsearch-30, which was trained on sentences of up to 30 words, also falls steeply, from about 25 words on, though it stays above both baselines. A further comparison the paper draws from Table 1: "the RNNsearch-30 even outperforms RNNencdec-50" (21.50 vs 17.82 on All; 31.44 vs 26.71 on No UNK).

**Table 2 — learning statistics** (Appendix B, verbatim; verified against the rendered page). Note these row labels read `RNNenc-*`, not `RNNencdec-*` — see *Common confusions*.

| Model | Updates (×10⁵) | Epochs | Hours | GPU | Train NLL | Dev. NLL |
|---|---|---|---|---|---|---|
| RNNenc-30 | 8.46 | 6.4 | 109 | TITAN BLACK | 28.1 | 53.0 |
| RNNenc-50 | 6.00 | 4.5 | 108 | Quadro K-6000 | 44.0 | 43.6 |
| RNNsearch-30 | 4.71 | 3.6 | 113 | TITAN BLACK | 26.7 | 47.2 |
| RNNsearch-50 | 2.88 | 2.2 | 111 | Quadro K-6000 | 40.7 | 38.1 |
| RNNsearch-50⋆ | 6.67 | 5.0 | 252 | Quadro K-6000 | 36.7 | 35.2 |

Caption, verbatim: "Learning statistics and relevant information. Each update corresponds to updating the parameters once using a single minibatch. One epoch is one pass through the training set. NLL is the average conditional log-probabilities of the sentences in either the training set or the development set. Note that the lengths of the sentences differ."

**Qualitative alignment findings** (§5.2.1). Alignment between English and French "is largely monotonic", with "strong weights along the diagonal of each matrix", but the paper highlights non-monotonic cases: in Figure 3(a) the model "correctly translates a phrase [European Economic Area] into [zone économique européen]", aligning [zone] with [Area] by "jumping over the two words ([European] and [Economic])". (The paper spells the phrase `européen` here and `européenne` in the next sentence, matching Figure 3(a)'s own axis label; the inconsistency is the paper's, and both forms are reproduced on this page as printed.) Figure 3(d) is used to argue for *soft* over *hard* alignment: translating [the man] into [l' homme] requires looking at the word after [the] to choose between [le], [la], [les] or [l'], which the soft weighting handles naturally. The paper adds that soft alignment "naturally deals with source and target phrases of different lengths, without requiring a counter-intuitive way of mapping some words to or from nowhere ([NULL])".

Appendix C (Table 3) gives three long test-set sentences with translations from RNNenc-50, RNNsearch-50, the reference, and Google Translate; the paper records that "the translations by Google Translate were made on 27 August 2014."

**Stated limitations.** Two are given explicitly. (i) Cost: "our approach … requires computing the annotation weight of every word in the source sentence for each word in the translation. This drawback is not severe with the task of translation in which most of input and output sentences are only 15–40 words. However, this may limit the applicability of the proposed scheme to other tasks." (ii) Vocabulary: "One of challenges left for the future is to better handle unknown, or rare words. This will be required for the model to be more widely used and to match the performance of current state-of-the-art machine translation systems in all contexts."

## Figures

No figure images are stored for this page. **Where the descriptions below come from:** each figure was **viewed** as a rendered page image from the source PDF (pages 3, 5 and 6), and the wording below draws on (a) the **verbatim figure captions** and (b) **verbatim in-figure label text** — axis titles, legend entries and symbol labels rendered inside the plots — with each kind identified where quoted.

*Attribution for all three figures:* Source: Bahdanau, Cho & Bengio (2015), *Neural Machine Translation by Jointly Learning to Align and Translate*, Figures 1–3.

- **Figure 1** (p. 3) — a schematic of the proposed model. Caption, verbatim: "The graphical illustration of the proposed model trying to generate the t-th target word `y_t` given a source sentence `(x_1, x_2, . . . , x_T)`." In-figure label text, verbatim (the ellipses in the input and encoder rows below stand for positions elided by spacing, not by a printed glyph): the input row `x_1`, `x_2`, `x_3`, … `x_T`; the upper encoder row `→h_1`, `→h_2`, `→h_3`, … `→h_T` and the lower encoder row `←h_1`, `←h_2`, `←h_3`, … `←h_T` — every `h` label in the figure carries a directional over-arrow accent, and no unaccented `h_j` label appears anywhere in it; `α_{t,1}`, `α_{t,2}`, `α_{t,3}`, `α_{t,T}`; `s_{t-1}`, `s_t`, `y_{t-1}`, `y_t`. Described from the render, not label text: the inputs run along the bottom; each encoder row's states are joined by horizontal arrows, running left-to-right along the upper row and right-to-left along the lower one; the weights converge on a summation node, which carries a `⊕` glyph rather than a text label; the decoder states and outputs sit above it. The diagram is the visual statement of Eq. (5): per-word annotations, weighted, summed, consumed by one decoder step. How the weights are computed (Eq. (6)) is not drawn.
- **Figure 2** (p. 5) — BLEU against sentence length. Caption, verbatim: "The BLEU scores of the generated translations on the test set with respect to the lengths of the sentences. The results are on the full test set which includes sentences having unknown words to the models." In-figure text, verbatim: axis titles "BLEU score" (y) and "Sentence length" (x), and a four-entry legend reading `RNNsearch-50`, `RNNsearch-30`, `RNNenc-50`, `RNNenc-30`. Tick labels as rendered: 0, 5, 10, 15, 20, 25, 30 on the y-axis; 0, 10, 20, 30, 40, 50, 60 on the x-axis. As viewed: the `RNNsearch-50` curve rises up to about 20 words and then stays roughly flat to the longest lengths shown, while the other three each peak and then decline — `RNNsearch-30` peaking at moderate length and falling steeply thereafter (converging towards `RNNenc-50` at the longest lengths). Only `RNNsearch-50` is flat — the visual form of the §5.1 claim quoted under *Results*, including its "especially". (§5.2.2 *Long Sentences* also appeals to this figure, and adds two worked long-sentence translations as further qualitative illustration.)
- **Figure 3** (p. 6) — four alignment matrices, the paper's signature visualisation. Caption, verbatim: "Four sample alignments found by RNNsearch-50. The x-axis and y-axis of each plot correspond to the words in the source sentence (English) and the generated translation (French), respectively. Each pixel shows the weight `α_ij` of the annotation of the `j`-th source word for the `i`-th target word (see Eq. (6)), in grayscale (0: black, 1: white). (a) an arbitrary sentence. (b–d) three randomly selected samples among the sentences without any unknown words and of length between 10 and 20 words from the test set." As viewed: four greyscale panels labelled (a)–(d), each with English source words along the top and French output words down the left, and a dominant bright near-diagonal band with visible off-diagonal excursions. Panel (a) is the [European Economic Area] → [zone économique européenne] example discussed in §5.2.1.

## Key innovation

A **per-target-word context vector** produced by a **jointly-trained, differentiable soft-alignment (attention) mechanism**, replacing the encoder–decoder's single fixed-length context vector. The decisive properties are that the alignment is *not* a latent variable but a directly-computed soft weighting, so gradients flow through it and the alignment model is learned as part of the translation model; and that the encoder emits a *sequence* of annotations rather than one summary vector, so the source representation grows with the sentence instead of being squashed to a fixed size.

## Lineage

**Grew out of**

- Graves 2013, Generating sequences with recurrent neural networks (`graves2013generating`; idea; no page here). For: an extension to the encoder-decoder model that (soft-)searches the source sentence and learns to align and translate jointly. Kept: aligning an output symbol with the input symbols through weights of the annotations that an alignment model gives. Changed: the weights need not move in one direction only: a weight is computed for every source word at each target word, so that reordering is possible. “A similar approach of aligning an output symbol with an input symbol was proposed recently by Graves (2013) in the context of handwriting synthesis.” (PDF p. 8)
- Cho 2014, Learning phrase representations using RNN encoder-decoder for statistical machine translation (Cho et al., 2014a) (`cho2014rnnencdec`; method; no page here). For: an extension to the encoder-decoder model that (soft-)searches the source sentence and learns to align and translate jointly. Kept: one recurrent network that reads the source sentence and one that writes the translation, trained together; also its gated hidden unit. Changed: the single fixed-length vector is replaced by a separate context vector for each target word, a learned weighted sum over all source annotations. “Here, we describe briefly the underlying framework, called RNN Encoder–Decoder, proposed by Cho et al. (2014a) and Sutskever et al. (2014) upon which we build a novel architecture” (PDF p. 2)
- [Seq2Seq](src-seq2seq-2014.md) (`sutskever2014seq2seq`; method). For: an extension to the encoder-decoder model that (soft-)searches the source sentence and learns to align and translate jointly. Kept: The encoder-decoder framework is kept: one network reads the source sentence and a second network writes the translation. Changed: Instead of relying on one fixed-length summary of the sentence, the model searches the source sentence for the parts that matter for each word it is about to write. “Here, we describe briefly the underlying framework, called RNN Encoder–Decoder, proposed by Cho et al. (2014a) and Sutskever et al. (2014) upon which we build a novel architecture” (PDF p. 2)

**Led to**

- [GAT](src-gat-2017.md) (method)
- [Attention Residuals](src-attnres-2026.md) (idea)

## Connections

- [src-seq2seq-2014](src-seq2seq-2014.md) (builds-on) Seq2Seq: The paper builds its model on the encoder-decoder of Seq2Seq and of Cho et al., which turns the source sentence into one fixed-length vector. The new model instead searches the source sentence for the relevant parts each time it writes a word.
- [self-attention](../concepts/self-attention.md) (contrasts-with) Self-attention: Here attention runs between two sequences: while writing the translation, the decoder looks at the source sentence. In self-attention, a sequence looks at itself.
- [attention](../concepts/attention.md) (introduces) Attention: The paper gives the part that writes the translation what it calls a mechanism of attention: for each word, the model decides which parts of the source sentence to pay attention to, and it learns this together with translating.
- [cross-attention](../concepts/cross-attention.md) (introduces) Cross-attention: The paper adds a way to link the translation to the source sentence. For each new word, the model uses what it has translated so far to decide which parts of the source sentence matter most.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: The paper extends the encoder–decoder model for translation. The input sentence becomes a sequence of vectors (lists of numbers), and the model chooses among them anew while it produces the translation.
- [softmax](../concepts/softmax.md) (related) Softmax: Softmax turns the scores of the source words into weights that add up to one, and it also gives each possible next word a probability.
- [src-attnres-2026](src-attnres-2026.md) (led-to) Attention Residuals: A later paper whose core contribution grew out of this one.
- [src-gat-2017](src-gat-2017.md) (led-to) GAT: A later paper whose core contribution grew out of this one.
- [src-fhir-ehr-prediction-2018](src-fhir-ehr-prediction-2018.md) (later-work) Deep learning with electronic health records (FHIR): A later paper that takes something from this work into its own.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that mentions this work.
- [src-transformer-2017](src-transformer-2017.md) (later-work) Transformer: A later paper that takes something from this work into its own.

## Common confusions

- **Additive, not dot-product, attention.** The alignment scorer here is a one-hidden-layer MLP, $`v_a^\top \tanh(W_a s_{i-1} + U_a h_j)`$. [The Transformer](src-transformer-2017.md) later names this form *additive attention* and explicitly does **not** adopt it, choosing scaled dot-product attention instead. This paper never uses the word "additive" — that is the later contrast term. So the $`\text{softmax}(QK^\top/\sqrt{d_k})V`$ formula on the [attention](../concepts/attention.md) and [cross-attention](../concepts/cross-attention.md) pages is **not** this paper's formula. There is also no *key*/*value* split here: $`h_j`$ is projected (by $`U_a`$) only for scoring, and it is the unprojected annotation that Eq. (5) averages.
- **`RNNencdec` vs `RNNenc` — the same baseline under two names, inside one paper.** §4.2 and Table 1 label the baseline `RNNencdec-30` / `RNNencdec-50`; Figure 2's legend and Table 2 label it `RNNenc-30` / `RNNenc-50`, and Table 3's caption and row labels use `RNNenc-50`. The paper is messier still: §5.2.2's forward-reference calls the models in Table 3 "RNNencdec-50, RNNsearch-50 and Google Translate", while that table's own caption says `RNNenc-50`. All of these were checked against the rendered pages, so this is an inconsistency in the paper itself, not a transcription error here. They denote the same models.
- **2014 or 2015?** The arXiv preprint is from September 2014 (`arXiv:1409.0473`), and the Transformer paper's reference list dates it 2014, in entry [2] ("Neural machine translation by jointly learning to align and translate. CoRR, abs/1409.0473, 2014"). Other pages of this wiki therefore often write "Bahdanau et al., 2014". The in-hand version is v7 (19 May 2016) and is stamped "Published as a conference paper at ICLR 2015". This page follows the vault's preprint-vs-venue convention: `citation_key` and frontmatter `year` take the **venue** year 2015, while the slug keeps the arXiv year 2014.
- **The paper does not call its model "attention", and its model is not called "attention".** The proposed system is named **RNNsearch**; the paper's own framing is *(soft-)alignment* and "learning to align and translate". The word "attention" appears as an intuition for the mechanism ("this implements a mechanism of attention in the decoder"), not as the name of the model.
- **Not self-attention.** Here the decoder looks at the *source* sentence, so one sequence reads from another; later work calls this [cross-attention](../concepts/cross-attention.md), a term that this paper does not use. In [self-attention](../concepts/self-attention.md), a sequence attends to itself.
- **Gated hidden units, not LSTM.** The recurrent unit is the "gated hidden unit recently proposed by Cho et al. (2014a)" — the paper's own wording. It describes that unit as "similar to a long short-term memory (LSTM) unit proposed earlier by Hochreiter and Schmidhuber (1997)" and says LSTM *could* be substituted; it did not use it.
- **Soft alignment is not a probability model of alignment in the classical SMT sense.** The paper is explicit that "the alignment is not considered to be a latent variable"; the `α_ij` are computed directly and differentiably, which is precisely what allows joint training.
- **The Moses comparison is column- and row-specific.** RNNsearch reaching Moses' level holds for the *No UNK* column and, within it, for **RNNsearch-50⋆** (36.15 vs 35.63); RNNsearch-50 (34.16) and RNNsearch-30 (31.44) do not reach it, and on *All* sentences Moses still scores higher than every RNNsearch row. The paper's own §5.1 sentence is looser than this — it says "the RNNsearch" without naming a row — so the scope above is this page narrowing the source claim, not correcting a misquotation.

## Glossary terms

- **Annotation (`h_j`)** — the encoder's per-source-word vector, the concatenation of the forward and backward RNN states at position `j`; it summarises the whole input with a focus on the words around `x_j`.
- **Alignment model (`a`)** — the jointly-trained feedforward network scoring how well source position `j` matches output position `i`; here a "single-layer multilayer perceptron" (the paper's own phrase, Appendix A.1.2 — an MLP with one hidden layer) $`v_a^\top \tanh(W_a s_{i-1} + U_a h_j)`$.
- **Alignment score / energy (`e_ij`)** — the raw (pre-softmax) output of the alignment model.
- **Annotation weight / attention weight (`α_ij`)** — the softmax-normalised alignment score; the weight on annotation `h_j` when producing target word `y_i`. *Annotation weight* is the paper's own term (§5.2.1, "visualizing the annotation weights `α_ij` from Eq. (6)"; §6.1, "computing the annotation weight of every word"). "Attention weight" does not appear in this paper at all; it is listed here because that is the term this wiki's [attention](../concepts/attention.md) and [self-attention](../concepts/self-attention.md) pages use for the softmax-normalised weights in their own (scaled dot-product) setting.
- **Context vector (`c_i`)** — the weighted sum `Σ_j α_ij h_j`, recomputed for every target word.
- **Soft alignment** — a differentiable, distributed weighting over *all* source positions, as opposed to a hard alignment committing a target word to one source word (or to none).
- **BiRNN** — bidirectional RNN; forward and backward passes whose states are concatenated per position.
- **RNNsearch / RNNencdec** — the proposed model and the baseline encoder–decoder.
- **BLEU** — the translation quality metric reported throughout; higher is better.
- **NLL** — negative log-likelihood (this page's gloss; the caption of Table 2 speaks of log-probabilities, without the minus sign); lower is better.
- **`[UNK]`** — the token replacing any word outside the 30,000-word shortlist.

## Quotes

> "we conjecture that the use of a fixed-length vector is a bottleneck in improving the performance of this basic encoder–decoder architecture, and propose to extend this by allowing a model to automatically (soft-)search for parts of a source sentence that are relevant to predicting a target word, without having to form these parts as a hard segment explicitly." — Abstract

> "Intuitively, this implements a mechanism of attention in the decoder. The decoder decides parts of the source sentence to pay attention to. By letting the decoder have an attention mechanism, we relieve the encoder from the burden of having to encode all information in the source sentence into a fixed-length vector." — §3.1

> "the alignment is not considered to be a latent variable. Instead, the alignment model directly computes a soft alignment, which allows the gradient of the cost function to be backpropagated through." — §3.1

> "RNNsearch-50, especially, shows no performance deterioration even with sentences of length 50 or more." — §5.1

> "This drawback is not severe with the task of translation in which most of input and output sentences are only 15–40 words. However, this may limit the applicability of the proposed scheme to other tasks." — §6.1

> "One of challenges left for the future is to better handle unknown, or rare words." — §7

## Open Questions

- The `α_ij` matrices are presented as interpretable alignments, and §5.2.1 reads them linguistically. The paper does not address how far such weights can be *relied* on as explanations of the model's behaviour. Nothing here should be read as the paper endorsing attention weights as explanations beyond the qualitative alignment claims it actually makes; whether later work has settled that question is not answered here.
- The `T_x × T_y` cost of evaluating the alignment model is flagged as a possible limit "to other tasks", but the paper does not quantify where it becomes binding. ("Quadratic" is not the paper's word; it writes only that the model must be "evaluated `T_x × T_y` times".)
- Results are for a single language pair (English→French) on WMT'14. The paper does not report other pairs, so the generality of the length-robustness finding is not established here.

