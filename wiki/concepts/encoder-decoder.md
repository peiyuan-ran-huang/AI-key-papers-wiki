---
title: "Encoder and decoder: one part reads the input, the other produces the output"
type: concept
tags: [encoder-decoder, encoder-only, decoder-only, transformer, RNN, LSTM, CNN, NLP, CV, attention]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [sutskever2014seq2seq, bahdanau2015neural, vaswani2017attention, devlin2019bert, radford2018gpt, raffel2020t5, ronneberger2015unet, carion2020detr]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Encoder and decoder: one part reads the input, the other produces the output

> **Status: `cross-verified`.** A `concept` page synthesised from the eight source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

Many neural networks divide their work between two parts. The **encoder** reads the input and turns it into numbers that describe it. The **decoder** uses these numbers to produce the output. A translation model is the standard example here: the encoder reads the English sentence, and the decoder writes the French one.

Some models keep only one part.

- **Both parts:** the 2014 translation networks, the Transformer and T5.
- **Encoder only:** BERT. Each piece of text is read together with everything before and after it.
- **Decoder only:** GPT-1. Each piece of text is read together with what came before it, and the model is trained to predict what comes next.

The same two words are also used for networks that work on images, such as U-Net and DETR. There, the output is not a sentence.

## 🎓 For the newcomer

- **Intuition.** Reading and writing are different jobs. A reader who already has the whole text may look at any part of it, in any order. A writer has the words written so far and what the reader has passed on, but not the words still to come. The encoder of a Transformer is built for the first job, its decoder for the second.
- **Prerequisites.** A **vector** is a list of numbers. A **token** is a small piece of text, such as a word or part of a word. A **layer** is one step of calculation in a network; a **stack** is a series of layers. A **recurrent network** reads a sequence one element at a time and carries its memory forward in a vector, the *hidden state*; an **LSTM** is one kind of recurrent network. **Attention** lets a network form a weighted average over many vectors, with weights that depend on the content; see [attention](attention.md). **Pretraining** is a first round of training, here on large amounts of text; **fine-tuning** is further training on the examples of one task. *(These short explanations are general background.)*
- **Analogy** *(this page's own illustration, not an identity)*. One person reads a patient's notes and fills in a short form. A second person writes the discharge letter from the form alone and never sees the notes. The first person is the encoder, the second the decoder. Whatever is not on the form cannot reach the letter. Now let the first person write one line for every entry in the notes, and let the second consult all these lines again before each word: that is what attention adds. The analogy stops at the form. People design a form, and its fields have a meaning. The translation networks below learn what to hand over, because both parts are trained together.
- **Why it matters** *(this page's reading)*. Descriptions of language models use words such as "encoder-only", "decoder-only" and "encoder–decoder". For the text models on this page that are built from the Transformer, these words tell you which part of the text each position may look at. That helps to see what a model was built for.

## The works at a glance

| Work | Parts | What goes in | What comes out |
|---|---|---|---|
| [Seq2Seq](../sources/src-seq2seq-2014.md) (2014) | both, built from LSTMs | an English sentence | its French translation, one word at a time |
| [Bahdanau attention](../sources/src-bahdanau-attention-2014.md) (2014 preprint) | both, recurrent | an English sentence | its French translation, one word at a time |
| [U-Net](../sources/src-u-net-2015.md) (2015) | both, built from convolutions | a biomedical image | a class for each pixel of the output map |
| [Transformer](../sources/src-transformer-2017.md) (2017) | both, built from attention | a sentence | its translation, one element at a time |
| [GPT-1](../sources/src-gpt-1-2018.md) (2018) | decoder only | a text | the next token; after fine-tuning, also a class |
| [BERT](../sources/src-bert-2018.md) (2018 preprint) | encoder only | a text or a pair of texts | a vector for each token, which an added output layer turns into an answer after fine-tuning |
| [T5](../sources/src-t5-2019.md) (2019 preprint) | both, a Transformer | a text that starts with the name of the task | a text |
| [DETR](../sources/src-detr-2020.md) (2020) | both, a Transformer behind a convolutional network | an image | a set of objects, each with a label and a box |

*The choice of columns is this page's reading. A convolutional network calculates local patterns in an image (general background); see [convolution](convolution.md).*

## Both parts: from one sequence to another

### One vector between the two

In translation, the output can be longer or shorter than the input, and the words may come in a different order. The [Seq2Seq](../sources/src-seq2seq-2014.md) paper (Sutskever et al., 2014) handles this with two separate LSTMs, trained together on pairs of sentences. The first reads the source sentence. Its last hidden state, the vector $`v`$, stands for the whole sentence. The second starts from $`v`$ and writes the translation. The paper calls $`v`$ “a vector of a fixed dimensionality”: it has the same length for a short sentence and for a long one.

For an input $`x_1,\ldots,x_T`$ and an output $`y_1,\ldots,y_{T'}`$, the model gives the probability

```math
p(y_1,\ldots,y_{T'}\mid x_1,\ldots,x_T)=\prod_{t=1}^{T'}p(y_t\mid v,y_1,\ldots,y_{t-1}).
```

In words: the probability of the translation is a product with one factor for each output word. Each factor depends on the summary $`v`$ and on the words already written. The model learns to end the sentence by predicting a special end token. The input length $`T`$ and the output length $`T'`$ do not have to agree.

### The limit of a single vector

The [Bahdanau](../sources/src-bahdanau-attention-2014.md) paper asks whether one vector is enough. Its authors write: "we conjecture that the use of a fixed-length vector is a bottleneck in improving the performance of this basic encoder–decoder architecture". In their model the encoder reads the sentence in both directions and keeps one vector for every source word. Before each output word, the decoder forms a new weighted average of these vectors. How the weights are found is explained in [attention](attention.md).

The authors trained an encoder–decoder with a single vector and their own model on the same English–French data. The comparison uses BLEU, an automatic score for translations; higher is better. For the versions trained on sentences of up to 50 words, the scores on the whole test set were 17.82 with the single vector and 26.75 with the new model. (A version of the new model that was trained much longer reached 28.45.) The paper says that the score of the single-vector model "dramatically drops as the length of the sentences increases". For the new model trained on sentences of up to 50 words, the paper reports no such loss, even for sentences of 50 words or more.

This does not show that a single vector must fail on long sentences. The Seq2Seq authors report only a minor loss on the longest sentences of their test set, for a network that read the source sentence in reverse order. The two papers used different networks and training, so a difference between their scores cannot be put down to the single vector alone. *(The first and the last sentence of this paragraph are this page's reading.)*

## The two parts in the Transformer

The [Transformer](../sources/src-transformer-2017.md) (Vaswani et al., 2017) keeps the division into encoder and decoder but builds both from attention, without recurrence. Each part is a stack of six layers. The parts differ in what a position may look at.

| | Encoder | Decoder |
|---|---|---|
| Within its own sequence, a position may look at | all positions | itself and earlier positions |
| Looks at the other part | – | yes: at all positions of the encoder's output |
| Main building blocks of a layer | self-attention, feed-forward network | masked self-attention, attention to the encoder, feed-forward network |
| Result | one vector for each input position | the output, one element at a time |

*(The table is this page's summary of the source page. In self-attention, a sequence attends to itself; see [self-attention](self-attention.md). The decoder's own sequence is moved by one position, so that the choice of each word depends only on the words before it. The feed-forward network is a small calculation applied to each position separately.)*

The restriction in the decoder is called a **mask**. It stops the model from looking ahead to words that it has not yet generated. While the decoder writes, it takes its own earlier output as additional input. This way of working is called *autoregressive*.

The attention from the decoder to the encoder links the two parts. The Transformer paper calls it encoder–decoder attention; the page [cross-attention](cross-attention.md) describes it.

**A small example** *(this page's own illustration)*. The input is "the patient sleeps". In the encoder, "patient" can look at both "the" and "sleeps". The decoder writes "le", then "patient", then "dort". When it chooses "dort", it can look at "le" and "patient" and at all three encoded English words.

## Why some models keep only one part

### Encoder only: the whole text is already there

[BERT](../sources/src-bert-2018.md) (Devlin et al., 2019) is a stack of Transformer encoder layers. Every token can use the context on both sides. This is good for classification, for tagging and for finding an answer inside a passage. An added output layer reads the answer from the final vectors: for a class, from the vector of a special token at the start; for an answer inside a passage, from the vectors of the passage's tokens, by scoring where the answer starts and where it ends. For each task, this layer and the whole of BERT are fine-tuned together.

Reading in both directions makes the usual training task, predicting the next word, too easy. The paper says that each word could indirectly "see itself". BERT therefore uses another task. In training, 15% of the tokens are selected, most of them are hidden, and the model predicts the selected ones from the text on both sides. This task is called the *masked language model* (MLM).

### Decoder only: the next token is the task

[GPT-1](../sources/src-gpt-1-2018.md) (Radford et al., 2018) is a stack of twelve Transformer decoder layers. It is trained first to predict the next token of a text, and for this, no token may look at what comes after it. There is no encoder, so the layers contain no attention to an encoder either.

What a model with two parts would give to its encoder is placed in the same sequence *(this page's reading)*. To judge whether one sentence follows from another, GPT-1 receives the first sentence, a separating symbol and the second sentence as one text. An added layer turns the last layer's result into a class. This layer and the model itself are fine-tuned on labelled examples. So a decoder-only model can also be trained to classify.

### Both parts again: every task as text

[T5](../sources/src-t5-2019.md) (Raffel et al., 2020) uses both parts and gives every task the same form: text in, text out. Its input for a translation starts with "translate English to German:". For a classification, the model writes the name of the class.

### What a direct comparison found

The T5 authors also compared designs under the same conditions. A *stack* here has the size of the smaller BERT model. The rows below were all pretrained with the same task: some pieces of the text are removed, and the model writes the missing pieces. All were then fine-tuned for each task.

| Design | Stacks of parameters | GLUE | SQuAD |
|---|---|---:|---:|
| Encoder–decoder | 2 | 83.28 | 80.88 |
| Encoder–decoder, both parts sharing their parameters | 1 | 82.81 | 80.63 |
| One stack that looks at the whole input, but only backwards in the output (*prefix LM*; LM stands for language model) | 1 | 81.82 | 78.94 |
| Decoder only, looking backwards throughout (the paper's "language model") | 1 | 74.70 | 61.14 |

*GLUE is an average over several tests of language understanding. SQuAD asks questions about a passage; the score is the percentage of exactly matching answers. Higher is better. All values are validation results from Table 2 of the paper. That table has five more scores, for summaries, translations and a harder set of language-understanding tasks; the design in the first row was best on those too. The four designs need about the same amount of computation.*

The encoder–decoder had the best scores in this table. The design with shared parameters came close to it with half the parameters, so the number of parameters alone does not explain the gap to the decoder-only design. The last two rows differ in whether the model may look at the whole input at once. The better scores of the design with the full view fit the argument of BERT's authors for reading in both directions. *(The last three sentences are this page's reading.)*

The pretraining task matters too. The paper also pretrained these designs with a language-model task, which for the decoder-only design means predicting the next token. All four then scored lower on these two tests. The prefix LM (79.68 on GLUE, 76.87 on SQuAD) was slightly ahead of the encoder–decoder (79.56 and 76.02), and the decoder-only design was still last (73.78 and 53.81). The decoder-only row in the table is therefore not GPT-1, which was pretrained to predict the next token.

The limits matter. This is one comparison. The models in the table are built from stacks of the size of the smaller BERT model, and all were fine-tuned for each task. The table above leaves out a fifth design, an encoder–decoder with half the layers. It has as many parameters as one stack, needs half the computation, and scored 80.88 on GLUE and 77.59 on SQuAD. The authors changed one factor at a time and warn that this can miss interactions. The comparison has no encoder-only model. It says nothing about much larger models, or about models that are used without fine-tuning.

BERT's authors made a related comparison on five tasks. A left-to-right version of the smaller BERT, which also left out BERT's second training task (judging whether one sentence really followed another), "performs worse than the MLM model on all tasks, with large drops on MRPC and SQuAD". (MLM is BERT's training task with hidden words; MRPC is a test on the similarity of sentences.)

## The same two words for images

**U-Net: from an image to a map.** [U-Net](../sources/src-u-net-2015.md) (Ronneberger et al., 2015) gives each pixel of a biomedical image a class, for example cell or background. The paper speaks of a *contracting path* and an *expansive path*; the source page describes them as encoder and decoder.

> "The architecture consists of a contracting path to capture context and a symmetric expanding path that enables precise localization." (U-Net, abstract)

The contracting path turns the image into *feature maps*, grids of numbers inside the network, and makes them coarser step by step. This shows *what* is in the picture but blurs *where* it is. The expansive path makes the feature maps finer again. At each level it also receives a copy of the more detailed feature map from the contracting path, cut to fit. The later standard term for this is *skip connection*. The paper describes the combining of the two in its paragraph on an earlier design, the fully convolutional network, without saying outright whose step it is; U-Net joins the copies at every level. The copies serve a purpose that recalls Bahdanau's change: the second part need not work from the most condensed summary alone. *(The comparison is this page's reading; the operations are different.)*

**DETR: from an image to a set of objects.** [DETR](../sources/src-detr-2020.md) (Carion et al., 2020) finds objects in images. A convolutional network first turns the image into a grid of features. A Transformer encoder relates the positions of the grid to one another. The decoder has a fixed number of slots, 100 in the basic model. Each slot reads the encoded image, exchanges information with the other slots, and reports one object or "no object". The slots are not filled one after another. In the paper's words, the model “decodes the N objects in parallel at each decoder layer”. A decoder, then, does not have to write from left to right *(this page's reading)*.

The authors also varied the encoder while keeping the decoder the same. Average precision, a score for detection in which higher is better, was 36.7 without encoder layers, 40.1 with three, 40.6 with six and 41.6 with twelve, on the validation images of the COCO data set. These experiments used a shorter training run; the six-layer model reached 42.0 when trained longer.

**What the uses share** *(this page's reading)*. "Encoder" and "decoder" name jobs, not a type of network. On this page the jobs are done by LSTMs and other recurrent networks, by convolutions and by attention. What passes between the two parts also differs: one vector, one vector per word or image position, or a set of feature maps at several levels of detail.

## Common confusions

- **Encoder–decoder and attention.** They are different ideas. Seq2Seq has an encoder and a decoder joined by one vector. Bahdanau attention changes what is passed between the two parts.
- **"Decoder" in GPT-1 and in the original Transformer.** The original decoder layer has three main building blocks. GPT-1 keeps two of them and drops the attention to the encoder.
- **Two meanings of "masked".** In the decoders of the Transformer, GPT-1 and T5, a mask hides *later positions*, so that the model cannot look ahead. In BERT's masked language model, most of the *selected tokens* are hidden, and the model has to predict all the selected ones.
- **The encoder's output is not always one summary.** In Seq2Seq it is one vector. In Bahdanau's model and in the Transformer it is one vector for every input position.
- **Encoder–decoder and [language model](language-model.md).** Encoder and decoder describe how a network is divided. "Language model" describes what it is trained to do with text. The T5 paper, however, also uses "language model" as the name of its decoder-only design, whichever task the design was trained on.

## Connections

- [src-bahdanau-attention-2014](../sources/src-bahdanau-attention-2014.md) (grounded-in) Bahdanau attention: The paper suspects that a single vector between the two parts is a bottleneck. Its encoder hands over a sequence of vectors instead, and the decoder combines them anew for each word that it writes.
- [src-bert-2018](../sources/src-bert-2018.md) (grounded-in) BERT: The paper is the example of a model that keeps only the encoder: each piece of text is read together with the context on both sides. One added output layer then fits the model to a task such as answering questions.
- [src-detr-2020](../sources/src-detr-2020.md) (grounded-in) DETR: The paper shows a decoder that does not write one word after another: it consults the encoded image and reports all objects at once, each with a class and a box around it.
- [src-gpt-1-2018](../sources/src-gpt-1-2018.md) (grounded-in) GPT-1: The paper is the example of a model that keeps only the decoder: it is first trained as a language model on plain text. When a task compares two statements, both are joined into one sequence with a separator.
- [src-seq2seq-2014](../sources/src-seq2seq-2014.md) (grounded-in) Seq2Seq: The paper shows the division in a simple form: one network reads the input sentence and condenses it into a single vector of fixed length, and a second network produces the output sentence from this vector.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: The paper keeps both parts and turns every language task into producing text from text. It also compares designs with both parts and designs with a decoder only; the best results came from one with both parts.
- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper is the source for two parts built from attention: each position of the encoder may look at the whole input, while the decoder uses only what is already written and the result of the encoder.
- [src-u-net-2015](../sources/src-u-net-2015.md) (grounded-in) U-Net: The paper shows a similar division in a network for biomedical images: one path condenses the image to capture context, and a second path enlarges the result again, so that every pixel can be given a class.
- [attention](attention.md) (related) Attention: Attention can connect the two parts: the decoder then consults all results of the encoder instead of one summary. A network can also have both parts without attention, so the two ideas are independent.
- [cross-attention](cross-attention.md) (related) Cross-attention: Cross-attention is a common bridge between the two parts: while the decoder writes, it looks up what it needs in the results of the encoder. A model with only one of the parts has no need of this bridge.
- [language-model](language-model.md) (related) Language model: Encoder and decoder are parts from which a language model can be built: it can have one of them or both. They determine how the model takes in text and how it produces text.
- [self-attention](self-attention.md) (related) Self-attention: An encoder can use self-attention to let each word consult the whole input. A decoder that writes in order can use self-attention to consult the words it has already written.
- [transformer-lineage](../lineages/transformer-lineage.md) (related) Transformer lineage: Many well-known language models are built from parts of the Transformer, some from both halves and some from one. The family tree shows out of which earlier works each of them grew, and what it changed.

## Open questions (declared gaps)

- **Which design is best for a new task?** The cited pages do not settle it. The comparison above covers one setting.
- **Who first used the two words?** The Bahdanau paper credits the framework called "RNN Encoder–Decoder" to Cho et al. and Sutskever et al., both of 2014. The cited pages do not say where the words come from.
- **What do the largest later models use, and why?** The language models cited here first appeared in 2018 and 2019. This page does not cover later ones.
- **Health records.** Whether an encoder, a decoder or both suit patient records is not answered by these eight pages.
