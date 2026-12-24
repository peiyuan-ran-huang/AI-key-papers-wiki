---
title: "Transformer lineage: what each of twelve works grew out of"
type: lineage
tags: [transformer, NLP, CV, multimodal, pretraining, attention, LLM]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [vaswani2017attention, radford2018gpt, radford2019gpt2, brown2020gpt3, devlin2019bert, liu2019roberta, raffel2020t5, touvron2023llama, dosovitskiy2021vit, he2021mae, ramesh2021dalle, alayrac2022flamingo]
root_family: transformer
audit_scope: facts-and-teaching
audited_on: 2026-12-24
audited_by: paper-audit-v0.28.1; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-24
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Transformer lineage: what each of twelve works grew out of

> **Status: `cross-verified`.** A lineage page synthesised from the twelve source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

This page follows twelve works, from the Transformer (2017) to LLaMA (2023), and asks one question of each: out of which earlier works did its core contribution grow?

- **There are 33 arrows.** Fifteen join two of the twelve works. The other eighteen lead to works outside the twelve, among them a test of readability from 1953.
- **Six of the other eleven works grew directly out of the Transformer:** GPT-1, GPT-2, BERT, T5, ViT and DALL-E. Each takes over its design, or one half of it, and adapts it. In the tree, GPT-3, RoBERTa, MAE and Flamingo reach it only through works in between.
- **Two works stand out.** Six arrows lead to the Transformer, but none leads from it to an earlier work, because its paper credits its overall structure to a group of works and not to one or two. LLaMA has one arrow, and it does not lead to the Transformer: LLaMA uses that design, but the design is not named where the paper says what is new.
- **A missing arrow does not mean that two works are unrelated.** It means that the later paper does not show that its core grew directly out of this one earlier work. The link may still run through a work in between, or the paper may credit a whole group of works together.

## 🎓 For the newcomer

- **Intuition.** A new paper uses many earlier ones: a data set here, a training trick there. Most of them are parts. A few are the works out of which the new contribution itself grew. Only those few get an arrow here.
- **Prerequisites.** A **token** is a small unit that a model reads or writes, such as a word piece or a piece of an image. You also need [attention](../concepts/attention.md) and [self-attention](../concepts/self-attention.md) (the operation at the core of every Transformer: each token looks at tokens of the same sequence and draws information from them), [language-model](../concepts/language-model.md) (a model that predicts text) and [transfer-learning](../concepts/transfer-learning.md) (train once on plentiful data, then reuse the result). A few terms recur below. A model's **weights** are the numbers set by training. **Pre-training** is training on plentiful data before a model is adapted to a task; **fine-tuning** is the further training that adapts it ([fine-tuning](../concepts/fine-tuning.md)). The original Transformer has two halves: an **encoder**, which reads the input, and a **decoder**, which writes the output one token at a time ([encoder-decoder](../concepts/encoder-decoder.md)). *(The short explanations of terms on this page are general background where no source page is named.)*
- **Analogy** *(an illustration, not an identity)*. Think of a pedigree that is drawn only from written records. Two people may look alike, but no line is drawn without a document. Here the document is what the paper itself says about its sources. The analogy breaks in two places. A paper can have many parents, and a parent can come from another field, as one of BERT's does. And the arrows here point *back in time*, from the later work to the earlier one, while a pedigree or a causal diagram usually runs forward.
- **Why it matters.** The arrows show where the central contribution of a paper comes from, as far as the paper itself shows it. They do not say that the later model is better, or how much the earlier work contributed to its results.

## How to read the tree

An arrow runs **from the later work to an earlier work out of which its core grew**. The later paper itself has to show this, in its own words. It does not always say outright that it took something; it may, for example, describe its own method as an earlier one with a part changed. An arrow is also drawn where the paper calls an earlier work the closest to its own, or says that this work does the same as what the paper offers as new, and names what it does differently, as long as its text shows what is kept; a likeness alone is not enough. Three arrows rest on this rule: GPT-1 to Dai and Le, GPT-1 to ULMFiT, and ViT to Cordonnier et al. Two readers (two AI models from different makers) judged each case separately and had to agree: the first read the whole paper, the second its opening and the passages that the first had picked out. For three of the 33 arrows they agreed only after a second look at both arguments. Every arrow repeats one that the page of the later work already gives, with a quotation; this page decides none of its own.

**Which of several cited works counts.** If a paper credits the same thing to one or two works in the same words, each of them can be a source. If it credits it to three or more works in the same words, they stand for a line of research, and none of them gets an arrow, even if the paper says that it builds on them. There are two exceptions. If the paper gives one of these works a clause or sentence to itself that says what this work did or gave, the work is judged by itself, also inside a longer list. And if a paper takes over a method by its name and cites three or more works for it, the earliest one whose title carries that name counts as its source.

**A stricter rule for very general designs.** The Transformer is in such general use that naming it as the basis of a network is not enough. If a paper takes over the design itself (all of it or one of its halves), and not just a single mechanism from it, an arrow leads to the Transformer only if three things hold. The later paper names it where it says what is new. It says that its own network is a Transformer or is based on it. And it does not say that it takes the design from a nearer work or from an earlier version of its own model. The third condition has an exception: if a paper says in so many words that its network is, or follows, the Transformer itself, it may credit a variant of the design to a nearer work. The first condition still has to hold. The exception matters for GPT-2 and DALL-E. GPT-2 takes the details of its network from GPT-1, and DALL-E takes its decoder-only, sparse variant (sparse: a token looks at only some of the other tokens) from the Sparse Transformer, but both say of their network that it is, or is based on, the Transformer itself. GPT-1 is a similar case: it cites a further work (Liu et al., 2018) for the decoder-only variant, but says that its model largely follows the original Transformer. GPT-3 names GPT-2 as the source of its network, so it has no arrow to the Transformer.

Each arrow has a kind:

- **method**: an earlier design or procedure is kept and changed;
- **weights**: the trained model itself is reused;
- **idea**: the design is new, but the central thought comes from the earlier work.

A dashed box is a work that has no page in this wiki. This page has not looked for the ancestors of such works. The ancestors of Chinchilla and DETR, which stand outside the twelve, are given on their own pages.

## The tree

```mermaid
graph LR
  vaswani2017attention["Transformer (2017)"]
  radford2018gpt["GPT-1 (2018)"]
  radford2019gpt2["GPT-2 (2019)"]
  brown2020gpt3["GPT-3 (2020)"]
  devlin2019bert["BERT (2019)"]
  liu2019roberta["RoBERTa (2019)"]
  raffel2020t5["T5 (2020)"]
  touvron2023llama["LLaMA (2023)"]
  dosovitskiy2021vit["ViT (2021)"]
  he2021mae["MAE (2021)"]
  ramesh2021dalle["DALL-E (2021)"]
  alayrac2022flamingo["Flamingo (2022)"]
  dai2015semisupervised["Dai and Le (2015)"]
  howard2018ulmfit["ULMFiT (2018)"]
  rocktaschel2015entailment["Rocktäschel et al. (2015)"]
  taylor1953cloze["Cloze procedure (Taylor, 1953)"]
  joshi2019spanbert["SpanBERT (2019)"]
  keskar2019span["Keskar et al. (2019)"]
  bowman2015sentences["Bowman et al. (2015)"]
  mccann2018decanlp["decaNLP (2018)"]
  hoffmann2022chinchilla["Chinchilla (2022)"]
  cordonnier2020attention["Cordonnier et al. (2020)"]
  vincent2010stacked["Vincent et al. (2010)"]
  vincent2008denoising["Vincent et al. (2008)"]
  vandenoord2017vqvae["VQ-VAE (2017)"]
  razavi2019vqvae2["VQ-VAE-2 (2019)"]
  child2019sparsetransformer["Sparse Transformer (2019)"]
  jaegle2021perceiver["Perceiver (2021)"]
  carion2020detr["DETR (2020)"]
  radford2018gpt --> vaswani2017attention
  radford2018gpt --> dai2015semisupervised
  radford2018gpt --> howard2018ulmfit
  radford2018gpt --> rocktaschel2015entailment
  radford2019gpt2 --> vaswani2017attention
  radford2019gpt2 --> radford2018gpt
  brown2020gpt3 --> radford2019gpt2
  devlin2019bert --> taylor1953cloze
  devlin2019bert --> vaswani2017attention
  devlin2019bert --> radford2018gpt
  liu2019roberta --> devlin2019bert
  raffel2020t5 --> devlin2019bert
  raffel2020t5 --> joshi2019spanbert
  raffel2020t5 --> keskar2019span
  raffel2020t5 --> bowman2015sentences
  raffel2020t5 --> vaswani2017attention
  raffel2020t5 --> mccann2018decanlp
  raffel2020t5 --> radford2019gpt2
  touvron2023llama --> hoffmann2022chinchilla
  dosovitskiy2021vit --> vaswani2017attention
  dosovitskiy2021vit --> cordonnier2020attention
  he2021mae --> devlin2019bert
  he2021mae --> vincent2010stacked
  he2021mae --> vincent2008denoising
  he2021mae --> dosovitskiy2021vit
  ramesh2021dalle --> vandenoord2017vqvae
  ramesh2021dalle --> razavi2019vqvae2
  ramesh2021dalle --> child2019sparsetransformer
  ramesh2021dalle --> vaswani2017attention
  alayrac2022flamingo --> jaegle2021perceiver
  alayrac2022flamingo --> brown2020gpt3
  alayrac2022flamingo --> hoffmann2022chinchilla
  alayrac2022flamingo --> carion2020detr
  classDef outside stroke-dasharray: 4 3
  class dai2015semisupervised,howard2018ulmfit,rocktaschel2015entailment,taylor1953cloze,joshi2019spanbert,keskar2019span,bowman2015sentences,mccann2018decanlp,cordonnier2020attention,vincent2010stacked,vincent2008denoising,vandenoord2017vqvae,razavi2019vqvae2,child2019sparsetransformer,jaegle2021perceiver outside
```

Years are those given on the source pages; for a work without a page here, the year is that of this wiki's list of outside works. BERT, T5, ViT and the work of Cordonnier et al. appeared as preprints one year before the year shown.

## The 33 arrows

| From | To | Kind |
|---|---|---|
| [GPT-1](../sources/src-gpt-1-2018.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [GPT-1](../sources/src-gpt-1-2018.md) | `dai2015semisupervised` | method |
| [GPT-1](../sources/src-gpt-1-2018.md) | `howard2018ulmfit` | method |
| [GPT-1](../sources/src-gpt-1-2018.md) | `rocktaschel2015entailment` | method |
| [GPT-2](../sources/src-gpt-2-2019.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [GPT-2](../sources/src-gpt-2-2019.md) | [GPT-1](../sources/src-gpt-1-2018.md) | method |
| [GPT-3](../sources/src-gpt-3-2020.md) | [GPT-2](../sources/src-gpt-2-2019.md) | method |
| [BERT](../sources/src-bert-2018.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [BERT](../sources/src-bert-2018.md) | [GPT-1](../sources/src-gpt-1-2018.md) | method |
| [BERT](../sources/src-bert-2018.md) | `taylor1953cloze` | idea |
| [RoBERTa](../sources/src-roberta-2019.md) | [BERT](../sources/src-bert-2018.md) | method |
| [T5](../sources/src-t5-2019.md) | [BERT](../sources/src-bert-2018.md) | method |
| [T5](../sources/src-t5-2019.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [T5](../sources/src-t5-2019.md) | [GPT-2](../sources/src-gpt-2-2019.md) | idea |
| [T5](../sources/src-t5-2019.md) | `joshi2019spanbert` | idea |
| [T5](../sources/src-t5-2019.md) | `keskar2019span` | idea |
| [T5](../sources/src-t5-2019.md) | `bowman2015sentences` | idea |
| [T5](../sources/src-t5-2019.md) | `mccann2018decanlp` | idea |
| [LLaMA](../sources/src-llama-2023.md) | [Chinchilla](../sources/src-chinchilla-2022.md) | idea |
| [ViT](../sources/src-vit-2020.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [ViT](../sources/src-vit-2020.md) | `cordonnier2020attention` | method |
| [MAE](../sources/src-mae-2021.md) | [BERT](../sources/src-bert-2018.md) | idea |
| [MAE](../sources/src-mae-2021.md) | [ViT](../sources/src-vit-2020.md) | method |
| [MAE](../sources/src-mae-2021.md) | `vincent2010stacked` | idea |
| [MAE](../sources/src-mae-2021.md) | `vincent2008denoising` | method |
| [DALL-E](../sources/src-dall-e-2021.md) | [Transformer](../sources/src-transformer-2017.md) | method |
| [DALL-E](../sources/src-dall-e-2021.md) | `vandenoord2017vqvae` | method |
| [DALL-E](../sources/src-dall-e-2021.md) | `razavi2019vqvae2` | method |
| [DALL-E](../sources/src-dall-e-2021.md) | `child2019sparsetransformer` | method |
| [Flamingo](../sources/src-flamingo-2022.md) | [GPT-3](../sources/src-gpt-3-2020.md) | idea |
| [Flamingo](../sources/src-flamingo-2022.md) | [Chinchilla](../sources/src-chinchilla-2022.md) | method and weights |
| [Flamingo](../sources/src-flamingo-2022.md) | [DETR](../sources/src-detr-2020.md) | method |
| [Flamingo](../sources/src-flamingo-2022.md) | `jaegle2021perceiver` | method |

The works without a page here are:

| Key | Work (no page here) |
|---|---|
| `bowman2015sentences` | Samuel R. Bowman, Luke Vilnis, Oriol Vinyals et al. (2015). *Generating Sentences from a Continuous Space* |
| `child2019sparsetransformer` | Rewon Child, Scott Gray, Alec Radford et al. (2019). *Generating Long Sequences with Sparse Transformers* |
| `cordonnier2020attention` | Jean-Baptiste Cordonnier, Andreas Loukas, Martin Jaggi (2020). *On the Relationship between Self-Attention and Convolutional Layers* |
| `dai2015semisupervised` | Andrew M. Dai, Quoc V. Le (2015). *Semi-supervised Sequence Learning* |
| `howard2018ulmfit` | Jeremy Howard, Sebastian Ruder (2018). *Universal Language Model Fine-tuning for Text Classification* |
| `jaegle2021perceiver` | Andrew Jaegle, Felix Gimeno, Andrew Brock et al. (2021). *Perceiver: General Perception with Iterative Attention* |
| `joshi2019spanbert` | Mandar Joshi, Danqi Chen, Yinhan Liu et al. (2019). *SpanBERT: Improving Pre-training by Representing and Predicting Spans* |
| `keskar2019span` | Nitish Shirish Keskar, Bryan McCann, Caiming Xiong et al. (2019). *Unifying Question Answering, Text Classification, and Regression via Span Extraction* |
| `mccann2018decanlp` | Bryan McCann, Nitish Shirish Keskar, Caiming Xiong et al. (2018). *The Natural Language Decathlon: Multitask Learning as Question Answering* |
| `razavi2019vqvae2` | Ali Razavi, Aaron van den Oord, Oriol Vinyals (2019). *Generating Diverse High-Fidelity Images with VQ-VAE-2* |
| `rocktaschel2015entailment` | Tim Rocktäschel, Edward Grefenstette, Karl Moritz Hermann et al. (2015). *Reasoning about Entailment with Neural Attention* |
| `taylor1953cloze` | Wilson L. Taylor (1953). *“Cloze Procedure”: A New Tool for Measuring Readability* |
| `vandenoord2017vqvae` | Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu (2017). *Neural Discrete Representation Learning* |
| `vincent2008denoising` | Pascal Vincent, Hugo Larochelle, Yoshua Bengio et al. (2008). *Extracting and composing robust features with denoising autoencoders* |
| `vincent2010stacked` | Pascal Vincent, Hugo Larochelle, Isabelle Lajoie et al. (2010). *Stacked Denoising Autoencoders: Learning Useful Representations in a Deep Network with a Local Denoising Criterion* |

## The stories that the arrows tell

*The seven groups are this page's reading.* Several works appear in more than one of them, because a paper can take its design from one place and its goal from another.

### 1. One design, taken over six times

Six works take over the design of the [Transformer](../sources/src-transformer-2017.md) itself. That network was built to turn one sequence into another, for example a sentence into its translation.

| Later work | What it keeps | What it changes |
|---|---|---|
| [GPT-1](../sources/src-gpt-1-2018.md) | The decoder half | It serves as a language model: it learns to predict text |
| [GPT-2](../sources/src-gpt-2-2019.md) | The design as the basis of the model | It follows the details of GPT-1 with a few modifications, among them a larger amount of text that the model can take in at once |
| [BERT](../sources/src-bert-2018.md) | The encoder half, almost identical to the original | It is pre-trained on unlabelled text; special tokens and marks for the parts of the input are added |
| [T5](../sources/src-t5-2019.md) | Both halves | Small changes to how numbers are rescaled inside the network and how positions are marked; every task is handled as text in, text out |
| [ViT](../sources/src-vit-2020.md) | The encoder half | The input is a sequence of image patches instead of words, and the model is trained on labelled images |
| [DALL-E](../sources/src-dall-e-2021.md) | The Transformer as the network that is trained | It continues one joint sequence of text tokens and image tokens. It is a decoder-only version that the paper credits to a further work (group 6) |

### 2. First learn from plain text, then adapt

- **GPT-1 to Dai and Le (2015), and to ULMFiT (Howard and Ruder, 2018).** The GPT-1 paper names these two works as examples of the kind of work closest to its own. The two-step procedure is kept: a network is first trained as a language model and is then adjusted to a task with labelled examples. GPT-1 replaces the older type of network used there by a Transformer. That older type, an LSTM, reads a text one step after another and carries a memory along (general background; more on the page [LSTM](../sources/src-lstm-1997.md)). The change was made so that the model can use connections over longer stretches of text.
- **GPT-1 to Rocktäschel et al. (2015).** From this work comes a way of feeding structured input to a model, such as a pair of sentences: everything is written as one continuous sequence of tokens. GPT-1 applies it to several kinds of tasks, so that the network itself can stay the same.
- **BERT to GPT-1.** BERT keeps the plan of pre-training a Transformer on unlabelled text and then fine-tuning it with very little added on top. In the network the difference lies in what each token may look at: in GPT-1 only the text to its left, in BERT the text on both sides. New training tasks replace the prediction of the next token.

### 3. From adapting the model to asking it

- **GPT-2 to GPT-1.** GPT-2 follows the details of GPT-1's network. A rescaling step is moved and another one added, and the vocabulary, the text read at once and the model itself grow. The model is then used without fine-tuning.
- **GPT-3 to GPT-2.** GPT-3 keeps GPT-2's network, its way of training on text, and the use of the text input alone to state a task. It lets some layers look at only part of the text at a time, and it studies systematically what changes when the input shows no example, one example or a few ([few-shot](../concepts/few-shot.md)). The model and its training data are also far larger.
- **[Flamingo](../sources/src-flamingo-2022.md) to [GPT-3](../sources/src-gpt-3-2020.md).** A task is again given by a few examples in the input, without changing the weights. Flamingo's examples mix images or videos with text, and the model is built and trained to read such input.

### 4. Hiding something and learning to fill the gap

- **BERT to Taylor (1953).** Taylor's Cloze procedure hid words from a text and asked people to fill them in, to measure how readable the text was. BERT turns this into a training task for a network, called a *masked language model*.
- **[RoBERTa](../sources/src-roberta-2019.md) to BERT.** RoBERTa keeps BERT's architecture, the masking task and most of the training settings. It drops BERT's second training task (does one sentence follow another?), chooses anew which words to hide each time a text is shown, and trains longer, with more data and larger batches (more text sequences per training step).
- **T5 to BERT.** T5 also learns by restoring hidden tokens, and it hides the same share of them as BERT. It replaces each run of hidden tokens by one marker, and its decoder writes out only the missing pieces.
- **T5 to Bowman et al. (2015), and to SpanBERT (Joshi et al., 2019).** From the first comes the random dropping of words. The T5 paper calls it a regularisation technique (in general, a measure against overfitting); in T5 the dropped words become the text to be produced. From the second comes the thought of hiding whole stretches of neighbouring tokens. The paper calls this second debt a loose one: "loosely inspired by SpanBERT".
- **[MAE](../sources/src-mae-2021.md) to BERT.** MAE carries the task from words to images. It hides most of the patches of an image and learns to predict the missing pixels.
- **MAE to Vincent et al. (2008), and to Vincent et al. (2010).** These two works on *denoising autoencoders* train a network to restore a damaged input. The earlier one gives MAE the general scheme, and the later one gives masking as the kind of damage. MAE removes whole patches, and many of them, and its encoder sees only the patches that are left.

### 5. One format for every task

T5 casts every language task as text in, text out. The paper names three earlier attempts at one common format and says of each what it did, so each has an arrow.

- **T5 to decaNLP (McCann et al., 2018).** There every task was a question to be answered. T5 puts a short phrase in front of the input instead, and it may fine-tune the model for each task separately.
- **T5 to Keskar et al. (2019).** There the model marked the right stretch of the input. T5 writes its answer as free text, which also covers tasks such as translation.
- **T5 to GPT-2.** There a language model received a text and simply continued it. T5 uses an encoder and a decoder, and it fine-tunes the model.

### 6. From words to images

- **ViT to Cordonnier et al. (2020).** The ViT paper calls this model the one most related to its own. There, an image had already been cut into very small patches, with self-attention over all of them. ViT is first trained on a very large scale and can handle larger images.
- **MAE to ViT.** MAE keeps the cutting into patches and the ViT encoder. The encoder reads only the visible patches, and a small separate decoder is added.
- **DALL-E to VQ-VAE (van den Oord et al., 2017), and to VQ-VAE-2 (Razavi et al., 2019).** The paper calls its training in two stages similar to that of these two works. The plan is kept: the first stage turns each image into a small grid of image tokens. The paper also names the technique that it replaces: DALL-E trains this first stage in another mathematical way. From VQ-VAE-2 it also keeps the later step of ranking the finished images with a separate model.
- **DALL-E to the Sparse Transformer (Child et al., 2019).** The second stage uses the same kind of network: a decoder in which an image token looks at only some of the other image tokens. Which ones depends on the layer: those just before it in reading order (the row pattern) or the earlier ones in its column. DALL-E adds marks for rows and columns and another pattern in the last layer, and it puts text and image into one sequence.
- **Flamingo to Perceiver (Jaegle et al., 2021), and to [DETR](../sources/src-detr-2020.md).** In both, a fixed number of learned *queries* (slots that collect information) look things up in a larger set of features. Flamingo uses such queries to turn the features of an image or a video, however many there are, into a small, fixed number of tokens for its language model. In DETR the queries became detected objects.

### 7. Chinchilla, taken over in two ways

- **[LLaMA](../sources/src-llama-2023.md) to [Chinchilla](../sources/src-chinchilla-2022.md).** The idea is kept that, for a given computing budget, a smaller model trained on more data performs better than the largest model. LLaMA carries it further. Its models are trained on even more text than usual, because the authors also care about what it costs to *run* the finished model, not only about what it costs to train it.
- **Flamingo to Chinchilla.** In this case the trained model itself is taken over, with its layers and its weights, and is then *frozen*: its weights are not changed. New layers between the frozen ones let it read images and videos. This is the only arrow on the page for which trained weights are reused.

## The shared design: what the models are made of

All eleven later works contain Transformer parts, whether or not an arrow leads to the Transformer. This table shows the design only. It is not a second set of arrows.

| Work | Field | What the paper or its source page says about the design |
|---|---|---|
| [GPT-1](../sources/src-gpt-1-2018.md) | Language | Decoder only. For the most part it follows the original design (§4.1) |
| [GPT-2](../sources/src-gpt-2-2019.md) | Language | "We use a Transformer (Vaswani et al., 2017) based architecture for our LMs." It "largely follows the details of the OpenAI GPT model (Radford et al., 2018)", apart from a few changes (§2.3) |
| [GPT-3](../sources/src-gpt-3-2020.md) | Language | "We use the same model and architecture as GPT-2", except that some layers use a sparse attention pattern (§2.1) |
| [BERT](../sources/src-bert-2018.md) | Language | Encoder only. "BERT's model architecture is a multi-layer bidirectional Transformer encoder based on the original implementation described in Vaswani et al. (2017)" (§3) |
| [RoBERTa](../sources/src-roberta-2019.md) | Language | The same architecture as BERT |
| [T5](../sources/src-t5-2019.md) | Language | Encoder and decoder, close to the original, with a few deliberate departures |
| [LLaMA](../sources/src-llama-2023.md) | Language | Based on the Transformer (§2.2), with three main changes: numbers are rescaled *before* each sub-layer (one working step inside a layer) and not after it, another activation function (SwiGLU; an activation function is a simple non-linear step inside the network), and another way of telling the model where each token stands (rotary embeddings) |
| [ViT](../sources/src-vit-2020.md) | Images | Encoder only; an image is cut into patches that serve as tokens. "In model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible." (§3) It does differ in some points: it rescales the numbers before each sub-layer and uses another activation function (GELU) |
| [MAE](../sources/src-mae-2021.md) | Images | During pre-training its encoder, a ViT, sees only the patches left visible |
| [DALL-E](../sources/src-dall-e-2021.md) | Text to image | A first stage, a variational autoencoder (a network that learns to compress its input and to rebuild it from the compressed form), turns each image into a grid of tokens. Each token is an entry of a learned codebook, a fixed list of "visual words". The second stage is a decoder-only sparse transformer (Child et al., 2019) that models text tokens and image tokens as one stream. An image token attends to all text tokens, but to only some of the other image tokens: depending on the layer, those just before it in reading order (the row pattern) or the earlier ones in its column, and in the last layer those within a small window |
| [Flamingo](../sources/src-flamingo-2022.md) | Images, video and text | Three parts are Transformer components: a language model that is already trained and then frozen, a module that turns the image features into a fixed number of tokens (the Perceiver Resampler), and layers through which the text looks at those tokens (see [cross-attention](../concepts/cross-attention.md)). The image encoder is not: it is a convolutional network, which scans an image with small filters. It is also pre-trained and then frozen |

## Arrows that a reader might expect

The reasons come from the reading records, which note for each paper what it says about its sources (`_meta/lineage-records/`); the linked pages do not repeat all of them.

- **From the Transformer to anything.** Its paper says that it follows the overall structure of encoder and decoder, and credits this structure to three works together (Cho, Bahdanau and Sutskever with their colleagues, all 2014). Such a group stands for a line of research and gets no arrow. Self-attention was not new either: the paper names four earlier works that had used it with success, and does not say from which of them it takes it. The paper presents its own way of running several attentions side by side as a new step and names no source for it. Parts such as the residual connection, which adds the input of each sub-layer to its output, are taken over as they are ([residual-connection](../concepts/residual-connection.md)).
- **From LLaMA to the Transformer.** The network is based on the Transformer, and the paper says so where it describes the network. The title, the abstract and the paragraphs of the introduction that say what the paper offers as new never name it. The introduction names it only in its closing outline. What LLaMA offers as new is a family of models that are meant to perform as well as possible for a given cost of running them.
- **From LLaMA to GPT-3, and to PaLM and GPT-Neo (two other large language models, without a page here).** The paper names these three as the inspiration for one design change each. The changes concern standard parts of a network (the place of the rescaling step, the activation function and the marking of positions). They are not what the paper offers as new. The paper also calls its training approach similar to that of GPT-3 and PaLM, but does not say what of their training it keeps, and a likeness alone does not make an arrow.
- **From GPT-3 to the Transformer.** GPT-3 takes its network from GPT-2, the nearer work.
- **From RoBERTa or MAE to the Transformer.** Neither paper names the Transformer where it says what is new. RoBERTa gets the design through BERT, and MAE gets it through ViT.
- **From ViT to BERT.** ViT takes smaller things from BERT, such as an extra learnable token at the start of the sequence and the Base and Large model sizes. These are parts and settings.
- **From RoBERTa to GPT-2.** RoBERTa takes over GPT-2's way of cutting text into tokens, which is a part.
- **From DALL-E to GPT-2, to the variational autoencoder ([VAE](../sources/src-vae-2013.md)) or to [CLIP](../sources/src-clip-2021.md).** GPT-2 is cited as an example of what such models had achieved. The first stage of DALL-E is itself a variational autoencoder, changed so that it describes an image by tokens from a fixed list. For the score that training tries to raise, the paper credits the VAE paper together with a second work. But it does not name the autoencoder where it says what it offers as new, so the autoencoder counts as a part. The training in two stages is another matter: it is the plan of the method as a whole and not one of its parts, so the two works it comes from, VQ-VAE and VQ-VAE-2, have an arrow. CLIP ranks the finished images and is a part as well.
- **From Flamingo to CLIP or to the Transformer.** CLIP's training goal is used, unchanged, to prepare the image encoder. The Transformer is not named where the paper says what it offers as new.

## Common confusions

- **BERT is not simply GPT-1's rival.** The two can look like opposites: one reads from left to right, the other in both directions. But BERT also grew out of GPT-1: the authors made many design decisions so that BERT would be as close to GPT-1 as possible, and the two could be compared with few differences. The paper notes that several other differences in training remain.
- **"Encoder" and "decoder" do not always mean the same thing.** In MAE, the decoder is a small network that rebuilds the hidden image patches and is thrown away after pre-training. It is not the text-writing decoder of the original Transformer. In GPT-1, *decoder only* also means that the attention from the decoder to an encoder is dropped. Flamingo's image encoder is a convolutional network, not the Transformer's encoder.
- **The same architecture does not mean the same trained weights.** RoBERTa has BERT's architecture, but its authors trained it from scratch with a different recipe. Its arrow is of the kind *method*. Flamingo is the opposite case: it contains the trained Chinchilla model itself.

## What this page does not answer

- It does not place other works of the family. The Transformer page lists further works in this wiki that grew directly out of the Transformer, for example the Swin Transformer and Mamba, and others that only use something of it, for example CLIP.
- It does not say how much any earlier work contributed to a model's results.
- It does not say that its rules are the only possible ones. The rules that decide what gets an arrow are this wiki's own, and other reasonable rules would give a somewhat different tree. A rule that counts every network based on the Transformer, for example, would give LLaMA an arrow to it.
- It shows what the papers say about their sources, not everything that is historically true. An influence that a paper does not mention cannot appear here.

## Connections

- [src-transformer-2017](../sources/src-transformer-2017.md) (grounded-in) Transformer: The paper gives the design from which all eleven later works take parts. It credits the structure of encoder and decoder to a group of earlier works and not to one of them.
- [src-gpt-1-2018](../sources/src-gpt-1-2018.md) (grounded-in) GPT-1: From the paper come the plan of learning from plain text first and adapting to a task afterwards, the earlier works with the same plan that it calls closest to its own, and the use of the decoder half of the Transformer.
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (grounded-in) GPT-2: From the paper come the changes that GPT-2 makes to the network of its predecessor, and the step of using the model without adapting it to a task.
- [src-gpt-3-2020](../sources/src-gpt-3-2020.md) (grounded-in) GPT-3: The paper shows what GPT-3 keeps of GPT-2, and that a task can be given by a few examples in the input.
- [src-bert-2018](../sources/src-bert-2018.md) (grounded-in) BERT: From the paper come the training by filling in hidden words, its origin in a test of readability, and what BERT keeps of the Transformer and of GPT-1.
- [src-roberta-2019](../sources/src-roberta-2019.md) (grounded-in) RoBERTa: The paper shows which parts of BERT stay the same and how the recipe for training it is changed.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: From the paper come the common format of text in and text out, the three earlier attempts at such a format, and the sources of its training task.
- [src-llama-2023](../sources/src-llama-2023.md) (grounded-in) LLaMA: The paper shows what LLaMA takes from the study of Chinchilla, and which earlier models inspired single changes in its network.
- [src-vit-2020](../sources/src-vit-2020.md) (grounded-in) ViT: From the paper comes the step from words to image patches, and the earlier model that had already applied self-attention to small patches.
- [src-mae-2021](../sources/src-mae-2021.md) (grounded-in) MAE: The paper shows how hiding and restoring is carried from words to images, and which works on denoising autoencoders stand behind it.
- [src-dall-e-2021](../sources/src-dall-e-2021.md) (grounded-in) DALL-E: From the paper come the training in two stages, the single sequence of text and image tokens, and the works from which the two stages are taken.
- [src-flamingo-2022](../sources/src-flamingo-2022.md) (grounded-in) Flamingo: The paper shows how a frozen language model is joined to an image encoder, and which works give the learned queries and the examples in the input.
- [encoder-decoder](../concepts/encoder-decoder.md) (treats) Encoder and decoder: Which half of the Transformer a model keeps is one line along which the works are compared: some keep only the encoder, some only the decoder, T5 keeps both.
- [transfer-learning](../concepts/transfer-learning.md) (treats) Transfer learning: Training a model on plentiful data first and adapting it to a task afterwards is one of the threads that is followed from work to work: from earlier training in two steps to GPT-1, and from there to BERT.
- [in-context-learning](../concepts/in-context-learning.md) (treats) In-context learning: Giving a task through the input, without further training, is one of the threads that is followed from work to work: from GPT-2 to GPT-3, and from there to images with Flamingo.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: Self-attention, in which the parts of a sequence draw information from each other, is the operation at the core of the Transformer that these works share.
- [scaling-laws](../concepts/scaling-laws.md) (related) Scaling laws: LLaMA takes from the Chinchilla study the rule that a smaller model trained on more text can be the better use of a given amount of computing.
- [image-network-designs](../comparisons/image-network-designs.md) (related) Image network designs: ViT, which applies the encoder of the Transformer to patches of an image, is one of the networks for images whose designs are compared there.
- [two-stage-text-to-image-generation](../comparisons/two-stage-text-to-image-generation.md) (related) Two-stage text-to-image generation: DALL-E is one of the two systems compared there. Both first compress an image and then learn to generate the compressed form.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Flamingo is one of the models compared there, by the way in which images and text are brought together.
- [llm-agent-lineage](llm-agent-lineage.md) (related) Lineage of language-model agents: Works on reasoning, tools, memory and agents are followed there. One of them extends the way of prompting of the GPT-3 paper, another is a LLaMA model that was trained further.
