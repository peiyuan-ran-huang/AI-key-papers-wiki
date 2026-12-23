---
title: "Transformer lineage: which works say that they build on which"
type: lineage
tags: [transformer, NLP, CV, multimodal, pretraining, attention, LLM]
created: 2026-12-23
last_updated: 2026-12-23
status: cross-verified
sources: [vaswani2017attention, radford2018gpt, radford2019gpt2, brown2020gpt3, devlin2019bert, liu2019roberta, raffel2020t5, touvron2023llama, dosovitskiy2021vit, he2021mae, ramesh2021dalle, alayrac2022flamingo]
root_family: transformer
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Transformer lineage: which works say that they build on which

> **Status: `cross-verified`.** A `lineage` page synthesised from the twelve source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*.

## TL;DR

This page follows twelve works, from the Transformer (2017) to LLaMA (2023), and asks one narrow question: which of them say, in their own words, that they build on which earlier work?

- **Seven arrows can be drawn.** RoBERTa and T5 each point to BERT. BERT points to a 1953 fill-in-the-blank test. LLaMA points to four works: Chinchilla, GPT-3, PaLM and GPT-NeoX.
- **None of the seven arrows reaches the Transformer.** The eleven later works all contain Transformer parts. *This page's reading:* the sentences quoted about it say what the model is made of, or whose design it follows. They do not clearly say that a new idea came from it. The source pages of two works (GPT-1 and ViT) do list the Transformer as a work that the paper builds on. This page reads the quoted words differently and explains why below. A separate table shows these design links.
- **The tree is not exhaustive.** It covers twelve works, and it leaves out links that the quoted words do not clearly support. A missing arrow does not mean that two works are unrelated.

## 🎓 For the newcomer

- **Intuition.** A family tree of papers can mix two different things. One is *design*: a new model reuses the structure of an old one. The other is *a credited idea*: the authors say that something in their work was inspired by, or improves on, a named earlier work. This page keeps them apart. Arrows are for credited ideas. A table is for design. A single design change still gets an arrow if the authors name the work that inspired it.
- **Prerequisites.** [attention](../concepts/attention.md) and [self-attention](../concepts/self-attention.md) (the operation at the core of every Transformer), [language-model](../concepts/language-model.md) (a model that predicts text) and [transfer-learning](../concepts/transfer-learning.md) (train once on plentiful data, then reuse the result). Four terms recur below. **Pre-training** is the first of those two steps: training on plentiful data before the model is adapted to a task. A **token** is a small unit that a model reads or writes, such as a word piece or a piece of an image. The original Transformer has two halves: an **encoder**, which reads the input, and a **decoder**, which writes the output one token at a time.
- **Analogy** *(an illustration, not an identity)*. Think of a pedigree that is drawn only from signed records. Two people may look alike, and may well be related, but no line is drawn without a document. Here the "document" is a sentence by the paper's own authors. The analogy breaks in two places. A paper can have many parents, and a parent can come from another field, as BERT's does. And the arrows here point *back in time*, from the later work to the earlier one, while a pedigree or a causal diagram usually runs forward.
- **Why it matters.** An arrow tells you where the authors say an idea came from. It does not tell you that the later model is better, that it reuses the earlier model's trained weights, or how much the borrowed idea contributed.

## How to read the tree

An arrow runs **from the later work to the earlier work it builds on**. It is drawn only where a source page gives the paper's own words, and those words say clearly that the new work, or an idea in it, was inspired by or improves on one named earlier work.

No arrow is drawn for these cases:

- the paper uses an earlier model as a part, or follows its design;
- the paper compares itself with an earlier work;
- the paper credits a group of works together, or a general type of method;
- the paper's words do not show that an idea, and not only a design, was taken from the earlier work;
- the link is described on the source page, but without a clear sentence from the paper.

Several of the source pages list works under "builds on" that have no arrow here. A missing arrow means only that the words quoted there do not clearly meet the rule above. It is not a finding that the source page is wrong.

## The tree

```mermaid
graph BT
  RoBERTa["RoBERTa (2019)"] --> BERT["BERT (2019)"]
  T5["T5 (2020)"] --> BERT
  BERT --> Cloze["Cloze task (Taylor, 1953)"]
  LLaMA["LLaMA (2023)"] --> Chinchilla["Chinchilla scaling laws (2022)"]
  LLaMA --> GPT3["GPT-3 (2020)"]
  LLaMA --> PaLM["PaLM (2022)"]
  LLaMA --> NeoX["GPT-NeoX (2022)"]
  Transformer["Transformer (2017)"]
  GPT1["GPT-1 (2018)"]
  GPT2["GPT-2 (2019)"]
  ViT["ViT (2021)"]
  DALLE["DALL-E (2021)"]
  MAE["MAE (2021)"]
  Flamingo["Flamingo (2022)"]
```

Years are those given on the source pages. BERT, T5 and ViT appeared as preprints one year before the year shown. The Cloze task, Chinchilla, PaLM and GPT-NeoX are not among the twelve works. They appear because an arrow ends there, and this page has not looked for their own ancestors.

## The seven arrows and their sentences

| From (later work) | To (earlier work) | What is credited | The paper's words, as the source page gives them |
|---|---|---|---|
| [RoBERTa](../sources/src-roberta-2019.md) | [BERT](../sources/src-bert-2018.md) | The training recipe | "We present a replication study of BERT pretraining (Devlin et al., 2019)"; the authors "propose an improved recipe for training BERT models, which we call RoBERTa" (§1) |
| [T5](../sources/src-t5-2019.md) | [BERT](../sources/src-bert-2018.md) | The pre-training objective | "we consider an objective inspired by the 'masked language modeling' (MLM) objective used in BERT" |
| [BERT](../sources/src-bert-2018.md) | Taylor (1953), the Cloze task | The pre-training objective | "using a “masked language model” (MLM) pre-training objective, inspired by the Cloze task (Taylor, 1953)" (§1) |
| [LLaMA](../sources/src-llama-2023.md) | [Chinchilla](../sources/src-chinchilla-2022.md) (Hoffmann et al., 2022) | The training approach | It "is inspired by the Chinchilla scaling laws (Hoffmann et al., 2022)" (§2) |
| [LLaMA](../sources/src-llama-2023.md) | [GPT-3](../sources/src-gpt-3-2020.md) | One design change | In the list of inspirations: "Pre-normalization [GPT3]" (§2.2) |
| [LLaMA](../sources/src-llama-2023.md) | PaLM (Chowdhery et al., 2022) | One design change | In the same list: "SwiGLU activation function [PaLM]" (§2.2) |
| [LLaMA](../sources/src-llama-2023.md) | GPT-NeoX (Black et al., 2022) | One design change | In the same list: "Rotary Embeddings [GPTNeo]" (§2.2) |

### The masking idea: from a readability measure to BERT, RoBERTa and T5

Taylor's 1953 article presented the Cloze procedure as a tool for measuring how readable a text is. BERT turned the fill-in-the-blank format into a training task. It selects 15% of the tokens in unlabelled text and learns to predict them from the words on both sides. This is called a *masked language model*. The BERT page also records another reading, in which "the Cloze task" names only a type of task. It does not adopt that reading, because Taylor's article is the proposal of the procedure itself.

- **RoBERTa keeps BERT's architecture and its masking objective.** Among other changes, it trains longer, on more data and with bigger batches (more text sequences per training step), and drops BERT's second task (predicting whether one sentence follows another). It also chooses new masked tokens each time a sequence is seen. In this page's reading, the arrow rests on this improved recipe and not on the shared architecture.
- **T5 takes the idea and changes the form.** Its baseline drops 15% of the tokens, replaces each run of dropped tokens with one marker, and trains the model to write out the missing runs. The T5 page also quotes the words "loosely inspired by SpanBERT" for this form. That is a hedged fragment without its full sentence, so no arrow is drawn. The authors stress that their goal "is not to propose new methods".

### LLaMA: four credits in one paper

LLaMA's paper lists "the main difference with the original architecture, and where we were found the inspiration for this change (in bracket)" (§2.2). The three names in brackets give three of its arrows. The changes are these:

- **Pre-normalization:** numbers are rescaled (normalized) before each sub-layer of the network. In the original Transformer this comes after it.
- **SwiGLU:** the activation function that LLaMA uses in place of the earlier one, ReLU. (General background, not from the sources: an activation function is a simple non-linear function applied inside the network.)
- **Rotary embeddings:** a way to tell the model where each token stands in the sequence.

The fourth credit, to Chinchilla, concerns the training approach: how to balance the size of the model against the amount of training data.

- **Chinchilla is a starting point that LLaMA then departs from.** The LLaMA authors say that the aim of those scaling laws is "to determine how to best scale the dataset and model sizes for a particular training compute budget". They object that this "disregards the inference budget", meaning what it costs to run the model once it is trained.
- **A credit for inspiration is not a credit for invention.** For the components themselves, LLaMA cites other works: RMSNorm (its normalization function) "introduced by Zhang and Sennrich (2019)", SwiGLU "introduced by Shazeer (2020)" and rotary embeddings "introduced by Su et al. (2021)".
- **The arrow to GPT-3 follows LLaMA's own credit.** GPT-3's paper in turn says that its pre-normalization is described in the GPT-2 paper.
- **The name in the third bracket needs a note.** The paper prints "[GPTNeo]" without a citation. The LLaMA page links it to the paper's only reference by Black et al., GPT-NeoX-20B, which the paper calls "GPT-NeoX" in one place and "GPT-Neo" in another.

## The shared design: what each work takes from the Transformer

This table is about what the models are made of. It is not a second set of arrows.

| Work | Field | What the source page says about the design |
|---|---|---|
| [GPT-1](../sources/src-gpt-1-2018.md) | Language | Decoder only. "Our model largely follows the original transformer work" (§4.1) |
| [GPT-2](../sources/src-gpt-2-2019.md) | Language | "We use a Transformer (Vaswani et al., 2017) based architecture for our LMs." The model "largely follows the details of the OpenAI GPT model (Radford et al., 2018) with a few modifications" (§2.3) |
| [GPT-3](../sources/src-gpt-3-2020.md) | Language | "We use the same model and architecture as GPT-2", except that some layers use a sparse attention pattern (§2.1) |
| [BERT](../sources/src-bert-2018.md) | Language | Encoder only. "BERT's model architecture is a multi-layer bidirectional Transformer encoder based on the original implementation described in Vaswani et al. (2017)" (§3) |
| [RoBERTa](../sources/src-roberta-2019.md) | Language | The same architecture as BERT |
| [T5](../sources/src-t5-2019.md) | Language | Encoder and decoder. "For our model, we use a standard encoder-decoder Transformer as proposed by Vaswani et al." The page lists three deliberate departures from it (§2.1) |
| [LLaMA](../sources/src-llama-2023.md) | Language | "our network is based on the transformer architecture (Vaswani et al., 2017)" (§2.2), with the changes listed above |
| [ViT](../sources/src-vit-2020.md) | Images | Encoder only; an image is cut into patches that serve as tokens. "In model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible." (§3) It does differ in some points: it normalizes before each sub-layer and uses another activation function (GELU) |
| [MAE](../sources/src-mae-2021.md) | Images | During pre-training its encoder, a ViT, sees only the patches left visible |
| [DALL-E](../sources/src-dall-e-2021.md) | Text to image | A first stage turns each image into a grid of tokens taken from a learned codebook. The second stage is a decoder-only sparse transformer (Child et al., 2019) that models text tokens and image tokens as one stream. An image token attends to all text tokens, but to other image tokens only along a row or a column, or, in the last layer, within a small window |
| [Flamingo](../sources/src-flamingo-2022.md) | Images, video and text | Three parts are Transformer components: a language model that is already trained and then *frozen* (its weights are not changed), a module that turns the image features into a fixed number of tokens (the Perceiver Resampler), and layers through which the text looks at those tokens (see [cross-attention](../concepts/cross-attention.md)). The image encoder is not: it is a convolutional network, which scans an image with small filters. It is also pre-trained and then frozen |

*This page's reading:* in the eleven later works the Transformer's role is that of a shared building material. What the four works with arrows credit by name is a training objective, a training recipe, a rule for balancing model size against training data, or a single design change.

## Why eight works have no outgoing arrow

Where a reason below is not attributed to a source page, it is this page's reading.

- **[Transformer](../sources/src-transformer-2017.md).** The paper says that it "follows this overall architecture", meaning the encoder-decoder structure. It credits that structure to three works together, not to one. It also uses individual parts from earlier works, such as the residual connection, which adds a layer's input to its output.
- **GPT-1.** Its page takes "Our model largely follows the original transformer work" as the paper's own claim to build on the Transformer. This page reads the words "largely follows" as naming a design that the model follows, and not as saying that an idea was taken over. That is why there is no arrow, and it is the closest case on this page. The GPT-1 page also quotes the words "derived from traversal-style approaches" for the way the paper formats its input. They name a type of approach and not one work.
- **GPT-3.** Its page lists GPT-2 as a work it builds on. It says that the paper cites the Transformer only as background and takes its own model from GPT-2. The sentence in the table above says that GPT-3 uses GPT-2's architecture, which is a design link. The page also connects GPT-3's prompting approach with GPT-2: learning a task from the text in the input, without changing the model's weights. The sentence it quotes, "Recent work [RWC+19] attempts to do this via what we call 'in-context learning'" (§1), says that GPT-2 attempted this. It does not say that GPT-3 took the idea from there.
- **ViT.** Its page lists the Transformer and BERT as works it builds on. The quoted sentence about the Transformer is limited to "model design", so it is a design link. ViT also takes several features from BERT, such as an extra learnable token at the start of the sequence and the Base and Large model sizes. The ViT page describes these without quoting a sentence in which the paper says that it builds on BERT.
- **GPT-2.** Its page treats GPT-1's model as an ingredient of GPT-2 and not as the source of an idea. The paper also calls an observation by Liu et al. (2018) "More inspirational to our work". The GPT-2 page finds that the paper's words do not decide what was taken from it, and calls this finding provisional. The tree leaves the link out.
- **MAE.** Its page finds no sentence in which the paper says that its method builds on one named work. ViT is a part of the model: MAE's encoder is a ViT. For the loss that is computed only on masked patches, the page quotes the words "similar to BERT". A likeness is weaker than a credit, so no arrow is drawn.
- **DALL-E.** Its page finds no sentence in which the paper says that its method builds on one named work. The abstract describes an approach "based on a transformer", which names a type of model and not one earlier work. The paper cites GPT-2 as one of several examples of what such models had achieved. The GPT-2 page also reads that citation as an example only. The DALL-E page describes the Transformer, the training objective of the variational autoencoder (see [VAE](../sources/src-vae-2013.md)) and CLIP as things that the system uses.
- **Flamingo.** Its page lists GPT-3 as a work it builds on, and CLIP and the Transformer as works it uses. It says that Flamingo carries GPT-3's few-shot prompting over to images and video. (A new task is shown through a few examples in the input, with no change to the weights; see [few-shot](../concepts/few-shot.md).) The words it quotes, "analogously to GPT-3", state a likeness. The authors pre-trained the image encoder with CLIP's loss function; the encoder is not the CLIP model itself. The page also reports that the paper builds and relies upon contrastive models, which score how well an image and a text match, for this encoder. That credits a family of models and not one work. The language model is a frozen Chinchilla model (here a trained model, not the scaling laws that LLaMA credits). The page treats it as a part that Flamingo uses.

## Common confusions

- **GPT-1 and BERT are not parent and child here.** Both pre-train a model and then fine-tune it (see [fine-tuning](../concepts/fine-tuning.md)). GPT-1 reads text from left to right; BERT reads in both directions. BERT's page treats GPT-1 mainly as a contrast and a baseline, and GPT-1's page calls BERT a "sibling response".
- **"Encoder" and "decoder" do not always mean the same thing.** In MAE, the decoder is a small network that rebuilds the hidden image patches and is thrown away after pre-training. It is not the text-writing decoder of the original Transformer. In GPT-1, *decoder only* also means that the attention from the decoder to an encoder is dropped. Flamingo's image encoder is a convolutional network, not the Transformer's encoder.
- **The same architecture does not mean the same trained weights.** RoBERTa has BERT's architecture, but its authors trained it from scratch with a different recipe.

## What this page does not answer

- It does not place other works of the family. The Transformer page names further ones, for example CLIP and the Diffusion Transformer.
- It does not trace the ancestors of the Transformer, or those of Chinchilla, PaLM and GPT-NeoX.
- It does not say how much any credited idea contributed to a model's results.
- It relies on what the source pages report of each paper. A paper may contain a clear sentence that its page does not quote; such a link would be missing here.
