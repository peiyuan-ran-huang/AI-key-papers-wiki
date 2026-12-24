---
title: "Tokenization: how text, images and patient records are cut into the pieces that a model reads"
type: concept
tags: [tokenization, BPE, NLP, CV, ViT, EHR, transformer, patches, codebook]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [radford2019gpt2, devlin2019bert, liu2019roberta, raffel2020t5, dosovitskiy2021vit, ramesh2021dalle, brooks2024sora, shmatko2025delphi, hegselmann2026ehrencoders]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Tokenization: how text, images and patient records are cut into the pieces that a model reads

> **Status: `cross-verified`.** A `concept` page synthesised from the nine source pages in its `sources:`; it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is inherited from those pages (`cross_model_verified_by: provenance-chain`). Groupings and interpretations that no source page states are marked as *this page's reading*. Standard knowledge that the cited pages use without defining it is marked as *general background*.

## TL;DR

The models in the table below do not take in a text, a picture or a patient's history as one whole. The input is first cut into pieces, called **tokens**, and the model works on the sequence of these pieces. **Tokenization** is this cutting. All of them use a *transformer*, a type of neural network that takes in a sequence of tokens.

- **Text** is cut into words and parts of words. The tokens come from a fixed list, the **vocabulary**. In BERT it has 30,000 entries, in GPT-2 it has 50,257.
- **Images** are cut into small squares, called *patches* (ViT), or are rewritten as a grid of "visual words" from a learned list, called a *codebook* (DALL-E).
- **Patient records** are read as a sequence of codes, one token for each diagnosis (Delphi-2M), or are written out as text, which is then cut like any other text (Hegselmann et al.).

The choice decides how long the sequence becomes, what the model cannot read at all, and which details are gone before the model starts *(this page's reading)*.

## 🎓 For the newcomer

- **Intuition.** Think of building blocks. With very small blocks, such as single letters, a few kinds are enough to build any text in one alphabet, but each text needs many of them. With large blocks, such as whole words, a text needs fewer, but the box must hold very many kinds, and one day a word turns up for which there is no block. Tokenization looks for blocks of a useful size. *(What is said here about small and large blocks is general background.)*
- **Prerequisites.** A **model** here is a neural network that calculates with numbers. A **vector** is a list of numbers. An **embedding** is a learned vector that stands for something inside the model, on this page mostly for a token; see [embedding-space](embedding-space.md). A **parameter** is a number in the network that is adjusted in training. A **sequence** is an ordered row of tokens. A **language model** is a model that learns from texts to predict tokens, such as the next one or a hidden one; see [language-model](language-model.md). *(These short explanations are general background.)*
- **Analogy** *(this page's own illustration, not an identity)*. A clinical coder turns a discharge letter into codes from a fixed list. The list decides what can be written down. A finding without a code is lost or squeezed into the nearest one, and two different findings under one code can no longer be told apart. A tokenizer for text also rewrites its input with a fixed list. The analogy stops at the meaning. Experts write a coding list, and each code has a meaning. The pieces of a text vocabulary come out of a procedure, and a piece need not mean anything by itself. Text pieces can usually be joined again into the original words, while a diagnosis code does not give back the letter. *(What is said here about codes and text pieces is general background.)*
- **Why it matters** *(this page's reading)*. The limits of a model are counted in tokens. The longest sequence that a model can read is often called its *context size* or *context window*. When a paper says that a model was given 512 or 8192 tokens, you need to know what one token is before you can judge how much of a text or of a patient's history that covers.

## The models at a glance

| Model | What is cut | One token is | Size of the list | Length of the sequence |
|---|---|---|---:|---|
| [BERT](../sources/src-bert-2018.md) | text | a word or part of a word (WordPiece) | 30,000 | up to 512 tokens |
| [GPT-2](../sources/src-gpt-2-2019.md) | text | a piece built from bytes (byte-level BPE) | 50,257 | up to 1024 tokens |
| [RoBERTa](../sources/src-roberta-2019.md) | text | a piece built from bytes (byte-level BPE) | about 50,000 | up to 512 tokens |
| [T5](../sources/src-t5-2019.md) | text | a word or part of a word (SentencePiece) | 32,000 | up to 512 tokens in training |
| [ViT](../sources/src-vit-2020.md) | an image | a square patch, 16×16 pixels in the default model | – | depends on image and patch size |
| [DALL-E](../sources/src-dall-e-2021.md) | a caption and an image | for the caption, a piece of text (BPE); for the image, one entry of the codebook | 16,384 for text; 8192 for images | up to 256 for the caption, 1024 for the image |
| [Sora](../sources/src-sora-2024.md) | a video or an image | a patch in space and time, cut from a compressed version | – | depends on the size and length of the clip |
| [Delphi-2M](../sources/src-delphi-2m-2025.md) | a disease history | a diagnosis, death, or an item such as sex or smoking | 1,256 diagnoses and death, plus a few others | no fixed limit from the design |
| [CLMBR-T-Base](../sources/src-llm-ehr-encoders-2026.md) | a health record | a clinical code | 26,249 | 496 codes |
| [Qwen3-Embedding-8B, as used by Hegselmann et al.](../sources/src-llm-ehr-encoders-2026.md) | a health record written as text | a piece of text | not on the source page | cut off at 8192 tokens |

*The numbers in the last two columns cannot be compared between rows as if they measured one thing. A token is a different unit in different rows: a part of a word, a square of an image, a diagnosis. The choice of columns is this page's reading. A dash means that the page describes no list. CLMBR-T-Base is one of the comparison models in the study by Hegselmann et al. The sections below explain the technical names.*

## Text: between letters and words

### Why parts of words

The GPT-2 paper calls *byte pair encoding* (BPE), a method for finding pieces of words, "a practical middle ground between character and word level language modeling". Two simple schemes stand on either side of this middle *(the next three sentences are general background)*. With one token for each word, the list can only hold the words that someone put on it, so a rare name or a typing error has no entry. With one token for each character, every text becomes a long sequence. The list is short for a single alphabet, but long if it must hold the characters of all scripts.

A **subword** scheme keeps common words or endings as one piece and builds rarer words from several pieces *(general background)*. BERT's scheme is called WordPiece. The paper's own example shows what a cut looks like. Its input figure contains the words "he likes play ##ing": the word "playing" has become two tokens. *(The sign ## marks a piece that continues a word; general background.)*

### How the pieces are found: a small example

The GPT-2 page says that BPE merges pieces, and that GPT-2 does not let it merge across kinds of characters (spaces are an exception). No cited page says how the pairs to join are chosen. *General background:* BPE starts from single characters or bytes. It counts which two neighbouring pieces occur together most often in a collection of texts, joins them into one new piece, and repeats this until the vocabulary has the wanted size.

*This page's own example:* take a collection of only three words, "hepatitis", "nephritis" and "arthritis". The most frequent pair is "t" followed by "i", which occurs four times. It becomes the piece "ti". Now the most frequent pair is "ti" followed by "s", which occurs three times. It becomes "tis". After two steps, "arthritis" is cut into a, r, t, h, r, i and tis. Nobody told the procedure that these words share an ending. It only counted. A piece found in this way may look like a meaningful ending, or it may not.

### Starting from bytes: nothing is unknown

GPT-2 starts from **bytes** instead of characters. *General background:* a computer stores every text as bytes, and a byte has only 256 possible values. GPT-2's base vocabulary is these 256 values. According to the paper, a version built on the characters of the Unicode standard (a common list of the characters of the world's scripts) would need a base vocabulary of over 130,000. After pieces have been joined, GPT-2's vocabulary has 50,257 entries. Because any text can be written in bytes, the model can give a probability to any Unicode string. The paper says that this combines "the empirical benefits of word-level LMs with the generality of byte-level approaches". (LM stands for language model.)

RoBERTa keeps the design of BERT but takes over this way of cutting, with about 50,000 pieces in place of BERT's 30,000. It can encode any input without "unknown" tokens, that is, without a stand-in for something that is not on the list. The gain was in coverage. In early experiments the authors saw only slight differences in results, and on some tasks the new scheme was even "slightly worse". They judged that being able to encode everything was worth it.

A longer list has a price. The change added about 15 million parameters to the smaller model and about 20 million to the larger one. This fits a simple count *(this page's arithmetic)*: 20,000 more entries, each with a vector of 768 or 1,024 numbers, give about 15 or 20 million numbers.

### The list is made for certain texts

T5's vocabulary has 32,000 pieces and was made with a tool called SentencePiece. Its pieces were found in a mixture of English, German, French and Romanian text, with ten parts English to one part of each other language. The reason is practical: T5 also had to translate from English into these three languages, and the vocabulary was fixed.

A vocabulary also holds entries that are not text at all, often called *special tokens*. BERT puts the token `[CLS]` at the start of every sequence and `[SEP]` between two sentences (in BERT, a "sentence" is any continuous stretch of text), and it uses `[MASK]` to hide tokens in pre-training, the first and general stage of training. T5 uses *sentinel* tokens to mark places where text has been removed.

## Images: patches or a codebook

### Patches: cut the picture into squares

An image has no words. [ViT](../sources/src-vit-2020.md) (Vision Transformer) lays a grid over it. Each square, or **patch**, becomes one token. The numbers in the patch are written in one row, and a trained calculation turns this row into the vector that the model reads. The paper says:

> "Image patches are treated the same way as tokens (words) in an NLP application." (ViT, §1; NLP is natural language processing)

For an image of $`H \times W`$ pixels and patches of $`P \times P`$ pixels, the number of patches is

```math
N = HW/P^2.
```

(One extra start token, an idea taken from BERT, is added to them.)

*This page's arithmetic:* an image of 384×384 pixels gives 576 patches of 16×16 pixels, but only 144 patches of 32×32 pixels. Halving the side of the patch makes the sequence four times as long, and a longer sequence costs more computation. The patch size is part of the model's name: ViT-L/16 is the "Large" model with 16×16 patches. The paper also uses 14×14 patches (ViT-H/14) and 32×32 patches (ViT-B/32). An earlier model by other authors cut images into patches of only 2×2 pixels, and this small size limited it to images of low resolution.

There is no list of allowed patches here: the model calculates with the pixel values themselves *(this page's reading)*. But the cut turns a surface into a row. An added, learned *position embedding* marks the place of each patch in this row. Which patches are neighbours in the picture, and what that means, has to be learned almost entirely from data.

### A codebook: a learned list of "visual words"

[DALL-E](../sources/src-dall-e-2021.md) had a different aim. It should write an image the way a language model writes text, by choosing the next token again and again. Working on the pixels directly would take too much memory and would spend the model's capacity on fine detail. So the authors first trained a separate network, a *discrete variational autoencoder*. It turns an image of 256×256 pixels into a grid of 32×32 tokens, that is 1024 tokens. Each token is one of the 8192 entries of a **codebook**, a list of vectors that is itself learned from images. A second part of the same network turns the tokens back into a picture.

After that, this network stays fixed. A large transformer is trained on sequences that begin with the caption, up to 256 text tokens from a vocabulary of 16,384, and continue with the 1024 image tokens. Text and image become one row of tokens.

The gain is a much shorter sequence. The source page gives a 192-fold reduction compared with the raw pixels. This counts three colour values for each pixel *(this page's arithmetic)*. The price is detail. The paper says that things such as "the texture of the cat's fur, the writing on the storefront, and the thin lines in the illustration" are "sometimes lost or distorted", while "the main features of the image are still typically recognizable". It adds:

> "We use a large vocabulary size of 8192 to mitigate the loss of information." (DALL-E, caption of Figure 1)

### Video: patches in space and time

[Sora](../sources/src-sora-2024.md) first compresses a video with a learned network, in space and in time. It then cuts the compressed version into patches that cover a small area over a short time. Each patch is one token. A still image is the case of a single frame, so one model can learn from clips and images of different shapes and lengths. When Sora generates, the arrangement of the patches sets the size of the result. The source page gives no patch size and no number of tokens. The report itself says: “Model and implementation details are not included in this report.”

## Patient records: codes or text

An electronic health record holds dated entries such as diagnoses, drugs and laboratory tests, many of them stored as codes. Two ways of cutting it stand out in the cited pages *(this page's grouping)*. The page [ehr-foundation-model](ehr-foundation-model.md) describes further ones and compares the models that use them.

### One code, one token

[Delphi-2M](../sources/src-delphi-2m-2025.md) reads a person's disease history as a sentence whose words are diagnoses. A token is a diagnosis from the classification ICD-10, at the level of three characters. Only the first record of each diagnosis counts. In the UK Biobank data there were 1,256 different diagnoses, and death has a token of its own. Three choices are of interest to an epidemiologist.

- **Numbers become classes.** Body mass index enters as one of three levels, with the cuts at 22 and 28 kg/m². Smoking and alcohol also have three levels each.
- **Time is not a token.** The age at each entry is given to the model as a continuous number beside the token. For body mass index, smoking and alcohol this is not the recorded age: the authors shifted these times at random, by −20 to +40 years from enrolment. The aim was to break a confounding link with the jump in mortality at recruitment. They note that this "probably also diminishes the true effect of these tokens".
- **Nothing happening is a token too.** Years without a new diagnosis leave no entry. The authors therefore insert "no event" tokens at random times, on average one every five years, so that there are no long gaps in the sequence. In their comparison of model variants, adding these tokens improved the predictions. Even so, such a token does not record that somebody was examined and found healthy *(this page's reading)*.

A fixed list of codes also has fixed limits. An ICD-10 code can be more detailed than its first three characters, but Delphi-2M does not see this detail. For the test in Danish registers, codes that do not occur in UK Biobank were removed. The model CLMBR-T-Base, trained on records from Stanford Medicine, has a list of 26,249 codes. When Hegselmann et al. applied it to UK Biobank, only 7969 of the 50,702 different codes there (16%) could be matched to its list. These covered 25% of the recorded events. The rest was left out, and the matching took about two weeks of work.

### The record as text

[Hegselmann et al.](../sources/src-llm-ehr-encoders-2026.md) avoid the fixed list of codes. They replace each code by its description in plain language and write one entry per line, for example "Hematocrit [Volume Fraction] of Blood (%): 24". Qwen3-Embedding-8B, a language model adapted to give out a vector instead of text, reads this text, with a short instruction in front of it that names the outcome to be predicted, and turns both into one vector, an embedding of the whole record. The same record therefore gives a different vector for each prediction task. A logistic regression, trained on the data of the study, then predicts an outcome from this vector. A code from any system can be used if it has a description in words. The authors tested this in UK Biobank and on EHRSHOT, a benchmark with records from the hospital system on which CLMBR-T-Base was trained.

This way has its own losses and costs. To keep the text short, the authors' standard format lists only the most recent occurrence of each code, and the input is still cut off at 8192 tokens, about 32,000 characters. Earlier values of a repeated laboratory test are therefore not seen by the model. In UK Biobank the text held no values at all. The paper says in one place that they were not available, and in its Methods that the laboratory values were hard to map and harmonise. On EHRSHOT, two types of code were left out because they could not be given a useful description. The authors also tested other choices on EHRSHOT. Keeping the first entry of each code instead of the latest gave clearly worse predictions. For Qwen3-Embedding-8B, a cut at 4096 tokens gave about the same average result as one at 8192. Without the task instruction its average score was 0.740 instead of 0.769, and with a general instruction it was 0.746 (the score is explained below the table). Two other language models did clearly worse at 8192 tokens than at shorter cuts, and there their averages were below that of CLMBR-T-Base.

The text route also needs much more computing time. In this study, encoding all examples of EHRSHOT took Qwen3-Embedding-8B almost 22 hours, and CLMBR-T-Base about 6 minutes.

| Model input | UK Biobank | EHRSHOT |
|---|---:|---:|
| the task instruction and the record as text (Qwen3-Embedding-8B) | 0.751 (0.740–0.761) | 0.769 (0.744–0.794) |
| the record as a sequence of codes (CLMBR-T-Base) | 0.736 (0.726–0.747) | 0.769 (0.746–0.792) |
| counts of the recorded codes and of related broader and narrower codes, by time period; on EHRSHOT also the recorded values, in UK Biobank also age and sex (count model) | 0.708 (0.697–0.719) | 0.777 (0.756–0.799) |

*Average AUROC over the groups of prediction tasks, with the approximate 95% confidence interval, when all training data are used. (General background: AUROC measures how well a score ranks people with the outcome above people without it; 0.5 is chance.) The two columns come from different patients and different tasks, so they cannot be compared with each other. The rows differ in more than the input: the count model uses gradient boosting to make the prediction (general background: a method that adds up many small decision trees), the other two use logistic regression.*

The paper did not test the difference between these averages of the text route and CLMBR-T-Base. It tested each task. In UK Biobank the text route was significantly better than CLMBR-T-Base on 6 of 25 tasks, with no significant differences on the others. On EHRSHOT it was significantly better on 3 of 15 tasks and significantly worse on 2. There the count model had a slightly higher average than both. The original count model of the benchmark, without time periods and recorded values, scored 0.719 (0.691–0.748).

How much of this comes from being able to read more codes? When the text route in UK Biobank was limited to the codes that CLMBR-T-Base can read, its average fell from 0.751 to 0.743, and it was significantly better on two tasks instead of six. The authors attribute the gain to both broader vocabulary coverage (the text route can read codes that CLMBR-T-Base cannot) and slightly better generalization, that is, working better on data from elsewhere. They also say that the two models differ in design, size and training data, so the effect of each is hard to isolate.

## What the cut decides

*The grouping into four points and the general sentences are this page's reading; the examples come from the sections above and from the cited pages.*

1. **The length of the sequence.** Smaller pieces mean more tokens and more computation. Several models in the table have a limit, and what does not fit has to be cut off, left out or read in separate chunks. For one reading test, RoBERTa's authors shortened long passages to stay within 512 tokens. Hegselmann et al. stopped at 8192 tokens because of the computing cost, although Qwen3-Embedding-8B itself can take up to 32,000. For models of the BERT kind they split the record into chunks of 512 tokens.
2. **What cannot be read.** A fixed list of codes has no entry for a new code. Text pieces built from bytes have no such gap.
3. **What is lost.** A codebook can blur fine detail in images. Classes blur numbers. A list of latest entries drops the earlier ones. The model cannot win back later what was removed here.
4. **The size of the model.** Each entry of the vocabulary needs its own numbers inside the network, as the change from BERT to RoBERTa shows.

## Common confusions

- **Size of the list and length of the sequence.** The first is how many different tokens exist, the second is how many tokens one input has. The number 8192 appears on this page in both roles: as the size of DALL-E's codebook, and as the point where Hegselmann et al. cut the text off.
- **Token and word.** A token can be a word, a part of a word, a sign with a special role, a square of an image or a diagnosis. The number of tokens in a text need not be the number of its words.
- **Token and embedding.** The token is the piece, or its place in the list. Its embedding is the vector that the model uses for it. A whole text can have an embedding too, as in the study by Hegselmann et al. In BERT the vector of the token is added to two others, one for the position and one that says whether the token belongs to the first or the second "sentence".
- **Patch and codebook entry.** Both serve as the tokens of an image. A ViT patch enters the model with its pixel values. A DALL-E token only says which of the 8192 entries of the codebook belongs in this place.
- **WordPiece, BPE and SentencePiece.** These are names of methods or tools for finding subword pieces. The papers do not use the names in the same way: the RoBERTa paper calls BERT's vocabulary a character-level BPE, while BERT's authors call it "WordPiece". The RoBERTa page calls the two closely related. The T5 page calls the pieces of its SentencePiece vocabulary "wordpieces". And despite its name, *byte pair encoding* need not start from bytes: only the kind that does is called byte-level.
- **A larger vocabulary is not simply better.** RoBERTa's list is longer than BERT's, and it is also built from bytes. The bytes are the reason why it can encode any text, not the length. The length adds parameters. In the authors' early experiments the change as a whole brought only slight differences in results. Both things changed together, so this does not show what the length alone does *(this page's reading)*. RoBERTa's better results come with several other changes in training, so they cannot be credited to the tokenizer alone.

## Connections

- [src-bert-2018](../sources/src-bert-2018.md) (grounded-in) BERT: The paper is the source for cutting text into words and parts of words from a fixed list, and for special pieces that are not text, such as a sign that separates two sentences.
- [src-dall-e-2021](../sources/src-dall-e-2021.md) (grounded-in) DALL-E: DALL-E learns to represent an image as a grid of pieces chosen from a fixed list. Its transformer learns from caption pieces and image pieces together in a single sequence.
- [src-delphi-2m-2025](../sources/src-delphi-2m-2025.md) (grounded-in) Delphi-2M: Delphi represents a person’s health history as a sequence of diagnosis codes, with each diagnosis placed at the age when it was first recorded.
- [src-gpt-2-2019](../sources/src-gpt-2-2019.md) (grounded-in) GPT-2: GPT-2 builds text pieces from bytes, between individual characters and whole words in size. Starting from bytes lets its tokenizer represent any Unicode text.
- [src-llm-ehr-encoders-2026](../sources/src-llm-ehr-encoders-2026.md) (grounded-in) LLMs as electronic health record encoders: The paper is the source for the other way to read a health record: each medical code is replaced by a description in plain words, so that a general language model can read codes that a fixed list would miss.
- [src-roberta-2019](../sources/src-roberta-2019.md) (grounded-in) RoBERTa: The paper is the source for a later choice of text pieces: they start from bytes instead of characters, so a list of modest size can encode any text without a stand-in for unknown signs.
- [src-sora-2024](../sources/src-sora-2024.md) (grounded-in) Sora: The report is the source for cutting video: the clip is first compressed and then divided into patches that cover a small area over a short time. An image is treated as a video with a single frame.
- [src-t5-2019](../sources/src-t5-2019.md) (grounded-in) T5: T5 builds its vocabulary from English, German, French and Romanian text. Those languages were included to support the translation tasks the model would be trained to do.
- [src-vit-2020](../sources/src-vit-2020.md) (grounded-in) ViT: The paper is the source for cutting an image into pieces: it is divided into small patches, and the model reads the row of patches as if they were the words of a text.
- [ehr-foundation-model](ehr-foundation-model.md) (related) EHR foundation model: A health-record model can read diagnoses and other entries as a sequence of codes. Another approach writes the record in plain text and then splits that text into pieces for a language model.
- [embedding-space](embedding-space.md) (related) Embedding space: Tokenization determines the pieces the model reads. An embedding places each piece at a point in a shared space, using a list of numbers to give its position.
- [language-model](language-model.md) (related) Language model: A language model learns to predict pieces of text, such as the next one or a hidden one. Tokenization comes first and fixes which pieces there are to predict.
- [self-attention](self-attention.md) (related) Self-attention: Self-attention compares the pieces of an input with one another. Tokenization decides what these pieces are and how many there are, and with it how much work the comparison takes.

## Open questions (declared gaps)

- **How do WordPiece and SentencePiece choose their pieces?** The cited pages name these methods but do not explain them.
- **Which vocabulary size or patch size is best?** No cited page answers this in general. The sizes above are choices of single papers.
- **How many tokens does an ordinary text need?** The cited pages mostly give limits and list sizes. For the text records of Hegselmann et al., 8192 tokens are about 32,000 characters, so about four characters for one token *(this page's arithmetic)*. A coded record can be short, above all when only the first record of each diagnosis is kept, as in Delphi-2M. For UK Biobank, the Delphi-2M paper gives 7,426,036 tokens for 502,485 people, about 15 for each person *(this page's arithmetic)*. The page on that paper does not say whether the added "no event" tokens are part of this number.
- **Which vocabulary does Qwen3-Embedding-8B use?** The page on Hegselmann et al. does not say.
- **Are codes or text better for patient records?** The models compared here differ in many ways, not only in how the record is cut.
- **Has the correction changed any number of Hegselmann et al.?** A correction to their paper was published in October 2026. The page on the paper records it but has not read it, so the numbers here are those of the original article.
