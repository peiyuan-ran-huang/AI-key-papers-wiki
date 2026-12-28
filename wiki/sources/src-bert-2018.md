---
title: "BERT: Pre-training of deep bidirectional transformers for language understanding"
type: source
tags: [BERT, MLM, NSP, NLP, transformer, pretraining, bidirectional, fine-tuning, language-model]
created: 2026-06-09
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [devlin2019bert]
citation_key: devlin2019bert
arxiv_id: "1810.04805"
year: 2019
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-understanding
venue: "NAACL-HLT 2019"
key_innovation: "Pre-trains a deep bidirectional Transformer encoder with a masked-language-model objective (plus next-sentence prediction) on unlabeled text, so a single pre-trained model fine-tuned with just one added output layer reaches state-of-the-art on a wide range of NLP tasks — removing the left-to-right constraint of prior fine-tuning models like OpenAI GPT."
lineage: [taylor1953cloze, vaswani2017attention, radford2018gpt]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2019)

*Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova (Google AI Language). Published at NAACL-HLT 2019; preprint arXiv:1810.04805 (v1 submitted 11 October 2018; v2, the version transcribed here, 24 May 2019). Code and pre-trained models released at https://github.com/google-research/bert.*

## TL;DR
BERT (Bidirectional Encoder Representations from Transformers) is a [Transformer](src-transformer-2017.md)-encoder language model that is **pre-trained on unlabeled text** with two self-supervised objectives — a **masked language model** (predict randomly hidden words from both their left and right context) and **next-sentence prediction** — and then **fine-tuned** for a downstream task by adding just one output layer and updating all parameters. Its motivating intuition — which the paper states as an intuition ("Intuitively, it is reasonable to believe…", §3.1), not as a result (for the concatenated models §5.1 repeats it as an argument, without a test) — is that a *deep bidirectional* model (conditioning on both directions at once) is strictly more powerful than the left-to-right pre-training used by OpenAI GPT or the shallow concatenation of independent left-to-right and right-to-left models used by ELMo; the paper's stated core argument (Appendix A.4) is that "the bi-directionality and the two pre-training tasks presented in Section 3.1 account for the majority of the empirical improvements, but we do note that there are several other differences between how BERT and GPT were trained". A single recipe set new state-of-the-art results on **eleven** NLP tasks, including pushing the GLUE score to **80.5%** (a 7.7 percentage-point absolute improvement), MultiNLI accuracy to **86.7%**, SQuAD v1.1 Test F1 to **93.2** (an ensemble of seven systems, first fine-tuned on the additional TriviaQA data; a single system trained in this way reaches 91.8), and SQuAD v2.0 Test F1 to **83.1** (headline values as in the abstract). *(Later history, not a claim of the paper: together with GPT it became a widely followed model for pre-training once and then fine-tuning for each task.)*

## 🎓 For the newcomer

- **Intuition.** Before BERT, language models made for fine-tuning read text in one direction only. OpenAI GPT, for example, read it strictly left-to-right: to represent a word, the model could only use the words *before* it. That is fine for generating the next word, but wasteful when you already have the whole sentence in front of you — for understanding "the bank of the **river**," knowing the word *river* on the right disambiguates *bank*. BERT's key move is to read **both directions at once**. To train a model that looks both ways without letting a word trivially "see itself" through the layers, BERT borrows the **Cloze / fill-in-the-blank** trick: choose 15% of the input tokens (WordPiece subwords), hide most of them, and train the model to predict each chosen token from everything around it (the *masked language model*). A second training task asks whether one piece of text really followed another (*next-sentence prediction*). After this generic pre-training on a huge pile of unlabeled text, adapting BERT to a specific task (sentiment, question answering, entailment, …) needs only a small extra output layer and a short fine-tuning run — "without substantial task-specific architecture modifications", in the abstract's words.

- **Prerequisites**: [the Transformer](src-transformer-2017.md) (BERT *is* its encoder), [attention](../concepts/attention.md), [self-attention](../concepts/self-attention.md), word-embedding, [language-model](../concepts/language-model.md), [fine-tuning](../concepts/fine-tuning.md), [transfer-learning](../concepts/transfer-learning.md), [self-supervised-learning](../concepts/self-supervised-learning.md) (the training signal comes from the text itself, without human labels; the paper calls its two pre-training tasks "unsupervised"), [softmax](../concepts/softmax.md), [tokenization](../concepts/tokenization.md) (WordPiece subword units). Helpful background: what "left-to-right / autoregressive" language modeling is, and why a bidirectional model needs the masking trick to avoid leakage.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Masked language modeling ≈ the prediction step of imputation.* Hiding a word and predicting it from the surrounding words is, **as an analogy**, like imputing a missing covariate from the other observed variables (e.g., MICE). The difference: BERT *deliberately* creates the missingness (it chooses 15% of the positions at random and hides most of them) as a *training signal*, and learns a single shared model that can fill in any position, rather than imputing to complete a dataset. Nor does it draw several completed data sets to carry uncertainty into an estimate, as *multiple* imputation does.
  - *Bidirectional vs left-to-right context ≈ full-conditional vs forward-only imputation.* Conditioning a prediction on **both** left and right context is **analogous to** imputing a value from *all* other variables (the full conditional, as in a Gibbs/MICE step), whereas GPT's left-to-right model conditions only on "earlier" variables — like a forward-only sequential fill-in that never looks ahead. The likeness is loose: BERT hides several words at once and swaps a few for random ones, so it predicts from what is left of the text, not from the true values of all other words.
  - *Pre-train then fine-tune ≈ borrowing strength from a large reference sample.* Learning general language structure on billions of unlabeled words and then adapting to a small labeled task is **analogous to** fitting a model on a large reference cohort to learn stable structure, then recalibrating it on a smaller target sample — the heavy lifting is done once, upstream, and reused. The difference: recalibration usually adjusts one or two coefficients, whereas fine-tuning goes on training all parameters of the model.

- **Why it mattered.** BERT showed that one generically pre-trained bidirectional model could be fine-tuned to set new state-of-the-art results on eleven NLP tasks, "outperforming many task-specific architectures" (§1). In the paper's words, pre-trained representations "reduce the need for many heavily-engineered task-specific architectures" (§1). BERT uses only the **encoder** half of the Transformer (§3). *(So far the paper's own account. What follows is later history, not a claim of the paper.)* Many later language models took over the pattern of pre-training once and then fine-tuning; among the papers in this wiki, [RoBERTa](src-roberta-2019.md) and [T5](src-t5-2019.md), for example, build on BERT directly (full list under `Led to` in `## Lineage`).

## Background
Two strategies existed in 2018 for applying pre-trained language representations to downstream tasks (§1, §2):

- **Feature-based** (e.g., **ELMo**, Peters et al., 2018a): use task-specific architectures that take the pre-trained representations as *additional input features*. ELMo extracts context-sensitive features by concatenating a separately trained left-to-right and a right-to-left LSTM — a *shallow* combination, not a jointly bidirectional model.
- **Fine-tuning** (e.g., the **Generative Pre-trained Transformer / OpenAI GPT**, Radford et al., 2018): introduce minimal task-specific parameters and train on the downstream task by fine-tuning *all* pre-trained parameters.

The paper's stated limitation of the status quo (§1): both pre-training strategies "use unidirectional language models to learn general language representations," and "standard language models are unidirectional, and this limits the choice of architectures that can be used during pre-training." In OpenAI GPT, "every token can only attend to previous tokens in the self-attention layers of the Transformer (Vaswani et al., 2017)." The paper argues this is "sub-optimal for sentence-level tasks, and could be very harmful when applying fine-tuning based approaches to token-level tasks such as question answering, where it is crucial to incorporate context from both directions."

The reason one cannot simply train a deep bidirectional standard LM (§3.1): "bidirectional conditioning would allow each word to indirectly 'see itself', and the model could trivially predict the target word in a multi-layered context." BERT's masked language model is the device that sidesteps this.

The three stated contributions (§1):
1. Demonstrate the importance of **bidirectional** pre-training (BERT uses masked LMs to enable pre-trained deep bidirectional representations — in contrast to Radford et al.'s unidirectional LMs and Peters et al.'s shallow concatenation).
2. Show that pre-trained representations reduce the need for many heavily-engineered task-specific architectures; "BERT is the first fine-tuning based representation model that achieves state-of-the-art performance on a large suite of sentence-level and token-level tasks, outperforming many task-specific architectures."
3. BERT advances the state of the art for **eleven** NLP tasks; code and pre-trained models released.

## Method
BERT has **two steps**: pre-training (on unlabeled data, over the two tasks below) and fine-tuning (initialized from the pre-trained parameters, then *all* parameters fine-tuned on labeled downstream data). A "distinctive feature of BERT is its unified architecture across different tasks" — minimal difference between the pre-trained architecture and the final downstream architecture (§3).

**Model architecture (§3).** A multi-layer **bidirectional Transformer encoder** based on the original implementation of Vaswani et al. (2017) (released in the `tensor2tensor` library); the implementation is "almost identical to the original". Denoting the number of layers (Transformer blocks) as $`L`$, the hidden size as $`H`$, and the number of self-attention heads as $`A`$, the paper primarily reports results on two sizes:

| Model | $`L`$ (layers) | $`H`$ (hidden) | $`A`$ (heads) | Total parameters |
|---|---|---|---|---|
| **BERT_BASE** | 12 | 768 | 12 | 110M |
| **BERT_LARGE** | 24 | 1024 | 16 | 340M |

The feed-forward/filter size is set to $`4H`$ (i.e., 3072 for $`H{=}768`$ and 4096 for $`H{=}1024`$; footnote 3). **BERT_BASE was deliberately sized to match OpenAI GPT** for comparison; the critical difference, the paper says, is that "the BERT Transformer uses bidirectional self-attention, while the GPT Transformer uses constrained self-attention where every token can only attend to context to its left."

**Input/output representations (§3).** To handle both single sentences and sentence *pairs* in one format ("sentence" = any contiguous span of text, not a linguistic sentence):
- **WordPiece** embeddings (Wu et al., 2016) with a **30,000-token vocabulary**.
- The first token of every sequence is a special classification token **`[CLS]`**; its final hidden state $`C \in \mathbb{R}^H`$ is the aggregate sequence representation for classification.
- Sentence pairs are packed into one sequence, separated by a special **`[SEP]`** token and a **learned segment embedding** marking whether each token belongs to sentence A or sentence B.
- For each token, the input representation is the **sum of its token, segment, and position embeddings** (Figure 2). The final hidden vector of the $`i`$-th token is $`T_i \in \mathbb{R}^H`$.

**Pre-training task 1 — Masked LM (MLM) (§3.1).** Mask **15% of all WordPiece tokens** in each sequence at random, then predict them; the final hidden vectors at the masked positions feed an output softmax over the vocabulary, trained with cross-entropy. Unlike classical denoising autoencoders (Vincent et al., 2008), which reconstruct the entire input, BERT predicts **only the masked words** (§3.1). *(This page's remark: the training still damages a text and has the model restore it, so masked language modelling is sometimes called "denoising" in a wider sense.)* To reduce the pre-train/fine-tune mismatch (the `[MASK]` token never appears at fine-tuning), the chosen 15% of positions are not always replaced by `[MASK]`: if the $`i`$-th token is chosen, it is replaced with

- the **`[MASK]`** token **80%** of the time,
- a **random** token **10%** of the time,
- the **unchanged** token **10%** of the time.

(Because random replacement affects only 10% of the 15% = **1.5%** of all tokens, the paper says this "does not seem to harm the model's language understanding capability"; Appendix A.1, with the masking mix ablated in Appendix C.2.)

**Pre-training task 2 — Next Sentence Prediction (NSP) (§3.1).** A binarized task to teach sentence-pair relationships (for QA, NLI, etc.): for each example, **50% of the time B is the actual next sentence** following A (label `IsNext`), and **50% of the time B is a random sentence** from the corpus (label `NotNext`). The `[CLS]` vector $`C`$ is used for this prediction; the final model reaches "97%-98% accuracy on NSP" (footnote 5). The paper calls the task "closely related to representation-learning objectives" of two earlier works (Jernite et al., 2017; Logeswaran and Lee, 2018); the difference it names is that these passed on only sentence embeddings, whereas BERT passes on all its parameters.

**Pre-training data (§3.1).** **BooksCorpus (800M words)** (Zhu et al., 2015) and **English Wikipedia (2,500M words)** — text passages only (lists, tables, headers ignored). The paper stresses using a **document-level** corpus rather than a shuffled sentence-level corpus (e.g., the Billion Word Benchmark) "in order to extract long contiguous sequences." (Appendix A.2 gives the combined size as a 3.3 billion word corpus.)

**Pre-training procedure (Appendix A.2).** Batch size **256 sequences × 512 tokens = 128,000 tokens/batch**, for **1,000,000 steps** (≈ **40 epochs** over the 3.3-billion-word corpus). Adam with learning rate **1e-4**, $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, **L2 weight decay 0.01**, learning-rate **warmup over the first 10,000 steps** then linear decay, **dropout 0.1** on all layers, and a **gelu** activation (Hendrycks & Gimpel, 2016) rather than relu. The training loss is the **sum of the mean MLM likelihood and the mean NSP likelihood**. BERT_BASE was trained on **4 Cloud TPUs (16 TPU chips)** and BERT_LARGE on **16 Cloud TPUs (64 TPU chips)**; each pre-training took **4 days**. To speed up pre-training, 90% of the steps use sequence length 128 and the remaining 10% use length 512 (to learn positional embeddings). (This page's remarks: 256 × 512 is 131,072, so the paper's 128,000 is probably a rounded figure. If the steps with length 128 also used 256 sequences, each held only 32,768 tokens; the paper does not say whether the number of sequences was changed for them.)

**Fine-tuning (§3.2, Appendix A.3).** Fine-tuning is "straightforward", and "Compared to pre-training, fine-tuning is relatively inexpensive" (all paper results replicable "in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model"): plug the task-specific inputs/outputs into BERT and fine-tune *all* parameters end-to-end. The `[CLS]` representation feeds a classification layer (§4.1: $`K`$ labels → new weights $`W \in \mathbb{R}^{K \times H}`$, standard classification loss, printed as $`\log(\text{softmax}(C W^\top))`$; as a quantity to be made small it needs a minus sign, which the paper leaves out); token-level tasks feed each $`T_i`$ into an output layer. Most hyperparameters match pre-training except batch size, learning rate, and epochs; the recommended search ranges (Appendix A.3) are **batch size {16, 32}**, **Adam learning rate {5e-5, 3e-5, 2e-5}**, **epochs {2, 3, 4}**, dropout kept at 0.1. The authors observed that large data sets (e.g., 100k+ labeled training examples) were "far less sensitive to hyperparameter choice than small data sets". (For GLUE specifically, §4.1 reports a batch size of 32, fine-tuning for 3 epochs, and selecting the best learning rate from a slightly wider four-value set **{5e-5, 4e-5, 3e-5, 2e-5}** on the Dev set — the extra 4e-5 is GLUE-specific and not in the Appendix A.3 general list.) For **SQuAD v1.1**, a start vector $`S \in \mathbb{R}^H`$ and end vector $`E \in \mathbb{R}^H`$ are introduced; the probability that token $`i`$ starts the answer span is $`P_i = \dfrac{e^{S \cdot T_i}}{\sum_j e^{S \cdot T_j}}`$ (softmax over paragraph tokens), with the analogous formula for the end; the candidate span score from $`i`$ to $`j`$ is $`S\!\cdot\!T_i + E\!\cdot\!T_j`$, maximized over $`j \ge i`$.

## Results
BERT was evaluated by fine-tuning on **11 NLP tasks** (§4). Headline numbers from the abstract: GLUE score **80.5%** (7.7 point absolute improvement), MultiNLI accuracy **86.7%** (4.6 absolute), SQuAD v1.1 Test F1 **93.2** (1.5 point; ensemble with TriviaQA data), SQuAD v2.0 Test F1 **83.1** (5.1 point). The numbers in the tables below are those of the paper's tables.

**GLUE (§4.1; Table 1, Test results from the evaluation server).** Number below each task = training-set size; "Average" excludes the problematic WNLI set; F1 for QQP/MRPC, Spearman for STS-B, accuracy otherwise. The comparison set is scoped by the caption: "We exclude entries that use BERT as one of their components." The paper's fine-tuning results all come from fine-tuning for a single task; the authors note that fine-tuning on several tasks at once could potentially do better still (footnote 14).

| System | MNLI-(m/mm) | QQP | QNLI | SST-2 | CoLA | STS-B | MRPC | RTE | Average |
|---|---|---|---|---|---|---|---|---|---|
| (train size) | 392k | 363k | 108k | 67k | 8.5k | 5.7k | 3.5k | 2.5k | – |
| Pre-OpenAI SOTA | 80.6/80.1 | 66.1 | 82.3 | 93.2 | 35.0 | 81.0 | 86.0 | 61.7 | 74.0 |
| BiLSTM+ELMo+Attn | 76.4/76.1 | 64.8 | 79.8 | 90.4 | 36.0 | 73.3 | 84.9 | 56.8 | 71.0 |
| OpenAI GPT | 82.1/81.4 | 70.3 | 87.4 | 91.3 | 45.4 | 80.0 | 82.3 | 56.0 | 75.1 |
| BERT_BASE | 84.6/83.4 | 71.2 | 90.5 | 93.5 | 52.1 | 85.8 | 88.9 | 66.4 | 79.6 |
| BERT_LARGE | **86.7/85.9** | **72.1** | **92.7** | **94.9** | **60.5** | **86.5** | **89.3** | **70.1** | **82.1** |

BERT_BASE and BERT_LARGE "outperform all systems on all tasks by a substantial margin, obtaining 4.5% and 7.0% respective average accuracy improvement over the prior state of the art." On MNLI, BERT obtains a 4.6% absolute improvement. On the official GLUE leaderboard, BERT_LARGE scores **80.5** vs OpenAI GPT's **72.8** (as of writing); this score differs from the 82.1 in the table because the table's average leaves out the WNLI set. The paper says that the GLUE webpage notes issues with how this set was constructed, and that every trained system submitted to GLUE had done worse on it than the 65.1 accuracy of always predicting the majority class; for this set the authors' own GLUE submission always predicted the majority class (Appendix B.1). BERT_LARGE significantly outperforms BERT_BASE across all tasks, "especially those with very little training data." The authors also note a stated limitation: "for BERT_LARGE we found that fine-tuning was sometimes unstable on small datasets, so we ran several random restarts and selected the best model on the Dev set" (§4.1) — so the BERT_LARGE numbers on the smaller GLUE tasks reflect a best-of-several-restarts selection rather than single-run results. The paper does not say which GLUE tasks these "small datasets" are.

**SQuAD v1.1 (§4.2; Table 2).** 100k crowd-sourced QA pairs; predict the answer span. Selected rows (EM / F1); the leaderboard rows sit under the paper's heading "Top Leaderboard Systems (Dec 10th, 2018)", and for QANet the paper notes that "the system has improved substantially after publication" (footnote 11):

| System | Dev EM | Dev F1 | Test EM | Test F1 |
|---|---|---|---|---|
| Human | – | – | 82.3 | 91.2 |
| #1 Ensemble – nlnet | – | – | 86.0 | 91.7 |
| #2 Ensemble – QANet | – | – | 84.5 | 90.5 |
| BERT_BASE (Single) | 80.8 | 88.5 | – | – |
| BERT_LARGE (Single) | 84.1 | 90.9 | – | – |
| BERT_LARGE (Ensemble) | 85.8 | 91.8 | – | – |
| BERT_LARGE (Sgl.+TriviaQA) | **84.2** | **91.1** | **85.1** | **91.8** |
| BERT_LARGE (Ens.+TriviaQA) | **86.2** | **92.2** | **87.4** | **93.2** |

The best system outperforms the top system on that Dec 10th, 2018 leaderboard by **+1.5 F1 (ensemble)** and **+1.3 F1 (single)**; the single BERT model beats the top *ensemble* **in terms of F1 score** (the source's own qualifier — single BERT's Test F1 91.8 edges the top ensemble's 91.7, but its Test EM 85.1 does *not* beat the ensemble's 86.0). Without the TriviaQA fine-tuning data, "we only lose 0.1-0.4 F1, still outperforming all existing systems by a wide margin." (That data consists of TriviaQA-Wiki paragraphs, formed of the first 400 tokens in documents, that contain at least one of the provided possible answers; footnote 12.) (The ensemble is 7× systems with different pre-training checkpoints and fine-tuning seeds.)

**SQuAD v2.0 (§4.3; Table 3).** Extends SQuAD 1.1 to allow *no-answer* (a `[CLS]`-anchored null span; predict non-null only when its score beats $`s_{\text{null}} + \tau`$ for a dev-tuned threshold $`\tau`$). Fine-tuned 2 epochs, lr 5e-5, batch 48, no TriviaQA. Selected rows: the first two sit under the paper's heading "Top Leaderboard Systems (Dec 10th, 2018)", SLQA+ under "Published"; the paper's rows for nlnet (77.1 Test F1) and unet (74.9) are left out here.

| System | Dev EM | Dev F1 | Test EM | Test F1 |
|---|---|---|---|---|
| Human | 86.3 | 89.0 | 86.9 | 89.5 |
| #1 Single – MIR-MRC (F-Net) | – | – | 74.8 | 78.0 |
| SLQA+ (Single) | – | – | 71.4 | 74.4 |
| BERT_LARGE (Single) | 78.7 | 81.9 | 80.0 | 83.1 |

"+5.1 F1 improvement over the previous best system" — where, as for Table 3 itself, the comparison is made "excluding systems that use BERT as one of their components" (§4.3).

**SWAG (§4.4; Table 4).** 113k grounded commonsense sentence-pair completion examples (Zellers et al., 2018); choose the most plausible continuation among four. Fine-tuned 3 epochs, lr 2e-5, batch 16. The table gives accuracies in %; human performance "is measured with 100 samples, as reported in the SWAG paper" (caption of Table 4).

| System | Dev | Test |
|---|---|---|
| ESIM+GloVe | 51.9 | 52.7 |
| ESIM+ELMo | 59.1 | 59.2 |
| OpenAI GPT | – | 78.0 |
| BERT_BASE | 81.6 | – |
| BERT_LARGE | **86.6** | **86.3** |
| Human (expert) | – | 85.0 |
| Human (5 annotations) | – | 88.0 |

BERT_LARGE outperforms the authors' baseline ESIM+ELMo by **+27.1%** and OpenAI GPT by **8.3%**.

**Ablation — effect of pre-training tasks (§5.1; Table 5, BERT_BASE architecture, Dev set).**

| | MNLI-m (Acc) | QNLI (Acc) | MRPC (Acc) | SST-2 (Acc) | SQuAD (F1) |
|---|---|---|---|---|---|
| BERT_BASE | 84.4 | 88.4 | 86.7 | 92.7 | 88.5 |
| No NSP | 83.9 | 84.9 | 86.5 | 92.6 | 87.9 |
| LTR & No NSP | 82.1 | 84.3 | 77.5 | 92.1 | 77.8 |
| + BiLSTM | 82.1 | 84.1 | 75.7 | 91.6 | 84.9 |

The paper reports that "removing NSP hurts performance significantly on QNLI, MNLI, and SQuAD 1.1" (§5.1, Table 5). The left-to-right ("LTR & No NSP") model — "directly comparable to OpenAI GPT, but using our larger training dataset, our input representation, and our fine-tuning scheme" — "performs worse than the MLM model on all tasks, with large drops on MRPC and SQuAD." It was limited to the left context in fine-tuning too, because lifting that limit "introduced a pre-train/fine-tune mismatch that degraded downstream performance". For a randomly initialized BiLSTM added on top of the LTR model: "This does significantly improve results on SQuAD, but the results are still far worse than those of the pre-trained bidirectional models. The BiLSTM hurts performance on the GLUE tasks."

**Ablation — effect of model size (§5.2; Table 6, average Dev accuracy from 5 random restarts).**

| #L | #H | #A | LM (ppl) | MNLI-m | MRPC | SST-2 |
|---|---|---|---|---|---|---|
| 3 | 768 | 12 | 5.84 | 77.9 | 79.8 | 88.4 |
| 6 | 768 | 3 | 5.24 | 80.6 | 82.2 | 90.7 |
| 6 | 768 | 12 | 4.68 | 81.9 | 84.8 | 91.3 |
| 12 | 768 | 12 | 3.99 | 84.4 | 86.7 | 92.9 |
| 12 | 1024 | 16 | 3.54 | 85.7 | 86.9 | 93.3 |
| 24 | 1024 | 16 | 3.23 | 86.6 | 87.8 | 93.7 |

"Larger models lead to a strict accuracy improvement across all four datasets, even for MRPC which only has 3,600 labeled training examples, and is substantially different from the pre-training tasks." *(Quoted as printed. Table 6 has three task columns plus a column of held-out masked-LM perplexity, which may be what the sentence counts as a fourth dataset; Table 1 gives MRPC's training set as 3.5k, against the 3,600 here.)* *(SST-2 for BERT_BASE is 92.9 in Table 6 and 92.7 in Table 5, while MNLI and MRPC agree; the Table 6 values are averages of 5 fine-tuning runs, and the paper does not comment on the difference.)* The authors believe this is "the first work to demonstrate convincingly that scaling to extreme model sizes also leads to large improvements on very small scale tasks, provided that the model has been sufficiently pre-trained." (For reference, the largest Transformer in Vaswani et al. (2017) is L=6, H=1024, A=16 with 100M encoder parameters, and the largest the authors found in the literature has 235M (Al-Rfou et al., 2018); BERT_BASE has 110M and BERT_LARGE 340M.)

**Ablation — feature-based approach / NER (§5.3; Table 7, CoNLL-2003 NER, averaged over 5 random restarts).**

| System | Dev F1 | Test F1 |
|---|---|---|
| ELMo (Peters et al., 2018a) | 95.7 | 92.2 |
| CVT (Clark et al., 2018) | – | 92.6 |
| CSE (Akbik et al., 2018) | – | **93.1** |
| *Fine-tuning approach* | | |
| BERT_LARGE | 96.6 | 92.8 |
| BERT_BASE | 96.4 | 92.4 |
| *Feature-based approach (BERT_BASE)* | | |
| Embeddings | 91.0 | – |
| Second-to-Last Hidden | 95.6 | – |
| Last Hidden | 94.9 | – |
| Weighted Sum Last Four Hidden | 95.9 | – |
| Concat Last Four Hidden | 96.1 | – |
| Weighted Sum All 12 Layers | 95.5 | – |

In the feature-based rows BERT's own parameters stay fixed; the activations of one or more of its layers are the input of a newly trained two-layer BiLSTM, followed by a classification layer. The paper names two advantages of this route: "not all tasks can be easily represented by a Transformer encoder architecture", so that some need a task-specific architecture on top; and an expensive representation of the training data can be computed once, after which many experiments can be run with cheaper models on top of it. For NER the input uses a case-preserving WordPiece model and the maximal document context that the data provide. The best feature-based variant — concatenating the top four hidden layers — is "only 0.3 F1 behind fine-tuning the entire model," demonstrating BERT is effective for both fine-tuning *and* feature-based use.

**Other appendix ablations.** *Effect of training steps (Appendix C.1, Figure 5):* BERT_BASE "achieves almost 1.0% additional accuracy on MNLI when trained on 1M steps compared to 500k steps"; MLM converges slightly slower than left-to-right but "begins to outperform the LTR model almost immediately." *Masking strategy (Appendix C.2, Table 8):* fine-tuning is "surprisingly robust to different masking strategies," but using only the `[MASK]` strategy (100/0/0) is problematic for the feature-based approach **to NER** (the only task the feature-based ablation was run on), and using only random replacement performs much worse than BERT's 80/10/10 mix.

## Figures
> The images of the paper's five figures were taken from its PDF; each caption names its source. Tables 1 to 7 are given under `## Results`, Tables 2 and 3 with selected rows; Table 8 (Appendix C.2, six masking strategies) is only summarised there.

- **Figure 1 — Overall pre-training and fine-tuning procedures for BERT.** "Apart from output layers, the same architectures are used in both pre-training and fine-tuning. The same pre-trained model parameters are used to initialize models for different down-stream tasks. During fine-tuning, all parameters are fine-tuned. [CLS] is a special symbol added in front of every input example, and [SEP] is a special separator token (e.g. separating questions/answers)."
  ![Figure 1 — BERT pre-training (MLM + NSP on a masked sentence pair) and fine-tuning (per-task) share one architecture](../figures/src-bert-2018/fig-01-page-3.png)
  *Source: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — BERT input representation.** "The input embeddings are the sum of the token embeddings, the segmentation embeddings and the position embeddings."
  ![Figure 2 — token + segment (E_A/E_B) + position embeddings summed for the sequence "[CLS] my dog is cute [SEP] he likes play ##ing [SEP]"](../figures/src-bert-2018/fig-02-page-5.png)
  *Source: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — Differences in pre-training model architectures.** "BERT uses a bidirectional Transformer. OpenAI GPT uses a left-to-right Transformer. ELMo uses the concatenation of independently trained left-to-right and right-to-left LSTMs… Among the three, only BERT representations are jointly conditioned on both left and right context in all layers."
  ![Figure 3 — BERT (bidirectional Trm) vs OpenAI GPT (left-to-right Trm) vs ELMo (separate LSTMs)](../figures/src-bert-2018/fig-03-page-13.png)
  *Source: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — Illustrations of Fine-tuning BERT on Different Tasks.** The four task families: (a) sentence-pair classification (MNLI, QQP, …), (b) single-sentence classification (SST-2, CoLA), (c) question answering (SQuAD v1.1), (d) single-sentence tagging (CoNLL-2003 NER).
  ![Figure 4 — four fine-tuning configurations attaching different output heads to the same BERT](../figures/src-bert-2018/fig-04-page-15.png)
  *Source: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 5 — Ablation over number of training steps.** "This shows the MNLI accuracy after fine-tuning, starting from model parameters that have been pre-trained for k steps." The paper's own reading of this ablation is that the MLM model "does converge slightly slower than the LTR model" but that "in terms of absolute accuracy the MLM model begins to outperform the LTR model almost immediately" (C.1). The paper does not say whether accuracy has plateaued by the largest plotted step count; its only statement about the late range is the 1M-vs-500k comparison quoted under `## Results`.
  ![Figure 5 — MNLI Dev accuracy vs pre-training steps for BERT_BASE, Masked LM against Left-to-Right](../figures/src-bert-2018/fig-05-page-16.png)
  *Source: Devlin et al. (2019), "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Deep bidirectional pre-training via a masked language model.** Earlier fine-tuning models (OpenAI GPT) were constrained to left-to-right language modeling because a standard LM cannot condition on both directions without letting each token "see itself." BERT removes that constraint with the **MLM** objective (predict randomly masked tokens from both-sided context), giving a *jointly* bidirectional encoder — deeper than ELMo's shallow concatenation of two independent unidirectional models. The supporting pieces are the 80/10/10 masking mix (to bridge the pre-train/fine-tune `[MASK]` gap), the **next-sentence-prediction** auxiliary task (for sentence-pair understanding), and a **unified fine-tuning interface** where one pre-trained model plus a single output layer handles sentence- and token-level tasks alike.

## Lineage

**Grew out of**

- Taylor, 1953, Cloze procedure (`taylor1953cloze`; idea; no page here). For: BERT, a language representation model. Kept: words are hidden from a text and have to be filled in from the context. Changed: a readability test for people becomes a training objective for a network, with a fixed share of random tokens masked, replaced or kept. “BERT alleviates the previously mentioned unidirectionality constraint by using a 'masked language model' (MLM) pre-training objective, inspired by the Cloze task (Taylor, 1953).” (PDF p. 1)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: BERT, a language representation model. Kept: the encoder of the Transformer, almost identical to the original. Changed: only the encoder is kept; it is pre-trained on unlabelled text and gets segment embeddings and special tokens. “BERT’s model architecture is a multi-layer bidirectional Transformer encoder based on the original implementation described in Vaswani et al. (2017)” (PDF p. 3)
- [GPT-1](src-gpt-1-2018.md) (`radford2018gpt`; method). For: BERT, a language representation model. Kept: pre-training a Transformer on unlabelled text, then fine-tuning all its parameters with a minimal output layer; nearly the same architecture. Changed: attention to the left context only is replaced by attention to both sides, and the left-to-right language model by two new pre-training tasks. “many of the design decisions in BERT were intentionally made to make it as close to GPT as possible so that the two methods could be minimally compared.” (PDF p. 14)

**Line of research**

- Pre-training an encoder (a network that turns text into numbers) on unlabelled text, then fine-tuning it (training it further) on labelled examples of a task: Dai and Le 2015, Howard and Ruder 2018, Radford 2018 (the last, OpenAI GPT, is also named on its own).

**Source not named**

- next sentence prediction, the second pre-training task: only related objectives are named, no source.

**Led to**

- [RoBERTa](src-roberta-2019.md) (method)
- [Sentence-BERT](src-sentence-bert-2019.md) (method and weights)
- [T5](src-t5-2019.md) (method)
- [AlphaFold 2](src-alphafold2-2021.md) (method)
- [MAE](src-mae-2021.md) (idea)
- [BLIP](src-blip-2022.md) (method and weights)
- [ESMFold](src-esmfold-2023.md) (method)
- [E5](src-e5-2022.md) (weights)
- [Geneformer](src-geneformer-2023.md) (method)
- [MoChiAgent](src-mochiagent-2026.md) (method)

## Connections

- [src-gpt-1-2018](src-gpt-1-2018.md) (builds-on) GPT-1: Like GPT, BERT first trains on unlabelled text and then adapts to specific tasks. BERT changes the initial training tasks and lets words draw on context from both sides, whereas GPT uses context to the left.
- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: BERT takes over the encoder of the Transformer almost unchanged. New is the training: the network first learns from unlabelled text, among other things by filling in hidden words, and is then adapted to many language tasks.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: BERT uses Adam to adjust the model during training.
- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: BERT's authors put layers of LSTM units that read the text in both directions on top of their own network in two side experiments: one with a weaker variant, one in which BERT's outputs serve as input to the LSTM layers.
- word-embedding (contrasts-with) Word embedding: Early work carried over only ready-made word vectors from unlabelled text to a new task. BERT carries over all parameters of a deep network, and its vector for a word depends on the words around it.
- masked-language-model (introduces) Masked language model: The paper presents and names this training task: some words of a text are hidden at random, and the model has to predict them from the words on both sides. It says that the older Cloze task inspired it.
- next-sentence-prediction (introduces) Next sentence prediction: This is the second pre-training task of BERT: the model sees two pieces of text and decides whether the second one really followed the first. The paper adds it to teach the model how sentences relate to each other.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: BERT is an encoder, as its name says: it turns text into representations and draws on context in both directions. The paper distinguishes this from a version called a decoder, which uses only the context to the left and can generate text.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: BERT is made to be fine-tuned: after the first training on plain text, a single output layer is added, and all parameters are trained further on labelled examples of the task in question.
- [language-model](../concepts/language-model.md) (applies) Language model: BERT is trained as a masked language model: some pieces of the text are hidden, and the model predicts them from their context. Unlike a left-to-right language model, it can combine the context on both sides.
- [self-attention](../concepts/self-attention.md) (applies) Self-attention: BERT reads a text with self-attention. Each token can attend to the words on both sides of it, whereas in GPT, the model that the paper compares itself with most closely, it can attend only to its left.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: BERT first learns from text without labels. Some pieces of the text are hidden at random and the model has to predict them, so the text itself supplies the answers.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: BERT learns once from unlabelled text, and the same trained model is then the starting point for many different language tasks. The paper places its contribution in this line of work, transfer learning with language models.
- [attention](../concepts/attention.md) (related) Attention: Models for pairs of texts often encode each text by itself and then connect the two by attention. BERT puts both texts into one sequence, so that its self-attention does both steps at once.
- [tokenization](../concepts/tokenization.md) (related) Tokenization: BERT reads text as tokens, pieces from a fixed vocabulary, made with an existing method called WordPiece. These pieces are also what is hidden at random during training.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-alphafold2-2021](src-alphafold2-2021.md) (led-to) AlphaFold 2: A later paper whose core contribution grew out of this one.
- [src-blip-2022](src-blip-2022.md) (led-to) BLIP: A later paper whose core contribution grew out of this one.
- [src-e5-2022](src-e5-2022.md) (led-to) E5: A later paper whose core contribution grew out of this one.
- [src-esmfold-2023](src-esmfold-2023.md) (led-to) ESMFold: A later paper whose core contribution grew out of this one.
- [src-geneformer-2023](src-geneformer-2023.md) (led-to) Geneformer: A later paper whose core contribution grew out of this one.
- [src-mae-2021](src-mae-2021.md) (led-to) MAE: A later paper whose core contribution grew out of this one.
- [src-mochiagent-2026](src-mochiagent-2026.md) (led-to) MoChiAgent: A later paper whose core contribution grew out of this one.
- [src-roberta-2019](src-roberta-2019.md) (led-to) RoBERTa: A later paper whose core contribution grew out of this one.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (led-to) Sentence-BERT: A later paper whose core contribution grew out of this one.
- [src-t5-2019](src-t5-2019.md) (led-to) T5: A later paper whose core contribution grew out of this one.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (later-work) AI proteomics: A later review that describes this work.
- [src-c-pack-2023](src-c-pack-2023.md) (later-work) C-Pack: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that sets itself beside this work.
- [src-computable-patient-journeys-2026](src-computable-patient-journeys-2026.md) (later-work) Computable patient journeys: A later paper that sets itself beside this work.
- [src-deit-2020](src-deit-2020.md) (later-work) DeiT: A later paper that takes something from this work into its own.
- [src-detr-2020](src-detr-2020.md) (later-work) DETR: A later paper that takes something from this work into its own.
- [src-dino-2021](src-dino-2021.md) (later-work) DINO: A later paper that takes something from this work into its own.
- [src-ehrformer-lifeclock-2025](src-ehrformer-lifeclock-2025.md) (later-work) LifeClock: A later paper that takes something from this work into its own.
- [src-embeddinggemma-2-2026](src-embeddinggemma-2-2026.md) (later-work) EmbeddingGemma 2: A later paper that sets itself beside this work.
- [src-evo2-2026](src-evo2-2026.md) (later-work) Evo 2: A later paper that sets itself beside this work.
- [src-flamingo-2022](src-flamingo-2022.md) (later-work) Flamingo: A later paper that takes something from this work into its own.
- [src-flashattention-2022](src-flashattention-2022.md) (later-work) FlashAttention: A later paper that takes something from this work into its own.
- [src-gpt-2-2019](src-gpt-2-2019.md) (later-work) GPT-2: A later paper that sets itself beside this work.
- [src-gpt-3-2020](src-gpt-3-2020.md) (later-work) GPT-3: A later paper that sets itself beside this work.
- [src-healthflux-2026](src-healthflux-2026.md) (later-work) HealthFlux: A later paper that takes something from this work into its own.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that sets itself beside this work.
- [src-llm-ehr-encoders-2026](src-llm-ehr-encoders-2026.md) (later-work) LLMs as electronic health record encoders: A later paper that sets itself beside this work.
- [src-llm-kg-completion-2023](src-llm-kg-completion-2023.md) (later-work) LLMs for knowledge graph completion: A later paper that sets itself beside this work.
- [src-llm-kg-mental-health-2025](src-llm-kg-mental-health-2025.md) (later-work) LLM-built knowledge graph for mental health: A later paper that takes something from this work into its own.
- [src-logos-2026](src-logos-2026.md) (later-work) LOGOS: A later paper that mentions this work.
- [src-lora-2021](src-lora-2021.md) (later-work) LoRA: A later paper that mentions this work.
- [src-massnet-2026](src-massnet-2026.md) (later-work) MassNet: A later paper that takes something from this work into its own.
- [src-metagpt-2023](src-metagpt-2023.md) (later-work) MetaGPT: A later paper that sets itself beside this work.
- [src-moco-2019](src-moco-2019.md) (later-work) MoCo: A later paper that mentions this work.
- [src-mteb-2022](src-mteb-2022.md) (later-work) MTEB: A later paper that studies or tests this work.
- [src-oncoformer-2026](src-oncoformer-2026.md) (later-work) Oncoformer: A later paper that takes something from this work into its own.
- [src-platonic-representation-jepa-2026](src-platonic-representation-jepa-2026.md) (later-work) Platonic Representation Hypothesis with JEPAs: A later paper that takes something from this work into its own.
- [src-programmable-protein-design-2026](src-programmable-protein-design-2026.md) (later-work) Programmable design of functional proteins: A later paper that takes something from this work into its own.
- [src-pubmind-2026](src-pubmind-2026.md) (later-work) PubMind: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that takes something from this work into its own.
- [src-rag-2020](src-rag-2020.md) (later-work) RAG: A later paper that takes something from this work into its own.
- [src-s1-omni-2026](src-s1-omni-2026.md) (later-work) S1-Omni: A later paper that sets itself beside this work.
- [src-scgpt-2024](src-scgpt-2024.md) (later-work) scGPT: A later paper that takes something from this work into its own.
- [src-self-consistency-2022](src-self-consistency-2022.md) (later-work) Self-consistency: A later paper that sets itself beside this work.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (later-work) Latent diffusion (Stable Diffusion): A later paper that takes something from this work into its own.
- [src-uce-2026](src-uce-2026.md) (later-work) UCE: A later paper that takes something from this work into its own.
- [src-vit-2020](src-vit-2020.md) (later-work) ViT: A later paper that takes something from this work into its own.
- [src-xunzi-2026](src-xunzi-2026.md) (later-work) XunZi: A later paper that takes something from this work into its own.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that takes something from this work into its own.

## Common confusions
- **BERT vs GPT.** Both are built from Transformer blocks and both pre-train then fine-tune, but BERT uses only the **encoder** and is **bidirectional** (trained with MLM, good for *understanding* — classification, tagging, QA span extraction); GPT uses the version that sees only the left context, which is often called the Transformer **decoder** (footnote 4), and is **left-to-right / autoregressive** (it can be used for *generation*). *Architecturally* the paper calls BERT_BASE and GPT "nearly identical" apart from this masking of the attention (§4.1); paradigmatically both sit inside one fine-tuning transfer-learning line, which §1 exemplifies by GPT and which BERT says it improves (“the fine-tuning based approaches”); the paper notes "many of the design decisions in BERT were intentionally made to make it as close to GPT as possible so that the two methods could be minimally compared" (§A.4), while noting "several other differences between how BERT and GPT were trained", whose effect the §5.1 ablations are run to isolate.
- **"Bidirectional" ≠ ELMo's two unidirectional models.** ELMo concatenates a separately trained left-to-right and right-to-left LSTM — a *shallow* combination. BERT is **jointly** bidirectional in every layer; of the three architectures in its Figure 3 (BERT, OpenAI GPT and ELMo), the paper is explicit that "only BERT representations are jointly conditioned on both left and right context in all layers."
- **MLM vs a standard (autoregressive) language model.** A standard LM predicts the next token from previous tokens (every position, left-to-right). MLM predicts only the 15% masked positions, using both-sided context — which is why it "does converge marginally slower than a left-to-right model" but enables bidirectionality.
- **The masking mix (80/10/10).** Of the 15% of positions chosen for prediction, 80% become `[MASK]`, 10% a random token, 10% unchanged — *not* "15% always replaced by `[MASK]`." The mix is meant to reduce the mismatch between pre-training and fine-tuning (Appendix C.2). Since the model cannot tell which words it will be asked about or which were replaced by random words, it has to keep a representation of every token in its context (Appendix A.1). *(This page's remark:)* the word "masked" has a second meaning in this field: in GPT, masked attention hides the words to the right from the model, while in BERT single words of the input are hidden.
- **`[CLS]` is not a meaningful sentence embedding without fine-tuning** (footnote 6): it is trained via NSP, so off-the-shelf it is not a general-purpose sentence vector. [Sentence-BERT](src-sentence-bert-2019.md) measures this in the cosine-similarity setting, finding the off-the-shelf `[CLS]` output worse than averaged GloVe embeddings on its semantic-similarity benchmarks; on its SentEval transfer tasks, where a logistic-regression classifier is trained on top, the same vector scores above GloVe on average.
- **BERT_BASE vs BERT_LARGE.** Two sizes (110M vs 340M params); BERT_BASE was sized to match OpenAI GPT "for comparison purposes" (§3; §A.4 notes that other training differences remain), not because it is the "main" model.

## Glossary terms
- **BERT** — Bidirectional Encoder Representations from Transformers; a pre-trained Transformer *encoder*.
- **Masked language model (MLM)** — pre-training objective that predicts randomly masked tokens from both-sided context; mask rate 15% with an 80/10/10 `[MASK]`/random/unchanged mix.
- **Next-sentence prediction (NSP)** — binary pre-training task: is sentence B the actual next sentence after A (`IsNext`) or random (`NotNext`)? 50/50 split.
- **`[CLS]` / `[SEP]`** — special tokens: `[CLS]` (sequence-initial, whose final state is the aggregate representation) and `[SEP]` (separates the two segments).
- **WordPiece** — subword tokenization (30,000-token vocabulary) used by BERT.
- **Segment embedding** — learned embedding marking whether a token is in sentence A or B, added to token + position embeddings.
- **Cloze task** — the fill-in-the-blank task (Taylor, 1953) that inspired MLM.
- **$`L`$ / $`H`$ / $`A`$** — number of Transformer layers / hidden size / number of self-attention heads (BASE: 12/768/12; LARGE: 24/1024/16).
- **GLUE** — General Language Understanding Evaluation, a collection of language-understanding tasks; its score is one of the paper's headline results.
- **Entailment / MultiNLI (MNLI)** — deciding whether one sentence follows from another, contradicts it, or neither; MultiNLI is a large test of this.
- **SQuAD** — a question-answering test in which the answer is a span (a run of consecutive words) in a given passage; version 2.0 also has questions without an answer in the passage.
- **gelu** — Gaussian Error Linear Unit activation used in BERT (vs relu).

## Quotes
> Unlike recent language representation models (Peters et al., 2018a; Radford et al., 2018), BERT is designed to pre-train deep bidirectional representations from unlabeled text by jointly conditioning on both left and right context in all layers. *(Abstract, p.1)*

> Intuitively, it is reasonable to believe that a deep bidirectional model is strictly more powerful than either a left-to-right model or the shallow concatenation of a left-to-right and a right-to-left model. *(§3.1 Task #1: Masked LM, p.4)*

> In order to train a deep bidirectional representation, we simply mask some percentage of the input tokens at random, and then predict those masked tokens. *(§3.1, p.4)*

> BERT advances the state of the art for eleven NLP tasks. *(§1 Introduction, p.2)*

## Open Questions
- The paper trains with **NSP** and argues that it is important; later work (RoBERTa) reports that NSP can be *dropped* without loss. In its own Table 5 ablation the paper reports that removing NSP "hurts performance significantly on QNLI, MNLI, and SQuAD 1.1" — how load-bearing is NSP really? (Revisit against [RoBERTa](src-roberta-2019.md).)
- The 80/10/10 masking mix is justified intuitively (reduce pre-train/fine-tune mismatch); Table 8 shows fine-tuning is "surprisingly robust" to the exact split — how much does the precise mix actually matter?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-09 — `lineage:` reciprocal backfill: added `radford2018gpt` (now `lineage: [vaswani2017attention, radford2018gpt]`) once [GPT-1](src-gpt-1-2018.md) was ingested (`status: ai-verified`) and its author-based `citation_key` verified, mirroring the existing `[[src-gpt-1-2018|builds-on]]` body link and matching GPT-1's reciprocal `led-to` assertion. `## Lineage` prose reconciled (the paradigm-level builds-on edge now sits in `lineage:`; the architectural/directional contrast stays typed `contrasts-with` in `## Connections`); the now-resolved "pending backfill" Open Question removed. Status stays `ai-verified`, `last_updated` 2026-06-09 (== `audited_on`): no new factual claim — this synthesises two already-Gate-1-verified relations (builds-on-paradigm + contrasts-architecturally) — so no re-audit; the four AI-audit fields are preserved.
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-bert-2018-reverify.md`). All numbers (Tables 1–7 cell-by-cell), figures, and metadata re-verified clean. 5 fidelity fixes applied, each verified against PDF/extract: (1) §4.2 SQuAD — restored the source's load-bearing "in terms of F1 score" qualifier on the single-beats-ensemble claim (single BERT wins F1 91.8 vs 91.7 but loses EM 85.1 vs 86.0; §4.2 "outperforms the top ensemble system in terms of F1 score"); (2) Common confusions BERT-vs-GPT — replaced the self-contradictory "siblings, not ancestor/descendant" (the page's own `lineage:` + `## Lineage` record GPT-1 as a paradigm ancestor) with the architectural-sibling / paradigm-ancestor distinction, citing §A.4 "as close to GPT as possible" (quote + section visually confirmed); (3+4) "~15%" → "15%" in the Intuition and the MLM Common-confusion entry (source: "we mask 15% of all WordPiece tokens"; matches the page's own Method "15%"); (5) Appendix C.2 ablation — restored the "to NER" scope (source: "problematic when applying the feature-based approach to NER"); plus a Quotes locator fix p.3 → p.4 (the §3.1 MLM quote is on PDF p.4). `src-roberta-2019` / forward-links left intact (accepted bootstrap forward-reference pattern — will self-resolve on ingest). Status stays `ai-verified`; the four AI-audit fields preserved (fidelity/consistency restoration, no numeric or new-claim change).
- [maintenance] 2026-06-12 — reciprocal lineage backfill: added [src-blip-2022](src-blip-2022.md) (led-to) to `## Lineage` (Led to), reciprocating BLIP's already-audited `[[src-bert-2018|builds-on]]` (BLIP's text transformer "is the same as BERT", initialized from BERT_base; recorded in BLIP's `lineage:` as `devlin2019bert`). Resolves the carried-forward Minor flagged on the BLIP page's Gate-3 log (gate3-id 5a1fc8fa). Navigational link only; no fact, number, or citation changed; status stays `ai-verified`, the four AI-audit fields preserved (the relation was verified on the descendant page by BLIP's Gate 1+3 audits; the resulting `last_updated` 2026-06-12 > `audited_on` 2026-06-09 staleness soft-warn is expected and benign).
- [reciprocal-backlink] 2026-06-20 — Added `[[src-stable-diffusion-2022|used-by]]` to `## Connections` (SD reciprocal-backlink pass; resolves the second of the two deferred reciprocity Minors from SD Gate-3 `4968a587`). Latent Diffusion's text-to-image model reuses BERT's **WordPiece tokenizer** to tokenize prompts — the *tokenizer only*, not the BERT model/weights and not CLIP (CLIP text conditioning came with the later Stable Diffusion product); reciprocates SD's forward `[[src-bert-2018|introduces-use-of]]` link. Re-audited as a stale-reverify drain (editor-requeue duty, §6): **Gate 1+2 `595d4cbe`** (codex(gpt-5.5)/MODEL=GPT-5 VERDICT CLEAN, verified=214, 0 genuine mismatch, 0 extraction-suspect; Gate 1 R1–R7 = 0 Critical / 0 Major / 1 Minor — the Minor a slash-naming imprecision in this new bullet ("Latent Diffusion / Stable Diffusion" → "Latent Diffusion"), fixed before Gate 2) + **Gate 3 `8418282a`** (PASS 0/0/0; the three epi/biostat analogies — MLM↔multiple-imputation, bidirectional↔full-conditional-Gibbs, pre-train/fine-tune↔borrowing-strength — all sound + flagged non-identity). `audited_on` + `cross_model_verified_on` refreshed 2026-06-16 → 2026-06-20; the 5 AI-audit fields preserved; `last_updated` 2026-06-20 = this edit; stays `ai-verified`. Reports: `_meta/audit-reports/2026-06-20-0630-src-bert-2018-reaudit.md`, `…-gate3-reaudit.md`.
- [reciprocal-backlink] 2026-06-21 — Reciprocity-backfill sweep (/auto-run item 1, drain 2/5): added two cross-domain `led-to` backlinks — [ViT](src-vit-2020.md) (which carries BERT's `[class]` token, "Base/Large" size naming, and pretrain→finetune recipe into vision) and [MAE](src-mae-2021.md) (the vision analogue of BERT's masked-language-modeling) — to `## Connections` + a sentence in `## Lineage` (Led to). Each reciprocates an already-audited `builds-on` forward link on the descendant page (ViT + MAE both list `devlin2019bert` in `lineage:` and a `[[src-bert-2018|builds-on]]` Connections/Lineage entry). Navigational only; no fact/number/equation/citation on this page changed. `last_updated` 2026-06-20 → 2026-06-21. Drained as a stale-reverify (editor-requeue duty, §6) via a full Gate 1+2+3 re-audit — see the pending-verification queue + the re-audit reports.

</details>

