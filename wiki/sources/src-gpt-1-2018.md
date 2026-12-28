---
title: "Improving language understanding by generative pre-training (GPT-1)"
type: source
tags: [GPT, NLP, transformer, language-model, pretraining, generative, fine-tuning, transfer-learning, decoder-only]
created: 2026-06-09
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [radford2018gpt]
citation_key: radford2018gpt
url: "https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf"
year: 2018
category: nlp
architecture_family: transformer
paradigm: generative
task: language-understanding
venue: "OpenAI technical report (2018, unpublished preprint)"
key_innovation: "Shows that generative pre-training of a Transformer-decoder language model on a large unlabeled corpus, followed by discriminative fine-tuning with task-aware input transformations, gives one task-agnostic model that improves the state of the art on 9 of 12 NLU tasks with minimal per-task architecture change."
lineage: [dai2015semisupervised, rocktaschel2015entailment, vaswani2017attention, howard2018ulmfit]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Improving Language Understanding by Generative Pre-Training (2018)

*Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever (OpenAI). OpenAI technical report, 2018 (the PDF is marked "Preprint. Work in progress." and carries no date; OpenAI's web page on the work is dated 11 June 2018). The model is retrospectively known as **GPT** / **GPT-1**. The paper itself does not use the name "GPT".*

## TL;DR
This paper (the model later called **GPT-1**) takes a two-step recipe that earlier work had used with LSTM networks, mainly for text classification, and carries it over to the Transformer and to many language tasks: **generative pre-training → discriminative fine-tuning**. First train a [Transformer](src-transformer-2017.md) **decoder** as an ordinary left-to-right (autoregressive) language model on a large unlabeled corpus (BooksCorpus), then adapt that one pre-trained model to each downstream task by adding a single linear output layer and feeding the task's structured input as plain token sequences via **task-aware input transformations** (a "traversal-style" approach). With almost no per-task architecture change, this **task-agnostic** model improved the state of the art on **9 of the 12** tasks studied — e.g. +8.9% on commonsense reasoning (Story Cloze), +5.7% on question answering (RACE), +1.5% on textual entailment (MultiNLI), and +5.5% on the GLUE benchmark. It is the first model of the GPT line (GPT-2, GPT-3, …) and, alongside ELMo, ULMFiT and BERT, helped establish pre-training-then-transfer as the dominant NLP paradigm *(the lineage beyond 2018 is later context, not a claim of the paper — see "Why it mattered")*.

## 🎓 For the newcomer

- **Intuition.** Labelled data for any specific NLP task is scarce and expensive; raw unlabelled text is abundant. GPT-1's bet: have a model first learn *language in general* by playing "predict the next word" over a huge pile of books (no labels needed), then give that pre-trained model a quick, cheap nudge (fine-tuning) toward each specific task. The model is a [Transformer](src-transformer-2017.md) **decoder** — it reads strictly left-to-right (each token may attend only to itself and to earlier tokens), exactly the setup a next-word predictor needs. The clever trick for *applying* one pre-trained model to many differently-shaped tasks (single sentences, sentence pairs, multiple-choice) is to **flatten every task's input into sequences of tokens** with special delimiter tokens (one sequence for a sentence pair with an order, two for a similarity pair, one per candidate answer for multiple choice), so the same architecture + a single added linear layer serves them all. Each task still gets its own fine-tuned copy of the weights.

- **Prerequisites**: [the Transformer](src-transformer-2017.md) (GPT-1 is its *decoder*), [self-attention](../concepts/self-attention.md), [language-model](../concepts/language-model.md) (autoregressive / next-token prediction), [fine-tuning](../concepts/fine-tuning.md), [transfer-learning](../concepts/transfer-learning.md), [tokenization](../concepts/tokenization.md) (byte-pair encoding), [softmax](../concepts/softmax.md). Helpful background: what "left-to-right / autoregressive" language modelling means and why a decoder uses *masked* self-attention.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Generative pre-training then fine-tuning ≈ borrowing strength from a large reference cohort.* Learning a general language model on over 7,000 books and then adapting it to a small labelled task is **analogous to** fitting a stable model on a large reference population, then recalibrating it on a small target sample — the expensive structure-learning happens once, upstream, and is reused. Where it breaks: recalibration keeps the same outcome, while fine-tuning changes what is predicted (from the next token to, say, a label) and adds a new output layer.
  - *The auxiliary LM objective during fine-tuning (L₃ = L₂ + λ·L₁) ≈ a shrinkage / penalty term.* Keeping the original language-modelling loss switched on (weighted by λ = 0.5) while fine-tuning, **as an analogy**, behaves like adding a penalty/regularisation term that pulls the task-specific fit back toward the model's general language knowledge, much like shrinkage toward an informative prior. Where it breaks: λ weighs a second training task; it does not tie the weights to their pre-trained values. And shrinkage usually helps most in small samples, whereas the paper's trend is that larger datasets benefit from the auxiliary objective and smaller ones do not (§5).
  - *Traversal-style input transformations ≈ harmonising heterogeneous data into one common format.* Reshaping entailment pairs, similarity pairs, and multiple-choice items into a single token-sequence schema so one model handles them all is **analogous to** mapping several different study designs onto a common data model so a single analysis pipeline applies to each.

- **Why it mattered.** GPT-1 showed that *one* generatively pre-trained model, fine-tuned for each task, could beat task-specific architectures on 9 of 12 datasets, and that in the same framework a **Transformer decoder** scored higher on average than a single-layer LSTM. §5 offers the reason as a hypothesis: "the more structured attentional memory of the transformer assists in transfer compared to LSTMs"; §1 and §2 give it without that hedge. *The rest of this paragraph is later history, not a claim of the paper.* It launched the **GPT family** (GPT-2, GPT-3, and the instruction-tuned models behind ChatGPT) and, together with ELMo, ULMFiT and BERT, made "pre-train then transfer" the default in NLP. The later shift from *fine-tuning* (GPT-1) to *zero/few-shot prompting* (GPT-2/3) builds on this foundation.

## Background
Two obstacles made it hard to use *more than word-level* information from unlabelled text (§1): (1) it was unclear which **pre-training objective** best produces transferable representations (candidates included language modelling, machine translation, discourse coherence — each best on different tasks); and (2) there was **no consensus on how to transfer** learned representations to a target task (prior work used task-specific architecture changes, intricate learning schemes, and auxiliary objectives). The paper's response is a **semi-supervised** two-stage recipe — unsupervised generative pre-training then supervised fine-tuning — that aims for a *universal representation that transfers with little adaptation*. It assumes "access to a large corpus of unlabeled text and several datasets with manually annotated training examples"; the two need not come from the same domain (§1).

The paper situates itself against (§2): **semi-supervised learning for NLP** (earlier work mostly transferred word-level info via word embeddings); **unsupervised pre-training** as a good *initialization* (vs modifying the supervised objective); and the closest prior work — Dai et al. and Howard & Ruder (ULMFiT) — which also pre-train an LM then fine-tune, but use **LSTMs**, restricting prediction to a short range; GPT-1's **Transformer** captures longer-range structure. It contrasts with ELMo-style approaches (Peters et al.) that use pre-trained representations as *auxiliary features* (adding substantial per-task parameters), whereas GPT-1 transfers *all* parameters with minimal architectural change.

## Method
A two-stage framework (§3): unsupervised generative pre-training, then supervised fine-tuning.

**Stage 1 — Unsupervised pre-training (§3.1).** Given an unlabelled token corpus $`\mathcal{U} = \{u_1, \dots, u_n\}`$, maximise the standard (left-to-right) language-modelling likelihood with context window $`k`$:

```math
L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)
```

The model is a **multi-layer Transformer decoder**, attributed by the paper to Liu et al. (2018) and described as "a variant of the transformer" (Vaswani et al., 2017) (§3.1): multi-head **masked** self-attention over the context tokens, then position-wise feed-forward layers, producing an output distribution over target tokens:

```math
h_0 = U W_e + W_p, \qquad h_l = \text{transformer\_block}(h_{l-1})\ \forall i \in [1, n], \qquad P(u) = \text{softmax}(h_n W_e^\top)
```

where $`U = (u_{-k}, \dots, u_{-1})`$ is the context, $`W_e`$ the token-embedding matrix, $`W_p`$ the position-embedding matrix, and $`n`$ the number of layers. *(The paper prints the quantifier as $`\forall i \in [1, n]`$ even though the hidden states are indexed by $`l`$ — transcribed verbatim; the index letter appears to be a typo in the source.)*

**Stage 2 — Supervised fine-tuning (§3.2).** For a labelled dataset $`\mathcal{C}`$ with input tokens $`x^1, \dots, x^m`$ and label $`y`$, take the final transformer block's activation $`h_l^m`$, feed it to an added linear layer $`W_y`$:

```math
P(y \mid x^1, \dots, x^m) = \text{softmax}(h_l^m W_y), \qquad L_2(\mathcal{C}) = \sum_{(x,y)} \log P(y \mid x^1, \dots, x^m)
```

Crucially, they keep the **language-modelling objective as an auxiliary term** during fine-tuning (improving generalization and accelerating convergence), with weight $`\lambda`$:

```math
L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda \cdot L_1(\mathcal{C}), \qquad \lambda = 0.5
```

The **only** extra parameters needed for fine-tuning are $`W_y`$ and the embeddings for delimiter tokens.

**Pre-training data (§4.1).** BooksCorpus, over 7,000 unique unpublished books. The paper calls it crucial that the books contain long stretches of contiguous text, so that the model can learn from long-range information; the similarly sized 1B Word Benchmark is shuffled sentence by sentence, which destroys that structure.

**Task-specific input transformations (§3.3).** Rather than add task-specific architecture on top, GPT-1 converts each structured input into a single ordered token sequence (a **traversal-style** approach), all with randomly-initialized start `⟨s⟩` and end `⟨e⟩` tokens; structured inputs also get a delimiter token, for which the paper writes a dollar sign:
- **Textual entailment:** concatenate premise, delimiter and hypothesis.
- **Similarity:** no inherent order, so process **both** orderings independently and **add** the two sequence representations element-wise before the linear layer.
- **Question answering / commonsense:** for context $`z`$, question $`q`$, and each candidate answer $`a_k`$, form the sequence $`[z; q; \text{delimiter}; a_k]`$, process each independently, then softmax over candidates.

**Model specifications (§4.1).** A **12-layer decoder-only Transformer** with masked self-attention, **768-dimensional** states and **12 attention heads**; position-wise feed-forward inner dimension **3072**. Optimizer **Adam**, max learning rate **2.5e-4** (warmed up linearly from 0 over the first **2000** updates, then annealed to 0 on a cosine schedule); **100 epochs**, minibatches of **64** contiguous sequences of **512** tokens; weight init $`N(0, 0.02)`$; **bytepair encoding (BPE)** vocabulary with **40,000 merges**; residual/embedding/attention **dropout 0.1**; modified L2 regularization $`w = 0.01`$ on non-bias/gain weights; **GELU** activation; **learned** position embeddings (not sinusoidal). *(The paper does not state a total parameter count.)* The trained language model reaches "a very low token level perplexity of 18.4 on this corpus" (§4.1), which we read as BooksCorpus (perplexity measures how uncertain the model is about the next token; lower is better).

**Fine-tuning details (§4.1).** Reuse the pre-training hyperparameters except: classifier dropout 0.1; learning rate **6.25e-5** and batch size **32** for most tasks; **3 epochs** ("sufficient for most cases"); linear LR decay with warmup over **0.2%** of training, $`\lambda = 0.5`$.

## Results
GPT-1 was evaluated on four task families — natural language inference (NLI, also called textual entailment: does one sentence follow from another, contradict it, or neither?), question answering, semantic similarity, text classification — achieving new **state of the art on 9 of the 12** datasets (§4.2). The datasets (Table 1) are SNLI, MultiNLI (MNLI), Question NLI (QNLI), RTE and SciTail for inference, RACE and Story Cloze for question answering, the Microsoft Paraphrase Corpus (MRPC), Quora Question Pairs (QQP) and STS Benchmark for similarity, and Stanford Sentiment Treebank-2 and CoLA for classification. Headline absolute improvements (§1; the abstract lists the first three only): **+8.9%** commonsense reasoning (Story Cloze), **+5.7%** question answering (RACE), **+1.5%** textual entailment (MultiNLI), **+5.5%** on GLUE. The tables below give the paper's Tables 2 to 5.

**Natural language inference (Table 2; accuracy).** "Finetuned Transformer LM (ours)" vs prior SOTA:

| Method | MNLI-m | MNLI-mm | SNLI | SciTail | QNLI | RTE |
|---|---|---|---|---|---|---|
| ESIM+ELMo (5x) | – | – | 89.3 | – | – | – |
| CAFE (5x) | 80.2 | 79.0 | 89.3 | – | – | – |
| Stochastic Answer Network (3x) | 80.6 | 80.1 | – | – | – | – |
| CAFE | 78.7 | 77.9 | 88.5 | 83.3 | – | – |
| GenSen | 71.4 | 71.3 | – | – | 82.3 | 59.2 |
| Multi-task BiLSTM + Attn | 72.2 | 72.1 | – | – | 82.1 | 61.7 |
| **Finetuned Transformer LM (ours)** | **82.1** | **81.4** | **89.9** | **88.3** | **88.1** | 56.0 |

GPT-1 significantly outperforms the baselines on 4 of 5 datasets (up to +1.5% MNLI, +5% SciTail, +5.8% QNLI, +0.6% SNLI). On the small **RTE** (2490 examples) it scores **56.0%**, *below* the 61.7% of a multi-task biLSTM — the paper says that its model would likely benefit from multi-task training as well, which it did not explore.

**Question answering & commonsense reasoning (Table 3; accuracy; 9x = ensemble of 9).**

| Method | Story Cloze | RACE-m | RACE-h | RACE |
|---|---|---|---|---|
| val-LS-skip | 76.5 | – | – | – |
| Hidden Coherence Model | 77.6 | – | – | – |
| Dynamic Fusion Net (9x) | – | 55.6 | 49.4 | 51.2 |
| BiAttention MRU (9x) | – | 60.2 | 50.3 | 53.3 |
| **Finetuned Transformer LM (ours)** | **86.5** | **62.9** | **57.4** | **59.0** |

Up to **+8.9%** on Story Cloze and **+5.7%** on RACE over the previous best.

**Semantic similarity & classification (Table 4; via GLUE; mc=Matthews corr., acc=accuracy, pc=Pearson corr., F1).**

| Method | CoLA (mc) | SST2 (acc) | MRPC (F1) | STSB (pc) | QQP (F1) | GLUE |
|---|---|---|---|---|---|---|
| Sparse byte mLSTM | – | 93.2 | – | – | – | – |
| TF-KLD | – | – | 86.0 | – | – | – |
| ECNU (mixed ensemble) | – | – | – | 81.0 | – | – |
| Single-task BiLSTM + ELMo + Attn | 35.0 | 90.2 | 80.2 | 55.5 | 66.1 | 64.8 |
| Multi-task BiLSTM + ELMo + Attn | 18.9 | 91.6 | 83.5 | 72.8 | 63.3 | 68.9 |
| **Finetuned Transformer LM (ours)** | **45.4** | 91.3 | 82.3 | **82.0** | 70.3 | **72.8** |

SOTA on 2 of 3 similarity tasks (+1 point on STS-B; +4.2% on QQP over single-task BiLSTM+ELMo+Attn). CoLA **45.4** is a large jump over the prior best of **35.0**; SST-2 **91.3** is competitive; overall **GLUE 72.8** vs the prior best **68.9**, a gap of 3.9 points. §1 reports the GLUE improvement as **+5.5%** without stating which baseline it is measured against, and it is not 72.8 − 68.9 (= 3.9). It matches no displayed baseline at all: **72.8 − 5.5 = 67.3**, which is neither **68.9** nor the **64.8** of single-task BiLSTM + ELMo + Attn — the only two GLUE baselines in Table 4 above.

**Ablations (Table 5; unweighted average over the eight datasets of this table, not all 12; it mixes accuracy, F1 and correlations).**

| Method | Avg. Score | CoLA | SST2 | MRPC | STSB | QQP | MNLI | QNLI | RTE |
|---|---|---|---|---|---|---|---|---|---|
| Transformer w/ aux LM (full) | 74.7 | 45.4 | 91.3 | 82.3 | 82.0 | 70.3 | 81.8 | 88.1 | 56.0 |
| Transformer w/o pre-training | 59.9 | 18.9 | 84.0 | 79.4 | 30.9 | 65.5 | 75.7 | 71.2 | 53.8 |
| Transformer w/o aux LM | **75.0** | 47.9 | 92.0 | 84.9 | 83.2 | 69.8 | 81.1 | 86.9 | 54.4 |
| LSTM w/ aux LM | 69.1 | 30.3 | 90.5 | 83.2 | 71.8 | 68.1 | 73.7 | 81.1 | 54.6 |

Three findings (§5): (1) the **auxiliary LM objective** helps on the NLI tasks and QQP; "the trend suggests that larger datasets benefit from the auxiliary objective but smaller datasets do not" (note: the *average* without it, 75.0, is marginally higher than the full model's 74.7); (2) swapping the Transformer for a single-layer 2048-unit **LSTM** drops the average by **5.6** points (74.7 → 69.1), with the LSTM ahead on one dataset only, MRPC; (3) **removing pre-training** entirely lowers the score on every task and the average by **14.8** points (74.7 → 59.9; the paper writes "14.8%") — the largest of the three effects.

**Analysis (§5).** Transferring more pre-trained layers helps: the paper says that each layer "provides further benefits up to 9% for full transfer on MultiNLI" (Figure 2 left; the plotted dev curves rise overall, with a small dip at two layers). The paper reports that zero-shot heuristics (using the generative model directly, no fine-tuning) improve steadily over pre-training and vary more for the LSTM than for the Transformer (Figure 2 right), which the authors take to suggest that the generative model learns task-relevant functionality and that the Transformer's inductive bias aids transfer.

## Figures
> Figure images extracted **2026-06-09** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-gpt-1-2018/manifest.json`. Both figures carry Docling Tier-1 ("high") captions; both images were **visually verified** against their captions at ingest. `raw/` files are extractor ground-truth (never hand-edited). Docling additionally detected 5 tables (not copied to the manifest; v0.1 limitation) — Table 1 is given as a sentence and Tables 2–5 are transcribed in `## Results`.

- **Figure 1 — (left) Transformer architecture and training objectives; (right) input transformations for fine-tuning on different tasks.** "We convert all structured inputs into token sequences to be processed by our pre-trained model, followed by a linear+softmax layer." The left panel shows the decoder block (Text & Position Embed → Masked Multi Self-Attention → Layer Norm → Feed Forward → Layer Norm, ×12 → Text Prediction / Task Classifier); the right shows the Classification / Entailment / Similarity / Multiple-Choice input layouts with Start / Delim / Extract tokens.
  ![Figure 1 — GPT-1 decoder block (left) and the four task-specific input-transformation layouts (right)](../figures/src-gpt-1-2018/fig-01-page-4.png)
  *Source: Radford et al. (2018), "Improving Language Understanding by Generative Pre-Training", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — (left) effect of transferring increasing numbers of layers (RACE, MultiNLI); (right) zero-shot performance vs LM pre-training updates.** "Performance per task is normalized between a random guess baseline and the current state-of-the-art with a single model." The right panel compares Transformer vs LSTM zero-shot trajectories across sentiment analysis, winograd schema resolution, linguistic acceptability, and question answering.
  ![Figure 2 — layer-transfer curves (left) and zero-shot performance over pre-training (right)](../figures/src-gpt-1-2018/fig-02-page-7.png)
  *Source: Radford et al. (2018), "Improving Language Understanding by Generative Pre-Training", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Generative pre-training of a Transformer *decoder* + minimal-change fine-tuning via input transformations.** Pre-training a language model and then fine-tuning it was not new: the paper names Dai et al. and Howard and Ruder (ULMFiT), who did it with LSTMs, and an auxiliary language-modelling objective had been used before too. What sets the paper apart from them: (1) a **Transformer decoder** instead of an LSTM, chosen for its "more structured memory for handling long-term dependencies"; and (2) a wider range of tasks. Against work that adds task-specific architectures or many new parameters per task, it needs only minimal changes to the architecture, because **every structured input is flattened into token sequences** with delimiter tokens (an approach that the paper derives from Rocktäschel et al., 2015), so one pre-trained model plus an added linear layer can be fine-tuned for entailment, similarity, QA and classification alike. In the ablations the switch to a single-layer LSTM costs 5.6 points on average, and leaving out pre-training costs most (14.8 points).

## Lineage

**Grew out of**

- Dai, 2015, Semi-supervised sequence learning (`dai2015semisupervised`; method; no page here). For: a semi-supervised approach for language understanding: generative pre-training of a language model on unlabeled text, followed by discriminative fine-tuning (one general task-agnostic model). Kept: The two-step procedure is kept: a network is first trained as a language model on text and is then adjusted to a particular task with labelled examples. Changed: The paper uses a Transformer network in place of the earlier LSTM network, so that the model can take in connections over longer stretches of text. “The closest line of work to ours involves pre-training a neural network using a language modeling objective and then fine-tuning it on a target task with supervision. Dai et al. \[13\] and Howard and Ruder \[21\] follow this method to improve text classification.” (PDF p. 2)
- Rocktäschel, 2015, Reasoning about entailment with neural attention (`rocktaschel2015entailment`; method; no page here). For: task-aware input transformations during fine-tuning. Kept: reading structured text input as one contiguous sequence of tokens (the traversal-style approach). Changed: applied to the inputs of a pre-trained language model and worked out for entailment, similarity, question answering and commonsense reasoning, so that extensive changes to the architecture are avoided. “During transfer, we utilize task-specific input adaptations derived from traversal-style approaches \[52\], which process structured text input as a single contiguous sequence of tokens.” (PDF p. 2)
- [Transformer](src-transformer-2017.md) (`vaswani2017attention`; method). For: a semi-supervised approach for language understanding: generative pre-training of a language model on unlabeled text, followed by discriminative fine-tuning (one general task-agnostic model). Kept: The Transformer, a type of neural network, is kept as the design of the model. Changed: Only the decoder part of the Transformer is used, and it serves as a language model, that is, a model that learns to predict text. “For our model architecture, we use the Transformer \[62\], which has been shown to perform strongly on various tasks such as machine translation \[62\], document generation \[34\], and syntactic parsing \[29\].” (PDF p. 2)
- Howard, 2018, Universal language model fine-tuning for text classification (ULMFiT) (`howard2018ulmfit`; method; no page here). For: a semi-supervised approach for language understanding: generative pre-training of a language model on unlabeled text, followed by discriminative fine-tuning (one general task-agnostic model). Kept: The two-step procedure is kept: a network is first trained as a language model on text and is then adjusted to a particular task with labelled examples. Changed: The paper uses a Transformer network in place of the earlier LSTM network, so that the model can take in connections over longer stretches of text. “The closest line of work to ours involves pre-training a neural network using a language modeling objective and then fine-tuning it on a target task with supervision. Dai et al. \[13\] and Howard and Ruder \[21\] follow this method to improve text classification.” (PDF p. 2)

**Line of research**

- Unsupervised pre-training as the search for a good starting point of a network: 'Early works explored the use of the technique in image classification [20, 49, 63]' (Hinton 2006, Ranzato 2007, Vincent 2008).

**Source not named**

- The language modelling objective of the pre-training stage is called 'a standard language modeling objective' and gets no source.

**Led to**

- [BERT](src-bert-2018.md) (method)
- [GPT-2](src-gpt-2-2019.md) (method)

## Connections

- [src-transformer-2017](src-transformer-2017.md) (builds-on) Transformer: GPT-1 uses a decoder-only variant of the Transformer to learn from unlabeled text before fine-tuning the model for specific language tasks.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: GPT-1 is trained with Adam, a method that adjusts a model's weights step by step.
- [src-gpt-3-2020](src-gpt-3-2020.md) (same-family) GPT-3: GPT-1 and GPT-3 belong to the same series of language models. GPT-1 is trained further for each task, while GPT-3 is used without that extra training.
- [src-lstm-1997](src-lstm-1997.md) (compares-with) LSTM: GPT-1 tests its choice of network against an LSTM placed in the same framework. On average over the tasks the scores fall; only on one data set does the LSTM do better than the Transformer.
- [encoder-decoder](../concepts/encoder-decoder.md) (contrasts-with) Encoder and decoder: The language model in this paper consists of a decoder alone, the part that produces text. It thus differs from designs in which a separate encoder first reads the input and hands its result to the decoder.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: GPT-1 fine-tunes its pre-trained network on labelled examples for each task. It adds trainable weights for an output layer and trainable representations for the markers that divide up the input.
- [language-model](../concepts/language-model.md) (applies) Language model: The first stage of GPT-1 is the training of a language model: from a large body of unlabelled text, the network learns to predict each token from those before it. What it learns is then carried over to other language tasks.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: The method first trains a language model on varied text that nobody has labelled; the text itself supplies what the model learns to predict. Only then is the model adapted to each single task with labelled examples.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: GPT-1 learns from unlabelled text so it can adapt to many language tasks with few changes. The paper tests how changing the number of layers carried over from pre-training affects performance on a new task.
- [self-attention](../concepts/self-attention.md) (related) Self-attention: Self-attention is a working step inside GPT-1's network: it is applied over the input tokens before a feed-forward part. GPT-1 inherits it from the original Transformer, which its model largely follows.
- [tokenization](../concepts/tokenization.md) (related) Tokenization: GPT-1 splits text into the pieces it reads using a byte-pair encoding vocabulary. The paper cites earlier work for this way of preparing its inputs.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-bert-2018](src-bert-2018.md) (led-to) BERT: A later paper whose core contribution grew out of this one.
- [src-gpt-2-2019](src-gpt-2-2019.md) (led-to) GPT-2: A later paper whose core contribution grew out of this one.
- [src-gpt-4v-2023](src-gpt-4v-2023.md) (later-work) GPT-4V: A later paper that sets itself beside this work.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (later-work) Scaling laws for neural language models: A later paper that takes something from this work into its own.
- [src-t5-2019](src-t5-2019.md) (later-work) T5: A later paper that takes something from this work into its own.

## Common confusions
- **GPT (decoder) vs BERT (encoder).** GPT-1 uses only the Transformer **decoder** with **masked** (left-to-right) self-attention and an **autoregressive / generative** LM objective; [BERT](src-bert-2018.md) uses only the **encoder** with **bidirectional** self-attention and a **masked-LM** objective. "Masked" means two things here: in GPT-1 the mask hides later positions from each token; in BERT's objective some tokens of the text are hidden and must be predicted. Both pre-train then fine-tune; the directionality is the key difference.
- **GPT-1 still fine-tunes per task.** Unlike GPT-2/GPT-3, GPT-1 *adapts its weights* (supervised fine-tuning) for each task — it is **not** a zero/few-shot prompting model. The zero-shot results in §5 are an *analysis* of the pre-trained model, not the headline method.
- **"Generative pre-training" describes the pre-training, not the fine-tuning.** Pre-training is generative (autoregressive LM); the downstream use is *discriminative* fine-tuning, that is, training to predict the label from the text. (The paper calls the first stage "unsupervised" and the whole recipe "semi-supervised". The autoregressive LM objective is also a form of *self-supervision* — labels come from the data itself; this page's `paradigm: generative` reflects the paper's own "Generative Pre-Training" framing and the model's generative nature, distinguishing it from BERT's masked self-supervised approach.)
- **Decoder-only ≠ the full Transformer.** GPT-1 keeps only the decoder's masked self-attention + feed-forward stack; it drops the encoder and the encoder–decoder cross-attention of the original [Transformer](src-transformer-2017.md).
- **The auxiliary LM objective is used *during fine-tuning*.** $`L_3 = L_2 + \lambda L_1`$ (λ = 0.5) keeps the LM loss active while fine-tuning — it is not only a pre-training objective.
- **No stated parameter count.** The paper specifies the architecture (12 layers / 768 dims / 12 heads / 3072 FFN) but does **not** give a total parameter count; figures like "117M" are from later sources, not this paper.

## Glossary terms
- **GPT / GPT-1** — the model from this paper; the name "GPT" (commonly expanded "Generative Pre-Trained Transformer") is retrospective — the paper's title uses "Generative Pre-Training" as a *process* description and never coins the abbreviation or that expansion.
- **Generative pre-training** — training a model with an autoregressive language-modelling objective on unlabelled text to learn transferable representations.
- **Transformer decoder (decoder-only)** — the masked-self-attention + feed-forward stack; each token attends only to itself and to earlier tokens (left-to-right).
- **Autoregressive language model** — predicts the next token given previous tokens; the objective $`L_1 = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)`$.
- **Auxiliary LM objective** — keeping $`L_1`$ active during fine-tuning, weighted by λ (= 0.5): $`L_3 = L_2 + \lambda L_1`$.
- **Task-aware / traversal-style input transformation** — flattening a structured task input into delimited token sequences, so that one pre-trained model can be fine-tuned for all the tasks with minimal changes to the architecture.
- **BPE (byte-pair encoding)** — the subword tokenization (40,000 merges) used here.
- **GELU** — Gaussian Error Linear Unit activation.
- **BooksCorpus** — the unlabelled pre-training corpus (over 7,000 unique unpublished books; long contiguous text).

## Quotes
> We demonstrate that large gains on these tasks can be realized by generative pre-training of a language model on a diverse corpus of unlabeled text, followed by discriminative fine-tuning on each specific task. *(Abstract, p.1)*

> In contrast to previous approaches, we make use of task-aware input transformations during fine-tuning to achieve effective transfer while requiring minimal changes to the model architecture. *(Abstract, p.1)*

> Our general task-agnostic model outperforms discriminatively trained models that use architectures specifically crafted for each task, significantly improving upon the state of the art in 9 out of the 12 tasks studied. *(Abstract, p.1)*

> We trained a 12-layer decoder-only transformer with masked self-attention heads (768 dimensional states and 12 attention heads). *(§4.1 Model specifications, p.5)*

## Open Questions
- GPT-1's *average* score is marginally higher **without** the auxiliary LM objective (75.0 vs 74.7) — it helps on the NLI tasks and QQP, and the paper sees a trend that larger datasets benefit from it and smaller ones do not. When does the auxiliary objective actually pay off, and why did the GPT-2 and GPT-3 papers test their models without per-task fine-tuning?
- The paper reports zero-shot performance that rises during pre-training but stays below the best single models of the time (Figure 2 right), and it relies on fine-tuning — how much of GPT-2/GPT-3's later zero/few-shot success is already latent here?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [maintenance] 2026-06-09 — reciprocal `lineage:` backfill bookkeeping: the [BERT](src-bert-2018.md) page's frontmatter `lineage:` was extended with this page's key `radford2018gpt` (mirroring BERT's `[[src-gpt-1-2018|builds-on]]` body link and this page's reciprocal `led-to` assertion). No change to this page's own frontmatter or facts; the `## Lineage` reciprocal note was updated and the now-resolved "Maintenance backfill" Open Question removed to reflect completion. Status stays `ai-verified`; the four AI-audit fields are preserved.
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-gpt-1-2018-reverify.md`). All numbers (Tables 2–5 cell-by-cell, all hyperparameters, equations L1/L2/L3), quotes, figures, and metadata re-verified clean — zero genuine errors. 2 calibration refinements applied: (1) Key innovation — softened "its long-range attentional memory is what makes the transfer work" to match the paper's own comparative framing (the Transformer→LSTM ablation is 5.6 points; pre-training removal, the largest effect, is 14.8% — §1/§5), avoiding overstating the decoder as the primary factor; (2) Glossary GPT entry — clarified that "Generative Pre-Trained Transformer" is the *retrospective community expansion*, while the paper's title is "Generative Pre-Training" (a process) and never coins the abbreviation. `src-gpt-3-2020` forward-link left intact (accepted bootstrap forward-reference pattern). Status stays `ai-verified`; the four AI-audit fields preserved.

</details>

