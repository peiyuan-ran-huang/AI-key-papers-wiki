---
title: "RoBERTa: a robustly optimized BERT pretraining approach"
type: source
tags: [NLP, transformer, pretraining, self-supervised, masked-language-model, BERT, fine-tuning]
created: 2026-06-10
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-06-16
audited_by: paper-audit-v0.5.0
cross_model_verified_by: codex(gpt-5.5)
cross_model_verified_on: 2026-06-16
sources: [liu2019roberta]
citation_key: liu2019roberta
arxiv_id: "1907.11692"
year: 2019
category: nlp
architecture_family: transformer
paradigm: self-supervised
task: language-understanding
venue: "arXiv:1907.11692v1 (26 Jul 2019). A Facebook AI / University of Washington technical report; widely cited but not published at a separate peer-reviewed venue, so the arXiv preprint is the source and there is no preprint-vs-venue year divergence."
key_innovation: "Shows BERT was significantly undertrained and that a carefully-tuned recipe — train longer with much bigger batches over ~10x more data, drop the next-sentence-prediction objective, use full-length sequences, and re-randomise which tokens are masked each time a sequence is seen (dynamic masking), with a byte-level BPE vocabulary — lets the original BERT masked-language-model architecture match or beat every post-BERT method (XLNet included), reaching state of the art on GLUE, SQuAD, and RACE without architectural change."
lineage: [devlin2019bert]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. It passed its last audit on 2026-06-16, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# RoBERTa: A Robustly Optimized BERT Pretraining Approach (2019)

*Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov (Facebook AI; Paul G. Allen School of Computer Science & Engineering, University of Washington). arXiv:1907.11692v1, 26 July 2019. The first four authors are marked equal contribution. "RoBERTa" = **Ro**bustly optimized **BERT** **a**pproach.*

## TL;DR
RoBERTa is **not a new architecture** — it is the *same* model as [BERT](src-bert-2018.md) (a Transformer encoder, masked-language-model pretraining), trained with a much more carefully tuned recipe. The paper is a **replication study** that finds the original BERT was "significantly undertrained," and shows that four changes close the gap to (and surpass) newer methods: (1) **train longer, with bigger batches, over more data**; (2) **remove the next-sentence-prediction (NSP) objective**; (3) **train on full-length sequences**; and (4) **dynamic masking** — re-choose which tokens are masked every time a sequence is seen, instead of fixing the mask once. With a new 76 GB news corpus (CC-NEWS) and a byte-level BPE vocabulary, RoBERTa reaches state of the art on GLUE, SQuAD, and RACE, and re-establishes that BERT's masked-language-model objective "is competitive with" the then-newer XLNet. Its enduring lesson is methodological: apparent gains from fancy new objectives were partly an artefact of the BERT baseline being under-tuned.

## 🎓 For the newcomer

- **Intuition.** When a new method beats an old one, you can't tell *why* unless the old one was given a fair chance. RoBERTa's authors suspected the headline model of 2018, [BERT](src-bert-2018.md), had been compared against unfairly — and, more importantly, that BERT *itself* had been **under-trained**: stopped too early, on too little data, with batches too small, and with a couple of design choices that were never properly tested. So they re-ran BERT's training from scratch, this time sweeping the "boring" knobs (how long, how big the batches, how much data) and re-testing the design decisions one at a time. The result: the original BERT recipe, properly tuned, matches or beats every flashier model that came after it. No new architecture — just a better-run version of the same one. The single most reusable idea is **dynamic masking**: BERT decides *once* which words to blank out and reuses that choice; RoBERTa re-blanks different words every time it sees a sentence, so the model never memorises a fixed puzzle.

- **Prerequisites**: [BERT](src-bert-2018.md) (this paper *is* re-tuned BERT — read it first), masked-language-model (the fill-in-the-blank pretraining objective), [the Transformer](src-transformer-2017.md) (the underlying architecture), [self-supervised-learning](../concepts/self-supervised-learning.md), [fine-tuning](../concepts/fine-tuning.md) / [transfer-learning](../concepts/transfer-learning.md), [byte-pair encoding](../concepts/tokenization.md) (BPE; how text is split into subword tokens), batch-size and learning-rate-warmup. Helpful background: what GLUE / SQuAD / RACE are (the NLP benchmark suites used to score the model).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *RoBERTa's central finding ≈ an under-powered comparator arm in a trial.* When a new drug "beats" standard care, but standard care was under-dosed or had too-short follow-up, the apparent superiority partly reflects a handicapped comparator, not a genuinely better drug. RoBERTa shows BERT (the comparator) was under-trained, so several "improvements" claimed by later methods shrink once BERT is run properly. **As an analogy**, it is a *re-analysis with an adequately specified comparator* before drawing a superiority conclusion.
  - *The training-choice ablations (Tables 1–3) ≈ a one-factor-at-a-time sensitivity analysis.* The paper isolates each knob (static vs dynamic masking; with vs without NSP; batch size) holding the rest fixed, **analogous to** varying one modelling assumption at a time to see which actually moves the estimate.
  - *Removing the NSP objective ≈ dropping a pre-specified term a sensitivity analysis shows is unnecessary.* BERT believed NSP was important; RoBERTa's controlled comparison finds removing it "matches or slightly improves" performance — **like** discovering a covariate you were told to adjust for does not help (or slightly hurts) once tested directly.
  - *Dynamic masking ≈ fresh resampling instead of one fixed split.* Re-drawing the masked positions each time a sequence is fed to the model is **analogous to** re-randomising folds / re-drawing a bootstrap sample rather than reusing a single fixed partition, reducing the chance the model overfits one particular "puzzle."

- **Why it mattered.** RoBERTa reset the field's baseline: it showed that *training procedure* — data scale, batch size, training length, and a few objective choices — can matter more than headline architectural novelty, and that the masked-language-model objective was far from exhausted. It became one of the most widely used encoder backbones and a standard strong baseline; "is your gain real, or is your baseline just under-tuned?" became a routine question after it. *(This later-adoption breadth is post-2019 context, not a claim of the source itself.)*

## Background
By 2019 a wave of pretraining methods — ELMo (Peters et al., 2018), [GPT](src-gpt-1-2018.md) (Radford et al., 2018), [BERT](src-bert-2018.md) (Devlin et al., 2019), XLM (Lample & Conneau, 2019), and XLNet (Yang et al., 2019) — had "brought significant performance gains, but it can be challenging to determine which aspects of the methods contribute the most" (§1). Training is computationally expensive, often done on private datasets of different sizes, so the modeling advances were hard to attribute. The paper's stated goal is to "replicate, simplify, and better tune the training of BERT, as a reference point for better understanding the relative performance of all of these methods" (§6).

The paper first recaps the **BERT** setup it will re-examine (§2). BERT takes a concatenation of two segments $`x_1,\dots,x_N`$ and $`y_1,\dots,y_M`$ as one input sequence with delimiter tokens (`[CLS]`, `[SEP]`, `[EOS]`), constrained so $`M + N < T`$ (the maximum sequence length). It is pretrained on unlabeled text then fine-tuned on labeled end-task data, and uses the Transformer architecture (Vaswani et al., 2017) with $`L`$ layers, $`A`$ self-attention heads, and hidden dimension $`H`$. BERT pretrains with **two** objectives:
- **Masked Language Model (MLM).** A random 15% of input tokens are selected; of those, 80% are replaced with `[MASK]`, 10% are left unchanged, and 10% are replaced by a random vocabulary token. The loss is cross-entropy on predicting the masked tokens. Crucially, in the original implementation this masking is done **once during preprocessing** ("static" masking; the data is duplicated 10× so a sequence is seen with 10 different masks across 40 epochs — i.e. each training sequence is seen with the same mask four times).
- **Next Sentence Prediction (NSP).** A binary loss predicting whether two segments are consecutive in the original text (positive) or drawn from different documents (negative), sampled with equal probability. NSP "was designed to improve performance on downstream tasks, such as Natural Language Inference."

BERT's optimization (§2.4): Adam ($`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon = 1\text{e-}6`$), L2 weight decay 0.01, learning rate warmed up over the first 10,000 steps to a peak of 1e-4 then linearly decayed, dropout 0.1 on all layers and attention weights, GELU activation; $`S = 1{,}000{,}000`$ updates, mini-batches of $`B = 256`$ sequences of maximum length $`T = 512`$. BERT's training data is BookCorpus + English Wikipedia (16 GB).

## Method
RoBERTa keeps the model **architecture fixed** and changes only the training procedure (§4 studies each change; §5 combines them).

**Dynamic vs static masking (§4.1).** Instead of the single static mask, RoBERTa generates the masking pattern **anew every time a sequence is fed to the model** ("dynamic masking"). This becomes important when pretraining for many steps or on large data. Dynamic masking is "comparable or slightly better than static masking," and is more efficient, so it is used throughout.

**Input format and NSP (§4.2).** The paper compares four input formats to test whether NSP is actually needed:
- **SEGMENT-PAIR + NSP** — BERT's original format (a pair of multi-sentence segments, total < 512 tokens), with the NSP loss.
- **SENTENCE-PAIR + NSP** — each input is a pair of *single* natural sentences; because these are much shorter, the batch size is increased to keep the token count similar. NSP retained.
- **FULL-SENTENCES** (no NSP) — each input is packed with full sentences sampled contiguously, possibly **crossing document boundaries** (with an extra separator token between documents), up to 512 tokens.
- **DOC-SENTENCES** (no NSP) — like FULL-SENTENCES but inputs **may not cross document boundaries**; near a document's end the batch size is increased dynamically to keep the token count similar.

Findings: using **single sentences hurts** downstream performance (the model "is not able to learn long-range dependencies"); removing NSP (DOC-SENTENCES / FULL-SENTENCES) "matches or slightly improves downstream task performance, in contrast to Devlin et al. (2019)"; DOC-SENTENCES is slightly better than FULL-SENTENCES, but because its variable batch size complicates comparison, the paper uses **FULL-SENTENCES** in the rest of the work.

**Large batches (§4.3).** BERT's $`\text{bsz}=256 \times 1\text{M}`$ steps is computationally equivalent (via gradient accumulation) to 125K steps at batch 2K, or 31K steps at batch 8K. Training with large batches improves both masked-LM perplexity and end-task accuracy and is easier to parallelize; RoBERTa trains with **batches of 8K sequences** (the paper notes You et al. (2019) go up to 32K, left to future work).

**Text encoding (§4.4).** BERT used a character-level BPE vocabulary of 30K (the RoBERTa paper's term for it; the BERT paper itself calls this its "WordPiece" 30K vocabulary — closely related subword schemes). Following Radford et al. (2019) ([GPT-2](src-gpt-2-2019.md)), RoBERTa instead uses a **byte-level BPE** of 50K subword units with no extra preprocessing — which can encode any input without "unknown" tokens. This adds ≈15M (BASE) / ≈20M (LARGE) parameters. Early experiments showed only slight differences (the byte-level BPE was even "slightly worse" on some tasks), but the universal-encoding advantage was judged worth it.

**Other RoBERTa setup (§3.1).** Reimplemented in FAIRSEQ. Tuned the peak learning rate and warmup steps per setting; found training "very sensitive to the Adam epsilon term," and set $`\beta_2 = 0.98`$ to improve stability with large batches. Pretrains only with **full-length sequences** (unlike BERT, no short-sequence injection and no reduced-length first 90%). Mixed-precision on DGX-1 machines (8 × 32 GB V100 GPUs).

**RoBERTa configuration (§5).** Combine dynamic masking + FULL-SENTENCES (no NSP) + large mini-batches + byte-level BPE, and additionally study **data size** and **training length**. The main model follows the BERT_LARGE architecture: $`L = 24`$, $`H = 1024`$, $`A = 16`$, **355M parameters**, trained on 1024 V100 GPUs for ≈ one day.

## Results
All development-set numbers are transcribed verbatim from the source tables. (F1 is reported for SQuAD; accuracy for MNLI-m, SST-2, RACE; medians over five random seeds where noted.)

**Table 1 — static vs dynamic masking (BERT_BASE; SQuAD 2.0 F1, MNLI-m & SST-2 accuracy):**

| Masking | SQuAD 2.0 | MNLI-m | SST-2 |
|---|---|---|---|
| reference (Yang et al., 2019) | 76.3 | 84.3 | 92.8 |
| static (our reimpl.) | 78.3 | 84.3 | 92.5 |
| dynamic (our reimpl.) | 78.7 | 84.0 | 92.9 |

**Table 2 — input format & NSP (BERT_BASE, 1M steps, batch 256; SQuAD 1.1/2.0 F1, MNLI-m/SST-2/RACE accuracy):**

| Model | SQuAD 1.1/2.0 | MNLI-m | SST-2 | RACE |
|---|---|---|---|---|
| **with NSP loss** | | | | |
| SEGMENT-PAIR | 90.4/78.7 | 84.0 | 92.9 | 64.2 |
| SENTENCE-PAIR | 88.7/76.2 | 82.9 | 92.1 | 63.0 |
| **without NSP loss** | | | | |
| FULL-SENTENCES | 90.4/79.1 | 84.7 | 92.5 | 64.8 |
| DOC-SENTENCES | 90.6/79.7 | 84.7 | 92.7 | 65.6 |
| BERT_BASE (Yang et al.) | 88.5/76.3 | 84.3 | 92.8 | 64.3 |
| XLNet_BASE (K=7) | –/81.3 | 85.8 | 92.7 | 66.1 |
| XLNet_BASE (K=6) | –/81.0 | 85.6 | 93.4 | 66.7 |

**Table 3 — large batches (BERT_BASE; ppl = held-out masked-LM perplexity):**

| bsz | steps | lr | ppl | MNLI-m | SST-2 |
|---|---|---|---|---|---|
| 256 | 1M | 1e-4 | 3.99 | 84.7 | 92.7 |
| 2K | 125K | 7e-4 | 3.68 | 85.2 | 92.9 |
| 8K | 31K | 1e-3 | 3.77 | 84.6 | 92.8 |

**Pretraining data (§3.2).** Five English corpora totaling **over 160 GB** of uncompressed text: BookCorpus + English Wikipedia (16 GB, BERT's original data); **CC-NEWS** (76 GB after filtering; 63 million English news articles crawled Sept 2016 – Feb 2019; collected by the authors); OpenWebText (38 GB); and Stories (31 GB).

**Table 4 — scaling RoBERTa over more data and longer training (dev; SQuAD 1.1/2.0 F1, MNLI-m & SST-2 accuracy). Each row accumulates the improvements above it:**

| Model | data | bsz | steps | SQuAD 1.1/2.0 | MNLI-m | SST-2 |
|---|---|---|---|---|---|---|
| RoBERTa (Books+Wiki) | 16 GB | 8K | 100K | 93.6/87.3 | 89.0 | 95.3 |
| + additional data | 160 GB | 8K | 100K | 94.0/87.7 | 89.3 | 95.6 |
| + pretrain longer | 160 GB | 8K | 300K | 94.4/88.7 | 90.0 | 96.1 |
| + pretrain even longer | 160 GB | 8K | 500K | 94.6/89.4 | 90.2 | 96.4 |
| BERT_LARGE (Books+Wiki) | 13 GB | 256 | 1M | 90.9/81.8 | 86.6 | 93.7 |
| XLNet_LARGE (Books+Wiki) | 13 GB | 256 | 1M | 94.0/87.8 | 88.4 | 94.4 |
| XLNet_LARGE (+ data) | 126 GB | 2K | 500K | 94.5/88.8 | 89.8 | 95.6 |

"Even our longest-trained model does not appear to overfit our data and would likely benefit from additional training" (§5).

**GLUE (§5.1; Table 5).** Two settings. *Single-task, dev* (fine-tune separately per task, no ensembling, median of 5 seeds): RoBERTa "achieves state-of-the-art results on **all 9** of the GLUE task development sets," using the same MLM objective and architecture as BERT_LARGE yet "consistently outperforms both BERT_LARGE and XLNet_LARGE." *Ensembles, test* (GLUE leaderboard, as of July 25, 2019): RoBERTa reaches state of the art on **4 of 9** tasks and the **highest average score to date (88.5)** — "especially exciting because RoBERTa does not depend on multi-task finetuning, unlike most of the other top submissions." Its leaderboard score of **88.5** matches the 88.4 reported by XLNet (Yang et al., 2019). (Two test-set entries use task-specific reformulations the paper flags as **not directly comparable to BERT**: QNLI adopts a pairwise-ranking formulation, and WNLI uses the reformatted SuperGLUE data with a margin-ranking loss that keeps only the positive examples — excluding over half the training set (§5.1); the single-task dev results below use the pure-classification QNLI setup, for direct comparison.) RoBERTa's single-task dev row (Table 5): MNLI 90.2/90.2, QNLI 94.7, QQP 92.2, RTE 86.6, SST 96.4, MRPC 90.9, CoLA 68.0, STS 92.4, WNLI 91.3.

**SQuAD (§5.2; Table 6).** RoBERTa uses **only the provided SQuAD training data** (no additional QA datasets), a "much simpler approach" than BERT/XLNet which augment. Dev set: SQuAD 1.1 — BERT_LARGE 84.1/90.9 (EM/F1), XLNet_LARGE 89.0/94.5, **RoBERTa 88.9/94.6**; SQuAD 2.0 — BERT_LARGE 79.0/81.8, XLNet_LARGE 86.1/88.8, **RoBERTa 86.5/89.4**. "On the SQuAD v1.1 development set, RoBERTa matches the state-of-the-art set by XLNet. On the SQuAD v2.0 development set, RoBERTa sets a new state-of-the-art, improving over XLNet by 0.4 points (EM) and 0.6 points (F1)." On the SQuAD 2.0 test leaderboard the single RoBERTa model (86.8/89.8) "outperforms all but one of the single model submissions, and is the top scoring system among those that do not rely on data augmentation" (the systems above it use external data, marked † in Table 6).

**RACE (§5.3; Table 7).** RACE is a reading-comprehension set of >28,000 passages and ≈100,000 questions from Chinese middle/high-school English exams (four options per question, long context). RoBERTa encodes each question+answer+passage candidate and predicts via the `[CLS]` representation (truncating QA pairs >128 tokens and the passage so the total ≤512). Test accuracy (Accuracy / Middle / High): BERT_LARGE 72.0/76.6/70.1, XLNet_LARGE 81.7/85.4/80.2, **RoBERTa 83.2/86.5/81.3** — state of the art on both middle- and high-school settings.

**Appendix pretraining hyperparameters (Table 9), RoBERTa_LARGE / RoBERTa_BASE:** layers 24/12, hidden 1024/768, FFN inner 4096/3072, attention heads 16/12, head size 64/64, dropout 0.1/0.1, attention dropout 0.1/0.1, warmup steps 30k/24k, peak LR 4e-4/6e-4, batch 8k/8k, weight decay 0.01/0.01, max steps 500k/500k, LR decay linear, Adam $`\epsilon`$ 1e-6, $`\beta_1`$ 0.9, $`\beta_2`$ 0.98, gradient clipping 0.0.

## Figures

The paper has no numbered figures.

## Key innovation
**A controlled demonstration that BERT was undertrained, and a tuned recipe that proves it.** RoBERTa changes no architecture; its contribution is the rigorous isolation of four training factors — (1) more data + bigger batches + longer training, (2) no NSP, (3) full-length sequences, (4) dynamic masking — plus the byte-level BPE, showing their combination lets the plain BERT masked-LM model reach state of the art on GLUE, SQuAD, and RACE and match/exceed XLNet. Two consequences set it apart: it **re-established the masked-LM objective as competitive** with the then-newer permutation/autoregressive objectives (raising the paper's own question of how much of the gap others reported reflected tuning and data rather than the objective itself — while noting those other methods "could also improve with more tuning", footnote 2); and it made **"is the baseline properly tuned?"** a standard methodological check. The supporting practical artefacts are the **CC-NEWS** corpus and the open FAIRSEQ model/code release.

## Lineage

**Grew out of**

- [BERT](src-bert-2018.md) (`devlin2019bert`; method). For: RoBERTa, an improved recipe for training BERT models, and the models trained with it. Kept: The architecture and the masked language modelling objective of BERT, and most of its training settings. Changed: The next sentence prediction objective is removed, the masks are drawn anew each time, and training uses longer full sequences, larger batches, more data and more steps. “We present a replication study of BERT pretraining (Devlin et al., 2019) that carefully measures the impact of many key hyperparameters and training data size.” (PDF p. 1)

**Line of research**

- Doubt about the need for next sentence prediction, which the recipe removes: Lample and Conneau 2019 (XLM), Yang et al. 2019 (XLNet), Joshi et al. 2019 (SpanBERT); named as a question that the paper then tests itself.

**Led to**

- [Sentence-BERT](src-sentence-bert-2019.md) (weights)

## Connections

- [src-bert-2018](src-bert-2018.md) (builds-on) BERT: RoBERTa keeps BERT's architecture and masked language modelling and changes the training: next sentence prediction is dropped, the masking pattern changes each time a text is shown, and training uses larger batches, more data and more time.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: RoBERTa, like BERT, is trained with the Adam optimiser. The authors found training very sensitive to one small constant in it, the epsilon term, and adjusted that constant for better or more stable results.
- [src-gpt-2-2019](src-gpt-2-2019.md) (uses) GPT-2: RoBERTa takes over GPT-2's way of splitting text, a byte-pair encoding that works on bytes and can therefore represent any input text, in place of the character-level vocabulary of BERT.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: RoBERTa keeps the architecture of BERT, which the paper describes as a transformer. The Transformer design therefore reaches RoBERTa through BERT.
- next-sentence-prediction (contrasts-with) Next sentence prediction: Next sentence prediction is BERT's second training task: deciding whether two text segments follow each other. RoBERTa compares training with and without it and leaves it out, since results stay equal or improve slightly.
- masked-language-model (applies) Masked language model: RoBERTa is trained by masked language modelling: some tokens of a text are hidden, and the model learns to predict them. The paper shows that this objective stays competitive with newer ones when the training is well designed.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The paper improves the first, broad training of a language model. For one set of tests, the authors then fine-tune it: they train it further, separately for each task, on the training examples of that task.
- [tokenization](../concepts/tokenization.md) (related) Tokenization: RoBERTa uses byte-pair encoding to split text into pieces. The authors favour an encoding that can handle any text, although it gave slightly worse results on some tasks.
- [transformer-lineage](../lineages/transformer-lineage.md) (treated-in) Transformer lineage: Shows the descent of this work among related ones.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (led-to) Sentence-BERT: A later paper whose core contribution grew out of this one.
- [src-bge-m3-2024](src-bge-m3-2024.md) (later-work) BGE-M3: A later paper that takes something from this work into its own.
- [src-c-pack-2023](src-c-pack-2023.md) (later-work) C-Pack: A later paper that takes something from this work into its own.
- [src-flashattention-2022](src-flashattention-2022.md) (later-work) FlashAttention: A later paper that takes something from this work into its own.
- [src-gpt-3-2020](src-gpt-3-2020.md) (later-work) GPT-3: A later paper that sets itself beside this work.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (later-work) HuggingGPT: A later paper that takes something from this work into its own.
- [src-lora-2021](src-lora-2021.md) (later-work) LoRA: A later paper that takes something from this work into its own.
- [src-rag-2020](src-rag-2020.md) (later-work) RAG: A later paper that sets itself beside this work.
- [src-t5-2019](src-t5-2019.md) (later-work) T5: A later paper that sets itself beside this work.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that takes something from this work into its own.

## Common confusions
- **RoBERTa is not a new architecture.** It is the *same* model as BERT (Transformer encoder, MLM pretraining); only the training procedure changed. "RoBERTa-Large" and "BERT-Large" have the same layer/width/head counts; RoBERTa-Large's extra parameters vs BERT-Large come almost entirely from the larger 50K byte-level BPE vocabulary (≈20M params), not from deeper/wider layers.
- **"Removing NSP hurts" (BERT) vs "removing NSP is fine" (RoBERTa).** BERT (Devlin et al., 2019) reported that ablating NSP degrades performance. RoBERTa's controlled comparison finds the opposite — removing NSP with the **DOC-SENTENCES / FULL-SENTENCES** format "matches or slightly improves" downstream tasks. The paper notes the original BERT ablation may have removed only the *loss term* while keeping the SEGMENT-PAIR input format, conflating two changes.
- **Dynamic vs static masking.** *Static* (original BERT): the mask is chosen once in preprocessing (with 10× data duplication so a sequence sees 10 masks across 40 epochs). *Dynamic* (RoBERTa): a fresh mask each time the sequence is seen. The gain from dynamic masking alone is small ("comparable or slightly better"); it matters most when training for many steps / large data.
- **160 GB is the *total* of five corpora, not one dataset.** The 160 GB+ is BookCorpus+Wiki (16 GB) + CC-NEWS (76 GB) + OpenWebText (38 GB) + Stories (31 GB). CC-NEWS specifically is the 76 GB news corpus the authors built.
- **GLUE "all 9 dev" vs "4/9 test."** RoBERTa is SOTA on all 9 GLUE *development* sets (single-task) but on the *test* leaderboard (ensembles) it is SOTA on 4 of 9 tasks while taking the top *average* (88.5). Don't conflate the two settings.
- **"Match or exceed," not "beats everything."** The abstract's careful claim is that RoBERTa "can match or exceed the performance of every model published after it" and that BERT's MLM objective "is competitive with" other recently proposed training objectives (XLNet's perturbed autoregressive language modeling among them) — not an unconditional win on every task/metric.

## Glossary terms
- **Dynamic masking** — re-generating which tokens are masked each time a sequence is fed to the model (vs BERT's single static mask fixed in preprocessing).
- **Next Sentence Prediction (NSP)** — BERT's auxiliary binary objective (do two segments follow each other?); RoBERTa removes it.
- **FULL-SENTENCES / DOC-SENTENCES** — input packed with contiguous full sentences up to 512 tokens, crossing (FULL) or not crossing (DOC) document boundaries; both drop NSP.
- **Byte-level BPE** — Byte-Pair Encoding over raw bytes (GPT-2 style), giving a 50K vocabulary that encodes any text with no "unknown" tokens.
- **CC-NEWS** — the 76 GB (post-filter) English news corpus (63M articles, Sept 2016 – Feb 2019) the authors collected from CommonCrawl News.
- **GLUE / SQuAD / RACE** — the three benchmark suites: general language understanding (9 tasks), extractive question answering (v1.1 always-answerable, v2.0 with unanswerable questions), and exam-style reading comprehension.
- **Perplexity (ppl)** — held-out masked-LM loss measure used to compare pretraining configs (lower is better; Table 3).

## Quotes
> We find that BERT was significantly undertrained, and can match or exceed the performance of every model published after it. *(Abstract, p.1)*

> Our modifications are simple, they include: (1) training the model longer, with bigger batches, over more data; (2) removing the next sentence prediction objective; (3) training on longer sequences; and (4) dynamically changing the masking pattern applied to the training data. *(Abstract, p.1)*

> We find that this setting outperforms the originally published BERT_BASE results and that removing the NSP loss matches or slightly improves downstream task performance, in contrast to Devlin et al. (2019). *(§4.2, p.5)*

> These results highlight the importance of previously overlooked design choices, and raise questions about the source of recently reported improvements. *(Abstract, p.1)*

## Open Questions
- The paper deliberately holds the **architecture fixed** ("Studying architectural changes, including larger architectures, is an important area for future work," §4 footnote 7) — how much further would the same tuning discipline push a larger or modified encoder?
- The data-size and data-diversity effects are **conflated** ("Our experiments conflate increases in data size and diversity," §5 footnote) — the paper cannot separate "more text" from "more varied text"; which matters more?
- DOC-SENTENCES slightly beat FULL-SENTENCES but were dropped for the variable-batch-size inconvenience — is any accuracy being left on the table by that pragmatic choice?
- RoBERTa "would likely benefit from additional training" even at 500K steps — where is the actual ceiling, and how does it trade against compute?

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [ingest] 2026-06-10 — ingested by Fable 5 (/auto-run ultracode Phase 2, queue p15). Source arXiv:1907.11692v1; citation_key `liu2019roberta` resolved (first author Yinhan Liu, Facebook AI, verified PDF p.1 + arXiv margin); 0 figures (table-only paper) → `## Figures` placeholder, `figures_manifest` omitted; Tables 1–7 + Appendix Table 9 transcribed verbatim. Tier-1 light review 8/8 pass (logged in `wiki/log.md`).
- [promote] 2026-06-10 — `draft → audit-passed`. Gate 1 (6 fresh-spawn theme-rounds R1–R6 + V-round disconfirmation) verdict **passed** (0 Critical, 1 Major + 2 Minor); Gate 2 cross-model (codex GPT-5) **VERDICT: CLEAN (mismatches=0)** over every number/identifier/attribution. Report: `_meta/audit-reports/2026-06-10-1617-src-roberta-2019.md`. The 1 Major (frontmatter `key_innovation` + the analogy both said dynamic masking re-randomises "every epoch"; the source §4.1 says "every time we feed a sequence to the model" — per-presentation, not per-epoch) and 2 Minor (CC6 "competitive with" scope broadened to the source's "other recently proposed training objectives … such as [XLNet]"; a WordPiece/character-level-BPE cross-page gloss added in §4.4) were all **source-verified and fixed pre-promotion**, so the page is clean at promotion.
- [promote] 2026-06-10 — `audit-passed → ai-verified`. Gate 3 (teaching/coherence/lineage) verdict **passed** (0 Critical/Major/Minor): tutor layer accurate (no simplification becomes wrong), all four epi/biostat analogies sound and flagged as analogies, `lineage: [devlin2019bert]` + `## Connections` links resolve, no contradiction with trusted pages (BERT page carries the reciprocal `led-to`; the NSP-finding difference is reported as the papers' own documented difference). Report: `_meta/audit-reports/2026-06-10-1617-src-roberta-2019-gate3.md`. The four AI-audit fields are written; `ai-verified` is the autonomous loop's ceiling (constitution v0.4).

</details>

