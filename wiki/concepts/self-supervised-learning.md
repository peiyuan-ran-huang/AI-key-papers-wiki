---
title: "Self-supervised learning"
type: concept
tags: [SSL, self-supervised, contrastive, pretraining, MLM, NLP, CV, transformer]
created: 2026-06-23
last_updated: 2026-12-09
status: cross-verified
sources: [devlin2019bert, radford2018gpt, chen2020simclr, he2020moco, he2021mae]
audit_scope: facts-and-teaching
audited_on: 2026-11-04
audited_by: paper-audit-v0.10.1
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-11-04
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Self-supervised learning

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the `/paper-query` "compound the answer back" design); it cleared the non-source audit path (source-grounding gate + Gate 3). Every claim is grounded in the five `sources:` pages — [BERT](../sources/src-bert-2018.md), [GPT-1](../sources/src-gpt-1-2018.md), [SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md), and [MAE](../sources/src-mae-2021.md) — and no factual claim is asserted beyond them; what these sources do not ground is listed under *Open questions*.

## TL;DR
Self-supervised learning (SSL) learns useful representations from **unlabelled** data by manufacturing a supervisory signal out of the data itself — there are no human labels, but the model is given a *pretext* task whose "answer" is recoverable from the input. The two recurring ways to do this in these sources are **predict a held-out / corrupted part of the input** (next-word prediction in [GPT-1](../sources/src-gpt-1-2018.md); masked-token prediction in [BERT](../sources/src-bert-2018.md); masked-pixel reconstruction in [MAE](../sources/src-mae-2021.md)) and **contrast augmented views** of the same example against other examples ([SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md)). The learned representation is then transferred to downstream tasks, typically by [fine-tuning](fine-tuning.md) (or a frozen-feature linear classifier).

## 🎓 For the newcomer

- **Intuition.** Labelled data is scarce and expensive; raw unlabelled data (text, images) is essentially unlimited. SSL's core trick is to *create* a learning signal from unlabelled data by hiding or distorting part of it and asking the model to recover what was hidden — or by asking the model to recognise that two distorted copies of the same thing belong together. Because the "correct answer" is just another part of the same unlabelled input, no human annotation is needed. After this generic pre-training, the model's internal representation turns out to be useful for many specific tasks. Two concrete recipes appear across these sources: (1) *fill in the blank* — [BERT](../sources/src-bert-2018.md) hides 15% of the words and predicts them from both sides; [GPT-1](../sources/src-gpt-1-2018.md) predicts the next word from the words before it; [MAE](../sources/src-mae-2021.md) hides ~75% of an image's patches and reconstructs the missing pixels; and (2) *agree with yourself* — [SimCLR](../sources/src-simclr-2020.md) and [MoCo](../sources/src-moco-2019.md) make two random augmentations of one image map to nearby representations while pushing apart augmentations of other images.

- **Prerequisites.**
  - [fine-tuning](fine-tuning.md) — the standard way SSL pre-training is *used*: pre-train once on unlabelled data, then adapt to a labelled downstream task. (In these sources, [BERT](../sources/src-bert-2018.md) and [GPT-1](../sources/src-gpt-1-2018.md) fine-tune all parameters; [SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md), and [MAE](../sources/src-mae-2021.md) also use a *linear-probe* protocol — a linear classifier on frozen features.)
  - [contrastive-learning](contrastive-learning.md) — one SSL family (positive vs negative pairs); the mechanism behind [SimCLR](../sources/src-simclr-2020.md) and [MoCo](../sources/src-moco-2019.md).
  - [language-model](language-model.md) — the next-token / masked-token objectives that make language-model pre-training a form of SSL ([GPT-1](../sources/src-gpt-1-2018.md) autoregressive; [BERT](../sources/src-bert-2018.md) masked).
  - [data-augmentation](data-augmentation.md) — random image transformations (crop, colour distortion, blur); in the contrastive methods these *define* the pretext task (two augmentations of one image are the "positive pair").
  - [attention](attention.md) and [self-attention](self-attention.md) — the operation inside the Transformer encoders/decoders used by [BERT](../sources/src-bert-2018.md), [GPT-1](../sources/src-gpt-1-2018.md), and [MAE](../sources/src-mae-2021.md).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities).
  - *Predict-the-held-out-part SSL ≈ self-supervised imputation.* Deliberately holding out part of the data and learning to predict it from what remains is **analogous to** imputing a missing covariate from the other observed variables (e.g. MICE). The difference, drawn from the sources: [BERT](../sources/src-bert-2018.md) *deliberately* creates the missingness (masks 15% at random) as a *training signal*, and [MAE](../sources/src-mae-2021.md) does the same in pixel space (masks ~75%) with an MSE reconstruction loss — these are reusable-representation learners, not principled imputation models. *(Analogy only.)*
  - *Contrastive SSL ≈ conditional logistic regression for a matched set.* The [SimCLR](../sources/src-simclr-2020.md) page frames its NT-Xent loss as **conditional logistic regression for a 1-to-many matched set**: a "positive pair" (two augmentations of one image) is a *matched case*, the other augmented images in the batch are its *matched controls*, and the model must assign the highest compatibility to the true match. *(Analogy only — illuminating, not an identity: there is **no exposure/outcome here and no inference target**, the "score" is a fixed cosine similarity with no free coefficient being estimated, and matching is by augmentation rather than by design. It is a structural parallel to the matched-set likelihood, not an epidemiological claim — the same boundary [contrastive-learning](contrastive-learning.md) draws.)*

- **Why it matters.** SSL is the paradigm behind the "pre-train once, adapt everywhere" shift in both NLP and computer vision. In language, [GPT-1](../sources/src-gpt-1-2018.md) and [BERT](../sources/src-bert-2018.md) showed that one generically pre-trained model could be fine-tuned to beat task-specific architectures across a benchmark suite. In vision, [MoCo](../sources/src-moco-2019.md) reported its unsupervised features, **when fine-tuned**, *outperforming* ImageNet-supervised pre-training on 7 detection/segmentation tasks, and [MAE](../sources/src-mae-2021.md) reported self-supervised pre-training beating supervised pre-training on transfer — the [MoCo](../sources/src-moco-2019.md) page calls this "the vision analogue of what GPT/BERT had done for NLP." *(The breadth of this paradigm shift beyond these five papers is wider context, declared as a gap below.)*

## What it is — a supervisory signal built from the data itself

The unifying idea across these five sources is that the *label* comes from the data, not from a human. The [GPT-1](../sources/src-gpt-1-2018.md) page states this most directly: its autoregressive language-modelling objective is "a form of *self-supervision* — labels come from the data itself." The [BERT](../sources/src-bert-2018.md), [MAE](../sources/src-mae-2021.md), [SimCLR](../sources/src-simclr-2020.md), and [MoCo](../sources/src-moco-2019.md) pages all describe learning from *unlabelled* data via a pretext task and then transferring the learned representation. The [MAE](../sources/src-mae-2021.md) page gives the general formulation it shares with NLP pre-training: "[removing] a portion of the data and [learning] to predict the removed content."

Within these sources, SSL splits into two broad strategies.

### Strategy 1 — predict a held-out or corrupted part of the input

- **Autoregressive language modelling ([GPT-1](../sources/src-gpt-1-2018.md)).** Generative pre-training trains a [Transformer](../sources/src-transformer-2017.md) decoder as an ordinary left-to-right language model on an unlabelled corpus (BooksCorpus), maximising the next-token likelihood $`L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)`$. Each token may attend only to *earlier* tokens (masked self-attention). The pre-trained model is then adapted to each task by discriminative [fine-tuning](fine-tuning.md) with task-aware input transformations.

- **Masked language modelling ([BERT](../sources/src-bert-2018.md)).** BERT pre-trains a [Transformer](../sources/src-transformer-2017.md) *encoder* on unlabelled text with a **masked language model**: it masks 15% of the WordPiece tokens at random and predicts each from both its left and right context, and — preserving the page's qualifier — it predicts **only** the masked words, not the whole input. The masking device exists because a standard deep bidirectional language model cannot be trained directly: "bidirectional conditioning would allow each word to indirectly 'see itself', and the model could trivially predict the target word in a multi-layered context." (BERT adds a second self-supervised objective, next-sentence prediction.)

- **Masked image modelling ([MAE](../sources/src-mae-2021.md)).** MAE ports BERT's mask-and-predict idea to images: mask a large random fraction of patches (default **75%**) and reconstruct the missing **pixels**, with an MSE loss computed **only on masked patches** (the [MAE](../sources/src-mae-2021.md) page notes this is "as in BERT"). The masking ratio is far higher than BERT's 15% because, per the source, images are spatially redundant — a missing patch is recoverable from its neighbours — so the task must hide *most* of the image to demand holistic understanding. MAE's encoder sees only the visible ~25% of patches; a lightweight decoder reconstructs and is discarded after pre-training.

### Strategy 2 — contrast augmented views

The contrastive family learns by comparison rather than reconstruction. Both [SimCLR](../sources/src-simclr-2020.md) and [MoCo](../sources/src-moco-2019.md) use [data-augmentation](data-augmentation.md) to make two distorted "views" of the *same* image a **positive pair**, treat other images' views as **negatives**, and train the encoder so a query's representation is close to its positive and far from its negatives — a softmax over similarities (NT-Xent in SimCLR, InfoNCE in MoCo). This is one SSL family, treated in depth on the [contrastive-learning](contrastive-learning.md) page. The two papers differ in how they supply enough negatives:

- **[SimCLR](../sources/src-simclr-2020.md)** uses a **large batch** so the other $`2(N-1)`$ augmented examples in the batch serve as negatives (no memory bank), plus a learnable nonlinear projection head (discarded after pre-training) and a composition of crop + colour + blur augmentations.
- **[MoCo](../sources/src-moco-2019.md)** casts contrastive learning as **dictionary look-up** and decouples the negative count from the batch size with a **queue** of recent mini-batches whose keys are encoded by a **momentum-updated** key encoder (so the dictionary is both large and consistent).

## How the vault's sources use SSL — at a glance

| Source | Modality | Pretext task | SSL strategy | How transferred |
|---|---|---|---|---|
| [GPT-1](../sources/src-gpt-1-2018.md) | text | next-token prediction (autoregressive LM) | predict held-out part | discriminative fine-tuning |
| [BERT](../sources/src-bert-2018.md) | text | masked-token prediction (MLM) + NSP | predict corrupted part | fine-tune all parameters |
| [MAE](../sources/src-mae-2021.md) | images | reconstruct masked pixels (~75% masked) | predict held-out part | fine-tune / linear probe |
| [SimCLR](../sources/src-simclr-2020.md) | images | contrast augmented views (NT-Xent, large batch) | contrast views | linear probe / fine-tune |
| [MoCo](../sources/src-moco-2019.md) | images | contrast augmented views (InfoNCE, queue + momentum) | contrast views | linear probe / fine-tune |

A note on the contrastive-vs-reconstructive split *within* vision SSL: the [MAE](../sources/src-mae-2021.md), [SimCLR](../sources/src-simclr-2020.md), and [MoCo](../sources/src-moco-2019.md) pages all stress that self-supervised is not a synonym for contrastive; the [MoCo](../sources/src-moco-2019.md) page puts it as "Self-supervised" ≠ "contrastive." MAE is *generative/reconstructive* (no negatives, minimal augmentation); SimCLR and MoCo are *contrastive* (need negatives and heavy augmentation). They report a quality trade-off: MAE's features are *less linearly separable* (lower linear-probe accuracy) but *stronger under fine-tuning/transfer*, while contrastive methods favour linear separability.

## Common confusions
- **"Self-supervised" ≠ "contrastive."** Contrastive learning ([SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md)) is *one* SSL family; the predict-the-held-out-part methods ([BERT](../sources/src-bert-2018.md), [GPT-1](../sources/src-gpt-1-2018.md), [MAE](../sources/src-mae-2021.md)) are SSL without being contrastive. The [MAE](../sources/src-mae-2021.md) / [SimCLR](../sources/src-simclr-2020.md) / [MoCo](../sources/src-moco-2019.md) pages all flag this explicitly.
- **SSL (pre-training paradigm) vs the specific objective.** "Self-supervised" names *where the label comes from* (the data itself), not a single algorithm. Masked LM ([BERT](../sources/src-bert-2018.md)), autoregressive LM ([GPT-1](../sources/src-gpt-1-2018.md)), masked-image modelling ([MAE](../sources/src-mae-2021.md)), and contrastive view-matching ([SimCLR](../sources/src-simclr-2020.md)/[MoCo](../sources/src-moco-2019.md)) are all SSL but are different objectives.
- **Masked LM vs autoregressive LM** (both SSL, both on text). [BERT](../sources/src-bert-2018.md)'s MLM predicts masked tokens from *both* directions (good for understanding); [GPT-1](../sources/src-gpt-1-2018.md)'s autoregressive LM predicts the *next* token from earlier tokens only (left-to-right). See the BERT-vs-GPT distinction on the [BERT](../sources/src-bert-2018.md) and [GPT-1](../sources/src-gpt-1-2018.md) pages.
- **Masking ratio is not universal.** [BERT](../sources/src-bert-2018.md) masks 15% of *tokens*; [MAE](../sources/src-mae-2021.md) masks ~75% of *image patches* — the [MAE](../sources/src-mae-2021.md) page attributes the difference to images' spatial redundancy vs text's information density. Do not assume one number transfers across modalities.
- **SSL pre-training vs supervised pre-training.** The vision SSL papers report SSL features matching or *beating* supervised pre-training: [SimCLR](../sources/src-simclr-2020.md) **at 4× width** matches a supervised ResNet-50 under linear evaluation (76.5% top-1; SimCLR's own standard-width ResNet-50 reaches 69.3% top-1, 6.8% behind supervised), [MoCo](../sources/src-moco-2019.md), **when fine-tuned**, outperforms supervised pre-training on 7 detection/segmentation tasks, and [MAE](../sources/src-mae-2021.md) beats supervised pre-training on transfer — these are claims *at publication* on the stated benchmarks, not a blanket "SSL is always better."

## Connections
- [contrastive-learning](contrastive-learning.md) (see-also) — the contrastive SSL family ([SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md)) is one branch of SSL; that page treats the positive/negative-pair mechanism in depth.
- [src-bert-2018](../sources/src-bert-2018.md) (see-also) — masked-language-modelling SSL on text (predict masked tokens from both sides).
- [src-gpt-1-2018](../sources/src-gpt-1-2018.md) (see-also) — autoregressive-language-modelling SSL on text (predict the next token); its page states the LM objective is itself a form of self-supervision.
- [src-mae-2021](../sources/src-mae-2021.md) (see-also) — masked-image-modelling SSL (reconstruct ~75%-masked pixels, loss only on masked patches; "similar to BERT").
- [src-simclr-2020](../sources/src-simclr-2020.md) (see-also) — contrastive SSL via large-batch NT-Xent + augmentation + projection head.
- [src-moco-2019](../sources/src-moco-2019.md) (see-also) — contrastive SSL via a queue + momentum encoder (contrastive learning as dictionary look-up).
- [language-model](language-model.md) (see-also) — language-model objectives (autoregressive, masked) are the text instantiations of SSL.
- [fine-tuning](fine-tuning.md) (see-also) — the predominant way SSL-pretrained models are transferred to downstream tasks.
- [data-augmentation](data-augmentation.md) (see-also) — in the contrastive methods, augmentation *defines* the pretext task (positive pairs).

## Open questions (declared gaps — not grounded in the five `sources:`)
- **No standalone definitional source.** None of the five pages is a dedicated treatise on SSL; each defines self-supervision within its own architecture. A general, source-backed boxed definition (and a precise history of the term "self-supervised learning") is **not** grounded by these pages.
- **Joint-embedding / self-distillation SSL** (BYOL, SimSiam, SwAV, DINO) is mentioned only in passing. The [MAE](../sources/src-mae-2021.md) page groups BYOL and DINO with SimCLR and MoCo as "contrastive **and related**" methods and notes that BYOL and DINO "are not strictly contrastive: they drop negative pairs"; the [SimCLR](../sources/src-simclr-2020.md) page says its projection head and strong crop+colour augmentation were adopted by "the contrastive MoCo v2 and the *negative-free* self-distillation/clustering methods BYOL, SimSiam, and SwAV"; the [MoCo](../sources/src-moco-2019.md) page mentions only the "momentum-target line (BYOL, etc.)". Their mechanisms are not grounded here.
- **Pretext-task taxonomy beyond these five.** Earlier hand-designed pretext tasks (jigsaw, rotation prediction, colourization, relative-patch prediction) are listed as background on the [SimCLR](../sources/src-simclr-2020.md) page but are not themselves grounded sources here; "denoising autoencoder" (the classical family MAE belongs to) likewise is referenced, not paged.
- **Why linear-probe vs fine-tuning rank SSL methods differently** is raised as an open question on both the [MAE](../sources/src-mae-2021.md) and [SimCLR](../sources/src-simclr-2020.md) pages; the "right" metric for representation quality is debated and not resolved by these sources.
- **Quantitative cross-method comparison.** These sources do not share a single benchmark table that ranks masked-LM, autoregressive-LM, masked-image, and contrastive SSL against each other on one axis; the modality and protocol differences (text vs image; fine-tune vs linear probe) make a single number unavailable from these pages.
- **Health-research bridge.** The [SimCLR](../sources/src-simclr-2020.md) and [MAE](../sources/src-mae-2021.md) pages each raise (as their own open questions) whether SSL pre-training on large *unlabelled* medical-imaging corpora could cut the labelled-data burden in clinical CV — a domain-specific question their natural-image experiments do not answer.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [self-supervised-learning](self-supervised-learning.md) forward-reference from contrastive-learning. Source-grounded in devlin2019bert, radford2018gpt, chen2020simclr, he2020moco, he2021mae; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `abf866ef89c5`) + Gate-3 teaching/coherence **passed** (gate3-id `32d0343fa156`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-self-supervised-learning-nonsource-audit.md`.

</details>

