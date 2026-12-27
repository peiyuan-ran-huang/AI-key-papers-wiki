---
title: "Data augmentation"
type: concept
tags: [data-augmentation, CV, CNN, SSL, contrastive, self-supervised, regularization]
created: 2026-06-23
last_updated: 2026-12-24
status: cross-verified
sources: [chen2020simclr, krizhevsky2012imagenet, he2021mae]
audit_scope: facts-and-teaching
audited_on: 2026-07-21
audited_by: paper-audit-v0.10.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-07-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. It passed its last audit on 2026-07-21, under the wiki's earlier rule, which let a page pass with up to two major problems outstanding; minor problems and claims the checkers could not confirm may also remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Data augmentation

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the three `sources:` pages ([SimCLR](../sources/src-simclr-2020.md), [AlexNet](../sources/src-alexnet-2012.md), [MAE](../sources/src-mae-2021.md)). Where these three sources do not cover an aspect of the concept, it is named as an explicit gap in *Open questions* rather than asserted.

## TL;DR
Data augmentation is the practice of applying **label-preserving transformations** to training inputs — random crops, horizontal reflections, colour/intensity shifts — to enlarge and diversify the effective training set, classically as a defence against overfitting ([AlexNet](../sources/src-alexnet-2012.md)). In self-supervised learning its role changes from *regularizer* to *task definer*: in [SimCLR](../sources/src-simclr-2020.md) two augmented views of the same image *are* the learning signal (a positive pair), and the specific **composition** of random crop + colour distortion is what makes the contrastive task work. [MAE](../sources/src-mae-2021.md) is the instructive opposite case — its high-ratio masking does the work augmentation usually does, so MAE needs *minimal or no* conventional augmentation.

## 🎓 For the newcomer
- **Intuition.** A model that sees the same fixed training images over and over can simply memorise them — especially a network with many parameters relative to the data. Data augmentation fights this by feeding the model many *transformed* versions of each example that a human would still give the same label: a horizontally flipped cat is still a cat; a re-cropped or slightly recoloured photo is still the same object. The model is thereby forced to ignore nuisance variation (position, mirror orientation, illumination colour) instead of memorising pixels. [AlexNet](../sources/src-alexnet-2012.md) uses augmentation precisely this way — to reduce overfitting. A second, deeper use appears in [SimCLR](../sources/src-simclr-2020.md): there, two augmented copies of one image are *declared to be the same thing*, and the network learns by being trained to recognise that they match — so augmentation does not just regularize, it **defines** what the model is asked to learn.
- **Prerequisites.** [AlexNet](../sources/src-alexnet-2012.md) (the early large-scale use, for overfitting control); [contrastive-learning](contrastive-learning.md) (where augmented views become positive pairs); [self-supervised-learning](self-supervised-learning.md) (learning from unlabeled data via a pretext task); [SimCLR](../sources/src-simclr-2020.md) and [MAE](../sources/src-mae-2021.md) (the two self-supervised end points — augmentation-central vs augmentation-light).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). The SimCLR page already frames one strand for an epidemiologist: *choosing augmentations = choosing which nuisance variation to adjust away*. Telling the model "a crop and a colour-shift of the same photo are the *same* thing" is like deciding that two noisy measurements of one biomarker reflect the same underlying quantity — you are specifying the invariance you want the representation to respect. AlexNet's framing is a close cousin: re-expressing each record in equivalent, label-preserving forms so the analysis is forced to ignore the nuisance dimension. (Analogy only: there is no estimand or measurement-error model here — it is a structural parallel to encoding a known invariance, not a statistical procedure.)
- **Why it matters.** In [AlexNet](../sources/src-alexnet-2012.md), augmentation was an explicit countermeasure against overfitting that helped 60 million parameters generalise from 1.2 million images. Its conceptual importance grew with self-supervision — in [SimCLR](../sources/src-simclr-2020.md) the *composition* of augmentations is among the most decisive design choices, the thing that makes label-free representation learning competitive with supervised learning. The contrast with [MAE](../sources/src-mae-2021.md) (which barely uses augmentation) is itself a key lesson about *which* self-supervised paradigm relies on it.

## What it is — label-preserving transformation of inputs
Across all three sources, data augmentation means generating extra training inputs by applying transformations that **preserve the label** (or, in the self-supervised case, the identity of the source example). [AlexNet](../sources/src-alexnet-2012.md) uses it against overfitting: the training set is artificially enlarged with label-preserving transformations. The transformations recur across the three papers and fall into a few families:

- **Geometric** — random crops/translations and horizontal reflections (AlexNet, SimCLR; SimCLR applies a random crop *and resize back to the original size*).
- **Photometric / colour** — colour distortion or intensity shifts (AlexNet's PCA-based RGB alteration; SimCLR's random colour distortion).
- **Other** — Gaussian blur (SimCLR's third default transform); SimCLR's broader set of studied augmentation operators (its Fig 4) also includes rotation, cutout, Gaussian noise, and Sobel filtering.

Two threads run through these uses: augmentation as **regularizer** (AlexNet — enlarge the set, reduce overfitting) and augmentation as **task definer** (SimCLR — the augmented views *are* the learning signal). [MAE](../sources/src-mae-2021.md) is the case where conventional augmentation is largely *unnecessary*, because masking plays its role.

## How the vault's sources use it

### AlexNet (2012) — early large-scale augmentation, to reduce overfitting
[AlexNet](../sources/src-alexnet-2012.md) places data augmentation in its "Reducing overfitting" section, one of two countermeasures (the other is dropout) for a 60-million-parameter network on 1.2 million images. It uses **two distinct, computationally cheap forms** (the transformed images are generated on the CPU while the GPU trains on the previous batch, so they are described as essentially "free"):

1. **Image translations and horizontal reflections.** Random **224×224 patches (and their horizontal reflections)** are extracted from the 256×256 images, which the paper says increases the training set "by a factor of 2048" (the resulting examples being, of course, highly interdependent). At test time the network averages its softmax predictions over **ten patches**: the four corner patches and the centre patch, each plus its horizontal reflection.
2. **PCA-based RGB intensity alteration.** PCA is performed on the RGB pixel values across the training set; to each training image they add a multiple of the found principal components, with magnitudes proportional to the eigenvalues times a random scalar drawn from a zero-mean Gaussian with standard deviation 0.1, once per image per epoch. The stated rationale: object identity is invariant to changes in the intensity and colour of the illumination. This scheme reduces top-1 error "by over 1%".

The framing is squarely regularization — augmentation lets the large network generalise rather than memorise.

### SimCLR (2020) — augmentation as the heart of contrastive self-supervision
In [SimCLR](../sources/src-simclr-2020.md), a stochastic data-augmentation module is the **first** of the framework's four components, and the paper's headline finding is that *the composition of augmentations is what defines a good contrastive prediction task*. The default policy sequentially applies three transformations: **random crop + resize** (back to the original size, including a flip), **random colour distortion**, and **random Gaussian blur**. Two augmented views $`\tilde{x}_i, \tilde{x}_j`$ of the same image form a **positive pair** — the model is trained to recognise that they belong together while pushing apart views of other images.

Four findings from the SimCLR page bear directly on augmentation:

- **Composition is crucial — especially crop + colour.** No single transformation suffices; composing two raises representation quality sharply, with **random crop + colour distortion** standing out. The paper's explanation is a "shortcut": most crops of one image share a similar colour histogram, so the network can match views using colour statistics alone unless colour distortion is composed in (forcing it to use content instead).
- **Contrastive learning needs *stronger* augmentation than supervised learning.** As colour-distortion strength rises, the *unsupervised* model improves while the *supervised* model flat-lines or degrades — augmentation that does not help supervised learning can still help contrastive learning considerably.
- **The projection head discards augmentation-related information on purpose.** SimCLR keeps the representation $`h`$ *before* the nonlinear projection head, because the projected $`z`$ is trained to be invariant to the applied augmentation and so discards information (colour, orientation) that is useful downstream — verified by training classifiers to predict which transformation was applied (the representation $`h`$ retains far more such information than $`g(h)`$).
- **Augmentation defines the *invariances*.** Because the loss demands agreement between two augmented views, the choice of augmentation is, in effect, the choice of what the representation should be invariant to.

So in SimCLR, augmentation is not a side technique — it is the mechanism that creates the supervisory signal. This is the link to [contrastive-learning](contrastive-learning.md): the positive pair *is* a pair of augmentations.

### MAE (2021) — the augmentation-light counter-case
[MAE](../sources/src-mae-2021.md) is the instructive opposite. Its data-augmentation ablation finds that MAE works with **crop-only** augmentation, and even decently with *no* augmentation at all — unlike contrastive methods, which depend heavily on augmentation. The paper's explanation is that **random masking mainly performs the role of augmentation**: each iteration's random subset of visible patches is itself a fresh "view", so a high-ratio (default 75%) random masking already supplies the variation that contrastive methods get from explicit transforms. In this sense MAE's aggressive masking can be read as an extremely strong augmentation built into the pretext task — though the MAE page frames masking as *reconstruction-based / generative* self-supervision, distinct from the *contrastive* augmentation-of-views in SimCLR. (The "masking *is* augmentation" reading is supported by the MAE page's own ablation note; treat the equivalence as illustrative rather than a formal claim.)

## Common confusions
- **Regularizer vs task-definer.** In [AlexNet](../sources/src-alexnet-2012.md) augmentation is a regularizer (enlarge the data, reduce overfitting). In [SimCLR](../sources/src-simclr-2020.md) it is the *definition of the task* (two augmented views form the positive pair). Same family of transforms, very different roles — do not assume augmentation always means "just more data".
- **Crop + colour is not interchangeable with any pair.** [SimCLR](../sources/src-simclr-2020.md)'s key ablation finding is specific: it is **random crop combined with colour distortion** that stands out, partly because colour distortion removes the colour-histogram shortcut. A generic "use two augmentations" misses the point.
- **Contrastive augmentation strength ≠ supervised augmentation strength.** [SimCLR](../sources/src-simclr-2020.md) shows contrastive learning benefits from *stronger* augmentation than supervised learning; augmentation tuned for a supervised classifier is not automatically right for contrastive pre-training.
- **MAE is not augmentation-driven.** Unlike [SimCLR](../sources/src-simclr-2020.md) and contrastive methods generally, [MAE](../sources/src-mae-2021.md) needs little or no conventional augmentation because high-ratio masking plays that role. Don't carry over from SimCLR to MAE the intuition that self-supervision needs heavy augmentation — it is exactly the contrast the MAE page draws.
- **AlexNet's two augmentation forms are distinct.** The crop/reflection scheme (a ×2048 set enlargement, ten-patch test-time averaging) and the PCA-based RGB intensity alteration ("over 1%" top-1 reduction) are separate techniques with separate effects; they are sometimes conflated as "AlexNet's augmentation".

## Connections

- [src-alexnet-2012](../sources/src-alexnet-2012.md) (grounded-in) AlexNet: The paper is the source for the classic use: shifted, mirrored or recoloured copies of the training images enlarge the data set while the labels stay valid. This reduces overfitting, where a network fits its training examples too closely.
- [src-mae-2021](../sources/src-mae-2021.md) (grounded-in) MAE: The paper is the source for the opposite case: a network that learns by rebuilding hidden parts of images works well with cropping alone, because hiding different parts each time already yields new training samples.
- [src-simclr-2020](../sources/src-simclr-2020.md) (grounded-in) SimCLR: The paper shows augmentation as the core of the training task: two altered copies of one image form the pair to be matched, and combining random cropping with changes of colour proved crucial for good results.
- [dropout](dropout.md) (contrasts-with) Dropout: Both can reduce overfitting. Dropout temporarily switches off parts of the network during training, while data augmentation varies the training examples and leaves the network as it is.
- [contrastive-learning](contrastive-learning.md) (related) Contrastive learning: In one common form of contrastive learning, two altered views of an image make a matching pair. The chosen alterations encourage the model to overlook those differences.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: Augmentation can create a self-supervised task by making altered views for a model to match. Another self-supervised task asks the model to reconstruct hidden input and can work with little additional augmentation.

## Open questions (declared gaps — not grounded in the three `sources:`)
- **No standalone formal taxonomy.** None of the three pages gives a general, dedicated definition or taxonomy of data augmentation; each defines the transforms within its own architecture. A boxed general definition is therefore not grounded by a single source here.
- **Augmentation in NLP / other modalities.** These three sources are all vision papers; data augmentation in language, audio, or other modalities is not grounded here. ([MAE](../sources/src-mae-2021.md) compares its masking with BERT's, but BERT's text masking is not the subject of these pages.)
- **Learned / automated augmentation policies.** [SimCLR](../sources/src-simclr-2020.md) reports that AutoAugment did *not* beat its simple strong crop+colour policy, but the AutoAugment / RandAugment line of learned augmentation policies is not itself described by these sources.
- **The "masking = augmentation" equivalence** is asserted only as the MAE page's own ablation observation ("random masking *mainly performs* the role of augmentation"); whether masking is *formally* a kind of augmentation, versus a distinct generative pretext, is not settled by these three sources and is treated here as illustrative.
- **Augmentation for non-natural images.** Whether SimCLR/AlexNet-style colour/crop augmentations transfer to domains where colour or intensity is itself diagnostic (e.g. medical imaging — flagged on the SimCLR page's health-research bridge) is a domain-specific open question, not answered by these sources.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — page created at `status: draft` (`/auto-run` item 3). Resolves the [data-augmentation](data-augmentation.md) forward-reference from contrastive-learning. Source-grounded in chen2020simclr, krizhevsky2012imagenet, he2021mae; verbatim blockquotes omitted (paraphrase + wikilink). Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run audit log.
- 2026-06-25 — promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path (`paper-audit` v0.7.0, ADR 0010). Source-grounding gate **passed** (grounding-id `a63a491f28aa`) + Gate-3 teaching/coherence **passed** (gate3-id `c17cc4c5d9be`); cross-model **inherited as `provenance-chain`** from the cited `ai-verified` source pages (no genuine GPT pass — honest-labeling). Audited by the Phase-3 ultracode Workflow `wf_4b5448e6-98e`. Report: `_meta/audit-reports/2026-06-25-data-augmentation-nonsource-audit.md`.

</details>

