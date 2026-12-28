---
title: "Contrastive learning"
type: concept
tags: [contrastive-learning, self-supervised, SSL, representation-learning, embedding-space, multimodal]
created: 2026-06-23
last_updated: 2026-12-27
status: cross-verified
sources: [chen2020simclr, he2020moco, radford2021clip, li2022blip]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Contrastive learning

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages. The claims are drawn from the four `sources:` pages; where these pages do not ground the broader theory or the pre-2019 history of contrastive learning, that gap is **declared** in *Open questions*, never filled from outside.

## TL;DR
Contrastive learning trains a model to pull **matching ("positive") pairs** close together in a representation space while pushing **non-matching ("negative") pairs** apart, via a softmax-over-similarities loss. The vault grounds it in two guises: **single-image self-supervision** — [SimCLR](../sources/src-simclr-2020.md) and [MoCo](../sources/src-moco-2019.md) contrast two augmented *views of the same image* — and **cross-modal alignment** — [CLIP](../sources/src-clip-2021.md) contrasts an image against its caption, and [BLIP](../sources/src-blip-2022.md) uses it as one of three training objectives.

## 🎓 For the newcomer
- **Intuition.** Suppose you have no labels, only raw images. You can still create a learning signal: take one image, make two randomly distorted copies of it (a crop, a colour shift), and declare *those two copies should look alike to the model*, while copies made from **other** images should look **different**. Train a network so that the two copies of the same image land at nearby points in its internal "embedding" space and copies of different images land far apart. The model is forced to discover what makes an image *itself* (its content) versus incidental detail (exact crop, colour) — and that turns out to be a strong, transferable representation. Swap "two copies of one image" for "an image and its caption" and the same idea aligns vision with language ([CLIP](../sources/src-clip-2021.md)).
- **Prerequisites.** [embedding-space](embedding-space.md) (vectors whose distances mean similarity); [softmax](softmax.md) (turns similarity scores into a probability distribution); [data-augmentation](data-augmentation.md) (how the positive pair is generated for image-only methods); [self-supervised-learning](self-supervised-learning.md) (learning without human labels, the family that SimCLR and MoCo belong to).
- **Analogy** (grounded in the owner's field — it *illuminates*, it is **not** an identity). [MoCo](../sources/src-moco-2019.md)'s loss is a **(K+1)-way softmax** that must pick the one true positive key out of one positive + K negatives. That is structurally like **conditional logistic regression on a 1:K matched case–control set**: within each matched stratum, the model assigns probability to which candidate is the "true" partner, and only *relative* comparisons within the set matter (the matching/stratification cancels nuisance structure). More negatives ≈ more controls per case → a sharper contrast. (Analogy only: there is no exposure/outcome here and no inference target — it is a structural parallel to the matched-set likelihood, not an epidemiological claim.)
- **Why it matters.** Contrastive learning is one way to learn good representations of images **without** hand labels. On ImageNet, a linear classifier on the features of a four times wider [SimCLR](../sources/src-simclr-2020.md) network matched a supervised ResNet-50. After fine-tuning, features pre-trained with [MoCo](../sources/src-moco-2019.md) did better than supervised pre-training on 7 detection and segmentation tasks. [CLIP](../sources/src-clip-2021.md) trained with the same kind of objective on 400 million pairs of image and text, and could then sort images into classes described only in words. For images, contrastive learning is one of the two main branches of modern self-supervised learning; the other hides part of a picture and learns to rebuild it, as [MAE](../sources/src-mae-2021.md) does.

```mermaid
flowchart TB
  A["One picture"] --> V1["View 1: altered at random"]
  A --> V2["View 2: altered at random"]
  B["Other pictures in the batch"] --> N["Their altered views"]
  V1 --> E["Same network: each view becomes a vector"]
  V2 --> E
  N --> E
  E --> P["Views 1 and 2: pull together"]
  E --> Q["View 1 and other pictures' views: push apart"]
```

*An arrow means that what stands at its start is turned into, or used in, what stands at its end. The drawing follows [SimCLR](../sources/src-simclr-2020.md), seen from view 1; every other view takes its turn in the same way (a batch is the set of pictures handled in one step). Left out: the small extra network on whose output the loss is calculated, the softmax loss itself, the queue and the second, slowly changing network of [MoCo](../sources/src-moco-2019.md), and [CLIP](../sources/src-clip-2021.md), where the pair is an image and its text and each kind has its own network.*

## The core mechanism
Across all four papers the recipe is the same in spirit: encode items into vectors, then optimise a loss that **maximises agreement (similarity) for positive pairs against negatives**. The differences are *what counts as a positive pair* and *where the negatives come from*.

- **Positives.** For [SimCLR](../sources/src-simclr-2020.md) and [MoCo](../sources/src-moco-2019.md), a positive pair is two differently-augmented views of the **same image** (the pretext task of *instance discrimination* — each image is effectively its own class). For [CLIP](../sources/src-clip-2021.md), a positive pair is an **image and its real caption**. For [BLIP](../sources/src-blip-2022.md), its image–text contrastive (ITC) objective likewise aligns an image with its matching text.
- **Negatives.** Everything else in the comparison set: the views of other images, from the same batch (SimCLR) or from a queue (MoCo), the other texts and images of the batch (CLIP), or non-matching pairs of image and text (BLIP).
- **The score.** Similarity is a (typically cosine) dot product of L2-normalised embeddings, divided by a **temperature** τ that controls how sharply the softmax weights hard negatives, then fed through a softmax.

## How the negatives are sourced — SimCLR vs MoCo
A good contrastive signal needs **many** negatives, and the two image-only papers solve this differently — this contrast is one of the most instructive in the vault:

- **[SimCLR](../sources/src-simclr-2020.md) — big batch, in-batch negatives.** Negatives are simply the other augmented examples in the current mini-batch; SimCLR does not sample them explicitly. To get enough, it uses very large batches (up to 8192, giving thousands of negatives per positive). Its loss is **NT-Xent** (normalised temperature-scaled cross-entropy). SimCLR also showed two influential findings: **strong data augmentation** (especially random crop + colour distortion) defines the task and matters more than for supervised learning, and a **nonlinear projection head** improves the representation — with the representation *before* the head used for downstream tasks.
- **[MoCo](../sources/src-moco-2019.md) — a queue + a momentum encoder.** MoCo casts contrastive learning as **dictionary look-up** and decouples the number of negatives from the batch size by keeping a **queue** of keys encoded by recent mini-batches (default 65,536). To keep those queued keys consistent despite the encoder changing during training, the key encoder is a **momentum (exponential-moving-average) copy** of the query encoder (default coefficient m = 0.999). MoCo's loss is **InfoNCE**, a (K+1)-way softmax.

MoCo's hypothesis is that a dictionary should be *large and consistent*. Seen this way (*this page's reading*), negatives from the current batch, as in SimCLR, are consistent, but their number is tied to the batch size. MoCo's queue frees the number from the batch size and needs the momentum encoder to keep the keys consistent.

## Cross-modal contrastive learning — CLIP and BLIP
[CLIP](../sources/src-clip-2021.md) applies the same machinery **across modalities**: given a batch of N (image, text) pairs it predicts which of the N×N possible image–text pairings actually occurred, maximising similarity for the N true pairs and minimising it for the N²−N wrong ones, with a **symmetric cross-entropy loss** over the similarity scores. CLIP deliberately *simplified* ConVIRT, an earlier method for medical images and their texts — a single random-square-crop augmentation and a **linear** (not nonlinear) projection — and scaled instead, training on 400M web pairs. [BLIP](../sources/src-blip-2022.md) uses an image–text contrastive (ITC) objective as **one of three** jointly-optimised objectives (alongside image–text matching and language modeling), adopting the momentum-encoder + soft-label design from ALBEF rather than inventing the contrastive form.

## The loss family — one idea, several names
[SimCLR](../sources/src-simclr-2020.md)'s NT-Xent, [MoCo](../sources/src-moco-2019.md)'s InfoNCE, and the multi-class **N-pair loss** are instances of the *same* softmax-over-negatives idea — neither SimCLR nor MoCo invented the form. The [CLIP](../sources/src-clip-2021.md) paper gives the history of the loss as far as its authors know it: it was first introduced as the N-pair loss (Sohn, 2016), became popular as InfoNCE (Oord et al., 2018) and was adapted to pairs of image and text in medical imaging by ConVIRT (Zhang et al., 2020). CLIP itself is a simplified, scaled-up version of ConVIRT. SimCLR gave the normalised, temperature-scaled form the name NT-Xent and studied what makes it work; the form itself had been used before (Sohn, 2016; Wu et al., 2018; Oord et al., 2018).

## Common confusions
- **"Self-supervised" ≠ "contrastive."** Contrastive methods ([SimCLR](../sources/src-simclr-2020.md), [MoCo](../sources/src-moco-2019.md)) discriminate between views and **need negatives** (SimCLR also strong augmentation); reconstructive self-supervision ([MAE](../sources/src-mae-2021.md)) rebuilds masked pixels with **no negatives** and little augmentation. Both are self-supervised; only the former is contrastive.
- **MoCo's momentum ≠ SGD momentum.** MoCo's coefficient m (≈0.999) is the EMA rate of the *key-encoder weights*; the optimiser's SGD momentum (≈0.9) is a separate hyper-parameter. Conflating them is a frequent error.
- **CLIP's contrast is cross-modal, SimCLR/MoCo's is single-modal.** CLIP contrasts image↔text; SimCLR/MoCo contrast image-view↔image-view of one image. CLIP also does without the nonlinear head and the heavy augmentation that SimCLR uses.
- **NT-Xent vs InfoNCE vs N-pair are not separate inventions** — they are the same softmax-over-similarities family under different names.
- **The projection head ([SimCLR](../sources/src-simclr-2020.md)).** Downstream tasks use the representation *h* taken **before** the projection head, not the projected output *z = g(h)* — *z* discards information useful downstream.

## Connections

- [src-blip-2022](../sources/src-blip-2022.md) (grounded-in) BLIP: BLIP shows contrastive learning as one training goal among several: it aligns images with texts, while the other goals teach the model to judge whether an image and a text match and to write captions.
- [src-clip-2021](../sources/src-clip-2021.md) (grounded-in) CLIP: CLIP applies the principle to two kinds of data: an image encoder and a text encoder are trained together, so that each image scores high with its own text and low with the texts of the other images.
- [src-moco-2019](../sources/src-moco-2019.md) (grounded-in) MoCo: MoCo describes contrastive learning as a search in a dictionary of stored examples. It keeps this dictionary as a queue filled in recent training steps, so that many non-matching examples are at hand without processing them all at once.
- [src-simclr-2020](../sources/src-simclr-2020.md) (grounded-in) SimCLR: SimCLR shows the form that needs only images: the network sees two randomly altered copies of each picture and learns to bring them into agreement, while the other pictures handled in the same step serve as non-matching examples.
- [src-mae-2021](../sources/src-mae-2021.md) (contrasts-with) MAE: The masked autoencoder is also self-supervised, but takes another route: it hides a large part of each picture and rebuilds the missing pixels, whereas contrastive learning compares views and learns which are alike and which are not.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: Contrastive learning can be self-supervised when the data provide the matches, as when two altered views come from the same picture. Other self-supervised methods hide a part of the data and predict it instead.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Set side by side, CLIP, BLIP, Flamingo and LLaVA differ in how they use contrastive training: as the only goal, as one goal among several, or only beforehand, to prepare the part that handles images.
- [vision-language-pretraining](vision-language-pretraining.md) (related) Vision-language pretraining: Contrastive learning supplies one of the training goals for models that learn from images paired with texts. CLIP relies on it alone, while BLIP combines it with learning to write text.

## Open questions (declared gaps — not grounded in the four `sources:`)
- **No theory is grounded.** The mutual-information view of InfoNCE, alignment/uniformity on the hypersphere, and dimensional collapse are *not* covered by the four sources.
- **Pre-2019 history is only mentioned in passing.** Hadsell et al. (2006), Becker & Hinton (1992), and Contrastive Predictive Coding (Oord et al., 2018, cited for the InfoNCE loss) are cited by the sources, which say little about their content.
- **Later methods without negatives are out of scope.** The [SimCLR](../sources/src-simclr-2020.md) page names [BYOL](../sources/src-byol-2020.md), [SimSiam](../sources/src-simsiam-2021.md) and [SwAV](../sources/src-swav-2020.md) as later methods without negatives that adopted design choices of SimCLR, but does not describe them. Their pages are not sources of this page.
- **NLP / health-imaging contrastive learning** (e.g. SimCSE; medical-image SSL — flagged in SimCLR's own open questions) is not covered here beyond the mention of ConVIRT.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-23 — **page created** at `status: draft` (`/auto-run`, the 3-item discretionary batch, item 2). First-wave `wiki/concepts/` page resolving the `[[contrastive-learning]]` forward-reference from [CLIP](../sources/src-clip-2021.md), [BLIP](../sources/src-blip-2022.md), [SimCLR](../sources/src-simclr-2020.md) and the [VLM design comparison](../comparisons/vision-language-model-designs.md). Synthesised from four `ai-verified` source pages via grounding extraction + the five-question mantra; adds no facts beyond them (theory/history gaps declared in *Open questions*). Verbatim blockquotes deliberately omitted (paraphrase + `wikilink` attribution) to eliminate byte-match risk on a fresh draft. Adversarial grounding verification (fresh-spawn Opus subagent, distinct evidence path) — see the run's audit log.
- 2026-06-25 — fixed the round-1 needs-fix findings, then promoted `draft` -> `audit-passed` -> `ai-verified` via the non-source audit path. Round-2 independent re-audit: source-grounding **passed** (grounding-id `bff9e2dc01a0`) + Gate-3 teaching/coherence **passed** (gate3-id `9623dec2d1bb`); cross-model **inherited as `provenance-chain`**. Report (both rounds): `_meta/audit-reports/2026-06-25-contrastive-learning-nonsource-audit.md`.

</details>

