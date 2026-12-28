---
title: "Momentum contrast for unsupervised visual representation learning (MoCo)"
type: source
tags: [CV, SSL, contrastive, pretraining, representation-learning, CNN]
created: 2026-06-21
last_updated: 2026-12-28
status: cross-verified
sources: [he2020moco]
citation_key: he2020moco
arxiv_id: "1911.05722"
year: 2020
category: vit-ssl
architecture_family: cnn
paradigm: contrastive
key_innovation: "Builds a large AND consistent dynamic dictionary for contrastive learning by maintaining it as a queue (decoupling dictionary size from mini-batch size) whose keys are encoded by a slowly momentum-updated key encoder."
lineage: [hadsell2006contrastive]
task: self-supervised-pretraining
venue: "CVPR 2020"
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Momentum Contrast for Unsupervised Visual Representation Learning (2020)

## TL;DR
MoCo casts contrastive self-supervised learning as **dictionary look-up** and builds a dictionary that is both **large** and **consistent** by (1) holding the keys in a **queue** of recent mini-batches (so the dictionary can be far bigger than the batch) and (2) encoding those keys with a **momentum-updated** copy of the network (so the dictionary stays consistent as training proceeds). With a standard ResNet-50 it reaches 60.6% top-1 under the ImageNet linear-classification protocol, and — the headline result — its unsupervised features, when fine-tuned, **can outperform ImageNet-supervised pre-training on 7 detection/segmentation tasks** (on one of them, LVIS instance segmentation, only when pre-trained on a larger set of Instagram images), suggesting the gap between unsupervised and supervised pre-training had been largely closed for many vision tasks.

## 🎓 For the newcomer

- **Intuition** — Suppose you want a network to learn good image features with *no labels*. One trick ("instance discrimination"): take two random crops of the *same* photo — they should be recognised as a match, while crops of *other* photos should not. To train this well you need to compare each image against **many** "negative" examples. The problem: holding many negatives in one mini-batch is limited by GPU memory. MoCo's two ideas solve this. (1) Keep a big running **dictionary** of recently-seen examples in a **queue** — so its size is decoupled from the batch size and can be huge (e.g. 65 536 entries). (2) Encode the dictionary's entries with a **slowly-moving copy** of the network (a "momentum encoder") rather than the fast-changing live network, so the entries stay mutually **consistent** even though they were added across many past steps.
- **Prerequisites** — [the ResNet encoder](src-resnet-2015.md) (MoCo's backbone); [batch normalization](src-batchnorm-2015.md) (and why MoCo must shuffle it across GPUs); the softmax / cross-entropy loss (the contrastive loss is a softmax classifier in disguise); the idea of a *pretext task*: a task that is not of interest in itself and is solved only in order to learn a good representation of the data. (The paper calls self-supervised learning a form of unsupervised learning and itself uses the older word "unsupervised", in the sense: not supervised by labels made by people.)
- **Analogy** *(analogies — they illuminate, they are not identities)* — The **momentum encoder** is like an **exponentially-weighted moving average (EWMA)** of an estimator: instead of letting your comparison target jump around with every noisy batch update, you keep a slowly-updated running version so comparisons across time stay stable (here, $`\theta_k \leftarrow m\theta_k + (1-m)\theta_q`$ with $`m=0.999`$ is exactly an EWMA of the weights). The **queue of negatives** is like a **rolling control pool** in a nested case-control design: rather than re-sampling a fresh control set for every case, you maintain a large rolling pool of recent controls and compare each new "case" (query) against it — refreshed by enqueuing the newest batch and dropping the oldest.
- **Why it mattered** *(its place in history is this page's own judgement, not a claim of the paper)* — MoCo and [SimCLR](src-simclr-2020.md) together helped to make **contrastive self-supervised** learning a leading approach in vision, building on earlier contrastive work such as InstDisc, CPC and CMC. The paper showed that features pre-trained without labels can *beat* supervised ImageNet pre-training on several detection and segmentation tasks, a step towards what GPT and BERT had done for language. Parts of the design were carried on: MoCo v2 extended it with small changes, and [DINO](src-dino-2021.md) uses a momentum encoder as its teacher, without a queue. [BYOL](src-byol-2020.md) also has a slowly averaged second network, but for another purpose (to produce prediction targets), and its authors name deep reinforcement learning as the inspiration.

## Background
Unsupervised representation learning is highly successful in NLP (e.g. GPT [50, 51], BERT [12]), but at the time supervised pre-training still dominated computer vision. The paper suggests that the gap **may** stem from **differences in the signal spaces**: language has discrete signals (words/sub-words) that form naturally **tokenized dictionaries** for unsupervised learning, whereas vision's raw signal is continuous and high-dimensional and is "not structured for human communication."

Several recent methods [61, 46, 36, 66, 35, 56, 2] use a **contrastive loss** [29] and can be unified as building **dynamic dictionaries**: the "keys" (tokens) are sampled from data (images/patches) and encoded by a network, and learning trains the encoder to do **dictionary look-up** — an encoded "query" should be similar to its matching key and dissimilar to others. MoCo focuses on the **loss-function / dictionary** aspect (not on designing a new pretext task) and asks how to make the dictionary both large and consistent.

## Method

### Contrastive learning as dictionary look-up
Given an encoded query $`q`$ and a set of encoded keys $`\{k_0, k_1, k_2, \dots\}`$ with a single matching (positive) key $`k_+`$, MoCo uses the **InfoNCE** [46] contrastive loss:

```math
\mathcal{L}_q = -\log \frac{\exp(q \cdot k_+ / \tau)}{\sum_{i=0}^{K} \exp(q \cdot k_i / \tau)}
```

where $`\tau`$ is a temperature hyper-parameter (set to 0.07 [61]) and the sum is over one positive and $`K`$ negative samples. Intuitively this is the **log loss of a $`(K+1)`$-way softmax-based classifier** that tries to classify $`q`$ as $`k_+`$. The query and key are produced by encoder networks, $`q = f_q(x^q)`$ and $`k = f_k(x^k)`$; $`f_q`$ and $`f_k`$ may be identical, partially shared, or different.

### Momentum Contrast: a queue + a momentum encoder
MoCo's hypothesis: good features arise from a dictionary that is **(i) large** (covers a rich set of negatives) and **(ii) consistent** (its keys are encoded by similar encoders so comparisons to the query are meaningful).

- **Dictionary as a queue.** The dictionary is a **queue of data samples**: the current mini-batch's encoded keys are enqueued and the oldest mini-batch is dequeued. This **decouples the dictionary size $`K`$ from the mini-batch size**, so $`K`$ can be set much larger than a batch (e.g. 65 536). Removing the oldest mini-batch is sensible because its keys are the most outdated/least consistent.
- **Momentum update.** A queue makes back-propagating into the key encoder intractable. Naively copying $`f_k \leftarrow f_q`$ each step gives poor results; the authors hypothesize that the rapidly changing key encoder reduces the consistency of the keys. Instead the key encoder is updated as a **momentum-based moving average** of the query encoder:

```math
\theta_k \leftarrow m\theta_k + (1-m)\theta_q
```

with momentum coefficient $`m \in [0, 1)`$; only $`\theta_q`$ is updated by back-propagation. A **large** momentum ($`m = 0.999`$ default) makes $`\theta_k`$ evolve smoothly, keeping the queued keys mutually consistent. (NB: this $`m`$ is the *encoder-weight* EMA momentum — distinct from the SGD optimizer momentum, which is 0.9.)

### Relation to prior mechanisms (Figure 2)
Three contrastive mechanisms differ in how keys are maintained / the key encoder is updated:
- **(a) end-to-end** — keys come from the current mini-batch; both encoders are updated by back-prop. Keys are maximally consistent but the dictionary size is **coupled to the batch size** (GPU-limited; the largest batch on 8× Volta 32GB GPUs is 1024).
- **(b) memory bank** [61] — keys are sampled from a bank holding features of **all** dataset samples. The dictionary can be large, but a sample's stored feature was computed when it was last seen, so sampled keys come from **many different past encoders** and are **inconsistent**.
- **(c) MoCo** — momentum-encoded keys held in a queue: large (queue) **and** consistent (momentum encoder).

### Pretext task and technical details
- **Pretext task**: instance discrimination [61, 63, 2] — a query and key are a **positive pair** if they are two random augmented "views" of the **same image**, otherwise negative.
- **Encoder**: a ResNet [33]; its last FC layer (after global average pooling) outputs a fixed 128-D vector, L2-normalized [61].
- **Augmentation** [61]: 224×224 random resized crop, random color jittering, random horizontal flip, random grayscale.
- **Shuffling BN**: with standard BN, the model appears to "cheat" the pretext task and easily finds a solution with a low loss, possibly, the authors say, because BN lets the samples of a batch communicate and so leaks information. MoCo trains on multiple GPUs and **shuffles the sample order of the key encoder's mini-batch across GPUs** (and shuffles back after encoding), so a query and its positive key are computed from different BN sub-batch statistics. (Irrelevant to the memory-bank variant, whose positive keys come from past mini-batches.)
- **Algorithm 1** gives PyTorch-style pseudocode: positive logits `l_pos = bmm(q, k)` (N×1), negative logits `l_neg = mm(q, queue)` (N×K), concatenated to N×(1+K) logits, cross-entropy with the 0-th (positive) as label; SGD updates $`f_q`$; $`f_k`$ momentum-updated; enqueue current keys, dequeue oldest.

### Training setup
- **IN-1M** (ImageNet-1M, ~1.28M images): batch 256 on 8 GPUs, initial LR 0.03, 200 epochs (LR ×0.1 at 120 & 160), ~53 h for ResNet-50.
- **IG-1B** (Instagram-1B, ~1 billion (940M) relatively uncurated images from ~1500 ImageNet-related hashtags): batch 1024 on 64 GPUs, LR 0.12 exp-decayed, 1.25M iterations (~1.4 epochs), ~6 days for ResNet-50.

## Results

### Linear classification on ImageNet (frozen features, Table 1)
Unsupervised pre-train on IN-1M, freeze the network, train a supervised linear classifier on its global-average-pooling features, not on the 128-D vector that the contrastive loss uses (1-crop top-1, K=65536, m=0.999):

| Model | #params (M) | Top-1 acc (%) |
|---|---|---|
| MoCo, ResNet-50 (R50) | 24 | 60.6 |
| MoCo, ResNeXt-50-32×8d (RX50) | 46 | 63.9 |
| MoCo, R50w2× | 94 | 65.4 |
| MoCo, R50w4× | 375 | 68.6 |

(Table 1 also contains a small plot without a figure number, which sets the accuracy of these and earlier methods against their number of parameters.)

MoCo with a standard R50 (60.6%) beats all competitors of similar (~24M) model size — e.g. InstDisc 54.0, LocalAgg 58.8, BigBiGAN-R50 56.6 — and benefits from larger backbones: 68.6% at R50w4× (375M parameters), beside the best earlier contrastive models of more than 24M parameters (CMC 68.4† with 188M, AMDIM 68.1† with 626M, CPC v2 65.9 with 303M). MoCo does this **without** special architecture designs. († those entries pre-train with FastAutoAugment, which is supervised by ImageNet labels.)

### Ablations (ResNet-50)
- **Dictionary size $`K`$ (Figure 3).** All three mechanisms improve with larger $`K`$, supporting the "large dictionary" motivation. At $`K=65536`$, MoCo reaches **60.6** vs the memory bank's **58.0** (2.6% worse; in line, the paper says, with its hypothesis that the keys of the bank are not consistent). The 58.0 comes from the authors' own improved version of the memory bank; the original InstDisc has 54.0 (above). The **end-to-end** mechanism tracks MoCo at small $`K`$ but is **capped at $`K=1024`$** by the largest affordable batch (and large-batch optimization is itself an open problem).
- **Momentum $`m`$ (K=4096).** The paper concludes that a slowly progressing key encoder is beneficial, and suggests that it is "a core to making use of a queue":

| momentum $`m`$ | 0 | 0.9 | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|---|---|
| accuracy (%) | fail | 55.2 | 57.8 | 59.0 | 58.9 |

  At $`m=0`$ (no momentum) the training loss oscillates and **fails to converge**; the paper reports it "performs reasonably well" for $`m`$ in the $`0.99`$–$`0.9999`$ range (the single best value is $`m=0.999`$, 59.0%).

### Transferring features (the headline result)
A main goal of unsupervised learning is transferable features. Fine-tuning with **the same hyper-parameters / schedule as the supervised counterpart** (with feature normalization, that is, BN trained and synchronized across GPUs during fine-tuning, because features learned without labels can be distributed differently from supervised ones), MoCo is compared to ImageNet-supervised pre-training on detection/segmentation. The authors remark that using the settings of the supervised model may place MoCo at a disadvantage. Most scores below are AP values (average precision, higher is better). For boxes and outlines, AP50 counts a found object as right if the area that it shares with the true one is at least 50% of the area that the two cover together; AP75 is stricter (75%), and plain AP averages over several such thresholds. For keypoints and dense pose another measure of agreement takes the place of the overlap *(this page's explanation)*. Semantic segmentation is scored by mIoU, the mean overlap per class, and iNaturalist by accuracy. The results:

- **PASCAL VOC detection (Faster R-CNN, Table 2).** On R50-C4 (trainval07+12 → test2007), MoCo IN-1M beats supervised by **+2.4 AP / +3.8 AP75**, and MoCo IG-1B by **+3.7 AP / +4.9 AP75** (AP50 +0.9). On R50-dilated-C5 the advantage is smaller: with IN-1M the paper calls MoCo "comparable" to supervised pre-training (+0.6 AP, but −0.3 AP50), with IG-1B it is better (+1.5 AP). The paper notes that the transfer accuracy depends on the structure of the detector.
- **How much is due to MoCo's mechanism (Table 3, VOC trainval07+12, all pre-trained on IN-1M).** The paper says that the VOC results above are "partially because we establish solid detection baselines for contrastive learning", and therefore runs the two other mechanisms in the same setting. With C4 the memory bank reaches 54.9 AP and end-to-end 54.6 AP, against 55.9 for MoCo and 53.5 for supervised pre-training. The two older mechanisms are thus already above supervised pre-training in AP and AP75 with C4, though not in AP50 and in no metric with dilated-C5. MoCo is better than both in all metrics.
- **VOC vs previous methods (Table 4, C4 backbone, trainval2007).** No prior unsupervised method matched its supervised counterpart on AP50, but MoCo (pre-trained on IN-1M, full ImageNet IN-14M, YFCC-100M, or IG-1B) **can outperform the supervised baseline**, with gains up to **+5.2 AP and +9.0 AP75**.
- **COCO detection + instance segmentation (Mask R-CNN, Table 5).** With the **2× schedule**, MoCo beats its ImageNet-supervised counterpart in **all metrics** for both FPN and C4 backbones. With the shorter 1× schedule, under which the paper calls all models "heavily under-trained", the result depends on the backbone: with C4 MoCo is still ahead in all metrics (box AP +0.3 when pre-trained on IN-1M, +0.9 on IG-1B), but with FPN it is ahead in none (on IN-1M it is 0.3 to 0.7 point below the supervised counterpart; on IG-1B it is level in three metrics and 0.2 to 0.4 point below in the other three). With a much longer 6× schedule (Appendix A.8, FPN) the lead can be larger than with 2×, e.g. +0.9 instead of +0.5 box AP for IG-1B, though not in every metric. Training from random initialization, which the paper gives as a yardstick, comes close to supervised pre-training under this long schedule (41.4 against 41.9 box AP).
- **More tasks (Table 6).** MoCo also outperforms supervised pre-training on COCO **keypoint** detection (where supervised pre-training has "no clear advantage over random initialization"), COCO **dense pose** (e.g. +3.7 points in AP75 when pre-trained on IG-1B, +3.3 on IN-1M; a highly localization-sensitive task), **LVIS v0.5** instance segmentation (only when pre-trained on IG-1B: +0.5 AP; pre-trained on IN-1M, MoCo is 0.3 AP below the supervised baseline, which is given its better setting here, with batch normalization frozen; with batch normalization tuned in both, both MoCo models are ahead under the 2× schedule used here, and under the 1× schedule only the one pre-trained on IG-1B is, Appendix A.4), and **Cityscapes semantic** segmentation. On **Cityscapes instance** segmentation the paper's summary calls MoCo **on par**; this holds for pre-training on IG-1B (equal AP, +0.7 AP50), while pre-training on IN-1M is 0.6 AP below. It is *not* one of the 7 tasks. **Summary: MoCo can outperform ImageNet-supervised pre-training on 7 detection/segmentation tasks** (VOC + COCO detection; COCO + LVIS instance segmentation; COCO keypoint; COCO dense pose; Cityscapes semantic segmentation). **A negative case** that the paper names: VOC **semantic** segmentation, where MoCo is worse by at least 0.8 point (mIoU). On fine-grained classification with iNaturalist 2018 (Appendix A.6) both MoCo models are slightly below the supervised one (65.6% with IN-1M and 65.8% with IG-1B, against 66.1%); the paper calls this "closely comparable".
- **IG-1B > IN-1M.** Across these tasks MoCo pre-trained on the large, relatively uncurated IG-1B is consistently (if modestly) better than on IN-1M, supporting a path toward real-world unsupervised learning.

The paper notes (Sec. 4.1) that **"MoCo v2"** [8] — a later extension with small changes to the data augmentation and the output projection head, for which the paper cites SimCLR [7] — raises R50 linear accuracy from 60.6% to **71.1%**; the authors believe that this shows the generality and robustness of the framework. (Appendix A.7: under end-to-end ImageNet fine-tuning, random-init 76.5% vs MoCo IG-1B 77.3%.)

## Figures

> **Figures (4 of 4 — all backfilled 2026-06-22 via the poppler `pdftoppm` 200-DPI page-rasterize + Pillow crop fallback).** MoCo's figures are schematic diagrams and line plots. The Docling sidecar fails end-to-end on this figure-dense CVPR/arXiv PDF (the `docling_parse` backend chokes on such PDFs — the Docling-defeat pattern proven on [Stable Diffusion](src-stable-diffusion-2022.md) / [DDPM](src-ddpm-2020.md)), so each figure-bearing page was rendered to a 1700×2200 PNG and each figure cropped to its tight content box (caption text excluded — it is rendered as markdown below). Every crop was **visually verified (Read)** against the full-page render before its description was written; `raw/` files are extractor ground-truth (never hand-edited); the manifest (`wiki/source-figures/src-moco-2019/manifest.json`) records each figure's page and pixel box. The result **tables (Tables 1–6, A.1) are not figures** and are not shown here; their main results are given in **## Results**, read from the visual renders (the PDF text layer scrambles the multi-column tables). *(The four figures are the authors' own diagrams/plots, taken from the paper and shown here to explain and discuss it.)*

- **Figure 1 — MoCo as dictionary look-up (queue + momentum encoder).** The core schematic: a query $`q`$ — encoded from $`x^{\text{query}}`$ by the (green) **encoder** — is compared by **similarity** against a set of keys $`k_0, k_1, k_2, \dots`$ encoded from $`x^{\text{key}}_0, x^{\text{key}}_1, \dots`$ by the (blue) **momentum encoder** and held in a **queue**; the query–key similarities drive the **contrastive loss**. The asymmetry — a fast, back-propagated query encoder vs a slowly momentum-updated key encoder feeding a queued dictionary — is MoCo's defining design.
  ![Figure 1 — MoCo dictionary-lookup schematic](../figures/src-moco-2019/fig-01-page-1.png)
  *Source: He et al. (2020), "Momentum Contrast for Unsupervised Visual Representation Learning", Fig 1 (p.1).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — three contrastive mechanisms compared.** Three panels, each forming a contrastive loss from a query–key product $`q\cdot k`$. **(a) end-to-end**: both $`q`$ and $`k`$ come from back-propagated encoders ("encoder q" / "encoder k"), so keys are consistent but the dictionary is coupled to the mini-batch (gradient flows to both sides). **(b) memory bank**: $`q`$ from an encoder, $`k`$ **sampled** from a **memory bank** of representations that were encoded earlier (the panel shows no key encoder, and no gradient flows on the key side) — large but inconsistent. **(c) MoCo**: $`q`$ from an encoder, $`k`$ from a **momentum encoder** (gradient flows only to the query encoder); the queue is *not drawn in this panel* (it appears in Figure 1). The figure isolates "one pair of query and key" to contrast how each mechanism maintains its keys.
  ![Figure 2 — end-to-end vs memory bank vs MoCo](../figures/src-moco-2019/fig-02-page-3.png)
  *Source: He et al. (2020), "Momentum Contrast for Unsupervised Visual Representation Learning", Fig 2 (p.3).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — linear-probe accuracy vs dictionary size $`K`$.** ImageNet linear-classification top-1 (%) against dictionary size $`K`$ (log-scale, 256–65 536) for the three mechanisms (ResNet-50). **MoCo** (orange triangles) keeps rising with $`K`$ (54.7 → 60.6) and reaches the highest accuracy in the plot; the **memory bank** (blue circles) trails throughout (50.0 → 58.0); **end-to-end** (black ×) performs similarly to MoCo at small $`K`$ (54.9 against 54.7 at $`K=256`$, 57.3 against 57.5 at $`K=1024`$) but is **capped at $`K=1024`$** — the largest mini-batch 8× Volta-32GB GPUs can afford. This is the paper's evidence that a large dictionary helps. (Caption: the number of negatives is $`K`$ in memory bank and MoCo, and $`K-1`$ in end-to-end.)
  ![Figure 3 — accuracy vs dictionary size K](../figures/src-moco-2019/fig-03-page-5.png)
  *Source: He et al. (2020), "Momentum Contrast for Unsupervised Visual Representation Learning", Fig 3 (p.5).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure A.1 (appendix) — ablation of Shuffling BN.** Accuracy vs training epochs (first 80). **Dashed** curves are pretext-task training accuracy ($`(K{+}1)`$-way dictionary-lookup) — both rise steeply early, but the curve **without** shuffling BN (orange) overfits to >99.9% while the one **with** it (blue) plateaus a few points lower; the **solid** curves are a kNN-based validation monitor: they run together for about the first ten epochs; then the curve **with** shuffling BN (blue) keeps rising, while the one **without** it (orange) soon falls again and ends markedly lower. The authors take this to suggest that, without shuffling BN, the batch-norm statistics of each GPU's sub-batch can serve as a "signature" that tells which sub-batch the positive key is in (high training accuracy, poor validation); shuffling BN can remove this signature.
  ![Figure A.1 — Shuffling-BN ablation curves](../figures/src-moco-2019/fig-A1-page-10.png)
  *Source: He et al. (2020), "Momentum Contrast for Unsupervised Visual Representation Learning", Fig A.1 (p.10).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*



## Key innovation
A **dynamic dictionary that is simultaneously large and consistent**, achieved by two decoupled mechanisms: (1) maintaining the dictionary as a **queue** of recent mini-batches (size independent of the GPU-bound batch size), and (2) encoding the dictionary's keys with a **momentum-updated** (slowly-moving-average) key encoder so keys added across many past steps remain mutually consistent. The number of negatives is thus no longer limited by the batch size, and with this mechanism unsupervised features can beat supervised ImageNet pre-training on 7 detection/segmentation tasks. On VOC detection with the C4 backbone, part of the gain in AP and AP75 also appears with the two older contrastive mechanisms (Table 3). (On VOC detection the paper notes "no previous method can catch up" with its supervised counterpart on AP50).

## Lineage

**Grew out of**

- Hadsell, 2006, Dimensionality reduction by learning an invariant mapping (contrastive loss) (`hadsell2006contrastive`; method; no page here). For: Momentum Contrast (MoCo). Kept: contrastive learning: an encoder is trained so that a query is similar to its matching key and dissimilar to all others, by minimizing a contrastive loss. Changed: the keys to compare with come from a queue of earlier mini-batches and are encoded by a slowly moving average of the query encoder. “From a perspective on contrastive learning \[29\] as dictionary look-up, we build a dynamic dictionary with a queue and a moving-averaged encoder.” (PDF p. 1)

**Line of research**

- Recent visual learning with a contrastive loss, seen as building dynamic dictionaries (Wu 2018, CPC, Hjelm 2019, LocalAgg, CPC v2, CMC, AMDIM): the view of contrastive learning as dictionary look-up is formed over this group.

**Source not named**

- The dictionary as a queue: no source named.
- The key encoder as a moving average of the query encoder: no source named; the paper only sets it apart from the momentum update of the memory bank in Wu 2018.

**Led to**

- [DINO](src-dino-2021.md) (method)

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: Both encoders of MoCo contain batch normalization. Because it seems to leak information between the images of a batch and let the model cheat, the authors shuffle the order of the images before one of the two encoders processes them.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (uses) Faster R-CNN: To test whether features learned without labels carry over to other tasks, MoCo's pre-trained network is placed inside the object detector Faster R-CNN, which is then trained further to find objects in images.
- [src-fpn-2016](src-fpn-2016.md) (uses) FPN: In the tests on the COCO images, the Feature Pyramid Network is one of the two backbones of the detector in which MoCo's pre-trained network is tried out.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (uses) Mask R-CNN: Mask R-CNN is the model into which MoCo's pre-trained network is placed for the tests on finding objects and outlining them in the COCO images.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The networks that MoCo trains to turn images into representations are residual networks (ResNets), taken in their standard form; the method itself asks for no special design of the network.
- [contrastive-learning](../concepts/contrastive-learning.md) (applies) Contrastive learning: The paper's method is a form of contrastive learning. It keeps a large and consistent store of encoded examples, so that each image can be compared with many non-matching ones during training.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (applies) Self-supervised learning: The paper offers a method for learning image features without labels made by people: two altered versions of the same image serve as a matching pair. The authors count self-supervised learning as a form of unsupervised learning, the name they use.
- [src-bert-2018](src-bert-2018.md) (cites) BERT: BERT is named as an example of how well learning without labels works for language, while computer vision still relied mostly on supervised pre-training. The paper opens with this gap, which MoCo sets out to narrow.
- [src-dino-2021](src-dino-2021.md) (led-to) DINO: A later paper whose core contribution grew out of this one.
- [src-barlow-twins-2021](src-barlow-twins-2021.md) (later-work) Barlow Twins: A later paper that sets itself beside this work.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that sets itself beside this work.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that sets itself beside this work.
- [src-dinov2-2023](src-dinov2-2023.md) (later-work) DINOv2: A later paper that takes something from this work into its own.
- [src-drifting-2026](src-drifting-2026.md) (later-work) Generative modeling via drifting: A later paper that takes something from this work into its own.
- [src-e5-2022](src-e5-2022.md) (later-work) E5: A later paper that takes something from this work into its own.
- [src-mae-2021](src-mae-2021.md) (later-work) MAE: A later paper that sets itself beside this work.
- [src-pathology-fm-ensemble-2026](src-pathology-fm-ensemble-2026.md) (later-work) Ensemble of pathology foundation models: A later paper that takes something from this work into its own.
- [src-simclr-2020](src-simclr-2020.md) (later-work) SimCLR: A later paper that sets itself beside this work.
- [src-simsiam-2021](src-simsiam-2021.md) (later-work) SimSiam: A later paper that takes something from this work into its own.
- [src-swav-2020](src-swav-2020.md) (later-work) SwAV: A later paper that sets itself beside this work.

## Common confusions
- **MoCo vs SimCLR** *(what is said of SimCLR comes from its own page, [SimCLR](src-simclr-2020.md))*. Both are contrastive instance-discrimination methods; the first preprint of MoCo is of November 2019, SimCLR's of February 2020. MoCo decouples dictionary size from batch size via a **queue + momentum encoder** (batch 256 on 8 GPUs for IN-1M); SimCLR uses a **very large batch** for in-batch negatives plus a learned **MLP projection head** and stronger augmentation. Don't attribute the MLP-head/augmentation tricks to MoCo v1 — those came to the MoCo line only with **MoCo v2**.
- **MoCo vs memory bank (InstDisc).** A memory bank stores features for **every** dataset sample, updated only when each is re-seen → keys come from many stale encoders (inconsistent). MoCo's **queue** holds only recent mini-batches, all encoded by a **slowly-moving** encoder (consistent). The memory bank has a momentum update too, but on the stored representation of each sample, not on the weights of an encoder; the paper sets the two apart.
- **"Momentum" here ≠ SGD momentum.** The momentum coefficient $`m`$ (default 0.999) sets how slowly the weights of the key encoder change: they are an **exponential moving average (EMA) of the query encoder's weights**, and $`m`$ is the share of the old value that is kept at each step (Eq. 2). The optimizer's SGD momentum is a separate hyper-parameter (0.9). Conflating them is a common error.
- **Query and key here vs in [attention](../concepts/attention.md)** *(this page's own remark)*. Attention returns an average of values, weighted by how well a query fits the keys. MoCo's look-up returns nothing: query and key are the vectors of two whole images (or crops), there are no values, and the softmax serves only to calculate the training loss.
- **Contrastive vs masked-image-modeling SSL** *(this page's own remark)*. MoCo/SimCLR are contrastive; [MAE](src-mae-2021.md)/BEiT are reconstructive. "Self-supervised" ≠ "contrastive."
- **Shuffling BN** is done across several GPUs; it is meant to stop the model from "cheating" through information that BN may leak. The memory-bank variant does not need it.

## Glossary terms
- **Dynamic dictionary** — the set of encoded keys a query is matched against (in MoCo, held in a queue); "dynamic" because keys are resampled and the key encoder evolves.
- **Queue (dictionary)** — FIFO buffer of recent mini-batches' keys; decouples dictionary size $`K`$ from batch size.
- **Momentum encoder** — the key encoder $`f_k`$, updated as an EMA of the query encoder $`f_q`$ (Eq. 2).
- **InfoNCE** — the contrastive loss (Eq. 1); a $`(K{+}1)`$-way softmax classification of the query onto its positive key.
- **Instance discrimination** — pretext task in which a query and a key match if they are augmented views of the same image.
- **Memory bank** — prior mechanism that stores one feature for each sample of the data set and draws the keys, the positive one included, from this store (InstDisc [61]).
- **Shuffling BN** — shuffling the key encoder's batch across GPUs, so that BN statistics do not give away the positive key.
- **Linear classification protocol** — evaluate frozen unsupervised features by training only a linear classifier on top (also called linear probe or linear evaluation).
- **IN-1M / IG-1B** — the two main pre-training sets: ImageNet-1M (~1.28M images in 1000 classes; often called ImageNet-1K, but the paper counts images, not classes) and Instagram-1B (~1 billion (940M) relatively uncurated images).

## Quotes
- "We present Momentum Contrast (MoCo) for unsupervised visual representation learning. From a perspective on contrastive learning as dictionary look-up, we build a dynamic dictionary with a queue and a moving-averaged encoder." (Abstract)
- "we hypothesize that it is desirable to build dictionaries that are: (i) large and (ii) consistent as they evolve during training." (Sec. 1)
- "MoCo can outperform its supervised pre-training counterpart in 7 detection/segmentation tasks on PASCAL VOC, COCO, and other datasets, sometimes surpassing it by large margins. This suggests that the gap between unsupervised and supervised representation learning has been largely closed in many vision tasks." (Abstract)

## Open Questions
- The paper's own Discussion: MoCo's improvement from IN-1M to IG-1B is "consistently noticeable but relatively small," suggesting that the larger-scale data may not be fully exploited — would a better pretext task close this?
- The Discussion explicitly raises adopting MoCo for **masked-auto-encoding** pretext tasks ("e.g., in language [12] and in vision [46]"; these are BERT and CPC), and hopes that MoCo will help with other pretext tasks "that involve contrastive learning". Masking later became the central idea of [MAE](src-mae-2021.md), which however reconstructs pixels and uses no contrastive loss *(this page's remark)*. Worth a comparison page on contrastive vs masked SSL.
- MoCo's clearest negative transfer case in the paper's tables *(this page's reading)* is VOC semantic segmentation (at least 0.8 point below supervised pre-training, though far above random initialization): when does contrastive pre-training fall behind supervised pre-training, and does it correlate with task type (semantic-dense vs instance-localization)?
- MoCo v2 and v3 are out of scope here (no page in this wiki); a successor page would clarify which gains (MLP head, augmentation, ViT encoder) belong to which version *(this page's remark)*.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-22 [figures + re-audit] Backfilled all 4 figures (Figs 1, 2, 3 main-body + appendix Fig A.1) into `## Figures` via the poppler `pdftoppm` 200-DPI rasterize + Pillow crop Docling-defeat fallback; added `figures_manifest`. Because this is a non-cosmetic edit to an `ai-verified` page (CLAUDE.md §6 editor-requeue duty), a full re-audit drain followed: **Gate 1** (7 theme-rounds) passed (0 Critical, 0 Major; 3 Minor fixed on the new figure content — the Fig A.1 dashed-curve description corrected, and Figs 3 & A.1 re-cropped to include their full x-axis titles — 6 advisory Minors left as-is), **Gate 2** cross-model (codex / GPT-5 Codex, `gpt-5.5`) PASS (15/15 verified), **Gate 3** teaching/coherence/lineage passed. Stays `ai-verified`; `audited_on` + `cross_model_verified_on` refreshed to 2026-06-22. Reports: `_meta/audit-reports/2026-06-22-0533-src-moco-2019-reaudit.md` (audit-id `67cd6f76`) + `…-0534-src-moco-2019-gate3-reaudit.md` (gate3-id `26c65bf5`).

</details>

