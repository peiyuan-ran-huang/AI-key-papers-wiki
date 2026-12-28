---
title: "Going deeper with convolutions (GoogLeNet / Inception)"
type: source
tags: [CNN, CV, image-classification, object-detection, inception, multi-scale, efficiency]
created: 2026-06-06
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-10
sources: [szegedy2014googlenet]
citation_key: szegedy2014googlenet
arxiv_id: "1409.4842"
year: 2014
category: cv
architecture_family: cnn
paradigm: supervised
task: image-classification
venue: "arXiv preprint 1409.4842 (September 2014, v1 — the only arXiv version; this page's source). A peer-reviewed version appeared at CVPR 2015 (IEEE, June 2015, pp. 1–9; doi:10.1109/CVPR.2015.7298594 — Crossref-verified, same title and first author)"
key_innovation: "The Inception module — approximating a theoretically optimal sparse network with parallel dense 1×1 / 3×3 / 5×5 convolutions plus pooling, with 1×1 'dimension reduction' convolutions inserted to keep compute bounded — letting GoogLeNet, a 22-layer network using 12× fewer parameters than AlexNet (the paper designed the models of most of its experiments to a 1.5-billion-multiply-add inference budget), win the ILSVRC-2014 classification (6.67% top-5) and detection (43.9% mAP) challenges."
lineage: [arora2013provable, lin2013nin]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Going Deeper with Convolutions (2014)

*Christian Szegedy, Wei Liu, Yangqing Jia, Pierre Sermanet, Scott Reed, Dragomir Anguelov, Dumitru Erhan, Vincent Vanhoucke, Andrew Rabinovich (Google Inc.; Wei Liu — University of North Carolina, Chapel Hill; Scott Reed — University of Michigan). arXiv:1409.4842v1, September 2014 — this page's source; a peer-reviewed version later appeared at CVPR 2015. **Two names, one paper**: "Inception" is the architecture codename — from Lin et al.'s Network-in-Network paper "in conjunction with the famous 'we need to go deeper' internet meme"; "GoogLeNet" is the team name (an homage to Yann LeCun's LeNet 5) and the particular 22-layer incarnation submitted to ILSVRC-2014. Note: the slug/key year (2014) is the arXiv year, matching this source.*

## TL;DR
GoogLeNet won ILSVRC-2014 classification (**6.67% top-5 test error**, 7-model ensemble, 144 crops) with a network that is deep (22 weight layers) yet uses "**12× fewer parameters** than the winning architecture of Krizhevsky et al [9] from two years ago" — its stated hallmark is "the improved utilization of the computing resources inside the network". Its **Inception module** runs 1×1, 3×3, and 5×5 convolutions *plus* 3×3 max-pooling **in parallel** on the same input and concatenates the outputs (multi-scale processing, in the sense of several filter sizes applied to one input; not the 4 input-image scales of its test-time cropping, §7, nor the input rescaling the VGG paper calls multi-scale training and evaluation), with cheap **1×1 "dimension reduction" convolutions** inserted before the expensive filters so that depth *and* width can grow "while keeping the computational budget constant" (for most of the paper's experiments, a budget of 1.5 billion multiply-adds at inference). The same backbone, dropped into an R-CNN-style pipeline, also won the ILSVRC-2014 **detection** challenge (43.9% mAP, 6-model ensemble).

## 🎓 For the newcomer

- **Intuition.** The obvious way to improve a deep network — make it bigger — has two costs: more parameters (overfitting, especially if labelled examples are limited; and high-quality labels can be expensive, especially if expert raters are needed) and more compute (for two chained convolutional layers, a uniform increase in their filters makes computation grow quadratically), much of it wasted if, for example, "most weights end up to be close to zero". Theory (Arora et al.) states that if the data's probability distribution can be represented by a large, very sparse deep network, the optimal network can be built layer by layer by grouping neurons whose outputs are highly correlated, giving a sparse structure; the paper adds that the strict proof "requires very strong conditions". But today's computing infrastructures are "very inefficient" on non-uniform sparse data structures, while tuned numerical libraries make **dense** matrix multiplication extremely fast. Inception's wager: *approximate* the optimal sparse structure using off-the-shelf dense blocks. Concretely, each module looks at the same spot through several filter sizes at once (1×1, 3×3, 5×5, plus a pooling path) and concatenates what it finds — "visual information should be processed at various scales and then aggregated". The trick that makes this affordable is the 1×1 convolution used as a channel-compressor — the paper's own term is "dimension reduction", used "most critically" "to remove computational bottlenecks" (the paper gives 1×1 convolutions a "dual purpose"; their rectified linear activation is the other, §4): compress the channels cheaply *before* the expensive 3×3 and 5×5 filters. The result is a network that goes deeper and wider at constant compute.
- **Prerequisites**: [convolution](../concepts/convolution.md) / cnn, receptive-field, the 1×1 convolution (see also [src-vggnet-2014](src-vggnet-2014.md)'s glossary — different use there), pooling, relu, [dropout](../concepts/dropout.md), [softmax](../concepts/softmax.md), stochastic-gradient-descent with momentum, and ensemble prediction.
- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *The Inception module ≈ a multi-level analysis run at several granularities at once.* **As an analogy**: rather than committing in advance to one spatial scale of analysis (individual, household, neighbourhood), the module computes all of them in parallel on the same data and hands the concatenated evidence to the next stage, which learns how much weight each scale deserves. The paper's stacking heuristic — higher layers should shift toward larger filters as "features of higher abstraction are captured" — is the same instinct as coarsening the unit of analysis as constructs become more aggregate.
  - *1×1 dimension reductions ≈ collapsing many correlated covariates into a summary score before an expensive model.* **As an analogy**: like replacing hundreds of collinear covariates with a propensity score or a few principal components before fitting the costly downstream model — "compress the signals only whenever they have to be aggregated en masse", accepting that "compressed information is harder to model" as the price of tractability. (Where the analogy breaks down: a propensity score or principal components are usually computed in a separate first stage, a propensity score being fitted to treatment assignment, whereas the 1×1 reductions are learned with the rest of the network, each followed by a ReLU, and the paper grounds them in "the success of embeddings", not in collinearity.)
  - *Auxiliary classifiers ≈ extra measurements of the same outcome at intermediate points, used only while fitting.* **As an analogy**: like adding measurement points for the same outcome along a long processing chain to sharpen estimation *during* fitting (the paper says that with them "we would expect to encourage discrimination in the lower stages in the classifier, increase the gradient signal that gets propagated back, and provide additional regularization"; it does not test this by ablation), then predicting from the final point alone — the side classifiers are discarded at inference time. (They predict the *same* 1000 classes from mid-network features — an intermediate measurement *point*, not a different endpoint, so they are not surrogate endpoints, and discarding them at inference is not selective reporting.)
- **Why it mattered.** It put **efficiency** on the map as a first-class design goal — the stated budget (for "most of the experiments", "1.5 billion multiply-adds at inference time") and the mobile/embedded motivation are in the paper's own introduction, years before that became standard practice (the influence and timing claims in this sentence are post-publication framing, not source claims). Together with [VGGNet](src-vggnet-2014.md) (same competition, independently developed — per the VGG paper), in hindsight (post-publication framing) it defined ILSVRC-2014 as the moment depth won: two very different philosophies (VGG's uniform simplicity vs Inception's engineered multi-scale frugality) reached nearly the same classification accuracy. As post-publication context (not a source claim): the Inception family continued (the [BatchNorm](src-batchnorm-2015.md) paper applies BN to an Inception network), and the paper's closing speculation about "creating sparser and more refined structures in automated ways" reads in hindsight as an early pointer toward automated architecture search.

## Background
Since LeNet-5, CNNs "have typically had a standard structure – stacked convolutional layers (optionally followed by contrast normalization and max-pooling) … followed by one or more fully-connected layers", with, for larger datasets such as ImageNet, the recent trend being more layers and larger layer size plus dropout against overfitting (§2). Most of the recent progress in image recognition and object detection, the paper argues, is "not just the result of more powerful hardware, larger datasets and bigger models, but mainly a consequence of new ideas, algorithms and improved network architectures" (§1). Naive size increase has two drawbacks (§3): **overfitting** — high-quality labels are expensive, especially for fine-grained classes (Figure 1's Siberian husky vs Eskimo dog) — and **quadratic compute growth**, wasteful "if most weights end up to be close to zero". The fundamental way of solving both issues, the paper argues, "would be by ultimately moving from fully connected to sparsely connected architectures, even inside the convolutions"; besides mimicking biological systems, this would also have "the advantage of firmer theoretical underpinnings" due to Arora et al.'s work, whose main result states that "if the probability distribution of the data-set is representable by a large, very sparse deep neural network, then the optimal network topology can be constructed layer by layer by analyzing the correlation statistics of the activations of the last layer and clustering neurons with highly correlated outputs." Although "the strict mathematical proof requires very strong conditions," the fact that this resonates with "the well known Hebbian principle – neurons that fire together, wire together" "suggests that the underlying idea is applicable even under less strict conditions, in practice." But "todays computing infrastructures are very inefficient when it comes to numerical calculation on non-uniform sparse data structures" — even a 100× reduction in arithmetic would be eaten by lookup and cache-miss overhead. The question: an architecture "that makes use of the extra sparsity, even at filter level, … but exploits our current hardware by utilizing computations on dense matrices." Two further prior works: Network-in-Network's 1×1 convolutional layers (Lin et al.), used here "heavily" but re-purposed; and, for detection, Girshick et al.'s R-CNN two-stage pipeline. Inception "started out as a case study of the first author for assessing the hypothetical output of a sophisticated network topology construction algorithm that tries to approximate a sparse structure implied by [2] for vision networks and covering the hypothesized outcome by dense, readily available components", which the paper calls "a highly speculative undertaking" — with the paper's own caution that "it is still questionable whether its quality can be attributed to the guiding principles that have lead to its construction."

## Method
**Inception module, naïve form (§4, Fig 2a).** The construction rests on two stated assumptions: translation invariance, which "means that our network will be built from convolutional building blocks", so only "the optimal local construction" need be found and repeated spatially; and that "each unit from the earlier layer corresponds to some region of the input image", these units being "grouped into filter banks". Each module applies, in parallel to the same input: 1×1, 3×3, and 5×5 convolutions plus a 3×3 max-pooling path, "with their output filter banks concatenated into a single output vector forming the input of the next stage." Filter sizes 1×1/3×3/5×5 were chosen for patch-alignment convenience — "this decision was based more on convenience rather than necessity." As modules stack, "the ratio of 3×3 and 5×5 convolutions should increase" since, as "features of higher abstraction are captured by higher layers, their spatial concentration is expected to decrease". The naïve form is untenable: "even a modest number of 5×5 convolutions can be prohibitively expensive on top of a convolutional layer with a large number of filters," and because the pooling path's output width equals the previous stage's, total width grows stage over stage — "a computational blow up within a few stages."

**Dimension reductions (§4, Fig 2b).** The fix: "1×1 convolutions are used to compute reductions before the expensive 3×3 and 5×5 convolutions" (and as projections after the pooling path), justified by the success of low-dimensional embeddings; compression is applied "only whenever they have to be aggregated en masse", keeping the representation sparse elsewhere. The 1×1 reductions "also include the use of rectified linear activation which makes them dual-purpose" (compression + nonlinearity). This differs from Network-in-Network's original use: here 1×1 convs serve "mainly as dimension reduction modules to remove computational bottlenecks," which "allows for not just increasing the depth, but also the width of our networks without significant performance penalty."

**Inception networks.** Modules "stacked upon each other, with occasional max-pooling layers with stride 2 to halve the resolution of the grid"; lower layers stay traditional convolutions "for technical reasons (memory efficiency during training)" — "not strictly necessary, simply reflecting some infrastructural inefficiencies in our current implementation." A claimed practical dividend: Inception-based designs can be "2 − 3× faster than similarly performing networks with non-Inception architecture, however this requires careful manual design at this point."

**GoogLeNet (§5, Table 1).** The ILSVRC-14 incarnation — "the exact same topology (trained with different sampling methods) was used for 6 out of the 7 models in our ensemble":

| type | patch size / stride | output size | depth | #1×1 | #3×3 reduce | #3×3 | #5×5 reduce | #5×5 | pool proj | params | ops |
|---|---|---|---|---|---|---|---|---|---|---|---|
| convolution | 7×7/2 | 112×112×64 | 1 | | | | | | | 2.7K | 34M |
| max pool | 3×3/2 | 56×56×64 | 0 | | | | | | | | |
| convolution | 3×3/1 | 56×56×192 | 2 | | 64 | 192 | | | | 112K | 360M |
| max pool | 3×3/2 | 28×28×192 | 0 | | | | | | | | |
| inception (3a) | | 28×28×256 | 2 | 64 | 96 | 128 | 16 | 32 | 32 | 159K | 128M |
| inception (3b) | | 28×28×480 | 2 | 128 | 128 | 192 | 32 | 96 | 64 | 380K | 304M |
| max pool | 3×3/2 | 14×14×480 | 0 | | | | | | | | |
| inception (4a) | | 14×14×512 | 2 | 192 | 96 | 208 | 16 | 48 | 64 | 364K | 73M |
| inception (4b) | | 14×14×512 | 2 | 160 | 112 | 224 | 24 | 64 | 64 | 437K | 88M |
| inception (4c) | | 14×14×512 | 2 | 128 | 128 | 256 | 24 | 64 | 64 | 463K | 100M |
| inception (4d) | | 14×14×528 | 2 | 112 | 144 | 288 | 32 | 64 | 64 | 580K | 119M |
| inception (4e) | | 14×14×832 | 2 | 256 | 160 | 320 | 32 | 128 | 128 | 840K | 170M |
| max pool | 3×3/2 | 7×7×832 | 0 | | | | | | | | |
| inception (5a) | | 7×7×832 | 2 | 256 | 160 | 320 | 32 | 128 | 128 | 1072K | 54M |
| inception (5b) | | 7×7×1024 | 2 | 384 | 192 | 384 | 48 | 128 | 128 | 1388K | 71M |
| avg pool | 7×7/1 | 1×1×1024 | 0 | | | | | | | | |
| dropout (40%) | | 1×1×1024 | 0 | | | | | | | | |
| linear | | 1×1×1000 | 1 | | | | | | | 1000K | 1M |
| softmax | | 1×1×1000 | 0 | | | | | | | | |

"#3×3 reduce" / "#5×5 reduce" = the number of 1×1 filters in the reduction layer before that convolution; "pool proj" = 1×1 filters after the built-in max-pooling; all reductions/projections use ReLU, as do all convolutions including those inside the modules. Input: 224×224 RGB "with mean subtraction." "The network is **22 layers deep when counting only layers with parameters (or 27 layers if we also count pooling)**"; about 100 independent building blocks in total, a count that "depends on the machine learning infrastructure system used". The paper states only the ratio "12× fewer parameters" than Krizhevsky et al.'s architecture, not a total; added up, Table 1's "params" column gives about 6.8M (6,797.7K). Average pooling replaces the FC stack before the classifier (based on Lin et al.), plus "an extra linear layer" kept for fine-tuning convenience ("it is mostly convenience and we do not expect it to have a major effect"); "a move from fully connected layers to average pooling improved the top-1 accuracy by about 0.6%, however the use of dropout remained essential even after removing the fully connected layers."

**Auxiliary classifiers (§5).** Concern: propagating gradients through a network this deep. Since "the features produced by the layers in the middle of the network should be very discriminative," two small side-networks are attached to the outputs of Inception (4a) and (4d), with which the authors "would expect to encourage discrimination in the lower stages in the classifier, increase the gradient signal that gets propagated back, and provide additional regularization." During training their losses join the total with "a discount weight (the losses of the auxiliary classifiers were weighted by 0.3). At inference time, these auxiliary networks are discarded." Structure: 5×5/3 average pooling (→4×4×512 from 4a, 4×4×528 from 4d) → 128-filter 1×1 conv + ReLU → FC 1024 + ReLU → 70% dropout → 1000-way softmax (the *main* classifier's dropout is 40%, per Table 1).

**Training (§6).** DistBelief distributed system, "CPU based implementation only," with a rough estimate that GoogLeNet "could be trained to convergence using few high-end GPUs within a week, the main limitation being the memory usage." Asynchronous SGD, momentum 0.9, "fixed learning rate schedule (decreasing the learning rate by 4% every 8 epochs)," Polyak averaging for the inference model. Image sampling "changed substantially over the months leading to the competition, and already converged models were trained on with other options, sometimes in conjunction with changed hyperparameters, like dropout and learning rate, so it is hard to give a definitive guidance to the most effective single way to train these networks." One prescription "verified to work very well after the competition": sample patches whose size "is distributed evenly between 8% and 100% of the image area" and whose aspect ratio "is chosen randomly between 3/4 and 4/3"; Andrew Howard's photometric distortions, found "useful to combat overfitting to some extent" (the patch sampling and the distortions are both forms of [data-augmentation](../concepts/data-augmentation.md), a term the paper does not use); random interpolation (bilinear, area, nearest neighbor, cubic, equal probability) for resizing — adopted late, "we could not tell definitely whether the final results were affected positively by their use."

## Results
**Classification setup (§7).** ILSVRC-2014: 1000 leaf-node Imagenet categories; "about 1.2 million images for training, 50,000 for validation and 100,000 images for testing"; top-5 error for ranking. "We participated in the challenge with no external data used for training." Test-time machinery: (1) ensemble of **7** independently-trained GoogLeNet models (including one wider version), "trained with the same initialization (even with the same initial weights, mainly because of an oversight) and learning rate policies," differing only in sampling and input order (§7's account; §6, quoted under Training above, says already converged models were trained on "sometimes in conjunction with changed hyperparameters"); (2) aggressive cropping: each image resized to 4 scales (shorter side 256/288/320/352), take left/centre/right (or top/centre/bottom) squares, and per square the 4 corners + centre 224×224 crops plus the whole square resized to 224×224, all mirrored — "4×3×6×2 = 144 crops per image," noting "such aggressive cropping may not be necessary in real applications"; (3) softmax probabilities "averaged over multiple crops and over all the individual classifiers" (max-pooling over crops / averaging over classifiers tested and inferior).

**Headline (Table 2).** "Our final submission in the challenge obtains a top-5 error of **6.67% on both the validation and testing data, ranking the first among other participants**" — "a 56.5% relative reduction compared to the SuperVision approach in 2012, and about 40% relative reduction compared to the previous year's best approach (Clarifai), both of which used external data for training the classifiers."

| Team | Year | Place | Error (top-5) | Uses external data |
|---|---|---|---|---|
| SuperVision | 2012 | 1st | 16.4% | no |
| SuperVision | 2012 | 1st | 15.3% | Imagenet 22k |
| Clarifai | 2013 | 1st | 11.7% | no |
| Clarifai | 2013 | 1st | 11.2% | Imagenet 22k |
| MSRA | 2014 | 3rd | 7.35% | no |
| VGG | 2014 | 2nd | 7.32% | no |
| GoogLeNet | 2014 | 1st | 6.67% | no |

*(Transcription note: `pdftotext` displaces this table's last column by one row; the associations above are restored from the original layout and triple-checked — the paper's own "56.5% relative reduction … about 40% relative reduction … both of which used external data" arithmetic resolves to the 15.3% and 11.2% rows (1 − 6.67/15.3 ≈ 56.4% reduction; 1 − 6.67/11.2 ≈ 40.4%), the AlexNet source confirms 15.3% used Fall-2011 (22K-category) pre-training, and the VGG source confirms Clarifai's 11.7% was without outside data.)*

**Ensemble/crop breakdown (Table 3, all on validation; single-model rows use the model with the lowest top-1 error rate):**

| Number of models | Number of crops | Cost | Top-5 error | compared to base |
|---|---|---|---|---|
| 1 | 1 | 1 | 10.07% | base |
| 1 | 10 | 10 | 9.15% | -0.92% |
| 1 | 144 | 144 | 7.89% | -2.18% |
| 7 | 1 | 7 | 8.09% | -1.98% |
| 7 | 10 | 70 | 7.62% | -2.45% |
| 7 | 144 | 1008 | 6.67% | -3.45% |

"[T]he benefit of more crops becomes marginal after a reasonable number of crops are present" (§7).

**Detection (§8, Tables 4–5).** Task: bounding boxes over 200 classes; correct if class matches and boxes overlap ≥50% (Jaccard index, i.e. intersection over union, IoU); metric mAP. GoogLeNet's approach "is similar to the R-CNN by [6], but is augmented with the Inception model as the region classifier"; region proposals combine Selective Search (superpixel size increased 2×, halving its proposals) with 200 multi-box predictions, "resulting, in total, in about 60% of the proposals used by [6], while increasing the coverage from 92% to 93%"; the proposal change gives "a 1% improvement of the mean average precision for the single model case"; an ensemble of 6 ConvNets classifying each region "improves results from 40% to 43.9% accuracy." **Three** explicit non-uses *(counted as two until 2026-08-26)*. §8's prose states two, "contrary to R-CNN, we did not use bounding box regression due to lack of time," and "the GoogLeNet entry did not use the localization data for pretraining," and Table 5 records two, with **no** in both the GoogLeNet row's **Contextual model** and **Bounding box regression** cells. §9 (Conclusions) returns to the two that Table 5 records, presenting them as evidence: "our detection work was competitive despite of neither utilizing context nor performing bounding box regression and this fact provides further evidence of the strength of the Inception architecture." Official results — "compared to the 2013 result, the accuracy has almost doubled":

| Team | Year | Place | mAP | external data | ensemble | approach |
|---|---|---|---|---|---|---|
| UvA-Euvision | 2013 | 1st | 22.6% | none | ? | Fisher vectors |
| Deep Insight | 2014 | 3rd | 40.5% | ImageNet 1k | 3 | CNN |
| CUHK DeepID-Net | 2014 | 2nd | 40.7% | ImageNet 1k | ? | CNN |
| GoogLeNet | 2014 | 1st | **43.9%** | ImageNet 1k | 6 | CNN |

*(Same `pdftotext` column-displacement caveat as Table 2; approach values restored — UvA-Euvision is the Fisher-vector entry, the 2014 teams are CNNs. For the external-data column, the paper explains that "The external data is typically the ILSVRC12 classification data for pre-training a model that is later refined on the detection data".)*

Single-model detection (Table 5): Trimps-Soushen 31.6%, Berkeley Vision 34.5%, UvA-Euvision 35.4%, CUHK DeepID-Net2 37.7%, **GoogLeNet 38.02%** (no contextual model, no bounding-box regression), Deep Insight 40.2% (contextual model + bbox regression) — "the top performing model is by Deep Insight and surprisingly only improves by 0.3 points with an ensemble of 3 models while the GoogLeNet obtains significantly stronger results with the ensemble."

## Figures

**Figure 1 — fine-grained classes (p.3).** Two of the 1000 ILSVRC-2014 classes — the paper's illustration of fine-grained categories, for which high-quality training sets can be tricky and expensive to create, "especially if expert human raters are necessary to distinguish between" them.

![Figure 1(a): Siberian husky](../figures/src-googlenet-2014/fig-01-page-3.png)
*Panel (a), Siberian husky. Source: Szegedy et al. (2014), Going Deeper with Convolutions, Fig 1.*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

![Figure 1(b): Eskimo dog](../figures/src-googlenet-2014/fig-02-page-3.png)
*Panel (b), Eskimo dog. Source: Szegedy et al. (2014), Going Deeper with Convolutions, Fig 1. (The extractor exported the two panels as separate files under one figure label; panel identities assigned from the page layout — (a) left, (b) right.)*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 2 — the Inception module (p.5).** Left: naïve version (parallel 1×1/3×3/5×5 convolutions + 3×3 max pooling, filter concatenation). Right: the deployed version with 1×1 dimension reductions before the 3×3/5×5 convolutions and a 1×1 projection after the pooling path.

![Figure 2: Inception module, naive (a) and with dimension reductions (b)](../figures/src-googlenet-2014/fig-03-page-5.png)
*Source: Szegedy et al. (2014), Going Deeper with Convolutions, Fig 2. (The extracted image cuts through the panel sub-captions, which read (a) Inception module, naïve version, and (b) Inception module with dimension reductions.)*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

**Figure 3 — GoogLeNet "with all the bells and whistles" (p.7).** The full 22-layer schematic: conv/pool stem (including two LocalRespNorm layers, i.e. local response normalization), nine stacked Inception modules (DepthConcat blocks), the two auxiliary softmax branches off Inception (4a) and (4d), and the average-pool → FC → softmax head.

![Figure 3: GoogLeNet network schematic](../figures/src-googlenet-2014/fig-04-page-7.png)
*Source: Szegedy et al. (2014), Going Deeper with Convolutions, Fig 3.*
*Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**The Inception module — sparse in spirit, dense in execution.** Where [VGGNet](src-vggnet-2014.md) asked — in this vault's editorial framing of that paper's philosophy — "how deep can one filter size go?", this paper asks what should a *layer* look like if the optimal network is sparse but the hardware is dense? Its answer — parallel multi-scale convolutions with 1×1 dimension reductions, concatenated — let depth and width grow "while keeping the computational budget constant": 22 layers, "12× fewer parameters" than AlexNet "while being significantly more accurate", a 1.5-billion-multiply-add design budget (for "most of the experiments"), and first place in both ILSVRC-2014 classification and detection. Two supporting innovations travelled with it: **1×1 convolutions repurposed as "dimension reduction modules"** (the paper's term; Network-in-Network had proposed its approach "to increase the representational power of neural networks"), and **auxiliary classifiers**, with which the authors "would expect to … increase the gradient signal that gets propagated back" in very deep training. Equally influential, in hindsight (post-publication framing, not a source claim), was the paper's framing of **efficiency as a design constraint** — power, memory, and mobile/embedded use are named in the introduction "rather than having a sheer fixation on accuracy numbers."

## Lineage

**Grew out of**

- Arora, 2013, Provable bounds for learning some deep representations (`arora2013provable`; idea; no page here). For: Inception, a deep convolutional network architecture built from stacked Inception modules. Kept: the idea of an optimal sparse network, built layer by layer by grouping units whose activations are correlated. Changed: the sparse structure is approximated by hand with ready-made dense components: 1×1, 3×3 and 5×5 convolutions and pooling side by side. “one can view the Inception model as a logical culmination of \[12\] while taking inspiration and guidance from the theoretical work by Arora et al \[2\]” (PDF p. 2)
- Lin, 2013, Network in network (`lin2013nin`; method; no page here). For: Inception, a deep convolutional network architecture built from stacked Inception modules. Kept: extra convolutions with 1×1 filters inside the network, and the wish to raise its depth. Changed: the 1×1 convolutions serve mainly to reduce dimensions before the costly larger filters, inside a new module with parallel branches. “codenamed Inception, which derives its name from the Network in network paper by Lin et al \[12\]” (PDF p. 2)

**Source not named**

- The Hebbian principle and the intuition of multi-scale processing, both named in the abstract as the basis of the design: no work is cited as the source of either; for several scales the paper names only a similar earlier approach (Serre 2007).
- The auxiliary classifiers on intermediate layers, part of the training objective of GoogLeNet: no source is given.

**Led to**

- [YOLO](src-yolo-2016.md) (method)

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: All convolutions of GoogLeNet use the rectified linear activation, for which the paper cites AlexNet. GoogLeNet is also more accurate than AlexNet, which won the same image recognition challenge two years earlier, with far fewer parameters.
- [src-vggnet-2014](src-vggnet-2014.md) (compares-with) VGGNet: VGG was the runner-up in the same image classification challenge that GoogLeNet won, and stands beside it in the results table. VGG stacks many layers of one small filter size; GoogLeNet places filters of several sizes side by side.
- inception-module (introduces) Inception module: The paper introduces the Inception module, which runs filters of different sizes alongside a pooling step and joins their outputs. A preliminary step reduces the amount of data processed by the larger filters.
- [convolution](../concepts/convolution.md) (applies) Convolution: Inception is a deep neural network built from convolutions, which slide small learned filters over a map of features. It uses smaller convolutions first, to reduce what the larger, more expensive ones have to process.
- [dropout](../concepts/dropout.md) (related) Dropout: Dropout is a remedy for overfitting, that is, learning the training examples too closely. The authors found that their network still needed it after its fully connected layers had been removed.
- ensemble (related) Ensemble: The authors averaged predictions from several independently trained versions of GoogLeNet for the challenge. The combined predictions had a lower error rate than those from a single network.
- pooling (related) Pooling: GoogLeNet uses pooling alongside filters inside Inception modules, to reduce resolution between modules, and to average outputs before final classification.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-yolo-2016](src-yolo-2016.md) (led-to) YOLO: A later paper whose core contribution grew out of this one.
- [src-batchnorm-2015](src-batchnorm-2015.md) (later-work) Batch normalization: A later paper that takes something from this work into its own.
- [src-clip-2021](src-clip-2021.md) (later-work) CLIP: A later paper that sets itself beside this work.
- [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md) (later-work) Deep learning for diabetic retinopathy: A later paper that takes something from this work into its own.
- [src-efficientnet-2019](src-efficientnet-2019.md) (later-work) EfficientNet: A later paper that sets itself beside this work.
- [src-mask-rcnn-2020](src-mask-rcnn-2020.md) (later-work) Mask R-CNN: A later paper that sets itself beside this work.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that sets itself beside this work.
- [src-resnet-2015](src-resnet-2015.md) (later-work) ResNet: A later paper that sets itself beside this work.
- [src-simclr-2020](src-simclr-2020.md) (later-work) SimCLR: A later paper that takes something from this work into its own.
- [src-skin-cancer-classification-2017](src-skin-cancer-classification-2017.md) (later-work) Skin cancer classification with deep networks: A later paper that takes something from this work into its own.

## Common confusions
- **Inception vs GoogLeNet.** "Inception" = the architecture codename (the module + the design philosophy); "GoogLeNet" = the ILSVRC-14 *team name* (homage to LeNet 5) **and** the particular 22-layer incarnation in Table 1. The ensemble contained 7 models — 6 share Table 1's exact topology, 1 is "a deeper and wider Inception network, the quality of which was slightly inferior, but adding it to the ensemble seemed to improve the results marginally"; the paper omits its details because, it says, its experiments showed the influence of the exact architectural parameters to be relatively minor.
- **Which ILSVRC-2014 track did who win?** Classification: **GoogLeNet 1st (6.67%)**, VGG 2nd (7.32%), MSRA 3rd (7.35%) — this paper's Table 2. Localization: **VGG 1st (25.3%)** — recorded in the VGG paper, whose comparison table also lists GoogLeNet at 26.7% (this paper does not cover the localization track; the [src-vggnet-2014](src-vggnet-2014.md) page spells it "localisation" after its British-English source). Detection: **GoogLeNet 1st (43.9% mAP)** — this paper's Table 4. Three tracks, three metrics (top-5 error / localization error / mAP).
- **6.67% or 6.7%? 7.89% or 7.9%?** The same results at different rounding: the VGG paper's comparison table rounds GoogLeNet's 6.67% ensemble and 7.89% single-model (1 net, 144 crops, Table 3 here) to 6.7% and 7.9%. Likewise VGG's 7.32% here appears as 7.3% on the [src-vggnet-2014](src-vggnet-2014.md) page — both transcriptions are verbatim from their respective sources.
- **69.8% or 74.8%?** Neither figure is from this paper, which reports no absolute top-1 accuracy (only a top-1 gain of "about 0.6%" from average pooling, §5); its headline metric is top-5 error. The MobileNet paper's own benchmark lists GoogleNet at 69.8% in its Table 8 column headed ImageNet Accuracy (see [src-mobilenet-2017](src-mobilenet-2017.md)), and the EfficientNet paper writes that GoogleNet "achieves 74.8% top-1 accuracy with about 6.8M parameters" (see [src-efficientnet-2019](src-efficientnet-2019.md)). Both are later papers' figures, not conversions of this paper's 6.67% top-5 error.
- **"22 layers" counts parameterised layers only** — "or 27 layers if we also count pooling"; about 100 building blocks in total, a count the paper says "depends on the machine learning infrastructure system used". Compare the counting convention on the VGG page (weight layers = conv + FC).
- **~1.2M or 1.3M ILSVRC training images?** This paper says "about 1.2 million"; the VGG paper says "1.3M"; the [src-resnet-2015](src-resnet-2015.md) page carries a third rounding, "1.28 million" — the same ILSVRC-2012 training set (the VGG paper says the ILSVRC-2012 dataset "was used for ILSVRC 2012–2014 challenges") under different roundings, not a data discrepancy. The AlexNet paper's "roughly 1.2 million" is a different case: that paper gives it, with 150,000 testing images, for ILSVRC in general and then names ILSVRC-2010 as "the version on which we performed most of our experiments"; the VGG paper gives the 2012–2014 dataset 100K test images (this paper says 100,000 for 2014), so it is not the same set.
- **Auxiliary classifiers exist only during training.** GoogLeNet does not produce three predictions at test time — "At inference time, these auxiliary networks are discarded." Their training losses are down-weighted by 0.3.
- **1×1 convolutions: three papers, three roles.** Network-in-Network's approach, which this paper says "could be viewed as additional 1 × 1 convolutional layers", was proposed "to increase the representational power of neural networks"; VGG's config C uses them to add nonlinearity *without* touching the receptive field; GoogLeNet uses them "mainly as dimension reduction modules" (with ReLU, so still dual-purpose). Same operation, different design intent.
- **Dimension reduction vs ResNet's "bottleneck" block.** Here, 1×1 convolutions "compute reductions before the expensive 3×3 and 5×5 convolutions" inside parallel branches, and in that passage the paper's "bottleneck" is the computational limit they remove (§3 uses the word differently, for overfitting with limited labelled data: "This can become a major bottleneck"). [ResNet](src-resnet-2015.md)'s bottleneck block is a serial 1×1–3×3–1×1 stack: the 1×1 layers reduce then restore dimensions, and the narrow 3×3 is the bottleneck. Same ingredient, different arrangement and a different referent for the word.
- **LRN (local response normalization) had not disappeared in 2014.** GoogLeNet's stem includes two LocalRespNorm layers (Figure 3 — *derived observation from the schematic; the prose does not discuss LRN*). This sits alongside, not against, the VGG paper's same-year finding that LRN "does not improve" VGG's nets.

## Glossary terms
- **Inception module** — the parallel 1×1/3×3/5×5 + pooling block with concatenated outputs; naïve vs dimension-reduced versions.
- **Dimension reduction** — the paper's term for a 1×1 convolution (with ReLU) that shrinks the channel count before an expensive convolution. In the 1×1-reduction passage the paper's "bottleneck" is the computational limit these reductions remove, not the layer itself; for ResNet's "bottleneck" block see [src-resnet-2015](src-resnet-2015.md) and Common confusions.
- **Filter concatenation / DepthConcat** — stacking the parallel paths' output filter banks into one tensor along the channel dimension.
- **Auxiliary classifier** — a small side-network (avg-pool → 1×1 conv → FC → dropout 70% → softmax) attached to an intermediate module during training; loss weight 0.3; removed at inference.
- **Multiply-adds** — the paper's compute currency: "For most of the experiments, the models were designed to keep a computational budget of 1.5 billion multiply-adds at inference time" (§1). The paper's text does not tie this budget to Table 1's per-layer "ops" column. The [ResNet](src-resnet-2015.md) paper counts compute as FLOPs (multiply-adds); on why fewer multiply-adds need not mean faster, see [convolution](../concepts/convolution.md).
- **Polyak averaging** — using a running average of parameters to create the final inference model.
- **144-crop evaluation** — 4 scales × 3 squares × (4 corners + centre + whole-square) × 2 mirrors at test time.
- **Hebbian principle** — "neurons that fire together, wire together"; the intuition the sparse-construction theory resonates with.
- **DistBelief** — Google's distributed machine learning system [4], used here with "modest amount of model and data-parallelism"; the authors "used CPU based implementation only".
- **mAP / Jaccard overlap** — detection scoring: mean average precision over 200 classes, a detection counting as correct if it matches the ground-truth class and its box overlaps the ground truth by at least 50% (Jaccard index, i.e. intersection over union, IoU).
- **LRN / LocalRespNorm** — local response normalization; Figure 3 shows two LocalRespNorm layers in GoogLeNet's stem, and the paper's prose does not discuss them.

## Quotes
> The main hallmark of this architecture is the improved utilization of the computing resources inside the network. *(Abstract, p.1)*

> Our GoogLeNet submission to ILSVRC 2014 actually uses 12× fewer parameters than the winning architecture of Krizhevsky et al [9] from two years ago, while being significantly more accurate. *(§1, p.1)*

> Although the strict mathematical proof requires very strong conditions, the fact that this statement resonates with the well known Hebbian principle – neurons that fire together, wire together – suggests that the underlying idea is applicable even under less strict conditions, in practice. *(§3, p.3)*

> That is, 1×1 convolutions are used to compute reductions before the expensive 3×3 and 5×5 convolutions. *(§4, p.5)*

> The network is 22 layers deep when counting only layers with parameters (or 27 layers if we also count pooling). *(§5, p.6)*

> One must be cautious though: although the proposed architecture has become a success for computer vision, it is still questionable whether its quality can be attributed to the guiding principles that have lead to its construction. *(§3, p.4)*

> Our results seem to yield a solid evidence that approximating the expected optimal sparse structure by readily available dense building blocks is a viable method for improving neural networks for computer vision. *(§9 Conclusions, p.10)*

> Although it is expected that similar quality of result can be achieved by much more expensive networks of similar depth and width, our approach yields solid evidence that moving to sparser architectures is feasible and useful idea in general. *(§9 Conclusions, p.11)*

## Open Questions
- The paper's own caution is striking: did Inception win *because of* the sparse-approximation theory, or merely alongside it? Its proposed verification — automated tools finding "similar, but better topology" from the same principles — anticipates the architecture-search research programme (post-publication framing).
- How much do the auxiliary classifiers actually contribute? The paper states the expected mechanisms (gradient signal, regularisation) but reports no ablation isolating them.
- The 7-model ensemble was trained "with the same initialization (even with the same initial weights, mainly because of an oversight)" — how much ensemble diversity was lost, and would proper random restarts have improved 6.67%?
- Table 1's "ops" column sums to roughly the stated 1.5-billion multiply-add budget — a vault maintenance pass could verify the per-row arithmetic once a concepts page on compute accounting exists.
- GoogLeNet kept LRN (Figure 3) the same year VGG abandoned it; when LRN actually vanished from practice is an open thread; see also [normalization](../concepts/normalization.md) (the [BatchNorm](src-batchnorm-2015.md) paper removed Local Response Normalization from its own Inception variant).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-googlenet-2014-reverify.md`). All numbers (Tables 1–5 cell-by-cell), figures, metadata, and prose re-verified clean. 3 quote-boundary fixes applied in `## Method` — inline quotes extended to the source's full contiguous span (each verified against the pdftotext extract): (1) "…to halve the resolution **of the grid**" (§4); (2) "**it is** mostly convenience…" (§5); (3) "…the use of dropout remained essential **even after removing the fully connected layers**" (§5). These were end/start truncations of otherwise-verbatim spans (style-level, not fidelity errors); extended for the stricter house bar. Status stays `ai-verified`; the four AI-audit fields preserved (no factual change — added words are the source's own).

</details>

