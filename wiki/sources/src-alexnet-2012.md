---
title: "ImageNet classification with deep convolutional neural networks (AlexNet)"
type: source
tags: [CNN, CV, image-classification, ReLU, dropout, GPU, data-augmentation]
created: 2026-06-06
last_updated: 2026-12-27
status: cross-verified
sources: [krizhevsky2012imagenet]
citation_key: krizhevsky2012imagenet
url: "https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf"
year: 2012
category: cv
architecture_family: cnn
paradigm: supervised
task: image-classification
venue: "NIPS 2012 (Advances in Neural Information Processing Systems 25; the conference is now known as NeurIPS)"
key_innovation: "Showed that a large, deep convolutional neural network (five convolutional + three fully-connected layers, 60 million parameters) trained end-to-end on raw pixels — made practical by ReLU nonlinearities, a two-GPU implementation, data augmentation, and dropout — achieved (as of 2012) by far the best results ever reported on the ILSVRC-2010/2012 subsets of ImageNet (37.5%/17.0% top-1/top-5 test error on ILSVRC-2010); a seven-CNN ensemble variant, two of whose members were pre-trained on the ImageNet Fall 2011 release, won ILSVRC-2012 with a top-5 test error of 15.3% versus 26.2% for the second-best entry."
lineage: [ciresan2011flexible, hinton2012dropout]
audit_scope: facts-and-teaching
audited_on: 2026-10-21
audited_by: paper-audit-v0.21.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# ImageNet Classification with Deep Convolutional Neural Networks (2012)

*Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton (University of Toronto). Published in Advances in Neural Information Processing Systems 25 (NIPS 2012 — the conference now known as NeurIPS); no arXiv version was found (arXiv API title, abstract and author searches, 2026-10-21; Semantic Scholar and OpenAlex list none), and no DOI of the proceedings paper was found (the only DOI found in Crossref or DataCite, 10.1145/3065386, is the 2017 *Communications of the ACM* reprint), so this page's identifier is the canonical proceedings URL. Winner of the ILSVRC-2012 image-classification competition. The paper never calls the network "AlexNet" — that name was attached by the community afterwards (see Common confusions).*

## TL;DR
AlexNet is the deep convolutional neural network — **60 million parameters, 650,000 neurons, five convolutional + three fully-connected layers** — whose seven-CNN ensemble variant won the ILSVRC-2012 ImageNet competition with a **top-5 test error of 15.3%, against 26.2%** for the second-best (non-deep-learning) entry; the single network scored 18.2% top-5 on the ILSVRC-2012 validation set. On ILSVRC-2010 it reached top-1/top-5 errors of **37.5% / 17.0%**, "considerably better than the previous state-of-the-art." Its decisive ingredients were engineering as much as architecture: non-saturating **ReLU** units for several-times-faster training, a highly optimized **two-GPU** implementation (5–6 days on two GTX 580 3GB cards), aggressive **data augmentation**, and **dropout** in the fully-connected layers to control overfitting. *(Its conventional status as the trigger of the deep-learning era in computer vision is post-2012 context, not a claim of the source — see "Why it mattered".)*

## 🎓 For the newcomer

- **Intuition.** The strongest earlier ILSVRC results the paper compares against (§6) averaged several classifiers built on separately computed feature encodings: six sparse-coding models, or Fisher Vectors computed from densely-sampled features ("SIFT + FVs", Table 1). This paper instead feeds the network (centered) **raw RGB pixels** and lets it *learn* every stage of the representation end-to-end, using a convolutional architecture whose built-in assumptions (local pixel dependencies, statistics that are stationary across the image) supply the prior knowledge the data can't. The paper names what made this feasible (§1): **enough labeled data**, since recent datasets such as ImageNet "contain enough labeled examples" (here the roughly 1.2 million training images of its ILSVRC subset); **enough compute**, since current GPUs paired with "a highly-optimized implementation of 2D convolution" are powerful enough (the paper writes its own two-GPU implementation); and **enough regularization** (data augmentation + dropout) to keep 60 million parameters from overfitting. The result was not an incremental gain: relative to the second-best ILSVRC-2012 entry, top-5 error fell by more than 40% in relative terms (a derived comparison, 26.2% → 15.3% — the winning 15.3% came from a seven-CNN ensemble, two of whose members were first trained on the 15-million-image ImageNet Fall 2011 release, not from a single model trained on ILSVRC alone; see Results and Common confusions).

- **Prerequisites**: [convolution](../concepts/convolution.md) / cnn (what a convolutional layer computes; kernels/filters and feature maps), backpropagation and stochastic-gradient-descent (how it is trained), [softmax](../concepts/softmax.md) (the 1000-way output), overfitting (why regularization is the paper's second theme), relu and [dropout](../concepts/dropout.md) (two pre-existing techniques it relies on), image-classification / ImageNet (the task and benchmark).

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Dropout ≈ bagging/ensembling.* Randomly zeroing each hidden neuron with probability 0.5 means every training step samples a *different* thinned sub-network, all sharing weights; at test time, using all neurons with halved outputs approximates averaging the predictions of exponentially many sub-networks. **As an analogy**, this is the variance-reduction logic of bagging — average many models fit to perturbed versions of the problem — implemented inside one network rather than as separate fits.
  - *Saturating activations ≈ a flattening link function.* A logistic curve has near-zero slope at extreme inputs, so anything estimated through its tails moves vanishingly slowly; tanh and sigmoid neurons stall gradient-descent training the same way. ReLU, $`f(x) = \max(0, x)`$, keeps a constant unit slope on its active side. **As an analogy**, it is like reparameterizing to a scale where the signal does not flatten — the optimizer always sees a usable gradient.
  - *Data augmentation ≈ encoding known invariances as pseudo-data.* A horizontally flipped cat photo is still a cat, so the authors multiply their training set ×2048 with label-preserving crops and reflections. **As an analogy**, it resembles building a known measurement-invariance into an analysis by re-expressing each record in equivalent forms — the model is forced to ignore nuisance variation (object position, mirror orientation, illumination intensity) because the data now exhibit it explicitly.

- **Why it mattered.** Within the source: its results show that "a large, deep convolutional neural network is capable of achieving record-breaking results on a highly challenging dataset using purely supervised learning" and that "the depth really is important for achieving our results" (§7: removing any single convolutional layer degrades performance; §1 adds that none holds more than 1% of the parameters); the authors add that "all of our experiments suggest that our results can be improved simply by waiting for faster GPUs and bigger datasets to become available" (§1). The closing discussion adds the counterweight that "we still have many orders of magnitude to go in order to match the infero-temporal pathway of the human visual system" (§7). As post-2012 context (not a source claim): the ILSVRC-2012 win is conventionally treated as the event that converted the computer-vision community to deep learning; the later ImageNet winners in this vault ([VGGNet](src-vggnet-2014.md), [GoogLeNet](src-googlenet-2014.md), [ResNet](src-resnet-2015.md)) are commonly seen as following this recipe. VGG's paper names AlexNet and one other work as inspiration for its design principles ("inspired by Ciresan et al. (2011); Krizhevsky et al. (2012)", its §2), GoogLeNet's paper compares its number of parameters and its accuracy with AlexNet, and ResNet still uses AlexNet's colour augmentation and 10-crop testing (per its page).

## Background
Until shortly before this work, labeled image datasets were small — "on the order of tens of thousands of images" (NORB, Caltech-101/256, CIFAR-10/100) — and simple recognition tasks were nearly solved at that scale (best MNIST error <0.3%, approaching human performance). But "objects in realistic settings exhibit considerable variability," requiring much larger training sets; the new larger datasets included LabelMe ("hundreds of thousands of fully-segmented images") and **ImageNet** — "over 15 million labeled high-resolution images in over 22,000 categories" (§1).

Learning thousands of object classes from millions of images demands a model with large learning capacity, yet the task's complexity cannot be fully specified even by ImageNet, "so our model should also have lots of prior knowledge to compensate for all the data we don't have" (§1). **Convolutional neural networks** "constitute one such class of models" (§1): they make "strong and mostly correct assumptions about the nature of images (namely, stationarity of statistics and locality of pixel dependencies)," their capacity can be controlled by varying depth and breadth, and compared with standard feedforward networks with similarly-sized layers they have far fewer connections and parameters, so they are easier to train, "while their theoretically-best performance is likely to be only slightly worse." The remaining obstacle was cost — CNNs "have still been prohibitively expensive to apply in large scale to high-resolution images" — and the paper reports that current GPUs paired with a highly optimized 2D-convolution implementation "are powerful enough to facilitate the training of interestingly-large CNNs" (§1), while the network's size stays "limited mainly by the amount of memory available on current GPUs and by the amount of training time that we are willing to tolerate." The GPU code was released publicly (cuda-convnet).

**The benchmark (§2).** The ILSVRC competitions use a subset of ImageNet: "roughly 1000 images in each of 1000 categories... roughly 1.2 million training images, 50,000 validation images, and 150,000 testing images." ILSVRC-2010 is the only version with available test-set labels, hence most experiments use it; the model also entered ILSVRC-2012. Two error rates are customary: **top-1**, and **top-5** ("the fraction of test images for which the correct label is not among the five labels considered most probable by the model"). Variable-resolution images were down-sampled to 256×256 (shorter side rescaled to 256, central patch cropped); the only preprocessing was subtracting the mean training-set activity from each pixel — the network trains "on the (centered) raw RGB values of the pixels."

## Method
**Overall architecture (§3, §3.5; Figure 2).** Eight learned layers: five convolutional, three fully-connected, ending in a 1000-way [softmax](../concepts/softmax.md). The network maximizes the multinomial logistic regression objective. Layer specifications (numbers verbatim from §3.5; wording paraphrased):
- **conv1**: filters the 224×224×3 input with **96 kernels of size 11×11×3, stride 4**;
- **conv2**: 256 kernels of size 5×5×48 (input: the response-normalized and pooled output of conv1);
- **conv3**: 384 kernels of size 3×3×256 (connected to *all* kernel maps of conv2 — the one cross-GPU layer among conv3–5);
- **conv4**: 384 kernels of size 3×3×192;
- **conv5**: 256 kernels of size 3×3×192;
- **fc6, fc7**: 4096 neurons each; **fc8**: 1000-way softmax.

Response-normalization layers follow conv1 and conv2; max-pooling layers follow both response-normalization layers and conv5; ReLU is applied to the output of every convolutional and fully-connected layer. The kernels of conv2, conv4, and conv5 connect only to kernel maps on the same GPU. Figure 2's caption gives the network's neuron counts: input 150,528-dimensional, then **253,440–186,624–64,896–64,896–43,264–4096–4096–1000**.

The four "novel or unusual features" (§3), "sorted according to our estimation of their importance, with the most important first" (§3):

**1. ReLU nonlinearity (§3.1).** Replacing saturating nonlinearities ($`\tanh(x)`$ or $`(1+e^{-x})^{-1}`$) with the non-saturating **Rectified Linear Unit**, $`f(x) = \max(0, x)`$ — terminology following Nair and Hinton [20]. Deep CNNs with ReLUs "train several times faster than their equivalents with tanh units": a four-layer CNN reaches 25% training error on CIFAR-10 **six times faster** (Figure 1). The authors note they "are not the first to consider alternatives to traditional neuron models in CNNs" (Jarrett et al. [11] report that $`|\tanh(x)|`$ works particularly well with their contrast normalization and local average pooling on Caltech-101), but "on this dataset the primary concern is preventing overfitting, so the effect they are observing is different from the accelerated ability to fit the training set which we report when using ReLUs" — and "faster learning has a great influence on the performance of large models trained on large datasets."

**2. Training on two GPUs (§3.2).** A single GTX 580 has only 3GB of memory, too little for the full network, so half the kernels (neurons) are placed on each of two GPUs, which "communicate only in certain layers" — e.g., layer 3 reads all of layer 2's kernel maps, but layer 4 reads only same-GPU maps of layer 3. The connectivity pattern is tuned by cross-validation to budget communication. The scheme resembles Cireşan et al.'s "columnar" CNN [5], "except that our columns are not independent." It reduces top-1/top-5 error by **1.7% / 1.2%** versus a one-GPU net with half as many kernels per convolutional layer, and the two-GPU net trains in slightly less time (the paper's footnote 2 notes this comparison is biased *in favor of* the one-GPU net, which keeps the full final conv layer and following FC layers, making it bigger than "half the size").

**3. Local response normalization (§3.3).** ReLUs do not require input normalization to prevent saturation, but a local normalization scheme still "aids generalization." With $`a^i_{x,y}`$ the ReLU output of kernel $`i`$ at position $`(x,y)`$, the response-normalized activity is

```math
b^i_{x,y} = a^i_{x,y} \Big/ \Big( k + \alpha \sum_{j=\max(0,\, i-n/2)}^{\min(N-1,\, i+n/2)} (a^j_{x,y})^2 \Big)^{\beta}
```

where the sum runs over $`n`$ "adjacent" kernel maps at the same spatial position and $`N`$ is the layer's total kernel count; hyper-parameters $`k=2`$, $`n=5`$, $`\alpha=10^{-4}`$, $`\beta=0.75`$ (validation-set chosen). This implements "a form of lateral inhibition inspired by the type found in real neurons, creating competition for big activities amongst neuron outputs computed using different kernels." It resembles Jarrett et al.'s local contrast normalization [11] but "would be more correctly termed 'brightness normalization'" since the mean activity is not subtracted. Effect: top-1/top-5 reduced by **1.4% / 1.2%**; on CIFAR-10 a four-layer CNN improved from 13% to 11% test error.

**4. Overlapping pooling (§3.4).** A pooling layer is a grid of units spaced $`s`$ pixels apart, each summarizing a $`z \times z`$ neighborhood; $`s = z`$ gives traditional non-overlapping pooling, $`s < z`$ overlapping. AlexNet uses **$`s=2`$, $`z=3`$** throughout, reducing top-1/top-5 error by **0.4% / 0.3%** versus the output-size-equivalent $`s=2, z=2`$. The authors "generally observe during training that models with overlapping pooling find it slightly more difficult to overfit."

**Reducing overfitting (§4).** The 60-million-parameter network overfits 1.2M images badly without countermeasures (each training example imposes 10 bits of constraint on the image-to-label mapping — insufficient for so many parameters). Two techniques:
- **Data augmentation (§4.1)** — two computationally free forms (transformed images generated on CPU while the GPU trains on the previous batch):
  1. *Translations and horizontal reflections*: random **224×224 patches (and their horizontal reflections)** extracted from the 256×256 images, increasing the training set "by a factor of 2048" (highly interdependent, of course). At test time the network averages its softmax predictions over **ten patches**: the four corner patches + the center patch, plus their horizontal reflections. *(Footnote 4: this is why Figure 2's input is 224×224×3.)*
  2. *RGB intensity alteration*: PCA on the RGB pixel values across the ImageNet training set; to each training image add $`[\mathbf{p}_1, \mathbf{p}_2, \mathbf{p}_3][\alpha_1\lambda_1, \alpha_2\lambda_2, \alpha_3\lambda_3]^T`$, where $`\mathbf{p}_i, \lambda_i`$ are eigenvectors/eigenvalues of the 3×3 RGB covariance matrix and each $`\alpha_i`$ is drawn from a zero-mean Gaussian with standard deviation $`0.1`$, once per image per epoch. This "approximately captures... that object identity is invariant to changes in the intensity and color of the illumination," reducing top-1 error "by over 1%."
- **Dropout (§4.2)** — "the recently-introduced technique, called 'dropout' [10]": set each hidden neuron's output to zero with probability **0.5**; dropped neurons join neither the forward pass nor backpropagation, so "every time an input is presented, the neural network samples a different architecture, but all these architectures share weights." It reduces "complex co-adaptations" of neurons, forcing more robust features. At test time all neurons are used with outputs multiplied by 0.5 — "a reasonable approximation to taking the geometric mean of the predictive distributions produced by the exponentially-many dropout networks." Used in **the first two fully-connected layers**; without it the network "exhibits substantial overfitting"; with it, convergence takes roughly twice as many iterations.

**Learning details (§5).** Stochastic gradient descent, batch size **128**, momentum **0.9**, weight decay **0.0005** — and "weight decay here is not merely a regularizer: it reduces the model's training error." Update rule:

```math
v_{i+1} := 0.9 \cdot v_i - 0.0005 \cdot \epsilon \cdot w_i - \epsilon \cdot \Big\langle \frac{\partial L}{\partial w}\Big|_{w_i} \Big\rangle_{D_i}, \qquad w_{i+1} := w_i + v_{i+1}
```

with $`i`$ the iteration index, $`v`$ the momentum variable, $`\epsilon`$ the learning rate, and the bracket the batch-$`D_i`$ average gradient. Weights initialized from a zero-mean Gaussian with standard deviation 0.01; biases initialized to the constant 1 in conv2, conv4, conv5 and the fully-connected hidden layers (giving ReLUs positive inputs early), 0 elsewhere. One learning rate for all layers, initialized at 0.01, divided by 10 whenever validation error stopped improving — reduced three times before termination. Training: "roughly 90 cycles through the training set of 1.2 million images, which took five to six days on two NVIDIA GTX 580 3GB GPUs."

## Results
**ILSVRC-2010 (Table 1; test-set error %, the headline single-model result):**

| Model | Top-1 | Top-5 |
|---|---|---|
| Sparse coding [2] *(ILSVRC-2010 winner)* | 47.1% | 28.2% |
| SIFT + FVs [24] *(best published since)* | 45.7% | 25.7% |
| **CNN (this paper)** | **37.5%** | **17.0%** |

*(Footnote 5: without averaging predictions over the ten patches of §4.1, the CNN's errors are 39.0% and 18.3%.)*

**ILSVRC-2012 (Table 2; error %).** Test labels were not public, but validation and test rates "do not differ by more than 0.1%" in the authors' experience, so they are used interchangeably. Asterisked models were "pre-trained" to classify the **entire ImageNet Fall 2011 release** (15M images, 22K categories). The §6 text describes fine-tuning on ILSVRC-2012 for the single pre-trained CNN; for the seven-CNN ensemble it says only that two of its CNNs were pre-trained on the Fall 2011 release:

| Model | Top-1 (val) | Top-5 (val) | Top-5 (test) |
|---|---|---|---|
| SIFT + FVs [7] *(second-best contest entry)* | — | — | 26.2% |
| 1 CNN | 40.7% | 18.2% | — |
| 5 CNNs | 38.1% | 16.4% | **16.4%** |
| 1 CNN* | 39.0% | 16.6% | — |
| 7 CNNs* | 36.7% | 15.4% | **15.3%** |

The single CNN described in the paper achieves 18.2% top-5; averaging five similar CNNs gives 16.4%; one CNN with an extra sixth convolutional layer pre-trained on Fall-2011 then fine-tuned gives 16.6%; averaging the predictions of two CNNs pre-trained on the entire Fall 2011 release with the five gives the winning **15.3%**.

**ImageNet Fall 2009** (10,184 categories, 8.9 million images; half train / half test by literature convention): top-1/top-5 errors of **67.4% / 40.9%**, using the network above with an additional sixth convolutional layer over the last pooling layer — versus best published results of 78.1% and 60.9% [19]. The authors note that, with no established test set, their split "necessarily differs from the splits used by previous authors, but this does not affect the results appreciably."

**Qualitative evaluations (§6.1; Figures 3–4).** The first conv layer learned "a variety of frequency- and orientation-selective kernels, as well as various colored blobs," with a striking GPU specialization: GPU 1's 48 kernels are "largely color-agnostic," GPU 2's "largely color-specific" — occurring on every run, independent of random initialization (modulo GPU renumbering). Top-5 predictions on test images are mostly "reasonable" (e.g., only other cat types as alternative labels for a leopard); off-center objects (a mite in a corner) are still recognized. If two images produce 4096-dimensional last-hidden-layer feature vectors with a small Euclidean separation, the authors "say that the higher levels of the neural network consider them to be similar"; for five test images (Figure 4, right) the retrieved training images are "generally not close in L2" to the query at the pixel level (dogs and elephants in a variety of poses). The authors propose compressing these vectors to short binary codes with an auto-encoder, which "should produce a much better image retrieval method than applying auto-encoders to the raw pixels" (a proposal, not a tested result).

**Depth ablation (§1, §7).** "Removing any of the middle layers results in a loss of about 2% for the top-1 performance of the network. So the depth really is important for achieving our results." (§1 adds that no single convolutional layer holds more than 1% of the parameters.)

## Figures
> Figure images extracted **2026-06-06** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-alexnet-2012/manifest.json`. Every embedded image was **visually verified** against its caption at ingest time; `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source. All four extractor caption associations are correct. *(The paper's two data tables were not image-extracted — Tables 1 and 2 are transcribed as markdown in `## Results`.)*

- **Figure 1 — ReLU vs tanh training speed.** A four-layer CNN with ReLUs (solid line) reaches 25% training error on CIFAR-10 six times faster than its tanh equivalent (dashed line); learning rates chosen independently per network, no regularization. The caption cautions that the magnitude of the effect "varies with network architecture" — the general claim is that ReLUs are "consistently" several times faster, 6× being this particular network's figure.
  ![Figure 1 — ReLU (solid) vs tanh (dashed) training error on CIFAR-10](../figures/src-alexnet-2012/fig-01-page-3.png)
  *Source: Krizhevsky et al. (2012), "ImageNet Classification with Deep Convolutional Neural Networks", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — the architecture.** The eight-layer CNN drawn across its two GPUs: one GPU runs the top layer-parts, the other the bottom; they communicate only at certain layers. Input 150,528-dimensional; remaining layer neuron counts 253,440–186,624–64,896–64,896–43,264–4096–4096–1000.
  ![Figure 2 — the two-GPU AlexNet architecture](../figures/src-alexnet-2012/fig-02-page-5.png)
  *Source: Krizhevsky et al. (2012), "ImageNet Classification with Deep Convolutional Neural Networks", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — learned first-layer kernels.** The 96 11×11×3 kernels of conv1, the top 48 learned on GPU 1 and the bottom 48 on GPU 2 (the caption defers details to §6.1, which says the network learned "a variety of frequency- and orientation-selective kernels, as well as various colored blobs," and splits the GPUs by colour: GPU 1's kernels are "largely color-agnostic," GPU 2's "largely color-specific").
  ![Figure 3 — 96 learned 11×11×3 conv1 kernels](../figures/src-alexnet-2012/fig-03-page-6.png)
  *Source: Krizhevsky et al. (2012), "ImageNet Classification with Deep Convolutional Neural Networks", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — qualitative results.** (Left) Eight ILSVRC-2010 test images with the model's five most probable labels (correct label written beneath; red bar marks its probability if in the top 5). (Right) Five ILSVRC-2010 test images (first column) with the six training images whose last-hidden-layer feature vectors are closest in Euclidean distance.
  ![Figure 4 — top-5 predictions and feature-space nearest neighbours](../figures/src-alexnet-2012/fig-04-page-8.png)
  *Source: Krizhevsky et al. (2012), "ImageNet Classification with Deep Convolutional Neural Networks", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**Scale made trainable: the demonstration that a large, deep CNN trained purely supervised is "capable of achieving record-breaking results on a highly challenging dataset" (§7).** None of CNNs, ReLUs or dropout was new — CNNs predate it (the paper's own CNN citations reach back to Le Cun et al., 1990 [15]), the ReLU name to Nair & Hinton (2010) [20] (the paper credits the naming, not the nonlinearity's origin), dropout to Hinton et al. (2012) — and the paper is careful to cite each. (The paper does claim "some of the novel or unusual features of our network's architecture" for itself — §3; see Method.) The innovation was making the *combination* work at large scale — "one of the largest convolutional neural networks to date" (§1): a 60-million-parameter, eight-layer CNN trained end-to-end on raw pixels, using ReLUs and a custom two-GPU implementation to make training *fast enough* (5–6 days) and augmentation + dropout to make it *generalize*. Trained on the 1.2 million ILSVRC-2010 training images, one such network cut top-5 test error from the best published 25.7% to 17.0% (Table 1; 8.7 points, derived). At ILSVRC-2012 the winning 15.3% came from averaging seven CNNs, two of them first trained on the 15-million-image Fall 2011 release, against the second-best entry's 26.2% (Table 2; 10.9 points, derived). Two lessons the source draws about its own results: depth "is important for achieving our results" (removing any middle layer costs about 2% top-1; §7), and "all of our experiments suggest that our results can be improved simply by waiting for faster GPUs and bigger datasets to become available" (§1) — a suggestion about its results, not a demonstrated law.

## Lineage

**Grew out of**

- Cireşan, 2011, High-performance neural networks for visual object classification (columnar CNN) (`ciresan2011flexible`; method; no page here). For: large, deep convolutional neural network trained on ImageNet. Kept: The layout of the image-recognition network in separate columns is kept. Changed: The columns are no longer independent: each half of the network sits on its own graphics processor (GPU), and the two halves exchange information in certain layers. “The resultant architecture is somewhat similar to that of the 'columnar' CNN employed by Cires¸an et al. \[5\], except that our columns are not independent” (PDF p. 3)
- Hinton, 2012, Improving neural networks by preventing co-adaptation of feature detectors (dropout) (`hinton2012dropout`; method; no page here). For: large, deep convolutional neural network trained on ImageNet. Kept: Each hidden neuron is set to zero with a fixed probability during training. Changed: Nothing; it is taken as it is, for the first two fully-connected layers. “To reduce overfitting in the fully-connected layers we employed a recently-developed regularization method called 'dropout' that proved to be very effective.” (PDF p. 1)

**Line of research**

- The network: convolutional neural networks (LeCun 2004; Jarrett 2009; Krizhevsky 2010; Lee 2009; LeCun 1990; Pinto 2009; Turaga 2010, cited together).

**Source not named**

- The GPU implementation of 2D convolution: no source is given.
- Max-pooling, named in the abstract: no source is given for it; the overlapping form is presented as the own choice.

**Led to**

- [VGGNet](src-vggnet-2014.md) (method)

## Connections

- [src-batchnorm-2015](src-batchnorm-2015.md) (contrasts-with) Batch normalization: AlexNet rescales a filter’s response using other filters’ responses at the same location. Batch Normalization uses each group of training examples, and its authors found they could leave out local response normalization.
- local-response-normalization (introduces) Local response normalization: AlexNet introduces a normalization scheme that makes image filters compete at the same location. A filter’s response is scaled using the responses of neighboring filters.
- cnn (applies) Convolutional neural network (CNN): AlexNet is a large, deep convolutional neural network. Its design uses the fact that nearby pixels are related and needs fewer adjustable values than a conventional network with layers of similar size.
- [convolution](../concepts/convolution.md) (applies) Convolution: AlexNet processes images with convolutional layers. The authors wrote a fast implementation of convolution for graphics cards, making it practical to train a network of this size.
- [dropout](../concepts/dropout.md) (applies) Dropout: AlexNet applies dropout, then a recently developed method, in its first two fully connected layers: the output of each hidden neuron is set to zero at random with a fixed chance. The authors report substantial overfitting without it.
- relu (applies) ReLU: AlexNet uses rectified linear units after its convolutional and fully connected layers. The authors report that networks using these units trained faster than equivalent networks using tanh units.
- [softmax](../concepts/softmax.md) (applies) Softmax: The last layer of the network is a softmax, which gives a probability distribution over the image classes.
- [data-augmentation](../concepts/data-augmentation.md) (related) Data augmentation: AlexNet expands its training set by shifting and mirroring images and varying their colors. The authors report that data augmentation helps avoid overfitting that would otherwise force them to use a smaller network.
- [image-network-designs](../comparisons/image-network-designs.md) (treated-in) Image network designs: Sets this work beside others on the same question.
- [src-vggnet-2014](src-vggnet-2014.md) (led-to) VGGNet: A later paper whose core contribution grew out of this one.
- [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) (later-work) AI for multi-omics in cancer research: A later paper that mentions this work.
- [src-alphago-2016](src-alphago-2016.md) (later-work) AlphaGo: A later paper that mentions this work.
- [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md) (later-work) Deep learning for diabetic retinopathy: A later paper that takes something from this work into its own.
- [src-dqn-2013](src-dqn-2013.md) (later-work) DQN: A later paper that takes something from this work into its own.
- [src-efficientnet-2019](src-efficientnet-2019.md) (later-work) EfficientNet: A later paper that mentions this work.
- [src-faster-rcnn-2015](src-faster-rcnn-2015.md) (later-work) Faster R-CNN: A later paper that takes something from this work into its own.
- [src-googlenet-2014](src-googlenet-2014.md) (later-work) GoogLeNet: A later paper that takes something from this work into its own.
- [src-high-performance-medicine-2019](src-high-performance-medicine-2019.md) (later-work) High-performance medicine: A later review that describes this work.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (later-work) Knowledge distillation (the 2015 paper): A later paper that mentions this work.
- [src-mobilenet-2017](src-mobilenet-2017.md) (later-work) MobileNets: A later paper that sets itself beside this work.
- [src-muzero-2020](src-muzero-2020.md) (later-work) MuZero: A later paper that takes something from this work into its own.
- [src-resnet-2015](src-resnet-2015.md) (later-work) ResNet: A later paper that takes something from this work into its own.
- [src-simclr-2020](src-simclr-2020.md) (later-work) SimCLR: A later paper that sets itself beside this work.
- [src-u-net-2015](src-u-net-2015.md) (later-work) U-Net: A later paper that mentions this work.

## Common confusions
- **AlexNet did not invent ReLU.** The paper follows Nair and Hinton [20] in *naming* them ReLUs and explicitly says "We are not the first to consider alternatives to traditional neuron models in CNNs" (§3.1). Its contribution is showing a several-times ReLU training speedup (six times faster to 25% training error for a four-layer CNN on CIFAR-10, Figure 1), which the authors say is what let them experiment with networks this large.
- **AlexNet did not invent dropout.** Dropout is "the recently-introduced technique... [10]" (Hinton et al., 2012). AlexNet adopted it; the technique is not its own.
- **Three look-alike headline error rates.** **17.0%** = top-5 *test* error of a single CNN on **ILSVRC-2010** (Table 1). **18.2%** = top-5 *validation* error of the single CNN on **ILSVRC-2012** (Table 2). **15.3%** = top-5 *test* error of the winning **7-CNN ensemble** (two of them pre-trained on Fall-2011 ImageNet) on ILSVRC-2012. The famous "15.3% vs 26.2%" comparison is *ensemble vs second-best entry*, not single-model.
- **The name "AlexNet" is not in the paper.** The source never names its network; "AlexNet" (after first author Alex Krizhevsky) is a community label that emerged later. *(Derived observation: the string appears nowhere in the source PDF.)*
- **224×224 vs 227×227** *(arithmetic note, not a source claim)*: the paper states a 224×224×3 input (and Figure 2's 150,528 = 224×224×3), but a valid 11×11/stride-4 convolution yielding the 55×55 first-layer maps (55 is a label drawn in Figure 2, p.5; the text never states it) requires $`(W - 11)/4 + 1 = 55 \Rightarrow W = 227`$ (or equivalent padding); with $`W=224`$, $`(224-11)/4+1 = 54.25`$ is not an integer. This well-known inconsistency lives in the paper's stated input size; later re-implementations commonly use 227×227. The page transcribes the source's own numbers verbatim.
- **Local response normalization ≠ batch normalization.** LRN divides each ReLU activity by a power of the summed squares over *adjacent kernel maps at the same position* (lateral inhibition, no learned parameters, no mean subtraction); [batch normalization](src-batchnorm-2015.md) (2015) standardizes each activation over the *mini-batch* with learned scale/shift. As post-2012 context, the LRN half is now source-verified in-vault: [VGGNet](src-vggnet-2014.md) found such normalisation "does not improve the performance on the ILSVRC dataset, but leads to increased memory consumption and computation time" (its §2.1; the A-LRN vs A ablation) and dropped it from its deeper configurations B–E — though [GoogLeNet](src-googlenet-2014.md) (same year) still carried two LocalRespNorm layers in its stem (a schematic-derived observation on that page), so LRN faded gradually rather than vanishing at once, and [ResNet](src-resnet-2015.md) (2015) normalizes with batch normalization instead. [BatchNorm](src-batchnorm-2015.md) (2015) itself removes LRN, finding it "not necessary" once BN is used (its §4.2.1, per that page); that BatchNorm "became standard" remains post-2012 context.
- **"The 2012 winner" vs "most experiments."** Most experiments in the paper run on **ILSVRC-2010** (the only release with public test labels); the famous competition win is **ILSVRC-2012**. Two different test sets — don't mix their numbers.

## Glossary terms
- **ReLU (Rectified Linear Unit)** — the non-saturating nonlinearity $`f(x) = \max(0,x)`$; trains several times faster than tanh/sigmoid in deep nets.
- **Dropout** — zeroing each hidden neuron's output with probability 0.5 during training; test-time outputs ×0.5 approximate a geometric-mean ensemble of the exponentially many shared-weight sub-networks.
- **Local response normalization (LRN)** — dividing a neuron's activity by a power of the summed squared activities of $`n`$ adjacent kernel maps at the same position ("brightness normalization"; lateral-inhibition-like competition).
- **Overlapping pooling** — pooling with stride smaller than the pooling window ($`s=2 < z=3`$), so neighboring pooling units summarize overlapping regions.
- **Data augmentation** — artificially enlarging the training set with label-preserving transformations (random crops, horizontal reflections, PCA-based RGB intensity shifts).
- **Top-1 / top-5 error** — fraction of test images whose correct label is not the model's single best / not among its five best predictions.
- **Kernel (filter) / feature map** — the learned convolutional weight tensor, and the spatial grid of activations it produces.
- **Softmax** — the final 1000-way layer converting activations into a probability distribution over class labels.
- **Momentum / weight decay** — SGD modifications: momentum (0.9) accumulates a velocity across updates; weight decay (0.0005) shrinks weights each step — here observed to reduce *training* error, not merely regularize.
- **ILSVRC** — the ImageNet Large-Scale Visual Recognition Challenge: ~1.2M training / 50K validation / 150K test images over 1000 categories.

## Quotes
> We trained a large, deep convolutional neural network to classify the 1.2 million high-resolution images in the ImageNet LSVRC-2010 contest into the 1000 different classes. On the test data, we achieved top-1 and top-5 error rates of 37.5% and 17.0% which is considerably better than the previous state-of-the-art. *(Abstract, p.1)*

> We also entered a variant of this model in the ILSVRC-2012 competition and achieved a winning top-5 test error rate of 15.3%, compared to 26.2% achieved by the second-best entry. *(Abstract, p.1)*

> Our final network contains five convolutional and three fully-connected layers, and this depth seems to be important: we found that removing any convolutional layer (each of which contains no more than 1% of the model's parameters) resulted in inferior performance. *(§1 Introduction, p.2)*

> All of our experiments suggest that our results can be improved simply by waiting for faster GPUs and bigger datasets to become available. *(§1 Introduction, p.2)*

> Our results show that a large, deep convolutional neural network is capable of achieving record-breaking results on a highly challenging dataset using purely supervised learning. *(§7 Discussion, p.8)*

## Open Questions
- The authors expected unsupervised pre-training to help "especially if we obtain enough computational power to significantly increase the size of the network without obtaining a corresponding increase in the amount of labeled data" (§7) — they deliberately did not use it. The later self-supervised line in this vault ([src-simclr-2020](src-simclr-2020.md), [src-moco-2019](src-moco-2019.md), [src-mae-2021](src-mae-2021.md)) is, in hindsight, that thread picked back up.
- "Ultimately we would like to use very large and deep convolutional nets on video sequences" (§7) — stated in the paper as a goal only; worth revisiting when the vault gains video-model pages.
- How much of LRN's reported gain (1.4%/1.2%) was specific to this architecture? Partially examined now that [src-vggnet-2014](src-vggnet-2014.md) (p02) is ingested: VGG's A-LRN vs A ablation (its Table 3: 29.7/10.5 vs 29.6/10.4) found essentially no gain in *that* architecture — consistent with architecture-specificity, though *why* the gain transfers so poorly remains open (the VGG page itself notes the two results are not contradictory: different architectures, dataset era, and training regimes).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-alexnet-2012-reverify.md`). All numbers/tables/figures/prose re-verified clean. 2 fixes applied: (1) §3.1 inline quote extended to the source's full scope — "…alternatives to traditional neuron models **in CNNs**" (the scope qualifier was already rendered correctly in Common confusions; the Method rendering now matches; verified against PDF p.3); (2) `## Lineage` Led-to + `## Connections` — added the missing reciprocal [src-u-net-2015](src-u-net-2015.md) (led-to) (U-Net's frontmatter `lineage:` names `krizhevsky2012imagenet` as its sole in-vault ancestor; surfaced by the U-Net-side re-verification, same class as the Transformer→GPT-2 backfill of 2026-06-10). The "ReLU" mixed-case tag was re-flagged by a finder and re-dispositioned as ACCEPTED (proper-noun/abbreviation tag, per the 2026-06-09 lint entry). Status stays `ai-verified`; the four AI-audit fields are preserved (no new factual claims — quote-scope restoration + synthesis of two already-verified relations).
- [demote] 2026-09-19 — status `cross-verified` → `draft` (**demote-on-unclearable-failure**, CLAUDE.md §4; held-trusted exception ADR 0016). This page's `stale-reverify` row (`enqueued-on 2026-08-04`, the oldest open row) was drained as entry 1/5 of the session-start recovery sweep. Its full Gate 1+2 re-audit returned **`rejected`** — **3 Critical / 5 Major / 13 Minor** (audit-id `e6d2ce42`, report `_meta/audit-reports/2026-09-19-0601-src-alexnet-2012.md`). The three Criticals, each independently V-round confirmed on a different evidence path: **(C1, L83)** `$\alpha_i \sim \mathcal{N}(0, 0.1)$` against the paper's *"standard deviation 0.1"* — the paper never writes `\mathcal{N}` at all, so the symbolic form is this page's own introduction, and under the vault's uniform (undeclared but exceptionless) variance parameterisation it denotes σ = 0.316, **3.16×** the paper's value; **(C2, L138)** *"No single component of AlexNet was new in isolation"*, a universal negative the paper contradicts in §1 (*"a number of new and unusual features"*) and §3, and which this page's own L66 contradicts; **(C3, L158)** *"dropout's first high-profile large-scale success"*, measured **FALSE** — arXiv:1207.0580 (3 Jul 2012) reported *"a record 42.4%"* top-1 on the same ILSVRC-2010 benchmark five months earlier. **Gate 2 was CLEAN** and contributed none of these (ADR 0015's substantive-clearance invariant: a clean Gate 2 is necessary, never sufficient). The **one** disconfirmation attempt Step 6 allows on a `rejected` verdict was run as an isolated fresh-spawn opus arm pointed at the sole severity question that could change the terminal (whether C1 is Critical or Major — 2 Criticals would be `needs-fix`); it returned **CRITICAL** and is spent. **Terminal via the held-trusted exception, NOT Step 6's fresh-ingest `rejected_<id>` exit**: this page entered the drain already `cross-verified`, so it had trust fields to strip and citers resting on it, neither of which that exit presumes. Executed: **5 AI fields stripped**, `index.md` row → `draft`, queue row **closed-by-demote** (not cleared), and **4 citers cascade-flagged** (`convolution`, `data-augmentation`, `dropout`, `softmax` — all `concept`, all themselves `cross-verified`, all via `sources:`; zero via `lineage:`, this page's own `lineage: []` being correct and untouched), recorded in `wiki/log.md` with **no per-page marker** on the citers per the runbook (Check 19 resolves them from frontmatter). **Owner-ruled** 2026-09-19 (option A of two; the alternative put was an owner exception holding the page at status). **No repair was applied before the demote** — each Critical has a one-line fix recorded in the report, but the Substantive-clearance invariant requires a FRESH Gate-1 re-audit to re-clear, so applying them now would not rescind this terminal.

</details>

