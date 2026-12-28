---
title: "U-Net: convolutional networks for biomedical image segmentation"
type: source
tags: [CNN, CV, image-segmentation, encoder-decoder, skip-connection, data-augmentation, biomedical]
created: 2026-06-06
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
sources: [ronneberger2015unet]
citation_key: ronneberger2015unet
arxiv_id: "1505.04597"
year: 2015
category: cv
architecture_family: cnn
paradigm: supervised
task: image-segmentation
venue: "arXiv:1505.04597v1 (18 May 2015 — this page's source). Published at MICCAI 2015 (Medical Image Computing and Computer-Assisted Intervention), LNCS 9351, pp. 234–241 — externally-verified context, not stated in the arXiv source file; both the preprint and the venue are 2015, so there is no preprint-vs-venue year divergence (unlike src-vggnet-2014 / src-resnet-2015)"
key_innovation: "A fully-convolutional encoder–decoder ('u-shaped') segmentation network whose expansive (upsampling) path carries many feature channels and joins them with high-resolution features copied from the symmetric contracting path, so that it learns precise per-pixel segmentation end-to-end from very few annotated images, helped by heavy elastic-deformation data augmentation."
lineage: [long2015fcn]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# U-Net: Convolutional Networks for Biomedical Image Segmentation (2015)

*Olaf Ronneberger, Philipp Fischer, Thomas Brox (Computer Science Department and BIOSS Centre for Biological Signalling Studies, University of Freiburg, Germany). arXiv:1505.04597v1, 18 May 2015 — this page's source; the peer-reviewed version appeared at MICCAI 2015 (LNCS 9351, pp. 234–241; not stated in the arXiv file). The name "U-Net" is the paper's own; it calls its architecture "u-shaped" (§1, Figure 1).*

## TL;DR
U-Net is a **fully-convolutional encoder–decoder** network for **per-pixel** (semantic) image segmentation, built for the biomedical setting where only a handful of annotated images exist. A **contracting path** (a normal CNN of repeated 3×3 convolutions + 2×2 max-pooling) captures *context* while shrinking spatial resolution; an **expansive path** upsamples again, so that every pixel for which the full context is available gets a label (a 572×572 tile gives a 388×388 map), for precise *localization*, and because it too carries "a large number of feature channels" it is "more or less symmetric to the contracting path, and yields a u-shaped architecture"; at each level the expansive path also **concatenates high-resolution feature maps copied (and cropped) from the contracting path**, the skip connections (not this paper's word; its Figure 1 says "copy and crop") that let fine detail survive the round trip (the paper describes this combining in its account of the fully convolutional network it builds on, without saying outright whose step it is). Two further ideas complete it: an **overlap-tile strategy** (overlapping input tiles, each carrying the context its output tile needs, so arbitrarily large images segment seamlessly within GPU memory; at the image's own border the missing context is filled by mirroring) and **excessive elastic-deformation data augmentation**, which the paper credits with making training from very few annotated images work. The network has **23 convolutional layers**, no fully-connected layers, trains in "only 10 hours" on a 6 GB NVIDIA Titan GPU, and segments a 512×512 image in under a second on a GPU that was recent in 2015. It won the **ISBI 2015 cell-tracking challenge** "in these categories" (phase contrast and DIC, which §1 calls "the two most challenging 2D transmitted light datasets") by a large margin (average IOU **0.9203** on PhC-U373, **0.7756** on DIC-HeLa, Table 2) and had the best warping error on the ISBI EM-segmentation challenge in the ranking of 6 March 2015. *(Its subsequent status as the dominant biomedical-segmentation architecture, and the reuse of its U-shaped backbone in diffusion models, is post-2015 context — see "Why it mattered".)*

## 🎓 For the newcomer

- **Intuition.** A classifier like [AlexNet](src-alexnet-2012.md) answers "*what* is in this image?" with one label. Segmentation needs a label for *every pixel* — "*what* is here, and *where* exactly?" — which is much harder because the two goals fight each other: to know *what* something is you must look at a wide context (which a CNN gets by repeatedly pooling away spatial detail), but to know *where* its boundary lies you need that very detail back. U-Net's answer is a two-armed network shaped like a "U": the **left arm** (contracting) is a standard CNN that downsamples, building up *what* at the cost of *where*; the **right arm** (expansive) upsamples again to recover *where*, and it too carries many feature channels, which in the paper's words "allow the network to propagate context information to higher resolution layers" (so the *what* travels up alongside the *where*); "[a]s a consequence" the right arm is "more or less symmetric" to the left, which is what makes the "U"; and a set of horizontal **skip connections** copy the high-resolution feature maps straight across from left to right so the right arm can reattach the fine detail the left arm threw away (the paper describes this combining in its account of the fully convolutional network it builds on, without saying outright whose step it is; it calls the many feature channels in the right arm "[o]ne important modification" of its own, and U-Net joins the two by concatenation at every level). Two further tricks matter: a **tiling strategy** that cuts huge microscopy images into overlapping tiles, so that they fit into GPU memory (at the edge of the image the missing surroundings are filled by mirroring), and, because labelled biomedical images are few (20 to 35 training images in this paper's three tasks), **elastic deformations**: warping the training images like rubber sheets to teach the network the wobbly, deformable shapes that real tissue takes.

- **Prerequisites**: [convolution](../concepts/convolution.md) / cnn and the receptive-field idea, fully-convolutional-network (the FCN of Long et al. that U-Net extends: a usual network followed by upsampling layers), [encoder-decoder](../concepts/encoder-decoder.md) / upsampling (the step that raises the resolution again), skip-connection, relu, max-pooling, [softmax](../concepts/softmax.md) and cross-entropy (the loss), [data-augmentation](../concepts/data-augmentation.md), image-segmentation (per-pixel labelling). Helpful background: why a plain classification CNN loses the spatial precision segmentation needs.

- **Analogy** (grounded in the owner's field — these *illuminate*, they are **not** identities):
  - *Encoder–decoder with skip connections ≈ a coarse-then-fine analysis that re-conditions on the earlier, higher-resolution features.* The contracting path is like aggregating to a coarse unit to estimate broad context; the expansive path maps back down to the individual (pixel) level; and the skip connections are like **conditioning the fine-scale model on the finer-grained measures computed before aggregation** rather than only on the coarse summary — so individual-level detail isn't lost to aggregation. **As an analogy**, it resembles an analysis that first summarises at a coarse level and then uses the individual measurements again when it returns to the individual. It breaks if you think of multilevel models that shrink individual estimates towards a group mean: U-Net does nothing of that kind.
  - *The per-pixel weighted loss ≈ weighted regression that upweights rare-but-critical observations.* U-Net pre-computes a weight map $`w(\mathbf{x})`$ that (a) balances class frequencies and (b) puts a **large weight on the thin background gaps that separate touching cells**, forcing the network to learn those borders. **As an analogy**, this is like a weighted regression in which rare or decision-critical observations count more, so that the fit does not ignore them. It is not inverse-probability weighting: the weights do not correct for how the observations were sampled.
  - *Elastic-deformation augmentation ≈ simulating realistic biological variation as pseudo-data.* Warping the training images with smooth random displacement fields teaches invariance to the deformations real tissue undergoes — "deformation used to be the most common variation in tissue". **As an analogy**, it resembles generating plausible label-preserving perturbations of each record so the model is forced to be robust to a known nuisance source, rather than memorising the exact training instances. It breaks in two places (this page's own remark): the label here is a map, which has to be warped together with the image, and warped copies are not new independent observations.

- **Why it mattered.** Within the source: it showed a deep segmentation network can be trained **end-to-end from very few annotated images** and still beat the prior best (a sliding-window CNN) on the task of outlining neuronal structures in electron-microscope images, that its encoder–decoder-with-skips design achieves **per-pixel localization and wide context at once** (a possibility the paper credits to earlier multi-layer approaches [11,4], §1), and that the network is **fast** (less than a second for a 512×512 image on a GPU of the time). As post-publication context (not a source claim): the U-Net design became the de-facto standard architecture for biomedical image segmentation and far beyond — its encoder–decoder-with-skip-connections backbone is reused throughout later segmentation work and, directly relevant to this vault, serves in changed form as the backbone of denoising diffusion models ([DDPM](src-ddpm-2020.md), [latent diffusion, the method behind Stable Diffusion](src-stable-diffusion-2022.md)). It stands for **dense prediction / segmentation**, a different task family from the primarily whole-image classifiers ([src-alexnet-2012](src-alexnet-2012.md), [src-vggnet-2014](src-vggnet-2014.md), [src-googlenet-2014](src-googlenet-2014.md)) around it.

## Background
By 2015, deep CNNs had "outperformed the state of the art in many visual recognition tasks," the breakthrough being Krizhevsky et al.'s [7] supervised training of "a large network with 8 layers and millions of parameters on the ImageNet dataset with 1 million training images," after which "even larger and deeper networks have been trained [12]" (the reference [12] is Simonyan & Zisserman's VGG, [src-vggnet-2014](src-vggnet-2014.md) in this vault) (§1). But "[t]he typical use of convolutional networks is on classification tasks, where the output to an image is a single class label," whereas biomedical image processing needs **localization** — "a class label is supposed to be assigned to each pixel" — and "thousands of training images are usually beyond reach in biomedical tasks" (§1).

The prior approach the paper improves on is Ciresan et al. [1], who "trained a network in a sliding-window setup to predict the class label of each pixel by providing a local region (patch) around that pixel as input"; this network "won the EM segmentation challenge at ISBI 2012 by a large margin." The paper names its two drawbacks (§1): it is "quite slow because the network must be run separately for each patch, and there is a lot of redundancy due to overlapping patches"; and "there is a trade-off between localization accuracy and the use of context" — "[l]arger patches require more max-pooling layers that reduce the localization accuracy, while small patches allow the network to see only little context." It then notes that "More recent approaches [11,4] proposed a classifier output that takes into account the features from multiple layers. Good localization and the use of context are possible at the same time."

U-Net instead "build[s] upon a more elegant architecture, the so-called 'fully convolutional network' [9]" (Long et al.). "The main idea in [9] is to supplement a usual contracting network by successive layers, where pooling operators are replaced by upsampling operators." and "In order to localize, high resolution features from the contracting path are combined with the upsampled output." What the paper calls "[o]ne important modification" is that "in the upsampling part we have also a large number of feature channels, which allow the network to propagate context information to higher resolution layers. As a consequence, the expansive path is more or less symmetric to the contracting path, and yields a u-shaped architecture" (§1).

## Method
**Network architecture (§2; Figure 1).** "It consists of a contracting path (left side) and an expansive path (right side)."
- **Contracting path** — "follows the typical architecture of a convolutional network": "the repeated application of two 3x3 convolutions (unpadded convolutions), each followed by a rectified linear unit (ReLU) and a 2x2 max pooling operation with stride 2 for downsampling. At each downsampling step we double the number of feature channels."
- **Expansive path** — "Every step in the expansive path consists of an upsampling of the feature map followed by a 2x2 convolution ('up-convolution') that halves the number of feature channels, a concatenation with the correspondingly cropped feature map from the contracting path, and two 3x3 convolutions, each followed by a ReLU. The cropping is necessary due to the loss of border pixels in every convolution."
- **Final layer** — "a 1x1 convolution is used to map each 64-component feature vector to the desired number of classes."
- "In total the network has **23 convolutional layers**."
- The network "does not have any fully connected layers and only uses the valid part of each convolution, i.e., the segmentation map only contains the pixels, for which the full context is available in the input image" (§1). In Figure 1's example, a 572×572 input tile yields a 388×388×2 output map.

**Overlap-tile strategy (§1; Figure 2).** Because only the "valid" part of each convolution is kept, "[t]his strategy allows the seamless segmentation of arbitrarily large images by an overlap-tile strategy." For border regions, "the missing context is extrapolated by **mirroring** the input image." "This tiling strategy is important to apply the network to large images, since otherwise the resolution would be limited by the GPU memory." To tile seamlessly, "it is important to select the input tile size such that all 2x2 max-pooling operations are applied to a layer with an even x- and y-size" (§2).

**Training (§3).** Trained with the SGD implementation of Caffe [6]. "Due to the unpadded convolutions, the output image is smaller than the input by a constant border width." "To minimize the overhead and make maximum use of the GPU memory, we favor large input tiles over a large batch size and hence reduce the batch to a single image. Accordingly we use a high momentum (0.99) such that a large number of the previously seen training samples determine the update in the current optimization step."

The training objective, which the paper calls the "energy function", "is computed by a pixel-wise soft-max over the final feature map combined with the cross entropy loss function." The soft-max is

```math
p_k(\mathbf{x}) = \frac{\exp(a_k(\mathbf{x}))}{\sum_{k'=1}^{K} \exp(a_{k'}(\mathbf{x}))}
```

where $`a_k(\mathbf{x})`$ "denotes the activation in feature channel $`k`$ at the pixel position $`\mathbf{x} \in \Omega`$ with $`\Omega \subset \mathbb{Z}^2`$," $`K`$ is the number of classes, and $`p_k(\mathbf{x})`$ is "the approximated maximum-function." The cross entropy "penalizes at each position the deviation of $`p_{\ell(\mathbf{x})}(\mathbf{x})`$ from 1 using" (Equation 1):

```math
E = \sum_{\mathbf{x} \in \Omega} w(\mathbf{x}) \log\!\big(p_{\ell(\mathbf{x})}(\mathbf{x})\big)
```

where $`\ell : \Omega \to \{1, \dots, K\}`$ is the true label of each pixel and $`w : \Omega \to \mathbb{R}`$ is a weight map. **A sign caveat:** Equation 1 is printed without a leading minus sign. As written, and with positive weights, $`E`$ is a weighted log-likelihood: each $`\log p_{\ell(\mathbf{x})}(\mathbf{x}) \le 0`$, so $`E \le 0`$, and it is largest when every true-class probability is 1. The penalty the cross entropy imposes for a deviation from 1, and so the quantity training minimises, is therefore $`-E = -\sum_{\mathbf{x} \in \Omega} w(\mathbf{x}) \log p_{\ell(\mathbf{x})}(\mathbf{x})`$, the weighted cross-entropy.

**Weighted loss for touching cells (§3; Figure 3).** The weight map is pre-computed for each ground-truth segmentation "to compensate the different frequency of pixels from a certain class" and "to force the network to learn the small separation borders that we introduce between touching cells." The separation border is computed with morphological operations, and (Equation 2):

```math
w(\mathbf{x}) = w_c(\mathbf{x}) + w_0 \cdot \exp\!\left(-\frac{\big(d_1(\mathbf{x}) + d_2(\mathbf{x})\big)^2}{2\sigma^2}\right)
```

where $`w_c`$ "is the weight map to balance the class frequencies," $`d_1`$ "denotes the distance to the border of the nearest cell" and $`d_2`$ "the distance to the border of the second nearest cell." "In our experiments we set $`w_0 = 10`$ and $`\sigma \approx 5`$ pixels."

**Weight initialization (§3).** "In deep networks with many convolutional layers and different paths through the network, a good initialization of the weights is extremely important." Ideally the weights are such that each feature map has approximately unit variance; for a network of alternating convolution and ReLU layers, "this can be achieved by drawing the initial weights from a Gaussian distribution with a standard deviation of $`\sqrt{2/N}`$, where $`N`$ denotes the number of incoming nodes of one neuron [5]. E.g. for a 3x3 convolution and 64 feature channels in the previous layer $`N = 9 \cdot 64 = 576`$." (Reference [5] is He et al., "Delving deep into rectifiers", arXiv:1502.01852 — the initialization paper, **not** the ResNet paper, [src-resnet-2015](src-resnet-2015.md).)

**Data augmentation (§3.1).** "Data augmentation is essential to teach the network the desired invariance and robustness properties, when only few training samples are available." For microscopy "we primarily need shift and rotation invariance as well as robustness to deformations and gray value variations." "Especially random elastic deformations of the training samples seem to be the key concept to train a segmentation network with very few annotated images": "[w]e generate smooth deformations using random displacement vectors on a coarse 3 by 3 grid. The displacements are sampled from a Gaussian distribution with 10 pixels standard deviation. Per-pixel displacements are then computed using bicubic interpolation." "Drop-out layers at the end of the contracting path perform further implicit data augmentation." (Drop-out switches off units inside the network at random; it does not change the images.)

## Results
The paper applies U-Net to three segmentation tasks (§4).

**EM segmentation challenge (neuronal structures).** Training data: "a set of 30 images (512x512 pixels) from serial section transmission electron microscopy of the Drosophila first instar larva ventral nerve cord (VNC)." Evaluation thresholds the predicted membrane probability map at 10 levels and computes the "warping error", "Rand error" and "pixel error"; the labels of the test images are kept secret, and the organizers compute the scores. "The u-net (averaged over 7 rotated versions of the input data) achieves without any further pre- or postprocessing a warping error of **0.0003529** (the new best score, see Table 1) and a rand-error of **0.0382**." This is "significantly better than the sliding-window convolutional network result by Ciresan et al. [1], whose best submission had a warping error of 0.000420 and a rand error of 0.0504."

**Table 1 — Ranking on the EM segmentation challenge [14] (march 6th, 2015), sorted by warping error** (values as printed; bold as in the paper, the best among the ranked entries):

| Rank | Group name | Warping Error | Rand Error | Pixel Error |
|---|---|---|---|---|
| | ** human values ** | 0.000005 | 0.0021 | 0.0010 |
| 1. | u-net | **0.000353** | 0.0382 | 0.0611 |
| 2. | DIVE-SCI | 0.000355 | 0.0305 | 0.0584 |
| 3. | IDSIA [1] | 0.000420 | 0.0504 | 0.0613 |
| 4. | DIVE | 0.000430 | 0.0545 | **0.0582** |
| ⋮ | | | | |
| 10. | IDSIA-SCI | 0.000653 | **0.0189** | 0.1027 |

"In terms of rand error the only better performing algorithms on this data set use highly data set specific post-processing methods [footnote: "The authors of this algorithm have submitted 78 different solutions to achieve this result."] applied to the probability map of Ciresan et al. [1]." (The warping error reads **0.0003529** in the §4 text and **0.000353** in Table 1 — the same value at different rounding; both transcribed as printed.)

**ISBI cell tracking challenge 2015 (light microscopy).** Two 2D transmitted-light datasets. The task was part of the challenges of 2014 and 2015, which is why Table 2 also lists entries of 2014. "PhC-U373" — Glioblastoma-astrocytoma U373 cells on a polyacrylimide substrate, phase-contrast microscopy, "35 partially annotated training images" → average IOU ("intersection over union") of **92%** ("significantly better than the second best algorithm with 83%"). "DIC-HeLa" — HeLa cells on flat glass, differential-interference-contrast microscopy, "20 partially annotated training images" → average IOU of **77.5%** ("significantly better than the second best algorithm with 46%").

**Table 2 — Segmentation results (IOU) on the ISBI cell tracking challenge 2015** (verbatim; bold = best in column):

| Name | PhC-U373 | DIC-HeLa |
|---|---|---|
| IMCB-SG (2014) | 0.2669 | 0.2935 |
| KTH-SE (2014) | 0.7953 | 0.4607 |
| HOUS-US (2014) | 0.5323 | - |
| second-best 2015 | 0.83 | 0.46 |
| u-net (2015) | **0.9203** | **0.7756** |

"Here we won with a large margin on the two most challenging 2D transmitted light datasets" (§1). On these two datasets U-Net "won the ISBI cell tracking challenge 2015 in these categories by a large margin" (abstract).

**Speed / cost (abstract, §5).** "Segmentation of a 512x512 image takes less than a second on a recent GPU"; the network "has a very reasonable training time of only 10 hours on a NVidia Titan GPU (6 GB)."

## Figures
> Figure images extracted **2026-06-06** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`, wrapper `0.4-aikp.1`); manifest: `wiki/source-figures/src-u-net-2015/manifest.json`. Every embedded image was **visually verified** against its caption (the source PDF was read page-by-page at ingest). `raw/` files are extractor ground-truth (never hand-edited). Each caption names its source. Tables 1–2 are transcribed as markdown in `## Results` (not image-extracted).

- **Figure 1 — the U-Net architecture** (example for 32×32 px at the lowest resolution). "Each blue box corresponds to a multi-channel feature map. The number of channels is denoted on top of the box. The x-y-size is provided at the lower left edge of the box. White boxes represent copied feature maps. The arrows denote the different operations." The left contracting path (64→128→256→512→1024 channels, the maps shrinking from 572² to 28² at the bottom), the right expansive path (up-convolutions, copy-and-crop skip connections), and the final 1×1 conv to 2 output classes.
  ![Figure 1 — the U-Net architecture](../figures/src-u-net-2015/fig-01-page-2.png)
  *Source: Ronneberger et al. (2015), "U-Net: Convolutional Networks for Biomedical Image Segmentation", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 2 — the overlap-tile strategy** for seamless segmentation of arbitrarily large images. "Prediction of the segmentation in the yellow area, requires image data within the blue area as input. Missing input data is extrapolated by mirroring" *(sic — the source's comma, and no closing full stop)*.
  ![Figure 2 — overlap-tile strategy with mirror-extrapolated borders](../figures/src-u-net-2015/fig-02-page-3.png)
  *Source: Ronneberger et al. (2015), "U-Net: Convolutional Networks for Biomedical Image Segmentation", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 3 — HeLa cells (DIC microscopy) and the weighted loss.** (a) raw image; (b) ground-truth overlay (colours = different HeLa-cell instances); (c) generated segmentation mask (white foreground, black background); (d) the pixel-wise loss-weight map that forces the network to learn the border pixels.
  ![Figure 3 — HeLa cells, ground truth, mask, and loss-weight map](../figures/src-u-net-2015/fig-03-page-5.png)
  *Source: Ronneberger et al. (2015), "U-Net: Convolutional Networks for Biomedical Image Segmentation", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
- **Figure 4 — results on the ISBI cell tracking challenge.** (a) part of an input image from "PhC-U373"; (b) its segmentation (cyan mask) with manual ground truth (yellow border); (c) input from "DIC-HeLa"; (d) its segmentation (random-coloured masks) with manual ground truth (yellow border).
  ![Figure 4 — ISBI cell-tracking segmentation results](../figures/src-u-net-2015/fig-04-page-7.png)
  *Source: Ronneberger et al. (2015), "U-Net: Convolutional Networks for Biomedical Image Segmentation", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
**The symmetric encoder–decoder with concatenative skip connections — "u-shaped" — for end-to-end dense segmentation from tiny datasets.** U-Net extends the fully-convolutional network [9] with what the paper calls "[o]ne important modification": the expansive (decoder) path carries "a large number of feature channels," so it is roughly symmetric to the contracting (encoder) path. The other half of the design is the combination of high-resolution features with the upsampled output, which in U-Net takes the form of **concatenating, at each resolution level, the high-resolution feature map copied (and cropped) from the matching encoder level** (§2). This lets context (from the deep, coarse layers) and precise localization (from the shallow, high-resolution copies) be combined in one forward pass. Three supporting ideas, each with its own purpose in the paper: the **overlap-tile strategy** with mirror-extrapolated borders (segment arbitrarily large images within fixed GPU memory), the **weighted cross-entropy loss** that upweights the thin borders between touching instances (to separate touching objects of the same class), and **excessive elastic-deformation augmentation**, which the paper credits with training from very few annotated images. The result — 23 conv layers, no fully-connected layers, sub-second inference — won the ISBI 2015 cell-tracking challenge by a large margin on the two most challenging 2D transmitted-light datasets (phase contrast and DIC).

## Lineage

**Grew out of**

- Long, 2014, Fully convolutional networks for semantic segmentation (`long2015fcn`; method; no page here). For: the u-net architecture: a contracting path and a symmetric expanding path. Kept: a usual contracting network that is followed by layers that raise the resolution again. Changed: the upsampling part gets many feature channels and becomes about as large as the contracting part, which gives the u shape. “In this paper, we build upon a more elegant architecture, the so-called 'fully convolutional network' \[9\]. We modify and extend this architecture such that it works with very few training images and yields more precise segmentations” (PDF p. 2)

**Source not named**

- Data augmentation with elastic deformations: no work is named from which it is taken (Dosovitskiy et al. are cited only for the value of data augmentation for learning invariance).
- The weighted loss for the borders between touching cells: presented as the paper's own, no source.
- Joining the high-resolution features of the contracting path (the half that shrinks the image) to the upsampled output (the half that enlarges it again): described in the paragraph on the fully convolutional network [9], without saying outright whether it is taken from there.

## Connections

- [src-resnet-2015](src-resnet-2015.md) (contrasts-with) ResNet: Both networks have connections that jump over layers, but they work differently. ResNet adds the input of a few layers to their output; U-Net places the feature map of the contracting path beside the upsampled one (concatenation), which helps to locate structures.
- [residual-connection](../concepts/residual-connection.md) (contrasts-with) Residual connection: The network also carries earlier results forward to later layers, but it places them alongside the later ones. A residual connection instead adds the input of a group of layers to their output.
- [data-augmentation](../concepts/data-augmentation.md) (applies) Data augmentation: The training strategy of U-Net rests on this idea: the few labelled images are distorted by random elastic deformations, so that the network learns to cope with such changes without seeing them in the labelled images.
- [encoder-decoder](../concepts/encoder-decoder.md) (applies) Encoder and decoder: U-Net’s contracting path works at progressively lower resolutions to capture context. Its matching expanding path raises the resolution again to help locate structures precisely.
- fully-convolutional-network (applies) Fully convolutional network: U-Net modifies and extends this architecture, in which layers that raise the resolution again follow a usual contracting network. U-Net gives the upsampling part many feature channels, so that it mirrors the contracting part.
- image-segmentation (applies) Image segmentation: This is the task for which U-Net was designed: each pixel of a biomedical image, for example of cells under a microscope, is assigned to a class. A weighted loss teaches the network to separate cells that touch.
- skip-connection (applies) Skip connection: At each step of the expanding path, U-Net joins the upsampled feature map with the matching map copied from the contracting path. These connections bring back fine detail that helps to locate structures.
- [src-alexnet-2012](src-alexnet-2012.md) (cites) AlexNet: The U-Net paper names the network of Krizhevsky et al. (AlexNet) as the breakthrough of deep convolutional networks, reached by training on a very large set of labelled images. Biomedical work rarely has that many images, and U-Net is designed to learn from few.
- [convolution](../concepts/convolution.md) (related) Convolution: U-Net uses convolutions that add no padding at the image edges. Every convolution therefore loses border pixels, which makes cropping necessary and leaves the output image smaller than the input.
- [src-ddpm-2020](src-ddpm-2020.md) (later-work) DDPM: A later paper that takes something from this work into its own.
- [src-dit-2023](src-dit-2023.md) (later-work) DiT: A later paper that sets itself beside this work.
- [src-eagle-2026](src-eagle-2026.md) (later-work) EAGLE: A later paper that takes something from this work into its own.
- [src-fpn-2016](src-fpn-2016.md) (later-work) FPN: A later paper that sets itself beside this work.
- [src-grape-2025](src-grape-2025.md) (later-work) GRAPE: A later paper that takes something from this work into its own.
- [src-healthflux-2026](src-healthflux-2026.md) (later-work) HealthFlux: A later paper that takes something from this work into its own.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that takes something from this work into its own.
- [src-medrsi-2026](src-medrsi-2026.md) (later-work) MedRSI: A later paper that takes something from this work into its own.
- [src-ncsn-2019](src-ncsn-2019.md) (later-work) NCSN: A later paper that takes something from this work into its own.
- [src-panda-2023](src-panda-2023.md) (later-work) PANDA: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that takes something from this work into its own.
- [src-rfdiffusion3-2026](src-rfdiffusion3-2026.md) (later-work) RFdiffusion3: A later paper that takes something from this work into its own.
- [src-s1-omni-2026](src-s1-omni-2026.md) (later-work) S1-Omni: A later paper that sets itself beside this work.
- [src-stable-diffusion-2022](src-stable-diffusion-2022.md) (later-work) Latent diffusion (Stable Diffusion): A later paper that takes something from this work into its own.
- [src-swin-2021](src-swin-2021.md) (later-work) Swin Transformer: A later paper that mentions this work.
- [src-virtues-2026](src-virtues-2026.md) (later-work) VirTues: A later paper that takes something from this work into its own.

## Common confusions
- **U-Net's skip connections (concatenation) ≠ ResNet's residual connections (addition).** U-Net copies and crops (the Fig. 1 legend's "copy and crop") a high-resolution encoder feature map and **concatenates** it onto the upsampled decoder feature map at the same level (growing the channel count; the crop only removes the border pixels lost to unpadded convolutions), a *long* encoder→decoder skip; [ResNet](src-resnet-2015.md) **adds** a block's input back to its output ($`\mathcal{F}(x)+x`$), a *short* within-block shortcut. Both are "skip connections" in the loose sense, but the operation and purpose differ. (The two papers are near-contemporaneous: U-Net arXiv May 2015, ResNet arXiv Dec 2015.)
- **Original "valid" convolutions vs modern "same"-padded U-Nets.** This paper uses **unpadded ("valid") convolutions**, so the output map is *smaller* than the input (572×572 → 388×388) — which is *why* the copied maps are cropped and the input tiles overlap. As post-publication context, most later "U-Net" re-implementations use **padded ("same") convolutions** so input and output sizes match and no cropping is required — a deviation from the original, not what this paper describes.
- **U-Net is fully convolutional — no fully-connected layers.** Unlike [AlexNet](src-alexnet-2012.md) / [VGGNet](src-vggnet-2014.md), U-Net "does not have any fully connected layers"; the final classifier is a 1×1 convolution applied per position.
- **Segmentation ≠ classification ≠ detection.** U-Net does **semantic segmentation** (a class label per pixel, without saying which object of that class a pixel belongs to, which would be instance segmentation); it is a different task from whole-image classification (the main task of [src-alexnet-2012](src-alexnet-2012.md), [src-vggnet-2014](src-vggnet-2014.md) and [src-googlenet-2014](src-googlenet-2014.md)) and from detection, which draws boxes around objects ([Faster R-CNN](src-faster-rcnn-2015.md), [YOLO](src-yolo-2016.md)). The instance separation here is achieved via the weighted-border loss, not a separate detector.
- **"up-convolution" terminology.** The decoder's "up-convolution" (a 2×2 convolution after upsampling that halves the channels) is close to what the literature calls a transposed convolution or deconvolution, a learned form of upsampling (context from outside the paper, which does not say how the upsampling itself is done); the paper's term is "up-convolution."
- **Reference [5] is the He initialization paper, not ResNet.** "[5] … Delving deep into rectifiers … (2015), arXiv:1502.01852" supplies the $`\sqrt{2/N}`$ init; it is a *different* He et al. paper from [ResNet](src-resnet-2015.md) (arXiv:1512.03385).
- **U-Net vs the FCN it builds on.** U-Net "build[s] upon … the so-called 'fully convolutional network' [9]" (Long et al.) and "modif[ies] and extend[s] this architecture such that it works with very few training images and yields more precise segmentations" (§1). The paper describes FCN's main idea as adding further layers after a usual contracting network; in these added layers upsampling takes the place of pooling, so they raise the resolution of the output again. In the same paragraph it says that, "[i]n order to localize," high-resolution features from the contracting path are combined with the upsampled output, but it does not say outright whether this step is FCN's. (Not from this paper: the FCN paper itself, arXiv:1411.4038, first posted in November 2014, does have such a step. It calls it a "skip" architecture and sums class predictions made from coarser and finer layers.) The architectural change the paper calls "[o]ne important modification" is the **large number of feature channels in the upsampling path** (making the decoder roughly symmetric to the encoder); U-Net's form of the combination is concatenation with the correspondingly cropped encoder map at every level (§2). The paper also proposes the weighted loss, and it credits elastic-deformation augmentation with making training from very few annotated images possible (§1, §5), saying random elastic deformations "seem to be the key concept" for it (§3.1). Conflating U-Net with the generic FCN misses what U-Net actually contributed.

## Glossary terms
- **Contracting / expansive path** — the two arms of the U: downsampling for context, upsampling for localization. Later literature calls them encoder and decoder; the paper does not use these words.
- **Feature map, channel** (general background) — a grid of numbers inside the network that records where in the image a learned pattern occurs; a layer produces many such grids side by side, called channels.
- **Max-pooling** (general background) — keeps only the largest value of each 2×2 block, which halves width and height.
- **Skip connection (concatenative)** — copying a cropped high-resolution encoder feature map and concatenating it onto the corresponding decoder feature map. (The paper's own term is "copy and crop" (Fig 1 legend); "skip connection" is the usual term in the literature and is used throughout this page; the FCN paper already called its own design a "skip" architecture.)
- **Up-convolution** — upsampling followed by a 2×2 convolution that halves the feature-channel count (learned upsampling).
- **Overlap-tile strategy** — segmenting a large image in overlapping tiles, each input tile carrying the full context its output tile needs, so tiles join seamlessly within fixed GPU memory; at the image's own border the missing context is extrapolated by mirroring.
- **Valid (unpadded) convolution** — a convolution that keeps only positions with full support, shrinking the feature map (hence the input>output size and the cropping in skips).
- **Elastic deformation** — smooth random warping (displacement vectors on a coarse grid, drawn from a Gaussian with a standard deviation of 10 pixels, bicubic interpolation) used as data augmentation.
- **Weighted cross-entropy** — the loss $`-E = -\sum_{\mathbf{x}} w(\mathbf{x})\log p_{\ell(\mathbf{x})}(\mathbf{x})`$ (the paper prints its Equation 1 "energy function" $`E`$ without the minus sign; see Method) with a per-pixel weight map $`w(\mathbf{x})`$ that balances class frequency and upweights touching-cell borders ($`w_0=10`$, $`\sigma\approx5`$ px).
- **IOU (intersection over union)** — the measure of the ISBI cell-tracking results: the area that the predicted and the true region share, divided by the area that they cover together. 1 is a perfect match, 0 no overlap.
- **Warping / Rand / pixel error** — the three error measures of the EM segmentation challenge (Table 1); lower is better. The paper names them without defining them. In general use, pixel error counts wrongly labelled pixels, while Rand and warping error look above all at regions that are wrongly merged or split.

## Quotes
> The architecture consists of a contracting path to capture context and a symmetric expanding path that enables precise localization. *(Abstract, p.1)*

> We show that such a network can be trained end-to-end from very few images and outperforms the prior best method (a sliding-window convolutional network) on the ISBI challenge for segmentation of neuronal structures in electron microscopic stacks. *(Abstract, p.1)*

> In order to localize, high resolution features from the contracting path are combined with the upsampled output. *(§1, pp.2–3; in the paragraph on the FCN of [9])*

> One important modification in our architecture is that in the upsampling part we have also a large number of feature channels, which allow the network to propagate context information to higher resolution layers. *(§1, p.3)*

> Especially random elastic deformations of the training samples seem to be the key concept to train a segmentation network with very few annotated images. *(§3.1, p.6)*

## Open Questions
- The weighted-border loss (Eq 2) is the paper's mechanism for separating touching instances of the *same* class — how well does it generalize beyond the cell-segmentation setting, and how sensitive are results to $`w_0=10`$ / $`\sigma\approx5`$? The paper reports no ablation isolating it.
- Batch size is reduced to a single image (with momentum 0.99) to favour large tiles — how much does this single-image-batch + high-momentum regime matter versus modern batched training with normalization layers? (The paper mentions no normalization layers; [batch normalization](src-batchnorm-2015.md) had appeared a few months before it.)
- The encoder here is trained from scratch; later U-Nets often use a pretrained classification backbone (e.g. a VGG/ResNet encoder). When did pretrained-encoder U-Nets become standard, and how much do they help on tiny biomedical datasets — a thread for a future segmentation concept page.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- [migration] 2026-06-07 — status `canonical` → `ai-verified` (constitution v0.4). The new ladder inserts an `ai-verified` level meaning "all three AI audit gates cleared"; `canonical` now additionally requires human review (`human_reviewed_by` / `human_reviewed_on`), which this page has not had. A re-classification, not a demotion: the four AI-audit fields are preserved, and this page's Gate-3 clearance is the existing `[promote] … → canonical (gate3-id …)` line in `wiki/log.md` (now read as the `ai-verified` clearance).
- [maintenance] 2026-06-10 — Fable 5 full re-verification (5-dimension fan-out vs raw PDF + extracts; report `_meta/audit-reports/2026-06-10-src-u-net-2015-reverify.md`). All numbers (Tables 1–2 cell-by-cell, hyperparameters, EM/IOU results), quotes, prose, and figures re-verified clean. 2 fidelity fixes applied: (1) `## Method` softmax + Eq 1 + Eq 2 (and the two echoing inline references in the newcomer Analogy and Glossary) — the pixel-position argument restored to **bold** $`\mathbf{x}`$ to match the paper's own vector notation (the constitution's "Preserve the paper's own notation"); confirmed by a blind visual transcription of PDF pp.4–5 (legibility: clear — every occurrence of the position vector is bold roman x). (2) Figure 4 caption — restored the source's "part of an input image" qualifier on panel (a) (the prior caption dropped "part of", implying the full input rather than a crop). The reciprocal AlexNet→U-Net lineage link surfaced here was added on the AlexNet side (its 2026-06-10 maintenance entry). Status stays `ai-verified`; the four AI-audit fields preserved (notation + caption fidelity restoration, no factual/numeric change).
- 2026-11-01 — **`cross-verified → draft`** under the held-trusted exception (runbook Step 6, ADR 0016), on the owner's ruling of 2026-11-01 for queue row q0286 (option C, recorded in `_meta/ingest-pipeline/recovery-sweep-pause.md` § Owner ruling 2026-11-01): after FIX-3 (L161 hedge restored; `long2015fcn` withdrawn at L25, L142, L148 and L152), a Critical or Major from Gate 1+2 run 4 or Gate 3 demotes the page with no further question. Run 4 (run-id 20261101T213219Z-d84fb63a, audit-id b10fa5a9) tallied `needs-fix`: 0 Critical, 1 Major, 43 Minor. The Major, R5-1, was confirmed at Major by an independent Opus V-round on a different evidence path: L142 says "the paper names FCN as the architecture U-Net is made of, modified and retrained" and gives "the paper's own description of its architecture" as the ground of the withholding, and L148 glosses FCN as "the architecture U-Net is made of". The paper says only that it "build[s] upon" FCN and will "modify and extend this architecture" (§1); its §2 architecture section does not name FCN; and its only weight statement is Gaussian initialisation (§3), so "retrained" is false and contradicts L83 and L191. The withdrawal itself stands as the owner's ruling (`_meta/decisions/0024` § Applied case, 2026-11-01, which records an owner decision on a presented framing, not a Q1 verdict from quotations). The L142 and L148 wording was written by FIX-3, adopted from the suggested fix of run 3's V-round. Gate 2 (Codex, gpt-6.1-sol) returned 11 out-of-scope quotation-case mismatches, all Minor; Gate 3 not run. The five AI-audit fields are stripped. The page is not repaired in this commit; the findings are in the run's ledger (`_meta/audit-ledger/sources/src-u-net-2015/20261101T213219Z-d84fb63a.jsonl`) and report (`_meta/audit-reports/2026-11-01-2204-src-u-net-2015-reaudit4.md`, git-ignored), and the V-round's suggested repair is in `_meta/ingest-pipeline/q0286-grant-spent-handoff.md`. Cascade: `wiki/concepts/convolution.md` cites `ronneberger2015unet` in `sources:` (both frontmatter arms scanned vault-wide; no page carries it in `lineage:`).
- 2026-11-01 — **`audit-passed → draft`** (reverse transition, CLAUDE.md §4; the five AI-audit fields stripped). Gate 3 run 20261101T232251Z-f281a162 (gate3-id 32ca30cc, report `_meta/audit-reports/2026-11-01-2331-src-u-net-2015-gate3.md`) returned `needs-fix` 0C/1M/6m. Its Major, G3a-1, confirmed at Major by an independent V-round: the page taught Equation 1's quantity $`E`$, which the paper prints without its leading minus sign, as "the loss" and as the definition of "weighted cross-entropy", with no note that the quantity minimised is $`-E`$. The repair lies in `## Method` and `## Glossary terms`, Gate-1 body sections outside runbook Step 9's tutor-layer and links fix scope, so it routes through Step-6 FIX-5 under the owner's grant of 2026-11-01 (`_meta/ingest-pipeline/recovery-sweep-pause.md` § Owner ruling 2026-11-01, FIX-5 grant for p05) and a full fresh Gate 1+2 re-audit before Gate 3 runs again.

</details>

