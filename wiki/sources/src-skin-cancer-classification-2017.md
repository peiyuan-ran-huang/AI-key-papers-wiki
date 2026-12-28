---
title: Dermatologist-level classification of skin cancer with deep neural networks
type: source
tags: [CNN, CV, medical-imaging, diagnostic-accuracy, skin-cancer, transfer-learning]
created: 2026-11-26
last_updated: 2026-12-28
status: cross-verified
sources: [esteva2017skincancer]
citation_key: esteva2017skincancer
doi: "10.1038/nature21056"
pmid: "28117445"
year: 2017
category: health-bio
architecture_family: cnn
paradigm: supervised
key_innovation: "One CNN learns fine-grained skin disease classes and sums their probabilities into different task-specific classes using a clinician-built taxonomy."
lineage: [szegedy2015inceptionv3]
task: image-classification
venue: Nature
audit_scope: facts-and-teaching
audited_on: 2026-12-13
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-13
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Dermatologist-level classification of skin cancer with deep neural networks (2017)

## TL;DR

Esteva and colleagues fine-tuned one image classifier to recognize fine-grained skin disease classes, then combined their scores to answer coarser diagnostic questions. On selected biopsy-proven images, its sensitivity–specificity curves compared favorably with the tested dermatologists' image-only decisions in three evaluations. The paper calls for further evaluation in clinical practice.

## 🎓 For the newcomer

- **Intuition** — Teach a model to tell apart several kinds of skin lesion. For a narrower question, such as whether a lesion is a melanoma or a benign nevus, add up the scores assigned to the relevant specific diagnoses.
- **Prerequisites** — [convolution](../concepts/convolution.md), [fine-tuning](../concepts/fine-tuning.md), [transfer learning](../concepts/transfer-learning.md), and [softmax](../concepts/softmax.md).
- **Analogy (epidemiology)** — Think of a diagnosis coding hierarchy. If an observation has a probability assigned to each of several mutually exclusive subtypes, their probabilities can be added to estimate the probability of the corresponding broader category.
- **Why it mattered** — The same trained model could be evaluated on photos and dermoscopic images for the reported lesion comparisons. The reader study made the comparison concrete by placing each dermatologist's decision point against the model's curve on the same images.

## Background

Visual inspection can lead to dermoscopy, biopsy and histopathology. Ordinary photographs vary in zoom, angle and lighting, and different diagnoses can look alike. The authors describe earlier computer-aided work based on smaller datasets, more standardized images, or separately designed segmentation and feature extraction. Their approach uses only image pixels and disease labels as inputs, with no hand-crafted features, and a single CNN for photographs and dermoscopic images (pp. 115–116).

**Source coverage** — The owner-supplied journal PDF contains the Letter (pp. 115–118), Methods, Extended Data Figs. 1–4 and Tables 1–2, and the appended funding Corrigendum. The corrected acknowledgements appear in the Letter. The paper's DOI is 10.1038/nature21056 and the Corrigendum's DOI is 10.1038/nature22985.

## Method

1. **Data and split** — The reported collection contains 129,450 images, including 3,374 dermoscopy images, and spans 2,032 diseases. Sources include 18 clinician-curated public repositories and Stanford clinical data. The Letter reports 127,463 training and validation images and 1,942 biopsy-labelled test images (p. 115). The Methods describe linking similar images using EXIF metadata, repository information and nearest-neighbour retrieval with CNN features, then keeping each graph component within one side of the train–validation split. Blurry and distant images were retained for training and excluded from validation and test sets. The authors report no lesion overlap between the test sets and training or validation data.
2. **Taxonomy and partition** — Dermatologists merged individual disease labels by clinical and visual similarity. The first-level categories represent benign, malignant and non-neoplastic lesions. Starting at the top node, the algorithm defined a class from a candidate subtree when its image count was strictly below the threshold (algorithm line 15 prints a strict `<`, while the table caption says the count does not exceed the threshold). Otherwise, it recursed into the children. The authors used maxClassSize = 1,000 and obtained 757 training classes (Methods and Extended Data Table 1, algorithm lines 13–19).
3. **Training** — The Inception v3 CNN was pretrained on approximately 1.28 million ImageNet images in 1,000 object classes. The authors removed the final classifier, resized images to 299 × 299 pixels, and fine-tuned all layers with a global learning rate of 0.001 and a decay factor of 16 every 30 epochs. RMSProp used decay 0.9, momentum 0.9 and epsilon 0.1. For augmentation the authors report a factor of 720, random rotation between 0° and 359°, cropping the largest upright inscribed rectangle, and vertical flipping with probability 0.5 (Methods).
4. **Inference** — The CNN outputs a distribution over the training classes. For a taxonomy node $`u`$ with children $`C(u)`$, the paper writes $`P(u)=\sum_{v\in C(u)}P(v)`$. The probability of a coarser inference class is the sum of the probabilities of its descendant training nodes. General validation sums all training classes into inference classes. The binary tests start with images of a known lesion origin, epidermal or melanocytic, and use the corresponding descendants (Methods and Extended Data Fig. 1).
5. **Evaluation** — The paper separates nine-fold general validation against dermatologist-assigned labels from testing on biopsy-proven images. In the direct comparison, each dermatologist decided whether to biopsy or treat the lesion or reassure the patient based on the image. Methods reports that a dermatologist outside the reader comparison, blinded to diagnosis, removed images of insufficient resolution from the randomly sampled images. For each task, sensitivity divides correct malignant predictions by the number of malignant images, and specificity divides correct benign predictions by the number of benign images. The CNN predicts malignancy when $`P \ge t`$. Sweeping $`t`$ from 0 to 1 yields the model curve. Each reader contributes one sensitivity–specificity point (pp. 116–118, Fig. 3 and Methods).

## Results

**Biopsy-proven image tests.** Sample sizes and class counts are from Methods, Sample selection. AUC and reader counts are the printed labels in Fig. 3a–b. The full-set panels show the CNN alone.

| Task | Reader comparison images (malignant / benign) | Readers | CNN AUC, Fig. 3a | Full-set images (malignant / benign) | CNN AUC, Fig. 3b |
|---|---:|---:|---:|---:|---:|
| Keratinocyte carcinoma vs benign seborrheic keratosis, photographs | 135 (65 / 70) | 25 | 0.96 | 707 (450 / 257) | 0.96 |
| Malignant melanoma vs benign nevi, photographs | 130 (33 / 97) | 22 | 0.94 | 225 (58 / 167) | 0.96 |
| Malignant melanoma vs benign nevi, dermoscopy | 111 (71 / 40) | 21 | 0.91 | 1,010 (88 / 922) | 0.94 |

The authors compare each reader's point with the model curve and report that most points fall below it (Fig. 3 and p. 118). These reader counts apply to the individual tasks. The caption marks one standard deviation around the mean reader point. Extended Data Fig. 4 asks readers to judge whether a lesion appears malignant or benign and keeps the CNN curves from Fig. 3. The authors attribute the lower AUC in the dermoscopy reader sample to differences in image difficulty. The photographic and dermoscopy melanocytic samples differ in size and in malignant / benign composition (table above).

**General disease validation.** Extended Data Table 2a–b reports fold mean ± standard deviation for the CNNs over $`n=9`$ folds. Dermatologists were tested on 180 sampled validation images for each task, with 60 per class in the three-way task and 20 per class in the nine-way task. The labels did not necessarily have biopsy confirmation. The authors therefore call this metric inconclusive, showing instead that the CNN is learning relevant information, and they compare with only two dermatologists for that purpose (p. 116 and Extended Data Table 2 caption). Overall accuracy here averages class accuracies (p. 116).

| Classifier | Three-way accuracy | Nine-way accuracy |
|---|---:|---:|
| Dermatologist 1 | 65.6% | 53.3% |
| Dermatologist 2 | 66.0% | 55.0% |
| CNN trained directly on coarse classes | 69.4 ± 0.8% | 48.9 ± 1.9% |
| CNN with the partitioning algorithm | 72.1 ± 0.9% | 55.4 ± 1.7% |

**Source differences to retain** — The narrative gives 65.56% for the first dermatologist's three-way accuracy, while Extended Data Table 2a prints 65.6%. Page 118 says each comparison AUC is over 91% and the sample-to-full AUC changes are under 0.03. Fig. 3 prints 0.91 and 0.94 for the dermoscopy comparison and full test, respectively. The table above uses the panel labels at their displayed precision. The dataset total on p. 115 and its two reported split counts do not add up. The source does not reconcile them.

**Stated constraints** — The authors write that the method is primarily constrained by data and can classify many visual conditions if sufficient training examples exist (p. 118). Only the medical test sets are publicly available, from the ISIC Archive and the Edinburgh Dermofit Library; the training and validation data are restricted and not publicly available (Methods, Data availability statement).

## Figures

[figure-extract-deferred] Raster export is deferred. Descriptions use the printed captions and the identified panel or legend labels where specified.

Source: Esteva et al. (2017), *Dermatologist-level classification of skin cancer with deep neural networks*, Nature 542, 115–118, doi:10.1038/nature21056, Figs. 1–4, Extended Data Figs. 1–4 and Extended Data Tables 1–2.

- **Fig. 1 (p. 116)** — The diagram follows a lesion image through Inception v3 and the 757 training classes to the broader inference classes. Its 92% and 8% in-figure labels illustrate a single classification.
- **Fig. 2 (p. 116)** — Panel a illustrates part of the clinician-built taxonomy. Panel b shows benign and malignant examples for epidermal photographs, melanocytic photographs and melanocytic dermoscopy.
- **Fig. 3 (p. 117)** — Panel a compares the CNN curve with individual reader points and their mean. Panel b shows CNN-only curves on the larger sets. The AUCs above come from the in-panel legends.
- **Fig. 4 (p. 117)** — t-SNE projects the last hidden-layer representations of 932 biopsy-proven photographic test images into two dimensions. The legend groups the points by lesion origin and malignancy status. Insets show example lesions.
- **Extended Data Fig. 1 (PDF p. 6)** — A mock taxonomy illustrates how the probabilities of descendant training nodes sum into a coarser inference node.
- **Extended Data Fig. 2 (PDF p. 7)** — Nine-way confusion matrices compare the CNN and the two readers. The caption reports 684 randomly sampled validation images for the CNN and 180 for each reader. It highlights confusion between classes 7 and 8 and frequent assignment to the inflammatory class (6).
- **Extended Data Fig. 3 (PDF p. 8)** — Nine examples illustrate input-gradient saliency. The Methods describe taking the L1 norm of the input loss gradient across RGB channels. The authors read the resulting heat map as the importance of each pixel for diagnosis and report that the network fixates mostly on the lesions themselves (Methods, Saliency maps).
- **Extended Data Fig. 4 (PDF p. 9)** — Panel a uses the alternative reader question about apparent malignancy. Panel b reprints the full-set plots from Fig. 3b.

## Key innovation

The taxonomy serves two purposes in one classifier. It lets training retain clinically and visually related fine-grained classes, and it provides a fixed way to combine their probabilities for selected coarser tasks. Within the reported general validation, the partitioned classifier scored higher than the CNN trained directly on the coarse classes.

## Lineage

**Grew out of**

- Szegedy, 2015, Rethinking the Inception architecture (Inception v3) (`szegedy2015inceptionv3`; weights; no page here). For: a CNN that classifies skin lesions from images (deep learning system for automated dermatology). Kept: The Inception v3 network with its weights pretrained on ImageNet. Changed: The final classification layer is removed and all layers are trained further on the skin images, with the training classes of the new taxonomy. “We utilize a GoogleNet Inception v3 CNN architecture \[9\] that was pretrained on approximately 1.28 million images (1,000 object categories) from the 2014 ImageNet Large Scale Visual Recognition Challenge \[6\], and train it on our dataset using transfer learning.” (PDF p. 1)

**Source not named**

- Disease taxonomy: the paper says that dermatologists derived it bottom-up and names no earlier taxonomy.
- Disease-partitioning algorithm: no source named.

## Connections

- [src-googlenet-2014](src-googlenet-2014.md) (uses) GoogLeNet: The skin classifier is built from Inception v3, a later version of the GoogLeNet network: the authors take it with its trained weights, remove its final classification layer and train it further on skin images.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: The skin classifier starts from a network already trained on images of general objects; its last layer is removed and all layers are then trained further on labelled pictures of skin lesions.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper trains one image-reading network for a set medical task, sorting skin lesions, from pictures and their disease labels alone. It then tests the network against skin specialists on images with a confirmed diagnosis.
- [src-diabetic-retinopathy-2016](src-diabetic-retinopathy-2016.md) (related) Deep learning for diabetic retinopathy: Both studies use Inception v3 to classify medical photographs and compare its performance with specialists’ judgments. One classifies skin lesions and the other detects diabetic retinopathy in retinal photographs.
- [softmax](../concepts/softmax.md) (related) Softmax: The softmax in the skin lesion classifier's network gives a probability for each fine disease class. These probabilities are then added up to obtain the probabilities of broader disease classes.
- [src-high-performance-medicine-2019](src-high-performance-medicine-2019.md) (later-work) High-performance medicine: A later review that describes this work.

## Common confusions

- **Training classes and inference classes** — The CNN's [softmax](../concepts/softmax.md) output is a distribution over 757 training classes. A diagnostic comparison selects and groups the relevant descendant classes.
- **Curve and operating point** — AUC summarizes a threshold sweep. Each dermatologist contributes a single decision point for a given task. The scope of the comparison is the displayed images and reader question.
- **General validation and biopsy-proven testing** — The first measures agreement with dermatologist-assigned disease labels. The second evaluates selected malignancy tasks against biopsy-confirmed labels.
- **Reader results and clinical use** — The authors acknowledge that a dermatologist's clinical impression and diagnosis rest on contextual factors beyond inspection of a lesion in isolation, and they call for evaluation across the full spectrum of lesions encountered in typical practice (p. 118). The reader tests do not settle clinical use. The authors discuss applications on mobile devices, which they say can potentially extend the reach of dermatologists outside of the clinic. This is a proposed use in the source.
- **Transfer learning and fine-tuning** — The paper calls its training procedure transfer learning. Inception v3 is first pretrained as a classifier of the 1,000 ImageNet object classes, a labelled task, and then fine-tuned across all layers on lesion images (p. 115 and Methods). The vault's [fine-tuning](../concepts/fine-tuning.md) page describes fine-tuning after self-supervised pretraining on unlabelled text, so its first stage differs from this paper's. [Transfer learning](../concepts/transfer-learning.md) is the broader idea that covers both routes.

## Glossary terms

- **Dermoscopy** — Imaging of a skin lesion with a specialized instrument.
- **Sensitivity / specificity** — The fraction of malignant / benign images correctly classified for a chosen decision rule.
- **Disease partition** — A division of the taxonomy's diseases into classes. The paper calls the three first-level nodes a three-class disease partition and the nine second-level nodes a nine-class disease partition (pp. 115–116). The partitioning algorithm's 757 training classes, formed by recursing through the taxonomy according to image counts, are a further disease partition (Methods).
- **Saliency map** — Here, the RGB-channel L1 norm of the gradient of classification loss with respect to input pixels.

## Quotes

> “We restrict the comparisons to image-based classification.” — p. 115.
>
> “Further research is necessary to evaluate performance in a real-world, clinical setting” — p. 118.

## Open Questions

- How well do the image-based results generalize to the full spectrum of lesions seen in clinical practice?
- How would the decision rule perform when integrated into a clinical pathway with access to the patient context that the reader test leaves out?
- Can the published dataset total and split counts be reconciled from the original data documentation?
