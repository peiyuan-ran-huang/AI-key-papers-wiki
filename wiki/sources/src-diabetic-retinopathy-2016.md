---
title: Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs
type: source
tags: [CNN, CV, diabetic-retinopathy, diagnostic-accuracy, medical-imaging, transfer-learning]
created: 2026-11-25
last_updated: 2026-12-28
status: cross-verified
sources: [gulshan2016retinopathy]
citation_key: gulshan2016retinopathy
doi: "10.1001/jama.2016.17216"
pmid: "27898976"
year: 2016
category: health-bio
architecture_family: cnn
paradigm: supervised
key_innovation: "A deep CNN trained on a large set of retinal photographs with several grades per image to detect referable diabetic retinopathy, evaluated at operating points selected on the development set against ophthalmologist panels on two separate validation sets."
lineage: [szegedy2015inceptionv3]
task: image-classification
venue: JAMA
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs (2016)

## TL;DR

Gulshan and colleagues trained a convolutional network ensemble on retrospectively collected retinal photographs and evaluated it against ophthalmologist panel grades in EyePACS-1 and Messidor-2. Among fully gradable images, the operating point chosen for high sensitivity detected more panel-positive images and produced more false positives than the high-specificity point. The study measured agreement with a photographic reference standard and left the effect on clinical care for future studies.

## 🎓 For the newcomer

- **Intuition** — A retinal photograph contains patterns eye specialists use to decide whether further assessment is needed. The team collected several readings of each photograph, taught a model to score new images, and used panel grades to judge the model's decisions. Changing the score cutoff changes how many images are flagged.
- **Prerequisites** — [convolution](../concepts/convolution.md) for how nearby pixels can supply local visual features, and [src-alexnet-2012](src-alexnet-2012.md) for an example of learning image features through supervised classification.
- **Analogy** — Think of a diagnostic accuracy study in which an index test and an expert panel assess the same cases. The model score plays the role of the index test. The panel's reading is the chosen reference standard, and moving the cutoff changes the balance between missed cases and extra referrals. (For the evaluation this is more than an analogy: the paper's Fig. 1 itself calls the algorithm the index test and the majority decision of the ophthalmologists the reference standard.)
- **Why it mattered** — The study paired image classification with a clinically motivated referral endpoint, operating points selected on the development set and two separate validation image sets. Its design makes the consequences of the grading rule and cutoff visible to an epidemiology reader. (Methods and Results, pp. 2403–2408.)

## Background

The study addressed automated grading of macula-centred fundus photographs from adults with diabetes. Earlier automated approaches often computed features chosen by experts or targeted specific lesions. Here the investigators aimed to learn image features from graded examples and evaluate **referable diabetic retinopathy (RDR)**, a composite of moderate or worse diabetic retinopathy (DR), referable diabetic macular edema (DME), or both. The grading rule treated hard exudates within one disc diameter of the macula as a photographic proxy for macular edema when stereoscopic views were unavailable. (Methods, pp. 2403–2404.)

The evidence is the corrected JAMA article (316(22), pp. 2402–2410) and its Supplementary Online Content. The article records first online publication on November 29, 2016 and a Figure 1 numerical correction on December 13, 2016. ([Publisher record](https://jamanetwork.com/journals/jama/fullarticle/2588763), [PubMed](https://pubmed.ncbi.nlm.nih.gov/27898976/).)

## Method

1. **Development images and labels.** The retrospective development set included 128,175 images from US EyePACS sites and three Indian eye hospitals. Abnormal images were oversampled for development. Each image received 3–7 grades from a pool of 54 US-licensed ophthalmologists and final-year ophthalmology residents. The rubric assessed focus, illumination, field definition and artifacts before disease grading. Excellent, good and adequate quality counted as gradable. Image quality was assessed for only a subset of the development set (52,311 of 69,598 assessed images, 75.1%, were fully gradable). The supplement describes repeat readings and the grading interface. (Methods and Table, pp. 2403–2405, Supplement eAppendix.)
2. **Image model.** The authors used the convolutional network Inception-v3 (22 million parameters in this study) and report distributed stochastic gradient descent, batch normalization and initialization from weights trained on ImageNet (a form of [transfer-learning](../concepts/transfer-learning.md); the paper calls it "preinitialization"). The circular fundus mask was detected and the fundus diameter resized to 299 pixels. A network learned multiple binary targets, including moderate-or-worse DR, severe-or-worse DR, referable DME and full gradability. The study defined RDR using the moderate-or-worse DR and referable DME criteria. (Methods, p. 2404, Supplement eAppendix.)
3. **Fitting and operating points.** The development set was split 80% for fitting network weights and 20% for tuning, including early stopping at peak tuning AUC. The final prediction was the arithmetic mean of predictions from 10 networks trained on the same data. The first development-set operating point approximated the specificity of the development graders (about 98%). The second targeted 97% sensitivity. The validation results use these selected points. (Methods, p. 2404.)
4. **Validation reference.** EyePACS-1 was sampled from routine screening images collected in May–October 2015 and did not overlap with the EyePACS development data. Messidor-2 used images acquired at three French hospitals in January 2005–December 2010. The panels, of 8 and 7 readers, were US board-certified ophthalmologists with the highest rate of self-consistency; they were masked to one another's judgments. The reference standard was their majority decision: an image counts as referable when at least 50% of the ophthalmologists graded it referable (counted over the available grades, since a reader could mark an image ungradable). (Methods, pp. 2403–2404, Table footnote e, Supplement eFigure 3.)

## Results

**Image flow and reference labels.** The Table and corrected Figure 1 distinguish the initial set, images retained after circular-mask detection and fully gradable images used for the primary RDR evaluation.

| Validation set | Patients | Initial images | After mask detection | Fully gradable | Panel-classified RDR among fully gradable images |
| --- | ---: | ---: | ---: | ---: | ---: |
| EyePACS-1 | 4997 | 9963 | 9946 | 8788 | 683 (7.8%) |
| Messidor-2 | 874 | 1748 | 1748 | 1745 | 254 (14.6%) |

The abstract prints 8878 for the EyePACS-1 denominator. The Table, Results, corrected Fig. 1A, Fig. 2 caption and supplement eTable 1 use 8788. The table above follows those mutually consistent locators. For the development set, the baseline Table reports 118,419 images assessed for both disease components and 33,246 (28.1%) classified as referable. (Abstract, Table, Results, Figs. 1–2 and eTable 1.)

**RDR on fully gradable images.** AUC was 0.991 (95% CI 0.988–0.993) in EyePACS-1 and 0.990 (0.986–0.995) in Messidor-2. Each cell below gives the reported estimate and 95% CI. (Results, p. 2406 and Fig. 2.)

| Validation set | Operating point | Sensitivity, % (95% CI) | Specificity, % (95% CI) |
| --- | --- | ---: | ---: |
| EyePACS-1 | High specificity | 90.3 (87.5–92.7) | 98.1 (97.8–98.5) |
| EyePACS-1 | High sensitivity | 97.5 (95.8–98.7) | 93.4 (92.8–94.0) |
| Messidor-2 | High specificity | 87.0 (81.1–91.0) | 98.5 (97.7–99.1) |
| Messidor-2 | High sensitivity | 96.1 (92.4–98.3) | 93.9 (92.4–95.3) |

**All-cause referability.** The EyePACS-1 analysis included all 9946 images retained after mask detection and counted ungradable images in addition to images with RDR. AUC was 0.974 (95% CI 0.971–0.978). Sensitivity and specificity were 90.7% (89.2%–92.1%) and 93.8% (93.2%–94.4%) at the high-specificity point, and 96.7% (95.7%–97.5%) and 84.0% (83.1%–85.0%) at the high-sensitivity point. Messidor-2 was omitted from this analysis because it had only 3 ungradable images. (Results and Fig. 3.)

**Additional sensitivity analyses.** Supplement eTable 1 reports high-specificity-point estimates for the separate disease components. Each cell gives the reported percentage and 95% CI.

| Outcome | EyePACS-1 sensitivity | EyePACS-1 specificity | Messidor-2 sensitivity | Messidor-2 specificity |
| --- | ---: | ---: | ---: | ---: |
| Moderate-or-worse DR only | 90.1 (87.2–92.6) | 98.2 (97.8–98.5) | 86.6 (80.5–90.7) | 98.4 (97.5–99.0) |
| Severe-or-worse DR only | 84.0 (75.3–90.6) | 98.8 (98.5–99.0) | 87.8 (73.4–96.0) | 98.2 (97.4–98.9) |
| DME only | 90.8 (86.1–94.3) | 98.7 (98.4–99.0) | 90.4 (81.9–94.8) | 98.8 (98.1–99.3) |

For full gradability in EyePACS-1, sensitivity was 93.9% (95% CI 93.3%–94.5%) and specificity was 90.9% (88.9%–92.7%) at the high-specificity point (eFigure 4). For RDR among EyePACS-1 images with known dilation status, eTable 2 gives the following estimates at the same high-specificity point. (The supplement calls it the "Ophthalmologist Operating Point", since it was set near the specificity of the ophthalmologists who graded the development images. The values are the algorithm's.)

| Image subgroup | N | Sensitivity, % (95% CI) | Specificity, % (95% CI) |
| --- | ---: | ---: | ---: |
| Mydriatic | 4236 | 89.6 (85.6–92.8) | 97.9 (97.3–98.4) |
| Non-mydriatic | 4534 | 90.9 (86.1–94.4) | 98.5 (98.0–98.8) |
| Both | 8770 | 90.1 (87.2–92.6) | 98.2 (97.8–98.5) |

**Reader agreement and development experiments.** Mean agreement on reference-positive images was 77.7% in EyePACS-1 and 82.4% in Messidor-2, versus 97.4% and 96.3% on reference-negative images. In the image-subsampling experiment, tuning-set performance plateaued around 60,000 training images. In the grade-subsampling experiments, more grades per training image brought no increase in performance on the fixed tuning set, and the curve in Fig. 4B is nearly flat (the text prints a "31.6% absolute difference" here, which does not fit that curve, *in this page's reading*), while using fewer grades to establish the tuning reference reduced measured relative specificity at 97% sensitivity. The second comparison held the training set and algorithm fixed. (Results, pp. 2406–2407, Fig. 4 and eFigure 3.)

## Figures

[figure-extract-deferred] Raster export deferred. The descriptions use the printed captions and, where indicated, the labels inside the figures.

- **Fig. 1** — Validation image flow. The flowchart labels show exclusion for failed mask detection and, for the primary endpoint, lack of full gradability. Panel A shows RDR in both datasets. Panel B shows all-cause referability in EyePACS-1.
- **Fig. 2** — Receiver operating characteristic (ROC) curves for RDR on fully gradable images. The diamonds mark the two algorithm operating points, and coloured circles show individual graders. The graders contributed to the panel reference used for the comparison.
- **Fig. 3** — EyePACS-1 ROC for all-cause referability, with the two operating points and individual graders.
- **Fig. 4** — Tuning-set performance as training image count varies (A) and as training or tuning label count varies (B). The vertical axis is labelled “Relative Specificity at 97% Sensitivity, %”: the specificity divided by the specificity reached with the most images (A) or the most grades per image (B). So 100% does not mean perfect specificity.
- **eFigs. 1–2** — Screens of the grading tool for image quality and for DR, DME and other findings.
- **eFig. 3** — Reference-positive and reference-negative distributions of reader agreement on fully gradable images in each validation set.
- **eFig. 4** — EyePACS-1 ROC for predicting full gradability, with the first operating point tabulated.

Source: Gulshan et al. (2016), *Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs*, Figs. 1–4 and Supplement eFigs. 1–4.

## Key innovation

The authors present their study as an extension of earlier work on automated grading, by the use of deep convolutional neural networks and a large data set with multiple grades per image (Discussion, p. 2408). Three features of the evaluation also deserve attention *(this page's own emphasis)*: the outcome is a referral-oriented grade of disease (RDR), several readers grade each validation image, and there are two separate validation sets. Reporting the two development-selected thresholds shows how the same score trades sensitivity against specificity. The all-cause endpoint also makes the handling of poor-quality photographs part of the evaluation. (Methods and Results, pp. 2403–2408.)

## Lineage

**Grew out of**

- Szegedy, 2015, Rethinking the Inception Architecture (Inception-v3) (`szegedy2015inceptionv3`; weights; no page here). For: an algorithm for automated detection of diabetic retinopathy and diabetic macular edema in retinal fundus photographs. Kept: the Inception-v3 network with weights already trained on everyday photographs (ImageNet). Changed: trained further on graded retinal photographs to make several yes-or-no predictions about eye disease and image quality; the predictions of ten such networks are averaged. “neural network used in this work is the Inception-v3 ... proposed by Szegedy et al.8” (PDF p. 3)

**Line of research**

- Automated grading of diabetic retinopathy (Abramoff 2013, Solanki 2015, Philip 2007, Kaggle competition): the task, which the study extends with deep convolutional networks and a large data set with several grades per image. For the definition of referable diabetic retinopathy the paper cites Abramoff 2013.

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: The study trains several networks on the same data and averages their predictions, and cites the AlexNet paper for this step; there, averaging the predictions of similar networks lowered the error rate.
- [src-batchnorm-2015](src-batchnorm-2015.md) (uses) Batch normalization: The study uses batch normalisation to speed up training. The method normalises the inputs to network layers using each small batch of training examples.
- [src-googlenet-2014](src-googlenet-2014.md) (uses) GoogLeNet: The study uses Inception-v3, a later version of the Inception design introduced in the GoogLeNet paper. Training starts from weights learned by classifying objects in ImageNet images.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper is a case of AI that reads medical images for one set clinical task: its algorithm detects diabetic eye disease in photographs of the retina and was trained on images graded by eye specialists.
- [convolution](../concepts/convolution.md) (related) Convolution: The algorithm is a deep convolutional neural network: it combines neighbouring pixels of a retinal photograph into local features, gathers these into global features, and computes from them how severe the eye disease is.
- [src-high-performance-medicine-2019](src-high-performance-medicine-2019.md) (later-work) High-performance medicine: A later review that describes this work.

## Common confusions

- **RDR and all-cause referability** are different evaluation targets. The latter includes ungradable photographs, which the primary RDR analysis excluded.
- **Tuning and clinical validation** answer different questions. The tuning set guided development choices. The separate validation sets estimated performance at the chosen operating points. In many machine-learning papers "validation set" means what this study calls the tuning set, and the final data are called the test set.
- **Agreement and clinical benefit** are measured on different outcomes. The primary analysis compares image classifications with a panel's photographic readings. Patient-level referral decisions and improved care or vision outcomes would require further evaluation.
- **Separate images and independent graders** are distinct design properties. The validation photographs came from separate datasets. Separate does not always mean from elsewhere: EyePACS-1 holds later images from the US screening network that supplied most development images, while Messidor-2 comes from French hospitals. The expert panels were made up of ophthalmologists who had also taken part in development, which the authors identify as a reason for further validation against a reference independent of derivation. (Methods, p. 2403, Supplement eAppendix, Discussion, p. 2409.)
- **Detecting diabetic eye disease and examining the eye** are different tasks. The algorithm was trained to identify only DR and DME and may miss other lesions. The authors state that it "is not a replacement for a comprehensive eye examination". Because the reference was a majority decision, it may also perform less well on subtle findings that a majority of ophthalmologists would not identify. (Discussion, p. 2409.)
- **Accurate output and understood reasoning** are different things. The network received only each image and its grade, without definitions of the signs of disease. The authors call this a fundamental limitation: the exact features that it uses are still unknown. They used images from many clinical sites and several camera types to mitigate the risk that it relies on anomalies in the way images were acquired. (Discussion, p. 2409.)

## Glossary terms

- **Fundus photograph** — an image of the back of the eye, including the retina.
- **Referable diabetic retinopathy (RDR)** — the study's composite of moderate-or-worse DR or referable DME.
- **Gradability** — whether the relevant features can be assessed from an image under the study's quality rubric.
- **Operating point** — a particular score cutoff with the sensitivity and specificity that belong to it. The cutoff is fixed in development; the pair of values can differ between datasets.
- **ROC AUC** — the area under the curve that plots sensitivity against one minus specificity as the cutoff varies.
- **Mydriatic** — photographed with the pupil dilated.

## Quotes

- “The specific neural network used in this work is the Inception-v3 architecture proposed by Szegedy et al.” (Methods, p. 2404, citation marker omitted.)
- “features previously unknown to or ignored by humans” (Discussion, p. 2409, from the passage on a limitation: the network learned its features implicitly, so the authors think it possible that it uses such features.)

## Open Questions

- How would the estimates change against a reference adjudicated by graders who took no part in development?
- How would results change with new clinics, cameras and acquisition workflows?
- Do the online setting and the design of the grading tool change how ophthalmologists perform, compared with a clinical setting? (Raised in the Discussion, p. 2409.)
- What happens to referrals, follow-up and patient outcomes when the algorithm is evaluated in a real screening pathway? (Discussion and Conclusions, pp. 2408–2409.)
