---
title: "Medical-imaging AI: from task classifiers to foundation models and vision-language models"
type: concept
tags: [medical-imaging, CV, CT, pathology, foundation-model, VLM, diagnostic-accuracy, health-bio]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [gulshan2016retinopathy, esteva2017skincancer, cao2023panda, hu2025grape, zhou2026eagle, luo2026pathologyensemble, zhang2026radar, vorontsov2026prism2, sellergren2026openmedvlm]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Medical-imaging AI: from task classifiers to foundation models and vision-language models

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the nine in `sources:`); it cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model guarantee is *inherited* rather than freshly run (`cross_model_verified_by: provenance-chain`, carried from the nine cited pages; no independent-model pass is made on this page itself). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it. This page explains research papers. It is not clinical advice.

## In short

The nine papers on this page teach a computer to read medical images in three ways (the grouping is *this page's reading*).

1. **A model trained on labels for a set clinical task.** Each training image comes with an answer, given by experts or by a confirmed diagnosis, and the model learns to give that answer. Two early examples read eye photographs (2016) and skin photographs (2017). Three later ones look for cancer in one organ on CT scans.
2. **A pretrained model that is used again.** A large model first learns general features of tissue images. A small model is then trained on those features for each clinical question.
3. **Images together with text.** The model learns from images and the words that belong to them, such as radiology or pathology reports. It can then be asked about many findings, and some of these models answer in sentences. PRISM2 and MedGemma are meant to be used again as well; what sets this group apart is the text.

The three ways overlap in time: one of the single-cancer CT models was published in 2026, the same year as the pretrained and the vision-language models here. So the newer ways have been added to the first one and have not replaced it in these papers (*this page's reading*). What did not change is the need to ask who was in the test, what counted as the truth, and whether patients were better off.

## 🎓 For the newcomer

- **Intuition.** Imagine teaching a student to read scans. You can show the student thousands of scans that are already marked "disease" or "no disease". That is the first way. You can let the student study a great many tissue images first and teach one question later. That is the second way. Or you can let the student read scans side by side with their written reports. That is the third way.
- **Words about models.** A *supervised* model learns from examples that carry a label (*general background*). *Pretraining* is the first, broad round of training, before a model is adapted to a task (*general background*). A *foundation model* is "a broadly trained starting model intended for adaptation to several downstream tasks", in the words of the [MedGemma](../sources/src-open-medical-vlm-2026.md) page. A *vision-language model* learns from images and text together (*general background*). An *embedding* is a compact list of numbers that stands for an image or a text and can be used by a later model.
- **Words about tests.** The *reference standard* is what the study counts as the truth, for example a biopsy. *Sensitivity* is the share of true cases that the model finds. *Specificity* is the share of people or images without the condition that it correctly rules out. The *AUC* is the area under the curve that plots sensitivity against one minus specificity as the cut-off moves. In a *reader study*, doctors judge the same images as the model, or judge them with and without its help. An *external test* uses data from places that did not supply the training data (*general background* for the last two).
- **What to know first.** [convolution](convolution.md) explains the basic operation of the image networks used in the early papers. [transfer-learning](transfer-learning.md) explains how a trained model can be used again. [contrastive-learning](contrastive-learning.md) explains how matching pairs are pulled together in training. [vision-language-pretraining](vision-language-pretraining.md) explains learning from images with text outside medicine.
- **Analogy (an analogy, not an identity).** The [PRISM2](../sources/src-prism2-2026.md) page compares its general embedding with a reusable summary of covariates that is made before any particular outcome model is fitted. The page gives the limit too: such a summary may transfer differently to other endpoints and centres, and it is not a causal variable.
- **Why it matters.** A model that is built once and used for many questions could save labels and work. It also makes the evidence harder to read, because one name now covers many tasks, each with its own test (*this page's reading*).

## What each model learned from

The amounts of training data are counted in different units (images, patients, examinations, slides, specimens), so they cannot be compared with each other.

| Paper | Images | What it learned from | What it gives |
|---|---|---|---|
| [Gulshan et al. (2016)](../sources/src-diabetic-retinopathy-2016.md) | Photographs of the retina | 128,175 images, each graded 3 to 7 times by eye specialists or final-year trainees | A score for *referable* diabetic retinopathy: moderate or worse retinopathy, or referable macular oedema, or both |
| [Esteva et al. (2017)](../sources/src-skin-cancer-classification-2017.md) | Skin photographs and dermoscopy images | 127,463 images for training and validation, with disease labels | Probabilities for fine disease classes, added up to answer broader questions |
| [PANDA, Cao et al. (2023)](../sources/src-panda-2023.md) | CT without contrast agent | 3,208 patients; confirmed diagnoses and lesion outlines | Pancreatic lesion or not, and the type of lesion |
| [GRAPE, Hu et al. (2025)](../sources/src-grape-2025.md) | CT without contrast agent | 3,470 people with and 3,250 without gastric cancer; tumour outlines | A risk score and a possible tumour outline |
| [EAGLE, Zhou et al. (2026)](../sources/src-eagle-2026.md) | CT without contrast agent | 6,813 patients; confirmed diagnoses and lesion outlines | A score for oesophageal malignancy and a marked area |
| [ELF, Luo et al. (2026)](../sources/src-pathology-fm-ensemble-2026.md) | Digitised tissue slides | Features from five existing pathology models, on 53,699 slides | A slide embedding for later predictors |
| [RADAR, Zhang et al. (2026)](../sources/src-radar-2026.md) | Abdominal CT with contrast agent | 424,911 examinations with their reports | A score for each finding that is asked about |
| [PRISM2, Vorontsov et al. (2026)](../sources/src-prism2-2026.md) | Digitised tissue slides | 685,507 specimens with reports, turned into summaries, questions and answers | Embeddings, and direct answers to questions |
| [MedGemma, Sellergren et al. (2026)](../sources/src-open-medical-vlm-2026.md) | Chest X-rays, single CT and MRI slices, tissue patches, skin and retina images | Medical images with text, added to general data | Text answers. A separate image encoder, MedSigLIP, gives embeddings |

## Way 1: a model trained on labels for a set clinical task

**The early classifiers.** [Gulshan et al.](../sources/src-diabetic-retinopathy-2016.md) note that earlier automated methods often computed features chosen by experts. Their network learned its features from graded photographs. [Esteva et al.](../sources/src-skin-cancer-classification-2017.md) likewise used only pixels and disease labels as input, with no hand-made features. Neither network started from nothing. Both began with weights trained on ImageNet, a large collection of labelled images of objects, and were then trained on medical images. So reuse of a trained model was already present in 2016 (*this page's reading*). What was reused came from outside medicine.

**The CT cancer models.** [PANDA](../sources/src-panda-2023.md), [GRAPE](../sources/src-grape-2025.md) and [EAGLE](../sources/src-eagle-2026.md) share a plan. Each first finds the organ, then outlines a possible lesion and scores the patient. All three read CT scans taken without contrast agent, but the lesion outlines for their training were transferred from scans with contrast agent. The scans may have been taken for another reason, and the models are meant to flag people for further tests. The authors of two of them say so directly: "PANDA is meant to be used in screening, a pre-step before diagnosis" and "GRAPE is not intended to replace endoscopic evaluation."

## Way 2: a pretrained model that is used again

A digitised tissue slide is very large, so it is cut into small tiles. Pathology foundation models turn tiles, or whole slides, into embeddings.

[ELF](../sources/src-pathology-fm-ensemble-2026.md) does not train another tile model. It takes five existing ones, which had been trained on different data and in different ways, and learns how to combine their features into one embedding for the slide. This training used contrastive learning together with two simple labels: cancer or normal, and the organ. For each clinical task the ELF slide encoder stays fixed, and a small predictor is fitted on its output.

The small slide encoder does not make the whole system small. In a timing test on 573 slides, the paper reports 0.1 seconds per slide for the slide encoder. From end to end it reports 849 seconds when the five models ran one after another, and 202 seconds when each ran on its own graphics processor.

## Way 3: images together with text

**Scoring a finding.** [RADAR](../sources/src-radar-2026.md) pairs each organ on the CT scan with the part of the report that describes it. To ask about a finding, the user gives one text that says the finding is present and one that says it is absent, and the model compares both with the organ's embedding. The paper calls this "prompting-based diagnosis without any fine-tuning". RADAR gives scores. It does not write reports or answer free questions.

**Answering questions about a specimen.** [PRISM2](../sources/src-prism2-2026.md) uses tile features from Virchow2, which is also one of the five models inside ELF. Language models rewrote the pathology reports and turned them into 14 million question-answer pairs, on which PRISM2 was trained. It can answer a question directly, or supply an embedding for a separate predictor.

**One starting point for several image types.** [MedGemma](../sources/src-open-medical-vlm-2026.md) adapts a general vision-language model, Gemma 3, to medical images and text. The authors present it as a starting point for developers, and write that "these results represent only baseline capabilities".

**Less labelling, but not none.** RADAR and PRISM2 learned from reports that had been written for care. RADAR still used human work: annotated organ outlines for one part of the network, 3,080 reports annotated by hand for a tool that helped to produce the test labels, and experts who settled disagreements about those labels. In PRISM2, a pathologist checked text for 50 specimens. The error rate in the reference texts ranged from 3% for open-ended and multiple-choice questions to 18% for one kind of yes/no question. Such a question can carry a wrong answer when a finding that the report does not mention is taken as absent.

## How each model was tested

This table describes designs. It leaves out accuracy on purpose, because the studies differ in disease, patients and reference standard.

| Paper | What counted as the truth | Compared with doctors? | Test data from elsewhere |
|---|---|---|---|
| Gulshan et al. | Majority decision of a panel of 8 (EyePACS-1) or 7 (Messidor-2) eye specialists who graded the photographs | Individual graders are shown beside the model, but they also belonged to the panel, and the panel members had been recruited from the graders of the training images | Messidor-2, from three French hospitals |
| Esteva et al. | Biopsy, for the three cancer tasks | 21 to 25 dermatologists per task, judging from the image only | Its source page names no separate outside hospital. The authors report no lesion shared between training and test sets |
| PANDA | Surgery or biopsy for lesions in most cohorts; at least two years of follow-up for normal controls | 33 readers, 291 patients, without and later with the model | Nine centres, 5,337 patients |
| GRAPE | Gastroscopy with pathology for cancer; gastroscopy or one year of follow-up for no cancer | 13 radiologists, 297 scans, without and later with the model | 16 centres, 18,160 participants |
| EAGLE | Pathology for cancer or high-grade precancer; at least two years of follow-up or a negative endoscopy for the retrospective controls | 17 radiologists, 300 scans, without and later with the model | Eight centres in China, the Czech Republic and Australia, 11,466 patients |
| ELF | Depends on the task, for example tumour subtype, a molecular marker or response to treatment | Its source page reports no comparison with doctors | Several outside cohorts, some with fewer than 70 patients |
| RADAR | Mostly labels taken from radiology reports; pathology in two separate cancer cohorts | 26 radiologists, 300 cases, without and later with the model | Eight centres, 24,239 examinations |
| PRISM2 | Its source page does not state the reference standard of the three product tests | Its source page reports no comparison with doctors. The model was compared with three specialist cancer-detection products | Also tested on named data sets such as CAMELYON17 and TCGA. All training slides were scanned at one institution, which the authors list as a limitation |
| MedGemma | The labels of each benchmark | One radiologist, who knew which reports came from the model, compared them with the original reports in 306 cases | Two of the chest X-ray sets came from sources not used in MedGemma's own training |

In the four studies with readers "without and later with the model", the reading with the model always came second, after a break of at least one month (at least three months for EAGLE). Such a design cannot fully separate the help of the model from the effect of reading the cases again (*this page's reading* of the caution that the source pages give study by study).

## What the papers report, one at a time

Each number below belongs to its own patients, task and reference standard. The numbers must not be ranked or averaged. The outside test sets of the three CT cancer models were selected for the studies and must not be read as screening populations. PANDA's outside sets, for example, "deliberately contain many pathology-confirmed lesions", in the words of its source page. In the routine-care results of PANDA and GRAPE, the truth came partly from clinical records.

- **Gulshan et al.** For referable retinopathy on fully gradable photographs, the AUC was 0.991 (95% CI 0.988 to 0.993) in the EyePACS-1 set and 0.990 (0.986 to 0.995) in Messidor-2. When photographs that could not be graded were kept in EyePACS-1 and also counted as needing referral, the AUC was 0.974 (0.971 to 0.978). The choice of images and of the target changed the result.
- **Esteva et al.** On the images that were also shown to the dermatologists, the AUC was 0.96 for keratinocyte carcinoma against a benign lesion (seborrhoeic keratosis), 0.94 for melanoma against benign moles (naevi) on photographs, and 0.91 for the same question on dermoscopy images. Most dermatologists' results lay below the model's curve. The authors restrict the comparison to judging an image, and they acknowledge that a clinical diagnosis also rests on context.
- **PANDA.** At the nine outside centres, sensitivity for any pancreatic lesion was 93.3% (92.5 to 94.1) and specificity 98.8% (98.3 to 99.4). In a retrospective series of 16,420 patients from routine care, sensitivity was 84.6% (79.4 to 89.9) and specificity 99.0% (98.9 to 99.2). In that series, 56.0% (44.8 to 67.2) of the patients flagged for pancreatic ductal adenocarcinoma, the paper's main target, had it.
- **GRAPE.** In the outside cohort, sensitivity was 0.817 (0.807 to 0.827) and specificity 0.905 (0.900 to 0.910). The paper's Discussion puts sensitivity for early gastric cancer at about 50%. In two regional hospitals, cancer was confirmed in 289 of 1,180 and in 556 of 3,151 flagged patients who had gastroscopy or enough follow-up.
- **EAGLE.** In the outside cohort, sensitivity for cancer or high-grade precancer was 89.5% (88.3 to 90.6) and specificity 98.5% (98.2 to 98.8). Sensitivity was much lower for early disease: 52.5% (37.5 to 67.5) for high-grade precancer and 60.1% (54.8 to 65.0) for stage I cancer. With the model's help, the mean sensitivity of the 17 radiologists rose from 71.9% to 85.7% and their specificity from 79.6% to 91.7%. The paper also reports a prospective hospital deployment of an updated version, EAGLE-Plus, with 17,446 patients. Some flagged patients were lost to follow-up, which limits what can be concluded from it.
- **ELF.** For sorting the EBRAINS test slides (573) into 12 disease classes, balanced accuracy (the mean of the recall in each class) was 0.907 (0.869 to 0.944); for 30 classes on the same slides it was 0.757 (0.716 to 0.795). A different task is the prediction of treatment response. In an outside cohort of 64 patients the AUC for response to chemotherapy was 0.668 (0.515 to 0.806). Treatment was not randomised, so such a prediction does not show which treatment is better for a patient.
- **RADAR.** The mean AUC over 146 findings was 0.913 (0.911 to 0.915) in later examinations from the training hospital, and 0.895 (0.889 to 0.900) at eight outside centres, each tested on 68 to 136 findings. Rare findings, and organs that the segmentation model did not cover, had been left out of the list. In the reader study, 300 cases came from the training hospital, with clinical reports as the truth. With the help of RADAR, the mean sensitivity of 26 radiologists rose by 10.0%, specificity went from 98.8% to 98.2%, and reading time per case fell by 30.7%.
- **PRISM2.** For detecting cancer, and without further training for that task, its yes/no answers matched the products Paige Prostate and Paige Breast and did better than Paige BLN, by balanced accuracy on three product test sets. The diseases had been seen in training. The products used cut-offs that had already been tuned, while PRISM2 used a fixed cut-off of 0.5. The comparisons were retrospective.
- **MedGemma.** On an internal multiple-choice test with tissue images, the 4-billion-parameter version was right in 69.8% of cases, against 37.1% for the general model Gemma 3 of the same size. The radiologist rated 68% of the generated reports on normal chest X-rays, and 49% of those on abnormal ones, as equal or superior to the original. For 81% of all reports the radiologist expected the same or a better clinical decision. That is one person's expectation and not an observed outcome.

## What changed, and what stayed the same

This section is *this page's reading* of the nine pages.

- **Reports were added as a teaching signal.** The first group learned from expert grades, disease labels or confirmed diagnoses. RADAR and PRISM2 learned from reports. A report already exists, but it can be wrong, and silence in a report is not a safe negative label. Most of RADAR's test labels also came from reports, and its authors list first among their limitations "the absence of a pathological gold standard".
- **The question moved from training to use.** A model of the first kind can only use the classes it was trained on, although Esteva et al. could add up their fine classes to answer broader questions. RADAR and PRISM2 can be asked about many findings after training. This does not mean that they were tested equally well on each finding, because a mean over 146 findings can hide weak ones.
- **A broad model was not best everywhere.** In RADAR's own comparison, the model trained on reports had a higher mean AUC than two supervised models on the same 146 findings. This was not a test against single-disease models. On several pathology tasks, specialised image encoders were stronger than MedSigLIP.
- **Early disease stayed hard.** In GRAPE and EAGLE, sensitivity for early disease was clearly below the overall figure. GRAPE's authors ask for better detection of early stages.
- **Accuracy is still not benefit.** None of the nine source pages reports that use of the model improved patients' health. EAGLE's page is the only one of the nine that reports a prospective hospital deployment, and it still says that a fall in deaths from oesophageal cancer is not established.

## Common confusions

- **Pretrained and foundation model.** The 2016 and 2017 networks were pretrained too, on images of objects. They were not offered as a starting point for many medical tasks, which is what the word *foundation model* adds (*this page's reading*).
- **Different names for asking without further training.** RADAR's paper speaks of diagnosis "without any fine-tuning". PRISM2's authors say *prompt-based inference* and avoid *zero-shot*, because the diseases had been seen in training: "We differentiate this from ‘zero-shot’ prediction". MedGemma's authors use *zero-shot*, among other things, for prompts without worked examples, even when part of the same data set was used in training. See [zero-shot](zero-shot.md) for the general term.
- **Two meanings of PANDA.** On this page PANDA is the pancreas model. The PRISM2 page also mentions prostate test sets called PANDA-SI and PANDA-MI, which are something else.
- **EyePACS twice.** The 2016 paper and the MedGemma paper both use data with this name. The first gives an AUC for referable disease and the second an accuracy on multiple-choice questions, so the numbers do not show progress or decline.
- **A flag and a diagnosis.** In the three CT cancer papers a positive result is meant to lead to more tests. The diagnosis comes from pathology or follow-up.

## What these pages do not answer

- Whether any of these systems improves survival or other patient outcomes. The pages of PANDA, GRAPE, EAGLE and ELF all report that the authors ask for prospective studies.
- How a single-cancer CT model, a reused tissue model and a vision-language model compare on the same patients. RADAR's authors set their model beside published results of single-disease models and did not run those models themselves.
- How a pathology model trained only on slides scanned at one institution performs on slides scanned elsewhere. The PRISM2 page lists this as an open question.
- How well the vision-language models here read three-dimensional scans in general. RADAR covers abdominal CT with contrast agent, and three-dimensional volumes were not part of MedGemma's training.

## Connections

- [src-diabetic-retinopathy-2016](../sources/src-diabetic-retinopathy-2016.md) (grounded-in) Deep learning for diabetic retinopathy: The paper describes a model that learned to detect diabetic eye disease from retinal photographs graded by eye doctors. It learned which image features were useful during training.
- [src-eagle-2026](../sources/src-eagle-2026.md) (grounded-in) EAGLE: The paper is the source for a CT model for cancer of the gullet that was also tested prospectively in a hospital. It finds cancer far more reliably than the changes that come before cancer.
- [src-grape-2025](../sources/src-grape-2025.md) (grounded-in) GRAPE: The paper is the source for finding stomach cancer on CT scans without contrast agent, and for two limits: early cancer is found much less often than advanced cancer, and the model does not replace an endoscopy.
- [src-open-medical-vlm-2026](../sources/src-open-medical-vlm-2026.md) (grounded-in) MedGemma: The paper is the source for adapting a general model for images and text, Gemma 3, to medicine. The result, MedGemma, is offered as a starting point that others can train further for their own tasks.
- [src-panda-2023](../sources/src-panda-2023.md) (grounded-in) PANDA: The paper is the source for finding tumours of one organ, the pancreas, on CT scans without contrast agent, which hospitals make routinely. The authors see it as a possible tool for screening many people.
- [src-pathology-fm-ensemble-2026](../sources/src-pathology-fm-ensemble-2026.md) (grounded-in) Ensemble of pathology foundation models: The paper combines several pretrained pathology models into a single description of a tissue slide and tests it on tasks such as disease classification and treatment-response prediction.
- [src-prism2-2026](../sources/src-prism2-2026.md) (grounded-in) PRISM2: The paper is the source for a tissue model trained on questions and answers made from pathology reports. It can answer a question about a specimen directly or supply a numerical summary that later models use.
- [src-radar-2026](../sources/src-radar-2026.md) (grounded-in) RADAR: The model learns from abdominal CT scans and their reports. To assess a finding, it uses one prompt describing its presence and another describing its absence.
- [src-skin-cancer-classification-2017](../sources/src-skin-cancer-classification-2017.md) (grounded-in) Skin cancer classification with deep networks: The paper is the source for a skin classifier that started from a network trained on pictures of objects and then learned from skin images and disease names. It was compared with skin doctors on cases confirmed by biopsy.
- [clinical-ai-deployment-and-safety](clinical-ai-deployment-and-safety.md) (related) Clinical AI deployment and safety: Accurate scan reading alone leaves open whether patients benefit. Safe deployment depends on who checks results, what happens after a flag, and how harm is detected.
- [clinical-ai-diagnostic-evaluation](../comparisons/clinical-ai-diagnostic-evaluation.md) (related) Clinical-AI diagnostic evaluation: In both fields AI is set beside physicians to see how well it diagnoses. An imaging model is judged on pictures with a confirmed diagnosis or an expert reading; language models are mostly judged on written cases or simulated conversations.
- [ehr-foundation-model](ehr-foundation-model.md) (related) EHR foundation model: Both fields use the idea of training one model broadly and using it again for many clinical questions. One learns from pictures such as tissue slides, the other from the events and laboratory values in health records.
- [embedding-space](embedding-space.md) (related) Embedding space: Several of these models turn an image or a text into a list of numbers. The space of such lists is the embedding space: a small later model can work with them, or an image can be compared with a text.
- [vision-language-model-designs](../comparisons/vision-language-model-designs.md) (related) Vision-language model designs: Some newer models for medical images learn from pictures and words together. General models of this kind come in several designs: some only score how well a picture fits a text, others can write an answer.
