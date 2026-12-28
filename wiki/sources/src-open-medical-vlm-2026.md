---
title: "An open vision-language model for diverse medical applications"
type: source
tags: [VLM, EHR, CV, multimodal, medical-imaging, foundation-model, fine-tuning, distillation, reinforcement-learning]
created: 2026-11-07
last_updated: 2026-12-28
status: cross-verified
sources: [sellergren2026openmedvlm]
citation_key: sellergren2026openmedvlm
doi: 10.1038/s41591-026-04626-w
url: https://www.nature.com/articles/s41591-026-04626-w
year: 2026
category: health-bio
architecture_family: transformer
paradigm: multimodal
key_innovation: "MedGemma combines a medically adapted image encoder with Gemma 3 pretraining and post-training extended by medical data to provide open medical image-and-text foundation models that can be adapted to downstream tasks."
lineage: [zhai2023siglip, gemmateam2025gemma3]
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.29.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
task: [medical-question-answering, medical-image-classification, medical-visual-question-answering, report-generation, EHR-question-answering, agentic-evaluation]
venue: Nature Medicine
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# An open vision-language model for diverse medical applications (2026)

## TL;DR

Sellergren and colleagues introduce **MedGemma**, a collection of medically adapted Gemma 3 models, together with the **MedSigLIP** medical image encoder. The paper demonstrates useful baseline performance across medical images and text, and shows that further task-specific training can improve performance, including when training data are limited. These are starting points for application development: the paper explicitly separates benchmark performance from validation of real-world safety, reliability and utility.

**Reading scope.** This page draws on the journal main text, Methods and Extended Data, and the complete Supplementary Information, including its evaluation protocols, training mixtures, prompts, EHRQA construction and expert-commented clinical examples. Sources were accessed through annotation-safe extraction and selected safe renders. Reporting Summary material is excluded under the owner's source-selection ruling of 2026-11-07; no claim relies on it. The journal version was published on 6 October 2026; the paper also discusses model releases and evaluations predating publication. MedGemma was released in July 2025, so papers of 2025 can be later work. The study was funded by Alphabet and/or a subsidiary, and all but two of the authors are current or former employees of Google; the paper is thus an evaluation by the developer of the models.

## 🎓 For the newcomer

- **Intuition.** A general model may recognize everyday images and answer ordinary questions yet miss medically important distinctions. This work adapts both the image-processing component and the language model to medical material, while replaying general data so that medical specialization does not simply replace general capabilities. Developers can then adapt the resulting model again for a particular task.
- **Prerequisites.** [Vision-language pretraining](../concepts/vision-language-pretraining.md) connects images and language; [embeddings](../concepts/embedding-space.md) represent images or text numerically; [fine-tuning](../concepts/fine-tuning.md) changes a trained model for a downstream task (the linked page deals mainly with training all weights; the task adaptation in this paper uses supervised fine-tuning with low-rank adaptation, which keeps the original weights fixed, or reinforcement learning (RL), in general terms a training in which the model's own answers are scored and well-scored ones become more likely); [zero-shot evaluation](../concepts/zero-shot.md), in its strict sense, applies the model with no task-specific training examples and no worked examples in the prompt (supplying a few would be [few-shot](../concepts/few-shot.md) prompting). The paper uses the term both for MedSigLIP, scored by comparing each image embedding with text embeddings of prompts for the candidate classes (the mechanism [zero-shot](../concepts/zero-shot.md) describes for CLIP), and for MedGemma, prompted with an instruction and no worked examples, which the paper applies even to benchmarks where a subset of the same dataset was used for training or tuning. In neither use does zero-shot establish that the dataset was absent from earlier medical training: the paper labels that separate question with OOD (out-of-distribution).
- **Analogy — analogy only.** Think of a reusable medical measurement platform that is developed on diverse reference data and then adapted for a particular study. MedSigLIP supplies reusable image representations; MedGemma adds language-based interpretation and responses. An epidemiology team would still need to check performance in its own population and workflow. This is an analogy about reuse and adaptation, not an equivalence to a statistical estimator or evidence of transportability.
- **Why it mattered.** The paper's contribution is an openly released medical starting point spanning several image domains and text, rather than a separate model for every task. In its fine-tuning experiments the advantage over Gemma 3 was "particularly notable when using only 10% of the available data for a given task", which the authors take as support for data-efficient fine-tuning; its failures and benchmark qualifications explain why openness and strong scores do not by themselves establish clinical readiness.

## Background

Healthcare applications combine radiology, pathology, dermatology, ophthalmology and clinical text. The paper argues that general-purpose multimodal models can lack the nuanced medical understanding required for these inputs, and that a unified approach can be applied to many tasks instead of requiring separate adaptation for each disease or image type. It therefore develops a medically specialized collection that retains much of Gemma 3's general capability and can be run and adapted under developer control. (Introduction; Discussion.)

The collection has distinct roles:

| Artifact | Role in this paper |
|---|---|
| MedGemma 4B | Multimodal model accepting text, images or both; 4 billion parameters |
| MedGemma 27B | Multimodal model accepting text, images or both; 27 billion parameters |
| MedGemma 27B Text | Variant optimized for text inputs; 27 billion parameters |
| MedSigLIP | Medical image encoder; 400 million parameters; usable independently for classification and retrieval |

The `multimodal` frontmatter describes the collection's central contribution; it does not make the Text variant an image-input model. The architecture classification follows the paper's stated adoption of Gemma 3, whose cited technical report describes a decoder-only Transformer. (Main text, MedGemma; Fig. 1; Methods, Modeling architecture; ref. 7.)

## Method

### Medical adaptation has several stages

**Vision encoder enhancement.** The authors fine-tune Gemma 3's SigLIP-400M encoder with medical image–text pairs while retaining its original training data. Medical data have a **2%** mixture weight at this stage. Modality sampling weights are adjusted empirically using validation curves: overfitting datasets are downweighted, while still-improving datasets receive increased sampling. The objective is to preserve general-domain capability while learning medical distinctions. Supplementary Table 5 reports the distribution **within the medical imaging subset**, not the percentage of all training data. (Methods, Vision encoder enhancement.)

**Multimodal decoder pretraining.** The language model is readapted to the enhanced vision encoder using general text and interleaved imaging data plus medical image–text data. Training continues from the original Gemma 3 pretrained checkpoints; medical image data receive approximately **12%** mixture weight, for approximately **five epochs** over the medical mixture. The authors do not add further medical text-only data in this stage. Supplementary Table 6 instead reports percentages of the **total** decoder-training mixture. The encoder's 2% and decoder's 12% therefore describe different stages, and the two supplementary mixture tables have different denominators. (Methods, Multimodal decoder pretraining.)

**Post-training.** The Gemma 3 distillation and reinforcement-learning recipes are extended with medical data. Medical text is added to distillation from a large instruction-tuned teacher; medical images with paired text are added to RL. Extended Data Table 1 also lists RL as a training stage for most of the medical question-answering text sets, among them MedQA and MedMCQA. The paper reports better multimodal generalization with RL than supervised fine-tuning, and uses RL for all multimodal post-training. The multimodal variants use the preceding stages, whereas **MedGemma 27B Text uses the post-training stage alone**, which performed better for text in initial tuning. EHRQA and Chest ImaGenome are additional post-training datasets for the **multimodal MedGemma 27B**, not a universal training ingredient of every variant. (Methods, Model training and Post-training; Supplementary Information §E.1.)

### Data and input representation

Medical inputs span chest X-rays, two-dimensional CT/MRI slices, histopathology patches, dermatology and retina images, alongside medical question-answering text. The medical training and evaluation datasets largely followed those of the earlier Med-Gemini work. Three-dimensional volumes and genomic datasets used in the cited Med-Gemini work were **not included** in this training. PathVQA and MedVQA were removed because of identified potential quality issues; the PMC-OA component was restricted to single-panel medical images. Dataset availability and licensing differ: the paper cannot redistribute its private datasets. (Methods, Datasets; Data availability.)

For synthetic medical text, Gemini was prompted using questions sampled from MedQA training data. An initial **500,000** questions were reduced to **200,000**, using TF-IDF representations, dimensionality reduction, clustering and balanced sampling to maintain question diversity. Teacher responses and logits were sampled for medical question sets and the synthetic questions. (Methods, Text-only datasets.)

MedGemma uses **896 × 896** image inputs and supports interleaved images/text with **128k** context. The separately released MedSigLIP works at **448 × 448** for efficiency; it shares encoder weights with the higher-resolution version except for downsampled positional embeddings. Do not attribute the standalone encoder's input resolution to the multimodal models. (Methods, Modeling architecture and Vision encoder enhancement.)

### MedSigLIP evaluation is separate from generative answering

- **Zero-shot classification:** obtain embeddings for class prompts, average multiple text embeddings for the same class, compare each image embedding with class embeddings by cosine similarity, apply softmax, and calculate AUC; multiclass tasks use one-versus-all AUC.
- **Linear probing:** extract image embeddings and fit logistic regression with the SAGA solver, select hyperparameters on validation data and evaluate on test data. This trains a classifier on the representations; it is distinct from asking MedGemma to generate an answer.

These procedures, evaluation classes and prompts are specified in Supplementary Information §B and Tables 11–14.

### Evaluation and downstream fine-tuning

The paper evaluates text QA, image classification, medical visual QA, chest X-ray report generation, AgentClinic behavior and general benchmarks. Unless otherwise stated, evaluations use a single inference per example. MedGemma medical evaluations use temperature **0.0**; evaluations of all other models use each model's default temperature and top-k settings. Persona prompts are also used for generalist comparators. These choices qualify model-to-model comparisons. (Methods, Model evaluation; Supplementary Information §A.1 and Tables 15–16.)

OOD identifies a dataset source that is, in the words of the Methods, completely external to training of the vision encoder, pretraining or post-training. All evaluation examples use held-out data or splits, but **held-out examples and an entirely unseen dataset source are different conditions**. The authors' caveat about base-model exposure is limited to general-purpose benchmarks: for those, they note, it is difficult to determine whether data are OOD given the large amount of pretraining data in the base model training mixture, and Table 1 marks them N/A for OOD; its footnote describes OOD as data sources not seen during any model development stages. Whether Gemma 3's own pretraining could have exposed the base model to the medical OOD sources is not discussed by the authors; raising it is this page's caution, not the paper's. Separately, the authors note that performance on older, established benchmarks tended to improve with newer models; while this "reflects genuine advancements in model capabilities, it also raises the possibility of test data leakage, as these benchmarks are publicly available and frequently used for model development and evaluation". (Results; Methods, Model evaluation.)

For task adaptation, MedGemma 4B and Gemma 3 4B are fine-tuned on SIIM-ACR pneumothorax classification, CRC100k pathology patches and ISIC 2017 skin lesions, datasets not previously included in MedGemma training. Supervised fine-tuning uses low-rank adaptation with **100%** or a class-balanced **10%** training selection. The learning rate is **4 × 10−5**, training runs up to **four epochs** on the full training dataset, and checkpoints are selected by validation performance. Balanced accuracy addresses class imbalance; its intervals use **1,000** bootstrap samples. Separate RL experiments adapt MedGemma for MIMIC-CXR reports and EHRQA. (Methods, MedGemma fine-tuning; Supplementary Information §I.)

**EHRQA construction.** Synthea produces synthetic longitudinal outpatient records in FHIR and text form. From **100** initial records, **81** fit a **32k** context window and are split by record into training **42**, validation **20** and test **19**. Programmatic reasoning and medical knowledge bases support templated questions, followed by LLM rephrasing. There are **42** question types in **10** categories, with **10,437**, **5,133** and **4,377** QA examples in the respective splits. Evaluation supplies condensed plain-text records, scores automatically and averages scores across the question categories. **Clinical notes are absent.** Question count is not patient count, and this experiment does not establish performance on real longitudinal clinical notes. (Supplementary Information §I.2; Tables 18–19.)

## Results

### Medical text and image tasks

Selected text accuracies are copied below; they are not a pooled clinical-performance estimate. The 27B Text results use **test-time scaling** as labelled in Table 2: in general, more computation is spent while answering; the paper does not describe its settings. Gemma 3 27B does not carry this label, so in this page's reading the gap between the two need not come from medical training alone. (Main Table 2; Supplementary Tables 1 and 9.)

| Model | MedQA | MedMCQA | MedXpertQA text-only, OOD |
|---|---:|---:|---:|
| MedGemma 4B | 64.1 | 55.7 | 14.2 |
| Gemma 3 4B | 52.4 | 45.7 | 11.6 |
| MedGemma 27B Text | 86.2 | 72.4 | 25.7 |
| Gemma 3 27B | 74.9 | 62.6 | 15.7 |

For MedQA, Supplementary Table 1 gives **64.1 [61.4, 66.5]** for MedGemma 4B and **86.2 [84.4, 88.1]** for MedGemma 27B Text, with 95% confidence intervals. MedQA uses the original four-option test set of **1,273** examples. The table's intervals generally use **5000** bootstrap samples, except the explicitly noted alternatives. In this page's reading, the much lower MedXpertQA results illustrate that performance depends strongly on benchmark difficulty and distribution; success on MedQA is not universal medical competence.

Selected image-classification results preserve the source metrics and test-set identities. Main Table 3 is titled "Accuracy on zero-shot medical image classification": CXR classification is formulated as a zero-shot generative task, and histopathology, dermatology and retina image classification as zero-shot, multiple-choice tasks on internal datasets. The authors caution that "addressing classification as a zero-shot generative task may not provide maximum performance as compared to an embedding-based, task-specific classifier, but these evaluations are intended to provide insights into the quality and performance of the underlying image encoder and the overall model capabilities", so these accuracies may understate what an embedding-based, task-specific classifier could achieve. (Main Table 3 and its footnote; Results.)

| Dataset/task | Metric | MedGemma 4B | Gemma 3 4B | MedGemma 27B |
|---|---|---:|---:|---:|
| MIMIC-CXR, Med-Gemini test set | Macro F1 (5 conditions) | 88.9 | 81.2 | 90.0 |
| MIMIC-CXR, MAIRA test set | Macro F1 (5 conditions) | 40.5 | 26.7 | 40.2 |
| CheXpert, OOD | Macro F1 (5 conditions) | 48.1 | 32.6 | 49.9 |
| CXR14, OOD | Macro F1 (3 conditions) | 50.1 | 32.0 | 45.3 |
| PathMCQA | Accuracy | 69.8 | 37.1 | 71.6 |
| US-Derm MCQA | Accuracy | 71.8 | 52.5 | 71.7 |
| EyePACS | Accuracy | 64.9 | 14.4 | 75.3 |

The two MIMIC-CXR rows use different test cases and label handling. The Med-Gemini version excludes missing/uncertain radiologist-adjudicated labels; the MAIRA version uses original labels and treats missing/uncertain labels as negative. Their scores are not interchangeable estimates on an identical test set. Histopathology, dermatology and retina tasks use multiple-choice formulations; these accuracies are distinct from unconstrained diagnosis. (Main Table 3 footnote; Supplementary Information §A.3.)

**Larger models.** The two tables above set MedGemma beside Gemma 3 only; the paper also compares it with much larger models. It says that "larger, more computationally expensive models often performed better", but that MedGemma showed a "distinct performance-efficiency advantage" once its much smaller size was taken into account, above all in medical image tasks. On MedQA, Table 2 gives **93.9** for Gemini 2.5 Pro and **93.3** for GPT o3, against 86.2 for MedGemma 27B Text. In the image tasks of Table 3, both MedGemma models score higher than Gemini 2.5 Flash and Gemini 2.5 Pro, except on US-Derm MCQA, where these two reach **78.4** and **81.0**. The authors write that frontier models "may still be the preferred choice when the user requires optimal broad performance" without constraints such as a frozen model, cost, local or offline use, or full control over adaptation. (Main Tables 2–3; Results, Observed themes; Discussion.)

Extended Data Table 2 reports overall token F1 of **72.3** on SLAKE (English part only) and **49.9** on VQA-RAD for MedGemma 4B, versus **40.2** and **33.6** for Gemma 3 4B. VQA-RAD uses revised image-disjoint splits to avoid contamination in the original splits, and the authors state: "The choice of these splits precludes direct comparison with externally reported results." Generative VQA and embedding-based limited-vocabulary classification also differ; the paper does not treat their metrics as directly comparable. (Results, Medical visual question answering; Extended Data Table 2 footnote; Supplementary Information §A.4.)

### Reports, factuality and simulated agents

For MIMIC-CXR report generation, Main Table 4 reports RadGraph F1 of **29.5** for the MedGemma 4B **pretrained checkpoint** (MedGemma 4B PT) and **30.3** for MedGemma 4B with task-specific RL, both for findings plus impression. The two rows start from different checkpoints: the RL fine-tuning started from the **post-trained MedGemma 4B-IT**, not from the pretrained checkpoint (Methods, MedGemma fine-tuning), so the 29.5-to-30.3 difference is not the effect of RL on the pretrained checkpoint. The pretrained checkpoint was used for the 29.5 result because it better matches MIMIC report style than the post-trained model. Supplementary Information §A.5 describes an automated **912 image** evaluation and a separate **306-case** expert evaluation; the main overview table lists **306** for report generation. Preserve these different evaluation scopes rather than treating them as one denominator.

In the expert evaluation of reports generated by the pretrained MedGemma 4B, a **single** US board-certified radiologist knew which reports were AI generated ("thoracic" in Extended Data Fig. 1, "cardiothoracic" in Supplementary Information §A.5). The paper reports **68%** of normal-study reports and **49%** of abnormal-study reports as equal or superior to the originals, and **81%** overall as likely to yield the same or superior clinical decisions. The latter includes some reports rated less detailed than the originals but still expected to produce the same correct management. It is a reviewer judgment, not observed patient-outcome evidence. (Results, CXR report generation; Extended Data Fig. 1; Supplementary Table 10.)

For open-ended medical content QA, **130** questions were assessed by **three** physicians each, using majority ratings and a worst-case rating if there was no majority. Factually inaccurate ratings were **18.5%** for Gemma 3 4B and **15.4%** for MedGemma 4B; the paper describes this as approximately **17%** relative reduction. The authors add that this type of evaluation "is subject to potential interrater variability and application-specific considerations". This is not a claim that hallucinations are eliminated. (Supplementary Information §A.2; Supplementary Fig. 1.)

In AgentClinic, MedGemma 27B achieves **56.2** accuracy on MedQA-derived cases and **46.0** on the OOD cases derived from MIMIC-IV, versus Gemma 3 27B's **50.7** and **35.2**. The environments contain **215** and **200** simulated cases. Model evaluations use GPT-4o as patient agent; the historical human-physician comparator uses GPT-4, as the table footnote discloses. The 4B models' results are not reported because they struggle with system instructions in this framework. The paper cites the 2024 preprint of AgentClinic; the page linked below describes the 2026 journal version. These are simulated-agent results, not a clinical comparison of doctors and AI under identical conditions. (Extended Data Table 3; Supplementary Information §A.6.) This page's remark: a later study, [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md), ran a 27B MedGemma in its own AgentClinic set-up and reports that it reached the step limit in every scenario without an answer; the set-ups differ, so the two results are not directly comparable.

### Adaptation and encoder results

The image fine-tuning experiments generally favor MedGemma 4B over Gemma 3 4B; the authors call the advantage "particularly notable when using only 10% of the available data for a given task". The paper also notes majority-class collapse for Gemma 3 on SIIM-ACR. Extended Data Fig. 2 uses independent test sets of CRC100k **n = 7,180** patches, ISIC 2017 **n = 600** dermoscopic images and SIIM-ACR **n = 1,068** chest X-rays; its graph does not supply a numerical table of all point estimates here.

On synthetic EHRQA, accuracy is **86.3** for MedGemma 27B Text, **84.2** for Gemma 3 27B and **93.6** for MedGemma 27B Text after EHRQA-specific RL. The RL result is not the untouched baseline model's score. The larger models in the same table score **95.0** (Gemini 2.5 Flash), **95.4** (Gemini 2.5 Pro) and **92.5** (o3). The strongest reported gains involve reasoning across interdependent records. (Supplementary Table 17; Supplementary Fig. 5.)

MedSigLIP's mean zero-shot CXR AUC is **0.844**, compared with **0.824** for CXR Foundation, at respective resolutions **448 × 448** and **1280 × 1280**. Results vary by condition. In pathology linear-probe evaluation using the shared eva framework, MedSigLIP scores **0.764**, **0.789**, **0.878** and **0.940** balanced accuracy on BACH, BreakHis, PatchCamelyon test and CRC-100k, with image patches resized to 448 × 448; the cited specialized encoders are stronger on several tasks. This supports a broad medical encoder, not uniform superiority over specialists. (Supplementary Tables 3–4; §C.)

On general, non-medical benchmarks the paper reports that MedGemma "demonstrated only minor decreases in performance relative to the general models of the same size". Extended Data Table 4 gives MMLU Pro **39.1** for MedGemma 4B versus **43.6** for Gemma 3 4B and **60.2** for MedGemma 27B Text versus **67.5** for Gemma 3 27B; Global MMLU Lite **55.5** versus **54.5** (4B) and **74.5** versus **75.1** (MedGemma 27B Text versus Gemma 3 27B); and MMMU (val) **47.3** versus **48.8** (4B; multimodal results are not applicable to the 27B Text variant). The Gemma 3 values are marked as prior reported results rather than re-evaluated in this work. MMLU Pro shows the largest decreases, so general capability is largely but not perfectly preserved, and the size of the trade-off depends on the benchmark. Selection should reflect the actual application, not a single favorable benchmark.

## Figures

[figure-extract-deferred] Raster extraction and embedding are deferred. The inventory below paraphrases the source's figure **captions**; it does not infer unreported numeric values or visual details. Extended Data Figs. 1–2 and Extended Data Tables 1–5 were additionally viewed through annotation-safe renders for the results and dataset checks above. No raster is reproduced on this page.

Collective attribution for all deferred figures: Source: Sellergren et al. (2026), *An open vision-language model for diverse medical applications*, main Figs. 1–2, Extended Data Figs. 1–2, Extended Data Tables 1–5 and Supplementary Figs. 1–5, DOI: 10.1038/s41591-026-04626-w.

- **Main Fig. 1:** overview of the medical data modalities and model collection, including encoder-only, multimodal and text-only roles.
- **Main Fig. 2:** illustrative MedGemma 4B multimodal questions and responses, with clinician assessments. These are examples, not an estimated error rate.
- **Extended Data Fig. 1:** human evaluation comparing generated CXR reports with original reports; the caption explicitly identifies one reviewer who knew which reports were generated.
- **Extended Data Fig. 2:** fine-tuning performance across training fractions on three image tasks, with balanced accuracy and bootstrap intervals.
- **Supplementary Fig. 1:** physician factuality ratings for open-ended medical QA.
- **Supplementary Fig. 2:** average CXR data-efficient learning results comparing MedSigLIP and ELIXR, the basis of the CXR Foundation model named above.
- **Supplementary Fig. 3:** per-condition CheXpert data-efficient learning curves and confidence intervals.
- **Supplementary Fig. 4:** corresponding per-condition CXR14 learning curves and confidence intervals.
- **Supplementary Fig. 5:** EHRQA results by question type before and after RL tuning, with a Gemini comparator.

## Key innovation

The paper combines **medical encoder adaptation**, **language-model readaptation** and **medical post-training** in an openly released collection usable across medical image domains and text. Its downstream examples make the foundation-model claim concrete: the starting model can be adapted with supervised low-rank updates or RL for different tasks, while the encoder can also be used independently with a conventional classifier. The authors name as key contributions a vision encoder that can handle different medical image modalities, combined with its alignment to a performant language model. In this page's summary, the gain is breadth, adaptability and developer control, with important task-specific limits. (Discussion; Methods.)

## Lineage

**Grew out of**

- Zhai, 2023, Sigmoid loss for language image pre-training (SigLIP) (`zhai2023siglip`; weights; no page here). For: MedSigLIP, a medically tuned vision encoder. Kept: The trained SigLIP image encoder of 400 million parameters and its original training data, kept in the mixture. Changed: It is trained further on millions of medical image-text pairs and released at a lower image resolution. “additionally introduce MedSigLIP, a medically tuned vision encoder derived from SigLIP.” (PDF p. 1)
- Gemma Team, 2025, Gemma 3 technical report (`gemmateam2025gemma3`; weights and method; no page here). For: MedGemma, a collection of medical vision-language foundation models. Kept: The model architecture, the pretrained checkpoints and the recipes for distillation and reinforcement learning of Gemma 3. Changed: Its vision encoder is tuned on medical images, pretraining continues with medical image-text pairs mixed in, and medical data are added to distillation and reinforcement learning. “We introduce MedGemma, a collection of medical vision-language foundation models based on Gemma 3.” (PDF p. 1)

## Connections

- [src-agentclinic-2026](src-agentclinic-2026.md) (uses) AgentClinic: AgentClinic is the benchmark on which MedGemma is tested as an acting physician: in simulated consultations it takes the patient's history, interprets examinations and has to reach a diagnosis.
- [src-gemma-2-2024](src-gemma-2-2024.md) (uses) Gemma 2: MedGemma starts from Gemma 3, a later version of Gemma 2, and adapts it to medical images and texts. The result is measured against the unchanged Gemma 3.
- [src-knowledge-distillation-2015](src-knowledge-distillation-2015.md) (uses) Knowledge distillation (the 2015 paper): MedGemma was trained in part by distillation: it learned from the answers and raw output scores that a large, already trained model, called the teacher, gave to medical questions.
- [src-lora-2021](src-lora-2021.md) (uses) LoRA: The study uses low-rank adaptation to fine-tune MedGemma and Gemma 3. This keeps the original weights fixed and trains small added matrices.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (compares-with) DeepSeek-R1: The study compares MedGemma with DeepSeek-R1 on text benchmarks. It reports that DeepSeek-R1 was the only open model ahead of MedGemma on MedQA at MedGemma’s release.
- [src-flamingo-2022](src-flamingo-2022.md) (compares-with) Flamingo: Flamingo-CXR, a version of Flamingo for chest X-rays, is one of the models beside which MedGemma is set in writing reports on chest X-rays.
- [src-llama-2023](src-llama-2023.md) (compares-with) LLaMA: On the medical test MedQA, the paper compares its result with that of OpenBioLLM, a model that carries the name of Llama 3, a later version of LLaMA.
- [src-llava-2023](src-llava-2023.md) (compares-with) LLaVA: The study compares MedGemma with reported results for LLaVA-Med, a medical version of LLaVA that had been fine-tuned for the specific tasks.
- [fine-tuning](../concepts/fine-tuning.md) (applies) Fine-tuning: The authors fine-tune the image encoder in Gemma 3. They also report that fine-tuning MedGemma can work better than fine-tuning the base Gemma 3 model.
- [medical-imaging-ai](../concepts/medical-imaging-ai.md) (applies) Medical-imaging AI: The paper introduces MedGemma, a collection of general-purpose medical models that work with images and text together and cover several kinds of medical imaging.
- [vision-language-pretraining](../concepts/vision-language-pretraining.md) (applies) Vision-language pretraining: MedGemma continues the pre-training of the existing Gemma model on text and on medical images paired with text. This also adapts the language model to the new image encoder, which was itself trained further on such pairs.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: MedSigLIP, the image model offered with MedGemma, can sort medical images zero-shot: each possible finding is only described in words, without additional training for the task. MedGemma, too, was tested zero-shot, for example on chest X-rays.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The study measures similarity between MedSigLIP’s numerical representations of images and text. It also trains a simple classifier using the image representations alone.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (later-work) Benchmark of agent systems for clinical decisions: A later paper that sets itself beside this work.
- [src-ehr-r1-2025](src-ehr-r1-2025.md) (later-work) EHR-R1: A later paper that sets itself beside this work.
- [src-medical-interpretability-2025](src-medical-interpretability-2025.md) (later-work) Medical interpretability of large language models: A later paper that studies or tests this work.
- [src-onpremise-medical-agents-2026](src-onpremise-medical-agents-2026.md) (later-work) On-premise medical AI agents: A later paper that takes something from this work into its own.
- [src-radar-2026](src-radar-2026.md) (later-work) RADAR: A later paper that sets itself beside this work.

## Common confusions

- **MedGemma versus MedSigLIP.** The former generates language responses; the latter supplies reusable image representations and can be assessed with a fitted classifier. MedSigLIP has a text encoder too; zero-shot classification needs both, while the linear probe uses the image side only. Encoder AUC, generative macro F1 and QA accuracy are different measurements.
- **MedGemma versus Med-Gemini.** MedGemma is built on the open Gemma 3 models. Med-Gemini is an earlier, larger medical model; this paper largely follows its datasets, uses one of its test sets and compares results with it.
- **Three F1 scores.** Macro F1 is averaged over the conditions, token F1 compares the words of an answer with the reference answer, and RadGraph F1 compares the clinical content of two reports (explanations in general terms, by this page). They cannot be compared with one another.
- **Zero-shot versus OOD.** The paper uses "zero-shot" both for MedSigLIP and for MedGemma. For MedSigLIP it is classification by comparing each image embedding with text embeddings of class prompts (Method above; Supplementary Information §B), the mechanism [zero-shot](../concepts/zero-shot.md) describes for CLIP. For MedGemma it is prompting the model with an instruction and no worked examples (Main Table 3; Supplementary Tables 15–16). Main Table 3, titled "Accuracy on zero-shot medical image classification", includes in-distribution benchmarks, which the Results define as those "for which a subset of the data was used for training or tuning with a held-out set for evaluation"; this page therefore reads the MedGemma usage as looser than the strict sense on [zero-shot](../concepts/zero-shot.md) (no task-specific training examples). In either use, read "zero-shot" as describing how the task is posed at evaluation, not the model's training history. MedSigLIP's dermatology test calls for the same caution: it was restricted to 79 conditions that overlap with the classification labels of the training dataset (Supplementary Information §B). OOD is the paper's separate dataset-source exclusion test. Main Table 3 is the clearest case: all its rows are zero-shot evaluations, but only CheXpert and CXR14 are marked OOD in Table 1; the MIMIC-CXR, PathMCQA, US-Derm MCQA and EyePACS rows are not. See [zero-shot](../concepts/zero-shot.md) for the strict sense, CLIP's usage and neighbouring terms.
- **Pretrained versus post-trained versus task-tuned.** The report-generation baseline uses a pretrained checkpoint, whereas the task-specific RL report model was fine-tuned from the post-trained MedGemma 4B-IT (IT: instruction-tuned); EHRQA-specific RL adds a further adaptation step. Their scores should not be attributed to one undifferentiated model.
- **Open weights versus open training data.** The paper releases models and code examples while explicitly withholding private datasets under licensing constraints. Openness is not a claim that every training record is reproducible from public downloads.
- **Clinical reasoning examples versus validated clinical advice.** Supplementary Tables 20–25 include both outputs and expert criticism. The experts identify omissions, incorrect geographic disease claims, and problems or omissions in treatment-related detail. Those outputs are illustrative research material, not clinical guidance endorsed by this page.
- **Benchmark accuracy versus patient benefit.** A test score, a simulated diagnosis, and a radiologist's expectation about management are different evidence types; the paper calls for downstream validation rather than reporting a demonstrated improvement in patient outcomes.

## Glossary terms

- **Foundation model:** a broadly trained starting model intended for adaptation to several downstream tasks; this paper supplies medical image/text examples.
- **Vision encoder:** the model component that converts medical images into representations used independently or by a language model.
- **Distillation:** learning from a teacher model's responses and logits; medical text is added to this post-training component here.
- **Linear probe:** logistic regression fitted to extracted image embeddings in the MedSigLIP evaluation; the Supplementary Information also calls this data-efficient classification.
- **OOD (out-of-distribution):** the paper's label for "data sources not seen during any model development stages" (Table 1). It marks an unused source and does not measure how different the patients or images are (this page's note). The authors' own base-model-exposure caveat concerns only general-purpose benchmarks, and whether OOD also rules out exposure during Gemma 3's base pretraining is this page's open question, not a claim of the paper.
- **Balanced accuracy:** the unweighted mean of class-specific recall used in the image fine-tuning experiments.
- **RadGraph F1:** the named clinical report-generation metric used to compare generated and reference CXR reports; scores depend on report sections and evaluation conditions.
- **EHRQA:** the paper's synthetic longitudinal outpatient record question-answering evaluation, with no clinical notes.

## Quotes

> "Notably, these results represent only baseline capabilities" — main text, MedGemma, p. 3696.

> "A key limitation of this dataset, however, is the absence of clinical notes" — Supplementary Information §I.2, p. S-33.

## Open Questions

- **Application validation.** The paper leaves real-world safety, reliability, bias mitigation and workflow utility to further development and validation, and names "the potential for model errors or subtle forms of distribution bias in training data" as an aspect still to be addressed. Which local patient populations and tasks preserve the reported advantages remains open.
- **Incomplete public reproducibility.** The private image datasets and EHRQA are not shared because of licensing restrictions. Model and code availability do not remove that limit.
- **Benchmark exposure and comparability.** Older public benchmarks may have leakage, and the authors note that some benchmarks "may be near saturation in terms of model performance"; for general-purpose benchmarks, the authors note that the base model's large pretraining mixture makes OOD status difficult to determine (whether the same holds for the medical OOD sources is this page's open question). Different label handling, decoding settings and previously published comparator numbers qualify comparisons, and for VQA-RAD the authors state that their choice of splits precludes direct comparison with externally reported results.
- **Report-generation denominator.** Main Table 1 lists 306 examples, whereas Supplementary §A.5 describes automated evaluation on 912 images and human evaluation on 306 cases. This page preserves the distinction and does not silently make them one test set.
- **Source inconsistencies.** Supplementary §B calls its linear-probe set "seven findings" but its parenthesized list names eight; its later evaluation tables/figures should not be reconstructed from that sentence alone. Supplementary Table 17 labels the EHRQA baseline as 27B Text, whereas the text extracted from Supplementary Fig. 5's legend omits "Text"; the caption and §I.1 identify the Text variant. This page attributes the numeric EHRQA values to Table 17 and does not derive them from the legend.
- **Specialization limits.** Some specialized pathology encoders remain stronger; anatomical localization leaves substantial room for improvement. Extending radiology to three-dimensional CT/MRI series and additional modalities such as genomics is future work in this paper, not an evaluated capability here.
- **Visual backfill.** Figure rasters are deferred.
