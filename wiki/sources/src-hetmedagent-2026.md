---
title: "Why specialist models still matter: a heterogeneous multi-agent paradigm for medical artificial intelligence (HetMedAgent)"
type: source
tags: [agent, multimodal, clinical-decision-support, uncertainty, cardiovascular]
created: 2026-10-17
last_updated: 2026-12-29
status: cross-verified
sources: [wang2026specialist]
citation_key: wang2026specialist
year: 2026
venue: "ICML 2026 (PMLR 306)"
task: clinical-decision-support
arxiv_id: "2605.29744"
url: "https://proceedings.mlr.press/v306/wang26cb.html"
category: health-bio
architecture_family: hybrid
paradigm: multimodal
key_innovation: "A heterogeneous specialist–generalist workflow that annotates each specialist's finding with one weight, computed from its confidence and its conflict with the other specialists, and routes uncertain recommendations for clinician review."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Why specialist models still matter: a heterogeneous multi-agent paradigm for medical artificial intelligence (HetMedAgent) (2026)

> **Reading basis:** the PMLR proceedings version is now the sole retained main PDF, `raw/papers/src-hetmedagent-2026.pdf` (original download name `wang26cb.pdf`). The owner removed the preprint on 17 October 2026 and chose the proceedings version. Initial ingest read all 28 pages of arXiv v1, including Appendices A–M; the subsequent full comparison found identical safe text and 100-dpi annotation-hidden PNGs on pages 2–28, with only the arXiv margin stamp and extraction-layout differences on page 1 and matching scientific content on visual inspection. The official PMLR record confirms ICML 2026, volume 306, pp. 126826–126853. Use the proceedings for citation and subsequent checking. See the comparison history and current file record. The reported clinician-feedback experiment is simulated with ground-truth labels; it is not a prospective study of clinicians using the system.

## TL;DR

HetMedAgent combines modality-specific diagnostic models with a generalist LLM that coordinates and reasons over their textual findings. It adds confidence/conflict annotations and an uncertainty-based escalation mechanism. Retrospective cardiovascular and chest-radiology experiments support the utility of this combination in the reported settings, while clinical safety, real clinician feedback and confidence calibration remain important limitations.

## 🎓 For the newcomer

- **Intuition.** Let a model trained to interpret an ECG generate its findings, let another interpret an echocardiography report, then give a generalist LLM both findings plus the patient's context. An uncertainty score determines whether the recommendation should be escalated for review (§3).
- **Prerequisites.** [Transformers](src-transformer-2017.md), [convolution](../concepts/convolution.md), [embedding-space](../concepts/embedding-space.md), and [softmax](../concepts/softmax.md) explain the main components. [Multi-agent conversation](src-autogen-2023.md) frameworks such as AutoGen are a point of comparison. The paper's own contrast is with AgentClinic, which "uses multiple GPT-4 instances as specialists but lacks domain-specific models and clinician integration" (§2.3): role-prompted copies of one LLM are different from separately trained modality specialists. The AgentClinic paper describes its own system differently; see `## Knowledge Conflict` below.
- **Analogy — explicitly an analogy.** A multidisciplinary clinical meeting separates collection of specialist evidence from synthesis of a recommendation. HetMedAgent uses this organizational pattern, but its evidence weights are not inverse-variance weights, and its model-generated explanations are not independent clinical opinions. The paper itself draws the parallel: it says that HetMedAgent "mirrors this paradigm", meaning team workflows such as tumor boards, in which gathering evidence is separate from the decision (§2.5).
- **Why it mattered.** The paper tests a concrete alternative to relying on a single generalist model: retain specialized perception and add explicit integration and escalation. The authors claim more than that: they write that the results validate "the irreplaceable value of domain-specific models" (§5). On this page's reading, the evidence supports the tested tasks, not a universal claim that specialist models can never become obsolete.

## Background

The authors argue that generalist reasoning, modality-specific expertise and clinician oversight play complementary roles. Their system is clinical decision support: even the non-escalated output is a recommendation, while clinicians retain final authority (p. 6; Impact Statement, p. 10).

The paper places itself against four lines of earlier work (§§2.1–2.4). Medical LLMs such as Med-PaLM gain from fine-tuning on medical data, but are costly to train and lag on multimodal data. Specialist models reach clinician-level performance on single tasks such as screening for diabetic retinopathy, but do not reason across domains. LLM-based multi-agent frameworks such as [AutoGen](src-autogen-2023.md) and [MetaGPT](src-metagpt-2023.md) have seen little medical use. And for collaboration between clinicians and AI, the authors find it underexplored when a system should call on the clinician.

The cardiovascular study uses ECHO reports and ECG images. It distinguishes diagnostic-text generation by the specialists from downstream admission-risk, etiology and severity decisions. The main comparisons exclude clinician intervention, so their performance cannot be attributed to a human correcting model errors (Tables 1, 3–4).

## Method

### Components and evidence flow

A shared memory stores clinical information, interaction history, available modalities and tasks. A generalist orchestrator identifies tasks and activates relevant specialists; a reasoning role then combines their findings with context. In the implementation, GPT-4o supplies these generalist roles (§4.1.1).

The ECHO specialist uses a Transformer encoder/decoder with an LSTM session component for report-to-text generation. The ECG specialist uses a CNN image encoder with a Transformer encoder/decoder. Both train with label-smoothed cross-entropy. Generation confidence is the geometric mean of generated-token probabilities, not a calibrated probability that the clinical finding is correct (Appendix F; §5). These mixed components motivate `architecture_family: hybrid`; text and image inputs motivate `paradigm: multimodal`.

### Conflict and prompt-level weighting

Specialist findings are embedded with a PubMedBERT-based bi-encoder (a model that turns each text into a vector on its own, so that two vectors can be compared afterwards; see [Sentence-BERT](src-sentence-bert-2019.md)), with a shared-direction adjustment estimated on calibration data and tuned on validation data. Equation 5 defines disagreement using the mean of transformed pairwise cosine similarities. Equation 7 assigns normalized evidence weights from the log confidence and log agreement terms. The system **concatenates findings and their weights into a prompt**; it does not multiply calibrated diagnostic probability distributions. The paper explicitly rejects product-of-experts fusion because it would require calibrated probability distributions over a shared label space (§3.2.4).

This is an empirical weighting strategy. Semantic similarity is a proxy for agreement, and generation confidence is a proxy for model certainty. Neither establishes clinical truth by itself. With exactly two specialists, as in the cardiovascular study, both receive the same conflict score, because each is compared only with the other. The conflict term then cancels in Equation 7, and only the two confidences decide the weights (this page's own derivation). The paper's worked case shows it: both conflict scores are 0.28, the confidences are 0.82 and 0.88, and the weights are 0.482 and 0.518 (Figure 13). Conflict still counts in the uncertainty score below. Source inconsistencies in the single-specialist description and controlled conflict example are retained as open questions below.

### Routing and adaptive threshold

The uncertainty score combines a confidence gap (one minus the highest specialist confidence), mean specialist conflict and adjacent-step reasoning incoherence (one minus the mean similarity of neighbouring reasoning steps). The main configuration weights the three terms equally; missing/ablated terms are removed and remaining weights renormalized. A recommendation is escalated when its score exceeds the threshold (§3.2.6).

After an escalated decision, Equation 12 changes the threshold by **0.001**: acceptance raises it, while modification lowers it. In the reported experiment, **ground truth substitutes for clinician feedback**, with test cases shuffled to simulate a sequence (§4.3). This is simulated routing calibration, not observed clinician learning or evidence that workload fell without safety costs.

### Cohorts, tasks and denominators

Appendix E reports specialist datasets of **10,400 ECHO reports from 5,783 patients** and **10,000 ECG images from 4,326 patients**. Each specialist dataset uses an **80%/20% patient-level** training/validation split. The independently collected multimodal test set contains **613 cases from 514 patients**, reported as patient-disjoint from training.

| Task | Definition and evaluation set |
|---|---|
| Admission risk | CVD-related admission within **180 days**, evaluated on **613** cases |
| Etiology | Heart failure versus other CVD causes among the **305** cases admitted within 180 days; **113** heart failure, **192** other causes |
| Severity | Future admission length of stay **<6 days** versus **≥6 days**, not restricted to 180 days; **613** cases |

Thus, the three tasks do not share one outcome window or one denominator. Table 8 gives **300** mild and **313** severe cases. The unit of analysis is cases, not necessarily unique patients.

Appendix K adds a separate IU X-Ray experiment: **2,335/334/668** patient-level train/validation/test cases. Acuity labels are derived from the radiology XML **COMPARISON** field, which the authors exclude from model inputs; the test labels comprise **67 acute** and **601 non-acute** cases. A chest-X-ray specialist generates findings from dual-view images, while the generalist receives these findings and INDICATION context. There is no cross-specialist conflict term with only one specialist. This label construction is not a direct adjudication of prospective urgent-care outcomes.

## Results

**Cardiovascular decisions without clinician intervention (Table 1):**

| Method | Risk AUROC / F1 | Etiology AUROC / F1 | Severity AUROC / F1 |
|---|---|---|---|
| Meditron | 0.801 / 0.768 | 0.723 / 0.681 | 0.673 / 0.634 |
| MedAgents | 0.823 / 0.789 | 0.751 / 0.708 | 0.692 / 0.653 |
| HetMedAgent | 0.866 / 0.844 | 0.801 / 0.757 | 0.727 / 0.719 |

The two baselines shown are the paper's "best single-model baseline (Meditron)" and "best multi-agent system (MedAgents)" (p. 8); Table 1 also lists further medical-LLM baselines, including Llama-3-Meditron, and the multi-agent systems AgentClinic, AutoGen and MetaGPT. These are the source's point estimates; confidence intervals are not supplied in this table. The baselines are the implementations/configurations described in Appendix G, not independent benchmark results imported from their original papers.

**Modality ablation (Table 4):** averaged across the tasks, GPT-4o alone has **0.671 AUROC / 0.625 F1**; adding ECHO yields **0.752 / 0.711**, adding ECG **0.734 / 0.692**, and adding both **0.798 / 0.773**. The table reports **p<0.001** for each specialist configuration versus GPT-4o, from **10,000** bootstrap resampling iterations. These are the reported tests, not a new statistical analysis.

**Prompt-weight ablation (Appendix L, Table 17):** correct annotations yield average **0.798 AUROC / 0.773 F1**, omission **0.777 / 0.749**, and swapping the two specialists' weights **0.758 / 0.727**. The last two stand in this order on average, but not in every task: on the severity task alone, swapped weights score higher than no annotation (**0.725 / 0.706** against **0.704 / 0.693**). Taken as a whole, the ablation supports sensitivity to the annotations under the tested prompts; it does not establish calibrated evidence weighting.

**Routing (pp. 8–9; Appendix M):** a fixed threshold of **0.5** escalates **114 (18.6%)** cases; adaptive calibration escalates **97 (15.8%)**. The reported average autonomous-to-intervention F1 ratio (AIR) rises from **1.468** to **1.679**. AIR compares model performance on selected groups **before correction**, not the treatment effect of clinician intervention. Table 19 reports average AIR **1.270** using confidence alone versus **1.679** with all three components; each configuration recalibrates its threshold independently.

**Chest-radiology transfer (Table 16, 668 cases):**

| Method | AUROC | F1 | Recall | Specificity |
|---|---|---|---|---|
| ViT-BERT | 0.783 | 0.468 | 0.716 | 0.850 |
| HetMedAgent without clinician | 0.820 | 0.537 | 0.761 | 0.880 |

This is a separate task with a separately trained specialist, not zero-shot deployment of the cardiovascular specialists.

**Cost boundary (Table 5):** reported system latency is **26.684 s** per case, which the authors call "suitable for non-emergency scenarios" (§4.4); **4.898 G FLOPs** and **56.010 M parameters** count local specialist models only. Generalist API computation is excluded from FLOPs and parameter totals.

**Limitations (§5).** Token certainty is not clinical correctness; routing does not incorporate clinical-severity weighting; feedback is simulated; the evaluation is primarily single-institution (613 cardiovascular cases), though the authors call the chest-radiology results encouraging; the Age≥85 subgroup is small (n=47) and comorbidity-level analysis was not conducted; commercial APIs raise privacy concerns despite de-identification; and the text-only interface may discard useful spatial/structural information.

**Subgroups (§4.6; Figure 14).** The authors report largely stable performance by sex and age, with one marginal gap: etiology AUROC is **0.769** in female and **0.828** in male patients (p=0.026, Fisher's exact test). The paper gives no confidence intervals for the subgroups and mentions no correction for the number of comparisons. These tests do not demonstrate fairness across all populations.

## Figures

[figure-extract-deferred] Embedded raster captures are deferred. The inventory below paraphrases the printed captions; it makes no claim to have visually verified every diagram or plotted value. Safe page renders were additionally inspected for Figures 10 and 14 because their content was missing or corrupted in the text extract. No image is reproduced.

Source: Wang et al. (2026), *Why Specialist Models Still Matter: A Heterogeneous Multi-Agent Paradigm for Medical Artificial Intelligence*, PMLR 306, Fig 1 to Fig 14; this line holds for every entry below.

- **Figure 1:** generalist-only framing and proposed heterogeneous workflow.
- **Figure 2:** specialist conversion to text, orchestration/reasoning, and memory architecture.
- **Figure 3:** end-to-end input/output workflow.
- **Figure 4:** weighted versus direct evidence fusion across tasks.
- **Figure 5:** uncertainty decomposition and F1 comparison of non-escalated and escalated cases at the fixed threshold.
- **Figure 6:** escalation counts and AIR with fixed/adaptive thresholds.
- **Figure 7:** illustrative autonomous recommendation from multimodal inputs.
- **Figures 8–9:** structured orchestrator and clinical-reasoning prompts (Appendix B).
- **Figure 10:** controlled equivalent-terminology and contradictory-finding examples; see the unresolved numerical convention below.
- **Figure 11:** demographics; the caption distinguishes the gender distribution (unique patients) from the age distribution by gender (all cases).
- **Figure 12:** per-task modality ablations.
- **Figure 13:** the complete routing trace for the Figure 7 example.
- **Figure 14:** subgroup performance by sex and age; case-versus-patient denominators need care when interpreting representation.

## Key innovation

The contribution is the integration of **trained modality specialists, a generalist reasoning workflow and explicit escalation**. The weight of each finding, computed from confidence and conflict, is a visible prompt annotation rather than hidden feature fusion, allowing targeted ablations of whether the reasoning LLM uses them (§§3.2.4, 4.3; Appendix L).

## Lineage

**No parent**: The paper names only parts that it uses or joins.

**Source not named**

- Uncertainty-based routing: no source for the three-part uncertainty score.
- Conflict-aware evidence fusion: no source for the conflict score or the weights.
- Adaptive threshold calibration: no source for the update rule.
- Specialist models (Transformer encoder-decoder, CNN encoder): the architectures are named without any citation.

## Connections

- [src-llama-2023](src-llama-2023.md) (uses) LLaMA: HetMedAgent needs a general language model as one of its parts. The authors also try Llama 3.3, a later version of LLaMA, in this place; it comes close to GPT-4o, which does best.
- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: One specialist model of HetMedAgent, which reads reports of heart ultrasound examinations, contains a long short-term memory cell. This network part, made to store information over long stretches, keeps the context from one sequence to the next.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: HetMedAgent uses the Transformer, a network design based on attention, in specialist models that interpret heart ultrasound reports and analyse ECG images.
- [src-agentclinic-2026](src-agentclinic-2026.md) (compares-with) AgentClinic: The HetMedAgent team compares its system with its own implementation of AgentClinic, where several instances of GPT-4 play medical specialists and discuss cases to reach agreement. HetMedAgent also brings in dedicated specialist models and clinicians.
- [src-autogen-2023](src-autogen-2023.md) (compares-with) AutoGen: HetMedAgent is compared with a version of AutoGen adapted to medical decisions, in which several language models with different roles talk to each other. HetMedAgent combines language models with trained specialist models and clinicians.
- [src-bert-2018](src-bert-2018.md) (compares-with) BERT: HetMedAgent compares its approach with a baseline that uses BERT to read accompanying text and combines that information with an image representation. The baseline runs without cooperating agents.
- [src-efficientnet-2019](src-efficientnet-2019.md) (compares-with) EfficientNet: HetMedAgent compares its specialist models with models based on EfficientNet, for heart ultrasound reports and for ECG images.
- [src-metagpt-2023](src-metagpt-2023.md) (compares-with) MetaGPT: HetMedAgent is compared with a version of MetaGPT adapted to medical decisions, in which language models take fixed roles and follow standard procedures. HetMedAgent combines language models with trained specialist models and clinicians.
- [src-resnet-2015](src-resnet-2015.md) (compares-with) ResNet: HetMedAgent compares its Transformer-based specialist models with convolutional models such as ResNet for diagnosis from heart ultrasound and ECG data.
- [src-vit-2020](src-vit-2020.md) (compares-with) ViT: In the test on chest X-rays, HetMedAgent is compared with a single trained model that reads the images with a Vision Transformer and the accompanying text with BERT, without cooperating agents.
- [src-hugginggpt-2023](src-hugginggpt-2023.md) (contrasts-with) HuggingGPT: Both use a language model to direct specialist models. HuggingGPT selects models hosted on Hugging Face by their descriptions, while HetMedAgent uses its own models for heart ultrasound reports and ECG images and refers uncertain cases to a clinician.
- [src-llm-vs-clinical-ai-2026](src-llm-vs-clinical-ai-2026.md) (contrasts-with) General-purpose LLMs and clinical AI tools compared: Both papers compare general language models with specialist medical AI. One studies clinical tools built on language models, while HetMedAgent studies specialist models trained to interpret medical images or physiological signals.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: HetMedAgent has to notice when its specialist models contradict each other. For this it turns each finding into an embedding, a list of numbers that stands for its meaning, and compares these lists.
- [convolution](../concepts/convolution.md) (related) Convolution: HetMedAgent’s specialist model for ECG images uses convolution to pick out spatial features from the image.
- [softmax](../concepts/softmax.md) (related) Softmax: HetMedAgent uses softmax to turn scores into weights for combining evidence. It also takes the geometric mean of the softmax probabilities assigned to individual pieces of text.

## Common confusions

- **Specialist model versus role prompt:** separately trained ECHO/ECG models are not merely generalist LLMs told by [prompting](../concepts/prompting.md) to role-play specialists (§3.2.3). All four multi-agent baselines are of the second kind: MedAgents, AgentClinic, AutoGen and MetaGPT were run as LLM agents with assigned roles (Appendix G). The page on [AutoGen](src-autogen-2023.md) compares such role agents with the specialists of a clinical meeting; here the word means a separately trained model.
- **Generation confidence versus diagnostic probability:** token probabilities do not directly measure clinical correctness (§5).
- **Evidence weighting versus a probability ensemble:** numerical annotations steer a prompt; the system uses no product-of-experts fusion, which would require calibrated probability distributions over a shared label space (§3.2.4; [softmax](../concepts/softmax.md)).
- **Threshold calibration versus confidence calibration:** the adaptive "calibration" of Equation 12 moves the escalation threshold θP after feedback; it does not turn specialist confidence scores into calibrated probabilities. §5 names as a limitation that these scores capture token-level certainty and not clinical correctness, and lists calibration of confidence for each modality (Platt scaling) under future directions. The prompt texts in Figure 13 nevertheless ask each specialist for a "calibrated confidence score"; the paper describes no such calibration. Appendix C's "calibration set", over whose specialist outputs the shared-direction vector µ is averaged, is a third use of the word; the paper does not describe its composition (§3.2.7; §5; Appendix C).
- **Trained modality specialist versus specialized clinical LLM product:** this paper's specialists are separately trained ECHO and ECG models. The "specialized clinical AI tools" that [src-llm-vs-clinical-ai-2026](src-llm-vs-clinical-ai-2026.md) finds outperformed by general-purpose LLMs are commercial products built on LLMs. The two results concern different objects (a comparison made by this page; neither result is discussed in the other paper); this paper itself reports its GPT-4o-based system outperforming the medical-LLM baselines of Table 1.
- **Specialist orchestration versus HuggingGPT:** an LLM coordinating specialist models also appears in [src-hugginggpt-2023](src-hugginggpt-2023.md) (off-the-shelf Hugging Face models), which this paper does not cite. Set beside it by this page, HetMedAgent differs in trained clinical-modality specialists, confidence/conflict evidence annotations and uncertainty-based clinician escalation.
- **AIR versus human benefit:** its denominator is F1 on escalated cases before correction; a larger ratio does not prove doctors improved outcomes (Appendix M).
- **Autonomous recommendation versus autonomous care:** the system proposes decisions under clinician authority; it does not execute treatment orders (Impact Statement).
- **Cross-domain experiment versus [zero-shot](../concepts/zero-shot.md) transfer:** a new chest-X-ray specialist is trained for the additional task (Appendix K).

## Glossary terms

- **ECHO / ECG:** echocardiography report / electrocardiogram image modalities in this study.
- **Orchestrator:** role that identifies tasks, activates specialists and packages their outputs.
- **Reasoning agent:** the LLM role that combines the weighted findings with the patient's context into a preliminary decision and a chain of reasoning steps.
- **Clinician agent:** the paper's name for the human clinician who reviews escalated cases; it is not an LLM playing a doctor. In the reported experiment ground-truth labels stand in for this person (§3.2.7; §4.3).
- **Conflict score:** embedding-based proxy for inconsistency between specialist findings.
- **Generation confidence:** geometric mean of generated-token probabilities.
- **AIR:** F1 on non-escalated cases divided by F1 on escalated cases before correction.
- **Escalation:** routing a recommendation for clinician review when uncertainty exceeds a threshold.

## Quotes

> “outputs are recommendations under clinician oversight, not executed orders.” — §3.2.6, p. 6 (line-break hyphenation removed).

## Knowledge Conflict

**This paper describes AgentClinic as several GPT-4 copies that act as medical specialists; the paper behind [AgentClinic](src-agentclinic-2026.md) describes one evaluated doctor in a simulated consultation.**

- **This paper says:** AgentClinic "uses multiple GPT-4 instances as specialists but lacks domain-specific models and clinician integration" (§2.3). For the comparison the authors built such a system themselves, "Following Schmidgall et al. (2024)", with GPT-4 copies playing a cardiologist, an imaging specialist and a general practitioner. They state that they used "the same prompting strategies and hyperparameters as reported in the original paper" (Appendix G).
- **The other page says:** its paper uses four agents, a patient, a doctor, a measurement agent and a moderator. The doctor is the model being tested, and the other three provide the test.
- **How to read it (this page's note):** for the question what AgentClinic is, its own paper is the primary source. The scores under "AgentClinic" in Table 1 here belong to the system that the HetMedAgent authors built and ran on their own tasks. This paper cites the 2024 preprint of AgentClinic (arXiv 2405.07960), while the other page rests on the journal article of 2026; according to that page, the first version of the preprint names the same four agents.

## Open Questions

- Will prospective clinician feedback preserve the reported routing behaviour, workload and decision quality? How should clinical severity alter escalation? (§5)
- How should confidence be calibrated separately by modality, and how well does the method work with more than two specialists? (§5)
- **Single-specialist weighting:** the paper says that with one specialist "Eq. 7 reduces to wi = ci", the raw confidence (Appendix L; Table 18). By this page's own calculation it does not: a softmax over a single entry is always one. Read the raw confidence as a separate convention of that experiment.
- **Conflict-example convention:** Figure 10's viewed labels pair cosine similarity **0.8386** with conflict **0.1614**, and **0.3632** with **0.6368**. These reflect one minus cosine similarity, while Equation 5/Appendix C describe a transformed similarity. The page does not resolve this source inconsistency by choosing a formula silently.
- **Uncertainty in the worked case:** Figure 13 prints an uncertainty of **0.12**. That equals the confidence term alone (one minus 0.88). With the figure's conflict of 0.28 and coherence of 0.72, Equation 10 with equal weights would give about 0.23 (this page's own calculation). Both values lie below the threshold of 0.5, so the routing of this case would not change; the paper does not comment on the difference.
- **Subgroup denominator:** Figure 11 explicitly uses different units across its panels (unique patients for gender, all cases for age), while the subgroup sizes in Figure 14 add up to the 613 cases. Preserve that distinction when assessing subgroup representation; the full test cohort contains repeated cases from some patients.
- **Version and supplements:** PMLR's accessible page lists a PDF but no separate supplementary item. The retained PMLR PDF includes Appendices A–M; the earlier full-page comparison against the now-removed preprint found no scientific-content difference. The single-specialist and conflict-example ambiguities above therefore remain in the proceedings version too. The [official proceedings page](https://proceedings.mlr.press/v306/wang26cb.html) provides its download route.
