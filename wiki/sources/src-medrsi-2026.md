---
title: "MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution"
type: source
tags: [medical-agents, recursive-self-improvement, tool-use, glaucoma, echocardiography, clinical-evaluation]
created: 2026-11-23
last_updated: 2026-12-24
status: cross-verified
sources: [wu2026medrsi]
citation_key: wu2026medrsi
arxiv_id: "2609.24838"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
task: medical-diagnosis-and-ejection-fraction-prediction
venue: "arXiv preprint v1"
key_innovation: "A medical agent prioritizes errors by potential clinical consequence and admits newly invented tools into its stable toolkit after paired evaluations on subsequent cohorts."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-10
audited_by: paper-audit-v0.23.0; claude-code (claude-opus-5-5)
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 0410365b + Claude FIX-1 to FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-10
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution (2026)

## TL;DR

MedRSI turns diagnostic failures into proposals for new measurement, prediction and evidence-integration tools. It gives extra priority to medically consequential errors and requires later cohort evidence before a tool enters the stable registry. The arXiv preprint reports better performance over successive rounds on two public diagnostic benchmarks and two private imaging tasks.

**Source.** Junde Wu, Jiayuan Zhu, Minghao Hu, Fenglin Liu and Jiazhen Pan, [arXiv v1, 21 September 2026](https://arxiv.org/abs/2609.24838v1). Evidence below refers to the locally deposited v1 PDF. The authors link a [code repository](https://github.com/ImprintLab/MedRSI). The arXiv record does not list a separate scientific supplement.

## 🎓 For the newcomer

- **Intuition.** A diagnostic agent that repeatedly misreads an image can respond by acquiring a tool that measures a relevant feature. In the glaucoma experiment, a segmentation tool makes the optic cup and disc measurable, and a later tool combines those measurements into a ratio. Subsequent failures reflect what the updated agent still cannot do.
- **Prerequisites.** [Image segmentation](src-u-net-2015.md) marks where a structure is in an image. [Agent reflection](src-reflexion-2023.md) uses recorded feedback to guide a later attempt. For MedRSI, a prediction judged wrong against its reference starts a review of which capability is missing.
- **Analogy.** In diagnostic epidemiology, a measure that appears useful in the sample that prompted its selection needs evaluation in separate patients before it is added to a prediction workflow. MedRSI makes a similar discovery-to-evaluation distinction at the level of a versioned tool. This is an analogy about evidence separation. The cohort tests are evaluations within the study's data partitions.
- **Why it mattered.** The study shows how an agent could change the evidence it can collect over successive rounds while retaining a fixed reasoning model and workflow. It also measures what can happen when a discovery-stage gain is enough to make a permanent change.

## Background

Wu et al. motivate the study with medical agents that coordinate a general reasoning model and specialist clinical tools. MedAgent-Pro is their example of a manually designed clinical toolkit, with tools for segmentation, quantitative measurement and interpretation. MedRSI asks whether a system can develop such capabilities from its own diagnostic errors and keep improving as those capabilities change the evidence available to it. The authors distinguish errors by potential consequences for the clinical pathway and warn that an unstable tool can influence the records used to develop subsequent tools (§§1 and 2.3).

## Method

**What changes.** The stable agent is $`H_r=(M,P,\mathcal{T}_r^S)`$, where $`M`$ is its multimodal reasoning model, $`P`$ its execution workflow and $`\mathcal{T}_r^S`$ its stable tool registry (Eq. 1). The parameters of $`M`$ and execution rules of $`P`$ are fixed within a trajectory. The agent diagnoses an experience batch with its stable tools and saves its calls, findings and predictions. The evaluator sees the reference labels after predictions are committed. Reflection groups related high-priority errors into hypotheses about missing capabilities. A builder can write a function, compose existing tools or train a task-specific model with permitted development data. For model training the agent selects from an architecture library of U-Net, nnU-Net, ResNet-50, a three-branch fusion transformer and a CycleGAN-style translation network. Candidate packages record their code, applicable weights, calling interfaces, dependencies and version hashes (§2.1).

**What to improve.** For classification, the error indicator is $`e_i=\mathbf{1}(\hat y_i\ne y_i)`$. A task-specific clinical judge grades potential consequences on the paper's $`s_i`$ scale of 0 through 4, from negligible to critical. The judge is a separately prompted instance of GPT-4o, the model the agents use for reasoning, with the fixed rubric (§3.2). MedRSI defines $`c_i=s_i/4`$ and $`q_i=e_i(1+\lambda c_i)`$ (Eqs. 6–9). Examples with inadequate evidence for consequence grading are held out of consequence-based prioritization pending adjudication. Clinicians independently score a calibration set, adjudicate disagreements and review discrepancies between the judge and the adjudicated references. The paper names weighted κ as the summary of ordinal agreement but reports no κ value. The judge configuration is frozen. The selector takes one high-priority representative per failure cluster before giving further slots to that cluster. The default $`\lambda=2`$ adds weight to consequential failures, and $`\lambda=0`$ produces uniform error priority (§§2.2 and 3.2).

**What to retain.** A positive discovery gain puts a frozen candidate in the experimental pool. In each later eligible trial cohort the evaluator compares the same reference agent with and without the candidate available to its planner. Registration requires both mean paired performance gain $`\overline{\Delta P}(T)>\delta`$ and mean paired clinical-cost change $`\overline{\Delta C}(T)\le 0`$ (Eq. 16). Clinical cost is the mean of $`e_ic_i`$, reported per 100 cases. Performance is balanced accuracy for classification and negative normalized mean absolute error for ejection fraction. The defaults are $`K=3`$ eligible trial cohorts, a $`0.5`$-percentage-point margin for balanced accuracy and $`0.01`$ normalized error units for ejection fraction prediction. The rule is applied to the mean change across cohorts. If the stable registry changes during a candidate trial, the candidate is reevaluated against the updated registry before admission (§§2.2–2.3 and 3.2).

**Evaluation.** The public classification tasks begin with OpenHands v0.20 and use REFUGE2 fundus photographs for glaucoma and MITEA three-dimensional echocardiography for heart disease. The reported final test partitions contain 200 REFUGE2 images and 19 MITEA subjects. The private multimodal glaucoma and contrast echocardiography experiments instead start with the existing MedAgent-Pro toolkit. The default reasoning model is GPT-4o (2024-08-06). The authors separate partitions by patient, and they compute test trajectories retrospectively from frozen checkpoints. They report five seeds and patient-level bootstrap confidence intervals with 2,000 replicates. The final round is the prespecified primary comparison (§§3.1–3.3 and 3.7).

## Results

### Public diagnostic benchmarks

Selected cells from Tables 1–2. Balanced accuracy, F1 and severe error frequency are percentages. Severe errors are errors graded serious or critical among all test cases. Clinical cost is the mean consequence-weighted error per 100 test cases. The balanced accuracy intervals are the reported 95% patient-bootstrap confidence intervals.

| Task | Round | Balanced accuracy (95% CI) | F1 | Clinical cost per 100 cases | Severe errors (%) |
|---|---:|---:|---:|---:|---:|
| Glaucoma (REFUGE2) | 0 | 56.2 (53.6–58.8) | 22.6 | 12.4 | 9.8 |
| Glaucoma (REFUGE2) | 20 | 94.1 (92.8–95.4) | 83.2 | 2.5 | 1.5 |
| Heart disease (MITEA) | 0 | 56.5 (53.1–59.9) | 32.5 | 14.1 | 10.6 |
| Heart disease (MITEA) | 20 | 82.3 (79.8–84.8) | 77.3 | 4.3 | 2.8 |

The MedAgent-Pro balanced accuracies carried over in Table 1 are 90.4% and 77.8% for glaucoma and heart disease, respectively. The separate matched MedAgent-Pro reruns used for paired permutation testing attain 89.6% and 77.1%. The reported round-20 MedRSI comparisons against these reruns give $`P=0.004`$ and $`P=0.011`$, respectively (§§3.2–3.5).

Across the public tasks, a trajectory averages 118 candidate attempts, 41 candidates reaching the experimental pool and 16 registered tools. The study reports 212 accelerator hours and 1.9 billion reasoning tokens per public-task trajectory (§§3.5 and 3.10, Table 7). In the illustrated glaucoma progression, optic cup and disc segmentation registers at round 4 and vertical cup-to-disc ratio measurement at round 5 (§3.5, Table 3 and Fig. 3a). Coverage of the five prespecified expert-designed capability categories reaches 100% at round 14 (§3.6 and Fig. 3b). These categories were written from the description of the MedAgent-Pro toolkit before any generated tool was reviewed. The coverage measure asks whether a registered tool can execute each function on held-out cases.

### Private clinical tasks

| Evaluation | MedAgent-Pro / MedRSI round 0 | Study-team task-specific comparator | MedRSI round 12 |
|---|---:|---:|---:|
| Multimodal glaucoma balanced accuracy (%) (95% CI) | 79.2 (76.4–82.0) | 87.8 (85.3–90.3) | 92.1 (90.2–94.0) |
| Contrast echocardiography normalized MAE (95% CI) | 0.85 (0.78–0.92) | 0.66 (0.60–0.72) | 0.55 (0.50–0.60) |

In multimodal glaucoma, the held-out partition contains 486 eyes from 312 patients. The agent develops a network with modality masks for combining fundus images, optical coherence tomography and visual fields. The final F1 and AUC are 90.2% and 96.4% (Table 4). In contrast echocardiography, a compound tool translates noncontrast training studies into synthetic contrast studies and trains a predictor on real plus synthetic training data; the 96 held-out contrast studies form the test set (§§3.1 and 3.7). At round 12 the mean absolute error is 5.1 ejection-fraction points against the magnetic resonance reference, and 68.8% of predictions are within 5 points (Table 5).

**Source discrepancy.** Sections 3.1 and 3.7 describe training resources of 120 contrast studies and 2,716 noncontrast studies, and §3.7 reports 2,716 synthetic studies. The labels in Figure 4d instead give 318 contrast studies and 2,940 noncontrast or synthetic studies. Figure 4c calls 1,412 eyes a training set, while §3.1 describes them as the full development partition, including discovery and trial eyes. The partition descriptions above follow §§3.1 and 3.7. The conflicting figure labels leave the exact fitting and generation counts unresolved.

### Mechanism tests on the glaucoma trajectory

Table 6 compares configurations under matched budgets, partitions and seeds. Clinical cost and severe errors are assessed at round 20.

| Configuration | Round-20 balanced accuracy (%) | Clinical cost per 100 cases | Severe errors (%) | Round-30 balanced accuracy (%) |
|---|---:|---:|---:|---:|
| Generic RSI | 77.4 | 9.2 | 6.4 | 72.7 |
| Uniform failure priority | 88.7 | 6.0 | 4.0 | 88.3 |
| Immediate registration | 82.4 | 7.6 | 5.1 | 76.9 |
| Single trial cohort | 90.6 | 4.7 | 3.2 | 84.7 |
| MedRSI | 94.1 | 2.5 | 1.5 | 94.4 |

Under uniform priority, round-20 training and test balanced accuracies are 97.8% and 88.7%. For MedRSI they are 95.7% and 94.1% (§3.8). The study also documents a rim-texture candidate whose positive discovery result reverses on subsequent cohorts. In the immediate-registration trajectory its outputs feed later development, while the full procedure keeps the candidate out of the stable registry (§3.9). These are retrospective trajectory comparisons in the stated benchmark.

**Additional figure discrepancies.** Figure 5f labels the later cohort gains as −2.3, −5.4 and −3.1 points, while the figure and §3.9 report a mean of −1.2 points. Those three cohort values do not yield that mean under Eq. 16. Figure 6f labels 48 registered and 96 discarded candidates, while §3.10 describes 205 candidates reaching the experimental pool. The aggregation behind the first figure and the plotted denominator in the second remain open.

## Figures

[figure-extract-deferred] The descriptions summarize the published captions. The discrepancies above cite the relevant rendered panel labels directly. Image extraction and embedding are deferred.

Source: Wu et al. (2026), *MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution*, Figs. 1–6.

- **Figure 1.** Failure review, candidate invention, the experimental pool and subsequent cohort trials, with a separate stable tool registry.
- **Figure 2.** Public-task test trajectories, reported comparator reference lines and growth of the stable toolkit.
- **Figure 3.** Entry into the experimental pool and registration of public-task tools, with coverage of expert-designed capability categories.
- **Figure 4.** Private-task performance trajectories and development histories for the multimodal glaucoma tool and the synthetic augmentation pipeline.
- **Figure 5.** Uniform-priority and immediate-registration ablations, clinical-cost trajectories and a candidate-level example of discovery versus trial performance.
- **Figure 6.** Sensitivity to clinical weighting, trial cohort count and reasoning model, alongside glaucoma stage results, segmentation quality and trial-gain distributions.

## Key innovation

MedRSI controls two different decisions. A consequence-weighted error signal chooses which failures get development effort. A paired evaluation of a fixed candidate on later cohorts chooses which changes enter the registry and can shape the next round of learning. Their separation is central to the authors' account of why a temporary gain can be discarded before it changes the system's future evidence.

## Lineage

**No parent**: The paper credits a line of research, not single works.

**Line of research**

- Recursive self-improvement (an agent evaluates its failures, proposes changes to itself and keeps those that help): Zelikman et al. 2023, Yin et al. 2024, Zhang et al. 2025; its results also Hu et al. 2025, Zhang et al. 2025, Novikov et al. 2025.
- Agents that write new tools or reusable skills for themselves: Cai et al. 2024, Qian et al. 2023, Wang et al. 2024 (Voyager).

**Source not named**

- Clinical-cost-aware failure prioritization: no work named; motivated by how clinical practice weighs patient risk.
- Fast discovery with slow registration: no work named; motivated by the staged evaluation of new medical devices and interventions.

## Connections

- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: ResNet-50 belongs to the library of network designs from which the MedRSI agent chooses when it trains its own tools.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: U-Net is one of the network designs from which the MedRSI agent can choose when it trains its own tools. With it the agent builds a model that outlines the optic cup and disc in eye photographs.
- [src-clip-2021](src-clip-2021.md) (compares-with) CLIP: BioMedCLIP, a version of CLIP for biomedical images and texts, is one of the general models beside which MedRSI is set in recognizing glaucoma and heart disease. Its results were taken over from another paper.
- [src-llava-2023](src-llava-2023.md) (compares-with) LLaVA: LLaVA-Med, a version of LLaVA for medicine, is one of the general models for images and text beside which MedRSI is set in recognizing glaucoma and heart disease. Its results were taken over from another paper.
- [src-medagentbench-2025](src-medagentbench-2025.md) (related) MedAgentBench: Both are about medical AI agents. MedAgentBench tests how well language models act as agents in medical records, while MedRSI lets a diagnostic agent for medical images improve itself by building new tools.

## Common confusions

- **Medical agent improvement and model training.** The reasoning model's weights and the execution rules stay fixed within a trajectory. Task-specific models can be trained and their callable versions added to the stable registry.
- **Cost, accuracy and harm.** Balanced accuracy combines sensitivity and specificity. The clinical-cost score weights reference-label errors by judged potential consequence, and the judge is a model instance, not a clinician. The authors state that the effectiveness of MedRSI's two mechanisms, clinical-cost-aware failure prioritization and fast discovery with slow registration, depends on the quality of reference diagnoses, the consistency of consequence scoring and the availability of independent evaluation cohorts (§4). Actual patient outcomes would require clinical evaluation.
- **Later cohorts and clinical trials.** A tool trial is a paired comparison on subsequent eligible cohorts within the improvement protocol. The checkpoints are frozen before retrospective final test scoring.
- **Tool quality and end-to-end gain.** Dice evaluates overlap for a segmentation tool. Trial gain evaluates what changes when that tool becomes available to the diagnostic planner.

## Glossary terms

- **Stable tool registry.** Versioned set of tools the agent can use during experience collection.
- **Experimental pool.** Frozen candidate versions that show initial gain and remain under trial.
- **Balanced accuracy.** Mean sensitivity and specificity for the binary classifications here.
- **Clinical cost.** Mean consequence-weighted error, scaled to 100 cases in reporting.
- **Normalized mean absolute error (nMAE).** Mean absolute error divided by the training-set standard deviation of the endpoint.
- **Vertical cup-to-disc ratio (vCDR).** Vertical optic-cup diameter divided by vertical optic-disc diameter.
- **Modality mask.** Indicator that tells the multimodal model which examination input is available.

## Quotes

- “The parameters of $`M`$ and the execution rules of $`P`$ remain fixed throughout an improvement trajectory.” (§2.1).
- “fast discovery with slow registration” (§2.3).

## Open Questions

- How well does the clinical-consequence rubric transfer across sites and patient populations with different clinical pathways and reference-label quality?
- What is the effect of the evolving toolkit on clinician workflow and patient outcomes in prospective evaluation, as called for in §4?
- Which exact training and synthetic-image counts reconcile the partition descriptions with Figure 4?
- How should the time and compute required for later-cohort trials be budgeted when qualifying cases are scarce?
