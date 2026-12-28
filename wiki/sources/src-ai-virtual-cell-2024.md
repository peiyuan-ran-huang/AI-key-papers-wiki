---
title: "How to build the virtual cell with artificial intelligence: Priorities and opportunities"
type: source
tags: [AI, virtual-cell, cell-biology, foundation-model, multimodal]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-10-13
audited_by: paper-audit-v0.19.1
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-13
sources: [bunne2024virtualcell]
citation_key: bunne2024virtualcell
doi: "10.1016/j.cell.2024.11.015"
year: 2024
venue: "Cell 187(25):7045–7063"
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A research agenda for an AI virtual cell built around multi-scale universal representations, reusable virtual instruments, biological evaluation, and open collaboration."
lineage: []
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# How to build the virtual cell with artificial intelligence: Priorities and opportunities (2024)

## TL;DR
This *Cell* Perspective proposes an AI virtual cell (AIVC): a learned representation of biological states across molecules, cells, and multicellular systems, together with virtual instruments for reading out properties and simulating changes. It sets design, data, evaluation, and open-science priorities; it does **not** report a trained, validated AIVC or an empirical benchmark of one (PDF pp. 1, 6–15).

## 🎓 For the newcomer
- **Intuition.** Imagine a model that can relate measurements of a molecule, a cell, and its surrounding tissue, then ask what a perturbation might change. The authors argue that this would help scientists choose experiments, provided its predictions are tested against biology (PDF pp. 6–8, 12–14).
- **Prerequisites.** [Embedding spaces](../concepts/embedding-space.md) explain the proposed universal representations; [self-supervised learning](../concepts/self-supervised-learning.md) and [attention](../concepts/attention.md) are among the possible modeling tools discussed in Box 3. The paper does not select one architecture for the whole AIVC (PDF pp. 8–11).
- **Analogy (epidemiology; analogy only).** A shared representation resembles a harmonized set of variables that lets different cohorts be compared, while a virtual instrument resembles a task-specific analysis applied to those variables. Unlike a validated causal model or a randomized trial, a simulated perturbation alone would not establish an intervention's effect; the authors call for experimental validation and uncertainty estimates (PDF pp. 7, 12–14).
- **Why it mattered.** The Perspective frames virtual-cell work as a community research program with explicit requirements for biological generalization, meaningful benchmarks, diverse data, and accessible infrastructure, rather than presenting a single finished system (PDF pp. 4, 13–15).

## Background
Earlier virtual-cell models often used explicitly specified mechanisms and fitted parameters, including differential-equation, stochastic, and agent-based approaches. The authors identify multi-scale behavior, diverse molecular processes, and nonlinear dynamics as obstacles to more comprehensive models (PDF p. 2). They argue that growing omics and imaging data, together with AI methods, create an opportunity for learned models, while Box 1 makes clear that their capabilities, consistency, interpretation, ethics, and data needs remain open challenges (PDF pp. 2, 4).

This is an agenda-setting **Perspective**, based in part on community discussions, not a paper introducing and evaluating one implemented AIVC (PDF pp. 1, 4, 14–15). Its application vignettes—cell engineering, spatial cancer biology, personalized diagnostics, and hypothesis generation—describe possible uses, not demonstrated clinical results (Box 2, PDF pp. 5–6).

## Method
The proposed design has two components, expressly offered as one possible scaffold rather than a fixed implementation (PDF pp. 7–8):

1. **Universal representations (URs).** A multimodal foundation model would map biological data into learned embeddings at molecular, cellular, and multicellular scales. The authors envision representations that integrate modalities and contexts, support comparisons across observed states, and generalize to states not seen in training (PDF pp. 7–9). Molecular inputs might include sequences and structures; cell-level inputs include molecular abundance, organization, and imaging; tissue-level inputs include spatial molecular and image data (PDF pp. 9–12).
2. **Virtual instruments (VIs).** Reusable neural-network modules would operate on those representations. A **decoder** would turn a UR into an interpretable output, such as a cell-state label or image; a **manipulator** would transform one UR into another, for example a *predicted* state after a perturbation (PDF pp. 8, 12; Fig. 2 caption). This distinction is conceptual: a predicted transition is not automatically a measured or causal intervention effect.

The authors discuss transformers, CNNs, diffusion/flow models, and graph neural networks as candidate tools matched to different modalities and inductive biases; Box 3 does **not** specify a single trained architecture, objective, or set of hyperparameters for an AIVC (PDF pp. 9–11). They propose using time-resolved and perturbation data, uncertainty-aware predictions, and iterative laboratory experiments to guide data collection and test hypotheses (PDF pp. 7, 12–13).

## Results
**No original model-performance results are reported for the proposed AIVC.** This Perspective provides a design and evaluation agenda, not a new trained model with experimental cohorts, ablation tables, or effect estimates (PDF pp. 1, 6–15). The concrete outputs are the proposed capability set—shared representation, prediction of behavior/dynamics, and in silico experimentation—and a call to assess generalization, biological utility, interpretability, and fidelity with appropriate datasets and experimental validation (PDF pp. 7, 13–14).

The authors explicitly leave major requirements unresolved: datasets should span biological diversity and temporal/spatial scales; technical noise, biological variation, and species or population biases must be addressed; and evaluation must distinguish useful extrapolation from apparent success on familiar contexts (PDF pp. 12–14). Box 1 additionally emphasizes calibrated predictions, consistency across scales/modalities, privacy, responsible use, and accessible collaboration (PDF p. 4). These are proposed standards, **not** measured achievements.

## Figures

- **Fig. 1, “Capabilities of the AIVC” (PDF p. 3).** Its caption outlines a representation across biological scales and modalities, prediction of cell-state changes, in silico experimentation, and interaction with scientists, the community, and society. These are desired capabilities, not evaluated outcomes.
- **Fig. 2, “Overview of the AIVC” (PDF p. 8).** Its caption separates molecular, cellular, and multicellular representations from decoder and manipulator VIs. It illustrates the proposed scaffold, not an implemented network diagram with reported performance.
- **Boxes 1–3 (PDF pp. 4–6, 10–11).** Box 1 lists grand challenges; Box 2 gives hypothetical application vignettes; Box 3 surveys candidate AI techniques. They are text boxes rather than additional numbered data figures or result tables.

## Key innovation
The paper's contribution is to **organize a research agenda**, not to claim the first operational virtual cell. Its UR–VI split connects a reusable multi-scale representation to task-specific readouts and hypothetical state changes; the same agenda ties model building to data generation, evaluation, experimental feedback, and open access (PDF pp. 7–8, 12–15).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- Virtual cell and whole-cell modelling (references 1 to 6: Slepchenko 2003, Johnson 2023, Marx 2023, Goldberg 2018, Georgouli 2023, Marucci 2020): the vision and the term 'virtual cell' are taken from this line.

**Led to**

- [VirTues](src-virtues-2026.md) (idea)

## Connections

- [src-ddpm-2020](src-ddpm-2020.md) (reviews) DDPM: The perspective cites DDPM when introducing diffusion models and explains how they gradually turn random noise into a structured result.
- [src-transformer-2017](src-transformer-2017.md) (reviews) Transformer: The perspective describes the Transformer as a network with several layers that take sequences of input elements, a design it says adapts to many tasks.
- [src-vit-2020](src-vit-2020.md) (reviews) ViT: The perspective describes how the Vision Transformer uses attention to process an entire image in parallel.
- [embedding-space](../concepts/embedding-space.md) (applies) Embedding space: The proposed virtual cell represents biological data as learned numerical descriptions in a continuous space. The paper calls these descriptions universal representations.
- [single-cell-foundation-model](../concepts/single-cell-foundation-model.md) (applies) Single-cell foundation model: The paper sets out a vision of a virtual cell: an AI model that simulates how molecules, cells and tissues behave. It would be put together from several connected foundation models, each representing a level of biological organisation.
- [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) (related) AI for multi-omics in cancer research: Both papers describe a digital twin, a computer copy of an individual patient that helps to choose treatment. In the virtual-cell paper it would represent the patient's cells; in the cancer paper it mirrors the biology of the patient's cancer.
- [src-transcriptformer-2026](src-transcriptformer-2026.md) (related) TranscriptFormer: Both seek a common description of cell states across species and speak of virtual instruments that work on it. This paper outlines what a whole virtual cell should achieve; TranscriptFormer is a trained model for one part, the gene activity of cells.
- [attention](../concepts/attention.md) (related) Attention: The paper explains self-attention, by which each element of an input takes up information from the others, and describes how it can model the interactions between genes.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (related) Self-supervised learning: To learn an initial representation of molecules, the perspective suggests exercises such as predicting letters hidden in a sequence.
- [src-virtues-2026](src-virtues-2026.md) (led-to) VirTues: A later paper whose core contribution grew out of this one.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (later-work) AI proteomics: A later review that describes this work.
- [src-aido-2026](src-aido-2026.md) (later-work) AI-driven digital organism: A later paper that sets itself beside this work.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (later-work) World models for biomedicine: A later paper that mentions this work.
- [src-multimodal-ai-virtual-cells-2026](src-multimodal-ai-virtual-cells-2026.md) (later-work) Multimodal AI for virtual cells: A later review that describes this work.
- [src-native-biological-lm-2026](src-native-biological-lm-2026.md) (later-work) Native biological language models: A later review that describes this work.

## Common confusions
- **A research vision versus an implemented model.** “AIVC” in this Perspective names a desired learned simulator and its capabilities. It is not the name of a model trained and validated in this paper (PDF pp. 1, 6–8, 13–15).
- **Universal representation versus virtual instrument.** A UR encodes biological state; a VI reads from or changes that representation for a task. A decoder's output and a manipulator's hypothetical next state are different operations (PDF pp. 8, 12).
- **Prediction versus causal discovery.** The authors propose using virtual perturbations to narrow mechanistic hypotheses, while acknowledging that computation alone may not reveal causal factors and recommending experimental validation (PDF pp. 7, 12, 14).
- **“Universal” versus proven transfer.** Generalization across species, modalities, and previously unseen states is an objective to evaluate, not a performance result established here (PDF pp. 7, 13–14).
- **The general AIVC versus a patient's AIVC instance (“digital twin”).** Box 2's diagnostics vignette imagines “a personalized AIVC (or a digital twin)” to “track a patient’s health and suggest suitable interventions”. It would draw on one patient's data, “such as genetic sequences, single-cell profiles from blood, and tissue pathology images, along with additional clinical information from their health records”, and periodic updates to “each patient’s AIVC instance” would enable “monitoring of evolving health conditions, prediction of upcoming adverse events, and potential therapeutic outcomes”; the box also calls it a “virtual patient model” (Box 2, PDF p. 6; the digital-twin citation is a health scoping review, ref. 139, PDF p. 19). That is a hypothetical per-patient instance of the general model, described as a possible use rather than a demonstrated result. It overlaps closely with the vault's [oncological digital twin](src-ai-multiomics-cancer-2026.md), a replica of an individual patient that integrates longitudinal multi-omics and clinical data to simulate disease trajectories and predict responses to therapy, and that is likewise instantiated by projecting one person's data into a representation learned from large cohorts. Both take clinical as well as molecular data and both aim at patient-level prediction; what distinguishes this paper's instance is the grain of its representation, “a detailed representation of each patient’s cells” within a general model of cells. Two vocabulary traps: that review uses “virtual patient” for synthetic training samples generated to augment a small cohort, the opposite of this paper's model of one real patient; and this paper also calls virtual instruments “computational twins of today’s laboratory experiments” (PDF p. 7), which mirror laboratory assays, not patients.

## Glossary terms
- **AI virtual cell (AIVC):** the envisioned learned simulator of cells and cellular systems across varying conditions, contexts, and scales (PDF pp. 2, 6–7).
- **Universal representation (UR):** a learned biological embedding proposed to relate measurements and states across modalities and scales (PDF pp. 7–9).
- **Virtual instrument (VI):** a proposed module acting on a UR; a decoder produces a readable output and a manipulator predicts a transformed UR (PDF pp. 8, 12).
- **In silico experiment:** a computational simulation of a biological question or perturbation, whose utility depends on subsequent validation (PDF pp. 7, 12–14).
- **Lab-in-the-loop:** iterative use of model predictions and laboratory measurements to improve experiments and the model (PDF pp. 7, 12).

## Quotes
- “We use the term UR to refer to an embedding produced by a multi-modal AIVC foundation model.” (PDF p. 8, “Building the AIVC”).
- “A more important question for the development of AIVCs may not be ‘how do we build them?’ but rather ‘how do we build trust in their competence and fidelity?’” (PDF p. 13, “Model evaluation”; quotation marks normalized from the print layout).

## Open Questions
- What experiments would show that one representation is consistent across molecular, cellular, and tissue scales, rather than merely useful on separate benchmarks (Box 1; PDF p. 4)?
- How should an AIVC report uncertainty and distribution shift before its simulated perturbations guide real laboratory choices (PDF pp. 12–14)?
- Which biological and population groups are underrepresented in the training data, and how should privacy and accessibility be balanced in an open collaborative program (PDF pp. 4, 13–14)?
- For epidemiology, could the proposed shared-representation/VI separation help organize heterogeneous longitudinal and multi-omics data, and what external validation would be required before making causal or clinical claims? This is an application question, not a result of the paper.
