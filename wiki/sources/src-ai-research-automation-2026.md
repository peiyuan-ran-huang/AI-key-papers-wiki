---
title: Towards end-to-end automation of AI research
type: source
tags: [LLM, agents, research-automation, peer-review, tree-search]
created: 2026-11-23
last_updated: 2026-11-23
status: draft
sources: [lu2026researchautomation]
citation_key: lu2026researchautomation
doi: "10.1038/s41586-026-10265-5"
year: 2026
venue: "Nature 651, 914–919 (2026)"
category: agent
architecture_family: other
paradigm: other
task: automated machine learning research
key_innovation: "The AI Scientist links literature-informed ideation, executable experiments, manuscript writing and automated review, with a staged tree search in the template-free version."
lineage: [lu2024aiscientist]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Towards end-to-end automation of AI research (2026)

## TL;DR

Lu and colleagues present The AI Scientist, a system that proposes machine learning studies, runs experiments and writes manuscripts for an automated reviewer. In a separate human evaluation, one of three curated AI-generated submissions scored above an ICLR workshop's average acceptance threshold. The organizers said it would likely have been accepted, and all three submissions were withdrawn after review under the study protocol.

## 🎓 For the newcomer

- **Intuition.** A language model can write convincing prose even when there is no experiment behind it. The AI Scientist connects the proposal to code it runs, the outputs it saves and a manuscript based on those outputs. In the template-free version, it tests several possible ways to implement the idea and feeds selected results into the next stage.
- **Prerequisites.** [Language models](../concepts/language-model.md) generate proposals, code and text. [Prompting](../concepts/prompting.md) gives each model a role and the inputs for its next task. [Language Agent Tree Search](src-lats-2023.md) offers a related introduction to exploring branches of possible actions.
- **Analogy (epidemiology).** Imagine developing a simulation study for an estimator. A researcher could ask an agent to build a working simulation, vary its settings, compare estimators and write tables from the logs. Reviewing the resulting article and checking whether the simulation really implements the data-generating mechanism are separate jobs. The workshop experiment illustrates that gap.
- **Why it mattered.** The study evaluated a workflow that generated complete, runnable computational studies and took selected manuscripts through a real review process. The research team's later code checks show which errors a plausible manuscript can conceal.

## Background

The Version of Record lists Chris Lu, Cong Lu, Robert Tjarko Lange and Yutaro Yamada as equal contributors, with Chris Lu listed first. The authors frame their work around linking tasks that had often been investigated separately, including hypothesis generation, literature review and experimental coding. They study machine learning because the proposed experiments can be executed on computers (p. 914 and Methods).

**Source coverage.** The draft uses the supplied publisher article and its linked Supplementary Information. References to A–D are to the Supplementary Information. That volume contains implementation prompts and example code (A), summary tables (B), the authors' case analyses (C) and generated manuscripts with reviews (D). The generated manuscripts are examples of pipeline output. Claims about their code checks and inconsistencies below come from the Nature authors' analyses.

## Method

The system proposes candidate studies within a user-defined machine learning topic. It keeps an archive of ideas, including hypotheses, experimental plans and model-assessed scores in the template-based mode. Literature searches, including via Semantic Scholar, screen for overlap with existing work. The system uses saved results, plots and journal entries during write-up (pp. 915–916 and Methods).

- **Template-based mode.** A human supplies a starting codebase that reproduces a training run. Aider modifies that code, implements the experiments in sequence, attempts fixes after execution errors and helps fill a conference LaTeX template. The evaluated templates covered low-dimensional diffusion, character-level language modelling and grokking on synthetic arithmetic tasks (Methods and A.1, B.1).
- **Template-free mode.** The agent generates initial experiment code and uses successive stages for preliminary investigation, hyperparameter tuning, research agenda execution and ablation. Search nodes contain the proposed plan, code, runtime feedback, metrics and figure feedback. New branches refine working nodes or try to repair failed ones. An LLM judge selects a promising node to carry into the next stage. Some node types support reruns with different random seeds, aggregation or targeted tests of individual components. A vision-language model critiques plots and checks whether generated captions describe them. The manuscript is generated in LaTeX from the accumulated experimental outputs (Methods and A.2).
- **Automated Reviewer.** An o4-mini model uses NeurIPS review guidelines to produce structured assessments. The final configuration samples five reviews from the same model and aggregates them into a meta-review. For the decision benchmark, the authors compared ICLR OpenReview decisions with automated assessments and used the NeurIPS consistency experiment as a human–human reference. The reviewer uses manuscript PDFs. Experimental journals remain outside this evaluation (Methods and A.3).

## Results

### Agreement with conference decisions

Selected rows from Table 1. Automated-row margins are the reported 95% bootstrapped confidence intervals. The NeurIPS human row estimates agreement between committees. The two automated rows benchmark against final ICLR decisions in different year ranges. The authors note a distribution shift between the conference pools and a possible bias from comparing original rejected submissions with accepted camera-ready papers (Methods and C.3).

| Reviewer and paper pool | Balanced accuracy | Accuracy | F1 | AUC | False positive rate | False negative rate |
|---|---:|---:|---:|---:|---:|---:|
| Human (NeurIPS) | 0.66 | 0.73 | 0.49 | 0.65 | 0.17 | 0.52 |
| Automated Reviewer, 2017–2024 | 0.69 ± 0.04 | 0.65 ± 0.10 | 0.62 ± 0.09 | 0.69 ± 0.09 | 0.45 ± 0.10 | 0.17 ± 0.08 |
| Automated Reviewer, 2025 | 0.66 ± 0.03 | 0.63 ± 0.09 | 0.67 ± 0.09 | 0.65 ± 0.10 | 0.52 ± 0.10 | 0.17 ± 0.07 |

Balanced accuracy was similar across the reported rows, with different false-positive and false-negative rates. Supplement A.3.2 reports tests of subsampled accuracy with $`P = 0.319`$ before and $`P = 0.921`$ after the cutoff. These comparisons use conference decisions as labels. Their scope is reviewer agreement.

### Generation, scaling and workshop evaluation

- **Generation yield.** For Claude Sonnet 3.5 in the template-based experiments, the diffusion, language-modelling and grokking templates produced 37 of 51, 19 of 52 and 25 of 51 compiled manuscripts, respectively (Tables B6–B8). These counts measure successful compilation.
- **Automated scores.** Figure 1b associates newer model releases with higher automated paper scores across the tested configurations. Each point summarizes six template-free papers or three template-based papers. Figure 3c explores Stage 3 plus Stage 4 budgets of 4, 8, 16 and 32 nodes with Claude Sonnet 4; automated scores increased with the tested budgets. Each budget's 30 score samples come from five ratings of each of six papers (A.2.9). The outcome in both plots is the Automated Reviewer's score.
- **Workshop.** Humans supplied the workshop theme, selected ideas and screened experimental attempts and drafts for fit, implementation and presentation. The system generated the selected papers without human editing. Three generated manuscripts were among 43 reviewed at the ICLR 2025 ICBINB workshop, which had a 70% acceptance rate. One received scores of 6, 7 and 6 (reported mean 6.33). It reported a negative result on compositional regularization for synthetic arithmetic tasks. Two submissions were below the bar. The organizers' statement and the protocol withdrawal distinguish the outcome from publication. The authors' internal assessment judged all three below the main-conference bar (pp. 916–917, A.4, C.2 and Table D9).
- **Post-review code checks.** The authors report that approximately 57% of the test set in the compositional-regularization example overlapped the training set. They also found that its penalty acted on successive input embeddings, which the manuscript described unclearly. In the label-noise example, temperature scaling existed in the implementation but was unused in the reported experiments. The authors manually obtained and reduced the pest-detection dataset for the applied submission (C.2, D.2.2 and D.2.3).

## Figures

[figure-extract-deferred] Descriptions use the published figure captions. The supplementary examples also include figures belonging to generated manuscripts. Their results remain attributed to those manuscripts.

- **Fig. 1** presents the workflow with staged search, automated paper scores across model release dates, and balanced decision accuracy before and after the reviewer model's stated knowledge cutoff.
- **Fig. 2** shows selected sections of the generated manuscript that crossed the workshop review threshold. The full generated manuscript is in D.2.1.
- **Fig. 3** shows the four search stages, an example search tree and automated scores over tested search budgets.
- **Supplementary Fig. A1** illustrates four types of write-up errors involving citations, figure display, page length and duplication. **Fig. B2** displays automated score distributions for the template-based evaluations. **Fig. C3** previews the generated dual-scale denoising manuscript, reproduced in D.1.1.

Source attribution for these figures — Lu et al. (2026), *Towards end-to-end automation of AI research*, Figs. 1–3 and Supplementary Figs. A1, B2 and C3.

## Key innovation

The system links research outputs across stages. The experimental journal and selected nodes feed later experiments and the manuscript. The template-free version can generate its own starter code and spend additional test-time compute exploring alternative implementations. The workshop evaluation tests how far selected manuscripts can go in human review. The case studies expose remaining gaps between execution, accurate reporting and scientific validation.

## Lineage

- **Builds on.** Supplement A.2 describes the template-free version as “building upon the foundational capabilities” of the template-based version of The AI Scientist. Supplement D.1 identifies the earlier work, Lu et al. (2024), reference 46, [arXiv:2408.06292](https://arxiv.org/abs/2408.06292). The template-free version replaces the fixed code scaffold and sequential experimental path with generated code and staged tree search.
- **Collective inspiration.** The Methods describe the archive as “inspired by open-endedness algorithms that maintain a diverse collection of artefacts,” citing Lehman et al. (ref. 20) and Stanley, Lehman and Soros (ref. 54) together. This lineage claim is recorded at the level of the cited body of work. Aider and Reflexion serve as implementation techniques and are discussed as such.

## Connections

- [src-reflexion-2023](src-reflexion-2023.md) (uses) — the template-free writer uses a reflection step after LaTeX generation (A.2.6). The reviewer study separately tests variants with Reflexion in Table A4.
- [src-autoresearch-2026](src-autoresearch-2026.md) (contextualizes) — the AutoResearch survey gives a broader map of AI-powered research automation.
- [src-autonomous-science-agentic-ai-2026](src-autonomous-science-agentic-ai-2026.md) (complements) — the Perspective separates proposal, execution and validation when evaluating autonomy claims in biomedical systems.

## Common confusions

- **Template-free and unconstrained.** Template-free refers to the initial experiment code. The system still receives a theme, prompts, criteria and budgets. Manuscripts still follow the venue's format.
- **Autonomous manuscript generation and autonomous study selection.** The workshop submissions were generated by the system. Human screening determined which attempts reached peer review. Treat the observed review outcome as conditional on that selection.
- **Reviewer agreement and scientific validity.** The benchmark asks whether automated decisions align with human venue decisions. Assessing implementation fidelity, data leakage and claimed experimental results calls for evidence from code and run outputs.

## Glossary terms

- **Experimental journal** — a record of attempts, results and feedback passed to later stages.
- **Agentic tree search** — branching exploration in which candidate experiment scripts are executed and selected for repair or refinement.
- **Ablation** — a targeted change used to probe the contribution of an experimental component.
- **Balanced accuracy** — mean recall across the accept and reject classes (A.3.2).
- **Meta-review** — one assessment synthesized from the sampled reviewer outputs.

## Quotes

- All AI-generated submissions were “withdrawn following the review process, regardless of the outcome.” (Methods, Ethics approval.)

## Open Questions

- How much would workshop yield change if all eligible papers went through a pre-specified selection rule? The reported review experiment evaluated three human-screened submissions.
- Could the Automated Reviewer use run-level records to flag leakage or analysis–manuscript discrepancies? A.3.2 describes access to intermediate outputs as a research direction.
- How often would the apparent benefits of larger search budgets persist under independent human assessment or experimental replication?

