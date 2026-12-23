---
title: "Artificial intelligence in drug discovery — what it is, where we stand and the path forward"
type: source
tags: [AI, ML, drug-discovery, clinical-translation, predictive-validity, benchmarking, biological-data]
created: 2026-10-04
last_updated: 2026-12-10
status: cross-verified
sources: [bender2026drugdiscovery]
citation_key: bender2026drugdiscovery
doi: 10.1038/s41573-026-01496-2
url: https://www.nature.com/articles/s41573-026-01496-2
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "Evaluate AI in drug discovery by its contribution to clinically relevant decisions and processes, with data and validation designed around the intended use case."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-10-19
venue: Nature Reviews Drug Discovery
published_on: 2026-08-07
task: drug-discovery-methodology
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Artificial intelligence in drug discovery — what it is, where we stand and the path forward (2026)

## TL;DR

Bender and colleagues argue that advances in AI capabilities and benchmark scores have not yet established a corresponding improvement in clinically meaningful drug discovery. Their Perspective recommends starting with the decision and clinical outcome that matter, generating biologically relevant data for that purpose, and validating the whole decision-making process rather than an isolated model. Ligand binding, predictive accuracy and successful medicines are different outcomes.

## 🎓 For the newcomer

**Intuition.** A model can predict a laboratory measurement accurately while that measurement is only weakly informative about what happens in patients. Improving the predictor does not, by itself, repair that gap. The paper asks both whether the data predict the outcome of interest and whether using the prediction improves a real project decision.

**Prerequisites.** [self-supervised-learning](../concepts/self-supervised-learning.md) provides background on learning representations from data; [transfer-learning](../concepts/transfer-learning.md) introduces the problem of using learned information in another setting. These are background links, not the paper's proposed solution. The distinction between a laboratory proxy and a clinically relevant outcome is central here; see the glossary below.

**Analogy — explicitly an analogy.** In epidemiology, predicting a routinely recorded surrogate precisely is not the same as improving a decision about a patient's actual outcome. Likewise, a drug-discovery predictor needs a useful relationship between the assay and the clinical outcome, as well as a feasible action after its prediction. This analogy illustrates the paper's distinction between model validation and process validation; it is not a claim that drug discovery and epidemiological estimation are identical problems.

**Why it mattered.** The Perspective offers a framework for judging the growing range of AI applications in drug discovery without treating technical advances as proof of clinical benefit. It connects model development to experimental design, pharmacokinetics, patient selection and organizational implementation.

## Background

The paper recognizes substantial technical progress, including protein structure prediction, protein design and richer single-cell and spatial measurements. However, attributing a successful drug programme to AI is difficult: target choice, assays, chemistry, experimental models and later clinical decisions all contribute. The authors distinguish an absence of convincing evidence for clinically relevant AI impact from evidence that such impact is impossible (Introduction).

Much current small-molecule work focuses on hit discovery and optimization, where labelled data are accessible. The authors argue that improvements in clinical success, especially the first efficacy-testing phase, can matter more to the capitalized cost of a successful launch. Choices made early may affect outcomes that only become visible much later. Their organizing goal is the right drug, dosed in the right way, matched to the right patient (Table 1).

**Ligands versus drugs.** Binding to a target in an assay is insufficient for a medicine. A viable drug also needs functional activity, suitable physicochemical properties, selectivity, exposure and pharmacokinetics compatible with efficacy and safety. Box 1 and Supplementary Table 1 distinguish these requirements; ligand discovery considers only a subset, depending on the particular design exercise.

## Method

### A Perspective with illustrative calculations

This is a critical methodological Perspective, not the report of a newly trained AI architecture or a trial demonstrating AI efficacy. The `other` architecture and paradigm classifications describe that article-level scope; the reviewed applications span several model classes.

Figure 1 examines capitalized cost per successful drug launch. Its first panel changes duration, failure or cost at a development stage by **20%**; the failure-rate change is relative. The caption fixes capital costs at **11%**. The notebook uses `cost_of_capital = 1.11`, a baseline `TOTAL_TIME = 13.5`, and stage inputs matching the workbook's `Figure 1a_DD_cost_savings_in` sheet (notebook cells 2 and 5).

Reading the notebook code without executing it:

- Cell 3 works backwards through stage success probabilities, dividing the preceding work-in-progress requirement by each probability.
- Cell 6 reduces the stage's direct cost and capitalizes it over the remaining time.
- Cell 7 changes a single stage success probability as `1 - ((1 - p(TS))*0.8)`, recalculates work in progress and accumulated cost, and compares the result with the reference total. This is a reduction in failure probability, not a 20-percentage-point increase in success.
- Cell 8 changes a stage duration, recalculates elapsed and remaining time, and evaluates the reduction in capitalized cost. Its comment distinguishes this calculation from additional profits due to longer patent time.
- Cells 13–14 load biomarker-related costs and display a second comparison. These are saved publisher outputs, not results reproduced during ingest.

The notebook references CSV filenames internally. The supplied workbook contains the corresponding stage-input, stage-output and biomarker sheets. The CSV files were not separately supplied; no execution or reconstruction of the computational environment was attempted.

### Why the data and use case constrain a model

**Biological conditionality.** A response label depends on the biological system and experimental conditions: dose, timing, assay endpoint, genotype, disease endotype and other variables. A binding assay and a functional assay can answer different questions. Clinical labels also depend on endpoint definitions and incomplete characterization of patients (Table 2). The authors warn against assuming that a superficially clean label is unconditional biological truth.

**Chemical space and applicability.** Available chemical datasets are sparse, local and biased. A model evaluated on a held-out subset of available data may face substantially different chemical series in a future project. Different property predictors can also have poorly overlapping applicability domains, complicating multi-objective optimization (Figure 3).

**Prediction versus explanation.** In Supplementary Figure 2, fingerprint features associated with bitterness include sugar-ring fragments. The authors discuss dataset confounding by natural products rather than treating the selected features as a sufficient mechanism. They explicitly retain the caveat that sugars can contribute to activity and some bitter sugars bind bitter receptors; the association is not necessarily wrong in every case.

**Model versus process validation.** Figure 4 places the model between project context and experimental follow-up. A concentration chosen while generating training data may differ from exposure reached when a compound is eventually used. Even a prediction that is informative must lead to follow-up that is feasible and relevant to the clinical decision.

Box 2 separates three uses of predictions:

| Use case | Decision | Performance information emphasized by the paper |
|---|---|---|
| Selection | Prioritize desirable compounds from many candidates | Hit rate or precision in the experimentally testable subset |
| Deselection | Screen out compounds with undesirable characteristics | Recall of the undesired class |
| Quantification | Predict a value for a particular compound, such as an in vivo dose | Point-prediction error, with root mean squared error given as an example |

### Proposed development path

The authors recommend an exploratory phase that establishes which proxy assays predict clinically relevant endpoints, followed by production-scale data generation and model development for those endpoints (Figure 6a). Models should have defined applicability domains and be integrated with pharmacokinetic considerations. Clinical observations, including negative or suboptimal outcomes, should feed back into preclinical modelling (Figure 6b).

They propose human-relevant functional assays, primary cells or induced pluripotent stem-cell models, appropriate cellular diversity, co-cultures and multi-omic readouts where these fit the disease question. These are proposals and examples, not a demonstration that any one assay system generally solves clinical translation. Bayesian or causal modelling and Mendelian randomization are discussed as ways of integrating data with prior biological knowledge (Human psychology and extrinsic motivators).

Their simplified equation is:

```math
\text{Model value} = \text{Improvement in clinical success rate} \times \text{Project applicability domain}.
```

Equation 1 omits aspects such as project value, which the authors say are often unknown. It is a conceptual statement of priorities, not a calibrated universal valuation formula.

## Results

### Cost illustration: what would matter most?

Under the stated Figure 1a assumptions, reducing phase II failure has the greatest individual-stage impact. The workbook's stored values below are copied without rounding; costs and savings are in **US$ millions at time of approval**, as specified by Figure 1.

| Quantity | Stored value | Workbook locator |
|---|---|---|
| Baseline capitalized cost per successful launch | 1964.907043 | `Figure 1a_DD_cost_savings_in!J8` |
| Net saving from reducing phase II cost by 20% | 72.78987940019789 | `Figure 1a_DD_cost_savings_out!J7` |
| Net saving from reducing phase II failure by 20% | 435.16062618113824 | `Figure 1a_DD_cost_savings_out!K7` |
| Net saving from reducing phase II duration by 20% | 79.11162832632363 | `Figure 1a_DD_cost_savings_out!L7` |

These are scenario-model outputs. They do not estimate savings already achieved by AI, and the workbook's `Total` row sums the separate stage savings rather than reporting a jointly simulated change at every stage (notebook cell 9).

### Biomarker illustration and source ambiguity

The Figure 1b caption describes an estimated lower cost per successful launch when biomarkers are used to match treatment to patients, with per-trial cost held constant. The saved notebook output agrees with the direction shown in the main figure. However, the supplied workbook assigns the corresponding numbers to opposite row labels:

| Artifact and locator | Label as supplied | Value as supplied |
|---|---|---|
| Notebook, cell 13 output 1, `text/plain`, Total | Without Biomarkers | 3741.611790 |
| Notebook, cell 13 output 1, `text/plain`, Total | With Biomarkers | 2276.411701 |
| Workbook, `Figure 1b_DD_biomarker_savings!A2` / `Figure 1b_DD_biomarker_savings!J2` | Cost/launch using biomarkers, capitalized | 3741.61179 |
| Workbook, `Figure 1b_DD_biomarker_savings!A3` / `Figure 1b_DD_biomarker_savings!J3` | Cost/launch not using biomarkers, capitalized | 2276.411701 |

**[source-ambiguity]** The labels are preserved separately; this page does not silently exchange them or adjudicate which artifact should be corrected. Cell 13's code renames CSV column labels, while its already-saved output shows the labels above. The referenced CSV was not supplied and the code was not run. The main PDF Figure 1b and the decoded notebook cell 14 output 1 image both show the lower total in the biomarker group. This is an illustration based on previously reported trial data, not a randomized evaluation of an AI tool.

### Other evidence and limitations

- Figure 2 illustrates poor concordance between proxy readouts and the outcome of interest in two examples: liver-organoid cytotoxicity versus clinical liver-injury liability, and thermal shift versus enzymatic inhibition. In the first example, **lower** clinical liability index values indicate **higher** clinical liability; this direction should not be reversed.
- Figure 5 uses **hypothetical** models with approximately similar overall AUC to show how their ranking differs for selection and deselection. Its caption gives **40%** versus **20%** desired compounds when the top **10%** are selected, and **3.3%** versus **10%** undesirable compounds in the remaining **20%** after the top **80%** are deselected. These are illustrative quantities, not empirical model-performance estimates.
- Table 3 recognizes progress in synthesis, ADME prediction, molecular generation, protein structure and binder design, high-dimensional assays and clinical applications. It also separates the challenges to clinical impact in each area. Protein folding success does not itself establish better drug discovery; attribution of purported AI-designed drug successes is limited when intervening lead optimization is inadequately described.
- The proposals require experimental design, suitable data and organizational implementation. Retrospectively pooling heterogeneous assays is insufficient without considering conditions, endpoints and chemical-space coverage. Data silos, legacy systems, end-user training and incentives can slow use in practice. The authors also discuss publication and investment incentives that reward numerical or promotional success rather than useful clinical decisions.

## Figures

**[figure-extract-deferred]** Standalone figure extraction and embedding are deferred for later backfill. The inventory below describes source captions and body text, not an unperformed visual interpretation of every main-paper panel. Main Figure 1, Supplementary Table 1, both supplementary figures and both decoded notebook plots were additionally viewed through the safe route; no image is reproduced here.

Collective attribution for this no-image inventory: **Source: Bender et al. (2026), Artificial intelligence in drug discovery — what it is, where we stand and the path forward, Figures 1–6, Boxes 1–3, Tables 1–3 and Supplementary information.**

| Item | What it illustrates | Source locator |
|---|---|---|
| Figure 1 | Capitalized-cost scenarios for duration, failure and direct cost; biomarker comparison, with the artifact-label ambiguity retained above | Main PDF page 3; workbook sheets; notebook cells 5–14 |
| Figure 2 | Weak predictive relationships between example laboratory proxies and the intended biological endpoints | Main caption and Challenges posed by biological data |
| Figure 3 | Chemical-space analogy and sparse overlap across four ADME-related datasets; compatible applicability domains are needed for multi-property predictions | Main caption and Challenges posed by chemical data |
| Figure 4 | A predictive model within a project and decision-making process, including follow-up | Main caption and Model validation by itself is not sufficient |
| Figure 5 | Similar overall AUC can conceal different utility for selection and deselection | Main caption; hypothetical example |
| Figure 6 | Exploratory and production phases of relevant data generation, plus feedback from clinical observations | Main caption and Where do we go from here? |
| Boxes 1–3 | Ligands versus drugs; use-case-specific evaluation; differences between biological-sequence, chemical and physical data | Main Boxes 1–3 |
| Tables 1–3 | Clinically relevant endpoints, conditional labels and a survey of AI applications and translation challenges | Main Tables 1–3 |
| Supplementary Table 1 | Expanded ligand/drug comparison, including potency/selectivity, in vitro ADME and in vivo ADME/PK | Supplementary PDF page 2, viewed render |
| Supplementary Figure 1 | Communication gap between experimental/DMPK scientists and computational scientists about fit-for-use models | Supplementary PDF page 3, viewed render and caption |
| Supplementary Figure 2 | Sugar-ring features in a bitterness classifier and the danger of treating biased associations as sufficient explanations | Supplementary PDF page 4, viewed render and caption |

The main caption's reference to a supplementary table for Figure 1 calculations should be distinguished from the supplementary PDF's **Supplementary Table 1**, which concerns ligands versus drugs. The calculations are supplied in the separate XLSX and notebook.

## Key innovation

The article's contribution is a clinically oriented evaluation framework: judge models by their contribution to useful decisions and processes, and design the experimental data and validation around that intended use. It links failures of translation to biological conditionality, chemical-space coverage, incomplete problem specification and implementation barriers rather than assuming that a better architecture alone will resolve them.

## Lineage

`lineage: []` withholds formal per-work derivation keys for the relationships below. The cited data are inputs, and the earlier calculations and diagrams are reused illustrative components. Where the wording does not separate an idea's origin from a component being reused, the conservative empty array does not settle that ambiguity; the explicit relationships are retained:

- Figure 1a is identified as a corrected calculation of the one in the authors' reference 22, Bender and Cortés-Ciriano's 2021 Part 1 article. The earlier calculation is the explicit predecessor of this illustration; whether that correction warrants an idea-source key rather than a reused-component relationship remains a draft interpretation question.
- Figure 1b uses previously reported data from reference 27; those data are an input to the calculation.
- Figure 4's model/process illustration is based on Kearnes's earlier work (reference 64); Figure 3a is adapted from reference 66. These are acknowledged illustration/framework relationships.
- [src-alphafold2-2021](src-alphafold2-2021.md) is a discussed example of a technical capability, not a method instantiated by this Perspective.

No downstream work is asserted here: the page does not infer a later influence from the article's recommendations.

## Connections

- [src-alphafold2-2021](src-alphafold2-2021.md) — connects the paper's discussion of protein structure prediction to a primary technical paper; folding accuracy and successful drug-development decisions remain different endpoints.
- [src-ai-ready-biological-data-2026](src-ai-ready-biological-data-2026.md) — related reading on biological data for AI. This is a thematic reading link, not an attribution that Bender et al. cite that article.
- [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) — related reading on biological and clinical data integration; the present Perspective stresses the need for readouts and systems that predict the intended clinical outcome.
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) — related reading on virtual cells; the present paper discusses virtual cells as a possible longer-term connection from perturbations to phenotypes, not an established general solution.

## Common confusions

- **Ligand discovery is not drug discovery.** Target affinity is one requirement; efficacy, safety and appropriate exposure require much more (Box 1).
- **Model validation is not process validation.** A good held-out score does not establish a better real-world decision (Figure 4).
- **A predictive feature is not necessarily a mechanism.** Explanations can reflect sampling bias; the bitterness example retains its stated exceptions (Supplementary Figure 2).
- **A held-out or nominally external set is not automatically the future use case.** Applicability depends on the chemical and biological context (Figure 3).
- **More data are not automatically more useful data.** Reproducibility and scale do not replace predictive validity for the outcome of interest.
- **Limited evidence of clinical impact is not proof that AI cannot help.** The authors recognize successes and propose conditions under which translation can improve.
- **Automation is not necessarily better decision making.** Higher throughput matters when the underlying selection criterion is informative about the later human situation.

## Glossary terms

- **Predictive validity:** usefulness of a measurement or model for the outcome of interest, rather than merely its technical reproducibility.
- **Biological conditionality:** dependence of a biological response on the system, intervention and experimental or patient context.
- **Epistemic opacity:** insufficient theoretical understanding of the processes connecting experimental inputs and outputs.
- **Applicability domain:** the region of chemical, biological or project conditions for which a model has relevant supporting data and use.
- **ADME / PK:** absorption, distribution, metabolism and excretion / pharmacokinetics; these help determine exposure at the site of action.
- **Process validation:** assessment of a model as part of the workflow and decisions it is intended to improve.
- **Selection / deselection / quantification:** prioritizing desirable candidates, excluding undesirable candidates, or predicting a quantity for a particular candidate.
- **Underspecification:** an incompletely specified modelling problem that leaves a gap between benchmark improvement and practical use.
- **Technology push / science pull:** repurposing available capabilities versus beginning with the scientific question and data needed to answer it.
- **DMTA:** design–make–test–analyse, the cycle in which predictive models and experimental follow-up can be integrated.

## Quotes

> “Data are not knowledge” — Generating data for AI applications, opening sentence.

> “Model validation by itself is not sufficient” — main article section heading.

## Open Questions

- Which proxy systems demonstrably predict the clinical efficacy or safety endpoint needed for a particular project?
- How should clinical feedback and negative outcomes be shared across preclinical/clinical organizational boundaries?
- Which performance measures and follow-up experiments match the actual selection, deselection or quantification decision?
- How can multi-property models be applied when their chemical-space coverage differs?
- How can consortia generate harmonized, purpose-built datasets rather than only pool retrospectively collected data?
- **Source reconciliation pending:** why do the supplied XLSX biomarker row labels disagree with the main figure and saved notebook output? The original labels and values are retained; no correction is inferred during ingest.
