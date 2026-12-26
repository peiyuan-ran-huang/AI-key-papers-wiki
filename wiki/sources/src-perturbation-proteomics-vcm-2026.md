---
title: "An operational perturbation proteomics-based virtual cell model"
type: source
tags: [virtual-cell, proteomics, neural-ODE, drug-response, transfer-learning, cancer]
created: 2026-11-08
last_updated: 2026-12-26
status: cross-verified
sources: [sun2026perturbationvcm]
citation_key: sun2026perturbationvcm
doi: "10.1038/s41586-026-11001-9"
year: 2026
venue: "Nature 658:1066–1076"
category: health-bio
architecture_family: hybrid
paradigm: supervised
key_innovation: "Jointly learn perturbation-conditioned proteomic trajectories and drug-response predictions from time-resolved protein measurements, then transfer the learned model to additional compounds and patient-derived settings."
lineage: [e2017dynamical, chen2018neuralode]
audit_scope: facts-and-teaching
audited_on: 2026-12-21
audited_by: paper-audit-v0.27.0; claude-opus-5
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest c482fa91 + Claude FIX-1 to FIX-4): codex(gpt-6.2-sol) + claude(claude-opus-5), four chunks per arm, Opus 5 route ADR 0039, report _meta/audit-reports/2026-12-21-0620-src-perturbation-proteomics-vcm-2026.md
cross_model_verified_on: 2026-12-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# An operational perturbation proteomics-based virtual cell model (2026)

## TL;DR
ProteinTalks combines a time-resolved drug-perturbation proteomics resource with a neural ordinary differential equation (ODE) model and a drug-response prediction head. It predicts protein trajectories, drug efficacy and combination synergy, with additional transfer and patient-derived evaluations. Its demonstrated scope is the reported cancer datasets and comparator implementations; the paper presents a prototype virtual cell, with important limits on biological coverage and treatment modelling (Abstract; Discussion).

Sun, R., Qian, L., Li, Y. et al., *Nature* 658, 1066–1076 (2026), [DOI](https://doi.org/10.1038/s41586-026-11001-9); [PubMed](https://pubmed.ncbi.nlm.nih.gov/42717098/). The first authors, title, DOI and year were checked against the supplied journal PDF and publisher/PubMed records on 2026-11-08.

## 🎓 For the newcomer
- **Intuition.** A baseline protein profile describes the cell before treatment. ProteinTalks learns how that profile changes over time under a specified drug perturbation, and uses the predicted trajectory together with drug features to predict response (Fig. 3a; Methods, architecture).
- **Prerequisites.** [Learned representations](../concepts/embedding-space.md) encode measured features in a form the model can propagate and decode; this need not reduce the feature dimension. [Fine-tuning](../concepts/fine-tuning.md) adapts learned weights to a downstream dataset. The paper's neural ODE describes how a latent representation changes continuously with time, while the training observations remain discrete (Methods, equations 1–6).
- **Analogy (epidemiology; analogy only).** This resembles learning a shared model of repeated biomarker measurements and a related outcome, then adapting it to another cohort. Here the perturbations, biological systems, readouts and generalization tests are those actually studied in the paper. A model-generated trajectory or an association with survival does not itself identify an individualized causal treatment effect (Methods, training and survival analysis; Discussion).
- **Why it mattered.** The contribution connects deliberate collection of temporal perturbation proteomics to a dynamics-aware learning objective and several downstream drug-discovery tests, complementing the broader virtual-cell research agenda (Introduction; Discussion).

## Background
The authors distinguish static cellular representations, perturbation endpoints and trajectory modelling from learning transferable representations directly under temporal perturbation supervision. They motivate protein measurements as a complementary layer to transcriptomics, and identify the scarcity of large time-resolved proteomic resources as a practical obstacle (Introduction). This is an implemented model and experimental resource, whereas [the virtual-cell Perspective](src-ai-virtual-cell-2024.md) proposes a broader research programme.

## Method
### Data and prediction targets
The ProteinTalks dataset (PTDS) covers **18 breast cancer cell lines**, including **16 TNBC** and **2 non-TNBC** lines, **63** profiled single drugs and **59** drug combinations. The narrative reports **16,311** perturbation proteomic DIA-MS files, **23,482** cytotoxicity measurements, more than **38 million** protein measurements and **5,585** protein groups. The main modelling time points are **0 h, 6 h, 24 h and 48 h**; repeated measurements for the same experimental condition are averaged before modelling (main text, “Perturbed breast cancer cell proteomes”; Methods, preprocessing).

A preliminary multi-time-point dataset, mtPTDS, profiles **11** time points in **3** TNBC lines, with **2,528** proteomic samples including quality-control and replicate samples; Methods distinguishes **2,354** independent samples. The Supplementary Results offer a local approximation/shared-dynamics rationale for the four-time-point design. This is an informative-constraint argument, not a demonstration that sparse observations uniquely identify every underlying biological mechanism (Methods, time-course study; SI, pp. 8–9).

Drug efficacy is an assay-derived binary label based on the stated dose–viability criteria. Combination synergy is defined relative to the Bliss reference by **ΔEmax ≥ 0.2 or Δlog2[IC50] ≥ 3**. Compound **#3** lacks measured efficacy labels and is excluded from training/evaluation; profiling **63** drugs therefore does not imply **63** labelled leave-one-drug-out folds (Methods, viability and cross-drug evaluation; SI, Table S1 legend).

### Two coupled modules
1. **Proteomic dynamics.** Baseline abundance $`P_{0h}`$ and a drug-target descriptor $`D`$ are concatenated per protein. Shared linear and pointwise convolutional layers encode them; a learned vector field evolves the latent state through a neural ODE. A decoder predicts the proteomes at the later time points. The Methods specify a fourth-order Runge–Kutta solver and MSE reconstruction loss (equations 1–6).
2. **Response head.** The baseline and predicted proteomes are combined with drug descriptors and passed through a prediction network with a sigmoid output for efficacy or synergy. SMILES-derived features comprise **881** molecular-fingerprint features and **54** physicochemical properties per drug. Drug pairs occupy predefined A–B slots; the scoring procedure does not average predictions over the reversed order (Methods, equations 7–11 and combination-library scoring; SI, SMILES generation).

The reported joint objective is

```math
\mathcal{L}=(1-\lambda)\mathcal{L}_{\mathrm{pro}}+\lambda\mathcal{L}_{\mathrm{pheno}},\qquad \lambda=0.8.
```

Here the two losses are proteome MSE and phenotype binary cross-entropy. The optional gradient-conflict reweighting described in the SI **was not used for the reported results**. Transcriptomic transfer without future omics targets uses the response loss alone (Methods, equations 12–13; SI, multi-task loss).

### Validation designs must remain separate
- **Ordinary PTDS split:** sample-level **70%/20%/10%** training/validation/test allocation, without stratification by cell line or condition. This is distinct from held-out-cell or held-out-drug evaluation (Methods, pretraining).
- **Cross-cell:** leave-one-cell-line-out evaluation across **17** evaluable lines. DU4475 has only negative labels and is excluded from held-out evaluation, while remaining eligible in other folds' development data. The held-out line is excluded from fitting and tuning (Methods, cross-cell evaluation).
- **Cross-drug:** **62** labelled single-agent folds; the test drug is excluded from training and validation (Methods, cross-drug evaluation).
- **PTNC:** frozen-model testing on **81** additional compounds across **4** familiar TNBC lines; after filtering, **2,076** dose–response measurements correspond to **173** labelled drug–cell-line combinations (Methods, independent testing). The paper calls these compounds "untrained", but its own tables list some of them among the PTDS training drugs under the same name and CAS number: docetaxel (S7 A!B2/D2; S1 B_Drugs!B18/D18) and carboplatin (S7 A!B61/D61; S1 B_Drugs!B11/D11), both among the labelled BT549 rows (S7 B!A37:C37 and B!A34:C34). The paper does not discuss this overlap, so PTNC is not purely a test on molecules the model has never seen.
- **PTPC:** few-shot transfer across **5** non-breast-cancer lines representing **4** cancer types and **708** unique compound names. The **2,307** proteomic samples include controls/replicates; Methods gives **2,021** independent proteomic samples and **983** labelled perturbation-level samples after combining time points. Outcome-stratified within-line training/validation/test allocation is **4:1:5**. These denominators refer to different units (Methods, few-shot transfer; SI, Table S8 legend). "Few-shot" is the paper's label: the pretrained model's weights are updated on these labelled PTPC samples, with the pooled splits used "for model fitting, model selection and held-out evaluation" (Methods, few-shot transfer). It is not in-context prompting with a handful of examples.

The transcriptomic foundation-model comparisons use the paper's embedding-plus-drug-feature classifier implementations and matched evaluation protocols. SI explains nearly all-negative predictions at the default threshold in several settings and near-constant outputs in PTNC. Results should be attributed to these implementations and tasks, rather than treated as universal rankings of model families (Methods, baselines; SI, Tables S5–S9 legends).

### Interpretation and patient-derived evaluations
The authors distinguish dynamical SHAP attributions for future-proteome predictions from SHAP attributions for the efficacy/synergy head. Opposite-label background sets make the explanation depend on the stated comparison context. These are model attributions; selected siRNA experiments provide additional evidence for specific candidates rather than validating every inferred protein relationship (Methods, SHAP; Fig. 4; SI, biological validation).

Transfer tests include patient-derived tumour-cell transcriptomes and PDX data. For the pan-cancer PDX evaluation, adaptation is restricted to the breast-cancer subset before what the paper calls zero-shot application to non-breast tumour types (see Common confusions). The clinical TNBC-HMU analysis uses baseline FFPE proteomes and subsequent outcomes; the PDO work ranks compounds for laboratory testing (Methods, transfer, survival and PDO sections).

## Results
### Drug-response benchmarks
Values below are copied from the supplementary summary cells. Their column headers specify **mean ± SE**, not confidence intervals; the source does not provide a 95% CI for these entries.

| Evaluation | AUPRC | AUROC | Accuracy | Locator |
|---|---|---|---|---|
| Cross-cell | 0.891±0.00498 | 0.953±0.00231 | 0.902±0.00273 | S5 A!B2:D2 |
| Cross-drug | 0.573 ± 0.027 | 0.638 ± 0.018 | 0.775 ± 0.013 | S6 A!B2:D2 |
| PTNC | 0.937 ± 0.0057 | 0.890 ± 0.0070 | 0.845 ± 0.0261 | S7 C!B2:D2 |
| PTPC | 0.406 ± 0.0154 | 0.770 ± 0.0143 | 0.857 ± 0.0051 | S9 A!B2:D2 |

The cross-drug table supports a narrower conclusion than superiority on every metric: ProteinTalks has the highest listed mean accuracy, while other listed conventional models have higher mean AUPRC or AUROC. S6's AUPRC comparisons do not establish separation at the source's stated threshold. On PTPC, the three accuracy comparisons each have **P = 0.452498** (S6 A/B; S9 B!C2, C5, C8). Metric and uncertainty discrepancies between the narrative, figure and table are retained under Open Questions.

### Biological and patient-derived tests
- **Combination validation:** the four prioritized drug-pair–cell-line tuples tested in vitro meet the paper's predefined synergy criteria. This is targeted validation of selected candidates, not an unbiased success-rate estimate for the entire screened library (main text, combination application; S10).
- **AKR1C3:** siRNA knockdown in BT20 increases docetaxel sensitivity, with **Δln[IC50] = 4.24** in the reported fitted curves (Fig. 4d; main text, protein prioritization). This supports that experiment's candidate-specific interpretation, not a causal reading of all SHAP values.
- **Transfer:** pretraining followed by transcriptomic adaptation in **30** patient-derived tumour-cell models treated with **96** compounds improves reported accuracy **0.65 → 0.71**, AUROC **0.65 → 0.74** and AUPRC **0.72 → 0.77**. S12 A supplies corresponding Std columns. A separate evaluation, which the paper calls zero-shot, applies a model already fine-tuned on drug-response labels from breast-cancer PDX transcriptomes to **140** non-breast-cancer PDX transcriptomes, without further fine-tuning; it gives AUROC **0.6755 ± 0.002741** (SE) (main text, PDX; Methods, the two transfer sections; S12 A/B).
- **Prognosis:** **501** treatment-naive TNBC specimens form the profiled clinical cohort. Fig. 5d/e shows the double-drug subgroup, with low-risk **n = 62** and high-risk **n = 59**, and log-rank **P = 0.0004** for RFS and **P = 0.002** for overall survival. Curves have 95% confidence bands; the figure does not supply a numerical hazard ratio and CI for this model-score comparison. The analysis uses cohort-median score stratification. The separate top-SHAP-protein analysis for larger regimens uses another procedure and is not the same frozen two-drug score comparison (Fig. 5; Extended Data Fig. 9; Methods, survival and top-100 validation).
- **Organoids:** predictions from a **3,000**-compound library were followed up in PDOs from **3** patients. The main text reports candidate-specific dose–response findings for CAY10603, citarinostat and THZ-1, with cisplatin as a comparator. The reported clinical pathological remissions occurred under combination therapy; the PDO findings do not demonstrate improved patient outcomes from substituting the nominated candidates (Fig. 5f–i; main text, PDO application; Methods, PDO ranking).

## Figures

- **Fig. 1:** experimental resource, dynamics model and downstream workflow (caption).
- **Fig. 2:** temporal proteomic response, pathway enrichment and resistant/sensitive patterns (caption).
- **Fig. 3:** model modules, losses and distinct benchmark/transfer designs; the inspected diagram identifies the PTNC test (labelled "Test on 81 untrained drugs" and "No fine-tuning") separately from few-shot PTPC adaptation (caption and in-figure labels, PDF pp. 5–6).
- **Fig. 4:** temporal model attributions and AKR1C3 knockdown validation (caption).
- **Fig. 5:** patient-derived transfer, clinical subgroup curves and PDO dose–response tests. The subgroup sizes and P values above are inspected in-figure labels, not values stated in the caption alone (PDF p. 9).
- **Extended Data Figs. 1–2:** PTDS and mtPTDS quality control; **3:** perturbation score and TYMS follow-up; **4:** temporal-sampling/data-size experiments; **5:** PTPC quality control; **6–7:** SHAP patterns and knockdown context; **8:** transfer evaluations; **9:** clinical quality control and larger-regimen survival curves (printed captions).
- **SI Figs. 1–4:** frozen transcriptomic-model feature integration, IHC validation, PALLD combination experiments, and replicate-level dose–response observations underlying fitted main-text curves (SI captions).

## Key innovation
The method couples temporal proteome reconstruction to a functional response objective, so the dynamics and learned representations are trained together. The accompanying perturbation dataset supplies that temporal supervision; the model is then evaluated under several distinct transfer designs. The paper's own discussion treats this as a complementary proteomics route toward virtual cells, with further biological modalities and contexts still needed (Discussion).

## Lineage

**Grew out of**

- Weinan E, 2017, A proposal on machine learning via dynamical systems (ref. 23) (`e2017dynamical`; idea; no page here). For: ProteinTalks, a virtual cell model. Kept: the idea that a model can be built as something which changes continuously in time, so that what it holds about the thing it describes is carried by that change and not by a fixed chain of computing steps. Changed: what changes in time is made the course of a cell's proteins after a drug; which proteins that drug targets is given to the model as an input, so that the course is the course for that drug; and it is fitted to protein amounts actually measured at 6 h, 24 h and 48 h, alongside the response label, drug efficacy for a single agent and synergy for a pair. “a virtual cell model that jointly learns a latent representation together with perturbation-conditioned dynamics through a neural ordinary differential equation (ODE)22,23 framework” (PDF p. 2)
- Chen, Rubanova, Bettencourt & Duvenaud, 2018, Neural ordinary differential equations (ref. 22) (`chen2018neuralode`; method; no page here). For: ProteinTalks, a virtual cell model. Kept: the neural ODE itself. The model carries a state along, its own working description of what it has been given. To arrive at that state at a later time it does not pass it through a fixed chain of steps; it learns a rule for how fast the state is changing at any moment, and a solver follows that rule forward to whichever point in time is asked for, so time runs continuously rather than in fixed stages. Changed: the rule is also given a drug-target descriptor: it carries one value at each protein position, and it can reflect zero, one or several targets. The course the state takes is therefore the course for the drug given, and the state itself becomes a set of numbers for each of 5,585 measured proteins. The rule is fitted to two things at once: how closely the predicted protein amounts match those measured at 6 h, 24 h and 48 h, and the response label, which is drug efficacy for a single agent and synergy for a pair. The paper's own words for the result: the dynamics themselves shape the learned representation. “with perturbation-conditioned dynamics through a neural ordinary differential equation (ODE)22,23 framework” (PDF p. 2)

**Line of research**

- STATE, STACK, x-Cell and CellOT: models trained on readings of gene activity in single cells after a planned intervention, named together in one sentence of the introduction as the work that carries this approach over to predicting how cells respond.
- PRESCIENT, TrajectoryNet and DeepRUOT: methods that model the path a cell takes from one state to another over time, named together in the introduction as examples of the existing work on cellular dynamics.
- Geneformer, scFoundation and UCE: foundation models that learn a general-purpose description of a cell from one snapshot of its gene activity, named together in one sentence of the introduction.
- The Connectivity Map, the L1000 platform and a proteome-wide atlas of drug mechanism of action (refs 25, 26 and 50): the large-scale screening studies named together as the precedent for giving a single drug at a standard concentration of 10 micromolar.

## Connections

- [src-geneformer-2023](src-geneformer-2023.md) (uses) Geneformer: ProteinTalks tested replacing measured protein levels at its input with information from Geneformer, whose trained settings stayed fixed. The paper reports no meaningful gain from using RNA-based inputs under the tested conditions.
- [src-uce-2026](src-uce-2026.md) (uses) UCE: ProteinTalks tested replacing measured protein levels at its input with information from UCE, whose trained settings stayed fixed. The paper reports no meaningful gain from using RNA-based inputs under the tested conditions.
- [single-cell-foundation-model](../concepts/single-cell-foundation-model.md) (contrasts-with) Single-cell foundation model: ProteinTalks uses protein measurements taken over time from perturbed cell lines, while the transcriptome-based foundation models it discusses use gene activity data.
- [transfer-learning](../concepts/transfer-learning.md) (applies) Transfer learning: The authors test whether ProteinTalks can reuse what it learns across cancer types and transfer models trained on protein measurements to gene activity data.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: ProteinTalks starts from a point in an embedding space that represents the initial protein measurements and the perturbation together.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: To assess clinical applicability, the authors fine-tuned ProteinTalks by training it further on gene activity data from patient-derived breast tumour cell models.
- [src-ai-proteomics-2026](src-ai-proteomics-2026.md) (later-work) AI proteomics: A later review that describes this work.

## Common confusions
- **Continuous-time model versus densely observed biology:** solving a learned ODE between observations does not add measured time points or demonstrate complete mechanistic identification (Methods; SI, temporal rationale).
- **Pretraining versus unlabeled-only learning:** the reported PTDS objective includes phenotype labels as well as proteome reconstruction (equation 12).
- **Generalization labels:** cross-cell, cross-drug, frozen PTNC, adapted PTPC and PDX transfer test different shifts; their sample units and metrics should remain separate (Methods).
- **The paper's "few-shot" versus the vault's [few-shot](../concepts/few-shot.md):** the vault's page centres on examples placed in a prompt, with no weight updates. PTPC "few-shot transfer" instead fine-tunes the pretrained model's weights on labelled perturbation-level samples, with about 40% of them in the training split (4:1:5 within each line). It is gradient-based adaptation on a labelled split, not in-context few-shot learning (Methods, few-shot transfer; SI, transcriptomic-encoder integration).
- **The paper's "zero-shot" versus the vault's [zero-shot](../concepts/zero-shot.md):** the vault's page means performing a task with no task-specific training examples and no fine-tuning. The paper's pan-cancer PDX "zero-shot" evaluation instead uses a model fine-tuned with the drug-response loss on the breast-cancer PDX subset; only the non-breast tumour types receive no further fine-tuning (Methods, PDX transfer; Fig. 3a). Fig. 3a also labels the PTNC benchmark a "Zero-shot test": there the model is applied without fine-tuning, but it was first trained with drug-efficacy labels on PTDS, whose cross-cell design includes all four PTNC lines (HCC1806, HS578T, BT549 and MDA-MB-468 are among the 17 evaluable breast cancer cell lines of Fig. 3b; Methods, cross-cell evaluation), and PTNC tests the same efficacy task on a different compound set (Methods, pretraining on PTDS and independent testing on PTNC). PTNC is therefore a test of a supervised model on compounds the paper calls untrained, not zero-shot in the vault's sense, and that compound set is not fully held out: some PTNC compounds are also PTDS training drugs (see the PTNC bullet under Method).
- **Attribution versus mechanism:** dynamical SHAP describes the fitted model under specified backgrounds. Specific knockdown experiments are additional evidence, not proof of every attributed regulatory edge (Methods, SHAP; Fig. 4).
- **Prognosis versus treatment benefit:** survival separation in treated observational patients and drug activity in PDO assays do not establish individualized treatment effects or the benefit of using the model in care (Methods, clinical/PDO analyses).
- **Drug pairs versus treatment sequences:** the current model uses two drug-feature slots and does not explicitly model dose-dependent or sequence-dependent treatment effects. Larger clinical regimens are handled by a separate biomarker-panel analysis (Discussion; Methods).
- **Proposed integration versus implemented system:** the Discussion says ProteinTalks “could be naturally integrated into broader agent-based architectures, such as those exemplified by CellForge”, a multi-agent framework that designs neural network architectures for predicting single-cell perturbation responses. That is a proposed future extension, not an integration carried out or evaluated here, and not a work the present model builds on (Discussion).

## Glossary terms
- **Perturbation proteomics:** protein-abundance profiling after the specified drug interventions across cell lines and times (PTDS design).
- **Neural ODE:** a learned vector field used here to propagate an encoded baseline state through time (Methods, equation 4).
- **PTNC / PTPC:** the independent evaluation on compounds the paper calls untrained (some are also PTDS training drugs) and the non-breast-cancer resource on which the pretrained model is fine-tuned (the paper's "few-shot" transfer; see Common confusions), respectively; their protocols differ (Methods).
- **Dynamical SHAP:** time-indexed attributions linking baseline protein features to predicted later protein abundances (Methods, dynamical SHAP).
- **AUPRC:** area under the precision–recall curve; the paper prioritizes it for the class-imbalanced PTPC setting (Methods, evaluation).
- **PDO / PDX:** patient-derived organoid / patient-derived xenograft, used in separate laboratory and transfer evaluations (Methods).

## Quotes
> “ProteinTalks as a prototype virtual cell model.” — Discussion, journal p. 1075 (sentence fragment).

## Open Questions
- **Source-reading scope:** the main PDF (including Reporting Summary), SI PDF and fourteen ordinary values-only spreadsheet extracts were read completely. The exact owner-approved S2/S8/S13/S14 workbooks received complete machine extraction and validation, followed by every-sheet title/schema/purpose review. This is scoped semantic reading, not individual interpretation of all matrix entries. Inspected rectangles were S2 `A_Metadata!A1:L2`, `B_Protein_Matrix!A1:H2`; S8 `A_metadata!A1:H2`, `B_drug_info!A1:L2`, `C_protein_Matrix!A1:H2`; S13 `A_Metadata!A1:H2`, `B_Protein_Matrix!A1:H2`; S14 `A_compounds!A1:N2`, `B_Protein_matrix!A1:E2`. The entire complement of those rectangles remains individually uninspected, including additional protein-header columns. Validated empty-value sheets, including the reserved image-list sheet, provide no drawing/image-reading evidence. The coverage receipt records every source/stream hash, sheet count, selection hash and unread region. No page scientific result depends on an uninspected large-table record, and no full-table calculation is claimed.
- **Source discrepancies:** S6 reports accuracy **0.775 ± 0.013**, whereas the main cross-drug narrative says **0.76**; Fig. 3d calls its variability s.d., while S9 labels the corresponding summary columns SE. The displayed table retains the table's own numbers/labels. S10 gives HCC1395 **ΔEmax = 0.32**, while the main text states **0.31**; no reconciliation is inferred. S5 also repeats metric sequences across the two MDA-MB-453 labels. These issues need later source audit rather than silent correction.
- **Annotation/interpretation limits:** S11 contains several gene-name/description mismatches, and S15 has a marked RCOR3 P value whose interval includes the null. These cells do not support repaired gene biology, a universal direction of association, or a guessed inferential procedure. The source-reading receipt retains their locators.
- **Coverage/generalization:** the authors identify throughput/depth trade-offs, omitted post-translational modifications and multi-omics, cancer/TNBC concentration, and the absence of explicit dose/sequence treatment modelling. How these affect broader contexts remains open (Discussion).
- **Clinical translation:** prospective assessment of model-guided treatment decisions, calibration and utility in new patient settings remain distinct from the reported retrospective stratification and selected laboratory validation.
- **Access and reproducibility:** the paper points to iProX, the ProteinTalks data platform and its analysis-code repository, with academic/non-commercial access wording for the data resource. This ingest does not execute the source code or reproduce its experiments (Data/Code availability).
