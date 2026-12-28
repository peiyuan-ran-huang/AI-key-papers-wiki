---
title: "A world model simulates the latent dynamics of human health (HealthFlux)"
type: source
tags: [world-model, longitudinal, multimodal, EHR, health-state, simulation]
created: 2026-10-17
last_updated: 2026-12-28
status: cross-verified
sources: [wang2026world]
citation_key: wang2026world
year: 2026
doi: "10.64898/2026.09.19.26363460"
url: "https://www.medrxiv.org/content/10.64898/2026.09.19.26363460v3"
category: health-bio
architecture_family: hybrid
paradigm: multimodal
key_innovation: "A continuous-time multimodal latent health state that evolves between observations and is revised by new evidence, with separate prediction and medication modules."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# A world model simulates the latent dynamics of human health (HealthFlux) (2026)

> **Version:** owner-selected medRxiv v3, posted 7 October 2026, read in full including Methods and Supplemental information (60 local PDF pages). This supersedes the registry's earlier v2 selection. It is a preprint, not peer-reviewed clinical evidence. Locators below use the PDF's printed pages and numbered text lines.

## TL;DR

HealthFlux maintains a latent representation of health that evolves continuously between records and changes when new observations arrive. It integrates EHR, numeric measurements and MRI, then fits separate readouts for disease risk and a prognostic Health State Index. Its retrospective predictions and medication experiments should be distinguished from calibrated clinical risk, demonstrated biological mechanisms and individual causal treatment effects.

## 🎓 For the newcomer

- **Intuition.** A patient's last measurement does not describe everything happening until the next visit. The model carries a hidden state forward through that interval, then revises it when another diagnosis, measurement or scan is observed (pp. 4, 29–31).
- **Prerequisites.** [world-model](../concepts/world-model.md), state-space-model (here in its broad latent-state sense, not the structured-SSM sense of [Mamba](src-mamba-2023.md); see Common confusions) and neural-ordinary-differential-equation. [embedding-space](../concepts/embedding-space.md) explains numerical representations and [convolution](../concepts/convolution.md) relates to the MRI encoders.
- **Analogy — explicitly an analogy.** A longitudinal epidemiologic model distinguishes an underlying process from intermittent measurements of it. HealthFlux similarly separates evolution from observation updates. Its learned state is not a directly measured physiological quantity, and simulated medication branches do not become randomized treatment comparisons merely because they start from the same state.
- **Why it mattered.** The contribution combines irregular-time multimodal observations with persistent dynamics and tests several uses of the resulting representation: disease prediction, transfer, prognostic summaries and medication-conditioned modelling. These uses have different training and evaluation designs rather than one universal zero-shot procedure.

## Background

Diagnoses, molecular assays and imaging provide incomplete observations at different times. The paper combines them into a shared state rather than treating every prediction as an isolated fixed feature vector. It studies UK Biobank and external US cohorts, while acknowledging that recorded diagnosis dates depend on care contact and lag biological onset (Discussion, pp. 22–23).

## Method

### Representation and training

The study includes **502,166** UK Biobank participants, assigned to **351,219 / 75,629 / 75,318** training/validation/test splits. The corresponding counts with at least one usable time-indexed record are **351,166 / 75,620 / 75,306**. These are distinct from endpoint-specific analysis denominators (Methods, p. 27).

Inputs comprise **4,877** dynamic event/numeric feature identities, **43** permanent-context variables and brain/body MRI. Missing numeric measurements retain masks. Context contains genetic principal components and demographics; asynchronous measurements enter at defensible recorded ages. Same-day EHR events precede pooled non-EHR observations (pp. 4, 28–30).

A neural ODE evolves a **256-dimensional** deterministic state between observations. A second, **128-dimensional** part is stochastic, that is, described by a normal distribution instead of a single value: a *prior* is computed from the evolved state before an observation is used, a *posterior* after it. In training a value is drawn from the posterior; when the model is evaluated, its mean is used (p. 30, line 586). A GRU (gated recurrent unit, a small network that decides how much of an old state to keep when new input arrives) then revises the deterministic part. The two parts, joined and normalized, form the **384-dimensional** representation. When a state is asked for at an age without an observation, the model uses the ODE and the mean of the prior, "without implying that an unobserved assay or image had been measured" (pp. 29–31, Equations 2–6; the quotation: lines 594–595).

The world-model objective predicts the identity and the timing of the next event, plus a KL penalty (Kullback–Leibler divergence, a measure of how far two distributions differ; here it keeps prior and posterior close to each other). Numeric observations update the state but are not next-event targets. Downstream incident-disease labels and HSI do not train this representation. Recorded diagnoses are, however, among the events that the model reads and learns to predict; this is why the strict experiment below had to remove them and train the model again. The EHR token-embedding table is initialized from a separately trained clinical-event model and both MRI encoder backbones from pretrained Triad weights, and all parameters are optimized jointly, the MRI encoders being "fine-tuned jointly with the world model" (p. 4, lines 65–66; p. 31, lines 607–611); this combination of convolutional encoders, continuous dynamics and recurrent updates motivates `hybrid`, while the integrated modalities motivate `multimodal` (pp. 29–32). Because the world model's own training signal is label-free next-event prediction (p. 31, lines 599, 605–606), `self-supervised` would be a defensible alternative reading of `paradigm`.

### Readouts and distinct evaluation designs

The world model is frozen before the primary disease decoder is fitted. The decoder estimates five-year scores for **1,256 diseases and death**; primary comparisons use **61,504** common held-out landmarks and endpoint-specific risk sets. Prevalent target disease is excluded. The primary fixed-window analysis treats participants without a recorded endpoint in the interval as controls and does **not** model administrative censoring or censor other outcomes at death. Its primary scores are not post-hoc calibrated (pp. 32, 43). The averages cover only diseases with at least one new case and one control among the held-out people for every compared model (p. 44, lines 982–985; the paper gives no count), and the common cohort was limited to people with at least three distinct days of clinical events (p. 36, lines 748–749).

The long-horizon experiment is different: it recursively samples events/times without real future observations and evaluates cumulative/dynamic AUROC with inverse-probability-of-censoring weights. Its ranking performance must not be described as calibrated absolute risk (p. 46). Its equal-endpoint mean AUROC "remained between 0.803 and 0.837 across annual horizons from one to twenty years", including 0.837 versus 0.576 for Delphi-2M at twenty years (p. 9, lines 153–155).

HSI is a separate supervised scalar readout trained on survival and disease burden: "a single number between 0 (death) and 1 (the health of long-term disease-free participants)" (p. 5, lines 96–97), on one scale for all participants. It is not a percentage of biological health or a clinical decision threshold (pp. 33–34).

Transfer designs also differ (pp. 34–37). "Transfer" here means a test on diseases, measurements or groups of people that were withheld from fitting the readout and, in the strict disease test, also from training the world model. The paper uses the word also for tests in outside cohorts, whose participants were not part of the original training in UK Biobank. For disease transfer, the target disease reaches the readout as a query rather than as a trained output: "a semantic readout combined the frozen latent state with a text embedding of the queried disease description" (p. 12, lines 180–181). Each disease is represented by a fixed 1,024-dimensional text embedding generated with text-embedding-3-large, projected to 128 dimensions by a basis "fitted only to identities available for decoder training" (p. 35, lines 713–716), and a bilinear decoder scores the latent state against that query (Equation 8). These semantic queries let one shared readout address identities "without a trainable output row for each target" (p. 35, lines 717–718), which is how a disease left out of readout fitting can still be scored:

- **Decoder-unseen disease:** target labels are excluded from readout fitting and the held-out fold from the projection basis, but the world model may have encountered the diagnosis (p. 35, lines 727–729).
- **Strictly unseen disease:** held-out diagnosis tokens are removed from world-model inputs, targets and output support; models are retrained by exclusion fold without transferred EHR embeddings, and the fold is also absent from semantic-decoder fitting and basis estimation, so every strict score comes from a model that used neither the target diagnosis token nor its outcome labels (p. 35, lines 730–736).
- **Unseen measurements/populations:** the exclusions apply to readout fitting. For withheld measurements the frozen world model could have encountered their values; for populations it had seen every demographic group, and the experiment did not test a world model trained without that population (pp. 36–37). For eight withheld laboratory measurements, taken together on standardized values, the predictions had a mean squared error of 0.574, against 0.679 for carrying the current value forward (p. 12, lines 200–202; Table 1b). In withheld groups the mean AUROC was 0.790 (sex), 0.787 (age) and 0.708 (body-mass index, where XGBoost reached 0.706; Table 1b), and it was lower in the oldest fifth by age and the highest quarter by body-mass index (p. 12, lines 204–205).
- **CARDIA, ARIC and WHI:** label-free test-time training updates only world-model layer-normalization parameters using unlabelled pre-landmark histories; the disease decoder remains frozen (p. 37, lines 778–780). The compared Delphi-2M and RisQ pipelines do not receive that adaptation. Median disease-level AUROCs were 0.852 in CARDIA, 0.670 in ARIC and 0.604 in WHI, each over the endpoints that could be evaluated for all compared models in that cohort, and HealthFlux+TTT achieved higher median AUROC than the evaluated Delphi-2M and RisQ pipelines in each cohort (pp. 12–13, lines 208–211).
- **All of Us:** the paper calls this evaluation zero-shot: the UK Biobank-trained models are applied without retraining or test-time adaptation (p. 37, lines 783–785); models accept different subsets of the available inputs. The available data were diagnosis history, age, sex, clinical laboratory tests, physical measurements and proteomics, so no scans (p. 37, lines 787–789). This is not zero-shot in the main sense of the vault's page [zero-shot](../concepts/zero-shot.md) (see Common confusions).

### Medication analyses: separate modules and evidence sources

Medication initiation is inferred from first self-report, with the start imputed between visits; dose, dispensing and adherence are unavailable. One module learns medication-specific residual dynamics, calibrated for selected biomarker-to-disease pathways using trial meta-analyses; this is an effect-size calibration to "effects per unit biomarker change from trial meta-analyses" (p. 38, lines 816–817), not the probability calibration that the primary disease scores lack. Another encodes drug pharmacology and shifts the frozen state, trained using biomarker and incident-disease objectives (pp. 38–40). "Following the active-comparator, new-user principle" of pharmacoepidemiology, the training of this second module also learned a shared term for starting any new medication; the term was left out of the simulations, so that simulated effects are specific to the drug rather than to medication initiation in general (p. 40, lines 879–882).

The paper calls these simulations "virtual clinical trials". The physiological RCT comparison takes its trial results from the ClinicalTrials.gov results database. It simulates the treatment and the control arm from the same states of held-out UK Biobank participants who did not use the trial drugs and met the trial's sex criterion and, where at least 300 people remained, its age range and diagnosis (pp. 40–41, lines 885–900). The disease/safety trial-effect analysis takes its outcomes from ClinicalTrials.gov and from primary trial publications. It additionally fits a **gradient-boosted model** (many small decision trees added together) using HealthFlux drug/disease representations, trial design and evidence from other training trials. Trials, not individual comparisons, define the splits. The sealed test set, a random 20% of the trials, was evaluated once, with the model refitted on all the other trials. The cross-validation estimates cover all trials, the sealed ones included, and may be slightly optimistic because the configuration was selected on part of them (p. 42, lines 928–936). Because, in the paper's words, "people who start a medication often differ in health from those who do not (confounding by indication)" (p. 15, lines 250–251), the disease-effect results are not predictions learned solely from observational records without randomized evidence.

## Results

Values below are copied from v3; precision follows the source.

| Evaluation | HealthFlux | Comparator / interpretation |
|---|---|---|
| Primary five-year mean AUROC | **0.832** | RisQ **0.805**; equal endpoint weighting |
| Primary mean AUPRC (average precision) | **0.032** | RisQ **0.021**; low absolute precision remains visible |
| Strictly unseen disease mean AUROC | **0.783** (mean AUPRC **0.017**) | Retrained exclusion-fold experiment, in which no other model was tested (Table 1b: N/A); the abstract reports a future case ranked above an unaffected person in 78% of comparisons |
| All of Us mean AUROC | **0.763 (95% CI 0.758–0.768**, from resampling outcomes, not participants) | **971** common outcomes; the paper's "zero-shot" external evaluation without retraining |
| All of Us mean AUPRC | **0.036** | Other models **0.019–0.027**, age alone **0.016** |

Sources: Table 1; pp. 7, 12–13. These are endpoint averages, not the proportion of people correctly diagnosed. In the endpoint-matched comparisons HealthFlux "achieved higher AUROC and average precision than the clinical risk scores evaluated for cardiovascular disease and all-cause death" (p. 13, lines 220–222). Clinical risk scores in Table 1a are used as ranking functions on matched endpoints with a short evaluation window; their native long-horizon probabilities are not evaluated as calibrated one-year probabilities.

The HSI analysis reports an age/sex-adjusted death hazard ratio of **1.67 (95% CI 1.61–1.73)** per **1-SD** lower HSI, with ten-year concordance increasing from **0.708** for age/sex to **0.726** with HSI, among **75,221** held-out participants. HSI itself was supervised by prognostic outcomes in training; this is held-out prognostic performance, not unsupervised discovery of an objectively measured health scale (Figure S3; pp. 33–34).

Medication results are reported at different evidence levels (pp. 15, 41–42):

- **Physiology:** **350 drug–biomarker pairs from 286 RCTs**, precision-weighted correlation **0.31 (95% CI 0.11–0.49)**. Simulated changes were smaller than reported changes, so the agreement reflects their relative ordering rather than their absolute magnitude (p. 15, lines 244–246).
- **Disease/safety outcomes:** **655 comparisons from 228 RCTs**, each of a drug with placebo or with no added drug and with at least ten events, precision-weighted correlation between predicted and observed odds ratios **0.32 (95% CI 0.23–0.41)**, using trial-held-out predictions from ten-fold trial-grouped cross-validation over all trials, which may be slightly optimistic; the sealed test set provides the unbiased estimate (p. 15, lines 254–257; p. 42, lines 925–936). This analysis incorporates evidence from other trials.
- **Sealed test:** **46 RCTs, 105 comparisons**, precision-weighted correlation **0.46 (95% CI 0.24–0.63)**. The simpler reference, meta-analytic extrapolation, reached **0.12 (−0.06 to 0.34)**; it predicts the pooled estimate for the same drug and outcome in the training trials, or no effect where there is none (p. 42, lines 936–938). The reported difference is **0.34 (95% CI 0.11–0.52)**.

The medication screen over **259 codes** generates repurposing hypotheses. Its estimates are "predictions rather than evidence that the medications prevent each individual disease" (p. 16, line 283); simulated effects are not individual causal treatment effects (Figure 4 caption), and the Table 2 candidates require evaluation in clinical studies (Table 2 note). Only three pathways of the module behind it (LDL cholesterol, systolic blood pressure and blood glucose, measured as HbA1c) were calibrated to trial evidence. The module was first trained for 81 common medications and then extended to all 259 codes: a code for one of the 81 took over the action already learned, and every code was then fitted to the later biomarkers of its own new users, without further disease targets (p. 38, lines 815–829). Codes entered the screen with as few as 10, 2 and 2 new users in the training, validation and test sets; the Table 2 candidates had at least 30 held-out new users (pp. 38–39).

**Which module gave which result.** The screen uses the first module, with an action learned for each medication. The physiological comparison with RCTs uses the second module, which describes a drug by its pharmacology, and the disease/safety comparison uses that module's drug embeddings in the separate gradient-boosted model (pp. 38–41). In this page's reading, not a statement of the paper, the agreement with trials is therefore not a direct test of the screen.

Interpretability analyses describe what the fitted model uses and "do not establish biological importance or a causal effect" (p. 49, lines 1128–1129). MRI ablation effects also scale with structure size; the spatial morphology examples contain only **3, 5 and 4** validation future cases, and the coarse grid does not support voxelwise localization (pp. 48–52).

**What the two update steps contribute.** The paper trained versions without one of the steps (p. 4, lines 80–85; Figure S1). Without the recurrent revision, when observations reached only the stochastic part (p. 32, lines 628–629), the mean five-year AUROC fell by 0.041 and the error in predicting the next event (cross-entropy, lower is better) rose from 4.66 to 5.06. Without the neural ODE, prediction after short intervals was largely unchanged, but the error in the timing of the next event after five or more years without observations rose from 875 to 1,203 days.

## Figures

[figure-extract-deferred] Raster extraction is deferred. These descriptions paraphrase printed captions and associated source prose, not visually inspected captures; no image is reproduced and no visual-coverage claim is made.

Source (all entries below): Wang et al. (2026), *A world model simulates the latent dynamics of human health*, medRxiv v3, Fig N as named in each entry (Figures 1–6 and S1–S8).

- **Figure 1:** input domains, continuous evolution/observation revision, latent representation and uses including HSI.
- **Figure 2:** disease discrimination, progression, observation blackouts, enrichment and long-range/early-warning evaluations.
- **Figure 3:** disease, measurement and population transfer, including external cohorts.
- **Figure 4:** medication physiology/trial comparisons and hypothesis-generating medication screen.
- **Figure 5:** modality attribution, feature-response relationships, cases missed by single modalities, and trajectories before a diagnosis (some examples were "selected for temporal concordance" and are "hypothesis-generating rather than causal", p. 50, lines 1173–1176).
- **Figure 6:** MRI age associations (across people of different ages, not ageing within a person, p. 50), regional model ablations and morphology comparisons.
- **S1–S2:** temporal-pathway and model-capacity ablations.
- **S3–S4:** HSI population associations and trajectories before recorded chronic disease.
- **S5:** endpoint-level rank concordance by recorded history burden; this is not a within-person history-ablation experiment.
- **S6:** early-warning endpoint selection and separate detection/PPV populations; the two parts of panel e use different query populations and cannot form one confusion matrix.
- **S7–S8:** physiological responses (S7a an internal comparison with held-out UK Biobank participants who started each of 81 drugs, S7b direction reproduction by biomarker class, S7c the sensitivity analyses under alternative trial-extraction rules) and the medication screen (S8a the predicted change in risk by disease system for the candidates of Table 2, S8b and S8c the reproducibility across seeds).

## Key innovation

The useful distinction is between **evolving a persistent state without new observations** and **revising it when evidence arrives**. Separate readouts and action modules reuse that state, while the paper tests what remains predictable under several explicit exclusions. In this page's reading, not the paper's (the abstract calls strict transfer "evidence that it has learned health itself", p. 2), the architecture does not by itself establish that its latent variables are the true biological state.

## Lineage

**No parent**: The paper credits a line of research, not single works.

**Line of research**

- Continuous-time latent-state methods, which describe change between irregular observations; named are latent ODEs (Rubanova et al., 2019), GRU-ODE-Bayes (De Brouwer et al., 2019), neural jump SDEs (Jia & Benson, 2019), continuous recurrent units (Schirmer et al., 2022) and neural continuous-discrete state space models (Ansari et al., 2023).
- Medical world models that learn patient trajectories from longitudinal records: Adam et al., 2026; EHRWorld (Mu et al., 2026); ChronoMedicalWorld (Wang et al., 2026).

**Source not named**

- the state-space architecture itself, with a neural ODE, a stochastic part with prior and posterior, and a gated recurrent update: described in the methods without a reference.

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: HealthFlux is trained with AdamW, a later version of the optimisation method Adam.
- [src-bert-2018](src-bert-2018.md) (uses) BERT: HealthFlux describes each medication to its drug encoder in several ways. One is an embedding, a list of numbers, that BiomedBERT, a version of BERT for biomedical text, makes from the name of the medication and the way it acts.
- [src-u-net-2015](src-u-net-2015.md) (uses) U-Net: HealthFlux uses the encoder design from nnU-Net, a later version of U-Net, to process brain and body MRI scans.
- [src-delphi-2m-2025](src-delphi-2m-2025.md) (compares-with) Delphi-2M: On average over diseases, HealthFlux ranked future cases better than Delphi-2M for the same diseases and groups of people. Its average lead was larger after a five-year gap without new health records than after a one-year gap.
- [src-mamba-2023](src-mamba-2023.md) (contrasts-with) Mamba: Mamba uses the term state-space model for a class of structured models designed to process long sequences efficiently. HealthFlux uses a state-space model to track a person’s hidden health between observations and update it when new evidence arrives.
- neural-ordinary-differential-equation (applies) Neural ordinary differential equation: Between two observations HealthFlux moves a person's health state forward with a neural ordinary differential equation, a learned rule for continuous change. The state can therefore be read at any age.
- state-space-model (applies) State-space model: HealthFlux is built as a state-space model: a hidden health state is carried forward in continuous time between observations and revised when new evidence arrives.
- [world-model](../concepts/world-model.md) (applies) World model: HealthFlux is a world model of human health. It represents a person’s health as a hidden state, simulates how this state develops, and corrects it whenever a new diagnosis, measurement or image arrives.
- [zero-shot](../concepts/zero-shot.md) (applies) Zero-shot learning: HealthFlux estimates the risk of diseases that were left out of its training completely, using only a written description of the disease and the health state that it has learned for the person.
- [src-rap-2023](src-rap-2023.md) (related) RAP: RAP and HealthFlux both use world models to predict what happens next. RAP uses one to reason through problems, and HealthFlux uses one to model changes in a person’s health.
- [convolution](../concepts/convolution.md) (related) Convolution: HealthFlux uses three-dimensional convolutions to turn each MRI scan into a numerical representation.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: In its transfer tests, HealthFlux scores a disease whose labels were left out of the training by combining the person's health state with a list of numbers derived from a text description of that disease. The main disease decoder uses the health state alone.

## Common confusions

- **A useful latent state versus health itself:** the abstract presents the strict-unseen-disease result as "evidence that it has learned health itself rather than the diseases it was trained on" (p. 2, lines 15–16); the Discussion's narrower reading is that "the learned state contains predictive information shared across diagnostic categories" (p. 23, lines 388–389). This page's own interpretation, not the paper's: predictive performance supports representation utility, not unique identification of biological health.
- **Temporal isolation versus causal identification:** the paper's masking tests check future-information leakage, not causal effects (p. 32).
- **AUROC versus calibrated probability:** the main comparisons test ranking, and the primary scores are uncalibrated.
- **"Transfer" here versus [transfer-learning](../concepts/transfer-learning.md):** the paper tests its readouts on withheld diseases, measurements or groups; transfer learning in general means reusing a pretrained model for a new task, which every readout on the frozen state does here.
- **Strict disease transfer versus population transfer:** in the former the world model is trained again without the held-out diagnoses, which are also kept out of the fitting of the readout; in the latter only the readout is fitted without the labels of the group, and the world model had seen that group.
- **World model versus [ehr-foundation-model](../concepts/ehr-foundation-model.md):** the paper sets its model apart from "EHR models", which "learn from sequences of clinical events"; its own state is meant to combine several kinds of data and to be kept between observations (p. 3, lines 38–41). Table 1b lists Delphi-2M and RisQ as "Deep/foundation" and HealthFlux as "World model". The two labels do not exclude each other: HealthFlux, too, learns from health records by predicting the next event (this page's remark).
- **Medication-on/off simulation versus an RCT:** branches are model outputs. The paper writes that it "emulated randomized controlled trials" (p. 15). This is not target trial emulation, which compares real people who followed different treatment strategies, for example starting a drug or not; here both arms are simulated from the states of the same people (this page's remark). The prediction of trial effects on diseases (the gradient-boosted model) additionally uses randomized evidence from other trials; the medication screen does not use that model, though for statins, blood-pressure-lowering drugs and metformin its first module was calibrated to trial meta-analyses (p. 38, lines 815–817).
- **The paper's "zero-shot" versus [zero-shot](../concepts/zero-shot.md) in this vault:** in the All of Us evaluation the label means that UK Biobank-trained models, including the disease decoder trained with labels on disease prediction, are applied to a new population without retraining or test-time adaptation (p. 37, lines 783–785). That is cross-population external validation of a model already trained on the task, not zero-shot in the vault's sense of performing a task with no task-specific training examples, the core that the [zero-shot](../concepts/zero-shot.md) page records. That page's transportability analogy (applying an already-fitted model to a new population without re-fitting it) resembles this setting, but it is marked there as an analogy, not an identity. The page also records a broader use, for data sets that a model has not seen, which is nearer to the paper's label.
- **This world model versus the LLM-as-world-model sense:** HealthFlux trains a dedicated latent-dynamics model (neural ODE evolution plus recurrent observation updates) on longitudinal health records. In [RAP](src-rap-2023.md) the "world model" is a language model prompted to predict the next reasoning state, and no dynamics model is trained. HealthFlux also differs in the role of actions: its core model takes no action as input. It predicts how health develops, and medication is added afterwards by separate modules, while RAP and some other world models predict the next state from an action (see [world-model](../concepts/world-model.md)).
- **Unseen-disease transfer versus [zero-shot](../concepts/zero-shot.md):** the paper does not call its decoder-unseen or strict experiments zero-shot; it uses the term only for All of Us. In this page's reading, not the paper's, scoring a held-out disease through a text embedding of its description, with no labelled examples of that disease in readout fitting (p. 35, lines 713–736), is closer to the vault's no-task-specific-examples core than the All of Us evaluation is; in the decoder-unseen setting, however, the world model itself may have encountered the diagnosis.
- **"State-space model" here versus in [Mamba](src-mamba-2023.md):** HealthFlux describes "one continuous-time recurrent state-space model" (p. 29, line 553): a latent state evolved by a neural ODE, with a Gaussian transition prior and an observation-conditioned posterior at each real observation (p. 30, Equations 3–4). That is the broad, probabilistic latent-state sense, although only the 128-dimensional part is stochastic and at evaluation its mean is used, so the state is reported without an uncertainty interval (this page's reading). The Mamba page uses "SSM" exclusively for structured S4-family sequence layers, whose state is deterministic with no noise term or filtering step. The HealthFlux paper does not name Mamba or structured SSMs (a whole-text search finds neither).
- **Three adaptation regimes:** the MRI encoders are fine-tuned jointly with the world model (p. 4, lines 65–66); the disease readouts are fitted on a frozen representation, the feature-based route described on [fine-tuning](../concepts/fine-tuning.md); and TTT is a label-free, partial weight update of layer-normalization parameters (p. 37, lines 778–780), so it is neither supervised fine-tuning nor the no-weight-update setting of [zero-shot](../concepts/zero-shot.md).
- **Sensitivity versus positive predictive value:** diagnosis-aligned early-warning cases and fixed-visit PPV analyses use different populations (Figure S6).

## Glossary terms

- **World model (in this paper):** "A world model represents a system through a latent state, simulates its dynamics and updates the state when new observations arrive" (p. 3, lines 42–43); here, a learned continuous-time latent-state model of recorded health data.
- **Neural ODE:** learned continuous-time state evolution between observations.
- **Observation revision:** recurrent state update when a new event or measurement is entered; in the simulation over one to twenty years the model's own sampled diagnoses are entered in the same way (p. 46, lines 1045–1049).
- **Frozen readout training:** fitting a task head while leaving the representation model unchanged.
- **Semantic disease query:** a fixed text embedding of a disease description, projected to 128 dimensions, that the transfer readout combines with the latent state, so one readout can score a disease without a trained output for it (pp. 12, 35).
- **HSI:** Health State Index, a supervised prognostic index from 0 (death) to 1 (the health of long-term disease-free participants) on one scale for everyone; higher is healthier.
- **TTT:** label-free test-time training (HealthFlux+TTT), restricted here to world-model layer-normalization parameters; the comparators and the All of Us evaluation received no test-time adaptation.
- **Strictly unseen disease:** target diagnoses excluded from both representation and decoder training under the stated protocol.

## Quotes

> “These audits tested implementation-level causal masking and did not establish causal effects of exposures or diagnoses.” — p. 32, lines 622–624.

## Open Questions

- Does updating the state improve decisions prospectively, beyond retrospective discrimination? (Discussion, p. 23, lines 402–405)
- How do censoring, health-care contact and recorded-versus-biological onset affect transportability? (pp. 23, 43–46)
- Can medication predictions be validated for individual treatment decisions despite imputed starts and absent dose/adherence information? (pp. 38–42)
- How stable are the anatomy interpretations with larger independently sampled imaging cohorts? (pp. 50–51)
- **Supplement inventory:** S1–S8 are included in the local v3 PDF and were read. On 17 October 2026 the owner confirmed that no additional separate supplementary download is needed (material is absent or integrated into the main PDF). The acquisition reminder is closed on that owner confirmation; it is not an independently successful publisher-webpage inventory.
