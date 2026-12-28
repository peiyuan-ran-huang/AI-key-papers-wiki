---
title: "Medical world models: representing medical states, modelling clinical dynamics and guiding intervention policies"
type: source
tags: [world-model, clinical-simulation, multimodal, intervention, planning]
created: 2026-10-17
last_updated: 2026-12-28
status: cross-verified
sources: [liu2026medical]
citation_key: liu2026medical
year: 2026
venue: "arXiv preprint (v1)"
arxiv_id: "2606.16721"
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A capability-based roadmap connecting patient-state construction, clinical dynamics modelling and intervention decision support."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Medical world models (2026)

> **Reading basis:** arXiv v1, 15 June 2026, 28 pages including Appendix A. The arXiv title, authors and version were checked. This is a conceptual review and roadmap. The `other` architecture classification reflects its functional rather than architectural definition, which spans multiple model families; the `other` paradigm classification reflects its coverage of several learning paradigms (self-supervised, generative and reinforcement learning), together with causal estimation, without a training paradigm of its own. Neither describes a new implemented architecture.
>
> **Companion collection:** a downloaded copy of the [author-linked bibliography](https://github.com/1999kevin/awesome_medical_world_models) was received in the owner's follow-up and sits at `raw/code/awesome_medical_world_models-main/`. Its README matches this paper by title, authors and arXiv identifier. The directory name is retained; the asset manifest binds it to p140 / `liu2026medical` and records every file hash. The README records an update on 12 October 2026, after the paper version, so its later additions are a separately dated reference resource, not claims incorporated into this page. The archive contains no Git commit metadata; file hashes identify the received snapshot. The local PDF includes Appendix A. See the receipt and scope.

## TL;DR

The review organizes medical world models around constructing a patient state, simulating its dynamics and using possible futures to support decisions. It distinguishes partial components from integrated systems and compares several ways to connect them. Its central caution is that plausible forecasts or images do not establish intervention validity or clinical usefulness.

## 🎓 For the newcomer

- **Intuition.** A model may recognize disease in today's scan without being able to simulate tomorrow's scan or compare treatment options. The review separates those capabilities and asks what would connect them (§§1–2).
- **Prerequisites.** [world-model](../concepts/world-model.md), state-space-model (here in its broad latent-state sense, not the structured-SSM sense of [Mamba](src-mamba-2023.md); see Common confusions) and counterfactual-inference. [self-supervised-learning](../concepts/self-supervised-learning.md) methods "create supervision from the data themselves", for example by predicting masked events or signals, so they can learn representations without clinical labels (§3.1); a learned representation alone is not a complete simulator.
- **Analogy — epidemiology, explicitly an analogy.** Predicting a patient's future under observed care is different from estimating their future under an alternative treatment strategy. The latter needs a well-defined intervention and causal assumptions. Adding a trajectory generator does not remove confounding. Confounding by indication, where the reason for treatment also predicts the outcome, is one familiar case. That term is the analogy's, not the review's, and the review's list is broader: §7.1 says "Clinical interventions are confounded by severity, clinician judgement, access to care, institutional protocols and patient preference" (p. 17).
- **Why it mattered.** The roadmap gives researchers a way to compare work across EHRs, imaging, physiology, cellular systems and robotics by its function in a simulator. Section 2 reads it as "a map of where each study sits in the simulator loop rather than as a simple chronology", and §8 says its distinctions "make it possible to compare methods that are often discussed in separate literatures".

## Background

Clinical observations are partial, noisy and irregular measurements of a changing patient. The review's abstract transition model is $`p(s_{t+1}\mid s_t,a_t)`$ (Equation 1; Box 1), where the state contains information relevant to future change and $`a_t`$ "denotes an action, intervention, procedure, monitoring choice, exposure or control signal" (Equation 1). The action slot is therefore broader than a well-defined intervention, which is where the analogy's causal caveat applies. Section 2 calls this definition "functional rather than architectural": it "does not require one specific model family, data modality or clinical task" (§2, p. 4).

Box 1 distinguishes foundation models that provide reusable representations but may not support rollouts, generative models that synthesize plausible samples whose realism alone does not imply action-conditioned dynamics, digital twins that emphasize high-fidelity replicas of specific systems, causal models that "estimate interventions and counterfactuals, but may not provide long-horizon simulated trajectories", and model-free policies that choose actions "without necessarily exposing an inspectable model of future states". Box 1 frames these differences as differences of "functional role", and §1 reorganizes such work "according to the role each method plays in this simulator loop". In this page's reading, each category can therefore contribute to a world model without being equivalent to one.

## Method

### Construct a state useful for transitions

Section 3 organizes state construction into "four increasingly demanding requirements": self-supervised representations that work with weak labels; prediction in embedding space; semantic alignment across modalities; and structural/long-context constraints. A useful state should retain anatomy, physiology, timing, identity and treatment context needed for later transitions, rather than optimize only a static classification score.

Joint-embedding prediction targets representations instead of raw pixels or signals. Cross-modal alignment relates different observations of a patient. Structural constraints and longitudinal context aim to preserve meaningful state information. The review explicitly treats many such systems as components rather than already complete clinical world models (§3).

### Specify what future is simulated

| Future space | Object advanced | Principal limitation highlighted |
|---|---|---|
| Event trajectories | Diagnoses, visits, medications and other EHR events | Records mix disease with coding, access and care processes |
| Image trajectories | Anatomy, lesions and treatment-associated imaging changes | Visual realism does not establish clinical validity |
| Biological/mechanistic trajectories | Perturbation-induced shifts in gene expression, cell state or drug response; mechanism-constrained organoid, tissue and organ trajectories | "Longitudinal biological readouts are sparse, expensive and heterogeneous, and validation often requires experimental or physiological constraints" (§4.3) |
| Procedural trajectories | The visible scene or anatomy as it changes under a physical action, such as moving a probe, an instrument or a catheter | "Simulated actions must respect anatomy, safety margins, operator skill, device physics and workflow realities, and short-horizon scene prediction still needs to be connected to meaningful clinical outcomes" (§4.4) |

Source: §4 and Figure 4; the limitation column comes from the §4 prose. Each future space "requires a different transition mechanism and exposes different evaluation risks" (Figure 4 caption), and §7.2 adds that "Different future spaces require different standards" (p. 18). In this page's reading, not a statement the review makes, validation in one space therefore does not establish validity in another.

### Connect simulation to decisions

Section 5 moves from forecasting to planning "across three increasingly active decision interfaces: simulated outcome evidence, sequential policy optimization and embodied planning and control". Section 5.1 notes that "a risk score alone does not fully answer the intervention question": the question is often "which intervention is expected to improve the future trajectory". Section 5.2 adds that a learned simulator "can improve sample efficiency and reduce the need for unsafe exploration, but it can also amplify bias if the simulator is wrong", and offline clinical data "are confounded by physician behaviour, institutional practice and treatment-selection bias". Any policy derived from a learned world model "must therefore be constrained by uncertainty, clinical plausibility and prospective validation" (§5.2, p. 13).

### Compose the capabilities

Section 6 describes three patterns:

1. **Serial pipeline:** separately optimized modules pass states, simulated futures and scores downstream. Interfaces are inspectable, but errors can accumulate.
2. **Shared state space:** representation, simulation and decision-related predictions use a common state. The state need not be one vector. In current shared-state systems, treatments, perturbations or surgical actions are "usually modelled as observed variables, inferred tokens or supervised targets, not as candidate decisions to be rolled out, compared and optimized through counterfactual planning" (§6.2).
3. **Closed-loop simulator:** new observations update the state, candidate actions generate futures, and a planner scores them before the next real action. The review says this closed-loop form "remains closer to a target architecture than to a mature clinical reality". Current examples "come mainly from embodied and procedural settings", and even these "approximate closed-loop composition"; the broader challenge is extending the form to patient-level disease simulators (§6.3).

### Evidence required for translation

Section 7 asks whether the state contains relevant transition determinants, whether rollouts express uncertainty and diverse outcomes, and whether interventions genuinely affect predicted futures. Medical world models that support intervention planning "will therefore need target-trial emulation, causal representation learning, counterfactual validation, sensitivity analyses for treatment-selection bias and prospective or quasi-prospective testing before their intervention-conditioned rollouts can be treated as decision evidence" (§7.1, pp. 17–18). These are requirements proposed by the review. It says many current systems "do not yet show that the full perception–dynamics–planning loop remains reliable when embedded in clinical workflows", asks a clinically useful simulator to "support human oversight rather than opaque automation" (p. 18), and concludes that "larger models alone will not produce reliable clinical simulators" (§8).

Data should connect a current state, an action, elapsed time and a subsequent state, with measurement context and downstream outcomes. The review notes that many clinical datasets instead contain isolated snapshots, sparse follow-up measurements, outcome labels without intermediate disease states or longitudinal images without sufficiently detailed intervention timing, dose and treatment context. Models trained on such data "may learn associations between observations and outcomes, but lack the temporal evidence needed to learn how patient states move across disease stages and under clinical interventions". FAIR infrastructure (findable, accessible, interoperable and reusable data) determines whether state definitions, action labels, timing variables, outcome measures and missingness mechanisms can be compared across sites. The review says that these data requirements raise challenges for FAIR data and for governance, and that future studies "will therefore need privacy-preserving data pipelines, transparent cohort and action definitions, institution-level generalization tests and accountability mechanisms for cases in which simulated futures influence care" (§7.2).

## Results

The output is a conceptual taxonomy and roadmap, not a new experimental cohort or pooled performance estimate. Table 1 lists "Representative medical world-model methods and adjacent predictive simulators by clinical modality", with each method family's place in the world-model loop and representative applications; it is not a head-to-head benchmark.

The three capability streams "continue to develop independently" (Figure 2 caption), and Section 6 describes ways to combine them. A system with a strong representation or a realistic trajectory generator can still lack validated intervention comparison. The review recommends trajectory-level evaluation matched to the future space: for events the distribution and order of events, patterns of missing data and artefacts of the care process; for images anatomical consistency, lesion continuity, sensitivity to treatment and calibration against follow-up scans; for biology agreement with continuous measurements, perturbation responses, mechanistic constraints and individual baselines; for procedures safety, controllability, realism of the device and robustness when conditions change (§7.2).

**Appendix A** supplies the shared terminology: observations versus patient states; actions and policies; dynamics; rollout; objective/cost; and counterfactual trajectory. Its qualifications include that counterfactual trajectories require causal assumptions beyond ordinary forecasting, that observations are often partial, noisy and irregularly sampled, and that rollouts accumulate uncertainty and model error. This appendix is included in the local PDF and in this page's interpretation.

## Figures

[figure-extract-deferred] Raster extraction of the conceptual roadmap diagrams is deferred. Descriptions paraphrase printed captions and accompanying prose, not unseen image details. No image is reproduced.

Collective attribution: Liu et al. (2026), *Medical world models: representing medical states, modelling clinical dynamics and guiding intervention policies*, Figures 1–6, Table 1 and Boxes 1–2 (Box 2 in Appendix A).

- **Figure 1:** the common simulator problem across medical scenarios.
- **Figure 2:** "the temporal development of the three capability streams and the emergence of composite systems" (§2).
- **Figure 3:** progression toward states suited to rollout.
- **Figure 4:** event, image, biological/mechanistic and procedural future spaces.
- **Figure 5:** three ways to use simulated futures for decisions: simulated outcome evidence (risk scores together with a comparison of counterfactual outcomes), policy optimization, and embodied planning and control.
- **Figure 6:** serial, shared-state and closed-loop compositional patterns. A serial pipeline is straightforward to implement but lets errors accumulate; a shared state space improves the alignment of the interfaces; closed-loop composition optimizes the whole loop jointly, which "can reduce interface error but is hardest to train" (caption).

## Key innovation

The roadmap classifies systems by **what they can do within a clinical simulator**, including their missing interfaces. It makes the gap between predicting a plausible future and supporting an intervention decision explicit (§§2, 6–8).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- world model as a learned state and dynamics model for imagining futures: Sutton 1998, Ha 2018, Hafner 2019 (planning from pixels), Hafner 2019 (Dreamer), cited together.

**Source not named**

- the three coupled capabilities (state construction, dynamics, decision support): the division is presented as the review's own; the paper says that it carries the general view of world models over to medicine, for which it cites Sutton 1998, Ha 2018 and Hafner 2019 (two works).

## Connections

- [src-dreamer-2019](src-dreamer-2019.md) (reviews) Dreamer: The review explains MedDreamer, a model for patient records that uses latent imagination, an idea named in the title of the Dreamer paper. It learns how the state of patients develops, imagines possible courses, and trains a treatment strategy on real and imagined experience.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (contrasts-with) World models for biomedicine: Both works discuss world models that simulate what follows from different interventions. The review centres on patients and clinical decisions, though it also covers cells, organoids and tissues; World Models for Biomedicine spans molecules, cells, tissues and patients.
- [world-model](../concepts/world-model.md) (applies) World model: The review adapts the idea of a world model to medicine. It sets out how a model could represent a patient’s condition and simulate how it might change after actions such as treatment or monitoring.
- [src-llava-2023](src-llava-2023.md) (cites) LLaVA: The review names LLaVA-Med, a version of LLaVA for biomedicine, among four systems that together show how medical images, text and patient records can be brought into shared forms. It adds that these systems are not necessarily world models.
- [src-healthflux-2026](src-healthflux-2026.md) (related) HealthFlux: Both are about world models of patients. The review sets out what such a model should be able to do; HealthFlux is a trained one that simulates how health develops, also under medication.
- [src-rap-2023](src-rap-2023.md) (related) RAP: Both use the term world model for something that predicts the next state after an action. In the review it is the state of a patient, and an action may be a treatment; in RAP a prompted language model predicts the next state of its reasoning.
- counterfactual-inference (related) Counterfactual inference: The review discusses estimating how a patient might fare under a different treatment. It calls for checking such estimates before they guide care, since a model trained naively on observed treatments may learn how clinicians behaved, not how patients would have fared otherwise.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The review discusses embeddings, compact numerical descriptions of data, as a form in which the state of a patient can be held. Some methods predict missing or future content in this form, others bring images, reports and records into one shared space.
- [self-supervised-learning](../concepts/self-supervised-learning.md) (related) Self-supervised learning: The review describes self-supervised learning, in which a model learns from the data themselves without labels, as a first way to describe the state of a patient. It adds that such a description may still be too static to simulate the future.

## Common confusions

- **Observation versus state:** observations are "often partial, noisy and irregularly sampled"; the state is the model's representation used for future transitions (Appendix A).
- **Foundation-model representation versus simulator:** foundation models "provide reusable representations, but may not support rollouts" (Box 1).
- **Generative realism versus transition validity:** a plausible image may still give an incorrect future or treatment response (§4.2).
- **Treatment conditioning versus intervention:** who receives a treatment depends, among other things, on severity and the clinician's judgement, which is why §7.1 says: "Conditioning on an observed treatment is not the same as simulating an intervention."
- **Causal model versus world model:** Box 1: "Causal models estimate interventions and counterfactuals, but may not provide long-horizon simulated trajectories." §5.1 says medical world models extend counterfactual comparison of interventions "by inserting generative simulation into the decision chain".
- **Model-free policy versus world-model-based planning:** model-free policies choose actions "without necessarily exposing an inspectable model of future states" (Box 1); [DQN](src-dqn-2013.md), which the review does not cite, is a model-free example in this vault. Section 5.2 surveys clinical policy learning in general, without sorting its examples into model-free and model-based. It says policy optimization "highlights the promise and risk of medical world models", describes MedDreamer as evaluating candidate strategies "through imagined futures", and its closing sentence states a requirement scoped to world-model-derived policies: "Any policy derived from a learned world model must therefore be constrained by uncertainty, clinical plausibility and prospective validation".
- **Shared state versus closed-loop planning:** shared-state systems usually model actions as observed variables or supervised targets, not as candidate decisions to compare (§6.2).
- **Procedural success versus longitudinal clinical validity:** local procedural loops are "more tractable than longitudinal disease simulation, where actions are higher-level clinical interventions, effects may be delayed, outcomes are partly unobserved and trajectories are confounded by care practice" (§6.3).
- **Shared state space versus structured state-space models:** the review's shared state space is a common "patient, cellular or procedural state space" that the functions "read from, update or branch from"; the shared object "is not always a single latent vector" (§6.2). [Mamba](src-mamba-2023.md) uses "SSM" only for structured state-space sequence models of the S4 class.
- **Digital twin versus world model:** Box 1: "Digital twins emphasize high-fidelity replicas of specific systems, whereas world models can be learned, latent and task-oriented." The patient digital twins described on [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) and [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) are a related but separately defined idea. Section 2 nonetheless names some digital twins as systems whose state is explicit: "The state may be explicit, as in mechanistic simulators and some digital twins, or latent".
- **Joint-embedding prediction versus pixel reconstruction:** here "joint-embedding prediction" means the joint-embedding predictive architectures of §3.2; this review does not address how they relate to the joint-embedding/self-distillation methods that the [self-supervised-learning](../concepts/self-supervised-learning.md) page mentions; the [I-JEPA](src-ijepa-2023.md) page, on a paper that the review cites (reference 71), describes how the two kinds differ. In §3.2 a context encoder "predicts the embedding of masked, future or semantically related content" instead of reconstructing raw pixels or signals; masked-pixel reconstruction as in [MAE](src-mae-2021.md), which the review does not cite, is a different self-supervised route.

## Glossary terms

- **Transition-ready state:** a state that should "preserve information needed to advance the patient through time and to evaluate how interventions or procedural actions may alter that trajectory" (§3), not only for static prediction (Appendix A).
- **Rollout:** repeated simulated transitions, accumulating uncertainty and model error.
- **Policy, intervention or action:** a decision variable or concrete input that can alter future states; in medicine, for example, treatment policies, doses, procedures, monitoring decisions, molecular perturbations, robotic commands or the choice to withhold treatment (Appendix A). Box 1 and §5.2 also use "policy" in its reinforcement-learning sense, a rule that chooses actions.
- **Objective/cost:** criterion used to train predictions or compare futures.
- **Counterfactual trajectory:** future under an alternative action path, requiring causal assumptions.
- **FAIR:** findable, accessible, interoperable and reusable data infrastructure.

## Quotes

> “Conditioning on an observed treatment is not the same as simulating an intervention.” — §7.1, p. 17.

## Open Questions

- Which omitted patient or care-process variables materially change rollout validity? (§7.1)
- How can long-horizon uncertainty remain calibrated while retaining rare consequential outcomes? (§7.1)
- Which intervention-sensitive benchmarks can distinguish causal validity from plausible association? (§§7–8)
- What evidence is needed to move patient-level closed-loop simulation beyond a target architecture? (§6.3)
