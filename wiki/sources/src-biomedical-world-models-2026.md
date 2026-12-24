---
title: "World models for biomedicine"
type: source
tags: [world-model, biomedical, simulation, causal-inference, multimodal, experimental-design]
created: 2026-10-17
last_updated: 2026-12-24
status: cross-verified
sources: [noori2026worldmodels]
citation_key: noori2026worldmodels
doi: "10.1016/j.cell.2026.08.032"
url: "https://www.sciencedirect.com/science/article/pii/S0092867426010056"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
task: action-conditioned-biomedical-simulation
venue: "Cell 189(19), 5845–5869 (Perspective)"
key_innovation: "Adapts the reinforcement-learning, capability-based definition of a world model to biomedicine (action-conditioned, repeatable state transitions) and connects its data, training and evaluation requirements to causal identification."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-31
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship): codex(gpt-6.1-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-10-31-1419-src-biomedical-world-models-2026-r5.md
cross_model_verified_on: 2026-10-31
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# World models for biomedicine (2026)

## TL;DR

Noori and colleagues propose a framework for models that represent a biological system, predict its evolution under specified actions, and continue simulation from their own predicted states. The defining capability is to generate distributions over how a system's state may evolve under alternative actions and to continue simulation from predicted states, so that branching intervention trajectories can be compared; whether those predictions describe real intervention effects depends on the data and causal assumptions, not simply the model architecture. This is a Perspective and research agenda, not a newly trained model with a benchmark victory.

## 🎓 For the newcomer

- **Intuition.** A risk score answers a narrow question about a patient. A world model aims to describe how a sufficiently rich patient state could evolve after a treatment, then use that predicted state to explore another treatment. The same idea extends to cells and embryos. Repeated simulation opens possibilities for planning, but a plausible simulated future is not automatically a valid counterfactual.
- **Prerequisites.** [embedding-space](../concepts/embedding-space.md) for learned state representations; [fine-tuning](../concepts/fine-tuning.md) as one route for adapting pretrained representations to dynamics prediction; the paper's other example keeps pretrained embeddings frozen as state representations (p. 5854). These explain possible components, not requirements that every world model must use an encoder or a pretrained neural network.
- **Analogy — an analogy, not an equivalence.** Imagine a longitudinal treatment study in which a simulator branches the same initial patient history into alternative treatment sequences. This resembles the research question behind comparing dynamic treatment strategies. Unlike randomized assignment in a real study, branching inside a model creates no new causal evidence: an observational simulator can reproduce confounding and healthcare recording practices.
- **Why it mattered.** The paper gives a common set of questions for virtual-cell, virtual-embryo and virtual-patient efforts: what constitutes state, what actions can be specified, what evidence connects successive states, and how should simulations be tested? Its proposed contribution is a framework for future development: the authors state that biomedical world models "would not remove the need for experiments, but they could help human scientists and AI systems ... accelerate discovery" (p. 5846).

## Background

The accessible space of biological interventions is limited relative to combinations of targets, doses, timing and contexts. The authors therefore ask whether simulations could help select which experiments to perform. They distinguish three recurring data problems: incomplete observations of biological state, measurements that destroy the system being measured, and broad observational coverage paired with narrow interventional coverage (Introduction, pp. 5845–5847).

**Source and metadata.** This page uses the owner-supplied Cell PDF, pp. 5845–5869, read in full through the annotation-stripped extract, including Boxes 1–2 and the reference list. The PDF title, authors and DOI agree with the publisher's indexed record and PubMed record [42753693](https://pubmed.ncbi.nlm.nih.gov/42753693/), checked 2026-10-17. The local source is the main PDF. On 17 October 2026 the owner confirmed that no additional separate supplementary download is needed: supplementary material is absent or integrated into the main PDF. This closes the acquisition reminder on owner confirmation; direct publisher-webpage access had returned 403 and is not claimed as an independent inventory check.

**Classification.** `health-bio` reflects the stated biomedical scope. `architecture_family: other` and `paradigm: other` describe an architecture-spanning Perspective rather than a specific transformer, diffusion model or training paradigm.

## Method

### A functional definition: state, action and repeatable transition

The paper distinguishes biological state $`x_t`$, observations $`o_t`$, and model state $`s_t`$. Biological state is "generally only partially observed" (p. 5847), so observations only partly reveal the system. Model state is the information carried forward for prediction: it may be a history, tokens, mechanistic variables, learned latent variables, or a combination. An encoder and decoder are possible implementations, not definitional requirements (pp. 5847–5848).

The requirement is **predictive sufficiency**: retain information in the available history relevant to future outcomes under possible actions, including uncertainty about unresolved biology. Reconstructing every unobserved feature of the true biological state is not required. An embedding "useful for retrieval, generation, or zero-shot transfer may discard distinctions that matter under intervention" (p. 5858).

An **action** is the externally specifiable model input; an **intervention** is the corresponding manipulation of the real biological system. The action representation may encode identity, dose, timing, duration, route, exposure schedule and combinations (pp. 5847–5848). Box 2 adds: "Rather than assigning every intervention a categorical identifier, the model should encode properties that describe its biological effects", such as chemical structure, molecular targets, dose and mechanism of action for compounds, or target sequence or structure, perturbation type and direction of effect for genetic perturbations, so that the model can share information across related interventions and represent new perturbations or combinations not seen in training (p. 5854). The main text adds: "While learned structure can support extrapolation beyond directly measured interventions, it does not by itself identify their causal effects" (p. 5855). Biological context belongs to the current state. An action can also be implemented by an explicit user-controlled change to designated state variables, such as setting a germline genotype before simulating development (p. 5848).

Figure 1A expresses a stochastic transition as $`s_{t+\Delta}\sim T_\theta(\cdot\mid s_t,a_t,\Delta)`$. Predicted states must be usable as inputs to subsequent transitions, allowing branching rollouts under alternative actions. This functional capability does not establish causal identification: confounded actions, unresolved unit-level correspondences and unsupported state–action combinations remain separate problems.

### What the available data do and do not establish

| Setting | Available information | Important limitation |
|---|---|---|
| Cells | Perturbation screens measure population responses to assigned perturbations. | Destructive readouts do not track the same cell before and after intervention; coverage of contexts and molecular state remains narrow. Virtual cells "are often outperformed by simple linear baselines, especially for predictions about cellular contexts not well-represented in the training data" (p. 5849). |
| Embryos | Developmental atlases, spatial measurements, lineage tracing and live imaging capture complementary aspects of development. | In the absence of large-scale perturbation screens in embryos, accurately reproducing normal embryogenesis does not establish that a model can predict the consequences of developmental interventions, since "these datasets may not satisfy the necessary causal assumptions"; inferred correspondences depend on assumptions, and lineage relationships alone generally do not reveal the complete molecular trajectory. Virtual embryos "as of yet usually only support actions implicitly", for example by manipulating the initial state (pp. 5850–5851). |
| Patients | EHRs link medical events over time within individuals. | Treatment choices are confounded, observations are partial, and coding, access to care and clinical workflows influence what is recorded. |

The paper states that "virtual cell, virtual embryo, and virtual patient approaches are aspirational world models, and we use them as case studies" (p. 5846). The paper focuses on learned world models, noting that "many world models may incorporate both learned and prespecified attributes", and presents the three systems "as representative case studies rather than an exhaustive survey" (p. 5849). The rows are those case studies and their limitations, not claims that existing models in a category already meet its definition (pp. 5849–5851). When individual cell trajectories are not identified, a population distribution can itself be the modeled state, without asserting that a particular predicted cell is the future of a particular input cell (p. 5855).

### Data generation and training agenda

The proposed data strategy combines broad observational datasets with controlled longitudinal experiments. Non-destructive measurements and temporal bridge measurements could link trajectories to richer destructive assays, although the longitudinal methods described "cannot yet achieve the throughput or molecular depth of destructive profiling methods". Organoid and related model systems are proposed as a way to generate human-relevant trajectories under controlled interventions, addressing a limitation Figure 3C records for current data, that current experimental models "incompletely recapitulate human biology"; self-driving laboratories could choose informative experiments and update models from their outcomes. Failures, null results, toxic conditions and protocol deviations should also be retained, rather than recording only successful experiments (pp. 5851–5855).

For patients, the authors propose supplementing observational health records with both richer molecular measurements, for which large-scale biobanks link health records to molecular data, and prospective and interventional data generated within learning health systems: electronic health record-embedded pragmatic trials and registry-based randomized trials, adaptive platform trials, and sequential multiple-assignment randomized trials. Randomized trials add causal evidence but "are constrained by feasible populations, interventions, and follow-up windows". Where randomization is not feasible, target trial emulation can support real-world evidence; although some examples of high-throughput trial emulation exist, they "remain challenging to scale and vulnerable to unmeasured confounding, data errors, informative observation, and violations of positivity". Moreover, such studies "typically estimate population-level treatment effects rather than generating individual-level trajectories of patient state, intervention, and response". Synthetic data from mechanistic simulators, statistical models or learned generative models "could complement experimentally observed trajectories", although they "inherit the assumptions and biases of the data generating process" (p. 5853).

Training choices include pretrained state encoders, multimodal integration, structured representations of actions, and stochastic transition models. Jointly observed modalities or other linking information are necessary to establish cross-modal correspondences; a flexible generative architecture alone does not supply those links. The paper notes that "Causal interpretation requires assumptions such as no unmeasured confounding and positivity, which we know are unlikely to hold in many biomedical contexts". Observational data can still provide "a kind of inductive bias over plausible intervention-conditioned dynamics", with controlled experiments supplying causal supervision, but this strategy "is useful only insofar as observational and interventional dynamics share transferable structure, which is difficult to verify, and without direct experimental support, predicted intervention effects remain generalizations that are possibly non-identified" (pp. 5854–5855).

Dynamics may be represented implicitly by a sequence history or explicitly in a latent state. Models should preserve distinct possible futures rather than average them into a single outcome. Interacting cells may require contextual updates, and development may require representing division, death and migration rather than only updating attributes of a fixed set of units. Long rollouts can accumulate error; coherent prediction across temporal horizons and biological scales remains an open problem (pp. 5855–5856; Box 2).

### Evaluation beyond next-step accuracy

- **Generalization:** hold out states, actions, state–action combinations, time horizons and intervention sequences. Randomly partitioning cells, measurements or visits can place closely related samples from the same donor, lineage, patient or trajectory on both sides of the split, leaking test information into training and inflating model performance; biologically meaningful and deployment-relevant splits are needed (pp. 5856–5857).
- **Metrics and baselines:** combine relevant summary statistics with distributional distances, perturbation specificity and uncertainty calibration. Compare with simple controls, pooled responses, linear/additive models and interpolation, and ablate initial-state or intervention information. Perturbation models "are often compared against control, average, additive, and linear baselines and frequently fail to exceed them". The metrics described were developed for transcriptional readouts; embryonic and patient world models "will require separate classes of performance metrics" (pp. 5857–5858).
- **Predictive sufficiency:** compare matched future predictors using the frozen model state alone versus that state plus observed history. Improvement from adding history indicates that the state discarded useful predictive information (p. 5858).
- **Biomedical challenge tests:** query the model against established facts about how a system responds to an action, such as a knockout eliminating a cell type or a treatment acting in one patient subpopulation; the authors also intend the category to cover standard target trial emulation studies "for population-level evaluation of counterfactuals from patient world models". "None of these tests can establish correct counterfactual trajectories, but they are important validations" (p. 5858).
- **Long horizons and consistency:** test free-running rollouts for error accumulation, distributional drift, loss of diversity and biological constraint violations. Temporal compositionality asks whether a direct transition agrees with a composition of shorter transitions; the paper illustrates this with **48 h** versus **two 24 h** transitions. Cross-modal and cross-scale consistency are additional tests (pp. 5858–5859).
- **Prospective validation:** "Retrospective benchmarks cannot establish predictive validity for interventions that have never been observed, so computational evaluation alone is not sufficient to determine whether a world model is useful", so establishing usefulness requires prospective experiments in which the state, intervention, predicted outcome distribution and evaluation metrics are specified before the experiment and the prediction is then compared with the resulting observations. A proposed patient-model test freezes predictions before outcomes of an ongoing randomized trial are known (p. 5859).
- **Decision utility:** compare intervention-selection strategies under matched objectives and experimental budgets. Better predictive accuracy does not necessarily produce better decisions. Closed-loop tests can assess whether repeated model-guided experimentation improves useful outcomes (p. 5859).

## Results

The article develops a conceptual synthesis and design/evaluation agenda; it does not report a newly trained biomedical world model, its sample size, or an original performance comparison. Examples and empirical findings from other studies motivate its proposals and must not be relabeled as results of this Perspective.

"If the challenges previously enumerated can be addressed", the paper writes, biomedical world models "whose action-conditioned simulations recapitulate interventional structure" could support three uses: **simulation**, **intervention design**, and **sequential planning**. For simulation, the paper names the central challenge "counterfactual fidelity": these simulations "are useful to the extent they exhibit interventional structure beyond trajectories already observed". For intervention design, its primary concern is that "optimization can exploit systematic errors in the world model", and planning "must guard explicitly against violations of biological and safety constraints as well as against degenerate rollout behavior". For sequential planning, model errors can accumulate over repeated simulation, driving trajectories toward biologically impossible states, collapsing diversity, or pushing the model into poorly supported regions of state space; to ameliorate this, the authors say it may help to proceed in a receding-horizon fashion: simulate several steps ahead, execute one intervention, observe the resulting state, and replan (pp. 5859–5860). These are proposed routes to useful systems, not demonstrated clinical benefits.

## Figures

[figure-extract-deferred] Raster extraction is deliberately deferred. Descriptions below paraphrase the figure captions from the annotation-safe text; no capture is embedded and no visual coverage is claimed. Source for all four figures: Noori et al. (2026), *World models for biomedicine*, Figures 1–4.

- **Figure 1, p. 5846:** state construction and action-conditioned transitions; trajectories generated by repeated application of those transitions through a cellular world model's state space; alternative actions applied to the same initial state, and the same action evaluated across different initial states; searching for interventions toward a desired state; and sequential planning from predicted states.
- **Figure 2, p. 5850:** cellular prediction for perturbation–context combinations that have not been experimentally measured, developmental trajectories under perturbation, and alternative treatment trajectories for a patient.
- **Figure 3, p. 5852:** repeated non-destructive versus richer destructive measurements; data sources positioned by intervention assignment and temporal linkage; and technologies intended to address data limitations.
- **Figure 4, p. 5857:** generalization, temporal compositionality, long-horizon degradation, and closed-loop evaluation of decision utility under matched objectives and budgets.

Boxes 1–2 are textual teaching material: the former gives non-biomedical examples (video games, robotics and autonomous driving), which this page does not summarize; the latter sets out closed predictive state, structured actions, expressive dynamics, reliable simulation and the limits of model design, and its content is incorporated above.

## Key innovation

The central contribution is to carry a capability-based definition of world models into biomedicine. The paper writes: "Following the use in reinforcement learning, we define a world model by the central capability it provides rather than through a particular architecture or training objective"; a biomedical world model is "an AI system that generates distributions over how the state of a biological system may evolve under alternative actions and that can continue simulation from the states it predicts" (p. 5847). The Perspective then separates that computational capability from the evidence required for causal interpretation. The biomedical agenda connects measurement design, dynamics learning and evaluation instead of treating a larger pretrained representation as sufficient.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- model-based reinforcement learning (Sutton 1981, 1985, 1990; Schmidhuber 1990, 1991): the idea of a learned internal model of the world, told as the history of the term.

## Connections

- [src-delphi-2m-2025](src-delphi-2m-2025.md) (reviews) Delphi-2M: The perspective describes Delphi-2M among the models that generate a patient's next medical events from the earlier ones, counts them as aspiring world models, and warns that models trained on health records may learn how care is delivered rather than how a patient responds to treatment.
- [src-dreamer-2019](src-dreamer-2019.md) (reviews) Dreamer: The perspective explains how Dreamer uses a model of the environment to simulate what might happen, then learns from those simulations to choose actions and judge their likely outcomes.
- [src-ijepa-2023](src-ijepa-2023.md) (reviews) I-JEPA: The perspective names I-JEPA as an example of architectures that predict representations instead of rebuilding every detail of an observation, and says this may suit biomedicine because measurement noise and irrelevant image detail can be discarded.
- [src-scgpt-2024](src-scgpt-2024.md) (reviews) scGPT: The perspective uses scGPT as its example of a foundation model that can lend a world model its starting point: it was pretrained on many cells and then adapted to predict, in one step, the effect of a perturbation.
- [src-virtues-2026](src-virtues-2026.md) (reviews) VirTues: The article describes VirTues as a model that learns to represent tissue at several scales. In its view such a model is a world model only if it also predicts the state after an action, such as giving a drug.
- [src-world-models-2018](src-world-models-2018.md) (reviews) World Models: The perspective credits Ha and Schmidhuber with renewing interest in world models. They learned a compact description of an environment and of how it changes, and then trained a game-playing program from scratch inside this learned model.
- [src-medical-world-models-2026](src-medical-world-models-2026.md) (contrasts-with) Medical world models: Both works discuss using world models to simulate responses to interventions. This perspective spans molecules, cells, tissues and patients, while the medical roadmap focuses on patients and clinical decisions.
- [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) (cites) AI virtual cell: The perspective cites the paper on the AI virtual cell to define virtual cells as computer models of human cells. It considers them candidates for world models when a predicted state can serve as the starting point for another round of simulation.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: The perspective names a learned latent space as one way to hold the state of a biological system, with an encoder leading into it and a decoder leading back to measurements, but its definition of a world model does not require one.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The perspective suggests starting a world model from encoders of pretrained foundation models and then adapting them to predict biological dynamics, instead of learning them from the limited data that contain interventions.
- [src-healthflux-2026](src-healthflux-2026.md) (later-work) HealthFlux: A later paper that mentions this work.

## Common confusions

- **This Perspective's world model versus other uses of the term:** the paper notes that "the term spans a wide range of uses and meanings" across domains (p. 5847) and fixes its own sense by capability (see Glossary). Under "Agentic environments and virtual simulators", a related class, it says that agentic environments "populated by generative agents that mimic human behavior" "can simulate laboratories, clinical encounters, and research teams with the transitions between simulated states following a language model's prior over plausible continuations", describes emerging agentic laboratories that separate a representation of laboratory state from a representation of the system, and concludes that agentic environments "could serve as components of a world model by simulating the effects of experimental interventions and grounding these simulations in the state of the physical laboratory where experiments are performed" (p. 5849). The paper cites [RAP](src-rap-2023.md) (its reference 38) among the varied uses of the term on p. 5847, not in that related class, and does not classify RAP's prompted-language-model world model against its own definition. See also [world-model](../concepts/world-model.md).
- **Virtual patient (this Perspective) versus other vault uses:** here a virtual patient approach is an aspirational world model of patient dynamics (p. 5846); [src-ai-multiomics-cancer-2026](src-ai-multiomics-cancer-2026.md) uses "virtual patient" for synthesized training samples, [src-llm-physician-reasoning-2026](src-llm-physician-reasoning-2026.md) for simulated educational patient encounters (NEJM Healer), and [src-ai-virtual-cell-2024](src-ai-virtual-cell-2024.md) reports that paper's Box 2 calling a personalized AIVC instance, a digital twin of one patient, a "virtual patient model".
- **Biological state versus model state:** the biological state "is generally only partially observed" (p. 5847), and model state is the information carried forward for prediction. Because observations may fit several biological states, "a world model need not directly infer a single" biological state; its state and predictions need to preserve uncertainty about unresolved biology (p. 5848).
- **Predictive or generative model versus world model:** "Prediction and generation are necessary capabilities of world models, but most predictive and generative models are not world models" (p. 5848). "For a predictive or generative model to function as a world model, both its input and output must represent wide system states, and the transition between them must depend on a specified action"; for example, a diffusion model of transcriptomic perturbation response qualifies "if its predicted state can be used as the starting point for subsequent simulation".
- **Mechanistic model versus learned world model:** "World models need not be learned from data" (p. 5849). Mechanistic models "are world models when they can be initialized in a specific state, subjected to an intervention, and propagated forward to predict future states".
- **Action conditioning versus causal intervention:** specifying a treatment token or input does not remove observational confounding.
- **Embedding versus predictive state:** a useful [representation](../concepts/embedding-space.md) may omit history needed for future intervention responses.
- **Foundation model versus world model:** pretrained representations can be components; repeatable, action-conditioned state transitions are the relevant additional capability.
- **Digital twin versus world model:** personalization to a particular system is a different distinction from whether a model supports the required transitions and continued simulation (p. 5849).
- **Population snapshots versus individual trajectories:** destructive assays can reveal population distributions without identifying which later cell corresponds to an earlier cell.
- **One-step accuracy versus reliable planning:** small transition errors can compound, and optimizing against a model can exploit its weaknesses.
- **Interpretability versus predictive sufficiency:** interpretability "can complement these tests", but "human-interpretable representations are not necessary for biomedical world models" (p. 5858).

## Glossary terms

- **Biomedical world model:** "an AI system that generates distributions over how the state of a biological system may evolve under alternative actions and that can continue simulation from the states it predicts" (p. 5847), defined by capability rather than architecture.
- **Biological state:** the underlying condition of the system, generally only partially observed.
- **Model state:** information retained to predict subsequent evolution under specified actions.
- **Predictive sufficiency:** retaining the information in the available history that is relevant to the distribution of future outcomes under possible actions, rather than reconstructing every unobserved feature of the system.
- **Action:** a controllable input to the model; **intervention:** the corresponding manipulation of the actual biological system.
- **Rollout:** repeated simulation using predicted states as inputs to later transitions.
- **Temporal compositionality:** agreement between a direct predicted transition and a distribution obtained by composing shorter transitions.
- **Decision utility:** usefulness of predictions for choosing interventions or experiments, distinct from predictive accuracy alone.
- **Receding-horizon planning:** simulate ahead, act, observe, and plan again from updated information.

## Quotes

> “Stronger predictive performance does not imply better decision utility.” — p. 5859, “Decision utility”.

> “Accurate one-step prediction does not ensure reliable simulation over multiple steps.” — p. 5854, Box 2.

## Open Questions

- Which new measurement designs can jointly resolve temporal linkage, rich biological state and interventional variation at useful scale?
- When does observational pretraining transfer useful dynamics to interventions, and when does it instead preserve confounding or recording practices?
- How should a patient model preserve predictive information over long histories while explicitly tracking uncertainty and varying observation processes?
- Which prospective tests and matched-budget decision comparisons would justify deploying a model for a specified biomedical use?
- How can a world model generalize across "batch effects, diverging cell lines, laboratory protocols, population differences, and other sources of biological and technical variation" (Outlook, p. 5860)?
