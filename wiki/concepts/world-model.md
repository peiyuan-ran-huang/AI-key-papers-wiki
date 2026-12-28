---
title: "World model"
type: concept
tags: [world-model, RL, latent-dynamics, planning, simulation, health-bio, causal-inference]
created: 2026-12-23
last_updated: 2026-12-28
status: cross-verified
sources: [ha2018worldmodels, hafner2020dreamer, schrittwieser2020muzero, bruce2024genie, noori2026worldmodels, liu2026medical, wang2026world]
audit_scope: facts-and-teaching
audited_on: 2026-12-28
audited_by: paper-audit-v0.30.0
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-28
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. No separate fact check against the original papers was made for this page; it relies on the checks of the pages it cites. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# World model

> **Status: `cross-verified`.** A `concept` page synthesised from the vault's `cross-verified` source pages (the seven in `sources:`). Facts and numbers come from those pages. A sentence marked *this page's reading* is a grouping or comparison made here, not a statement of any paper. A sentence marked *general background* is standard knowledge that the cited pages use without defining it.

## In short

A world model is a model of how a situation changes from one moment to the next, often depending on what someone does (*this page's reading* of what the seven papers share). With such a model a computer can try out actions in simulation before, or instead of, trying them for real. The papers do not share one definition, so the first table below gives each paper's own definition or its nearest term.

In the four papers on games and control, a learned model gives a decision-making program useful features, a place to practise or a way to look ahead, or it gives a person a playable scene. In the three biomedical papers the same idea is applied to cells, embryos and patients. The hard question then changes (*this page's reading*). In a game, a decision rule can be tried in the real game afterwards. For patients, the records mix the effect of a treatment with the reasons for giving it. Noori et al. and Liu et al., the two overview papers among the three, therefore ask for more than a convincing simulation: causal assumptions and prospective tests are needed as well.

## 🎓 For the newcomer

- **Intuition.** A risk score answers one question about a patient. A world model aims to describe how the patient's state could change after a treatment, and then to use that predicted state to explore the next treatment. The page on [Noori et al. (2026)](../sources/src-biomedical-world-models-2026.md) explains the idea in this way. It adds a warning: a plausible simulated future is not automatically a valid counterfactual, that is, a correct answer to "what would have happened under the other treatment?".
- **Four words you need.** The *state* is the information the model carries forward; it is not the true condition of the patient or the game, which is generally only partly observed. An *action* is an input that someone can choose, such as a steering command or a drug. The *transition* is the step from one state to the next. A *rollout* is a chain of such steps, in which each predicted state is the start of the next one. Errors can add up along the chain, so a model that is good at one step need not be good over many.
- **What to know first.** [embedding-space](embedding-space.md) explains how a network learns to describe an image or a piece of text by a list of numbers; several models here keep their state in that form and call it *latent*, meaning hidden. [self-supervised-learning](self-supervised-learning.md) explains how a model can learn from unlabelled data, for example by predicting a hidden or later part of it. From epidemiology you need confounding by indication and the idea of a target trial.
- **Analogy (an analogy, not an identity).** Think of a microsimulation that starts many copies of the same patient history and gives each copy a different treatment sequence. The [Noori et al.](../sources/src-biomedical-world-models-2026.md) page uses a similar picture and states its limit: branching inside a model creates no new causal evidence, because a simulator built from observational data can reproduce confounding and recording habits.
- **Why it matters.** The medical review by [Liu et al. (2026)](../sources/src-medical-world-models-2026.md) says that a learned simulator "can improve sample efficiency and reduce the need for unsafe exploration, but it can also amplify bias if the simulator is wrong" (§5.2). *Sample efficiency* means needing less real experience to learn (*general background*).

```mermaid
flowchart LR
  O["Observations so far: images or records"] --> S["State: what the model carries forward"]
  S --> T["One step of the model"]
  A["Action: an input that can be chosen"] --> T
  T --> N["Predicted next state"]
  N --> S
```

*An arrow means: this goes into the next box, or comes out of the box before it. The arrow back from the predicted state is what makes a rollout: the model goes on from its own prediction, without a new observation. The drawing follows the definition by [Noori et al. (2026)](../sources/src-biomedical-world-models-2026.md); not every model on this page has all of its parts in this form (see the next table). Left out: that the definition asks for a range of possible next states with their probabilities, not one; how the model is trained, who or what chooses the action, and further outputs such as a reward.*

## What each paper means by the term

| Paper | What it calls a world model, or its nearest term | Does the wording include an action? |
|---|---|---|
| [Ha and Schmidhuber (2018)](../sources/src-world-models-2018.md) | The trained pair of an image compressor and a memory network that predicts what the next compressed image may be. The introduction also calls the memory network alone the agent's "internal world model" | Yes. The memory network predicts from the current code, its memory and the action |
| [Dreamer, Hafner et al. (2020)](../sources/src-dreamer-2019.md) | The learned representation, transition and reward models, with which the agent can simulate experience in a latent space | Yes. The transition model uses the previous state and action |
| [MuZero, Schrittwieser et al. (2020)](../sources/src-muzero-2020.md) | The paper speaks of a "learned model", already in its title. It is included here because the model predicts the result of candidate actions (*this page's reading*) | Yes, candidate actions |
| [Genie, Bruce et al. (2024)](../sources/src-genie-2024.md) | Its source page gives no definition by the paper. Genie counts itself among world models, and says that such models typically need recorded actions for training, whereas Genie learns from videos alone | Yes, but the actions are learned codes, not recorded commands |
| [Noori et al. (2026)](../sources/src-biomedical-world-models-2026.md), a Perspective | "an AI system that generates distributions over how the state of a biological system may evolve under alternative actions and that can continue simulation from the states it predicts" (p. 5847) | Yes, "alternative actions" |
| [Liu et al. (2026)](../sources/src-medical-world-models-2026.md), a review on arXiv | A model of the next state given the present state and an action. The definition is "functional rather than architectural" (§2) | Yes. Here an action can also be a monitoring choice or an exposure |
| [HealthFlux, Wang et al. (2026)](../sources/src-healthflux-2026.md), a preprint | "A world model represents a system through a latent state, simulates its dynamics and updates the state when new observations arrive" (p. 3) | Not in this sentence. Medication effects are handled by separate modules |

Two differences matter most (*this page's reading*). First, the 2018 paper and Dreamer use the name for particular trained parts, while the Perspective and the review define it by what a system can do. Second, the Perspective asks for simulation under alternative actions, while the sentence in HealthFlux asks for a state that moves and is updated. A reader should therefore check the definition before comparing two "world models". The Perspective itself notes that "the term spans a wide range of uses and meanings" (p. 5847).

## Games and control: four uses of a learned model

The grouping into four uses is *this page's reading*.

**1. Features and a practice ground.** [Ha and Schmidhuber](../sources/src-world-models-2018.md) studied two games. In each, they trained the model on recordings of random play, and a small controller chose the actions. In the racing game, the controller used the model's features but was trained in the original game. In the game DoomTakeCover-v0, it was trained inside the learned simulator and then tested in the original game.

**2. Practice during training.** [Dreamer](../sources/src-dreamer-2019.md) starts from states inferred from past experience and imagines short sequences of actions and rewards. It trains two networks on them: an *actor*, which proposes actions, and a *critic*, which estimates the future return and so covers rewards that come after the imagined sequence ends. In the real environment the learned actor chooses the action. The main tests were 20 tasks of the DeepMind Control Suite, seen as images. The paper says that Dreamer exceeded earlier agents, with and without a model, in data efficiency, computing time and final performance there. For the final scores this holds for the average (over 20 tasks for Dreamer and 18 for D4PG, a strong agent without a model), not for every task: on 12 of those 18 tasks D4PG scored higher (counted from the paper's table, not printed there), though with 200 times as many steps in the environment.

**3. Looking ahead at each move.** [MuZero](../sources/src-muzero-2020.md) uses its model at the moment of decision. It searches over candidate actions in a tree, and the model supplies the imagined steps inside the tree. The model is trained to predict only what the search needs: reward, value (the expected later return) and policy (which moves look promising). Its hidden state need not allow the observation to be rebuilt. The results of the search also serve as targets when the model is trained. With 800 simulations per move for both players (one simulation adds one position to the tree; it is not a game played to the end), it reached playing strength comparable to AlphaZero in chess and shogi and slightly exceeded it in Go. AlphaZero is an earlier program whose search depends on a simulator of the game; inside MuZero's search tree the learned model takes that place. The real game still supplies the moves allowed at the start of the search, the next observation and the reward.

**4. A playable scene.** [Genie](../sources/src-genie-2024.md) learned from gameplay videos without the players' button presses. It invents a small set of action codes (8 in the main model) that help it predict the next frame. A person can then start from an image, choose a code at each step and see the predicted next frame.

## When the model is wrong, and other limits

A learned model is an approximation, and a decision rule can learn to exploit its errors. The clearest numbers here come from the Doom experiment of [Ha and Schmidhuber](../sources/src-world-models-2018.md). A setting called *temperature* controls how random the simulator is. The score is survival in time steps, with a maximum of 2100 per episode; the table gives the printed mean and ± term.

| Temperature of the simulator | Score inside the simulator | Score in the original game |
|---|---:|---:|
| 0.10 | 2086 ± 140 | 193 ± 58 |
| 1.15 | 918 ± 546 | 1092 ± 556 |
| Random play, for comparison | not applicable | 210 ± 108 |

At the low temperature the controller scored close to the maximum inside the simulator and, on average, slightly worse than random play in the original game; that small gap (193 against 210) is well within the printed ± terms. The authors attribute this to a flaw in the simulated game, in which fireballs did not form and fire (§4.2). Of the five temperatures tested, 1.15 gave the highest mean in the original game. The lesson drawn on the source page is that a policy optimised in a learned simulator still needs evaluation in the original environment.

The other papers name limits of their own. The authors of [MuZero](../sources/src-muzero-2020.md) report that longer search raised the mean score only modestly in Atari games, and suggest that model inaccuracy may account for the difference from Go. The authors of [Genie](../sources/src-genie-2024.md) report a memory of 16 frames, unrealistic generated futures and a speed of about 1 frame per second (§5). The [Dreamer](../sources/src-dreamer-2019.md) paper of 2020 says that agents that learn purely through world models "are not yet competitive in these domains", meaning its discrete-control tasks from Atari and DeepMind Lab (Appendix C).

## What changes in biomedicine

The table compares the two settings question by question. The arrangement is *this page's reading*; each cell rests on the pages named in it.

| Question | Games and control | Cells and patients |
|---|---|---|
| What is the state? | A compact summary of images and past actions ([2018 paper](../sources/src-world-models-2018.md), [Dreamer](../sources/src-dreamer-2019.md)) | Information carried forward to predict outcomes. The biological state is "generally only partially observed" ([Noori et al.](../sources/src-biomedical-world-models-2026.md), p. 5847) |
| Where do the actions in the data come from? | Random play in the [2018 paper](../sources/src-world-models-2018.md); mostly the agent's own play in [Dreamer](../sources/src-dreamer-2019.md); players whose button presses were not recorded in [Genie](../sources/src-genie-2024.md) | For cells, perturbation screens assign the intervention ([Noori et al.](../sources/src-biomedical-world-models-2026.md)). For patients, treatment choices are confounded: "Clinical interventions are confounded by severity, clinician judgement, access to care, institutional protocols and patient preference" ([Liu et al.](../sources/src-medical-world-models-2026.md), §7.1) |
| Can one follow the same unit over time? | Yes, sequences of observations and actions are recorded ([2018 paper](../sources/src-world-models-2018.md), [Dreamer](../sources/src-dreamer-2019.md)) | For cells, often not: destructive measurements do not track the same cell before and after an intervention. For patients, records link events over time, but coding, access to care and workflows influence what is recorded ([Noori et al.](../sources/src-biomedical-world-models-2026.md)) |
| How are the model and the decisions checked? | The trained controller is run in the original game ([2018 paper](../sources/src-world-models-2018.md)) | [Noori et al.](../sources/src-biomedical-world-models-2026.md) describe many tests, from held-out states and actions to long simulations. Two of them are: prospective experiments that test the model's predictions, with state, intervention, predicted outcomes and metrics fixed beforehand; and comparisons of ways to choose interventions under matched objectives and budgets |

Partial observation is not special to biomedicine: a single game frame can also leave relevant history hidden ([2018 paper](../sources/src-world-models-2018.md)). For patients the larger change is in the actions (*this page's reading*). In the 2018 paper nobody's judgement decided the recorded actions, because play was random. In health records the reason for treating can also be related to the outcome. Giving a model the treatment as an input does not remove this confounding. The review says it in one line: "Conditioning on an observed treatment is not the same as simulating an intervention." (§7.1)

One risk is shared. The Perspective warns that when a world model is used to design interventions, "optimization can exploit systematic errors in the world model" (pp. 5859–5860). That is the failure seen in the Doom table (*this page's reading*).

## A trained health example: HealthFlux

[HealthFlux](../sources/src-healthflux-2026.md) is the one biomedical paper here that trains a model. It is a preprint and used data from 502,166 participants of UK Biobank. The model carries a hidden health state forward between records and revises it when a diagnosis, a measurement or a scan arrives. It learned by predicting which recorded event comes next and when. The outcome labels for the later disease predictions were not used in this training. They were used afterwards, to fit a separate predictor for 1,256 diseases and death on the frozen model. Recorded diagnoses were, however, among the events that the model read and learned to predict.

The paper reports several kinds of result, and they answer different questions. The first two use AUROC, the chance that a person who develops the disease gets a higher score than one who does not (*general background*).

- **Is the state a useful summary?** For five-year prediction in held-out UK Biobank data, the mean AUROC, with every endpoint weighted equally, was 0.832, against 0.805 for the comparison model RisQ. The mean average precision was low for both, 0.032 against 0.021; this measure falls when many of the people ranked high do not develop the disease, and it tends to be low for rare diseases (*general background*). People without a recorded endpoint in the five years counted as controls, and administrative censoring was not modelled. The scores were not calibrated afterwards. In a stricter experiment the model was trained again without the tested diagnoses, and their outcome labels were not used to fit the predictor either. The predictor there is a different one, which combines the hidden state with a text description of the disease. The mean AUROC was 0.783. AUROC measures ranking, not correct absolute risk.
- **Does it hold in other populations?** In All of Us, a US cohort, the models from UK Biobank were applied without retraining: the mean AUROC was 0.763 (95% CI 0.758–0.768) over 971 common outcomes. In three further US cohorts a small part of the model was first adjusted to the new records, without outcome labels; the median AUROC over diseases was 0.852 in CARDIA, 0.670 in ARIC and 0.604 in WHI.
- **Do simulated drug effects agree with trials?** For 350 drug–biomarker pairs from 286 randomised trials, the precision-weighted correlation between simulated and reported changes was 0.31 (95% CI 0.11–0.49). The simulated changes were smaller than the reported ones, so the agreement concerns their order, not their size.
- **And for disease and safety outcomes?** In a sealed test set of 46 trials with 105 comparisons, the correlation was 0.46 (95% CI 0.24–0.63); a comparison method, meta-analytic extrapolation, reached 0.12 (−0.06 to 0.34). In cross-validation on 655 comparisons from 228 trials, which may be slightly optimistic, the correlation was 0.32 (95% CI 0.23–0.41). This analysis adds a second model that also uses evidence from other trials, so it does not rest on the health records alone.

The physiological and the disease correlations belong to different outcomes and different methods, so they should not be compared (*this page's reading*).

## What the biomedical papers say is not yet shown

- **Noori et al. describe a goal.** They present a framework and report no newly trained model. They call the virtual cell, virtual embryo and virtual patient approaches "aspirational world models" (p. 5846).
- **Simple baselines often do better than virtual cells.** The same paper says that virtual cells "are often outperformed by simple linear baselines, especially for predictions about cellular contexts not well-represented in the training data" (p. 5849).
- **The full loop is a target.** Liu et al. describe a loop in which new observations update the state, candidate actions generate futures, and a planner scores them before the next real action. They say that this form "remains closer to a target architecture than to a mature clinical reality" (§6.3).
- **Simulated treatments are not yet decision evidence.** For models that support intervention planning, the review asks, among other things, for target-trial emulation, counterfactual validation, sensitivity analyses for treatment-selection bias and prospective or quasi-prospective testing first (§7.1).
- **Past data are not enough.** Noori et al. write that "Retrospective benchmarks cannot establish predictive validity for interventions that have never been observed" (p. 5859). They also separate prediction from decisions: "Stronger predictive performance does not imply better decision utility." (p. 5859)
- **HealthFlux states limits of its own.** Its medication screen gives "predictions rather than evidence that the medications prevent each individual disease" (p. 16). Medication starts were inferred from self-report, and dose and adherence were not available. Whether updating the state improves decisions prospectively remains an open question on its source page.

## Common confusions

- **World model and generative model.** A model can produce realistic samples without being a world model. Noori et al. write that "most predictive and generative models are not world models" (p. 5848). In their sense the input and the output must represent wide states of the system, the change between them must depend on a specified action, and the predicted state must be usable as the start of the next step.
- **World model and foundation model.** A pretrained model can supply the state. The review notes that foundation models "provide reusable representations, but may not support rollouts" (Box 1). See [ehr-foundation-model](ehr-foundation-model.md).
- **World model and digital twin.** The review says that digital twins "emphasize high-fidelity replicas of specific systems, whereas world models can be learned, latent and task-oriented" (Box 1). The two can overlap (*this page's reading*): the review also names some digital twins among the models whose state is explicit (§2).
- **Learned and written-down models.** Noori et al. say that "World models need not be learned from data" (p. 5849). A mechanistic model counts for them when it can be started in a specific state, subjected to an intervention and propagated forward.
- **Practising and planning.** Dreamer uses imagined sequences to train a policy, which then acts. MuZero searches with its model at each move, also in the games it plays for training; the results of the search are among its training targets, beside the rewards and outcomes of real play. Dreamer does not search with its model when it acts: its trained actor chooses the action.
- **A language model as world model.** In [RAP](../sources/src-rap-2023.md) the term means a language model that is prompted to predict the next reasoning state. No model of dynamics is trained there.

## What these pages do not answer

- Who first used the term. The 2018 paper says that it combines ideas "from a series of papers from 1990–2015 on RNN-based world models and controllers" (PDF p. 2). Noori et al. tell the history of the term from earlier work on model-based reinforcement learning (Sutton 1981, 1985, 1990; Schmidhuber 1990, 1991). None of the pages used here says who coined the name.
- Whether HealthFlux meets the Perspective's definition. The pages used here record no assessment of HealthFlux by the Perspective or by the review.
- Whether success in games says anything about patients. The page on MuZero says that its game experiments provide no evidence about the causal effects of clinical decisions. The page on the 2018 paper says that use in patient care would require separate evidence.
- How the models compare with each other. They were mostly tested on different tasks and with different measures, so this page does not rank them.

## Connections

- [src-biomedical-world-models-2026](../sources/src-biomedical-world-models-2026.md) (grounded-in) World models for biomedicine: The article is the source for the idea of a world model in biomedicine: it simulates how a living system could develop under alternative actions. Its usefulness has to be shown by experiments with predictions fixed beforehand.
- [src-dreamer-2019](../sources/src-dreamer-2019.md) (grounded-in) Dreamer: The paper is the source for practice in the imagination: a program learns a model from its past experience, imagines how its actions would turn out, and improves its behaviour on these imagined sequences.
- [src-genie-2024](../sources/src-genie-2024.md) (grounded-in) Genie: Genie learns from online videos without labels identifying the players’ actions. A person can then act in a scene the model generates, one frame at a time.
- [src-healthflux-2026](../sources/src-healthflux-2026.md) (grounded-in) HealthFlux: The paper is the source for a trained example in health: a model carries a person's hidden health state forward in time and revises it when new measurements arrive. Its simulated drug effects were compared with results of trials.
- [src-medical-world-models-2026](../sources/src-medical-world-models-2026.md) (grounded-in) Medical world models: The review is the source for a central warning: a model trained on patient records may learn how clinicians acted for certain patients, not what would have happened to these patients under another treatment.
- [src-muzero-2020](../sources/src-muzero-2020.md) (grounded-in) MuZero: Before each move, MuZero searches through possible actions using a learned model. The model predicts rewards and helps estimate which actions and positions are promising, without being given how the game state changes.
- [src-world-models-2018](../sources/src-world-models-2018.md) (grounded-in) World Models: The paper shows how an agent can practise entirely inside a learned simulation and then act in the real setting. It also warns that behaviour that works in the simulation can fail outside it.
- [ehr-foundation-model](ehr-foundation-model.md) (contrasts-with) EHR foundation model: An EHR foundation model learns from health records so it can be reused across tasks. A medical world model has a specific goal: predicting how a patient’s health changes over time, potentially under different treatments.
- [embedding-space](embedding-space.md) (related) Embedding space: Many world models describe the state of a system by a list of numbers, which is a point in an embedding space. A simulated step then leads from one such point to the next.
- [self-supervised-learning](self-supervised-learning.md) (related) Self-supervised learning: World models often learn without human labels, by predicting what comes next in a recorded sequence. Taking the learning signal from the data themselves in this way is called self-supervised learning.
- [transfer-learning](transfer-learning.md) (related) Transfer learning: A world model can supply information about a patient’s current health state to a separate disease predictor. The predictor can be trained while the world model’s settings stay fixed.
