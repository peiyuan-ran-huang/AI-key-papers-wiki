---
title: "Recurrent world models facilitate policy evolution"
type: source
tags: [RL, RNN, LSTM, VAE, MDN-RNN, CMA-ES, world-model, policy-evolution, latent-dynamics]
created: 2026-11-26
last_updated: 2026-12-28
status: cross-verified
sources: [ha2018worldmodels]
citation_key: ha2018worldmodels
url: "https://proceedings.neurips.cc/paper_files/paper/2018/hash/2de5d16682c3c35007e4e92982f1a2ba-Abstract.html"
year: 2018
venue: "Advances in Neural Information Processing Systems 31 (NeurIPS 2018)"
category: rl
architecture_family: hybrid
paradigm: reinforcement-learning
task: visual-control
key_innovation: "A learned stochastic model of latent visual dynamics supplies recurrent features to a small evolved controller and can serve as its training simulator."
lineage: [schmidhuber1990differentiable, graves2013generating, schmidhuber2015think, ha2018sketchrnn]
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-14
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Recurrent World Models Facilitate Policy Evolution (2018)

## TL;DR

David Ha and Jürgen Schmidhuber train a model to compress game images and predict how the compressed state changes after an action. A small controller learns to drive using the model’s features in CarRacing-v0. In DoomTakeCover-v0, the controller is trained inside the learned simulator and evaluated in the original game environment.

## 🎓 For the newcomer

- **Intuition.** The agent compresses each image into a short list of numbers and keeps a running summary of earlier images and actions. The controller uses that summary to choose what to do. The predictive model can also supply the next observation during practice, so the controller can learn without running the original game engine during those practice episodes.
- **Prerequisites.** [Learned representations](../concepts/embedding-space.md) and [convolution](../concepts/convolution.md) explain the compressed input. The [variational autoencoder](src-vae-2013.md) explains how to encode an image as a distribution over a short vector. [LSTM](src-lstm-1997.md) introduces recurrent memory, and [DQN](src-dqn-2013.md) provides background on reward-driven control from game images.
- **Analogy.** Think of a longitudinal model that summarizes a patient’s measurements so far and simulates several plausible next measurements under a chosen action. A rule optimized in that simulator can benefit from weaknesses in the fitted transition model. The game experiments illustrate that validation problem. Applying the idea to patient care would require separate evidence for intervention effects and clinical performance.
- **Why it mattered.** The study demonstrated two distinct uses of a learned visual dynamics model in these games. It can supply useful features while a policy trains in the original environment, and it can provide an entirely latent practice environment for policy search.

## Background

Model-based reinforcement learning uses a learned representation of how an environment evolves. A single frame can leave relevant history hidden. The authors use a recurrent predictor to keep information about past observations and actions available to a separate decision maker (§1). Earlier recurrent world models and controller systems motivate this separation. Section 5 places the work alongside probabilistic policy search, such as PILCO, and earlier approaches that learn dynamics from compressed visual observations.

## Method

The main source is the NeurIPS 2018 proceedings paper. References to Supplementary §§A.1–A.6 point to the separate author PDF distributed with it.

- **Vision (V).** A convolutional variational autoencoder first resizes observations to $`64 \times 64`$ RGB images and encodes them into samples $`z_t \sim \mathcal{N}(\mu_t, \sigma_t^2 I)`$. The latent dimension $`N_z`$ is 32 for CarRacing and 64 for Doom. The reconstruction term uses $`L^2`$ distance alongside a KL term. V is trained for 1 epoch on frames collected under a random policy (§§2–3, Supplementary §A.2).
- **Memory (M).** An LSTM with a mixture-density output models $`P(z_{t+1} \mid a_t, z_t, h_t)`$. The output distribution has 5 Gaussian components with diagonal covariance in both experiments. The LSTM uses 256 hidden units for CarRacing and 512 for Doom. M is trained for 20 epochs on random-policy data. During teacher forcing the authors resample input latents from the stored VAE parameters $`\mu_t`$ and $`\sigma_t`$ when constructing a batch. During simulation, M supplies the sampled next latent, with temperature $`\tau`$ controlling the randomness of sampling (§2, Supplementary §A.3).
- **Controller (C).** Section 2 gives the linear action map $`a_t = W_c [z_t\ h_t] + b_c`$. The supplement specifies that CarRacing uses the LSTM output $`h_t`$ alongside $`z_t`$, while Doom uses both the LSTM cell vector $`c_t`$ and output $`h_t`$ alongside $`z_t`$. Action bounding is applied in both tasks. The controller weights are optimized separately with covariance matrix adaptation evolution strategy (CMA-ES). The CarRacing training procedure in Supplementary §A.5 uses a population of 64 candidates. Each candidate’s fitness is its mean cumulative reward over 16 rollouts with different seeds.

**CarRacing-v0 (§3).** The authors collect 10,000 random-policy rollouts, fit V to the recorded frames, and fit M to the latent sequences and recorded actions. V and M receive no reward signal in this experiment. C receives reward and is evolved in the original CarRacing environment. The authors also place the trained controller in a generated racing environment as a demonstration.

**DoomTakeCover-v0 (§4).** The authors collect random-policy data in the original game. M learns a termination probability in addition to the next latent. The virtual environment sets its termination flag when the predicted death probability is above 50% (Supplementary §A.3). Survival time defines cumulative reward, so termination suffices to simulate the task’s reward structure. C is evolved in the learned environment, DoomRNN, which rolls out latent vectors without rendering or encoding a new frame at each step. The trained controller is then tested in the original DoomTakeCover-v0.

## Results

Tables reproduce the printed scores and their $`\pm`$ terms. “Actual” refers to the original game environment in this paper.

**CarRacing-v0, average score over 100 trials (main Table 1, §3.1).** The environment’s target is an average reward of 900 over 100 consecutive trials (§3, note 1). DQN, A3C and Gym Leader are reported comparisons. The last three rows vary the controller’s inputs and architecture in this study.

| Method | Average score |
|---|---:|
| DQN | 343 ± 18 |
| A3C (continuous) | 591 ± 45 |
| A3C (discrete) | 652 ± 10 |
| Gym Leader | 838 ± 11 |
| V model | 632 ± 251 |
| V model with hidden layer | 788 ± 141 |
| Full World Model | 906 ± 21 |

Supplementary §A.5 also reports a separate training-monitoring average of 900.46 over 1024 rollouts after 1800 generations. Its sentence on the 100-rollout full-model distribution points to Supplementary Fig. 3 (left), whose plot and caption identify the $`z_t`$-only controller. The full-model histogram appears in Supplementary Fig. 2 (right), in agreement with main Table 1.

**DoomTakeCover-v0, survival in time steps (main Table 2, §§4.1–4.2).** A rollout has a maximum of 2100 steps. The task’s criterion is mean survival greater than 750 over 100 consecutive rollouts (§4).

| Sampling temperature $`\tau`$ or comparator | Virtual score | Actual score |
|---|---:|---:|
| 0.10 | 2086 ± 140 | 193 ± 58 |
| 0.50 | 2060 ± 277 | 196 ± 50 |
| 1.00 | 1145 ± 690 | 868 ± 511 |
| 1.15 | 918 ± 546 | 1092 ± 556 |
| 1.30 | 732 ± 269 | 753 ± 139 |
| Random Policy | N/A | 210 ± 108 |
| Gym Leader | N/A | 820 ± 58 |

Among the tested temperatures, $`\tau = 1.15`$ gave the highest mean in the original game. The supplement separately reports a virtual training-monitoring average of 959 over 1024 rollouts at $`\tau = 1.15`$ (Supplementary §A.6, Fig. 4 left). The actual-game histogram in Fig. 4 (right) covers 100 trials and reports 1092 ± 556. At $`\tau = 0.10`$, the virtual score was high and its actual score fell below that of the random policy. Section 4.2 attributes this failure to mode collapse in the learned simulator, where fireballs did not form and fire. At $`\tau = 1.30`$, the actual mean is lower and the reported spread smaller than at $`\tau = 1.15`$. These observations concern the sampled settings in this game.

**Parameter counts (Supplementary Tables 1–2).**

| Component | CarRacing-v0 | DoomTakeCover-v0 |
|---|---:|---:|
| VAE | 4,348,547 | 4,446,915 |
| MDN-RNN | 422,368 | 1,678,785 |
| Controller | 867 | 1,088 |

## Figures

[figure-extract-deferred] No image is reproduced.

Source: Ha and Schmidhuber (2018), *Recurrent World Models Facilitate Policy Evolution*, main Figs. 1–2 and Supplementary Figs. 1–4.

- **Main Fig. 1.** Sample images from the generated environments on the left and the original environments on the right.
- **Main Fig. 2.** The left diagram separates V and M from C and traces the observation and action loop. The right pseudocode shows action selection and recurrent-state updates during rollouts in the original environment.
- **Supplementary Fig. 1.** The left diagram shows shape changes through the convolutional VAE. The right shows recurrent state updates feeding the mixture-density outputs, with temperature marked at sampling.
- **Supplementary Figs. 2–3.** Fig. 2 pairs CarRacing training progress with the full-model reward histogram. Fig. 3 compares controllers with access only to $`z_t`$, with and without an added hidden layer.
- **Supplementary Fig. 4.** The left plot tracks evolution in DoomRNN. The right histogram shows survival durations after transfer to DoomTakeCover-v0.

## Key innovation

The world model learns the dynamics of compressed observations separately from the controller. That design concentrates the evolutionary search on a small policy and lets the same predictive machinery provide either features for that policy or the transitions for a training environment. The Doom comparison shows why a policy optimized in a learned simulator still needs evaluation in the original environment.

## Lineage

**Grew out of**

- Schmidhuber, 1990, Making the world differentiable (`schmidhuber1990differentiable`; idea; no page here). For: an agent with a large recurrent world model M that learns to predict the future, and a small controller C that acts on the features of M. Kept: The idea of a recurrent network (a network with a memory of what came before) that serves as an internal model of the world for thinking about the future, beside a controller that acts. Changed: The early concepts are joined with newer tools from probabilistic modelling, simplified and tested in modern learning environments. “We combine several key concepts from a series of papers from 1990–2015 on RNN-based world models and controllers \[74, 75, 78, 76, 83\]” (PDF p. 2)
- Graves, 2013, Generating sequences with recurrent neural networks (`graves2013generating`; method; no page here). For: an agent with a large recurrent world model M that learns to predict the future, and a small controller C that acts on the features of M. Kept: A recurrent network whose output layer gives a mixture of Gaussian distributions for the next step of a sequence. Changed: It predicts the next compressed image code, given the agent's action, instead of the next pen stroke, without a correlation parameter. “This approach is known as a Mixture Density Network \[3\] combined with an RNN (MDN-RNN) \[24\], and has been applied in the past for sequence generation problems” (PDF p. 2)
- Schmidhuber, 2015, On learning to think (`schmidhuber2015think`; idea; no page here). For: an agent with a large recurrent world model M that learns to predict the future, and a small controller C that acts on the features of M. Kept: A system built on a recurrent neural network learns a model of its environment and uses this model to reason about the future. Changed: The approach is simplified and combined with more recent tools from probabilistic modelling. “We combine several key concepts from a series of papers from 1990–2015 on RNN-based world models and controllers \[74, 75, 78, 76, 83\] with more recent tools from probabilistic modelling, and present a simplified approach” (PDF p. 2)
- Ha, 2018, A neural representation of sketch drawings (SketchRNN) (`ha2018sketchrnn`; method; no page here). For: an agent with a large recurrent world model M that learns to predict the future, and a small controller C that acts on the features of M. Kept: A recurrent network (a network with a memory of what came before) that predicts a range of possible next steps with their probabilities, the MDN-RNN, as in the drawing part of SketchRNN. Changed: It predicts the next compressed picture of the agent's environment, not the next stroke of a pen. “This approach is very similar to previous work \[3\] in the Unconditional Handwriting Generation section and also the decoder-only section of SketchRNN \[5\].” (supplement, PDF p. 2)

**Line of research**

- Recurrent world models with a controller, for the design of the whole agent: Schmidhuber 1990 (Making the world differentiable), Schmidhuber 1990 (An on-line algorithm for dynamic reinforcement learning and planning), Schmidhuber 1990 (A possibility for implementing curiosity and boredom), Schmidhuber 1991 (Reinforcement learning in Markovian and non-Markovian environments), Schmidhuber 2015 (On learning to think). The first and the last are also named on their own, as the early start and as a unifying framework.

**Source not named**

- Training the controller only inside the generated environment: the paper names no source for replacing the actual environment completely and says that most existing model-based approaches still train on the actual environment; as earlier work that trains a controller with a learned model it describes PILCO, among others.

**Led to**

- [Dream-RSI](src-dream-rsi-2026.md) (idea)

## Connections

- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: The agent's memory part M, which predicts the next image code from what happened before, is built with an LSTM, the recurrent network designed to store information over long time intervals.
- [src-vae-2013](src-vae-2013.md) (uses) VAE: The agent uses a variational autoencoder to compress each image frame into a short code. A decoder reconstructs the frame from that code.
- [src-dqn-2013](src-dqn-2013.md) (compares-with) DQN: DQN, in another author's version for the car racing game, is one of the baselines. It learns directly from play without modelling the environment, whereas this agent first learns a model that predicts what comes next.
- [world-model](../concepts/world-model.md) (applies) World model: In the paper, a learned world model supplies the features on which a small decision-making program acts. The program can also be trained entirely inside the environment that this model generates, and is then transferred to the actual one.
- [src-dream-rsi-2026](src-dream-rsi-2026.md) (led-to) Dream-RSI: A later paper whose core contribution grew out of this one.
- [src-biomedical-world-models-2026](src-biomedical-world-models-2026.md) (later-work) World models for biomedicine: A later review that describes this work.
- [src-dreamer-2019](src-dreamer-2019.md) (later-work) Dreamer: A later paper that takes something from this work into its own.
- [src-genie-2024](src-genie-2024.md) (later-work) Genie: A later paper that sets itself beside this work.
- [src-muzero-2020](src-muzero-2020.md) (later-work) MuZero: A later paper that sets itself beside this work.
- [src-native-biological-lm-2026](src-native-biological-lm-2026.md) (later-work) Native biological language models: A later paper that takes something from this work into its own.
- [src-rap-2023](src-rap-2023.md) (later-work) RAP: A later paper that sets itself beside this work.

## Common confusions

- **Predicting pixels and predicting latent state.** V maps frames into and out of a compact representation, while M predicts the distribution of the next code. DoomRNN can train C using successive codes directly.
- **Learning dynamics and learning a policy.** Random-policy interactions with the original game supply training data for V and M. In the Doom experiment, the learned simulator supplies the rollouts for training C. Policy transfer is tested on new rollouts in the original game.
- **A recurrent controller input and explicit planning.** In CarRacing, the recurrent state summarizes past observations and actions. C chooses the current action from this state and the current code in one pass. Hypothetical rollouts are used for simulation and evaluation separately from this per-step action computation.
- **High virtual reward and successful transfer.** A controller can maximize rewards by visiting trajectories where the learned dynamics are wrong. Measuring reward in the original environment tests whether that policy transfers.
- **This paper's world model and other uses of the term.** In this paper the world model is the trained pair V and M, learned from random-policy observations; the introduction also calls M alone the agent's “internal world model” (§1). In Doom it stands in for the game while C is trained. [RAP](src-rap-2023.md) uses the term for a frozen language model prompted to predict the next reasoning state, with no dynamics model trained. The [medical world models review](src-medical-world-models-2026.md) gives a functional definition that does not tie a world model to one model family; a trained V and M pair is one way to meet it. These are vault comparisons; this paper discusses neither work.

## Glossary terms

- **Latent vector ($`z_t`$).** A sampled low-dimensional code for the observation at time $`t`$.
- **Mixture density network (MDN).** A network that outputs parameters of a probability mixture. Here those parameters describe possible next latent observations.
- **Teacher forcing.** In training M, use the recorded sequence’s latent inputs and actions to predict what comes next.
- **Temperature ($`\tau`$).** A setting that controls randomness when drawing from the model’s predicted distribution.
- **Rollout.** One episode generated by following a policy through successive observations, actions and rewards.
- **CMA-ES.** An evolutionary optimizer that adapts its search distribution over candidate controller weights based on their fitness.

## Quotes

> “hence controlling the tradeoff between realism and exploitability” (§4.2, p. 6)

## Open Questions

- How can a world model recognize when policy search steers it into trajectories poorly covered by its training data (§4.2)?
- When a standalone VAE discards task-relevant details, how much would reward-aware representation learning help, and what would it cost in reusability (§6)?
- For environments that random play rarely explores, how could the agent collect useful new experience while retaining past skills (§6)?
