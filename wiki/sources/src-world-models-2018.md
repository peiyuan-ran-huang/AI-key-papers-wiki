---
title: "Recurrent world models facilitate policy evolution"
type: source
tags: [RL, RNN, LSTM, VAE, MDN-RNN, CMA-ES, world-model, policy-evolution, latent-dynamics]
created: 2026-11-26
last_updated: 2026-12-14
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
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-12-14-0322-src-world-models-2018.md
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

**Builds on.** The introduction says, “We combine several key concepts from a series of papers from 1990–2015 on RNN-based world models and controllers” (§1, p. 2). The grouped references are Schmidhuber’s *Making the world differentiable* [74], *An on-line algorithm for dynamic reinforcement learning and planning in reactive environments* [75], *Reinforcement learning in markovian and non-markovian environments* [78], *A possibility for implementing curiosity and boredom in model-building neural controllers* [76], and *On learning to think* [83]. The introduction attributes the starting point to the series as a whole. The VAE, LSTM and CMA-ES are implemented components. Supplementary §A.3 compares the density head with the handwriting and SketchRNN examples, and §A.5 uses the rollout evaluation approach described in *Evolving Stable Strategies*.

**Later reception.** The [medical world models review](src-medical-world-models-2026.md) does not cite this proceedings paper by its title. Its reference list cites Ha and Schmidhuber's arXiv preprint *World models* (2018), a separately titled publication by the same authors. It cites the preprint in grouped citations for the general world-model idea, that an agent learns state transitions and imagines futures to support action selection. The review then maps that idea onto patient-state construction, clinical dynamics modelling and intervention decision support.

## Connections

- [Auto-Encoding Variational Bayes](src-vae-2013.md) is cited in §2 [42] for the encoder family used by V.
- [Long Short-Term Memory](src-lstm-1997.md) is cited in Supplementary §A.3 [7] for the recurrent component of M.
- [DQN](src-dqn-2013.md) provides a model-free control contrast. The DQN-labelled racing result in main Table 1 is Prieur’s CarRacing-v0 implementation [66], a different experiment from the linked Atari paper.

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
