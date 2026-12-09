---
title: "Dream to Control: Learning Behaviors by Latent Imagination"
type: source
tags: [RL, RNN, CNN, actor-critic, world-models, latent-dynamics, continuous-control]
created: 2026-11-28
last_updated: 2026-11-28
status: draft
sources: [hafner2020dreamer]
citation_key: hafner2020dreamer
url: https://iclr.cc/virtual_2020/poster_S1lOTC4tDS.html
year: 2020
category: rl
architecture_family: hybrid
paradigm: reinforcement-learning
key_innovation: "Train an actor and a critic on imagined latent trajectories, using state values to bootstrap beyond the rollout and gradients through the learned dynamics to update the actor."
lineage: []
task: visual-control
venue: ICLR 2020
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Dream to Control: Learning Behaviors by Latent Imagination (2020)

## TL;DR

Dreamer learns a world model from experience, then uses it to train a policy on predictive rollouts in a compact state space. A learned value estimates returns beyond each rollout, and gradients through the rollout guide the policy toward actions with higher expected returns.

## 🎓 For the newcomer

- **Intuition** — An agent sees camera images, takes actions and receives rewards. Dreamer learns a compact summary of what has happened and how that summary changes after each action. It uses this model to try out sequences of actions during training. It also learns a score for continuing from a given state, so the training signal can reflect rewards that arrive after the simulated sequence ends.
- **Prerequisites** — [Policy and value learning](src-ppo-2017.md), [learned representations](../concepts/embedding-space.md), and [sampling in latent-variable models](src-vae-2013.md).
- **Analogy** — In an epidemiologic microsimulation, simulating a treatment schedule for a few intervals and assigning a projected remaining outcome at the last simulated state illustrates the rollout and its terminal value. Here the learned value concerns future decisions of Dreamer's current policy under its model. The analogy explains the computation and carries no causal identification claim.
- **Why it mattered** — Dreamer showed that a differentiable model of future internal states could train a reusable policy for long-horizon visual control. The paper compares this with PlaNet, which uses the same world model to select actions by planning online (§§5–6).

## Background

Danijar Hafner, Timothy Lillicrap, Jimmy Ba and Mohammad Norouzi describe the original Dreamer in the ICLR 2020 conference paper. The source is the supplied 20-page conference PDF containing Appendices A–G. The conference record fixes the publication year together with the header on the local PDF. [ICLR record](https://iclr.cc/virtual_2020/poster_S1lOTC4tDS.html)

The agent sees partial observations of the environment. Real experience supplies images, actions and rewards. Sutton's Dyna architecture is cited in §2 for the three components of learning a model, learning behavior and interacting with the environment. The paper frames short-sighted action selection in terms of optimizing only the rewards inside a finite imagination horizon (§1). A compact latent state permits the agent to simulate many trajectories during training without reconstructing their images (§2).

## Method

**World model (§§2, 4 and Appendix A).** Given the previous state and action and the new observation, the representation model samples $`s_t\sim p_\theta(s_t\mid s_{t-1},a_{t-1},o_t)`$. The transition model $`q_\theta(s_t\mid s_{t-1},a_{t-1})`$ predicts a state when the new observation is unavailable. The reward model is $`q_\theta(r_t\mid s_t)`$. The reported reconstruction model uses PlaNet's recurrent state-space model (RSSM) for dynamics, a convolutional image encoder and transposed-convolutional decoder, and a dense reward network. Its objective adds observation and reward log likelihoods and subtracts a $`\beta`$-weighted KL divergence from the representation distribution to the transition distribution (Eq. 10). The contrastive variant replaces the image reconstruction term with a state prediction given the observed image, using other observations in the sequence batch for the contrastive term (Eq. 12). The reward-only variant learns from reward prediction with the latent-dynamics regularization (§4).

**Imagined rollouts (§3).** The agent samples observation sequences from past experience and infers a starting state $`s_t`$ for each rollout. In imagination, actions come from $`q_\phi(a_\tau\mid s_\tau)`$ and both transitions and rewards come from the learned model. The compact state is treated as Markovian in this imagined process. The continuous actor samples from a reparameterized tanh-transformed Gaussian. Appendix A uses straight-through gradients for categorical actions in the separate discrete experiments.

**Value targets and policy updates (§3, Eqs. 4–8).** The no-value behavior ablation sums rewards to the horizon. Dreamer's $`k`$-step target instead combines the discounted rewards through step $`h-1`$ with a bootstrap through the learned value $`v_\psi`$ at $`h`$. The two targets in Eqs. 5 and 6 are

```math
V_{\mathrm{N}}^k(s_\tau)=\mathbb{E}_{q_\theta,q_\phi}
\left(\sum_{n=\tau}^{h-1}\gamma^{n-\tau}r_n+\gamma^{h-\tau}v_\psi(s_h)\right),
\qquad h=\min(\tau+k,t+H).
```

```math
V_\lambda(s_\tau)=(1-\lambda)\sum_{n=1}^{H-1}\lambda^{n-1}V_{\mathrm{N}}^n(s_\tau)
+\lambda^{H-1}V_{\mathrm{N}}^H(s_\tau).
```

The critic regresses to these targets with their gradients stopped. The actor maximizes the sum of the targets over imagined states. Its gradients pass through the differentiable predictions of actions, states, rewards and values, while the world-model parameters are fixed during behavior learning. For tasks with early termination, cumulative predicted discounts downweight later imagined contributions to both objectives (§3). When the agent interacts with the real environment, it infers the state from observations and actions, selects an action with the learned actor and adds its new experience to the dataset (Algorithm 1).

**Continuous settings (Appendix A).** The stochastic latent distributions are 30-dimensional diagonal Gaussians. Batches hold 50 sequences of length 50. Adam rates for the world model, critic and actor are $`6\times10^{-4}`$, $`8\times10^{-5}`$ and $`8\times10^{-5}`$, respectively. The KL weight is $`\beta=1`$ with clipping below 3 free nats. The listed defaults are $`H=15`$, $`\gamma=0.99`$ and $`\lambda=0.95`$. The experience dataset starts with $`S=5`$ random-action episodes.

## Results

**Continuous control (§6, Fig. 6 and Appendix G).** The paper uses 20 DeepMind Control Suite tasks selected for having non-zero image-based performance in the suite report. Observations are $`64\times64\times3`$ images, actions range from 1 to 12 dimensions, the reward range is 0 to 1, and episodes last for 1000 steps. The main continuous-control setup holds the action repeat fixed at $`R=2`$. Figure 6 describes its results as averages over 5 seeds.

**Appendix G, continuous-control scores.** The table preserves the printed average row and missing entries. A3C uses proprioceptive inputs and D4PG uses pixels, with $`10^9`$ environment steps for each. PlaNet and Dreamer use pixels and $`5\times10^6`$ steps each. The PlaNet results are the authors' rerun at $`R=2`$.

| Task | A3C | D4PG | PlaNet | Dreamer |
|---|---:|---:|---:|---:|
| Acrobot Swingup | 41.90 | 91.70 | 3.21 | 365.26 |
| Cartpole Balance | 951.60 | 992.80 | 452.56 | 979.56 |
| Cartpole Balance Sparse | 857.40 | 1000.00 | 164.74 | 941.84 |
| Cartpole Swingup | 558.40 | 862.00 | 312.56 | 833.66 |
| Cartpole Swingup Sparse | 179.80 | 482.00 | 0.64 | 812.22 |
| Cheetah Run | 213.90 | 523.80 | 496.12 | 894.56 |
| Cup Catch | 104.70 | 980.50 | 455.98 | 962.48 |
| Finger Spin | 129.40 | 985.70 | 495.25 | 498.88 |
| Finger Turn Easy | 167.30 | 971.40 | 451.22 | 825.86 |
| Finger Turn Hard | 88.70 | 966.00 | 312.55 | 891.38 |
| Hopper Hop | 0.50 | 242.00 | 0.37 | 368.97 |
| Hopper Stand | 27.90 | 929.90 | 5.96 | 923.72 |
| Pendulum Swingup | 48.60 | 680.90 | 3.27 | 833.00 |
| Quadruped Run | — | — | 280.45 | 888.39 |
| Quadruped Walk | — | — | 238.90 | 931.61 |
| Reacher Easy | 95.60 | 967.40 | 468.50 | 935.08 |
| Reacher Hard | 39.70 | 957.10 | 187.02 | 817.05 |
| Walker Run | 191.80 | 567.20 | 626.25 | 824.67 |
| Walker Stand | 378.40 | 985.20 | 759.19 | 977.99 |
| Walker Walk | 311.00 | 968.30 | 944.70 | 961.67 |
| Average | 243.70 | 786.32 | 332.97 | 823.39 |

Dreamer has a higher reported aggregate score than D4PG at the listed budgets. The D4PG column remains higher on several individual tasks and has no reported scores for the two quadruped tasks. Section 6 reports below 5 hours per $`10^6`$ environment steps for the Dreamer implementation, 11 hours for PlaNet online planning and 24 hours for D4PG to reach similar performance. The paper reports a single Nvidia V100 GPU and 10 CPU cores per Dreamer training run.

**Role of the critic (§6, Figs. 4 and 7, Appendix D).** The value model improved robustness to the tested imagination horizons. The long-horizon comparison reports Dreamer ahead on 16 of 20 tasks with 4 ties. The same paragraph calls the Appendix D plots a set of 19 tasks at horizon 20, although the appendix's Fig. 10 contains 20 labelled panels. The two counts are retained as printed. Appendix A specifies $`H=15`$ as the listed continuous-control default and the §6 comparison specifies horizon 20.

**Representation and scope (§6, Figs. 8 and 11, Appendices A, C and F).** Reconstruction worked best on most tasks in this comparison, the contrastive objective solved about half according to Fig. 8, and reward prediction alone gave insufficient learning signal in these experiments. Discrete-control experiments cover a subset of Atari games and DeepMind Lab levels with early termination, using $`H=10`$ and $`\beta=0.1`$. They show applicability on selected tasks. Appendix C points to better representation learning as future work for broad competitiveness. The action-repeat comparison in Appendix F used a previous hyperparameter setting across 2 seeds and reports that $`R=2`$ worked best across tasks.

## Figures

[figure-extract-deferred] Raster export is deferred. Descriptions summarize the printed captions. Panel labels in the separate Fig. 10 task-count note under Results were checked against the guarded figure page.

Source: Hafner et al. (2020), Dream to Control: Learning Behaviors by Latent Imagination, Figs. 1–12.

- **Fig. 1** outlines learning a world model from experience and propagating value estimates back through imagined trajectories.
- **Fig. 2** shows example observations from 5 of the 20 tasks and describes challenges such as sparse rewards and contact dynamics.
- **Fig. 3** diagrams dynamics learning from experience, behavior learning in imagination and real-environment action selection.
- **Fig. 4** compares final returns by imagination horizon for Dreamer, its no-value variant and PlaNet.
- **Fig. 5** gives reconstructions for two held-out trajectories, using the first 5 images as context and the supplied actions to predict 45 steps ahead.
- **Fig. 6** compares final continuous-control performance at the reported step budgets.
- **Fig. 7** compares behavior-learning schemes on example tasks, calling out the credit-assignment challenges of acrobot and hopper.
- **Fig. 8** compares the reconstruction, contrastive and reward-only objectives on selected continuous-control tasks.
- **Fig. 9** shows selected Atari and DeepMind Lab results for discrete control with early termination.
- **Fig. 10** gives the full continuous-control learning curves for the behavior comparison, with mean and standard deviation across 5 seeds.
- **Fig. 11** gives the full objective comparison, with mean and standard deviation across 5 seeds.
- **Fig. 12** compares control frequencies in the action-repeat experiment, with bands of one standard deviation across 2 seeds.

## Key innovation

Dreamer couples finite latent rollouts with a learned state-value function that supplies a signal for what happens afterward. That value contributes a differentiable training target for the actor through the learned dynamics. Optimizing a parametric policy this way moves behavior optimization to training and lets the actor choose actions during interaction.

## Lineage

- **PlaNet and World Models.** Section 4 identifies the RSSM as PlaNet's. Appendix A directly attributes the convolutional encoder and decoder to Ha and Schmidhuber and the RSSM to Hafner et al. They are instantiated parts of the world model. Section 6 reports a baseline with the same world model and a different action-selection mechanism. The draft therefore records these component uses in prose and the formal derivation field is empty. [PlaNet proceedings](https://proceedings.mlr.press/v97/hafner19a.html)
- **Dyna and actor–critic methods.** Section 2 cites Sutton for the classical three-part workflow. Section 3 credits Sutton and Barto for the value-estimation framework and cites reparameterized sampling and the tanh-transformed Gaussian as ingredients. The paper's described contribution is the actor–critic update through imagined latent dynamics.

## Connections

- [component source](src-world-models-2018.md) supplies the convolutional encoder and decoder cited in Appendix A.
- [src-muzero-2020](src-muzero-2020.md) (contrasts-with) also uses a learned model for control. Dreamer discusses MuZero as related work in §5 while directing its own computation toward training a parametric policy in imagination.
- [src-ppo-2017](src-ppo-2017.md) (contrasts-with) provides a policy-gradient comparison in §3. Dreamer differentiates through its learned dynamics and state values.
- [related concept](../concepts/contrastive-learning.md) explains the general learning pattern used by one of the alternative world-model objectives in §4.

## Common confusions

- **Imagination during training vs. planning during interaction.** PlaNet plans online to choose an action. Dreamer trains an action model from its imagined rollouts and evaluates that model during interaction.
- **Model learning vs. actor–critic learning.** World-model training uses observations and rewards from replay. Behavior learning uses predicted rewards and states on new hypothetical trajectories branching from inferred replay states.
- **Horizon vs. time span of value.** $`H`$ limits the simulated trajectory. The value function supplies estimates of return beyond that window. The no-value behavior ablation removes this learned bootstrap.
- **Benchmark average vs. task-by-task performance.** Appendix G juxtaposes unequal sample budgets and contains missing values. Its average row describes the paper's comparison and gives no per-task guarantee.

## Glossary terms

- **RSSM** — recurrent state-space model that carries information forward and represents uncertainty about the latent state.
- **Representation model** — observation-conditioned inference model that estimates a latent state using the available history.
- **Latent imagination** — prediction of possible future states and rewards in the world model's internal state space.
- **Actor and critic** — a policy that proposes actions and a value model that estimates expected future return.
- **Bootstrapping** — incorporating a learned estimate of future value into the target for an earlier state.
- **Action repeat** — holding a selected action for more than one environment step.

## Quotes

- “The world model is fixed while learning behaviors.” (§3, p. 5)
- “Reward prediction alone was not sufficient in our experiments.” (§6, p. 9)

## Open Questions

- Which representation objective best preserves information for control when scenes are more visually complex or rewards are sparse?
- How robust is the learned policy when model errors compound through imagined trajectories or predicted termination is inaccurate?
- When would the compute spent on training a reusable actor pay off relative to planning at each decision?

