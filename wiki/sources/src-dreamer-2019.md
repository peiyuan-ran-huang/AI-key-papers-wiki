---
title: "Dream to Control: Learning Behaviors by Latent Imagination"
type: source
tags: [RL, RNN, CNN, actor-critic, world-model, latent-dynamics, continuous-control]
created: 2026-11-28
last_updated: 2026-12-17
status: cross-verified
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
audit_scope: facts-and-teaching
audited_on: 2026-12-17
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 3cbac457 + Claude FIX-1, FIX-2, FIX-3): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all two chunks CLEAN, report _meta/audit-reports/2026-12-17-1411-src-dreamer-2019.md
cross_model_verified_on: 2026-12-17
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Dream to Control: Learning Behaviors by Latent Imagination (2020)

## TL;DR

Dreamer learns a world model from experience, then uses it to train a policy on predictive rollouts in a compact state space. A learned value estimates returns beyond each rollout, and gradients through the rollout guide the policy toward actions with higher expected returns.

## 🎓 For the newcomer

- **Intuition** — An agent sees camera images, takes actions and receives rewards. Dreamer learns a compact summary of what has happened and how that summary changes after each action. It uses this model to try out sequences of actions during training. It also learns a score for continuing from a given state, so the training signal can reflect rewards that arrive after the simulated sequence ends.
- **Prerequisites** — [Policy and value learning](src-ppo-2017.md), [learned representations](../concepts/embedding-space.md), and [sampling in latent-variable models](src-vae-2013.md).
- **Analogy** — In an epidemiologic microsimulation, simulating a treatment schedule for a few intervals and assigning a projected remaining outcome at the last simulated state illustrates the rollout and its terminal value. Here the learned value concerns future decisions of Dreamer's current policy under its model. The analogy explains the computation and carries no causal identification claim.
- **Why it mattered** — Dreamer showed that a differentiable model of future internal states could train a reusable policy for long-horizon visual control. The paper compares this with PlaNet, which uses the same world model to select actions by planning online (§§5–6).

## Background

Danijar Hafner, Timothy Lillicrap, Jimmy Ba and Mohammad Norouzi describe the original Dreamer in the ICLR 2020 conference paper. This page follows the 20-page conference version with Appendices A–G. [ICLR record](https://iclr.cc/virtual_2020/poster_S1lOTC4tDS.html)

The agent sees partial observations of the environment. Real experience supplies images, actions and rewards. Sutton's Dyna architecture is cited in §2 for the three components of learning a model, learning behavior and interacting with the environment. The paper frames short-sighted action selection in terms of optimizing only the rewards inside a finite imagination horizon (§1). A compact latent state permits the agent to simulate many trajectories during training without reconstructing their images (§2).

## Method

**World model (§§2, 4 and Appendix A).** Given the previous state and action and the new observation, the representation model samples $`s_t\sim p_\theta(s_t\mid s_{t-1},a_{t-1},o_t)`$. The transition model $`q_\theta(s_t\mid s_{t-1},a_{t-1})`$ predicts a state when the new observation is unavailable. The reward model is $`q_\theta(r_t\mid s_t)`$. The paper writes $`p`$ for distributions that generate samples in the real environment and $`q`$ for their approximations used in latent imagination (§2). The letters do not match VAE notation, where $`q`$ is the encoder. The reported reconstruction model uses PlaNet's recurrent state-space model (RSSM) for dynamics, a convolutional image encoder and transposed-convolutional decoder, and a dense reward network. Its objective adds observation and reward log likelihoods and subtracts a $`\beta`$-weighted KL divergence from the representation distribution to the transition distribution (Eq. 10). The contrastive variant replaces the image reconstruction term with a state prediction given the observed image, with a contrastive term computed over the observations of the current sequence batch (Eq. 12). The paper notes that predicting pixels can require high model capacity, and that the amount of information the contrastive bound can extract efficiently is limited (McAllester and Statos, 2018). For the reward-only variant the paper prints no separate objective. It says that the model could be learned “by simply learning to predict future rewards given actions and past observations” (§4). The authors expect this to be sufficient with a large and diverse dataset. With a finite dataset, especially when rewards are sparse, they consider learning about observations that correlate with rewards likely to improve the world model.

**Imagined rollouts (§3).** The agent samples observation sequences from past experience and infers a starting state $`s_t`$ for each rollout. In imagination, actions come from the actor $`q_\phi(a_\tau\mid s_\tau)`$, which the paper calls the action model, and both transitions and rewards come from the learned model. The compact state is treated as Markovian in this imagined process. The continuous actor samples from a reparameterized tanh-transformed Gaussian. Appendix A uses straight-through gradients for categorical actions in the separate discrete experiments.

**Value targets and policy updates (§3, Eqs. 4–8).** The paper gives three estimates of the value of an imagined state. The first sums rewards to the horizon and is used in the no-value ablation (Eq. 4). The $`k`$-step estimate $`V_{\mathrm{N}}^k`$ combines the discounted rewards through step $`h-1`$ with a bootstrap through the learned value $`v_\psi`$ at $`h`$ (Eq. 5). Dreamer trains on the third, $`V_\lambda`$, an exponentially weighted average of the estimates for different $`k`$ that balances bias and variance (Eq. 6). Eqs. 5 and 6 are

```math
V_{\mathrm{N}}^k(s_\tau)=\mathbb{E}_{q_\theta,q_\phi}
\left(\sum_{n=\tau}^{h-1}\gamma^{n-\tau}r_n+\gamma^{h-\tau}v_\psi(s_h)\right),
\qquad h=\min(\tau+k,t+H).
```

```math
V_\lambda(s_\tau)=(1-\lambda)\sum_{n=1}^{H-1}\lambda^{n-1}V_{\mathrm{N}}^n(s_\tau)
+\lambda^{H-1}V_{\mathrm{N}}^H(s_\tau).
```

Both updates use $`V_\lambda`$. The critic regresses to $`V_\lambda(s_\tau)`$ at each imagined state, with the gradient stopped around this target (Eq. 8). The actor maximizes the expected sum of $`V_\lambda(s_\tau)`$ over the imagined states (Eq. 7). Its gradients pass through the differentiable predictions of actions, states, rewards and values, while the world-model parameters are fixed during behavior learning. For tasks with early termination, cumulative predicted discounts downweight later imagined contributions to both objectives (§3). When the agent interacts with the real environment, it infers the state from observations and actions, selects an action with the learned actor, adds exploration noise to it and stores the new experience in the dataset (Algorithm 1). On the continuous tasks it executes the predicted mode action with Normal(0, 0.3) exploration noise (Appendix A).

**Continuous settings (Appendix A).** The stochastic latent distributions are 30-dimensional diagonal Gaussians. Batches hold 50 sequences of length 50. Adam rates for the world model, critic and actor are $`6\times10^{-4}`$, $`8\times10^{-5}`$ and $`8\times10^{-5}`$, respectively. The KL weight is $`\beta=1`$ with clipping below 3 free nats. The listed defaults are $`H=15`$, $`\gamma=0.99`$ and $`\lambda=0.95`$. The experience dataset starts with $`S=5`$ random-action episodes.

## Results

**Continuous control (§6, Fig. 6 and Appendix G).** The paper uses 20 DeepMind Control Suite tasks selected for having non-zero image-based performance in the suite report. Observations are $`64\times64\times3`$ images, actions range from 1 to 12 dimensions, the reward range is 0 to 1, and episodes last for 1000 steps. The main continuous-control setup holds the action repeat fixed at $`R=2`$. Figure 6 describes its results as averages over 5 seeds.

**Appendix G, continuous-control scores.** The table preserves the printed average row and missing entries. A3C uses proprioceptive inputs and D4PG uses pixels, with $`10^9`$ environment steps for each. PlaNet and Dreamer use pixels and $`5\times10^6`$ steps each. The A3C and D4PG scores are taken from Tassa et al. (2018) (§6). The PlaNet results are the authors' rerun at $`R=2`$, so they differ from the scores in Hafner et al. (2018).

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

Dreamer has a higher reported average than D4PG at the listed budgets. D4PG has no reported scores for the two quadruped tasks, so the two averages cover different task sets: 18 tasks for D4PG and 20 for Dreamer. On the 18 tasks with both scores, D4PG is higher on 12 and Dreamer on 6. These counts are made from the table and are not printed in the paper. Section 6 reports below 5 hours per $`10^6`$ environment steps for the Dreamer implementation, 11 hours for PlaNet online planning and 24 hours for D4PG to reach similar performance. The paper reports a single Nvidia V100 GPU and 10 CPU cores per Dreamer training run.

**Role of the critic (§6, Figs. 4 and 7, Appendix D).** On the four tasks shown in Fig. 4, the paper finds that the value model makes Dreamer more robust to the horizon length. The long-horizon comparison reports that Dreamer outperforms the alternatives, the no-value variant and online planning with PlaNet, on 16 of 20 tasks, with 4 ties. The same paragraph calls the Appendix D plots a set of 19 tasks at horizon 20, although the appendix's Fig. 10 contains 20 labelled panels. The two counts are retained as printed. Appendix A specifies $`H=15`$ as the listed continuous-control default and the §6 comparison specifies horizon 20.

**Representation and scope (§6, Figs. 8, 9, 11 and 12, Appendices A, C, E and F).** Reconstruction worked best on most tasks in this comparison, the contrastive objective solved about half according to Fig. 8, and reward prediction alone was not sufficient in these experiments. The Fig. 11 caption adds that learning purely from rewards might require larger amounts of experience. Discrete-control experiments cover a subset of Atari games and DeepMind Lab levels with early termination, using $`H=10`$ and $`\beta=0.1`$. The paper reports successful behaviors on the selected Atari games and on the object-collection level of DeepMind Lab (Fig. 9). It also states a limit: agents that learn purely through world models “are not yet competitive in these domains” (Appendix C). The Fig. 9 caption names representation learning as a direction of future work that "could enable competitive performance across all Atari games and DMLab levels using Dreamer". The action-repeat comparison in Appendix F used a previous hyperparameter setting across 2 seeds and reports that $`R=2`$ worked best across tasks.

## Figures

[figure-extract-deferred] Raster export is deferred. Descriptions summarize the printed captions, legends and accompanying text.

Source: Hafner et al. (2020), Dream to Control: Learning Behaviors by Latent Imagination, Figs. 1–12.

- **Fig. 1** outlines learning a world model from experience and propagating value estimates back through imagined trajectories.
- **Fig. 2** shows example observations from 5 of the 20 tasks and describes challenges such as sparse rewards and contact dynamics.
- **Fig. 3** diagrams dynamics learning from experience, behavior learning in imagination and real-environment action selection.
- **Fig. 4** compares final returns by imagination horizon on four tasks for Dreamer, its no-value variant and PlaNet.
- **Fig. 5** gives reconstructions for two held-out trajectories, using the first 5 images as context and the supplied actions to predict 45 steps ahead.
- **Fig. 6** compares final continuous-control performance at the reported step budgets.
- **Fig. 7** compares behavior-learning schemes on example tasks, calling out the credit-assignment challenges of acrobot and hopper.
- **Fig. 8** compares the reconstruction, contrastive and reward-only objectives on selected continuous-control tasks.
- **Fig. 9** shows selected Atari and DeepMind Lab results for discrete control with early termination. The final performance of SimPLe ($`10^5`$ steps), DQN (Mnih et al., 2015) and Rainbow ($`2\times10^8`$ steps each), as reported by Castro et al. (2018), and of IMPALA ($`10^{10}`$ steps) is shown as a guideline.
- **Fig. 10** gives the full continuous-control learning curves for the behavior comparison, with mean and standard deviation across 5 seeds.
- **Fig. 11** gives the full objective comparison, with mean and standard deviation across 5 seeds.
- **Fig. 12** compares control frequencies in the action-repeat experiment, with bands of one standard deviation across 2 seeds.

## Key innovation

Dreamer couples finite latent rollouts with a learned state-value function that supplies a signal for what happens afterward. That value contributes a differentiable training target for the actor through the learned dynamics. Optimizing a parametric policy this way moves behavior optimization to training and lets the actor choose actions during interaction.

## Lineage

- **PlaNet and World Models.** Appendix A says: “We use the convolutional encoder and decoder networks from Ha and Schmidhuber (2018), the RSSM of Hafner et al. (2018)”. Section 6 says that PlaNet “learns the same world model as Dreamer and selects actions via online planning without an action model”. Both works supply working parts of Dreamer's world model, so they are described here as components and the `lineage:` field is empty. The paper also says that Dreamer “inherits the data-efficiency of PlaNet” (§6). What is inherited there is a measured property, not a design. The paper cites PlaNet as a 2018 arXiv preprint; it later appeared in the [ICML proceedings](https://proceedings.mlr.press/v97/hafner19a.html).
- **Dyna and actor–critic methods.** Section 2 cites Sutton for the classical three-part workflow. Section 3 credits Sutton and Barto for the value-estimation framework and uses two cited ingredients: reparameterized sampling (Kingma and Welling, 2013; Rezende et al., 2014) and the tanh-transformed Gaussian (Haarnoja et al., 2018). The paper's described contribution is the actor–critic update through imagined latent dynamics.

## Connections

- [component source](src-world-models-2018.md): Appendix A takes the convolutional encoder and decoder from Ha and Schmidhuber's arXiv preprint *World models* (2018). The linked page covers a separately titled NeurIPS 2018 paper by the same authors.
- [src-vae-2013](src-vae-2013.md) (uses) — the VAE paper (Kingma and Welling, 2013) is cited in §3 for reparameterized sampling and in §§3–4 for stochastic backpropagation.
- [src-muzero-2020](src-muzero-2020.md) (contrasts-with) — MuZero also uses a learned model for control. Dreamer discusses it as related work in §5 while directing its own computation toward training a parametric policy in imagination.
- [src-ppo-2017](src-ppo-2017.md) (contrasts-with) — PPO is named in §3 among the agents that use Reinforce gradients. Dreamer differentiates through its learned dynamics and state values.
- [related concept](../concepts/contrastive-learning.md) explains the general learning pattern used by one of the alternative world-model objectives in §4.

## Common confusions

- **Dreamer vs. World Models.** Training a policy inside a learned latent model is not new in Dreamer. The paper says that World Models learns latent dynamics in a two-stage process to evolve linear controllers in imagination (§5). The [World Models page](src-world-models-2018.md) describes that evolutionary search. Dreamer instead trains its actor with analytic gradients that pass back through the learned dynamics, while its critic is trained by regression to value targets (§§1, 3).
- **Imagination during training vs. planning during interaction.** PlaNet plans online to choose an action. Dreamer trains an action model from its imagined rollouts and executes that model in the environment during interaction.
- **Model-based vs. model-free agents.** The paper's claim is scoped: evaluated on the DeepMind Control Suite with image inputs, "Dreamer exceeds previous model-based and model-free agents in terms of data-efficiency, computation time, and final performance" (§1). It calls D4PG a strong model-free agent (§6). PlaNet, the model-based agent in the Fig. 6 comparison, learns the same world model as Dreamer and selects actions by online planning (§6). For its discrete-control tasks from Atari and DeepMind Lab, the paper notes that "agents that purely learn through world models are not yet competitive in these domains" (Appendix C, citing Kaiser et al., 2019).
- **Model learning vs. actor–critic learning.** World-model training uses observations, actions and rewards from replay. Behavior learning uses predicted rewards and states on new hypothetical trajectories branching from inferred replay states.
- **Horizon vs. time span of value.** $`H`$ limits the simulated trajectory. The value function supplies estimates of return beyond that window. The no-value behavior ablation removes this learned bootstrap.
- **Benchmark average vs. task-by-task performance.** Appendix G juxtaposes unequal sample budgets and contains missing values. Its average row describes the paper's comparison and gives no per-task guarantee.

## Glossary terms

- **World model** — here, the learned representation, transition and reward models, with which the agent can simulate experience in a latent space. Other papers use the term in other senses. In [RAP](src-rap-2023.md), for example, it means a prompted language model.
- **Imagined rollout** — a trajectory of states, actions and rewards that the world model and the actor predict over the horizon $`H`$ from an inferred replay state. It is not a full episode.
- **RSSM** — recurrent state-space model that carries information forward and represents uncertainty about the latent state. It is not one of the structured state-space models used in [Mamba](src-mamba-2023.md).
- **Representation model** — observation-conditioned inference model that estimates a latent state using the available history.
- **Latent imagination** — prediction of possible future states and rewards in the world model's internal state space.
- **Actor and critic** — a policy that proposes actions and a value model that estimates expected future return.
- **Bootstrapping** — incorporating a learned estimate of future value into the target for an earlier state. It is not the statistical bootstrap, which resamples data.
- **Action repeat** — holding a selected action for more than one environment step.

## Quotes

- “The world model is fixed while learning behaviors.” (§3, p. 5)
- “Reward prediction alone was not sufficient in our experiments.” (§6, p. 9)

## Open Questions

- Which representation objective best preserves information for control when scenes are more visually complex or rewards are sparse?
- How robust is the learned policy when model errors compound through imagined trajectories or predicted termination is inaccurate?
- When would the compute spent on training a reusable actor pay off relative to planning at each decision?
