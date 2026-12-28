---
title: "Proximal policy optimization algorithms (PPO)"
type: source
tags: [RL, PPO, TRPO, policy-gradient, actor-critic, on-policy, clipped-surrogate, advantage-estimation, continuous-control, Atari]
created: 2026-06-25
last_updated: 2026-12-27
status: cross-verified
sources: [schulman2017ppo]
citation_key: schulman2017ppo
arxiv_id: "1707.06347"
year: 2017
category: rl
architecture_family: other
paradigm: reinforcement-learning
key_innovation: "A first-order policy-gradient method whose clipped-probability-ratio surrogate objective ($L^{CLIP}$) attains much of TRPO's reliable, stable policy improvement while being far simpler to implement and allowing multiple epochs of minibatch SGD on each batch of sampled data."
lineage: [kakade2002cpi, schulman2015trpo]
task: continuous-control
venue: "arXiv (1707.06347)"
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Proximal Policy Optimization Algorithms (2017)

## TL;DR
PPO is a family of **on-policy policy-gradient** reinforcement-learning methods that get most of the stability and reliability of **trust region policy optimization (TRPO)** while using only **first-order optimization** and being far simpler to implement. Its core is a novel **clipped surrogate objective** ($`L^{CLIP}`$): the probability ratio between the new and old policy is clipped to a small interval $`[1-\epsilon, 1+\epsilon]`$ (e.g. $`\epsilon = 0.2`$), and the algorithm takes the **minimum** of the clipped and unclipped terms, forming a **pessimistic (lower-bound) estimate** of policy performance that removes the incentive to take destructively large policy steps. This lets PPO run **multiple epochs of minibatch stochastic gradient ascent on the same batch** of sampled data — unlike standard policy gradients, which do one update per sample. On the simulated robot tasks (MuJoCo) PPO outperforms the methods it is compared with "on almost all the continuous control environments"; on Atari it performs "significantly better (in terms of sample complexity) than A2C and similarly to ACER though it is much simpler."

## 🎓 For the newcomer

- **Intuition** — A reinforcement-learning agent has a **policy** (a rule for choosing actions) and wants to improve it from the experience it collects. The classic "policy gradient" recipe nudges the policy in the direction that made good actions more likely — but it is fragile: take too big a step and the policy can collapse, and the standard recipe makes only **one** update for each piece of data, because going over the same data several times often leads to destructively large policy updates. An earlier method, **TRPO**, fixed the "don't step too far" problem with a mathematically heavy constrained optimization (a hard limit on how much the policy's action-distribution may change, solved with second-order machinery). PPO's contribution is a **simpler replacement** that, in the words of the abstract, has "some of the benefits" of TRPO. Define the **probability ratio** $`r_t(\theta) = \pi_{\text{new}}(a_t\mid s_t) / \pi_{\text{old}}(a_t\mid s_t)`$ — how much more (or less) likely the *updated* policy makes the action that was actually taken. PPO **clips** this ratio *inside the objective* — capping its contribution once the ratio leaves $`[1-\epsilon, 1+\epsilon]`$ — and takes the **minimum** of the clipped and unclipped objective. (The policy's actual ratio can still drift past the bound; what the clip removes is the *incentive* to push it further; the paper gives no formal guarantee for the clipped version.) The effect: once an update would move the policy "too far" in the rewarding direction, the objective flattens out and stops pushing — so the update is self-limiting. Because the objective stops rewarding large moves, PPO can make **several gradient-ascent passes** over each batch of data, which uses the data better, and it needs only first-order gradients (ordinary SGD/Adam) plus a "few lines of code change to a vanilla policy gradient implementation."
- **Prerequisites** — reinforcement learning (an agent maximising long-run reward by trial and error) and the policy / value-function distinction; **policy-gradient methods** (optimising a parameterised policy directly, rather than a value function as in [DQN](src-dqn-2013.md)); the **advantage function** $`A_t`$ (how much better an action was than the policy's average from that state) and its estimation via **generalized advantage estimation (GAE)**; the **actor–critic** pattern (a policy "actor" plus a learned value "critic"); **KL divergence** (a measure of how much two probability distributions differ); and stochastic gradient ascent (SGD / [Adam](src-adam-2014.md)).
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **Clipped probability ratio ↔ truncating (capping) inverse-probability weights in causal inference.** The ratio $`r_t(\theta) = \pi_{\text{new}}/\pi_{\text{old}}`$ has the form of an **importance-sampling weight** (this page's remark; the paper does not use the term): it re-weights actions sampled under the old policy to form a local stand-in for the performance of the new one, without correcting for the different states that the new policy would visit — much as an **inverse-probability-of-treatment weight (IPTW)** re-weights an observational sample (collected under one treatment-assignment mechanism) to mimic a target population. In both worlds, a few **extreme** weights can blow up the variance and let one observation dominate, so a standard remedy is to **truncate** the weights, that is, to set those beyond a limit to that limit. PPO's $`\text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)`$ is a similar kind of bounded weight. *(It is an analogy: PPO clips inside a `min` whose purpose is to constrain how far the **policy** moves — a trust-region intent — whereas IPTW truncation is purely a bias–variance trade-off on an estimator; and PPO's weights start at 1 for every freshly collected batch.)*
  - **The `min` of clipped and unclipped (a "pessimistic lower bound") ↔ reporting the more conservative of two estimates.** Taking the minimum so the objective is a lower bound on the unclipped objective is loosely like a **conservative / worst-case** reporting choice — e.g. presenting the lower edge of a sensitivity analysis rather than the optimistic point estimate, so you never act on an over-stated gain. *(Analogy only: PPO's bound is per-timestep-term and is about the optimisation target, not a confidence interval.)*
- **Why it mattered** — Within this paper, PPO's claimed advance is empirical (better than the compared online policy-gradient methods on continuous control; better sample complexity than A2C on Atari, that is, less experience needed for a given performance) and practical (TRPO-like reliability with a fraction of the implementation complexity), and it works across both continuous control (robot locomotion) and discrete Atari with the **same algorithm** (with other hyperparameters for each domain, Tables 3/5). The paper set out to find a method that is "scalable …, data efficient, and robust"; by robust it means "successful on a variety of problems without hyperparameter tuning". *External context, not claimed in this 2017 paper:* PPO went on to become the **default workhorse of deep reinforcement learning** — robust, few hyperparameters to tune, scaling to large models and many parallel actors — and later the standard optimiser in **reinforcement learning from human feedback (RLHF)** used to fine-tune instruction-following large language models, a major reason it is so widely known today.

## Background
Several approaches existed for reinforcement learning with neural-network function approximators. The paper names the "leading contenders" as **deep Q-learning** [Mni+15], **"vanilla" policy gradient methods** [Mni+16], and **trust region / natural policy gradient methods** [Sch+15b]. It argues each falls short of being simultaneously **scalable** (to large models and parallel implementations), **data efficient**, and **robust** (successful across many problems without per-problem hyperparameter tuning):

- **Q-learning** (with function approximation) "fails on many simple problems and is poorly understood." (A footnote qualifies this: while DQN works well on discrete-action game environments like the Arcade Learning Environment [Bel+15], it had not been demonstrated to work well on continuous-control benchmarks such as those in OpenAI Gym [Bro+16] / Duan et al. [Dua+16].)
- **Vanilla policy gradient** methods have "poor data effiency [sic] and robustness."
- **TRPO** is "relatively complicated, and is not compatible with architectures that include noise (such as dropout) or parameter sharing (between the policy and value function, or with auxiliary tasks)."

The paper's goal: an algorithm that "attains the data efficiency and reliable performance of TRPO, while using only first-order optimization," via a **novel objective with clipped probability ratios** that forms a pessimistic (lower-bound) estimate of policy performance. Optimisation alternates between **sampling data from the policy** and **several epochs of optimisation on the sampled data**.

## Method

### Policy-gradient and trust-region background (Section 2)
The most common policy-gradient estimator (Eq. 1) is

```math
\hat{g} = \hat{\mathbb{E}}_t\!\left[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right]
```

where $`\pi_\theta`$ is a stochastic policy and $`\hat{A}_t`$ is an estimator of the **advantage function** at timestep $`t`$; $`\hat{\mathbb{E}}_t[\dots]`$ is the empirical average over a finite batch in an algorithm that alternates sampling and optimisation. Automatic-differentiation implementations obtain $`\hat{g}`$ by differentiating the objective (Eq. 2):

```math
L^{PG}(\theta) = \hat{\mathbb{E}}_t\!\left[\log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right]
```

Performing **multiple steps** of optimisation on $`L^{PG}`$ using the same trajectory "is not well-justified, and empirically it often leads to destructively large policy updates." The paper does not show these results; it says that they were similar to or worse than the "no clipping or penalty" setting of Table 1.

**TRPO** (Eqs. 3–4) maximises a "surrogate" objective subject to a constraint on the policy-update size:

```math
\max_\theta\ \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}\hat{A}_t\right] \quad\text{subject to}\quad \hat{\mathbb{E}}_t\!\left[\mathrm{KL}\!\left[\pi_{\theta_{\text{old}}}(\cdot\mid s_t),\,\pi_\theta(\cdot\mid s_t)\right]\right] \le \delta
```

solved approximately with the conjugate-gradient algorithm after a linear approximation to the objective and a quadratic approximation to the constraint. The theory actually suggests a **penalty** rather than a constraint (Eq. 5):

```math
\max_\theta\ \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}\hat{A}_t - \beta\,\mathrm{KL}\!\left[\pi_{\theta_{\text{old}}}(\cdot\mid s_t),\,\pi_\theta(\cdot\mid s_t)\right]\right]
```

but TRPO uses a hard constraint because "it is hard to choose a single value of $`\beta`$ that performs well across different problems — or even within a single problem." For a first-order algorithm that emulates the monotonic improvement of TRPO, the paper says, experiments show that a fixed $`\beta`$ with SGD is not sufficient; additional modifications are required.

### Clipped surrogate objective (Section 3) — the main contribution
Let the **probability ratio** be $`r_t(\theta) = \dfrac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}`$, so $`r(\theta_{\text{old}}) = 1`$. TRPO maximises the "conservative policy iteration" surrogate (Eq. 6; the superscript $`CPI`$ refers to conservative policy iteration [KL02]):

```math
L^{CPI}(\theta) = \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}\hat{A}_t\right] = \hat{\mathbb{E}}_t\!\left[r_t(\theta)\,\hat{A}_t\right]
```

Without a constraint, maximising $`L^{CPI}`$ would lead to an excessively large policy update. The **proposed main objective** (Eq. 7) is:

```math
L^{CLIP}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\left(r_t(\theta)\hat{A}_t,\ \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
```

where $`\epsilon`$ is a hyperparameter, "say, $`\epsilon = 0.2`$." The motivation: the first term inside the `min` is $`L^{CPI}`$; the second term **clips the probability ratio**, removing the incentive to move $`r_t(\theta)`$ outside $`[1-\epsilon, 1+\epsilon]`$; taking the **minimum** of the clipped and unclipped objective makes the final objective a **lower bound (pessimistic bound)** on the unclipped objective. "With this scheme, we only ignore the change in probability ratio when it would make the objective improve, and we include it when it makes the objective worse." $`L^{CLIP}(\theta) = L^{CPI}(\theta)`$ to first order around $`\theta_{\text{old}}`$ (where $`r=1`$), but they diverge as $`\theta`$ moves away. The probability ratio is clipped at $`1-\epsilon`$ or $`1+\epsilon`$ depending on whether the advantage is **positive or negative** (Figure 1). Figure 2 shows $`L^{CLIP}`$ is a lower bound on $`L^{CPI}`$ with a penalty for too-large a policy update.

### Adaptive KL penalty coefficient (Section 4) — an alternative baseline
An alternative (or addition) to clipping is a **KL-penalty** with an **adaptively-tuned coefficient** targeting a desired KL value $`d_{\text{targ}}`$ each update. "In our experiments, we found that the KL penalty performed worse than the clipped surrogate objective, however, we've included it here because it's an important baseline." Each policy update:

1. Using several epochs of minibatch SGD, optimise the KL-penalised objective (Eq. 8):

```math
L^{KLPEN}(\theta) = \hat{\mathbb{E}}_t\!\left[\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\text{old}}}(a_t\mid s_t)}\hat{A}_t - \beta\,\mathrm{KL}\!\left[\pi_{\theta_{\text{old}}}(\cdot\mid s_t),\,\pi_\theta(\cdot\mid s_t)\right]\right]
```

2. Compute $`d = \hat{\mathbb{E}}_t\!\left[\mathrm{KL}\!\left[\pi_{\theta_{\text{old}}}(\cdot\mid s_t),\,\pi_\theta(\cdot\mid s_t)\right]\right]`$:
   - If $`d < d_{\text{targ}}/1.5`$, then $`\beta \leftarrow \beta/2`$
   - If $`d > d_{\text{targ}} \times 1.5`$, then $`\beta \leftarrow \beta \times 2`$

The updated $`\beta`$ is used for the next update. Occasionally the KL divergence of an update differs significantly from the target; the paper calls such updates rare and says that $`\beta`$ quickly adjusts. The constants 1.5 and 2 are heuristic but the algorithm "is not very sensitive to them"; the initial $`\beta`$ is "not important in practice because the algorithm quickly adjusts it."

### Full objective and algorithm (Section 5)
The surrogate losses require only a minor change to a typical policy-gradient implementation (construct $`L^{CLIP}`$ or $`L^{KLPEN}`$ instead of $`L^{PG}`$, and perform multiple steps of SGA). Most techniques for variance-reduced advantage estimates use a **learned state-value function** $`V(s)`$ — e.g. **generalized advantage estimation (GAE)** [Sch+15a] or the finite-horizon estimators in [Mni+16]. If the network **shares parameters** between policy and value function, the loss must combine the policy surrogate and a **value-function error term**, optionally augmented with an **entropy bonus** for exploration [Wil92; Mni+16] (Eq. 9):

```math
L^{CLIP+VF+S}_t(\theta) = \hat{\mathbb{E}}_t\!\left[L^{CLIP}_t(\theta) - c_1 L^{VF}_t(\theta) + c_2 S[\pi_\theta](s_t)\right]
```

where $`c_1, c_2`$ are coefficients, $`S`$ is an entropy bonus, and $`L^{VF}_t`$ is a squared-error loss $`\left(V_\theta(s_t) - V^{\text{targ}}_t\right)^2`$.

One implementation style (popularised in [Mni+16], well-suited to recurrent networks) runs the policy for $`T`$ timesteps (with $`T`$ much less than the episode length) and uses the collected samples for an update, requiring an advantage estimator that does not look beyond timestep $`T`$. The estimator of [Mni+16] (Eq. 10) is:

```math
\hat{A}_t = -V(s_t) + r_t + \gamma r_{t+1} + \dots + \gamma^{T-t+1} r_{T-1} + \gamma^{T-t} V(s_T)
```

Here $`r_t`$, written without $`(\theta)`$, is the **reward** received at step $`t`$, not the probability ratio $`r_t(\theta)`$; the paper uses the same letter for both.

Generalising, a **truncated version of GAE** (Eq. 11), which reduces to Eq. 10 when $`\lambda = 1`$:

```math
\hat{A}_t = \delta_t + (\gamma\lambda)\delta_{t+1} + \dots + (\gamma\lambda)^{T-t+1}\delta_{T-1}, \qquad \text{where}\quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) \quad (\text{Eq. 12})
```

*(Page note: the exponent $`T-t+1`$ stands so in the paper, in both equations; by the pattern of the sums it should be $`T-t-1`$. The step error $`\delta_t`$ is not the KL limit $`\delta`$ of TRPO above.)*

**Algorithm 1 — PPO, Actor-Critic Style.** Each iteration, each of $`N`$ (parallel) actors, here copies that collect data with the same policy, collects $`T`$ timesteps of data; the surrogate loss is constructed on these $`NT`$ timesteps and optimised with minibatch SGD (or, usually for better performance, **Adam** [KB14]) for $`K`$ epochs:

```
for iteration = 1, 2, … do
    for actor = 1, 2, …, N do
        Run policy π_θold in environment for T timesteps
        Compute advantage estimates Â_1, …, Â_T
    end for
    Optimize surrogate L wrt θ, with K epochs and minibatch size M ≤ NT
    θ_old ← θ
end for
```

## Results

### 6.1 Comparison of surrogate objectives (Table 1)
Several surrogate-objective variants were compared:
- **No clipping or penalty:** $`L_t(\theta) = r_t(\theta)\hat{A}_t`$
- **Clipping:** $`L_t(\theta) = \min\!\left(r_t(\theta)\hat{A}_t,\ \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)`$
- **KL penalty (fixed or adaptive):** $`L_t(\theta) = r_t(\theta)\hat{A}_t - \beta\,\mathrm{KL}[\pi_{\theta_{\text{old}}}, \pi_\theta]`$

*(The published Section 6.1 "Clipping" line contains a misplaced parenthesis — `clip(rt(θ)), 1 − ε, 1 + ε)` — a typo for the intended Eq. 7 form shown above; reproduced here in corrected form.)* They also tried **clipping in log space** but "found the performance to be no better."

Benchmark: **7 simulated robotics tasks** in OpenAI Gym [Bro+16] using the **MuJoCo** physics engine [TET12] — *HalfCheetah, Hopper, InvertedDoublePendulum, InvertedPendulum, Reacher, Swimmer, and Walker2d, all "-v1"* — with **one million timesteps** of training each. The policy is a **fully-connected MLP with two hidden layers of 64 units and tanh nonlinearities**, outputting the mean of a Gaussian distribution with variable standard deviations [Sch+15b; Dua+16]; parameters are **not shared** between policy and value function (so $`c_1`$ is irrelevant) and **no entropy bonus** is used. Each algorithm ran on all 7 environments with **3 random seeds** each; each run scored by the **average total reward of the last 100 episodes**; scores shifted/scaled per environment so the random policy scores 0 and the best result scores 1, then **averaged over 21 runs** into a single scalar per setting.

**Table 1 — Results from continuous control benchmark.** Average normalized scores (over 21 runs of the algorithm, on 7 environments) for each algorithm / hyperparameter setting. $`\beta`$ was initialized at 1.

| Algorithm / setting | Avg. normalized score |
|---|---|
| No clipping or penalty | −0.39 |
| Clipping, $`\epsilon = 0.1`$ | 0.76 |
| **Clipping, $`\epsilon = 0.2`$** | **0.82** |
| Clipping, $`\epsilon = 0.3`$ | 0.70 |
| Adaptive KL $`d_{\text{targ}} = 0.003`$ | 0.68 |
| Adaptive KL $`d_{\text{targ}} = 0.01`$ | 0.74 |
| Adaptive KL $`d_{\text{targ}} = 0.03`$ | 0.71 |
| Fixed KL, $`\beta = 0.3`$ | 0.62 |
| Fixed KL, $`\beta = 1.`$ | 0.71 |
| Fixed KL, $`\beta = 3.`$ | 0.72 |
| Fixed KL, $`\beta = 10.`$ | 0.69 |

*(Best score in **bold** per the source — Clipping with $`\epsilon = 0.2`$, score 0.82.)* The score is negative for the no-clipping/no-penalty setting because on one environment (half cheetah) it leads to a very negative score, worse than the initial random policy.

### 6.2 Comparison to other algorithms in the continuous domain (Figure 3)
PPO (with the clipped objective, $`\epsilon = 0.2`$, hyperparameters from §6.1) was compared against tuned implementations of: **trust region policy optimization (TRPO)** [Sch+15b], **cross-entropy method (CEM)** [SL06], **vanilla policy gradient with adaptive stepsize**, **A2C** [Mni+16], and **A2C with trust region** [Wan+16]. (A2C = advantage actor critic, a synchronous version of A3C "which we found to have the same or better performance than the asynchronous version.") "We see that PPO outperforms the previous methods on almost all the continuous control environments." (Figure 3 — learning curves on the 7 MuJoCo environments, training for one million timesteps.)

### 6.3 Showcase: humanoid running and steering (Figures 4–5)
To showcase high-dimensional continuous control, PPO was trained on three **3D humanoid** tasks (using Roboschool): (1) **RoboschoolHumanoid** — forward locomotion only; (2) **RoboschoolHumanoidFlagrun** — the target position is randomly varied every 200 timesteps or whenever the goal is reached; (3) **RoboschoolHumanoidFlagrunHarder** — the robot is pelted by cubes and needs to get up off the ground. In concurrent work, Heess et al. [Hee+17] used the **adaptive-KL variant** of PPO (§4) to learn locomotion policies for 3D robots. (Learning curves in Figure 4; still frames in Figure 5; hyperparameters in Table 4.)

### 6.4 Comparison on the Atari domain (Table 2)
PPO was run on the Arcade Learning Environment [Bel+15] against well-tuned implementations of **A2C** [Mni+16] and **ACER** (actor-critic with experience replay, which also learns from stored older data) [Wan+16]. All three used the **same policy network architecture as [Mni+16]**; PPO's hyperparameters are in Table 5; the other two were tuned to maximise performance on this benchmark. Two scoring metrics were considered: **(1) average reward per episode over the entire training period** (favours fast learning) and **(2) average reward per episode over the last 100 episodes of training** (favours final performance). Results and learning curves for all 49 games are in Appendix B; Table 2 reports the number of games "won" by each algorithm (the victor computed by averaging the scoring metric across three trials).

**Table 2 — Number of games "won" by each algorithm** (scoring metric averaged across three trials).

| Scoring metric | A2C | ACER | PPO | Tie |
|---|---|---|---|---|
| (1) avg. episode reward over all of training | 1 | 18 | **30** | 0 |
| (2) avg. episode reward over last 100 episodes | 1 | **28** | 19 | 1 |

*(Row winner — the algorithm that "won" the most games on that metric — shown in **bold** per the source: PPO under metric (1), ACER under metric (2).)*

### Hyperparameters (Appendix A, Tables 3–5)

**Table 3 — PPO hyperparameters for the MuJoCo 1-million-timestep benchmark.**

| Hyperparameter | Value |
|---|---|
| Horizon ($`T`$) | 2048 |
| Adam stepsize | $`3 \times 10^{-4}`$ |
| Num. epochs | 10 |
| Minibatch size | 64 |
| Discount ($`\gamma`$) | 0.99 |
| GAE parameter ($`\lambda`$) | 0.95 |

**Table 4 — PPO hyperparameters for the Roboschool experiments.** (Adam stepsize was adjusted based on the target value of the KL divergence.)

| Hyperparameter | Value |
|---|---|
| Horizon ($`T`$) | 512 |
| Adam stepsize | $`*`$ |
| Num. epochs | 15 |
| Minibatch size | 4096 |
| Discount ($`\gamma`$) | 0.99 |
| GAE parameter ($`\lambda`$) | 0.95 |
| Number of actors | 32 (locomotion), 128 (flagrun) |
| Log stdev. of action distribution | LinearAnneal(−0.7, −1.6) |

**Table 5 — PPO hyperparameters used in the Atari experiments.** ($`\alpha`$ is linearly annealed from 1 to 0 over the course of learning.)

| Hyperparameter | Value |
|---|---|
| Horizon ($`T`$) | 128 |
| Adam stepsize | $`2.5 \times 10^{-4} \times \alpha`$ |
| Num. epochs | 3 |
| Minibatch size | $`32 \times 8`$ |
| Discount ($`\gamma`$) | 0.99 |
| GAE parameter ($`\lambda`$) | 0.95 |
| Number of actors | 8 |
| Clipping parameter $`\epsilon`$ | $`0.1 \times \alpha`$ |
| VF coeff. $`c_1`$ (Eq. 9) | 1 |
| Entropy coeff. $`c_2`$ (Eq. 9) | 0.01 |

### Appendix B — performance on more Atari games (Table 6)
Appendix B compares PPO against A2C (and ACER) on a larger collection of **49 Atari games** (Figure 6 shows learning curves for each of three random seeds; Table 6 shows mean performance).

**Table 6 — Mean final scores (last 100 episodes) of PPO and A2C on Atari games after 40M game frames (10M timesteps).** *(The source caption reads "PPO and A2C" but the table reports three columns — A2C, ACER, PPO — a minor caption discrepancy; values transcribed verbatim. In the source the per-game best score (row maximum) is shown in **bold**; reproduced here by bolding the cell the source bolds. In Pong, where ACER and PPO both show 20.7, the source bolds only ACER.)*

| Game | A2C | ACER | PPO |
|---|---|---|---|
| Alien | 1141.7 | 1655.4 | **1850.3** |
| Amidar | 380.8 | **827.6** | 674.6 |
| Assault | 1562.9 | 4653.8 | **4971.9** |
| Asterix | 3176.3 | **6801.2** | 4532.5 |
| Asteroids | 1653.3 | **2389.3** | 2097.5 |
| Atlantis | 729265.3 | 1841376.0 | **2311815.0** |
| BankHeist | 1095.3 | 1177.5 | **1280.6** |
| BattleZone | 3080.0 | 8983.3 | **17366.7** |
| BeamRider | 3031.7 | **3863.3** | 1590.0 |
| Bowling | 30.1 | 33.3 | **40.1** |
| Boxing | 17.7 | **98.9** | 94.6 |
| Breakout | 303.0 | **456.4** | 274.8 |
| Centipede | 3496.5 | **8904.8** | 4386.4 |
| ChopperCommand | 1171.7 | **5287.7** | 3516.3 |
| CrazyClimber | 107770.0 | **132461.0** | 110202.0 |
| DemonAttack | 6639.1 | **38808.3** | 11378.4 |
| DoubleDunk | −16.2 | **−13.2** | −14.9 |
| Enduro | 0.0 | 0.0 | **758.3** |
| FishingDerby | 20.6 | **34.7** | 17.8 |
| Freeway | 0.0 | 0.0 | **32.5** |
| Frostbite | 261.8 | 285.6 | **314.2** |
| Gopher | 1500.9 | **37802.3** | 2932.9 |
| Gravitar | 194.0 | 225.3 | **737.2** |
| IceHockey | −6.4 | −5.9 | **−4.2** |
| Jamesbond | 52.3 | 261.8 | **560.7** |
| Kangaroo | 45.3 | 50.0 | **9928.7** |
| Krull | **8367.4** | 7268.4 | 7942.3 |
| KungFuMaster | 24900.3 | **27599.3** | 23310.3 |
| MontezumaRevenge | 0.0 | 0.3 | **42.0** |
| MsPacman | 1626.9 | **2718.5** | 2096.5 |
| NameThisGame | 5961.2 | **8488.0** | 6254.9 |
| Pitfall | −55.0 | **−16.9** | −32.9 |
| Pong | 19.7 | **20.7** | 20.7 |
| PrivateEye | 91.3 | **182.0** | 69.5 |
| Qbert | 10065.7 | **15316.6** | 14293.3 |
| Riverraid | 7653.5 | **9125.1** | 8393.6 |
| RoadRunner | 32810.0 | **35466.0** | 25076.0 |
| Robotank | 2.2 | 2.5 | **5.5** |
| Seaquest | 1714.3 | **1739.5** | 1204.5 |
| SpaceInvaders | 744.5 | **1213.9** | 942.5 |
| StarGunner | 26204.0 | **49817.7** | 32689.0 |
| Tennis | −22.2 | −17.6 | **−14.8** |
| TimePilot | 2898.0 | 4175.7 | **4342.0** |
| Tutankham | 206.8 | **280.8** | 254.4 |
| UpNDown | 17369.8 | **145051.4** | 95445.0 |
| Venture | 0.0 | 0.0 | 0.0 |
| VideoPinball | 19735.9 | **156225.6** | 37389.0 |
| WizardOfWor | 859.0 | 2308.3 | **4185.3** |
| Zaxxon | 16.3 | 29.0 | **5008.7** |

*(Pong: A2C 19.7, ACER 20.7, PPO 20.7 — ACER and PPO display the same rounded 20.7, but the source bolds only ACER, presumably because its unrounded score is higher; the paper does not say so. Venture: all three score 0.0, so no maximum is bolded.)*

### Conclusion (Section 7)
PPO is "a family of policy optimization methods that use multiple epochs of stochastic gradient ascent to perform each policy update." These methods "have the stability and reliability of trust-region methods but are much simpler to implement, requiring only few lines of code change to a vanilla policy gradient implementation, applicable in more general settings (for example, when using a joint architecture for the policy and value function), and have better overall performance."

## Figures
*Figures pending backfill — the paper's six figures (the clipped-objective schematic, the surrogate-objective interpolation plot, the MuJoCo algorithm-comparison curves, the 3D-humanoid learning curves, the humanoid still frames, and the 49-game Atari comparison curves) will be extracted, visually verified, and embedded with attribution captions in a dedicated pass. The headline quantitative content (Table 1 surrogate-objective scores, Table 2 Atari games-won, Tables 3–5 hyperparameters, Table 6 per-game Atari scores) is transcribed inline in **## Results**.*

Two figures carry conceptual (non-numeric) intuition worth noting from the text:
- **Figure 1** plots one term (a single timestep) of $`L^{CLIP}`$ as a function of the probability ratio $`r`$, separately for **positive advantages** ($`A>0`$, left) and **negative advantages** ($`A<0`$, right); the red dot marks the optimisation start at $`r=1`$, and the ratio is clipped at $`1+\epsilon`$ (when $`A>0`$) or $`1-\epsilon`$ (when $`A<0`$). $`L^{CLIP}`$ sums many such terms. Source: Schulman et al. (2017), Proximal Policy Optimization Algorithms, Fig 1.
- **Figure 2** interpolates between the initial policy $`\theta_{\text{old}}`$ and the policy after one PPO iteration: the updated policy has a **KL divergence of about 0.02** from the initial policy, and "this is the point at which $`L^{CLIP}`$ is maximal" — illustrating that $`L^{CLIP}`$ is a lower bound on $`L^{CPI}`$ with a penalty for too-large an update. (First policy update on the Hopper-v1 problem.) Source: Schulman et al. (2017), Proximal Policy Optimization Algorithms, Fig 2.

## Key innovation
The **clipped surrogate objective** $`L^{CLIP}`$. By clipping the policy's probability ratio $`r_t(\theta)`$ to $`[1-\epsilon, 1+\epsilon]`$ and taking the **minimum** of the clipped and unclipped terms, PPO builds a **pessimistic lower bound** on policy performance that removes the incentive for destructively large policy updates — aiming at TRPO's reliable improvement using only **first-order optimisation**, with no hard KL constraint, no conjugate-gradient / second-order machinery, and only a few lines of change to a vanilla policy-gradient implementation. The objective permits **multiple epochs of minibatch SGD on each batch of sampled data**, where standard policy gradient methods "perform one gradient update per data sample". The paper also describes an **adaptive KL-penalty** variant (a tuned-$`\beta`$ alternative that performed worse but serves as an important baseline). When policy and value function share a network, it combines the surrogate with a value-function error term and, optionally, an entropy bonus "as suggested in past work" (Eq. 9).

## Lineage

**Grew out of**

- Kakade, 2002, Approximately optimal approximate reinforcement learning (conservative policy iteration) (`kakade2002cpi`; method; no page here). For: Clipped surrogate objective. Kept: The surrogate objective L^CPI, which is the first term inside the minimum of the clipped objective. Changed: A second term with the clipped probability ratio is added and the smaller of the two is taken, which gives a lower bound on L^CPI. “The superscript CP I refers to conservative policy iteration \[KL02\], where this objective was proposed.” (PDF p. 3)
- Schulman, 2015, Trust region policy optimization (TRPO) (`schulman2015trpo`; method; no page here). For: Proximal policy optimization (PPO), a family of policy gradient methods. Kept: The surrogate objective (probability ratio times advantage) and the aim of keeping each policy update small, so that improvement stays reliable. Changed: The hard constraint on the policy change is given up; the ratio is clipped inside the objective, so that ordinary gradient steps over several epochs suffice. “introducing an algorithm that attains the data efficiency and reliable performance of TRPO, while using only first-order optimization” (PDF p. 1)

**Source not named**

- PPO as a family of policy gradient methods: the paper explains the class in section 2.1 without a reference for its origin.

**Led to**

- [InstructGPT](src-instructgpt-2022.md) (method)

## Connections

- [src-adam-2014](src-adam-2014.md) (uses) Adam: PPO usually optimises its objective with the Adam optimiser rather than with plain stochastic gradient descent, because this performs better.
- policy-gradient (applies) Policy gradient: PPO is presented as a new family of policy gradient methods. Standard ones make one gradient update for each data sample; the clipped objective of PPO allows several rounds of updates on the same data.
- reinforcement-learning (applies) Reinforcement learning: PPO is a reinforcement learning algorithm: it alternates between letting the current policy act in an environment and improving the policy on the data collected in this way.
- [src-dqn-2013](src-dqn-2013.md) (cites) DQN: PPO cites the later DQN paper, Human-level control through deep reinforcement learning (2015), as a leading approach and notes that DQN works well on Atari but had yet to show good results on continuous control tasks.
- [src-alphago-2016](src-alphago-2016.md) (related) AlphaGo: Both papers improve a policy network by policy gradient reinforcement learning. AlphaGo does so through games of self-play and joins the network with a tree search for Go; PPO is a general algorithm, tested on simulated robots and Atari games.
- kl-divergence (related) KL divergence: In a second version of PPO, the KL divergence between the old and the new policy is penalised, and the strength of the penalty is adapted during training. The paper finds that this performs worse than its clipped objective.
- value-function (related) Value function: A learned value function can help estimate how much better an action is than expected. When PPO shares a network between the policy and value function, the training objective also penalises errors in the value estimates.
- [src-instructgpt-2022](src-instructgpt-2022.md) (led-to) InstructGPT: A later paper whose core contribution grew out of this one.
- [src-deepseek-r1-2025](src-deepseek-r1-2025.md) (later-work) DeepSeek-R1: A later paper that sets itself beside this work.
- [src-dpo-2023](src-dpo-2023.md) (later-work) DPO: A later paper that sets itself beside this work.
- [src-dreamer-2019](src-dreamer-2019.md) (later-work) Dreamer: A later paper that sets itself beside this work.
- [src-weight-space-programming-2026](src-weight-space-programming-2026.md) (later-work) Weight-space programming: A later paper that takes something from this work into its own.

## Common confusions
- **PPO vs TRPO.** TRPO enforces a **hard KL constraint** on the policy update and solves a constrained problem with **conjugate gradient** (second-order, complex, incompatible with dropout/parameter-sharing). PPO replaces this with a **first-order clipped objective** (or an adaptive KL **penalty**), getting similar reliability far more simply. Both aim at keeping each update of the policy small.
- **PPO-Clip vs PPO-Penalty.** The paper proposes **two** variants: the **clipped surrogate** $`L^{CLIP}`$ (the main method; performed best, $`\epsilon = 0.2`$) and the **adaptive KL-penalty** $`L^{KLPEN}`$ (an important baseline that "performed worse than the clipped surrogate objective"). In general usage today (not a statement of the paper) "PPO" mostly means **PPO-Clip**.
- **On-policy, not off-policy** (this page's explanation; the paper does not use the two terms). PPO's "multiple epochs" on the same data reuse a **single batch collected by the current $`\pi_{\theta_{\text{old}}}`$**, then discards it — it is **on-policy**. This is unlike [DQN](src-dqn-2013.md)'s **off-policy experience replay**, which trains on transitions from many *older* policies. The probability-ratio importance weighting only corrects for the small within-batch drift during the few epochs, not for arbitrarily stale data.
- **Policy-gradient, not value-based.** PPO directly optimises a parameterised **policy** (the actor), using a learned **value function** only as a **critic** for advantage estimation. It does not pick actions by $`\arg\max_a Q(s,a)`$.
- **PPO is an algorithm, not a network architecture.** The contribution is the **objective / training procedure**; the neural networks are off-the-shelf (a small **tanh MLP** for MuJoCo control, the policy network of **[Mni+16]** for Atari). This is why this page's `architecture_family` is `other`.
- **The probability ratio $`r_t(\theta)`$ is not the advantage.** $`r_t(\theta) = \pi_\theta / \pi_{\theta_{\text{old}}}`$ measures the policy change; $`\hat{A}_t`$ (often from GAE) measures how good the action was. The objective multiplies the (clipped) ratio by the advantage.

## Glossary terms
- **Surrogate objective** — a proxy objective optimised in place of the true expected return, built from sampled data and the probability ratio (here $`L^{CPI}`$, $`L^{CLIP}`$, $`L^{KLPEN}`$).
- **Probability ratio $`r_t(\theta)`$** — $`\pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)`$; equals 1 at the old policy; an importance-sampling weight between the new and old policy.
- **Clipped surrogate $`L^{CLIP}`$** — the minimum of the unclipped ratio-weighted advantage and a version with $`r_t(\theta)`$ clipped to $`[1-\epsilon, 1+\epsilon]`$; a pessimistic lower bound that disincentivises large policy steps.
- **$`L^{CPI}`$ (conservative policy iteration objective)** — the ratio-weighted advantage objective $`\hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]`$ from Kakade & Langford (2002); the unconstrained term PPO clips.
- **Advantage function $`\hat{A}_t`$** — an estimate of how much better action $`a_t`$ was than the policy's expected value from state $`s_t`$; here estimated with truncated GAE.
- **Generalized advantage estimation (GAE)** — a variance-reduced, $`\lambda`$-weighted advantage estimator (Eq. 11) using a learned value function $`V(s)`$; reduces to the [Mni+16] estimator at $`\lambda = 1`$.
- **Trust region** — a bound on how far a policy update may move (TRPO's KL constraint); PPO approximates the same intent via clipping or a KL penalty.
- **KL-penalty coefficient $`\beta`$** — the multiplier on the KL-divergence penalty in $`L^{KLPEN}`$, adapted each update toward a target KL $`d_{\text{targ}}`$.
- **Actor-critic** — a policy "actor" trained with policy gradients plus a learned value-function "critic" used for advantage estimation; PPO's Algorithm 1 is actor-critic style.
- **Entropy bonus $`S[\pi_\theta]`$** — a term added to the objective to encourage exploration by rewarding higher policy entropy.
- **On-policy** — learning from data generated by the current policy (then discarded), as opposed to a replay buffer of old policies' data.

## Quotes
- "We propose a new family of policy gradient methods for reinforcement learning, which alternate between sampling data through interaction with the environment, and optimizing a 'surrogate' objective function using stochastic gradient ascent." (Abstract)
- "Whereas standard policy gradient methods perform one gradient update per data sample, we propose a novel objective function that enables multiple epochs of minibatch updates." (Abstract)
- "The new methods, which we call proximal policy optimization (PPO), have some of the benefits of trust region policy optimization (TRPO), but they are much simpler to implement, more general, and have better sample complexity (empirically)." (Abstract)
- "We propose a novel objective with clipped probability ratios, which forms a pessimistic estimate (i.e., lower bound) of the performance of the policy." (Section 1)
- "Finally, we take the minimum of the clipped and unclipped objective, so the final objective is a lower bound (i.e., a pessimistic bound) on the unclipped objective." (Section 3)
- "These methods have the stability and reliability of trust-region methods but are much simpler to implement, requiring only few lines of code change to a vanilla policy gradient implementation, applicable in more general settings ..., and have better overall performance." (Section 7)

## Open Questions
- PPO's clipped objective is justified informally as a "pessimistic estimate (i.e., lower bound)" but the paper gives **no proof that every update improves the policy**. How tight is the bound in practice, and when does clipping fail to prevent a harmful update?
- The adaptive-KL constants (1.5, 2) are "chosen heuristically", and the paper says the algorithm is "not very sensitive" to them. The clip width $`\epsilon = 0.2`$ scored best of three values tried on the MuJoCo tasks (Table 1); on Atari it is $`0.1 \times \alpha`$ — how robust is performance to $`\epsilon`$, the number of epochs $`K`$, and minibatch size across domains?
- **Why does the simple clip beat the principled KL penalty?** The paper reports that the KL penalty "performed worse than the clipped surrogate objective" (§4) — a method-level summary, not a clean sweep: in Table 1 above, the KL variant's best setting beats clipping's weakest. What is it about the hard clip that works better than an adaptively-tuned penalty?
- **Relevance to the owner's domain:** the probability ratio $`r_t(\theta) = \pi_{\text{new}}/\pi_{\text{old}}`$ has the form of an **importance-sampling weight**, like the **inverse-probability-of-treatment weights (IPTW)** of causal inference; PPO's clipping resembles **weight truncation** in form, though its purpose is to limit the change of the policy. This is a candidate bridge page to **off-policy evaluation / dynamic treatment regimes** (shared with the DQN and AlphaGo off-policy / sequential-decision notes).
- **Caption discrepancy in the source (faithfulness note, not a content error):** Table 6's caption says "PPO and A2C" but the table reports three columns (A2C, ACER, PPO) — worth flagging if a comparison/figure page later cites this appendix.

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-25 — **Ingested** from `raw/papers/src-ppo-2017.pdf` → `draft` (category `rl`, architecture `other`, paradigm `reinforcement-learning`).
- 2026-06-26 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `ce518fd2`; report `_meta/audit-reports/2026-06-26-0136-src-ppo-2017.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 → 0 Critical / 1 Major / 5 Minor → verdict passed. The 1 Major = the Table-6 **Pong** rounded-tie bold: the page bolded BOTH ACER and PPO at the display-tied 20.7 and its footnote claimed the source bolds both, but per-span font extraction (Gate-1 R6) and the blind visual render show the source bolds **only ACER** (whose unrounded score is higher) — a verifiable false source-typography claim (all three numbers correct), surfaced by Gate-1 + the blind adjudication, **not** by codex (which does not verify bold weight). **FIX-1** applied 5 fixes: Pong un-bold PPO + corrected footnote and bold-rule (source bolds only ACER); Table 2 bold PPO-30 / ACER-28 + row-winner note; the "default workhorse / scales to large models" claim moved under the "External context, not claimed in this 2017 paper" flag; the `## Lineage` `[Wil92]` bullet reworded to credit Williams 1992 only for the entropy bonus (Eq. 1 framed as the page's own historical note, not the paper's claim). The Eq. 11 ellipsis Minor was **dismissed** (a defensible normalization of a source typographic artifact; no edit — academic-integrity ABSOLUTE). Gate 2 codex(gpt-5.5)/MODEL=GPT-5 returned **CLEAN** on both the initial run (verified=95, mismatch=0) and the post-FIX-1 re-run on the promoted bytes (verified=51, mismatch=0); the 71 EXTRACTION-SUSPECT items (LaTeX-math glyph-loss in Eqs 6/7/9/10/11/12 + the `-layout`-displaced 49-row Table 6) were blind-adjudicated by 3 fresh-spawn Opus render-transcribers → all `resolved-in-favour` except the Pong Major (fixed). An independent 3-lens re-verification (blind source-fidelity / whole-page adversarial / edit-integrity) confirmed the fixes clean.
- 2026-06-26 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `11aaae9f`; report `_meta/audit-reports/2026-06-26-0224-src-ppo-2017-gate3.md`). 3 fresh-spawn Opus lenses (teaching-accuracy / links-lineage / cross-page-coherence) all **pass**, 0 Critical / 0 Major. 2 tutor-layer Minor fixes applied (the clip-ratio Intuition reworded so it no longer implies a hard bound on the probability ratio — the clip caps the objective *contribution*, not the ratio, hence no formal trust-region guarantee; "same recipe" → "same algorithm, hyperparameters re-tuned per domain"); 1 reciprocal-backlink Minor (DQN/AlphaGo → PPO) deferred as other-page maintenance. An additional **orthogonal "foolproof" [translated from Chinese] confirmation pass** (3 independent fresh-spawn Opus critics — whole-page faithfulness vs PDF, first-party identifier/number re-verify, adversarial teaching attack — each candidate adversarially verified on a different evidence path) returned **CLEAN: 0 confirmed-real** (all candidates refuted from the source, including a cell-by-cell re-check of all 49 Table-6 rows + bold winners). Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling (`canonical` = an optional later human-review step).

</details>

