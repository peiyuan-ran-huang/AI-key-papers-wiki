---
title: "Playing Atari with deep reinforcement learning (DQN)"
type: source
tags: [RL, CNN, DQN, Q-learning, experience-replay, Atari, off-policy, model-free, value-function]
created: 2026-06-25
last_updated: 2026-12-27
status: cross-verified
sources: [mnih2013dqn]
citation_key: mnih2013dqn
arxiv_id: "1312.5602"
year: 2013
category: rl
architecture_family: cnn
paradigm: reinforcement-learning
key_innovation: "Presented as the first deep-learning model to successfully learn control policies directly from raw pixels by reinforcement learning: a convolutional neural network trained as a Q-learning value-function approximator, with an experience-replay memory."
lineage: [watkins1992qlearning, lin1993replay, tesauro1995tdgammon, riedmiller2005nfq]
task: atari-game-playing
venue: "arXiv (1312.5602)"
audit_scope: facts-and-teaching
audited_on: 2026-12-27
audited_by: paper-audit-v0.30.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-27
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Playing Atari with Deep Reinforcement Learning (2013)

## TL;DR
DQN is, by its authors' account, the **first deep-learning model to successfully learn control policies directly from high-dimensional sensory input** (here raw pixels) using reinforcement learning. One convolutional network design — the same architecture and, bar a single frame-skip value, the same hyperparameters for every game — is trained as a Q-learning value-function approximator on raw Atari 2600 frames, stabilised by an **experience-replay** memory that randomly resamples past transitions to break the strong correlations between consecutive frames. On 7 Atari games it **outperformed all prior approaches on 6 of them and beat an expert human player on 3** (Breakout, Enduro, Pong), with no game-specific tuning beyond that one value: the frame-skip is $`k = 4`$ everywhere except Space Invaders, where the paper sets $`k = 3`$ so the periodically-blinking lasers stay visible, and calls the change "the only difference in hyperparameter values between any of the games".

## 🎓 For the newcomer

- **Intuition** — Reinforcement learning (RL) is learning *by trial and error*: an agent takes actions, receives a scalar reward, and tries to maximise long-run reward — but unlike supervised learning there are no labelled "right answers", and the reward can be sparse and delayed by thousands of steps. Before this paper, *most* successful RL on visual tasks relied on features humans had hand-designed; a close earlier alternative — neural fitted Q-learning applied to purely visual input — first used deep autoencoders to learn a low-dimensional representation and then ran RL on *that*, so it was still not end-to-end from pixels. DQN's idea: feed the **screen pixels**, after only a basic conversion to gray-scale, resizing and cropping, into a [convolutional neural network](src-alexnet-2012.md) (the same kind that had just revolutionised image classification) and have the network *itself* learn both the visual features and the value of each action. The network is trained with **Q-learning** — it learns a function $`Q(s,a)`$ estimating the total future reward of taking action $`a`$ in state $`s`$ — and the agent follows an $`\epsilon`$-greedy policy, combining highest-value actions with random exploration. The key engineering idea, meant to ease the training, is **experience replay**: instead of learning from each frame the moment it happens (where consecutive frames are nearly identical and highly correlated), the agent stores its experiences in a big memory buffer and trains on **random samples** drawn from it, which de-correlates the data and allows each experience to be used in many updates.
- **Prerequisites** — [convolutional neural networks](src-alexnet-2012.md) (DQN's Q-network is a CNN of this kind; what the paper says it takes from AlexNet is the **GPU implementation of 2D convolutions**, its ref [11] — the Q-network's own layer sizes are specified in the paper's §4.1); reinforcement learning and the Markov decision process (MDP) formalism (states, actions, rewards, discounting); Q-learning and the notion of a value / action-value function; stochastic gradient descent; the rectifier (ReLU) nonlinearity.
- **Analogy** *(analogies — they illuminate, they are not identities)* —
  - **Off-policy learning ↔ off-policy / counterfactual policy evaluation in causal inference.** DQN learns about the *greedy* "target policy" (always take the highest-$`Q`$ action) while actually *behaving* under a different, exploratory $`\epsilon`$-greedy "behaviour policy". This is the RL counterpart of estimating the value of a **counterfactual treatment regime** from observational data generated under a *different* treatment-assignment mechanism — the behaviour policy is like the propensity/assignment mechanism that produced your data, and the target policy is the regime whose value you actually want. (It is an analogy: DQN bootstraps the target through the Bellman equation rather than re-weighting by a propensity score. Also, off-policy evaluation asks for the value of one given regime, whereas DQN keeps improving its target policy, which is closer to searching for the best treatment regime.)
  - **Experience replay ↔ resampling from a pooled dataset to break serial correlation.** Training on the raw time-ordered stream of frames is like fitting a model on a single subject's densely-autocorrelated longitudinal record — consecutive observations carry overlapping information. Drawing random mini-batches from a large accumulated replay pool is analogous to **resampling with replacement from an accumulated cohort** (the *statistical* bootstrap — a distinct sense from the reinforcement-learning *bootstrapping* in the off-policy bullet above) so each update sees a more nearly-independent, identically-distributed sample (and each observation can be reused in many updates).
  - **Reward clipping ↔ winsorising/standardising an outcome onto a common scale.** Fixing every positive reward to $`+1`$ and every negative reward to $`-1`$ so that one learning rate can more easily be used across games with very different score scales is loosely like winsorising or standardising heterogeneous outcomes so a single model specification transfers across them — though **more aggressive than either**, since clipping to the *sign* discards reward *magnitude entirely* (winsorising caps only extreme values; standardising rescales but preserves relative magnitude).
- **Why it mattered** — DQN showed that a deep network could learn control directly from screen images, in seven different games with *one* architecture. TD-Gammon had joined a neural network to reinforcement learning about 20 years earlier, but early attempts to repeat its success in other games had done less well. *(Later history, not from this paper: the 2015 *Nature* version of DQN added a separate target network and reached a level comparable to a professional human games tester across 49 games.)*

## Background
Learning to control agents directly from high-dimensional sensory input (vision, speech) is a long-standing challenge of RL. The paper says that most successful RL applications on such domains had relied on **hand-crafted features combined with linear value functions or policy representations**, so performance hinged on the quality of those features. Meanwhile, deep learning had begun to extract high-level features from raw sensory data, yielding breakthroughs in computer vision and speech recognition. The paper asks whether the same can benefit RL.

It identifies three reasons RL is hard from a deep-learning perspective: (1) most successful deep-learning applications so far had needed **large hand-labelled datasets**, whereas RL must learn from a **scalar reward signal that is frequently sparse, noisy and delayed** (the gap between an action and its reward can be thousands of timesteps); (2) most deep-learning algorithms assume **independent data samples**, while RL encounters **sequences of highly correlated states**; and (3) in RL the **data distribution changes as the policy changes**, which can be a problem for deep-learning methods that assume a fixed distribution. DQN's contribution is to show a CNN can overcome these obstacles, using a variant of Q-learning with SGD plus an experience-replay mechanism to address the correlation and non-stationarity problems.

Prior/related work the paper situates itself against: **TD-Gammon** (Tesauro), a backgammon program that learned by RL and self-play to superhuman level using a model-free algorithm similar to Q-learning with a one-hidden-layer MLP (the paper notes TD-Gammon actually approximated the state-value $`V(s)`$, not the action-value $`Q(s,a)`$, and learned on-policy) — but follow-up attempts on chess, Go and checkers were less successful, fostering a widespread belief that TD-Gammon was a special case (perhaps because its dice-roll stochasticity aided exploration and smoothed the value function). It was also known that combining model-free RL such as Q-learning with **non-linear function approximators** (or with off-policy learning) could cause the Q-network to **diverge**, so most subsequent work used linear approximators. "Perhaps the most similar prior work", in the paper's words, is **Neural Fitted Q-learning (NFQ)** (Riedmiller), which optimises the same loss but with a batch RPROP update whose per-iteration cost scales with dataset size; DQN instead uses stochastic gradient updates with a low constant cost per iteration, which scale to large datasets. NFQ had also been applied successfully to simple real-world control tasks with purely visual input, by first learning a low-dimensional representation with deep autoencoders and then applying NFQ to it (Lange and Riedmiller, 2010); DQN, in contrast, applies RL **end-to-end from the visual input**. Q-learning had also been combined before with experience replay and a simple neural network (Lin, 1993), but starting from a low-dimensional state, not from raw images. The **Arcade Learning Environment (ALE)** (Bellemare et al.) introduced Atari 2600 as an RL platform.

## Method

### Problem setup (MDP)
The agent interacts with an environment $`\mathcal{E}`$ (the Atari emulator) in a sequence of actions, observations and rewards. At each step it selects an action $`a_t`$ from the legal set $`\mathcal{A} = \{1, \dots, K\}`$; the emulator's internal state is **not** observed — the agent sees only an image $`x_t \in \mathbb{R}^d`$ (raw pixels of the current screen) and a reward $`r_t`$ (the change in game score). Because the task is **partially observed** (many emulator states look the same on one screen), the paper works with **sequences** $`s_t = x_1, a_1, x_2, \dots, a_{t-1}, x_t`$ as the state. All sequences are assumed to end after a finite number of steps, which gives a large but finite Markov decision process (MDP) in which each sequence is a distinct state.

Future reward is discounted by a factor $`\gamma`$ per timestep; the future discounted **return** at time $`t`$ is $`R_t = \sum_{t'=t}^{T} \gamma^{\,t'-t} r_{t'}`$, where $`T`$ is the game-termination step. The **optimal action-value function** is the maximum expected return achievable after seeing sequence $`s`$ and taking action $`a`$:

```math
Q^*(s,a) = \max_\pi \mathbb{E}\left[R_t \mid s_t = s,\, a_t = a,\, \pi\right]
```

where $`\pi`$ maps sequences to actions. It obeys the **Bellman equation** (Eq. 1):

```math
Q^*(s,a) = \mathbb{E}_{s' \sim \mathcal{E}}\!\left[\, r + \gamma \max_{a'} Q^*(s', a') \,\middle|\, s, a \right]
```

### Q-network and the loss
Estimating $`Q^*`$ separately per sequence does not generalise, so a function approximator $`Q(s,a;\theta) \approx Q^*(s,a)`$ is used — here a neural network with weights $`\theta`$, called a **Q-network**. It is trained by minimising a sequence of loss functions $`L_i(\theta_i)`$ that change each iteration $`i`$ (Eq. 2):

```math
L_i(\theta_i) = \mathbb{E}_{s,a \sim \rho(\cdot)}\!\left[\left(y_i - Q(s,a;\theta_i)\right)^2\right], \qquad y_i = \mathbb{E}_{s' \sim \mathcal{E}}\!\left[\, r + \gamma \max_{a'} Q(s', a'; \theta_{i-1}) \,\middle|\, s, a\right]
```

where $`y_i`$ is the **target** for iteration $`i`$ (computed with the **previous** iteration's weights $`\theta_{i-1}`$, held fixed while optimising $`L_i`$) and $`\rho(s,a)`$ is the **behaviour distribution** over sequences and actions. Note the targets depend on the network weights (unlike supervised learning, where targets are fixed beforehand). The gradient (Eq. 3) is:

```math
\nabla_{\theta_i} L_i(\theta_i) = \mathbb{E}_{s,a \sim \rho(\cdot);\, s' \sim \mathcal{E}}\!\left[\left(r + \gamma \max_{a'} Q(s', a'; \theta_{i-1}) - Q(s,a;\theta_i)\right)\nabla_{\theta_i} Q(s,a;\theta_i)\right]
```

Optimising by **stochastic gradient descent** (replacing the expectations with single samples, updating weights every timestep) recovers the familiar **Q-learning** algorithm. The algorithm is **model-free** (it uses samples from $`\mathcal{E}`$ directly, without building a model of $`\mathcal{E}`$) and **off-policy** (it learns about the greedy policy $`a = \max_a Q(s,a;\theta)`$ while following a behaviour distribution — in practice an **$`\epsilon`$-greedy** policy that picks the greedy action with probability $`1-\epsilon`$ and a random action with probability $`\epsilon`$ — that ensures adequate exploration).

### Experience replay
Rather than the on-line TD-Gammon style, DQN uses **experience replay**: at each timestep it stores the agent's experience $`e_t = (s_t, a_t, r_t, s_{t+1})`$ in a dataset $`D = e_1, \dots, e_N`$ (the *replay memory*) pooled over many episodes. In the inner loop, Q-learning (minibatch) updates are applied to samples of experience $`e \sim D`$ drawn **at random** from the pool; then the agent selects its next action by $`\epsilon`$-greedy. Because arbitrary-length histories are awkward as network input, the Q-function works on a **fixed-length representation** produced by a preprocessing function $`\phi`$. The advantages over standard online Q-learning: (1) **data efficiency** — each experience can be reused in many weight updates; (2) **de-correlation** — randomising samples breaks the strong correlations between consecutive samples and reduces update variance; (3) **stability** — averaging the behaviour distribution over many of its own earlier forms (past behaviours) smooths learning and avoids the oscillations/divergence that on-policy learning can cause (when current parameters determine the next training samples, feedback loops can drive parameters into a poor local minimum or diverge). Learning by experience replay is necessarily **off-policy** (current parameters differ from those that generated the stored samples), which motivates the choice of Q-learning. In practice the memory holds only the **last $`N`$ experience tuples** (overwriting the oldest regardless of importance) and samples **uniformly at random** (a limitation: it does not prioritise important transitions).

### Preprocessing and architecture
Raw Atari frames are $`210 \times 160`$ pixel images with a 128-colour palette. Preprocessing $`\phi`$: convert RGB to **gray-scale**, **down-sample to $`110 \times 84`$**, then **crop an $`84 \times 84`$** region roughly capturing the playing area (the crop is needed only because the GPU 2D-convolution implementation used expects square inputs). $`\phi`$ is applied to the **last 4 frames** of a history and **stacks** them to form the input.

The **exact architecture** (identical across all seven games):
- **Input**: an $`84 \times 84 \times 4`$ image (produced by $`\phi`$).
- **1st hidden layer**: convolves **16 filters of $`8 \times 8`$ with stride 4**, then a rectifier (ReLU) nonlinearity.
- **2nd hidden layer**: convolves **32 filters of $`4 \times 4`$ with stride 2**, then a rectifier nonlinearity.
- **Final hidden layer**: **fully-connected, 256 rectifier units**.
- **Output layer**: fully-connected **linear** layer, **one output per valid action** (the number of valid actions ranged **4–18** across games).

Crucially, the architecture takes **only the state** as input and emits Q-values for **all actions in a single forward pass** (rather than taking a history–action pair and requiring a separate pass per action). Networks trained this way are called **Deep Q-Networks (DQN)**.

### Algorithm 1 — Deep Q-learning with Experience Replay
```
Initialize replay memory D to capacity N
Initialize action-value function Q with random weights
for episode = 1, M do
    Initialise sequence s₁ = {x₁} and preprocessed sequence φ₁ = φ(s₁)
    for t = 1, T do
        With probability ε select a random action aₜ
        otherwise select aₜ = max_a Q*(φ(sₜ), a; θ)
        Execute action aₜ in emulator and observe reward rₜ and image xₜ₊₁
        Set sₜ₊₁ = sₜ, aₜ, xₜ₊₁ and preprocess φₜ₊₁ = φ(sₜ₊₁)
        Store transition (φₜ, aₜ, rₜ, φₜ₊₁) in D
        Sample random minibatch of transitions (φⱼ, aⱼ, rⱼ, φⱼ₊₁) from D
        Set yⱼ = rⱼ                                   for terminal φⱼ₊₁
               = rⱼ + γ max_{a'} Q(φⱼ₊₁, a'; θ)        for non-terminal φⱼ₊₁
        Perform a gradient descent step on (yⱼ − Q(φⱼ, aⱼ; θ))²  according to equation 3
    end for
end for
```

## Results

### Training setup (Experiments)
Experiments on **seven** Atari games — **Beam Rider, Breakout, Enduro, Pong, Q\*bert, Seaquest, Space Invaders** — with the **same network architecture, learning algorithm and hyperparameters across all seven**. One change to the reward structure **during training only**: all positive rewards fixed to **$`+1`$**, all negative to **$`-1`$**, 0 unchanged (**reward clipping**) — this limits the scale of the error derivatives and makes it easier to use one learning rate across games. The paper adds that it could affect the agent's performance, since rewards of different size can no longer be told apart. Optimiser: **RMSProp** with **minibatches of size 32**. Behaviour policy: $`\epsilon`$-greedy with **$`\epsilon`$ annealed linearly from 1 to 0.1 over the first million frames**, fixed at 0.1 thereafter. Trained for **10 million frames** total with a **replay memory of one million** most-recent frames. A simple **frame-skipping** technique: the agent sees and acts on every **$`k`$-th** frame, repeating its last action on skipped frames; **$`k = 4`$** for all games **except Space Invaders ($`k = 3`$**, so the periodically-blinking lasers stay visible) — the only inter-game hyperparameter difference.

### Training stability
Average total reward per episode tends to be a very noisy training metric (small changes to the policy's weights can lead to large changes in the distribution of the states visited). A more stable metric is the **average of the maximum predicted $`Q`$** over a fixed held-out set of states (collected by a random policy before training): it increases **much more smoothly** than average reward, and **no divergence** was observed in any experiment — which, the paper says, "suggests" that the method can train large networks stably with an RL signal and SGD although it lacks any theoretical convergence guarantees.

### Main evaluation (Table 1)
Comparison methods: **Sarsa** (linear policies over several hand-engineered Atari feature sets; best feature set reported) and **Contingency** (same basic approach augmented with a learned representation of the screen regions under the agent's control). Both incorporate substantial prior visual knowledge (background subtraction, treating each of the 128 colours as a separate channel); DQN, the paper says, receives only the **raw RGB** screenshots (which its preprocessing turns into gray-scale stacks) and must learn to detect objects on its own. Scores for the learned methods are the **average score from an $`\epsilon`$-greedy policy with $`\epsilon = 0.05`$** over a fixed number of steps; **Human** is the **median reward after ~2 hours of play** per game (the paper notes that these scores are much higher than the human scores in Bellemare et al. [3]).

**Upper table — average total reward (ε-greedy, ε = 0.05):**

| Method | B. Rider | Breakout | Enduro | Pong | Q\*bert | Seaquest | S. Invaders |
|---|---|---|---|---|---|---|---|
| Random | 354 | 1.2 | 0 | −20.4 | 157 | 110 | 179 |
| Sarsa [3] | 996 | 5.2 | 129 | −19 | 614 | 665 | 271 |
| Contingency [4] | 1743 | 6 | 159 | −17 | 960 | 723 | 268 |
| **DQN** | **4092** | **168** | **470** | **20** | **1952** | **1705** | **581** |
| Human | 7456 | 31 | 368 | −3 | 18900 | 28010 | 3690 |

**Lower table — single best-performing episode:**

| Method | B. Rider | Breakout | Enduro | Pong | Q\*bert | Seaquest | S. Invaders |
|---|---|---|---|---|---|---|---|
| HNeat Best [8] | 3616 | 52 | 106 | 19 | 1800 | 920 | **1720** |
| HNeat Pixel [8] | 1332 | 4 | 91 | −16 | 1325 | 800 | 1145 |
| **DQN Best** | **5184** | **225** | **661** | **21** | **4500** | **1740** | 1075 |

*(Bold in the source's Table 1: **DQN** on all 7 games in the upper table, where it is the best of the learning methods, although the human score is higher on Beam Rider, Q\*bert, Seaquest and Space Invaders; **DQN Best** on 6 games in the lower table, with **HNeat Best** bold on Space Invaders, 1720. The upper table compares average reward; the lower reports the single best episode — HNeat produces deterministic policies that always score the same, while DQN used an ε-greedy ε = 0.05 policy.)*

**HNeat input variants.** HNeat is the paper's label for the approach that uses the HyperNEAT evolutionary architecture [8]. HNeat Best uses a hand-engineered object detector. HNeat Pixel, despite its name, does not see plain pixels: it uses the emulator's special eight-colour-channel representation, in which each channel is an object label map. Both differ from DQN's grayscale frame stacks. The paper adds that HNeat relies heavily on finding a deterministic sequence of states that is a successful exploit, and that strategies learnt in this way are unlikely to generalise to random perturbations.

Key result claims (verbatim in force):
- DQN **outperforms the other learning methods (Sarsa, Contingency) by a substantial margin on all seven games**, despite incorporating almost no prior knowledge of the inputs.
- Versus the evolutionary **HNeat** approach: on **all games except Space Invaders**, both DQN's **max** (lower table) and **average** (upper table) results achieve better performance.
- DQN achieves **better performance than an expert human player on Breakout, Enduro and Pong**, and **close to human performance on Beam Rider**. It is **far from human** on **Q\*bert, Seaquest, Space Invaders**, which require strategies extending over long time scales.
- Overall: **state-of-the-art results on 6 of the 7 games**, with no per-game adjustment of architecture or hyperparameters — the **conclusion's** wording; the **abstract** says "with no adjustment of the architecture or learning algorithm" and "outperforms all previous approaches on six of the games and surpasses a human expert on three of them". The sole stated exception is the Space Invaders frame-skip above.

## Figures

> **Figures (3 of 3 captured + Table 1 transcribed inline).** DQN's figures are game screenshots, training-curve line plots and a plot of the learned value function; the substantive quantitative content is **Table 1**, transcribed verbatim inline in **## Results** (not re-extracted as an image). The figures are cropped from page images rendered at 200 DPI. *(The figures are taken from the paper and shown here to explain and discuss it: the authors' screenshots of Atari games and their own plots.)*

- **Figure 1 — sample Atari screens.** Five Atari 2600 game screenshots in a row (left-to-right): **Pong, Breakout, Space Invaders, Seaquest, Beam Rider** — illustrating the diversity of the visual inputs that the same network design has to learn from.
  ![Figure 1 — five Atari game screenshots](../figures/src-dqn-2013/fig-01-page-2-complete.png)
  *Source: Mnih et al. (2013), "Playing Atari with Deep Reinforcement Learning", Fig 1 (p.2).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — training curves (reward vs predicted Q).** Four line plots over training epochs. The **two left plots** show **average reward per episode** on Breakout and Seaquest — visibly **noisy**, giving the impression of unsteady progress. The **two right plots** show the **average maximum predicted action-value $`Q`$** on a held-out state set for Breakout and Seaquest — rising **much more smoothly**, the paper's evidence for stable learning. (The reward statistics were computed with an ε-greedy ε = 0.05 policy for 10 000 steps; one epoch = 50 000 minibatch weight updates ≈ 30 min of training.)
  ![Figure 2 — average reward and average Q training curves](../figures/src-dqn-2013/fig-02-page-7.png)
  *Source: Mnih et al. (2013), "Playing Atari with Deep Reinforcement Learning", Fig 2 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 3 — learned value function on Seaquest.** A line plot of the predicted value over a 30-frame segment of Seaquest, annotated with three points **A, B, C** and the corresponding game screenshots: the predicted value **jumps after an enemy appears** (A), **peaks as the agent's torpedo is about to hit** (B), and **falls to roughly its original value after the enemy disappears** (C) — illustrating that the network learned how value evolves over a reasonably complex sequence of events.
  ![Figure 3 — predicted value function on Seaquest with three annotated frames](../figures/src-dqn-2013/fig-03-page-7.png)
  *Source: Mnih et al. (2013), "Playing Atari with Deep Reinforcement Learning", Fig 3 (p.7).*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

## Key innovation
Two things stand out. **(1) Deep RL from raw pixels, end-to-end.** The paper presents it as the first deep-learning model to successfully learn control policies directly from high-dimensional sensory input using RL: a CNN serves as the Q-learning value-function approximator, and one architecture and — bar a single frame-skip value — one hyperparameter set are used for seven different games, with nothing to learn from but pixels, rewards, terminal (game-over) signals and the action set. **(2) Experience replay used to train a deep Q-network.** The technique itself is older (Lin, 1993). Storing transitions in a replay memory and training on uniform random minibatches breaks the temporal correlation of consecutive frames, reuses data efficiently, and smooths the behaviour distribution, "avoiding oscillations or divergence in the parameters", as the paper puts it. Earlier work had shown that Q-learning with non-linear function approximators could diverge; the paper saw no divergence in its experiments. A secondary architectural choice (one output per action, single forward pass) makes action-value computation efficient.

## Lineage

**Grew out of**

- Watkins, 1992, Q-learning (`watkins1992qlearning`; method; no page here). For: Variant of Q-learning with experience replay (deep Q-learning). Kept: Learning the value of each action from single experienced steps, without a model of the environment. Changed: A deep convolutional network estimates the values; updates are made on small random batches of stored experience. “The network is trained with a variant of the Q-learning \[26\] algorithm, with stochastic gradient descent to update the weights.” (PDF p. 1)
- Lin, 1993, Reinforcement learning for robots using neural networks (`lin1993replay`; method; no page here). For: Variant of Q-learning with experience replay (deep Q-learning). Kept: Storing past experiences and learning from randomly drawn ones. Changed: Combined with small-batch updates of a deep network that sees raw images. “In contrast to TD-Gammon and similar online approaches, we utilize a technique known as experience replay \[13\] where we store the agent’s experiences at each time-step” (PDF p. 4)
- Tesauro, 1995, Temporal difference learning and TD-Gammon (`tesauro1995tdgammon`; idea; no page here). For: Deep learning model that learns control policies from raw pixels (DQN). Kept: A neural network that estimates the value function and is updated directly from the agent's own experience. Changed: Deep convolutional network on raw screen images; values of actions instead of states; learning from stored instead of only current experience. “Tesauro’s TD-Gammon architecture provides a starting point for such an approach.” (PDF p. 4)
- Riedmiller, 2005, Neural fitted Q iteration (NFQ) (`riedmiller2005nfq`; idea; no page here). For: Variant of Q-learning with experience replay (deep Q-learning). Kept: The approach of adjusting a neural network (the Q-network) step by step to the same series of training goals is kept. Changed: Each update has a low, constant computing cost, whereas each update of the earlier method costs more the larger the data set is. “Perhaps the most similar prior work to our own approach is neural ﬁtted Q-learning (NFQ) \[20\].” (PDF p. 4)

**Source not named**

- DQN: the convolutional network is described in full, but no work is named as the source of its design.

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: DQN uses the fast implementation of image filters for graphics processors from AlexNet. It also names the success of deep networks trained on raw inputs, for which it cites the same work, as a motive for its approach.
- experience-replay (applies) Experience replay: DQN stores past experiences and draws from them at random for training. This reduces the correlation between consecutive training examples.
- q-learning (applies) Q-learning: DQN is trained with a variant of Q-learning, which learns how much future reward each action promises. In DQN a deep network estimates these values, and it is updated on small random batches of stored experience.
- reinforcement-learning (applies) Reinforcement learning: DQN learns to play video games by reinforcement learning: it acts, receives changes in the game score as reward, and learns which actions bring the most reward in the long run.
- [src-alphago-2016](src-alphago-2016.md) (later-work) AlphaGo: A later paper that mentions this work.
- [src-byol-2020](src-byol-2020.md) (later-work) BYOL: A later paper that takes something from this work into its own.
- [src-dreamer-2019](src-dreamer-2019.md) (later-work) Dreamer: A later paper that sets itself beside this work.
- [src-muzero-2020](src-muzero-2020.md) (later-work) MuZero: A later paper that takes something from this work into its own.
- [src-ppo-2017](src-ppo-2017.md) (later-work) PPO: A later paper that mentions this work.
- [src-world-models-2018](src-world-models-2018.md) (later-work) World Models: A later paper that sets itself beside this work.

## Common confusions
*(What is said below about AlphaGo and PPO, and that Sarsa is on-policy, is general background, not a statement of this paper.)*

- **DQN (2013 arXiv) vs DQN (2015 *Nature*).** This page is about the **2013 arXiv preprint** (7 games, *no* separate target network). The later **2015 *Nature*** paper (described here from outside this source) added a periodically-frozen **target network** and evaluated on **49 games** with human-level results. The "target uses previous weights $`\theta_{i-1}`$" here is the *loss-iteration* device of Eq. 2 — **not** the later dedicated target network. Don't attribute the target network, the 49-game result, or "human-level control" to this 2013 paper.
- **Model-free vs model-based.** DQN is **model-free**: it learns $`Q`$ directly from emulator samples without building a model of the environment's dynamics $`\mathcal{E}`$. It does **not** plan with a learned/known model (contrast AlphaGo's tree search).
- **Off-policy vs on-policy.** DQN is **off-policy** (learns the greedy target policy while acting ε-greedy); this is precisely what *permits* experience replay (samples generated by old policies). On-policy methods (e.g. Sarsa, the comparison baseline; later PPO) learn the value/policy of the policy actually being followed.
- **Value-based vs policy-gradient RL.** DQN learns a **value function** $`Q`$ and derives the policy by $`\arg\max_a Q`$ — it has no explicit parameterised policy. Policy-gradient methods (e.g. PPO) optimise a policy directly. (This DQN architecture has one output per legal action; the paper reports 4–18 valid actions across its Atari games.)
- **"DQN" has a narrow and a wide use.** The paper defines Deep Q-Networks (DQN) as the convolutional **networks** trained with its approach, and calls the training procedure deep Q-learning (Algorithm 1). In its results it also labels the whole approach DQN, as this page does.
- **One architecture is not one trained network.** The paper keeps the architecture and, but for the frame-skip in Space Invaders, the hyperparameters the same. But the output layer has one unit for each valid action, 4 to 18 depending on the game, and the training curves are shown game by game. This points to a network trained for each game, not to one network that plays all seven. The paper does not say so outright, and its stated goal, "a single neural network agent that is able to successfully learn to play as many of the games as possible", can be misread as one trained network for all games.

## Glossary terms
- **Q-learning** — off-policy temporal-difference control: learn the optimal action-value $`Q^*(s,a)`$ via the Bellman equation; act greedily w.r.t. $`Q`$ (see Q-learning).
- **Action-value function $`Q(s,a)`$** — expected discounted future return of taking action $`a`$ in state $`s`$ then following the policy.
- **Bellman equation** — the recursive identity $`Q^*(s,a) = \mathbb{E}[r + \gamma \max_{a'} Q^*(s',a')]`$ that the optimal value satisfies.
- **Experience replay** — storing transitions $`(s,a,r,s')`$ in a memory and training on uniform random minibatches to de-correlate samples and reuse data.
- **Behaviour distribution $`\rho`$** — the distribution over states/actions actually visited (here ε-greedy), distinct from the greedy target policy.
- **ε-greedy** — act greedily (highest $`Q`$) with probability $`1-\epsilon`$, randomly with probability $`\epsilon`$, for exploration.
- **Model-free / off-policy** — learns directly from samples without a model of $`\mathcal{E}`$; learns about a target policy different from the behaviour policy.
- **Reward clipping** — fixing rewards to $`\{+1, 0, -1\}`$ during training, which makes it easier to use one learning rate across games.
- **Frame-skipping** — the agent acts every $`k`$-th frame and repeats its action on skipped frames ($`k = 4`$, except Space Invaders $`k = 3`$).
- **Arcade Learning Environment (ALE)** — the Atari 2600 emulator benchmark used as the RL testbed.

## Quotes
- "We present the first deep learning model to successfully learn control policies directly from high-dimensional sensory input using reinforcement learning." (Abstract)
- "The model is a convolutional neural network, trained with a variant of Q-learning, whose input is raw pixels and whose output is a value function estimating future rewards." (Abstract)
- "To alleviate the problems of correlated data and non-stationary distributions, we use an experience replay mechanism [13] which randomly samples previous transitions, and thereby smooths the training distribution over many past behaviors." (Sec. 1)
- "We refer to convolutional networks trained with our approach as Deep Q-Networks (DQN)." (Sec. 4.1)
- "Our approach (labeled DQN) outperforms the other learning methods by a substantial margin on all seven games despite incorporating almost no prior knowledge about the inputs." (Sec. 5.3)

## Open Questions
- This 2013 paper has **no separate target network** — yet observed no divergence. How much of the later 2015 *Nature* DQN's stability/human-level gains came from the target network vs more compute/training? (A comparison page on the 2013→2015 DQN evolution would be valuable once a 2015-DQN page exists.)
- **Uniform replay sampling** is acknowledged as a limitation ("A more sophisticated sampling strategy might emphasize transitions from which we can learn the most, similar to prioritized sweeping [17]."). Later work took this up as **Prioritized Experience Replay** (outside this paper).
- **Reward clipping** discards reward-magnitude information. When does this hurt (games where magnitude matters), and how do later methods (e.g. value rescaling) address it?
- DQN is **far from human** on Q\*bert, Seaquest, Space Invaders, which the paper puts down to strategies that extend over long time scales. How can such long-range strategies be learned?
- Relevance to the owner's domain: the **off-policy evaluation** framing (learn a target policy's value from data generated under a different behaviour policy) is conceptually close to **dynamic treatment regimes / off-policy policy evaluation** in causal inference — a potential bridge page (RL ↔ sequential decision-making in health).

## Wiki Log

<details>
<summary>Working log of the AI checks (internal shorthand; not needed to read the page, whose current status stands at its top)</summary>

- 2026-06-25 — **Ingested** from `raw/papers/src-dqn-2013.pdf` → `draft` (category `rl`, architecture `cnn`, paradigm `reinforcement-learning`).
- 2026-06-25 — **`draft → audit-passed`** (Gate 1+2 substantive adversarial + genuine cross-model; audit-id `b2d0d653`; report `_meta/audit-reports/2026-06-25-1852-src-dqn-2013.md`). Gate 1 = 7 fresh-spawn Opus theme-rounds R1–R7 → 0 Critical / 0 Major / 8 Minor (6 source-grounded Minor fixes applied pre-promotion: 49-game over-read corrected, TD-Gammon V(s)/on-policy footnote, restored "widespread"/"perhaps" qualifiers, "terminal signals" restored, "shares→uses convolutional architecture", FIFO eviction nuance; 2 dismissed-defensible). Gate 2 codex(gpt-5.5)/MODEL=GPT-5 **CLEAN** (verified=83, mismatch=0; 62 EXTRACTION-SUSPECT [56 Table-1 `-layout`-displacement + 6 math-glyph-loss] all blind-adjudicated resolved-in-favour by 3 fresh-spawn Opus visual-render witnesses, reconciliation 62=62; Table-1 56/56 cells exact incl. full bold pattern).
- 2026-06-25 — **`audit-passed → ai-verified`** (Gate 3 teaching/coherence/lineage; gate3-id `e303e0e3`; report `_meta/audit-reports/2026-06-25-1931-src-dqn-2013-gate3.md`). 0 Critical / 0 Major / 4 Minor → PASS (two fresh-spawn Opus subagents, both 0C/0M). Mn1–Mn3 teaching-wording fixes applied (statistical-bootstrap disambiguation vs the RL-bootstrapping bullet; reward-clipping "more aggressive than winsorising/standardising — discards magnitude entirely" caveat; Lin-1993 experience-replay gloss in `## Connections`); Mn4 (AlexNet reciprocal `[[src-dqn-2013|led-to]]` backlink) deferred as an other-page maintenance item (editing the `ai-verified` AlexNet page triggers its own re-audit drain — out of p34 scope). An additional **orthogonal "foolproof" [translated from Chinese] confirmation pass** (3 independent fresh-spawn Opus critics — whole-page faithfulness/omission vs PDF, first-party identifier/number/attribution re-verify, adversarial teaching-accuracy attack — each surfaced finding adversarially verified on a different evidence path) returned **all-concur, 0 confirmed-real findings**. Five AI-audit fields preserved; `ai-verified` is the autonomous loop's ceiling (`canonical` = an optional later human-review step).
- 2026-07-05 — **[edit]** `## Lineage`'s "Led to" header and its AlphaGo/PPO bullet, plus a `## Connections` bullet, called AlphaGo (p35) and PPO (p36) "forthcoming/not yet vault pages" — stale, since both reached `ai-verified` (AlphaGo 2026-06-25, PPO 2026-06-26). Dropped the "forthcoming" qualifiers, added `[[src-alphago-2016|AlphaGo]]` / `[[src-ppo-2017|PPO]]` wikilinks in Lineage, and replaced the single Connections bullet with two typed `led-to` links. No fact/number/citation changed; `last_updated` 2026-06-25 → 2026-07-05. Non-cosmetic edit to an `ai-verified` page → `stale-reverify` entry appended to `pending-verification-queue.md` (editor-requeue duty, §6).
- 2026-07-13 — **[edit]** Corrected the DQN→PPO relationship. The `## Lineage` "Led to" bullet and the `## Connections` typed link characterized PPO as something DQN **`led-to`** ("PPO continues DQN's deep-RL line"), **contradicting** the `cross-verified` PPO page (`src-ppo-2017`), which correctly states the two are **sibling** RL pages, **not** an ancestor–descendant pair — PPO descends from the policy-gradient family (TRPO / A3C / GAE) and its frontmatter `lineage` cites no DQN. Changed the Connections link `led-to` → `contrasts-with` (now reciprocal with PPO's `[[src-dqn-2013|contrasts-with]]`) and reframed the Lineage bullet to keep **AlphaGo** under "Led to" (AlphaGo's `lineage` *does* cite DQN) while marking **PPO** a contemporaneous sibling. A lineage / claim-calibration correctness fix (Tier-1 Q7 / Tier-2 Q13), surfaced as a non-blocking Minor by this page's 2026-07-13 re-audit (the ppo-drain R4/R5) and deferred there as DQN-side maintenance. No number / identifier / attribution changed; `last_updated` unchanged (same-day 2026-07-13). Non-cosmetic edit to a `cross-verified` page → `stale-reverify` entry appended to `pending-verification-queue.md` (editor-requeue duty, §6); the full re-audit is **queued, not drained this pass** (owner-selected 2026-07-13).
- 2026-07-13 — **[paper-audit]** Gate 1+2 RE-AUDIT (draining the item-2 stale-reverify entry — the DQN→PPO `led-to`→`contrasts-with` correctness fix). Gate 1 = R1–R7 (4 fresh-spawn Opus subagents R1 / R2+R3 / R4+R5 / R6+R7 + 1 blind visual-render adjudication) → **0 Critical / 0 Major**; the lineage fix confirmed correct (R4/R5: DQN↔PPO `contrasts-with`/sibling and DQN↔AlphaGo `led-to` verified reciprocally consistent with the trusted PPO [`lineage: []`, reciprocal `contrasts-with`] and AlphaGo [`lineage: [krizhevsky2012imagenet, mnih2013dqn]`, reciprocal `builds-on`] pages). Non-blocking pre-existing Minors surfaced-not-fixed (experience-replay `introduces` verb — gloss already credits Lin 1993; A3C-under-"Led to" placement — accept-and-stop; both unrelated to the item-2 edit). Gate 2 = genuine cross-model **codex(gpt-5.6-sol)/MODEL=GPT-5** (read-only, single input 826 lines = page + `pdftotext -layout -enc UTF-8` extract, VALID UTF-8, no re-clean) → **VERDICT CLEAN**, verified=83, **0 genuine mismatch**, **62 EXTRACTION-SUSPECT** (56 Table-1 `-layout` displacement + 6 ε-glyph-loss) blind-render-adjudicated **resolved-in-favour**: a fresh blind Opus witness transcribed all 56 Table-1 cells from the visual PDF render (p.8, 300+400 DPI) → exact match to the page incl. the bold pattern (DQN all-7, DQN Best 6, HNeat Best 1720 on Space Invaders); the 6 ε-glyph items trivially resolved (all numeric values visible, only the ε glyph dropped — page restores it); reconciliation 62=62. not-in-source=74 all benign (2015-firewall facts + page metadata + cross-links). No page-body edit. Report: `_meta/audit-reports/2026-07-13-item2-src-dqn-2013-reaudit.md`.
- 2026-07-13 — **[paper-audit]** Gate 3 RE-AUDIT → **PASS** (0 Critical / 0 Major). Independent fresh Opus auditor: teaching layer accurate (no wrong simplification), all 3 analogies (off-policy↔counterfactual eval, replay↔statistical-bootstrap, reward-clip↔winsorising) sound + explicitly flagged, all 3 real `[[src-…]]` links resolve to `cross-verified` pages + the 5 concept links (reinforcement-learning, q-learning, experience-replay, markov-decision-process, value-function) correctly-absent pre-accepted forward-refs, `lineage: [krizhevsky2012imagenet]` coherent; DQN↔PPO/AlphaGo relationships teaching-correct + reciprocally coherent (grep confirmed no residual DQN-`led-to`-PPO claim survives) → no `## Knowledge Conflict`. 1 accept-and-stop Minor (A3C placement, not applied).
- 2026-07-13 — **[reverify]** stale-reverify FULL re-audit drain **RESOLVED 2026-07-13** (in-place field refresh, no re-promotion): draining the item-2 (DQN→PPO `led-to`→`contrasts-with`) `stale-reverify` entry. Gate 1+2 + Gate 3 all passed clean → `audited_by` v0.8.1 → v0.8.2, `cross_model_verified_by` codex(gpt-5.5) → codex(gpt-5.6-sol) (codex config-default advanced since the 740f4509 run; per `_meta/decisions/0002` floating-strongest-model), `audited_on` + `cross_model_verified_on` re-confirmed 2026-07-13 (same-day), `last_updated` unchanged 2026-07-13 (no page-body edit); 5 AI-audit fields preserved; stays `cross-verified`, no `index.md` change (status unchanged). `pending-verification-queue.md` dqn entry drained open→resolved + summary 1 open → **0 open**. The "all /days" [translated from Chinese] item-2 drain (D2). NEVER pushed.

</details>

