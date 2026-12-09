---
title: "Mastering Atari, Go, chess and shogi by planning with a learned model"
type: source
tags: [RL, CNN, MCTS, atari, world-model, policy-improvement, self-play]
created: 2026-11-26
last_updated: 2026-11-26
status: draft
sources: [schrittwieser2020muzero]
citation_key: schrittwieser2020muzero
doi: "10.1038/s41586-020-03051-4"
year: 2020
venue: "Nature 588(7839):604–609"
category: rl
architecture_family: cnn
paradigm: reinforcement-learning
task: game-playing
key_innovation: "Train a recurrently unrolled model to predict the policy, value and reward needed for tree search, and use that search to improve the training targets."
lineage: [silver2018alphazero]
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Mastering Atari, Go, chess and shogi by planning with a learned model (2020)

## TL;DR

MuZero learns to search over hypothetical actions using a model that predicts which moves look promising, the likely cumulative return and the immediate reward. In the reported evaluations it matched AlphaZero's board-game performance overall and improved on the reported mean and median human-normalized Atari scores of R2D2 across 57 games.

## 🎓 For the newcomer

- **Intuition** — Think a few moves ahead with a compact internal representation. The model estimates what an action earns now, which moves are promising next and how well play might end. Search uses those estimates to revise the action choice. The learner then trains on the revised choices and on rewards observed in play.
- **Prerequisites** — Start with policies and value estimates in [deep reinforcement learning](src-dqn-2013.md), tree search guided by a policy and value network in [AlphaGo](src-alphago-2016.md), and [residual CNNs](src-resnet-2015.md) for the network building blocks.
- **Analogy** — In a healthcare planning exercise, a model could summarize a patient's record to compare the immediate costs and later expected outcomes of several follow-up schedules. It could be assessed on those outcomes without reconstructing the full record. This is an analogy for what the learned summaries retain. MuZero's game experiments provide no evidence about the causal effects of clinical decisions.
- **Why it mattered** — The experiments put learned-model planning into the same benchmark conversation as simulator-based board-game search and model-free Atari agents. The model, search and learning targets form a feedback loop, so a better search policy can become the next training target.

## Background

Schrittwieser and colleagues published the article in *Nature* in 2020. Search in AlphaZero depends on a simulator for transitions, legal moves at interior nodes and termination during hypothetical play. The paper asks which of those functions a learned model can supply. It places MuZero alongside value-equivalent approaches that learn quantities needed for decisions. It calls value prediction networks (ref. 33) a close precursor and distinguishes their value-only lookahead from MuZero's policy-and-value predictions (pp. 604–606).

## Method

### Three learned functions

At real time $`t`$, track the observation history $`o_1,\ldots,o_t`$. Within a search, index hypothetical steps by $`k`$:

| Function | Input and output | Use |
|---|---|---|
| Representation $`h_\theta`$ | $`s^0=h_\theta(o_1,\ldots,o_t)`$ | Initialize the hidden state at the search root. |
| Dynamics $`g_\theta`$ | $`r^k,s^k=g_\theta(s^{k-1},a^k)`$ | Predict an immediate reward and a successor hidden state for a candidate action. The reported model is deterministic. |
| Prediction $`f_\theta`$ | $`p^k,v^k=f_\theta(s^k)`$ | Predict an action prior and future cumulative return from the hidden state. |

The three functions share a training objective. A hidden state can support useful search even when it omits details needed to reconstruct the observations. The board-game representation and dynamics use convolutional residual blocks, and the Atari representation downsamples the input before its dynamics operate in latent space. For Atari, the input includes the last 32 RGB frames at 96 × 96 and their corresponding actions. The reward and value heads use transformed categorical targets on a support of 601 integers from −300 to 300 (Methods, “Observation and action encoding” and “Network architecture”).

### Search and action

Monte Carlo tree search (MCTS) selects branches using a policy prior, backed-up values and visit counts. At a new leaf, $`g_\theta`$ yields the next hidden state and immediate reward and $`f_\theta`$ yields its prior and value. Backup combines predicted rewards along the path with a discounted estimate at the leaf. The algorithm makes at most one call to each of $`g_\theta`$ and $`f_\theta`$ per simulation. The paper's search normalizes $`Q`$ using values observed in the tree for the PUCT selection rule (Methods, equations (2)–(5)).

Root visit counts determine the search policy $`\pi_t`$, which guides the actual move. The search also yields a root value $`\nu_t`$. The real environment supplies legal actions at the root and responds to the move with the next observation and reward. The model is used for imagined transitions inside the tree. Interior nodes omit a rules-based legality mask and terminal-state special handling. Past-end targets can be treated as absorbing during training (Methods, “Comparison to AlphaZero” and “Search”).

### Learning and reanalysis

Replay supplies actual observation and action sequences. Train the model unrolled for $`K=5`$ steps to predict the search policy $`\pi_{t+k}`$, value target $`z_{t+k}`$ and observed reward $`u_{t+k}`$. Equation (1) sums policy and value losses over $`k=0,\ldots,K`$, reward losses from $`k=1`$, and an L2 penalty. Board games use the terminal outcome for the value target and omit the reward loss when there are no intermediate rewards. Atari uses a bootstrapped $`n`$-step return:

```math
z_t = u_{t+1} + \gamma u_{t+2} + \cdots + \gamma^{n-1}u_{t+n} + \gamma^n\nu_{t+n}.
```

Plain MuZero uses $`n=10`$ in Atari. The main schedule uses one million mini-batches, sized 2,048 for board games and 1,024 for Atari. The standard search budgets are 800 and 50 simulations, respectively. The work trains a separate network for each game (p. 607 and Methods, “Training”).

MuZero Reanalyze runs search again over past positions with updated model parameters. The fresh policy is used as the policy target in 80% of training updates, and a recent target network supplies the bootstrap value. In the reported sample-efficiency variant, the return horizon falls to $`n=5`$, the value loss weight is 0.25 against 1.0 for policy and reward, and samples per state rise from 0.1 to 2.0 (Methods, “MuZero Reanalyze”).

The supplement's pseudocode describes the interface between the self-play workers, replay, search and training loop. The environment, network inference and scalar loss include placeholders, so the listing specifies the algorithm at a higher level than an executable reproduction. See the pseudocode and Guide worksheets in the local conversion of the publisher ZIP.

## Results

### Board games and Atari

- **Board games (Fig. 2 and Results, pp. 606–607).** With 800 simulations per move for both players, MuZero reached comparable playing strength to AlphaZero in chess and shogi and slightly exceeded it in Go. The Elo scale is an anchored relative tournament rating. The Atari panels use human-normalized reward and a different comparison agent.
- **Atari (Table 1, p. 607).** The two groups use different frame budgets. The rows retain the printed training times and steps as descriptions of each experiment.

| Frame-budget group | Agent | Median (%) | Mean (%) | Environment frames | Training time | Training steps |
|---|---|---:|---:|---|---|---|
| Large | Ape-X | 434.1 | 1,695.6 | 22.8 billion | 5 days | 8.64 million |
| Large | R2D2 | 1,920.6 | 4,024.9 | 37.5 billion | 5 days | 2.16 million |
| Large | MuZero | 2,041.1 | 4,999.2 | 20.0 billion | 12 hours | 1 million |
| Small | IMPALA | 191.8 | 957.6 | 200 million | – | – |
| Small | Rainbow | 231.1 | – | 200 million | 10 days | – |
| Small | UNREAL (per-game hyperparameter tuning) | 250 | 880 | 250 million | – | – |
| Small | LASER | 431 | – | 200 million | – | – |
| Small | MuZero Reanalyze | 731.1 | 2,168.9 | 200 million | 12 hours | 1 million |

The Results report MuZero outperforming R2D2 in 42 of 57 games. Supplementary Table S1's count of 37 best results for MuZero compares against the full listed set, including human results. For SimPLe, S1 contains scores for 36 games and marks the others unavailable. The article's statement about comparison with SimPLe should be read with that coverage limit.

### Evaluation protocols and repeatability

The Atari Methods describe mean reward over 1,000 episodes per game, with an episode limit of 30 min or 108,000 frames. The no-op protocol randomizes the number of initial no-ops between 0 and 30. The human-start protocol samples initial positions from expert play. The corresponding Ms. Pac-Man rows in Supplementary Tables S1 and S2 show different raw and normalized scores under the two starting protocols. The raw means agree numerically with the corresponding Ms. Pac-Man entries of atari_results.json.

| Setting | Source | MuZero mean reward | Standard error | Standard deviation | Human-normalized (%) |
|---|---|---:|---:|---:|---:|
| Random no-op starts | Supplementary Table S1 | 243,401.10 | 1,306.58 | 41,317.61 | 3,658.7 |
| Human starts | Supplementary Table S2 | 230,650.24 | 1,655.88 | 52,363.39 | 1,518.4 |

**Repeatability discrepancy.** Supplementary Fig. S1 describes 10 separate training runs for each displayed game. The publisher's atari_repeatability.json has 10 run IDs for each of Breakout, Gravitar, Q*bert and Seaquest, and 8 IDs for Ms. Pac-Man (1–6, 9 and 10). The file leaves the reason for the two absent IDs and their relationship to the plotted summary unresolved. This count concerns released training runs. Tables S1 and S2 report a separate episode-level evaluation.

### Search and learning ablations

- **Longer search (Fig. 3a–b and Supplementary Fig. S3a–b).** For Go, the reported comparison found comparable performance with the simulator-based search at thinking times up to 10 s, after training with search at about 0.1 s per move. On Atari the mean human-normalized score improved modestly and levelled off around 100 simulations. The authors suggest model inaccuracy may account for the difference in scaling.
- **Replacing policy improvement with Q-learning (Fig. 3c).** In Ms. Pac-Man, a model-free alternative in the MuZero framework used an action-value head and no search during training or evaluation. It reached a final score comparable to R2D2 and lower than the MCTS-trained version. The proposed explanation about a stronger search-based training signal is the authors' conjecture.
- **Training search budget and sticky actions (Fig. 3d and Supplementary Figs. S3c–d and S5).** The Ms. Pac-Man training ablation holds evaluation at 50 simulations per move. The authors report effective learning with 6 simulations per move at training, below the 8 actions discussed for that game. S5 compares the default simulator with a 25% sticky-action condition over 5 separate training runs per condition. It addresses deterministic transitions for that game.

## Figures

[figure-extract-deferred] The text descriptions below reference the publisher captions and labels and were checked against annotation-safe page renders.

- **Fig. 1 (p. 605)** shows the rollout through hidden states, action selection from root search visits, and joint training using trajectories from replay.
- **Fig. 2 (p. 606)** follows chess, shogi and Go Elo and Atari human-normalized returns through training, with the comparison changing from AlphaZero to R2D2 in the Atari panel.
- **Fig. 3 (p. 607)** compares Go search time, Atari simulation budgets, a Ms. Pac-Man Q-learning baseline and training with different search budgets.
- **Supplementary Fig. S1** shows between-run variability for five Atari games. The table below the curves reports mean and standard deviation at the end of training.
- **Supplementary Fig. S2** collects the model, search, learning rule and loss equations, including separate reward/value targets by setting.
- **Supplementary Fig. S3** shows evaluation search depths and the gap between search-based action selection and the raw policy. Go shows a larger gap than Ms. Pac-Man.
- **Supplementary Fig. S4** shows per-game Atari learning curves with episode-level variability.
- **Supplementary Fig. S5** compares default and sticky-action Ms. Pac-Man training.

Source: Schrittwieser et al. (2020), *Mastering Atari, Go, chess and shogi by planning with a learned model*, main Figs. 1–3 and Supplementary Figs. S1–S5.

## Key innovation

Policy, value and reward are the prediction targets for the same iterable model. The search expands hypothetical actions in the learned state space and produces an improved action distribution. Training on that distribution couples model learning to policy improvement.

## Lineage

- **Builds on AlphaZero** (silver2018alphazero, bibliographic reference). On p. 604 the authors state that MuZero builds on AlphaZero's search and policy iteration. The changes let the search use learned dynamics and handle single-agent domains with intermediate rewards. Ref. 5 is David Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play*, *Science* 362, 1140–1144 (2018). [Journal record](https://doi.org/10.1126/science.aar6404)
- **Led to.** This source does not identify a later paper as a descendant. The **Connections** section gives neighbouring methods and comparison points.

## Connections

- [AlphaGo](src-alphago-2016.md) — earlier policy/value-guided tree search in Go. The MuZero paper cites it in the motivation and names AlphaZero for the direct extension.
- [DQN](src-dqn-2013.md) — model-free Atari control through action values. Fig. 3c compares with R2D2 and with an action-value ablation in the MuZero framework.
- [Ha and Schmidhuber's World Models](src-world-models-2018.md) — ref. 25, part of the discussion of latent-state prediction. It uses a VAE to encode observations, a probabilistic latent transition model and a separate controller. MuZero's latent training losses target reward, value and policy for search.
- [ResNet](src-resnet-2015.md) — context for residual network blocks. The MuZero Methods cite the later residual identity-mapping paper (ref. 35) for the block detail.

## Common confusions

- **Model-free control and learned-model search.** MuZero's policy head could directly rank actions. In the main algorithm, its prior guides a search over transitions imagined by $`g_\theta`$. The raw policy appears as a separate evaluation condition.
- **Planning without an internal rules engine and real play.** The real environment still supplies transitions, rewards and root legal actions. Removing the simulator from tree expansion is a narrower claim than learning without interaction or action definitions.
- **Recurrent dynamics and an LSTM.** Here recurrence means applying the same learned dynamics function to successive state/action pairs. The paper describes convolutional residual blocks for its representation and dynamics.
- **Training unroll and evaluation depth.** The reported training loss unroll uses $`K=5`$. Evaluation tree depth depends on which nodes search visits and can exceed that horizon. Supplementary Fig. S3a–b plots this difference.

## Glossary terms

- **Policy prior** — the learned action distribution $`p^k`$ used to guide branch exploration.
- **Search policy** — the distribution $`\pi_t`$ obtained from root action visit counts in search.
- **Value target** — the terminal outcome or bootstrapped return $`z_t`$ used to train the value estimate.
- **PUCT** — tree selection rule coupling estimated value with an exploration bonus based on the policy prior and visit counts.
- **Reanalysis** — revisiting stored positions and recomputing search targets with an updated model.
- **Sticky actions** — Atari test condition in which the simulator may repeat the preceding action in place of the selected one.

## Quotes

- “MuZero also extends AlphaZero” — p. 604, introduction.
- “has no semantics of environment state attached to it” — p. 606, “MuZero algorithm,” describing the internal state.

## Open Questions

- Can a shared model train across games or transfer to a new environment without additional training? The reported experiments train one network per game (Methods, “Training”).
- How do stochastic transitions, continuous action spaces and imperfect information affect the search and learned targets? These extensions are left to future work (Methods, “Comparison to AlphaZero”).
- Can the missing Ms. Pac-Man entries in the released repeatability file be reconciled with the experimental count reported in Supplementary Fig. S1?

