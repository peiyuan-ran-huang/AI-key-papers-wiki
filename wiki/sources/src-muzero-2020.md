---
title: "Mastering Atari, Go, chess and shogi by planning with a learned model"
type: source
tags: [RL, CNN, MCTS, atari, world-model, policy-improvement, self-play]
created: 2026-11-26
last_updated: 2026-12-28
status: cross-verified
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
lineage: [oh2017vpn, silver2017predictron, silver2018alphazero]
audit_scope: facts-and-teaching
audited_on: 2026-12-14
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-14
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Mastering Atari, Go, chess and shogi by planning with a learned model (2020)

## TL;DR

MuZero learns to search over hypothetical actions using a model that predicts which moves look promising, the likely cumulative return and the immediate reward. In the reported evaluations it matched AlphaZero's board-game performance overall and improved on the reported mean and median human-normalized Atari scores of R2D2 across 57 games.

## 🎓 For the newcomer

- **Intuition** — Think a few moves ahead with a compact internal representation. The model estimates what an action earns now, which moves are promising next and how well play might end. Search uses those estimates to revise the action choice. The learner then trains on the revised choices and on rewards observed in play.
- **Prerequisites** — Start with action-value estimates in [deep reinforcement learning](src-dqn-2013.md) (the linked page covers the 2013 preprint; MuZero cites the 2015 *Nature* DQN paper, ref. 39), tree search guided by policy and value networks in [AlphaGo](src-alphago-2016.md), and [residual CNNs](src-resnet-2015.md) for the network building blocks.
- **Analogy** — In a healthcare planning exercise, a model could summarize a patient's record to compare the immediate costs and later expected outcomes of several follow-up schedules. It could be assessed on those outcomes without reconstructing the full record. This is an analogy for what the learned summaries retain. MuZero's game experiments provide no evidence about the causal effects of clinical decisions.
- **Why it mattered** — The experiments put learned-model planning into the same benchmark conversation as simulator-based board-game search and model-free Atari agents. The model, search and learning targets form a feedback loop, so a better search policy can become the next training target.

## Background

Schrittwieser and colleagues published the article in *Nature* in 2020. Search in AlphaZero depends on a simulator for transitions, legal moves at interior nodes and termination during hypothetical play. The paper asks which of those functions a learned model can supply. It places MuZero alongside value-equivalent approaches that learn quantities needed for decisions. It calls value prediction networks (ref. 33) “perhaps the closest precursor to MuZero” and distinguishes their value-only lookahead from MuZero's policy-and-value predictions (pp. 604–606; the simulator's three roles are listed in Methods, “Comparison to AlphaZero”).

## Method

### Three learned functions

At real time $`t`$, track the observation history $`o_1,\ldots,o_t`$. Within a search, index hypothetical steps by $`k`$:

| Function | Input and output | Use |
|---|---|---|
| Representation $`h_\theta`$ | $`s^0=h_\theta(o_1,\ldots,o_t)`$ | Initialize the hidden state at the search root. |
| Dynamics $`g_\theta`$ | $`r^k,s^k=g_\theta(s^{k-1},a^k)`$ | Predict an immediate reward and a successor hidden state for a candidate action. The reported model is deterministic. |
| Prediction $`f_\theta`$ | $`p^k,v^k=f_\theta(s^k)`$ | Predict an action prior and future cumulative return from the hidden state. |

The three functions share a training objective. A hidden state can support useful search even when it omits details needed to reconstruct the observations. The board-game representation and dynamics use convolutional residual blocks, and the Atari representation downsamples the input before its dynamics operate in latent space. For Atari, the input includes the last 32 RGB frames at 96 × 96 and their corresponding actions. In Atari, the reward and value heads use transformed categorical targets on a support of 601 integers from −300 to 300; for chess, Go and shogi, rewards and values use the same squared error loss as AlphaZero (Methods, “Observation and action encoding” and “Network architecture”; p. 606).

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

The supplement's pseudocode describes the interface between the self-play workers, replay, search and training loop. The environment, network inference and scalar loss include placeholders, so the listing specifies the algorithm at a higher level than an executable reproduction. The paper gives the pseudocode as the file pseudocode.py in the Supplementary Information (Methods, “Code availability”).

## Results

### Board games and Atari

- **Board games (Fig. 2 and Results, pp. 606–607).** With 800 simulations per move for both players, MuZero reached comparable playing strength to AlphaZero in chess and shogi and slightly exceeded it in Go. That protocol is the Fig. 2 caption's. The Methods describe the Elo ratings as computed from an 800-simulations-per-move tournament between iterations of MuZero during training and a baseline player (Stockfish, Elmo or AlphaZero respectively) using an equivalent search time of 100 ms per move, with the baselines' ratings anchored to publicly available values (Methods, “Evaluation”). The Atari panels use human-normalized reward and a different comparison agent.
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

**Repeatability discrepancy.** Supplementary Fig. S1 describes 10 separate training runs for each displayed game. The publisher's atari_repeatability.json has 10 run IDs for each of Breakout, Gravitar, Q*bert and Seaquest, and 8 IDs for Ms. Pac-Man (1–6, 9 and 10). For Ms. Pac-Man, the mean and standard deviation in the table under Fig. S1 (210,060.0 and 15,520.8) match the final values of those 8 released runs (mean 210,059.98, population standard deviation 15,520.76). Seaquest has 10 run IDs, but run 10 has no value at 1,000,000 training steps (its last entry is at 950,000), and the table's Seaquest values (806,233.8 and 330,129.0) match the 9 runs that have one (mean 806,233.80, population standard deviation 330,129.01). These figures were computed for this page from atari_repeatability.json. For both games, the caption's count of 10 runs is the element that disagrees. The released materials do not explain the absent runs. This count concerns released training runs. Tables S1 and S2 report a separate episode-level evaluation.

### Search and learning ablations

- **Longer search (Fig. 3a–b and Supplementary Fig. S3a–b).** For Go, the reported comparison found comparable performance with the simulator-based search at thinking times up to 10 s, after training with search at about 0.1 s per move. On Atari the mean human-normalized score improved modestly and levelled off around 100 simulations. The authors suggest model inaccuracy may account for the difference in scaling.
- **Replacing policy improvement with Q-learning (Fig. 3c).** In Ms. Pac-Man, a model-free alternative in the MuZero framework used an action-value head and no search during training or evaluation. The authors report identical results to R2D2, but the variant learned much more slowly than MuZero and converged to a much lower final score. The proposed explanation about a stronger search-based training signal is the authors' conjecture.
- **Training search budget and sticky actions (Fig. 3d and Supplementary Fig. S5).** The Ms. Pac-Man training ablation holds evaluation at 50 simulations per move. The authors report effective learning with 6 simulations per move at training, below the 8 actions discussed for that game. The paper pairs Fig. 3d with Supplementary Figs. S3c–d, in which a single network trained at a fixed budget (50 simulations per search in Ms. Pac-Man, 800 in Go) is evaluated at different numbers of simulations per search. S5 compares the default simulator with a 25% sticky-action condition over 5 separate training runs per condition. It addresses deterministic transitions for that game.

## Figures

[figure-extract-deferred] The text descriptions below reference the publisher captions and labels.

- **Fig. 1 (p. 605)** shows planning with the learned model in a search tree over hidden states, action selection from root search visits, and joint training with the model unrolled recurrently for $`K`$ steps using trajectories from replay.
- **Fig. 2 (p. 606)** follows chess, shogi and Go Elo and Atari human-normalized returns through training, with the comparison changing from AlphaZero to R2D2 in the Atari panel.
- **Fig. 3 (p. 607)** compares Go search time, Atari simulation budgets, a Ms. Pac-Man Q-learning baseline and training with different search budgets.
- **Supplementary Fig. S1** shows between-run variability for five Atari games. The table below the curves reports mean and standard deviation at the end of training.
- **Supplementary Fig. S2** collects the model, search, learning rule and loss equations, including value targets and value and reward losses that differ between games and general MDPs.
- **Supplementary Fig. S3** shows evaluation search depths and policy-improvement ablations in Ms. Pac-Man and Go. In Ms. Pac-Man the gap between search and the raw policy network is visible throughout training; the caption reports that in Go the improvement from longer searches is much larger than in Ms. Pac-Man.
- **Supplementary Fig. S4** shows per-game Atari learning curves with episode-level variability.
- **Supplementary Fig. S5** compares default and sticky-action Ms. Pac-Man training.

Source: Schrittwieser et al. (2020), *Mastering Atari, Go, chess and shogi by planning with a learned model*, main Figs. 1–3 and Supplementary Figs. S1–S5.

## Key innovation

Policy, value and reward are the prediction targets for the same iterable model. The search expands hypothetical actions in the learned state space and produces an improved action distribution. Training on that distribution couples model learning to policy improvement.

## Lineage

**Grew out of**

- Oh, Singh and Lee, 2017, Value prediction network (`oh2017vpn`; idea; no page here). For: MuZero algorithm: tree-based search combined with a learned model that predicts policy, value function and reward. Kept: A learned model of the task that is tied to the actions really taken and is used to look ahead when planning. Changed: MuZero also predicts the policy (which action to choose), where the earlier work has no such prediction and its search uses only predicted values. “Value prediction networks \[33\] are perhaps the closest precursor to MuZero: they learn an MDP model grounded in real actions; the unrolled MDP is trained such that the cumulative sum of rewards, conditioned on the actual sequence of actions generated by a simple lookahead search, matches the real environment.” (PDF p. 2)
- Silver et al., 2017, The predictron: end-to-end learning and planning (`silver2017predictron`; idea; no page here). For: MuZero algorithm (its learned model). Kept: a model that is unrolled and trained to predict value, not to match the real states. Changed: conditioned on actions, trained to predict the policy as well, and used inside a tree search. “The predictron \[29\] introduced value equivalent models for predicting value functions (without actions). Although the underlying model still takes the form of an MDP, there is no requirement for its transition model to match real states in the environment.” (PDF p. 2)
- Silver et al., 2018, A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play (AlphaZero) (`silver2018alphazero`; method; no page here). For: MuZero algorithm. Kept: search and policy iteration algorithms, policy and value network, training towards the results of the search. Changed: the given simulator is replaced by a learned model; extended to single-agent domains and to rewards on the way. “MuZero builds on AlphaZero’s \[5\] powerful search and policy iteration algorithms, but incorporates a learned model into the training procedure. MuZero also extends AlphaZero to a broader set of environments” (PDF p. 1)

## Connections

- [src-alexnet-2012](src-alexnet-2012.md) (uses) AlexNet: MuZero’s network that turns the observation into a hidden state has a convolutional architecture, the same as AlphaZero’s; the paper cites AlexNet for the convolutional part.
- [src-dqn-2013](src-dqn-2013.md) (uses) DQN: The MuZero paper describes using a target network for steadier learning and cites the later DQN paper, Human-level control through deep reinforcement learning. It also follows that paper’s practice of repeating each Atari action four times.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: MuZero’s networks are built from residual blocks, as AlphaZero’s are. For them the paper cites a later paper of the ResNet authors, on identity mappings.
- [src-alphago-2016](src-alphago-2016.md) (compares-with) AlphaGo: The paper sets MuZero beside AlphaGo Zero, a later program of the AlphaGo line. That program plans with a given simulator of the game; MuZero plans with a model that it has learned, and is meant for more general settings.
- [src-world-models-2018](src-world-models-2018.md) (compares-with) World Models: World Models predicts how its internal picture of the environment will change, an approach that, as the MuZero paper says, still spends most of a model's capacity on detail that may not matter. MuZero's model predicts only moves, rewards and how promising a situation is.
- [world-model](../concepts/world-model.md) (applies) World model: The paper's program learns its own model of its surroundings and uses it to plan ahead, without knowing how they work. The model makes predictions that matter for planning: which actions to favour, how good the situation is, and the reward.
- [src-dreamer-2019](src-dreamer-2019.md) (later-work) Dreamer: A later paper that sets itself beside this work.

## Common confusions

- **Acting from the raw policy and acting from search.** MuZero's policy head could directly rank actions. In the main algorithm, its prior guides a search over transitions imagined by $`g_\theta`$. The raw policy appears as a separate evaluation condition. It is still trained towards search policies, so it is not the paper's model-free comparison, which is the Q-learning variant in Fig. 3c (see Results).
- **Planning without an internal rules engine and real play.** The real environment still supplies transitions, rewards and root legal actions. Removing the simulator from tree expansion is a narrower claim than learning without interaction or action definitions.
- **Recurrent dynamics and an LSTM.** Here recurrence means applying the same learned dynamics function to successive state/action pairs. The paper describes convolutional residual blocks for its representation and dynamics.
- **Training unroll and evaluation depth.** The reported training loss unroll uses $`K=5`$. Evaluation tree depth depends on which nodes search visits and can exceed that horizon. Supplementary Fig. S3a–b plots this difference.
- **AlphaGo, AlphaGo Zero and AlphaZero.** The linked [AlphaGo](src-alphago-2016.md) page covers the 2016 system, which it describes as using separate policy and value networks, training that starts from human expert games, and leaf evaluation blended with fast rollouts. MuZero's comparisons are with AlphaGo's successors: the Methods contrast MuZero with AlphaGo Zero (ref. 43) and AlphaZero (ref. 5), and the board-game baseline in Fig. 2 is AlphaZero. The paper likens MuZero's prediction function to “the joint policy and value network of AlphaZero” (p. 606).
- **A simulation in MuZero's search and a rollout.** Here one simulation is one descent of the tree by the PUCT rule, one expansion of a new leaf with one call each to $`g_\theta`$ and $`f_\theta`$, and one backup that bootstraps from the predicted leaf value $`v^l`$; the Methods divide the search into these three stages, with no rollout stage, a rollout here meaning a fast playout to the end of the game (Methods, “Search”). The [AlphaGo](src-alphago-2016.md) page describes simulations whose leaf evaluation also uses a fast rollout to the end of the game. Budgets such as 800, 50 or 6 simulations per move therefore count leaf expansions, not playouts. The [RAP](src-rap-2023.md) and [LATS](src-lats-2023.md) pages use “Simulation” for the phase of their tree search that runs on to a terminal state, a step MuZero's search does not have.
- **MuZero's learned model and a model of observations.** The paper sets MuZero apart from latent state-space models that reconstruct the observation stream or predict future latent states, an approach that “still focuses the majority of the model capacity on potentially irrelevant detail” (p. 605). MuZero's hidden state has no requirement to reconstruct the observation or to match the true state of the environment; it is trained only to estimate the policy, value function and reward (p. 604). Its dynamics function is deterministic in this paper.

## Glossary terms

- **Policy prior** — the learned action distribution $`p^k`$ used to guide branch exploration.
- **Search policy** — the distribution $`\pi_t`$ obtained from root action visit counts in search.
- **Value target** — the terminal outcome or bootstrapped return $`z_t`$ used to train the value estimate.
- **PUCT** — tree selection rule coupling estimated value with an exploration bonus based on the policy prior and visit counts.
- **Reanalysis** — revisiting stored positions and recomputing search targets with an updated model.
- **Simulation** — one selection, expansion and backup pass of MuZero's search, which values its new leaf with the predicted value rather than a playout to the end of the game.
- **Sticky actions** — Atari environment setting in which, at each time step, there is a 25% chance that the selected action is ignored and the previous action is repeated; Supplementary Fig. S5 trains MuZero with it.

## Quotes

- “MuZero also extends AlphaZero” — p. 604, introduction.
- “has no semantics of environment state attached to it” — p. 606, “MuZero algorithm,” describing the internal state.

## Open Questions

- Can a shared model train across games or transfer to a new environment without additional training? The reported experiments train one network per game (Methods, “Training”).
- How do stochastic, continuous, non-stationary or temporally extended environments, imperfect information or general-sum games affect the search and learned targets? The paper leaves these generalizations to future work (Methods, “Comparison to AlphaZero”).
- Why do the released repeatability data hold 8 Ms. Pac-Man runs (no IDs 7 and 8) and only 9 Seaquest runs that reach 1,000,000 training steps, when Supplementary Fig. S1 reports 10 training runs?
