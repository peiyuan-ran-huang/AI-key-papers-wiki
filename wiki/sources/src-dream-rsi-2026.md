---
title: "Dream-RSI: Recursive Self-Improvement through Evolving Worlds"
type: source
tags: [recursive-self-improvement, exploration, replay, lasso, kernel-optimization, agent-harness]
created: 2026-11-24
last_updated: 2026-12-24
status: cross-verified
sources: [zheng2026dreamrsi]
citation_key: zheng2026dreamrsi
arxiv_id: "2609.14858"
year: 2026
category: agent
architecture_family: other
paradigm: other
task: exploration-policy-optimization
venue: "arXiv preprint v2"
key_innovation: "Completed discovery trees become replay simulators for evaluating and improving the policy that allocates future discovery attempts."
lineage: [ha2018worldmodels, hafner2023dreamerv3]
audit_scope: facts-and-teaching
audited_on: 2026-12-10
audited_by: paper-audit-v0.23.0; claude-code (claude-opus-5-5)
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-10
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Dream-RSI: Recursive Self-Improvement through Evolving Worlds (2026)

## TL;DR

Dream-RSI keeps the discovery agent fixed and repeatedly rewrites the policy that directs its search. The system tests candidate policies by replaying branches of previous discovery trees, then uses the best replay-scoring policy to gather new experience. The paper reports results on nine tasks in four domains, with fewer discovery-agent calls in several comparisons (§§1, 4).

**Source.** Tong Zheng et al., arXiv v2, 6 October 2026. The page uses the admitted v2 PDF, including appendices A–E. [Version record](https://arxiv.org/abs/2609.14858v2).

## 🎓 For the newcomer

- **Intuition.** An agent trying to find a faster algorithm can refine a promising attempt, try a different direction, or stop. Every real attempt costs time and leaves a record of what happened. Dream-RSI uses those records to see which search rules would have found good recorded attempts sooner, then tries an improved rule on the next live search.
- **Prerequisites.** A search tree records choices and their branches. See [Language Agent Tree Search](src-lats-2023.md) for an example. A simulator gives a decision-maker feedback about an action before a real-world trial. See [planning with a world model](src-rap-2023.md) for a contrasting use.
- **Analogy.** Imagine that a simulation study logged completed runs from several estimator configurations. You could replay the logged results in a different order to see which rule would have found a satisfactory estimator sooner. A configuration with no logged run would still need new evaluation. This is an analogy for allocating compute across attempts.
- **Why it mattered.** The work makes the strategy that spends discovery compute an object of improvement. Each live run supplies reusable feedback for testing many later decisions about branching, refinement and stopping (§§1–3).

## Background

Agent-driven discovery iterates over proposals, evaluates them and feeds the results back into the search. It is expensive to improve the search strategy itself because its quality can become apparent only after a long rollout. The authors frame this as a meta-level problem and draw an analogy to model-based reinforcement learning, where a model of the environment can make policy evaluation cheaper (§§1–2).

## Method

**Online exploration (§3).** Each attempt node records a candidate's evaluation score, observations and filesystem snapshot. The root $`r`$ holds the initial workspace. At each round the policy selects a batch of up to $`W`$ eligible nodes from the root and the current leaves. The fixed discovery agent resumes each selected workspace, generates a candidate, and submits it to a fixed evaluator. Selecting the root opens a branch, while selecting a leaf continues its branch. Completed earlier rollouts can inform the agent's proposals. An empty batch or the round cap ends the rollout. The completed tree $`\mathcal{T}_t`$ joins history $`\mathcal{H}_t`$.

**Offline replay (§3).** A candidate policy sees the revealed prefix of one recorded tree at a time. The same batch interface reveals stored children and outcomes instead of executing new proposals. In the formal replay, selecting the root exposes its earliest unrevealed child, and selecting a leaf can expose its recorded continuation. Branch order therefore follows the original parent–child relationships. Replay stops on an empty batch, the replay-round limit, or exhaustion of the tree. Appendix D.2 describes a prefix-only controller and a separate pre-rollout decision on grid width and depth.

**What gets optimized (§3, Eq. 1).** For each historical world the policy is tested at budget preferences $`\rho \in \{0, 0.25, 0.5, 0.75, 1\}`$. The attained best score is expressed relative to that world's best recorded score. The replay objective rewards the normalized area dominated by the quality–call-count frontier and subtracts a penalty based on sequential rounds per call. Parallel batches can reduce the latter term. The policy-development agent uses replay scores and trajectories to revise the executable policy. The reported configuration compares the current policy with three new versions ($`M = 4`$, Appendix B.2), averaging scores across the stored trees. Including the incumbent ensures that the selected policy does at least as well on that fixed replay pool and objective. Its live results remain an empirical question.

## Results

On the scientific discovery tasks, Recursive Fixed Exploration shares the discovery agent, evaluator, initialization, per-round budget limit and first-round policy. It retains that policy in later rounds. Discovery compute is the count of discovery-agent calls (§4).

| Domain and measure | Reported result | Locator |
| --- | --- | --- |
| GPU kernels, inverse runtime (1/ms) | Compared with Recursive Fixed Exploration, comparable performance with 2.43× and 1.79× fewer generations on VGG16 and LayerNorm, respectively. Performance was 2.09× and 1.44× higher on ConvDiv and ConvMax, respectively, at comparable discovery budgets. | §4.1, Figure 3 |
| Mathematics, task-specific objective | Dream-RSI scored 1.145427 on Sum–Difference (fixed 1.144047, higher is better), 2.635983 on Circle Packing (tied with the strongest listed result) and 1.456375 on Autocorrelation (fixed 1.456001, lower is better). | §4.2, Table 1 |
| Lasso path, runtime on six held-out datasets | Gemini-3.1-Pro fixed → Dream-RSI moved from 3587.1 to 2931.0 ms and from 550 to 317 calls. Gemini-3.7-Flash moved from 2516.7 to 2350.6 ms and from 3200 to 1879 calls. | §4.3, Figure 4(a) |
| Agent harness, full-suite score | The discovered harness scored 0.8090, up from 0.7247 for the Terminus-Kira seed. Claude Code and the authors' Meta-Harness reproduction scored 0.75 and 0.79 under the reported evaluation setting. Terminal-Bench 2.1 had 89 tasks with two independent runs per task. | §4.4, Figure 5 |

**Lasso detail.** The discovery set contained 17 synthetic instances. The benchmark checks objective values against **sklearn** on fresh instances, separate from the timing instances (Appendix B.3). For Gemini-3.1-Pro, RCV1 drove the mean runtime gain while the other five held-out datasets were slower than fixed exploration. Gemini-3.7-Flash improved on five of the six datasets. The reported comparison against SimpleTES's 51,200 generations uses different model backbones (§4.3).

**Evidence limits.** The harness experiment omits the fixed-policy control because the authors estimate an additional full search would cost over $100,000 (§4). On ConvDiv, all-history replay reached 1.90 with 786 calls and current-history-only replay reached 1.59 with 430 calls (Table 2). That comparison trades greater performance for more discovery compute. Figure 6 reports that adding history-derived prompt guidance yielded lower final performance for both exploration methods on ConvDiv (§5).

**Artifacts.** Appendix E gives the Lasso solver and ConvDiv implementation. The solver pairs strong-rule screening with adaptive Cauchy–Schwarz KKT pruning and can refresh gradients when the pruning no longer saves enough work. The kernel combines the convolution and pooling work and defers scaling and bias to the final reduction (§§4.1, 4.3, Appendix E).

## Figures

[figure-extract-deferred] Descriptions paraphrase the paper's captions. No figure images are embedded. Guarded page renders were used to check Table 1 and Figures 3–5 where they support the reported results.

- **Figures 1 and 2.** The loop linking online search, construction of replay worlds and offline policy improvement, followed by an illustration of reordering or stopping a search over recorded branches.
- **Figures 3 and 4.** Kernel performance over generations and Lasso runtime on held-out datasets against discovery-agent calls.
- **Figure 5.** The evolution of the harness score and the full-suite comparison against other harnesses.
- **Figures 6 and 7.** The ConvDiv comparisons with prompt guidance, and the evolution of round-best performance and attempts.
- **Figure 8.** The PACEvolve KernelBench trajectories under the 48-hour wall-clock budget in Appendix C.

**Source attribution.** Zheng et al. (2026), *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*, arXiv v2, Figures 1–8.

## Key innovation

A completed search contributes both its best candidate and the evidence needed to score alternate ways of spending search effort. Replaying this evidence lets the agent screen executable exploration policies cheaply before another live rollout (§§2–3).

## Lineage

**Grew out of**

- [World Models](src-world-models-2018.md) (`ha2018worldmodels`; idea). For: History as Replay Simulator. Kept: Policies are evaluated and improved inside a model of the environment instead of by repeated real interaction. Changed: The simulator is not a learned network but the recorded tree of past discovery attempts, replayed without generating new outcomes. “By analogy to model-based reinforcement learning and World Models (Ha and Schmidhuber, 2018; Hafner et al., 2023) (§2), this discovery history can serve as a replay simulator” (PDF p. 2)
- Hafner, 2023, Mastering diverse domains through world models (DreamerV3) (`hafner2023dreamerv3`; idea; no page here). For: Dream-RSI, dreaming-based policy improvement. Kept: A policy is improved by letting it act inside a simulator built from collected experience ('dreaming'). Changed: Nothing is imagined by a learned dynamics model; recorded outcomes are replayed, and an agent rewrites the policy code. “By analogy to model-based reinforcement learning and World Models (Ha and Schmidhuber, 2018; Hafner et al., 2023) (§2), this discovery history can serve as a replay simulator” (PDF p. 2)

**Line of research**

- Dreamer family (learn a dynamics model from experience, improve the policy by imagined trajectories inside it): Hafner et al. 2019, 2020, 2023, 2025; the work of 2023 is also cited without the others, where the paper draws the analogy to its replay simulator.

**Source not named**

- The lightweight orchestration layer that makes branching, parallelism and stopping programmable: no source given.
- Replacing the policy code by an agent that inspects replay scores and rewrites it: no source given.

## Connections

- [src-world-models-2018](src-world-models-2018.md) (builds-on) World Models: Dream-RSI takes up the idea that a policy can be trained or tested inside a model of its environment instead of by repeated real trials. Its model is not a learned network: it is the recorded tree of past discovery attempts.
- [src-vggnet-2014](src-vggnet-2014.md) (uses) VGGNet: One test task of Dream-RSI is built on VGG16, the version of VGGNet with sixteen layers. The AI has to write program code that computes this network faster on a graphics processor without changing its results.
- [src-lats-2023](src-lats-2023.md) (contrasts-with) LATS: LATS uses tree search to guide an agent’s decisions. Dream-RSI tests new rules for choosing which branches to explore by replaying records of earlier searches.
- [src-medrsi-2026](src-medrsi-2026.md) (contrasts-with) MedRSI: Two frameworks with similar names, both for self-improvement from past experience. MedRSI turns diagnostic failures into new clinical tools; Dream-RSI uses past searches to improve the rules that guide later searches.
- [src-rap-2023](src-rap-2023.md) (contrasts-with) RAP: Both try out decisions in a simulated world. In RAP a language model plays the world and predicts what would happen; in Dream-RSI the simulator only returns outcomes recorded in earlier discovery runs, and exploration policies are compared in it.
- [src-dreamer-2019](src-dreamer-2019.md) (cites) Dreamer: Dream-RSI cites Dreamer as an example of improving policies through imagined experience in a learned model. Dream-RSI tests its exploration policies by replaying recorded outcomes from earlier searches.

## Common confusions

- **Improving the controller vs improving the artifact.** The discovery agent proposes artifacts such as a solver or harness. The policy-development agent revises a separate controller that chooses where to search next (§3).
- **Recorded replay vs a learned world model.** The replay world contains previously observed scores and continuations. A learned dynamics model can instead predict a state that the original trajectory did not visit (§2).
- **Replay quality vs live performance.** The replay objective scores decisions within the support of the logged trees. New live attempts can follow other trajectories, and the online agent may produce different candidates from the same starting workspace (§3).
- **Discovery compute vs deployed runtime.** The search budget counts discovery-agent calls. The Lasso runtime is the elapsed time of the discovered solver on an evaluation dataset (§4.3, Figure 4).

## Glossary terms

- **Exploration policy.** The executable rule for where to open new branches, where to continue, how to batch attempts and when to stop.
- **Discovery tree.** The record of attempted candidates, their parent workspaces and their evaluated outcomes.
- **Replay world.** A historical tree that reveals stored outcomes as a candidate policy traverses it.
- **Pareto frontier.** Here the score–cost points for which no other tested point achieves at least as much with no more work and a strict gain on either dimension.
- **Regularization path.** The fitted Lasso coefficients across a sequence of penalties.

## Quotes

- “Only the policy code changes” (§3, p. 4).
- “every branch is traversed in its recorded parent–child order” (§3, p. 5).

## Open Questions

- How well does a policy tuned on earlier discovery trees generalize when the strongest live branches differ from those recorded?
- In which tasks does scoring on a larger replay pool improve future search enough to justify the policy-development time and added online calls?
- How would a matched fixed-policy harness run change the attribution of the benchmark gains?
- Can replay logs from one set of computational research tasks help allocate search effort on genuinely held-out tasks?
