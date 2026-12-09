---
title: "Advancing mathematics research with AI-driven formal proof search"
type: source
tags: [LLM, agent, formal-proof-search, theorem-proving, lean, evolutionary-search]
created: 2026-11-24
last_updated: 2026-11-24
status: draft
sources: [tsoukalas2026formalproof]
citation_key: tsoukalas2026formalproof
doi: "10.1126/science.aej2213"
year: 2026
venue: "Science 394(6820), 234–239 (8 October 2026). Correction dated 18 November 2026."
category: agent
architecture_family: other
paradigm: other
task: formal theorem proving on open research problems
key_innovation: "AlphaProof Nexus makes compiler feedback part of LLM proof search and optionally coordinates incomplete proof sketches through an evolutionary population."
lineage: []
---
> **Status: `draft` (has not passed the checks).** AI models wrote this page, and it has not passed the wiki's AI checks. It may contain errors: check anything you rely on against the original source. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Advancing mathematics research with AI-driven formal proof search (2026)

## TL;DR

AlphaProof Nexus uses an LLM to revise Lean proof sketches and a formal checker to validate completed proofs. Its full-featured agent resolved nine of 353 attempted Erdős problems and proved 44 of 492 attempted OEIS conjectures. In a post hoc comparison on the nine Erdős successes, the basic agent also solved all nine. (pp. 234–236)

## 🎓 For the newcomer

- **Intuition** — Give a language model a precise mathematical statement and an unfinished proof. The compiler identifies which steps work and which goals are still open. The model revises the proof until the checker can validate it. (pp. 234–235)
- **Prerequisites** — [Search over partial reasoning states](src-tot-2023.md) and [tool feedback in language-agent search](src-lats-2023.md). A Lean tactic is a proof step, a goal is a statement still to prove, and a sketch can temporarily contain incomplete steps. (p. 234)
- **Analogy** — In a statistical pipeline, diagnostics can help refine an analysis, while checking whether the estimand represents the research question takes subject-matter judgment. Similarly, Lean checks an argument for a formal statement, while a mathematician may still need to check whether that statement expresses the intended conjecture. (pp. 235–236)
- **Why it mattered** — The authors applied feedback-guided formal proof search to open research problems at scale, including cases whose solutions required new constructions. The post hoc comparison showed what compiler feedback could accomplish in a search loop with no shared population. (pp. 234, 236, 238–239)

## Background

Subtle mistakes in informal LLM proofs can propagate through an argument and require expert review. The paper situates previous formal successes chiefly in competition mathematics and the formalization of previously available informal proofs. It asks whether formal verification can help drive discovery itself on open research problems. (p. 234, Supplementary Materials [SM] S7–S8)

This page uses the Science article and its Supplementary Materials, both marked corrected 18 November 2026. The correction credits Gideoni, Risi and Gal (ref. 93) with a concurrent observation about simple agentic loops and evolutionary search. (p. 239, SM S1, S73)

## Method

- **Input and acceptance.** The input is a Lean file with the theorem statement, its dependencies and a proof body initially left as `sorry`. The user marks editable regions using `EVOLVE-BLOCK` for code and `EVOLVE-VALUE` for expressions. Lean checks the evolving sketch and gives feedback. At the end of an episode, validation checks the original specification. For proof acceptance, SafeVerify checks the compiled proof and excludes disallowed axioms including `sorryAx`. (pp. 234–236, Fig. 1, SM S2–S3)
- **Agent variants.** (A) runs independent Gemini 3.1 Pro subagents with no shared state. Each multi-turn episode revises the sketch based on Lean feedback. The next episode can retain a valid incomplete sketch with a comment recording lessons. (B) adds an optional AlphaProof query that can return a proof, a disproof or failure on a subgoal. (C) adds evolutionary search over a shared population of sketches to the basic setup. (D) combines that population with access to AlphaProof. The authors use AlphaProof's low-compute tree search mode. (pp. 234–236, SM S2–S3, Figs. S4–S5)
- **Searching in (D).** The asynchronous controller samples one parent sketch and two inspiration sketches, then presents them and prior subgoal feedback to the prover. Validation can reuse a proof or disproof indexed by a hash of the exact Lean subgoal state. Unresolved new subgoals can be sent to AlphaProof. Valid incomplete sketches enter the population for Gemini 3.0 Flash raters to rank on plausibility, clarity and novelty. A Plackett–Luce model and Gibbs sampling turn rankings into strength estimates expressed as Elo scores. P-UCB uses normalized Elo and a visit-based exploration bonus to select a parent. (pp. 235–236, Fig. 2, SM S2–S6, Eqs. S1–S2)
- **Default parameters.** Table S1 lists 120 LLM calls, 5 AlphaProof tool calls, 90 search-and-replace calls, 15 concurrent proving tasks, 7 sketches per rating match, top-k of 64, P-UCB exploration constant 0.2, 2 inspiration sketches, 1000 Gibbs samples and 200 burn-in samples. The full-featured prover and rater prompts and the basic prover prompt appear in Figs. S6–S8. (SM S6–S7, S64–S66)

## Results

| Evaluation | Reported result | Scope and locator |
|---|---|---|
| Erdős problems | 9 of 353 attempted with (D), including two problems the authors describe as open for 56 years | The 353 were the then-available Lean statements in Formal Conjectures. The originating catalog had more than 1200 open problems. Searches stopped at 3000 episodes if no formal proof was found. The team checked statement fidelity after each solve. pp. 234–235, Table 1, SM S8. |
| OEIS conjectures | 44 of 492 | Gemini selected 500 problems from a corpus of 2649 and 8 were excluded after a Lean version upgrade. Test lemmas checked initial sequence terms. The authors manually reviewed the successes for faithful formalization and prior proof status. p. 236, SM S8–S9 and S28–S34. |
| Agent architectures | (A) solved all nine problems that (D) had solved. (D) was two to five times more cost-efficient than (A) and (B) on #138 and #125 and roughly half as cost-efficient on the other plotted problems. | Post hoc comparison on selected (D) successes. Fig. 3 presents six instances and Fig. S2 presents all nine. Costs describe successful runs. Fig. 3 excludes AlphaProof inference from the (B) and (D) estimates and separately discusses an estimated USD 60 adjustment. pp. 234, 237–238, SM S9–S10. |
| Prover and coding-agent comparisons | Standalone AlphaProof solved none of the nine in the reported tree-search setup. Three runs using smaller Gemini configurations also solved none. The Codex GPT-5.5 runs solved seven of nine and left #152 and #125 unsolved within 12 hours over two attempts. The Claude Code Opus 4.7 runs solved none. | These are specific model, tool and budget configurations on the same selected set. The authors report approximately 64 v6e TPU hours per problem for standalone AlphaProof and no available token or cost estimates for the Codex sessions. p. 238, SM S10–S11. |

**How the comparison was measured.** The authors ran 100 independent single-subagent attempts per problem for each of (A) and (B) and grouped attempts to estimate performance with parallel search. For each of (C) and (D), each problem used 10 attempts with 10 subagents per attempt. Cost in successful groups for (A) and (B) sums work through the earliest success. Figure 3 gives one standard error interval for (A) and (B) and single point estimates for (C) and (D). The paper emphasizes large variance across runs. (pp. 237–238, Fig. 3, SM S9–S10)

**Proofs and deployments.** The supplement gives team-reviewed natural-language proofs for the Erdős results, two OEIS examples (A051293 and A228143), restricted bipartite reconstruction, type-2 codimension-3 pure O-sequences and Anchored Gradient Descent-Ascent. In the optimization example, the agent searched for the schedule and proved an $`\mathcal{O}(1/t)`$ last-iterate rate for the squared gradient norm in the stated smooth convex–concave setting. In graph reconstruction, the unrestricted bipartite statement remains open. For Green's #57, numerical search produced a candidate for the intended complex-valued problem and the agent formally verified the counterexample. The quantum-optics results include $`N=d\in\{4,6,10\}`$. (pp. 236–238, SM S11–S58, especially S28–S55)

**Source discrepancies.** The main Table 1 wording for Erdős #741(ii) says the two component sumsets have bounded gaps for all partitions. SM S21–S22 asks whether they *cannot both* have bounded gaps under any partition and gives a construction for that statement. For #125, the prose on p. 236 repeats base 3 in the approximation. Table 1 and SM S17–S18 use bases 3 and 4. For #26, Table 1 attaches upper density to the shifted set, while SM S22–S24 bounds the upper density of the set of multiples after a shift. (pp. 236–237, Table 1, SM S17–S24)

## Figures

[figure-extract-deferred] Raster embedding is deferred. The descriptions below summarize the captions.

- **Fig. 1 (p. 235)** shows a Lean theorem input, refinement prompts and an example run on Erdős #125.
- **Fig. 2 (p. 236)** shows generation and validation, the optional AlphaProof tool and the evolutionary population with prover and rater subagents.
- **Fig. 3 (p. 238)** plots solve rate versus mean inference cost for six Erdős instances across four agents.
- **Figs. S1–S3 (SM S59–S61)** show the distribution of successful-run cost, solve rate versus mean inference cost across the nine instances and successful-run wall-clock time.
- **Figs. S4–S5 (SM S62–S63)** give the full-featured and basic agent pseudocode.
- **Figs. S6–S8 (SM S64–S66)** give the full-featured prover and rater prompts in condensed form and the full basic prover prompt.

Source for all figures — Tsoukalas et al. (2026), corrected Science article and Supplementary Materials.

## Key innovation

The system keeps incomplete formal proofs useful during search. Lean gives feedback after edits, and validated partial sketches can persist between episodes. In the evolutionary variants, predicted sketch quality guides resampling before the formal check can certify a complete solution. The comparison across variants separates the shared search mechanism from access to the specialist prover. (pp. 234–236, SM S2–S6)

## Lineage

- **Builds on.** The evolutionary agent (C) is described as inspired by AlphaEvolve (ref. 7). Agent (D) combines this evolutionary capability with AlphaProof, and the supplement explicitly reports AlphaEvolve component reuse and identifies prompting choices drawn from it. This is reuse of evolutionary machinery. AlphaProof itself is a callable proof tool (ref. 3). Lean, SafeVerify, Elo ratings and P-UCB have implementation roles described in the source. (pp. 234–236, SM S2–S8)
- **Led to.** The authors report a subsequent extension of their convergence result by Cai and Zheng (ref. 24). They credit Gideoni, Risi and Gal (ref. 93) with concurrent methodological work. (pp. 236, 239)

## Connections

- **Related search framework** [Language Agent Tree Search](src-lats-2023.md) illustrates agent search with external feedback. In AlphaProof Nexus, the formal proof checker determines whether a completed sketch proves the target statement.
- **Related reasoning approach** [Tree of Thoughts](src-tot-2023.md) provides context for searching over partial reasoning states. Here the intermediate state is an editable Lean proof sketch. (pp. 234–236)

## Common confusions

- **Valid proof and faithful formalization.** A valid Lean proof establishes what the Lean statement says. The misformalized natural-density cases illustrate why the original problem and the formalized statement also need to be compared. (pp. 235–236, SM S17–S21)
- **Model preference and proof validity.** Higher Elo guides sampling. The failure analysis found high-scoring sketches that deferred the central difficulty to a closely related lemma or relied on purported results that expert inspection found to be hallucinated. The validator checks the completed proof. (pp. 235–236, SM S3–S5)
- **Simple-agent success and equal discovery performance.** The basic agent recovered all nine of (D)'s reported Erdős successes in a post hoc comparison. The evaluation of 353 open problems used (D), and the tested variants have different cost profiles. (pp. 234–235, 237–238)

## Glossary terms

- **Proof sketch** — A Lean file that may still contain unfinished goals marked with `sorry`. (p. 234)
- **Tactic** — An elementary proof step executed by Lean against the pending goals. (p. 234)
- **P-UCB** — The predictor-plus-upper-confidence-bound rule that trades off rated sketch quality and prior visits when selecting a parent. (SM S5)
- **Deformalization** — A natural-language rendering of a formal proof. Here the team reviewed and revised the LLM translations. (SM S11)

## Quotes

- “the basic agent solved all nine problems” (p. 234, introduction, post hoc comparison).
- “the reported costs reflect only the successful runs” (p. 237, Impact of agent architecture and model).

## Open Questions

- How would the systems compare under the same prospective search budgets across the original pool, including failed attempts? (pp. 237–238, SM S9–S10)
- How much does this approach transfer to areas with less mature Lean libraries? (pp. 235–236, 238–239)
- For Erdős #125, can the upper density also be established? The supplement distinguishes zero lower density from the question of upper density. (SM S17–S18)

