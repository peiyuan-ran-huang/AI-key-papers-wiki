---
title: "Advancing mathematics research with AI-driven formal proof search"
type: source
tags: [LLM, agent, formal-proof-search, theorem-proving, lean, evolutionary-search]
created: 2026-11-24
last_updated: 2026-12-20
status: cross-verified
sources: [tsoukalas2026formalproof]
citation_key: tsoukalas2026formalproof
doi: "10.1126/science.aej2213"
year: 2026
venue: "Science 394(6820), 234–239 (8 October 2026). Correction dated 18 November 2026."
category: agent
architecture_family: other
paradigm: other
task: formal-theorem-proving
key_innovation: "AlphaProof Nexus makes compiler feedback part of LLM proof search and optionally coordinates incomplete proof sketches through an evolutionary population."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-12-20
audited_by: paper-audit-v0.25.0
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship: Codex ingest 860fdb74 + Claude FIX-1, FIX-2, FIX-3 and FIX-4 (and one further edit of the Lineage section)): codex(gpt-6.2-sol) + claude(claude-opus-5-5), all four chunks CLEAN, report _meta/audit-reports/2026-12-20-1933-src-formal-proof-search-math-2026.md
cross_model_verified_on: 2026-12-20
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Advancing mathematics research with AI-driven formal proof search (2026)

## TL;DR

AlphaProof Nexus uses an LLM to revise Lean proof sketches and a formal checker to validate completed proofs. Its full-featured agent resolved nine of 353 attempted Erdős problems and proved 44 of 492 attempted OEIS conjectures. In a post hoc comparison on the nine Erdős successes, the basic agent also solved all nine. (pp. 234–236)

## 🎓 For the newcomer

- **Intuition** — Give a language model a precise mathematical statement and an unfinished proof. The compiler identifies which steps work and which goals are still open. The model revises the proof until the checker can validate it. (pp. 234–235)
- **Prerequisites** — [Search over partial reasoning states](src-tot-2023.md) and [tool feedback in language-agent search](src-lats-2023.md). A Lean tactic is a proof step, a goal is a statement still to prove, and a sketch can temporarily contain incomplete steps. (p. 234)
- **Analogy** — In a statistical pipeline, diagnostics can help refine an analysis, while checking whether the estimand represents the research question takes subject-matter judgment. Similarly, Lean checks an argument for a formal statement, while a mathematician may still need to check whether that statement expresses the intended conjecture. (pp. 235–236)
- **Why it mattered** — The authors applied feedback-guided formal proof search to open research problems at scale, including cases whose solutions required new constructions. In the post hoc comparison, the basic agent, with no shared population and no AlphaProof access, solved all nine problems; the authors attribute its success to “both this shift” in the LLM landscape “and the power of compiler feedback in grounding LLM reasoning”, and add that the full-featured agent “retains an advantage on the hardest problems for now”. (pp. 234, 236, 238)

## Background

Subtle mistakes in informal LLM proofs can propagate through an argument and require expert review. The paper situates previous formal successes chiefly in competition mathematics and the formalization of previously available informal proofs. It asks whether formal verification can help drive discovery itself on open research problems. (p. 234, Supplementary Materials [SM] S7–S8)

The Science article and its Supplementary Materials are both marked corrected 18 November 2026. The correction added text acknowledging parallel work by Gideoni, Risi and Gal (ref. 93); the corrected Discussion reads: “A key methodological finding of our work is that simple agentic loops often outperform evolutionary methods in mathematical discovery. This observation was also concurrently made by Gideoni, Risi, and Gal (93).” (p. 239, SM S1, S73)

## Method

- **Input and acceptance.** The input is a Lean file with the theorem statement, its dependencies and a proof body initially left as `sorry`. The user marks editable regions using `EVOLVE-BLOCK` for code and `EVOLVE-VALUE` for expressions. Lean checks the evolving sketch and gives feedback. At the end of an episode, validation checks the original specification. For proof acceptance, SafeVerify checks the compiled proof and excludes disallowed axioms including `sorryAx`. (pp. 234–236, Fig. 1, SM S2–S3)
- **Agent variants.** (A) runs independent Gemini 3.1 Pro subagents with no shared state. Each multi-turn episode revises the sketch based on Lean feedback. The next episode can retain a valid incomplete sketch with a comment recording lessons. (B) adds an optional AlphaProof query that can return a proof, a disproof or failure on a subgoal. (C) adds evolutionary search over a shared population of sketches to the basic setup. (D) combines that population with access to AlphaProof. The authors use AlphaProof's low-compute tree search mode. (pp. 234–236, SM S2–S3, Figs. S4–S5)
- **Searching in (D).** The asynchronous controller samples one parent sketch and two inspiration sketches, then builds a prompt from the problem specification, the parent's Lean code and natural-language plan, and structured feedback from AlphaProof's previous attempts on the inspirations. Validation can reuse a proof or disproof indexed by a hash of the exact Lean subgoal state. Unresolved new subgoals can be sent to AlphaProof. Valid incomplete sketches enter the population for Gemini 3.0 Flash raters to rank on plausibility, clarity and novelty. A Plackett–Luce model and Gibbs sampling turn rankings into strength estimates expressed as Elo scores. P-UCB uses normalized Elo and a visit-based exploration bonus to select a parent. (pp. 235–236, Fig. 2, SM S2–S6, Eqs. S1–S2)
- **Default parameters.** Table S1 sets caps of 120 LLM calls in the agentic loop, 5 AlphaProof calls and 90 search-and-replace calls per episode, and 15 concurrent proving tasks, and lists 7 sketches per rating match, top-k of 64, P-UCB exploration constant 0.2, 2 inspiration sketches, 1000 Gibbs samples and 200 burn-in samples. The full-featured prover and rater prompts and the basic prover prompt appear in Figs. S6–S8. (SM S6–S7, S64–S66)

## Results

| Evaluation | Reported result | Scope and locator |
|---|---|---|
| Erdős problems | 9 of 353 attempted with (D), including two questions the authors describe as open for 56 years (#12(i) and #12(ii)) | The 353 were the then-available Lean statements in Formal Conjectures; the authors did not select which to attempt and note “a bias toward problems amenable to formalization in Lean”. The nine Table 1 entries span seven problem numbers: #12 and #741 each contribute parts (i) and (ii), #138 and #26 are marked as variants, and #26 “was not posed by Erdős himself”. The originating catalog had more than 1200 open problems. Searches stopped at 3000 episodes if no formal proof was found. The team checked statement fidelity after each solve. The supplement notes that the answer to #12(ii) implies the answer to (i) and that, after the solutions were shared, “a minor adjustment could be performed on the construction from the original paper to answer the questions”; the #846 result “was independently discovered by an internal model at OpenAI (68)” and, as was pointed out in the discussion on the ErdosProblems site, “also follows from a projection argument of Reiher, Rödl and Sales (69)”. pp. 234–235, Table 1, SM S8, S16, S26. |
| OEIS conjectures | 44 of 492 | From a corpus of 2649 open OEIS conjectures, Gemini was prompted to select 500 problems that are “non-trivial, mathematically interesting, not famous open problems, and good candidates for automated theorem-proving”, a Gemini-based agent formalized them, and 8 were excluded because of incompatibilities introduced by a Lean version upgrade. Test lemmas checked initial sequence terms. The authors manually reviewed the successes for faithful formalization and prior proof status. p. 236, SM S8–S9 and S28–S34. |
| Agent architectures | (A) solved all nine problems that (D) had solved. (D) was two to five times more cost-efficient than (A) and (B) on #138 and #125 and roughly half as cost-efficient on the other plotted problems. | Post hoc comparison on the nine Table 1 problems that (D) solved. Fig. 3 presents six instances and Fig. S2 presents all nine. Costs reflect only the successful runs, not the full computational investment required for problem discovery. Fig. 3 excludes AlphaProof inference from the (B) and (D) estimates; its caption states that accounting for the estimated AlphaProof cost of 60 USD “does not change the above outcomes beyond the margin of error”. pp. 234, 237–238, SM S9–S10. |
| Prover and coding-agent comparisons | Standalone AlphaProof solved none of the nine in the reported tree-search setup. Three runs using smaller Gemini configurations also solved none. The Codex GPT-5.5 runs solved seven of nine and left #152 and #125 unsolved within 12 hours over two attempts. The Claude Code Opus 4.7 runs solved none. | These are specific model, tool and budget configurations on the same nine problems. The smaller-model runs were agent (A) with Gemini 3.0 Flash or Gemini 3.1 Flash-Lite and the basic setup with AlphaProof and Gemini 3.0 Flash, each with K = 100 attempts grouped together and a 24-hour time budget. Standalone AlphaProof ran in tree-search inference mode with an allowed compute budget of approximately 64 v6e TPU hours per problem. Codex used GPT-5.5 with extra-high reasoning effort and Claude Code used Opus 4.7 with maximum reasoning effort, both in “goal” mode; the Claude Code prompt was strengthened after the system declined to attempt the problem in an initial run. No token or cost estimates were available for the Codex sessions in the Codex UI. pp. 237–238, SM S10–S11. |

**How the comparison was measured.** The authors ran 100 independent single-subagent attempts per problem for each of (A) and (B) and grouped attempts to estimate performance with parallel search. For each of (C) and (D), each problem used 10 attempts with 10 subagents per attempt. Cost in successful groups for (A) and (B) sums work through the earliest success. Figure 3 gives one standard error interval for (A) and (B) and single point estimates for (C) and (D). The paper emphasizes large variance across runs. (pp. 237–238, Fig. 3, SM S9–S10)

**Proofs and deployments.** The supplement's team-reviewed natural-language proofs include those for the Erdős results, two OEIS examples (A051293 and A228143), restricted bipartite reconstruction, type-2 codimension-3 pure O-sequences and Anchored Gradient Descent-Ascent. In the optimization example, the agent searched for the schedule and proved an $`\mathcal{O}(1/t)`$ last-iterate rate for the squared gradient norm in the stated smooth convex–concave setting. In graph reconstruction, the unrestricted bipartite statement remains open. For Green's #57, numerical search produced a candidate for the intended complex-valued problem and the agent formally verified the counterexample. The quantum-optics results include $`N=d\in\{4,6,10\}`$. (pp. 236–238, SM S11–S58, especially S28–S55)

**Source discrepancies.** The main Table 1 wording for Erdős #741(ii) says the two component sumsets have bounded gaps for all partitions. SM S21–S22 asks whether they *cannot both* have bounded gaps under any partition and gives a construction for that statement. For #125, the prose on p. 236 repeats base 3 in the approximation. Table 1 and SM S17–S18 use bases 3 and 4. For #26, Table 1 attaches upper density to the shifted set, while the theorem and proof on SM S22–S24 bound the upper density of the set of multiples after a shift; the closing remark on S24 uses Table 1's wording. (pp. 236–237, Table 1, SM S17–S24)

**Stated limitations.** The authors write that “At present, our agents’ successes are concentrated in areas such as combinatorics, convex optimization, and number theory, where Lean’s mathematics library (33) is mature and tasks often decompose into tractable subgoals”, that “Even most Erdős problems remain out of reach, let alone problems that require extensive new theory”, and that the agents “inherit the biases of their underlying LLMs and exhibit high search variance”. (p. 238)

## Figures

[figure-extract-deferred] Raster embedding is deferred. The descriptions below summarize the captions.

- **Fig. 1 (p. 235)** shows a Lean theorem input, refinement prompts and an example run on Erdős #125.
- **Fig. 2 (p. 236)** shows generation and validation, the optional AlphaProof tool and the optional evolutionary population with prover and rater subagents.
- **Fig. 3 (p. 238)** plots solve rate versus mean inference cost for six Erdős instances across four agents.
- **Figs. S1–S3 (SM S59–S61)** show the distribution of successful-run cost, solve rate versus mean inference cost across the nine instances and successful-run wall-clock time.
- **Figs. S4–S5 (SM S62–S63)** give the full-featured and basic agent pseudocode.
- **Figs. S6–S8 (SM S64–S66)** give the full-featured prover and rater prompts in condensed form and the full basic prover prompt.

Source for all figures — Tsoukalas et al. (2026), Advancing mathematics research with AI-driven formal proof search (Science, corrected version), Figs. 1–3, and its Supplementary Materials, Figs. S1–S8.

## Key innovation

The system keeps incomplete formal proofs useful during search. Lean gives feedback after edits, and validated partial sketches can persist between episodes. In the evolutionary variants, predicted sketch quality guides resampling before the formal check can certify a complete solution. The post hoc comparison across variants, on the nine Table 1 problems, contrasts the shared search mechanism with access to the specialist prover. The authors present the work as “the first demonstration of this method’s value in solving open problems at scale”, the method being LLM generation of formal proofs in formal languages such as Lean (p. 234), and report as a key methodological finding that simple agentic loops often outperform evolutionary methods (p. 239). (pp. 234–236, 239, SM S2–S6)

## Lineage

- **AlphaEvolve (ref. 7), with no `lineage:` key, by owner ruling.** The main text says “Separately, we developed an evolutionary agent (C), inspired by AlphaEvolve (7), in which prover subagents sample from and contribute to a shared population database of sketches”, that in the full-featured agent “subagents are coordinated using an evolutionary algorithm (7)”, and that agent (D) combines “the AlphaProof and evolution capabilities” (pp. 234–235). The supplement says “Our implementation of agent (D) reuses several components of AlphaEvolve. However, the fundamental difference between the two systems is that AlphaEvolve aims to find programs that optimize a quantitative reward function, while the goal of our agents is to find proofs that pass a boolean formal verification criterion” (SM S8). Its controller description chooses a nonzero number of inspiration sketches “following experimental evidence from AlphaEvolve (7)” and adds “As in AlphaEvolve, the controller encourages diversity” (SM S2). Two of the quoted sentences give AlphaEvolve a role in the design of a named agent, and the roles differ: “inspired by” is said of agent (C), and “reuses several components” is said of agent (D), without naming the components and with a stated “fundamental difference between the two systems”. The other sentences quoted here say what the system uses or follows: the algorithm that coordinates the subagents, the evidence behind a nonzero number of inspiration sketches, and the practice of encouraging diversity. The owner ruled on 2026-12-10 that the main-text sentence on agent (C) and the SM S8 sentence on agent (D) emit no AlphaEvolve key; the ruling covers that sentence pair only (`_meta/decisions/0024` § Applied case, 2026-12-10).
- **Tools and components, with no `lineage:` key.** In the basic agent (A), each prover subagent is described as a “Ralph loop” (ref. 13) consisting of a sequence of episodes (p. 234; SM S2). The paper uses AlphaProof (ref. 3) “as a focused proof tool” (p. 234), the Lean compiler to check every sketch, SafeVerify for final validation (SM S3), Elo ratings from rater subagents, and “a sampling procedure based on the P-UCB formula (14, 15)” to select parent sketches (p. 235). These are tools and constituents of the system, not per-work derivation claims. Ref. 22 is a comparator for an agent-produced result: the Anchored GDA proof is described as “thereby tightening an existing slower bound (22)” and as departing “from continuous-time ordinary differential equations (ODE) analysis used in previous work” (p. 236), so it carries no key either. (pp. 234–236, SM S2–S5)
- **Led to.** The authors report a subsequent extension of their convergence result by Cai and Zheng (ref. 24). (pp. 236, 239)

## Connections

- **Related search framework** [Language Agent Tree Search](src-lats-2023.md) illustrates agent search with external feedback; the paper does not cite it. In AlphaProof Nexus, the formal proof checker determines whether a completed sketch proves the target statement.
- **Related reasoning approach** [Tree of Thoughts](src-tot-2023.md) provides context for searching over partial reasoning states; the paper does not cite it. Here the intermediate state is an editable Lean proof sketch (pp. 234–236).

## Common confusions

- **Valid proof and faithful formalization.** A valid Lean proof establishes what the Lean statement says. The misformalized natural-density cases illustrate why the original problem and the formalized statement also need to be compared. Green's #57 is a second case: the agent solved a real-valued variant, and Green clarified that the complex-valued case was the intended challenge. (pp. 235–237, SM S17–S21)
- **Model preference and proof validity.** Higher Elo guides sampling. A failure analysis of the highest-scoring sketches, across a random sample of problems on which the agent failed, found that the agent frequently offloaded a problem's core difficulty into a single `sorry` within a helper lemma restating the target, which explicit prompting failed to prevent, and that for several problems the top sketches relied on lemmas marked with `sorry` that the agent claimed were established results in the mathematical literature, which manual inspection showed to be hallucinations. Validation checks that a sketch compiles without the problem statement being changed unsafely, and it can admit a sketch that still contains `sorry`; a proof is returned only when validation succeeds and the proof is sorry-free. (pp. 235–236; Elo, SM S3–S5; validation, SM S2–S3)
- **Simple-agent success and equal discovery performance.** The authors conclude that simple agentic loops often outperform evolutionary methods. The comparison most relevant to it is a post hoc comparison on the nine Erdős problems that (D) had solved: the basic agent recovered all nine, in Fig. 3's six plotted problems configuration (A) or (B) was best on most, and (D) “performs significantly better” on some challenging problems such as #125. The supplement adds that the full method run with one generator while sampling from the database “underperformed in comparison to the basic setup”. The main text gives no prose result for the evolution-only agent (C); its results appear in Fig. 3 and Supplementary Figs. S1–S2. The evaluation of the 353 open problems used (D), so the comparison covers only problems that (D) had already solved. (pp. 234–235, 237–239, Fig. 3, SM S9)
- **AlphaProof and AlphaProof Nexus.** AlphaProof (ref. 3) is “a system for olympiad-level Lean theorem-proving based on reinforcement learning” that agents (B) and (D) can call as a tool. AlphaProof Nexus is the paper's “new framework for agents that query frontier LLMs and the Lean compiler”. (p. 234)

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
- How much does this approach transfer to areas with less mature Lean libraries? (p. 238)
- For Erdős #125, can the upper density also be established? The supplement distinguishes zero lower density from the question of upper density. (SM S17–S18)
