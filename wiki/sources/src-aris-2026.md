---
title: 'ARIS: Autonomous Research via Adversarial Multi-Agent Collaboration'
type: source
tags: [LLM, agent, research-automation, harness, multi-agent, verification, memory]
created: 2026-10-04
last_updated: 2026-12-28
status: cross-verified
sources: [yang2026aris]
citation_key: yang2026aris
arxiv_id: '2605.03042'
url: https://arxiv.org/abs/2605.03042v1
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: A modular research harness connects persistent project memory and inspectable workflow artifacts to separate evidence-integrity, claim-mapping and manuscript-checking stages.
lineage: [sainani2019sciwrite, madaan2023selfrefine, shinn2023reflexion, du2024multiagentdebate, liang2024mad, karpathy2026llmwiki, lee2026metaharness]
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
venue: arXiv technical report
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# ARIS: Autonomous Research via Adversarial Multi-Agent Collaboration (2026)

## TL;DR

ARIS is a research harness that coordinates reusable Markdown skills, persistent project memory and executor–reviewer workflows from ideas through experiments, papers and rebuttals. Its recommended cross-family review is combined with checks that separate evidence integrity, evidence-to-claim interpretation and manuscript fidelity. The report's deployment evidence is observational, including one overnight trajectory; it explicitly does not establish a causal advantage over same-family review or guarantee scientific correctness.

## 🎓 For the newcomer

- **Intuition.** A research assistant can finish a plausible-looking paper even when its claims exceed the experiment files. ARIS tries to make the intermediate work inspectable, preserve it across sessions, and ask a separate reviewer to check artifacts rather than trust the assistant's summary.
- **Prerequisites.** [language-model](../concepts/language-model.md) for the model being called; [in-context-learning](../concepts/in-context-learning.md) for supplying instructions and evidence; [Self-Refine](src-self-refine-2023.md) and [Reflexion](src-reflexion-2023.md) for contrasting forms of iterative feedback. The latter two are source pages rather than standalone concept definitions.
- **Analogy — explicitly an analogy, not an identity.** In an epidemiology project, first check the analysis code and outputs, then determine which scientific statements they support, then reconcile the manuscript with those statements. These are different jobs: an accurate number in a table does not make its causal interpretation valid. This illustrates ARIS's three-stage cascade; the report evaluates an ML-research harness, not an epidemiological analysis system.
- **Why it mattered.** The contribution organizes research automation around durable artifacts and separate assurance responsibilities. Its practical motivation is the risk of plausible unsupported success, rather than merely whether an agent can generate a manuscript. Controlled evidence for the benefit of its particular reviewer configuration remains future work.

## Background

**Source and version.** Ruofeng Yang, Yongcan Li and Shuai Li; arXiv:2605.03042v1, submitted 4 May 2026. The PDF headers date the technical report April 2026. This page uses the complete 21-page PDF, including references and Appendices A–E, obtained from the official public arXiv link and read through the annotation-safe route. The GitHub implementation is a related artifact; it was not installed or executed. The implementation footprint below is the report's **v0.4 / April 2026 snapshot**, not a claim about the current repository.

The authors frame research automation as a harness problem: the surrounding system selects context, tools, stored state and feedback, while model weights are only part of the system. They propose a deliberately conservative assumption about unreliable long-horizon single-agent research. Persistent state, modular execution and independent assurance are their resulting design requirements; the assumption is a design stance, not a theorem proved by this report. (§1.)

## Method

### Architecture and artifact contracts

The execution layer contains reusable skills and project memory; orchestration chains skills into workflows; assurance checks the evidence and manuscript. Text artifacts carry work between stages, such as an idea report, experiment log and narrative report. (§§2, 4.1; Fig. 4.)

| Workflow | Main role and artifact | Source |
|---|---|---|
| 1: Idea Discovery | Literature survey, novelty checking and reviewer-guided proposal refinement; ranked idea report. | Table 2; Appendix A, Fig. 8 |
| 1.5: Experiment Bridge | Implement, review and sanity-check scripts before deployment; collect results in an experiment log. | Table 2; Appendix A, Fig. 9 |
| 2: Auto Review Loop | Review a draft/results, extract action items, gather permitted new evidence and revise. | §4.3; Figs. 2, 10 |
| 3: Paper Writing | Outline/claims matrix, figures, LaTeX drafting, checking, compilation and visual review. | §4.3; Figs. 3, 11 |
| 4: Rebuttal | Parse and atomize reviewer concerns, plan responses, apply safety gates and stress-test the draft. | Table 2; Appendix A, Fig. 12 |

The research wiki stores papers, ideas, experiments and claims under canonical IDs. Typed relations include support, invalidation and supersession. Rejected ideas are retained so future sessions can avoid repeating known dead ends; an ideation query pack is capped at 8,000 characters. These are described mechanisms, not a measured memory ablation. (§4.2; Fig. 7.)

### Critique and reviewer independence

An executor produces an artifact; a reviewer reads referenced files, returns a score and actionable critique; the executor revises and repeats under bounded stopping rules. Cross-family pairing is a **recommended default, not an enforced system constraint**. The report's default review threshold is 6/10, with critical review items resolved, or termination at a default maximum of 4 rounds. Reaching the round cap is a termination condition, not scientific validation. (§2.2; Table 4.)

Reviewer access and context policy are independent choices. Document-only access differs from access to results or repositories; a fresh thread differs from memory retained across rounds. Appendix C states that repository-level access is used by experiment-audit and paper-claim-audit, while fresh context is required for paper-claim-audit and the paper-improvement loop. Keeping the two axes separate avoids equating a new thread with access to the underlying evidence. (§2.2; Tables 6–7.)

### Three-stage evidence-to-claim cascade

1. **Experiment-integrity audit.** Inspect evaluation code and outputs for model-derived reference labels, self-normalized metrics, phantom results, unused-code/metric inflation and scope inflation. This stage is advisory at the workflow level: it does not itself halt execution. Its structured warning/failure status feeds later claim judgments. (§3.1.)
2. **Result-to-claim mapping.** Assign supported, partially supported or invalidated verdicts to explicit claims. When an integrity report is available, propagate its status; a failed integrity check prevents a claim being fully supported until resolved. (§3.1.)
3. **Paper-claim audit.** A fresh zero-context reviewer reads manuscript source and underlying result/configuration files, checking numerical mismatch, cherry-picking, configuration differences, arithmetic and scope. The report describes statuses such as exact_match, config_mismatch and missing_evidence. These are specified checks, not proof that every error will be caught. (§3.1; Fig. 6.)

### Manuscript checks and harness improvement

The five editing passes target clutter, voice, sentence structure, terminology and numerical consistency. Additional components check proofs, the rendered PDF and citation existence/metadata/context. The proof checker uses a 20-category issue taxonomy and separates proof status from impact; none of this makes the harness a formal verification system. (§3.2.)

Four effort presets alter breadth and iteration settings while Codex reviewer calls retain the report's xhigh effort setting. This is a description of ARIS, not a change to this wiki session's model configuration. The prototype meta-optimization loop records usage, proposes skill/default patches and obtains review; candidates scoring at least 7/10 are surfaced to the user, who decides whether to apply them. ARIS does not automatically apply harness changes. (§§3.3, 4.5.)

## Results

| Reported quantity | Scope and qualification | Source |
|---|---|---|
| More than 65 Markdown-defined skills; 5 workflows; 6 MCP bridges | Implementation footprint, not experimental accuracy. | Table 1 |
| 3 tested executors and 3 adapted environments | Tested hosts are Claude Code, Codex CLI and Cursor; adaptation guides are distinct from equivalent testing. | Tables 1, 3; §5.1 |
| 4 effort presets; 4 GPU backends; 9 venue-template families; 30+ community-contributed skills | Reported ecosystem scope at April 2026. | Tables 1, 3 |
| Approximately eight hours; four review–revise rounds; internal score 5.0 to 7.5/10; more than 20 GPU experiments | **One observational overnight trajectory on one paper**, including unsupported-claim pruning. No controlled attribution to ARIS or cross-family review. | §5.1 |

The cover illustration's sample losses, percentages, reviewer scores and manuscript snippets are workflow illustrations; they are not additional experimental results transcribed here. Table 4 is the authors' comparison of documented features under explicit definitions, not a controlled quality ranking. Its ARIS cross-family entry is **default**, not **required**. (§6; Table 4.)

**Controlled evaluation is future work.** Appendix E proposes 12+ publicly available drafts, compute-matched comparison conditions, three independent blinded raters, and Krippendorff's α for agreement. It proposes issue recall, false-positive rate, actionability, revision quality, cost and latency as metrics. It reports no completed benchmark outcome. The bandit/game-theory discussion and a proposed adaptation to recursive self-improvement are design analogy or future hypothesis, not demonstrated regret/equilibrium guarantees or training gains. (§§5.1, 7; Appendix E.)

**Limitations.** The authors state that outputs are not guaranteed correct, novel or scientifically sound; audits cannot catch every error; repeated review can amplify a reviewer's methodological preferences; and excessive iteration can degrade quality. Humans remain responsible for research direction, evidence validation and submission. Repository-level review raises confidentiality concerns, with a local-only route described as planned rather than implemented. The report also discloses ARIS assistance in its own drafting/review and final author responsibility. (§5.2.)

## Figures

**[figure-extract-deferred]** No raster figure manifest or embedded captures. Descriptions use printed captions and identified text labels, without claiming visual inspection of every panel. Attribution: Yang, Li and Li (2026), *ARIS: Autonomous Research via Adversarial Multi-Agent Collaboration*, Figs. 1–12, Tables 1–7 and the unnumbered cover workflow illustration.

- **Figure 1 (p. 4):** workflow library, artifact contracts and compressed internals of discovery, experimentation and rebuttal.
- **Figures 2–3 (p. 5):** main-text views of auto review and paper writing; bounded iteration and assurance stages.
- **Figure 4 (p. 6):** system topology connecting meta-optimization, controls, artifacts, workflows, skills and tool bridges.
- **Figure 5 (p. 7):** executor/reviewer feedback and access scope, plus debugging/rescue paths.
- **Figure 6 (p. 8):** evidence-integrity, claim-mapping and paper-claim cascade, with manuscript checks.
- **Figure 7 (p. 11):** schematic comparison of stateless sessions with retained failed ideas and validated claims; not a controlled memory experiment.
- **Figures 8–10 (p. 19) and 11–12 (p. 20):** appendix internals of the five workflows.
- **Tables 1–4 (pp. 4, 12, 13, 15):** implementation footprint, workflow contracts, deployment footprint and operationally defined feature comparison.
- **Tables 5–7 (p. 21):** core skill inventory, reviewer access scopes and reviewer context policies. Table 5 explicitly omits community-contributed skills, so it is not a complete count of the skill library.
- **Unnumbered cover illustration (p. 1):** example workflow conversations/artifacts; its illustrative numerical labels are not treated as deployment measurements.

## Key innovation

The contribution joins durable project state and composable research workflows to a staged chain from evidence integrity to claim support to manuscript reporting. Cross-family critique is one recommended component of that chain; a review score alone is not evidence integrity, and a new reviewer thread alone is not direct evidence access.

## Lineage

**Grew out of**

- Sainani, 2019, Writing in the sciences (online course) (`sainani2019sciwrite`; idea; no page here). For: the assurance stack: three-stage evidence check, five-pass scientific editing, proof checks, visual inspection of the PDF. Kept: The principles of good scientific writing that are taught there guide the editing of a draft. Changed: They become five automated passes that an agent runs over the first draft, among them removing filler words and preferring the active voice. “Inspired by the principles of scientific writing pedagogy (Sainani, 2019), the /paper-write skill applies five automated editing passes after initial drafting: (1) Clutter removal : remove filler phrases, redundant words, and unnecessary hedging; (2) Active voice: convert passive constructions to active where appropriate;” (PDF p. 9)
- [Self-Refine](src-self-refine-2023.md) (`madaan2023selfrefine`; idea). For: cross-model adversarial collaboration: executor and reviewer from different model families. Kept: the loop of producing, criticising and revising until the result is good enough. Changed: the critic is no longer the same model but a reviewer from another model family. “Self-Refine (Madaan et al., 2023) and Reflexion (Shinn et al., 2024) demonstrate iterative self-feedback and verbal reflection.” (PDF p. 14)
- [Reflexion](src-reflexion-2023.md) (`shinn2023reflexion`; idea). For: cross-model adversarial collaboration: executor and reviewer from different model families. Kept: the loop in which written criticism of an attempt feeds the next attempt. Changed: the criticism comes from a reviewer of another model family instead of the acting model. “Self-Refine (Madaan et al., 2023) and Reflexion (Shinn et al., 2024) demonstrate iterative self-feedback and verbal reflection.” (PDF p. 14)
- Du, 2024, Improving factuality and reasoning through multiagent debate (`du2024multiagentdebate`; idea; no page here). For: cross-model adversarial collaboration: executor and reviewer from different model families. Kept: several model instances criticise each other instead of one model judging itself. Changed: reduced to two roles, executor and reviewer, from different model families, and built into every stage of a research workflow. “Aris draws on these ideas by embedding cross-model review loops throughout the research workflow.” (PDF p. 14)
- Liang, 2024, Encouraging divergent thinking through multi-agent debate (`liang2024mad`; idea; no page here). For: cross-model adversarial collaboration: executor and reviewer from different model families. Kept: debate between different models that forces alternative arguments. Changed: reduced to two roles, executor and reviewer, from different model families, and built into every stage of a research workflow. “divergent-debate work (Liang et al., 2024a) highlights both the value of forcing alternative arguments and the complications introduced when heterogeneous LLMs participate in judging or debate. Aris draws on these ideas” (PDF p. 14)
- Karpathy, 2026, LLM Wiki (`karpathy2026llmwiki`; idea; no page here). For: Aris, an open-source research harness in three layers (skills, research wiki, workflows, assurance). Kept: The idea of a wiki that keeps a project's knowledge from one working session to the next is kept. Changed: The paper fits the wiki to research work: it holds papers, ideas, experiments and claims as structured pages, so that earlier findings can be reused. “Each project maintains a research wiki that stores papers, ideas, experiment records, and tracked claims across sessions, allowing the system to revisit and refine prior work rather than restarting from a stateless prompt each session (Karpathy, 2026).” (PDF p. 6)
- Lee, 2026, Meta-Harness (`lee2026metaharness`; idea; no page here). For: a prototype self-improvement loop over the harness itself. Kept: an outer loop that improves the harness around the model, not the model. Changed: no automatic search: use is logged, patches to the skills are proposed, a reviewer model scores them and the user decides. “Meta-Harness (Lee et al., 2026) formalizes outer-loop search over harness code; Aris is a hand-engineered research harness with a prototype outer loop as a step in that direction” (PDF p. 15)

**Source not named**

- the reusable Markdown skill files (SKILL.md) and the model integrations via MCP: no source given.
- the three-stage check of claims against evidence: motivated by community reports, own debugging and a published analysis of failures in AI scientist systems (Luo 2025); no earlier method named.

## Connections

- [src-reflexion-2023](src-reflexion-2023.md) (builds-on) Reflexion: Reflexion agents put their reflections on task feedback into words and use them in later attempts. Aris draws on this idea by having a reviewer, by default from another model family, return a list of points to fix.
- [src-self-refine-2023](src-self-refine-2023.md) (builds-on) Self-Refine: In Self-Refine one model criticises and improves its own output in rounds. Aris draws on this loop but gives the criticism to a model from another family, because a model that checks itself can miss its own errors.
- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (compares-with) Co-Scientist: Aris says that earlier research systems differ in scope and that the AI co-scientist concentrates on generating hypotheses. Its own workflows run from finding an idea through experiments and paper writing to the reply to reviewers.
- [src-ai-research-automation-2026](src-ai-research-automation-2026.md) (compares-with) The AI Scientist: The AI Scientist automates research from the idea to the drafted paper. Aris sets itself apart by having another model family review the work and by keeping a research memory for each project across sessions.
- [src-autogen-2023](src-autogen-2023.md) (compares-with) AutoGen: AutoGen lets agents work together by talking to each other. Aris groups it with general-purpose or software-engineering frameworks and distinguishes its own research workflows, where one model family reviews another’s work.
- [src-camel-2023](src-camel-2023.md) (compares-with) CAMEL: CAMEL studies how chat agents can take roles and work together on a task. Aris groups it with general-purpose or software-engineering frameworks and contrasts them with its research workflows and skills.
- [src-metagpt-2023](src-metagpt-2023.md) (compares-with) MetaGPT: MetaGPT gives agents different roles and writes fixed working procedures into their prompts. Aris lists it among general-purpose and software frameworks; its own workflows are made for research, with executor and reviewer from different model families.
- [ai-research-agent](../concepts/ai-research-agent.md) (applies) AI research agents: The paper describes an open system in which AI agents carry out machine-learning research. One model moves the work forward, while a model from a different family is meant to criticise the interim results and ask for changes.
- [src-autoresearch-2026](src-autoresearch-2026.md) (later-work) AutoResearch AI: A later review that describes this work.

## Common confusions

- **Harness vs model.** ARIS orchestrates existing models/tools; it does not report new trained model weights.
- **Adversarial review vs adversarial training.** The title's "adversarial" names the executor–reviewer critique loop, run at workflow time: Table 4's legend defines "Adversarial review: explicit reviewer-vs-executor critique loop with revision", and the abstract describes "cross-model adversarial collaboration" in which "a reviewer from a different model family is recommended to critique intermediate artifacts and request revisions". It is not adversarial training as in [generative adversarial networks (GANs)](src-gan-2014.md), where a generator and a discriminator are trained against each other in a minimax game (the training game [StyleGAN](src-stylegan-2019.md) keeps). The critique loop updates no model weights: its executor and reviewer are existing models exchanging critiques and revisions (§2.2). ARIS's workflows do write and deploy GPU experiments for the research project (Workflow 1.5; Table 2; Fig. 9), but those are research runs, not a game in which the executor and reviewer are trained against each other. §1's comparison with adversarial versus stochastic bandits is, in the authors' words, "a design analogy rather than a formal regret or equilibrium result". (Abstract; §1; §6; Table 4.)
- **Cross-family default vs requirement.** The recommended pairing is configurable; Table 4 explicitly distinguishes default from required.
- **Fresh reviewer vs evidence access.** Context retention and accessible artifacts are different axes.
- **Audit cascade vs formal proof.** The cascade is an advisory safety net with explicit limits.
- **Reviewer score vs scientific quality.** The overnight score is an internal assessment on one trajectory, not an external acceptance rate or causal effect.
- **Deployment/feature counts vs controlled evaluation.** Implementation scope and documented comparisons are distinct from Appendix E's proposed benchmark.
- **Self-improvement vs unattended changes.** Meta-optimization proposes reviewed candidates; a user makes the final application decision.
- **Article commands vs this session's instructions.** Workflow names and example commands here describe ARIS; none was invoked as an authorization to change this wiki's harness.

## Glossary terms

- **Harness:** the system logic that manages context, tools, storage, artifacts and feedback around model calls.
- **Artifact contract:** an explicit intermediate-file input/output convention between workflow stages.
- **Executor/reviewer:** the producing role and the separately assessing role.
- **Cross-family review:** critique by a model family different from the executor's, recommended in ARIS.
- **Claim ledger:** explicit claims linked to supporting, qualifying or contradicting evidence and statuses.
- **Fresh context:** a reviewer thread without prior conversational history.
- **Access scope:** the artifacts a reviewer is allowed to inspect.
- **Meta-optimization:** proposing changes to the harness rather than only revising a research artifact.

## Quotes

- “plausible unsupported success” — Abstract and §1, the central risk.
- “All reported outcomes are observational” — §5, opening statement; the following clause excludes causal attribution to ARIS alone.

## Open Questions

1. What do compute-matched, blinded evaluations show about heterogeneity, reviewer access and context retention separately?
2. How reliably do warning/failure statuses propagate through claim mapping when the integrity audit is absent or incomplete?
3. How should review-loop stopping balance residual defects, cost, latency and overfitting to reviewer preferences?
4. What benefits does retaining failed ideas add compared with ordinary checkpoints or unstructured notes?
5. How can evidence access remain independent while confidential repositories stay local?
6. Does the proposed oversight mechanism improve recursive self-improvement, as distinct from paper revision?
