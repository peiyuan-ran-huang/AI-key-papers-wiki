---
title: "Toward autonomous science with agentic artificial intelligence"
type: source
tags: [AI, agent, health-bio, scientific-discovery]
created: 2026-10-18
last_updated: 2026-12-24
status: cross-verified
sources: [guo2026autonomousscience]
citation_key: guo2026autonomousscience
doi: "10.1016/j.cell.2026.08.052"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A perspective that separates agentic hypothesis generation from fully autonomous experimental discovery and proposes evaluation and reporting criteria that expose human selection and laboratory feedback."
venue: "Cell 189 (2026), 6574–6588; Perspective"
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed authorship): codex(gpt-6.1-sol) + claude(claude-opus-5-5), Claude arm CLEAN, Codex arm one out-of-scope locator mismatch (Minor G2-134), report _meta/audit-reports/2026-11-01-0346-src-autonomous-science-agentic-ai-2026-r2.md
cross_model_verified_on: 2026-11-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Toward autonomous science with agentic artificial intelligence (2026)

## TL;DR

Guo and colleagues compare biomedical agents that propose hypotheses, plan analyses or interpret results with laboratories that can also run experiments and feed the measurements into the next decision. This *Perspective* argues that Co-Scientist, Robin and Biomni illustrate useful but different forms of agentic assistance; their selective, human-mediated validations do not yet demonstrate a general ability to choose fruitful questions or complete an autonomous laboratory loop. It proposes disclosing the full hypothesis pool, original rankings, human interventions and experimental outcomes so that future claims of scientific autonomy can be evaluated.

## 🎓 For the newcomer

- **Intuition.** An AI system can suggest many experiments, but a scientist choosing the best few and running them is still doing essential scientific work. A closed-loop laboratory would also carry out experiments, inspect the measurements and use them to decide what to try next. The article asks how to tell these arrangements apart.
- **Prerequisites.** [Language models](../concepts/language-model.md) produce and assess candidate text; [prompting](../concepts/prompting.md) shapes an agent's task; [Co-Scientist](src-ai-co-scientist-2026.md) and [Biomni](src-biomni-2026.md) give concrete but different agent designs. The appended supplemental Glossary defines *agent*, *closed-loop system*, *code-as-action* and *test-time compute*.
- **Analogy (illustrative, not an identity).** In an epidemiological screening programme, a model might rank possible associations for follow-up; a researcher chooses which ones merit a new study. The yield among those selected studies reflects both the model's ranking and the researcher's choice. Likewise, an agent's successful laboratory examples cannot by themselves establish the quality of all its untested hypotheses.
- **Why it mattered.** On this page's reading, the article shifts attention from whether an agent can produce plausible hypotheses to whether its ranking, experimental execution and feedback are measurable and reproducible. It also keeps human judgment and accountability visible in accounts of scientific automation (Outlook, pp. 6584–6585).

## Background

The authors organize biomedical AI as a progression from bounded pattern-recognition tasks, through generative and foundation models, toward systems that can participate in scientific reasoning and eventually physical experimentation (Figure 2A, p. 6576). They explicitly call this one framing of the field; increasingly capable human–AI collaboration and data infrastructure offer alternative narratives (Introduction, p. 6575). The article is a Perspective and synthesis, not a report of a newly trained model, prospective benchmark or new wet-lab study.

Co-Scientist, Robin and Biomni are its main examples. The cited Co-Scientist study uses specialized agents and pairwise hypothesis ranking; the cited Robin study adds autonomous analysis of data from experiments performed by humans; the cited Biomni study uses a general-purpose agent that plans and executes code over a curated biomedical environment (Introduction and “The agentic era,” pp. 6574–6577). The Perspective's claims about these systems are secondary accounts of those studies.

## Method

### Comparison of roles in a discovery cycle

The authors compare who sets the research question, generates candidates, performs experiments, interprets data and validates the outcome. Figure 2B places CNNs, AlphaFold, Co-Scientist, Robin, Biomni, the robot scientist “Adam” and self-driving laboratories along an *autonomy spectrum*. The figure assigns human investigators the research goal/question across its illustrated systems and distinguishes AI contributions to hypothesis generation and interpretation from actual experimental execution (p. 6576). The body text differs from the figure for two systems: it describes Co-Scientist and Robin as multi-agent architectures that “can formulate questions themselves” (“The agentic era,” p. 6577). It is a conceptual comparison, not a measured autonomy score.

For Co-Scientist, the account describes generation, reflection, evolution and pairwise Elo-based ranking of hypotheses, followed by selective human wet-lab testing. For Robin, Crow and Falcon search and assess literature, humans select and run candidate experiments, and Finch analyzes resulting flow-cytometry and RNA-sequencing data. Biomni is described as one generalist agent using retrieval-augmented planning and executable code over the Biomni-E1 environment; the article distinguishes this computational workflow from a continuously connected laboratory robot (“The agentic era,” pp. 6577–6578; Figure 1, p. 6575).

### Proposed evaluation and reporting

The authors distinguish benchmarks with known answers from open-ended hypothesis generation, where experiments must first establish whether an idea works. They propose reporting how many hypotheses an agent generated, prioritized and ultimately validated, **including the original full pool and ranking before human selection**. For closed-loop laboratories they propose recording autonomous cycles, experiments attempted and completed, instrument/protocol failures, human interventions and how each next experiment depended on earlier results (“Evaluation,” pp. 6582–6583). They qualify the transparency requirement: full code release may be impractical for systems integrated with proprietary infrastructure, so “The appropriate standard may therefore need to be tiered, requiring enough transparency for independent evaluation of central claims even when full reproducibility is not achievable” (p. 6583). These are recommendations, not outcomes measured in this article.

## Results

This Perspective has no new experimental results. Its evidence review and conclusions are:

- **Selective validation leaves attribution open.** The article reports that Co-Scientist considered 2,300 approved drugs across 34 cancer types, but only a few human-selected candidates were tested in vitro, of which “3 showed some activity, and 1 showed particular promise.” It reports that Robin generated 30 therapeutic candidates for dry age-related macular degeneration, tested 15 across two iterations and confirmed 2 hits. These counts summarize the cited systems, not a head-to-head evaluation performed here. The authors say the experiments support the *system-plus-human* pipeline, while the independent contribution of automatic prioritization remains unclear (“The agentic era,” pp. 6577–6578).
- **The cited validations carry further caveats.** The authors report that “Several of Robin’s experimental suggestions were overridden by human scientists who judged them impractical”. They note the absence of comparison to domain-specific computational baselines and say that head-to-head evaluation against such baselines “would help to evaluate claims that agentic AI is a new paradigm for biomedical discovery”. They call “the biological significance and novelty of the successful validations” an open question: tumor inhibition in patient-derived cell lines “is a low bar”, ROCK inhibition “has long been known to be effective for enhancing RPE phagocytosis”, and ripasudil as nominated by Robin “had already been actively repurposed within ophthalmology” (“The agentic era,” pp. 6577–6578).
- **More autonomy is not automatically better.** A cited GPNMB CAR-T study used frontier language models as bounded components within a human-designed target-discovery pipeline. The Perspective contrasts that case with broader agent control and argues that the appropriate level of autonomy is an empirical question (“Is more autonomy better?”, p. 6578).
- **Compute scaling has a different target in discovery.** The article reports a 10% *absolute* Biomni-Eval1 improvement when a Biomni-R0 model increased from 8 billion to 32 billion parameters, while saying that this “does not directly establish that comparable gains will translate to open-ended hypothesis generation”. The benchmark attribution is the Perspective's: the [Biomni page](src-biomni-2026.md) records the primary paper's “10% absolute gain” as an average-task-performance result and notes that it does not resolve unambiguously to the reported 8B/32B pair. The article argues that scientific discovery has neither Go's “perfect objective function” nor its “fully specified and bounded state space”, and that where the literature is sparse or unreliable “more searching may simply amplify noise rather than converge on truth” (“Scaling laws,” pp. 6579–6580).
- **A physical feedback loop needs more than an agent.** The article presents a TNIK senescence study as its example of a closed loop, with “the AI-driven robotics platform running the hypothesis-to-experiment cycle rather than a human bench scientist”, and calls it “an early demonstration” of a reasoning system and a robotic platform operating “as one loop rather than as two stages separated by human transcription”. It describes Biomni's PyLabRobot protocol generation as a separate step toward physical automation, and says Co-Scientist and Robin still depend on humans for wet-lab execution and that Biomni's generated protocols do not by themselves close a continuous feedback loop. It also names technical barriers for biology, including experimental noise, batch effects, genetic drift and fragmented data infrastructure, and warns that an erroneous interpretation “may be silently incorporated into the next cycle”; until these are addressed, autonomous laboratories “will remain bottlenecked by the chaotic realities of live biology, not by the limits of AI reasoning” (“Toward the autonomous laboratory,” pp. 6580–6581). The article's Declaration of interests states that “A.Z. is the CEO of Insilico Medicine, and A.A. is the president of Insilico Medicine”, and Zhavoronkov and Aliper are among the authors of reference 55, the rentosertib study the article cites as a second pipeline converging on TNIK (p. 6585).
- **Risks and safeguards run through the entire cycle.** The authors discuss hallucinated claims, shared bias among critic agents, the gap between published claims and context-dependent biology, missing ground truth for hypothesis quality, limited reproducibility, concentration on well-studied biology, dual-use concerns and selective deskilling. They call for primary-evidence grounding, experimental validation, transparent reporting, inspectable execution records and substantive human oversight (“Risks and challenges,” pp. 6581–6584; Figure 3, p. 6582; the “substantive” oversight wording is in the Outlook, p. 6585).

The appended **Supplemental information: Glossary** supplies definitions of terms used in the article, including agent, benchmark, closed-loop system, code-as-action, Elo-based ranking, orchestration layer and test-time compute. It contains definitions rather than additional experiments, figures or quantitative result tables (supplemental pages following main p. 6588).

## Figures

**[figure-extract-deferred]** No figure crops are embedded. These descriptions use the printed captions together with the in-figure text and structure checked on annotation-safe full-page renders. Collective attribution for all three unembedded figures: Source: Guo et al. (2026), “Toward autonomous science with agentic artificial intelligence,” Figures 1–3.

- **Figure 1 — Anatomy of agentic scientific systems** (p. 6575). The caption is only this title; the panel headers name the three systems, and the diagram shows Co-Scientist's tournament agents followed by a “Human wetlab validation” step, Robin's Crow/Falcon/Finch sequence with human candidate selection and wet-lab work, and Biomni's discovery agent, environment, generalist agent (“Biomni-A1”) and code execution above a “Human oversight and wetlab” step. The panel labels, component names and counts come from the rendered diagram, not its short caption.
- **Figure 2 — Evolution of AI-assisted science** (p. 6576). Caption A describes the historical progression and caption B the autonomy comparison. The rendered panel B assigns roles across research question, candidate generation, experimental execution, data interpretation and validation; its left-to-right arrow is a proposed spectrum, not a performance metric.
- **Figure 3 — Risks and proposed safeguards of agentic AI across the scientific discovery cycle** (p. 6582). Along the steps of discovery (hypothesis generation; experimental design and execution; data interpretation; validation and dissemination), the rendered diagram maps hallucination and illusion of consensus, constrained reasoning, evaluation gaps and reproducibility gaps to experimental validation, multimodal grounding, new evaluation frameworks and transparency standards. The detailed risk/safeguard labels are in-figure text, not statements in the one-line caption.

## Key innovation

On this page's reading, the article's most distinctive contribution is an evaluation lens rather than an agent architecture: count *all* proposed hypotheses and human selection steps, then track experimental execution, failures and feedback before calling a workflow autonomous. It separates plausible reasoning over literature from evidence obtained through measured biology. The article describes its own scope more broadly: it traces the emergence of agentic scientific reasoning, discusses scaling laws and autonomous laboratories, and argues that AI's potential is inseparable from challenges in hallucination, bias, irreproducibility and dual use (Summary, p. 6574).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [src-ai-co-scientist-2026](src-ai-co-scientist-2026.md) (reviews) Co-Scientist: This perspective describes Co-Scientist as one of its three main examples of agentic science: several agents propose hypotheses and rank them in pairwise contests, whose results drive further refinement. It stresses that human scientists still chose and ran the experiments.
- [src-alphafold2-2021](src-alphafold2-2021.md) (reviews) AlphaFold 2: In its history of AI in biology, this perspective presents AlphaFold, which predicts protein structures from their sequences, as the step from classifying data to generating biological knowledge. It adds that such models still answered only questions set by a human.
- [src-alphafold3-2024](src-alphafold3-2024.md) (reviews) AlphaFold 3: This perspective describes AlphaFold 3 as an extension of protein structure prediction to complexes: proteins bound to small molecules or to nucleic acids, and antibodies bound to their targets.
- [src-alphago-2016](src-alphago-2016.md) (reviews) AlphaGo: This perspective explains AlphaGo's search through competing moves as an example of spending computation while a problem is being solved, likens it to Co-Scientist's tournament, and warns that science lacks Go's clear measure of success.
- [src-biomni-2026](src-biomni-2026.md) (reviews) Biomni: This perspective describes Biomni as one of its three main examples of agentic science: a single general-purpose agent that plans biomedical tasks and carries out each step as program code. It contrasts this design with systems in which several agents compete.
- [src-esmfold-2023](src-esmfold-2023.md) (reviews) ESMFold: In its history of AI in biology, this perspective describes ESMFold, which predicts protein structures directly from single sequences with a protein language model, without aligning related sequences first.
- [src-robin-2025](src-robin-2025.md) (reviews) Robin: This perspective describes Robin as one of its three main examples of agentic science: agents read the literature, propose drug candidates and analyse the experimental data, while people select candidates and do the laboratory work. It notes where human scientists overruled the system.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (reviews) Scaling laws for neural language models: The perspective explains the scaling laws of language models, by which more data, computing power and parameters make a system predictably more capable, and discusses why this may not carry over to scientific discovery.

## Common confusions

- **Agentic scientific reasoning versus an autonomous laboratory.** Proposing hypotheses or analyzing human-produced data does not mean the system executed and iterated physical experiments without human handoffs (pp. 6577, 6580–6581).
- **Hypothesis pool versus validated subset.** A few successful, human-selected experiments do not give the yield or ranking quality of the complete pool (pp. 6577–6578, 6583).
- **Benchmark correctness versus discovery quality.** Known-answer bioinformatics tasks test analytical competence; a novel hypothesis lacks an answer until it is experimentally tested (pp. 6582–6583).
- **Literature fidelity versus biological truth.** A well-cited synthesis can still fail in another cell type or context. Likewise, code that runs successfully can apply the wrong analysis (pp. 6581–6582).
- **Agent agreement versus correctness.** Critic agents that are instances of the same model under similar prompts may create “an illusion of consensus”; their agreement is not evidence of correctness (“Hallucinations,” p. 6581).
- **Perspective versus primary-system result.** Counts and validation examples here are the authors' retelling of cited studies. This page does not attribute them to a new Guo et al. experiment.

## Glossary terms

- **Agent:** a system that can take iterative actions toward a goal, such as calling tools or executing code (appended supplemental Glossary).
- **Closed-loop system:** a system in which the output of one stage feeds back as input to the next, enabling iterative self-correction; in the autonomous laboratory, AI-generated hypotheses lead to robotic experiments whose analyzed results generate improved hypotheses “with minimal human intervention” (supplemental Glossary).
- **Code-as-action:** expressing agent actions as executable code rather than choosing only from fixed templates (supplemental Glossary).
- **Orchestration layer:** coordination of agents, instruments, data systems and analysis steps (supplemental Glossary).
- **Test-time compute:** computation spent solving a task after model training, including exploring and checking alternatives (supplemental Glossary).
- **Ground truth:** a known correct answer against which a model's predictions can be compared; in diagnostic AI it is established by expert labels, whereas in scientific discovery it must be established through the experiments the hypothesis motivates (supplemental Glossary).

## Quotes

- “Agreement among AI agents should not be interpreted as evidence of correctness.” — “Hallucinations,” p. 6581.
- “Successful execution of code still does not guarantee scientifically sound conclusions.” — “Hallucinations,” p. 6582.

## Knowledge Conflict

The present Perspective says Biomni-Eval1 covers **433 queries across 10 biomedical task types** (“Evaluation,” p. 6582). The original Biomni paper says **443 queries across 10 tasks** (main Results and Figure 2 caption), and the existing trusted [Biomni page](src-biomni-2026.md) also records 443. These are different printed counts for the named benchmark; the Perspective gives no reconciliation. Preserve each source's wording and use the primary Biomni paper for claims about its own benchmark pending an independent audit of this discrepancy.

## Open Questions

- How should a study reveal whether the experimentally successful candidates were highly ranked by the agent *before* human review, rather than selected after expert overrides?
- What benchmark can measure an agent's ability to choose fruitful biomedical questions when the answers are unknown until expensive experiments run?
- Which experimental measurements, failed runs and human interventions must an autonomous laboratory record for another group to replay its reasoning and execution?
- Can greater test-time search improve biological hypotheses when source literature is sparse, biased or context-dependent, or does it mainly expand a pool for human curation?
- The source's Biomni-Eval1 **433** conflicts with the primary Biomni paper's **443**; what editorial or version difference explains it? No correction is inferred here.
