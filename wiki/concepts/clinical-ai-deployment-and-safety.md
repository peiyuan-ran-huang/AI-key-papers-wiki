---
title: "Clinical AI deployment and safety"
type: concept
tags: [AI, healthcare, clinical-evaluation, deployment, safety, surveillance, governance, human-AI-collaboration, health-bio]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [topol2019highperformancemedicine, vasey2022decideai, angus2025jamasummit, sheng2026safety, emanuel2026autonomous, liu2026medicalsuperintelligence]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Clinical AI deployment and safety

> **Status: `cross-verified`.** A `concept` page synthesised from the six source pages in its `sources:`. The facts come from those pages; a grouping, an example or a comparison marked as this page's own is not a claim of any source. The page cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model check is inherited from the cited pages (`cross_model_verified_by: provenance-chain`); no independent-model pass was made on this page itself.

## TL;DR

An AI system can do well on stored test data and still leave open whether it is safe and useful in care. This page collects what six papers ask for between these two points.

- **Before use.** Topol's review calls for clinical validation in real-world medicine before a system is used in patient care. The DECIDE-AI guideline says what to report when a system is first used on a small scale and its advice affects patients.
- **At the start of use.** Sheng et al. propose that each deployment gets a safety level. The level depends on the intended use, the oversight, the patients and the follow-up.
- **During use.** Sheng et al. recommend follow-up over days, months and, when warranted, years. The JAMA Summit report adds a separate question: safety checks alone do not show that a tool improves health.
- **Different views.** The papers differ in the role that they give to the physician. Emanuel et al. argue that, for cognitive tasks, AI alone is likely to be better than care in which a physician works with AI and keeps the final decision. Sheng et al. would restrict certain autonomous actions with a high risk.

These papers are a review, a guideline, a meeting report, two opinion articles and a discussion article. None of them tests whether following its advice makes care safer.

## 🎓 For the newcomer

- **Intuition.** Suppose a program reads a photograph of the eye and says “refer this patient”. A test on stored photographs tells you how often the program is right. It does not tell you whether the clinic can take usable photographs, whether the patient goes to the appointment, or who notices when a referral was missed. *(This example is this page's own.)*
- **An analogy, and only an analogy.** Think of a treatment that is followed for adverse outcomes after it has come into use, and not only checked when it is given. Sheng et al. draw a similar comparison between medical AI and safety evaluation after approval. It does not make an AI system a drug, and it does not mean that the same approval rules apply.
- **Terms used below** (general background, unless a paper is named).
  - **Deployment**: putting a system to use in a particular place, with particular users and a particular workflow.
  - **Decision support**: a system that advises, while a person decides.
  - **Autonomous**: used here for a system that acts, or gives the final decision, without a person deciding each time.
  - **In silico validation**: in Topol's review, testing on data that already exist, not in real clinical conditions as patients arrive.
  - **Sensitivity** and **specificity**: the share of people with the condition whom the test detects, and the share of people without it whom the test correctly clears.
  - **Outcome linkage**: connecting what later happened to a patient with the earlier AI result.
- **Why it matters for health research.** The step from a good test result to a health benefit is a question about the effect of an intervention. Epidemiologists already have designs for such questions, and the JAMA Summit report names several of them.

## Six papers, different kinds of evidence

| Paper | Kind of paper | What this page takes from it |
|---|---|---|
| [Topol (2019)](../sources/src-high-performance-medicine-2019.md) | Review | The gap between accuracy and clinical efficacy, and a path from test data to use |
| [DECIDE-AI](../sources/src-decide-ai-2022.md) (Vasey et al., 2022) | Reporting guideline, made by expert consensus | What to report at the first small-scale use in care |
| [JAMA Summit report](../sources/src-jama-summit-ai-2025.md) (Angus et al., 2025) | Report of a meeting of many stakeholders | What counts as the intervention, and why its effect on health must be studied |
| [Sheng et al. (2026)](../sources/src-medical-ai-safety-risks-2026.md) | Perspective (opinion article) | Safety levels for deployments, and follow-up after the start |
| [Emanuel et al. (2026)](../sources/src-autonomous-ai-vs-physicians-2026.md) | Perspective (opinion article) | The argument that AI alone may do better than physicians with AI |
| [Liu et al. (2026)](../sources/src-medical-superintelligence-2026.md) | Discussion article | A distinction between capability, readiness and benefit |

Two of the source pages describe commercial interests that the authors disclosed. For the article by Emanuel et al. these include the role of co-author Neal Khosla at Curai Health and the investments of co-author Vinod Khosla in OpenAI, Curai Health and Limbic. For the article by Liu et al. they include employment at Microsoft and other financial relationships. A disclosure does not decide whether an argument is right.

## Why a good test result is not enough

**Topol: accuracy is not efficacy.** The review says: “Validation of the performance of an algorithm in terms of its accuracy is not equivalent to demonstrating clinical efficacy.” It calls the gap between the two the “AI chasm”, a term it takes from an earlier discussion by Keane and Topol.

One of its examples comes from real clinics. A prospective trial tested an algorithm for diabetic retinopathy, a disease of the retina, in primary care clinics. The patients had diabetes and no known retinopathy. Of 900 people enrolled, 819 had images that could be analysed. Among these 819, sensitivity was 87% and specificity 91%. So 81 people, 9% of those enrolled, are outside these two figures *(this page's calculation)*. The review notes that the accuracy was lower than in the in silico studies it had discussed earlier, and that this “should be anticipated”. Those were separate studies, so this is not a comparison of one system before and after its use in clinics. The review also reports that the trial led to approval by the US agency FDA for the autonomous detection of diabetic retinopathy that is “more than mild”, and that the extent of uptake was unknown.

**The JAMA Summit report: more than the software.** For this report, “the intervention is both the AI software and its delivery package”. The delivery package is the interface and the training of the users. The task and the setting form the context, for example an emergency department or a ward. A test of the software alone leaves open what happens when people use it.

**DECIDE-AI: a complex intervention.** The guideline treats AI decision support in a similar way. Its possible effectiveness depends on how the algorithm, the other software and hardware, the users and the setting work together. Users can be study participants too, not only patients, because their characteristics and training can affect how the intervention performs. In the paper's words, “users are a key study population”.

**Liu et al.: three things to keep apart.** Their article separates the underlying intelligence of a system, its readiness for safe and effective deployment, and evidence that deployment improves care. They write: “Latent capabilities should be distinguished from evidence that deployment of AI improves care.”

## From stored data to patients

Topol's review draws a path of three steps: in silico validation, clinical validation in real-world medicine, and implementation. In the diagram, publication belongs to the first two steps, and approval by the FDA and CMS, two US agencies, belongs to the second.

DECIDE-AI names its stages differently. This table is this page's own short arrangement of them, without the preclinical stage:

| Stage named in DECIDE-AI | What marks it |
|---|---|
| Offline, silent or shadow evaluation | The system may use clinical data or even run in a hospital, but the decisions it supports do not directly affect patients |
| Early live clinical evaluation | Small-scale use in which the supported decisions do affect patients; this is the stage of the guideline |
| Comparative prospective evaluation | A later stage, at which the paper places the reporting guidelines for randomised trials |

The names are the paper's working terms. Its authors point out that “no commonly agreed nomenclature or definition has so far been published for the stages of evaluation in this field”. On this page's reading, the steps of Topol and the stages of DECIDE-AI should not be matched one to one.

**What to report about early live use.** DECIDE-AI has four focal areas: clinical utility on a small scale, safety, human factors, and preparation for larger trials. Human factors are the interactions between people and the rest of the system, such as how easy it is to use. Among other things, authors are asked to report:

- where the advice enters the care pathway and who makes the final decision;
- where the system gives a recommendation, how far users agreed with it and why they departed from it;
- errors of the algorithm, failures of the other software or hardware, and errors in use;
- risks and observed harm, including indirect harm;
- changes made to the system during the study, with the reasons;
- how users learned to work with it.

Risks and harms can also arise when the system works and is used as intended.

DECIDE-AI is a guideline for reporting. It does not require that every one of these assessments was made. A complete report is not proof of a good study, and the guideline is not a substitute for regulatory approval. See also [ai-reporting-guidelines](../comparisons/ai-reporting-guidelines.md).

**What evidence the other papers ask for.** The JAMA Summit report separates two aims: describing how a tool performs, and estimating its causal effect on health. For the second aim it discusses randomised trials, including cluster and stepped wedge designs and trials embedded in health records. It does not reject randomisation, but it has reservations about relying on trials as they are currently conducted for every plausible use. The report also names interrupted time series, which are not randomised. Liu et al. ask for realistic patient trajectories over time, tests with incomplete or misleading information, several populations and settings, and prospective studies in real workflows. In the end they call for interventional evidence that outcomes improve.

## Who checks, and when: the safety levels of Sheng et al.

Sheng et al. propose four levels, S1 to S4. A level belongs to a deployment, not to a product: “the S label is not a property of the AI model alone”.

| Level | Safety depends mainly on | Example from the paper |
|---|---|---|
| S1 | Testing of a bounded task | Detecting artefacts in an ECG |
| S2 | Review by a clinician before anyone acts | Draft radiology reports that a clinician must sign |
| S3 | Follow-up of what happens later | Tools that affect how urgent a referral is, for example in diabetic retinopathy |
| S4 | Restrictions on autonomous action | A system that by itself denies or delays a referral to a specialist |

The step from S2 to S3 is about time. A clinician can review the output during the visit, and the harm may still appear later, for example when a follow-up was missed. For S3, review during the visit is therefore not enough. For S4, the paper asks for policy constraints or prohibition, unless there is exceptional approval.

**One system, several levels.** The authors illustrate this with DeepDR-LLM, a system for primary diabetes care and for screening for diabetic retinopathy:

- Clinicians review and edit its advice: S2.
- Safety depends on whether the referrals really take place: towards S3.
- Its advice is used to deny a referral or delay a specialist's review without meaningful clinical oversight: approaching S4.

These are scenarios written by the authors, not findings of a study.

**Who assigns the level.** A vendor may propose one. The health system that deploys the tool should make or confirm the assignment before the local start, through its own AI governance.

The levels are a proposal. They are meant to add to existing regulatory frameworks, not to replace them. The paper does not test whether they can be assigned consistently or whether they prevent harm. It gives no probability of harm for a level.

## After the start

**Follow-up over three windows.** Sheng et al. recommend combining them:

| Window | What is done |
|---|---|
| Days to weeks | Incident reports, review of near misses, targeted audits of high-stakes outputs |
| The following months | Scheduled checkpoints, for example at 30, 90 and 365 days |
| Beyond 12 months | When warranted, follow-up linked to registries or claims data, and studies after implementation |

**When to look again.** The level should be reassessed after pilot use, at scheduled checkpoints and after certain events. Examples are a new population or setting, weaker review by clinicians, a material drift (shift) in the data or the performance, incomplete follow-up, a cluster of near misses, and an update that changes how the system behaves.

**Who may stop it.** The clinical owner and the governance committee should have the authority to narrow, pause, roll back, reclassify or prohibit the use. Features in the product, such as prompts for a check, cannot replace independent oversight that links later outcomes to the AI result, judges them, and can pause or restrict the use.

**Safe is not the same as beneficial.** The JAMA Summit report says that monitoring of safety or of processes leaves a separate question open: is the tool clinically effective? It asks for continued assessment of whether a tool helps, locally and over time. Its authors also argue that tools can change over time and can have effects that cannot be fully understood before deployment.

**A division of work between two papers.** DECIDE-AI leaves long-term maintenance, updates, continuous learning and auditing outside its scope. Sheng et al. deal with part of that later period. Reading the two papers as neighbours is this page's own suggestion.

## How much should a physician control?

The papers differ here, and their views are kept apart.

- **DECIDE-AI** covers systems that support human decisions. Its Steering Group believed that AI will, “at least in the foreseeable future, augment rather than replace human intelligence in clinical settings”. The paper does not say how to apply the guideline to autonomous systems.
- **Topol** describes broader clinical care as an interplay of machine assistance and human oversight. The review also reports an autonomous system for one narrow task, the retinopathy algorithm above.
- **Sheng et al.** restrict specified high-risk autonomous actions. This is not a ban on all medical AI.
- **Emanuel et al.** argue that, in cognitive medical functions, care by AI alone “is likely to be better than physician-only or physician-AI hybrid care”. A physician in the loop “catches some AI errors and adds insights”. In their view this benefit shrinks as AI improves and exceeds humans, while the errors that physicians introduce stay the same or grow.
- **Liu et al.** describe coordination as a part of medical intelligence. A system should recognise its limits, decide who should act, hand over responsibility properly, and check that the agreed actions took place.

The argument of Emanuel et al. needs its limits beside it:

- It is conditional: it applies where AI alone is consistently better than humans alone. Outside radiology, the authors count only 9 studies published since January 1, 2024 which concluded that physicians alone are equal to or better than AI alone.
- It is aimed at arrangements in which a human controls the final decision. The authors discuss combinations in which an AI or another algorithm controls it separately, and they report favourable results for some of these.
- The evidence is mixed. The supplement also lists comparisons in which physicians, or physicians with AI, did better, and comparisons with no clear difference.
- It leaves out radiology and concerns cognitive tasks such as diagnosis and choice of treatment, not physical examination or procedures.
- Most of the comparisons are simulations of single tasks. The authors themselves call for studies of real clinical encounters and for more direct comparisons of AI alone with physicians using AI.
- They expect that superior autonomous AI will likely be ready for cognitive tasks in “some, maybe many” workflows by 2030. This is a forecast.
- They call superiority in cognitive tasks “necessary but insufficient for clinical implementation”. Among the caveats they name are liability, regulation, payment, too little testing of workflows, loss of the internet connection and cyberattacks.

On this page's reading, Emanuel et al. and Sheng et al. answer partly different questions. The first ask which arrangement performs best on a task. The second ask what must be in place so that an error is noticed and its harm limited. A high score on the first question does not settle the second. They also pull in different directions: Sheng et al. use review by a clinician as a safeguard, while Emanuel et al. argue that human control can add errors once AI alone is consistently better.

## Rules and approval

This section rests on one paper, the JAMA Summit report, whose discussion of regulation is focused on the United States.

- Many of the AI tools that the report discusses are exempt from regulation by the FDA. The 21st Century Cures Act excludes, for example, software for administrative support, for general wellness support and for some types of clinical decision support from the definition of a medical device.
- Where the FDA does have authority, clearance does not necessarily require proof of better clinical outcomes.
- The report describes the situation in 2025. It is not a guide to the current law.

## Common confusions

- **Accuracy and benefit.** Accuracy says how often the output is right. Benefit asks whether patients do better when the output is used.
- **Running in a hospital and live use.** In DECIDE-AI's terms, use is live only when the supported decisions affect actual care.
- **A safe tool and an effective tool.** A tool can pass its safety checks while its effect on health remains unknown.
- **A level for the model and a level for the deployment.** With Sheng et al., the same system can move to another level when the workflow changes.
- **Better than physicians alone and better than AI alone.** If physicians with AI do better than physicians without it, this does not show that they do better than AI alone. That needs a direct comparison.
- **A recommendation and a result.** A safety level, a checklist or a strategy can be sensible and still untested.

## What the cited pages leave open

- **Do these recommendations work?** None of the six pages reports a study which shows that following them makes care safer or improves health. The effect of DECIDE-AI on the quality of reports was still to be assessed when it was published.
- **When is the evidence enough?** The pages name kinds of studies and follow-up, but none of the six gives a general threshold for starting or stopping the use of a tool.
- **How is late harm attributed?** Several clinical decisions can lie between the advice of an AI system and an outcome. Sheng et al. stress linkage and independent oversight and do not specify a statistical method for this.
- **Who is liable?** The JAMA Summit report names the allocation of liability as an issue, without a single settled solution.
- **Which arrangement is best in real care?** Emanuel et al. ask for more direct comparisons in real encounters.

## Connections

- [src-autonomous-ai-vs-physicians-2026](../sources/src-autonomous-ai-vs-physicians-2026.md) (grounded-in) Autonomous AI and AI-aided physicians: The paper is the source for the opinion that, in thinking tasks such as diagnosis, AI alone will probably give better care than physicians, with or without AI. Where AI alone is consistently better, the paper's authors expect human correction to make the results worse.
- [src-decide-ai-2022](../sources/src-decide-ai-2022.md) (grounded-in) DECIDE-AI: The paper is the source for the early live stage, in which a system is used on a small scale and its advice already affects real patients. It lists what a report on such a study should contain.
- [src-high-performance-medicine-2019](../sources/src-high-performance-medicine-2019.md) (grounded-in) High-performance medicine: The paper explains that accuracy alone does not show whether an AI system helps patients. It calls for validation in real medical practice before the system is used in patient care.
- [src-jama-summit-ai-2025](../sources/src-jama-summit-ai-2025.md) (grounded-in) JAMA Summit report on artificial intelligence: The paper is the source for two points: an evaluation must cover the software together with its user interface and the training of its users, and monitoring for safety does not show whether a tool improves health.
- [src-medical-ai-safety-risks-2026](../sources/src-medical-ai-safety-risks-2026.md) (grounded-in) Safety risks in medical AI: The paper is the source for sorting uses of medical AI by safety risk, from narrow tasks that can be tested to risky actions without a human decision, and for watching for harm long after the start.
- [src-medical-superintelligence-2026](../sources/src-medical-superintelligence-2026.md) (grounded-in) Medical superintelligence: The paper is the source for keeping three things apart: what an AI system is able to do, whether it is ready for safe use, and whether there is evidence that its use improves care.
- [ai-reporting-guidelines](../comparisons/ai-reporting-guidelines.md) (related) Reporting guidelines for medical-AI studies: Reporting guidelines tell authors what to disclose about a clinical AI study, including errors or harms where relevant. That information helps readers assess the evidence for safe use.
- [clinical-ai-diagnostic-evaluation](../comparisons/clinical-ai-diagnostic-evaluation.md) (related) Clinical-AI diagnostic evaluation: Comparing a language model with physicians on test cases shows what it can do. Whether it is safe and helps patients once it is part of daily care is a further question, which such tests leave open.
- [medical-agent-evaluation](../comparisons/medical-agent-evaluation.md) (related) Medical agent evaluation: Simulated consultations and virtual records let researchers test a medical agent’s decisions without affecting patient care. Monitoring during live use can reveal problems the simulations missed.
