---
title: "Reporting guidelines for medical-AI studies: SPIRIT-AI, CONSORT-AI, DECIDE-AI, TRIPOD+AI and TRIPOD-LLM"
type: comparison
tags: [health-bio, AI, LLM, reporting-guidelines, clinical-trials, clinical-prediction, evaluation]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [cruzrivera2020spiritai, liu2020consortai, vasey2022decideai, collins2024tripodai, gallifant2025tripodllm]
compares: [src-spirit-ai-2020, src-consort-ai-2020, src-decide-ai-2022, src-tripod-ai-2024, src-tripod-llm-2025]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reporting guidelines for medical-AI studies: SPIRIT-AI, CONSORT-AI, DECIDE-AI, TRIPOD+AI and TRIPOD-LLM

> **Status: `cross-verified`.** A `comparison` page synthesised from the five source pages it `compares:`. The facts come from those pages; a grouping or a piece of advice marked as this page's reading is its own. The page cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model check is inherited from the cited pages (`cross_model_verified_by: provenance-chain`); no independent-model pass was made on this page itself.

## TL;DR

A reporting guideline is a checklist of what a study report, or a trial protocol, should tell its readers. The five compared here fit different studies:

- **[SPIRIT-AI](../sources/src-spirit-ai-2020.md)** (2020): the **protocol** of a clinical trial of an intervention with an AI component.
- **[CONSORT-AI](../sources/src-consort-ai-2020.md)** (2020): the **report** of such a trial.
- **[DECIDE-AI](../sources/src-decide-ai-2022.md)** (2022): the first **small-scale evaluation in live care** of an AI decision support system.
- **[TRIPOD+AI](../sources/src-tripod-ai-2024.md)** (2024): the development or evaluation of a clinical **prediction model**, by regression or machine learning.
- **[TRIPOD-LLM](../sources/src-tripod-llm-2025.md)** (2025): biomedical and healthcare studies that develop, tune or evaluate a **large language model**.

They also relate to their parent guidelines in different ways. SPIRIT-AI and CONSORT-AI are **added to** the parent checklist. TRIPOD+AI **replaces** the parent checklist. TRIPOD-LLM is called an extension but has **its own** checklist. DECIDE-AI extends no earlier reporting guideline. It takes the idea of giving recommendations for one stage of evaluation from the IDEAL framework for new surgical procedures. All five are about reporting: a completed checklist does not show that a study was well designed.

## 🎓 For the newcomer

- **Intuition.** A paper that says "the AI was accurate" leaves much unsaid. Which version was used? On which data? Who acted on the output? A reporting guideline lists such questions in advance, so that authors answer them and readers can judge the work.
- **An analogy, and only an analogy.** An epidemiologist already uses reporting checklists for observational studies. They prompt the authors to describe the population, the measurements, the missing data and the limitations. The five guidelines do the same job for AI studies. As with any such checklist, filling it in does not repair a flawed design.
- **Five terms used below.**
  - **Parent guideline**: this page's word for the earlier guideline that one of the five extends or updates.
  - **Extension item and elaboration item**: SPIRIT-AI and CONSORT-AI sort their additions into two kinds. In SPIRIT-AI's terms, an extension item is new content that the parent checklist does not cover adequately. An elaboration item adds AI-specific considerations to an item that is already there.
  - **Delphi study**: a staged consultation. Participants rate proposed items in rounds, and the group moves towards consensus.
  - **Live evaluation**: DECIDE-AI's term for use in which the supported decisions directly affect patient care. In a **shadow** evaluation they do not.
  - **Large language model (LLM)**: a [language model](../concepts/language-model.md) that is, in the TRIPOD-LLM paper's simplest terms, “trained to predict the next word in a sequence given the words that preceded it”. That paper also uses the term for chatbots.
- **Why it matters.** On this page's reading, the right checklist depends on what the study does, not on the mere fact that it uses AI. A model-development paper and a trial of the same model have different things to disclose.

## Which guideline for which study

The cells summarise the source pages. Using the table to choose a guideline is this page's reading.

| What the study does | Guideline | Use it together with |
|---|---|---|
| Plans a clinical trial of an intervention with an AI component | SPIRIT-AI | The SPIRIT 2013 checklist and other relevant SPIRIT extensions |
| Reports a clinical trial of an intervention with an AI component | CONSORT-AI | The CONSORT 2010 checklist and other relevant CONSORT extensions |
| Evaluates an AI decision support system early, at small scale, in live care | DECIDE-AI | Can be combined with a guideline for the chosen study design, where one applies |
| Develops or evaluates a clinical prediction model, by regression or machine learning | TRIPOD+AI | It supersedes the TRIPOD 2015 checklist, which is no longer to be used |
| Develops, tunes or evaluates an LLM for biomedicine or healthcare | TRIPOD-LLM | See the open point on outcome forecasting below |

Three borders need care.

- **Early live evaluation or trial?** DECIDE-AI does not prescribe a study design. It is tied to a stage: small-scale, formative work. Formative means that monitoring and feedback are meant to improve performance before the final evaluation. Its paper places SPIRIT-AI and CONSORT-AI at a different stage, that of comparative prospective evaluation, and ties them to randomised controlled trials.
- **Stored data or live care?** Running a system in a hospital is not enough for DECIDE-AI. The supported decisions must affect actual care.
- **Prediction model or language model?** TRIPOD+AI is aimed primarily at non-generative models. Foundation models and large language models were not considered during its development, although its authors see many of its principles as applicable to studies of generative AI in health. TRIPOD-LLM covers large language models, and outcome forecasting is one of its task categories. Its article does not say whether an LLM study that forecasts outcomes should also complete TRIPOD+AI.

One project may need more than one guideline over the years: one for the model paper, another for the early live evaluation, another for the trial. That sequence is this page's reading.

## The five side by side

| | SPIRIT-AI | CONSORT-AI | DECIDE-AI | TRIPOD+AI | TRIPOD-LLM |
|---|---|---|---|---|---|
| **Published** | 9 September 2020, *Nature Medicine* | 9 September 2020, *Nature Medicine* | 18 May 2022, *BMJ* (and *Nature Medicine*) | 16 April 2024, *BMJ* | 8 January 2025, *Nature Medicine* |
| **Object** | Trial protocol | Trial report | Early live clinical evaluation | Prediction model study | LLM study |
| **Guideline it extends or updates** | SPIRIT 2013 | CONSORT 2010 | None; the idea of stages comes from the IDEAL framework | TRIPOD 2015 | TRIPOD+AI, itself an update of TRIPOD 2015 |
| **Relation to the parent** | Added to it | Added to it | – | Updates it; supersedes its checklist | Extension with its own checklist |
| **Items** | 15 additions: 12 extensions, 3 elaborations | 14 additions: 11 extensions, 3 elaborations | 27 items: 17 AI-specific (with 28 subitems) and 10 generic | 27 main items, 52 subitems; a separate 13-item checklist for abstracts | 19 main items, 50 subitems; a separate checklist for abstracts |
| **Which items apply** | Its additions and the parent's items | Its additions and the parent's items | AI-specific and generic items | By activity: development, evaluation or both | By research design and by language task |

**The item counts cannot be compared with one another.** SPIRIT-AI and CONSORT-AI count only what they add to a full parent checklist; CONSORT 2010 alone has 25 items. The other three count a whole checklist. TRIPOD+AI and TRIPOD-LLM also have items that apply only to some studies. A higher number therefore does not mean a stricter guideline. This is this page's reading of the counts.

## What each guideline adds

### SPIRIT-AI and CONSORT-AI: the same trial, before and after

The two were developed together. SPIRIT-AI asks what is planned, and CONSORT-AI asks what was done. Their items largely run in parallel. The pairing below is this page's; the item numbers are the papers'.

| Topic | SPIRIT-AI (protocol) | CONSORT-AI (report) |
|---|---|---|
| AI involvement and type of model | 1 (i) | 1a,b (i) |
| Intended use, in the title and/or abstract | 1 (ii) | 1a,b (ii) |
| Intended use within the clinical pathway, and intended users | 6a (i) | 2a (i) |
| Earlier evidence for the AI intervention, or its absence | 6a (ii) | No separate AI item |
| Integration into the trial setting, onsite and offsite | 9 | 4b |
| Eligibility of participants | 10 (i) | 4a (i) |
| Eligibility of the input data | 10 (ii) | 4a (ii) |
| Version of the AI system | 11a (i) | 5 (i) |
| How input data are acquired and selected | 11a (ii) | 5 (ii) |
| Poor-quality or unavailable input data | 11a (iii) | 5 (iii) |
| Human–AI interaction in handling the input, and user expertise | 11a (iv) | 5 (iv) |
| The output | 11a (v) | 5 (v) |
| How the output contributes to decisions or other clinical practice | 11a (vi) | 5 (vi) |
| Performance errors | 22: plans to identify and analyse them, or a justification for having none | 19: results of the analysis, or a justification if none was planned or done |
| Access to the intervention and/or its code, with restrictions | 29 | 25 |

Two points stand out.

- **Two kinds of eligibility.** A patient can be eligible for the trial while their scan is unusable for the AI. Both guidelines ask for criteria at both levels. If the input is obtained after randomisation, leaving it out is an exclusion from the analysis, not from enrolment.
- **One item without a partner.** The proposal on prior validation evidence got 90% of the votes for SPIRIT-AI and 77% for CONSORT-AI, where 80% was needed. The reason noted for CONSORT is that the point was not unique to AI interventions.

### DECIDE-AI: the system together with its users

DECIDE-AI treats AI decision support as a complex intervention: its potential effectiveness depends on how the system, its users and its setting interact. It has four focal areas: clinical utility at small scale, safety, human factors, and preparation for larger trials. **Human factors** are the interactions between people and the other parts of a system, including how usable it is.

Users can be study participants beside patients; in the paper's words, “users are a key study population”. Its AI-specific items ask, among other things, for:

- how users were recruited, familiarised with the system and trained (item 3);
- how much the system was used, and whether it was used as intended (item 10);
- changes made to the system during the study, with their timing and reasons (item 11);
- how far users agreed with the AI's recommendations, where it gives any (item 12);
- errors, safety risks and observed harm, including indirect harm (item 13);
- usability and the learning curves of the users (item 14).

An assessment that was not done can still be reported properly. For learning curves, for example, the authors should state that they were not evaluated and why. A comparison group is optional at this stage.

### TRIPOD+AI: one checklist for regression and machine learning

TRIPOD+AI updates TRIPOD 2015. The 2015 checklist “should no longer be used”. The 2015 explanation and elaboration document, however, remains an important source of background and examples for most items. TRIPOD+AI also comes with an expanded checklist of its own, and its authors write that they are preparing an updated document.

The "+" stands for guidance that covers regression and machine learning together. It is not limited to neural networks. The update makes three themes more explicit:

- **Fairness**: approaches used to address it and the reasons for them (item 14). Fairness also appears in the background, the methods, the results and the discussion.
- **Open science**: funding, conflicts of interest, protocol, registration, and the availability of data and of analysis code (item 18).
- **Patient and public involvement**: what it was, or an explicit statement that there was none (item 19).

Each item is marked for development studies, evaluation studies or both. The usable model itself is a separate item from the analysis code: item 22 asks development studies for what others need to make new predictions.

### TRIPOD-LLM: a checklist that depends on design and task

TRIPOD-LLM broadens the TRIPOD tradition from prediction models to uses such as summarising, writing documents and conversation. Authors first place their study on two axes:

- **four research designs**: developing a new LLM or substantially fine-tuning one; LLM methods; evaluating an existing LLM; and evaluating one in a healthcare setting;
- **nine task categories**, from text processing and classification to chatbots and outcome forecasting.

A study can fall into several categories. The items for every design and task it covers should then be reported. By the paper's own count, 14 main items and 32 subitems apply to all categories, and 5 main items and 18 subitems are specific to some. The rows of its checklist table do not reproduce the subitem figures, and the paper does not explain the difference.

Compared with its parent, TRIPOD-LLM gives added attention to how prompts were developed, how models change over time, how generated text is evaluated and how people oversee the system. It has main items for annotation (8), [prompting](../concepts/prompting.md) (9), summarisation (10), [instruction tuning](../concepts/instruction-tuning.md) and alignment (11), and computing resources (12). Items 8, 9 and 11 apply only if the step took place, and item 11 only to the development and methods designs. For an existing LLM, authors should cite what the developers have reported, or say that the information is not available.

## Shared concerns, different items

This table lines up four concerns. The selection and the grouping are this page's reading, and the cells are not complete.

| Concern | SPIRIT-AI / CONSORT-AI | DECIDE-AI | TRIPOD+AI | TRIPOD-LLM |
|---|---|---|---|---|
| **Which system was it?** | Version (11a (i) / 5 (i)) | Version (4) and modifications during the study (11) | Full usable model (22, development) and updated model (24, evaluation) | Model name, version and last date of training (6) |
| **What if the input is poor or missing?** | Assessment and handling (11a (iii) / 5 (iii)) | Missing or low-quality input data (4) | Handling poor or unavailable inputs in use (27a, development) | Handling poor inputs, for evaluation designs, if applicable (19) |
| **What do users need?** | Expertise required to handle the input (11a (iv) / 5 (iv)) | Familiarisation and training (3) | Required interaction and expertise (27b, development) | Expertise required, for evaluation designs, if applicable (19) |
| **What can others obtain?** | The intervention and/or code (29 / 25) | Data and relevant code (17) | Data (18e), analysis code (18f), usable model (22) | Data and code (14) |

On the last row, the SPIRIT-AI, CONSORT-AI, DECIDE-AI and TRIPOD+AI pages all say that the item asks for disclosure. None of the four turns it into a duty to release everything.

## How they were developed

Each guideline rests on a consensus process. The numbers count participants in that process and proposed items, not patients in a study. They are not a ranking: the processes, the invitations and the voting rules differed.

| | SPIRIT-AI and CONSORT-AI (joint) | DECIDE-AI | TRIPOD+AI | TRIPOD-LLM |
|---|---|---|---|---|
| **Candidate items at the start** | 29 (26 for both, 3 for CONSORT-AI only) | 54 | 65 | 64 |
| **Delphi survey** | Two rounds: 103 and 91 responses; 169 experts invited, plus snowball recruitment and others who made contact | Two modified rounds: 123 and 138 completed questionnaires; 151 participants in all | Two rounds: 170 and 200 reported as completing it, partial responses included; 292 and 395 invited; round 2 was open to people who had not taken part in round 1 | Expedited; first round: 26 completed of 56 invited |
| **Consensus meeting** | 31 stakeholders, two days | Consensus Group of 16 | 28 attendees for part or all of the meeting | Two online meetings |
| **Rule for including an item at the meeting** | 80% of votes | 80% of non-blank votes, abstentions excluded | 17 items were discussed and voted on; the source page gives no voting rule | Discussion until no further disagreement |
| **Check of the draft** | Pilot with 34 participants | Feedback from 16 experts outside the Consensus Group | – | – |

A dash means that the source page describes no such step.

## What they do not cover

- **Systems that keep learning.** SPIRIT-AI gives no specific final recommendations for them. CONSORT-AI left them out of scope at the time. DECIDE-AI also excludes continuous learning, as well as long-term maintenance, updates and auditing. SPIRIT-AI and CONSORT-AI still stress that software changes be documented by version.
- **Interpretability and trust.** DECIDE-AI has no item dedicated to either. Its authors found no accepted way to measure them, and they do not call them unimportant.
- **Generative models and images.** TRIPOD+AI was not developed with large language models in view (see above). TRIPOD-LLM “was developed with text-only LLMs in mind”. For the time being, its authors suggest it for any method with an LLM as a primary component, and they concede that this is open to interpretation. It also places the reliability and observability of deployed systems outside its scope.
- **Other study types.** The TRIPOD+AI paper lists further guidelines, as of 2024. They include CLAIM for medical imaging studies, CHEERS-AI for health economic evaluations, STARD-AI (then in preparation) for diagnostic accuracy studies, and PRISMA-AI (then in preparation) for systematic reviews. The TRIPOD-LLM paper names two complementary guidelines: CANGARU for generative AI more broadly, and CHART for chatbots, which are also one of TRIPOD-LLM's own task categories.

## Common confusions

- **Good reporting is not good quality.** The TRIPOD+AI and TRIPOD-LLM papers both say: “The checklist is not a quality appraisal tool”. DECIDE-AI says that adherence alone “should not be interpreted as an indication of methodological quality”. The SPIRIT-AI guidance “does not aim to be prescriptive about the methodological approach to AI trials”.
- **"Extension" has two meanings.** It can be one kind of item (12 of SPIRIT-AI's 15) or the whole guideline ("the SPIRIT-AI extension").
- **SPIRIT-AI and CONSORT-AI do not stand alone.** Their 15 and 14 items come on top of the parent checklist.
- **TRIPOD+AI is not for AI only.** It also covers regression models.
- **A consensus vote is not a clinical result.** When the item on poor-quality input got 97% in a second vote, that said how the meeting voted. It is not a treatment effect.
- **A learning curve in DECIDE-AI is about people.** It describes how users get better with experience, not how an algorithm learns.

## What the cited pages leave open

- **Does using a checklist help?** None of the five papers measured whether it improves reporting or patient outcomes. Each source page lists this as a limit or an open question.
- **What exactly changed from TRIPOD 2015?** The TRIPOD+AI source page names the main themes but gives no item-by-item list of changes.
- **How should guidelines be combined for a trial of an LLM-based intervention?** The five source pages do not discuss that case.
- **What is current now?** Each source page describes its paper as published. The [SPIRIT-AI](../sources/src-spirit-ai-2020.md) and [CONSORT-AI](../sources/src-consort-ai-2020.md) pages add, as context beyond their papers, that the parent statements now have 2025 editions (SPIRIT 2025 and CONSORT 2025) and that a PubMed title search on 2026-12-23 found no newer edition of either AI extension. TRIPOD-LLM is meant to be a living guideline: its authors describe expert-panel meetings every 3 months and ask users to cite the version used. What has changed since publication is not recorded on the source page.

## Connections

- [src-consort-ai-2020](../sources/src-consort-ai-2020.md) (grounded-in) CONSORT-AI: The paper is the source for what the report of a finished clinical trial should say when the treatment includes AI. It was developed in parallel with a companion guideline for trial plans and adds items to the general checklist for trial reports.
- [src-decide-ai-2022](../sources/src-decide-ai-2022.md) (grounded-in) DECIDE-AI: The paper is the source for what to report when an AI system that supports medical decisions is first tried on a small scale in real care. It asks about usefulness, safety and how people work with the system.
- [src-spirit-ai-2020](../sources/src-spirit-ai-2020.md) (grounded-in) SPIRIT-AI: The paper is the source for what the written plan of a clinical trial should contain when the treatment under test includes AI. Its items are added to the general checklist for such plans.
- [src-tripod-ai-2024](../sources/src-tripod-ai-2024.md) (grounded-in) TRIPOD+AI: The paper is the source for what to report about a model that predicts whether a person has or will get a health condition. One checklist serves both regression, a classical statistical method, and machine learning, and it replaces the earlier version.
- [src-tripod-llm-2025](../sources/src-tripod-llm-2025.md) (grounded-in) TRIPOD-LLM: The paper is the source for what medical studies of large language models should report. It extends the guideline for prediction models, and some items apply only to certain study designs or language tasks.
- [clinical-ai-diagnostic-evaluation](clinical-ai-diagnostic-evaluation.md) (contrasts-with) Clinical-AI diagnostic evaluation: Two questions that are easily confused: how a test of medical AI is built, for example with actors as patients or with real cases, and what its report must tell the reader. A complete report does not make the test a good one.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: When a medical study fine-tunes a language model, reporting the data and training procedure helps readers judge how the model was adapted.
- [instruction-tuning](../concepts/instruction-tuning.md) (related) Instruction tuning: Instruction tuning trains a language model on examples of requests with suitable answers. When a medical study has used it, the reporting guideline for language models asks which instructions and data were used.
- [prompting](../concepts/prompting.md) (related) Prompting: Prompts can affect a language model’s answers. Reporting the prompts used and how they were chosen helps readers assess or repeat a study.
