---
title: "Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension"
type: source
tags: [health-bio, AI, reporting, clinical-trials, consensus, human-ai-interaction, reproducibility]
created: 2026-11-06
last_updated: 2026-12-23
status: cross-verified
sources: [liu2020consortai]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed/unknown authorship: unestablished ingest runtime + Claude Step-6 FIX-1 and FIX-2), in a text chunk and an image chunk of supplement PDF pp. 2-8: codex(gpt-6.1-sol) + claude(claude-opus-5-5), all four answers CLEAN, report _meta/audit-reports/2026-11-10-1950-src-consort-ai-2020-r3.md
cross_model_verified_on: 2026-11-10
citation_key: liu2020consortai
doi: "10.1038/s41591-020-1034-x"
year: 2020
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "An AI-specific extension to CONSORT 2010 that makes the algorithm, its inputs and outputs, human interaction, clinical integration and performance errors explicit in trial reports."
lineage: []
task: reporting-ai-intervention-trials
venue: "Nature Medicine 26, 1364–1374 (2020), Consensus Statement"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension (2020)

**Source and scope.** Xiaoxuan Liu, Samantha Cruz Rivera, David Moher, Melanie J. Calvert, Alastair K. Denniston and the SPIRIT-AI and CONSORT-AI Working Group. The supplied journal version prints the title, byline, DOI and pagination above, and **Published online: 9 September 2020** (p. 1372). Its identity agrees with the indexed [publisher record](https://www.nature.com/articles/s41591-020-1034-x). This page concerns the **2020** reporting guideline and preserves that publication's historical scope. It is a consensus-development study and checklist, so `architecture_family: other` and `paradigm: other` classify its contribution; they do not classify the AI models used in trials to which the guidance applies.

**Local sources and locators.** Main PDF, 11 pages, SHA-256 `bb097e3b4e2cfb955421d2ddc7cfa1529598eeac4d280169fa8272b431dff07a`; supplementary PDF, 12 pages, SHA-256 `7858ef8040732852ac55f310102910a4fb8114eb305cb27c1051f1131053ca38`. Main-text locators use printed pp. 1364–1374. Supplement locators use PDF page numbers: cover p. 1, Supplementary Figures 1–2 pp. 2–3, Supplementary Table 1 p. 4, Supplementary Table 2 pp. 5–8, and Supplementary Note pp. 9–12. The image-only supplement pp. 2–8 were read through annotation-safe renders; they are absent from the text extract. The Note acknowledges Delphi and pilot participants and lists their affiliations. Source presentation issues are retained below as unresolved, rather than silently repaired.

## TL;DR

CONSORT-AI adds **14 items** to the existing CONSORT 2010 guidance for reporting trials of interventions with an AI component. It asks readers to see the whole intervention: which algorithm version received which inputs, how people interacted with it, how its outputs affected care, and what happened when it failed. This is minimum reporting guidance that supports appraisal and replication; the consensus process does not demonstrate the clinical effectiveness of an AI intervention or of the checklist itself.

## 🎓 For the newcomer

- **Intuition.** Reporting that an AI system produced accurate predictions leaves important trial questions unanswered. A report should also explain which patients and data were eligible, what staff did with the system, and how its recommendations led to clinical actions. CONSORT-AI adds these AI-specific details to the ordinary randomized-trial report.
- **Prerequisites.** Randomized controlled trial, clinical prediction model and human–AI interaction are intentional forward references. They distinguish evaluating a care intervention from testing a model's predictions, and identify the human steps through which an output can affect an outcome.
- **Analogy — explicitly an analogy.** In a treatment trial, naming the medicine without reporting how it was given would leave the intervention poorly specified. Here, the corresponding teaching analogy is to report the AI version, input preparation, user instructions and response to its output. This analogy explains the reporting problem; it does not assert that AI and medicines share identical mechanisms or regulatory requirements.
- **Why it mattered.** In the paper's 2020 context, much recent AI evidence concerned early validation, while clinical trials were emerging. The extension supplied a common way to report the AI-specific parts of those trials, alongside the simultaneously developed SPIRIT-AI guidance for protocols (pp. 1364–1366).

## Background

CONSORT 2010 provides a **25-item** checklist of the minimum reporting content applicable to all RCTs. The paper argues that AI interventions introduce additional reporting problems: dependence on input data and the deployment environment, software updates, human–AI interactions, and errors that may be hard to anticipate or detect. These affect whether readers can understand, critically appraise and reproduce a clinical evaluation (pp. 1364–1365, 1369–1371). *(Context beyond this source: the parent statement now has a 2025 edition, the CONSORT 2025 statement (Hopewell et al., 2025, BMJ 389, e081123, [PubMed](https://pubmed.ncbi.nlm.nih.gov/40228833/), [DOI](https://doi.org/10.1136/bmj-2024-081123)); a PubMed title search on 2026-12-23 found no newer edition of CONSORT-AI itself, and [Reporting guidelines for medical-AI studies](../comparisons/ai-reporting-guidelines.md) compares CONSORT-AI with the other AI reporting guidelines in this wiki.)*

An **AI intervention** is a health intervention relying on an AI/ML component to serve its purpose (Box 1). The object of the report is therefore more than the model alone. The same AI intervention “could theoretically be replacing, augmenting or adjudicating components of clinical decision-making”; the report should state which use and users were evaluated in the trial (p. 1369).

CONSORT-AI concerns **trial reports**; its companion SPIRIT-AI concerns **trial protocols**. The authors recommend using the extension with the core CONSORT guidance and other relevant extensions, rather than substituting the AI items for the original reporting requirements (pp. 1371–1372).

## Method

### How the checklist was developed

The SPIRIT-AI and CONSORT-AI extensions were developed together using the EQUATOR Network's methodological framework. A Steering Group of **15 international experts** oversaw the work. A ClinicalTrials.gov search on **13 May 2019**, using artificial intelligence, machine learning and deep learning terms, found **316 registered trials**, including **62 completed** trials and **7 with published results**. These are historical search findings, not a present-day census (pp. 1365–1366).

The Operations Team drew candidate reporting issues from these studies and a prior diagnostic-accuracy systematic review, after consultation with the Steering Group and additional international experts (**n = 19**). The initial **29 candidate items** included **26** relevant to both extensions and **3** relevant only to CONSORT-AI (p. 1366).

- **Delphi consultation.** **169** key experts were invited, with one round of snowball recruitment and additional interested contacts described in the paper. Participants rated the items separately for the two guidelines on a **9-point scale**: **1–3**, not important; **4–6**, important but not critical; **7–9**, important and critical. There were **103** responses in round one and **91** in round two, reported as **88%** of round-one participants. Participants proposed **12 new items** (p. 1366).
- **Consensus meeting.** **31 international stakeholders** attended a **two-day** meeting in **January 2020**. They considered **41 items**, discussed wording and placement, and voted anonymously. A pre-specified **80%** inclusion threshold was used. The source distinguishes these meeting votes from the Delphi ratings (p. 1366).
- **Piloting.** A penultimate checklist was piloted with **34 participants**. Final changes were made to wording only, to improve clarity for readers. Supplementary Figure 1 explains extension/elaboration classification, and Supplementary Figure 2 depicts the development process (p. 1366; supplement pp. 2–3).

Supplementary Table 1 describes expertise and experience, with multiple selections permitted. Its participant categories and experience rows are not mutually exclusive samples. Supplementary Table 2 records candidate wording, Delphi summaries, inclusion/exclusion votes, meeting notes and final wording for **both** guidelines; a SPIRIT-AI result in that table must not be substituted for a CONSORT-AI result (supplement pp. 4–8).

### What a trial report should specify

The following is a **paraphrased summary** of all AI additions in Table 1 and their explanations, not a verbatim replacement checklist. E = extension; L = elaboration. The identifiers and distinction are the paper's (pp. 1366–1371).

| Item | Kind | Reporting content |
|---|---|---|
| 1a,b (i) | L | Identify AI/ML involvement in the title and/or abstract and specify the model type. |
| 1a,b (ii) | L | State the AI intervention's intended use within the trial in the title and/or abstract. |
| 2a (i) | E | Explain intended use within the clinical pathway, including purpose and intended users. |
| 4a (i) | L | State participant-level inclusion and exclusion criteria. |
| 4a (ii) | E | State inclusion and exclusion criteria for the input data. |
| 4b | E | Describe integration into the trial setting, including onsite/offsite requirements. |
| 5 (i) | E | Identify the algorithm version used. |
| 5 (ii) | E | Describe acquisition and selection of the AI's input data. |
| 5 (iii) | E | Describe assessment and handling of poor-quality or unavailable input data. |
| 5 (iv) | E | Specify whether there was human–AI interaction in input handling, and the level of user expertise required. |
| 5 (v) | E | Specify the AI intervention's output. |
| 5 (vi) | E | Explain how outputs contributed to decisions or other clinical practice. |
| 19 | E | Report results of performance-error analyses and error identification, where applicable; justify if no analysis was planned or done. |
| 25 | E | State whether and how the intervention and/or code can be accessed, including access/re-use restrictions. |

The explanations make several consequential distinctions:

1. **Patient eligibility and data eligibility differ.** A patient can meet the clinical inclusion criteria while the input fails a data-quality requirement. Where input data are acquired after randomization, exclusion belongs to the analysis rather than enrollment; losses and exclusions require reasons under core CONSORT item 13b (p. 1369; Fig. 1).
2. **The deployed intervention includes its setting.** Report hardware, software, vendor or cloud dependencies and any site-specific adaptation, such as local fine-tuning (in Box 1's broad sense; see Glossary terms). Report the evaluated software version, whether it is the version evaluated in previous studies used to justify the study rationale and whether it changed during the trial; if applicable, describe what changed between versions and why (pp. 1369–1370).
3. **Input handling can change what is evaluated.** Acquisition, selection and preprocessing should be described so readers can judge replication and standardization across sites. For missing or poor-quality input data, the report should give the amount of missing data and how it was identified and handled, and whether a minimum standard was required for the input data and, where it was not achieved, how this was handled, including the impact on, or any changes to, the participant care pathway. This information should be reported equally for the control intervention, where relevant (p. 1370).
4. **An output and a clinical action are different objects.** Describe output form, user interpretation, required expertise/training, downstream intervention and action thresholds. Report discrepancies between the decision-making that occurred and that intended in the protocol; relevant comparator decision-making also needs description (pp. 1370–1371).
5. **Failure analysis and access reporting retain their qualifications.** Item 19 does not claim every trial necessarily performed an error analysis; it asks for results where applicable and a justification when none was planned or done. Item 25 asks for availability and restrictions, rather than requiring unrestricted release (p. 1371).

## Results

### The consensus product

The final extension contains **14 items: 11 extensions and 3 elaborations**, used in addition to the core CONSORT 2010 checklist (p. 1366). The study's principal result is this reporting product and its development evidence. It does not report a new AI architecture, prediction benchmark or randomized estimate of patient benefit from checklist adoption.

The main text describes three item mergers: CONSORT-AI **2a**, **5 (ii)** and **19** each arose from merging two items (p. 1366). Among rows that became final items, Supplementary Table 2's own merger notes sit on the candidate rows that became 2a (i), 5 (iv) and 19 (supplement pp. 5–7), not on the 5 (ii) row; a further merger note sits on two excluded rows about static versus continuously evolving or updating algorithms (supplement p. 6); this difference from the main text is retained as a source presentation issue. The participant/input eligibility item was split into **4a (i)** and **4a (ii)** and voted on separately. For **5 (iii)**, the initial wording did not meet the inclusion criterion (**77%** to include); after extensive discussion and rewording, the consensus group unanimously supported a re-vote, at which it passed the threshold (**97%** to include) (p. 1366; Supplementary Table 2, supplement p. 6). This illustrates why candidate, final-item and vote counts are not interchangeable.

### What the supplementary evidence adds

- **Supplementary Figure 1** classifies included items into extensions and elaborations and gives categories for exclusions: already covered by CONSORT 2010, beyond scope, merged into another item, and not unique to AI interventions (supplement p. 2).
- **Supplementary Figure 2** links literature/expert input, the two Delphi rounds, the meeting, piloting and finalization (supplement p. 3).
- **Supplementary Table 1** describes the people contributing to consultation, rather than patients in a clinical trial. For example, it prints **5(4)** patient advocates among Delphi participants and **3(9)** among meeting participants; these count/percentage strings are retained as printed, without recalculation (supplement p. 4).
- **Supplementary Table 2** preserves excluded proposals and reasons as well as accepted wording. Proposals concerning continuously evolving models were judged beyond scope, whereas several proposals about subgroup analysis, limitations, generalizability and bias were considered covered by core guidance. An excluded proposal is therefore not necessarily unimportant (supplement pp. 5–8).
- **Supplementary Note** supplies acknowledgements and named Delphi/pilot contributors, not a further checklist or clinical outcomes dataset (supplement pp. 9–12).

**Source presentation limitations.** Supplementary Figure 1 prints **n=41** for items considered and **n=43** after a box stating that items were merged and one divided; its Included and Excluded boxes give **14** and **29**, each then subdivided by reason. That intermediate count is not transparently reconciled with the narrative's **41** discussed items, and this page does not infer a corrected total or manufacture an item-level mapping. Supplementary Figure 2 places **n=41 items** at Delphi round two, while the main text describes the **12 new proposals** as added for discussion at the consensus meeting. The temporal placement is retained as a source ambiguity. The final checklist remains distinguishable from these presentation issues.

### Scope and limitations stated in 2020

The authors note the small number of completed AI intervention trials available to inform the discussion; the search omitted older terms such as clinical decision support systems and expert systems, although “It is likely that such systems, if published today, would be indexed under ‘artificial intelligence’ or ‘machine learning’”; and the initial candidate list came from a relatively small expert group, though additional items from the wider Delphi group were taken forward and “no new items were suggested during the consensus meeting or post-meeting evaluation”. Clinical decision support systems “were not actively discussed during this consensus process”. Most AI applications at the time involved disease detection, diagnosis and triage, which “is likely to have influenced the nature and prioritization of items within CONSORT-AI”; as wider “AI as therapy” applications emerge, the authors expect CONSORT-AI to need continued evaluation, and they expect changes in technology and applications to require future updates (pp. 1371–1372).

**Continuously evolving systems (which the paper says are also known as continuously adapting or continuously learning systems) were excluded from the extension's scope at that time.** The paper's stated reason is that, “while of interest, this field is relatively early in its development without tangible examples in healthcare applications”, and “it would not be appropriate for it to be included in CONSORT-AI at this stage”; the topic “will be monitored and will be revisited in future iterations of CONSORT-AI”. The paper still stresses that incremental software changes be “documented and identified by software version” and that “a robust post-deployment surveillance plan is in place”. This is not permission to leave ordinary iterative software changes unreported (p. 1371).

CONSORT-AI “does not include additional items within the discussion section of trial reports” because core CONSORT guidance on limitations, generalizability and interpretation was deemed translatable to AI trials. The extension is aimed particularly at clinical trials, though the authors add that it “may also serve as useful guidance for developers of AI interventions in earlier validation stages of an AI system”. For model development/diagnostic or predictive validation studies, the paper says investigators should refer to TRIPOD-ML and STARD-AI, described as **under development in 2020**. That historical statement is not a claim about their current availability (p. 1372).

## Figures

[figure-extract-deferred] No raster captures are embedded and no `figures_manifest` is claimed. Main Figure 1 is described from its caption and extracted in-figure text. Supplementary Figures 1–2 and Tables 1–2 were read from annotation-safe full-page renders because those supplement pages have no extractable text. Their descriptions and presentation caveats above come from those viewed images. Tracked raster extraction is deliberately deferred; this does not defer reading the supplementary evidence.

Source for all descriptions in this section: Liu et al. (2020), *Reporting guidelines for clinical trial reports for interventions involving artificial intelligence: the CONSORT-AI extension*, main Fig. 1 and Table 1, Supplementary Figs. 1–2 and Tables 1–2. No image is reproduced.

- **Main Figure 1, p. 1370:** an adapted CONSORT trial-flow template distinguishing participant-level and input-data-level eligibility, followed by randomization, allocation, follow-up and analysis. The template's `n =` spaces are unfilled, not observed trial counts. Its caption defines CONSORT-AI 4a (i), CONSORT-AI 4a (ii) and core CONSORT 13b (losses and exclusions after randomization, with reasons) side by side; the template's 13b-labelled boxes include “Missing or inadequate input data (n = )”. As printed, the exclusion box beside the input-data-level step repeats the participant-level label (“Not meeting participant level inclusion criteria”), both allocation boxes read “Allocated to intervention”, and the two analysis-stage boxes repeat the follow-up wording, with no analysed or excluded-from-analysis slot; these template slips are retained, not repaired.
- **Supplementary Figure 1, PDF p. 2:** the decision tree for inclusion/exclusion and extension/elaboration, including the item-count limitation described in Results. Its footnotes distinguish a Delphi median-score threshold of **≥4** from a meeting inclusion vote of **≥80%**; those are different decision stages.
- **Supplementary Figure 2, PDF p. 3:** a development-process diagram with **103** and **91** Delphi participants, **31** meeting stakeholders and **34** pilot participants. Its **14-item** CONSORT-AI extension box (3 elaborations, 11 extensions) follows the consensus meeting and precedes the pilot; the terminal box reads “CONSORT-AI Finalised”, without a count. Its placement of newly proposed items is subject to the temporal ambiguity stated above.
- **Main Table 1, pp. 1367–1369:** the core checklist alongside AI additions, summarized in Method. **Supplementary Table 1, PDF p. 4**, covers participant characteristics; **Supplementary Table 2, PDF pp. 5–8**, records candidate-level decisions for both SPIRIT-AI and CONSORT-AI.

## Key innovation

The extension makes **the algorithm-in-workflow** reportable: version, input selection/quality, user expertise, output, clinical response and failure analysis are tied to the evaluated clinical intervention. Its contribution is the specification of minimum AI reporting content through stakeholder consensus, rather than a claim that a checklist supplies clinical-effectiveness evidence or guarantees absence of bias (pp. 1366–1372).

## Lineage

**Builds on.** No `lineage:` key; the ground is an owner ruling, read against the paper's own sentences quoted here. The paper presents itself as an extension of CONSORT 2010: CONSORT-AI is an initiative “to evaluate the existing CONSORT 2010 statement and to extend or elaborate this guidance where necessary, to support the reporting of clinical trials for AI interventions” (p. 1365), and “The CONSORT-AI extension recommends that 14 new checklists items be added to the existing CONSORT 2010 statement (11 extensions and 3 elaborations)” (p. 1366; “checklists” as printed). These items are to be “routinely reported in addition to the core CONSORT 2010 checklist items” (p. 1366), and Table 1 asks readers to use the predecessor's guidance alongside it: “We strongly recommend reading this statement in conjunction with the CONSORT 2010 Explanation and Elaboration for important clarifications on all the items” (p. 1369, Table 1 footnote a). Main Fig. 1 is titled “CONSORT 2010 flow diagram — adapted for AI clinical trials” (p. 1370). The paper runs no ablation. The predecessor guideline is described here and not entered as a `lineage:` key because on 2026-11-10 the owner ruled that this page, as a successor reporting guideline, withholds its predecessor guideline's key (`moher2010consort`) and describes it only in this prose; `_meta/decisions/0024` § Applied case, 2026-11-10 records that ruling as an owner decision on the framing presented, not as a verdict established from these quotations.

The paper's reference list gives the CONSORT 2010 statement itself no entry. Its reference 5 is the companion document, Moher et al. (2010), *CONSORT 2010 explanation and elaboration: updated guidelines for reporting parallel group randomised trials*, BMJ **340**, **c869**, [doi:10.1136/bmj.c869](https://doi.org/10.1136/bmj.c869) ([PubMed record](https://pubmed.ncbi.nlm.nih.gov/20332511/)), cited on p. 1364 (for example, after the statement that CONSORT “has since been widely endorsed by medical journals internationally”). The p. 1365 sentence quoted above carries references 35 and 36, and Table 1 footnote a carries no reference number. No derivation from SPIRIT-AI is asserted: the paper says CONSORT-AI “was developed in parallel with its companion statement for clinical trial protocols: SPIRIT-AI” (p. 1364). EQUATOR's framework is used procedurally (both guidelines were developed “in accordance with the EQUATOR Network’s methodological framework”, p. 1365) and is not entered as an ancestor.

**Led to:** No later descendant is established by this 2020 article. Later papers may provide retrospective relationships; they are not inferred here.

## Connections

- [src-spirit-ai-2020](src-spirit-ai-2020.md) (companion-for-protocols) — the companion explicitly named by the article; protocols and completed-trial reports serve different reporting purposes.
- human-ai-interaction (requires-reporting) — intentional forward reference for input handling, user expertise and use of outputs.
- clinical-prediction-model (distinguishes-from-intervention-evaluation) — intentional forward reference for the difference between prediction validation and trials of care involving the AI.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (contrasts-with) — wiki navigation link, not a claim that this 2020 paper cited the 2024 statement; that page reports its own map of which guideline fits which study type. No succession from TRIPOD-ML to TRIPOD+AI is asserted here.
- [src-decide-ai-2022](src-decide-ai-2022.md) (contrasts-with) — wiki navigation link; this paper does not name DECIDE-AI. That page reports its own map of evaluation stages and their guidelines.

These links organize learning. The scientific content of this page is grounded in its own main paper and supplement; the forward targets are not represented as already trusted pages.

## Common confusions

- **Fourteen AI items versus a fourteen-item replacement for CONSORT.** The AI additions supplement the core checklist and relevant extensions.
- **Reporting quality versus study quality.** Transparent reporting permits appraisal of design and risk of bias. It does not make a flawed design unbiased or establish that an intervention helps patients.
- **Prediction accuracy versus clinical benefit.** Input/output performance and the actions taken on an output are distinct parts of evaluation; the latter can change outcomes even with the same model.
- **Trial reports versus trial protocols.** CONSORT-AI is for reports of completed trials; its companion SPIRIT-AI, developed in parallel through the same consensus process, is for trial protocols (pp. 1364–1365). A SPIRIT-AI result in the shared supplementary tables is not a CONSORT-AI result.
- **Trial reports versus model-development, prediction and diagnostic-accuracy studies.** CONSORT-AI is a reporting guideline for clinical trials evaluating interventions with an AI component (p. 1364). The paper directs “Investigators seeking to report studies developing and validating the diagnostic and predictive properties of AI models” to TRIPOD-ML and STARD-AI, “both of which are currently under development” (p. 1372), while noting that CONSORT-AI may also serve as useful guidance for developers of AI interventions in earlier validation stages. For later guideline maps, see [TRIPOD+AI](src-tripod-ai-2024.md) and [DECIDE-AI](src-decide-ai-2022.md); this page does not assert that TRIPOD-ML became TRIPOD+AI.
- **Participant exclusion versus input exclusion.** The report should specify both levels and distinguish pre-randomization eligibility from exclusions from analysis when data are acquired later.
- **Model output versus clinical outcome.** Box 1 uses output for the model's prediction/recommendation, while health/clinical outcomes are measured trial variables used to assess intervention effects.
- **Delphi score versus inclusion vote.** The rating scale, the decision-tree Delphi threshold and the meeting's percentage threshold have different roles. A **97%** vote is not a clinical performance metric.
- **Extension versus elaboration.** Supplementary Figure 1 labels the extension items “Inadequately covered by CONSORT” and the elaboration items “Partially covered by CONSORT”. Box 1 defines only the extension item (“An additional checklist item to address AI-specific content that is not adequately covered by CONSORT 2010”); its elaboration-item entry is the SPIRIT-AI one (“Additional considerations to an existing SPIRIT 2013 item”). “The CONSORT-AI extension” also names the guideline as a whole, which contains both kinds of item (11 extension items and 3 elaboration items). Neither sense is the CONSORT 2010 Explanation and Elaboration document named in `## Lineage`.
- **Access disclosure versus compulsory open code.** Item 25 explicitly includes restrictions on access/re-use.
- **A 2020 scope exclusion versus permanent irrelevance.** Continuously evolving systems were deferred at that stage, with future monitoring intended; software changes and their safety implications still require attention.

## Glossary terms

- **AI intervention:** a health intervention relying on an AI/ML component to serve its purpose (Box 1).
- **Input data:** “The data that need to be presented to the AI intervention to allow it to serve its purpose” (Box 1).
- **Output data:** “The predicted outcome given by the AI intervention based on modeling of the input data”; it can be presented in different forms, including a classification (including diagnosis, disease severity or stage, or a recommendation such as referability), a probability, a class activation map, etc., and typically provides additional clinical information and/or triggers a clinical decision (Box 1; item 5 (v)). Box 1 uses “outcome” here for the model's prediction, distinct from the trial's health and clinical outcomes.
- **Human–AI interaction:** how users interact with the intervention for it to function as intended (Box 1).
- **Operational environment:** deployment environment, including infrastructure required for the AI to function (Box 1).
- **Development environment:** physical, operational and clinical settings from which model-training data arise (Box 1).
- **Fine-tuning:** in this guideline's broad glossary usage, modification or additional model training intended to improve performance (Box 1); that wording is not restricted here to one modern transfer-learning procedure. The vault's [fine-tuning](../concepts/fine-tuning.md) concept page uses the narrower sense of continuing to train already-learned weights.
- **Performance error:** failure to perform as expected; Box 1 leaves it “up to the investigator to specify what should be considered a performance error, preferably based on prior evidence”; it “can range from small decreases in accuracy (compared to expected accuracy) to erroneous predictions or the inability to produce an output, in certain cases” (Box 1).
- **Delphi study:** staged consultation used to derive collective opinions and work toward consensus (Box 1).

## Quotes

- “these are minimum requirements” (p. 1371, Discussion).
- “State which version of the AI algorithm was used.” (p. 1370, item 5 (i)).

## Open Questions

- **Effect of adopting the guidance.** Does use of the checklist improve reporting completeness, appraisal or patient outcomes? This consensus-development paper does not test those effects.
- **Updating scope.** How should reporting evolve for continuously learning systems or wider therapeutic uses? The authors identify these as areas for monitoring rather than supplying a finalized future extension.
- **Error analysis in a specific trial.** Which error definitions and subgroup assessments fit a particular clinical use? The paper motivates their importance without prescribing one universal analysis or clinical action threshold.
- **Supplementary presentation.** How do the intermediate **n=43** count and the placement of new items at Delphi round two map onto the documented candidate history? The supplied materials do not resolve these presentations into one unambiguous sequence.

