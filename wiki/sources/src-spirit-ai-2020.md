---
title: "Guidelines for clinical trial protocols for interventions involving artificial intelligence: the SPIRIT-AI extension"
type: source
tags: [health-bio, AI, reporting, protocols, clinical-trials, human-ai-interaction, safety]
created: 2026-11-06
last_updated: 2026-12-23
status: cross-verified
sources: [cruzrivera2020spiritai]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 under ADR 0028 and ADR 0032 (mixed/unknown authorship: unestablished ingest runtime + Claude Step-6 FIX-1 and FIX-2), in a text chunk and an image chunk of supplement PDF pp. 2-8: codex(gpt-6.1-sol) + claude(claude-opus-5-5), all four answers CLEAN, report _meta/audit-reports/2026-11-10-2109-src-spirit-ai-2020-r3.md
cross_model_verified_on: 2026-11-10
citation_key: cruzrivera2020spiritai
doi: "10.1038/s41591-020-1037-7"
year: 2020
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A consensus reporting extension adding 15 AI-specific protocol items to SPIRIT 2013, covering the intervention, input data, clinical integration, human interaction, errors and access."
lineage: []
task: clinical-ai-trial-protocol-reporting
venue: "Nature Medicine 26, 1351-1363 (2020), Consensus Statement"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Guidelines for clinical trial protocols for interventions involving artificial intelligence: the SPIRIT-AI extension (2020)

**Source and scope.** Samantha Cruz Rivera, Xiaoxuan Liu, An-Wen Chan, Alastair K. Denniston and Melanie J. Calvert, with the SPIRIT-AI and CONSORT-AI groups. The publisher version of record identifies this as a Consensus Statement, published online on **9 September 2020**, in *Nature Medicine* **26, 1351–1363**. Its first page prints this DOI and title; the [publisher record](https://www.nature.com/articles/s41591-020-1037-7) is linked for reference. This is a **reporting guideline for clinical trial protocols evaluating interventions with an AI component**. The `other` architecture and paradigm fields classify the guideline contribution; they do not classify every AI intervention it covers.

**Local evidence.** Main PDF, 13 PDF pages, SHA-256 `81031184df108f207464b38ec00a6a7c671c263b6990bf34ccb5037ed69fca8e`; supplementary PDF, 12 PDF pages, SHA-256 `c66cd54fddc014685ab44637eb65a1c79cb5bcff7de6aafc27e819a1c048e863`. The complete annotation-safe extracts were read. Supplement PDF pp. 2–8 contain image-only figures/tables and were read through annotation-safe renders, including all four pages of Supplementary Table 2. Main Fig. 1 was also viewed. Main-text locators below use printed article pages; supplement locators use PDF pages. The supplement contains Figures 1–2, Tables 1–2 and the participant acknowledgements in the Supplementary Note (PDF pp. 9–12).

## TL;DR

SPIRIT-AI adds **15 reporting items—12 extensions and 3 elaborations—to the existing SPIRIT 2013 protocol guidance**. A protocol should explain the AI intervention's intended role, version, operating requirements, input eligibility and handling, human interaction, outputs, downstream decisions, planned error analysis (or why none is planned) and access restrictions. These disclosures make the planned trial easier to appraise; the paper does not establish that checklist adherence itself improves patient outcomes.

## 🎓 For the newcomer

- **Intuition.** A trial tests an AI intervention in a care pathway, not just an algorithm on a file. Before recruiting participants, describe what goes into the system, who prepares the data, what the system returns, who acts on it and what happens when the input or output fails. SPIRIT-AI makes those parts visible in the protocol (pp. 1351, 1358–1360).
- **Prerequisites.** Clinical trial protocol, input-data eligibility and human–AI interaction are intentional forward references. Here, a protocol states the planned study, input eligibility concerns whether the data can be used by the AI, and human–AI interaction includes both preparing inputs and acting on outputs. Participant eligibility and usable-data eligibility are separate questions.
- **Analogy — explicitly an analogy.** For an epidemiologist, think of specifying an intervention's delivery and analysis before a trial: eligibility, measurement procedures, missing-data handling and actions following a measurement must be clear. With AI, the software version, data preparation and user's response also help define what is actually being evaluated. This analogy explains the reporting problem; it does not make a software model equivalent to a treatment effect or make input failure equivalent to a missing clinical outcome.
- **Why it mattered.** The guideline addressed an early reporting gap as AI interventions moved from early, in-silico validation toward prospective clinical trials. Its protocol focus complements the trial-report focus of [CONSORT-AI](src-consort-ai-2020.md), developed in parallel. The contribution is transparent specification of the planned evaluation, with effectiveness and safety still requiring evidence (pp. 1351–1352, 1360).

## Background

A clinical trial protocol records the rationale, methods and conduct planned in advance. It gives funders, ethics committees, regulators, editors, reviewers and the research team a basis for judging and conducting the study. SPIRIT 2013 already provided general minimum reporting guidance; the authors argue that AI creates additional details that can remain inadequately specified under that general checklist (pp. 1351–1352). *(Context beyond this source: the parent statement now has a 2025 edition, the SPIRIT 2025 statement (Chan et al., 2025, BMJ 389, e081477, [PubMed](https://pubmed.ncbi.nlm.nih.gov/40294953/), [DOI](https://doi.org/10.1136/bmj-2024-081477)); a PubMed title search on 2026-12-23 found no newer edition of SPIRIT-AI itself, and [Reporting guidelines for medical-AI studies](../comparisons/ai-reporting-guidelines.md) compares SPIRIT-AI with the other AI reporting guidelines in this wiki.)*

The motivating literature was dominated by early, in-silico validation, with concerns about reporting and sources of AI-specific bias (p. 1351). The paper therefore extends protocol reporting while retaining the underlying SPIRIT items. It explicitly distinguishes this purpose from prescribing a particular methodological design for AI trials (p. 1360).

## Method

### Guideline development

SPIRIT-AI and CONSORT-AI were developed together through literature review, expert consultation, two Delphi rounds, a consensus meeting and checklist piloting (pp. 1352–1353).

1. **Candidate generation.** The Operations Team examined registered AI trials, available publications and an earlier diagnostic-accuracy review. Consultation with the Steering Group and international experts is reported with **n = 19**. The resulting joint list contained **29** candidates: **26** relevant to both guidelines and **3** relevant only to CONSORT-AI. Items were mapped to the existing checklists with explanatory text.
2. **Delphi consultation.** **169** international experts were invited in September 2019, with one round of snowball recruitment and additional people who contacted the group after its announcement. Stakeholders included healthcare professionals, methodologists, statisticians, computer scientists, industry representatives, journal editors, policy makers, health informaticists, experts in law and ethics, regulators, patients and funders. Items received separate SPIRIT-AI and CONSORT-AI ratings on a **9-point** scale: **1–3** not important, **4–6** important but not critical, **7–9** important and critical. Participants could opt out of an item and submit comments or new proposals.
3. **Consensus meeting.** **31** international stakeholders met over **two days in January 2020**. They discussed candidates and Delphi results, could revise wording, and voted anonymously. Inclusion required a prespecified **80%** vote. This meeting threshold is distinct from the Delphi rating scale and the preliminary criterion shown in Supplementary Fig. 1.
4. **Refinement.** Items were classified as extensions or elaborations, then the penultimate checklists were piloted with **34** participants. The pilot included Delphi participants absent from the meeting and external experts. Final changes were made to wording only, to improve clarity for readers.

The study received University of Birmingham ethical approval **ERN_19-1100**. Delphi participants gave electronic informed consent; meeting participants gave written consent (p. 1352). This describes the reporting-guideline development study, not a trial of an AI intervention.

### The complete set of 15 AI-specific items

The table below is a **paraphrase** of the final checklist, with explanations drawn from the accompanying text. The item identifiers and extension/elaboration classification are retained. Use it alongside the full original SPIRIT 2013 checklist and other relevant SPIRIT extensions: unchanged core items remain applicable (Table 1, pp. 1354–1357; explanations pp. 1353, 1358–1360).

| SPIRIT-AI item | Type | What the protocol should make clear |
|---|---|---|
| 1 (i) | Elaboration | Identify the AI/ML component and specify the model type. The explanation encourages indicating AI involvement in the title and/or abstract. Because the title should be understandable by a wide audience, it encourages a broad umbrella term there, such as 'artificial intelligence' or 'machine learning'. More precise terms should be used in the abstract rather than the title, unless they are broadly recognized as a form of AI/ML. Terminology on the model type and architecture should be detailed in the abstract. |
| 1 (ii) | Elaboration | State the AI intervention's intended use, including the purpose and disease context in the title and/or abstract. |
| 6a (i) | Extension | Explain its intended use within the clinical pathway, including purpose and intended users, such as professionals, patients or the public. |
| 6a (ii) | Extension | Describe prior evidence, including published or unpublished validation evidence, or its absence; consider similarity of use, setting and target population to the planned trial. |
| 9 | Extension | Describe onsite and offsite integration requirements: hardware, software, devices, cloud dependencies and any site-specific changes such as local fine-tuning. |
| 10 (i) | Elaboration | Define participant-level inclusion and exclusion criteria. |
| 10 (ii) | Extension | Separately define input-data inclusion and exclusion criteria; pre-specify whether minimum input-data requirements (such as image resolution, quality metrics or data format) determine pre-randomization eligibility, and when, how and by whom this will be assessed. |
| 11a (i) | Extension | State which version of the AI system will be used and whether it is the same version used in the studies that justify the trial; if applicable, describe what changed between the versions and the rationale for the changes, and give a regulatory marking reference where available. |
| 11a (ii) | Extension | Specify input acquisition, selection and preprocessing procedures, allowing assessment of replication and standardization across sites. |
| 11a (iii) | Extension | Specify how poor-quality or unavailable inputs will be assessed and handled, including the minimum standard and consequences for the care pathway; describe the control intervention similarly where relevant. |
| 11a (iv) | Extension | State whether handling input data involves human–AI interaction, what expertise users require, and any training or instructions. |
| 11a (v) | Extension | Define the AI output, which could be a classification, probability, recommendation, alert or an action in a closed-loop system. |
| 11a (vi) | Extension | Explain how output contributes to decision-making or clinical practice, including downstream interventions and required user expertise/training; the explanation's example also specifies intended pathways and entry thresholds for a probabilistic output. |
| 22 | Extension | Specify plans to identify and analyze performance errors; if none are planned, justify that absence. |
| 29 | Extension | State whether and how the intervention and/or code can be accessed, with licensing and access or reuse restrictions. |

### Three distinctions that determine what is being tested

**Participant eligibility versus data eligibility.** A person may meet the clinical eligibility criteria while their scan is unusable for the AI. Item 10 (ii) concerns input eligibility before randomization. When inputs are obtained after randomization, the explanation explicitly treats any exclusion as an exclusion from analysis, rather than enrollment, referring to core SPIRIT item 20c. So not every unusable input is a pre-enrollment screening failure (p. 1358; Fig. 1, p. 1359).

**Missing AI inputs versus missing trial outcomes.** Input data are what the AI needs to operate. Supplementary Table 2 distinguishes missing data entering the algorithm from trial outcomes not collected. Item 11a (iii) addresses the former, including minimum usable quality and what happens to care if that standard is not met; the paper does not supply a universal imputation procedure or authorize ignoring core outcome-analysis requirements (p. 1358; supplement PDF p. 6).

**Model output versus clinical action.** A probability is not yet a management decision. The protocol should explain how the AI system's outputs are used to contribute to decision-making or other elements of clinical practice, including adequate description of downstream interventions that can affect outcomes. The paper's illustrative skin-cancer example adds how a percentage-likelihood output should be interpreted and acted upon, specifying the intended pathway and the threshold for entering it (excision if the diagnosis is positive and the probability is **>80%**); this is an example, not a universal recommendation for AI-guided decisions (p. 1359).

## Results

### Outputs of the development process

These are guideline-development counts and decisions, not model benchmark results or clinical effect estimates.

| Stage or output | Source-reported result | Locator |
|---|---|---|
| Registry search on 13 May 2019 | 316 registered trials; 62 completed; 7 had published results | p. 1352 |
| Available reporting examples | Two studies referred to CONSORT; one provided an unpublished protocol | p. 1352 |
| Initial joint candidate set | 29 items: 26 shared, 3 CONSORT-AI only | p. 1352 |
| First Delphi round | 103 responses | p. 1352 |
| Second Delphi round | 91 responses, reported as 88% of first-round participants | p. 1352 |
| New proposals from Delphi participants | 12 items | p. 1352 |
| Consensus participants and pilot | 31 at the meeting; 34 in the pilot | pp. 1352–1353 |
| Final SPIRIT-AI checklist | 15 items: 12 extensions and 3 elaborations | p. 1353; Table 1 |

All final items passed the meeting's **80%** inclusion threshold. Items **6a (i), 11a (v) and 22** are the final item identifiers that the narrative on p. 1353 attributes to merging pairs of items. Item **11a (iii)** initially received **73%** inclusion, then **97%** after discussion and rewording. Supplementary Table 2 (PDF p. 6) reproduces the **73%/27%** initial and **97%/3%** repeat SPIRIT-AI votes. The adjacent CONSORT-AI column starts at **77%**, so that value must not be substituted for SPIRIT-AI's **73%**.

**Mapping limitation.** The narrative's item numbers for the merges are reported above as printed. Supplementary Table 2 also marks a merged human-interaction/expertise pair that maps to **11a (iv)**, whereas the narrative names **11a (v)**. This page does not invent a reconciled item-by-item merge history; the final checklist table and explanations establish the content to report.

### What the supplement adds

- **Who contributed (Supplementary Table 1, PDF p. 4).** The table describes **n=103** Delphi and **n=31** consensus participants. Examples, retaining the table's printed count/percentage notation, are healthcare professionals **25(24)** versus **5(16)**, methodologists/statisticians **20(19)** versus **5(16)**, journal editors **10(9)** versus **6(19)**, and patient advocates **5(4)** versus **3(9)**. Participants could select multiple expertise and experience categories; these rows are not a mutually exclusive partition and percentages are not recomputed here.
- **Why proposals were retained, merged or excluded (Supplementary Table 2, PDF pp. 5–8).** This is a joint SPIRIT-AI/CONSORT-AI decision record with Delphi medians/IQRs, separate include/exclude votes, reasons, discussion and final mappings. Subgroup analysis and sample-size topics could be covered by core items rather than a new AI extension. Several other topics were judged beyond scope; that outcome is not evidence that they are unimportant.
- **Protocol-specific prior evidence.** The prior-validation proposal received **90%** SPIRIT-AI inclusion but **77%** CONSORT-AI inclusion; it became SPIRIT-AI **6a (ii)**, with the table's shared reasons-for-exclusion column noting that, for CONSORT, it was not unique to AI interventions (supplement PDF p. 5). That distinction is separate from the missing-input re-vote.
- **Access rather than compulsory openness.** The code-availability discussion leads to item **29**, which asks whether and how access is possible and under what restrictions. It does not convert the checklist into an unconditional obligation to release source code (supplement PDF p. 7; p. 1360).
- **Participant acknowledgements.** The Supplementary Note lists Delphi and pilot contributors and affiliations. It adds attribution detail, not a separate outcome evaluation (supplement PDF pp. 9–12).

### Source presentation limits in the development figures

Supplementary Fig. 1 (PDF p. 2) shows **26** Delphi-supported candidates, **12** additional proposals and **38** considered by consensus. A subsequent box mentions **3** merged items and **1** split item while labeling the set **n=40**, followed by **15** included and **25** excluded. Its excluded branches are printed as **10** already covered, **10** beyond scope, **4** merged elsewhere and **1** not unique to AI. The figure does not give a candidate-level mapping that explains the transition from **38** to **40**. These displayed counts are retained without reconstructing or correcting that transition.

Supplementary Fig. 2 (PDF p. 3) places the **12** new proposals before the second Delphi round and labels that round **38** items. The narrative on p. 1352 says the new items were added for discussion at the consensus meeting. It also calls the meeting set **38** while noting that the **3** extra CONSORT-AI-only items were discussed. The page preserves the distinct presentations and does not infer a different SPIRIT-AI total, a timing reconciliation, or participant-level voting denominators from rounded percentages.

### Limits of the evidence

The authors describe the guidance as a minimum. At development, there were only **seven** published AI trials and **no published trial protocols**, so not all discussions could be grounded in real-world examples. This is consistent with the earlier mention of an **unpublished** protocol. The search did not include the older terms clinical decision support systems or expert systems, which the authors say were more commonly used in the 1990s for technologies that were underpinned by AI systems and share risks similar to those of recent examples; they consider it likely that such systems, if published today, would be indexed under 'artificial intelligence' or 'machine learning', but clinical decision support systems were not actively discussed during consensus. Initial candidate generation involved a relatively small expert group, although additional items from the wider Delphi group were taken forward and, the authors state, no new items were suggested during the consensus meeting or post-meeting evaluation (p. 1360).

The **2020** guideline did not include specific final recommendations for continuously learning/evolving systems, citing the field's early development and lack of tangible healthcare examples at that time. This is the authors' publication-time assessment, not a claim about present-day capabilities. They still state that incremental software changes, “whether continuous or iterative, intentional or unintentional”, could have serious consequences for safety performance after deployment, and that “It is therefore of vital importance that such changes are documented and identified by software version and that a robust post-deployment surveillance plan is in place” (p. 1360).

The authors also note that the item set reflects the applications current at the time: “Currently, most applications of AI/ML involve disease detection, diagnosis and triage, and this is likely to have influenced the nature and prioritization of items within SPIRIT-AI. As wider applications that utilize ‘AI as therapy’ emerge, it will be important to re-evaluate SPIRIT-AI in the light of such studies” (p. 1360). This is the authors' expectation that the checklist may need re-evaluation for therapeutic AI trials; it does not say the current items are invalid for them.

The supplied paper contains no new model training, accuracy benchmark, comparative patient-outcome estimate, confidence interval or p-value establishing benefit from checklist use. Its evidence supports the consensus recommendations and their development history, with the supplied full text and supplement defining that search scope.

## Figures

**[figure-extract-deferred]** Tracked raster extraction is deliberately deferred. No image is reproduced and no `figures_manifest` is asserted. The descriptions below distinguish the main figure's caption and in-figure labels from the supplement's visually read diagrams and tables; image-only supplement content is not claimed to come from its text extract.

Collective attribution: Cruz Rivera et al. (2020), *Guidelines for clinical trial protocols for interventions involving artificial intelligence: the SPIRIT-AI extension*, main Fig. 1 and Table 1; Supplementary Figs. 1–2 and Tables 1–2. [Publisher/DOI](https://doi.org/10.1038/s41591-020-1037-7), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Descriptions and the checklist summary are adapted in prose; source diagrams are not redrawn.

- **Main Fig. 1 (p. 1359; main PDF p. 9), viewed.** Its caption describes an adaptation of a CONSORT flow diagram for AI trials. In-figure labels separate participant eligibility from input-data eligibility before randomization, then show allocation, follow-up and analysis. Missing or inadequate inputs appear in the allocation/follow-up boxes. **Presentation caveat:** the input-data exclusion box repeats the participant-level criterion label, and the analysis boxes repeat follow-up/discontinuation language. The caption also labels SPIRIT 13 as a core CONSORT item, whereas Table 1 places item 13 in SPIRIT 2013. These are source presentation quirks, not instructions to reproduce those labels in a new protocol; the explanatory text on p. 1358 supplies the enrollment/analysis distinction.
- **Main Table 1 (pp. 1354–1357).** The full SPIRIT checklist with the 15 AI additions aligned to the core items and a blank page-number column for protocol authors. The additions are summarized in Method. General items on allocation, outcomes, analysis, harms, ethics and dissemination remain present.
- **Supplementary Fig. 1 (supplement PDF p. 2), viewed.** Inclusion/exclusion and extension/elaboration decision tree. The node counts and unexplained intermediate change are recorded under Results. Its footnote gives a Delphi median-score criterion of **≥4** and a meeting inclusion threshold of **≥80%**; these belong to different stages and are not interchangeable.
- **Supplementary Fig. 2 (supplement PDF p. 3), viewed.** Development flow from literature/expert work through two Delphi rounds, consensus, 15 final items and piloting. The timing discrepancy for additional proposals is preserved under Results.
- **Supplementary Table 1 (supplement PDF p. 4), viewed.** Participant expertise and experience, with multiple selections allowed. Selected counts are transcribed in Results without recalculating percentages.
- **Supplementary Table 2 (supplement PDF pp. 5–8), viewed completely.** The joint decision history. The two guideline columns are kept distinct when citing votes; final item mappings and explanatory discussion take priority over an invented reconstruction of the flowchart arithmetic.

## Key innovation

The extension makes the **operational definition of an AI intervention** reportable in advance: its specific version, data requirements, integration, users, output-to-action pathway and error plans. Separating participant-level eligibility, input-level eligibility and post-randomization handling helps readers see where exclusions or failures can enter the evaluation (pp. 1358–1360).

Its second contribution is the protocol/report pairing: SPIRIT-AI covers what is planned and CONSORT-AI covers trial reporting. The paper expects that SPIRIT-AI, “in conjunction with CONSORT-AI, should help to improve the quality of trials for AI interventions” (p. 1360). As this page's own caution, a prospective description does not substitute for observing clinical outcomes or establishing a favorable benefit–harm balance.

## Lineage

**Builds on.** No `lineage:` key; the ground is an owner ruling, read against the paper's own sentences quoted here. The paper presents SPIRIT-AI as an extension of the SPIRIT 2013 statement. It first notes that “The SPIRIT statement published in 2013 provides minimum guidance applicable for all clinical trial interventions but recognizes that certain interventions may require extension or elaboration of these items” (p. 1351, citing references 1–2), and then describes SPIRIT-AI as an initiative “to extend or elaborate on the existing SPIRIT 2013 statement where necessary, to develop consensus-based AI-specific protocol guidance” (p. 1352). “The SPIRIT-AI extension recommends that, in conjunction with existing SPIRIT 2013 items, 15 items (12 extensions and 3 elaborations) should be addressed for trial protocols of AI interventions”, and these items “should be routinely reported in addition to the core SPIRIT 2013 checklist items” (p. 1353). The Discussion restates that it “comprises of 15 items: 3 elaborations to the existing SPIRIT 2013 guidance in the context of AI trials, and 12 new extensions” (p. 1360; “comprises of” as printed). Table 1 asks readers to use the predecessor's companion document alongside it: “It is strongly recommended that this checklist be read in conjunction with the SPIRIT 2013 Explanation & Elaboration for important clarification on the items” (p. 1357, Table 1 footnote a). The paper runs no ablation. The predecessor guideline is described here and not entered as `lineage:` keys because on 2026-11-10 the owner ruled that this page, as a successor reporting guideline, withholds its predecessor guideline keys (`chan2013spirit` and `chan2013spiritexplanation`) and describes them only in this prose; `_meta/decisions/0024` § Applied case, 2026-11-10 records that ruling as an owner decision on the framing presented, not as a verdict established from these quotations.

The predecessor statement and its companion explanation and elaboration are the paper's references 1–2:

- An-Wen Chan et al. (2013), *SPIRIT 2013 statement: defining standard protocol items for clinical trials*, *Annals of Internal Medicine* **158, 200–207**. [PubMed](https://pubmed.ncbi.nlm.nih.gov/23295957/), [DOI](https://doi.org/10.7326/0003-4819-158-3-201302050-00583). This identifies the original statement, not a later republication.
- An-Wen Chan et al. (2013), *SPIRIT 2013 explanation and elaboration: guidance for protocols of clinical trials*, *BMJ* **346, e7586**. [PubMed](https://pubmed.ncbi.nlm.nih.gov/23303884/), [DOI](https://doi.org/10.1136/bmj.e7586). It supplies the companion clarification that Table 1 recommends reading with the checklist.

The relationship described is the succession of a reporting guideline, not an architectural ancestry claim about the AI models used in trials. The original papers' identities were checked against PubMed; their complete contents were not independently ingested here.

**Companion rather than ancestor.** CONSORT-AI was developed simultaneously. The paper does not establish a temporal claim that this SPIRIT-AI publication led to CONSORT-AI, or vice versa. The EQUATOR development framework was used to conduct the guideline project; use alone is not emitted as a separate lineage key.

**Led to.** No later descendant is established by this 2020 source. The authors anticipate the need to update SPIRIT-AI “as the technology, and newer applications for it, develop”, including re-evaluation as ‘AI as therapy’ studies emerge (p. 1360); no later publication is added as retrospectively inferred lineage.

## Connections

- [src-consort-ai-2020](src-consort-ai-2020.md) (companion-trial-report-guideline) — the paper's explicitly named parallel companion. This link is navigation; claims on this page are grounded in the SPIRIT-AI source and supplement, not in the linked page.
- clinical-trial-protocol (specifies-reporting-for) — planned rationale, procedures, analysis and ethical considerations; intentional forward reference.
- input-data-eligibility (distinguishes-from-participant-eligibility) — input suitability before randomization versus subsequent input handling and analysis exclusions; intentional forward reference.
- human-ai-interaction (requires-description-of) — input preparation, user expertise and the output-to-action pathway; intentional forward reference.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (contrasts-with) — wiki navigation link, not a claim that this 2020 paper cited the 2024 statement. The paper itself refers investigators reporting the development and validation of AI models' diagnostic and predictive properties to TRIPOD-ML and STARD-AI (p. 1360); no succession from TRIPOD-ML to TRIPOD+AI is asserted here.
- [src-decide-ai-2022](src-decide-ai-2022.md) (contrasts-with) — wiki navigation link; this paper does not name DECIDE-AI.

The three concept targets are intentionally uncreated. Crosslinks organize learning; scientific claims on this page are grounded in the SPIRIT-AI source and supplement rather than those targets.

## Common confusions

- **Protocol versus report.** SPIRIT-AI is a reporting guideline for clinical trial protocols; CONSORT-AI is its companion statement for trial reports. A plan to analyze errors and an observed error analysis are different disclosures.
- **Trial protocols versus model-development, prediction and diagnostic-accuracy studies.** SPIRIT-AI is reporting guidance for protocols of clinical trials evaluating interventions with an AI component. The paper states: “This extension is aimed particularly at investigators planning or conducting clinical trials; however, it may also serve as useful guidance for developers of AI interventions in earlier validation stages of an AI system. Investigators seeking to report studies developing and validating the diagnostic and predictive properties of AI models should refer to TRIPOD-ML (Transparent Reporting of a Multivariable Prediction Model for Individual Prognosis or Diagnosis–Machine Learning) and STARD-AI (Standards For Reporting Diagnostic Accuracy Studies–Artificial Intelligence), both of which are currently under development” (p. 1360; reference superscripts and line-break hyphenation omitted). The phrase “currently under development” is the paper's 2020 statement, not a claim about these guidelines' later availability. For later guideline maps, see [TRIPOD+AI](src-tripod-ai-2024.md) and [DECIDE-AI](src-decide-ai-2022.md); this page does not assert that TRIPOD-ML became TRIPOD+AI, and the paper does not name DECIDE-AI.
- **Reporting guidance versus mandated design.** The authors explicitly avoid prescribing the methodological approach. Reporting an item does not guarantee an unbiased or effective intervention.
- **Input eligibility versus participant eligibility.** A clinically eligible person can still lack data the AI can use. Timing matters: the paper distinguishes exclusion before enrollment/randomization from exclusion from analysis after randomization.
- **Input failure versus missing outcomes.** Poor-quality or unavailable AI inputs concern operation of the intervention. They do not automatically tell the investigator how to analyze missing trial outcomes.
- **Output versus decision.** A classification or probability should be connected to a stated clinical action pathway. Item 11a (vi) asks for that connection because, in the paper's words, “health outcomes may also critically depend on how humans interact with the AI intervention” (p. 1359).
- **A performance error versus a single accuracy score.** The paper's Box 1 glossary leaves it to the investigator to specify what counts as a performance error, preferably based on prior evidence; it can range from small decreases in accuracy (compared to expected accuracy) to erroneous predictions or, in certain cases, the inability to produce an output. Item 22 asks for error-analysis plans or a justification for having none.
- **Disclosure of access versus required open source.** Item 29 allows restrictions to be stated. It does not require unrestricted access in every case.
- **Extension versus elaboration.** An extension supplies additional AI-specific content inadequately covered by SPIRIT 2013; an elaboration adds AI considerations to an existing item. The final split is 12 versus 3. The paper also uses “the SPIRIT-AI extension” for the whole 15-item guideline, which contains both kinds of item. Neither kind is the predecessor's companion document, the SPIRIT 2013 Explanation & Elaboration, named in `## Lineage`.
- **Consensus percentages versus clinical effects.** Inclusion votes describe checklist development. They are not treatment effects, calibrated error risks or evidence of improved clinical outcomes.
- **Exclusion from this version versus permanent irrelevance.** Continuous adaptation was outside the final 2020 recommendations for stated maturity reasons. The paper still calls for version documentation, surveillance and later updates.

## Glossary terms

- **SPIRIT:** Standard Protocol Items: Recommendations for Interventional Trials.
- **SPIRIT-AI:** the AI extension for clinical trial protocols, used alongside SPIRIT 2013 and other relevant SPIRIT extensions. Box 1's entry under this label defines an additional checklist item for AI-specific content not adequately covered by SPIRIT 2013, which this page lists below as an extension item.
- **AI intervention:** a health intervention that relies on an AI/ML component to fulfill its purpose (Box 1).
- **Delphi study:** staged consultation used here to gather stakeholder judgments toward consensus.
- **Extension item:** new checklist content addressing AI-specific issues not adequately covered by the core guideline.
- **Elaboration item:** extra AI-specific considerations attached to an existing core item.
- **Input data:** the data presented to the AI so it can perform its intended function; not the same as all data collected in the trial.
- **Output data:** “The predicted outcome given by the AI intervention based on modeling of the input data” (Box 1). This “predicted outcome” is the model's output, not a health or clinical outcome, which Box 1 defines as “Measured variables in the trial that are used to assess the effects of an intervention”.
- **Operational environment:** the deployment setting and infrastructure required for the intervention to work.
- **Development environment:** the clinical and operational settings, including the physical setting, from which model-training data originate.
- **Human–AI interaction:** the way users interact with the AI to make the intervention function as intended.
- **Performance error:** an instance in which the AI intervention fails to perform as expected; the investigator specifies what counts, preferably based on prior evidence, and it can range from small decreases in accuracy (compared to expected accuracy) to erroneous predictions or, in certain cases, the inability to produce an output.
- **Fine-tuning:** model modification or additional training intended to improve performance (Box 1); if site-specific changes such as local fine-tuning are required as part of the implementation procedure, the protocol should describe that process (item 9, p. 1358). The vault's [fine-tuning](../concepts/fine-tuning.md) concept page uses the narrower sense of continuing to train already-learned weights.

## Quotes

- “The guidance does not aim to be prescriptive about the methodological approach to AI trials” (p. 1360, Discussion; line-break hyphenation normalized).

## Open Questions

- **Development-history ambiguity.** What candidate-level mapping explains Supplementary Fig. 1's 38-to-40 transition and the narrative/table difference in merge identifiers? The supplied source does not resolve them; the final 15-item checklist is retained without a reconstructed history.
- **Development-timing ambiguity.** Were the 12 additional proposals rated in Delphi round two as Supplementary Fig. 2 depicts, or only added for meeting discussion as the narrative states? A primary clarification would be needed to resolve this presentation difference.
- **Continuous adaptation.** What reporting items should address an AI intervention changing during evaluation? The authors defer this topic in the 2020 version and anticipate updates; this page does not infer later guidance.
- **Impact of reporting guidance.** Does use of SPIRIT-AI improve protocol completeness, study conduct or patient outcomes? Those effects are not evaluated in this guideline-development paper.
- **Trial-specific implementation.** Which data-quality thresholds, output-to-action rules and error analyses suit a particular intervention? The checklist asks investigators to specify them, and to justify the absence of any error-analysis plan, rather than supplying universal choices.

