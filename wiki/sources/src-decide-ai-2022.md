---
title: "Reporting guideline for the early stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI"
type: source
tags: [AI, reporting-guidelines, clinical-evaluation, human-factors, safety, health-bio]
created: 2026-11-06
last_updated: 2026-12-28
status: cross-verified
sources: [vasey2022decideai]
audit_scope: facts-and-teaching
audited_on: 2026-11-10
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-10
citation_key: vasey2022decideai
doi: 10.1136/bmj-2022-070904
url: https://www.bmj.com/content/377/bmj-2022-070904
year: 2022
category: health-bio
architecture_family: other
paradigm: other
task: early-live-clinical-AI-evaluation-reporting
venue: "BMJ 377:e070904"
key_innovation: "A stage-specific minimum reporting guideline for early live clinical AI decision support evaluation, integrating clinical utility, safety, human factors and preparation for larger trials."
lineage: [mcculloch2009ideal]
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# DECIDE-AI: reporting early live clinical AI evaluation (2022)

## TL;DR

DECIDE-AI specifies what to report when an AI decision support system is first evaluated at small scale in clinical practice, where supported decisions actually affect patient care. Its **27 reporting items comprise 17 AI-specific items, containing 28 subitems, and 10 generic items**. The emphasis is on the whole intervention: the system, its users and its clinical setting; adherence to the checklist alone “should not be interpreted as an indication of methodological quality” (main PDF pp. 1, 6–7).

## 🎓 For the newcomer

- **Intuition.** A model can perform well on stored cases yet be difficult to use, change clinicians' decisions in harmful ways, or fail when clinical data arrive differently. Early live evaluation asks how the system works with actual users and patients before a larger comparative trial. DECIDE-AI makes the information from that stage visible to readers (main PDF pp. 1–3).
- **Prerequisites.** Clinical decision support, Human factors and Dataset shift help here. The key distinctions are advice versus the final clinical decision, usability versus model accuracy, and stored-data testing versus use that affects care.
- **Analogy — explicitly an analogy.** Think of introducing a decision aid into a clinical service. Describing its predictive performance is like describing one component of a complex intervention; readers also need to know who used it, their training, where it entered the care pathway and what changed. This analogy illustrates the paper's complex-intervention framing; it does not establish treatment effectiveness or make AI evaluation identical to a drug trial (main PDF pp. 1–3, Fig. 1).
- **Why it mattered.** The authors identified a reporting gap between preclinical/offline validation and larger comparative evaluation. They supplied a stage-specific checklist for that intermediate, formative clinical work, across study designs and decision support modalities (main PDF pp. 3, 6–8).

## Background

The paper treats clinical AI decision support as a complex intervention. Its potential effectiveness depends on interactions between the algorithm, supporting software/hardware, users and implementation environment. Stand-alone algorithm performance therefore cannot settle the clinical value of the supported decisions (main PDF pp. 1–2; E&E item 12).

The authors relate early AI evaluation to complex-intervention development and the IDEAL approach to surgical innovation, whose stages 2a/2b refine the intervention, analyse operators' learning curves and explore patient and operator variability before large scale efficacy testing; by analogy with phase 1 and 2 drug trials, early AI evaluation should also emphasise validation of performance and safety before efficacy evaluation at scale. Figure 1 places DECIDE-AI at **early live clinical evaluation**, distinct from silent/shadow evaluation and later comparative prospective evaluation. These stage labels are the paper's working terms: the authors note that “no commonly agreed nomenclature or definition has so far been published for the stages of evaluation in this field”, and the E&E says the guideline “does not advocate any specific nomenclature” (main PDF p. 6; E&E item 1). Table 1 contrasts its stage-based scope with study-design-specific guidelines. Those comparisons describe the reporting-guideline landscape in **2022**, including initiatives then under development (main PDF pp. 2–3, 8).

**Bibliographic identity.** Baptiste Vasey and colleagues, on behalf of the DECIDE-AI expert group; published **18 May 2022**, *BMJ* **377:e070904**, [DOI: 10.1136/bmj-2022-070904](https://doi.org/10.1136/bmj-2022-070904). The article states that it was “simultaneously published in May 2022 by The BMJ and Nature Medicine” (main PDF p. 10); this page uses the BMJ version. The safe publisher PDF and [PubMed record](https://pubmed.ncbi.nlm.nih.gov/35584845/) agree on the title, first author, year and DOI. The contribution is a reporting guideline rather than a model architecture or learning algorithm; this is the basis for `architecture_family: other` and `paradigm: other`.

**Source coverage.** Read the complete main PDF, pp. 1–12, and the complete merged supplement, pp. 1–50, through annotation-safe extracts. Supplement locators below use the component's printed pagination where available:

| Component | Pages in merged supplement | Contents |
|---|---|---|
| Explanation and Elaboration (E&E) | 1–27 | Reporting-item rationales, guidance, interaction scenarios and references |
| Reporting item checklist | 28–29 | Downloadable checklist, printed pp. 1–2 |
| Supplementary materials | 30–43 | Figures 1–2, tables 1–3 and participant notes, printed pp. 1–14 |
| Expert group information | 44–50 | Consortium members and affiliations |

The last component is an attribution record, not an additional evaluation dataset. An entry in its affiliation list is not a count of unique participants.

## Method

### Scope and intended use

DECIDE-AI covers early, small-scale **live** evaluation of AI systems supporting human decisions. Here, live means that the decisions have a direct impact on patient care, unlike offline or shadow evaluation. The guideline does not prescribe one study design; an applicable study-design guideline can be used alongside it. Its four focal areas are clinical utility at small scale, safety, human factors, and preparation for larger summative trials (main PDF pp. 1, 3, 5–6).

The system comprises the algorithm and supporting software/hardware. Both **patients and users** can be study participants: user characteristics, recruitment, training and learning can affect intervention performance. Intended use at scale should be distinguished from the actual use and implementation conditions during the study (main PDF Box 2; E&E items 2a–b, 3a–c, 4a and 5a–b).

### Guideline development

An international, multistakeholder process combined an initial literature-informed item list, **two modified Delphi rounds**, a consensus meeting and qualitative evaluation. The surveys used a **1 to 9** importance scale. The reported rating bands were **1 to 3**, **4 to 6**, and **7 to 9**; the investigators analysed scores and comments and revised the candidate list between rounds. Inclusion at the consensus meeting required a prespecified **80%** of non-blank votes, excluding abstentions. The resulting lists and E&E were refined using feedback from experts independent of the Consensus Group (main PDF pp. 3–6).

The paper describes independent analysis by two reviewers with disagreements resolved by consensus. It also reports patient-representative participation in the Delphi process and Consensus Group (main PDF pp. 4, 6, 11). The output is expert-consensus reporting guidance, not an experiment showing that the checklist improves patient outcomes.

### What the checklist asks authors to report

The following is a **paraphrased navigation map**, not a replacement for the exact checklist or E&E. Arabic and Roman item numbers retain the source's two numbering systems (main PDF Table 2; supplementary checklist; E&E).

| AI-specific item | Reporting focus |
|---|---|
| 1 | Identify early clinical AI decision support evaluation and the problem addressed in the title. |
| 2a–b | Target condition/problem, standard practice, intended patients and users, planned care-pathway integration and intended impact. |
| 3a–c | Patient recruitment and criteria at patient/data levels; user recruitment; rationales for participant numbers; user familiarisation and training. |
| 4a–c | System version, algorithm type, training population and preclinical performance; input acquisition, entry, preprocessing and missing/low-quality data; outputs and their presentation. |
| 5a–b | Evaluation setting, actual workflow/care pathway, timing of support, decision process and final decision maker. |
| 6a–b | Definitions and detection of significant errors/malfunctions; identification, analysis and minimisation of safety risks or harm. |
| 7 | Human factors tools, methods or frameworks, use cases and users involved. |
| 8 | Specific methods used towards ethics-related goals, such as algorithmic fairness, and their rationale. |
| 9a–b | Patient baseline characteristics and input missingness; user baseline characteristics. |
| 10a–b | Exposure, frequency of use, adherence to intended implementation and changes in workflow or care pathway. |
| 11 | System/hardware modifications, their timing and rationale, and outcome changes after them. |
| 12 | Agreement with AI recommendations, reasons for varying from them, and changes of mind where applicable. |
| 13a–b | Significant algorithm, software/hardware and use errors: occurrence, apparent causes, correction and potential impact; safety risks and observed harm, including indirect harm. |
| 14a–b | Usability evaluation and user learning curves. |
| 15 | Whether findings support the intended clinical use. |
| 16 | Safety profile, errors, harm, implications for care and mitigation. |
| 17 | Whether and how data and relevant code are available. |

| Generic item | Reporting focus |
|---|---|
| I | Structured abstract. |
| II | Study objectives. |
| III | Protocol, registration and ethics approval references. |
| IV | Primary and secondary outcomes. |
| V | Statistical methods and prespecified additional/subgroup analyses, with rationale. |
| VI | Patient involvement in the research question, design and conduct. |
| VII | Prespecified outcomes, including comparison-group outcomes if applicable. |
| VIII | Outcome differences across prespecified subgroups. |
| IX | Study strengths and limitations. |
| X | Funding, funder/commercial roles and personal conflicts of interest. |

### Details that matter in applying the reporting guidance

- **Implementation is measurable.** The E&E distinguishes reach, dose and fidelity: who was exposed, how often the system was used, and whether use followed the intended implementation. Clinical workflow describes staff tasks; a care pathway describes what patients experience. The two can change differently (E&E items 10a–b).
- **Agreement needs context.** Item 12 applies only to systems whose outputs can be considered a recommendation (for example, a benign/malignant classification), or when a threshold for decision-making was attributed; decision support that provides tailored case information without a clear recommendation sits at the other end of the spectrum the E&E describes. Authors should report overall user agreement with the AI system and instances of, and reasons for, disagreement and users changing their mind; important information “may include” the initial user decision, the AI system recommendation, the final user decision and the reasons for variation. A clinician rejecting an incorrect recommendation may mitigate risk; rejecting a correct recommendation may miss an opportunity. The E&E's simplified scenarios qualify their outcome interpretations with an assumption linking the decision/action to the clinical outcome (E&E item 12 and E&E Table 1, pp. 14–15).
- **Safety extends beyond incorrect outputs.** Report algorithm errors, supporting software/hardware failures and use errors. Risks and direct or indirect harms can also result from intended, correct use. Describe how they were sought and mitigated, rather than treating absence of a reported malfunction as proof of safety (E&E items 6a–b, 13a–b and 16).
- **Usability is broader than satisfaction.** The guidance calls for context-appropriate methods and recognised standards/frameworks. User learning can be tracked through suitable performance proxies; those proxies and the evaluation method need explanation (E&E items 7 and 14a–b).
- **Iteration is conditional.** During formative evaluation, system changes can be acceptable if permitted by regulation, ethics approval and the protocol. Potentially influential changes should be versioned and reported with their timing, rationale and outcome consequences. Continuous learning, self-learning, long-term maintenance or updates, and auditing are outside the scope of the guideline as a whole (E&E item 11).
- **Analysis must reflect the study.** Prespecify key subgroups and distinguish exploratory analyses. If significance testing is reported, describe whether both patient and user variability were accounted for. Comparator groups can be useful but are optional at this stage; their appropriateness depends on the study objectives (main PDF p. 8; E&E items V, VII–VIII).
- **Availability is a disclosure requirement.** Item 17 asks whether and how study data and relevant code can be accessed, with reasons when they cannot be shared. It does not require unrestricted public release; here, data refers to data collected in the evaluation rather than the algorithm's training data (E&E item 17).

## Results

### Consensus process and final output

These are **guideline-development counts**, not a patient cohort, model benchmark or clinical treatment-effect estimate (main PDF pp. 1, 4; supplementary tables 1–2).

| Stage or output | Reported result |
|---|---|
| Expert participation across Delphi rounds | **151** participants, **18** countries, **20** stakeholder groups |
| First Delphi round | **123** completed questionnaires; **120** response sets analysed |
| Second Delphi round | **138** completed questionnaires; **136** response sets analysed |
| Consensus Group | **16** voting members |
| Qualitative evaluation | **16** experts, independent of the Consensus Group |
| Initial candidate list | **54** items |
| Revised candidate list | **53** items |
| Final guideline | **17** AI-specific reporting items (**28** subitems) and **10** generic reporting items |

The paper distinguishes completed questionnaires from analysed responses: exclusions involved suspected scale inversion or deadline issues in the first round, and lack of consideration for questions or a late response in the second. The numbers across stages overlap and must not be summed into a unique-expert total. Stakeholder affiliations also overlap because participants could select multiple groups (main PDF p. 4; supplementary table 1b).

The AI-specific/generic split is an organisation of the final reporting requirements. It is different from the intermediate Delphi-item numbering used in supplementary table 3 and supplementary figure 2. In particular, a vote labelled with an intermediate item number is not automatically a vote on the final checklist item carrying that number.

### Deliberate exclusions and limitations

The final checklist omitted dedicated interpretability and user-trust items. For both, the authors report that there was no accepted way to measure them (“no generally accepted way of quantifying or evaluating interpretability”; “no commonly accepted way to measure trust in the context of clinical AI”), and for interpretability they add that some experts argued “an output's clinical value may be independent of its interpretability”; they do **not** conclude that interpretability or trust is unimportant. The initial health-economic items were dropped during revision, and comparison groups remained optional rather than mandatory (main PDF pp. 4, 8; supplementary table 3).

The authors acknowledge potential anchoring and participant-selection bias, geographical skew towards Europe and especially the UK, unequal stakeholder representation, and few available early live clinical studies when guideline development began. Supplementary table 1a reports **79 (52%)** Delphi participants working in the UK; table 1b reports **68 (45%)** identifying as clinicians and **50 (33%)** as engineers/computer scientists, with overlapping affiliations. The effect of DECIDE-AI itself on reporting quality remained to be assessed after community use (main PDF pp. 8–9; supplementary tables 1a–b).

The checklist sets minimum reporting recommendations. It neither mandates that every listed evaluation has been performed nor certifies study quality. For example, when learning curves were not evaluated, the paper says to state that fact and the rationale. Supplementary material, protocols and repositories can carry necessary detail when one manuscript cannot accommodate it (main PDF pp. 6, 9).

## Figures

[figure-extract-deferred] Tracked raster extraction is deliberately deferred for these conceptual diagrams. Descriptions below use the source captions and the viewed annotation-safe page renders; no figure image is reproduced here and no `figures_manifest` is claimed.

Source for all figures described here: Vasey et al. (2022), *Reporting guideline for the early stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI*, main Fig. 1 and supplementary Figs. 1–2.

- **Main Figure 1, main PDF p. 2:** compares development pathways for drugs, AI in healthcare and surgical innovation. DECIDE-AI covers early live clinical evaluation; the diagram distinguishes stage-specific reporting from guidance tied to particular study designs. The pathways are a conceptual comparison, not a claim that stages are identical across fields.
- **Supplementary Figure 1, supplementary materials p. 2; merged PDF p. 31:** overview of item-list development through Delphi rounds, consensus and qualitative evaluation. It distinguishes Delphi items from thematically organised reporting items; a qualitative-stage merge yields the final AI-specific reporting list.
- **Supplementary Figure 2, supplementary materials p. 3; merged PDF p. 32:** item-by-item flow from the initial list to the final checklist. Arrows/markers distinguish carried-over, merged, split and dropped items; highlighted entries mark new items. The intermediate and final numbering schemes differ.

**Tables read:** main Table 1 maps the contemporary guideline landscape; main Table 2 and the separate checklist specify the reporting requirements. E&E Table 1 illustrates user/AI interaction scenarios. Supplementary tables 1–2 describe the Delphi/Consensus Group composition, and supplementary table 3 records votes and discussion. None is a model-accuracy comparison table.

## Key innovation

1. **Reporting by evaluation stage.** DECIDE-AI targets early live clinical development across possible study designs rather than prescribing a single design or claiming that preclinical accuracy establishes clinical benefit.
2. **The human–AI intervention as the reporting unit.** Patients, users, training, implementation, learning, version changes and safety sit alongside clinical outcomes, helping readers understand how supported decisions were produced and what a subsequent trial must address (main PDF pp. 1–3, 6–9; E&E).

## Lineage

**Grew out of**

- McCulloch, 2009, No surgical innovation without evaluation: the IDEAL recommendations (with Hirst, 2019, further development of the IDEAL Framework) (`mcculloch2009ideal`; idea; no page here). For: the DECIDE-AI reporting guideline (checklist with Explanation & Elaboration) for the early stage live clinical evaluation of AI-based decision support systems. Kept: The idea of giving recommendations for a particular stage of evaluation is kept, together with the names of the stages, developmental and exploratory. Changed: The paper moves this idea from the evaluation of new surgical procedures to the reporting of early clinical studies of decision support systems driven by AI. “the IDEAL framework offers readily implementable and stage specific recommendations for the evaluation of surgical innovations under development. IDEAL stages 2a/2b, for example, are described as development and exploratory stages” (PDF p. 2)

**Line of research**

- Literature recommended by the Steering Group that informed the initial item list: Sujan 2019, Nagendran 2020, Vollmer 2020, Bilbro 2021, Morley 2020, Xie 2020, Norgeot 2020 (MI-CLAIM); institutional documents beside them.
- Recognised development pathways for complex interventions that the stage specific approach echoes: Skivington 2021, McCulloch 2009, Hirst 2019, Sedrakyan 2016 (IDEAL-D); the IDEAL framework (McCulloch 2009) is also described on its own, for its stage specific recommendations.

**Source not named**

- The 17 AI specific items: they go back to an initial list drawn up from expert opinion, literature reviews, existing guidance and institutional documents, which was then revised in the Delphi and consensus process; no single earlier guideline is named as their source.

## Connections

- [src-consort-ai-2020](src-consort-ai-2020.md) (uses) CONSORT-AI: DECIDE-AI asks studies to report which patients and input data qualify, echoing CONSORT-AI’s recommendation on input data. CONSORT-AI covers reports of randomised trials, while DECIDE-AI covers early live evaluation.
- [src-spirit-ai-2020](src-spirit-ai-2020.md) (compares-with) SPIRIT-AI: DECIDE-AI sets itself beside SPIRIT-AI, which it describes as a guideline for the protocols of randomised trials of AI systems (SPIRIT-AI itself speaks of clinical trial protocols). DECIDE-AI is tied to a stage, the early live evaluation, and does not prescribe a study design.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (compares-with) TRIPOD+AI: The paper sets itself beside this guideline, which it calls TRIPOD-AI: that one is specific to a particular study design, while DECIDE-AI is focused on a stage of evaluation, the early clinical use of AI-based decision support systems.
- [clinical-ai-deployment-and-safety](../concepts/clinical-ai-deployment-and-safety.md) (applies) Clinical AI deployment and safety: The paper sets out what studies should report when an AI system is first tried in patient care on a small scale, a stage meant to check its clinical performance, its safety and how people work with it.
- human-factors (applies) Human factors: Human factors are one of the main subjects of DECIDE-AI: studies are asked to report which human factors methods and users they included, how usable the system was, and how users' performance changed as they learned to use it.
- [src-clinical-agent-benchmark-2026](src-clinical-agent-benchmark-2026.md) (related) Benchmark of agent systems for clinical decisions: The benchmark tests AI agents on clinical questions and assesses safety in controlled simulations. DECIDE-AI sets out what to report in early studies of AI decision support in live clinical care.
- [src-medical-ai-safety-risks-2026](src-medical-ai-safety-risks-2026.md) (related) Safety risks in medical AI: DECIDE-AI asks early clinical studies to report safety risks and harm. The other paper proposes a classification of such risks in four levels and discusses long-term monitoring.
- dataset-shift (related) Dataset shift: DECIDE-AI flags dataset shift when moving from model development to clinical evaluation, because changes in the data can affect how well a system works in patient care.
- [ai-reporting-guidelines](../comparisons/ai-reporting-guidelines.md) (treated-in) Reporting guidelines for medical-AI studies: Sets this work beside others on the same question.
- [src-jama-summit-ai-2025](src-jama-summit-ai-2025.md) (later-work) JAMA Summit report on artificial intelligence: A later paper that mentions this work.

## Common confusions

- **Live versus shadow evaluation:** using clinical data or running in a hospital is insufficient by itself. In DECIDE-AI's terminology, supported decisions must affect actual care (main PDF Box 2).
- **Reporting compliance versus quality:** completeness of reporting helps appraisal, but adherence to the guideline alone “should not be interpreted as an indication of methodological quality (which is the realm of methodological guidelines and risk of bias assessment tools)” (main PDF p. 6), and the checklist sets minimum scientific reporting standards that are not “a substitute for other regulatory reporting or approval requirements” (main PDF p. 8).
- **Decision support versus autonomy:** DECIDE-AI addresses AI-based decision support systems, focusing “on AI systems supporting, rather than replacing human intelligence” (main PDF p. 3). The authors note that most healthcare AI systems are designed “as clinical decision support systems, rather than autonomous agents” (main PDF p. 1), and their emphasis on human-in-the-loop decision making reflects the Steering Group's belief that AI will, “at least in the foreseeable future, augment rather than replace human intelligence in clinical settings” (main PDF p. 6). The paper does not address applying the guideline to autonomous systems.
- **Stage-specific versus study-design-specific AI reporting guidelines:** the paper contrasts DECIDE-AI, which “is focused on the evaluation stage and does not prescribe a fixed study design”, with TRIPOD-AI, STARD-AI, SPIRIT-AI and CONSORT-AI, which “are specific to particular study designs” (main PDF p. 3). Its Table 1, an “Overview of existing and upcoming” AI reporting guidelines, places TRIPOD-AI (prediction model evaluation) at preclinical development, STARD-AI (diagnostic accuracy studies) at preclinical development and offline validation, and SPIRIT-AI (randomised controlled trial protocols) and CONSORT-AI (randomised controlled trials, “large scale, summative evaluation”) at comparative prospective evaluation, against DECIDE-AI's early live clinical evaluation (“small scale, formative evaluation”). Depending on the chosen study design, authors may also complete a study-type-specific guideline “(eg, STROBE for cohort studies)” (main PDF pp. 3, 6).
- **User agreement versus benefit:** agreement can accompany either a correct or an incorrect recommendation. Disagreement can prevent harm or miss useful advice; decision changes alone do not settle clinical consequences (E&E item 12, Table 1).
- **Learning curves versus algorithm learning:** item 14b concerns users' performance as their experience increases. Continuous learning and self-learning, like long-term maintenance, updates and auditing, are outside the guideline's scope (E&E item 11) (main PDF Box 2; E&E items 11 and 14b).
- **Checklist coverage versus mandatory testing:** when an assessment was not performed, transparently reporting that fact and why can fulfil the relevant reporting item (main PDF p. 9).
- **A consensus omission versus irrelevance:** exclusion of trust or interpretability items reflects unresolved measurement and consensus issues at publication, not a dismissal of those topics (main PDF p. 8).

## Glossary terms

- **DECIDE-AI:** Developmental and Exploratory Clinical Investigations of DEcision support systems driven by Artificial Intelligence (main PDF p. 1).
- **AI system:** the algorithm together with supporting software and hardware, in the guideline's decision support context (main PDF Box 2).
- **Live evaluation:** actual clinical use in which decisions directly affect patient care (main PDF Box 2).
- **Formative evaluation:** monitoring and feedback intended to improve performance before final summative evaluation (E&E item 1).
- **Human factors:** interactions between people and other system elements, including usability and the conditions of use (main PDF Box 2; E&E item 7).
- **Learning curve:** evolution of user performance as experience/exposure increases (main PDF Box 2; E&E item 14b).
- **Implementation fidelity:** adherence to the intended implementation, distinct from exposure and frequency of use (E&E item 10a).
- **Intended use:** use for which the system is intended, as stated by its developers and serving as the basis for its regulatory classification, including the targeted medical condition, patient population, user population, use environment and mode of action; distinguish this from actual use during a study (main PDF Box 2; E&E items 2a–b).

## Quotes

> "users are a key study population"

— Main PDF p. 8, Discussion of users as participants. The surrounding paragraph explains why patient and user variability “should be considered when evaluating AI systems, and reported adequately”.

## Open Questions

- **Guideline impact:** does adoption improve the completeness and usefulness of reporting? The authors explicitly leave this for assessment after real-world use (main PDF p. 8).
- **Trust and interpretability:** how can these be operationalised well enough for future reporting items? The paper identifies measurement and consensus gaps (main PDF p. 8).
- **Applicability and updating:** how should the guideline change as clinical AI methods and evaluation stages develop? The paper anticipates refinement and acknowledges the limited early-study literature underlying its initial list (main PDF pp. 8–9).
- **Study-specific application:** which usability methods, learning-curve proxies and safety endpoints fit a particular decision aid and clinical service? The E&E makes these context dependent; this page does not supply a universal protocol (E&E items 6–7 and 14–16).

