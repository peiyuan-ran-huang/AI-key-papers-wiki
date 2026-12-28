---
title: "Guideline Machines"
type: source
tags: [LLM, guidelines, clinical-decision-support, evidence-synthesis, patient-safety, editorial]
created: 2026-10-04
last_updated: 2026-12-28
status: cross-verified
sources: [kohane2026guideline]
citation_key: kohane2026guideline
doi: "10.1056/AIe2600680"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
task: clinical-guideline-governance
venue: "NEJM AI 2026;3(7), Editorial; published 11 June 2026"
key_innovation: "Separate AI decision support aimed at dangerous omissions from AI-assisted evidence synopses that unbiased expert clinicians reshape into concise guidance, preserving clinical discretion rather than enforcing ever more recommendations."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-19
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Guideline Machines (2026)

## TL;DR

Isaac S. Kohane argues that faster production of guideline-like prose can amplify both useful evidence and conflicted or unsupported guidance. He proposes two distinct uses: **decision support that catches dangerous omissions**, and **current evidence synopses whose primary sources unbiased expert clinicians read before constructing concise guidance**. This editorial offers a clinical and governance argument, not a validated AI system or evidence that its proposal improves patient outcomes.

## 🎓 For the newcomer

- **Intuition.** A system that asks whether a dangerous possibility has been overlooked serves a different purpose from one that tells a clinician to follow a recommendation. More comprehensive guidance can become harder to use, especially when several diseases and patient constraints interact.
- **Prerequisites.** [Language models](../concepts/language-model.md), [prompting](../concepts/prompting.md) and the difference between generated language, evidence synthesis and clinical decision support. [DeepEvidence](src-deepevidence-2026.md) is a related example of evidence exploration, not a substitute for the primary-source and clinical-judgment requirements in this editorial.
- **Analogy — epidemiology, not an identity.** A quality-control checklist flagging a missing contraindication differs from an automatic protocol that mandates treatment. Likewise, a literature synopsis is an aid to reading evidence, not a replacement for interpreting applicability to a complex patient. This illustrates the author's division of tasks; it is not proof of a particular checklist's effectiveness.
- **Why it mattered.** The editorial redirects the question from how many recommendations AI can generate to whether it can reduce preventable harm while preserving space for clinical judgment. It makes the accountability and interest conflicts of guideline automation part of the design question itself.

## Background

The argument begins with a plausible motivation: many guidelines have gaps and have aged, and LLMs can speed up reading the literature and synthesizing evidence in a structured way. Kohane's example is Quicker, whose reported workflow resembles conventional guideline development, from splitting up the question, through finding, choosing and weighing studies, to a recommendation (article p. 1, reference 1).

He then presents the tension in conventional guidance. A useful guideline distills evidence and experience, identifies what should not be missed or what is dangerous, and leaves room for physiology, patient values and clinical judgment. Adding ever more detail can make guidance unwieldy, while single-disease assumptions can fail to accommodate interactions. The editorial's illustrative frail older patient with kidney disease, diabetes, anticoagulation, falls, transport limitations and an exhausted daughter is not a study participant or dataset (article pp. 1–2).

The author is **Isaac S. Kohane** as printed on the journal article. The interlibrary-loan cover's generic author field is not used as scientific authorship. The document explicitly says **EDITORIAL**; `architecture_family: other` and `paradigm: other` classify an argument spanning AI applications, not an unspecified new model.

## Method

**An editorial proposal rather than a tested method.** No new training procedure, patient cohort or randomized comparison is presented in the supplied two-page article. The recommendation has two parts (article p. 2):

1. **Treat omission-focused decision support as distinct from guidelines.** Prioritize missed diagnoses, overlooked contraindications, forgotten monitoring tests, dangerous drug interactions, unrecognized deterioration and failure to follow up critical results. The intended form is a warning about something dangerous to miss, rather than a command justified only by a guideline.
2. **Use AI for a current, bibliographically based synopsis.** Expert unbiased clinicians must read the primary sources and use them to modify or construct a concise, digestible summary of key messages. Brevity is meant to leave room for real-world clinical practice and avoid entrenching flawed published recommendations.

The proposal seeks a bias-free summary; the editorial does **not** demonstrate that bias can be removed, specify an operational neutrality test or supply a validated implementation for doing so.

### Failure modes and institutional interests

The author fears excess, not failure: that AI will turn out too much guideline-style text, or plausible advice on matters where no guidance deserves trust. Such text looks finished, carries citations and speaks the language of evidence-based medicine, so professional societies, vendors, regulators, payers and health systems can easily take its fluency for clinical legitimacy. The editorial also turns to secondary interests. With AI, a conflicted guideline can be written, kept up to date, personalized, monitored and enforced on a large scale. The editorial insists that the concern is not theoretical, since evidence-based medicine has proved open to capture before, by commercial sponsors and professional guilds as well as by payers, regulators and health systems (article p. 2).

The author's call for transparent, tested algorithms is a desired condition for trustworthy synthesis, not a statement that the proposed two-part system has passed such testing. His final question concerns avoiding preventable harm while preserving clinical discretionary space; it remains a normative and governance question in this article.

## Results

**No new empirical results in the supplied editorial.** The numerical development-time example is a cited result from another system, qualified by the author:

| Item | What the editorial actually reports | Scope |
|---|---|---|
| Quicker recommendation development | “between 20 and 40 minutes” | Article p. 1 says **limited testing suggested** this reduction; reference 1 is Li et al., *Streamlining evidence based clinical recommendations with large language models*, NPJ Digital Medicine (2025), DOI 10.1038/s41746-025-02273-y. |

This interval is neither a speed result for Kohane's own proposed system nor a measure of evidence quality, guideline validity or patient benefit. The cited study is not independently scientifically evaluated in this ingest.

The substantive output is the task division in Method and the warning that fluent, cited recommendations can amplify unsupported guidance or secondary interests. It does not establish superiority of AI over clinicians, effectiveness of omission alerts, freedom from bias, or safety of automated enforcement.

**Source and metadata scope.** The complete supplied PDF was read through the annotation-safe route: a library cover followed by the two journal article pages, including abstract, author affiliations, disclosures notice and references. The article itself supplies the title, sole author, Editorial label, publication date, journal issue and DOI. The publisher full-text request returned HTTP 403 and Crossref was unavailable through the web tool, so external DOI/publisher metadata verification and a complete online supplement inventory remain incomplete. The source router lists only the main PDF; no scientific supplement is referred to in the supplied article. The article points to online author disclosures, which were not read; no claim of disclosure-free authorship or complete external-file acquisition is made. No software was run.

The registry's earlier intake comment records a date disagreement: Crossref 25 June 2026 versus OpenAlex 11 June 2026. This page adopts the **Published: June 11, 2026** date printed on the journal article; the external records were not successfully rechecked here, so their discrepancy is not claimed resolved.

## Figures

No numbered figure or data table is identified in the complete supplied journal article. The cover is an acquisition record, not a scientific illustration. The single quoted development-time interval is transcribed in Results with its limitation and source locator; no figure manifest is created.

## Key innovation

The editorial distinguishes **safety-oriented reminders** from **guideline generation and enforcement**, then assigns human experts responsibility for reading primary evidence and producing concise summaries. Its useful contribution is the proposed clinical role and governance boundary, rather than a new model architecture or a demonstrated performance gain.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Source not named**

- Errors of omission as the weakness on which AI decision support should focus: called 'amply documented', without a reference.

## Connections

- [src-autonomous-ai-vs-physicians-2026](src-autonomous-ai-vs-physicians-2026.md) (contrasts-with) Autonomous AI and AI-aided physicians: The editorial asks how AI can help clinicians prevent harm while preserving their judgment. The other paper predicts that AI working alone will likely perform better on cognitive medical tasks than physicians working with or without AI.
- [language-model](../concepts/language-model.md) (applies) Language model: The editorial considers using large language models to read medical literature and draft clinical guidance. It warns that fluent output with citations can make unreliable advice look credible.
- [llm-assisted-evidence-synthesis](../concepts/llm-assisted-evidence-synthesis.md) (applies) LLM-assisted evidence synthesis: The editorial discusses how artificial intelligence should help to turn medical evidence into guidelines. It wants the focus to be on what has been left out, and it wants unbiased expert clinicians to read the original sources themselves.
- [src-amie-ddx-2025](src-amie-ddx-2025.md) (related) AMIE: Both touch on helping doctors not to overlook something. The editorial wants AI support to focus on such omissions, for example a missed diagnosis; in the AMIE study, doctors helped by the AI drew up more complete lists of possible diagnoses.
- [src-deepevidence-2026](src-deepevidence-2026.md) (related) DeepEvidence: Both are about AI that gathers and sums up medical evidence: DeepEvidence is a system built to do this, while the editorial says what such a summary may be used for and that expert clinicians must still read the original studies.

## Common confusions

- **Fluency versus legitimacy.** Good prose with citations is not enough to justify clinical guidance.
- **Synopsis versus guideline.** A current overview helps experts read evidence; it is not automatically an authoritative recommendation.
- **Omission alert versus mandatory treatment.** Raising an overlooked danger is different from enforcing an action because a guideline says so.
- **Comprehensive versus useful.** Incorporating every interaction may overwhelm guidance, while ignoring interactions may make it incomplete.
- **Desired neutrality versus verified absence of bias.** The author's bias-free goal is not a demonstrated property of an AI output or an expert process.
- **Development time versus clinical value.** The quoted minutes address recommendation production in a cited system's limited testing, not safety or patient outcomes.
- **Normative proposal versus trial.** The editorial's reasoning is not a prospective validation of its recommended workflow.

## Glossary terms

- **Clinical guideline:** a concise reference distilling evidence and experience for practice, as described here.
- **Clinical decision support:** assistance that can alert a clinician to overlooked risks or actions; distinguished here from guidelines.
- **Error of omission:** failure to consider or perform something important, such as recognizing deterioration or following up a result.
- **Evidence synopsis:** a current, bibliographically based summary used as input to expert source reading and interpretation.
- **Clinical discretionary space:** room for judgment informed by patient context, values and evidence.
- **Secondary interest:** an institutional or professional interest that may redirect guidance away from patient benefit.

## Quotes

- “mistake linguistic competence for clinical legitimacy” — article p. 2.
- “errors of omission” — article p. 2, first proposed use of AI decision support.

## Open Questions

- What evidence would establish that omission alerts reduce preventable harm without creating an excessive alert burden? The editorial proposes the role but does not test it.
- How should experts' conflicts, bias and primary-source appraisal be evaluated before a synopsis becomes guidance?
- How can AI summaries remain concise while accommodating disease interactions and individual patient constraints?
- Who should set limits on the institutional monitoring or enforcement of AI-derived recommendations?
- Can the DOI metadata, online disclosures and full supplement inventory be checked when publisher access is available?
