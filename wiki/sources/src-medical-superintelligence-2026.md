---
title: "Medical superintelligence: foundations and aspirations"
type: source
tags: [AI, health-bio, medical-intelligence, clinical-reasoning, longitudinal-context, coordination, human-values, evaluation]
created: 2026-11-07
last_updated: 2026-12-10
status: cross-verified
sources: [liu2026medicalsuperintelligence]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest 33e6bb3c + Claude Step-6 FIX-1 and FIX-2): codex(gpt-6.2-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-12-09-0047-src-medical-superintelligence-2026-r3.md
cross_model_verified_on: 2026-12-09
citation_key: liu2026medicalsuperintelligence
doi: "10.1136/bmjdh-2026-000395"
url: "https://bmjdigitalhealth.bmj.com/content/2/1/e000395"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A discussion framework defines medical intelligence through six interdependent dimensions and their integration, framing medical superintelligence relative to the strongest contemporary human-led health systems across the full arc of care."
lineage: []
task: conceptual-framework-for-medical-intelligence-and-evaluation
venue: "BMJ Digital Health & AI 2(1):e000395, published 22 October 2026; Discussion article."
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Medical superintelligence: foundations and aspirations (2026)

## TL;DR
Liu and colleagues propose a framework for **medical intelligence** that combines medical knowledge, diagnosis and triage, treatment and action, longitudinal context, clinical coordination, and alignment with human values and agency. Their aspiration for **medical superintelligence** is to surpass the strongest contemporary human-led health systems through integrated medical reasoning across the full arc of care. This is a conceptual Discussion article: its framework and evaluation agenda do not demonstrate that a particular AI system has reached that aspiration (pp. 1–5).

## 🎓 For the newcomer

- **Intuition.** Getting a difficult diagnosis right is only part of good care. A system also needs to choose feasible treatments, remember how the patient changes, coordinate with others, and respect what the patient wants. The paper asks how those abilities work together, and how AI might strengthen the resulting system of care (pp. 1–4).
- **Prerequisites.** The [language-model concept](../concepts/language-model.md) supplies background for the medical AI literature discussed here. For concrete examples of narrower capabilities, see [differential diagnosis](src-amie-ddx-2025.md) and [longitudinal disease modelling](src-delphi-2m-2025.md), whose papers appear among this article's references. These examples help locate components of the framework; neither example is equated here with the whole aspiration.
- **Analogy (an analogy, not an identity).** Think of evaluating an entire chronic-disease care pathway rather than only a risk-prediction model. A good prediction still has to inform a treatment choice, survive follow-up and handovers, and fit the patient's priorities. This teaching analogy follows the paper's antihypertensive-treatment example and its distinction between intelligence and clinical excellence (pp. 1, 3); it is not a validated scoring method for the six dimensions.
- **Why it mattered.** The article contributes a way to frame progress beyond isolated medical examination or vignette scores. It shifts the discussion toward integrated capabilities, comparisons with strong health systems, and evidence of improved downstream outcomes; it offers a starting point for discussion rather than a completed assessment instrument (pp. 1–2, 5).

## Background

The authors define medical intelligence as the capacity to integrate knowledge, reasoning, longitudinal context, coordination and human values into an evolving understanding of health and illness, and translate that understanding into actions that improve health and well-being. Individual clinicians, teams, organisations, AI systems and human–AI collaborations can exercise this capacity. **Clinical excellence** concerns how effectively intelligence, resources and workflows are brought together to deliver the best possible care (p. 1).

The article argues that benchmarks of isolated tasks cannot by themselves establish AI's effects on the broader medical intelligence of healthcare delivery. Its proposed comparison is with the strongest contemporary human-led health systems, not merely a single clinician or an examination score. Capabilities should be assessed both in isolation and through their contribution when integrated into the wider system (pp. 1–2).

## Method

### A conceptual framework, rather than a model specification

The article proposes dimensions for developing, evaluating and integrating medical AI. Its main text is a conceptual discussion, without an implemented model, training protocol or empirical validation of the framework. Accordingly, `architecture_family: other` and `paradigm: other` describe this article's contribution; they do not classify every AI technology it discusses. The dimensions can be realised within individual systems or through coordinated contributions of clinicians, teams and AI (pp. 1–5).

### The six dimensions

1. **Medical knowledge and its application.** A medically intelligent system should access, evaluate and apply broad, current knowledge, linking biological mechanisms to observations and testable hypotheses. The authors envisage learned representations that may reveal unrecognised relationships, while requiring integration across comorbid conditions and modalities. They discuss drug effects and interactions, self-directed learning and epistemic humility. Knowledge from different populations and traditions should be evaluated by empirical standards appropriate to the claim; causal claims require corresponding evidence (p. 2).
2. **Diagnostic reasoning and triage.** Diagnosis involves maintaining and updating probabilities over possible diagnoses and weighing the expected value of further information against cost, resource use and patient burden. Triage concerns the next action and its urgency under incomplete information, including low-probability, high-consequence conditions. Diagnostic uncertainty should be represented, therapeutic action may be needed before it is resolved, and prior errors must be recognised and corrected as evidence accumulates (pp. 2–3).
3. **Therapeutic decision-making and action.** Treatment should adapt in a closed loop to the patient's evolving state and response. The antihypertensive example includes repeated blood pressure, adverse effects, laboratory findings, lifestyle and patient-reported outcomes. The authors generally regard well-conducted randomised trials and systematic reviews as the strongest evidence for treatment efficacy, while emphasising applicability to an individual, comparative harms and benefits, costs, availability and follow-up resources. They also discuss physical interventions requiring integrated perception and action, and treatment plans aligned with individual goals (p. 3).
4. **Longitudinal context.** Memory should preserve temporal relationships, distinguish durable facts from transient observations, and update the patient model with attribution to original sources. Context-sensitive retrieval and temporal abstraction should support prevention and the recognition of subtle changes. Record management must retain uncertainty and provenance, reconcile conflicts, protect privacy and prevent outdated or erroneous information from propagating (p. 3).
5. **Clinical coordination.** This dimension integrates expertise and action across people, systems and organisations, whereas longitudinal context integrates information across time. A system needs to recognise its limitations, seek complementary expertise and resources, decide who should act, transfer responsibility appropriately, and verify that agreed actions and follow-up occurred. Even superhuman reasoning would operate within a world of distributed information, resources, authority and human relationships (p. 4).
6. **Alignment with human values and agency.** Medical intelligence should account for patients' experiences, social relationships, preferences and trade-offs. Communication should be empathetic and clear, with calibrated trust and appropriate boundaries. The system should elicit values rather than impose them, support informed refusal, and make assumptions and value judgments explicit. Population-level choices also require transparency about the distribution of benefits, burdens and risks (p. 4).

### Integration and the proposed evaluation agenda

The dimensions interact: diagnostic information changes treatment options, treatment response changes diagnostic beliefs, longitudinal history changes the interpretation of current evidence, available specialist care changes feasible plans, and patient values change which outcomes matter. The authors also envisage collective learning from outcomes, errors and feedback across deployments; that is a proposed opportunity, not a measured result in this article (p. 4).

Evaluation should include realistic continuous patient trajectories, meaningful outcomes, comparison with leading expert teams and health systems, stress tests involving incomplete or misleading information, assessment across populations and settings, and prospective studies in real workflows. Expert consensus may be an imperfect reference when evaluating reasoning superior to the existing standard. The authors ultimately call for interventional evidence of improved downstream outcomes (pp. 1–2).

## Results

**The output is the six-dimension framework and its integration argument, not an empirical performance result.** Across the complete five-page article, the authors report no original cohort, model benchmark table, effect estimate or intervention outcome establishing medical superintelligence. The dimensions are proposed guideposts, not validated scales with assigned weights or thresholds (pp. 1–5).

The conclusion distinguishes **underlying intelligence**, **readiness for safe and effective deployment**, and **evidence that deployment improves care**. A capability may exist before legal, economic or institutional deployment is feasible; current deployment barriers also do not define the limits of intelligence. The authors suggest that frontier AI capabilities may enable workflows, roles and models of care that do not yet exist, that their implications may become clear only through experimentation, carefully evaluated deployment and longer-term co-evolution of healthcare practices and systems, and that realising the full benefits of AI technologies may require broader restructuring of healthcare. These possibilities remain qualified aspirations (p. 5).

**Source and interests.** This page uses the journal PDF, whose complete text and five annotation-safe page renders were inspected. No appendix, table, figure or separate supplementary-material instruction was identified within that PDF; publisher-side supplementary completeness has not been independently established. The article discloses Microsoft salary support for employed authors, no additional funding, and competing interests including Microsoft employment and other financial relationships (p. 5). These disclosures contextualise the perspective and do not themselves resolve its claims.

## Figures

The article has no figures.

## Key innovation

The central contribution is a **system-level framing of medical intelligence through interdependent capabilities**, with integration itself central to the aspiration. It separates performance on an individual task from the way capabilities combine across care, and separates frontier capabilities from deployment readiness and demonstrated benefit (pp. 1–5).

## Lineage

`lineage: []` records that no per-work derivation claim for this article's own framework was identified in the complete text (pp. 1–5). References supporting its motivation, examples and proposed evaluation agenda remain contextual citations rather than asserted methodological ancestors. In particular, citing diagnostic reasoning studies or longitudinal disease models does not establish that this framework extends any one of them. The article's scope is a proposed starting point for discussion; no downstream descendant is asserted here.

## Connections

- [provides background](../concepts/language-model.md) — the language-model concept helps orient a reader to part of the medical AI literature. This article's intelligence framework also encompasses people, teams and organisations.
- [discusses as diagnostic context](src-amie-ddx-2025.md) — the article cites the differential-diagnosis study in its diagnostic reasoning discussion (ref. 9); this is a contextual link, not a lineage edge or evidence that the full framework has been achieved.
- [discusses as longitudinal context](src-delphi-2m-2025.md) — the natural-history modelling paper appears in the discussion of longitudinal stewardship and prevention (ref. 11). A disease-trajectory model is a relevant component example, not interchangeable with the integrated capacity proposed here.

## Common confusions

- **Medical intelligence vs clinical excellence.** The former concerns capabilities; the latter concerns how well intelligence, resources and workflows are combined to deliver care (p. 1).
- **A superhuman task score vs medical superintelligence.** The aspiration concerns integrated reasoning relative to the strongest contemporary human-led health systems across care; isolated benchmarks cannot alone establish that broader contribution (pp. 1–2).
- **A diagnostic probability vs a triage decision.** Diagnosis updates beliefs about possible conditions; triage decides an appropriate next action and urgency, including the consequences of missing a rare dangerous condition (pp. 2–3).
- **Longitudinal context vs clinical coordination.** The former integrates information across time, the latter expertise and action across people and organisations (pp. 3–4).
- **Underlying capability vs deployment readiness vs clinical benefit.** These are distinct judgments. The authors explicitly ask for evidence that deployed AI improves care, and do not treat regulatory or institutional barriers as the definition of intelligence (p. 5).
- **Aspirational causal reasoning vs demonstrated causal discovery.** The article calls for mechanistic and causal reasoning and appropriate evidence for causal claims. Its discussion of learning relationships from data does not supply an empirical demonstration of causal identification (p. 2).

## Glossary terms

- **Medical intelligence:** capacity to integrate knowledge, reasoning, context, coordination and values into understanding and beneficial action (p. 1).
- **Medical superintelligence:** the authors' aspiration to surpass the strongest contemporary human-led health systems through integrated reasoning across the full arc of care (p. 1).
- **Epistemic humility:** representing the limits of medical knowledge and the system's own knowledge, and recognising when more information is needed (p. 2).
- **Value of information:** the expected usefulness of additional diagnostic information considered alongside its financial, resource and patient burdens (pp. 2–3).
- **Longitudinal memory:** retained and updated patient context with temporal relationships, uncertainty and source attribution (p. 3).
- **Patient agency:** the patient's role as principal agent in decisions about their health, including informed refusal (p. 4).
- **Integrative intelligence:** the continuous interaction of the dimensions as decisions in one change the requirements of others (p. 4).

## Quotes

> "Integration is not merely additive." — p. 4, Integrative intelligence.

> "Latent capabilities should be distinguished from evidence that deployment of AI improves care." — p. 5, Conclusion.

## Open Questions

- How should the dimensions and their integration be operationalised without reducing the aspiration to isolated task scores? The article offers guideposts and welcomes extensions, rather than a completed instrument (pp. 1–2, 5).
- What outcome-based comparisons could establish progress beyond leading health systems when expert consensus itself may be an imperfect reference? The authors call for prospective and interventional evaluation (pp. 1–2).
- How can longitudinal learning retain provenance, uncertainty and privacy while preventing errors from propagating across care or deployments? These requirements and the opportunity for collective learning are discussed, without an implemented solution (pp. 3–4).
- Which future changes to workflows, roles and healthcare structures will realise benefit while preserving human connection and compassion? The conclusion says that the implications of new capabilities may become clear only through experimentation, carefully evaluated deployment and longer-term co-evolution of healthcare practices and systems (p. 5).
