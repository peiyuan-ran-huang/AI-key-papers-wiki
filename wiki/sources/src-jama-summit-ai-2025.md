---
title: "AI, health, and health care today and tomorrow: the JAMA Summit report on artificial intelligence"
type: source
tags: [AI, evaluation, implementation, governance, health-bio]
created: 2026-11-07
last_updated: 2026-12-28
status: cross-verified
sources: [angus2025jamasummit]
audit_scope: facts-and-teaching
audited_on: 2026-12-09
audited_by: paper-audit-v0.22.1
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-09
citation_key: angus2025jamasummit
doi: 10.1001/jama.2025.18490
url: https://jamanetwork.com/journals/jama/fullarticle/2840175
year: 2025
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "Frames health AI as a continuously evaluated intervention embedded in care delivery, with coordinated changes to stakeholder participation, measurement, data infrastructure, and incentives."
lineage: []
task: health-ai-evaluation-and-implementation
venue: "JAMA 334(18):1650-1664"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# AI, health, and health care today and tomorrow: the JAMA Summit report on artificial intelligence (2025)

## TL;DR

Angus and colleagues report the JAMA Summit's discussion of how AI used by clinicians, consumers, and health care organizations should be developed, evaluated, regulated, and monitored. Their central concern is that adoption, technical performance, safety checks, and process compliance can all advance without establishing whether a deployed tool improves health outcomes. They propose coordinated work on stakeholder engagement, evaluation methods, representative data infrastructure, and incentives throughout a tool's life cycle. (Main pp. 1650, 1656-1659.)

## 🎓 For the newcomer

- **Intuition.** An accurate algorithm's effects depend heavily on the interface through which it is used, the training of its users, and the care setting. Evaluating the software alone leaves open what happens when people actually use it. The report treats the software together with its delivery package (the interface and user training) as the intervention, and the user's task and the setting as the context in which that intervention is assessed. (Main pp. 1650, 1653-1654.)
- **Prerequisites.** [Language models](../concepts/language-model.md) help explain one class of tools discussed here; causal inference concerns whether deploying a tool changes an outcome; implementation science concerns how an intervention works within care delivery. The latter two are forward glossary links, not additional evidentiary sources.
- **Analogy (epidemiology; not an identity).** Evaluating an AI alert resembles evaluating a screening programme rather than only the screening assay: who receives an alert, who responds, and what care follows help determine its health effects. This teaching analogy illustrates the report's software-plus-delivery-package argument; it is not a claim that all AI tools are screening programmes.
- **Why it mattered.** The report brings clinical, consumer, administrative, and hybrid AI into one health-effects agenda, making a direct connection between AI evaluation and health services research. It calls for practical causal evaluations during use, extending attention beyond technical validation and premarketing assessment. These are the authors' proposed priorities, not demonstrated effects of implementing the agenda. (Main pp. 1652-1657.)

## Background

**Article and scope.** This is a Special Communication reporting a multistakeholder summit, rather than an original model-development experiment or a new randomized evaluation. It was published online October 13, 2025, with the journal citation *JAMA*. 2025;334(18):1650-1664. The focus is newer AI used by clinicians, people with health or wellness concerns, and health care systems. The introductory Box distinguishes this scope from broader effects of AI in biomedical discovery, social conditions, and communication. (Main pp. 1650-1651.)

The authors argue that the usual sequence of development, evaluation, regulatory authorization, and monitored dissemination fits AI imperfectly: tools can be flexible, change over time, and have effects that cannot be fully understood before deployment. Evaluation responsibilities and commercial incentives also differ across developers, delivery organizations, payers, regulators, patients, and communities. (Main pp. 1654-1656.)

**Reading boundary.** This page uses the complete guarded text of the journal PDF, including article information and references, and the complete one-page Supplement. The Supplement contains nonauthor collaborator information, not an additional results dataset. The journal PDF's title, first author, year, and DOI agree with the registered identity. The studies cited by the report have not been independently rechecked here. Its descriptions of regulation, adoption, and initiatives are historical statements made in this 2025 report, not a current legal or market update.

## Method

### What the report does

The report synthesizes discussion of the state of health AI, challenges in evaluation, regulation and responsible use, potential solutions, and workforce, ethical and legal implications. It supplies a classification of tools and a strategic agenda. No original trained architecture, loss function, benchmark experiment, or pooled treatment-effect analysis is presented in the main article; `architecture_family: other` and `paradigm: other` classify this report's contribution, not every AI tool it discusses. (Main pp. 1650-1659.)

### The intervention includes its delivery package

For evaluation, the intervention comprises **AI software, the human-computer interface, and accompanying training**. Context includes the user's task and the setting, such as emergency department versus ward, local workflow, and competing activities. Both users and some tools may learn over time, so performance and user confidence can change together. A task-specific tool and a broadly capable generative or agentic tool present different difficulties in defining what was actually evaluated. (Main pp. 1653-1654.)

The report distinguishes three concentric layers of understanding how a tool works:

1. **Interpretability:** describing the mathematical model driving its decisions. Complex models may be difficult to interpret and the description may provide limited insight into clinical performance.
2. **Explainability:** examining output decisions across inputs or settings to characterize behaviour. Post hoc explanations need not cover every situation a tool may encounter.
3. **Prospective evaluation as an intervention:** studying actual use, including interface, training, and deployment context. Retrospective predictive accuracy does not establish how care decisions will change in practice.

These are the report's distinctions, not a universal glossary definition of interpretability versus explainability. (Main p. 1654.)

### Health outcomes and causal inference

The report distinguishes characterizing performance from estimating an intervention's causal effect on health. It discusses randomized clinical trials, including cluster and stepped wedge designs, platform trials and EHR-embedded trials, as well as randomized A/B testing of business tools. Its concern is that relying on RCTs **as currently conducted** across all plausible use cases is impractical; it does not reject randomization. (Main pp. 1654, 1657.)

Observational and quasiexperimental approaches are discussed as alternatives, with the qualifications that causal inference may require additional data and substantial statistical expertise. A single-group smartwatch cohort is used to illustrate characterization of tool performance, not proof that the tool improves health. Outcome collection can be expensive and slow; limiting studies to feasible settings or selected outcomes can compromise generalizability. (Main pp. 1654-1655.)

### Governance and implementation

In its US-focused regulatory discussion, the report describes jurisdiction that varies with a tool's function and intended use. Many AI tools discussed in the report are exempt from FDA regulation: the 21st Century Cures Act excludes software from the definition of a medical device if its function is to provide administrative support, general wellness support, some types of clinical decision support, or a number of EHR and data management functions. Even where the FDA has authority, clearance does not necessarily require demonstration of improved clinical outcomes. The article also discusses other agencies and state or professional initiatives; it does not establish that all tools are unregulated. The article's disclaimer states that its contents are not FDA guidance or legally enforceable requirements. (Main pp. 1655, 1660.)

Implementation requires infrastructure, user training, resources, and continuing assessment of whether a tool is beneficial locally and over time. Fairness and patient-centered use remain concerns. Safety or process monitoring alone leaves the separate question of clinical effectiveness unresolved. (Main pp. 1655-1657.)

## Results

**Evidence type.** The outputs here are a descriptive classification and proposed strategies, not new comparative effectiveness estimates. The qualitative tables below summarize selected content from the report's tables; they are not verbatim reproductions of every cell. Opportunities describe possible benefits, not benefits established for every tool.

### Tool categories and evaluation gaps

| Category | Who uses it and an example | Opportunities and gaps emphasized by the report |
|---|---|---|
| Clinical | Clinician-facing diagnostic or treatment support, such as retinopathy screening or EHR sepsis alerts | Potential improvements in access, diagnosis, guideline adherence, and personalization; published evaluations and regulatory activity are more developed, but adoption and trust vary. |
| Direct to consumer | A person with health or wellness concerns, using tools such as a mental-health chatbot or smartwatch algorithm | Potential disease management, prevention, and access benefits; limited evidence on health effects, safety and effectiveness concerns, limited oversight of health effects, and poor integration with care delivery. |
| Business operations | Health systems or professionals optimizing billing, supply chains, or scheduling | Potential efficiency and revenue gains; very limited evaluation of health effects and concern about consequences for patients. |
| Hybrid | Tools serving clinical and operational purposes, such as ambient documentation with notes, bills, and treatment plans | Potential reduction in administrative burden and support for care tasks or navigation; rapid adoption with very limited evaluation of health effects. |

Source: Angus et al. (2025), *AI, Health, and Health Care Today and Tomorrow*, Table 1, p. 1652; category discussion pp. 1651-1653. The categories concern use and purpose, not a ranking of model quality.

### Proposed strategic agenda

| Priority | Proposed actions and rationale |
|---|---|
| Engage stakeholders across the total product life cycle | Involve patients and clinicians in design; partner developers with health systems for deployment evaluations and safety mitigation; bring regulators, developers, and systems together for monitoring. Evaluation and responsibility should not be treated as isolated handoffs. |
| Develop measurement tools for evaluation and monitoring | Integrate and assess existing safety and compliance initiatives; develop faster, efficient, robust methods to evaluate health consequences during deployment. The report names randomized batched stepped wedge designs, nonrandomized interrupted time series, and business-operation A/B tests as examples. |
| Build representative data infrastructure and a learning environment | Create retrospective data resources, record tool deployment and workflows over time, support a nationally representative group of health systems, and eventually enable rapid prospective causal evaluations. The authors suggest a federated data approach may work best, while recognizing financial, contractual, and operational obstacles. |
| Align incentives | Combine market mechanisms and policy levers to support stakeholder participation, interoperability, evaluation capacity, and access in resource-poor settings. Revenue or operating-margin incentives may otherwise diverge from health benefit. |

Source: Angus et al. (2025), Table 2, p. 1656, and accompanying explanation pp. 1656-1658. These are recommendations; the article does not report a trial of this combined strategy.

### Workforce and unresolved implementation issues

The report discusses redistribution of tasks and skills, organizational redesign, foundational AI literacy, and clinicians' participation in continuous evaluation. Education and reorganization must include services for vulnerable populations; broader access also requires attention to risks in settings poorly equipped to detect harms. (Main p. 1658.)

Reducing administrative work is not assumed to solve burnout: the authors note that wellbeing has multiple causes, freed time may be replaced by more patient workload, and automating tasks can miss an opportunity to rethink their purpose. Data rights, privacy and ownership, oversight of deployment as research versus quality improvement, and allocation of liability remain additional issues discussed without a single settled solution. (Main pp. 1658-1659.)

## Figures


The classification and strategy summaries above were checked against guarded renders of Table 1 (main PDF page 3, journal p. 1652) and Table 2 (main PDF page 7, journal p. 1656). These are summaries of text tables, not extracted images or numerical outcome tables.

## Key innovation

The report's contribution is to connect the **whole deployed intervention** (the software with its delivery package, evaluated in its context of use) with an ecosystem capable of repeatedly generating evidence about its health effects. It applies this reasoning beyond clinician-facing products to consumer, administrative, and hybrid tools, and links evaluation methods to data capacity and incentives. This is a synthesis and strategic proposal, not a claim to invent causal inference, life-cycle management, or a new model architecture. (Main pp. 1652-1659.)

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

## Connections

- [clinical-ai-deployment-and-safety](../concepts/clinical-ai-deployment-and-safety.md) (applies) Clinical AI deployment and safety: The report discusses how artificial intelligence in health care should be evaluated, regulated and monitored. It calls for developers, regulators and health care systems to work together more closely in evaluating tools as they are put into use.
- [src-consort-ai-2020](src-consort-ai-2020.md) (cites) CONSORT-AI: The report names CONSORT-AI, a guideline for reporting clinical trials of interventions with an AI component, among the tools by which the quality of an evaluation of an AI tool could be judged.
- [src-decide-ai-2022](src-decide-ai-2022.md) (cites) DECIDE-AI: The report names DECIDE-AI, a guideline for what should be reported in early clinical studies of AI-based decision support systems, among the tools by which the quality of an evaluation of an AI tool could be judged.
- [src-spirit-ai-2020](src-spirit-ai-2020.md) (cites) SPIRIT-AI: The report names SPIRIT-AI among the tools by which the quality of an evaluation of an AI tool could be judged. SPIRIT-AI is a guideline for trial protocols, the documents that set out how a clinical trial will be conducted.
- [src-tripod-ai-2024](src-tripod-ai-2024.md) (cites) TRIPOD+AI: The report names TRIPOD+AI, a guideline for reporting studies that develop a prediction model or evaluate its performance, among the tools by which the quality of an evaluation of an AI tool could be judged.
- [src-fl-digital-health-2020](src-fl-digital-health-2020.md) (related) Federated learning in digital health: Both works describe collaboration that keeps data in place. The summit report suggests it for evaluating AI across health care systems, and the federated learning paper describes it for training algorithms.
- [src-medical-ai-safety-risks-2026](src-medical-ai-safety-risks-2026.md) (related) Safety risks in medical AI: The summit report calls for better tools to evaluate whether medical AI improves outcomes and to monitor its use. The safety paper proposes monitoring after deployment and highlights the difficulty of detecting delayed harms.

## Common confusions

- **Predictive accuracy versus clinical effectiveness.** Good retrospective performance does not establish that users make better decisions or that patients have better outcomes after deployment. (Main p. 1654.)
- **Safety or process compliance versus effectiveness.** Monitoring errors and compliance is useful, but does not by itself answer whether clinical outcomes improve across settings and over time. (Main p. 1657.)
- **Reporting guidance versus demonstrated implementation success.** Naming standards and certification efforts is not evidence that their practicality, sustainability, accessibility, or guarantees have been established. (Main p. 1657.)
- **Administrative tool versus clinically irrelevant tool.** Scheduling and authorization systems can affect access and care; an operational objective does not remove potential health consequences. (Main p. 1653.)
- **Federated data versus a trained federated model.** The authors propose collaboration with data remaining at health systems; this report does not present a federated training experiment. (Main p. 1657.)
- **A strategic recommendation versus a measured benefit.** The proposed agenda is an argument for a better evidence ecosystem, not a quantified demonstration that the agenda itself improves health. (Main pp. 1656-1659.)

## Glossary terms

- **AI tool:** the report's umbrella term for a tool, technology, device, or application containing the newer forms of AI within its stated scope. (Main p. 1651.)
- **Delivery package:** the human-computer interface and accompanying training through which the software is used. (Main p. 1654.)
- **Total product life cycle management:** continuous, collaborative involvement of relevant stakeholders from development through deployment. (Main pp. 1656-1657.)
- **Algorithmovigilance:** evaluation and monitoring of AI use, discussed by analogy with pharmacovigilance; the report stresses a gap in assessment of health effectiveness. (Main p. 1657.)
- **Learning health system:** a care setting with data and analytic capacity for ongoing learning; the report proposes a multicenter collaborative to support evaluation. (Main p. 1657.)
- **Automation bias:** favouring an automated suggestion while overlooking contradictory information. (Main p. 1651.)

## Quotes

> "the intervention is both the AI software and its delivery package"

Angus et al. (2025), main p. 1654, "Defining the Intervention and Context" (sentence continues after this excerpt).

## Open Questions

- How can health systems conduct rapid, affordable causal evaluations while a tool, its users, and its deployment context change? (Main pp. 1654, 1657.)
- Which proposed assurance and certification initiatives will prove practical, sustainable, accessible, and capable of establishing the guarantees they offer? (Main p. 1657.)
- How can a representative learning environment obtain timely data about tool use and workflows while resolving interoperability, proprietary-information, contractual, and resource constraints? (Main p. 1657.)
- Which incentives would align commercial adoption with health benefit and protect settings serving vulnerable populations? (Main pp. 1657-1658.)
- How should data rights, ethical oversight, and liability be allocated as AI becomes embedded in care? The report identifies competing positions and unsettled questions; this page does not resolve them. (Main pp. 1658-1659.)
