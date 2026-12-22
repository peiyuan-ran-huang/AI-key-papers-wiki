---
title: "A Classification of Safety Risks in Medical AI"
type: source
tags: [health-bio, medical, AI, safety, governance, surveillance, LLM]
created: 2026-10-05
last_updated: 2026-12-10
status: cross-verified
sources: [sheng2026safety]
citation_key: sheng2026safety
doi: "10.1056/AIp2600358"
year: 2026
category: health-bio
architecture_family: other
paradigm: other
key_innovation: "A deployment-specific S1–S4 clinical safety classification that links the detectability and timing of harm to clinician actions, oversight and surveillance."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-19
audited_by: paper-audit-v0.20.0
cross_model_verified_by: claude(claude-opus-5-5)
cross_model_verified_on: 2026-10-19
task: medical-ai-safety-governance
venue: "NEJM AI 3(9), Perspective"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an Anthropic Claude model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A Classification of Safety Risks in Medical AI (2026)

**Source and scope.** Bin Sheng, Jiaying Song, Nigam H. Shah, Jiamin Wu, Josip Car and Tien Yin Wong; Sheng and Song contributed equally. The publisher PDF prints **Published: August 17, 2026**, **Perspective**, and [DOI: 10.1056/AIp2600358](https://doi.org/10.1056/AIp2600358) on its first article page. The supplied file contains a library cover followed by article pp. 1–5, including Table 1 and the complete reference list. Locators below use the article pagination, excluding the cover. This is a proposed clinical-governance framework, rather than a new model architecture or training study; `architecture_family: other` and `paradigm: other` describe that contribution.

**Metadata limitation.** The supplied publisher text supports the title, byline, DOI, article type and printed publication date. Live publisher retrieval returned 403 and Crossref retrieval was unavailable during ingest. The earlier intake's external date disagreement is not claimed resolved. The article points to online author disclosures but names no scientific supplement; the complete online supplement/disclosure inventory remains unconfirmed.

**Local source.** Publisher PDF, SHA-256 `f0211599ad8005e3007e1f64747cdc5363700cd3a6b1e4c00617ad77252dcb2d`. This is the standard-name source used by the annotation-safe extraction route.

## TL;DR

Sheng et al. propose **S1–S4 safety levels for medical AI deployments**, distinguished by whether safety chiefly requires bounded testing, clinician review before action, follow-up outcome monitoring, or restrictions on autonomous action. The same AI system can move between levels when its workflow changes. They emphasize that delayed harm requires outcome linkage and continuing governance, rather than a one-time report of model accuracy.

## 🎓 For the newcomer

- **Intuition.** A correct-looking recommendation is only one part of safe care. Ask who reviews it, what happens next, whether an error can be detected in time, and whether the consequences can be reversed. The proposed label tells the clinical team what safeguards that particular deployment needs.
- **Prerequisites.** [Language model](../concepts/language-model.md) provides background for the image–language example. Clinical AI risk classification and Postdeployment surveillance are forward references for the distinction between testing a bounded task and monitoring harm after real-world use; neither concept page exists at this ingest.
- **Analogy — explicitly an analogy.** Think of the distinction between checking a treatment's immediate delivery and following its adverse outcomes after use. A successful encounter does not settle later safety; linked follow-up can reveal consequences that were invisible initially. The paper itself draws an AI analogy with postapproval safety evaluation. This does not make an AI system a drug, or establish identical approval requirements.
- **Why it mattered.** The proposed framework makes the **timing of harm and the care workflow** explicit in risk governance. It separates clinician review at the encounter from the further duty to verify referral completion and later outcomes. Its effectiveness as a classification system is not empirically established in this Perspective.

## Background

The authors describe hallucination, bias and algorithmic failure as medical-AI safety concerns that may escape detection at deployment. A plausible but incorrect summary can change downstream decisions, delay reevaluation, or cause under- or overtreatment; the resulting harm may appear months, years or decades later (pp. 1–2).

Their argument is that validation gives bounded reassurance for tested circumstances, not an absolute guarantee over a patient's changing natural history and care settings. Absence of observed harm does not establish that harm is impossible. They use a decidability-based R1–R3 framing as a **heuristic for clinical governance**, then translate it into clinical S levels (p. 2). This page does not turn that heuristic into a mathematical proof of an individual deployment's safety or unsafety.

## Method

### From R risks to S deployment levels

The paper describes **R1** as safety decidable within a specified scope; **R2** as risks for which an operational counterexample can reveal unsafety while proving safety once and for all in an open environment is unrealistic; and **R3** as serious harms or red lines for which discovering unsafety cannot be guaranteed, particularly when harm is delayed (p. 2).

S1 broadly corresponds to R1-like bounded verification. S2 and S3 are distinct clinical forms of R2-like governance: review **before action** versus safety nets that depend on **subsequent follow-up**. S4 reflects R3-like red-line concern. The clinical mapping considers verifiability, error detectability, harm reversibility and scale amplification (pp. 2–3).

### Multiwindow surveillance

The authors recommend combining three monitoring windows, tailored to the use case (p. 3):

1. **Days to weeks:** incident reporting, near-miss review and targeted audits of high-stakes outputs.
2. **Subsequent months:** scheduled checkpoints to confirm outcomes and document adverse events, for example at **30, 90, and 365 days**.
3. **Beyond 12 months:** registry- or claims-linked follow-up and postimplementation studies **when warranted**.

Product features such as structured checkpoint prompts or feedback requests can strengthen the learning signal. They cannot replace independent oversight that provides outcome linkage, adjudication, and authority to pause or restrict use when risk exceeds the intended boundary, especially for S3 and S4 (p. 3).

### Assignment, reassessment and responsibility

A vendor may propose an initial S level and provide evidence about intended use, oversight, logs, monitoring and updates. The deploying health system should make or confirm the accountable assignment **before local go-live**, through local AI governance with clinical-service and safety/risk-management input (p. 4).

Reassessment should follow pilot use, scheduled checkpoints and predefined triggers: a new population or setting; weaker mandatory review; automation of referral, order or discharge decisions; material data or performance drift; incomplete follow-up or outcome linkage; clustered near misses/adverse events; or an update changing intended use or behavior. The clinical owner and governance committee should have authority to narrow, pause, roll back, reclassify or prohibit use (p. 4).

The authors position S1–S4 as **additional and complementary** to existing regulatory and life-cycle risk frameworks, emphasizing the temporal element in risk. Their interface labels and proportional surveillance requirements are recommendations in this paper, not a statement that this classification is already a binding standard (pp. 3–4).

## Results

### Table 1: the proposed classification

The following is a **paraphrased summary** of Table 1, not a verbatim transcription of every cell. The original table was inspected in the annotation-safe render (article p. 2; PDF p. 3).

| Level | Risk property and distinguishing feature | Examples in the paper | Required action and main safeguards |
|---|---|---|---|
| S1 | R1-like: bounded, testable task; failures can be specified and tested; errors usually detectable promptly. | Image/input quality assessment; ECG artifact detection; structured clinical-data extraction; rule-based checks with auditable inputs. | Stay within scope, verify input quality, follow the standard workflow and report malfunctions. Predeployment verification/external validation, routine QA and periodic audit. |
| S2 | R2-like: open-world, governable behavior; finite testing is incomplete and errors depend on workflow and interaction. | Radiology/pathology report drafts with mandatory sign-off; clinician-reviewed medication reconciliation, drug–drug interaction assistance, triage or care navigation. | Review before acting, document rationale, confirm high-stakes outputs with standard tests and retain override/appeal. Mandatory review, logging/drift monitoring and local stop rules. |
| S3 | R2-like: delayed harm, governable through follow-up; encounter-time error detection may miss consequences of delayed diagnosis, missed follow-up or long-term management. | Tools affecting referral urgency, diagnostic timing, surveillance intervals or follow-up priority, including diabetic retinopathy referrals and pulmonary-nodule/cancer follow-up. | Do not rely on encounter-time review alone. Verify referral/adherence and link later outcomes to the AI result. Restricted rollout, **30-/90-/365-day** and longer surveillance when needed, with predefined rollback/narrowing triggers. |
| S4 | R3-like: red-line concern; prompt detection is unlikely, consequences may be severe or irreversible, and oversight is bypassed or nominal. | Autonomous denial/delay of specialist referral; autonomous high-risk treatment decisions; autonomous emergency-department triage/discharge; uncontrolled order entry without mandatory review. | Do not permit autonomous action; require specialist sign-off and deploy only under exceptional protocol/approval. Policy constraints or prohibition unless exceptionally approved, independent oversight, postdeployment study and reporting. |

### DeepDR-LLM: an illustration whose level depends on use

The cited DeepDR-LLM system integrates image-based deep learning and a large language model for primary diabetes care and diabetic retinopathy screening. This Perspective describes a prior prospective study in which primary-care physicians used its outputs to support their final recommendations. It reports improved diabetes self-management and higher **2-week** ophthalmology referral adherence among patients with referable retinopathy, but supplies no effect estimates or sample size for that study in its narrative (p. 3, reference 10). Those values are not inferred here.

- **S2:** clinicians review and edit management/referral advice and remain responsible for patient-facing recommendations.
- **Toward S3:** safety depends on whether referrals and management recommendations are actually followed and whether missed or delayed actions are detected.
- **Approaching S4, conditionally:** AI-generated reassurance or advice is used to deny referral, delay specialist review, or guide treatment without meaningful clinical oversight/context. The paper gives an example involving intravitreal treatment advice for diabetic retinopathy with concomitant severe glaucoma and possible irreversible blindness.

These are the authors' deployment scenarios, not evidence that the earlier clinician-led study observed an S4 deployment or that an S label is intrinsic to the model. The supplied Perspective contains a classification table and qualitative illustration; it reports no new benchmark, model-training experiment or validation of the classification itself.

## Figures


Source: Sheng et al. (2026), *A Classification of Safety Risks in Medical AI*, Table 1, article p. 2. No image is reproduced.

## Key innovation

The contribution is a **deployment-specific safety label with corresponding clinical duties**. Separating S2 from S3 makes outcome-linked follow-up a distinct obligation, while S4 identifies autonomous actions requiring restriction or exceptional safeguards. The level can change even when the underlying AI model does not, because oversight, workflow, patient population and follow-up availability change (pp. 3–4).

## Lineage

The authors “adapt the R1–R3 distinction from a decidability-based AI safety taxonomy” (p. 2; typographic hyphenation normalized). This sentence cites a bundle, references 6–9: Sipser, *Introduction to the Theory of Computation*; Li, *A Safety Risk Taxonomy of AI Systems Based on Decidability Theory*; Hopcroft, Motwani and Ullman, *Introduction to Automata Theory, Languages, and Computation*; and Rice, *Classes of Recursively Enumerable Sets and Their Decision Problems*.

The collective warrant is retained in prose. It does not separately predicate this paper's derivation on each referenced work, so `lineage: []` records no individual per-work claim from that bundle. Whether the R1–R3 terminology supplies a narrower named-artifact warrant should be examined in a later audit; this page does not silently assign the entire bundle to Li alone. These bibliographic titles are transcribed from this paper's reference list; the underlying works were not independently read during this ingest.

DeepDR-LLM is an illustrative clinical system, while the regulatory and governance documents are complementary frameworks discussed by the authors. They are not emitted as individual architectural ancestors. No later descendant is established by the supplied article.

## Connections

- [language-model](../concepts/language-model.md) (uses-as-background) — the language-model component of the DeepDR-LLM illustration; this classification is about clinical use, rather than a language-model training objective.
- clinical-ai-risk-classification (introduces-deployment-labels) — forward reference for the proposed S1–S4 classification.
- postdeployment-surveillance (motivates) — forward reference for outcome linkage, multiple monitoring windows and intervention authority.

The two forward references above are intentional, uncreated concept pages. These connections organize learning; they do not claim that the linked concept page grounds this page's scientific content.

## Common confusions

- **Accuracy versus patient safety.** The paper's central distinction is that model performance alone cannot establish protection from harm across a clinical workflow and later follow-up.
- **Model label versus deployment label.** S levels depend on intended use, oversight, population and follow-up; they are not fixed properties of the product.
- **S2 versus S3.** Review before acting and monitoring later outcomes are different safety obligations. An encounter can end uneventfully while follow-up-dependent harm remains undetected.
- **An increasing level versus a numeric harm probability.** The levels prescribe different evidence and safeguards. Table 1 gives no calibrated probability of harm for each level.
- **R1–R3 versus S1–S4.** The former supplies the paper's heuristic framing; S2 and S3 separate clinical forms of R2-like governance rather than creating a fourth R risk class.
- **S4 versus an unconditional ban on all AI.** The paper restricts specified high-risk autonomous actions, with exceptional safeguards/approval discussed; it does not classify every clinician-reviewed AI use as S4.
- **Illustration versus new clinical validation.** The DeepDR-LLM study is cited prior work. This Perspective does not establish the predictive validity or outcome benefit of the proposed S classification.

## Glossary terms

- **S level:** this paper's clinical safety label for a particular AI deployment, tied to evidence requirements and clinician actions.
- **Encounter-time review:** assessment of AI output before clinical action during the initial encounter; distinct here from linked subsequent follow-up.
- **Outcome linkage:** connecting subsequent outcomes back to the earlier AI result so delayed consequences can be detected and reviewed.
- **Postdeployment surveillance:** ongoing signal capture and outcome monitoring after clinical implementation, rather than a single performance report.
- **Stop rule:** a predefined governance condition for restricting or pausing use when risk exceeds the intended boundary.
- **Near-miss review:** one of the paper's recommended rapid-signal surveillance activities, paired with incident reporting and targeted audits.
- **Nominal oversight:** human oversight that is present in name but effectively bypassed, a feature of the paper's S4 red-line concern.

## Quotes

- “the S label is not a property of the AI model alone” (article p. 3; line-break hyphenation normalized).

## Open Questions

- **Validation gap:** How reproducibly can different local governance teams assign an S level, and does the classification improve safety? The supplied Perspective reports no evaluation of these properties.
- **Implementation gap:** Which outcomes, stop thresholds and linkage procedures should a particular deployment use? The authors prescribe tailored windows and governance, not one universal surveillance protocol.
- **Attribution gap:** How should delayed harm be adjudicated when several clinical decisions intervene between AI advice and outcome? The paper stresses linkage and independent oversight without specifying an identification estimator.
- **Lineage uncertainty:** Does the paper's R1–R3 sentence establish a per-work derivation from the named taxonomy beyond its bundled citation? The quoted warrant is retained for later examination.
- **Source completeness:** Can the publisher's online supplement/disclosure listing and canonical external metadata be checked once accessible? Only the supplied article and its full reference list were available for content ingest.
