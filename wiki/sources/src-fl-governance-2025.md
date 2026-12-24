---
title: A scoping review of the governance of federated learning in healthcare
type: source
tags: [federated-learning, health-bio, data-governance, privacy, ethics, scoping-review]
created: 2026-10-07
last_updated: 2026-12-24
status: cross-verified
sources: [eden2025scoping]
citation_key: eden2025scoping
doi: 10.1038/s41746-025-01836-3
url: https://www.nature.com/articles/s41746-025-01836-3
year: 2025
category: health-bio
architecture_family: other
paradigm: other
key_innovation: 'A scoping-review framework that organises healthcare federated-learning governance into procedural, relational, and structural mechanisms while identifying where relevance and implementation still need study.'
lineage: [abraham2019governance]
task: healthcare-federated-learning-governance
venue: 'npj Digital Medicine 8, Article 427 (10 July 2025); Article, scoping review'
audit_scope: facts-and-teaching
audited_on: 2026-10-21
audited_by: paper-audit-v0.21.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-21 (mixed route: GPT ingest + Claude FIX-1): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-21-1304-src-fl-governance-2025.md
cross_model_verified_on: 2026-10-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A scoping review of the governance of federated learning in healthcare (2025)

## TL;DR

Keeping health records inside their home institutions reduces data-sharing difficulties, but does not remove the need to govern privacy, ethical use, collaboration, and accountability. Eden et al. synthesise 39 articles into 34 governance mechanisms: 12 procedural, 10 relational, and 12 structural. Only 7 included papers examine FL governance; the framework also draws on ML and federated data networks, so it is a set of mechanisms to investigate and consider, rather than evidence that every mechanism works in healthcare FL.

**Source and version.** Rebekah Eden et al.; journal version of record, DOI [10.1038/s41746-025-01836-3](https://doi.org/10.1038/s41746-025-01836-3). The [publisher record](https://www.nature.com/articles/s41746-025-01836-3) and [PubMed](https://pubmed.ncbi.nlm.nih.gov/40640574/) match the title, first author, DOI, publication date, and article number. The owner supplied the main PDF and Supplementary Information. The supplement contains the article profile, PRISMA-ScR checklist, and database-specific search strings.

**Reading boundary.** All 10 main-PDF pages, including references and end matter, and all 9 supplement pages were read through annotation-safe extracts. Safe renders of the two main figures, Tables 1–3, and selected supplement pages were viewed. Source counts and terminology discrepancies are retained below.

## 🎓 For the newcomer

- **Intuition.** An FL collaboration needs more than a way to combine local learning. It needs rules for acceptable data and model use, working relationships between participants, and people or bodies accountable for decisions. The paper groups these as procedural, relational, and structural mechanisms.
- **Prerequisites.** Background reading: [federated-learning](../concepts/federated-learning.md), data-governance, and differential-privacy. Distinguish local retention of records from protection against information leakage, and distinguish a governance principle from the arrangements used to put it into practice.
- **Analogy — explicitly an analogy.** Consider a collaboration across epidemiological cohorts. A shared protocol states how data may be used; training and communication help sites work together; custodians, stewards, and oversight bodies allocate responsibility. This illustrates the paper's three governance categories. It is an organisational analogy, not an identity between FL and meta-analysis or a claim about causal identification.
- **Why it mattered.** The review brings fragmented healthcare governance discussions into a common framework. It draws attention to the extra coordination and local capabilities needed when both data and learning remain distributed. Its practical contribution is a research and planning framework; it does not establish an effective deployment recipe.

## Background

The Introduction (pp. 1–2) describes health-data silos, privacy and security concerns, and barriers to secondary use. FL allows learning across data holders without pooling the underlying records. Nevertheless, the authors identify risks involving reidentification, bias, discrimination, stigmatisation, misuse, and attacks on models. Local data retention therefore does not itself settle governance.

The paper treats data governance as extending across collection, storage, sharing, analysis, model development, and use of outputs. Broad principles such as fairness, transparency, and accountability provide direction but give limited detail on how organisations should act. Distributed nodes add infrastructure and coordination requirements that may change how familiar ML governance mechanisms are enacted.

**Classification rationale.** `health-bio` follows the healthcare question. `architecture_family: other` and `paradigm: other` classify a governance synthesis spanning multiple learning techniques, rather than a new neural architecture or a particular training objective.

## Method

### Review question, search, and selection

The review asks which governance mechanisms can underpin FL in healthcare. The Scoping review methodology (pp. 7–8) follows the five stages attributed to Arksey and O'Malley: question, relevant studies, selection, charting, and synthesis/reporting. Supplementary Table 2 supplies the authors' PRISMA-ScR reporting checklist.

Three search arms (Table 4, p. 7) examine:

1. Governance of FL, including general settings.
2. Governance of FL/ML in healthcare.
3. Governance of federated data networks (FDN) in healthcare.

The second and third arms broaden the evidence because direct FL governance research is limited. In the paper's account, FDN keeps data at its site and permits queries through accessible metadata; FL additionally concerns learning. The related techniques inform candidate mechanisms, not interchangeable demonstrations of FL governance.

The methods report a search in **August 2023** identifying **672 articles**. The listed databases are PubMed, EBSCOhost (MEDLINE and PsycINFO), ScienceDirect, Emerald Insight, Scopus, PubsOnLine, IEEE Xplore Digital Library, and ACM Digital Library. Each arm uses the specific term `governance`, rather than an expanded set of neighbouring concepts. Supplementary Table 3 gives platform-specific queries; it additionally lists SpringerLink for arm 1, which is absent from the main methods' database list. This difference is not silently reconciled. The search date is not the 2025 publication date.

Table 5 (p. 8) includes English, peer-reviewed journal and conference papers that examined “the governance (or related concepts)” of FL in healthcare or general settings, or of ML or FDN in healthcare. It excludes descriptive or algorithm-evaluation papers that do not examine governance, robotics-focused work, broadly framed digital-technology work, papers that examined “specific contexts other than healthcare”, and the listed non-eligible publication types, including unreviewed preprints. Read together, the two columns admit general-setting FL governance work while excluding work on a specific non-health context. The eligibility wording “(or related concepts)” is broader than the search term `governance` described above.

Two coders, RE and IC, independently applied the criteria and held corroboration sessions until consensus. Backward and forward citation searching of relevant FL governance articles found **241** and **40** additional papers to consider, respectively; **2** were included. Figure 1 reports **37** inclusions from database searching and **2** from citation searching, yielding **39**.

### Charting and synthesis

The articles were manually analysed in **NVivo (version 14; QSR International)**. Charting recorded region, industry, technique, conceptual/empirical study type, and method (Stage 4). For deductive coding, the authors used the Conceptual Framework for Data Governance cited as reference 21 to organise procedural, relational, and structural themes (Table 6). Within each theme, RE and IC extracted verbatim codes and grouped them inductively by similarity.

Stage 5 reports **101 open codes**: procedural **38**, relational **27**, structural **36**. Constant comparisons produced **34 mechanisms**: procedural **12**, relational **10**, structural **12**. Further comparison grouped them into **11 subthemes**: procedural **4**, relational **4**, structural **3**. Excerpts were also labelled by the technique to which they referred, producing the FL/ML/FDN evidence columns in Tables 1–3. A coding rule book, corroboration sessions, and review of each other's coding supported consistency.

Supplementary Table 2 marks protocol/registration and the critical-appraisal items `N/A`. Its page references do not consistently correspond to the supplied journal PDF's pagination; locators on this wiki page use the supplied PDFs. No risk-of-bias score or registered-protocol identifier is inferred from the checklist.

## Results

### Evidence base and what its counts mean

Results (p. 2) reports **39 papers**, with governance of ML in **31**, FL in **7**, and FDN in **5**. These technique counts overlap because an article can examine more than one technique. Most papers are conceptual; **12** are described as empirical, and **half** of those present organisational case descriptions without actual data. Supplementary Table 1 distinguishes conceptual/empirical columns and defines a *quasi case study* as reporting FL/ML/FDN efforts without empirical data. Its notes also distinguish technical efficacy data from evidence about governance itself.

**Source-count qualification.** Figure 1's database-source box prints Scopus **342**, IEEE Xplore **19**, ACM Digital Library **60**, EBSCOhost **101**, and PubMed **112**. Those printed entries do not reconcile with the **672** identified in the methods and the diagram's subsequent removal/screening counts. The record does not provide a resolved per-database accounting. The wiki retains the stated total and the discrepancy rather than inventing missing records or changing a source number.

### Procedural mechanisms: rules and processes (Table 1)

The following preserves the source's grouping and mechanism names; the plain-language descriptions summarise the table and Results text.

| Subtheme | Mechanisms | Meaning in the review |
|---|---|---|
| Data privacy | Data deidentification; data provisioning and control; data security | Protect identities, regulate access, and secure data. |
| Formal guidelines and agreements | Contractual agreement; policy and procedures; standards | Agree permissible use and consistent data/operating practices across participants. |
| Initial model utility | Initial evaluation; model registration | Assess efficacy and impact before adoption, and record characteristics, data, and intended use. |
| Ongoing monitoring | Deterrence against misuse; monitoring and auditing; risk management; sustainability | Detect breaches and inappropriate use, manage development/use risks, and support the model's longevity. |

All procedural mechanisms appear in the included ML literature. **Initial evaluation, model registration, and deterrence against misuse** have no FL or FDN entries in Table 1. This means they were not investigated for those techniques in the included studies; it does not mean they are irrelevant or unnecessary.

FL-specific discussion highlights synchronising agreements across many parties, common preprocessing standards, and possible reidentification even when data remains local. It lists additional protections proposed in the reviewed literature, including synthetic data for initial training, encryption, differential privacy, access authentication, and limiting outputs. These are reported suggestions, not mechanisms empirically validated by this review. Withdrawal of a data owner's support may also hamper reproducibility and sustainability (pp. 2, 4).

### Relational mechanisms: interactions and capabilities (Table 2)

| Subtheme | Mechanisms | Meaning in the review |
|---|---|---|
| Capability | Capability development | Train stakeholders and consumers in digital, data, and algorithmic literacy. |
| Ethics | Ethical considerations; consent | Address ethical values and permission for secondary use. |
| Involvement | Consumer involvement; establishing trust; stakeholder communication; stakeholder engagement | Include consumers and other stakeholders, communicate, coordinate, and sustain trust. |
| Institutional support | Culture management; financial provisions; leadership | Support shared values, resources, and organisational commitment. |

The authors report these mechanisms across FL, ML, and FDN. Local data retention leaves questions about who uses data, for what purpose, and with what commercial benefits. The review discusses the difficulty of obtaining individual consent at scale and the possible role of custodian/gatekeeper consent when appropriate protections and a favourable benefit–risk balance apply. This is a report of the authors' ethical discussion, not a blanket exemption from consent or legal requirements.

For FL, collaboration requires an agreed vision and coordination across nodes, including negotiation of infrastructure costs. Stewards need training and documentation for local preprocessing and monitoring. Consumer participation and a social licence remain relevant; technical security does not substitute for public acceptance. The paper also identifies potential tensions between commercialisation and open science and uncertainty over financial incentives for data owners (p. 4).

### Structural mechanisms: bodies, roles, and accountability (Table 3)

| Subtheme | Mechanisms | Meaning in the review |
|---|---|---|
| Establishing oversight bodies | Advisory board; ethical board; notified body; publication review group; regulatory body | Allocate oversight, ethical review, conformity assessment, publication scrutiny, and regulatory responsibility. |
| Establishing roles | Data custodian; data steward; data owner; developers; project management team | Allocate responsibility for secure data, appropriate use, raw data, model development/monitoring, and project coordination. |
| Establishing and considering health consumers | Community jury; data subject | Provide structures for eliciting consumers' views and identify whose personal data is collected. |

The distinctions matter. A **custodian** keeps data secure and confidential; a **steward** oversees appropriate use. For FL, the discussion assigns stewards responsibilities for local analysis and for balancing benefits against privacy and misuse, potentially within the data-owner organisation or a trusted intermediary. A data owner and custodian can coincide, but the roles are not definitions of the same responsibility.

The review leaves open where FL ethical oversight should sit when analysis happens inside multiple owners' infrastructures. Consumer involvement is more than identifying people as data subjects. Figure 2 marks **advisory board, regulatory body, project management team, and community jury** as mechanisms not explicitly reported in the included FL papers. Their absence from that evidence is a research gap, not proof that FL deployments should omit them.

### Interpretation and limitations

Discussion (pp. 6–7) frames the synthesis as a first step towards an evidence base. Similar governance intentions may need different implementation in FL: coordination, consistent local preprocessing, and node-level capability become especially important. The paper calls for real-world studies of which mechanisms matter, how stakeholders enact them, and their outcomes.

The authors acknowledge that restricting searches to `governance` may miss related work. Other AI/distributed-network literatures could broaden the picture but reduce specificity to FL. The detail of the synthesis is constrained by high-level and largely conceptual included studies. National differences were not unpacked. Governance effectiveness was seldom evaluated directly; technical performance should not be treated as evidence that the governance arrangements worked. No single included paper examines all mechanisms, and this review does not supply a tested combination of them.

## Figures

**[figure-extract-deferred]** Standalone figure reproductions are deliberately deferred. Both figures were viewed through annotation-safe page renders; the descriptions below draw on those renders, captions, and in-figure labels, not captions alone. No figure image is reproduced or `figures_manifest` claimed. Source for both: Eden et al. (2025), *A scoping review of the governance of federated learning in healthcare*, Figs. 1–2.

- **Figure 1, printed/PDF p. 2 — screening and selection.** Separate database and citation-search pathways lead to the included studies. The database pathway shows **278** abstracts screened and **56** studies assessed for eligibility; the citation pathway shows **179** and **23**, respectively. Inclusions are **37** and **2**, total **39**. The source-count qualification in Results applies to the identification box; the diagram's labels are not silently corrected.
- **Figure 2, printed/PDF p. 6 — governance framework.** Procedural, relational, and structural columns connect to healthcare FL governance. Asterisks identify candidate mechanisms not explicitly reported in FL papers. The diagram says **Funding provisions**, whereas Table 2 says **Financial provisions**; the Results summary uses the Table 2 term, with this source difference disclosed. The figure's asterisks mark evidence gaps, not validated effectiveness.

## Key innovation

The review combines a deductive governance classification with inductive coding to consolidate mechanisms scattered across healthcare FL, ML, and FDN literature. Separating rules/processes, relationships/capabilities, and accountable bodies/roles makes the framework useful for identifying what a collaboration needs to investigate. Its distinctive contribution is this synthesis and research agenda, not a new FL optimiser or a demonstration of improved clinical outcomes.

## Lineage

**Grew out of**

- Abraham 2019, Data governance: a conceptual framework, structured review, and research agenda (`abraham2019governance`; method; no page here). For: a consolidated framework of the data governance mechanisms for federated learning in healthcare. Kept: The division of data governance into procedural, relational and structural mechanisms is kept. Changed: Within each of these themes, the paper derives the single mechanisms for federated learning in healthcare anew from the articles it reviewed. “For the deductive analysis, the Conceptual Framework for Data Governance \[21\] was used to capture the themes of procedural, relational, and structural mechanisms (Table 6). Within each theme, inductive coding was performed” (PDF p. 8)

## Connections

- [src-fl-digital-health-2020](src-fl-digital-health-2020.md) (reviews) Federated learning in digital health: This paper is one of those that the review covers. The review takes from it that federated learning still leaves a risk of identifying people, and that agreements are complex because many parties must coordinate any change.
- data-governance (applies) Data governance: Data governance is the lens of the review. It sorts all mechanisms that it finds into procedures, relations between those involved, and structures such as roles and responsibilities.
- [federated-learning](../concepts/federated-learning.md) (applies) Federated learning: Federated learning, in which a model is sent to the data owners for training and the data stay in place, is the subject of the review: it collects the mechanisms that can be used to govern it in healthcare.
- differential-privacy (related) Differential privacy: The review names differential privacy in a list of safeguards that studies suggest because people might still be identified although their data never leave the owner's systems.

## Common confusions

- **FL versus privacy guaranteed:** keeping data local leaves possible reidentification and malicious model use.
- **FL versus FDN:** the paper treats FL as a form of ML and a variant of FDN, which is why its second and third search arms draw on ML and FDN governance. Its illustrative contrast is that in an FDN, metadata is accessible for others to query rather than “learn”.
- **Governance principles versus mechanisms:** fairness and accountability are aims; procedures, relationships, and responsible bodies describe ways to act on them.
- **Mechanism mentioned versus mechanism effective:** appearance in a reviewed article is not a measured governance outcome.
- **Blank evidence cell versus irrelevant mechanism:** Tables 1–3 record what the included studies investigated, not everything needed in practice.
- **39 articles versus 39 FL studies:** the corpus combines overlapping FL/ML/FDN classifications; the FL count is 7.
- **Custodian versus steward:** security/confidentiality and oversight of appropriate use are distinct responsibilities.
- **Consent discussion versus universal permission:** the paper describes ethical considerations and possible arrangements; it supplies no jurisdiction-independent legal authorisation.
- **Scoping synthesis versus meta-analysis:** the results are a coded framework, not a pooled estimate of efficacy or a ranking of governance interventions.

## Glossary terms

- **Federated learning (FL):** learning over distributed local datasets while the underlying data remains within the owners' infrastructure.
- **Federated data network (FDN):** illustrated in the methods (“e.g.”) as a network in which data remains within the site and metadata is accessible for others to query rather than “learn”; the paper treats FL as a variant of FDN.
- **Procedural mechanism:** a rule, process, or agreement guiding appropriate data/model use.
- **Relational mechanism:** an arrangement shaping interaction, collaboration, shared values, or capability.
- **Structural mechanism:** an accountable body, role, or reporting arrangement.
- **Data custodian:** the entity keeping data secure and confidential.
- **Data steward:** the entity overseeing appropriate use; the FL discussion also assigns local-analysis responsibilities.
- **Health consumer:** the paper's term, used rather than *patient*, for anyone who has used, currently uses, or will use healthcare services, signalling a more active role in healthcare decisions. The paper separately notes that many studies refer to such people only as data subjects.
- **Social licence:** public/consumer acceptance of how health data is used, which the review says can be violated by uses at odds with consumers' interests.
- **Quasi case study:** Supplementary Table 1's term for reporting organisational FL/ML/FDN efforts without empirical data.

## Quotes

- “These governance challenges need to be addressed to realise the potential of FL whilst ensuring that it is appropriately used” — Discussion, printed/PDF p. 6, right column.

## Open Questions

- Which mechanisms are relevant to FL in practice, and how should they be tailored and enacted across nodes?
- What governance outcomes would distinguish an effective mechanism from a technically successful FL project?
- How should ethical oversight be allocated across model providers and data-owner institutions?
- What node-level training, coordination, and sustainable funding arrangements work in real deployments?
- How do mechanisms and governance complexities differ between countries?
- How does this synthesis compare with publicly available governance frameworks already used in practice?
- **Source reporting uncertainties:** what resolves the database-source counts in Fig. 1, the main/SI database-list difference, and the supplement checklist's pagination? These require source clarification, not inferred corrections.
