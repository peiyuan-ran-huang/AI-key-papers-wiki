---
title: The future of digital health with federated learning
type: source
tags: [federated-learning, health-bio, privacy, heterogeneity, data-governance, medical-imaging]
created: 2026-10-06
last_updated: 2026-12-24
status: cross-verified
sources: [rieke2020future]
citation_key: rieke2020future
doi: 10.1038/s41746-020-00323-1
arxiv_id: '2003.08119'
url: https://www.nature.com/articles/s41746-020-00323-1
year: 2020
category: health-bio
architecture_family: other
paradigm: other
key_innovation: 'A healthcare perspective that links collaborative model training with local data governance, while explaining the technical, privacy, and institutional conditions needed for federated learning.'
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-20 (mixed route: GPT ingest + Claude FIX-1): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-20-1830-src-fl-digital-health-2020.md
cross_model_verified_on: 2026-10-20
task: collaborative-healthcare-model-training
venue: 'npj Digital Medicine 3, Article 119 (14 September 2020); Perspective'
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# The future of digital health with federated learning (2020)

## TL;DR

Federated learning lets institutions train models collaboratively while patient data stays within the institutions that hold it. This perspective explains how that arrangement could support medical imaging, electronic health records, and drug discovery, and what hospitals, patients, researchers, and other stakeholders would need to make it work. Keeping records local does not eliminate information leakage, unequal data distributions, or the need for common protocols and accountable infrastructure.

**Source and version.** Nicola Rieke et al.; the source is the owner-supplied journal PDF, raw/papers/src-fl-digital-health-2020.pdf, DOI [10.1038/s41746-020-00323-1](https://doi.org/10.1038/s41746-020-00323-1). The publisher identifies it as a Perspective published on 14 September 2020; [PubMed](https://pubmed.ncbi.nlm.nih.gov/33015372/) independently matches its title, first author, DOI, and journal details. [arXiv:2003.08119](https://arxiv.org/abs/2003.08119) identifies a preprint of the same article; its text is not substituted for the journal PDF.

**Reading boundary.** All seven journal-PDF pages, including references and end matter, were read through the annotation-safe extract. Safe renders of pp. 2–4 were viewed for both figures, Eq. (1), and Algorithm 1. The PDF links a Reporting Summary; the owner explicitly excludes that separate material, which was not read or ingested. No appendix is present in the supplied main PDF.

## 🎓 For the newcomer

- **Intuition.** Send the model to hospitals instead of collecting their patients' records into one database. Each hospital trains locally and shares model information; the collaborators combine what was learned. This moves learning across data holders while retaining local control of the records.
- **Prerequisites.** [federated-learning](../concepts/federated-learning.md), stochastic-gradient-descent, distributed-optimization, and differential-privacy are suggested background reading. Understand a loss function, a parameter update, differing patient populations, and the distinction between retaining data locally and protecting information disclosed by a model.
- **Analogy — explicitly an analogy.** Imagine hospitals collaborating on a predictive model. Each contributes a local calculation rather than transferring individual records. For an epidemiologist, this resembles coordinating analyses across cohorts, but it is not an identity with meta-analysis: repeated updates to a shared model differ from pooling separately estimated effects. The analogy illustrates the institutional workflow; it supplies no causal-identification guarantee.
- **Why it mattered.** The article treats FL as a healthcare collaboration problem as well as a training method. It joins the prospect of learning from more diverse and rare cases to privacy, local resources, agreed formats, and control over access. Its examples and expectations belong to the 2020 source period.

## Background

Medical data is distributed across institutions. The Introduction and The reliance on data (pp. 1–2) explain that privacy restrictions and the cost and business value of curated data can impede central pooling, and that anonymising, controlling access to, and safely transferring healthcare data is "a non-trivial, and sometimes impossible task". It is "now well understood" that removing metadata such as patient name or date of birth is often not enough to preserve privacy. Genomic data and medical images can be as unique as a fingerprint, so unless the anonymisation process destroys the data's fidelity, patient reidentification or information leakage cannot be ruled out.

A small collection of curated datasets may poorly represent demographics, acquisition protocols, equipment, or rare conditions. FL offers a way to broaden training and validation without creating a central copy of every institution's records. This is a potential benefit, not a guarantee of an unbiased model or optimal performance at every site.

**Classification rationale.** `health-bio` follows the healthcare focus. `architecture_family: other` and `paradigm: other` mark a general collaborative-learning perspective spanning multiple tasks and model choices, rather than a newly proposed backbone or a single task-specific training paradigm.

## Method

### A shared objective with private local data

Federated learning definition (p. 4), Eq. (1), writes

```math
\min_{\phi}\mathcal{L}(X;\phi),\qquad
\mathcal{L}(X;\phi)=\sum_{k=1}^{K}w_k\mathcal{L}_k(X_k;\phi),\qquad w_k>0.
```

Here $`K`$ is the number of parties, $`X_k`$ is the private data residing at party $`k`$, $`\mathcal{L}_k`$ is its local loss, and $`w_k`$ its weight coefficient. The expression combines local losses into a global loss. Eq. (1) specifies positive weights but does not state a normalization condition.

Participants typically refine a consensus model through local optimisation, then share updates directly or through a parameter server. The paper warns that more local-training rounds make it less guaranteed that the overall procedure minimises Eq. (1). Participants may share only part of an update to reduce communication, improve privacy preservation, or support multitask learning with only some parameters learned collaboratively.

### Topology and compute plan are separate choices

Figures 1–2 (pp. 2–3) distinguish **communication topology** from the **trajectory of training and evaluation**. A hub-and-spoke server can aggregate models while records remain local. In peer-to-peer FL, sites exchange model information with connected peers and aggregate locally. Hierarchical federations can combine sub-federations. Compute plans include sequential/cyclic transfer, server aggregation, and peer-to-peer arrangements.

Centralised **aggregation** is thus compatible with FL; centralising the **patient data** is the different arrangement shown as a data lake. Geographical or legal constraints may shape the network and compute plan.

### Algorithm 1: an example with unresolved notation

Algorithm 1 (p. 4) illustrates hub-and-spoke FL with FedAvg aggregation, attributing the example and aggregation to prior work (references 16 and 9). It initialises $`W^{(0)}`$ and runs $`T`$ federated rounds. In round $`t`$, the server sends $`W^{(t-1)}`$ to each of the $`K`$ clients, which train in parallel. Step 6 calls the returned values model updates $`\Delta W_k^{(t-1)}`$ and the number of local training iterations $`N_k`$.

**Printed notation, visually confirmed.** Step 8 nevertheless prints

```math
W^{(t)}\leftarrow W^{(t-1)}+
\frac{1}{\sum_k N_k}\sum_k\bigl(N_k\cdot W_k^{(t-1)}\bigr).
```

The printed sum uses $`W_k^{(t-1)}`$, whereas Step 6 names $`\Delta W_k^{(t-1)}`$. Their relationship is not resolved by this pseudocode. The printed description of $`N_k`$ is **local training iterations**, not local sample count. These points are preserved rather than silently corrected. Use the example to understand communication, not as a verified implementation recipe; the intended update needs authoritative clarification.

### Technical conditions for healthcare FL

Challenges and considerations (pp. 4–5) stresses that FL does not itself solve data quality, bias, or standardisation. Careful study design, acquisition protocols, structured reporting, and methods for detecting bias and hidden stratification remain necessary.

| Consideration | What the article says | Consequence for a collaboration |
|---|---|---|
| Data heterogeneity | Modalities, acquisition, device brands, and demographics differ. Many FL strategies assume independently and identically distributed (IID) data. In general, strategies such as FedAvg are prone to fail under these conditions, in part defeating the purpose of collaborative learning; recent results, however, indicate that FL training is still feasible even when medical data is not uniformly distributed across institutions or includes a local bias. | Agree optimality before training: a global optimum may not be optimal for each site. Discussed directions include FedProx, partial data sharing, and domain adaptation. |
| Privacy versus performance | Added protection can affect model accuracy; future techniques or ancillary data may compromise a model previously considered low risk. | Choose protections with an explicit tradeoff; FL is not a complete privacy guarantee. |
| Trust and attacks | Enforceable agreements in trusted consortia can remove many malicious motivations. Non-trusted federations face corruption, disruption, and information extraction. | Depending on trust, consider authentication, encryption, differential privacy, traceability, execution integrity, model confidentiality, and adversarial defences. |
| Information leakage | Updates or gradients can expose private information. Observing model changes over time or an individual site's update, or manipulating training, can increase leakage risk. | Limiting update granularity, adding noise, and differential privacy are countermeasures discussed as active research. |
| Traceability and accountability | Varied hardware, software, and networks complicate reproducibility. Access history, training configurations, and hyperparameter tuning must be traceable. | Non-trusted settings also need execution integrity. Contribution measurements may support compensation, but data-derived statistics require agreement that privacy is respected. |
| System architecture | Healthcare institutions may have stronger compute and networks than consumer devices, but need secure communication, data integrity, and scheduling. | A trusted intermediary can simplify administration but adds cost and process overhead; peer-to-peer operation requires prior agreement and synchronised changes. Trustless protocols can add substantial computational overhead. |

Researchers cannot freely inspect all remote training records or failure cases. The paper suggests that federations might agree secure viewing facilities or other ways to improve explainability; these are possible arrangements, not unrestricted access inherent in FL.

### Stakeholders and prerequisites

Impact on stakeholders (pp. 3–4) describes prospective benefits alongside practical requirements:

| Stakeholder | Potential benefit and required work |
|---|---|
| Clinicians | Wider model experience may support consistent decisions and rare-case sensitivity; sites must agree structures, annotation, and reporting protocols. |
| Patients | Broader model experience could benefit remote populations or rare cases; retaining records locally and revocable access may lower barriers to data contribution. |
| Hospitals and practices | Retain possession and control of records, while investing in local/private-cloud compute and standardised formats. Evaluation-only participation may require different resources from training. |
| Researchers and AI developers | Learn from a potentially wider real-world collection while addressing aggregation and distribution shifts and losing unrestricted inspection of remote records. |
| Healthcare providers | The article links potential accuracy, robustness, and outcome improvements to value-based care and precision medicine; it does not measure cost-effectiveness here. |
| Manufacturers | Collaborative validation or improvement across devices may be possible but could require upgrades to compute, storage, networks, and software. |

## Results

**Evidence type.** This is a consensus Perspective, not a new experimental comparison. It reports previous applications and ongoing initiatives; the supplied article presents no new unified benchmark, ablation table, patient-outcome trial, or cost-effectiveness estimate. Its qualitative reports are not performance guarantees.

- **Earlier model-performance reports:** the Introduction (p. 1, references 16–17) reports performance comparable to centralised training and better than isolated single-institution training in cited work. The mammography example (p. 3, reference 51) reports better performance and generalisation than single-institution models. No numerical effect size for either statement is given here.
- **Application examples:** EHR patient similarity and phenotyping, cardiac-event hospitalisation prediction, mortality and ICU stay time; whole-brain and brain-tumour segmentation; fMRI classification; and a suggested COVID-19 application (p. 3). These are uses reported or proposed in the perspective, not experiments newly run for this article.

The following quantities are copied from Current FL efforts for digital health (p. 3), referring to the article's 2020 descriptions:

| Initiative | Source-period quantity | Purpose or status as described |
|---|---|---|
| HealthChain | four hospitals in France | Ongoing project aiming to develop and deploy FL, with common models for breast-cancer and melanoma treatment-response prediction. |
| Federated Tumour Segmentation (FeTS) | 30 committed healthcare institutions | International federation using an open-source FL framework, aiming to improve tumour-boundary detection across the listed clinical applications. |
| Melloddy | 10 pharmaceutical companies | Project aiming to deploy multitask FL across company datasets for predictive modelling of compound–protein binding without revealing proprietary in-house data. |

The review also names TFDA and the German Cancer Consortium's Joint Imaging Platform. The article gives no participant numbers for them; this page does not infer any, treat the counts above as current, or convert project aims into completed clinical validation.

## Figures

**[figure-extract-deferred]** Both figures are conceptual workflow/design diagrams. Raster extraction into `wiki/source-figures/` is deliberately deferred; no image is reproduced. The summaries paraphrase the complete printed captions, checked against annotation-hidden page renders. No quoted in-figure labels are presented as caption text. Safe page views are reading evidence, not extracted figure artifacts.

Source for both: Rieke et al. (2020), *The future of digital health with federated learning*, npj Digital Medicine 3:119, Figures 1–2, pp. 2–3.

- **Figure 1, p. 2:** (a) server aggregation, where nodes receive a global model, train locally, return models, and continue from the server's consensus; (b) peer-to-peer training and local aggregation; (c) a central data lake from which data is extracted for local independent training. It distinguishes model exchange from pooling records.
- **Figure 2, p. 3:** communication topologies (centralised, decentralised, hierarchical, including mixed sub-federations) and compute plans (sequential/cyclic transfer, aggregation server, peer-to-peer). The figure distinguishes network connections from a model's trajectory across partners.

## Key innovation

The contribution is a healthcare synthesis and implementation agenda. It connects learning across locally controlled data to stakeholder incentives, heterogeneous patient populations, leakage risks, and the agreements and infrastructure needed to train and validate models. It proposes neither FL itself nor a new FedAvg algorithm.

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- definitions of federated learning: Konecny 2016 beside McMahan 2017, Yang 2019, Kairouz 2019, Xu and Wang 2019.

## Connections

- [src-fedavg-2016](src-fedavg-2016.md) (reviews) FedAvg: The perspective shows FedAvg as its example of how a central server combines the models of the participants, warns that it tends to fail when the data differ between sites, and contrasts its setting of consumer devices with better equipped hospitals.
- [federated-learning](../concepts/federated-learning.md) (applies) Federated learning: Federated learning is the subject of the perspective. It explains how medical institutions could train a shared model together while patient data stay where they are, and discusses the challenges that need to be addressed.
- [src-fl-challenges-2019](src-fl-challenges-2019.md) (cites) Federated learning, challenges and methods: The perspective cites the review of the challenges of federated learning for two technical points: participants may share only a part of the model's parameters, which can protect privacy better, and techniques that protect privacy may reduce the accuracy of the final model.
- [src-fl-open-problems-2019](src-fl-open-problems-2019.md) (cites) Open problems in federated learning: The perspective directs readers to the survey of open problems in federated learning for technical detail. It also cites it for the uses for which federated learning was first developed, such as mobile and edge devices, and for ongoing research on protection against attacks.
- differential-privacy (related) Differential privacy: The perspective names differential privacy as one of the additional protections that federated learning may need, because shared model updates can still reveal private data, and warns that such protections may cost accuracy.
- distributed-optimization (related) Distributed optimization: The perspective writes federated learning as an optimisation problem spread over several parties: the overall error is a weighted sum of each party's own error, and each party improves the shared model locally before sending updates.
- [src-fl-governance-2025](src-fl-governance-2025.md) (later-work) Governance of federated learning in healthcare: A later review that describes this work.

## Common confusions

- **Local records versus guaranteed privacy:** models and updates can leak information; trust, threat model, and protections matter.
- **FL versus necessarily peer-to-peer:** a central aggregation server can coordinate FL without holding the patient records.
- **Topology versus compute plan:** network connections and the trajectory of training/evaluation are separate design choices (Fig. 2).
- **Broader data versus automatic fairness:** more sources may reduce some bias, but quality, hidden stratification, and local distribution differences still require attention.
- **Global optimum versus every site's optimum:** heterogeneous data can make these different; participants should agree their objective before training.
- **Review versus primary validation:** project counts and qualitative reports are not new benchmark results or evidence that every prospective clinical benefit was achieved.
- **Revocable access versus a specified model-deletion procedure:** the discussion concerns local data access; this article supplies no algorithm for removing a prior participant's influence from an already-trained model.
- **Federated prediction versus causal inference:** the hospital analogy does not identify a treatment effect. The source's predictive-model discussion establishes no causal estimand or identification strategy.

## Glossary terms

- **Federated learning (FL):** collaborative training without exchanging or centralising datasets.
- **Consensus model:** a model obtained by combining participants' local learning.
- **Local loss $`\mathcal{L}_k`$:** the objective computed from party $`k`$'s private data $`X_k`$.
- **Weight $`w_k`$:** the positive coefficient assigned to a local loss in Eq. (1).
- **IID:** independently and identically distributed; site populations and acquisition conditions may violate this assumption.
- **Data heterogeneity:** differences in modalities, acquisition, equipment, or patient populations across sites.
- **Topology:** the communication architecture connecting training and aggregation nodes.
- **Compute plan:** a model's trajectory across partners for training and evaluation on particular datasets.
- **Differential privacy:** an additional privacy-protection approach discussed for limiting disclosure, not a property automatically supplied by FL.
- **Execution integrity:** assurance that participants execute the agreed computation, important in the article's non-trusted setting.
- **Honest broker:** a trusted independent intermediary administering and facilitating access within a collaboration.

## Quotes

- “FL is a learning paradigm in which multiple parties train collaboratively without the need to exchange or centralise data sets.” — Federated learning definition, printed p. 4 (PDF p. 4).

## Open Questions

- How should a federation trade privacy protection against prediction accuracy under its agreed threat model?
- How can heterogeneous sites train effectively while defining optimality acceptable to all participants?
- Which contribution measurements and compensation arrangements are useful without exposing private information?
- How can researchers diagnose remote failure cases and improve explainability while respecting local control?
- Which topology, scheduler, security mechanisms, and protocol-update arrangements suit an institutional collaboration?
- **Source notation uncertainty:** what relationship between $`W_k^{(t-1)}`$ and $`\Delta W_k^{(t-1)}`$ was intended in Algorithm 1, and how was its stated $`N_k`$ weighting intended to operate? An author/publisher clarification would resolve this; the printed notation is not silently repaired.
