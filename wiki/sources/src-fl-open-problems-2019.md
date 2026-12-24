---
title: "Advances and open problems in federated learning"
type: source
tags: [federated-learning, privacy, optimization, fairness, distributed-learning]
created: 2026-10-17
last_updated: 2026-12-24
status: cross-verified
sources: [kairouz2021advances]
citation_key: kairouz2021advances
year: 2021
arxiv_id: "1912.04977"
doi: "10.1561/2200000083"
category: nlp
architecture_family: other
paradigm: other
key_innovation: "An interdisciplinary account of federated learning that connects optimization, privacy, robustness, fairness and deployment constraints through a research agenda."
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-23
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 by owner ruling R3 2026-10-23 and ADR 0028 (mixed authorship): codex(gpt-6.1-sol) + claude(claude-opus-5-5), both CLEAN, report _meta/audit-reports/2026-10-23-1454-src-fl-open-problems-2019-r3.md
cross_model_verified_on: 2026-10-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Advances and open problems in federated learning (2021)

> **Reading basis:** the owner-supplied publication copy, confirmed by the owner on 17 October 2026 as the formal version, including Appendix A. Its body visibly retains the arXiv v3 stamp dated 9 March 2021. Printed-page locators below refer to that version; the local PDF has an additional delivery cover sheet. The journal record is *Foundations and Trends in Machine Learning* 14(1–2):1–210 (2021), and the library delivery cover identifies that publication. The body is the arXiv v3 layout (121 printed pages), not the 210-page publisher typesetting, so every printed-page locator is an arXiv v3 page; content equivalence to the journal version has not been independently established; this is a provenance distinction, not an outstanding download request. See the source-version record. The filename retains the registered first-preprint year, 2019; the citation key and frontmatter use 2021 consistently. `category: nlp` retains the registry's filing category, not a claim that this cross-domain survey concerns NLP alone. Architecture and paradigm are `other` because the contribution surveys settings and methods rather than proposing one architecture or learning objective. All descriptions of available tools and open problems are historical to the source.

## TL;DR

Federated learning coordinates learning across clients while their raw training data remain local. This survey explains why making that arrangement useful requires more than an averaging algorithm: heterogeneous data, intermittent participation, privacy threats, malicious updates and unequal model performance interact. Its main contribution is a structured research agenda, not a new benchmark-winning model.

## 🎓 For the newcomer

- **Intuition.** Instead of moving everyone's records to one database, send a learning computation to where the records are, then combine focused updates. Keeping records local reduces collection, but the updates and resulting model can still reveal information; the paper treats privacy protection as an additional design problem (§§1, 4).
- **Prerequisites.** [federated-learning](../concepts/federated-learning.md) for the setting; stochastic-gradient-descent for local optimization; differential-privacy for bounded information disclosure; [fine-tuning](../concepts/fine-tuning.md) for adapting learned weights. The existing fine-tuning page focuses on NLP pretraining, whereas this survey discusses adaptation to each client's local data (§3.3).
- **Analogy — epidemiology, explicitly an analogy.** Think of hospitals keeping patient records locally while a coordinating centre sends a common model and combines locally computed updates. Differences in case mix resemble differences between study populations; excluding slow or unavailable hospitals can change whose data influence the fit, although the paper treats such availability-driven bias mainly as a cross-device problem, since cross-silo clients are "fewer in number, more powerful, reliable" (§7.5). This illustrates cross-silo learning and system-induced bias, not a claim that model averaging is equivalent to meta-analysis or guarantees an unbiased clinical estimate (§§2.2, 3.1, 6–7).
- **Why it mattered.** The authors connect previously separate technical questions into a practical agenda: an optimization method must also fit the communication pattern, privacy mechanism, participating clients and deployment workflow. The paper explicitly invites interdisciplinary research (§§1, 8).

## Background

The paper distinguishes **cross-device** FL, involving large populations of intermittently available devices, from **cross-silo** FL among organizations or data centres. Its default discussion is cross-device unless stated otherwise. Table 1 contrasts these with datacenter distributed learning: centrally held data can be shuffled and redistributed; in FL, local data distributions and ownership constrain those operations (§1, pp. 4–6). Table 1 also gives a **data-partition axis**: cross-device data are partitioned by example (horizontal), while cross-silo data could be partitioned by example or by feature (vertical), as when two companies hold data on the same or overlapping customers. Feature-partitioned cross-silo FL "employs a very different training architecture", in which clients exchange intermediate results rather than model parameters (§2.2, p. 15).

The paper's definition uses a central coordinating service and focused updates intended for immediate aggregation. It separately considers fully decentralized peer-to-peer learning, where neighbours exchange information without a global central model state, and split learning, where different layers execute at different parties (§2). These are related settings, not interchangeable names.

The source describes prior work and open questions selected by the authors. It states that the open problems it discusses are not comprehensive and reflect the authors' interests and backgrounds, and it leaves non-learning problems (such as computing basic descriptive statistics) and legal and business questions outside its discussion (§8). Its motivation includes health applications, but it is not a clinical validation study.

## Method

### A lifecycle, not just a training loop

The lifecycle runs from problem definition and client instrumentation through optional simulation, federated training, evaluation and deployment. Training-time models are not automatically the models used for live predictions. A representative training round selects eligible clients, broadcasts a model and computation, computes local updates, aggregates them, and updates the shared model (§1.1, pp. 7–9).

Local SGD/Federated Averaging performs several local gradient steps before model aggregation. This reduces communication frequency but creates questions about local-model divergence and convergence. The paper stresses composability: aggregation and broadcast primitives allow optimization to be combined with compression, secure aggregation and privacy mechanisms; asynchronous alternatives may make that combination harder (§§1.1.2, 3.2).

### Heterogeneity and the objective

Section 3.1 describes two sampling stages: first a client from the available population, then an example from that client's distribution. Its taxonomy separates feature-distribution skew, label-distribution skew, changes in features conditional on labels, changes in labels conditional on features, and unequal local sample sizes. Availability and local distributions can also change over time. A synthetic split by labels does not represent every kind of real-world heterogeneity (pp. 18–20).

The survey distinguishes solving for one global model from learning personalized models. Options include adding user/context features, multi-task learning, local fine-tuning and meta-learning. Most multi-task learning algorithms assume that all clients participate in each training round and also require stateful clients, which makes them relevant to cross-silo applications but harder to apply in cross-device scenarios. Personalization is not promised to help every client; deciding when global, local or personalized models perform best remains an explicit research question (§§3.2–3.3).

The optimization comparisons separate IID from non-IID data and state assumptions such as smoothness, convexity, bounded gradient variation and client participation. Tables 5–6 summarize conditional convergence bounds for a non-comprehensive set of methods. Those bounds are not universal practical rankings: wall-clock performance also depends on communication, local work, stragglers and aggregation choices (§3.2).

### Privacy: specify the actor and the released information

Baseline FL supplies data minimization, **not a formal privacy guarantee** (§4). The source distinguishes clients, the server/administrator, model analysts and recipients of deployed models, with different access and adversarial capabilities (§4.1; Table 7).

- **Secure computation** concerns how a function is evaluated and what intermediate information parties can see. Secure aggregation hides individual contributions while releasing an aggregate (§4.2.1); that aggregate may itself disclose information (§4.2).
- **Differential privacy (DP)** concerns information disclosed by outputs. The user-level definition compares datasets differing in all the records of a single client (user), which is stronger than protecting a single record when a user contributes multiple records (§4.2.2). That equation of client with user fits the cross-device default. For cross-silo FL, §2.2 says a practically persuasive claim would usually need local DP, since the threat from other clients is likely the more important one; only where clients are not considered a significant threat might each client control the data of many users and a formal guarantee be needed on such a user-level basis.
- **Central, local and distributed DP** have different trust assumptions. Local DP randomizes before transmission; distributed DP combines local processing with secure computation so that the server's observed output is already protected. It can produce more accurate statistics than local DP for the same level of privacy, but relies on different setups and typically makes stronger assumptions, such as access to MPC protocols (§4.2.2). [src-fl-challenges-2019](src-fl-challenges-2019.md) draws a similar trust distinction under the names "global" and "local" privacy.
- **Verifiability** addresses whether the intended protocol was followed. Zero-knowledge proofs and trusted execution/attestation offer different mechanisms and assumptions (§4.2.3).

The paper advocates privacy in depth: combine protections so that failure of one component degrades privacy gracefully (§4.1). Client selection, collusion, dropout, finite-precision noise, repeated analyses and evolving data complicate the end-to-end guarantee. A malicious server selecting compromised clients is a different threat from an analyst observing a final model (§§4.3–4.4).

### Robustness, fairness and systems must be considered together

Section 5 distinguishes poisoning training data, directly poisoning model updates, and manipulating inference inputs. Capabilities such as collusion, repeated participation and white-box access matter when judging a defense. It also covers accidental reporting failures, preprocessing bugs and noisy updates. Secure aggregation can hinder defenses that need to inspect individual contributions; DP is not presented as a universal defense against backdoors (§§5.1–5.3).

Fairness depends on more than average accuracy. Participation rules, computing speed, connectivity and device ownership may change representation. Sensitive attributes needed to measure group disparities may be unavailable, and devices do not always correspond one-to-one with people. More diverse federated data create an opportunity for better representation, not a guarantee of fairness (§6).

Section 7 distinguishes selection into a round from surviving long enough to contribute. Closing rounds after faster clients respond can favour particular devices and populations. Training and evaluation on the same platform can share these biases. Cross-silo systems face different difficulties, including harmonizing data, software and permissions across organizations (§§7.2–7.5).

## Results

**Evidence type.** The central output is a synthesis of prior results, conditional theoretical comparisons and open questions. The page does not treat the following descriptive quantities as new experiments performed by this survey.

Table 2 (p. 8) gives **order-of-magnitude sizes for typical cross-device applications**, not specifications for every deployment:

| Quantity | Source value |
|---|---|
| Devices selected for one round | 50–5000 |
| Rounds for model convergence | 500–10000 |
| Wall-clock training time | 1–10 days |

The major synthesis is that improving one objective can worsen another: extra local work saves communication but can increase client divergence; keeping updates private can complicate attack detection; faster round completion can alter participation; and privacy mechanisms may affect subgroup utility (§§3, 5–7). The paper leaves these interactions as research problems rather than claiming a single solution.

**Appendix A (pp. 119–121).** The appendix distinguishes simulation support from production requirements such as authentication, communication protocols and deployment. Its simulation software includes TensorFlow Federated, FedML, PySyft, LEAF, Sherpa.ai and PyVertical, which focuses on feature-partitioned (vertical) data in the cross-silo setting; its production-oriented frameworks include FATE, PaddleFL, Clara, IBM Federated Learning, Flower and Fedlearner. These are the source's historical examples, not current software recommendations.

The appendix's EMNIST description gives **671,585 images**, **62 classes** and **3,400 unbalanced clients** indexed by writer. Its Shakespeare description gives **715 characters** (characters of the plays, whose contiguous lines are the examples in each client dataset), **16,068** training examples and **2,356** test examples. It recommends benchmarking on EMNIST, Stack Overflow and Shakespeare, the three datasets TensorFlow Federated supported, and notes that EMNIST and Shakespeare may be too small where scale is particularly important, Stack Overflow being in this respect the most realistic example of a cross-device FL problem. For cross-silo work it suggests partitioning iNaturalist or Google-Landmark-v2, for example by author, and mentions a published street-camera dataset whose small size may not reflect a challenging realistic scenario. These examples illustrate that the choice of client partition is part of the research design. The appendix calls for more realistic datasets, particularly feature-partitioned ones, and suggests keeping as much meta information (timestamp, geolocation) as possible.

## Figures

[figure-extract-deferred] Raster extraction is deliberately deferred for this page's conceptual diagrams. The descriptions below paraphrase the printed **captions**, not a visual interpretation of unviewed captures. No image or in-figure label is reproduced.

Collective attribution: Kairouz et al. (2021), *Advances and Open Problems in Federated Learning*, arXiv v3, Figures 1–3.

- **Figure 1 (p. 7, repeated p. 36):** the caption identifies the lifecycle of an FL-trained model and the actors in an FL system; the repeated figure supports the privacy discussion.
- **Figure 2 (p. 17):** the caption contrasts vanilla split learning, where raw data are not transferred, with a U-shaped setting where raw data and labels are not transferred between client and server. This data-flow description does not imply that transmitted intermediate values reveal nothing (§2.3).
- **Figure 3 (p. 46):** the caption identifies the Encode-Shuffle-Analyze framework, illustrated for 4 players. Its privacy assumptions are discussed in §4.2.2.

## Key innovation

The contribution is the **joint framing of an FL system**: optimization and communication constraints are inseparable from data heterogeneity, actor-specific privacy, attacks, fairness and deployment. It gives researchers a vocabulary for stating their setting and explaining which real-world constraints their simulation actually represents (§§1.2, 8).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Source not named**

- Collection of open problems: no earlier document is named as its source; the paper says that it originated at the Workshop on Federated Learning and Analytics of June 2019.
- Cross-device and cross-silo as names of the two settings: the authors coin them ("We term these two federated learning settings") and name no source.

## Connections

- [src-fedavg-2016](src-fedavg-2016.md) (reviews) FedAvg: The survey credits the FedAvg paper with the term federated learning and explains its algorithm, Federated Averaging: each client trains the model locally and a server averages the results. It adds that theory does not yet fully explain the effectiveness seen in practice.
- [src-fl-challenges-2019](src-fl-challenges-2019.md) (compares-with) Federated learning, challenges and methods: Both are surveys of the challenges of federated learning and of directions for further research. The authors of this survey call the other one excellent but less comprehensive, and note that it was released independently while they were preparing their own.
- differential-privacy (applies) Differential privacy: Differential privacy adds uncertainty to a released model, so that the contribution of any single user is masked. The survey names it among the fields whose techniques could be combined in federated learning, and calls for more work on the trade-off between privacy and accuracy.
- [federated-learning](../concepts/federated-learning.md) (applies) Federated learning: Federated learning is the subject of the survey. It proposes a broader definition, in which several parties solve a learning problem together under a central coordinator while their raw data stay where they are, and it collects the open problems of the field.
- [fine-tuning](../concepts/fine-tuning.md) (related) Fine-tuning: The survey describes local fine-tuning as a way to personalise a model: a single model comes out of the federated training, is sent to all clients, and is trained further on each client's own data before it is used.
- stochastic-gradient-descent (related) Stochastic gradient descent: The survey describes how Federated Averaging adapts parallel stochastic gradient descent. Each client updates its model locally before the models are averaged, and the survey discusses how quickly such methods approach a solution.
- [src-fl-digital-health-2020](src-fl-digital-health-2020.md) (later-work) Federated learning in digital health: A later paper that mentions this work.
- [src-fl-field-guide-2021](src-fl-field-guide-2021.md) (later-work) Field guide to federated optimization: A later review that describes this work.

## Common confusions

- **FL versus FedAvg:** FL is a setting; FedAvg is one optimization approach within it (§§1, 3.2; [src-fedavg-2016](src-fedavg-2016.md)).
- **FL versus fully decentralized (peer-to-peer) learning:** this survey's definition reserves FL for collaboration under a central server or service provider and treats fully decentralized learning as a related setting (§§1, 2.1), although its own text also speaks of "decentralized federated learning" (§2.1); other vault pages, such as [src-fl-digital-health-2020](src-fl-digital-health-2020.md), describe peer-to-peer training as an FL topology.
- **Local data versus guaranteed privacy:** data locality alone does not rule out inference from updates or models (§4; differential-privacy).
- **Secure aggregation versus DP:** hiding each input to a sum is different from bounding what the released result reveals (§4.2).
- **Cross-silo versus cross-device:** persistent state, reliable repeated participation and known organizations change which methods and threat models are plausible (Table 1; §2.2).
- **Feature partitioning versus split learning:** feature-partitioned (vertical) FL divides a dataset's features among parties holding overlapping samples; split learning divides a model's layers among parties (Table 1; §§2.2–2.3).
- **Personalization versus more training of one global model:** personalization can produce client-specific weights or predictions; global accuracy alone does not establish personalization quality (§3.3; [fine-tuning](../concepts/fine-tuning.md)).
- **Representative data versus representative participation:** even a diverse client population can contribute unevenly because of availability and completion rules (§§6–7).

## Glossary terms

- **Client:** an entity holding local training data, such as a device or organization (§1).
- **Cross-silo FL:** collaboration among organizations or data silos with locally held data (§2.2).
- **Non-IID data:** a family of departures from independent, identically distributed sampling, not just unequal class proportions (§3.1). The §3.1 taxonomy counts quantity skew ("unbalancedness") among its regimes, while Appendix A describes unbalanced and not identically distributed data as separate characteristics, as [src-fedavg-2016](src-fedavg-2016.md) does.
- **Secure aggregation:** computation that reveals an aggregate of submitted values while hiding individual inputs under its security assumptions (§4.2.1).
- **User-level DP:** privacy defined with respect to adding or removing all the records of a single client (user), as in the cross-device default. In cross-silo FL a client can hold many users' data, so protecting a user is no longer the same as protecting a whole client; §2.2 raises a user-level guarantee there only where other clients are not considered a significant threat, and otherwise says a persuasive claim would usually need local DP (§§2.2, 4.2.2; compare [src-fl-field-guide-2021](src-fl-field-guide-2021.md)).
- **Feature-partitioned (vertical) FL:** cross-silo FL in which parties hold different features of overlapping samples, as opposed to example-partitioned (horizontal) FL (Table 1; §2.2).
- **System-induced bias:** bias arising from how the platform selects and retains contributions (§7.2).
- **Split learning:** partitioning model execution across layers held by different parties (§2.3).

## Quotes

> “Privacy is not a binary quantity, or even a scalar one.” — §4.1, p. 37.

> “there is still no formal guarantee of privacy in this baseline federated learning model.” — §4, p. 37.

## Open Questions

- Under what heterogeneity and participation conditions does a global model improve on local models for each client, and how should personalized performance be evaluated? (§3.3.4)
- How can compression, secure aggregation and DP be composed efficiently under realistic client dropout and sampling? (§§3.5, 4.3–4.4)
- Which defenses remain effective when individual client updates cannot be inspected? (§5.3)
- How can fairness be assessed without sensitive attributes, and how do privacy mechanisms change minority-group performance? (§6)
- How can realistic availability patterns be measured and represented in simulation, then corrected without merely optimizing round throughput? (§7.2)
- **Source-completeness boundary:** the local file contains Appendix A. No separate supplement link was displayed on the checked arXiv abstract or accessible publisher abstract on 17 October 2026. Publisher full text was access-restricted, so content equivalence to the 210-page journal version, whose pagination this file does not share, and any publisher-only supplements remain unverified; obtain the VOR through the [DOI landing page](https://doi.org/10.1561/2200000083) if needed. This page describes the explicitly identified [arXiv v3](https://arxiv.org/abs/1912.04977v3).
