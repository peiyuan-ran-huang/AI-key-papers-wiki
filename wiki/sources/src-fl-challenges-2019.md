---
title: 'Federated learning: challenges, methods, and future directions'
type: source
tags: [federated-learning, distributed-optimization, privacy, heterogeneity, NLP, health-bio]
created: 2026-10-06
last_updated: 2026-10-20
status: cross-verified
sources: [li2020federated]
citation_key: li2020federated
doi: 10.1109/MSP.2020.2975749
arxiv_id: '1908.07873'
url: https://ieeexplore.ieee.org/document/9084352
year: 2020
category: nlp
architecture_family: other
paradigm: supervised
key_innovation: 'A review that organizes federated learning around communication, systems heterogeneity, statistical heterogeneity, and privacy, and explains why these challenges must be addressed together.'
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-20 (mixed route: GPT ingest + Claude FIX-1 to FIX-4): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-20-1747-src-fl-challenges-2019.md
cross_model_verified_on: 2026-10-20
task: distributed-model-training
venue: 'IEEE Signal Processing Magazine 37(3), 50–60, May 2020'
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Federated learning: challenges, methods, and future directions (2020)

## TL;DR

Federated learning trains statistical models across devices or organizations while keeping their raw training data local. This review explains four coupled challenges: expensive communication, different device capabilities, different data distributions, and privacy. Local training and aggregation can reduce communication, but model updates may still disclose sensitive information, and practical device failures can change which populations the model represents.

**Source and version.** Tian Li, Anit Kumar Sahu, Ameet Talwalkar, and Virginia Smith; the local source is the complete IEEE journal PDF, raw/papers/src-fl-challenges-2019.pdf, DOI [10.1109/MSP.2020.2975749](https://doi.org/10.1109/MSP.2020.2975749). Its printed current-version date is 28 April 2020 and its issue is May 2020, pp. 50–60. The slug retains the [arXiv v1](https://arxiv.org/abs/1908.07873v1) year, 2019; the page year and citation key use the journal year, 2020. The preprint is metadata provenance, not the source substituted for this PDF.

**Reading boundary.** All 11 PDF pages, including conclusions, author information, and references, were read through the annotation-safe extract; the first page, objective, and all five conceptual figures were also viewed through safe renders. No appendix is present in this PDF. The local source inventory lists only the main PDF. Separate publisher supplements remain **undetermined** because the live IEEE landing page requires JavaScript/robot verification; no claim that supplements do not exist is made.

## 🎓 For the newcomer

- **Intuition.** Send the current model to selected sites, let each site improve it using its own data, and combine the returned updates. Keeping data local changes where learning happens; it does not make every returned update harmless.
- **Prerequisites.** [federated-learning](../concepts/federated-learning.md), stochastic-gradient-descent, distributed-optimization, and differential-privacy are reading topics.
- **Analogy — explicitly an analogy.** Imagine hospitals coordinating a predictive model while patient records stay inside each hospital. Sending an update resembles contributing a local calculation rather than transferring individual records. This is an analogy to the paper's organizations example, **not** an equivalence to meta-analysis: local optimization and repeated model aggregation differ from pooling study effect estimates. A hospital with poor connectivity may be underrepresented, just as a sampling process can favor easier-to-reach groups; the paper explicitly describes this device-selection problem.
- **Why it mattered.** The review connects optimization, systems, and privacy requirements in one problem statement. Its teaching value is showing why a method that works in a well-connected data center need not work across intermittently available phones or separate institutions. Its descriptions of prevailing practice and open problems refer to the source period, not a present-day survey.

## Background

The Introduction (pp. 50–51) distinguishes federated **training** from training centrally and merely storing or serving a model locally. A device can mean a phone, sensor, client, node, or entire organization. Applications include next-word prediction on phones, predictive learning across hospitals, and models that adapt to changing Internet of Things environments.

The standard problem discussed here uses a central server and a global model. The review also considers decentralized topologies and personalized local models; neither centralized topology nor one model shared by everyone is presented as the only possible formulation.

**Classification rationale.** `category: nlp` follows the intake's nearest-category decision and the paper's mobile next-word-prediction illustration; the review also covers health and other applications. `architecture_family: other` denotes an architecture-independent review rather than a newly proposed backbone. `paradigm: supervised` follows the paper's explicit statement in Beyond supervised learning (p. 59) that the methods discussed thus far assume labels for all data; unlabeled, weakly labeled, exploratory, and reinforcement-learning tasks are future directions within its discussion.

## Method

### Objective and weighting

Problem formulation (pp. 51–52), Eq. (1), defines

```math
\min_w F(w),\qquad F(w):=\sum_{k=1}^{m}p_k F_k(w),\qquad
p_k\geq 0,\quad \sum_k p_k=1.
```

Here $`m`$ is the number of devices, $`F_k`$ is the local objective, and $`p_k`$ controls the relative impact of device $`k`$. The local empirical-risk expression printed immediately after Eq. (1) is

```math
F_k(w)=\frac{1}{n_k}\sum_{j_k=1}^{n_k}f_{j_k}(w;x_{j_k},y_{j_k}),
```

where $`n_k`$ is its local sample count and $`n=\sum_k n_k`$ is the total sample count. The paper gives $`p_k=n_k/n`$ as one weighting example.

**Source notation caution.** The same paragraph prints the other example as $`p_k=1/n`$, while defining $`n`$ as total samples and requiring $`\sum_kp_k=1`$. This was confirmed in the safe image of printed p. 52, not inferred from the corrupted text extraction. The normalization of that example is unresolved here; it is not silently rewritten or offered as a reliable equal-device weighting recipe. The normalized objective and sample-count weighting above retain the paper's own notation.

### Four interacting challenges

| Challenge | Why the federated setting is difficult | Directions surveyed and their limits |
|---|---|---|
| Expensive communication | Bandwidth, energy, and network scale make exchanging updates costly. | Reduce communication rounds through local work; reduce message size through compression; consider decentralized communication. |
| Systems heterogeneity | Devices differ in hardware, connectivity, and power; only a fraction may participate and devices can drop out. | Asynchrony, active sampling, and fault tolerance. Classical bounded-delay assumptions may be unrealistic. |
| Statistical heterogeneity | Clients have nonidentically distributed data and unequal sample counts. | Personalized/multitask/meta-learning models, modified objectives, and convergence analysis under explicit assumptions. |
| Privacy concerns | Even without transferring raw data, updates can leak information. | Secure aggregation, differential privacy, and cryptographic protocols, with accuracy, communication, and computation tradeoffs. |

Source: Core challenges, p. 52; Survey of related and current work, pp. 52–58. This table summarizes the review, not a new comparative experiment.

### Communication and local updating

Local updating (p. 53) contrasts computing local minibatch gradients for central application with applying updates locally before a later global aggregation. Extra local work can reduce communication rounds. The review describes FedAvg as averaging local SGD updates, shown to work well empirically, particularly for nonconvex problems, but notes that it comes without convergence guarantees and can diverge in practice when data are heterogeneous (p. 53), notably when, on non-identically distributed data, the selected devices perform too many local updates (p. 56). This is its source-period discussion, not a claim that every later FedAvg variant lacks a convergence analysis.

Compression (pp. 53–54) includes sparsification, quantization, sparse/low-rank updating models, structured random rotations, and lossy compression/dropout for server-to-device messages. Prior convergence guarantees for low-precision training with nonidentically distributed data (e.g., [45]) rest on assumptions that do not take low device participation or local updating into consideration (p. 54). In federated learning, decentralized algorithms can, in theory, reduce the high communication cost on the central server; the recent works the review cites on decentralized training over heterogeneous data with local updating are either restricted to linear models or assume full device participation (p. 54).

### Systems, selection, and statistical heterogeneity

Asynchronous methods avoid waiting for every participant but commonly control stale updates through bounded delay; federated delays can instead be hours to days or unbounded (pp. 54–55). Active sampling can favor devices able to finish within a time window, but the reviewed resource-based approach assumes a static model of the network's systems characteristics. The review says it remains open how best to extend such approaches to real-time, device-specific fluctuations in computation and communication delays (p. 55). Separately, it suggests also considering actively sampling a set of small but sufficiently representative devices based on the underlying statistical structure.

Ignoring dropped devices can bias participation if failures track data characteristics. The paper's example is that remote-area devices may drop because of poor connections, favoring devices with better networks in the trained model (p. 55). Gradient coding adds redundancy by replicating data/computation, but the review says such methods face fundamental challenges in federated networks, as sharing data or replication across devices is often infeasible due to privacy constraints and the scale of the network (p. 55).

The review describes MOCHA as learning separate but related device models with convergence guarantees for its considered objectives, while noting convexity and scale restrictions (p. 55). Other personalization approaches include Bayesian modeling, meta-learning, and adaptively choosing global versus device-specific models. Naively solving an aggregate loss may implicitly advantage or disadvantage some devices: the model may become biased toward devices with larger amounts of data or, if devices are weighted equally, toward commonly occurring groups of devices. Agnostic federated learning uses a minimax objective over mixtures of client distributions; q-FFL gives higher-loss devices higher relative weight to encourage less variable accuracy across devices (p. 56). These are surveyed alternatives, not methods invented by this review.

FedProx links systems and statistical heterogeneity: dropping stragglers can itself increase statistical heterogeneity. Its proximal term restrains local updates relative to the initial global model and incorporates partial work. The review reports convex and nonconvex convergence guarantees **under bounded device dissimilarity**, including variable local work (p. 56). It also says that tuning the proximal term is effectively equivalent to tuning the number of local epochs $`E`$ in FedAvg, and that it is unrealistic to set $`E`$ for devices constrained by systems conditions. This discussion is not an unconditional stability or performance guarantee.

### Privacy: identify whom the mechanism protects against

Privacy (pp. 56–58) separates keeping raw records local from protecting information carried by updates or the learned model. The discussion includes sensitive-text extraction from a recurrent network as an example of leakage; it does not establish that every federated system leaks the same information.

- **Differential privacy:** random perturbation, commonly after clipping gradients to bound an example's influence. The review describes an inherent tradeoff: adding more noise results in greater privacy but may compromise accuracy significantly (p. 57). The review's informal explanation is not a formal zero-disclosure guarantee.
- **Homomorphic encryption:** computation on encrypted data, with the surveyed applications limited, for example, to linear-model training.
- **Secure function evaluation / secure multiparty computation:** jointly compute an agreed function without revealing inputs beyond what can be inferred from the output. This output qualification matters; combining it with differential privacy can give stronger privacy guarantees. The review cautions, however, that approaches along these lines may not be applicable to large-scale machine learning scenarios, as they incur substantial additional communication and computation costs (p. 57).
- **Global versus local privacy:** in the paper's terminology, global privacy protects updates from untrusted third parties while allowing a trusted server; local privacy additionally protects against the server. Figure 5 illustrates randomization after aggregation at the trusted server versus on each device before aggregation.
- **Secure aggregation:** the server cannot see individual local updates but can still observe their exact aggregate. The review calls the method lossless and notes that it incurs significant extra communication cost (p. 58). Hiding each contributor's update is distinct from preventing inference from the aggregate or final model.

The review also discusses a relaxed local-privacy approach that limits adversary power, local differential privacy for personalization with convex learning guarantees, and combining privacy with compression. These conditions must travel with their claims.

## Results

**Evidence type.** Within this complete journal article, the evidence is a narrative review with a formal objective and conceptual illustrations. There is no new benchmark table, participant cohort, accuracy score, effect estimate, or ablation study to transcribe; claims about prior methods are reported as the review's account rather than independently verified results from those papers.

| Source-period observation | Preserved scope |
|---|---|
| A global-model network ranges from tens to potentially millions of devices (p. 51). | A scale description, not a measured experiment size. |
| Hundreds may be active in a network with millions of devices (p. 52). | An example of low participation, not an exact participation rate. |
| Delay may be hours to days or unbounded (p. 55). | A motivation for more realistic asynchrony, not measured latency for this article. |
| FedAvg can diverge with too many local updates on nonidentically distributed data (p. 56). | A conditional failure described from prior work, not universal divergence. |
| FedProx convergence covers convex and nonconvex functions under bounded device dissimilarity (p. 56). | Assumption-dependent theoretical evidence reported by the review. |
| Secure aggregation preserves the exact aggregate but incurs significant extra communication cost (p. 58). | A mechanism distinction; no universal privacy/accuracy/efficiency optimum is established. |

**How the review proposes assessing progress.** The most useful techniques demonstrate improvements at the Pareto frontier: an accuracy greater than any other approach under the **same communication budget**, ideally across a wide range of communication/accuracy profiles (p. 58). Lower communication alone does not establish a superior accuracy–communication tradeoff. The review recommends realistic assumptions and existing benchmarking tools and implementations, such as LEAF and TensorFlow Federated, for reproducibility (p. 59).

## Figures

**[figure-extract-deferred]** All five figures are conceptual diagrams. Raster extraction into `wiki/source-figures/` is deferred; no image is reproduced here. The summaries below paraphrase the complete figure captions, checked against safe page renders; no in-figure update equation is transcribed as an algorithm. Safe full-page views covered Figures 1–5, including Figure 3 and Figure 4 sharing printed p. 54. These views are reading evidence, not extracted figure artifacts.

Source for all five: Li et al. (2020), *Federated Learning: Challenges, Methods, and Future Directions*, IEEE Signal Processing Magazine, Figures 1–5, pp. 51, 53, 54, and 57.

- **Figure 1, p. 51:** next-word prediction over phones. Selected phones train locally on nonidentically distributed user data and send updates to the server; after incorporating them, the server sends the new global model to another subset of devices, and the process repeats until convergence or another stopping criterion.
- **Figure 2, p. 53:** distributed minibatch SGD applies aggregated updates on the server, while local updating immediately applies local updates and aggregates after a potentially variable number of them. It illustrates extra local computation reducing communication.
- **Figure 3, p. 54:** central star topology, the review's main setting, versus a decentralized alternative when communication with the server is a bottleneck.
- **Figure 4, p. 54:** different connectivity, power, and hardware, plus devices dropping during training; algorithms must handle heterogeneity and a small active subset.
- **Figure 5, p. 57:** (a) federated learning without additional privacy protection mechanisms, (b) global privacy, where a trusted server is assumed, and (c) local privacy, where the central server may be malicious. The caption defines $`M`$ as a randomized mechanism used to privatize the data.

## Key innovation

The contribution is an organizing framework and research agenda, rather than a new neural architecture or a new FedAvg algorithm. It shows that communication, device capabilities, client distributions, and privacy cannot be treated as independent implementation details: solving one can worsen another, as when excluding slow clients changes representation or adding privacy incurs accuracy and systems costs.

## Lineage

**`lineage: []` rationale.** The review surveys and synthesizes prior methods; it does not predicate derivation of a new method of its own on an individually named work. FedAvg, FedProx, MOCHA, and privacy protocols are subjects of its discussion, not automatically per-work ancestors of this review. The sentence about current privacy-enhancing works building upon classical protocols has those **other works** as its subject, not this article. The recommendation that research communities build upon LEAF and TensorFlow Federated is forward-looking, not an asserted derivation of the review.

**Method context.** [src-fedavg-2016](src-fedavg-2016.md) (surveys) is the FedAvg source (McMahan et al.), cited as reference [31] in this article. Its role here is algorithmic context, not an emitted builds-on key. No downstream led-to relationship is established from this source alone.

## Connections

- [federated-learning](../concepts/federated-learning.md) (explains) — learning with local data and communicated updates, with explicit systems/statistical/privacy conditions.
- distributed-optimization (contrasts-with) — data-center algorithms may rely on participation, delay, or data assumptions that fail in a federated network.
- differential-privacy (discusses) — randomization provides a different protection from merely retaining raw data locally.
- [src-fedavg-2016](src-fedavg-2016.md) (surveys) — local SGD and later aggregation (reference [31]); a surveyed method, not a new result attributed to this review.
- [src-embedding-inversion-2023](src-embedding-inversion-2023.md) (related-privacy-question) — a later wiki source on reconstructing text from embeddings. This is an editorial reading connection, **not** a work cited by the 2020 review, an FL-update attack demonstrated here, or a lineage assertion.

## Common confusions

- **Keeping records local versus guaranteed privacy:** update exchange and model outputs can still reveal information; the threat model and added mechanism matter.
- **Federated versus necessarily decentralized:** the main formulation has a central server. Peer-to-peer communication is a surveyed alternative.
- **Local deployment versus federated training:** distributing a centrally trained model is not the same training arrangement.
- **Local updating versus compression:** the former can reduce round count; the latter can reduce message size. Their joint tradeoff needs evaluation.
- **Systems versus statistical heterogeneity:** slow/unavailable devices and differing data are distinct, but dropout can connect them through selection bias.
- **Personalization versus one shared model:** multitask/meta-learning approaches can fit related device-specific models instead of forcing a single global solution.
- **Secure aggregation versus local differential privacy:** the former conceals individual updates while exposing their exact aggregate; the latter adds a separate randomization-based protection against the server.
- **Predictive modeling versus causal identification:** the hospital analogy does not supply a causal estimand, exchangeability argument, or treatment-effect identification strategy. Those are not established by this source's predictive-learning discussion.

## Glossary terms

- **Federated learning:** train across devices/organizations while keeping raw training data local.
- **Local objective $`F_k`$:** the loss or empirical risk on device $`k`$.
- **Device weight $`p_k`$:** the relative contribution of its objective to the global objective.
- **Local updating:** perform and apply multiple local optimization updates before global aggregation.
- **Straggler:** a participant whose slow work delays synchronization.
- **Staleness:** for device $`k`$, in this review's explanation, staleness depends on the number of other devices that have updated since device $`k`$ pulled from the central server (p. 55).
- **Statistical heterogeneity:** differences in local data distributions or sample quantities across devices.
- **Systems heterogeneity:** differences in device resources, connection, or availability.
- **Proximal term:** in the reviewed FedProx approach, a restriction keeping local updates closer to the initial global model.
- **Secure aggregation:** compute the aggregate without showing each individual update to the server.
- **Global/local privacy:** the review's distinction according to whether the central server is trusted.
- **Pareto frontier:** general background, not stated in the source: the set of accuracy–communication tradeoffs that no other method improves on in both respects at once. The review's criterion for improving at it is an accuracy greater than any other approach under the same communication budget, ideally across a wide range of communication/accuracy profiles (p. 58).

## Quotes

- “Communication is a critical bottleneck in federated networks” — Core challenges, Challenge 1, printed p. 52 (PDF p. 3).
- “communicating model updates throughout the training process can nonetheless reveal sensitive information” — Core challenges, Challenge 4, printed p. 52 (PDF p. 3).
- “methods such as FedAvg can diverge in practice when the selected devices perform too many local updates” — Convergence guarantees for non-i.i.d. data, printed p. 56 (PDF p. 7).

## Open Questions

- Can one-shot communication work at large scale under substantial statistical heterogeneity, rather than only under data-center assumptions?
- How do local updating and compression combine across the accuracy–communication Pareto frontier?
- What device-centric asynchrony models describe clients that decide when to wake and request work?
- Can inexpensive diagnostics measure statistical and systems heterogeneity before training and guide optimization?
- How should privacy guarantees vary by device or sample, including mixtures of restrictions?
- How can the framework extend to unlabeled/weakly labeled data, exploratory analysis, aggregate statistics, and reinforcement learning?
- How should production systems handle concept drift, diurnal changes, and cold starts, and how can realistic benchmarks support reproducibility?
- **Reading uncertainty:** what intended normalization underlies the printed $`p_k=1/n`$ example on p. 52? A correction or clarification from the authors/publisher would resolve this; it is not guessed here.
- **Source acquisition uncertainty:** does IEEE provide separate substantive supplementary material for this journal version? An accessible publisher listing would settle this; the current PDF and local inventory do not establish absence.
