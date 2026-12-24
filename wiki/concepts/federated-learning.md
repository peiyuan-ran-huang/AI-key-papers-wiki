---
title: "Federated learning"
type: concept
tags: [federated-learning, distributed-learning, optimization, SGD, heterogeneity, privacy, data-governance, health-bio]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [mcmahan2017communication, li2020federated, wang2021field, kairouz2021advances, rieke2020future, eden2025scoping]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Federated learning

> **Status: `cross-verified`.** A `concept` page synthesised from the six source pages in its `sources:`. The facts come from those pages; a grouping, an example or a comparison marked as this page's own is not a claim of any source. The page cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model check is inherited from the cited pages (`cross_model_verified_by: provenance-chain`); no independent-model pass was made on this page itself.

## TL;DR

Federated learning (FL) trains a model on data held by several parties while the raw training data stay with each party. In the usual arrangement a server sends the current model to some of the parties. Each trains it on its own data and sends back the result. The server combines the results into a new shared model, and the cycle repeats.

- **How it works.** [FedAvg](../sources/src-fedavg-2016.md) (2017) is the averaging procedure explained below. Each party does several training steps before it communicates, which saves communication rounds in many of the paper's settings but not in all.
- **What it does for privacy.** Raw data are not collected in one place. That is not a formal privacy guarantee: the updates and the resulting model can still reveal information.
- **What remains unsolved.** The parties' data differ, communication is costly, some parties drop out, and protections for privacy have costs of their own. In health care, institutions must also agree who may do what, and who is accountable.

"Unsolved" means unsolved when the papers were written. Five of the six cited papers date from 2017 to 2021. The sixth, from 2025, is about governance.

## 🎓 For the newcomer

- **Intuition.** Instead of moving everyone's records into one database, send the model to where the records are. Each hospital, for example, improves the shared model on its own records and returns only model information.
- **An analogy, and only an analogy.** Think of a multi-centre study in which each centre runs the analysis on its own records and sends a result to a coordinating centre. The likeness ends there. A meta-analysis pools effects that were estimated separately. In federated learning the centres repeatedly update one shared model.
- **Terms used below.**
  - **Model parameters**: the numbers inside a model that training adjusts. *(General background, not taken from the cited pages.)*
  - **Stochastic gradient descent (SGD)**: training by small steps, each meant to reduce the model's error on the training data. See stochastic-gradient-descent.
  - **Client**: a participant that holds local data, such as a phone or an organisation.
  - **Update**: what a client sends back, either its new parameters or the change in them.
  - **Communication round**: one cycle in which the server sends the model out, clients train, and the server applies what comes back.
  - **IID**: independently and identically distributed. In words, every client's records would look like independent random draws from one and the same population. *(The wording is general background, not taken from the cited pages.)* **Non-IID** data depart from this.
- **Why it matters for health research.** Medical data are spread over institutions. The perspective by [Rieke et al. (2020)](../sources/src-fl-digital-health-2020.md) names privacy restrictions, and the cost and business value of curated data, as obstacles to pooling. It calls anonymising, controlling access to and safely transferring such data "a non-trivial, and sometimes impossible task".

## What counts as federated learning

Rieke et al. define it this way: “FL is a learning paradigm in which multiple parties train collaboratively without the need to exchange or centralise data sets.”

**The word covers training, not only use.** Training a model centrally and then running it on local devices is a different arrangement, as [Li et al. (2020)](../sources/src-fl-challenges-2019.md) point out.

**Is a central server part of the definition?** The sources differ. The survey by [Kairouz et al. (2021)](../sources/src-fl-open-problems-2019.md) defines federated learning with a central coordinating service. It treats fully decentralised learning, in which neighbours exchange information directly, as a related setting. Rieke et al. count such peer-to-peer training as one form of federated learning. In either case, a server that combines *models* is not a central store of *data*.

**Two settings** recur in the technical papers:

| | Cross-device | Cross-silo |
|---|---|---|
| Who takes part | A large population of devices, such as phones | A smaller set of organisations or data centres |
| Availability | Intermittent; the organiser has limited control of who takes part | More reliable, with more resources |
| How data are divided | By example: each client holds different records | By example, or by feature: parties hold different variables on overlapping people |

*(Sources: Kairouz et al. and the field guide by [Wang et al. (2021)](../sources/src-fl-field-guide-2021.md). These are usual features, not rules for every system.)* A collaboration of hospitals resembles the cross-silo setting. Much of the technical work cited here has the other setting in view. FedAvg was tested on stand-ins for mobile-device tasks, Kairouz et al. discuss the cross-device case unless they say otherwise, and Wang et al. say that their practical experience is biased toward mobile-device applications.

Division by feature works differently. Kairouz et al. say that it "employs a very different training architecture", in which clients exchange intermediate results rather than model parameters. The averaging described next is for data divided by example.

For scale, Kairouz et al. give orders of magnitude for *typical cross-device* applications: 50–5000 devices in a round, 500–10000 rounds until the model converges, and 1–10 days of training. They are not specifications for every deployment, and a network of hospitals is not a cross-device application.

## How federated averaging works

One round of FedAvg has four steps:

1. The server picks a random fraction of the clients and sends them the current model.
2. Every chosen client starts from that same model and trains it on its own data with SGD, for one or more passes.
3. Each sends its new parameters to the server.
4. The server takes a weighted average of the parameters. That average is the model for the next round.

In symbols, let $`S_t`$ be the clients chosen in round $`t`$, let $`n_k`$ be the number of training examples at client $`k`$, and let $`w_{t+1}^k`$ be the parameters that client returns. Then

```math
w_{t+1}=\sum_{k\in S_t}\frac{n_k}{m_t}\,w_{t+1}^k,\qquad m_t=\sum_{k\in S_t}n_k .
```

A client with more examples therefore counts for more. If two hospitals with 900 and 100 records take part, their weights are 0.9 and 0.1 *(an invented example)*. The formula is the corrected one from the 2023 arXiv version of the paper. The conference version printed the sum over all clients, not only the chosen ones.

**The common starting point matters.** The authors averaged two models trained on digit images. When both had started from the same initial values, the average had a lower loss on the training set than either parent. When they had started separately, the average could be poor. This is an observation, not a guarantee. The paper warns that, for nonconvex problems in general, averaging parameters can give an arbitrarily bad model. *(In a nonconvex problem the error can have several separate low points; general background, not taken from the cited pages.)*

**The weights are a choice about whom the model serves.** Weighting by sample size makes every *example* count equally, so a client with more data weighs more. Equal weights per client give every *client* the same influence. Li et al. note that either choice may favour someone: devices with more data in the first case, commonly occurring groups of devices in the second. Rieke et al. advise the partners to agree before training on what counts as optimal, because the best shared model may not be the best one for each site.

### What more local training buys

FedAvg spends computation at the clients to save communication. Its baseline, FedSGD, takes only one step per client and round, using all of the client's data. The table shows how many rounds were needed to reach a fixed test accuracy when a tenth of the clients took part in each round.

| Task and target | Method | Rounds, IID split | Rounds, non-IID split |
|---|---|---|---|
| Digit images (MNIST), 99% | FedSGD | 626 | 483 |
| | FedAvg, 5 passes, batches of 10 | 20 (31.3×) | 229 (2.1×) |
| | FedAvg, 5 passes, all local data as one batch | 179 (3.5×) | 1000 (0.5×) |
| Text of Shakespeare's plays, 54% | FedSGD | 2488 | 3906 |
| | FedAvg, 5 passes, batches of 10 | 192 (13.0×) | 41 (95.3×) |

*(Selected rows of the FedAvg paper's Table 2. The figure in brackets is the paper's speed-up over FedSGD in the same column; below 1× means more rounds than FedSGD. The two tasks differ in data, model and target, so their numbers should not be compared with each other.)*

Three limits belong to this table:

- **The gain depends on the data and the settings.** In the non-IID digit split most clients saw only two digits. One FedAvg setting then needed about twice as many rounds as the baseline.
- **Non-IID data are not easier in general.** The large gain on the Shakespeare text does not show that. The authors offer only a conjecture for it, about the large local datasets of some roles.
- **Rounds are not time.** Wang et al. point out that an axis of communication rounds leaves out how much work each round contains.

More local training is not always better either. With very many local passes, the Shakespeare model could stop improving or diverge; the digit model did not get worse to the same degree.

## What makes it hard

Li et al. name four challenges that interact: communication, differences between devices, differences between datasets, and privacy. The first three follow here. Privacy has its own section.

### The data differ between clients

Kairouz et al. distinguish five ways in which clients can differ. The examples from health care are this page's own inventions.

| What differs | Invented example |
|---|---|
| The distribution of features | One hospital has older patients |
| The distribution of labels | A disease is more common at one hospital |
| The features that go with a given label | The same disease looks different on another scanner |
| The label that goes with given features | Two hospitals code the same finding differently |
| The amount of data | One hospital has far more records |

These patterns can also change over time.

Wang et al. describe one consequence, **client drift**. When clients have different local objectives, their local training can move toward different solutions. Extra local steps then save communication but can add error.

How serious is this for FedAvg? The sources stress different things:

- The FedAvg paper reports gains in rounds even on its extreme digit split, although not in every setting.
- Li et al. warn that “methods such as FedAvg can diverge in practice when the selected devices perform too many local updates”. They say this of data that are not identically distributed.
- Rieke et al. write that strategies such as FedAvg are in general prone to fail when medical data are heterogeneous. They add that recent results indicate that training is still feasible even when medical data are not uniformly distributed across institutions.

On this page's reading, these statements are compatible. The first reports particular experiments. Li et al. describe a failure that can occur. Rieke et al. describe a general tendency to fail, which does not rule out success.

The cited papers describe several responses. The list is not a ranking.

- **Hold local training near the shared model.** FedProx adds a penalty for moving away from it. Li et al. report convergence guarantees for it, on the condition that the devices' dissimilarity is bounded.
- **Correct for unequal work.** FedNova, as Wang et al. describe it, normalises local updates when clients take different numbers of steps.
- **Let models differ.** Personalisation adapts the model to each client, for example by [fine-tuning](fine-tuning.md) the shared model on local data. Kairouz et al. do not promise that this helps every client. When a global, a local or a personalised model is best remains a research question in their survey.

### Communication is costly

“Communication is a critical bottleneck in federated networks”, write Li et al. Two ways to reduce it are fewer rounds, through more local work, and smaller messages, through compression. Wang et al. add that these address different costs and can be combined. The benefit depends on the network, on the overhead of encoding and on how well training still converges.

### Not everyone takes part, or stays

Devices differ in hardware, connection and power. Only some take part in a round, and some of those drop out. Ignoring the devices that dropped out can introduce bias if dropping out is related to the data. In Li et al.'s example, devices in remote areas may drop out because of poor connections, so that the trained model favours devices with better networks. Kairouz et al. make a similar point about closing a round once the faster clients have answered.

An epidemiologist will recognise selection bias here *(this page's comparison)*. Kairouz et al. treat it mainly as a cross-device problem, since organisations are fewer and more reliable.

## Privacy: what it gives and what it does not

Federated learning by itself offers **data minimisation**: the raw records are not uploaded. Kairouz et al. state the limit plainly: “there is still no formal guarantee of privacy in this baseline federated learning model.” Li et al. give the reason: “communicating model updates throughout the training process can nonetheless reveal sensitive information”. The FedAvg paper has a simple example. For a model that works on the words present in a text, the non-zero entries of the gradient, the raw material of an update, can reveal which words a user entered.

Extra protections address different leaks:

| Protection | What it does | What it leaves open, or costs |
|---|---|---|
| **Keeping data local** | Raw records are not collected | Updates and the final model can reveal information |
| **Secure aggregation** | Under its security assumptions, the server sees only the combined update, not each client's | The combined result may itself disclose information. Li et al. note a significant extra communication cost |
| **Differential privacy** | Adds random noise, which limits what the released result discloses | More noise gives more privacy but may reduce accuracy significantly |

*(The arrangement in one table is this page's own.)* Secure aggregation and differential privacy thus answer different questions. The first hides who contributed what. The second limits what the result can reveal about any one protected unit, such as a person, and it does so with a guarantee that is expressed in numbers.

Besides the strength of the guarantee, two questions decide what a claim of differential privacy means:

- **Protection from whom?** If the server is trusted, noise can be added after the updates are combined. If it is not, each client can add noise before it sends anything. The server is not the only possible threat. For collaborations between organisations, Kairouz et al. say that a persuasive claim would usually need this second, local form, because the threat from the other participants is likely the more important one. They also describe a distributed form, which combines local processing with secure computation.
- **Protection of what?** The protected unit can be one example, all data of one person, or all data of one institution. Wang et al. warn that protection of persons may be difficult when one person's data sit in several institutions. This is a plain possibility for patients who use more than one hospital *(this page's remark)*.

On this page's reading, a statement such as "privacy is preserved" is incomplete without these answers. In the words of Kairouz et al., “Privacy is not a binary quantity, or even a scalar one.”

## The aims pull against each other

Kairouz et al. stress that improving one aim can worsen another:

- More local work saves communication but can let clients drift apart.
- Secure aggregation hides individual updates. That can hinder defences that need to inspect them, for instance against a participant who sends manipulated ones.
- Finishing rounds faster can change whose data shape the model.
- Privacy mechanisms may affect how well the model works for subgroups.

Average accuracy can hide such effects. Wang et al. note that it may conceal poor performance for some clients, and that fairness needs a stated criterion. The data needed for the check may be missing: sensitive attributes are sometimes unavailable, as Kairouz et al. point out.

## In health care

### What it can and cannot be expected to do

Rieke et al. see federated learning as a way to broaden training and validation beyond a few curated datasets, which may represent rare conditions poorly. This is a potential benefit, not a guarantee of an unbiased model. Their article is a consensus perspective, not a new experiment. It cites earlier work in which federated models performed comparably to centrally trained ones and better than models from a single institution. The source page records no effect sizes for these statements.

The same article names what federated learning does not settle by itself:

- **Data quality, bias and standardisation.** Careful study design, acquisition protocols and structured reporting remain necessary.
- **Agreement on the data.** Sites must agree on data structures, annotation and reporting protocols.
- **Inspection.** Researchers cannot freely look at all remote training records or at the cases in which the model fails.
- **Traceability.** Access history, training configurations and tuning must be traceable.

The article describes several projects of its time, among them HealthChain with four hospitals in France and the Federated Tumour Segmentation initiative with 30 committed institutions. Those are descriptions from 2020 of what the projects aimed to do, not evidence of clinical benefit.

### Governance

[Eden et al. (2025)](../sources/src-fl-governance-2025.md) reviewed the literature on governing federated learning in health care, which they searched in August 2023. In their synthesis, keeping records at home reduces the difficulty of sharing data but does not remove the need to govern privacy, ethical use, collaboration and accountability. From 39 articles they derived 34 governance mechanisms in three groups:

| Group | Number | What it covers | Examples |
|---|---|---|---|
| Procedural | 12 | Rules and processes | Contracts, common standards, monitoring and auditing |
| Relational | 10 | Interactions and capabilities | Training of stakeholders and consumers, consent, involvement of consumers |
| Structural | 12 | Responsible bodies and roles | Ethical board, data custodian, data steward |

Two of these roles are easy to confuse. A **custodian** keeps the data secure and confidential. A **steward** oversees their appropriate use.

Some tasks weigh more when data and training are both distributed. Agreements must be aligned across many parties. The sites need common standards for preparing data, and data stewards need training for local preparation and monitoring.

The authors describe limits to the evidence behind the framework. Only 7 of the 39 articles examine the governance of federated learning. The others concern machine learning or federated data networks, in which, for example, data stay at each site and others can query the metadata. Most of the 39 are conceptual, and the effectiveness of governance was seldom evaluated directly. A mechanism on the list is therefore one to consider, not one shown to be effective. A mechanism that no federated-learning article mentions is a gap in the evidence, not a sign that it can be left out.

## Common confusions

- **Federated learning and FedAvg.** The first is a setting. The second is one training procedure within it.
- **Averaging models and combining predictions.** FedAvg averages the *parameters* into one model. It does not keep several models and let them vote.
- **Unequal amounts and different distributions.** The FedAvg paper treats "unbalanced" and "non-IID" as two separate properties. The taxonomy of Kairouz et al. counts unequal amounts of data as one kind of non-IID data. Check which usage a paper follows.
- **Withdrawing data and removing their influence.** Rieke et al. discuss access that a site can revoke. The article gives no method for removing a former participant's influence from a model that is already trained.
- **Prediction and causation.** Rieke et al. discuss predictive models. Their article sets out no strategy for identifying a treatment effect.

## What the cited pages leave open

- **When is a shared model worth it?** Kairouz et al. ask under what conditions a global model improves on a local model for each client.
- **How do the protections combine?** Kairouz et al. ask how compression, secure aggregation and differential privacy can be combined efficiently when clients drop out.
- **How can manipulated updates be found** when individual updates cannot be inspected?
- **Which governance mechanisms work?** Eden et al. call for real-world studies of which ones matter, how they are carried out and with what outcomes.
- **What has changed since?** The technical papers cited here end in 2021. This page does not cover later methods.

## Connections

- [src-fedavg-2016](../sources/src-fedavg-2016.md) (grounded-in) FedAvg: The paper is the source for the name and for the basic procedure: each device trains the shared model on its own data, which never leave it, and a server averages the resulting models.
- [src-fl-challenges-2019](../sources/src-fl-challenges-2019.md) (grounded-in) Federated learning, challenges and methods: The paper is the source for what makes this training hard: sending models back and forth is slow, the devices and their data differ, and even without the raw data the messages can reveal sensitive information.
- [src-fl-digital-health-2020](../sources/src-fl-digital-health-2020.md) (grounded-in) Federated learning in digital health: The paper is the source for why medicine is interested: privacy concerns keep health data in separate places, and here several parties train together without exchanging them. It also names difficulties, such as data that differ between sites.
- [src-fl-field-guide-2021](../sources/src-fl-field-guide-2021.md) (grounded-in) Field guide to federated optimization: The paper is the source for practical advice on designing and testing the training procedure, and for client drift: participants with different data pull their copies of the model apart, which makes extra local training less useful.
- [src-fl-governance-2025](../sources/src-fl-governance-2025.md) (grounded-in) Governance of federated learning in healthcare: The review explains that training together without pooling health records still leaves ethical and privacy concerns. It describes governance in terms of procedures, relationships and organisational structures.
- [src-fl-open-problems-2019](../sources/src-fl-open-problems-2019.md) (grounded-in) Open problems in federated learning: The paper defines federated learning broadly as collaboration coordinated by a central service, including when only a few organisations train together. It also collects open problems.
- data-governance (related) Data governance: Data governance means the rules and roles that settle who may do what with data and who answers for it. Joint training without pooling the data still needs it, because several institutions must agree.
- differential-privacy (related) Differential privacy: Keeping data at home gives no formal guarantee of privacy. Differential privacy can add one: random noise limits what the shared results can reveal about any one person, often at some cost in accuracy.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: After the joint training, a participant can train the shared model a little further on its own data so that it fits them better. This extra step is fine-tuning; it may not help every participant.
- non-iid-data (related) Non-IID data: Hospitals or devices can supply data from different populations or collect observations that depend on one another. Such data are non-IID and can make joint training harder.
- secure-aggregation (related) Secure aggregation: Secure aggregation is a protection that can be added to the joint training: the server sees only the combined contribution of all participants and not what each one sent. The combined result may still reveal something.
- stochastic-gradient-descent (related) Stochastic gradient descent: Stochastic gradient descent is training by small steps, each meant to reduce the error a little. In the usual procedure every participant trains this way on its own data before the results are combined.
