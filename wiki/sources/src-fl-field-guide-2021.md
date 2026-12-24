---
title: 'A field guide to federated optimization'
type: source
tags: [FL, SGD, NLP, optimization, distributed-learning, heterogeneity, privacy]
created: 2026-10-06
last_updated: 2026-12-24
status: cross-verified
sources: [wang2021field]
citation_key: wang2021field
arxiv_id: '2107.06917'
url: https://arxiv.org/abs/2107.06917v1
year: 2021
category: nlp
architecture_family: other
paradigm: other
key_innovation: 'The guide connects federated optimization objectives and algorithm choices to realistic evaluation, privacy requirements, and deployment constraints.'
lineage: []
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-20 (mixed route: GPT ingest + Claude FIX-1): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-20-2138-src-fl-field-guide-2021.md
cross_model_verified_on: 2026-10-20
task: federated-optimization
venue: 'arXiv preprint 2107.06917v1'
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# A field guide to federated optimization (2021)

## TL;DR

Wang and colleagues explain how to formulate, design, evaluate, and analyze federated optimization algorithms under heterogeneous data, intermittent participation, communication limits, and privacy constraints. Generalized FedAvg supplies a common client/server optimization framework; simulations show why learning-rate tuning, local computation, cohort size, and the cost metric can change an apparent algorithmic advantage. This is a practical guide with illustrative experiments and a pedagogical convergence analysis, rather than a comprehensive survey or a universal ranking of algorithms (Abstract; §§1, 4, 6, 8).

## 🎓 For the newcomer

**Intuition.** Federated learning keeps training data at its originating clients and coordinates their work through a server. A client can train locally before sending an update, but different clients may pull the model in different directions. The useful question is therefore not just whether loss decreases: it is whether the chosen objective, updates, sampling, and evaluation fit the actual system and intended users (§§1–4).

**Prerequisites.** Start with [federated-learning](../concepts/federated-learning.md) (the distributed learning setting), stochastic-gradient-descent (noisy gradient-based updates), distributed-optimization (coordinating optimization across clients), and non-iid-data (different local data distributions). [Language models](../concepts/language-model.md) and [convolution](../concepts/convolution.md) help with the text and image examples; the guide is not restricted to either model type.

**Analogy, not an identity.** Imagine hospitals refining a shared prediction model locally and returning model changes to a coordinator. Hospitals with different case mixes, data volumes, hardware, or participation patterns may contribute differently, so the weighting and evaluation target need explicit choices. This illustrates cross-silo optimization; it is not inverse-variance meta-analysis, a causal-effect estimator, or evidence of clinical effectiveness. The guide's experiments use image and text tasks, and much of its deployment experience concerns mobile devices (§§1.2, 2, 4, 8).

**Why it mattered.** The guide gives researchers a way to connect optimization experiments with the constraints that determine whether an algorithm can be used. It emphasizes client/server tuning, meaningful communication budgets, and compatible privacy and system designs, instead of treating an asymptotic convergence rate or a single accuracy curve as sufficient evidence (§§4–6, 8).

## Background

**Source and version boundary.** The [official arXiv record](https://arxiv.org/abs/2107.06917v1) confirms the title, first author Jianyu Wang, and submission on 14 July 2021. This page uses the owner-supplied v1 PDF, 88 PDF pages including Appendices A–D. The complete annotation-safe text was read, with visual checks of the reported algorithm, figures, table, and selected equations. The publication year and citation key both use 2021. The NLP navigation category is retained from the registry; the guide also covers vision tasks and optimization across learning problems. `architecture_family: other` and `paradigm: other` describe a methods guide, not an invented network architecture or a claim that FL has one learning paradigm.

The authors explicitly distinguish this guide from a literature review, comprehensive survey, or state-of-the-art benchmark. Their examples are representative and influenced by popularity and author familiarity. They also disclose that practical experience is biased toward mobile-device applications, with some system data drawn from Google's federated learning system (§1, p. 5; §8).

Cross-device FL usually involves a large population of intermittently available devices and limited control of participation. Cross-silo FL usually involves a smaller set of organizations with more reliable availability and resources. Algorithms requiring persistent client state are often more suitable for cross-silo use; the distinction is a design constraint, not a rule that every system in either category behaves identically (§1.2).

## Method

### Formulate the objective before choosing the algorithm

The population objective uses model parameters $`x\in\mathbb{R}^d`$, a distribution $`\mathcal{P}`$ over clients, local distribution $`\mathcal{D}_i`$, and local loss $`f_i`$ (§2, Eq. (1), p. 8):

```math
F(x)=\mathbb{E}_{i\sim\mathcal{P}}[F_i(x)],\qquad
F_i(x)=\mathbb{E}_{\xi\sim\mathcal{D}_i}[f_i(x,\xi)].
```

For finite clients and datasets, the empirical-risk formulation is (§2, Eq. (2)):

```math
F^{\mathrm{ERM}}(x)=\sum_{i=1}^{M}p_iF_i^{\mathrm{ERM}}(x),\qquad
F_i^{\mathrm{ERM}}(x)=\frac{1}{|\mathcal{D}_i|}\sum_{\xi\in\mathcal{D}_i}f_i(x,\xi),\qquad
\sum_{i=1}^{M}p_i=1.
```

Setting $`p_i=|\mathcal{D}_i|/\sum_{i=1}^{M}|\mathcal{D}_i|`$ produces the empirical objective for the union of local datasets. Equal-client weights instead give clients equal influence. For cross-device population generalization, held-out clients can be appropriate; for cross-silo generalization, held-out examples within each silo can be appropriate. These choices answer different questions (§§2, 4.2.1).

### Generalized FedAvg: separate client and server optimization

At round $`t`$, the server selects $`S^{(t)}`$ and sends $`x^{(t)}`$. Each selected client initializes $`x_i^{(t,0)}=x^{(t)}`$, takes $`\tau_i`$ local updates with `ClientOpt` and learning rate $`\eta`$, then returns its model change. Algorithm 1 defines (§2.2, p. 10):

```math
\Delta_i^{(t)}=x_i^{(t,\tau_i)}-x_i^{(t,0)},\qquad
\Delta^{(t)}=\frac{\sum_{i\in S^{(t)}}p_i\Delta_i^{(t)}}{\sum_{i\in S^{(t)}}p_i},\qquad
x^{(t+1)}=\mathop{\mathrm{ServerOpt}}\nolimits(x^{(t)},-\Delta^{(t)},\eta_s,t).
```

The **negative** aggregated change is the server's pseudo-gradient. With SGD at both levels and $`\eta_s=1.0`$, this recovers original FedAvg. The guide credits the generalized FedOpt framework to Reddi et al. [211]; it does not claim to introduce it. Client learning rate $`\eta`$ and server learning rate $`\eta_s`$ are distinct controls, and the normalization uses this round's selected clients (§2.2).

### Design for the system and heterogeneity

- **Communication:** Multiple local steps, message compression, and smaller participating cohorts address different costs and can be combined. Their benefits depend on encoding overhead, latency, bandwidth, and convergence, rather than transmitted bits alone (§3.1.2).
- **Client drift:** With different local objectives, local updates can move toward different minima. More local work can therefore trade communication savings for additional optimization error (§§3.1.3, 6).
- **Objective inconsistency:** Sampling, aggregation weights, unequal local-step counts, and client adaptivity can alter the effective objective. The guide discusses FedNova's normalization of local updates as one response to unequal local work; it does not promise that arbitrary weighting remains correct (§3.2.4).
- **Optimizer state:** Server momentum/adaptivity can avoid adding client communication or state costs. Stateful control variates such as the SCAFFOLD implementation discussed here require persistent client information; Mime and FedPA illustrate alternative designs for stateless clients (§§3.2.1–3.2.2).
- **Local regularization:** FedProx penalizes distance from the current global model; FedDane, FedPD, and FedDyn illustrate other surrogate objectives with different computation, communication, and state requirements. Their theoretical and empirical benefits are not interchangeable (§3.2.3).
- **Aggregation:** Coordinate-wise weight averaging can mishandle the permutation symmetry of neural networks. Neuron-matching approaches are discussed as alternatives, with architecture and implementation constraints (§3.2.4).

These are examples from prior work explained by the guide; this page reports the guide's account of each method, not the original papers' claims.

### Evaluate the intended use case

The recommendations in §4 include jointly tuning client and server learning rates; using suitable held-out data; comparing performance within realistic communication budgets; tuning local work and cohort size; reporting the evaluation metric; and controlling client-sampling randomness. The paper recommends comparisons with the same pseudo-random client sequence and examining variation across seeds (§4.2.6).

A communication-round axis omits differences in work per round. The guide also plots total examples processed and estimates deployment time. Synthetic convex problems, artificial label partitions, and shuffled-client data can isolate mechanisms, but their results do not establish performance on realistic federated data (§§4.3, 5.3).

For deployment, the guide recommends proxy-data simulations that reflect client clustering, dataset-size distributions, and relevant sequence lengths. Direct inspection and manual labeling of private on-device examples may be unavailable; alternative supervision and federated analytics can help characterize data and model behavior. It also describes useful simulation-framework capabilities: platform independence, expressive communication primitives, scalability in the relevant setting, and extensibility. These are design recommendations, not a claim that a particular framework or simulation guarantees deployment success (§§5.5–5.6).

### A bounded theoretical explanation, including Appendix D

The simple analysis assumes finite equally weighted clients, full participation, the same $`\tau`$ local SGD steps per client, constant $`\eta`$, server step size 1.0, convex $`L`$-smooth local objectives, unbiased stochastic gradients with bounded variance $`\sigma^2`$, and a uniform local/global gradient-difference bound $`\zeta`$. The proof also uses independence across clients when bounding the stochastic term (§6.1.1; Appendix D.1, p. 87).

The shadow sequence $`\bar{x}^{(t,k)}=M^{-1}\sum_i x_i^{(t,k)}`$ behaves like perturbed SGD because gradients are evaluated at separate client iterates. For $`\eta\leq1/(4L)`$, Theorem 1 bounds the averaged suboptimality (§6.1.2, p. 41, Eq. (15)):

```math
\mathbb{E}\left[\frac{1}{\tau T}\sum_{t=0}^{T-1}\sum_{k=1}^{\tau}
\bigl(F(\bar{x}^{(t,k)})-F(x^\star)\bigr)\right]
\leq \frac{D^2}{2\eta\tau T}+\frac{\eta\sigma^2}{M}
+4\tau\eta^2L\sigma^2+18\tau^2\eta^2L\zeta^2,
```

where $`D=\|\bar{x}^{(0,0)}-x^\star\|`$. Lemma 1 separates per-round progress from client deviation; Lemma 2 bounds the latter. Appendix D derives the progress relation using smoothness, convexity, and a variance bound, then controls pairwise client divergence and telescopes the inequalities. Its final drift bound is (§6.1.2; Appendix D.2, Eq. (30), p. 88):

```math
\mathbb{E}\left[\|x_i^{(t,k)}-\bar{x}^{(t,k)}\|^2\mid\mathcal{F}^{(t,0)}\right]
\leq18\tau^2\eta^2\zeta^2+4\tau\eta^2\sigma^2.
```

The analysis explains why heterogeneity can amplify the cost of local steps. The guide discusses extensions to sampling, nonconvex objectives, and other optimizers separately, and compares local SGD with large-batch synchronous SGD. It explicitly does not establish that local updates are universally superior (§§6.1.3–6.2).

### Privacy, robustness, fairness, and personalization

Keeping raw data local is data minimization; updates can still reveal information. Secure aggregation hides individual inputs to federated sums, while differential privacy supplies a quantified guarantee under a specified privacy unit and trust model. Central and local DP differ in whom the guarantee protects against. The guide discusses privacy for examples, users, or silos and warns that user-level protection is difficult when one person's data occur in multiple institutions (§7.1).

Robust aggregation must handle heterogeneous honest clients as well as corrupted updates, and must remain compatible with privacy primitives. Fairness requires a stated criterion; average accuracy can conceal poor performance for client subsets. Personalization can use persistent client state or stateless local adaptation, but it is discussed as a possible response to competing privacy, robustness, and fairness goals, not a guaranteed solution (§§7.2–7.5).

## Results

### Four simulated datasets and their model settings

The experiments illustrate evaluation principles, rather than a comprehensive benchmark. The following specifications come from §4.1 and Appendices A–B (pp. 22–23, 78–80).

| Dataset | Data and federation in this source | Model/task |
|---|---|---|
| GLD-23k | 23,080 training images, 203 landmark labels, 233 clients; centralized test set of 1,959 examples. Clients are image contributors; this is a subset of GLD-160k. | Landmark classification with modified MobileNetV2. |
| GLD-160k | 164,172 training images, 2028 landmark labels, 1,262 clients; centralized test set of 19,526 images. Natural contributor-based, imbalanced federation. | Landmark classification with modified MobileNetV2. |
| Stack Overflow | 342,477 training clients, 38,758 validation clients, 204,088 test clients. Training examples precede 2018-01-01 UTC; test examples follow that date. Validation examples have no date restriction and are held out from training and testing. | Next-word prediction with a modified 3-layer Transformer. |
| CIFAR-10 | 50,000 training and 10,000 test examples, 10 labels, images of $`32\times32\times3`$. Training data are artificially partitioned across 10 clients with 5000 images each using Dirichlet parameter $`\alpha=1`$. All 10 clients participate each round. | Classification with modified ResNet-18. |

Landmark and CIFAR models replace batch normalization with group normalization, using two groups. The Landmark models omit dropout (probability 0). The Stack Overflow model uses token embedding dimension 96, FFN hidden dimension 1536, 8 attention heads with 12-dimensional query/key/value vectors, ReLU, and dropout rate 0.1 (Appendix B.2).

For Landmark and Stack Overflow, a subset of clients is sampled uniformly without replacement within a round and with replacement across rounds. Local work in these experiments is specified by epochs $`E`$ over each client's dataset; unequal data sizes mean equal epochs do not imply equal local-step counts. Unless otherwise specified, $`E=1`$. In §4's experimental notation, $`M`$ denotes sampled cohort size; in §2 and the finite-client proof, it denotes total clients. These uses should not be conflated (§§4.1, 6.1.1).

### Identify the example algorithms without turning them into a ranking

Appendix B.1 reveals the names deliberately hidden in §4:

| Label | Algorithm | Client optimizer | Server optimizer and fixed settings |
|---|---|---|---|
| A | FedAvg | SGD | SGD; client and server learning rates varied. |
| B | FedAvgM | SGD | SGD with momentum parameter 0.9. |
| C | FedAdam | SGD | Adam with $`\beta_1=0.9`$, $`\beta_2=0.99`$, $`\epsilon=0.001`$. |

All three have the same client computation and communication per round under the matched experimental settings. Server optimization differs. The purpose of hiding names was to focus on evaluation practice, not to determine the generally best method (§4.1; Appendix B.1).

### What the illustrative experiments show

- **Tuning matters:** Figure 1 selects learning rates using validation accuracy and plots test accuracy. Its shading is the gap between the best and second-best configurations, not a confidence interval. Figure 2 shows validation accuracy at training round 2000 across a joint learning-rate grid; the prose on p. 25 calls it test accuracy, but the caption and plot labels identify validation accuracy. This page follows that explicit metric labeling (§§4.2.1–4.2.2).
- **The budget changes the comparison:** Figure 3 compares GLD-23k over 1000, 5000, and 20,000 rounds. The authors describe different relative performance at different horizons and similar performance after sufficiently many rounds. Its configurations are selected by final **test** accuracy: this illustrates capacity under an idealized procedure, not practical held-out validation tuning (§4.2.3).
- **Local work has two costs:** Figures 4–5 vary $`E`$ over 2, 4, 8, 16. The paper notes that $`E=16`$ entails 8× the work of $`E=2`$ per client; on GLD-23k, larger $`E`$ can consume more examples to reach comparable accuracy. Figure 6 shows that the same conclusion is not identical for CIFAR-10 (§4.2.4).
- **Cohort size changes work as well as variance:** Figures 7–8 use GLD-160k cohorts $`M\in\{10,40,80\}`$. Increasing $`M`$ improves accuracy at fixed rounds in the illustrated settings, while the example-count view gives a different efficiency comparison. The captions specify different learning rates for Figures 7 and 8, so they should not be read as precisely the same runs replotted (§4.2.5).
- **Appendix C extends these examples:** Figures 11–13 contrast tuning-set choices and learning-rate sensitivity. Figures 14–19 extend communication-budget, epoch, and cohort analyses to Stack Overflow and GLD-23k. Captions for Figures 14–16 and 19 call the metric validation accuracy, while the visible axes say test accuracy; the metric discrepancy remains unresolved here. Figure 14's caption gives 1000 rounds for its right panel, while its axis extends to 1400. These figures are retained as labeled illustrations, without transcribing disputed metric values or resolving the inconsistency by inference (Appendix C.1, pp. 80–83).

### Communication and estimated execution time

Table 1 gives per-round message sizes $`2d`$ for FedAvg, FedAdam/FedYogi, and FedPA, $`4d`$ for SCAFFOLD, and $`4d/3d`$ for Mime/MimeLite. In this communication-cost notation, $`d`$ denotes message size in bits, distinct from the parameter dimension in §2. These are the source's cost expressions, not measured universal runtime ratios (§5.3, p. 35). Compression, secure aggregation, device memory, stragglers, and eligibility policies can alter practical costs (§§5.1–5.2).

The basic cross-device execution model estimates (§5.4, Eq. (9), p. 36):

```math
T_{\mathrm{round}}(\mathcal{A})=T_{\mathrm{comm}}(\mathcal{A})+T_{\mathrm{comp}}(\mathcal{A}),\qquad
T_{\mathrm{comm}}(\mathcal{A})=\frac{S_{\mathrm{down}}(\mathcal{A})}{B_{\mathrm{down}}}
+\frac{S_{\mathrm{up}}(\mathcal{A})}{B_{\mathrm{up}}},
```

```math
T_{\mathrm{comp}}(\mathcal{A})=\max_{j\in\mathcal{D}_{\mathrm{round}}}T_{\mathrm{client}}^j+T_{\mathrm{server}}(\mathcal{A}),\qquad
T_{\mathrm{client}}^j(\mathcal{A})=R_{\mathrm{comp}}T_{\mathrm{sim}}^j(\mathcal{A})+C_{\mathrm{comp}}.
```

Here $`S_{\mathrm{down}},S_{\mathrm{up}}`$ are communication sizes, $`B_{\mathrm{down}},B_{\mathrm{up}}`$ bandwidths, $`T_{\mathrm{sim}}^j`$ simulated client computation time, and $`T_{\mathrm{server}}`$ server computation time. Estimates based on selected Google production tasks are $`B_{\mathrm{down}}\sim0.75`$ MB/secs, $`B_{\mathrm{up}}\sim0.25`$ MB/secs, $`R_{\mathrm{comp}}\sim7`$, and $`C_{\mathrm{comp}}\sim10`$ secs (Eq. (10)). The authors stress their rough scale and possible large variance; the simplified model is not designed to characterize straggler effects or client behavior.

Figure 9 demonstrates that greater local work can look faster in communication rounds but slower in estimated training time. Appendix C.2 supplies the corresponding Algorithm C GLD-23k example and Stack Overflow examples. Figures 21–22 use a fixed set of 10,000 randomly selected test examples. These are model-based timing comparisons, not direct measurements of those training runs on deployed devices (§5.4; Appendix C.2).

## Figures

**[figure-extract-deferred]** Standalone crops and a figure manifest are deferred for backfill; no images are reproduced here. Descriptions below use the source captions, with in-figure labels identified separately where relevant. All 22 figures, Table 1, and Algorithm 1 were checked on annotation-safe full-page renders. Exact graph values are not estimated from curve pixels.

Source for all deferred figures: Wang et al. (2021), *A Field Guide to Federated Optimization*, arXiv:2107.06917v1, Figures 1–22.

| Figure / PDF page | Content and reading boundary |
|---|---|
| 1 / 24 | Stack Overflow test accuracy for A/B/C; validation-selected learning rates, with best/second-best configuration gaps. |
| 2 / 24 | Joint client/server learning-rate grid; caption and in-figure color bars identify validation accuracy at round 2000. |
| 3 / 25 | GLD-23k comparison across communication budgets; caption identifies test-based configuration selection. |
| 4 / 26 | Local epochs for A/C on GLD-23k versus communication rounds. |
| 5 / 26 | Local-epoch comparison versus examples processed; caption notes that joint learning-rate/epoch tuning may improve results. |
| 6 / 27 | CIFAR-10 A, comparing rounds and processed examples under different local epochs. |
| 7 / 28 | GLD-160k A/C cohort-size comparison versus rounds. |
| 8 / 28 | GLD-160k A/C versus processed examples; learning-rate settings differ from Figure 7's caption. |
| 9 / 37 | GLD-23k A versus rounds and estimated time; timing uses the basic execution model. |
| 10 / 78 | GLD-23k dataset statistics. In-figure labels separately identify examples per label/client, labels per client, and test examples per label. |
| 11 / 80 | Stack Overflow test curves with learning rates selected using training, validation, or test accuracy; test selection is explicitly described as impractical. |
| 12 / 80 | CIFAR-10 test-accuracy learning-rate grids; sensitivity illustrations, not practical test-set tuning advice. |
| 13 / 81 | GLD-23k test-accuracy learning-rate grids, with the same tuning limitation. |
| 14 / 81 | Stack Overflow communication-budget comparison; caption/axis metric labels and right-panel horizon disagree, as disclosed in Results. |
| 15 / 81 | Stack Overflow A/C local epochs versus rounds; caption says validation, axes say test. |
| 16 / 82 | Stack Overflow C local epochs versus rounds/examples; caption says validation, axes say test. |
| 17 / 82 | GLD-23k A/C cohort size versus rounds; in-figure legends give 10, 20, 60 clients. |
| 18 / 82 | GLD-23k A/C cohort size versus processed examples; same cohort values in the legends. |
| 19 / 83 | Stack Overflow A/C cohort size versus rounds; legends give 50, 100, 200 clients; caption says validation, axes say test. |
| 20 / 84 | GLD-23k C local epochs versus rounds and estimated training time. |
| 21 / 84 | Stack Overflow A timing comparison on the caption's fixed 10,000-test-example subset. |
| 22 / 85 | Stack Overflow C timing comparison on the caption's fixed 10,000-test-example subset. |

## Key innovation

The contribution is a practical framework for reasoning about federated optimization: start from the objective and application setting, compare algorithms under specified constraints, and connect numerical optimization to system and privacy requirements. The generalized FedAvg examples, empirical contrasts, and elementary proof make these choices concrete; the authors do not present the guide as introducing the cited algorithms or new theoretical results (§§1, 8).

## Lineage

**No parent**: This paper is a review or commentary, and none of its sources is a parent.

**Line of research**

- Convergence proof shown for FedAvg: techniques credited to previous literature, seven works cited together [138, 142, 237, 260, 270, 271, 289], among them SCAFFOLD (Karimireddy, 2020) and Local SGD (Stich, 2019).

## Connections

- [src-fedavg-2016](src-fedavg-2016.md) (reviews) FedAvg: The guide explains how federated averaging trains in rounds and describes a generalised version, proposed by Reddi and colleagues, in which clients and the server have separate rules for updating the model. It also gives a simple proof that the basic algorithm converges, that is, comes close to the best solution under stated assumptions.
- [src-fl-open-problems-2019](src-fl-open-problems-2019.md) (reviews) Open problems in federated learning: The guide presents the work’s broader definition of federated learning and points readers to its sections on learning settings, optimisation methods and open problems, privacy, robustness, fairness and system challenges.
- [src-adam-2014](src-adam-2014.md) (uses) Adam: In the guide's FedAdam example, the server uses Adam, an adaptive optimisation method, to update the shared model based on the combined changes from clients.
- [src-mobilenet-2017](src-mobilenet-2017.md) (uses) MobileNets: The guide trains a modified MobileNetV2, the second version of MobileNet, to label landmark images divided among clients by their contributor. This is one of the simulations with which it illustrates its advice on evaluating federated algorithms.
- [src-resnet-2015](src-resnet-2015.md) (uses) ResNet: The guide trains a ResNet, with its normalisation layers exchanged for another kind, to label images that are divided among simulated clients. This is one of the simulations with which it illustrates its advice on evaluating federated algorithms.
- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: The guide trains a modified Transformer to predict the next word in posts from an online forum. This is one of the simulations with which it illustrates its advice on evaluating federated algorithms.
- distributed-optimization (applies) Distributed optimization: The guide treats federated learning as a distributed optimisation problem with constraints of its own: in conventional distributed optimisation one party divides the data among the workers, whereas here the data stay with the clients that typically produced them.
- [federated-learning](../concepts/federated-learning.md) (applies) Federated learning: Federated learning, in which several clients solve a learning problem together under a central server while each keeps its raw data, is the guide's subject: it advises how to formulate, design, evaluate and analyse the optimisation algorithms for it.
- non-iid-data (applies) Non-IID data: Data whose distribution differs from client to client are one of the main difficulties the guide deals with: training on them locally lets the clients' models drift apart, and the guide recommends designing algorithms that allow for such differences.
- differential-privacy (related) Differential privacy: The guide describes differential privacy, a guarantee that makes it hard to tell from a result whether a particular item was in the data. It explains how limiting the clients' updates and adding noise provides it, often at some cost in accuracy.
- [language-model](../concepts/language-model.md) (related) Language model: Language models are among the guide's examples: it mentions one trained by federated learning for a mobile keyboard, and in its own simulations it trains a model to predict the next word in posts from an online forum.
- personalization (related) Personalization: The guide describes personalisation as adapting a model to each client’s data when a single shared model may serve individual users poorly.
- secure-aggregation (related) Secure aggregation: The guide describes secure aggregation, which lets the server average the clients' updates without seeing any single one, and warns that algorithms which combine updates in ways that sums cannot express do not work with it.

## Common confusions

- **FL versus an optimizer:** Federated learning is a setting; FedAvg, FedAvgM, and FedAdam are algorithm choices within it.
- **The guide versus FedOpt's origin:** Algorithm 1 is credited to Reddi et al. [211], not introduced by this guide.
- **Local epochs versus local steps:** Equal epochs over unequal local datasets produce unequal numbers of updates (§4.1).
- **An objective versus its implementation:** Sampling and aggregation weights must be considered together; naive unequal local work can change the effective objective (§3.2.4).
- **Communication rounds versus total cost:** The cost per round varies with local work, cohort size, message size, and system conditions (§§4–5).
- **Accuracy versus fairness:** The examples' sample-weighted accuracy can hide client imbalance; client averages, distributions, and minimum performance answer different questions (§§4.2.6, 7.3).
- **Figure shading versus sampling uncertainty:** Figure 1's band is a best/second-best configuration gap, not a confidence interval.
- **Data locality versus guaranteed privacy:** Updates can leak information. Secure aggregation and differential privacy impose separate constraints (§7.1).
- **A convex proof versus deployed deep learning:** Theorem 1 uses explicit assumptions and bounds an averaged shadow-iterate objective gap; it is not a guarantee of test accuracy or deployment time (§6).
- **Personalization versus guaranteed resolution of tensions:** Personalization is discussed as a promising approach, not proof that privacy, robustness, and fairness all follow (§§7.4–7.5).

## Glossary terms

- **Client:** A participating entity holding local data, such as a device or silo.
- **Cross-device FL:** Learning across a large, intermittently available device population.
- **Cross-silo FL:** Collaborative learning across organizations or data silos.
- **Cohort:** Clients participating in a communication round, $`S^{(t)}`$.
- **Client drift:** Local iterates move toward different local minima under heterogeneous objectives.
- **Pseudo-gradient:** Here, $`-\Delta^{(t)}`$, supplied to the server optimizer.
- **Objective inconsistency:** An implemented algorithm effectively optimizes a surrogate differing from the intended global objective.
- **Stateless client:** A client not required to retain algorithm state between rounds.
- **Shadow sequence:** The average of local iterates used in the simple convergence analysis.
- **Secure aggregation:** A protocol for computing federated sums without revealing individual inputs to the server.
- **Privacy unit:** The protected contribution, such as an example, a user's entire data, or a silo's data.
- **Personalization:** Adapting or learning models for individual clients rather than requiring one model to serve all clients identically.

## Quotes

- “we strongly recommend tuning both learning rates.” — PDF p. 24, §4.2.2; client and server rates.
- “The goal for this guide is not to be a literature review” — PDF p. 5, §1; opening clause of the authors' scope statement.

## Open Questions

- How can simulations faithfully model biased, time-varying client availability and deployment constraints, especially when uniform sampling is unrealistic (§§5.6, 6.2.3)?
- How should privacy, weighting, and optimization be co-designed when the eligible population is unknown or dynamic (§§3.1.4, 7.1.2)?
- Which evaluation metrics capture useful client-level fairness while remaining compatible with privacy and system constraints (§§4.2.6, 7.3)?
- How can communication-limited theory explain empirically useful local updates in nonconvex settings (§6.2.3)?
- What is the intended metric in Appendix C's figures whose captions and axes disagree, and the intended right-panel horizon in Figure 14? Resolving those source inconsistencies would require the authors' experiment records or clarification; this page does not guess.
- For a hospital collaboration, what are the intended objective weights, generalization population, privacy unit, and participation constraints? This is an application question motivated by the guide, not a clinical result demonstrated by its experiments.
