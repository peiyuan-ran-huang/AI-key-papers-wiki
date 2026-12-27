---
title: 'Communication-efficient learning of deep networks from decentralized data (FedAvg)'
type: source
tags: [FL, SGD, NLP, distributed-learning, optimization, communication-efficiency]
created: 2026-10-06
last_updated: 2026-12-27
status: cross-verified
sources: [mcmahan2017communication]
citation_key: mcmahan2017communication
arxiv_id: '1602.05629'
url: https://proceedings.mlr.press/v54/mcmahan17a.html
year: 2017
category: nlp
architecture_family: other
paradigm: other
key_innovation: 'FedAvg trades additional local SGD computation for fewer communication rounds by repeatedly averaging locally trained models on a central server.'
lineage: [mcdonald2010perceptron, povey2015averaging, chen2016syncsgd]
audit_scope: facts-and-teaching
audited_on: 2026-10-20
audited_by: paper-audit-v0.20.0
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-20
task: federated-optimization
venue: 'AISTATS 2017, PMLR 54:1273–1282'
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Communication-efficient learning of deep networks from decentralized data (FedAvg, 2017)

## TL;DR

FedAvg trains a shared model while leaving each client's training data on that client: selected clients start from the current global parameters, perform local SGD, and return parameters for server-side averaging. McMahan and colleagues show substantial reductions in communication rounds across image-classification and language-modeling experiments, with gains that depend on the data partition and training settings. Keeping raw data local does not itself provide a formal privacy guarantee, and excessive local training can harm convergence.

## 🎓 For the newcomer

**Intuition.** Sending a message after every small training step is expensive when devices have slow or intermittent connections. FedAvg lets each participating device do several steps of useful work before sending its model back. The server combines these models, then distributes the resulting shared model for another round. All participants in a round start from the same parameters; the method is not arbitrary averaging of independently initialized networks (PMLR PDF pp. 2–4).

**Prerequisites.** Understand stochastic-gradient-descent (small gradient-based steps to reduce training loss), distributed-optimization (computation spread across clients), [federated-learning](../concepts/federated-learning.md) (training without collecting the local datasets centrally), and [language models](../concepts/language-model.md) (predicting text). [Convolution](../concepts/convolution.md) is useful for the image experiments; it is not a requirement that FedAvg use a CNN.

**Analogy, not an identity.** Imagine collaborating hospitals starting from the same prediction model. Each hospital refines that model on its own records, then sends parameter values to a coordinator that forms a weighted average and starts the next round. This illustrates the local-training/server-aggregation mechanism. It is not pooling regression estimates by inverse-variance meta-analysis, and the paper's experiments concern mobile-device proxy tasks, not a validated hospital or epidemiological application. Different local populations and unequal dataset sizes remain important; averaging does not remove them (PMLR PDF pp. 2–4).

**Why it mattered.** The paper formulates communication-constrained learning from decentralized mobile data and supplies a practical iterative model-averaging algorithm with an extensive empirical evaluation. Its contribution is the training procedure and evaluation, rather than a new CNN or LSTM architecture. The scope includes both image and language tasks despite this page's NLP navigation category (PMLR PDF pp. 1, 5–8).

## Background

**Source and version boundary.** H. Brendan McMahan, Eider Moore, Daniel Ramage, Seth Hampson, and Blaise Agüera y Arcas authored this paper at Google. The [publisher record](https://proceedings.mlr.press/v54/mcmahan17a.html) identifies AISTATS 2017, PMLR 54:1273–1282; that publication year is used for both `year` and `mcmahan2017communication`. The existing slug retains the 2016 preprint year. The [arXiv record](https://arxiv.org/abs/1602.05629v4) identifies first submission on 17 February 2016 and v4 on 26 January 2023, with a FedAvg pseudocode correction. A conference DOI is not supplied by the publisher citation record; this page uses its verified URL and the arXiv identifier.

The primary evidence is the owner-supplied PMLR main PDF (10 PDF pages) and official supplementary PDF (1 PDF page, Appendix A). The separately identified arXiv v4 PDF has 11 PDF pages, including Appendix A. Its `_Suppl-arxiv-v4` filename is a safe-reader routing name; the file is a revised full paper, not the publisher's supplementary document. All three were read in full through annotation-stripped extracts. Results below use PMLR and its official supplement; v4 is used explicitly for the Algorithm 1 erratum.

Federated optimization here differs from a typical data-center setting in four ways: local data are non-IID, client dataset sizes are unbalanced, clients are numerous, and communication is limited. The controlled experiments assume a fixed set of clients, fixed local datasets, and synchronous rounds with randomly selected participants. Changing datasets, availability correlated with data, unresponsive clients, and corrupted updates are identified as deployment issues beyond the work's scope (PMLR PDF p. 2).

The privacy argument is data minimization: local training examples are not uploaded, but model updates still carry information. The paper explicitly says some trust in the coordinating server is required; its sparse bag-of-words example explains that nonzero gradients can reveal words entered by a user. Differential privacy and secure multiparty computation are discussed as routes toward stronger guarantees, not provided by plain FedAvg itself (PMLR PDF pp. 1–2, footnote 1, p. 8).

## Method

### Objective and notation

There are $`K`$ clients, $`n`$ training examples overall, and model parameters $`w\in\mathbb{R}^d`$. Client $`k`$ holds the index set $`\mathcal{P}_k`$, with $`n_k=|\mathcal{P}_k|`$. The finite-sum objective and its client decomposition are (PMLR PDF p. 3, Eq. (1) and following display):

```math
\min_{w\in\mathbb{R}^d} f(w),\qquad
f(w)=\frac{1}{n}\sum_{i=1}^{n}f_i(w)
=\sum_{k=1}^{K}\frac{n_k}{n}F_k(w),\qquad
F_k(w)=\frac{1}{n_k}\sum_{i\in\mathcal{P}_k} f_i(w).
```

Typically $`f_i(w)=\ell(x_i,y_i;w)`$. Non-IID local data mean a client's $`F_k`$ need not approximate the global objective $`f`$ well. The objective weights examples equally through the factors $`n_k/n`$; it is not an equal-client objective when client dataset sizes differ.

### FedSGD and local computation

For the full-participation example $`C=1`$, FedSGD computes $`g_k=\nabla F_k(w_t)`$ and applies

```math
w_{t+1}=w_t-\eta\sum_{k=1}^{K}\frac{n_k}{n}g_k.
```

Equivalently, each client takes one full-local-data gradient step and the server averages the resulting parameters. FedAvg extends this construction by doing more local steps before averaging (PMLR PDF p. 4).

| Control | Paper's meaning |
|---|---|
| $`C`$ | Fraction of clients participating in each round. |
| $`E`$ | Number of local training passes, or epochs, in a round. |
| $`B`$ | Local minibatch size; $`B=\infty`$ treats all local data as one batch. |
| $`\eta`$ | Learning rate. |

Each selected client begins with $`w_t`$, partitions its data into minibatches, repeats local training for $`E`$ epochs, and takes $`w\leftarrow w-\eta\nabla\ell(w;b)`$ for each minibatch $`b`$. The server then averages returned models and starts the next round. The endpoint $`E=1,B=\infty`$ is FedSGD. The paper writes local work as $`u_k=E n_k/B`$ and expected work as $`u=En/(KB)`$ (PMLR PDF pp. 4–6). Algorithm 1 also defines $`m=\max(C\cdot K,1)`$: the reported $`C=0`$ settings mean one client, not no clients.

### Explicit Algorithm 1 erratum

The PMLR Algorithm 1 selects a set $`S_t`$ and updates only its participants, but prints the aggregation as $`\sum_{k=1}^{K}(n_k/n)w_{t+1}^k`$ (PMLR PDF p. 5). This page does not silently treat that line as the corrected partial-participation formula.

**Revision evidence, arXiv v4.** Algorithm 1 explicitly introduces

```math
m_t=\sum_{k\in S_t}n_k,\qquad
w_{t+1}=\sum_{k\in S_t}\frac{n_k}{m_t}w_{t+1}^k.
```

Its footnote says: “Earlier versions of this paper incorrectly indicated summation over all K clients here.” Thus the corrected aggregation weights are normalized over the samples held by this round's selected clients (v4 PDF p. 5, Algorithm 1, footnote 4). $`m`$ counts selected clients; $`m_t`$ counts their examples. Neither is the global sample count $`n`$. The full-participation FedSGD display above remains separately labeled.

### Why averaging is plausible, and its limits

Figure 1 tests averaging two MNIST models initialized independently versus from a common seed. With common initialization, parameter averaging lowers loss on the full training set relative to the parent models; averaging independently initialized models can be poor. Every FedAvg round uses a shared starting model. This is empirical motivation, not a general guarantee for nonconvex objectives: the paper explicitly warns that parameter averaging can produce an arbitrarily bad model in that general setting (PMLR PDF p. 4).

## Results

### Experimental scope and measurement

The study covers five model architectures and four datasets (PMLR PDF pp. 1, 5–8):

| Task/model | Model and data specification |
|---|---|
| MNIST 2NN | Two hidden layers of 200 units; 199,210 parameters. IID partition: 100 clients, 600 examples each. Pathological non-IID partition: label-sorted data, 200 shards of 300 examples, 2 shards per client; most clients see only two digits. Both partitions are balanced. |
| MNIST CNN | Two 5x5 convolutions, 32 then 64 channels, each followed by 2x2 max pooling; a 512-unit fully connected layer and softmax; 1,663,370 parameters. Uses the same MNIST partitions. |
| Shakespeare character LSTM | 1146 clients defined by speaking role in a play; first 80% of each role's lines for training, last 20% for testing, rounded up to at least one test line. Training/test counts: 3,564,579 / 870,014 characters. Learned 8-dimensional embeddings, two 256-node LSTM layers, 866,578 parameters, unroll length 80. Balanced IID and naturally unbalanced non-IID versions use the same train/test split. |
| CIFAR-10 CNN | 50,000 training and 10,000 test examples, 100 balanced IID clients with 500 training and 100 test examples each. The tutorial architecture has about $`10^6`$ parameters. There is no natural user partition in this experiment. |
| Large-scale word LSTM | 10 million public social-network posts, grouped by author into over 500,000 clients, capped at 5000 words per client; test set of 1e5 posts from different authors. Vocabulary 10,000 words; a 256-node LSTM with 192-dimensional input/output embeddings, 4,950,544 parameters, unroll length 10 words. |

The small proxy experiments tune learning rates on a grid. Unless stated otherwise, curves select the best-performing rate separately at each x-axis value. Rounds-to-target are obtained from best-so-far test-accuracy curves with linear interpolation between evaluated points. These are communication-round comparisons under that evaluation procedure, not measured end-to-end deployment times (PMLR PDF pp. 5–6).

### Client participation and local-work trade-offs

Table 1 varies $`C`$. For MNIST 2NN with $`E=1,B=10`$, going from $`C=0.0`$ to $`C=0.1`$ changes IID rounds to 97% accuracy from 316 to 87 (3.6×), and non-IID rounds from 3275 to 664 (4.9×). Larger client fractions show diminishing returns; five large-batch runs did not reach their target in the allowed time. The authors fix $`C=0.1`$ for most subsequent experiments (PMLR PDF pp. 5–6).

**Selected settings copied from Table 2**, with $`C=0.1`$. Parentheses are the paper's speedups relative to FedSGD. Rows deliberately include weaker configurations as well as faster ones; the complete table remains in the raw source (PMLR PDF p. 6).

| Model and target | Algorithm | $`E`$ | $`B`$ | $`u`$ | IID rounds (speedup) | Non-IID rounds (speedup) |
|---|---|---:|---:|---:|---|---|
| MNIST CNN, 99% | FedSGD | 1 | $`\infty`$ | 1 | 626 | 483 |
| MNIST CNN, 99% | FedAvg | 5 | $`\infty`$ | 5 | 179 (3.5×) | 1000 (0.5×) |
| MNIST CNN, 99% | FedAvg | 1 | 50 | 12 | 65 (9.6×) | 600 (0.8×) |
| MNIST CNN, 99% | FedAvg | 5 | 10 | 300 | 20 (31.3×) | 229 (2.1×) |
| MNIST CNN, 99% | FedAvg | 20 | 10 | 1200 | 18 (34.8×) | 173 (2.8×) |
| Shakespeare LSTM, 54% | FedSGD | 1 | $`\infty`$ | 1.0 | 2488 | 3906 |
| Shakespeare LSTM, 54% | FedAvg | 1 | 50 | 1.5 | 1635 (1.5×) | 549 (7.1×) |
| Shakespeare LSTM, 54% | FedAvg | 5 | $`\infty`$ | 5.0 | 613 (4.1×) | 597 (6.5×) |
| Shakespeare LSTM, 54% | FedAvg | 5 | 10 | 37.1 | 192 (13.0×) | 41 (95.3×) |

The MNIST result demonstrates improvement under a pathological non-IID partition, but several local-work settings are slower than FedSGD. In Shakespeare, the naturally unbalanced non-IID setting benefits more than its balanced IID counterpart; the authors conjecture that large local datasets on some roles make additional local training valuable. This does not establish that non-IID data are generally easier (PMLR PDF pp. 6–7).

The MNIST CNN example reaches 99.22% with FedSGD after 1200 rounds, with no further improvement after 6000; FedAvg with $`B=10,E=20`$ reaches 99.44% after 300 rounds. A dropout-like regularization benefit is the authors' conjecture, not a demonstrated mechanism (PMLR PDF p. 7).

### CIFAR-10: distinguish the baselines

Table 3 reports rounds to each target and speedups **relative to standard sequential SGD**, not relative to FedSGD. Standard SGD uses minibatches of 100; FedSGD and FedAvg use $`C=0.1`$, and FedAvg uses $`E=5,B=50`$ (PMLR PDF p. 8).

| Algorithm | 80% accuracy: rounds (speedup) | 82% accuracy: rounds (speedup) | 85% accuracy: rounds (speedup) |
|---|---|---|---|
| SGD | 18000 (—) | 31000 (—) | 99000 (—) |
| FedSGD | 3750 (4.8×) | 6600 (4.7×) | N/A (—) |
| FedAvg | 280 (64.3×) | 630 (49.2×) | 2000 (49.5×) |

The text also reports standard SGD reaching 86% after 197,500 minibatch updates and FedAvg reaching 85% after 2,000 communication rounds. Those are different accuracy targets, so they are not substituted for the matched-target Table 3 comparison. The purpose is optimization evaluation, not achieving the highest CIFAR-10 accuracy (PMLR PDF pp. 7–8).

### Large-scale next-word prediction

All runs train on 200 clients per round. FedAvg uses $`B=8,E=1`$; this experiment explores hyperparameters less thoroughly because of its computational cost. At the same 10.5% next-word accuracy, FedSGD with $`\eta=18.0`$ needs 820 rounds and FedAvg with $`\eta=9.0`$ needs 35, reported as 23× fewer rounds. Accuracy means that the correct next word has the highest predicted probability among the vocabulary, not sentence-level accuracy or perplexity (PMLR PDF p. 8, Fig. 5).

Figure 10 shows evaluation every 20 rounds, lower evaluation-to-evaluation accuracy variance for FedAvg, and slightly better performance with $`E=1`$ than $`E=5`$ (official supplement, Appendix A). The v4 text carries the same 820/35-round result; this page does not present it as a new 2023 experiment.

### Official supplementary evidence and failure cases

**Selected rows of Table 4**, MNIST 2NN at 97% accuracy, relative to FedSGD (official supplement, Appendix A):

| Algorithm | $`E`$ | $`B`$ | $`u`$ | IID rounds (speedup) | Non-IID rounds (speedup) |
|---|---:|---:|---:|---|---|
| FedSGD | 1 | $`\infty`$ | 1 | 1468 | 1817 |
| FedAvg | 10 | 10 | 600 | 34 (43.2×) | 497 (3.7×) |
| FedAvg | 20 | 10 | 1200 | 32 (45.9×) | 738 (2.5×) |

These rows show that the larger $`E`$ improves the IID result while worsening the non-IID result relative to $`E=10`$. Separately, Figure 3 and its discussion show that very large $`E`$ can cause the Shakespeare LSTM to plateau or diverge; the MNIST CNN does not show the same substantial degradation in the reported large-$`E`$ experiment (PMLR PDF p. 7; supplement Fig. 8). The paper suggests reducing local work later in training, through smaller $`E`$ or larger $`B`$, as a possible direction rather than a settled rule.

Appendix A also separates training-loss convergence (Fig. 6), MNIST 2NN test accuracy (Fig. 7), local-epoch sensitivity (Fig. 8), CIFAR-10 accuracy per minibatch gradient computation rather than per communication round (Fig. 9), and unsmoothed word-LSTM evaluation behavior (Fig. 10). For modest $`C,E`$, the authors report similar progress per minibatch computation to sequential SGD; the communication savings are not a claim that all computation disappears (PMLR PDF p. 8; official supplement).

## Figures

**[figure-extract-deferred]** Standalone figure crops and a figure manifest are deferred for later backfill; no images are reproduced here. Descriptions use the source captions, with the plotted content checked on annotation-safe page renders. Caption provenance is distinguished from axis/legend text. The main paper's Figures 1–5 and the official supplement's Figures 6–10 were inspected; Table 1–3 and supplementary Table 4 were also viewed.

Source for all figures described below: McMahan et al. (2017), *Communication-Efficient Learning of Deep Networks from Decentralized Data*, PMLR main and official supplementary PDF, Figures 1–10.

| Figure and source | What to learn from it |
|---|---|
| Fig. 1, main PDF p. 4 | Parameter interpolation under independent versus common initialization; the two plots have different loss scales. Supports a shared-starting-point intuition, not arbitrary averaging. |
| Fig. 2, main PDF p. 6 | Test accuracy versus communication rounds for MNIST CNN and Shakespeare LSTM, comparing partitions and local work; gray lines indicate Table 2's targets. |
| Fig. 3, main PDF p. 7 | Shakespeare local-epoch sensitivity. Caption fixes $`B=10,C=0.1,\eta=1.47`$; the discussion warns about plateau/divergence at excessive local work. |
| Fig. 4, main PDF p. 7 | CIFAR-10 convergence versus communication. Caption gives learning-rate decay 0.9934 for FedSGD and 0.99 for FedAvg, with FedAvg $`B=50,E=5`$. |
| Fig. 5, main PDF p. 8 | Best-so-far word-LSTM accuracy versus rounds; use with the matched 10.5% comparison in the text. |
| Fig. 6, supplement | MNIST CNN training-loss convergence with a log loss axis and a longer training horizon than Fig. 2. |
| Fig. 7, supplement | MNIST 2NN test accuracy for IID and pathological non-IID partitions; complements Table 4. |
| Fig. 8, supplement | MNIST CNN local-epoch sensitivity; different learning rates and loss-axis scales across the partitions. |
| Fig. 9, supplement | CIFAR-10 accuracy against number of minibatch gradient computations, with $`B=50`$, rather than against communication rounds. |
| Fig. 10, supplement | Word-LSTM evaluations every 20 rounds; unlike Fig. 5, these curves expose fluctuations and compare $`E=1`$ with $`E=5`$. |

## Key innovation

FedAvg turns one local gradient step followed by averaging into multiple local SGD steps followed by averaging. This trades readily available client computation for expensive communication, while keeping local training examples on their originating clients. The evidence combines synthetic non-IID stress tests, naturally unbalanced role-based text, and a large author-partitioned word-prediction task; it does not guarantee uniform speedup over every partition or configuration (PMLR PDF pp. 2–8).

## Lineage

**Grew out of**

- McDonald, 2010, Distributed training strategies for the structured perceptron (`mcdonald2010perceptron`; method; no page here). For: the FederatedAveraging algorithm (FedAvg). Kept: training by repeatedly averaging models that were trained locally on parts of the data. Changed: adapted from the data center to the federated setting: many clients of which only a part takes part in each round, unbalanced and non-IID data, several local epochs of SGD, and an average weighted by the amount of local data. “Distributed training by iteratively averaging locally trained models has been studied by McDonald et al. \[28\] for the perceptron and Povey et al. \[31\] for speech recognition DNNs. Zhang et al. \[42\] studies an asynchronous approach with 'soft' averaging.” (PDF p. 3)
- Povey, 2015, Parallel training of deep neural networks with natural gradient and parameter averaging (`povey2015averaging`; method; no page here). For: the FederatedAveraging algorithm (FedAvg). Kept: training by repeatedly averaging models that were trained locally on parts of the data. Changed: adapted from the data center to the federated setting: many clients of which only a part takes part in each round, unbalanced and non-IID data, several local epochs of SGD, and an average weighted by the amount of local data. “Distributed training by iteratively averaging locally trained models has been studied by McDonald et al. \[28\] for the perceptron and Povey et al. \[31\] for speech recognition DNNs. Zhang et al. \[42\] studies an asynchronous approach with 'soft' averaging.” (PDF p. 3)
- Chen, 2016, Revisiting distributed synchronous SGD (`chen2016syncsgd`; method; no page here). For: the FederatedAveraging algorithm (FedAvg). Kept: rounds in which each worker computes on its own data from the same current model and a server combines the results. Changed: applied to a random fraction of clients in each round (FedSGD); then each client makes many local updates before the server averages the models (FedAvg). “so for our baseline we use large-batch synchronous SGD; experiments by Chen et al. \[8\] show this approach is state-of-the-art in the data center setting, where it outperforms asynchronous approaches. To apply this approach in the federated setting, we select a C-fraction of clients on each round” (PDF p. 4)

**Line of research**

- one-shot averaging (Zhang 2012, Arjevani 2015, Zinkevich 2010): each client trains to the end and the models are averaged once; the paper names it as one endpoint of its family of algorithms.

**Source not named**

- Federated Learning as an approach and as a problem: described as the paper's own and set beside related work; one outside root is named, for sending only the model updates: this is called a direct application of the privacy principle of data minimization from a White House report of 2012.

## Connections

- [src-lstm-1997](src-lstm-1997.md) (uses) LSTM: The paper tests FedAvg on two LSTM language models. One predicts the next character in Shakespeare’s complete works, and the other predicts the next word in posts from a social network.
- distributed-optimization (contrasts-with) Distributed optimization: In federated optimization, each device’s data may differ from the overall population, and communication is the main cost. In typical data-center optimization, computation dominates.
- [federated-learning](../concepts/federated-learning.md) (introduces) Federated learning: The paper proposes federated learning and gives it its name: many devices keep their own training data, compute updates of a shared model locally, and send only these updates to a central server, which combines them.
- stochastic-gradient-descent (applies) Stochastic gradient descent: Stochastic gradient descent, which improves a model in small steps on small portions of the data, is what each device runs on its own data. The algorithm combines this local training with averaging on the server.
- [convolution](../concepts/convolution.md) (related) Convolution: The paper tests FedAvg on several kinds of models, including networks that use convolution layers, to see how well its training method works.
- differential-privacy (related) Differential privacy: The paper names differential privacy as one way to give stronger privacy guarantees in future work. It is not part of the algorithm that the paper presents.
- [language-model](../concepts/language-model.md) (related) Language model: Language models motivate the study because they can help with typing on a touch screen, where training data may be private. The paper tests FedAvg on models that predict the next character or word.
- secure-aggregation (related) Secure aggregation: The FedAvg paper points to a secure aggregation protocol that Bonawitz and colleagues later introduced for federated learning.
- secure-multiparty-computation (related) Secure multiparty computation: The paper names secure multi-party computation as one way to give stronger privacy guarantees in future work. It is not part of the algorithm that the paper presents.
- [src-fl-challenges-2019](src-fl-challenges-2019.md) (later-work) Federated learning, challenges and methods: A later review that describes this work.
- [src-fl-digital-health-2020](src-fl-digital-health-2020.md) (later-work) Federated learning in digital health: A later review that describes this work.
- [src-fl-field-guide-2021](src-fl-field-guide-2021.md) (later-work) Field guide to federated optimization: A later review that describes this work.
- [src-fl-open-problems-2019](src-fl-open-problems-2019.md) (later-work) Open problems in federated learning: A later review that describes this work.

## Common confusions

- **Federated learning versus FedAvg.** FL is the setting; FedAvg is the particular local-training/averaging procedure evaluated here.
- **FedAvg versus FedSGD.** Both communicate client-derived information. FedAvg permits multiple local minibatch steps; its $`E=1,B=\infty`$ endpoint is FedSGD (PMLR PDF p. 4).
- **Model averaging versus prediction ensembling.** Algorithm 1 combines parameter values into one global model; it does not retain separate local predictors for voting.
- **Unbalanced versus non-IID.** Unequal numbers of examples and differing local distributions are distinct. The pathological MNIST partitions are balanced; the role-based Shakespeare partition is unbalanced and non-IID (PMLR PDF pp. 2, 5).
- **Round savings versus runtime savings.** The targets and speedups concern communication rounds. Computation and communication settings differ across algorithms; Table 3's denominator is standard SGD (PMLR PDF pp. 6–8).
- **Data locality versus formal privacy.** Updates can leak information; differential privacy and secure multiparty computation are separate protection mechanisms/directions (PMLR PDF pp. 2, 8).
- **More local epochs versus better training.** Some settings slow convergence or diverge; the conclusion is conditional, not monotonic improvement with $`E`$.
- **All-client objective versus selected-client aggregation.** The global objective uses $`n_k/n`$ over $`K`$ clients; the explicit v4 erratum uses $`n_k/m_t`$ over $`S_t`$ for a particular round. Do not conflate those normalizations.

## Glossary terms

- **Client:** A participating device holding a local training dataset.
- **Communication round:** Server distribution of the current state, local client computation, and server application of returned updates.
- **Local epoch $`E`$:** One pass over a client's local dataset; $`E`$ specifies how many such passes precede averaging.
- **Client fraction $`C`$:** The participation control; the algorithm selects at least one client.
- **Minibatch size $`B`$:** Examples used in a local gradient calculation; $`\infty`$ denotes the entire local dataset.
- **FedSGD:** The full-local-batch, one-local-step endpoint of the algorithm family.
- **FedAvg:** Local SGD followed by iterative server-side parameter averaging.
- **Non-IID:** Local data distributions do not satisfy the paper's IID partition assumption.
- **Unbalanced:** Client dataset sizes differ.
- **Selected-client sample count $`m_t`$:** The sum of $`n_k`$ for this round's participants, explicitly introduced in v4's Algorithm 1 erratum.

## Quotes

- “providing stronger guarantees via differential privacy” — PMLR PDF p. 8, Conclusions and Future Work; this is part of a future-work statement, not a guarantee supplied by plain FedAvg.

## Open Questions

- How should local work and learning rates be adapted across tasks and stages of convergence? The paper suggests decaying local work for some models, without establishing a universal schedule (PMLR PDF p. 7).
- How should deployment handle changing datasets, data-correlated participation, clients that fail to respond, and corrupted updates? These practical issues lie beyond the controlled experiments (PMLR PDF p. 2).
- How should stronger privacy guarantees be combined with this communication-efficient training procedure? Differential privacy and secure multiparty computation are named directions (PMLR PDF p. 8).
- What would justify transferring these results to heterogeneous clinical sites? The hospital analogy is explanatory; that application is not evaluated here.
