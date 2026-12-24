---
title: "TabPFN: A transformer that solves small tabular classification problems in a second"
type: source
tags: [PFN, SCM, transformer, tabular-data, supervised-classification, bayesian-prediction, in-context-learning]
created: 2026-11-25
last_updated: 2026-12-24
status: cross-verified
sources: [hollmann2023tabpfn]
citation_key: hollmann2023tabpfn
url: "https://iclr.cc/virtual/2023/poster/12113"
year: 2023
category: health-bio
architecture_family: transformer
paradigm: supervised
task: tabular-classification
venue: ICLR 2023
key_innovation: "TabPFN prior-fits a Transformer on a mixture of synthetic tabular tasks so it can approximate class posterior predictive probabilities for a new dataset from its labeled rows in context."
lineage: [neal1996bayesian, pearl2009causality, gal2016uncertainty, muller2022pfn]
audit_scope: facts-and-teaching
audited_on: 2026-12-12
audited_by: paper-audit-v0.25.0; claude-opus-5-5 (Claude Code orchestrator)
cross_model_verified_by: codex(gpt-6.2-sol)   # dual Gate 2 under the _meta/agent-runtime.md writer-family route (mixed authorship: Codex ingest cf0ba1fa + Claude FIX-1..3): codex(gpt-6.2-sol) + claude(claude-opus-5-5)
cross_model_verified_on: 2026-12-12
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second (2023)

## TL;DR

Hollmann, Müller, Eggensperger and Hutter train TabPFN offline on synthetic classification tasks sampled from a prior over data-generating processes. Given labeled training rows and the features of test rows, the same trained Transformer predicts class probabilities in context. On the paper's 18 small numerical OpenML-CC18 datasets without missing values, the GPU configuration was competitive with tuned AutoML systems on aggregate ROC AUC at much lower per-dataset runtime.

## 🎓 For the newcomer

- **Intuition.** The developers generate many practice tables using different rules and teach a network to use each table's labeled rows to predict the labels of withheld rows. At test time, give it a small labeled table and the rows to predict. The network uses the new table to inform its answers while keeping the weights learned during practice fixed.
- **Prerequisites.** [in-context-learning](../concepts/in-context-learning.md), [self-attention](../concepts/self-attention.md), [cross-attention](../concepts/cross-attention.md) and the distinction between a Bayesian prior over explanations and a posterior prediction conditional on observed examples.
- **Analogy.** Imagine training a biostatistician on many simulated binary-outcome studies. In a new study, their predictions for patients with unknown outcomes depend on the labeled patients they see and on patterns they learned from the simulations. In TabPFN, the examples go into the network as inputs and the learned prediction rule produces probabilities. This analogy describes prediction from a study sample. Estimating what would happen under an intervention requires an additional causal design and estimand.
- **Why it mattered.** The experiment shows a use for in-context learning on labeled tables. An expensive prediction procedure can be learned in advance for a class of problems, with a different set of training examples supplied each time it is used.

## Background

The paper contrasts dataset-specific fitting and hyperparameter search in boosted trees and AutoML with learning an inference procedure in advance. It extends the Prior-Data Fitted Network (PFN) work of Müller et al. (2022), whose tabular demonstration was binary classification on tiny, balanced datasets with 30 training examples. TabPFN scales this up to small datasets with up to 1 000 data points and up to 10 classes, including imbalance. The new prior and zero-padding for datasets with different numbers of features widen the class of tasks, while slight changes to the attention masks shorten inference (§§1–3 and Appendix C.2.6).

**Source and scope.** The analytical source is the owner-supplied ICLR 2023 conference PDF, raw/papers/src-tabpfn-2023.pdf, including Appendices A–F. Its title and byline match the [ICLR paper record](https://iclr.cc/virtual/2023/poster/12113). The vault places this general tabular method in its health and biomedicine group because small structured datasets are relevant there. The experiments reported here evaluate predictive performance on public tabular benchmarks. Appendix B.5 links to the authors’ separate [per-dataset plots](https://github.com/automl/TabPFNResults/blob/main/individual_plots.pdf). The results below use the admitted conference PDF.

## Method

**Bayesian prediction and prior-fitting (§2 and Algorithm 1).** The authors define a space of hypotheses $`\Phi`$, where $`\phi`$ specifies a mechanism that can generate a dataset. For observed labeled data $`D`$, Eq. (1) writes the posterior predictive distribution up to proportionality:

```math
p(y \mid x,D) \propto \int_{\Phi} p(y \mid x,\phi)\,p(D \mid \phi)\,p(\phi)\,d\phi.
```

The training procedure samples a mechanism $`\phi \sim p(\phi)`$ and then a synthetic dataset $`D \sim p(D \mid \phi)`$. It withholds labels for query rows and minimizes their cross-entropy conditional on the remaining labeled data. For a single held-out point, Eq. (2) is

```math
\mathcal{L}_{\mathrm{PFN}} =
\mathbb{E}_{(\{(x_{\mathrm{test}},y_{\mathrm{test}})\}\cup D_{\mathrm{train}})\sim p(D)}
[-\log q_\theta(y_{\mathrm{test}} \mid x_{\mathrm{test}},D_{\mathrm{train}})].
```

At use time, $`q_\theta`$ approximates the predictive distribution for the simulated prior using the real labeled rows as context. The data-specific conditioning happens inside the forward pass with frozen $`\theta`$ (§§2–3).

**Prior over tables (§4 and Appendix C).** Each synthetic task comes with equal probability from a structural causal model (SCM) or Bayesian neural network (BNN) prior. The SCM branch samples a sparse directed acyclic graph by dropping edges from a randomly specified layered network. It picks nodes to observe as feature columns and one as the target. For each row, new noise is propagated through the same mechanism. This allows feature and target dependence through the graph, including cases where a target is an ancestor of a feature. The BNN branch samples an architecture and weights, then propagates sampled inputs and noise to generate targets. Distributions over structural and noise hyperparameters allow a variety of tasks, with a preference for simpler generating graphs. Scalar targets become classes by sampling class boundaries from generated targets, binning the values and shuffling class labels. The prior also varies feature correlations, marginal distributions and categorical encodings.

**Architecture and training (§3 and Appendix E).** A token represents one row. Labeled training tokens attend to each other and query tokens attend to the training rows. The adapted mask removes query self-attention from the original PFN mask, and the residual path carries information at the query's position. Two attention modules share weights. With $`n`$ training and $`m`$ query rows, Appendix C.2.6 reports changing the attention matrix sizes from $`(n+m)^2`$ to $`n^2+n m`$. The encoder pads to a fixed feature width and scales the observed features by $`K/k`$ for $`k`$ observed features and maximum width $`K`$. The 12-layer network has embedding size 512, feed-forward hidden size 1024, 4 attention heads and 25.82 M parameters. Appendix E.3 reports 18 000 steps of 512 synthetic datasets each, 9 216 000 datasets in total, with 1024 rows per dataset. Prior-fitting took 20 hours on 8 Nvidia RTX 2080 Ti GPUs.

**Inference and ensemble (Appendices C.2.1, C.2.4 and C.2.6).** Preprocessing statistics are fit using training rows. The authors apply normalization, evaluate power-transformed inputs and replace test-time NaNs with zero. The non-ensembled configuration runs a single forward pass. The main ensemble combines 32 passes that vary cyclic feature-column and class-index shifts and the application of a power transform. For $`k`$ features and $`j`$ classes, the available distinct combinations are capped at $`2kj`$.

## Results

**Main OpenML-CC18 experiment (§5.2).** There are 30 datasets satisfying the size restrictions of up to 2 000 total rows, 100 features and 10 classes. The main comparison focuses on the 18 numerical datasets without missing values. Methods share five random 50% training and 50% test splits on each dataset. The primary measure is ROC AUC, using one-vs-one (OVO) aggregation for multiclass outcomes. Auto-sklearn 2.0 uses cross-entropy as its tuning objective for multiclass tasks (footnote 2).

**Table 1, 60-minute requested baseline budget per split.** Mean scores and standard deviations are reproduced as printed. Time is the combined tuning, fitting and prediction time in seconds. TabPFN n.e. is the single-pass configuration.

| Method | Mean AUC OVO | Mean accuracy | Mean cross-entropy | Mean time (s) |
|---|---:|---:|---:|---|
| LightGBM | 0.92±.013 | 0.862±.012 | 0.75±.039 | 3280 |
| CatBoost | 0.924±.011 | 0.864±.011 | 0.747±.029 | 3746 |
| XGBoost | 0.924±.01 | 0.866±.011 | 0.759±.04 | 3364 |
| ASKL2.0 | 0.929±.0096 | 0.87±.014 | 0.813±.073 | 3601 |
| AutoGluon | 0.93±.0091 | 0.881±.01 | 0.714±.014 | 3077 |
| TabPFN n.e. | 0.932±.0088 | 0.873±.0095 | 0.727±.021 | 1.301 (CPU), 0.0519 (GPU) |
| TabPFN | 0.934±.0086 | 0.879±.0089 | 0.716±.019 | 37.59 (CPU), 0.6172 (GPU) |
| TabPFN + AutoGluon | 0.934±.0084 | 0.886±.0094 | 0.711±.014 | 3109 (CPU), 3077 (GPU) |

**Timing and interpretation.** The reported 230× CPU and 5 700× GPU speedups compare single-pass TabPFN with the strongest baselines at a five-minute budget, where the authors describe performance as comparable (§5.2). Timing assumes the pretrained model is already in memory. Appendix F.5 excludes one-time development costs for all methods, including prior-fitting. Appendix A and Table 2 separate the practical total from prediction alone after fitting, where some baselines have shorter times. The 32-pass CPU result in Table 1 is 37.59 seconds.

**Beyond the numerical subset (Appendix B.1, Table 2).** Across all 30 datasets, mean AUC OVO is 0.894±.01 for TabPFN, 0.895±.01 for AutoGluon and 0.898±.0097 for their ensemble. The same table reports 0.841 for TabPFN and 0.8391 for AutoGluon on diabetes, and 0.8336 and 0.8878, respectively, on cylinder-bands. These dataset-specific results illustrate heterogeneity. Appendix B reports generally weaker performance with categorical features or missing data, as well as exceptions.

**OpenML-AutoML experiment (Appendix B.2, Table 3).** This comparison uses the benchmark's 10-fold protocol, overlaps the original datasets in part and uses a previously released TabPFN, as specified by the table caption. TabPFN reports mean accuracy 0.794±.033, mean cross-entropy 0.449±.05 and mean time 4.374 seconds (CPU). The OpenML metric combines ROC AUC for binary classification and cross-entropy for multiclass classification. Table 3 contains negative scores and names eucalyptus, whereas Table 10 lists wine in its place. The table's aggregate values are reported here as printed. Dataset membership and a common interpretation of the individual scores remain unresolved.

**Prior ablation (Appendix B.4, Table 4).** The three variants were prior-fitted with less compute than the final system.

| Prior | Mean cross-entropy | Mean ROC AUC |
|---|---:|---:|
| BNN | 0.811±0.009 | 0.865±0.007 |
| SCM | 0.771±0.006 | 0.881±0.002 |
| SCM + BNN | 0.776±0.009 | 0.883±0.003 |

Both SCM-containing variants have higher mean AUC and lower mean cross-entropy than BNN alone. The mixture has the higher mean AUC and pure SCM has the lower mean cross-entropy. The final model uses the mixture.

**Additional evaluation and limits (Appendices A, B.3, B.5 and F).** The paper reports a meta-validation set of 150 datasets used to guide prior development and 149 evaluated after removing flags. Fig. 13 labels the groups as 65 numerical datasets without missing values and 84 other datasets. The abstract reports “an additional 67 small numerical datasets from OpenML” and the introduction “an additional 67 datasets from OpenML”, so the abstract's numerical count (67) differs from the 65 numerical datasets that Fig. 13 labels. These counts are retained with their own locators. The length extrapolation study used 18 larger OpenML-AutoML datasets, with up to 5 000 training rows and 5 000 test rows per split (§5.2 and Appendix F.4). The study shows a gain beyond the 1024 synthetic dataset size within that evaluated range. The fitted model is capped at 100 features and 10 classes, and attention among training rows remains quadratic in their count. Appendix B.3 reports sensitivity to adding uninformative columns and mild sensitivity to random feature-space rotations in its qualitative comparisons.

## Figures

[figure-extract-deferred] Figure exports are deferred. The entries describe the printed captions, with a separate note on the printed panel labels of Figs. 17 and 18. No figure images are reproduced.

Source: Noah Hollmann, Samuel Müller, Katharina Eggensperger and Frank Hutter (2023), *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second*, Figs. 1–21.

| Figure | What it covers |
|---|---|
| 1 | Offline prior-fitting, real-data inference and the attention pattern from query to training rows. |
| 2 | Example graphs for a BNN, an SCM and draws from the SCM prior. |
| 3 | Pairwise plots of synthetic SCM tables and observed Parkinsons and Wine data. |
| 4 | Decision boundaries for TabPFN and baselines on toy classification data. |
| 5 | ROC AUC, wins and ranks over time budgets for the numerical test subset. |
| 6 | Normalized ROC AUC by categorical-feature, missing-value and multiclass indicators. |
| 7 | ROC AUC, wins and ranks over time budgets for the full small OpenML-CC18 set. |
| 8 | Cross-entropy on synthetic tasks by sample count and SCM complexity. |
| 9 | Performance under feature-space rotation and when dropping or adding features. |
| 10 | Mean ROC AUC as the training set extends beyond prior-fitting dataset size. |
| 11 | Spearman correlations of normalized dataset-level ROC AUC between methods. |
| 12 | ROC AUC versus runtime on the OpenML-CC18 test sets. |
| 13 | ROC AUC versus runtime on the additional validation sets. |
| 14 | Average-rank comparisons and Wilcoxon analysis for fast and tuned baselines. |
| 15 | The collins example associated with uninformative features. |
| 16 | Weak examples on the sensory and meta datasets. |
| 17 | Strong examples on Touch2 and vehicle. The caption describes numerical data without missingness, while the Fig. 17a panel label calls Touch-2 purely categorical. The feature type is unresolved here. |
| 18 | PizzaCutter1 and arsenic-female-bladder are the panel labels for examples where TabPFN performs well and baseline hyperparameter optimization provides little help. |
| 19 | Weak performance on a numerical example and strong performance on a categorical one. |
| 20 | Feature correlation matrices from an observed and a synthetic dataset. |
| 21 | Auto-sklearn ensemble weights per dataset, averaged over splits. |

## Key innovation

TabPFN adapts PFN prior-fitting to small tables. It specifies inductive bias through a distribution of synthetic tasks and transfers the work of learning the prediction procedure to offline training. A new labeled table then enters as conditioning data for the learned procedure.

## Lineage

**Grew out of**

- Neal, 1996, Bayesian Learning for Neural Networks (`neal1996bayesian`; idea; no page here). For: the prior for tabular data. Kept: Bayesian neural networks, that is, networks whose weights are drawn at random. Changed: used as generators from which synthetic training tables are drawn. “We design a prior (see Section 4) based on Bayesian Neural Networks (BNNs; Neal 1996; Gal 2016) and Structural Causal Models (SCMs; Pearl 2009; Peters et al. 2017)” (PDF p. 1)
- Pearl, 2009, Causality (`pearl2009causality`; idea; no page here). For: the prior for tabular data. Kept: structural causal models: a graph of causes and effects with a mechanism and noise at each node. Changed: used as generators from which synthetic training tables are drawn, without causal inference. “We design a prior (see Section 4) based on Bayesian Neural Networks (BNNs; Neal 1996; Gal 2016) and Structural Causal Models (SCMs; Pearl 2009; Peters et al. 2017)” (PDF p. 1)
- Gal, 2016, Uncertainty in Deep Learning (`gal2016uncertainty`; idea; no page here). For: the prior for tabular data. Kept: Bayesian neural networks, that is, networks whose weights are drawn at random. Changed: used as generators from which synthetic training tables are drawn. “We design a prior (see Section 4) based on Bayesian Neural Networks (BNNs; Neal 1996; Gal 2016) and Structural Causal Models (SCMs; Pearl 2009; Peters et al. 2017)” (PDF p. 1)
- Müller et al., 2022, Transformers can do Bayesian inference (Prior-Data Fitted Networks) (`muller2022pfn`; method; no page here). For: TabPFN, and the BNN half of the prior. Kept: the training of a Transformer on synthetic datasets drawn from a prior, its loss and architecture, and the BNN prior. Changed: a new prior from structural causal models is added, the attention masks are changed, tables of different width are allowed, more samples and classes. “Our method builds on Prior-Data Fitted Networks (PFNs; Müller et al., 2022; see Section 2), which learn the training and prediction algorithm itself.” (PDF p. 1)

**Source not named**

- Preference for simple structures: the paper credits "Occam’s razor" without a reference.

## Connections

- [src-transformer-2017](src-transformer-2017.md) (uses) Transformer: TabPFN uses the Transformer architecture through earlier Prior-Data Fitted Networks and adapts it for tables. Training rows can draw information from each other, and test rows draw information only from training rows.
- [in-context-learning](../concepts/in-context-learning.md) (applies) In-context learning: TabPFN gets the training rows of a new table as input together with the test rows and predicts the test labels in one pass through the network. Its weights are not adjusted to the new table.
- [src-gpt-3-2020](src-gpt-3-2020.md) (related) GPT-3: Both are given examples of a new task as input and answer without a change of their weights. GPT-3 does this with tasks written as text, TabPFN with the rows of a table, for which it returns class probabilities.
- [src-paper2agent-2026](src-paper2agent-2026.md) (later-work) Paper2Agent: A later paper that takes something from this work into its own.

## Common confusions

- **Prior-fitting and dataset-specific fitting.** Prior-fitting updates weights with synthetic tasks during development. Real-data conditioning supplies the labeled rows to the trained model at prediction time.
- **SCM prior and causal inference.** The graphs supply synthetic training data. At real-data inference the prediction is associational, without estimating a causal graph or an intervention effect (§4.3).
- **Two meanings of rotation.** The ensemble cyclically shifts column or class indices to create different views of the same task. Appendix B.3.3 instead studies rotations that mix the numeric features.
- **Probability prediction and clinical calibration.** The benchmark compares discrimination, classification accuracy and cross-entropy, with qualitative probability behavior on toy data. Clinical calibration in a target population is a separate question.

## Glossary terms

- **Prior-Data Fitted Network (PFN)** — a model trained on synthetic tasks sampled from a specified prior to approximate posterior predictions for new tasks.
- **Posterior predictive distribution (PPD)** — the distribution of a new label given its inputs and observed labeled data, averaging hypotheses with their updated weights.
- **Structural causal model (SCM)** — structural assignments for variables with a graph that defines which other variables enter each assignment.
- **Meta-validation dataset** — in this study, a dataset the authors use while developing or checking the synthetic prior.
- **ROC AUC OVO** — ROC AUC aggregated over pairs of outcome classes.
- **Cross-entropy (CE)** — log loss for predicted class probabilities against observed labels.

## Quotes

> “Our method builds on Prior-Data Fitted Networks” (§1, p. 1).

> “without any causal guarantees” (§4.3, p. 5).

## Open Questions

- Which changes to the prior would improve results under informative missingness, high-cardinality categorical variables or mostly irrelevant columns?
- How do runtime, discrimination and calibration change on a temporally or geographically external clinical validation cohort?
- How far can models with different attention mechanisms extend inference beyond the small-dataset regime studied here?
