---
title: Long Short-Term Memory
type: source
tags: [RNN, LSTM, vanishing-gradient, sequence-learning]
created: 2026-11-26
last_updated: 2026-12-29
status: cross-verified
sources: [hochreiter1997lstm]
citation_key: hochreiter1997lstm
doi: "10.1162/neco.1997.9.8.1735"
year: 1997
venue: "Neural Computation 9(8), 1735–1780"
category: nlp
architecture_family: rnn-lstm
paradigm: supervised
task: sequence-prediction
key_innovation: "A fixed unit-weight recurrence carries error through each memory cell under an architecture-specific gradient truncation, while learned input and output gates control access to the state."
lineage: [robinson1987rtrl, williams1990bptt]
audit_scope: facts-and-teaching
audited_on: 2026-12-29
audited_by: paper-audit-v0.31.0
cross_model_verified_by: codex(gpt-6.2-sol)
cross_model_verified_on: 2026-12-29
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. No human expert has reviewed it. [About page status](../../README.md#page-status)


# Long Short-Term Memory (1997)

## TL;DR

Sepp Hochreiter and Juergen Schmidhuber designed a recurrent network that can learn from a target observed long after a relevant input. A fixed self-connection carries the error signal through a memory cell under their truncated update rule, while learned gates control what enters the cell and when its state affects other units. On a synthetic distractor task, the network learned with a minimum delay of $`q+1`$ steps at $`q=1000`$ (§5.2.3, pp. 1755–1757).

## 🎓 For the newcomer

- **Intuition.** Picture a model reading observations in order and predicting an outcome at the end. A prediction error needs to tell the model which earlier observations to store. In a conventional recurrent network, that feedback can shrink at each step until it is too small to help. LSTM gives the feedback a route through a cell that preserves its strength along that route. Learned gates let the model decide when to add information to the cell and when to use what it has stored.
- **Prerequisites.** A recurrent neural network passes a state from one time step to the next. Backpropagation through time traces a prediction error through those steps to compute weight updates. A vanishing gradient is the shrinking training signal this design addresses.
- **Analogy.** In a longitudinal record, a predictor might benefit from carrying a past exposure measurement through many intervening visits. Imagine a running summary that takes new measurements only when an update is warranted and feeds the summary to a prediction only when it is relevant. The carryover corresponds to the cell state. The decisions to update and read correspond to the two gates. This is an analogy for prediction and memory, with no implication for estimating causal effects.
- **Why it mattered.** Their experiments showed that learning when to store and retrieve information can work even if every training example has a long gap between the relevant input and the teacher signal. The 1997 paper demonstrated this on constructed sequences and proposed to try real-world data next, in time-series prediction, music composition and speech processing (§§5, 7).

## Background

An ordinary recurrent network stores recent events in its activations. Long-term memory in the paper's terminology is carried by the more slowly changing weights. During training, error backflow to an earlier activation involves products of activation derivatives and weights along recurrent paths. These products can shrink or grow exponentially with lag under the conditions analyzed in §3.1. The paper reviews Hochreiter's 1991 analysis and compares alternative approaches including time delays, time constants, multiplicative units, and adaptive sequence chunking (§§1–3). Chunking can reduce the effective lag when local subsequences are predictable. The harder tasks here make the intervening sequence unpredictable, so that local compression does not supply an easy route to the answer (§2.9, §5.2).

## Method

**Constant error carousel (CEC).** For the isolated self-connected unit $`j`$, the authors require $`f'_j(net_j(t))w_{jj}=1.0`$. They implement this using an identity activation and a fixed self-connection $`w_{jj}=1.0`$. With no additional input, the activation carries forward unchanged. For the full network, the authors analyze the retained cell-state gradient path under their truncation rule (§3.2, Appendix A.2).

**Memory cell and read/write gates.** The input gate $`in_j`$ scales the transformed candidate input $`g(net_{c_j}(t))`$. The output gate $`out_j`$ scales the exposed state after transformation by $`h`$. In the notation of §4.1 (pp. 1743–1744), $`y^{in_j}(t)`$ and $`y^{out_j}(t)`$ are the respective gate activations:

```math
s_{c_j}(0)=0,\qquad s_{c_j}(t)=s_{c_j}(t-1)+y^{in_j}(t)g(net_{c_j}(t)),\quad t>0.
```

```math
y^{c_j}(t)=y^{out_j}(t)h(s_{c_j}(t)).
```

A block can share its input and output gates across several cells (§4.4, Appendix A.1). The experimental activation functions described in Appendix A.1 are $`f(x)=1/(1+\exp(-x))`$ for the gates, $`h(x)=2/(1+\exp(-x))-1`$, and $`g(x)=4/(1+\exp(-x))-2`$. Tasks 2a and 2b use an input gate only, the identity for $`h`$, and a logistic sigmoid for $`g`$ (§5.2).

**Truncated learning rule.** The authors use a variant of real-time recurrent learning (RTRL). They truncate propagation into earlier unit activations through the net inputs of the cells and their gates, while errors at those inputs still contribute to updates of the incoming weights. The internal state-to-state derivative retained by this calculation is $`1`$ (Appendix A.2, equations A.28 and A.33). The output gate and $`h'`$ can scale the error on entry to the CEC, and differentiated write terms can scale it on exit. The intervening factors equal $`1`$ (equation A.39). Error contributions arriving at different times can add inside the same cell (§§4.2, 4.5).

**Implementation and limits.** Appendix A.1 carries forward the most recent partial derivatives of cell states with respect to weights into the cell and its input gate (equations A.23 and A.25). Update complexity is $`O(W)`$ per time step for $`W`$ weights, and storage is $`O(W)`$ independent of sequence length (equation A.27 and following text, p. 1774). If a cell's inputs are mostly positive or mostly negative, its internal state tends to drift toward a region where $`h'`$ is small (§4.8). The authors use negative initial input-gate biases to mitigate early drift and negative initial output-gate biases in selected experiments against what §4.7 calls the “abuse problem”, in which cells are misused early in learning, for example as bias cells (§§4.7–4.8).

## Results

All six experiments use artificial sequences and online learning. Experiment 1 permits short lags. The later tasks were designed to prevent easy learning from short-lag training exemplars (§5). Table numbers and page locators here refer to the supplied journal version.

**Experiment 1, embedded Reber grammar (§5.1, Table 1, p. 1753).** The network predicts which symbols can come next. To predict the penultimate symbol, the network must retain the second symbol. The LSTM setup used 256 training strings and 256 separate test strings per pair of sets. Table 1 reports 100% success after 8440 sequence presentations for the three-block, size-2 LSTM at learning rate 0.5, and 97% after 9500 for the four-block, size-1 LSTM at the same rate. The table notes report two failures across 150 LSTM trials. The earlier systems' results came from separate studies, and the RTRL runs used a sequence distribution with more short-lag cases (§5.1.2).

**Experiment 2, predicting a delayed symbol (§5.2, Tables 2–3, pp. 1754–1756).** In task 2a, two fixed templates differ at the first and last symbols. The table compares the following runs at delay $`p=100`$, with means reported over 18 trials. Training was stopped after 5 million sequences because computation time was limited, so “> 5,000,000” means that no run had succeeded by then.

| Method | Successful trials (%) | Success after (training sequences) |
|---|---:|---:|
| RTRL | 0 | > 5,000,000 |
| BPTT | 0 | > 5,000,000 |
| Two-net sequence chunker (CH) | 33 | 32,400 |
| LSTM | 100 | 5,040 |

A separate hierarchical chunker could also always solve task 2a quickly, according to the authors. In task 2b, the intervening symbols are randomized to remove the local regularities. LSTM succeeded in all 18 trials at $`p=100`$, after a mean of 5680 presentations. In task 2c the relevant symbol occurs second, and a trigger cues the final-symbol prediction after random distractors. Success required final prediction errors below 0.2 on both output units across 10,000 successive random sequences. The rows below are selected from Table 3, with means of 20 trials per setting.

| $`q`$ (time lag −1) | $`p`$ (available distractor symbols) | Weights | Success after (training sequences) |
|---:|---:|---:|---:|
| 50 | 50 | 364 | 30,000 |
| 1000 | 1,000 | 6064 | 49,000 |
| 1000 | 50 | 364 | 203,000 |

The last two rows hold $`q`$ fixed. The setting with fewer available symbols presents each distinct distractor more often and trains more slowly in sequence presentations. Table 3's lag convention is explicit in §5.2.3. Table 10 prints $`q`$ in its summary lag column for task 2c.

**Experiment 3, signal and noise on the same channel (§5.3, Tables 4–6).** Task 3a uses early class-defining values and later Gaussian noise. The authors report that random weight guessing solved this simple task faster than LSTM. Task 3b also perturbs the early signal. Task 3c adds noise to real-valued targets, so minimizing squared error calls for predicting the conditional mean. Table 6 (p. 1760) gives the following averages over 10 trials at minimum sequence length $`T=100`$: the number of training sequences until the stopping criterion was met, and the fraction misclassified on an additional post-training test set of 2560 sequences. Here $`N`$ is the number of information-bearing elements at the start.

| $`N`$ | Sequences to stopping criterion | Fraction misclassified | Average difference to mean |
|---:|---:|---:|---:|
| 3 | 269,650 | 0.00558 | 0.014 |
| 1 | 565,640 | 0.00441 | 0.012 |

**Experiments 4–6, continuous values and temporal order (§§5.4–5.6, Tables 7–9).** For addition, the network must reproduce a scaled sum of two marked inputs at sequence end. For multiplication, it must predict their product. In the temporal-order tasks, it assigns different classes to sequences with different orders of widely separated relevant symbols. Each row gives mean counts of wrong predictions from test sets of 2560 sequences and mean training presentations to the stopping criterion. The authors use 20 trials for task 6a and 10 for the other rows. The criteria and training sequence lengths differ across tasks.

| Experiment and setting | Wrong predictions | Training sequences to criterion |
|---|---|---:|
| 4, adding, minimum lag 50 (Table 7) | 1 out of 2560 | 74,000 |
| 4, adding, minimum lag 250 (Table 7) | 0 out of 2560 | 209,000 |
| 4, adding, minimum lag 500 (Table 7) | 1 out of 2560 | 853,000 |
| 5, multiplying, $`n_{seq}=140`$ (Table 8) | 139 out of 2560 | 482,000 |
| 5, multiplying, $`n_{seq}=13`$ (Table 8) | 14 out of 2560 | 1,273,000 |
| 6a, temporal order of two symbols (Table 9) | 1 out of 2560 | 31,390 |
| 6b, temporal order of three symbols (Table 9) | 2 out of 2560 | 571,100 |

In experiment 5, $`n_{seq}`$ sets the threshold for the number of sequences with absolute error above 0.04 among the 2000 most recent training sequences. Under the stricter threshold the model takes longer to reach the criterion and makes fewer test errors. In experiment 6a, the paper describes learned solutions that encode the second symbol differently according to the first stored symbol (§5.6, pp. 1764–1765).

**Source discrepancies and experimental scope.** Section 5.1.5 says LSTM always learns the embedded grammar, while Table 1 records two failures and reports two rows at 97%. This page uses the table values. In Table 10's legend the ranges attached to $`h1`$ and $`g2`$ are reversed relative to Appendix A.1 and the experiment-specific descriptions such as §§5.1.4 and 5.2.3. Table 11 describes task 2a as having “no test set,” while §5.2.1 describes 10,000 post-training draws from the same two available strings. Those draws assess the success criterion on the two templates. The paper's quantitative claims refer to these synthetic setups. Section 6.1 lists four limitations. The truncated algorithm will not easily solve problems like strongly delayed XOR, where storing only one of the inputs does not reduce the expected error. In theory the full gradient would get round this, but the authors advise against it: it costs more computation, constant error flow can be shown only for the truncated version, and a few experiments without truncation showed “no significant difference to truncated LSTM”. Each memory cell block needs two additional gate units, although this does not increase the number of weights by more than a factor of 9 relative to standard recurrent nets, and the experiments use comparable weight numbers. Because of the constant error flow through the CECs, LSTM generally runs into problems similar to those of a feedforward net seeing the entire input at once: tasks such as the 500-step parity problem can be solved quickly by random weight guessing but not by truncated LSTM with small weight initializations. The authors add that this feedforward-like behaviour is also why LSTM so clearly outperforms previous approaches on many nontrivial tasks with significant search spaces. Like all gradient-based approaches, LSTM suffers from a practical inability to count discrete time steps precisely: if it matters whether a signal occurred 99 or 100 steps ago, an additional counting mechanism seems necessary, whereas distinctions such as 3 versus 11 steps pose no problem (pp. 1766–1767).

## Figures

[figure-extract-deferred] Figures 1–4 are described from the journal captions and the in-figure labels.

- **Figure 1 (p. 1744).** The caption identifies the memory cell and the gate units and describes the one-step recurrent feedback of weight 1.0. Inside the drawing, the labels $`g`$ and $`h`$ identify the input and output transformations. The recurrent loop carries a separate 1.0 label.
- **Figure 2 (p. 1745).** The caption identifies the architecture for experiment 6a, with only the bias of the noninput units left out: eight input units, four output units and two blocks of size 2. The in-figure labels mark the input and output gates beside each block. The caption says the example assumes dense connectivity and, for simplicity, shows the outgoing weights of only one type of unit per layer. All the connections shown are modifiable, but under the truncated update rule error flows back only through connections to output units and through the fixed self-connections within cell blocks, which are not drawn.
- **Figure 3 (p. 1751).** The caption identifies the Reber grammar transition diagram. The edge labels are symbols emitted along a path. The drawing marks entry with B and exit with E.
- **Figure 4 (p. 1751).** The caption identifies the embedded Reber grammar and says each box is a copy of the original grammar. The visible T and P labels flank the upper and lower boxes, respectively. The branch-specific symbol must match on both sides of the embedded grammar.

Source: Hochreiter and Schmidhuber (1997), *Long Short-Term Memory*, Figs. 1–4 (this attribution covers every figure above).

## Key innovation

Combining an additive state recurrence with a fixed self-connection and learned read/write gates gives the training signal a protected path across time. The architecture-specific truncation removes other recurrent paths from the gradient computation while retaining this path and updates to the incoming weights. This ties the long-lag mechanism to an efficient training rule (§4, Appendix A).

## Lineage

**Grew out of**

- Robinson, 1987, The utility driven dynamic error propagation network (RTRL) (`robinson1987rtrl`; method; no page here). For: an appropriate gradient-based learning algorithm for this architecture (truncated). Kept: real-time recurrent learning, a gradient-based learning rule for recurrent networks. Changed: adapted to the multiplicative input and output gates, and truncated outside the memory cells. “We use a variant of RTRL (e.g., Robinson & Fallside, 1987) that takes into account the altered, multiplicative dynamics caused by input and output gates.” (PDF p. 12)
- Williams, 1990, An efficient gradient-based algorithm for on-line training of recurrent network trajectories (truncated BPTT) (`williams1990bptt`; method; no page here). For: an appropriate gradient-based learning algorithm for this architecture (truncated). Kept: cutting off the backward flow of the error signal instead of following it further back in time. Changed: the cut is made where the error reaches the inputs of a memory cell or gate, while inside the cell the error still flows back. “To ensure nondecaying error backpropagation through internal states of memory cells, as with truncated BPTT (e.g., Williams & Peng, 1990), errors arriving at memory cell net inputs ... do not get propagated back further in time” (PDF p. 12)

**Source not named**

- The multiplicative input and output gate units: no source is given; earlier networks with multiplicative units are only listed as previous work that differs.
- The constant error carousel: derived in the paper itself; no source is given beyond the reviewed error-flow analysis.

**Led to**

- [Seq2Seq](src-seq2seq-2014.md) (method)
- [Mixture-of-experts layer](src-moe-2017.md) (method)

## Connections

- [src-moe-2017](src-moe-2017.md) (led-to) Mixture-of-experts layer: A later paper whose core contribution grew out of this one.
- [src-seq2seq-2014](src-seq2seq-2014.md) (led-to) Seq2Seq: A later paper whose core contribution grew out of this one.
- [src-bert-2018](src-bert-2018.md) (later-work) BERT: A later paper that takes something from this work into its own.
- [src-fedavg-2016](src-fedavg-2016.md) (later-work) FedAvg: A later paper that takes something from this work into its own.
- [src-fhir-ehr-prediction-2018](src-fhir-ehr-prediction-2018.md) (later-work) Deep learning with electronic health records (FHIR): A later paper that takes something from this work into its own.
- [src-flamingo-2022](src-flamingo-2022.md) (later-work) Flamingo: A later paper that takes something from this work into its own.
- [src-gat-2017](src-gat-2017.md) (later-work) GAT: A later paper that sets itself beside this work.
- [src-gpt-1-2018](src-gpt-1-2018.md) (later-work) GPT-1: A later paper that sets itself beside this work.
- [src-hetmedagent-2026](src-hetmedagent-2026.md) (later-work) HetMedAgent: A later paper that takes something from this work into its own.
- [src-llm-memory-survey-2026](src-llm-memory-survey-2026.md) (later-work) Survey of memory for large language models: A later review that describes this work.
- [src-mamba-2023](src-mamba-2023.md) (later-work) Mamba: A later paper that mentions this work.
- [src-metabolite-anticipation-2026](src-metabolite-anticipation-2026.md) (later-work) DeepMet: A later paper that takes something from this work into its own.
- [src-resnet-2015](src-resnet-2015.md) (later-work) ResNet: A later paper that mentions this work.
- [src-scaling-laws-2020](src-scaling-laws-2020.md) (later-work) Scaling laws for neural language models: A later paper that sets itself beside this work.
- [src-sentence-bert-2019](src-sentence-bert-2019.md) (later-work) Sentence-BERT: A later paper that sets itself beside this work.
- [src-transformer-2017](src-transformer-2017.md) (later-work) Transformer: A later paper that mentions this work.
- [src-world-models-2018](src-world-models-2018.md) (later-work) World Models: A later paper that takes something from this work into its own.
- [src-zero-shot-planners-2022](src-zero-shot-planners-2022.md) (later-work) Language models as zero-shot planners: A later paper that sets itself beside this work.

## Common confusions

- **Cell state and cell output.** The input gate scales the new contribution to the internal state. The output gate controls how much of the transformed state is visible, so closing that gate does not erase the state (§4.1).
- **Original cell and forget-gated LSTM.** The state in the 1997 equation carries forward with coefficient $`1`$. The learned forget gate that multiplies the previous state belongs to a later extension. Input gating controls the new write, as shown in the forward equations above.
- **The 1997 cell and later gated units.** A recurrent unit with gates is not necessarily an LSTM. [src-bahdanau-attention-2014](src-bahdanau-attention-2014.md) records one that is not: its recurrent unit is a gated hidden unit with update and reset gates, which, as that page reports, its paper calls similar to the LSTM unit and says LSTM units could replace. The 1997 memory cell has an input gate and an output gate (§4.1). This is a vault comparison; the 1997 paper discusses none of this later work.
- **Constant error flow and constant state.** The gradient component on the CEC follows a unit derivative under truncation. The state itself can change when a write is made. Gate and activation factors at the ends of the path can attenuate credit assignment (§§4.5, 4.8, Appendix A.2).
- **Delayed target and long test sequence.** The experiment design requires a meaningful minimum delay between an informative input and the teacher signal during training. A long test string alone would not establish this property (§5, pp. 1748–1750).
- **The paper's short-term and long-term memory, and the vault's other senses.** The paper says recurrent networks can store “representations of recent input events in the form of activations (short-term memory, as opposed to long-term memory embodied by slowly changing weights)” (§1). In those terms the memory cell keeps a short-term, activation-held memory across long time lags, while the weights remain the long-term memory; the paper does not gloss its own name, so this reading of “long short-term memory” is this page's. Other vault pages use the words in other senses. [src-memorybank-2023](src-memorybank-2023.md) and [src-mem0-2025](src-mem0-2025.md) use “long-term memory” for a store kept outside a language model that persists beyond its context window, without changing the model's weights. [src-llm-memory-survey-2026](src-llm-memory-survey-2026.md) uses short-term and long-term as a persistence axis, how long information can influence an answer, on which some recurrent states count as long-term. This is a vault comparison; the 1997 paper discusses none of these works.

## Glossary terms

- **Constant error carousel (CEC)** — linear internal path with a fixed self-connection of weight 1.0, which passes gradient contributions unchanged under the truncated rule.
- **Memory cell block** — group of memory cells that share input and output gate units.
- **Input gate** — learned multiplicative control over the candidate state update.
- **Output gate** — learned multiplicative control over the exposed, transformed cell state.
- **Minimal time lag** — shortest relevant interval before the corresponding teacher signal in a specified task.
- **State drift** — when a cell's inputs are mostly positive or mostly negative, its internal state can drift toward a region with low readout derivative (§4.8).

## Quotes

> “no need to store activation values observed during sequence processing in a stack with potentially unlimited size” — §4.6, p. 1747.

> “Only within memory cells, are errors propagated back through previous internal states” — §4.5, p. 1746.

## Open Questions

- What happens on real sequences with noisy, irregular observation times? The authors propose time-series prediction, music composition and speech processing as applications to test (§7). For longitudinal health prediction, an analogous question is whether useful events can be retained across irregular visits while performance is validated on an independent cohort.
- Which architectures or training signals help when the first stored observation does not reduce expected loss until a distant second observation arrives? The strongly delayed XOR example marks this limitation of the truncated rule; the paper names the full gradient as a remedy in theory only and does not recommend it (§6.1).
- How should a model represent elapsed time when an application needs precise timing? Section 6.1 distinguishes coarse recency, which poses no special problem, from counting exact steps, which it treats as a practical limitation of gradient-based learning, for which “an additional counting mechanism seems necessary”.
