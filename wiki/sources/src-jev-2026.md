---
title: "Jev: TypeSafe AI documentation, cookbooks, and reference"
type: source
tags: [NLP, RL, classification, calibration, uncertainty, structured-decisions, SDK]
created: 2026-10-06
last_updated: 2026-12-24
status: cross-verified
sources: [typesafe2026jev]
citation_key: typesafe2026jev
url: https://docs.typesafe.ai/introduction
year: 2026
category: nlp
architecture_family: other
paradigm: reinforcement-learning
key_innovation: "A shared-state API for atomic, typed semantic decisions, exposing outcome probabilities so application code can combine answers and route uncertainty."
lineage: []
task: semantic-classification-and-scoring
venue: "TypeSafe AI official technical documentation"
publisher: "TypeSafe AI"
source_kind: publisher-documentation-snapshot
source_captured_on: 2026-10-05
year_basis: "Snapshot year; no scholarly publication year or individual author byline asserted."
classification_basis: "Text decision service; RLCD is publisher-described training. Undisclosed backbone recorded as other, without asserting a non-Transformer architecture."
audit_scope: facts-and-teaching
audited_on: 2026-10-21
audited_by: paper-audit-v0.21.0
cross_model_verified_by: codex(gpt-6.1-sol)   # dual Gate 2 2026-10-21 (mixed route: GPT ingest + Claude Step-6 FIX-1..3): codex(gpt-6.1-sol) + claude(claude-opus-5-5), report _meta/audit-reports/2026-10-21-0612-src-jev-2026.md
cross_model_verified_on: 2026-10-21
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Jev: TypeSafe AI documentation, cookbooks, and reference (2026 snapshot)

## TL;DR
TypeSafe presents Jev as a text decision model: provide shared context and narrowly specified Choice, Score or Noul questions, and receive typed answers with outcome probabilities. Application code controls calculation, combinations, actions and uncertainty routing. This page digests the official technical corpus captured on 2026-10-05 between 23:58 and 23:59 UTC (2026-10-06 in UTC+1); its calibration, performance and reliability claims are publisher claims, which this page records but does not independently validate.

## 🎓 For the newcomer

- **Intuition.** Instead of asking a chatbot to write an explanation and then parsing it, ask a small question with a defined answer space: which category, how strong on a rubric, or how likely a yes/no condition is. Ask several independent questions about the same record, then use ordinary code to decide what happens next. [Introduction](https://docs.typesafe.ai/introduction), [Primitives](https://docs.typesafe.ai/primitives).
- **Prerequisites.** The page on [language models](../concepts/language-model.md) provides the text-model background; the one on [prompting](../concepts/prompting.md) explains specifying tasks through input. The one on [fine-tuning](../concepts/fine-tuning.md) helps distinguish request-level adaptation from changing model weights. These links explain concepts, not Jev's undisclosed backbone.
- **Analogy.** An epidemiology workflow might turn a narrative record into several adjudication fields, preserve uncertainty, and send ambiguous records for review before applying a deterministic eligibility rule. This is an analogy only: Jev probabilities are model judgments about supplied text, not validated clinical measurements, causal effects or guarantees about the underlying patient. A missing statement and a false statement need separate criteria.
- **Why it mattered.** The useful design target is a small semantic decision inside a controlled software workflow. The documentation connects typed outputs, uncertainty and batching to applications such as extraction checks, retrieval filtering and routing. Its description of Jev as the first “System One” model is publisher positioning; historical priority is not established here. [System One](https://docs.typesafe.ai/concepts/system-one).

## Background

This corporate documentation snapshot covers Documentation, Cookbooks and Reference. The immutable archive contains 110 publisher Markdown pages across those sections. It also preserves the official `llms.txt` index and 37 static assets with URLs, capture times and SHA-256 hashes. The legal landing is excluded; external video, social icons and a dynamic code-placeholder embed are recorded as exclusions in the asset manifest. These boundaries do not establish site-wide legal or media completeness.

The digest covers the conceptual contracts, application recipes and reference navigation. Full source examples and symbol documentation remain in the archived publisher pages; they were not executed, and this page does not certify every SDK implementation. The source frames System One as fast structured judgment, complementing code and generative/reasoning models. Its [AI primer](https://docs.typesafe.ai/introduction/machine-learning-primer) describes **RLCD**, reinforcement learning for calibrated decisions, as a third post-training approach for pretrained language models, beside RLHF and RLVR, which it shows for context. The cited design/training pages do not provide enough detail to reconstruct a backbone, training dataset, reward implementation or independent calibration evaluation. The low confidence label reflects those limits, rather than uncertainty about the archived API syntax.

## Method

**Shared state and atomic questions.** `POST https://api.typesafe.ai/v1/systemone` accepts `model`, `state` and a map of `questions`. State can be a string, JSON object or array of text values; Jev does not directly accept image, audio or video inputs in this snapshot. Each question is evaluated independently against the same state, in parallel. Question IDs associate outputs with application fields but are not shown to the model; option names and descriptions are shown. One question should express one judgment, with the relevant definitions and boundary cases stated explicitly. [State](https://docs.typesafe.ai/concepts/state), [API](https://docs.typesafe.ai/api), [How to build](https://docs.typesafe.ai/concepts/how-to-build-with-system-one).

| Primitive | Question specification | Returned judgment | Practical interpretation |
|---|---|---|---|
| [Choice](https://docs.typesafe.ai/primitives/choice) | Named options with descriptions | Selected `choice`, option `probabilities`, `confidence` | Select one defined category; represent absence/unknown explicitly where needed. |
| [Score](https://docs.typesafe.ai/primitives/score) | Ordered array of descriptive levels, 2–10 levels, numbered from 0 | Expected `score`, level `probabilities`, `legend`, `confidence` | Grade an ordinal rubric; the expectation is over level positions, not an exact measured physical quantity. |
| [Noul](https://docs.typesafe.ai/primitives/noul) | Yes/no instructions; optional true/false criteria | `noul`, the probability of yes | Threshold the probability directly; the API supplies no separate Noul `confidence`. |

Instructions and criteria can themselves use JSON structure. Start with clear descriptions; add structured rules or boundary examples when those make the task less ambiguous. Structured formatting does not resolve contradictory instructions or make semantic judgments infallible. [Advanced: structure](https://docs.typesafe.ai/primitives/advanced).

**Probability and confidence.** The source distinguishes predicted outcome probabilities from the `confidence` statistic derived from their distribution. Calibration concerns groups of predictions; it does not guarantee one answer ([System One](https://docs.typesafe.ai/concepts/system-one)). For a Noul probability $`p`$, the documented optional confidence-style measure is $`|2p-1|`$, computed by the application. For a Choice with $`n`$ options:

```math
\mathrm{confidence}=\frac{p_{\max}-1/n}{1-1/n}.
```

Only the largest probability enters that Choice formula: $`(0.6,0.3,0.1)`$ and $`(0.6,0.2,0.2)`$ both yield 0.4. For a Score with levels $`0,\ldots,n-1`$, probabilities $`p_i`$ and most likely level $`m`$:

```math
\mathrm{confidence}=\max\left(0,1-\frac{\sum_i p_i|i-m|}{\mathrm{MAD}_{\mathrm{unif}}}\right),\qquad \mathrm{MAD}_{\mathrm{unif}}=\frac{1}{n}\sum_i\left|i-\frac{n-1}{2}\right|.
```

Thus neighboring versus distant alternatives matter for Score confidence. The documented distributions $`(0,0.5,0.5)`$ and $`(0.5,0,0.5)`$ have Score confidence 0.25 and 0 respectively; Choice confidence would be 0.25 for both. Score probabilities $`(0,0.57,0.43)`$ produce score 1.43 and confidence approximately 0.35, as the source reports. None of these confidence numbers is an independently estimated probability that the selected answer is correct. [Confidence](https://docs.typesafe.ai/confidence).

**Code owns composition and actions.** [Speculative fan-out](https://docs.typesafe.ai/patterns/fan-out) asks many independent questions, including conditional questions whose outputs code may ignore. [Composite scoring](https://docs.typesafe.ai/patterns/composite-scoring) combines atomic judgments using application-defined weights. [Confidence-gated routing](https://docs.typesafe.ai/patterns/confidence-routing) and [intent routing](https://docs.typesafe.ai/patterns/intent-routing) send results to deterministic handlers, specialist models or humans. Thresholds depend on consequences and validation on the application's own labeled data. The jaggedness page reports that irrelevant large state can reduce accuracy; as an editorial caution, escalation to another model does not by itself establish correctness.

**Cookbook application atlas.** Each linked recipe and its complete publisher Markdown are archived. The table records the application method, not a certification of its code or deployment suitability. Model version: the two self-consistency recipes ran production `jev-latest`, which resolved to `jev-1.13.0`; every other linked recipe pins `jev-1.12`, an earlier model than the `jev-1.13.0` snapshot described below, so the atlas and the results drawn from it are not evidence for 1.13 workloads in general.

| Recipe | Method and useful boundary |
|---|---|
| [Self-consistency: nouls](https://docs.typesafe.ai/cookbooks/consistency_noul_cookbook) | Repeat judgments, preserve probabilities and route the uncertain band to review; repeated stability does not measure truth. |
| [Self-consistency: choices](https://docs.typesafe.ai/cookbooks/consistency_choice_cookbook) | Compare repeated labels and automatic-action coverage after abstention; agreement and accuracy are different endpoints. |
| [Parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions) | Batch a regulatory briefing's questions about one document; savings depend on shared-state and workload conditions. |
| [Re-ranking](https://docs.typesafe.ai/cookbooks/rerank_typesafe) | BM25 supplies candidate legal passages; semantic judgments rerank the shortlist. Missing candidates remain a retrieval limitation. |
| [Line-by-line search](https://docs.typesafe.ai/cookbooks/semantic_find) | Choice selects among 218 Terms-of-Service line IDs; a companion Noul checks whether an answer exists. |
| [Structure recovery](https://docs.typesafe.ai/cookbooks/autoformat) | Two requests join hard-wrapped lines and classify blocks; code reconstructs Markdown. |
| [Function calling](https://docs.typesafe.ai/cookbooks/function_calling) | Select typed functions and closed-set arguments from natural-language trading requests; code executes the selected call. |
| [Skill suggestion](https://docs.typesafe.ai/cookbooks/skill_suggestion) | Two requests shortlist and re-check candidates to select at most one skill from a 182-skill Hermes catalog. |
| [Entity alignment](https://docs.typesafe.ai/cookbooks/entity_alignment) | One Score and three companion Nouls assess 450 candidate beer-product pairs and expose disagreeing fields. |
| [Classifying RAG passages](https://docs.typesafe.ai/cookbooks/classifying_rag_passages) | Before the answering model, four Noul questions per query–passage pair (relevance, answer evidence, contradiction of the query's premise, prompt injection) feed ordered rules in code that add the passage as evidence, add it as conflicting information, or drop it. |
| [Double-checking citations](https://docs.typesafe.ai/cookbooks/citation_check) | A Choice checks whether a supplied quote's context supports a claim; it does not independently resolve a DOI or verify bibliographic identity. |
| [Guardrails for LLMs](https://docs.typesafe.ai/cookbooks/llm_guardrails) | Input/output hazard and severity judgments trigger pass, review, block or route; prompt-injection resistance remains a separate limitation. |
| [SDE cascade](https://docs.typesafe.ai/cookbooks/sde_cascade) | A smaller generative model extracts fields, Jev checks them, and a reasoning model handles escalations. |
| [Date extraction](https://docs.typesafe.ai/cookbooks/date_extraction_cookbook) | Choose stated date parts and represent unstated parts explicitly; calendar resolution, relative offsets and validity checks happen in code. |
| [Pre-parsed value extraction](https://docs.typesafe.ai/cookbooks/pre_parsed_value_extraction_cookbook) | Regex overfinds candidate spans; Choice selects a span that code copies and normalizes. Constraining the candidate set prevents inventing a new span but cannot ensure selecting the right one. |
| [Hierarchical classification](https://docs.typesafe.ai/cookbooks/hierarchical_classification) | Parallel beam search traverses patent, retail, biomedical or code taxonomies. The length-normalized geometric mean of edge probabilities is a ranking score, not an established calibrated leaf posterior. |
| [Autoresearch feature discovery](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery) | A generative model proposes questions; Jev produces numeric features; CatBoost predicts from wine-tasting notes; errors and feature importance guide new questions. The loop decides on 1,200 development reviews; 800 held-out reviews that the loop never reads are scored after it finishes (one dataset, one run). |
| [Classification using confidence](https://docs.typesafe.ai/cookbooks/classification_using_confidence) | Classify SEC filings into industry groups and fall back to broader divisions when confidence is low; every filing still receives a label, and the granularity/correctness trade-off depends on this dataset. |

The [smart-home demo](https://docs.typesafe.ai/demos/smart-home) additionally illustrates structured decisions in an application. Its publisher Markdown is archived; the page embeds an externally hosted video, which was not captured or interpreted. The [use-case map](https://docs.typesafe.ai/concepts/use-case-map) is a menu of proposed workflows, not evidence of validated deployments in each industry.

**Reference and operational contracts.** The archive includes HTTP fields and errors; Python asynchronous/synchronous clients, question/answer types, retries, exceptions and constants; JavaScript client classes, interfaces, type aliases and helpers; model information; jaggedness; and the publisher agent-skill page. See [HTTP API](https://docs.typesafe.ai/api), [Python reference](https://docs.typesafe.ai/sdk/python/api), [JavaScript reference](https://docs.typesafe.ai/sdk/javascript/api) and the archived Reference pages. Python uses `system_one`; JavaScript uses `systemOne`. Python can parse answers into a supplied Pydantic response model. Public API-key placeholders are source examples, not credentials used in this ingest.

| Snapshot item | Publisher-documented value or behavior |
|---|---|
| Model version | `jev-1.13.0`; `jev-latest` and `jev-preview` both resolve to it at capture. Aliases move; record the returned version and pin a version when thresholds depend on it. |
| Context limits | 64k tokens for state plus all questions; separately, 32k for state plus the longest question. |
| Price | $42 per billion input tokens / $0.042 per million input tokens; output tokens free. Historical cookbook cost assumptions may differ. |
| Rate limits | 100K tokens per second / 80 requests per second, explicitly described as dynamically changing without notice. |
| Domain adaptation | Publisher says the same weights serve every account, with no customer fine-tuning or LoRA; adapt state, instructions and criteria instead. |
| Language | English is the primary training language and, at capture, where accuracy is best; other languages, including CJK scripts, are handled but not equally well, and the publisher advises testing on one's own content. |
| Python changes | Changelog v0.7.2, 2026-09-26; v0.7.0 changes serialization from msgspec to Pydantic; v0.6.0 changes Score criteria to an ordered array. |
| JavaScript changes | Changelog v0.6.0, 2026-09-15, likewise changes Score criteria to an ordered array. |
| Logging | Python usage warns that debug logs include request/response bodies without redaction, despite redaction of sensitive headers. Record-level confidentiality therefore depends on application logging choices too. |
| Response compatibility | Python warns and skips unrecognized answer kinds; unknown extra fields on recognized responses are ignored. Inspect `raw_http_response` when diagnosing forward compatibility. |

The HTTP reference caps Choice at 255 options (one cookbook notes that a Choice works reliably up to roughly 240) and distinguishes a missing or invalid API key (`401`), invalid request shape (`422`), rate limiting (`429`) and overload (`529`). Retry rate-limit/overload responses with backoff. The [JavaScript retry contract](https://docs.typesafe.ai/sdk/javascript/api/interfaces/RetryPolicy) defaults to two retries after the initial attempt, retrying connection/time-out failures and HTTP 408, 429 and 500–599; it honors bounded `Retry-After` delays. The [client reference](https://docs.typesafe.ai/sdk/javascript/api/classes/TypeSafeClient) defines timeout per attempt and per-call cancellation, so a timeout value alone is not a total retry-loop deadline. Python usage also describes HTTP/2 multiplexing and gateway-specific base URLs; those are transport/integration options, not model accuracy changes.

Source locators: [Models](https://docs.typesafe.ai/models), [Python usage](https://docs.typesafe.ai/sdk/python/usage), [Python changelog](https://docs.typesafe.ai/sdk/python/changelog), [JavaScript changelog](https://docs.typesafe.ai/sdk/javascript/changelog). These are dated source facts, not current service availability, pricing promises or integration-test results. Legal documents and enterprise retention terms are outside this capture's scope.

## Results

All results below are publisher examples. Their code was not run during ingest, and repeated-output agreement, task accuracy, latency and coverage must not be conflated.

| Source experiment | Reported result | Scope and qualification |
|---|---|---|
| [Noul self-consistency](https://docs.typesafe.ai/cookbooks/consistency_noul_cookbook) | Mean per-question probability SD 0.0102; the borderline covered judgment spans 0.43–0.53; mean latency 111 ms | One auto-insurance claim, 14 questions, 15 repeats per condition; production `jev-latest` sampled 2026-09-11. A fresh irrelevant UID is added to each call, so this is not a test of identical-request determinism. |
| [Choice self-consistency](https://docs.typesafe.ai/cookbooks/consistency_choice_cookbook) | Agreement 90.8%; 2 of 8 questions flip. Requiring top probability ≥0.60 gives reported agreement 99.2% and automatic labeling 74.2%; mean latency 114 ms | One borderline moderation post, 8 questions, 15 repeats, likewise fresh UIDs. Abstention changes coverage; agreement does not establish correctness. |
| [Parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions) | Batching is 12.2x cheaper and 10.0x faster with no change in answers | A 13-question regulatory briefing over the GDPR Wikipedia article, run on `jev-1.12`. The speed ratio sums the 13 single-call latencies, so it assumes the single calls run one after another; the source notes that firing them concurrently shrinks the gap, while the cost saving holds however the calls are fired. The publisher's "no change in answers" summarises 5 repeats each way: most answers were identical on every call, and the two questions with run-to-run noise agreed within that noise. These are workload-specific ratios, not general throughput guarantees. |
| [Re-ranking](https://docs.typesafe.ai/cookbooks/rerank_typesafe) | Top-1 accuracy 5% → 18%; top-10 accuracy 38% → 62% | BM25 shortlists of 30 passages for 40 CLERC legal queries, run on `jev-1.12`. Values are those the recipe reports in its description and results section; no independent reproduction or significance analysis is supplied here. |
| [Confidence classification](https://docs.typesafe.ai/cookbooks/classification_using_confidence) | At a 0.9 confidence cutoff, 27/30 confident filings have the correct group (90%), versus 12/30 less-confident filings (40%). Reporting that less-confident half as broader divisions gives 70%; the mixed-granularity policy yields 48/60 useful answers versus 39/60 correct groups when always selecting a group. | 60 SEC annual reports, 75 SIC industry groups, scored against filer-chosen codes; run on `jev-1.12` on 2026-08-12. Filer codes are self-reported and can go stale, so the publisher filtered the 60 down to filings whose own text supports the code they carry; the numbers therefore "measure the recipe rather than the state of EDGAR's metadata". Confidence selects a subset and coarsening changes the task; these values do not imply universal confidence-to-accuracy conversion. |

The Noul recipe illustrates a three-way band: below 0.30 → no; 0.30 through 0.70 inclusive → uncertain; above 0.70 → yes. The publisher calls the band illustrative, "neither a calibrated guarantee nor an optimized threshold", and says production boundaries should be set "from labeled examples and from the cost of incorrect decisions and of review"; an automatic decision that clears the band "is not shown to be correct". The feature-discovery recipe illustrates an adaptive workflow. It holds 800 of its 2,000 reviews out of every loop decision and scores them after the loop finishes; the publisher calls the result "one dataset and one run of the loop", and its own next steps add a final test set "untouched by both feature discovery and model selection".

The publisher's [Jev 1.13 jaggedness](https://docs.typesafe.ai/model-jaggedness/jev-1.13), reviewed 2026-10-02, documents literal interpretation of conditions and negations; unreliable counting and math, including weak judgments over numeric representations and Score levels too weakly calibrated to interpolate exact magnitudes; date comparisons; difficulty with indirection and multiple hops; accuracy loss with irrelevant large state; adversarial content in state (an injected instruction, a deliberately misleading framing, or text that argues for its own classification); contradictory instructions and criteria; an observation that in some cases the first Choice option is favoured; and poor suitability for text generation. Its remedies include explicit criteria and thorough testing, reordering options to check that an answer stays consistent, doing numeric conversion and exact arithmetic or calendar operations in code, and reducing distracting state; the cookbooks add setting routing thresholds from labeled examples. These limitations qualify the broad product descriptions of reliable structured decision-making.

## Figures

`[figure-extract-deferred]`: 37 publisher static assets are preserved in `raw/websites/src-jev-2026/assets/`, with referring pages, URLs and hashes in the asset manifest. They include alternate display variants and decorative material; 37 files do not mean 37 independent scientific figures. No raster image is embedded or unviewed plot interpreted here. The confidence formulas and cookbook method descriptions above come from publisher text, not visual extraction. Attribution: TypeSafe AI, official documentation snapshot, captured 2026-10-05 UTC (2026-10-06 in UTC+1). The external hosted demo video is excluded and no video-derived claim is made.

## Key innovation

The source's central design is a typed judgment interface that exposes the outcome distribution rather than relying on free-form generated prose. Its companion workflow decomposes semantic decisions, batches shared-state questions and combines or escalates them in ordinary code. Whether RLCD delivers better calibration than competing training objectives is a separate empirical question; this technical documentation alone does not settle it.

## Lineage

**No parent**: Every possible source is undecided and named below.

**Undecided**

- Kahneman, 2011, Thinking, fast and slow. For: The documentation presents Jev as the first "System One model" and says that this name comes from the concept of fast, intuitive thinking that Kahneman popularised in his book. Against: The documentation credits the book only with the name and the emphasis on fast judgments, and does not say that anything in the design or training of Jev was taken from it.

**Source not named**

- Jev: the documentation names neither the architecture nor a pretrained model from which training started.
- RLCD: named and described by its goal; no algorithm and no source given.
- The three question types (primitives): likened to software primitives, no source named.

## Connections

- [src-rag-2020](src-rag-2020.md) (uses) RAG: A worked example in the Jev documentation builds on retrieval-augmented generation, in which passages are first searched and then handed to a language model that writes the answer. Between the two steps, Jev checks which passages are usable.
- [src-instructgpt-2022](src-instructgpt-2022.md) (compares-with) InstructGPT: The documentation sets Jev's training beside learning from human feedback, the method used for InstructGPT. That method teaches a model to give answers that people prefer; Jev is trained to return decisions with probabilities that match how often they are correct.
- [src-lora-2021](src-lora-2021.md) (compares-with) LoRA: LoRA adapts a trained model by adding small trainable matrices while its weights stay frozen. Jev is not adapted to customers in this way: the same weights serve all of them, and the content of the request shapes the answers.
- [embedding-space](../concepts/embedding-space.md) (contrasts-with) Embedding space: An embedding turns a text into a few hundred numbers with no question attached, whereas Jev answers the questions that the user sends along with the text. The documentation suggests Jev as a replacement for, or an addition to, embeddings when searching for relevant passages.
- [fine-tuning](../concepts/fine-tuning.md) (contrasts-with) Fine-tuning: Jev is not fine-tuned with a customer's data. The same trained model serves every account, and users adapt its answers through what they write in the request.
- [language-model](../concepts/language-model.md) (contrasts-with) Language model: Like a language model, Jev understands text written in natural language. It does not generate text, however: it answers questions with typed decisions and probabilities that software can use directly.
- [prompting](../concepts/prompting.md) (contrasts-with) Prompting: Jev offers an alternative to prompting a language model for a fixed format. Users send material and questions with instructions, add criteria for Choice or Score, and get answers their software can use directly.

## Common confusions

- **Typed output versus correct judgment.** An answer constrained to a valid option can still choose the wrong option or apply the wrong semantic interpretation.
- **Confidence versus correctness probability.** `confidence` is the documented distribution statistic. Calibration is a group-level property; a high statistic does not validate one answer.
- **Noul versus confidence.** `noul` is the probability of yes. Values near both 0 and 1 can be decisive; treating only high Noul values as confident would lose confident negative answers.
- **Noul probability versus degree.** A Noul value is the probability that a yes/no statement is true, not a position on a scale of the thing asked about. A value of 0.5 means yes and no are equally likely, not that a candidate has a medium skill level; bands drawn in code (for example 0.3 to 0.7) were never judged by the model, and a middle value can mean a medium case or an unclear one. To measure degree, use a Score with defined levels. [Noul](https://docs.typesafe.ai/primitives/noul), [Primitives](https://docs.typesafe.ai/primitives).
- **Score versus arithmetic.** A probability-weighted ordinal level is not exact counting, a calendar difference or a continuous physical measurement.
- **Batching versus immunity to distraction.** Independent questions share state efficiently; irrelevant state can still reduce accuracy.
- **Consistency versus accuracy.** Repeating the same mistake can produce high agreement. Abstaining on unstable labels changes both agreement and coverage. The publisher's "self-consistency" recipes repeat the same questions about the same record, adding a fresh throwaway `uid` to each call, and measure how stable the answers are; they do not aggregate answers. That is a different procedure from [self-consistency decoding](src-self-consistency-2022.md), which samples diverse reasoning paths and takes a majority vote over their final answers.
- **Missing versus false.** A fact absent from a record should not silently become a negative fact; define explicit unavailable/uncertain criteria.
- **Request adaptation versus weight updates.** See [prompting](../concepts/prompting.md) and [fine-tuning](../concepts/fine-tuning.md). The source says Jev uses shared weights, and its AutoResearch recipe trains a separate downstream predictor.
- **Application idea versus validated domain tool.** A biomedical taxonomy example or a proposed industry use case does not establish clinical validation, safety or causal identification.

## Glossary terms

- **System One:** TypeSafe's term for models making narrow structured decisions for software; historical priority is not verified here.
- **State:** Shared text or structured text context against which questions are evaluated.
- **Choice:** Selection among named, unordered alternatives with option probabilities.
- **Score:** Probability distribution over ordered descriptive levels, with expected level and confidence.
- **Noul:** Yes/no judgment represented by the probability of yes; a probability, not a degree on a scale.
- **Confidence:** Primitive-specific summary of the returned probability distribution.
- **Calibration:** Agreement between predicted probabilities and observed outcome frequencies across groups; not individual certainty.
- **RLCD:** Reinforcement learning for calibrated decisions, the publisher's training description.
- **Speculative fan-out:** Ask independent, potentially relevant questions together; code determines which answers to use.
- **Jaggedness:** Publisher-documented uneven performance and failure modes for a particular model version.
- **Coverage:** This page's term for the share of answers receiving an automatic decision after applying an uncertainty rule; the publisher reports it as the `automatic` share.
- **Immutable snapshot:** This vault's term for archived publisher bytes with source URLs, capture timestamps and file hashes; subsequent live-site changes do not alter this source.

## Quotes

> “Jev is not a calculator.”

TypeSafe AI, `raw/websites/src-jev-2026/model-jaggedness/jev-1.13.md`, counting/math discussion. [Official page](https://docs.typesafe.ai/model-jaggedness/jev-1.13).

> “Calibration is measured across groups of predictions; it does not guarantee that an individual answer is correct.”

TypeSafe AI, `raw/websites/src-jev-2026/concepts/system-one.md`, discussion of calibrated probabilities. [Official page](https://docs.typesafe.ai/concepts/system-one).

## Open Questions

- What backbone, pretraining data, RLCD reward and calibration datasets underlie Jev? The cited descriptions do not enable a training reproduction.
- How does calibration transfer across domains, languages, option counts, missingness and model versions? Which uncertainty statistic gives the best decision/coverage trade-off on a specified labeled dataset?
- How do literal-rule failures, ordering effects and injected state instructions affect each proposed application under adversarial or noisy records?
- In adaptive feature discovery, do the gains and the chosen question set hold across other datasets, repeated runs and a final test set untouched by both feature discovery and model selection (the publisher's own proposed extension)?
- What are the version-pinned error rates, latency/cost distributions and escalation outcomes compared with explicit baselines? The small cookbook cases do not answer this generally.
- What application-specific validation, logging controls and human adjudication are required before using these methods with sensitive or clinically consequential records? No clinical certification or legal assessment is made here.
