---
title: "LLM-assisted evidence synthesis"
type: concept
tags: [LLM, NLP, evidence-synthesis, systematic-review, literature-mining, information-extraction, human-AI-collaboration, health-bio]
created: 2026-12-23
last_updated: 2026-12-24
status: cross-verified
sources: [wang2025literaturemining, chen2026llmassistedreview, kohane2026guideline, wang2026deepevidence, wang2026pubmind, gao2025mentalhealthkg]
audit_scope: facts-and-teaching
audited_on: 2026-12-23
audited_by: paper-audit-v0.27.2; claude-opus-5-6
cross_model_verified_by: provenance-chain
cross_model_verified_on: 2026-12-23
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** It summarises research for study and is not medical advice or clinical guidance. AI models wrote this page, and it passed the wiki's AI checks: a check of its claims against the wiki's own cross-verified source pages that it cites; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# LLM-assisted evidence synthesis

> **Status: `cross-verified`.** A `concept` page synthesised from the six source pages in its `sources:`. The facts come from those pages; a grouping, an example or a comparison marked as this page's own is not a claim of any source. The page cleared the non-source audit path (source-grounding gate + Gate 3). Its cross-model check is inherited from the cited pages (`cross_model_verified_by: provenance-chain`); no independent-model pass was made on this page itself.

## TL;DR

Large language models (LLMs) are used to help with several steps between a medical question and a summary of the evidence: writing search queries, screening records, extracting data, and preparing overviews.

- **Which steps.** The cited papers mainly test searching, screening and extraction. The last step, turning evidence into guidance, is discussed here mainly through an editorial, which argues for a division of work and tests nothing.
- **How the result is checked.** The papers compare the model with an existing review, with labels made by people, with entries in a trial registry, or with the source text. Each check answers a different question. On this page's reading, none of them shows that a whole review is complete and free of error.
- **What people still do.** They label samples, settle disagreements and correct extracted data. The editorial would also have experts read the primary sources. One team left the extraction step without a human check, and said so.

The six cited papers date from 2025 and 2026. Their numbers come from different tasks and data, so they are not ranked against each other here.

## 🎓 For the newcomer

- **Intuition.** A review of the literature contains different kinds of work: turning a question into a database query, checking which papers are eligible, and finding particular values in them. A language model can draft each of these. Whether the draft can be trusted has to be asked for each step separately.
- **An analogy, and only an analogy.** Think of a new assistant who fills in the screening sheet and the extraction form for you. You would compare a sample of their work with your own before relying on the rest. The likeness ends there. It says nothing about which mistakes a language model makes.
- **Terms used below.**
  - **Language model**: see [language-model](language-model.md). The large models here are given instructions together with a text, and they answer in text. Giving such instructions is called [prompting](prompting.md).
  - **PICO**: population, intervention, comparison and outcome, the four parts of a review question.
  - **Screening**: deciding which of the records found are eligible.
  - **Extraction**: copying particular facts from a paper into a structured form.
  - **Recall**: the share of the relevant studies that was found. **Recall@50** is the share that appears among the first 50 entries of a ranked list. In an invented example, a review has 20 relevant studies and 16 of them are among the first 50, so Recall@50 is 80%.
  - **Cohen's kappa**: a statistic for the agreement between two sets of labels.
  - **Knowledge graph**: a store of statements in which items, such as a drug and a disease, are joined by named relations.
- **Why it matters for health research.** The workload of a review grows with the literature. For each reported result, a question that epidemiologists know from diagnostic tests helps: compared with which reference standard?

## Three ways to put a language model to work

This grouping is this page's own. One system can combine several of them.

1. **Train a model for the task.** [LEADS](../sources/src-medical-literature-mining-fm-2025.md) (Wang et al., 2025) starts from an existing model, Mistral-7B-Instruct, and trains it further on examples of review work. This is [instruction-tuning](instruction-tuning.md), a form of [fine-tuning](fine-tuning.md). The examples were built from a collection of 21,335 systematic reviews with linked publications and trial records. Part of the example answers was written by a GPT model.
2. **Instruct a general model.** [Chen et al. (2026)](../sources/src-llm-assisted-sr-llm-clinical-2026.md) had GPT-5 screen, classify and extract information from titles and abstracts for a systematic review of their own.
3. **Build an agent.** [DeepEvidence](../sources/src-deepevidence-2026.md) (Wang et al., 2026) is a system in which one coordinating agent plans the work and sends out two kinds of helper. One surveys many sources broadly, and the other follows promising leads in depth. The helpers search by writing and running small programs. No new model is trained.

Two further systems turn literature into a searchable resource rather than into a review:

- [PubMind](../sources/src-pubmind-2026.md) (2026) collects statements about genetic variants and disease. A trained filter, a model of the BERT type, first removes unlikely passages. A large language model, LLaMA3.3-70B instruct, then fills in the fields. It was given instructions and examples, without fine-tuning for this task.
- [Gao et al. (2025)](../sources/src-llm-kg-mental-health-2025.md) built a knowledge graph of mental disorders. GPT-4 helped to annotate training examples, people reviewed them, and a separate model trained on the annotated data did the extraction. GPT-4o then checked and scored the output.

One possible confusion: Chen et al. use a language model as the reviewer, and the studies they review are also about language models. These are two separate roles.

## Step by step: what is done and what was measured

### Searching

**From a question to a query.** LEADS receives the PICO elements of a review and writes a search query. It is scored by how many of the studies in the original review the query finds. In a single pass, its recall for publications was 24.68, against 20.92 for the best comparison model in that test, on the scale the paper prints. The paper describes the cut-off for search recall in conflicting ways. This page therefore reads the two values only as a comparison within that test.

**Updating a review.** DeepEvidence was tested on 20 tasks built from pairs of consecutive versions of Cochrane reviews. The authors used pairs whose conclusions changed between the versions. The task was to find the studies that the newer version includes and the older one does not. Two measures give different impressions:

| Measure, 30 proposed trials per task | DeepEvidence | Biomni (another agent) | LLMs with PubMed search |
|---|---|---|---|
| At least one of the added studies was among the 30 | 90.0% | 50.0% | 10.0% |
| Average share of the added studies that were among the 30 | 44.14% | 30.17% | 2.67% |

*(Selected columns; a third comparison system, ToolUniverse, reached 15.0% and 5.06%.)* The first row is the more lenient measure, because one hit is enough. By the second row, on average more than half of the added studies were not among the 30 proposed. The comparison is with other automatic systems. A conventional search by an information specialist was not part of the test.

### Screening

**Ranking the candidates.** LEADS judges each eligibility criterion separately as yes, partial, uncertain or no, and gives a reason. The average of these judgements ranks the candidates. It is a ranking score, not a probability that the study is eligible. The automatic test used 200 reviews with 2000 candidate records each:

| Relevant studies found among the first … | LEADS | GPT-4o |
|---|---|---|
| 50 (Recall@50) | 82 | 81.2 |
| 100 (Recall@100) | 88.9 | 90.2 |

*(Percentages. The reference is the list of studies included in the original review.)* The trained model is slightly ahead at 50 and slightly behind at 100. At either length, some of the reference studies are missing from the list.

**Deciding on each record.** Chen et al. searched PubMed, Embase and Scopus for the period from 1 January 2022 to 6 September 2025 and obtained 12,894 unique records. GPT-5 included 4,609 of them. To check it, the authors drew 500 records at random. Two independent groups of five people screened these, and an independent person settled disagreements. The settled labels served as the reference:

| Comparison on the sample | Result (95% CI) |
|---|---|
| Human group against human group, kappa | 0.741 (0.685–0.796) |
| GPT-5 against the settled labels, kappa | 0.820 (0.765–0.870) |
| GPT-5 against the settled labels, sensitivity | 0.911 (0.866–0.952) |
| GPT-5 against the settled labels, specificity | 0.921 (0.892–0.949) |

The two kappa values compare different pairs, so on this page's reading they do not show that the model screens better than people. The reference is itself made of human judgements that did not always agree.

**Using the error rates.** The authors then used the measured errors to estimate how many studies were truly eligible: 4,361 (95% CI 3,838–4,906), next to the 4,609 that the model had selected. An epidemiologist may recognise the correction of a prevalence for an imperfect test. The estimate corrects the count and does not say which records were judged wrongly. *(Both remarks are this page's.)*

**Sorting the studies into tiers.** GPT-5 also sorted the included studies into evidence tiers, which describe the kind of evaluation and not the risk of bias. In a separate check of 234 studies, its agreement with the settled human tiers was lower than for screening: kappa 0.695 (95% CI 0.611–0.772), with 48 disagreements. The model placed 21 studies in the top tier, which is for randomised, controlled evaluations of a system in live clinical use. The authors reviewed these 21 by hand and confirmed 19. On this page's reading, that does not show how many top-tier studies the model placed elsewhere.

### Extracting

**Text and numbers are scored differently.** LEADS was tested on data from clinical trial publications, with the entries of trial registries as the reference. In the automatic test a text answer counted as correct if it was similar enough to the reference, and a number only if it matched exactly:

| Automatic accuracy | LEADS | GPT-4o |
|---|---|---|
| Participant statistics, text | 0.94 | 0.55 |
| Participant statistics, numbers | 0.33 | 0.2 |
| Trial results, text | 0.78 | 0.45 |
| Trial results, numbers | 0.16 | 0.21 |

*(Selected rows. The rule for numbers is stricter, so the gap between a text row and a number row does not by itself show that numbers are extracted worse.)* The authors also assessed answers manually, on 75 studies for each extraction task. For the numerical trial results, that accuracy was 56.7 for LEADS and 55.7 for GPT-4o, on the scale the paper prints. The automatic and the manual figures are different measures and should not be merged. Neither shows that extracted numbers can be used without checking.

**Where the text is cut matters.** PubMind reads abstracts and single paragraphs, not whole articles. In a case study of three articles, reading by paragraph found 10 variant associations and reading the whole text found 3. These are counts of what was retrieved, not of complete and correct records. There was also a price: descriptions of one variant that stood in different places could end up as separate, incomplete records.

**Tables are a source of errors.** Gao et al. ran a separate procedure that finds the table of baseline characteristics in an article and asks a language model for structured answers. Their check covered 302 documents, including 238 PDFs, of which 72 contained such tables. It recorded 12 cases in which the table was not found and 10 in which it was found but the final answer was wrong. Missing headers, incomplete tables and horizontal layouts were among the problems.

**Titles and abstracts have limits.** Chen et al. extracted their data from titles and abstracts only. They call this “A critical limitation of our work”, because details of methods and data quality may not be visible there. They did not check the extracted data by hand: “we opted not to perform human validation on this task.” Their human checks therefore cover screening and the evidence tiers, not the extracted details.

### Summarising and giving guidance

**Keeping the trail.** DeepEvidence records what it finds in an “evidence graph” of items, relations and their sources. Findings that conflict are kept as separate links. This is not a meta-analysis. The authors say that the system currently has no explicit probabilistic or uncertainty-aware mechanism to reconcile conflicting findings. It relies primarily on the reasoning of the language model. DeepEvidence was also tested on 50 questions about evidence summaries, for which it had to find the literature itself. That is a test of answers, not of a written review.

**An argued position, not a test.** [Kohane (2026)](../sources/src-guideline-machines-2026.md) is an editorial. It proposes that AI prepare a current synopsis with references, and that unbiased expert clinicians read the primary sources and use them to modify or construct a concise summary of key messages. The author fears an excess of guideline-like text. Professional societies, vendors, regulators, payers and health systems can easily take such fluent text with citations for legitimate guidance or, in the editorial's words, “mistake linguistic competence for clinical legitimacy”. The editorial does not test the proposal, and it does not show that bias can be removed. *(Its other proposal, alerts about dangerous omissions in care, is not evidence synthesis and is left out here.)*

It also mentions another system, Quicker, for which limited testing suggested that a recommendation could be developed in “between 20 and 40 minutes”. That is a time, not a measure of quality.

## Compared with what?

These are four kinds of reference used in the papers, with examples and not a full list. The grouping, and the column on what each leaves open, are this page's own.

| Reference | Used, for example, by | What it shows | What it leaves open |
|---|---|---|---|
| The studies included in an existing review | LEADS; DeepEvidence, with the newer version of a review | Whether the system recovers what reviewers had found | The existing review may itself have missed studies |
| Labels made by people on a sample | Chen et al. | How often the model and people agree | People can agree and be wrong; the sample must represent the rest |
| Entries in a trial registry | LEADS | Whether extracted values match a structured record | The article and the registry may differ |
| The source text, checked by people | Gao et al., DeepEvidence | Whether a statement matches its source | Whether the source is right |

The last row deserves an example. Two psychiatrists and two medical PhDs judged relations from the graph of Gao et al., 100 for each of two disorders, anxiety and schizophrenia. The reported correctness was 79.0%, against 78.3% for another graph, GENA. Agreement on correctness varied by pair: it was moderate between the two psychiatrists (kappa 0.43), but kappa was only 0.04 between one of them and one of the PhDs. The task was to judge whether a relation matched the supplied evidence, not whether it is clinically true.

DeepEvidence shows a related difference. A manual assessment of 10 evidence graphs reports 100% for the validity of the recorded sources and 93.3% for the alignment of claims. Most errors arose from “nuanced interpretation of literature statements rather than incorrect entity linking.” On this page's reading, a valid reference is therefore no proof that the sentence beside it is right.

## Does help from a model make reviewers faster or better?

The LEADS paper includes two small pilot studies in which people worked with and without the tool.

| Pilot | Quality with AI | Quality without AI | p-value for quality | Reported time saving |
|---|---|---|---|---|
| Screening: choose up to 10 of 30 candidates | Recall@10 0.81 | 0.78 | 0.418 | 20.8% |
| Extraction from 90 trial studies | Accuracy 0.85 | 0.80 | 0.091 | 26.9% |

The pilots show time savings without a detectable difference in recall or accuracy. The authors' own text nonetheless speaks of quality gains. Several limits apply:

- The tasks were bounded parts of a review, not a whole one. A screening task had 30 candidates; Chen et al. had 12,894 records.
- Few people took part: two researchers in the extraction pilot. The paper gives conflicting totals for all participants, and the authors call for larger samples.
- People still verified and corrected the extracted data.
- The paper's own figures for the screening time do not all fit together, and its statements on how participants were assigned conflict. This page reads the result as a first indication.

The authors also state: “Rigorous expert oversight is essential to ensure accuracy and to prevent biased or erroneous outputs.”

## What can go wrong

The list collects failures that the cited pages report. The grouping is this page's own.

- **Relevant studies are missed.** This holds for searching and for screening, as the recall values above show.
- **Numbers are often not matched.** The numerical trial results were the lowest automatic result for LEADS in the table above, under the stricter rule for numbers.
- **One fact is split.** PubMind can lose the link between descriptions of the same variant in different paragraphs.
- **The label is reversed.** In one PubMind example, a variant that is likely pathogenic by the reference was returned as likely benign.
- **The context is lost.** A relation between an exposure and a disorder can lose its meaning without its population or conditions. Gao et al. designed their graph to be able to keep both.
- **The source is real and the claim is not quite what it says.** See the evidence graphs above.
- **Good prose is mistaken for authority.** This is Kohane's argument, not a measured result.

## Common confusions

- **Agreement and correctness.** Kappa measures agreement with another set of labels. It does not prove that the labels are true.
- **High recall and a complete review.** A high share of known studies does not guarantee that no eligible study was missed.
- **An extracted relation and a causal effect.** A relation extracted from the literature says that, as the system read it, a paper stated this relation. On this page's reading, it is not an adjusted effect estimate and not a judgement of the risk of bias.
- **A confidence score and a probability.** PubMind and Gao et al. attach confidence scores to their records. The first counts how many rules a record meets, and the second is a weighted formula. On this page's reading, neither is a probability that the statement is true.
- **A synopsis and a guideline.** An overview helps experts to read the evidence. It is not by itself a recommendation.

## What the cited pages leave open

- **Judging study quality.** The LEADS authors name the assessment of study quality and evidence uncertainty among the tasks still to be covered. Chen et al. did not undertake a conventional risk-of-bias assessment of the studies. None of the six pages reports a test of a language model that judges risk of bias or pools effect estimates.
- **A whole review from start to finish.** None of the six pages reports a test that compares a complete review made with a model against one made without it.
- **Updates that change no conclusion.** DeepEvidence was tested on updates that changed a conclusion. Other updates were not tested.
- **The step to guidance.** Whether Kohane's division of work improves care is not known from the editorial.
- **Full texts.** How well would labels taken from titles and abstracts hold up against the full papers? Chen et al. name the limit; its size is not known from the page.

## Connections

- [src-deepevidence-2026](../sources/src-deepevidence-2026.md) (grounded-in) DeepEvidence: The paper is the source for an agent that gathers evidence in two ways, broadly across many sources and in depth along single leads, and records what it finds. It was also tested on finding new trials for existing reviews.
- [src-guideline-machines-2026](../sources/src-guideline-machines-2026.md) (grounded-in) Guideline Machines: The editorial is the source for the step from overview to guidance: AI may prepare a current overview, but expert clinicians should read the sources and shape the summary, because fluent text is easily mistaken for medical authority.
- [src-llm-assisted-sr-llm-clinical-2026](../sources/src-llm-assisted-sr-llm-clinical-2026.md) (grounded-in) LLM-assisted systematic review of LLMs in clinical medicine: The paper is the source for a review in which a language model selected the studies and sorted them into levels of evidence. Two independent groups of people judged a random sample, and the model's choices were checked against their decisions.
- [src-llm-kg-mental-health-2025](../sources/src-llm-kg-mental-health-2025.md) (grounded-in) LLM-built knowledge graph for mental health: The paper is the source for building a knowledge graph, a store of linked statements, on mental disorders from the literature. It also keeps the conditions and the group of people for which a statement holds.
- [src-medical-literature-mining-fm-2025](../sources/src-medical-literature-mining-fm-2025.md) (grounded-in) LEADS: The paper is the source for a language model trained further on examples from systematic reviews, so that it can search, screen and extract data. A user study compared experts working with and without its help.
- [src-pubmind-2026](../sources/src-pubmind-2026.md) (grounded-in) PubMind: The paper is the source for turning articles into a searchable database on genetic variants and diseases: a filter first picks out the promising passages, then a language model extracts the statements from them.
- [ai-research-agent](ai-research-agent.md) (related) AI research agents: Both use language models for steps of research. Evidence synthesis stays with existing studies, which it searches, screens and summarises, while a research agent may also propose new ideas and run analyses or experiments.
- [fine-tuning](fine-tuning.md) (related) Fine-tuning: Training an existing model further can fit it to a single step of evidence work, for example to sort out passages that are unlikely to matter. The alternative is to instruct a general model each time.
- [instruction-tuning](instruction-tuning.md) (related) Instruction tuning: Instruction tuning is one way to prepare a language model for review work: it is trained further on many examples of a task and its answer, such as a review question and a fitting search query.
- knowledge-graph (related) Knowledge graph: A knowledge graph stores statements in which things, such as a drug and a disease, are joined by named relations. Language models can fill such a graph from the literature, and the graph can then be searched for evidence.
- [language-model](language-model.md) (related) Language model: Language models do the drafting in this kind of work: they write search queries, judge whether a study fits and copy facts out of papers. People still have to check whether each draft can be trusted.
- [prompting](prompting.md) (related) Prompting: Giving a general language model written instructions, for example the rules for including a study, is the simplest way to use it for a review. The model itself is not changed.
