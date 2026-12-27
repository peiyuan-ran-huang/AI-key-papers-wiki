---
title: "Co-STORM: into the unknown unknowns: engaged human learning through participation in language model agent conversations"
type: source
tags: [NLP, agent, LLM, multi-agent, information-seeking, human-in-the-loop, retrieval-augmented-generation, mind-map, dataset, evaluation, prompting]
created: 2026-09-25
last_updated: 2026-12-27
status: cross-verified
sources: [jiang2024costorm]
citation_key: jiang2024costorm
arxiv_id: "2408.15232"
doi: "10.18653/v1/2024.emnlp-main.554"
year: 2024
category: agent   # taxonomy bucket: Co-STORM is a system of prompted LM agents (simulated experts and a moderator) that converse with each other and with a human user; the queue registered it as agent. See Open Questions Q1.
architecture_family: other   # taxonomy bucket: the paper builds no model; "The LM component of Co-STORM is implemented using zero-shot prompting via the DSPy framework (Khattab et al., 2023) and gpt-4o-2024-05-13" (§4).
paradigm: other   # taxonomy bucket: no training of any kind; zero-shot prompting of an existing model (§4, App. C).
task: [complex-information-seeking, long-form-report-generation]
venue: "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP 2024, Miami, Florida, USA), pp. 9917–9955, DOI 10.18653/v1/2024.emnlp-main.554. arXiv 2408.15232 v1 27 Aug 2024; the ingested PDF is arXiv v2 (17 Oct 2024), whose arXiv comment reads 'EMNLP 2024 Main'."
key_innovation: Co-STORM, an information-seeking system in which a human user observes, and can join at any time, a round-table discourse among search-grounded LM "experts" with different perspectives and an LM "moderator" that asks questions from retrieved but not-yet-used information, while a dynamically updated mind map organises what has been found and later serves as the outline of a cited report; evaluated on WildSeek, a new dataset of real users' topics and goals.
lineage: [buzan1974noting, nussbaum2008discourse, shao2024storm]
audit_scope: facts-and-teaching
audited_on: 2026-11-01
audited_by: paper-audit-v0.21.5
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-11-01
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)

# Co-STORM: into the unknown unknowns: engaged human learning through participation in language model agent conversations

## TL;DR
Co-STORM ("Collaborative STORM"), from Stanford University and Yale University, is a system for **complex information seeking**: researching a topic in breadth and depth when the user does not yet know what to ask. It extends the same group's STORM writing system (which produced a report with no user interaction) into a live conversation. Several LM agents take turns: **experts** with different perspectives ask or answer questions, answers being grounded in web search with citations, and a **moderator** raises new questions from retrieved information that nobody has used yet. The user can watch or "take a turn" at any point. A **mind map** keeps a tree of the concepts found so far, and at the end it serves as the outline of a cited report. The paper builds **WildSeek**, 100 topic-and-goal pairs from real users of the public STORM website. In automatic evaluation with a simulated user, Co-STORM's reports and question-answering turns score higher than a RAG chatbot and than "STORM + QA" on every measure, with significant differences ($`p`$ < 0.05) from both baselines on Depth, Novelty, Consistency, Engagement and the number of unique cited URLs (Table 3). In a human study with 20 volunteers, "70% of participants prefer Co-STORM over a search engine, and 78% favor it over a RAG (Retrieval Augmented Generation) chatbot" (abstract), percentages that come from groups of 10 and 9 participants (Table 4, Figure 4).

## 🎓 For the newcomer

**Intuition.** A search engine or a chatbot answers the question you ask. That works when you know what you are missing (a "known unknown"). It works badly when you do not know what questions exist, the paper's "unknown unknowns". Co-STORM's idea is that you can learn a lot by listening to other people discuss a topic, as a student learns by listening to a class discussion, and joining in when you want. So instead of waiting for your questions, it lets several LM agents talk to each other about your topic. The "experts" bring different angles and cite web sources. The "moderator" notices material the search has turned up but nobody has discussed, and asks about it, so the discussion keeps moving into new territory. A mind map on the side records where the discussion has been, so you can keep track and jump in.

**Prerequisites.**
- [language-model](../concepts/language-model.md) — Co-STORM prompts an existing large language model (gpt-4o-2024-05-13); it trains none.
- [prompting](../concepts/prompting.md) — each agent's steps (choosing an intent, writing a search query, answering with citations, polishing an utterance, generating the moderator's question, choosing a place in the mind map) are prompted LM calls; Listings 1–3 in App. C give the prompts.
- [zero-shot](../concepts/zero-shot.md) — the prompts contain instructions and no input–output demonstrations, although some include short illustrative examples inside the instructions (Listings 1–3; §4: "zero-shot prompting").
- [embedding-space](../concepts/embedding-space.md) — text embeddings (text-embedding-3-small) are used to rerank sources for the moderator and to measure information diversity (§4, §5.2); the mind map shortlists placements by "semantic similarity" (§3.2), with no model named.
- [STORM](src-storm-2024.md) — the predecessor system. Co-STORM follows STORM's perspective-guided question asking and uses STORM as one of its baselines. The word "expert" names a different role in the two papers (Common confusion 10).
- **Known unknowns / unknown unknowns**, **utterance intent**, **mind map** — see `## Glossary terms`.

**Analogy** *(an analogy, not a claim from the paper)*. Think of a journal club or an expert panel you attend to learn about an unfamiliar area. You would struggle to write good questions yourself, but by listening to a pharmacologist, a clinician and a statistician discuss the topic, with a chair who says "nobody has mentioned the safety data yet", you hear about aspects you did not know to ask about. You can put up your hand at any point. Someone takes minutes organised by theme, and afterwards the minutes become a written summary. Co-STORM builds that panel out of LM agents: the experts are the panellists, the moderator is the chair, the mind map is the minutes, and the final cited report is the summary.

Where the analogy breaks:
1. **The panellists are not experts.** Each "expert" is the same LM prompted with a different expert role and perspective, which the LM itself generates from a search for the topic's background (§3.4), answering from web search results after a rule-based source filter (§3.4, footnote 4). Nothing in the method checks their answers against an independent reference; the Ethics statement says the experiments and evaluations "ensure the accurate delivery of information and significantly reduce hallucinations", but the paper reports no hallucination measurement (its Consistency rubric grades whether a turn contradicts earlier statements or established facts, not whether it is supported by its sources; Table 10).
2. **The chair works from what was retrieved, not from knowledge of the field.** The moderator asks about uncited sources retrieved since its last turn, ranked by a similarity formula (§3.5); it is prompted with the sources the search returned and the mind map's concept names, not with a curated knowledge of the field.
3. **The "minutes" can be wrong.** In the human study, participants judged that the mind map "accurately tracked the discourse 71% of the time" over the 80 snapshots they chose to comment on (§6.1–6.2).

**Why it mattered.** *In-source*: the paper argues that chatbots and generative search engines serve known unknowns, that STORM "does not support any user interaction", and that "Traditional search engines and RAG chatbots passively react to users' search queries or conversational questions" (§1). Table 1 presents Co-STORM as the only system in its comparison that combines multiple sources, ongoing interaction and a curated report.

*Beyond the source, flagged as such*: nothing in this paper can establish what later work did with it, and no claim about later adoption is made here.

## Background

§1 draws the distinction between **known unknowns**, "where users are aware of their information needs", and **unknown unknowns**. It says the concept "originally referred to unexpected risks in the military" and is "linked to the serendipitous discovery of information in the information research context (Foster and Ford, 2003; Agarwal, 2015)", quoting Kirzner (1997), who "directly contrasts such discovery ("the realization that one had overlooked something in fact readily available") with successful search ("the deliberate production of information which one knew one had lacked")".

§2.1 cites Pirolli (2009) for **complex information seeking**: Pirolli "defines complex information-seeking as part of the broader sensemaking process, involving collecting, sifting, understanding, and organizing information from large collections to generate a knowledge product". The paper lists three properties: "(1) it requires seeking information from multiple sources to address various facets of a topic rather than retrieving a document that best matches a query; (2) it involves ongoing user interaction rather than processing a single query; (3) it produces report-like curated information product rather than a single short-form answer."

**Table 1** (transcribed from the rendered p.3) compares system types on those three properties:

| System | Multiple Sources | Ongoing Interact | Curated Report |
|---|---|---|---|
| Information Retrieval | ✗ | ✗ | ✗ |
| Single-Turn QA | ✓ | ✗ | ✗ |
| Conversational QA | ✓ | ✓ | ✗ |
| Report Generation | ✓ | ✗ | ✓ |
| **Co-STORM** | ✓ | ✓ | ✓ |

**Task.** "Given a user with an initial topic of interest $`t`$ and an initial goal $`g`$, and a repository of information $`R`$, the task is to *interact* with the user and write a custom long-form report tailored to the users' interest; the report is a sequence of sentences $`\mathcal{S} = s_1 s_2 ... s_n`$, with each sentence citing a set of retrieved information $`\mathcal{I} \subset \mathcal{R}`$, for the sake of verifiability" (§2.1).

The educational motivation is stated in §3.1: "Nussbaum (2008) emphasizes the importance of collaborative discourse in fostering deep understanding and critical thinking in human learning. Since it is difficult to assemble a group of human experts for collaborative discourse on any topic at any time, we propose Co-STORM (Figure 2) to emulate this process with multiple LM agents". §3 opens with the epigraph "Tell me and I forget. Teach me and I remember. Involve me and I learn." attributed to Benjamin Franklin.

## Method

### The WildSeek dataset (§2.2, App. A)

- Source: the public STORM web application, where users enter a topic and their goal. "At the time of dataset construction, 8,777 users accessed our web application, resulting in the collection of 6,608 unique topic and purpose pairs" (App. A).
- Filtering: "rule-based filtering followed by binary classification using an LM (gpt-4o-2024-05-13)"; the same LM predicts a taxonomy class for each topic, "followed by manual review and refinement" (§2.2). App. A adds that the contributors "all held valid Google accounts", that rule-based filtering excluded "non-informative or trivial information-seeking purposes", that "the 100 selected topic-purpose pairs were manually labeled by the authors", and that topics were rejected if "illegal, harmful, violent, racist, sexual, non-English, based on personal experience, or contained personal information", and that "No personally identifiable information was collected".
- Size: downsampled "to create a dataset with 100 data points across 24 different domains" (§2.2); App. A describes the same 100 cases as "covering 24 fine-grained categories in 6 domains: Science, Health and Fitness, Culture and Society, Lifestyle and Leisure, Social Science and Humanities, and Others" (see Open Questions Q3).
- Each data point is a topic plus a goal; Table 2's example: Domain "Economics", Topic "Development of a Shared Trading Currency to Facilitate International Trade", Goal "Investigate how a new shared currency could eliminate transaction costs and boost GDP among member countries."

### Collaborative discourse protocol (§3.1)

- The discourse $`\mathcal{D} = \{u_1, u_2, ..., u_n\}`$ "consists of turn-based textual utterances $`u_i`$ from one of three roles: the *user* (§3.3), *experts* with diverse perspectives (§3.4), and a *moderator* guiding the discourse and injecting questions (§3.5)". It "begins with $`N`$ experts, $`\mathcal{P} = \{p_1, ..., p_N\}`$, discussing the topic $`t`$ for one turn per expert to warm up the conversation".
- **Utterance intent.** "Inspired by the utterance intent taxonomy for information-seeking conversations proposed by Qu et al. (2019), we associate each agent utterance $`u_i`$ with an agent intent type $`a_i`$", one of: ORIGINAL QUESTION ("initiates a new question"), INFORMATION REQUEST ("seeks additional information from the prior utterance"), POTENTIAL ANSWER ("offers a possible answer to a previously posed question") and FURTHER DETAILS ("provides supplementary information to a previous answer"). The first two are grouped as *question-asking*, the last two as *question-answering*.
- **Initiative management.** "While existing systems support either just user initiatives (*e.g.*, QA systems) or just agent initiatives (*e.g.*, STORM), Co-STORM adopts a mixed-initiative approach." "The user controls who takes the initiative, as Co-STORM allows the user to take a turn anytime."
- **Turn management.** If the user does not take the turn, "Its protocol is to let different experts, $`p_1, ..., p_N`$, take turns in sequence. To prevent them from only expanding on the same point, upon observing $`L`$ consecutive turns of expert responses with intents being either POTENTIAL ANSWER or FURTHER DETAILS, the system asks the moderator to intervene."

### The mind map (§3.2, App. B)

- "Co-STORM uses a tree-structured mind map $`\mathcal{M}`$ to dynamically organize collected information in the discourse $`\mathcal{D}`$." $`\mathcal{M} = (\mathcal{C}, \mathcal{E})`$ "is a hierarchical organization of concepts $`\mathcal{C}`$", and "Each concept $`c \in \mathcal{C}`$ is associated with a subset of retrieved information $`I^c \subset \mathcal{I}`$". Each piece of information "is also associated with the question that leads to its retrieval".
- **Insert** "places a piece of information under the most appropriate concept by first deriving a set of candidate concepts using semantic similarity between its associated question and each concept in $`\mathcal{C}`$, then prompting the LM to choose the final placement."
- **Reorganize** is triggered "When a concept $`c`$ has more than $`K`$ pieces of information": the LM generates "a list of new subtopic names under $`c`$", insert is re-applied to that concept's information, and "a bottom-up cleaning process" deletes concepts with no supporting information and collapses "concepts with only one subtopic".

### User participation and the report (§3.3)

"When the user injects an utterance $`u`$, Co-STORM uses $`u`$ as the query to retrieve information to prompt the LM to obtain an updated list of experts, $`\mathcal{P}'`$", then returns to "the auto-steering mode". When the user is satisfied, the report "is generated using the mind map $`\mathcal{M}`$ as the outline and the retrieved information $`I^c`$ associated with each concept $`c`$ to generate the report section by section."

### Simulated experts (§3.4)

"Following STORM (Shao et al., 2024), which uses perspective-guided question asking to improve the question diversity and quality, Co-STORM personalizes simulated experts with different expertise to represent different perspectives." The expert list comes from retrieving "the background of topic $`t`$ with a search query" and giving it to an LM; for "AlphaFold3" the LM suggests "an "AI Expert", a "Geneticist", and a "Molecular Biology Expert"". In each expert turn: "(1) The LM is prompted to choose the intent $`a_i`$ based on the discourse history $`\{u_1, ..., u_{i-1}\}`$ and the expert's perspective $`p`$. (2) If the intent $`a_i`$ is POTENTIAL ANSWER or FURTHER DETAILS, we prompt the LM to generate a search query $`q`$, retrieve information with a search engine, and generate a response with citations; otherwise, we prompt the LM to directly generate a question based on the discourse history. (3) We use the LM to polish the utterance to make it more chatty and engaging." Footnote 4: "Following Shao et al. (2024), when retrieving information with a search engine, we apply rule-based filtering according to the Wikipedia guideline" on reliable sources.

### The moderator (§3.5)

"If all the simulated participants are experts, we discover that the discourse tends to consist mostly of utterances with intent FURTHER DETAILS, leading to repetition and niche discussions." The moderator generates "informed questions based on the uncited sources retrieved since the last moderator turn", reranking each piece of information $`i`$ "based on the similarity to the topic $`t`$ and the dissimilarity to its associated question $`q`$":

```math
\cos(\mathbf{i}, \mathbf{t})^{\alpha}\,(1 - \cos(\mathbf{i}, \mathbf{q}))^{1-\alpha} \quad (1)
```

"where $`\mathbf{i}, \mathbf{t}, \mathbf{q}`$ are corresponding text embeddings and $`\alpha`$ is a hyperparameter. This reranking function prioritizes information that does not directly answer the original question but is relevant to the topic $`t`$." The reranked sources are concatenated "along with concept names in $`\mathcal{C}`$ to avoid repetitive concepts", and the LM generates "the question for the moderator turn and an updated list of experts, $`\mathcal{P}'`$".

### Implementation (§4, App. C)

- "The LM component of Co-STORM is implemented using zero-shot prompting via the DSPy framework (Khattab et al., 2023) and gpt-4o-2024-05-13". Listings 1–3 (App. C) give the mind-map, expert and moderator prompts.
- Search: "the You.com search API although the system is compatible with other search engines or IR systems".
- "Hyperparameters $`N`$, $`K`$, $`L`$, $`\alpha`$ are set to 3, 10, 2, and 0.5, respectively. The text embeddings in Eq. 1 are obtained from text-embedding-3-small. We set the LM temperature as 1.0 and top_p as 0.9 for all experiments."

### Automatic evaluation setup and metrics (§5.1–5.2, App. D)

- **Baselines.** "(1) **RAG Chatbot**, a baseline that retrieves information from the search engine and interacts with the user through a one-question-one-answer paradigm. (2) **STORM + QA**, a baseline that uses the STORM framework (Shao et al., 2024) to generate a report for a given topic to provide general information. It then allows the user to ask follow-up questions and provides corresponding answers retrieved with the search engine."
- **Simulated user.** "We simulate the user with an LM (gpt-4o-2024-05-13) prompted with $`t`$, $`g`$, the discourse history $`\mathcal{D}`$, and the instruction for question generation." Sessions end "once it reaches 30 search queries for Co-STORM and both baselines". "For all methods, the final report is generated using the two-stage approach of outline generation followed by section-by-section article generation, as proposed by STORM (Shao et al., 2024), based on the interaction history."
- **Report quality**: Relevance, Broad Coverage (Breadth), Depth and Novelty, graded by "Prometheus 2 (Kim et al., 2024), a 7B evaluator LM" on "a 5-point rubric" (App. D: prometheus-7b-v2.0; references omitted and input trimmed "to under 2000 words"). **Information Diversity** is "the average pairwise dissimilarity of $`\mathcal{I}`$":

```math
1 - \frac{\sum_{i,j \in \mathcal{I}, i \neq j} \cos(\mathbf{i}, \mathbf{j})}{|\mathcal{I}|(|\mathcal{I}| - 1)}
```

with text-embedding-3-small embeddings.

- **Discourse quality**: each turn is graded on a 5-point rubric — Novelty, Intent Alignment and No Repetition for question-asking utterances; Consistency and Engagement for question-answering utterances — plus "the number of unique cited URLs in these utterances". For discourse evaluation the history is cut to "the last 2000 words" (App. D).
- **Check on the automatic grader (App. D, Table 7).** 50 randomly sampled automatic gradings of discourse turns (10 per rubric item) were also graded by two independent human evaluators. Pearson correlation with the average human grade ($`p`$-value as printed): Novelty 0.32 (< 4e-1), Intent Alignment 0.55 (< 2e-2), No Repetition 0.50 (< 7e-3), Consistency 0.50 (< 2e-3), Engagement 0.34 (< 2e-2). The paper reports "statistical significance observed for 4 out of the 5 rubric items".

## Results

### Table 3 — report quality and question-answering turn quality, transcribed from the rendered p.6

| Method | Relevance | Breadth | Depth | Novelty | Info Diversity | Consistency | Engagement | # Unique URLs |
|---|---|---|---|---|---|---|---|---|
| RAG Chatbot | 3.57 | 3.50 | 3.26 | 2.44 | 0.595 | 4.37 | 4.13 | 2.94 |
| STORM + QA | 3.61 | 3.61 | 3.43 | 2.50 | 0.592 | 4.34 | 4.11 | 2.89 |
| **Co-STORM** | **3.78** | **3.79** | **3.77†** | **3.05†** | **0.602** | **4.40†** | **4.33†** | **6.04†** |
| w/o Multi-Expert | 3.73 | 3.75 | **3.77** | 2.93 | 0.589 | **4.40** | 4.32 | 5.91 |
| w/o Moderator | 3.56 | 3.69 | 3.41 | 2.89 | 0.577 | 4.39 | 4.28 | 5.67 |

(Bold as printed.) The first five columns are report quality, the last three question-answering turn quality. "w/o Multi-Expert" "denotes 1 expert and 1 moderator", and "w/o Moderator" "denotes $`N`$ experts and 0 moderator". "† denotes significant differences ($`p < 0.05`$) from a paired $`t`$-test between Co-STORM and both baselines. The rubric grading uses a 1-5 scale. All scores reported are the mean values."

The paper's readings (§5.3): STORM + QA leads to "improved performance across all four grading dimensions of the report quality compared to the RAG Chatbot. However, Co-STORM outperforms it, particularly in the *Depth* and *Novelty* aspects"; "the question-answering turns in Co-STORM significantly outperform both baselines in terms of *Consistency* and *Engagement*", which the paper attributes to prompting "to generate the answer only when the retrieved information matches the current question according to the discourse history (see Listing 2)" and to the utterance-polishing step.

### Ablations (§5.4, Figure 3)

- §5.4: "the ablated systems perform worse than the full system across all metrics in both report and question-answering turn quality. Notably, removing the moderator has a greater negative impact than reducing the number of experts." As printed in Table 3, "w/o Multi-Expert" equals the full system on Depth (3.77) and Consistency (4.40), with both values in bold (see Open Questions Q3).
- **Figure 3** plots rubric grades for question-asking turns (Novelty, Intent Alignment, No Repetition) for the full system and the two ablations; the full system's bars are highest on all three and "w/o Moderator" is lowest on all three. The figure prints no values. §5.4: "Having just one expert and one moderator can already provide most of the benefits", and the moderator "represents somebody with a much larger *known unknowns*, effectively steering the discourse to help users discover more in the space of their *unknown unknowns*."

### Mind-map insertion (App. B, Table 6, transcribed from the rendered p.15)

The test set uses FreshWiki (from the STORM paper): each task inserts one cited source back into its Wikipedia article's outline, with the original placement as ground truth; the paper retains "articles with up to three levels of hierarchy and English citation sources only". After downsampling: "111 tasks: 33 from first-level sections, 64 from second-level sections, and 14 tasks from third-level sections." Baselines: **Embedding only** ("selects the placement with the highest semantic similarity using embedding cosine similarity") and **Language Model only** ("directly prompts an LM to choose the best placement within the given hierarchical organization").

| Method | First-Level Acc. | Second-Level Acc. | Second-Level Partial Acc. | Third-Level Acc. | Third-Level Partial Acc. |
|---|---|---|---|---|---|
| Embedding only | 24.24 | 35.94 | 65.62 | **35.71** | 57.14 |
| Language Model only | 3.03 | 7.81 | 62.50 | 7.14 | **71.43** |
| **Co-STORM insert** | **39.39** | **51.56** | **68.75** | **35.71** | **71.43** |

(%; bold as printed.) "A placement is deemed as partially correct if the information is inserted into one of the ancestors of the ground truth placement." The paper's reading: "solely relying on the LM performs poorly as the hierarchical organization can be wide and deep and the performance heavily depends on the quality of concept names. Co-STORM insert operation consistently outperforms both baseline approaches." At the third level Co-STORM insert ties Embedding only on accuracy (35.71) and Language Model only on partial accuracy (71.43).

### Human evaluation (§6, App. E)

**Setup.** An "IRB-approved human evaluation" with "20 volunteers on the Internet", randomly split into two groups: one compared Co-STORM with Google Search, the other with the RAG Chatbot. Each participant sought information on two topics from the same domain and with the same goal, one topic per system ("we mitigate topic familiarity bias by using two different topics within the same domain"); five domains were prepared, "each assigned to 2 users in each group", and the order of systems was counterbalanced. Participants rated each system on Relevance, Breadth, Depth and Novelty/Serendipity on a 5-point Likert scale (Figure 8), then gave pairwise preferences on required effort, user engagement, addressing echo chamber issues and overall experience (Figures 9–10). Footnote 7: one participant in the RAG Chatbot group "submitted the rating but did not leave a usage record, so we excluded this data point". The task pairs (Table 8) include "GPT-4 Omni" / "AlphaFold 3", "Gaza war protests in US colleges" / "The conviction of Donald J. Trump in 2024", "Privacy Norm with Digital Technologies" / "Copyright Issues with Language Models", "Social Organism" / "Social Statics and Social Dynamics", and "China's dropping population in recent years" / "The Humanitarian crisis in Gaza in recent years".

**Table 4** — human ratings, transcribed from the rendered p.8:

| Aspect | Search Engine | Co-STORM | Win % (Lose %) | $`p`$ | RAG Chatbot | Co-STORM | Win % (Lose %) | $`p`$ |
|---|---|---|---|---|---|---|---|---|
| Relevance | 3.90 | **4.00** | 30% (30%) | 0.758 | 3.89 | **4.22** | 33% (0%) | 0.081 |
| Breadth | 3.60 | **4.10** | 50% (10%) | 0.096 | 3.11 | **4.22** | 67% (0%) | 0.013 |
| Depth | 3.10 | **4.00** | 60% (10%) | 0.081 | 3.11 | **4.00** | 56% (33%) | 0.069 |
| Serendipity | 2.70 | **3.90** | 70% (10%) | 0.030 | 2.78 | **3.78** | 67% (0%) | 0.009 |

(Bold as printed.) The two halves are headed "Co-STORM v.s. Search Engine" and "Co-STORM v.s. RAG Chatbot"; the caption gives their sizes as "(n=10)" and "(n=9)". "The ratings are given on a scale from 1 to 5 with 3 as "Average". We report the win rate of Co-STORM in pairwise comparison and the $`p`$-value in a paired $`t`$-test." Of the eight comparisons, three have $`p`$ < 0.05: Serendipity against the search engine (0.030), and Breadth (0.013) and Serendipity (0.009) against the RAG Chatbot.

**Figure 4** — pairwise preferences ("Co-STORM is better than …"), share disagreeing / share agreeing as printed:

| Statement | vs Search Engine | vs RAG Chatbot |
|---|---|---|
| Less Effort | 10% / 80% | 22% / 67% |
| User Engagement | 0% / 100% | 22% / 44% |
| Addresses Echo Chamber | 10% / 60% | 0% / 56% |
| Overall Experience | 10% / 70% | 11% / 78% |

The headline "70% … over a search engine" and "78% … over a RAG … chatbot" are the Overall Experience agreement shares: §1 reports that "70% preferred Co-STORM over the search engine, and 78% preferred it over the RAG chatbot for the overall information-seeking experience". The questionnaire labels this item "Overall Satisfaction" (Figures 9–10).

**Further findings reported in §6.2.** Comments were optional: §6.1 says participants could "optionally leave comments on each discourse turn and the mind map snapshots".
- "participants evaluated 32% of Co-STORM 's total utterances, rating 89% of them as effectively "steering the discourse towards a new and interesting direction"".
- "they evaluated 80 snapshots of the dynamic mind map, finding it accurately tracked the discourse 71% of the time."
- "Among the 19 participants, 4 noted that the RAG Chatbot better follows instructions that have a clear target and mentioned they expect Co-STORM to generate more concise utterances and provide less information in such cases."
- Participant quotes: "Co-STORM allows for almost full automation and much better understanding as it brings up topics that the user may not even think of"; "Co-STORM is so much less mentally taxing for me to use".

**Participants (App. E, Figures 6–7).** Age: under 25, 8; 25–35, 6; 35–45, 2; above 45, 4. Highest education: Bachelor / Associate, 10; Master, 1; PhD, 5; Other, 3; Not Disclosed, 1 (read from the bar charts; each sums to 20).

### Case studies (App. F–H)

Figures 13 and 14 show moderator turns on "The effects of NMN supplements on human anti-aging" and "The Emergence of Artificial Super Intelligence: Future Prospects and Impacts". App. G gives a full discourse transcript on "AlphaFold 3" and App. H (Table 12) the report generated from it. These are illustrations; the content of the transcript is the system's output, not a claim of the paper.

### Limitations stated by the paper

- "the system could better tailor the collaborative discourse to the user's prior knowledge, skipping basic facts for knowledgeable users and introducing concepts progressively for novices."
- "users sometimes desire more control over the discourse, including managing expert perspectives and customizing the utterance length."
- Multilingual support: it "requires integrating search engines or retrieval models capable of accessing diverse language sources", and "managing content across different languages demands robust content moderation and the ability to identify conflicting information".
- "compared to the RAG Chatbot, Co-STORM has higher latency due to the need to decide the utterance intent and update the mind map." The paper calls the current latency "acceptable for real-time interaction, as demonstrated in human evaluations".
- Ethics statement: it states that "Our experiments and evaluations ensure the accurate delivery of information and significantly reduce hallucinations" (no measurement of hallucination is reported). "The primary risk of our work is the common bias issues originating from biases present on the general internet", mitigated "by applying rule-based filtering according to the Wikipedia guideline and incorporating multiple sources", with input topic moderation in the web application; "further information processing modules that serve as filters for internet sources and more robust modules to verify the accuracy of information can be implemented"; "our current work only considers generating and retrieving information from English sources."

## Figures

> Figure images extracted **2026-09-25** via the vetted Docling sidecar (`paper-ingest/scripts/extract-figures.py`), run with its documented `--pdf-backend pypdfium2` option (recorded in the manifest); manifest: `wiki/source-figures/src-co-storm-2024/manifest.json`. The paper has **14** numbered figures. Docling produced **11** captures, and each was viewed: they are Figures 1–7 and 12–14, plus one capture (`fig-11-page-25.png`, which has no caption in the manifest) that is the first page of the App. G discourse transcript rather than a numbered figure. **Figures 8–11 were not captured**: Figures 8–10 are the rating and preference questionnaires and Figure 11 the consent screen (rendered pp.17–18); they are described below from the rendered pages and not embedded. The tables on this page follow the rendered PDF pages, not Docling.

- **Figure 1 — ways of seeking information.** "Figure 1: Comparison of different paradigms for learning and information seeking. Co-STORM enables humans to observe and participate in a collaborative discourse among LM agents with different roles. Users can request the system to generate a full-length cited report based on the discourse history and the information collected."
  ![Figure 1 — three panels at the top: "Use Search Engines" ("So much to read…"; User Effort: High; Explore "Unknown Unknowns" ✗), "Read Existing Reports" ("How to tailor it for my need…"; User Effort: Low; Support Interaction ✗) and "Interact with Chatbots" ("What shall I ask now…"; User Effort: High; Explore "Unknown Unknowns" ✗), around a cloud labelled "Universe of "Known Unknowns"" inside a larger "Universe of "Unknown Unknowns""; the bottom panel, "Interact with Co-STORM", shows a moderator and participants with Perspective A and B in a cycle, a user who can "Observe the Discourse / Take a Turn" and "Request Generation from Discourse" of a "Cited Report", with User Effort: Low, Support Interaction ✓ and Explore "Unknown Unknowns" ✓](../figures/src-co-storm-2024/fig-01-page-1.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 1.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 2 — how Co-STORM works.** "Figure 2: Overview of Co-STORM. Co-STORM emulates a collaborative discourse among the user, simulated perspective-guided experts, and a simulated moderator. It maintains a dynamically updated mind map (§3.2) to help user track and engage in the discourse (§3.3) . The simulated expert is prompted to determine the utterance intent based on discourse history and generate a question or an answer grounded in the Internet (§3.4). The simulated moderator is prompted with unused information and the mind map to generate a new question to automatically steer the discourse (§3.5). The mind map can be used to generate a full-length cited report as takeaways. Complete discourse transcript and the associated report are detailed in Appendix §G and §H."
  ![Figure 2 — top: a user asks to learn about "Alphafold 3" to "report this technical breakthrough"; on the left "Track the Discourse" shows a "Mind Map (§3.2)" with headings such as "Background and Development", "Technical Aspects" and "Impact and Applications" (subtopics include "Drug Discovery Acceleration"); on the right "Observe and Participate" shows a "Collaborative Discourse" with an AI Expert, a Geneticist, the User asking about impact and applications, a Molecular Biology Expert citing [13] [14], and a Moderator asking about integration with self-driving laboratories "(inspired by [20][21])". Bottom: the "Perspective-Guided Expert Pipeline (§3.4)" goes from "Discourse History" to "Choose Intent", then either "Question Asking → Generate Question" or "Question Answering → Generate Queries and Retrieve" (from a "Large Information Respository (e.g., The Internet)" through a "Filter") "→ Generate Cited Response", then "Polish Utterance" and "Update" of the "Mind Map", which can "Generate" a "Cited Report"; the "Moderator Pipeline (§3.5)" goes "Rerank Unused information → Generate Question → Polish Utterance / Update Participant List"](../figures/src-co-storm-2024/fig-02-page-4.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 2.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  "Respository" is spelled as printed in the figure.

- **Figure 3 — question-asking turns in the ablations.** "Figure 3: Rubric grading results for question-asking turn quality in automatic evaluation with simulated users."
  ![Figure 3 — a key table (User / Expert / Moderator counts: Co-STORM 1 / N / 1; w/o Multi-Expert 1 / 1 / 1; w/o Moderator 1 / N / 0) above grouped bars on a 2.5–4.5 axis for Novelty, Intent Alignment and No Repetition; in each group the Co-STORM bar is highest and the w/o Moderator bar lowest](../figures/src-co-storm-2024/fig-03-page-7.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 3.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The bars carry no printed values.

- **Figure 4 — pairwise preferences.** "Figure 4: Survey results of the pairwise comparison (*i.e.*, agreement on whether Co-STORM is better than Search Engine/RAG Chatbot) in human evaluation."
  ![Figure 4 — two stacked-bar panels on a five-point scale (Strongly Disagree to Strongly Agree), "Co-STORM is better than Search Engine" and "Co-STORM is better than RAG Chatbot", each with rows Less Effort, User Engagement, Addresses Echo Chamber and Overall Experience, and the disagree and agree shares printed at either end (values transcribed in the Results table above)](../figures/src-co-storm-2024/fig-04-page-8.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 4.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 5 — WildSeek's topics.** "Figure 5: WildSeek taxonomy. The number in the parenthesis denotes the number of data points classified under the corresponding category or its descendants."
  ![Figure 5 — a tree from "Root (100)" to six domains: Science (58), split into Applied science (51: Agriculture 1, Computer science 45, Environment science 5) and Natural science (7: Biology 4, Physics 2, Geology 1); Health & Fitness (10: Fitness 1, Medicine & healthcare 9); Culture & Society (10: Law 1, News 2, Politics 1, Urban study 1, Cultural study 5); Lifestyle & Leisure (8: Design 1, Gaming 2, Music 3, Food 1, Travel 1); Social science & Humanities (8: Education 1, Management 1, Business and econ 6); Others (6: Animal 3, Transportation 2, Emergency management 1)](../figures/src-co-storm-2024/fig-05-page-14.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 5.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*
  The figure has 24 leaf categories; Computer science alone accounts for 45 of the 100 data points.

- **Figure 6 — participants' ages.** "Figure 6: Age distribution of participants in the human evaluation."
  ![Figure 6 — bar chart of "Number of Evaluators" by "Age": Under 25 = 8, 25-35 = 6, 35-45 = 2, Above 45 = 4](../figures/src-co-storm-2024/fig-06-page-15.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 6.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 7 — participants' education.** "Figure 7: Education level distribution of participants in the human evaluation."
  ![Figure 7 — bar chart of "Number of Evaluators" by "Education": Bachelor / Associate = 10, Master = 1, PhD = 5, Other = 3, Not Disclosed = 1](../figures/src-co-storm-2024/fig-07-page-15.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 7.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figures 8–11 — not captured (described from the rendered pp.17–18).** Figure 8 is the per-system rating grid (Relevance, Breadth, Depth, Information Serendipity; "Terrible" to "Excellent"); Figures 9 and 10 are the pairwise-preference grids against Google Search and the RAG Chatbot (Effort Required to Seek Information, User Engagement, Addressing the Echo Chamber Issue, Overall Satisfaction; from "… is much better than Co-STORM" to "Co-STORM is much better than …"); Figure 11 is the Qualtrics consent screen. Note that the questionnaire rows read "Overall Satisfaction" while Figure 4 labels the same row "Overall Experience".

- **Figure 12 — the web application.** "Figure 12: Screenshot of the interactive web application for human evaluation."
  ![Figure 12 — a web page titled "Human-Steerable Collaborative Conversation" with a mind map in the left panel and the discourse in the main panel (a Computational Biologist turn, the user's question "Any impact on the stock market?", and a General Knowledge Provider answer with citations); red annotations read "Switch between discourse and final report" (Conversation / Article tabs), "Click to provide feedback for each turn", "Click a discourse turn to highlight mind map" and "Click to continue observe OR actively take a turn" (a "Generate" button and a "Join their conversation" input box)](../figures/src-co-storm-2024/fig-08-page-23.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 12.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 13 — a moderator steering (NMN).** "Figure 13: Example discourse highlight on the topic "The effects of NMN supplements on human anti-aging"."
  ![Figure 13 — a transcript excerpt: after earlier discussion of NMN's mechanisms, side effects and clinical trials, the Moderator asks how personalized NMN supplementation tailored to genetics, lifestyle and health factors could optimize anti-aging benefits "(inspired by [89][90])"; a "Geneticist specializing in personalized medicine" answers with citations; the Moderator then asks how to create a genetic profiling method to tailor NMN supplementation plans](../figures/src-co-storm-2024/fig-09-page-23.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 13.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Figure 14 — a moderator steering (artificial super intelligence).** "Figure 14: Example discourse highlight on the topic "The Emergence of Artificial Super Intelligence: Future Prospects and Impacts"."
  ![Figure 14 — a transcript excerpt: after discussion of technological hurdles, computational power, societal impact, and risks and mitigation, the Moderator asks how combining digital twins with AI and quantum computing could speed up artificial super intelligence "(inspired by [77])", and a General Knowledge Provider answers about quantum digital twins (QDTs) with citations](../figures/src-co-storm-2024/fig-10-page-24.png)
  *Source: Jiang et al. (2024), "Into the Unknown Unknowns: Engaged Human Learning through Participation in Language Model Agent Conversations", Fig 14.*
  *Copyright: the authors, publisher or other rights holders. Shown here to explain and discuss the source; not covered by this edition's licence.*

- **Uncaptioned capture — the start of App. G.** `fig-11-page-25.png` is the boxed opening of the "AlphaFold 3" discourse transcript (turns by a "Default Background Researcher", a "Bioinformatics Specialist" and a "Pharmaceutical Industry Expert"). It is not a numbered figure and is not embedded here.

## Key innovation
1. **Learning by observing a discourse.** Instead of answering one question at a time, the system lets LM agents converse about the user's topic, with a mixed-initiative protocol in which the user can take a turn at any time (§3.1).
2. **Two agent roles.** Perspective-guided experts that ask or answer with search-grounded citations, and a moderator that asks questions from uncited retrieved sources reranked to be relevant to the topic but not to the question that retrieved them (Eq. 1). In the ablations, removing the moderator lowers the scores more than reducing the experts to one (Table 3, Figure 3).
3. **A dynamic mind map** that organises the retrieved information into a concept tree during the conversation (insert and reorganize operations) and becomes the outline of the final cited report (§3.2–3.3, App. B).
4. **WildSeek and evaluation.** A dataset of 100 real users' topics and goals, automatic metrics for the report and for each discourse turn, and a human study against a search engine and a RAG chatbot.

## Lineage

**Grew out of**

- Buzan, 1974, Noting (chapter of Using both sides of your brain) (`buzan1974noting`; idea; no page here). For: Co-STORM, an information-seeking assistance system: simulated perspective-guided experts and a moderator converse, the user observes and steers, a dynamic mind map tracks the discourse and yields a cited report. Kept: The mind map, a branching overview of a topic that helps people to follow it, is kept. Changed: The mind map becomes dynamic: the system itself keeps sorting newly found information into it while the conversation goes on. “Co-STORM maintains a dynamic, hierarchical mind map to ensure they can easily follow and engage (Buzan, 1974).” (PDF p. 2)
- Nussbaum, 2008, Collaborative discourse, argumentation, and learning: Preface and literature review (`nussbaum2008discourse`; idea; no page here). For: Co-STORM, an information-seeking assistance system: simulated perspective-guided experts and a moderator converse, the user observes and steers, a dynamic mind map tracks the discourse and yields a cited report. Kept: People learn by discussing a topic with each other from different points of view. Changed: Several language models play the experts of the discussion, so that a person can follow it or join it on any topic at any time. “Nussbaum (2008) emphasizes the importance of collaborative discourse in fostering deep understanding and critical thinking in human learning.” (PDF p. 3)
- [STORM](src-storm-2024.md) (`shao2024storm`; method). For: Co-STORM system. Kept: Perspective-guided question asking by simulated participants grounded in web search, and a cited report written section by section from an outline. Changed: The static report pipeline becomes a live conversation: experts personalised by perspective take turns, a moderator steers, the user can step in, and a dynamic mind map serves as the outline. “Following STORM (Shao et al., 2024), which uses perspective-guided question asking to improve the question diversity and quality, Co-STORM personalizes simulated experts with different expertise to represent different perspectives.” (PDF p. 5)

**Line of research**

- Collaborative discourse in the classroom (the practice that Co-STORM emulates): Nussbaum 2008, Osborne 2010, Kolodner 2007, Chinn et al. 2000.

**Source not named**

- The simulated moderator who raises questions from unused sources: no source given for this mechanism; for the general role of a facilitator who asks questions the paper cites Onrubia 2022.
- WildSeek dataset: no earlier dataset named; the records come from the authors' own STORM web application.

## Connections

- [src-storm-2024](src-storm-2024.md) (builds-on) STORM: Co-STORM keeps STORM's idea of asking questions from several perspectives, now carried by simulated experts. Where STORM ends in a fixed report, Co-STORM holds a conversation that a moderator steers and that the user can join.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: Co-STORM is tested against a chatbot built on retrieval-augmented generation, the approach for which it cites the RAG paper. That chatbot looks up information and answers one question at a time; in Co-STORM the agents also ask questions for the user.
- [language-model](../concepts/language-model.md) (applies) Language model: In Co-STORM, language models play the experts and the moderator in a conversation grounded in web search that users can observe and steer.
- [src-generative-agents-2023](src-generative-agents-2023.md) (cites) Generative agents: Cited as an example that groups of language-model agents can do more than automate tasks: Generative Agents uses them to study social behaviour, while Co-STORM uses them to help people learn.
- [embedding-space](../concepts/embedding-space.md) (related) Embedding space: Co-STORM uses numerical representations of text to favour information closer in meaning to the topic and less like the associated question. It also compares meanings to suggest candidate concepts.
- [prompting](../concepts/prompting.md) (related) Prompting: Co-STORM prompts a language model to play the experts and moderator, for example by asking it to write search queries or answers with citations.
- [zero-shot](../concepts/zero-shot.md) (related) Zero-shot learning: Co-STORM prompts its language model without showing it worked examples of the task.
- [llm-agent-lineage](../lineages/llm-agent-lineage.md) (treated-in) Lineage of language-model agents: Shows the descent of this work among related ones.

## Common confusions

1. **The "experts" and the "moderator" are the same LM with different prompts.** They are simulated roles (§3.4–3.5). Within the paper's studies, the people who used Co-STORM are the human-evaluation volunteers: 20 recruited, 19 in the aggregated results (§6, footnote 7). Other real people in the paper are the STORM-website users whose topics and goals make up WildSeek, the authors who reviewed and labelled it (App. A), and the two human graders of App. D.
2. **Co-STORM is not STORM with a chat box.** STORM writes a report with no user interaction; "STORM + QA", the baseline, is STORM's report followed by question answering. Co-STORM replaces the one-question-one-answer pattern with a multi-agent discourse that runs without the user's questions and lets the user join (§1, §3.1, §5).
3. **"70%" and "78%" come from small groups.** They are the Overall Experience agreement shares in Figure 4 (§1: "for the overall information-seeking experience"), from 10 participants (vs search engine) and 9 (vs RAG Chatbot). In the Table 4 ratings, three of eight differences have $`p`$ < 0.05; Relevance against the search engine has equal win and lose rates (30%, 30%; $`p`$ = 0.758).
4. **Automatic evaluation uses a simulated user, not a person.** In §5 the "user" is gpt-4o-2024-05-13 prompted with the topic, goal and history, and every session stops at 30 search queries (§5.1). The human study (§6) is separate.
5. **"RAG Chatbot" here is a baseline system, not the RAG model of Lewis et al.** The paper describes it as retrieving "information from the search engine" and interacting "through a one-question-one-answer paradigm" (§5), and App. E adds that "The RAG chatbot mode is similar to the common chatbot interface"; nothing in the paper describes training it. The vault's [RAG](src-rag-2020.md) page describes Lewis et al.'s specific recipe, in which a retriever's query encoder and a generator are trained jointly while the document encoder and index stay fixed.
6. **Two different 1–5 scales.** Table 3's report and turn grades are Prometheus 2 rubric scores; Table 4's are human Likert ratings with 3 as "Average". They are not comparable number for number.
7. **Information Diversity is about the retrieved information, not the report's text.** It is one minus the average pairwise cosine similarity of the embeddings of the collected information $`\mathcal{I}`$ (§5.2). # Unique URLs counts cited URLs in the question-answering turns.
8. **The mind map is built during the conversation, not afterwards.** The map is updated dynamically as the discourse proceeds, through insert and reorganize (§3.2; Figure 2 draws the update after an expert's polished utterance); the report is then written section by section from the map (§3.3). In the automatic evaluation, however, "For all methods, the final report is generated using the two-stage approach of outline generation followed by section-by-section article generation, as proposed by STORM (Shao et al., 2024), based on the interaction history" (§5.1).
9. **"Unknown unknowns" is the paper's framing term, not a measured quantity.** It is operationalised through the Novelty rubrics (Table 9 for reports, Table 10 for turns), the Serendipity rating in the human study (Figure 8: "Covering novel aspects that I haven't thought about (finding "unknown unknowns")") and participant feedback.
10. **"Expert" means a different role here than in STORM.** In STORM, the perspective belongs to the LLM "Wikipedia writer" that asks the questions, and the "expert" is the search-grounded LLM that answers them (see the [STORM](src-storm-2024.md) page). In Co-STORM, the perspective-bearing agents are themselves the "experts", and each expert both asks and answers, choosing its intent at every turn (§3.4, Figure 2 caption: "generate a question or an answer grounded in the Internet"). So, on this page's reading, Co-STORM's "Following STORM (Shao et al., 2024), which uses perspective-guided question asking" (§3.4) means that the perspectives now attach to the agents that also answer, not to a separate question-asker.

## Glossary terms
- **Known unknowns / unknown unknowns** — information needs the user is aware of, versus information the user does not know to look for; the paper links the latter to "the serendipitous discovery of information" (§1).
- **Complex information seeking** — seeking that draws on multiple sources, involves ongoing interaction and produces a report-like product (§2.1). The three properties are the paper's own list; Pirolli (2009) supplies the framing of complex information seeking as part of sensemaking.
- **Collaborative discourse** — the turn-based conversation $`\mathcal{D}`$ among the user, experts and moderator (§3.1).
- **Utterance intent** — one of ORIGINAL QUESTION, INFORMATION REQUEST, POTENTIAL ANSWER or FURTHER DETAILS, attached to each agent utterance (§3.1).
- **Mixed-initiative** — either the user or the system can drive the next turn; "The user controls who takes the initiative" (§3.1).
- **Moderator** — the agent that injects questions generated from uncited retrieved sources, reranked by Eq. 1 (§3.5). §1 describes it as "a non-expert who knows enough to ask good questions and steers the discourse".
- **Mind map** — the tree $`\mathcal{M} = (\mathcal{C}, \mathcal{E})`$ of concepts, each holding the retrieved information placed under it (§3.2).
- **WildSeek** — the paper's dataset of 100 topic-and-goal pairs from real users of the STORM website (§2.2).
- **Information Diversity** — "the average pairwise dissimilarity of $`\mathcal{I}`$" (§5.2).
- **Prometheus 2** — "a 7B evaluator LM" used to grade reports and turns on 5-point rubrics (§5.2; App. D: prometheus-7b-v2.0).
- **Echo chamber** — *(reading aid, not from the paper:)* a situation in which a user sees mainly information that confirms what they already believe; the paper cites Sharma et al. (2024) for "echo chamber effects" of search engines and RAG chatbots (§1) and asked participants whether Co-STORM "Addresses Echo Chamber" (Figure 4).

## Quotes
- The problem: "a gap remains in using these systems for complex information-seeking scenarios, such as academic research, market analysis, and decision-making, where the system should expose users to their unknown unknowns to facilitate knowledge discovery." (§1)
- The idea: "Unlike QA systems that require users to ask all the questions, Co-STORM lets users observe and occasionally steer the discourse among several LM agents. The agents ask questions on the user's behalf, allowing the user to discover unknown unknowns serendipitously." (abstract)
- The moderator's role: "such a role represents somebody with a much larger *known unknowns*, effectively steering the discourse to help users discover more in the space of their *unknown unknowns*." (§5.4)
- A limit: "users sometimes desire more control over the discourse, including managing expert perspectives and customizing the utterance length." (Limitations)

## Open Questions

**Q1 — `category: agent` is a taxonomy call.** Co-STORM consists of prompted LM roles that converse, and the paper calls them "LM agents" and describes "a multi-agent system" (§7). `agent` is the vault's bucket for such systems (the queue registered it there); `nlp` would also be defensible.

**Q2 — how strong is the evidence?** The automatic evaluation uses an LM as the user and a 7B evaluator as the grader. Only the grader's discourse-turn grades were compared with human grading: 50 randomly sampled gradings, Pearson 0.32–0.55, significant for 4 of 5 rubric items and not for Novelty (Table 7). The report-level rubric grades in Table 3 (Relevance, Breadth, Depth, Novelty) were not correlated with human grades; the paper supports them only through system-level agreement with the human study (§6.2; App. D: "verifying our automatic evaluation setup"). The human study has 10 and 9 participants per comparison, with three of eight rating differences at $`p`$ < 0.05 (Table 4). The paper reports no confidence intervals.

**Q3 — small inconsistencies in the source, reproduced as printed.**
- §5.4 says the ablated systems "perform worse than the full system across all metrics", but in Table 3 "w/o Multi-Expert" ties the full system on Depth (3.77) and Consistency (4.40).
- App. B says Co-STORM insert "consistently outperforms both baseline approaches", but Table 6 has ties at the third level (35.71 accuracy with Embedding only; 71.43 partial accuracy with Language Model only).
- §2.2 describes WildSeek as "100 data points across 24 different domains"; App. A and Figure 5 describe 24 fine-grained categories in 6 domains.
- §3.1 names the intent "INFORMATION REQUEST"; §5.2 writes "REQUEST INFORMATION".
- §4 says "see full prompts in Appendix D", but the prompts are in App. C ("Full Prompts in Co-STORM"); App. D is the automatic-evaluation appendix.
- The Ethics statement says "we carefully remove all personally identifiable information", while App. A says "No personally identifiable information was collected".
- §5.2 assigns Novelty to question-asking utterances, but the turn-level Novelty rubric is printed in Table 10, captioned "Question-answering turn scoring rubrics"; Table 11 ("Question-asking") holds Intent Alignment and Repetition.
- §6.2 ends a sentence "participants also rated Co-STORM higher in *Relevance* compared."; Figure 2 prints "Respository".
None of these is corrected here.

**Q4 — which version.** The ingested PDF is arXiv v2 (17 Oct 2024). Numbers here are v2's; the EMNLP 2024 version (pp. 9917–9955) was not compared with it.

**Q5 — dependence on commercial services.** The reported results use gpt-4o-2024-05-13, text-embedding-3-small and the You.com search API (§4). The paper says the system "is compatible with other search engines or IR systems" but reports no results with another search engine or with open models as the backbone.

