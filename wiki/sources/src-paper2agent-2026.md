---
title: "Reimagining research papers as interactive and reliable AI agents"
type: source
tags: [agent, MCP, LLM, reproducibility, genomics, single-cell, tool-use]
created: 2026-09-28
last_updated: 2026-12-28
status: cross-verified
audit_scope: facts-and-teaching
audited_on: 2026-10-13
audited_by: paper-audit-v0.19.1
cross_model_verified_by: codex(gpt-6.1-sol)
cross_model_verified_on: 2026-10-13
sources: [miao2026paper2agent]
citation_key: miao2026paper2agent
doi: "10.1038/s41586-026-11044-y"
year: 2026
category: agent
architecture_family: other
paradigm: other
key_innovation: "Paper2Agent converts a paper and its associated code and materials into a tested Model Context Protocol server whose tools, resources and workflow prompts can be used by a conversational research agent."
lineage: []
task: paper-agentification
venue: "Nature (2026), research article; version of record with separate Supplementary Information"
---
> **Status: `cross-verified` (written and checked by AI; not reviewed by a human expert).** AI models wrote this page, and it passed the wiki's AI checks: an audit of its content against the source; a separate AI check of its numbers, identifiers and attributions against the source, recorded as done by an OpenAI GPT model; and a check of its teaching section, its links and its consistency with other cross-verified pages. Passing means that its final audit recorded no unresolved critical or major problem; minor problems and claims the checkers could not confirm may remain. This page has an open re-check: it, or a page it draws on, was edited after it passed, or a problem was recorded when it passed or later; until the re-check is done its status records that earlier pass. See [Known limitations](../../README.md#known-limitations). No human expert has reviewed it. [About page status](../../README.md#page-status)


# Reimagining research papers as interactive and reliable AI agents (2026)

## TL;DR

Paper2Agent turns a research paper, its code and supporting material into a Model Context Protocol (MCP) server, then connects that server to a conversational agent. The server exposes executable tools, source resources and workflow prompts; generated tools are tested against examples from the original codebase before deployment. The authors demonstrate the approach with genomics and single-cell analyses and with three larger paper corpora, while explicitly retaining human judgment for open-ended scientific conclusions (main text, pp. 2–8; Methods, pp. 10–12).

## 🎓 For the newcomer

- **Intuition.** A method paper may explain an analysis yet still leave a reader to find its code, install dependencies and work out the correct sequence of steps. Paper2Agent packages the usable parts as functions an AI agent can call, plus the paper's materials and instructions for using the functions. It runs the original examples to check the generated functions before making them available (main text, pp. 1–2; Methods, p. 10).
- **Prerequisites.** [Language models](../concepts/language-model.md) and [prompting](../concepts/prompting.md) explain the conversational layer. [ReAct](src-react-2022.md) illustrates an agent alternating actions and observations. Here, **MCP** is the interface through which the agent accesses paper-specific tools, resources and prompts (main text, p. 2).
- **Analogy (illustrative, not an identity).** In an epidemiology analysis, a paper, supplementary tables and code repository might be converted into a callable analysis service: one function runs a documented model, another exposes a dataset dictionary, and a workflow prompt orders the steps. Reproducing an example output checks the service against that example; it does not establish that a new causal interpretation is correct. This analogy is this page's explanation, not an experiment in the paper.
- **Why it mattered.** The contribution is a route from a static computational publication to a reusable, agent-callable research object, with executable checks and links back to the source code. The paper's demonstrations show potential for reuse across different papers, while its failed conversions and human-guided case studies define the current limits (main text, pp. 5–8).

## Background

Readers of computational papers often need to locate a repository, install dependencies and translate examples to new data. Earlier executable-paper efforts, Papers with Code, Binder, CodeOcean and paper-to-code systems helped make research code available or runnable, but the authors argue that understanding and adapting it still takes substantial work. Paper2Agent proposes an agent-facing interface over the paper's text, supplementary material, code, data and workflows rather than retrieval over manuscript text alone (main text, pp. 1–2).

## Method

**Representation and agent layer.** Paper2MCP builds a server with three distinct elements: *tools* are executable functions, *resources* expose static assets such as manuscript text and supplementary material, and *prompts* encode multi-step workflows. A compatible conversational agent connects to the server and calls its tools. The paper uses Claude Code for generation and downstream case studies and Claude Sonnet 4 for the primary applications; the MCP interface is intended to be usable by other compatible agents (main text, p. 2; Methods, pp. 10–11).

**Construction and validation.** The Methods describe six pipeline steps: find/download the associated repository; set up an isolated environment; find tutorials; run tutorials and retain inputs and outputs; turn the executed examples into parameterized MCP functions and iteratively test them; assemble the validated functions into a server. The environment manager, tutorial scanner/executor, tool extractor and test verifier have distinct roles. A function that repeatedly fails validation is excluded from the final server. The tests compare expected files, numerical outputs and figures against the tutorial outputs; the Methods specify a 3% tolerance for floating-point results, perceptual-hash Hamming distance < 20 for figures and a maximum of six attempts per function. Those are checks of example reproduction, not independent validation of every new scientific answer (Methods, p. 10; Supplementary Note, Algorithm 1, PDF p. 6).

**Evaluation design.** The AlphaGenome agent was compared with manually executed ground truth, Claude Code with direct repository access (Claude + Repo) and API-based Biomni. The authors used tutorial-derived, novel-input and open-ended queries, with five independent runs and human rubric grading. A separate evaluation processed 100 computational-biology papers, 26 data/discovery papers and 10 non-biology computational papers. In the psoriasis case, the agent integrated AlphaGenome predictions with *existing* MPRA-coupled scCRISPRi and CD4+ T-cell Perturb-seq results; a human selected the signature-correlation strategy and corrected aspects of the analysis (main text, pp. 3, 5, 7; Methods, pp. 11–12; Supplementary Note, PDF pp. 49–50).

## Results

- **AlphaGenome.** Paper2Agent generated 22 validated MCP tools in around 45 min at US $14 on a personal laptop. On 15 tutorial-derived queries, accuracy was 98.7 ± 1.3% versus 82.7 ± 3.4% for Claude + Repo and 37.3 ± 4.0% for Biomni; on 15 novel queries it was 100.0 ± 0.0% versus 78.7 ± 4.4% and 56.0 ± 3.4%, respectively. On 30 open-ended queries it was 82.7 ± 2.4% versus 56.7 ± 2.3% and 72.2 ± 2.2%. These are the authors' benchmark accuracies across five runs, not a guarantee on arbitrary papers or questions (main text, pp. 3–5; Supplementary Note, PDF p. 25).
- **Scanpy and TISSUE.** The Scanpy case produced seven validated tools in around 45 min at US $13. On four external single-cell datasets, the authors report outputs matching human-run preprocessing/clustering under matched parameters; the Supplementary Note describes adaptive parameter choices on seven datasets. The TISSUE case produced six validated tools in 55 min at US $8 and reproduced human-run spatial prediction-interval outputs on the described dataset across five runs (main text, p. 5; Supplementary Note, PDF pp. 30–33).
- **Larger evaluation.** Of 100 computational-biology papers, 74 were successfully agentified; 593 of 599 proposed tools passed automated validation. On 300 tutorial-derived questions, Paper2Agent with Sonnet 4 scored 91.2 ± 1.6%, compared with 80.3 ± 2.3% for Sonnet 4 with direct repository access and 86.3 ± 1.1% for the Sonnet 4.6 repository baseline. On 42 execution tasks from 10 non-biology papers, it scored 98.1 ± 0.8% across five runs. For 26 data/discovery papers, where an executable tool was not always possible, the resource layer scored 89.0 ± 3.1% on 100 synthesis questions versus 82.0 ± 3.8% for the browser-use baseline. Failed conversions included missing code/data, dependency problems and scripts that did not generalize (main text, pp. 5–7; Methods, pp. 11–12).
- **Psoriasis example.** The agent prioritized GPR137 at rs887314; the human-selected comparison of an existing cis-regulatory-element perturbation dataset with existing gene-knockdown data gave Spearman correlations of 0.613 (P = 3.79 × 10⁻³) after 8 h stimulation and 0.630 (P = 4.71 × 10⁻³) after 48 h, both at FDR < 0.05. At rest the correlation was 0.29 (P = 0.21). The comparison covered the five top-ranked candidate genes with available knockdown data (BAD, GPR137, NUDT22, RPS6KA4 and TRPT1); only GPR137 knockdown showed significant concordance, under the stimulated conditions, whereas BAD and the three other candidates showed no correlation that was significant after Benjamini–Hochberg correction in any condition (main text, p. 7; Supplementary Fig. 4, Supplementary Information PDF p. 57). The authors call GPR137 a *probable* causal gene with activation-dependent evidence. The Supplementary Note records human corrections to the candidate scope and exclusion rule; this was neither a new wet-lab experiment nor a fully independent causal confirmation (main text, p. 7, Fig. 4; Supplementary Note, PDF p. 50).

## Figures

**[figure-extract-deferred]** No figure images are reproduced or claimed to have been visually verified here. The descriptions below use the printed caption text in the main paper or Supplementary Information; no in-figure label is treated as a caption. Source for all descriptions: Miao et al. (2026), *Reimagining research papers as interactive and reliable AI agents*, Figs. 1–4, Extended Data Figs. 1–2 and Supplementary Figs. 1–4.

- **Fig. 1:** Paper-to-MCP components and the generation, testing, deployment and agent-connection workflow (main PDF, p. 3 caption).
- **Fig. 2:** AlphaGenome MCP construction, benchmark accuracy and query time, and a GWAS-locus analysis example (main PDF, p. 4 caption).
- **Fig. 3:** Scanpy MCP construction, a preprocessing/clustering prompt and comparison with human-run outputs (main PDF, p. 6 caption).
- **Fig. 4:** The rs887314 gene-prioritization example and perturbation-signature correlations across resting and stimulated CD4+ T-cell conditions (main PDF, p. 8 caption).
- **Extended Data Figs. 1–2:** The TISSUE agent and a separate ADHD-locus hypothesis-generation example. The ADHD mechanism is presented as a candidate requiring experimental validation (main PDF, pp. 14–15 captions).
- **Supplementary Figs. 1–4:** A configurable AlphaGenome tool, extended benchmark comparisons and the candidate-gene correlation panels (Supplementary Information PDF, pp. 54–57 captions). Supplementary Tables 1–2 list ADHD-locus candidate hypotheses and Scanpy dataset-specific parameter choices (PDF pp. 58–61).

## Key innovation

Paper2Agent makes the **paper-specific MCP server** the reusable object: it combines executable, example-tested methods with manuscript/data resources and workflow prompts, then lets a conversational agent operate on that interface. The automated validation step is central to the paper's reliability claim; the reported ablation without the test-verifier–improver agent reduced AlphaGenome tutorial and novel accuracy to 69.3 ± 4.5% and 84.0 ± 2.7%, respectively, versus 98.7 ± 1.3% and 100.0 ± 0.0% for the full system (Supplementary Note, PDF p. 34).

## Lineage

**No parent**: The paper credits a line of research, not single works.

**Line of research**

- Earlier efforts to make papers executable, which Paper2Agent says it extends ("this trajectory"): executable papers and notebooks (Nowakowski 2011; Rule 2019), Papers with Code (Stojnic 2019), Binder (Ragan-Kelley 2018), CodeOcean (Staubitz 2016), Paper2Code (Seo 2025).
- Scientist agents whose paradigm it says it complements by generalising the concept: general-purpose (refs 8-12: Lu 2026, Swanson 2025, Gottweis 2026, Ghareeb 2026, Huang 2026) and domain-specialised (refs 13, 14: CellVoyager, CRISPR-GPT).

**Source not named**

- The division of the conversion among an environment, an extraction and a testing agent: no source given.
- The loop that generates and runs tests to refine the server: no source given.
- Model context protocol (MCP): for this standard, which the paper names as the form of its result, it cites only an overview by other authors (Hou 2025), not the work that introduced it.

## Connections

- [src-segment-anything-2023](src-segment-anything-2023.md) (uses) Segment Anything: SAM 2, a later version of Segment Anything that marks out objects in images and videos, is one of the works from outside biology that Paper2Agent turns into an agent to test whether its method works beyond biology.
- [src-tabpfn-2023](src-tabpfn-2023.md) (uses) TabPFN: Paper2Agent was tried on papers from outside biology, among them the later TabPFN paper, "Accurate predictions on small data with a tabular foundation model". TabPFN is a trained model that makes predictions from small tables.
- [src-biomni-2026](src-biomni-2026.md) (compares-with) Biomni: The authors compared their AlphaGenome agent with Biomni, a general-purpose biomedical research agent. Paper2Agent builds a tool server from an individual paper’s code.
- [src-rag-2020](src-rag-2020.md) (compares-with) RAG: The paper says that its approach goes beyond retrieval-augmented generation, in which a language model looks up text passages and uses them for its answer. Paper2Agent also makes a paper’s code, data and analysis steps usable, not only its text.
- [ai-research-agent](../concepts/ai-research-agent.md) (applies) AI research agents: Paper2Agent automatically turns the tools and workflows of a research paper into something that a chat agent can use. The agent then carries out complex scientific queries put to it in everyday language.
- [src-react-2022](src-react-2022.md) (cites) ReAct: Paper2Agent cites ReAct where it says what an AI agent is: a system that reasons about a task and acts to reach a goal, with the help of outside tools.
- [src-agent-skills-2026](src-agent-skills-2026.md) (related) Agent skills for large language models: Both concern ways to give a language-model agent special abilities. The survey treats skills (packages of instructions an agent loads) and tool servers as complementary layers; Paper2Agent builds tool servers and, in one test, replaces their tools by skill files.
- [src-agentic-scientific-computing-2026](src-agentic-scientific-computing-2026.md) (related) Scientific computing in the age of agentic AI: Paper2Agent checks the tools it builds from a paper’s software against reported results. The field report describes agents maintaining or rewriting scientific software and checking their work against a reference implementation or a measurable target.
- [src-marrvel-mcp-2026](src-marrvel-mcp-2026.md) (related) MARRVEL-MCP: Both give language models biomedical tools through a server that follows the Model Context Protocol, a common interface standard. MARRVEL-MCP offers purpose-built tools for judging gene variants in rare diseases; Paper2Agent makes such servers automatically from papers and their code.

## Common confusions

- **MCP server vs conversational agent.** Paper2MCP generates the server's tools, resources and prompts; a downstream agent connects to it. The server alone is not the entire conversational agent (main text, p. 2).
- **Executable MCP tool vs instruction-only skill file.** The paper's MCP tools run the paper's code, whereas a Markdown skill file encodes “tool usage instructions as structured text rather than executable tools” (Methods, p. 12). In the authors' ablation, replacing the MCP tools with skill files (Claude Code's Skills feature) “degraded performance on 30 AlphaGenome benchmark questions (73.3% ± 2.6% vs. 99.3% ± 0.7% with MCP-based tools)” (Supplementary Note, PDF p. 34). The vault's [agent skills survey](src-agent-skills-2026.md) describes skills and MCP as complementary layers rather than substitutes; this paper instead tests one in place of the other, so the two framings answer different questions.
- **Validated execution vs validated scientific conclusion.** Passing tests against tutorial outputs checks implementation fidelity on those examples (Methods, p. 10). For open-ended analyses, the authors write that because “multiple answers may be defensible”, “benchmarks based on agreement with a single reference should be interpreted primarily as measures of faithful execution rather than of analytical validity” (Discussion, pp. 7–8). That applies to the open-ended AlphaGenome accuracy under Results, which two domain experts scored with a predefined rubric based on key entity matching (Methods, p. 11).
- **Agentification success vs universal coverage.** The computational-biology corpus had 74 successful conversions out of 100, and resource-only access was useful for data/discovery papers; neither result shows that any paper yields a robust executable agent (main text, pp. 5–8).
- **Autonomy vs human scientific judgment.** The psoriasis case involved a human selecting a proposed strategy and correcting the agent's analysis; the authors state that researchers remain responsible for selecting directions and evaluating evidence (main text, p. 7; Supplementary Note, PDF p. 50).
- **Gene prioritization vs established causality.** The stimulation-dependent signature concordance, found for GPR137 and for none of the four other candidates tested, supports the authors' *probable* GPR137 interpretation at one locus. It does not by itself establish a unique causal gene for every tissue or condition (main text, p. 7).

## Glossary terms

- **Paper2MCP:** the component that constructs a paper-specific MCP server from the paper and associated code/materials (main text, p. 2).
- **MCP tool:** an executable, typed function exposed by that server (main text, p. 2).
- **MCP resource:** a static paper asset, such as text, a table or a data link, exposed through the server (main text, p. 2).
- **MCP prompt:** a reusable template that sequences a scientific workflow through available tools (main text, pp. 2, 5).
- **Agentification:** the paper's term for transforming a publication and its materials into an agent-facing interface (main text, pp. 5–7).
- **Signature correlation:** here, comparison of downstream expression changes after perturbing a regulatory element with changes after knocking down a candidate gene (main text, p. 7).

## Quotes

- “Not every paper can be seamlessly turned into a robust agent.” (Discussion, main PDF p. 7.)

## Open Questions

- How should tutorial-output tests be extended to detect plausible but scientifically wrong results on new inputs, beyond the benchmark's single reference answer (Discussion, pp. 7–8)?
- How will paper agents remain correct and attributable as repositories, dependencies and access permissions change? The Supplementary Note proposes a possible maintenance agent and flags security, licensing and attribution as continuing concerns (PDF pp. 50–51).
- In the Supplementary Note's large-scale evaluation, the reported US $0.20 versus US $0.38 per query and 1.6 versus 4.3 min per query appear beside fold-reduction statements that do not follow directly from those pairs. Which denominators were used for those fold statements (PDF p. 33)?
