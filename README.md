# AI Key Papers Wiki: Public Reader Edition

This is the public reader edition of a wiki on papers of modern artificial intelligence (AI): e.g., convolutional networks, Transformers and language models, multimodal models, self-supervised and contrastive learning, generative models (GANs, VAEs, diffusion), reinforcement learning, AI agents, AI4Science, and AI for health and biomedicine. It is an export of a private working wiki, taken on 2026-12-24. The wiki's design draws on Andrej Karpathy's [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f); Google Cloud's [Open Knowledge Format (OKF)](https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing) is the format it aims to stay exportable to.

## What this is

A study guide to papers of modern artificial intelligence, written for readers who are not computer scientists. It was initially set up by me, Peiyuan (Ran) Huang, an epidemiologist and health data scientist, to learn these papers well enough to borrow their ideas for research in epidemiology, health data science and health informatics. It is shared with colleagues and peers in the UK to invite comments and corrections.

**AI models wrote every page, and AI models carry out the checks described below (drafts have not passed them). No human expert has reviewed any page.** Treat the pages as a study aid and a starting point for reading the original papers, not as an authority.

**Not medical advice.** The pages summarise research for study. They are not medical advice or clinical guidance and must not be used for decisions about the care of patients.

The edition holds 283 content pages, plus an overview and an index:

- **source pages** (235), in `wiki/sources/`, one per source, each with a "🎓 For the newcomer" section that explains the work in plain language;
- **concept, comparison and lineage pages** (48), in `wiki/concepts/`, `wiki/comparisons/` and `wiki/lineages/`, which explain ideas that run across papers (attention, contrastive learning, and so on), compare related methods, and trace which works build on which earlier ones.



<details>
<summary>What the source pages cover</summary>

The sources are mostly research papers, and a few technical reports, blog posts, a documentation page and a post on X. 36 of them are the wiki's starting list of landmark deep-learning papers, from about 2012 onwards. The others were added later: many are recent (107 source pages are dated 2025 or 2026), and many were chosen for health research (93 pages in the health and biomedicine category) or for AI agents (38). Each source page summarises its source, and its "🎓 For the newcomer" section is meant to give the intuition in plain language, the background you need, an analogy and why the work mattered.

</details>

## How to read it

- Start with [`wiki/overview.md`](wiki/overview.md): what the wiki holds, a reading path through the 36 classic papers, the synthesis pages by theme, and what is not covered yet; below that, every page by topic, health and biomedicine first. [`wiki/index.md`](wiki/index.md) lists the same pages as one table with category, year, type and status.
- On a source page, read "TL;DR", "🎓 For the newcomer" and "Key innovation" first. The rest (method, results, lineage, figures, quotes) is reference material.
- [`docs/source-literature-catalog-2026-12-24.xlsx`](docs/source-literature-catalog-2026-12-24.xlsx) is a spreadsheet of the sources: titles, authors, identifiers and links. It was taken at an earlier point on 2026-12-24; if its status column ever differs from a content page's own banner, the banner is right.

<details>
<summary>Page layout, links, and words you will meet on the pages</summary>

- A content page starts with a block of page details (title, tags, dates and so on), which GitHub shows as a table, then a status banner. The overview and the index start with an edition note instead.
- Links between pages are ordinary relative links. A link followed by a word in brackets, such as "src-bert-2018 (builds-on)", is a typed link: the word says how the two pages relate. The words come from a fixed list. "Builds-on" means that the paper's main contribution grew out of the other work, and "led-to" is the same relation seen from the earlier work. The other words name weaker relations: a paper "uses", "evaluates", "reviews", "compares-with" or "cites" another one ("later-work" is any of these seen from the earlier paper), and "applies" or "introduces" an idea. "Contrasts-with", "same-family" and "related" are mostly the wiki's own remarks rather than the paper's. The section "Connections" lists these links, each with a sentence on what the relation consists of.
- **vault**: the wiki's working name for itself.
- **the owner**: me, the person who runs the wiki. "The owner's field" is epidemiology and health data science, and an "owner ruling" is my decision on a wiki rule, or on how it applies to a page.
- **Gate 1, Gate 2, Gate 3**: the three checks described under "How the pages were made". The **cross-model check** is the wiki's name for Gate 2.
- **`codex(...)` and `claude(...)`**: in a page's `cross_model_verified_by` field, the model that ran its cross-model check: `codex(gpt-...)` is an OpenAI GPT model run through OpenAI's Codex tool, `claude(...)` an Anthropic Claude model.
- **provenance-chain**: the same field on a concept, comparison or lineage page: its claims were checked against the wiki's own cross-verified source pages, whose checks it inherits.
- **`lineage`**: the earlier works out of which a paper's main contribution grew, as the paper itself credits them, by their citation keys. Two AI models from different companies judged this for each paper from its own text, and a work is listed only if both agreed. The section "Lineage" says for each of them what was kept and what was changed, with a quotation, and names the works on which the two did not agree. An empty list is a finding too: the section gives the reason, or names the work if no citation for it could be established. It shows what a paper credits, not every influence that historians would name. A few pages (at most four, on protein design and perturbation proteomics) have not been judged in this way; their Lineage and Connections sections still follow older rules.
- **figure-extract-deferred**: no images were extracted from the paper; its figures are described in text only.
- **Two years for one paper**: the year in a file name (such as `src-bert-2018`) usually records when the work first appeared, often as a preprint, and can differ from the page's `year` field, the year of the version the page records.
- **Tier-1 light review** (also "Tier-1 review"): the first review of a draft against eight questions, made when the page is written; "Tier-1 captions", in notes on figures, means something else: captions taken from the main caption field of the tool that extracted the figures.
- **V-round**: an audit round in which a further reviewer, using a different line of evidence, tries to show that a reported critical or major problem is not real; when that reviewer confirms the problem but disputes how serious it is, a separate severity V-round decides.
- **`EXTRACTION-SUSPECT`**: a mismatch found by the cross-model check that may come from a fault in the machine-made text extract of the source rather than from the page; the label is only provisional, and the item counts in the page's favour only if a reviewer who has not seen the page reads an image of the source and finds that it agrees with the page; only two listed kinds of extract fault (lost or garbled math symbols, or the rightmost table column shifted down by one row) are handled as extract faults, and any other difference is treated as a possible real error until that check clears it.
- **stale-reverify**: an entry in the wiki's re-check queue (see "Known limitations") for a page that has passed all the checks but is owed a fresh one: the page, or a page it draws on, was changed in substance after it passed, or a problem was recorded when it passed or later.
- **needs-fix**: an audit result: the page has problems that must be fixed before it can pass.
- **Knowledge Conflict**: a section that records where a page contradicts another wiki page that has already passed all the checks (cross-verified or canonical), instead of silently changing either page to match; "no Knowledge Conflict block" in a page's records means that no such disagreement was found.

</details>

## How the pages were made: AI disclosure

The pages were written mainly with Anthropic's Claude models and with OpenAI's GPT models or its Codex tool. Some pages were written with one company's tools and revised with the other's. One working session, recorded as running on a DeepSeek model, also edited a few pages; that record says no attestation of the model was claimed. I am not an AI specialist and cannot check the pages' facts in depth, which is why the checks below exist.

To reach `cross-verified`, a source page must pass three checks:

1. **An audit against the source**, by several AI reviewers.
2. **A separate fact check of every number, identifier and attribution** against the source, by a separately run AI model (the wiki calls it the cross-model check).
3. **A teaching and consistency check** of the "🎓 For the newcomer" section, of the links, and of agreement with the pages already marked `cross-verified`.

Under the current rule, a page passes when its final audit records no unresolved critical or major problem. Minor problems may remain, and so may claims the checkers could not confirm, which the wiki's rules require to be worded with a hedge. Until 3 October 2026 the rule was looser: a page could pass with up to two major problems outstanding. 91 of the 283 cross-verified pages passed their last audit under that earlier rule, and their banners say so, with the date.

A concept, comparison or lineage page gets no separate fact check of its own. It is audited against the cross-verified source pages it cites, not against the original sources, so it inherits their checks and their limits: for an important claim, follow its citations back to the original sources. It then gets the same teaching and consistency check.

<details>
<summary>The checks in detail, how problems are graded, which models ran them, and who wrote which page</summary>

1. **The audit.** Several AI reviewers read the page against the source, looking for errors of fact, claims stronger than the source makes, and teaching mistakes. Each critical or major problem they report is then tested by a further reviewer, who uses a different line of evidence to try to show that it is not a real problem.
2. **The cross-model check.** A separately run AI model is given every number, every identifier (such as an arXiv number or a DOI) and every attribution (who did what, and when) on the page to check against the source. Each cross-verified source page records the model of this check, and its banner names that model's maker: an OpenAI GPT model for 225 of the 235 cross-verified source pages, and an Anthropic Claude model for 10. On 91 of the GPT-labelled pages, the record says that a Claude model ran the same check as well. Under the wiki's current rule, a GPT model checks pages written only by Claude, a Claude model checks pages written only by GPT, and models of both families check pages whose authorship is mixed (Claude and GPT) or unknown. For pages written only by Claude, the rule keeps a fallback in which a separate Claude model checks the page from a different line of evidence; no page in this edition records that fallback for its latest check. Pages checked before that rule was introduced (21 September 2026) were checked under earlier rules.
3. **The teaching and consistency check** covers the "🎓 For the newcomer" section, whether the links lead to the right pages, and whether the page contradicts any page already marked `cross-verified` or `canonical`.

**Four pages audited on an earlier model, because a safety filter stopped the usual one.** On [src-perturbation-proteomics-vcm-2026](wiki/sources/src-perturbation-proteomics-vcm-2026.md), [src-prompteina-2026](wiki/sources/src-prompteina-2026.md), [src-programmable-protein-design-2026](wiki/sources/src-programmable-protein-design-2026.md) and [src-rfdiffusion3-2026](wiki/sources/src-rfdiffusion3-2026.md), an automated safety filter, which refuses some biology content whatever its purpose, stopped the Claude model that the wiki was then using for its audits. Their audits were therefore run on an earlier model, Claude Opus 5. I regard these stops as false alarms: the pages only summarise research papers that are already public. The rules for passing were the same as for other pages, a GPT model also made the cross-model check of each page in full, and each page is in the queue for a later re-check.

**Grading.** The checks grade each problem as critical, major or minor, and a pass describes the version audited then.

**Who wrote which page.** The wiki keeps no systematic record of which model wrote each page, so this edition gives no proportions. The records of 72 cross-verified source pages say that the draft was written with an OpenAI tool and then revised by a Claude model: 9 records name a GPT model, and 63 name OpenAI's Codex tool without naming a model. For most other pages, before or after 21 September 2026, the records do not show which model family wrote the page, so they cannot show whether the checking model came from a different family than the writer. These records are comments in each page's page details; GitHub's table of page details leaves comments out, so open the page's raw file to read them.

</details>

## Page status

Every content page has a status banner. The statuses:

- **`draft`**: has not passed the checks: it may not have been audited yet, its checks may be incomplete, or its latest audit recorded a critical or major problem. It may contain errors.
- **`audit-passed`**: passed the first two checks only.
- **`cross-verified`**: passed all three checks. This is the highest status the AI checks can give. It means "checked by AI", not "checked by an expert": check important claims against the original sources before citing or relying on them.
- **`canonical`**: `cross-verified`, and then a qualified human has reviewed the full page, its facts and its teaching section, against the source and signed off.
- **`archived`**: replaced by a newer page.

For a concept, comparison or lineage page, "the checks" are the ones described for it above.

Pages by type and status in this edition:

| Page type | `draft` | `audit-passed` | `cross-verified` | `canonical` | `archived` | Total |
|---|---:|---:|---:|---:|---:|---:|
| source | 0 | 0 | 235 | 0 | 0 | 235 |
| concept | 0 | 0 | 39 | 0 | 0 | 39 |
| comparison | 0 | 0 | 7 | 0 | 0 | 7 |
| lineage | 0 | 0 | 2 | 0 | 0 | 2 |
| **all pages** | **0** | **0** | **283** | **0** | **0** | **283** |

No page in this edition is `canonical`: none has been reviewed by a human expert.

## Known limitations

- **Drafts.** A draft is a page that has not passed the checks, and its banner says so. Number of drafts in this edition: 0.
- **Re-checks are pending.** At export, 283 of the 283 cross-verified pages had an open entry in the wiki's re-check queue. For 277 of them, the page was last updated after its last cross-model check; most of the other 6 were queued for minor problems that remained when they passed, and the rest because a problem was recorded later or a page they draw on was changed. Some of the recorded problems were rated major. A page keeps its status while its re-check is pending. Each such page's banner says so.
- **AI checking is not human review.** See "How the pages were made" above.
- **Shared source text.** The writing model and the models that check numbers and attributions mostly work from a machine-made text extract of each source (of the paper's PDF or, for a few sources, of a saved copy of a web page); page images are used to check figures and values the extract may have garbled, and identifiers are checked against outside records. Errors in that extract that no check flags, or mistakes the models share, can go undetected.

<details>
<summary>More about this edition's limits: drafting-stage wording, changes made by the export, figures, unwritten pages, the snapshot date and internal references</summary>

- **Wording from the drafting stage.** Some pages that have passed the checks still contain wording from the time they were written, such as "excluded from this ingest" (an "ingest" is the writing of a page from its source) or "at this draft stage". That wording describes how the page was written. The banner at the top of each page gives its current status.
- **Changes made by the export.** On the pages, each page's internal working log ("Wiki Log") is folded into a collapsed block; sentences about "fair use" are removed from Figures sections; a title is added to source pages that had none; a few internal fields, such as the wiki's rating of its own understanding, are dropped from the page details; emphasis and code marks are taken out of the page details, which GitHub shows as plain text; a Figures section that would be empty says why; internal names of working sessions are removed from the page details; and each page's "Personal Notes" section, kept for my own notes, is left out. Math is rewritten in the notation GitHub displays, without changing what the formulas say.
- **Figures.** This edition reproduces 25 figures from 5 papers whose arXiv versions are published under Creative Commons licences (23 of the figures under CC BY 4.0 and 2 under CC BY-SA 4.0); each caption names its source and licence. The other 327 figure references are replaced by a note pointing to the figure in the original paper.
- **Contact addresses.** Email addresses printed in the papers are replaced by "(contact address given in the paper)".
- **Pages not yet written.** References to pages the wiki has not written yet appear as plain text.
- **The catalog spreadsheet** was taken at an earlier point on 2026-12-24; see "How to read it".
- **Snapshot.** This edition is an export of a private working wiki on 2026-12-24. The working wiki continues to change; later exports may update this edition.
- **Internal references.** Some pages refer to the wiki's working rules and private working files (audit reports, logs, scripts, the source PDFs), which are not part of this edition. References to them are shown as unlinked text, and local file paths as "(local working file)".

</details>

- **Lastly, and perhaps most importantly, the choice of sources is biased.** Every source was screened by hand before it joined the ingest queue, but which sources this wiki includes still depends on my own judgement and taste, my current work focus and learning and research interests, my experience and the circles I move in, how visible a source has been on social media, and even chance. The wiki is therefore not comprehensive, and some readers may consider some of the sources it includes to be of low quality in themselves. These biases are real, so please keep them in mind whenever you use this wiki. Any feedback is welcome as an issue (see Feedback below). Later versions will also provide more tools that let readers freely change their own clone of the wiki to suit their own needs, up to erasing a source from it completely (see Next steps below).

## Next steps

The wiki is a working project. Planned next steps, in no fixed order (they may change over time):

- Audit any pages that are still drafts, clear the open re-checks, and check the facts of the health pages against the published versions of their papers.
- Improve the synthesis pages (the concept, comparison and lineage pages), aiming to connect AI methods with epidemiology and health data science.
- Offer skills for readers' everyday use, such as `query`, which answers a question about concepts, comparisons or lineage from the wiki's own pages, with links to those pages and quotations from them, and says what the pages do not cover. It runs today only in my private working repository of the wiki, with Claude Code, and is not part of this edition; access for readers is planned, with no date set. For readers who want to build their own wiki, later versions are also planned to include other skills from that repository, such as `intake` (checks new papers' identifiers, looks for duplicates and adds them to the queue of papers waiting to be written up), `ingest` (turns one paper into a draft source page on the wiki's template and gives it a first review against eight questions), `audit` (runs the checks described under "How the pages were made" on one page and reports what it finds, without changing the page), `lint` (checks the whole wiki's structure and consistency, such as missing page fields or identifiers and links that lead nowhere, and reports problems without fixing them) and `erase` (removes one page, with the links to it and the passages that rely on it, while keeping the wiki's history).
- Keep adding good new papers.

<details>
<summary>Other planned work</summary>

- Give the classic pages a plain-language pass, including their Lineage sections and the audit commentary in their text.
- Write the missing pages that existing pages already point to.
- Set a policy on how much a page may quote from its source.
- Invite qualified readers to review pages: a page that is already `cross-verified` and that a qualified human has reviewed and signed off becomes `canonical`.

</details>

## Feedback

Comments, corrections and suggestions are very welcome. Please open an issue in this repository's GitHub Issues; the correction form asks for the page, the claim and the evidence from the original source. GitHub Issues are public, so please do not post any patient data, other personal data or confidential information. Pull requests will not be merged, because this edition is regenerated from the private working wiki; please send corrections as issues. Readers without a GitHub account may send comments by email to peiyuan.huang@bristol.ac.uk.

## Copyright and reuse

- **Copyright** in this edition's own text belongs to me, Peiyuan (Ran) Huang, or to my employer, the University of Bristol, as the case may be. All rights reserved. For now, no licence is granted to copy, adapt or redistribute it, beyond the rights to view and fork it that GitHub's Terms of Service give GitHub users. Rights you have under applicable law are not affected. You are welcome to read it and to comment on it; please get in touch before reusing any part of it. A proper licence (e.g., CC BY-NC-SA 4.0) is planned for a later version; the figures, and any quotations, captions or tables taken from the sources, will keep their own terms.
- **The figures** are not covered by that reservation: each may be reused under the Creative Commons licence named in its caption, and the figures under CC BY-SA, and any adaptation of them that is shared, stay under CC BY-SA.
- The sources summarised here remain the work of their authors; for publication details and reuse terms, see the original sources. Rights holders who object to any material here can use the Feedback route above; I will review the objection promptly and remove the material where appropriate.
