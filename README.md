# AI Key Papers Wiki: Public Reader Edition

This is the public reader edition of a wiki on papers of modern artificial intelligence (AI): e.g., convolutional networks, Transformers and language models, multimodal models, self-supervised and contrastive learning, generative models (GANs, VAEs, diffusion), reinforcement learning, AI agents, AI4Science, and AI for health and biomedicine. It is an export of a private working wiki, taken on 2026-12-29. The wiki's design draws on Andrej Karpathy's [LLM Wiki](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f); Google Cloud's [Open Knowledge Format (OKF)](https://cloud.google.com/blog/products/data-analytics/how-the-open-knowledge-format-can-improve-data-sharing) is the format it aims to stay exportable to.

## What this is

A study guide to papers of modern artificial intelligence, written for readers who are not computer scientists. It was initially set up by me, Peiyuan (Ran) Huang, an epidemiologist and health data scientist, to learn these papers well enough to borrow their ideas for research in epidemiology, health data science and health informatics. It is shared with colleagues and peers in the UK to invite comments and corrections.

**AI models wrote every page, and AI models carry out the checks described below (drafts have not passed them). No human expert has reviewed any page.** Treat the pages as a study aid and a starting point for reading the original papers, not as an authority.

**Not medical advice.** The pages summarise research for study. They are not medical advice or clinical guidance and must not be used for decisions about the care of patients.

The edition holds 283 content pages, plus an overview and an index:

- **source pages** (235), in `wiki/sources/`, one per source, each with a "🎓 For the newcomer" section that explains the work in plain language;
- **concept, comparison and lineage pages** (48), in `wiki/concepts/`, `wiki/comparisons/` and `wiki/lineages/`, which explain ideas that run across papers (attention, contrastive learning, and so on), compare related methods, and trace which works build on which earlier ones.



<details>
<summary>What the source pages cover</summary>

The sources are mostly research papers, and a few technical reports, blog posts, a documentation page and a post on X. 36 of them are the wiki's starting list of landmark deep-learning papers, from about 2012 onwards. The others were added later: many are recent (107 source pages are dated 2025 or 2026), and many were chosen for health research (93 pages in the health and biomedicine category) or for AI agents (37). Each source page summarises its source, and its "🎓 For the newcomer" section is meant to give the intuition in plain language, the background you need, an analogy and why the work mattered.

</details>

## How to read it

- Start with [`wiki/overview.md`](wiki/overview.md): what the wiki holds, a reading path through the 36 classic papers, the synthesis pages by theme, and what is not covered yet; below that, every page by topic, health and biomedicine first. [`wiki/index.md`](wiki/index.md) lists the same pages as one table with category, sub-class, year, type and status.
- On a source page, read "TL;DR", "🎓 For the newcomer" and "Key innovation" first. The rest (method, results, lineage, figures, quotes) is reference material.
- [`docs/source-literature-catalog-2026-12-28.xlsx`](docs/source-literature-catalog-2026-12-28.xlsx) is a spreadsheet of the sources: titles, authors, identifiers and links. It was taken at an earlier point on 2026-12-28; if its status column ever differs from a content page's own banner, the banner is right.

<details>
<summary>Page layout, links, and words you will meet on the pages</summary>

- A content page starts with a block of page details (title, tags, dates and so on), which GitHub shows as a table, then a status banner. The overview and the index start with an edition note instead.
- Links between pages are ordinary relative links. A link followed by a word in brackets, such as "src-bert-2018 (builds-on)", is a typed link: the word says how the two pages relate. The words come from a fixed list. "Builds-on" means that the paper's main contribution grew out of the other work, and "led-to" is the same relation seen from the earlier work. The other words name weaker relations: a paper "uses", "evaluates", "reviews", "compares-with" or "cites" another one ("later-work" is any of these seen from the earlier paper), and "applies" or "introduces" an idea. On a concept, comparison or lineage page, "grounded-in" names a paper from whose page a statement is taken, "treats" an idea that the page discusses, "kind-of" or "part-of" a wider idea to which this one belongs, and "includes" is the same relation seen from the wider idea. "Treated-in", on a paper's page, names a comparison or lineage page that draws on the paper. "Contrasts-with", "same-family" and "related" are mostly the wiki's own remarks rather than the paper's. The section "Connections" lists these links, each with a sentence on what the relation consists of.
- **vault**: the wiki's working name for itself.
- **the owner**: me, the person who runs the wiki. "The owner's field" is epidemiology and health data science, and an "owner ruling" is my decision on a wiki rule, or on how it applies to a page.
- **Gate 1, Gate 2, Gate 3**: the three checks described under "How the pages were made". The **cross-model check** is the wiki's name for Gate 2.
- **`codex(...)` and `claude(...)`**: in a page's `cross_model_verified_by` field, the model that ran its cross-model check: `codex(gpt-...)` is an OpenAI GPT model run through OpenAI's Codex tool, `claude(...)` an Anthropic Claude model.
- **provenance-chain**: the same field on a concept, comparison or lineage page: its claims were checked against the wiki's own cross-verified source pages, whose checks it inherits.
- **`lineage`**: the earlier works out of which a paper's main contribution grew, as the paper itself credits them, by their citation keys. Two AI models from different companies judged this for each paper from its own text (the first read the whole paper, the second its opening and the passages that the first had picked out), and a work is listed only if both agreed. The section "Lineage" says for each of them what was kept and what was changed, with a quotation, and names the works on which the two did not agree. The word behind a key says what was taken over: a "method", an "idea", or "weights", the trained numbers of a model. "Line of research" stands for earlier work that the paper credits only as a group, and "Source not named" for a part of the contribution whose source the paper does not give. An empty list is a finding too: the section gives the reason, or names the work if no citation for it could be established. It shows what a paper credits, not every influence that historians would name.
- **figure-extract-deferred**: no image was extracted for the figures so marked, on most such pages for all of them; they are described in text only.
- **Two years for one paper**: the year in a file name (such as `src-bert-2018`) usually records when the work first appeared, often as a preprint (a version put online before peer review), and can differ from the page's `year` field, the year of the version the page records.
- **Tier-1 light review** (also "Tier-1 review"): the first review of a draft against eight questions, made when the page is written; "Tier-1 captions", in notes on figures, means something else: captions taken from the main caption field of the tool that extracted the figures.
- **V-round**: an audit round in which a further reviewer, using a different line of evidence, tries to show that a reported critical or major problem is not real; when that reviewer confirms the problem but disputes how serious it is, a separate severity V-round decides.
- **`EXTRACTION-SUSPECT`**: a mismatch found by the cross-model check that may come from a fault in the machine-made text extract of the source rather than from the page; the label is only provisional, and the item counts in the page's favour only if a reviewer who has not seen the page reads an image of the source and finds that it agrees with the page; only two listed kinds of extract fault (lost or garbled math symbols, or the rightmost table column shifted down by one row) are handled as extract faults, and any other difference is treated as a possible real error until that check clears it.
- **stale-reverify**: an entry in the wiki's re-check queue (see "Known limitations") for a page that has passed all the checks but is owed a fresh one: the page, or a page it draws on, was changed in substance after it passed, or a problem was recorded when it passed or later.
- **needs-fix**: an audit result: the page has problems that must be fixed before it can pass.
- **Knowledge Conflict**: a section that records where a page contradicts another wiki page that has already passed all the checks (cross-verified or canonical), instead of silently changing either page to match; "no Knowledge Conflict block" in a page's records means that no such disagreement was found.

</details>

## Read it in Obsidian

[Obsidian](https://obsidian.md) is an app for reading and writing linked notes. The settings for this wiki come with it, in the folder `.obsidian`, and apply to this folder only.

1. Download this repository as a ZIP file (the green "Code" button on GitHub) and unpack it. If you use Git, you can clone it instead, that is, let Git make a copy on your computer.
2. Install Obsidian and start it. Choose "Open folder as vault" and pick the folder that directly holds `README.md` (after unpacking a ZIP file, this can be a folder inside another one of the same name).
3. Obsidian asks whether you trust the author of this vault. "Trust author and enable plugins" turns on one small plug-in that comes with this edition. The formulas are written in the form that GitHub displays, and the plug-in makes Obsidian show those that stand on lines of their own. It changes no file and uses no network; its few lines stand in [`main.js`](https://github.com/peiyuan-ran-huang/AI-key-papers-wiki/blob/main/.obsidian/plugins/github-math/main.js). With "Browse vault in Restricted Mode" everything else works, and formulas inside sentences look right too; only the formulas on lines of their own appear as source text.
4. If Obsidian then opens its settings window, close it.

Pages open in reading view.

## Use the wiki with an AI assistant, or build your own

This repository also holds seven *skills*: written instructions that an AI coding assistant follows when you type their name. With them you can ask the wiki questions, add papers of your own and have pages checked. They are written for [Claude Code](https://code.claude.com/docs/en/overview), Anthropic's assistant that works in a folder on your computer. AI sessions tried all seven with it, on Windows, from a fresh copy of this repository; no trial by a person is on record yet. OpenAI's Codex was tried only as the checker in `/cross-verify`. `AGENTS.md` tells Codex how to follow the skills itself, but that is untested. A small script starts an empty wiki on your own subject.

| You type | What happens |
|---|---|
| `/query <question>` | answers from the wiki's pages, with links and short quotations, and says what the wiki does not cover |
| `/intake <links, DOIs or files>` | checks that each paper is what it seems to be (a DOI is a paper's permanent number), looks for duplicates, and puts it on a waiting list |
| `/ingest <file or DOI>` | reads one paper and writes one draft page on it, with a section in plain language |
| `/audit <page>` | four fresh AI reviewers compare the page with the paper; you get a report, and nothing changes without your yes |
| `/cross-verify <page>` | the page's numbers, quotations and attributions are checked once more, by another company's model if its command-line program (for example OpenAI's Codex) is installed and signed in and you agree, otherwise by a fresh session that sees only the paper and the claims |
| `/lint` | a script checks the form: links, page details, lists, statuses |
| `/erase <page> "<reason>"` | shows what taking a page out would change, with a short code, the plan hash; `/erase --apply <page> <plan hash>` does exactly that, and `/erase --undo <folder>` puts everything back, as long as nothing that it changed has been edited since |

**Start in three steps**

1. Install [Git](https://git-scm.com/), [Python](https://www.python.org/) 3.9 or newer, and [Claude Code](https://code.claude.com/docs/en/setup) (it needs a paid Claude plan or an API account). To add papers, also install [Poppler](https://poppler.freedesktop.org/), which turns PDF files into text: on Windows `winget install oschwartz10612.Poppler`, on macOS `brew install poppler`, on Linux `sudo apt install poppler-utils`. Then open a new terminal, so that it finds the new programs.
2. In a terminal (the window in which you type commands: *Terminal* on macOS and Linux, *PowerShell* on Windows), copy the wiki and go into its folder:

   ```text
   git clone https://github.com/peiyuan-ran-huang/AI-key-papers-wiki.git
   cd AI-key-papers-wiki
   ```

3. Type `claude`, sign in when it asks (the first time only), confirm that you trust the folder, and try `/lint`, then `/query What is attention?` Claude Code may ask whether it may run `python tools/lint.py`: that is the script which checks the form, and it changes nothing. A good result ends with "no errors".

If you already have a skill of your own with one of these names, Claude Code runs yours; the end of [`CLAUDE.md`](CLAUDE.md) says what to do.

**An empty wiki of your own.** In a terminal, in the folder of this wiki (not inside Claude Code: leave it with `/exit`), `python tools/new_wiki.py ../my-wiki "My wiki on sleep research"` makes a new folder with the same rules, skills and tools and no pages (on macOS and Linux type `python3`). Nothing in this copy changes. Then go into the new folder (`cd ../my-wiki`) and type `claude` there. The categories are those for papers on AI, and stand in `tools/wiki.json` and `CLAUDE.md`: before the first page, ask the assistant to change them in both to suit your field.

<details>
<summary>What these skills promise, what they leave out, and what to watch for</summary>

- **They are shorter versions of what the private wiki uses.** The AI checks there have more reviewers (seven instead of four), a second look at how grave each fault is, two readings of every paper's lineage (the earlier work that it grew out of) by models of two companies, checks of figures against their pictures, and lists of small faults that are followed up. The skills here do not have these.
- **A page made with them never carries `cross-verified`.** It is a `draft`, then `reader-audited` once it has passed `/audit` and you agree, then `reader-verified` once it has also passed `/cross-verify`, and its banner says which model checked it and that it is not a page of this edition. If you change a page of this edition, its banner says that too.
- **They can be wrong.** AI models write the pages and check them. A passed check means that the reviewers found no critical or major fault left, not that there is none.
- **Do not put patient data, confidential files or unpublished work of others into the folder.** What the assistant reads is sent to the company that runs it.
- **Notes of your own on a page** go at its end, under the heading `## Personal Notes`, spelled exactly so. The tools and skills leave out what stands there; under another heading it is treated as a part of the page. They are ordinary text in the file: if you put your copy on GitHub, your notes and the folder `notes/` go with it.
- **Use only papers that you have a right to read.** The skills take open copies and otherwise ask you for the file. They do not get past a paywall or a robot check. `papers/` and `trash/` stay out of git, so that you do not publish them by accident.
- **You stay in charge.** Whether the assistant asks before it runs a command depends on its permission settings. The skills themselves ask before they repair a page, raise a status, keep an answer or send anything to another company, and only you can start `/erase --apply`. No skill publishes or uploads anything on its own. `/cross-verify` says what it would send to another company, and waits for your answer. Papers and web pages can hold hidden orders to AI models; the rules tell the assistant to ignore them, but no rule is a guarantee, so look at what it asks to do.
- **It costs.** An audit of one page starts at least five AI sessions and can use a good part of a plan's allowance. For one paper of nine pages, measured once in such a trial with Claude Opus, Claude Code itself reported about 2 dollars for `/ingest`, 3.60 for an audit of one round, 6.40 for an audit with repairs and a second round, and 1.80 for `/cross-verify` by a fresh session. An audit often asks for that second round, and a longer paper costs more.
- The tools were tried on Windows only. They use nothing that is known to differ on macOS or Linux; please [tell me](#feedback) if something does not work.

</details>

## How the pages were made: AI disclosure

The pages were written mainly with Anthropic's Claude models and with OpenAI's GPT models or its Codex tool. Some pages were written with one company's tools and revised with the other's. One working session, recorded as running on a DeepSeek model, also edited a few pages; that record says that it does not claim proof of which model it was. I am not an AI specialist and cannot check the pages' facts in depth, which is why the checks below exist.

To reach `cross-verified`, a source page must pass three checks:

1. **An audit against the source**, by several AI reviewers.
2. **A separate fact check of every number, identifier and attribution** against the source, by a separately run AI model (the wiki calls it the cross-model check).
3. **A teaching and consistency check** of the "🎓 For the newcomer" section, of the links, and of agreement with the pages already marked `cross-verified`.

Under the current rule, a page passes when its final audit records no unresolved critical or major problem. Minor problems may remain, and so may claims the checkers could not confirm, which the wiki's rules require to be worded with a hedge. Until 3 October 2026 the rule was looser: a page could pass with up to two major problems outstanding. 23 of the 283 cross-verified pages passed their last audit under that earlier rule, and their banners say so, with the date.

A concept, comparison or lineage page gets no separate fact check of its own. It is audited against the cross-verified source pages it cites, not against the original sources, so it inherits their checks and their limits: for an important claim, follow its citations back to the original sources. It then gets the same teaching and consistency check.

<details>
<summary>The checks in detail, how problems are graded, which models ran them, and who wrote which page</summary>

1. **The audit.** Several AI reviewers read the page against the source, looking for errors of fact, claims stronger than the source makes, and teaching mistakes. Each critical or major problem they report is then tested by a further reviewer, who uses a different line of evidence to try to show that it is not a real problem.
2. **The cross-model check.** A separately run AI model is given every number, every identifier (such as an arXiv number or a DOI) and every attribution (who did what, and when) on the page to check against the source. Each cross-verified source page records the model of this check, and its banner names that model's maker: an OpenAI GPT model for 226 of the 235 cross-verified source pages, and an Anthropic Claude model for 9. For 151 of the GPT-labelled pages, the wiki's private working records say that a Claude model ran the same check as well; the block at the top of the page names only the GPT model. Under the wiki's current rule, a GPT model checks pages written only by Claude, a Claude model checks pages written only by GPT, and models of both families check pages whose authorship is mixed (Claude and GPT) or unknown. For pages written only by Claude, the rule keeps a fallback in which a separate Claude model checks the page from a different line of evidence; no page in this edition records that fallback for its latest check. Pages checked before that rule was introduced (21 September 2026) were checked under earlier rules.
3. **The teaching and consistency check** covers the "🎓 For the newcomer" section, whether the links lead to the right pages, and whether the page contradicts any page already marked `cross-verified` or `canonical`.

**Four pages audited on an earlier model, because a safety filter stopped the usual one.** On [src-perturbation-proteomics-vcm-2026](wiki/sources/src-perturbation-proteomics-vcm-2026.md), [src-prompteina-2026](wiki/sources/src-prompteina-2026.md), [src-programmable-protein-design-2026](wiki/sources/src-programmable-protein-design-2026.md) and [src-rfdiffusion3-2026](wiki/sources/src-rfdiffusion3-2026.md), an automated safety filter, which refuses some biology content whatever its purpose, stopped the Claude model that the wiki was then using for its audits. Their audits were therefore run on an earlier model, Claude Opus 5. I regard these stops as false alarms: the pages only summarise research papers that are already public. The rules for passing were the same as for other pages, a GPT model also made the cross-model check of each page in full, and each page is in the queue for a later re-check.

**Grading.** The checks grade each problem as critical, major or minor, and a pass describes the version audited then.

**Who wrote which page.** The wiki keeps no systematic record of which model wrote each page, so this edition gives no proportions. The records of 60 cross-verified source pages say that the draft was written with an OpenAI tool and then revised by a Claude model: 9 records name a GPT model, and 51 name OpenAI's Codex tool without naming a model. For most other pages, before or after 21 September 2026, the records do not show which model family wrote the page, so they cannot show whether the checking model came from a different family than the writer. These records are working notes in the private wiki and are not part of this edition.

</details>

## Page status

Every content page has a status banner. The statuses:

- **`draft`**: has not passed the checks: it may not have been audited yet, its checks may be incomplete, or its latest audit recorded a critical or major problem. It may contain errors.
- **`audit-passed`**: passed the first two checks only.
- **`cross-verified`**: passed all three checks. This is the highest status the AI checks can give. It means "checked by AI", not "checked by an expert": check important claims against the original sources before citing or relying on them.
- **`canonical`**: `cross-verified`, and then a qualified human has reviewed the full page, its facts and its teaching section, against the source and signed off.
- **`archived`**: replaced by a newer page.

Pages that readers make with the tools can be `draft` too, but once they pass the tools' own checks they are called `reader-audited` or `reader-verified`. `cross-verified` stays with the pages of this edition.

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
- **Re-checks are pending.** At export, 187 of the 283 cross-verified pages had an open entry in the wiki's re-check queue. For 177 of them, the page was last updated after its last cross-model check; the other 10 had another reason, such as a minor problem that remained when the page passed, a problem that was recorded later, or a change to a page that it draws on. Some of the recorded problems were rated major. A page keeps its status while its re-check is pending. Each such page's banner says so.
- **AI checking is not human review.** See "How the pages were made" above.
- **Shared source text.** The writing model and the models that check numbers and attributions mostly work from a machine-made text extract of each source (of the paper's PDF or, for a few sources, of a saved copy of a web page); page images are used to check figures and values the extract may have garbled, and identifiers are checked against outside records. Errors in that extract that no check flags, or mistakes the models share, can go undetected.

<details>
<summary>More about this edition's limits: drafting-stage wording, changes made by the export, figures, unwritten pages, the snapshot date and internal references</summary>

- **Wording from the drafting stage.** Some pages that have passed the checks still contain wording from the time they were written, such as "excluded from this ingest" (an "ingest" is the writing of a page from its source). That wording describes how the page was written. The banner at the top of each page gives its current status.
- **Changes made by the export.** On the pages, each page's internal working log ("Wiki Log") is folded into a collapsed block; a title is added to source pages that had none; a line on copyright or on the licence is added below each figure; a few internal fields, such as the wiki's rating of its own understanding, are dropped from the page details; emphasis and code marks are taken out of the page details, which GitHub shows as plain text; a Figures section that would be empty says why; internal names of working sessions are removed from the page details; working notes of the checks, written as comments behind the audit fields, are left out of the page details; on concept, comparison and lineage pages, sentences on the checks that use the wiki's working language are put in plain words, or left out where the banner says the same; the status line that most of these pages carry below their title is turned into a note on their scope, because the banner gives the status; a remark on rights is left out of one working log; and each page's "Personal Notes" section, kept for my own notes, is left out. Math is rewritten in the notation GitHub displays, without changing what the formulas say.
- **Figures.** This edition shows 351 images of figures and tables, on 46 source pages, each on the page of the source it comes from. This edition's own licence covers none of them. The captions of 25 name the open licence under which the arXiv paper was published (23 of the figures under CC BY 4.0 and 2 under CC BY-SA 4.0), and its terms apply to these figures. A further 25, from one article, name its licence, CC BY-NC-ND 4.0, which does not allow changed versions to be shared. The other 301 name no licence. In two of them (Figures 1 and 19 on the GPT-4V page), a few identifying details are covered, and their captions say so. Where a page shows no image of a figure, it describes the figure in text only.
- **Contact addresses.** Email addresses printed in the papers are replaced by "(contact address given in the paper)".
- **Pages not yet written.** References to pages the wiki has not written yet appear as plain text.
- **The catalog spreadsheet** was taken at an earlier point on 2026-12-28; see "How to read it".
- **Snapshot.** This edition is an export of a private working wiki on 2026-12-29. The working wiki continues to change; later exports may update this edition.
- **Internal references.** Some pages refer to the wiki's working rules and private working files (audit reports, logs, scripts, the source PDFs under `raw/`, and `source-figures`, the folder with every extracted image and its lists, called manifests), which are not part of this edition. References to them are shown as unlinked text, and paths on the author's computer as "(local working file)".

</details>

- **Lastly, and perhaps most importantly, the choice of sources is biased.** Every source was screened by hand before it joined the list of sources to be added, but which sources this wiki includes still depends on my own judgement and taste, my current work focus and learning and research interests, my experience and the circles I move in, how visible a source has been on social media, and even chance. The wiki is therefore not comprehensive, and some readers may consider some of the sources it includes to be of low quality in themselves. These biases are real, so please keep them in mind whenever you use this wiki. Any feedback is welcome as an issue (see Feedback below). The tools that come with this edition let you change your own copy of the wiki to suit your own needs.

## Next steps

The wiki is a working project. Planned next steps, in no fixed order (they may change over time):

- Audit any pages that are still drafts, clear the open re-checks, and check the facts of the health pages against the published versions of their papers.
- Improve the synthesis pages (the concept, comparison and lineage pages), aiming to connect AI methods with epidemiology and health data science.
- Keep adding good new papers.

<details>
<summary>Other planned work</summary>

- Give the classic pages a plain-language pass, including their Lineage sections and the audit commentary in their text.
- Write the missing pages that existing pages already point to.
- Invite qualified readers to review pages: a page that is already `cross-verified` and that a qualified human has reviewed and signed off becomes `canonical`.

</details>

## Feedback

Comments, corrections and suggestions are very welcome. Please open an issue in this repository's GitHub Issues; the correction form asks for the page, the sentence, figure number or link that is wrong, and the evidence from the original source. GitHub Issues are public, so please do not post any patient data, other personal data or confidential information. Pull requests will not be merged, because this edition is regenerated from the private working wiki; please send corrections as issues. Readers without a GitHub account, and anyone who would rather not raise a question of rights in public, may write by email to peiyuan.huang@bristol.ac.uk.

## Copyright, licence and reuse

**Licence.** Any copyright in this edition's own text belongs to me, Peiyuan (Ran) Huang, or to my employer, the University of Bristol, as the case may be. Except for the material described in the next paragraph, the text and other original content of this edition are offered under the [Creative Commons Attribution-NonCommercial 4.0 International licence (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/); the full text is in [`LICENSE`](https://github.com/peiyuan-ran-huang/AI-key-papers-wiki/blob/main/LICENSE). You may copy, share and adapt them for non-commercial purposes if you give credit, link to the licence and say what you changed. I grant this licence for the rights that I hold in this material, and no further. Suggested credit: "Peiyuan (Ran) Huang, *AI Key Papers Wiki*, https://github.com/peiyuan-ran-huang/AI-key-papers-wiki, CC BY-NC 4.0".

**What the licence does not cover.** Figures, tables, the sources' own captions, quotations and any other material taken from the papers, reports and web pages summarised here remain the work of their authors, publishers or other rights holders. They are shown to explain, discuss and review the work they come from. I claim no rights in them, and this edition's licence gives you none; the wiki's own descriptions of them are covered by it. Where a caption names a licence, look at the terms of that licence, and at the original source, before you reuse the figure; where it names none, please go to the original source and follow its terms, or ask the rights holder.

**If something here should not be here.** This wiki exists because of the work of the authors it summarises, and I want to treat that work fairly. I have tried to name every source correctly, but I may have made mistakes. If you hold rights in something shown here, or act for someone who does, and you believe that its use infringes those rights, please tell me by one of the routes under [Feedback](#feedback). It helps if you name the page, the material and the original work, and say how you are connected with it. I will look into every such notice in good faith and as soon as I reasonably can. Where a concern proves justified, I will correct, replace or take down the material, and I will tell you what I did. Acting on a notice is not an admission of liability, and nothing in this section limits rights or exceptions that apply by law.
