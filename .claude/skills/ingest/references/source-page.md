# Template of a source page

Keep the sections and their order; `lint` checks them. Everything between `{{` and `}}` is replaced, and no such mark may stay. Formulas: `` $`...`$ `` inside a line, a code block with the word `math` for a formula of its own. No HTML. No sentence about the page's own status.

```markdown
---
title: "{{Title of the paper, first word and names with capitals}}"
type: source
tags: [{{3 to 8 tags; abbreviations in capitals}}]
created: {{today, YYYY-MM-DD}}
last_updated: {{today}}
status: draft
sources: [{{the citation key}}]
made_with: reader-skills
made_by: {{claude(your model)}}
citation_key: {{firstauthor + year + one word, small letters: he2016resnet}}
arxiv_id: "{{number}}"
doi: "{{10.... without https://doi.org/}}"
year: {{year of the version you read}}
venue: "{{journal or conference, or: arXiv preprint}}"
category: {{one of tools/wiki.json}}
subcategory: {{only if the category is divided}}
architecture_family: {{one of tools/wiki.json}}
paradigm: {{one of tools/wiki.json}}
key_innovation: "{{one sentence}}"
lineage: [{{keys of the parents, or nothing}}]
---

# {{Title}} ({{year}})

## TL;DR
{{One to three sentences in plain words: what was done, and what came out.}}

## 🎓 For the newcomer
{{**Intuition.** Which problem, and the idea that solves it, without jargon.}}
{{**Prerequisites.** What one should know first, with links to pages that exist.}}
{{**Analogy.** From everyday life, medicine or statistics. Say that it is an analogy, and where it breaks down.}}
{{**Why it mattered.** Only what the paper or pages of this wiki support.}}

## Background
{{The problem, and the earlier work that the paper starts from.}}

## Method
{{What was built or done, step by step, in the paper's own notation. For studies on people: who, how many, where from, which design.}}

## Results
{{Numbers exactly as in the paper, each with data, measure, comparison and place, for example (Table 2, PDF p. 6). Then the limits that the paper names.}}

## Figures
{{The most important figures in words, or as pictures with their source line. Or: The paper has no figures.}}

## Key innovation
{{The one or two ideas that are new, and what was usual before.}}

## Lineage
{{One of the two forms below.}}

## Connections

- [{{file name without .md}}]({{relative path}}) ({{link word}}) {{Name}}: {{one plain sentence on what the relation is.}}

## Common confusions
{{What is often mixed up with this work, and the difference.}}

## Glossary terms
- **{{term}}**: {{one line.}}

## Quotes
- "{{word for word}}" (PDF p. {{n}})

## Open Questions
{{What the paper leaves open.}}
```

- A quotation mark inside a text in double quotes is written `\"`, a backslash `\\`: `title: "What \"open\" means"`.
- Leave out a header line that has no value (no `arxiv_id`, no `doi`, no `subcategory`). One of `arxiv_id`, `doi`, `url` must be there.
- A page that gives health information but is not in `health-bio` gets `health_notice: yes`.
- **No link fits**: write `No links to other pages.` under `## Connections`.

**Lineage with parents**, one line for each:

```markdown
**Grew out of**

- [{{Name}}]({{page}}.md) (`{{key}}`; {{method, weights or idea}}). For: {{which part of the contribution}}. Kept: {{what}}. Changed: {{what}}. "{{quotation}}" (PDF p. {{n}})
- {{first author, year, short title}} (`{{key}}`; {{kind}}; no page here). For: ... Kept: ... Changed: ... "..." (PDF p. {{n}})
```

A parent with a page here is also linked in Connections as `builds-on`. Every key in the header's `lineage` has its line, and the other way round.

**Lineage without a parent**: `**No parent**: {{the reason in one sentence}}`.
