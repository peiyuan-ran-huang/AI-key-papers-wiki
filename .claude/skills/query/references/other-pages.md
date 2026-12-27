# A page that brings papers together

For `concept`, `comparison`, `lineage` and `glossary` pages. The rules on facts and links stand in `CLAUDE.md`.

1. **Is there one already?** Look in `wiki/index.md`, also under other names. If so, offer to add to it instead.
2. **Are the sources good enough?** The page rests on source pages with the status `cross-verified`, `canonical` or `reader-verified`, not edited here since (`changed_here_why`). A page may be written on others, but it cannot pass its check until they have passed theirs. Say so.
3. **Write** `wiki/<folder>/<plain-english-name>.md` after the pattern below, in your own words. Every statement carries a link to the source page it comes from. Add nothing that is not on those pages; a general mathematical definition is allowed if you mark it "(general background, not from the sources)".
4. Run `python tools/rebuild.py` and `python tools/lint.py`; repair what lint names.
5. Add a line to `notes/log.md` (make it with the heading `# Log` if it does not exist): `- <date> [query] <page>: <subject in a few words>`. Not the question itself: it may hold something personal.
6. Tell the reader where the page is, that it is a `draft`, and that `/audit <page>` is next.

The pattern. Everything between `{{` and `}}` is replaced, and no such mark may stay:

```markdown
---
title: "{{Title}}"
type: {{concept | comparison | lineage | glossary}}
tags: [{{tag, tag}}]
created: {{today, YYYY-MM-DD}}
last_updated: {{today}}
status: draft
sources: [{{citation keys of the source pages used}}]
made_with: reader-skills
made_by: {{claude(your model)}}
---

# {{Title}}

## TL;DR
{{One to three sentences.}}

## 🎓 For the newcomer
{{The idea in plain words; what one should know first, with links; an analogy, called an analogy, and where it breaks down.}}

## {{Sections that fit the question}}

## Common confusions
{{What is often mixed up with it.}}

## Connections

- [{{file name}}]({{relative path}}) (grounded-in) {{Name}}: {{what is taken from this paper.}}
- [{{file name}}]({{relative path}}) ({{link word}}) {{Name}}: {{one sentence.}}

## Open questions
{{What the sources leave open.}}
```

What is special:

- **comparison**: add `compares: [<file names without .md>]` to the header, and compare along the same lines for each: one table, then the text. Never rank by numbers that come from different tests.
- **lineage**: add `root_family:` with a value of `architecture_family` in `tools/wiki.json`. The page draws exactly the descents that the headers of its source pages hold in `lineage`, in one table: `| From | To | Kind |`. `From` links the later work, `To` its parent (or gives the parent's key in backticks if it has no page here), `Kind` is method, weights or idea, as the source page says. A drawing, if any, shows the same arrows.
- **glossary**: one line for each term, and a link to the page that explains it.
- A page that gives health information gets the header line `health_notice: yes`.
