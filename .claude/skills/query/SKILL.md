---
name: query
description: Answer a question from the pages of this wiki, with links and short quotations, say what the wiki does not cover, and offer to keep a long answer as a draft page. Use for /query <question>, or when the reader asks something that the wiki's pages may answer.
argument-hint: <question>
---

# /query <question>

The question: $ARGUMENTS

Read `CLAUDE.md` first if it is not in your context. Without a question, ask for one.

## 1. Find the pages

Read `wiki/index.md` (title, category, type, status of every page) and search the pages for the question's words and their usual synonyms. First list the files that have a heading with "Personal Notes" (names only): leave them out of every search that shows lines, and read them as the tools' copy (`python tools/claims.py <page>` writes `trash/work/<page>/page.md`). "What is X" starts with concept pages; "X or Y" with comparison pages; "what led to X" with lineage pages and the `## Lineage` section; "which paper" with source pages. If more than about eight pages fit, read the `## TL;DR` of each first, and choose.

Read the chosen pages. For a number, open the **source page**, also when a concept page repeats it.

## 2. Answer

- Start with the answer in one or two sentences. Then the reasons, in words for a reader who is not a computer scientist.
- **Every statement comes from a page that you opened**, and carries a link to it: `[BERT](wiki/sources/src-bert-2018.md)`. Copy the path; do not guess it.
- Copy numbers exactly, with what they measure and on which data.
- One or two short quotations help. Put words in quotation marks only if they stand so on the page. The page's own words are the wiki's; only its `## Quotes`, and passages that it marks as quoted, are the paper's.
- Name the status where it matters: a statement from a `draft`, or from a page whose banner says "changed in this copy", is marked as not checked. `reader-verified` is a shorter check than `cross-verified`. If a page's banner names an open re-check, say so. The tools' copy has no banner: for such a page read the first lines of the page itself, down to the end of the banner.
- Two pages disagree: show both, and do not choose silently.

## 3. Say what is missing

One plain sentence on what the wiki does not cover, after you have searched for it under other names too: "I searched for A, B and C; no page treats it." Do not fill the gap from memory. If the reader asks for general knowledge all the same, put it apart under "Not from this wiki, not checked". If a paper would close the gap, offer `/intake`.

On health questions add: the wiki sums up research; it is not medical advice.

## 4. Offer to keep the answer

Only for an answer that brings several papers together and will be useful again. Ask first. After a yes, follow `references/other-pages.md` in this skill's folder: it holds the form of a concept, comparison, lineage or glossary page.
