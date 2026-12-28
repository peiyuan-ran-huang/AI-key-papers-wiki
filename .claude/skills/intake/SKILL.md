---
name: intake
description: Put one or more papers on the waiting list of this wiki after checking each identifier against the outside record and looking for duplicates; writes no page. Use for /intake <links, DOIs, arXiv numbers or files>.
argument-hint: <links, DOIs, arXiv numbers or files>
---

# /intake <links, DOIs or files>

What to take in: $ARGUMENTS

Read `CLAUDE.md` first if it is not in your context. This skill registers papers. It writes no page: that is `/ingest`.

## 1. What is each item?

Make a table: what the reader gave, and what it seems to be. A bare title is searched, never guessed: `https://api.crossref.org/works?query.bibliographic=<title>` or the search of arxiv.org. If several papers could be meant, ask. For a file, read only its first page: `python tools/pdftext.py <file>` writes its text to `papers/` (the PDF itself is not moved or changed).

Stop at a file that looks like patient data, or like a confidential or unpublished text of somebody else.

## 2. Check the identifier against the outside record

For every paper open the record and compare **title, first author and year** with what you have. A link that opens is no proof: it may open another paper.

- arXiv number: `https://arxiv.org/abs/<number>`
- DOI: `https://api.crossref.org/works/<DOI>`, or `https://doi.org/<DOI>`
- PubMed number: `https://pubmed.ncbi.nlm.nih.gov/<number>/`

If the reader gave the identifier alone, there is nothing to compare: show title and authors, and let the reader say whether it is the right paper. Open only these, the title search, and the page that the reader linked. Send nothing but the identifier or the title. If the record cannot be reached, write "identifier not checked" in the entry; do not call it checked.

If a preprint has a journal version, name both and take the published one, unless the reader wants the preprint. Look whether the paper was **retracted or corrected** (Crossref shows it under `update-to` and `updated-by`, PubMed at the top of the page), and say so.

## 3. Is it here already?

Search for the identifier (without `v1`, `v2`), then for words of the title, in:

- the headers in `wiki/sources/`;
- `notes/waiting-list.md`.

A preprint and its journal version are the same paper. Report a duplicate and add nothing for it.

## 4. Write the entry

In `notes/waiting-list.md` (make it with the heading `# Waiting list` if it does not exist), one line for each paper:

`- [ ] <arXiv number, DOI or address> | <title as in the record> | <first author>, <year>; <where the text can be had>; <notes>`

`[ ]` waits, `[x]` has a page, `[-]` was erased or given up. Leave existing lines alone. No `|` inside a title: write `/`.

**Where the text can be had**: `arXiv`, `open access at <address>`, `file: <where it really lies>`, or `reader must supply`. Look at open places only: arXiv, bioRxiv, medRxiv, PubMed Central, Europe PMC, the publisher's own open page. No login, no paywall, no copy on a site that has no right to it, and no way round a page that asks whether you are a robot. There the reader downloads the file, if they may, and names it.

Do not download papers here, unless the reader asks for it. If they do: open copies only, into `papers/`, then `python tools/pdftext.py` on each to see that it is a real PDF and the right paper. PubMed Central prohibits downloading batches of articles from its website: for more than one file use its official service (`https://pmc.ncbi.nlm.nih.gov/tools/cloud/`), or let the reader download them.

## 5. Report

Run `python tools/lint.py`. Then a short table: paper, identifier checked or not, new or duplicate, where the text is, anything odd (retracted, title differs, two versions). Then the next step for one of them: `/ingest <identifier, or the file as listed>`; where the reader must supply the text, the file comes first.
