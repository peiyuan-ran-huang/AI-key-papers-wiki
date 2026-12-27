---
name: cross-verify
description: Have every number, identifier, quotation and attribution of one page checked against the source by a model of another company if one is installed and the reader agrees, otherwise by a fresh session that sees only source and claims. Use for /cross-verify <page>.
argument-hint: <page>
---

# /cross-verify <page>

The page: $ARGUMENTS

Read `CLAUDE.md` first if it is not in your context. Models of one company tend to make the same mistakes. The checker sees the source and a list of claims, never the page and never your opinion.

## 1. May it run?

- The page should have passed `/audit`. If it is a `draft`, propose `/audit` first.
- The evidence is as in `/audit`: the text of the paper (`papers/<name>.txt`), or for another page the `page.md` of each source page.

## 2. The claims

`python tools/claims.py <page>` writes `trash/work/<page>/claims.txt`: every line with a number, a quotation or a name with a year, numbered C1, C2 and so on. Note the fingerprint that it prints. Read the list and `page.md` (in the same folder, without Personal Notes) side by side, and **add** at the end, with the next numbers, what a script cannot see: attributions without a year ("introduced by", "from Google"), names of models, data sets and organisations that no listed line holds, numbers in words, "first", "only", "not". Links in Connections and Lineage are the work of `/audit`. Keep the script's lines as they are. Save these added lines also in `trash/work/<page>/added.txt`.

## 3. Who checks? Ask the reader

See which other tool is installed: `codex --version` if you are Claude; `claude --version` if you are not. Make the request with the script of step 4 (it sends nothing, and prints the numbers). Then ask, in a paragraph of its own:

> For this check I would send the text of <paper> (<n> words) and <m> claims from the page to <company>, through <tool> under your own account, up to three times if repairs are needed. It costs part of your allowance there. Do you agree? If not, a fresh session of my own model does it, and the page will say so.

- Say so if the paper is not open access. If its licence forbids passing it on, or it is confidential, it is not sent to another company, also not after a yes.
- The yes covers this paper, this page and this company, with the repeats that a faulty answer or a repair needs, three rounds in all. For anything else ask again.
- **No clear yes, no such tool, or not signed in**: take the fresh session. Install nothing; ask for no keys or passwords.
- Look at `made_by`: `other-company` is true only if the checker's maker differs from the writer's. A page written with Codex and checked by GPT is a `fresh-session` check. For a page of the published edition the writer is not on record as a field: say so in the report.

## 4. The run

`python tools/claims.py <page> --request papers/<name>.txt` (for a page that brings papers together: run `claims.py` on each source page first, then name the `page.md` of each) writes `trash/work/<page>/request-1.md`, and more if there are over 120 claims. Each holds the task, the claims and the whole source, between marks that no paper can guess. Never write or change one by hand. Each gets its own run and answer file. Run the command from the wiki's folder as it stands here, with the paths written out and no `cd` before it: a permission for `codex exec` does not cover `cd ... && codex exec ...`. The two command lines need a Bash shell; on Windows that is Git Bash, which comes with Git (PowerShell does not know `<`):

- **Codex**:
  `codex exec -C "trash/work/<page>" --sandbox read-only --skip-git-repo-check --disable shell_tool -c project_doc_max_bytes=0 -c web_search=disabled -o "trash/work/<page>/answers-1.txt" - < "trash/work/<page>/request-1.md" 2> "trash/work/<page>/run-1.txt"`
  (this switches off its shell, its web search and the rules of this folder, not other tools that the reader added to Codex). The model's name stands in `run-<n>.txt` after `model:`. Take that name, not the one in the answer.
- **Claude, if you are Codex**: `claude -p --tools "" --strict-mcp-config < "trash/work/<page>/request-1.md" > "trash/work/<page>/answers-1.txt"`
- **Fresh session**: one subagent for each request, without a shell if your program has such a kind. It gets the path of the request and the words "Read this file whole and do what its first part says. Open nothing else. Write the answer to trash/work/<page>/answers-<n>.txt, and change nothing else." If it cannot write, save its report unchanged. That it opened nothing else rests on this order: say so.

Without Codex, take the model's name from what the program itself shows or from the setting that started it. If it cannot be known, write "model not known"; the page then does not become `reader-verified`.

A run fails twice, or the source is too long for the checker: say so, and ask before taking the other way. Never write an answer yourself.

## 5. Is the answer sound?

From the wiki's folder: `python tools/claims.py <page> --answers trash/work/<page>/answers-1.txt --source papers/<name>.txt` (all answer files and all source files, if there are several).

It tests that the answers belong to the last request, that each claim was answered once, that the quoted words stand in the source, and that they hold the claim's numbers. "Faults in the answers": run that request once more, replace its answer file, and test all answer files again. "To look at": step 6. "Other lines": read them; they may be warnings. **An answer whose quotations cannot be found is no check.**

## 6. Judge what does not match

For each claim "to look at" (`mismatch`, `not-found`, or a `match` whose quotation is short or lacks a number), open the source yourself: the paragraph, and for a table or formula the picture of the page (`python tools/pdftext.py <file> --image <page>`).

- **True fault**: the page says something else than the source, or something that the source does not say.
- **Checker's error**: the checker was wrong; give the words that show it.
- **Only in a drawing**: the checker had the text alone; decide by the picture.
- **Garbled text**: the page agrees with the picture, the extracted text does not. Never change a page towards a garbled text.
- **Not from the paper, and marked so**: an analogy, a link, a remark of the wiki, "the paper does not say". For the last, search the text yourself. The identifier and the venue are often not in the paper itself: look them up in the outside record, as `/intake` does.
- **Cannot be decided**: hedge it on the page or take it out.

## 7. Report, then ask

`notes/audits/<page>-<YYYY-MM-DD>-cross-verify.md`. The first line is `# Cross-check of <file name of the page without .md>`; then the lines `- Verdict: <passed, needs repair or not complete>` and `- Fingerprint: <the fingerprint>`, which `lint` reads; then who checked (tool, model, and `other-company` or `fresh-session`), the numbers of claims, matches, mismatches and not-found, and your judgement on each that did not match, with the deciding words. Name what was not checked: figures, for example. **passed** only if every claim of the last request has an answer without faults, and no true fault and no undecided claim is left on the page.

Then ask. Change the page only after a yes.

- **True faults**: repair them from the source, run `claims.py` again, bring `added.txt` up to date, and repeat steps 4 to 6 with a new request. The audit report no longer fits the new text. A repaired Critical or Major (each wrong number is one) needs `/audit` again with all four reviewers. After smaller repairs one fresh reviewer, with the text that `/audit` gives its reviewers, compares the changed lines with the source; this is added at the end of the audit report with a new verdict and fingerprint line.
- **Passed, page made here and `reader-audited`**: `status: reader-verified`, `reader_verified_on`, `reader_verified_by: codex(<model from run-1.txt>)` or `claude(<model>)`, `reader_verified_how`, `reader_verified_report`.
- **Passed, but still `draft`**: it stays `draft`; `/audit` comes next.
- **Page of the published edition**: its status stays; the `reader_verified_` fields may be added.

`python tools/rebuild.py`, `python tools/lint.py`, a line in `notes/log.md`. Say what it means: each listed claim was compared with the text of the source once. It does not show that the paper is right or that the page chose what matters.
