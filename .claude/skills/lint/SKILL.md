---
name: lint
description: Check the structure and consistency of this wiki by script - headers, sections, links, figures, lineage, index, statuses - and report; changes nothing. Use for /lint, and after any change of a page.
---

# /lint

1. Run `python tools/lint.py` (`python3` on macOS and Linux). It reads only. `python tools/lint.py --list` says what each of its checks looks for.
2. Report the result as it is: the number of pages, of checks and of errors. Group the errors by check, with file and line, and say in plain words what each means and how it is repaired. Do not leave any out, and do not soften them.
3. Repair nothing unless the reader asks. Then:
   - `banner`, `index`, `overview`: `python tools/rebuild.py` writes these parts anew.
   - `label`: a page claims a check that it cannot show. Never repair it by inventing a report or a fingerprint: check the page again, or set it back to `draft` and take its `reader_` fields out.
   - `link`: find out where the page went. A wrong path is corrected; a page that does not exist loses its link, not its words.
   - `lineage`: the header and Connections disagree. Read the `## Lineage` section to see which is right; do not guess.
   - `same-paper`: show both pages; the reader decides which stays, and `/erase` takes the other out.
   - everything else: at the place that lint names.

   Then run `python tools/rebuild.py` and lint again.
4. Exit code 0: no errors. 1: errors. 2: the tool stopped, and says why; that is not a clean result.

Say what a clean result means: the form is right. It does not notice a picture that was replaced under the same name. Whether the pages are true, lint cannot see; that is the work of `/audit` and `/cross-verify`.
