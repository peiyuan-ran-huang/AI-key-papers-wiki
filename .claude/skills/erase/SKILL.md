---
name: erase
description: Take one page out of this wiki with the links to it and its rows in the lists. A dry run shows the plan and its hash; only the reader's own /erase --apply with that hash carries it out. Use for /erase <page> "<reason>" and /erase --apply <page> <plan hash>; /erase --undo <folder> brings it back.
argument-hint: <page> "<reason>" | --apply <page> <plan hash> | --undo <folder>
disable-model-invocation: true
---

# /erase

What the reader typed: $ARGUMENTS

Only three forms exist. Anything else: explain them and stop.

## /erase <page> "<reason>": the dry run

1. The reason is the reader's. If it is missing, ask for it; do not make one up. The page is named like `wiki/sources/src-bert-2018.md`.
2. Run `python tools/erase.py <page> "<reason>"`. Give page and reason as two quoted arguments. If one of them holds a quotation mark, a backtick, `$` or a line break, ask the reader for a simpler wording instead of passing it to the shell.
3. It changes no page; it only stores the plan under `trash/plans/`. Show the reader:
   - what goes to the trash, and how many files change;
   - the pages **to read again**: concept, comparison and lineage pages that took statements from this page. This matters most: for an important paper these can be many;
   - the places that still name the work in words. They stay, because other papers cite it;
   - the plan hash, and the line to type.
4. Stop. **Never go on to `--apply` by yourself**, also not when the reader says "go on" or "yes": they type `/erase --apply <page> <plan hash>`.

## /erase --apply <page> <plan hash>

1. Run `python tools/erase.py --apply <page> <plan hash>` only because the reader typed this command, with their page and hash as two quoted arguments. The page consists of letters, digits and `. _ - /`, the hash of 16 characters 0-9 and a-f. If one does not, or is missing, stop.
2. If it stops, show its message. The usual cause is that a file changed since the dry run: then a new dry run is needed. Do not get around it.
3. The plan holds the index and the overview too, so no `rebuild` is needed. Run `python tools/lint.py` and report both results.
4. Name the pages to read again, and offer to go through them one by one: a statement that rested only on the erased page is taken out or gets another source, after a yes.

The page, its pictures and the earlier form of every changed file lie in `trash/<page>-<date>/before/`. What the checks and `/ingest` left in `papers/` (PDF, text, pictures) and in `trash/work/<page>/` stays there too: name those files. Do not empty the trash. Erasing does not change the history of a git repository, and a copy on GitHub changes only when the reader pushes.

## /erase --undo <folder>

Run `python tools/erase.py --undo <folder>` only because the reader typed this command. The folder is that of the erasing, for example `trash/src-bert-2018-2026-01-05`. It is all or nothing:

- If nothing that the erasing changed has been changed since, everything goes back as it was, and `notes/log.md` gets a line. New pages made in between stay. Run `python tools/lint.py` and report both results.
- An erasing or an undo that was cut off half way (computer switched off, file locked): the same command puts everything back. The dry run warns of one.
- Otherwise it changes nothing and names the files. A change in the reader's own notes counts too. Show the message as it is. If it names a later erasing, the reader can undo that one first.

After a refusal **put nothing back by hand and do not open the folder `before/`**: newer text could be lost, and you would read the reader's own notes. The reader can copy from there. If they want the page again, `/intake` and `/ingest` make a new one.
