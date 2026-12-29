"""Make an empty wiki of your own in a new folder, with the same rules, skills and tools.

    python tools/new_wiki.py ../my-wiki "My wiki on sleep research"

The folder must not exist yet, or be empty, and must lie outside this wiki. Nothing here is changed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from wikilib import Wiki, WikiError, setup_output, write_atomic

README = """# {title}

A private study wiki, made with the skills of the AI Key Papers Wiki. An AI model writes the pages; the skills check
them. No page has been reviewed by a human expert unless it says so.

Open this folder in Claude Code and type, for example:

- `/intake <links, DOIs or files>`: put papers on the waiting list
- `/ingest <file or DOI>`: write a page on one paper
- `/audit <page>` and `/cross-verify <page>`: check it
- `/query <question>`: ask the wiki
- `/lint`: check the form; `/erase <page> "<reason>"`: take a page out

The rules are in [CLAUDE.md](CLAUDE.md). The categories are those of the wiki that this one was made from (at first: papers on AI). They stand
in two files, `tools/wiki.json` and `CLAUDE.md`: before the first paper, ask the assistant to change them in both to
fit your subject. Keep the name `health-bio` for health papers: it puts the sentence on medical advice on their pages.

## Page status

- **`draft`**: has not passed any check. It may contain errors.
- **`reader-audited`**: passed `/audit` once. Its numbers have not had their separate check.
- **`reader-verified`**: passed `/audit` and `/cross-verify`. The banner says whether another company's model or only a
  fresh session of the same one made the second check. No human expert is involved in either.

## Where the tools come from

`CLAUDE.md`, the skills and the tools were copied from the AI Key Papers Wiki by Peiyuan (Ran) Huang and are under the
licence of that wiki{licence}. Your own pages are yours.
"""


def existing(items: list, target: Path) -> list:
    """Obsidian bookmarks without those of pages that the new wiki does not have."""
    out = []
    for item in items:
        if "items" in item:
            item = {**item, "items": existing(item["items"], target)}
            if not item["items"]:
                continue
        elif "path" in item and not (target / item["path"]).exists():
            continue
        out.append(item)
    return out


def main(argv: list[str] | None = None) -> int:
    setup_output()
    ap = argparse.ArgumentParser(description="Make an empty wiki in a new folder.")
    ap.add_argument("folder")
    ap.add_argument("title", nargs="?", default="My wiki")
    args = ap.parse_args(argv)
    here = Path(__file__).resolve().parent.parent
    target = Path(args.folder).resolve()
    title = " ".join(args.title.split())
    if target == here or here in target.parents or target in here.parents:
        print("STOPPED. The new folder must lie outside this wiki and must not contain it.")
        return 2
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        print(f"STOPPED. {target} exists and is not empty. Nothing is written over.")
        return 2
    needed = ["CLAUDE.md", "AGENTS.md", "tools", ".claude/skills"]
    missing = [n for n in needed if not (here / n).exists()]
    if missing:
        print("STOPPED. This copy is not complete; missing: " + ", ".join(missing))
        return 2
    skills = ["query", "intake", "ingest", "audit", "cross-verify", "lint", "erase"]
    target.mkdir(parents=True, exist_ok=True)
    for name in ("CLAUDE.md", "AGENTS.md", ".gitignore"):
        if (here / name).is_file():
            shutil.copyfile(here / name, target / name)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "*.part", "edition.json")
    shutil.copytree(here / "tools", target / "tools", ignore=skip)
    for name in skills:
        if (here / ".claude" / "skills" / name).is_dir():
            shutil.copytree(here / ".claude" / "skills" / name, target / ".claude" / "skills" / name, ignore=skip)
    if (here / ".obsidian").is_dir():
        shutil.copytree(here / ".obsidian", target / ".obsidian",
                        ignore=shutil.ignore_patterns("workspace*", "__pycache__"))
    cfg = json.loads((here / "tools" / "wiki.json").read_text(encoding="utf-8"))
    # in a wiki of one's own, a file LICENSE is the reader's and says nothing about the tools
    terms = "LICENSE" if cfg["edition"] else "TOOLS-LICENSE"
    licence = (here / terms).is_file()
    if licence:
        shutil.copyfile(here / terms, target / "TOOLS-LICENSE")
    cfg["edition"], cfg["reading_path"] = False, []
    cfg["texts"]["list_intro"] = ("Every page of this wiki, listed by a script. Each link gives the page's status; "
                                  "[what each status means]({readme}#page-status).")

    def put(rel: str, text: str) -> None:
        write_atomic(target / rel, text.encode("utf-8"))

    put("tools/wiki.json", json.dumps(cfg, ensure_ascii=False, indent=1) + "\n")
    put("README.md", README.format(title=title, licence=" (`TOOLS-LICENSE`)" if licence else ""))
    put("notes/waiting-list.md", "# Waiting list\n\nOne line for each paper: `- [ ] <arXiv number, DOI or address> | "
                                 "<title> | <first author, year; where the file is; notes>`\n\n")
    put("notes/log.md", "# Log\n\nWhat was done with the skills, newest last.\n\n")
    put("wiki/index.md", "# Index\n\nOne row for each page, written by `tools/rebuild.py`. "
                         "[What each status means](../README.md#page-status).\n\n"
                         "| Page | Title | Category | Sub-class | Year | Type | Status |\n|---|---|---|---|---|---|---|\n")
    put("wiki/overview.md", f"# {title}: overview\n\nWhat this wiki holds, in your words.\n\n"
                            f"## {cfg['texts']['list_title']}\n")
    marks = target / ".obsidian" / "bookmarks.json"
    if marks.is_file():
        data = json.loads(marks.read_text(encoding="utf-8"))
        data["items"] = existing(data.get("items", []), target)
        write_atomic(marks, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    try:
        write_atomic(target / "wiki" / "overview.md", Wiki(target).new_overview())
    except WikiError as err:
        print(f"STOPPED. {err}")
        return 2
    print(f"An empty wiki is in {target}")
    if not licence:
        print(f"NOTE: the licence of the rules, skills and tools was not copied, because there is no file {terms} here. "
              "They are under the licence of the AI Key Papers Wiki all the same.")
    print("Next: open that folder in Claude Code. The categories are those of the wiki that this one was made "
          "from (at first: papers on AI): first ask the assistant to change them in both tools/wiki.json and CLAUDE.md to "
          "fit your subject, but to keep the name health-bio for health papers. Then type /intake or /ingest.")
    print("To keep a history of changes, type git init in that folder (needs Git)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
