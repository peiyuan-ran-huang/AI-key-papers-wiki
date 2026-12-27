"""Write the generated parts of the wiki anew: the banners of changed or added pages, wiki/index.md, and the lists of
pages at the end of wiki/overview.md. Run it after every change of a page.

    python tools/rebuild.py            write what has changed, and say what
    python tools/rebuild.py --check    write nothing; exit code 1 if something is out of date

A page of the published edition that was changed here gets the mark changed_here_on. Text above the lists (the
overview's introduction) is written by hand and is left alone. On an unchanged copy of the published edition the tool
changes no byte. It also names pages whose check no longer fits their text.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from wikilib import (TextFile, Wiki, WikiError, encode, guard, read_header, set_field, setup_output, today, write_atomic)


def plan(wiki: Wiki) -> dict[str, bytes]:
    """The files whose content would change, with their new content."""
    wiki.need_readable()
    out: dict[str, bytes] = {}
    changed = [page for page in wiki.pages.values() if wiki.unmarked(page) and not page.hidden_notes()]
    new = sum("changed_here_on" not in page.header for page in changed)
    if new > 20:
        raise WikiError(f"{new} pages differ from tools/edition.json and carry no mark. If you brought in a newer "
                        "edition, bring in its tools/edition.json too; if you changed them all yourself, write "
                        "changed_here_on: <date> and changed_here_why: edited into their headers")
    for page in changed:
        why = "erased-source" if page.get("changed_here_why") == "erased-source" else "edited"
        for name, value in (("on", today()), ("why", why), ("text", page.text_code())):
            page.header_lines = set_field(page.header_lines, f"changed_here_{name}", value)
        page.header = read_header(page.header_lines, page.rel)
    for rel, page in list(wiki.pages.items()):
        text = wiki.with_banner(page)
        if text != page.file.text:  # with_banner writes the header too
            out[rel] = encode(text, page.file.newline)
    for rel, data in (("wiki/index.md", wiki.new_index()), ("wiki/overview.md", wiki.new_overview())):
        if data != (wiki.root / rel).read_bytes():
            out[rel] = data
    return out


def outdated_checks(wiki: Wiki) -> list[str]:
    """Pages made here that call themselves checked, although their text is no longer the one that was checked."""
    out = []
    for page in wiki.pages.values():
        if not page.by_reader or page.status not in ("reader-audited", "reader-verified"):
            continue
        for part in ("audited", "verified") if page.status == "reader-verified" else ("audited",):
            rel = page.get(f"reader_{part}_report")
            if not re.fullmatch(r"notes/audits/[\w.-]+\.md", rel) or not (wiki.root / rel).is_file():
                continue  # lint names a missing report
            try:
                text = TextFile(wiki.root / rel).text
            except WikiError as err:
                out.append(f"{page.rel}: its report {rel} cannot be read: {err}")
                continue
            if (re.findall(r"(?m)^- Fingerprint: *(\w+) *$", text) or [""])[-1] != page.fingerprint():
                out.append(f"{page.rel} says {page.status}, but its text is not the one that {rel} checked: check it "
                           "again, or set its status back to draft")
            elif part == "audited" and wiki.other_sources(page, text):
                out.append(f"{page.rel} says {page.status}, but {', '.join(wiki.other_sources(page, text))} changed since "
                           f"{rel}, or is not named there: audit the page again, or set its status back to draft")
    return out


def main(argv: list[str] | None = None) -> int:
    setup_output()
    ap = argparse.ArgumentParser(description="Rebuild banners, index and lists of pages.")
    ap.add_argument("--check", action="store_true", help="write nothing; exit code 1 if something is out of date")
    args = ap.parse_args(argv)
    try:
        wiki = Wiki(Path(__file__).resolve().parent.parent)
        changes = plan(wiki)
    except WikiError as err:
        print(f"STOPPED, nothing written. {err}")
        return 2
    for rel, data in changes.items():
        if not args.check:
            try:
                guard(wiki.root, rel)
            except WikiError as err:
                print(f"STOPPED. {err}")
                return 2
            write_atomic(wiki.root / rel, data)
        print(("out of date: " if args.check else "written: ") + rel)
    if not changes:
        print(f"up to date: {len(wiki.pages)} pages")
    for page in wiki.pages.values():
        if wiki.unmarked(page) and page.hidden_notes():
            print(f"NOTE: {page.rel} was not marked as changed: {page.hidden_notes()}")
    for rel in changes:
        page = wiki.pages.get(rel)
        if page and page.type == "source" and page.get("changed_here_why") == "edited":
            rest = [p.rel for p in wiki.pages.values() if p is not page and page.get("citation_key") in p.many("sources")]
            if rest:
                print(f"NOTE: {rel} was changed; these pages rest on it, and still say what they said: {', '.join(rest)}")
    for note in outdated_checks(wiki):
        print("NOTE: " + note)
    return 1 if args.check and changes else 0


if __name__ == "__main__":
    sys.exit(main())
