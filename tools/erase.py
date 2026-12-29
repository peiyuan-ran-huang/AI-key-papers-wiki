"""Take one page out of the wiki, with the links to it and its rows in the index and the lists.

    python tools/erase.py <page> "<reason>"              dry run: shows the plan and its hash, changes no page
    python tools/erase.py --apply <page> <plan hash>     carries out exactly that plan
    python tools/erase.py --undo <folder in trash/>      puts everything back, if nothing was changed since

Nothing is destroyed. The page, its pictures and the earlier form of every changed file go to trash/, which git
ignores. The dry run stores its plan in trash/plans/. If anything that the plan touches has changed since, --apply
refuses, and a new dry run is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import sys
from pathlib import Path

import rebuild
from wikilib import (COPY_NOTE, Link, Page, TextFile, Wiki, WikiError, drop_list_item, encode, guard, is_outside, links_in,
                     notes_start, resolve, set_field, setup_output, split_page, text_lines, today, write_atomic)

ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
NODE = re.compile(r"\s*([\w-]+)\s*(?:\[|\(|\{)")
EDGE = re.compile(r"\s*([\w-]+)\s*-[-.=]*>\s*(?:\|[^|]*\|\s*)?([\w-]+)\s*$")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def words(head: str) -> str:
    """The introduction of the overview without what the tools add to it: the note on a changed copy, empty lines."""
    return re.sub(r"\n{2,}", "\n\n", head.replace(COPY_NOTE, "")).strip()


class Eraser:
    def __init__(self, root: Path, wanted: str, reason: str, date: str):
        self.root = root
        self.wiki = Wiki(root)
        self.wiki.need_readable()
        self.page = self.find(wanted)
        if not 3 <= len(reason) <= 300 or not reason.isprintable() or re.search(r"[<>\[\]`|]", reason):
            raise WikiError("the reason is one line of 3 to 300 characters, without < > [ ] ` |")
        if not re.fullmatch(r"\d{4}-\d\d-\d\d", date):
            raise WikiError("the plan holds no proper date; make a new dry run")
        self.reason, self.date = reason, date
        self.key = self.page.get("citation_key") if self.page.type == "source" else ""
        self.new: dict[str, bytes] = {}       # path: new content
        self.report: list[str] = []           # shown to the reader
        self.reread: dict[str, list[str]] = {}  # pages to read again, with the reason
        self.intro = ""                       # digest of the overview's introduction, if the plan changes it

    def find(self, wanted: str) -> Page:
        name = wanted.replace("\\", "/")
        while name.startswith("./"):
            name = name[2:]
        hits = [p for rel, p in self.wiki.pages.items() if name in (rel, rel[5:], p.slug, p.slug + ".md")]
        if len(hits) != 1:
            half = unfinished(self.root)
            raise WikiError(f"there is no page {wanted!r}; name it like wiki/sources/src-bert-2018.md" + (
                f". The erasing in {half} was cut off half way; this puts everything back: python tools/erase.py --undo "
                f"{half}" if half else ""))
        if not re.fullmatch(r"\w[\w.-]*", hits[0].slug, re.A):
            raise WikiError(f"the file name {hits[0].slug!r} holds a space or another sign that a command line can misread. "
                            "Rename the file first (letters, digits, . _ -), and run python tools/rebuild.py")
        return hits[0]

    # ------------------------------------------------ one text
    def points_here(self, rel: str, link: Link) -> bool:
        return not is_outside(link.target) and not link.image and resolve(rel, link.target)[0] == self.page.rel

    def edit(self, rel: str, body: str, kind: str) -> str:
        """The text without its links to the page. kind: page type, 'overview' or 'other'."""
        lines = body.split("\n")
        shown = {n: masked for n, _, masked in text_lines(body)[0]}
        notes = notes_start(text_lines(body)[0])
        if notes:  # from there on everything is the reader's own
            return self.edit(rel, "\n".join(lines[:notes - 1]) + "\n", kind) + "\n".join(lines[notes - 1:])
        section, label, skip_from = "", "", None
        out: list[str] = []
        for n, line in enumerate(lines, 1):
            if skip_from is not None:  # the rest of a list item that was taken out
                if n in shown and line.strip() and not ITEM.match(line) and len(line) - len(line.lstrip()) > skip_from:
                    continue
                skip_from = None
            if n not in shown:
                out.append(line)  # code stays as it is
                continue
            head = re.match(r"##\s+(.*?)\s*$", line)
            if head:
                section, label = head.group(1), ""
            elif re.fullmatch(r"\*\*[^*]+\*\*", line.strip()):
                label = line.strip().strip("*")
            links = [k for k in links_in(n, line, shown[n]) if self.points_here(rel, k)]
            if not links:
                out.append(line)
                continue
            item = ITEM.match(line)
            leads = bool(item) and links[0].start == item.end()
            if leads and (section == "Connections" or (section == "Lineage" and label == "Led to")):
                skip_from = len(line) - len(line.lstrip())
                continue
            row = re.match(r"\|(.*)\|\s*$", line)
            if row and kind == "lineage":
                cells = re.split(r"(?<!\\)\|", line)
                spot, first = 0, []
                for i, cell in enumerate(cells):
                    if any(spot <= k.start < spot + len(cell) for k in links):
                        first.append(i)
                    spot += len(cell) + 1
                if first[0] == 1:
                    continue
                if first == [2] and self.key:
                    cells[2] = f" `{self.key}` "
                    out.append("|".join(cells))
                    continue
            for k in reversed(links):
                line = line[:k.start] + k.label + line[k.end:]
            if section == "Lineage" and label == "Grew out of" and self.key and leads:
                line = re.sub(r"(\(`" + re.escape(self.key) + r"`;[^()]*?)(; no page here)?\)", r"\1; no page here)",
                              line, count=1)
            out.append(line)
        text = "\n".join(out)
        if kind == "lineage" and self.key:
            text = re.sub(r"(?ms)^(\s*```mermaid\n)(.*?)(^\s*```)", self.drawing, text)
        return self.tidy(text)

    def drawing(self, hit: re.Match) -> str:
        """The drawing without the arrows that start at the erased work, and without boxes that no arrow touches."""
        lines = [s for s in hit.group(2).split("\n") if not (EDGE.match(s) and EDGE.match(s).group(1) == self.key)]
        touched = {x for s in lines if EDGE.match(s) for x in EDGE.match(s).groups()}
        before = {x for s in hit.group(2).split("\n") if EDGE.match(s) for x in EDGE.match(s).groups()}
        gone = before - touched
        out = []
        for s in lines:
            node, group = NODE.match(s), re.match(r"(\s*class\s+)([\w,-]+)(\s+\w+\s*;?)$", s)
            if node and node.group(1) in gone:
                continue
            if group:
                left = [x for x in group.group(2).split(",") if x not in gone]
                if not left:
                    continue
                s = group.group(1) + ",".join(left) + group.group(3)
            out.append(s)
        return hit.group(1) + "\n".join(out) + hit.group(3)

    @staticmethod
    def tidy(text: str) -> str:
        """No label without its list, no empty Connections section."""
        text = re.sub(r"(?m)^\*\*Led to\*\*\n\n?(?=\n*(?:##? |\*\*|\Z))", "", text)
        return re.sub(r"(?m)^(## Connections\n)\s*(?=^## |\Z)", r"\1\nNo links to other pages.\n\n", text)

    # ------------------------------------------------ all files
    def build(self) -> dict:
        wiki, page = self.wiki, self.page
        pages_after = {rel: p for rel, p in wiki.pages.items() if rel != page.rel}
        for rel, other in pages_after.items():
            changed = self.other_page(other)
            if changed is not None:
                self.new[rel] = encode(changed.file.text, changed.file.newline)
                pages_after[rel] = changed
        # Category and sub-class are read from the index as it stands, before it is written anew.
        wiki.index_rows()
        wiki.pages = pages_after
        overview = wiki.meta("overview.md")
        before = wiki.split_lists("overview.md", overview.text)[0]
        head = self.edit("wiki/overview.md", before, "overview")
        if head != before:
            self.intro = digest(words(head).encode("utf-8"))
            self.reread["wiki/overview.md"] = ["its introduction named the page; read the sentences around it"]
        overview.text = head + overview.text[len(before):]
        wiki.changed_meta["overview.md"] = overview
        note = wiki.cfg["edition"]
        for name, data in (("index", wiki.new_index(note)), ("overview", wiki.new_overview(note))):
            if data != (self.root / f"wiki/{name}.md").read_bytes():
                self.new[f"wiki/{name}.md"] = data
        self.other_files()
        # what goes to the trash
        used_elsewhere = {resolve(p.rel, k.target)[0] for p in pages_after.values() for k in p.links() if k.image}
        mine = sorted({resolve(page.rel, k.target)[0] or "" for k in page.links() if k.image and not is_outside(k.target)})
        moves = [page.rel] + [f for f in mine if f.startswith("wiki/figures/") and f not in used_elsewhere
                              and (self.root / f).is_file()]
        folder = f"trash/{page.slug}-{self.date}"
        base, number = folder, 1
        while (self.root / folder).exists():
            number += 1
            folder = f"{base}-{number}"
        for rel in moves + list(self.new):
            guard(root=self.root, rel=rel)
        guard(self.root, f"{folder}/before/{page.rel}")
        plan = {"page": page.rel, "reason": self.reason, "date": self.date, "folder": folder, "intro": self.intro,
                "moved": {rel: digest((self.root / rel).read_bytes()) for rel in moves},
                "changed": {rel: {"before": digest((self.root / rel).read_bytes()) if (self.root / rel).is_file()
                                  else None, "after": digest(data)} for rel, data in sorted(self.new.items())}}
        plan["hash"] = digest(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode("utf-8"))[:16]
        return plan

    def other_page(self, other: Page) -> Page | None:
        header, why = other.header_lines, "links-removed"
        in_sources = bool(self.key) and self.key in other.many("sources") and other.type != "source"
        if in_sources:
            header = drop_list_item(header, "sources", self.key)
            why = "erased-source"
            self.reread.setdefault(other.rel, []).append("statements taken from the erased page have lost their source")
        if self.page.slug in other.many("compares"):
            header = drop_list_item(header, "compares", self.page.slug)
            why = "erased-source"
            self.reread.setdefault(other.rel, []).append("the page compared the erased page with others")
        body = self.edit(other.rel, other.body, other.type)
        if body == other.body and header == other.header_lines:
            return None
        if other.by_reader:
            header = set_field(header, "last_updated", max(self.date, other.get("last_updated")))
            if why == "erased-source" and other.status != "draft":
                header = [s for s in set_field(header, "status", "draft")
                          if not re.match(r"reader_(audited|verified)_\w+:", s)]
        else:
            order = ["links-removed", "edited", "erased-source"]
            old = other.get("changed_here_why")
            if old != "erased-source" and self.wiki.unmarked(other):
                old = "edited"
            if old in order and order.index(old) > order.index(why):
                why = old
            header = set_field(set_field(header, "changed_here_on", self.date), "changed_here_why", why)
        changed = self.as_page(other, header, body)
        if not other.by_reader:
            changed = self.as_page(other, set_field(header, "changed_here_text", changed.text_code()), body)
        return self.as_page(changed, *split_page(self.wiki.with_banner(changed), other.rel))

    @staticmethod
    def as_page(model: Page, header: list[str], body: str) -> Page:
        file = TextFile(model.file.path)
        file.text = "---\n" + "\n".join(header) + "\n---\n" + body
        return Page(model.rel, file)

    def other_files(self) -> None:
        for rel in ("README.md",):
            if (self.root / rel).is_file():
                file = TextFile(self.root / rel)
                text = self.edit(rel, file.text, "other")
                if text != file.text:
                    self.new[rel] = encode(text, file.newline)
        waiting = self.root / "notes" / "waiting-list.md"
        idents = {re.sub(r"v\d+$", "", self.page.get(x).lower()) for x in ("arxiv_id", "doi", "url")} - {""}
        if waiting.is_file():
            file = TextFile(waiting)
            lines = file.text.split("\n")
            for i, line in enumerate(lines):
                hit = re.match(r"- \[[ x-]\] (\S+) \| ", line)
                if hit and re.sub(r"v\d+$", "", hit.group(1).lower()) in idents:
                    lines[i] = re.sub(r"^- \[[ x-]\]", "- [-]", line) + f"; page erased {self.date}: {self.reason}"
            text = self.edit("notes/waiting-list.md", "\n".join(lines), "other")
            if text != file.text:
                self.new["notes/waiting-list.md"] = encode(text, file.newline)
        log = self.root / "notes" / "log.md"
        file = TextFile(log) if log.is_file() else None
        text = file.text if file else "# Log\n\nWhat was done with the skills, newest last.\n\n"
        text += ("" if text.endswith("\n") else "\n") + f"- {self.date} [erase] {self.page.slug}: {self.reason}\n"
        self.new["notes/log.md"] = encode(text, file.newline if file else "\n")

    def mentions(self) -> list[str]:
        """Places that still name the page in words, by file name, key or identifier. They are for the reader's eye."""
        terms = [t for t in (self.page.slug, self.key, self.page.get("arxiv_id"), self.page.get("doi")) if t]
        find = re.compile("|".join(r"(?<![\w.-])" + re.escape(t) + r"(?![\w-])" for t in terms), re.I)
        out = []
        for path in sorted(self.root.glob("wiki/**/*.md")) + [self.root / "README.md"]:
            rel = path.relative_to(self.root).as_posix()
            if rel == self.page.rel or not path.is_file():
                continue
            text = (self.new[rel].decode("utf-8") if rel in self.new else path.read_bytes().decode("utf-8", "replace"))
            out += [f"{rel}:{n}" for n, line in enumerate(text.replace("\r\n", "\n").split("\n"), 1) if find.search(line)]
        return out


def show(eraser: Eraser, plan: dict) -> None:
    print(f"PLAN to erase {plan['page']}   (dry run: no page was changed)")
    half = unfinished(eraser.root)
    if half:
        print(f"WARNING: the erasing in {half} was cut off half way. Before anything else, put everything back with: "
              f"python tools/erase.py --undo {half}   If that refuses because files were changed since, copy what you "
              "need from there, and move that folder out of trash/: then this warning ends.")
    if eraser.page.notes:
        print("The page holds your own notes under Personal Notes; they go to the trash with it.")
    print(f"Reason: {plan['reason']}\n")
    print(f"Moved to {plan['folder']}/ ({len(plan['moved'])}):")
    for rel in plan["moved"]:
        print(f"  {rel}")
    print(f"\nChanged ({len(plan['changed'])}); the earlier form is kept in {plan['folder']}/before/:")
    for rel in plan["changed"]:
        path = eraser.root / rel
        old = path.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n") if path.is_file() else []
        new = eraser.new[rel].decode("utf-8").replace("\r\n", "\n").split("\n")
        gone, added = [s for s in old if s not in set(new)], [s for s in new if s not in set(old)]
        print(f"  {rel}: {len(gone)} lines out or changed, {len(added)} new or changed")
        if rel not in ("wiki/index.md", "wiki/overview.md"):
            for mark, some in (("-", gone), ("+", added)):
                for s in some[:12]:
                    print(f"      {mark} {s[:150]}{' ...' if len(s) > 150 else ''}")
                if len(some) > 12:
                    print(f"      {mark} ... and {len(some) - 12} more")
    if eraser.reread:
        print("\nTo read again afterwards, by a person or with /audit (the overview only by a person):")
        for rel, why in eraser.reread.items():
            print(f"  {rel}: {'; '.join(why)}")
    left = eraser.mentions()
    if left:
        print(f"\nStill named, not changed ({len(left)} lines with its key, number or file name; for example as a cited "
              "work. Search for its usual name too): "
              + ", ".join(left[:15]) + (" ..." if len(left) > 15 else ""))
    if eraser.wiki.cfg["edition"]:
        print("\nThe index and the overview keep the note that this copy has been changed since it was published.")
    if list(eraser.root.glob("docs/*.xlsx")) and eraser.page.type == "source" and not eraser.page.by_reader:
        print("\nNot changed: the spreadsheet in docs/ keeps its row for the paper.")
    print(f"\nPLAN HASH {plan['hash']}")
    print(f"To carry out exactly this plan: /erase --apply {plan['page']} {plan['hash']}")


def unfinished(root: Path) -> str:
    """The folder of an erasing that was cut off half way, or nothing."""
    for store in sorted((root / "trash").glob("*/plan.json")):
        try:
            plan = json.loads(store.read_text(encoding="utf-8"))
            if plan["state"] == "begun":
                return f"trash/{store.parent.name}"
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return ""


def need_writable(root: Path, some: list[str]) -> None:
    """Stop before the first change if one of the files cannot be written."""
    for rel in some:
        if (root / rel).is_file():
            try:
                with open(root / rel, "r+b"):
                    pass
            except OSError:
                raise WikiError(f"{rel} cannot be written. Close the program that holds it open or take away its write "
                                "protection, then give the same command again") from None


def put_back(root: Path, files: dict[str, bytes | None], folder: str) -> str:
    """Every file as it was; what to say about it. A file that fails does not keep the others from it."""
    failed = []
    for rel, data in files.items():
        path = root / rel
        try:
            path.with_name(path.name + ".part").unlink(missing_ok=True)
            if data is None:
                path.unlink(missing_ok=True)
            elif not path.is_file() or path.read_bytes() != data:
                write_atomic(path, data)
        except OSError:
            failed.append(rel)
    if failed:
        return ("these files could not be put back: " + ", ".join(failed) + ". When they can be written again, this puts "
                f"everything back: python tools/erase.py --undo {folder}")
    return "every file was put back as it was"


def note_state(root: Path, folder: str, plan: dict, state: str) -> None:
    write_atomic(root / folder / "plan.json",
                 (json.dumps({**plan, "state": state}, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def apply(root: Path, wanted: str, given: str) -> int:
    if not re.fullmatch(r"[0-9a-f]{16}", given):
        raise WikiError("the plan hash has 16 characters, 0-9 and a-f; take it from the dry run")
    store = root / "trash" / "plans" / f"{given}.json"
    if not store.is_file():
        raise WikiError("there is no plan with this hash; make a dry run first: erase.py <page> \"<reason>\"")
    try:
        saved = json.loads(store.read_text(encoding="utf-8"))
    except ValueError:
        saved = None
    if not isinstance(saved, dict):
        raise WikiError("the stored plan cannot be read; make a new dry run")
    eraser = Eraser(root, wanted, str(saved.get("reason", "")), str(saved.get("date", "")))
    plan = eraser.build()
    if plan != saved or plan["hash"] != given:
        half = unfinished(root)
        if half:
            raise WikiError(f"the erasing in {half} was cut off half way. This puts everything back: python "
                            f"tools/erase.py --undo {half}   Then make a new dry run; it "
                            "also says what to do if the undo refuses")
        raise WikiError("the wiki or the plan has changed since the dry run, or the plan is for another page; make a "
                        "new dry run")
    folder = root / plan["folder"]
    touched = list(plan["changed"]) + list(plan["moved"])
    need_writable(root, touched)
    was: dict[str, bytes | None] = {}
    for rel in touched:  # first a full copy of everything, then the changes
        was[rel] = (root / rel).read_bytes() if (root / rel).is_file() else None
        if was[rel] is not None:
            write_atomic(folder / "before" / rel, was[rel])
            if (folder / "before" / rel).read_bytes() != was[rel]:
                raise WikiError(f"could not copy {rel} to {plan['folder']}; nothing was changed")
    note_state(root, plan["folder"], plan, "begun")
    try:
        for rel, data in eraser.new.items():
            write_atomic(root / rel, data)
        for rel in plan["moved"]:
            (root / rel).unlink()
        for parent in {(root / rel).parent for rel in plan["moved"]}:
            if parent.parent.name == "figures" and not any(parent.iterdir()):
                parent.rmdir()
        note_state(root, plan["folder"], plan, "done")
    except OSError as err:
        said = put_back(root, was, plan["folder"])
        if said.startswith("every"):
            note_state(root, plan["folder"], plan, "undone")
        print(f"STOPPED. The erasing could not be finished ({err}); {said}")
        return 2
    store.unlink()
    print(f"ERASED {plan['page']}: {len(plan['moved'])} files moved, {len(plan['changed'])} changed.")
    print(f"The page, its pictures and the earlier form of each changed file are in {plan['folder']}/before/. To undo: "
          f"python tools/erase.py --undo {plan['folder']}   Delete that folder yourself when you no longer need it.")
    print("The undo works only as long as none of the changed pages is edited, so decide soon.")
    if eraser.reread:
        print("To be read again, by a person or with /audit (the overview only by a person): " + ", ".join(eraser.reread))
    return 0


def changed_by(root: Path, name: str, rel: str) -> str:
    """The folder of another erasing that left the file as it is now, or took it out; or nothing."""
    now = digest((root / rel).read_bytes()) if (root / rel).is_file() else None
    for store in sorted((root / "trash").glob("*/plan.json")):
        try:
            other = json.loads(store.read_text(encoding="utf-8"))
            hit = other["changed"].get(rel, {}).get("after") == now if now else rel in other["moved"]
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            continue
        if hit and store.parent.name != name[6:]:
            return f"trash/{store.parent.name}"
    return ""


def undo(root: Path, given: str) -> int:
    """Put back everything that an erasing changed, byte for byte, or change nothing at all. The index and the lists in
    the overview are generated: they are not compared, but written anew. notes/log.md gets a line."""
    name = given.replace("\\", "/").strip("/")
    if not re.fullmatch(r"trash/[\w-][\w.-]*", name) or not (root / name / "plan.json").is_file():
        raise WikiError("name the folder of the erasing, for example trash/src-bert-2018-2026-01-05")
    index, overview, log = "wiki/index.md", "wiki/overview.md", "notes/log.md"
    kept = root / name / "before"
    try:
        plan = json.loads((root / name / "plan.json").read_text(encoding="utf-8"))
        moved, changed, page = dict(plan["moved"]), dict(plan["changed"]), str(plan["page"])
        intro, after = plan.get("intro", ""), {rel: codes["after"] for rel, codes in changed.items()}
        old: dict[str, bytes] = {}
        for rel, code in [*moved.items(), *((rel, codes["before"]) for rel, codes in changed.items())]:
            guard(root, rel)
            guard(root, f"{name}/before/{rel}")
            if code:
                old[rel] = (kept / rel).read_bytes()
                if digest(old[rel]) != code:
                    raise WikiError(f"the copy of {rel} in {name}/before/ was changed")
        if page not in moved:
            raise WikiError(f"{name}/plan.json does not name its page")
    except WikiError:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, OSError):
        raise WikiError(f"plan.json or a copy in {name}/ is damaged or missing, so nothing can be put back by script. What "
                        f"is there lies in {name}/before/; you can copy from there yourself") from None

    if (root / log).is_file():
        TextFile(root / log)  # it must be readable, because it gets a line
    wiki = Wiki(root)
    now = {rel: (root / rel).read_bytes() if (root / rel).is_file() else None
           for rel in [*moved, *changed, index, overview, log]}
    # Each file must be as the erasing left it, or as it was before: then an erasing or an undo that was cut off half way
    # is put back too.
    trouble = {rel: "is there again" for rel, code in moved.items()
               if (root / rel).exists() and (now[rel] is None or digest(now[rel]) != code)}
    if plan.get("state") == "undone":
        trouble[page] = "is there again" if (root / page).exists() else "was put back, and is gone again"
        trouble[f"{name}/plan.json"] = "says that this erasing was undone already"
    for rel in changed:
        if rel != log and now[rel] is None:
            trouble[rel] = "is gone"
        elif rel not in (index, overview, log) and now[rel] != old.get(rel) and digest(now[rel]) != after[rel]:
            trouble[rel] = "was changed since"
    back = {rel: old.get(rel) for rel in [*moved, *changed] if rel != log}
    if overview in changed and overview not in trouble and now[overview] != old.get(overview) \
            and digest(now[overview]) != after[overview]:
        file = TextFile(root / overview)
        head = wiki.split_lists("overview.md", file.text)[0]
        first = wiki.split_lists("overview.md", TextFile(kept / overview).text)[0]
        if intro and words(head) != words(first) and digest(words(head).encode("utf-8")) != intro:
            trouble[overview] = "was changed since, above its lists"
        # only if the erasing changed the introduction, which is written by hand, it is put back
        back[overview] = encode((first if intro else head) + file.text[len(head):], file.newline)
    if index in changed and index not in trouble and now[index] != old.get(index) \
            and digest(now[index]) != after[index]:
        # the row of the page holds its place in the lists; the rest of the index is written anew
        file = TextFile(root / index)
        head, lists, own = wiki.split_lists("index.md", file.text)
        rows = wiki.split_lists("index.md", TextFile(kept / index).text)[1].split("\n")
        rows = [s for s in rows if f"]({page[5:]}) |" in s]
        lines = lists.split("\n")
        text = "\n".join([head, *lines[:2], *rows, *lines[2:]] + ([own] if own else []))
        back[index] = encode(text, file.newline)
    for link in Page(page, TextFile(kept / page)).links():  # a page or picture that a later erasing took out
        goal = "" if is_outside(link.target) else resolve(page, link.target)[0] or ""
        if goal and goal not in moved and not (root / goal).exists() and changed_by(root, name, goal):
            trouble[goal] = "is gone"
    if trouble:
        print(f"STOPPED, nothing changed. {name} cannot be undone, because of newer changes:")
        for rel, why in trouble.items():
            other = "" if rel in moved else changed_by(root, name, rel)
            print(f"  {rel} {why}" + (f", by the erasing in {other}: undo that one first" if other else ""))
        print(f"The erased page lies in {name}/before/{page}, the earlier form of each changed file under its own path in "
              f"{name}/before/. You can copy from there yourself.")
        return 2

    need_writable(root, [*now, f"{name}/plan.json"])
    try:
        note_state(root, name, plan, "begun")
        for rel, data in back.items():
            if data is not None:
                write_atomic(root / rel, data)
            elif (root / rel).is_file():
                (root / rel).unlink()
        for rel, data in rebuild.plan(Wiki(root)).items():
            if rel in (index, overview):
                write_atomic(root / rel, data)
        file = TextFile(root / log) if now[log] is not None else None
        text = file.text if file else "# Log\n\n"
        text += ("" if text.endswith("\n") else "\n") + f"- {today()} [erase undone] {Path(page).stem}\n"
        write_atomic(root / log, encode(text, file.newline if file else "\n"))
        note_state(root, name, plan, "undone")
    except (OSError, WikiError) as err:
        said = put_back(root, now, name)
        if said.startswith("every"):
            note_state(root, name, plan, plan.get("state", "done"))
        print(f"STOPPED. The undo could not be finished ({err}); {said}")
        return 2
    print(f"UNDONE: {page} is back, with {len(moved) - 1} pictures and the {len([r for r in changed if r != log])} other "
          "files that the erasing had changed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    setup_output()
    ap = argparse.ArgumentParser(description="Erase one page: dry run first, then --apply with the plan hash.")
    ap.add_argument("--apply", action="store_true", help="carry out the plan with this hash")
    ap.add_argument("--undo", action="store_true", help="put back what an erasing took out; name its folder in trash/")
    ap.add_argument("page", help="for example wiki/sources/src-bert-2018.md; with --undo the folder")
    ap.add_argument("second", nargs="?", metavar="reason-or-hash", help="the reason (dry run) or the plan hash (--apply)")
    args = ap.parse_args(argv)
    if args.undo == (args.second is not None) or args.undo and args.apply:
        ap.error("give a page and a reason; or --apply, a page and a plan hash; or --undo and a folder")
    root = Path(__file__).resolve().parent.parent
    try:
        if args.undo:
            return undo(root, args.page)
        if args.apply:
            return apply(root, args.page, args.second)
        eraser = Eraser(root, args.page, args.second.strip(), today())
        plan = eraser.build()
        show(eraser, plan)
        guard(root, f"trash/plans/{plan['hash']}.json")
        write_atomic(root / "trash" / "plans" / f"{plan['hash']}.json",
                     (json.dumps(plan, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
        return 0
    except WikiError as err:
        print(f"STOPPED, nothing changed. {err}")
        return 2
    except OSError as err:  # what happens after the first change is dealt with above
        print(f"STOPPED. A file cannot be read or written: {err}. Close the program that holds it open, then give the same "
              "command again. A new dry run says if an erasing was cut off")
        return 2


if __name__ == "__main__":
    sys.exit(main())
