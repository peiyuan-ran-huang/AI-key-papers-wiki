"""Check the wiki's structure and consistency. Reads only; changes nothing.

    python tools/lint.py            all checks; exit code 1 if there is an error, 2 if the tool itself had to stop
    python tools/lint.py --list     what each check looks for

A clean result says that the form is right. It does not say that a page is true: that is the work of /audit and
/cross-verify.
"""
from __future__ import annotations

import argparse
import datetime
import posixpath
import re
import sys
from pathlib import Path

from wikilib import (CHANGE_WHY, DATE, LINK, REFERENCE, Page, TextFile, Wiki, WikiError, anchors, is_outside,
                     links_in, nearly_notes, resolve, setup_output, split_page, text_lines)

CHECKS = {
    "file": "each page is UTF-8 text with one kind of line ending and a header block that can be read",
    "field": "each page has the header fields that its type needs",
    "value": "fields with a closed list, dates and years hold an allowed value",
    "identifier": "a source page has an arXiv number, a DOI or a web address, in the right form",
    "place": "a page lies in the folder of its type, under a file name of the right form",
    "title": "the first line after the banner is the page's one title",
    "sections": "a source page has its sections, each once and in order; every page has Connections",
    "empty": "no required section is empty",
    "banner": "the banner under the header says the same as the header",
    "label": "a page made here never looks like a page of the published edition, and names its checks",
    "link": "a relative link leads to a file of this wiki",
    "anchor": "a link to a heading leads to a heading that exists",
    "figure": "an embedded picture exists here; none is loaded from the web",
    "caption": "a figure names its source within 12 lines below it",
    "unused-figure": "no picture lies in wiki/figures without a page that shows it",
    "connection": "each line in Connections is one link with a type of the closed list and a sentence",
    "twice": "Connections links to a page once only",
    "lineage": "the header field lineage and the links marked builds-on agree",
    "cycle": "no work descends from itself",
    "sources": "the keys in sources belong to pages of this wiki, and a checked page rests on checked pages",
    "compares": "a comparison page compares pages that exist",
    "same-paper": "no two source pages have the same key, arXiv number or DOI",
    "tree": "the table of a lineage page draws the descents that the source pages hold",
    "index": "wiki/index.md has one right row for each page",
    "overview": "the lists in wiki/overview.md are up to date",
    "leftover": "no template mark, TODO or [[wikilink]] is left in a page",
    "fence": "every code or formula block that is opened is closed",
    "active": "no script, frame or other active HTML stands in a page",
    "stray": "only pages and pictures lie in wiki/ (no PDF, no data file)",
    "waiting": "the waiting list can be read, names each paper once, and none that has a page",
}
ARXIV = re.compile(r"(\d{4}\.\d{4,5}|[a-z-]+(\.[A-Z]{2})?/\d{7})(v\d+)?")
DOI = re.compile(r"10\.\d{4,9}/\S+")
PASSED = {"cross-verified", "canonical", "reader-verified"}
EDITION_FIELDS = ("audited_on", "audited_by", "audit_scope", "cross_model_verified_by", "cross_model_verified_on",
                  "human_reviewed_by", "human_reviewed_on")
CONNECTION = re.compile(r"- (?:\[(?:\\.|[^\]\\])+\]\(([^)]+)\)|([\w.-]+)) \(([\w-]+)\) \S.*")
MAKER = re.compile(r"([a-z][a-z0-9-]*)\((?!.*\b(?:human|expert|person|verified|reviewed|by)\b)([A-Za-z0-9][\w. -]{0,40})\)", re.I)
HIDDEN = re.compile(r"<!--")


def result_number(text: str) -> bool:
    """Does a line hold a number that looks like a result, not a year or the version in a name (Llama 3.1)?"""
    for hit in re.finditer(r"(?<![\w.-])\d[\d,]*(?:\.\d+)?(\s*(?:%|percent\b|points?\b|times\b|fold\b))?", text):
        number = hit.group(0)
        if hit.group(1) or (re.search(r"[.,]\d|\d{3}", number) and not re.fullmatch(r"(19|20)\d\d,?", number)
                            and not re.search(r"[A-Z][\w-]*\s$", text[:hit.start()])):
            return True
    return False


class Lint:
    def __init__(self, root: Path):
        self.wiki = Wiki(root)
        self.found: list[tuple[str, str, int, str]] = []
        self.keys: dict[str, list[Page]] = {}
        for page in self.wiki.pages.values():
            if page.type == "source" and page.get("citation_key"):
                self.keys.setdefault(page.get("citation_key"), []).append(page)
        self.anchor_cache: dict[str, set[str]] = {}

    def say(self, check: str, rel: str, line: int, message: str) -> None:
        self.found.append((check, rel, line, message))

    # ---------------- header
    def header(self, page: Page) -> None:
        cfg, rel = self.wiki.cfg, page.rel

        def bad(check: str, message: str) -> None:
            self.say(check, rel, 1, message)

        need = ["title", "type", "tags", "created", "last_updated", "status", "sources"]
        need += {"source": ["citation_key", "year", "category", "architecture_family", "paradigm", "key_innovation",
                            "lineage"], "comparison": ["compares"], "lineage": ["root_family"]}.get(page.type, [])
        lists = {"tags", "sources", "lineage", "compares"}
        for name in need:
            if name not in page.header:
                bad("field", f"the field '{name}' is missing")
            elif name in lists and not isinstance(page.header[name], list):
                bad("value", f"'{name}' must be a list, [a, b]")
            elif name not in lists and not page.get(name):
                bad("value", f"'{name}' must be a single value")

        def one_of(name: str, allowed) -> None:
            if page.get(name) and page.get(name) not in allowed:
                bad("value", f"{name}: {page.get(name)!r} is not one of {', '.join(allowed)}")

        one_of("type", cfg["folders"])
        reader_page = page.by_reader or not cfg["edition"]
        for name in ("architecture_family", "paradigm"):
            one_of(name, cfg[name])
        one_of("root_family", cfg["architecture_family"])
        one_of("category", cfg["categories"])
        subs = cfg["categories"].get(page.get("category"), {}).get("subclasses", {})
        for name in ("subcategory", "subcategory_also"):
            if page.get(name) and page.get(name) not in subs:
                bad("value", f"{name}: {page.get(name)!r} is not a sub-class of {page.get('category')!r}")
        one_of("changed_here_why", CHANGE_WHY)
        one_of("reader_verified_how", ("other-company", "fresh-session"))
        one_of("made_with", ("reader-skills",))
        for name in page.header:
            if name in ("created", "last_updated") or name.endswith("_on"):
                try:
                    if not DATE.fullmatch(page.get(name)):
                        raise ValueError
                    datetime.date.fromisoformat(page.get(name))
                except ValueError:
                    bad("value", f"{name}: {page.header[name]!r} is not a date YYYY-MM-DD")
        if DATE.fullmatch(page.get("created")) and DATE.fullmatch(page.get("last_updated")) and \
                page.get("created") > page.get("last_updated"):
            bad("value", "last_updated is earlier than created")
        if page.type == "source":
            if page.get("year") and not re.fullmatch(r"(19|20)\d\d", page.get("year")):
                bad("value", f"year: {page.get('year')!r}")
            if page.get("citation_key") and not re.fullmatch(r"[a-z0-9]+", page.get("citation_key")):
                bad("value", "citation_key: small letters and digits only")
            found = [n for n in ("arxiv_id", "doi", "url") if page.get(n)]
            if not found:
                bad("identifier", "needs one of arxiv_id, doi, url")
            if page.get("arxiv_id") and not ARXIV.fullmatch(page.get("arxiv_id")):
                bad("identifier", f"arxiv_id {page.get('arxiv_id')!r} does not look like an arXiv number")
            if page.get("doi") and not DOI.fullmatch(page.get("doi")):
                bad("identifier", f"doi {page.get('doi')!r} must begin with 10. and hold no https://doi.org/")
            if page.get("url") and not re.fullmatch(r"https?://\S+", page.get("url")):
                bad("identifier", f"url {page.get('url')!r}")
        # place
        folder = cfg["folders"].get(page.type)
        if folder and posixpath.dirname(rel) != f"wiki/{folder}":
            bad("place", f"a {page.type} page belongs into wiki/{folder}/")
        form = r"src-[a-z0-9]+(?:[-.][a-z0-9]+)*-(19|20)\d\d" if page.type == "source" else r"[a-z0-9]+(?:-[a-z0-9]+)*"
        if folder and not re.fullmatch(form, page.slug):
            bad("place", "file name: small letters, digits and hyphens"
                + (", src-<name>-<year>.md" if page.type == "source" else ""))
        # label
        status = page.status
        if reader_page:
            if not page.by_reader:
                bad("label", "the field made_with is missing: in this wiki every page is made with the skills")
            elif status and status not in cfg["statuses"]["reader"]:
                bad("label", f"status {status!r} belongs to the published edition; a page made here has one of "
                    + ", ".join(cfg["statuses"]["reader"]))
            for name in EDITION_FIELDS:
                if name in page.header:
                    bad("label", f"{name} is a field of the published edition's checks")
            if page.by_reader and not MAKER.fullmatch(page.get("made_by")):
                bad("label", "made_by must name the model that wrote the page, for example claude(model name)")
        elif status and status not in cfg["statuses"]["edition"]:
            bad("label", f"status {status!r} is for pages made here, which have the field made_with")
        elif self.wiki.edition is not None and rel not in self.wiki.edition:
            bad("label", "this is not a page of the published edition, so it was made here: its header needs made_with "
                "and made_by, and its status begins as draft")
        elif self.wiki.unmarked(page) and page.hidden_notes():
            bad("label", f"the page has been changed here. If that is only your own notes, no mark is needed: {page.hidden_notes()}")
        elif self.wiki.unmarked(page) and "changed_here_on" in page.header:
            bad("label", "the page has been changed again since it was marked; python tools/rebuild.py brings the mark up to date")
        elif self.wiki.unmarked(page):
            bad("label", "the page has been changed here, but does not say so: python tools/rebuild.py adds the mark; or "
                "bring the published page back with: git checkout -- " + rel + " (or copy the file from a fresh "
                "download); copy your own notes on it elsewhere first, because this takes them out")
        need_audit = page.by_reader and status in ("reader-audited", "reader-verified")
        for part, wanted in (("audited", need_audit), ("verified", page.by_reader and status == "reader-verified")):
            names = [f"reader_{part}_{x}" for x in ("on", "by", "report")] + (
                ["reader_verified_how"] if part == "verified" else [])
            some = wanted or (not page.by_reader and any(n in page.header for n in names))
            for name in names if some else []:
                if not page.get(name):
                    bad("label", f"{name} is missing" + (f" (status {status})" if wanted else ""))
            if page.get(f"reader_{part}_by") and not MAKER.fullmatch(page.get(f"reader_{part}_by")):
                bad("label", f"reader_{part}_by must name the model, for example claude(model name)")
            report = page.get(f"reader_{part}_report")
            if report and not (re.fullmatch(r"notes/audits/[\w.-]+\.md", report)
                               and (self.wiki.root / report).is_file()):
                bad("label", f"the report {report} does not exist in notes/audits/")
            elif report:
                try:
                    text = TextFile(self.wiki.root / report).text
                except WikiError as err:
                    bad("label", f"{report} cannot be read: {err}")
                    continue
                for fault in self.report_faults(page, part, text):
                    bad("label", f"{report}: {fault}")
                for slug in self.wiki.other_sources(page, text) if part == "audited" else []:
                    bad("label", f"{report}: it does not show that the page was compared with the present text of {slug} "
                                 f"(line '- Source: {slug} ...'): audit the page again or set it back to draft")
        known = {f"reader_{x}" for x in ("audited_on", "audited_by", "audited_report", "verified_on", "verified_by",
                                         "verified_how", "verified_report")}
        for name in page.header:
            if name.startswith("reader_") and name not in known:
                bad("label", f"{name} is no field of these checks")
        if page.by_reader and status == "draft" and any(n.startswith(("reader_audited", "reader_verified"))
                                                        for n in page.header):
            bad("label", "a draft names a check that it has passed; take the reader_ fields out")
        writer, checker = MAKER.fullmatch(page.get("made_by")), MAKER.fullmatch(page.get("reader_verified_by"))
        makers = {name: maker for maker, names in cfg["makers"].items() for name in [maker, *names]}
        for name in ("made_by", "reader_audited_by", "reader_verified_by"):
            hit = MAKER.fullmatch(page.get(name))
            if hit and hit.group(1).lower() not in makers:
                bad("label", f"{name}: {hit.group(1)!r} is no maker or program listed under 'makers' in tools/wiki.json")
        if writer and checker and page.get("reader_verified_how") == "other-company" \
                and makers.get(writer.group(1).lower()) == makers.get(checker.group(1).lower()):
            bad("label", "reader_verified_how says other-company, but writer and checker have the same maker")
        if bool(page.get("changed_here_on")) != bool(page.get("changed_here_why")):
            bad("label", "changed_here_on and changed_here_why belong together")

    @staticmethod
    def report_faults(page: Page, part: str, text: str) -> list[str]:
        """What is wrong with a report that shall show a passed check of this page. The last verdict and the last
        fingerprint count, because a report grows when repairs are checked again."""
        out = []
        head = {"audited": "Audit", "verified": "Cross-check"}[part]
        if text.split("\n")[0].strip() != f"# {head} of {page.slug}":
            out.append(f"its first line must be '# {head} of {page.slug}'")
        if (re.findall(r"(?m)^- Verdict: *(.*?) *$", text) or [""])[-1] != "passed":
            out.append("its last line '- Verdict: ...' does not say passed")
        if (re.findall(r"(?m)^- Fingerprint: *(\w+) *$", text) or [""])[-1] != page.fingerprint():
            out.append(f"its last line '- Fingerprint: ...' is not that of the page's present text, {page.fingerprint()}: "
                       "check the page again or set it back to draft")
        return out

    # ---------------- body
    def body(self, page: Page) -> None:
        cfg, rel, off = self.wiki.cfg, page.rel, page.offset
        lines, unclosed = page.lines(), text_lines(page.body)[1]
        if unclosed:
            self.say("fence", rel, unclosed + off, "this block is never closed")
        raw = page.body.split("\n")
        # banner
        span = self.wiki.banner_span(page)
        if span is None:
            self.say("banner", rel, off + 1, "no status banner; run python tools/rebuild.py")
            start = 0
        else:
            start = span[1]
            named = re.match(r"> \*\*Status: `([\w-]+)`", raw[span[0]])
            if not named or named.group(1) != page.status:
                self.say("banner", rel, off + span[0] + 1, f"does not name the status {page.status!r}")
            else:
                try:
                    if self.wiki.with_banner(page) != page.file.text:
                        self.say("banner", rel, off + span[0] + 1, "is out of date; run python tools/rebuild.py")
                except WikiError as err:
                    self.say("banner", rel, off + span[0] + 1, str(err))
        for n, s, _ in lines:
            named = re.match(r"[>\s*_]*Status[\s*_]*:[\s*_]*`([\w-]+)`", s) if span is None or n > span[1] else None
            if named and (page.by_reader or named.group(1) != page.status):
                self.say("banner", rel, off + n, "a second status line; only the banner at the top names the status")
        # title
        rest = [(n, s) for n, s, _ in lines if n > start and s.strip()]
        titles = [n for n, s in rest if s.startswith("# ")]
        if not rest or not rest[0][1].startswith("# ") or len(titles) != 1:
            self.say("title", rel, off + (rest[0][0] if rest else 1), "one line '# Title' must follow the banner")
        # sections
        sections = page.sections()
        names = [s[0] for s in sections]
        if page.type == "source":
            wanted = cfg["source_sections"]
            for name in wanted:
                if name not in names:
                    self.say("sections", rel, 1, f"the section '{name}' is missing")
            for name in sorted(set(names)):
                if names.count(name) > 1:
                    self.say("sections", rel, 1, f"the section '{name}' stands twice")
                if name not in wanted + cfg["optional_sections"]:
                    self.say("sections", rel, 1, f"'{name}' is not a section of a source page")
            here = [n for n in names if n in wanted]
            if sorted(set(here), key=wanted.index) != list(dict.fromkeys(here)):
                self.say("sections", rel, 1, "the sections stand in another order than the template's")
        else:
            wanted = ["Connections"]
            if "Connections" not in names:
                self.say("sections", rel, 1, "the section 'Connections' is missing")
        for name, first, stop in sections:
            if name in wanted and not any(s.strip() for s in raw[first - 1:stop - 1]):
                self.say("empty", rel, off + first - 1, f"the section '{name}' is empty")
        if page.by_reader and "Wiki Log" in names:
            self.say("sections", rel, 1, "a page made here has no Wiki Log; notes/log.md holds what was done")
        # marks that should be gone, active HTML
        log = page.section("Wiki Log") or (0, 0)  # an old working log may name such marks
        for n, line, masked in lines:
            hit = None if log[0] <= n < log[1] else re.search(r"\[\[[^\]\s]|\{\{|\b(TODO|TBD|FIXME)\b", masked)
            if hit:
                self.say("leftover", rel, off + n, f"left over: {hit.group(0)}")
            if any(masked[m.start()] == " " for m in HIDDEN.finditer(line)):
                self.say("leftover", rel, off + n, "a hidden comment <!-- -->: readers do not see it")
            if n == page.notes and not re.fullmatch(r"## Personal Notes\s*", line):
                self.say("sections", rel, off + n, "the tools take this heading for your own notes, and read nothing below "
                                                   "it; write ## Personal Notes, or another heading if it is none")
            if (not page.notes or n < page.notes) and nearly_notes(line):
                self.say("sections", rel, off + n, "make this a heading, ## Personal Notes, or the tools will read what "
                                                   "stands below it")
            hit = re.search(r"<\s*(script|iframe|object|embed|form|input|button|style|link|meta|base|img|picture|source|video|"
                            r"audio|track|svg|math|template)\b|"
                            r"(\]\(\s*<?|\b(href|src|action)\s*=\s*[\"']?)\s*(javascript|data|vbscript|file):|"
                            r"<[^<>]{0,500}\son\w+\s*=", masked, re.I)
            if hit:
                self.say("active", rel, off + n, f"not allowed in a page: {hit.group(0).strip()}")
        self.links(page, lines, raw)

    def links(self, page: Page, lines, raw: list[str]) -> None:
        rel, off, root = page.rel, page.offset, self.wiki.root
        self.check_links(rel, off, page.links(), lines)
        for link in page.links():
            if link.image and not is_outside(link.target):
                near = "\n".join(raw[link.line - 1:link.line + 12])
                if not re.search(r"\bSources?\b[^.\n]{0,3}:|\*Source", near):
                    self.say("caption", rel, off + link.line, "no line 'Source: author (year), title, Fig. n' below it")
        if page.by_reader:
            self.uncovered(page, lines)
        # Connections
        span = page.section("Connections")
        if not span:
            return
        source, types = page.type == "source", self.wiki.cfg["link_types"]
        seen: dict[str, int] = {}
        builds: set[str] = set()
        for n, line, _ in lines:
            if not span[0] <= n < span[1] or not line.startswith("- "):
                continue
            hit = CONNECTION.match(line)
            if not hit:
                self.say("connection", rel, off + n, "write it as: - [page](path.md) (type) Name: one sentence")
                continue
            target, kind = hit.group(1), hit.group(3)
            goal = resolve(rel, target)[0] if target else None
            other = self.wiki.pages.get(goal or "")
            if source:
                allowed = types["paper_to_paper"] if other is not None and other.type == "source" else \
                    types["paper_to_other"] if other is not None else types["paper_to_paper"] + types["paper_to_other"]
            else:
                allowed = types["other_page"]
            if kind not in allowed:
                self.say("connection", rel, off + n, f"the type '{kind}' is not one of {', '.join(allowed)}")
            name = goal or hit.group(2)
            if name in seen:
                self.say("twice", rel, off + n, f"{name} is linked in line {seen[name]} already")
            seen.setdefault(name, off + n)
            if kind == "builds-on" and other is not None:
                builds.add(other.get("citation_key"))
        if source:
            # a published page stays as it was when the reader adds the page of one of its parents
            with_page = {k for k in page.many("lineage") if k in self.keys
                         and (page.by_reader or not self.keys[k][0].by_reader)}
            for key in sorted(with_page - builds):
                self.say("lineage", rel, 1, f"{key} stands in the header, but no link in Connections is marked builds-on")
            for key in sorted(builds - set(page.many("lineage"))):
                self.say("lineage", rel, 1, f"a link is marked builds-on, but {key} is not in the header's lineage")

    def uncovered(self, page: Page, lines) -> None:
        """Connections and the list 'Led to' may change after a check, so on pages made here they hold links only."""
        section, label, last = "", "", 0
        for n, line, masked in lines:
            if n > last + 1 and section == "Connections":
                self.say("connection", page.rel, page.offset + last + 1, "no code block here: no check covers it")
            last = n
            head = re.match(r"##\s+(.*?)\s*$", line)
            if head:
                section, label = head.group(1), ""
                continue
            if section != "Connections" and re.fullmatch(r"\*\*[^*]+\*\*", line.strip()):
                label = line.strip().strip("*")
                continue
            if not line.strip() or not (section == "Connections" or (section == "Lineage" and label == "Led to")):
                continue
            if result_number(LINK.sub("", masked)):
                self.say("connection", page.rel, page.offset + n, "no result numbers here: they belong under Results, "
                                                                  "where a check covers them")
            elif not re.match((r"- " if section == "Connections" else r"- \[|- `") + r"|\s+[^\s*+-]", line) and line.strip() != "No links to other pages.":
                self.say("connection", page.rel, page.offset + n, "only links, one in each line that begins with '- ', stand here; "
                                                                  "other text belongs into a section that a check covers")

    def check_links(self, rel: str, off: int, links, lines) -> None:
        root = self.wiki.root
        for n, line, masked in lines:
            if REFERENCE.match(masked):
                self.say("link", rel, off + n, "write links inline, [words](address), so that the tools can follow them; "
                                               "the text of a footnote belongs into the text")
            elif re.search(r"(?<!\\)\]\(", LINK.sub("", masked)):
                self.say("link", rel, off + n, "the tools cannot read a link here; write it on one line as [words](address), "
                                               "without square brackets in the words")
        for link in links:
            where = off + link.line
            if is_outside(link.target):
                if link.image:
                    self.say("figure", rel, where, "a picture must be a file of this wiki, not loaded from the web")
                elif not re.match(r"https?://|mailto:|(javascript|data|vbscript|file):", link.target, re.I):
                    self.say("link", rel, where, f"{link.target[:60]}: only http, https and mailto addresses are allowed")
                continue
            goal, anchor = resolve(rel, link.target)
            what = "figure" if link.image else "link"
            if goal is None:
                self.say(what, rel, where, f"{link.target} leaves this folder")
            elif not (root / goal).exists() or not self._same_case(goal):
                self.say(what, rel, where, f"{link.target} does not exist (check capital letters too)")
            elif anchor and goal.endswith(".md"):
                if goal not in self.anchor_cache:
                    text = TextFile(root / goal).text
                    self.anchor_cache[goal] = anchors(split_page(text, goal)[1] if text.startswith("---\n") else text)
                if anchor not in self.anchor_cache[goal]:
                    self.say("anchor", rel, where, f"{goal} has no heading #{anchor}")

    def _same_case(self, goal: str) -> bool:
        """Windows and macOS find README.md under readme.md too; GitHub and Linux do not."""
        here = self.wiki.root
        for part in goal.split("/"):
            if part not in self.listing(here):
                return False
            here = here / part
        return True

    def listing(self, folder: Path) -> set[str]:
        cache = self.__dict__.setdefault("_listing", {})
        if folder not in cache:
            cache[folder] = {p.name for p in folder.iterdir()} if folder.is_dir() else set()
        return cache[folder]

    # ---------------- the whole wiki
    def whole(self) -> None:
        wiki, pages = self.wiki, self.wiki.pages
        for name, get in (("citation_key", lambda p: p.get("citation_key")),
                          ("arxiv_id", lambda p: re.sub(r"v\d+$", "", p.get("arxiv_id"))),
                          ("doi", lambda p: p.get("doi").lower())):
            first: dict[str, str] = {}
            for page in pages.values():
                value = get(page) if page.type == "source" else ""
                if value and value in first:
                    self.say("same-paper", page.rel, 1, f"{name} {value} is that of {first[value]} too")
                elif value:
                    first[value] = page.rel
        for page in pages.values():
            for key in page.many("sources"):
                if key not in self.keys:
                    self.say("sources", page.rel, 1, f"no source page has the key {key}")
                elif page.type != "source" and page.status in PASSED | {"reader-audited"} and \
                        self.keys[key][0].status not in PASSED:
                    self.say("sources", page.rel, 1, f"the page has passed its check, but its source {key} is only "
                                                     f"{self.keys[key][0].status}")
                elif page.by_reader and page.type != "source" and page.status != "draft" and \
                        self.keys[key][0].get("changed_here_why") not in ("", "links-removed") and not (
                            self.keys[key][0].get("reader_audited_report") and
                            self.keys[key][0].get("reader_verified_report")):  # label tests that these reports fit
                    self.say("sources", page.rel, 1, f"the page has passed its check, but its source {key} was edited in "
                                                     "this copy: run /audit and /cross-verify on the source, or set the "
                                                     "page back to draft")
            if page.type == "source" and page.get("citation_key") not in page.many("sources"):
                self.say("sources", page.rel, 1, "a source page names its own key in sources")
            slugs = {p.slug for p in pages.values()}
            for slug in page.many("compares"):
                if slug not in slugs:
                    self.say("compares", page.rel, 1, f"there is no page {slug}")
        self.cycles()
        for page in pages.values():
            if page.type == "lineage":
                self.tree(page)
        used = {resolve(p.rel, k.target)[0] for p in pages.values() for k in p.links() if not is_outside(k.target)}
        for path in sorted((wiki.root / "wiki").rglob("*")):
            rel = path.relative_to(wiki.root).as_posix()
            if not path.is_file() or rel in pages or rel in ("wiki/index.md", "wiki/overview.md") or \
                    rel in dict(wiki.unreadable):
                continue
            if rel.startswith("wiki/figures/") and path.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
                if rel not in used:
                    self.say("unused-figure", rel, 0, "no page shows it")
            else:
                self.say("stray", rel, 0, "does not belong into wiki/; keep papers in papers/ and notes in notes/")
        for name in ("index", "overview"):
            try:
                file = wiki.meta(f"{name}.md")
                if not wiki.unreadable:
                    data = wiki.new_index() if name == "index" else wiki.new_overview()
                    if data != file.path.read_bytes():
                        self.say(name, f"wiki/{name}.md", 0, "is out of date; run python tools/rebuild.py")
                above, lists, _ = wiki.split_lists(f"{name}.md", file.text)  # links in the reader's notes are the reader's
                lines, _ = text_lines(above + "\n" + lists)
                page_links = [k for n, s, m in lines for k in links_in(n, s, m)]
                self.check_links(f"wiki/{name}.md", 0, page_links, lines)
            except WikiError as err:
                self.say(name, f"wiki/{name}.md", 0, str(err))
        self.waiting()

    def cycles(self) -> None:
        state: dict[str, int] = {}
        for start in sorted(self.keys):
            stack = [(start, iter(self._parents(start)))] if start not in state else []
            state.setdefault(start, 1)
            while stack:
                key, todo = stack[-1]
                parent = next(todo, None)
                if parent is None:
                    state[key] = 2
                    stack.pop()
                elif state.get(parent) == 1:
                    loop = [k for k, _ in stack]
                    self.say("cycle", self.keys[key][0].rel, 1,
                             "descends from itself: " + " from ".join(loop[loop.index(parent):] + [parent]))
                elif parent not in state:
                    state[parent] = 1
                    stack.append((parent, iter(self._parents(parent))))

    def _parents(self, key: str) -> list[str]:
        return [k for k in self.keys[key][0].many("lineage") if k in self.keys]

    def tree(self, page: Page) -> None:
        want = {(p.rel, key) for k in page.many("sources") if k in self.keys for p in [self.keys[k][0]]
                for key in p.many("lineage")}
        have, inside = set(), False
        for n, line, _ in page.lines():
            if re.match(r"\|\s*From\s*\|\s*To\s*\|\s*Kind\s*\|", line):
                inside = True
                continue
            if inside and not line.startswith("|"):
                inside = False
            if not inside or re.match(r"\|[\s:|-]+\|$", line):
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            ends = [re.search(r"\]\(([^)]+)\)", c) for c in cells[:2]]
            tail = resolve(page.rel, ends[0].group(1))[0] if ends and ends[0] else None
            key = None
            if len(cells) > 1:
                goal = self.wiki.pages.get(resolve(page.rel, ends[1].group(1))[0] or "") if ends[1] else None
                bare = re.fullmatch(r"`([a-z0-9]+)`.*", cells[1])
                key = goal.get("citation_key") if goal else bare.group(1) if bare else None
            if (tail, key) in want:
                have.add((tail, key))
            else:
                self.say("tree", page.rel, page.offset + n, "no source page named in sources holds this descent")
        for tail, key in sorted(want - have):
            self.say("tree", page.rel, 1, f"the table lacks the descent of {posixpath.basename(tail)[:-3]} from {key}")

    def waiting(self) -> None:
        path = self.wiki.root / "notes" / "waiting-list.md"
        if not path.is_file():
            return
        rel, first = "notes/waiting-list.md", {}
        known = {}
        for page in self.wiki.pages.values():
            for name in ("arxiv_id", "doi", "url"):
                if page.type == "source" and page.get(name):
                    known[re.sub(r"v\d+$", "", page.get(name).lower())] = page.rel
        try:
            text = TextFile(path).text
        except WikiError as err:
            return self.say("waiting", rel, 0, str(err))
        for n, line, _ in text_lines(text)[0]:
            if not line.startswith("- "):
                continue
            hit = re.match(r"- \[([ x-])\] (\S+) \| (.+?) \| (.+)$", line)
            if not hit:
                self.say("waiting", rel, n, "write it as: - [ ] <arXiv number, DOI or address> | <title> | <notes>")
                continue
            ident = re.sub(r"v\d+$", "", hit.group(2).lower())
            if ident in first:
                self.say("waiting", rel, n, f"stands in line {first[ident]} already")
            first.setdefault(ident, n)
            if hit.group(1) == " " and ident in known:
                self.say("waiting", rel, n, f"has a page already ({known[ident]}); mark it [x]")

    def run(self) -> list[tuple[str, str, int, str]]:
        if self.wiki.edition_fault:
            self.say("label", "tools/edition.json", 0, self.wiki.edition_fault)
        for rel, message in self.wiki.unreadable:
            self.say("file", rel, 1, message)
        for page in self.wiki.pages.values():
            self.header(page)
            self.body(page)
        self.whole()
        return self.found


def main(argv: list[str] | None = None) -> int:
    setup_output()
    ap = argparse.ArgumentParser(description="Check the wiki's structure. Changes nothing.")
    ap.add_argument("--list", action="store_true", help="say what each check looks for, and stop")
    args = ap.parse_args(argv)
    if args.list:
        for name, what in CHECKS.items():
            print(f"{name:14} {what}")
        return 0
    try:
        lint = Lint(Path(__file__).resolve().parent.parent)
        found = lint.run()
    except WikiError as err:
        print(f"STOPPED. {err}")
        return 2
    for check, rel, line, message in found:
        print(f"{check:14} {rel}{':' + str(line) if line else ''}  {message}")
    print(f"{len(lint.wiki.pages) + len(lint.wiki.unreadable)} pages, {len(CHECKS)} checks: "
          + (f"{len(found)} errors" if found else "no errors"))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
