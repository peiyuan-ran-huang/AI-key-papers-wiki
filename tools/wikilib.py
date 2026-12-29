"""Shared parts of the wiki's small tools: reading pages, finding links, and the texts that are written by script.

Python 3.9 or newer, standard library only. Nothing here uses the network or starts another program.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import posixpath
import re
import sys
from pathlib import Path
from urllib.parse import unquote

if sys.version_info < (3, 9):
    sys.exit("These tools need Python 3.9 or newer; this is Python %d.%d." % sys.version_info[:2])

README_LINK_TEXT = "About page status"
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
CHANGE_WHY = {
    "links-removed": "links to an erased page were taken out",
    "edited": "its text was edited",
    "erased-source": "a page that it draws on was erased, so some of its statements may have lost their source here; "
                     "its text may have been edited too",
}
COPY_NOTE = ("> **This copy has been changed since it was published.** Pages were added, erased or edited with the "
             "reader's tools. Counts and statements in the text above the list of pages, such as \"all pages have "
             "passed\", describe the edition as it was published; the list itself is up to date.")


class WikiError(Exception):
    """Something the tools refuse to guess about. The message says what to do."""


def setup_output() -> None:
    """Make printing safe on a console that is not UTF-8 (many Windows consoles are not)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def today() -> str:
    return datetime.date.today().isoformat()


# ------------------------------------------------------------------ files
class TextFile:
    """A text file read with its line endings remembered, so that it can be written back with the same ones."""

    def __init__(self, path: Path):
        self.path = path
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raise WikiError(f"{path.name}: starts with a byte order mark; save it as UTF-8 without BOM")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as err:
            raise WikiError(f"{path.name}: is not UTF-8 text (byte {err.start})") from None
        crlf, all_lf = text.count("\r\n"), text.count("\n")
        if text.count("\r") != crlf or crlf not in (0, all_lf):
            raise WikiError(f"{path.name}: has mixed line endings; save it with one kind")
        self.newline = "\r\n" if crlf else "\n"
        self.text = text.replace("\r\n", "\n")


def encode(text: str, newline: str) -> bytes:
    return text.replace("\n", newline).encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    """Write beside the target first, then replace it in one step: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(data)
    os.replace(temp, path)


# ------------------------------------------------------------------ header (the block between the two --- lines)
def _cut_comment(value: str) -> str:
    quote = ""
    i = 0
    while i < len(value):
        c = value[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 1
            elif c == quote:
                quote = ""
        elif c in "\"'" and (i == 0 or value[i - 1] in " ,["):
            quote = c
        elif c == "#" and (i == 0 or value[i - 1] in " \t"):
            return value[:i].rstrip()
        i += 1
    return value.rstrip()


def _scalar(value: str, where: str) -> str:
    value = _scalar_text(value, where)
    if any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise WikiError(f"{where}: a line break or another control character is not allowed")
    return value


def _scalar_text(value: str, where: str) -> str:
    value = value.strip()
    if value.startswith('"'):
        if len(value) < 2 or not value.endswith('"'):
            raise WikiError(f"{where}: a double quote is not closed")
        try:
            return json.loads(value)
        except ValueError:
            raise WikiError(f"{where}: cannot read the text in double quotes; write \\\" for a quote inside it") from None
    if value.startswith("'"):
        if len(value) < 2 or not value.endswith("'") or re.search(r"(?<!')'(?:'')*(?!')", value[1:-1]):
            raise WikiError(f"{where}: cannot read the text in single quotes")
        return value[1:-1].replace("''", "'")
    if value[:1] in tuple("{}&*!|>%@`") or ": " in value or value.endswith(":"):
        raise WikiError(f"{where}: put this value in double quotes")
    return value


def _items(value: str, where: str) -> list[str]:
    inner, out, start, quote, i = value[1:-1], [], 0, "", 0
    while i < len(inner):
        c = inner[i]
        if quote:
            if c == "\\" and quote == '"':
                i += 1
            elif c == quote:
                quote = ""
        elif c in "\"'" and not inner[start:i].strip():
            quote = c
        elif c in "[]{}":
            raise WikiError(f"{where}: a list inside a list is not supported")
        elif c == ",":
            out.append(inner[start:i])
            start = i + 1
        i += 1
    if quote:
        raise WikiError(f"{where}: a quote is not closed")
    if inner[start:].strip():
        out.append(inner[start:])
    return [_scalar(x, where) for x in out if x.strip()]


def split_page(text: str, where: str) -> tuple[list[str], str]:
    """(header lines, body). The body starts directly after the closing --- line."""
    if not text.startswith("---\n"):
        raise WikiError(f"{where}: does not start with a header block (a line ---)")
    end = text.find("\n---\n", 3)
    if end < 0:
        raise WikiError(f"{where}: the header block is not closed by a line ---")
    return text[4:end].split("\n") if end > 3 else [], text[end + 5:]


def read_header(lines: list[str], where: str) -> dict:
    """The header's fields, as text or lists of text. Shapes that the tools do not know are refused, never guessed."""
    data: dict = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        hit = re.match(r"([A-Za-z_][\w-]*):(?:[ \t]+(.*))?$", line)
        if not hit:
            raise WikiError(f"{where}: header line {i} is not 'name: value': {line[:50]!r}")
        key, value = hit.group(1), _cut_comment(hit.group(2) or "").strip()
        spot = f"{where}: header field '{key}'"
        if key in data:
            raise WikiError(f"{spot} stands twice")
        if value.startswith("["):
            if not value.endswith("]"):
                raise WikiError(f"{spot}: write the list on one line, [a, b]")
            data[key] = _items(value, spot)
        elif value:
            data[key] = _scalar(value, spot)
        else:
            items = []
            while i < len(lines) and re.match(r"\s*- ", lines[i]):
                items.append(_scalar(_cut_comment(lines[i].strip()[2:]), spot))
                i += 1
            if not items:
                raise WikiError(f"{spot} is empty; give it a value or leave the line out")
            data[key] = items
    return data


def set_field(lines: list[str], key: str, value: str) -> list[str]:
    """Header lines with one field set (replaced where it stands, else added at the end)."""
    out, done = [], False
    for line in lines:
        if re.match(re.escape(key) + r":(\s|$)", line):
            out.append(f"{key}: {value}")
            done = True
        else:
            out.append(line)
    return out if done else out + [f"{key}: {value}"]


def drop_list_item(lines: list[str], key: str, item: str) -> list[str]:
    """Header lines with one entry taken out of a list field; everything else on the line stays as it is."""
    out = []
    in_key = False
    for line in lines:
        if re.match(re.escape(key) + r":", line):
            in_key = True
            hit = re.match(r"([\w-]+:\s*)(\[[^\]]*\])(.*)$", line)
            if hit:
                left = [x.strip() for x in hit.group(2)[1:-1].split(",")
                        if x.strip() and x.strip().strip("\"'") != item]
                line = f"{hit.group(1)}[{', '.join(left)}]{hit.group(3)}"
        elif in_key and re.match(r"\s*- ", line):
            if _cut_comment(line.strip()[2:]).strip().strip("\"'") == item:
                continue
        elif not line.startswith((" ", "\t")):
            in_key = False
        out.append(line)
    return out


# ------------------------------------------------------------------ body: what is code, what is a link
FENCE = re.compile(r"^[\s>]*(?:[-*+]\s+|\d+[.)]\s+)*(`{3,}|~{3,})(.*)$")


def text_lines(body: str) -> tuple[list[tuple[int, str, str]], int]:
    """([(line number, line, line with code spans and comments blanked)], line of an unclosed fence or 0).
    Lines inside code fences are left out."""
    out, fence, opened, comment = [], "", 0, False
    for number, line in enumerate(body.split("\n"), 1):
        hit = FENCE.match(line)
        if fence:
            if hit and hit.group(1)[0] == fence[0] and len(hit.group(1)) >= len(fence) and not hit.group(2).strip():
                fence = ""
            continue
        if hit and not comment and not (hit.group(1)[0] == "`" and "`" in hit.group(2)):
            fence, opened = hit.group(1), number
            continue
        masked, comment = _mask(line, comment)
        out.append((number, line, masked))
    return out, opened if fence else 0


STATUS_LINE = re.compile(r"([>\s]*)[\s*_#+-]*Status[\s*_]*:[\s*_]*(?:`[\w-]+`|(?:draft|audit-passed|cross-verified|canonical|"
                         r"archived|reader-audited|reader-verified)\b)", re.I)
BANNER = re.compile(r">\s*$|> \*\*(?:Status: `|Changed in this copy on )")  # the lines that the tools write


SPECIAL = re.compile(r"[\\`<]")


NOTES = re.compile(r"\s{0,3}#{1,6}\s.*\bpersonal\s+notes?\b", re.I)


NEARLY = re.compile(r"[\W\d_]*(?:my\s+)?personal[\s_-]*notes?\b.{0,30}$", re.I)  # meant as that heading


OWN = re.compile(r"\b(my|own|private|personal)\b.*\b(notes?|remarks?|comments?|thoughts)\b|"
                 r"\b(notes?|remarks?|comments?|thoughts)\b.*\b(my|own|private|personal|mine)\b", re.I)


LEAD = re.compile(r"[\W\d_]*(?:(?:my|own|private|personal)\s+(?:[\w-]+\s+)?(?:notes?|remarks?|comments?|thoughts)|private|"
                  r"notes?\s+to\s+(?:my)?self)\s*(?:[*_]*:.*|[\W_]*)$", re.I)  # alone in its line, or before a colon


def nearly_notes(line: str) -> bool:
    """The line looks like the beginning of the reader's own notes, but is not the heading that protects them."""
    line = re.sub(r"<[^<>]{0,200}>", " ", line)
    head = re.match(r"[\s>*+-]*(?:#{1,6}(.*)|\[!\w+\][+-]?(.*)|(\*\*[^*]+\*\*|__[^_]+__)\W*$)", line)
    return bool(NEARLY.match(line) or LEAD.match(line) or re.match(r"[\s>*_#-]*personal notes?[*_]*\s*(:|[*_]+)", line, re.I)
                or head and OWN.search(next(x for x in head.groups() if x is not None)))


def notes_start(lines: list[tuple[int, str, str]]) -> int:
    """Line number of the heading Personal Notes, in any spelling, or 0. Everything from it to the end of the page
    belongs to the reader."""
    return next((n for n, line, _ in lines if NOTES.match(line)), 0)


def _mask(line: str, comment: bool) -> tuple[str, bool]:
    chars, i = list(line), 0
    while i < len(line):
        if comment:
            end = line.find("-->", i)
            stop = len(line) if end < 0 else end + 3
            chars[i:stop] = " " * (stop - i)
            comment = end < 0
            i = stop
        elif line[i] == "\\" and i + 1 < len(line):
            i += 2
        elif line.startswith("<!--", i):
            comment = True
        elif line[i] == "`":
            run = len(line[i:]) - len(line[i:].lstrip("`"))
            close = re.search(r"(?<!`)`{%d}(?!`)" % run, line[i + run:])
            if close:
                stop = i + run + close.end()
                chars[i:stop] = "\x00" * (stop - i)
                i = stop
            else:
                i += run
        else:  # go on to the next character that can matter
            step = SPECIAL.search(line, i + 1)
            i = step.start() if step else len(line)
    return "".join(chars), comment


LINK = re.compile(r"(?<!\\)(!?)\[((?:\\.|[^\[\]\\]|\[(?:\\.|[^\[\]\\])*\])*)\]"
                  r"\(\s*(<[^<>]*>|(?:\\.|[^\s()\\]|\((?:\\.|[^\s()\\])*\))*)(\s+(?:\"[^\"]*\"|'[^']*'))?\s*\)")
REFERENCE = re.compile(r"^[\s>]*\[[^\]]+\]:\s*(\S+)")


class Link:
    __slots__ = ("line", "start", "end", "image", "label", "target")

    def __init__(self, line: int, start: int, end: int, image: bool, label: str, target: str):
        self.line, self.start, self.end, self.image, self.label, self.target = line, start, end, image, label, target


def links_in(number: int, line: str, masked: str) -> list[Link]:
    """The links of one line. A label may hold code spans; a link inside a code span is none."""
    out = []
    for hit in LINK.finditer(masked):
        target = line[hit.start(3):hit.end(3)].strip("<>")
        if "\x00" in masked[hit.start(3):hit.end(3)]:
            continue
        # f[i](x) in a formula is not a link: a target has a dot, a slash or a # in it
        if not re.search(r"[./#:]", target):
            continue
        out.append(Link(number, hit.start(), hit.end(), bool(hit.group(1)), line[hit.start(2):hit.end(2)], target))
        for inner in LINK.finditer(masked, hit.start(2), hit.end(2)):  # an image inside a link
            out.append(Link(number, inner.start(), inner.end(), bool(inner.group(1)),
                            line[inner.start(2):inner.end(2)], line[inner.start(3):inner.end(3)].strip("<>")))
    return out


def is_outside(target: str) -> bool:
    """A web address or another scheme, not a file of this folder."""
    return bool(re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", target)) or target.startswith("//")


def resolve(source_rel: str, target: str) -> tuple[str | None, str]:
    """(path from the root, anchor) of a relative link; the path is None if it leaves the folder."""
    path, _, anchor = target.partition("#")
    path = unquote(path.partition("?")[0])
    if not path:
        return source_rel, anchor
    if path.startswith("/") or "\\" in path:
        return None, anchor
    full = posixpath.normpath(posixpath.join(posixpath.dirname(source_rel), path))
    return (None if full == ".." or full.startswith("../") else full), anchor


def slugify(heading: str) -> str:
    """The anchor that GitHub gives a heading."""
    heading = re.sub(r"!?\[([^\[\]]*)\]\([^()]*\)", r"\1", heading.strip()[:1000])
    return re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


def anchors(body: str) -> set[str]:
    out: set[str] = set()
    for _, line, _ in text_lines(body)[0]:
        hit = re.match(r"#{1,6}\s+(\S.*)$", line.rstrip())
        if hit:
            base = slugify(hit.group(1).rstrip("#").rstrip())
            name, n = base, 0
            while name in out:
                n += 1
                name = f"{base}-{n}"
            out.add(name)
        out.update(re.findall(r"<a\s+(?:id|name)=\"([^\"]+)\"", line))
    return out


def md_text(s: str) -> str:
    """Plain text made safe inside a Markdown link, table cell or heading."""
    return re.sub(r"([\\`*_\[\]<>|$~#!])", r"\\\1", s)


def md_plain(s: str) -> str:
    return re.sub(r"\\([\\`*_\[\]<>|$~#!])", r"\1", s)


# ------------------------------------------------------------------ the wiki
def guard(root: Path, rel: str) -> None:
    """A path that a tool writes to is a plain file inside this folder, reached through no link."""
    path = root
    for part in rel.split("/"):
        if part in ("", ".", ".."):
            raise WikiError(f"unsafe path {rel!r}")
        path = path / part
        if path.is_symlink():
            raise WikiError(f"{rel} is a link to another place; replace it by a plain file first")
    if path.resolve() != root.resolve() / rel:
        raise WikiError(f"{rel} is reached through a link to another place")


class Page:
    def __init__(self, rel: str, file: TextFile):
        self.rel, self.file = rel, file
        self.slug = posixpath.basename(rel)[:-3]
        self.header_lines, self.body = split_page(file.text, rel)
        self.header = read_header(self.header_lines, rel)
        self.offset = len(self.header_lines) + 2  # body line n is file line n + offset
        self._lines: list[tuple[int, str, str]] | None = None
        self._links: list[Link] | None = None

    def get(self, key: str) -> str:
        value = self.header.get(key, "")
        return value if isinstance(value, str) else ""

    def many(self, key: str) -> list[str]:
        value = self.header.get(key, [])
        return value if isinstance(value, list) else [value]

    @property
    def type(self) -> str:
        return self.get("type")

    @property
    def status(self) -> str:
        return self.get("status")

    def edition_hash(self) -> str:
        """SHA-256 of the page as the published edition had it: line ends as LF, one at the end, without fields that a check here added
        and without Personal Notes."""
        head = [s for s in self.header_lines if not re.match(r"reader_(audited|verified)_\w+:", s)]
        body = "\n".join(line for _, line in self.shown_body()).rstrip("\n") + "\n"
        return hashlib.sha256(("---\n" + "\n".join(head) + "\n---\n" + body).encode("utf-8")).hexdigest()

    def text_code(self) -> str:
        """A short code for the header and the text, without Personal Notes and what the tools of this copy write. It
        stands in changed_here_text, so that a later change of a marked page is noticed."""
        head = [s for s in self.header_lines if not re.match(r"(reader_(audited|verified)|changed_here)_\w+:", s)]
        lines = [line for _, line in self.shown_body()]
        banner = []
        while lines and (not lines[0].strip() or BANNER.match(lines[0])):
            banner.append(lines.pop(0))
        if self.status != "draft":  # there the tools write the whole banner
            head += [s for s in banner if s.startswith("> **Status: `")]
        return hashlib.sha256("\n".join(head + lines).rstrip("\n").encode("utf-8")).hexdigest()[:16]

    def hidden_notes(self) -> str:
        """Why the tools may take the reader's own notes for a part of the page, or nothing."""
        opened = text_lines(self.body)[1]
        if opened:
            return f"the code block that begins in line {opened + self.offset} is never closed"
        for n, line in self.shown_body():
            if nearly_notes(line):
                return (f"line {n + self.offset} looks like the heading of your own notes, but is none; write it as "
                        "## Personal Notes, or reword the line if it belongs to the text")
        return ""

    @property
    def by_reader(self) -> bool:
        return "made_with" in self.header

    def lines(self) -> list[tuple[int, str, str]]:
        """The lines outside code fences and outside Personal Notes, which no tool reads, checks or changes."""
        if self._lines is None:
            lines = text_lines(self.body)[0]
            self.notes = notes_start(lines)
            self._lines = [x for x in lines if not self.notes or x[0] <= self.notes]
        return self._lines

    def status_lines(self) -> list[tuple[int, str]]:
        """(body line number, line without its status lead) of each line that states a status. Only the banner at the top
        may do so. Lines in code blocks and under Personal Notes are left out."""
        out = []
        for n, line, _ in self.lines():
            m = STATUS_LINE.match(line)
            if m:
                end = m.end()
                bold = re.match(r"[>\s#+-]*\*\*(?:(?!\*\*).)*\*\*", line)
                if bold and bold.end() > end:  # what stands in bold beside the status belongs to it
                    end = bold.end()
                out.append((n, m.group(1) + line[end:].lstrip(" *_.,;:")))
        return out

    def links(self) -> list[Link]:
        if self._links is None:
            self._links = [k for n, line, masked in self.lines() for k in links_in(n, line, masked)]
        return self._links

    def sections(self) -> list[tuple[str, int, int]]:
        """(heading, first line after it, line after its end) of each level-2 section, by body line number."""
        heads = [(m.group(1).strip(), n) for n, line, _ in self.lines() for m in [re.match(r"##\s+(.*)$", line)] if m]
        total = self.body.count("\n") + 2
        return [(name, n + 1, heads[i + 1][1] if i + 1 < len(heads) else total) for i, (name, n) in enumerate(heads)]

    def shown_body(self) -> list[tuple[int, str]]:
        """All lines of the body, code too, without what stands under Personal Notes."""
        self.lines()
        return [(n, line) for n, line in enumerate(self.body.split("\n"), 1) if not self.notes or n < self.notes]

    def fingerprint(self) -> str:
        """A short code for the text that a check has read. It changes when a word changes, but not when a link is
        added or taken out: the banner, Connections, 'Led to', Wiki Log and links inside the wiki do not count.
        Addresses on the web do."""
        parts = [f"{k}={self.header.get(k)}" for k in ("title", "citation_key", "arxiv_id", "doi", "url", "pmid",
                                                       "year", "venue", "author", "key_innovation", "lineage",
                                                       "category", "architecture_family", "paradigm", "made_by",
                                                       "sources", "compares")]
        section, label, top = "", "", True
        outside = {n for n, _, _ in self.lines()}  # a heading in a code block is none
        for n, line in self.shown_body():
            text = line.strip()
            top = top and (not text or bool(BANNER.match(text)))
            head = re.match(r"##\s+(.*?)\s*$", line) if n in outside else None
            if head:
                section, label = head.group(1), ""
            elif n in outside and re.fullmatch(r"\*\*[^*]+\*\*", text):
                label = text.strip("*")
            if top or not text or section in ("Connections", "Wiki Log", "Personal Notes") or \
                    (section == "Lineage" and label == "Led to"):
                continue
            parts.append(LINK.sub(lambda m: m.group(1) + m.group(2) + (
                f" <{m.group(3)}>" if m.group(1) or is_outside(m.group(3).strip("<>")) else ""), text).replace("; no page here)", ")"))
        return hashlib.sha256(" ".join(" ".join(parts).split()).encode("utf-8")).hexdigest()[:16]

    def section(self, name: str) -> tuple[int, int] | None:
        for head, first, stop in self.sections():
            if head == name:
                return first, stop
        return None


class Wiki:
    def __init__(self, root: Path):
        self.root = root
        settings = root / "tools" / "wiki.json"
        if not settings.is_file():
            raise WikiError("tools/wiki.json is missing; run the tool from a complete copy of the wiki")
        try:
            self.cfg = json.loads(settings.read_text(encoding="utf-8"))
            missing = [k for k in ("edition", "folders", "statuses", "categories", "link_types", "texts", "makers")
                       if k not in self.cfg]
        except (ValueError, TypeError) as err:
            raise WikiError(f"tools/wiki.json cannot be read: {err}") from None
        if missing:
            raise WikiError("tools/wiki.json does not hold: " + ", ".join(missing))
        self.pages: dict[str, Page] = {}
        self.unreadable: list[tuple[str, str]] = []
        for folder in self.cfg["folders"].values():
            base = root / "wiki" / folder
            for path in sorted(base.rglob("*.md")) if base.is_dir() else []:
                rel = path.relative_to(root).as_posix()
                try:
                    if not path.is_file():
                        raise WikiError(f"{path.name}: is a folder, not a page")
                    self.pages[rel] = Page(rel, TextFile(path))
                except WikiError as err:
                    self.unreadable.append((rel, str(err)))
        self.edition: dict[str, str] | None = None  # the published pages, with the SHA-256 of each
        self.edition_fault = ""
        if self.cfg["edition"]:
            try:
                self.edition = dict(json.loads((root / "tools" / "edition.json").read_text(encoding="utf-8"))["pages"])
            except (OSError, ValueError, KeyError, TypeError):
                self.edition_fault = ("tools/edition.json cannot be read; bring it back with: git checkout -- "
                                      "tools/edition.json (or copy the file from a fresh download)")
        self._rows: dict[str, tuple[str, str, str]] | None = None
        self.changed_meta: dict[str, TextFile] = {}

    def meta(self, name: str) -> TextFile:
        if name in self.changed_meta:
            return self.changed_meta[name]
        path = self.root / "wiki" / name
        if not path.is_file():
            raise WikiError(f"wiki/{name} is missing; bring it back with: git checkout -- wiki/{name}"
                            " (or copy the file from a fresh download)")
        return TextFile(path)

    def split_lists(self, name: str, text: str) -> tuple[str, str, str]:
        """index.md or overview.md in three parts: what stands above the lists and is written by hand; the lists, which
        the tools write; and the reader's Personal Notes below them. Joined with line ends they are the text again. This
        is the only place that draws these lines."""
        lines, title = text.split("\n"), f"## {self.cfg['texts']['list_title']}"
        start = next((i for i, s in enumerate(lines) if (s.startswith("| Page | Title |") if name == "index.md" else
                                                         s == title)), None)
        if start is None:
            what = "table's heading row" if name == "index.md" else f"heading '{title}'"
            raise WikiError(f"wiki/{name}: the {what} is missing. Put your own words in this file aside, bring the file "
                            f"back with: git checkout -- wiki/{name} (or copy it from a fresh download), and add them again")
        first = next((i for i in range(start, len(lines)) if NOTES.match(lines[i])), len(lines))
        return "\n".join(lines[:start]), "\n".join(lines[start:first]), "\n".join(lines[first:])

    def need_readable(self) -> None:
        if self.unreadable:
            raise WikiError("repair these pages first:\n  " + "\n  ".join(m for _, m in self.unreadable))

    def unmarked(self, page: Page) -> bool:
        """A page of the published edition that was changed here and does not say so."""
        if self.edition is None or page.by_reader or page.rel not in self.edition:
            return False
        if "changed_here_on" in page.header:  # marked before, and changed again since
            return page.get("changed_here_text") != page.text_code()
        return page.edition_hash() != self.edition[page.rel]

    def source_lines(self, page: Page) -> list[str]:
        """For the audit report of a page that rests on source pages: each of these with its fingerprint."""
        keys = set(page.many("sources")) if page.type != "source" else set()
        return [f"- Source: {p.slug} {p.fingerprint()}" for p in self.pages.values()
                if p.type == "source" and p.get("citation_key") in keys]

    def other_sources(self, page: Page, report: str) -> list[str]:
        """The source pages whose text is not the one that the audit report names."""
        named = dict(re.findall(r"(?m)^- Source: *(\S.*?) +(\w+) *$", report))
        now = dict(re.match(r"- Source: (.+) (\w+)$", s).groups() for s in self.source_lines(page))
        return [slug for slug, code in now.items() if named.get(slug) != code]

    # -------------- category and sub-class
    def index_rows(self) -> dict[str, tuple[str, str, str]]:
        """Category, sub-class and second sub-class of each source page, as the present index says. The published
        pages do not hold their sub-class themselves, so the index is read before it is written anew."""
        if self._rows is None:
            self._rows = {}
            for line in self.split_lists("index.md", self.meta("index.md").text)[1].split("\n"):
                hit = re.match(r"\| \[[^\]]+\]\(([^)]+)\) \| ", line)
                if not hit:
                    continue
                cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
                if len(cells) != 7:
                    raise WikiError(f"wiki/index.md: the row of {hit.group(1)} does not have 7 cells. Take out what was "
                                    "added, and keep the row")
                sub = re.match(r"([\w-]*)(?: \(also ([\w-]+)\))?$", cells[3])
                if not sub:
                    raise WikiError(f"wiki/index.md: cannot read the sub-class {cells[3]!r}")
                self._rows["wiki/" + hit.group(1)] = (cells[2], sub.group(1), sub.group(2) or "")
        return self._rows

    def filing(self, page: Page) -> tuple[str, str, str]:
        if page.by_reader or "subcategory" in page.header or not self.cfg["edition"]:
            return page.get("category"), page.get("subcategory"), page.get("subcategory_also")
        row = self.index_rows().get(page.rel)
        if row is None or not row[0]:
            raise WikiError(f"{page.rel}: wiki/index.md has no row for this page. If it was made here, its header needs "
                            "made_with: reader-skills. If it is a page of the published edition, its row must come back. Copy "
                            "words of your own in wiki/index.md elsewhere first; then: git checkout -- wiki/index.md (or copy "
                            "the file from a fresh download), add your words again, and run python tools/rebuild.py")
        return row

    def ordered(self) -> list[Page]:
        """Pages in reader order: source pages by category, sub-class, year and title; then the others by title."""
        cats = self.cfg["categories"]
        types = list(self.cfg["folders"])

        def key(page: Page) -> tuple:
            kind = types.index(page.type) if page.type in types else 9
            title = page.get("title").casefold()
            if page.type != "source":
                return kind, 0, 0, 0, title, page.rel
            cat, sub, _ = self.filing(page)
            if cat not in cats:
                raise WikiError(f"{page.rel}: category {cat!r} is not in tools/wiki.json")
            subs = list(cats[cat].get("subclasses", {}))
            if sub and sub not in subs:
                raise WikiError(f"{page.rel}: sub-class {sub!r} is not one of category {cat!r}")
            place = subs.index(sub) if sub else (len(subs) if subs else 0)
            return kind, list(cats).index(cat), place, int(page.get("year")) if re.fullmatch(r"[0-9]{4}", page.get("year")) else 0, title, page.rel
        return sorted(self.pages.values(), key=key)

    # -------------- texts written by script
    def changed_copy(self) -> bool:
        return self.cfg["edition"] and any(p.by_reader or "changed_here_on" in p.header for p in self.pages.values())

    def _with_copy_note(self, head: str, force: bool) -> str:
        """The part above the generated list, with the note that this copy was changed. Once there, it stays."""
        if COPY_NOTE in head or not (force or self.changed_copy()):
            return head
        lines = head.split("\n")
        at = 0
        while at < len(lines) and lines[at].startswith(">"):
            at += 1
        return "\n".join(lines[:at] + ["", COPY_NOTE] + lines[at:])

    def _filed_note(self) -> str:
        texts = self.cfg["texts"]
        late = [f"[{md_text(p.get('title'))}]({p.rel[5:]}) (`{p.get('category')}`)" for p in self.ordered()
                if p.type == "source" and p.get("category") != self.filing(p)[0]]
        return texts["filed"] + (" " + texts["refiled"].format(n=len(late), pages="; ".join(late)) if late else "")

    def new_index(self, force_note: bool = False) -> bytes:
        file = self.meta("index.md")
        above, lists, own = self.split_lists("index.md", file.text)
        head = above.split("\n")
        for i, line in enumerate(head):
            if line.startswith(self.cfg["texts"]["filed"]):
                if not re.fullmatch(self._filed_form(), line):
                    raise WikiError(self._not_ours("wiki/index.md", i + 1, True))
                head[i] = self._filed_note()
        rows = []
        for page in self.ordered():
            source = page.type == "source"
            cat, sub, also = self.filing(page) if source else ("", "", "")
            rows.append(f"| [{page.slug}]({page.rel[5:]}) | {md_text(page.get('title'))} | {cat} | "
                        f"{sub + (f' (also {also})' if also else '')} | {page.get('year') if source else ''} | "
                        f"{page.type} | {page.status} |")
        made = "\n".join(lists.split("\n")[:2] + rows) + "\n"
        self._nothing_lost("wiki/index.md", above, lists, made)
        return encode(self._with_copy_note("\n".join(head), force_note) + "\n" + made + (own and "\n" + own), file.newline)

    def new_overview(self, force_note: bool = False) -> bytes:
        file = self.meta("overview.md")
        above, lists, own = self.split_lists("overview.md", file.text)
        made = self._page_lists()
        self._nothing_lost("wiki/overview.md", above, lists, made)
        return encode(self._with_copy_note(above, force_note) + "\n" + made + (own and "\n" + own), file.newline)

    @staticmethod
    def _not_ours(rel: str, n: int, keep: bool) -> str:
        return (f"{rel}: line {n} is one that the tools write anew, but it is not as a tool writes it. Move words of yours "
                "to the end of the file under ## Personal Notes. Then "
                + ("put the line back as it was, without them. Do not delete it: it may be the only place that holds what "
                   "it says" if keep else "delete the line") + ", and give the command again")

    def _filed_form(self) -> str:
        """The form of the sentence on category and sub-class, with or without its list of pages."""
        texts, link = self.cfg["texts"], self._link_form()
        again = re.escape(texts["refiled"]).replace(re.escape("{n}"), r"\d+").replace(
            re.escape("{pages}"), rf"{link}\(`[\w-]*`\)(?:; {link}\(`[\w-]*`\))*")
        return re.escape(texts["filed"]) + f"(?: {again})?"

    def _link_form(self) -> str:
        folders = "|".join(map(re.escape, self.cfg["folders"].values()))
        return rf"\[(?:(?!\]\().)*\]\((?:{folders})/[^()]*\.md\) "

    def _nothing_lost(self, rel: str, above: str, lists: str, made: str) -> None:
        """Stop if the old lists hold a line that no tool wrote: it would be lost."""
        texts, cats, kept = self.cfg["texts"], self.cfg["categories"], set(made.split("\n"))
        kept |= {f"### {v}" for v in texts.values()} | {texts["list_intro"].format(readme="../README.md"),
                                                        texts["reading_path_intro"], "##### No sub-class given"}
        kept |= {f"#### {info['label']} (`{cat}`)" for cat, info in cats.items()}
        subs = [(sub, what) for info in cats.values() for sub, what in info.get("subclasses", {}).items()]
        kept |= {f"##### {what['label']} (`{sub}`)" for sub, what in subs}
        status = "(?:" + "|".join(map(re.escape, self.cfg["statuses"]["edition"] + self.cfg["statuses"]["reader"])) + ")"
        link = self._link_form()
        item = link + r"\((?:\d*, )?" + status + r"\)"
        count = rf"\d+ pages?: \d+ {status}(?:, \d+ {status})*\."
        holds = "|".join(re.escape(what["holds"][0].upper() + what["holds"][1:]) for _, what in subs)
        known = re.compile("|".join((
            rf"(?:- |\d+\. ){item}", count, rf"(?:{holds})\.(?: {count})?",
            re.escape(texts["also"]) + rf" {item}(?:; {item})*", self._filed_form(),
            r"\| " + link + r"\|(?:(?:\\.|[^|\\])*\|){5} " + status + r" \|")))
        for n, line in enumerate(lists.split("\n"), above.count("\n") + 2):
            if line.strip() and line not in kept and not known.fullmatch(line):
                raise WikiError(self._not_ours(rel, n, line.startswith("| [")))

    def _page_lists(self) -> str:
        texts, cats, pages = self.cfg["texts"], self.cfg["categories"], self.ordered()
        order = list(dict.fromkeys(self.cfg["statuses"]["edition"] + self.cfg["statuses"]["reader"]))

        def item(page: Page, year: bool = True) -> str:
            return (f"[{md_text(page.get('title'))}]({page.rel[5:]}) "
                    f"({page.get('year') + ', ' if year else ''}{page.status})")

        def counts(some: list[Page]) -> str:
            parts = [f"{n} {s}" for s in order for n in [sum(p.status == s for p in some)] if n]
            return f"{len(some)} {'page' if len(some) == 1 else 'pages'}: " + ", ".join(parts) + "."

        out = [f"## {texts['list_title']}", "", texts["list_intro"].format(readme="../README.md"), "",
               f"### {texts['by_topic']}", "", self._filed_note() if self.cfg["edition"] else "", ""]
        if not self.cfg["edition"]:
            del out[-2 if any(p.type == "source" for p in pages) else -4:]
        for cat, info in cats.items():
            some = [p for p in pages if p.type == "source" and self.filing(p)[0] == cat]
            if not some:
                continue
            out += [f"#### {info['label']} (`{cat}`)", "", counts(some), ""]
            if "subclasses" not in info:
                out += [f"- {item(p)}" for p in some] + [""]
                continue
            for sub, what in info["subclasses"].items():
                here = [p for p in some if self.filing(p)[1] == sub]
                also = [p for p in some if self.filing(p)[2] == sub]
                if not here and not also:
                    continue
                out += [f"##### {what['label']} (`{sub}`)", "", f"{what['holds'][0].upper()}{what['holds'][1:]}."
                        + (" " + counts(here) if here else ""), ""]
                out += [f"- {item(p)}" for p in here] + ([""] if here else [])
                if also:
                    out += [texts["also"] + " " + "; ".join(item(p) for p in also), ""]
            rest = [p for p in some if not self.filing(p)[1]]
            if rest:
                out += ["##### No sub-class given", ""] + [f"- {item(p)}" for p in rest] + [""]
        by_slug = {p.slug: p for p in pages}
        path = [(d["category"], [s for s in d["pages"] if s in by_slug]) for d in self.cfg["reading_path"]]
        if any(slugs for _, slugs in path):
            out += [f"### {texts['reading_path']}", "", texts["reading_path_intro"], ""]
            for cat, slugs in path:
                if slugs:
                    out += [f"#### {cats[cat]['label']} (`{cat}`)", ""]
                    out += [f"{n}. {item(by_slug[s])}" for n, s in enumerate(slugs, 1)] + [""]
        for kind, head in (("concept", "concepts"), ("comparison", "comparisons"), ("lineage", "lineages"),
                           ("glossary", "glossary")):
            some = [p for p in pages if p.type == kind]
            if some:
                out += [f"### {texts[head]}", ""] + [f"- {item(p, False)}" for p in some] + [""]
        return "\n".join(out).rstrip("\n") + "\n"

    # -------------- banner
    def change_note(self, page: Page) -> str:
        on, why = page.get("changed_here_on"), page.get("changed_here_why")
        if not on:
            return ""
        reason = CHANGE_WHY.get(why)
        if reason is None:
            raise WikiError(f"{page.rel}: changed_here_why must be one of {', '.join(CHANGE_WHY)}")
        if page.status == "draft":
            return (f"> **Changed in this copy on {on}**: {reason}. It was set back to `draft` here: the checks that "
                    "the page details name do not hold for this text.")
        return (f"> **Changed in this copy on {on}**: {reason}. The status above describes the page before that change; "
                "the changed text has not passed the checks of the published edition.")

    def reader_banner(self, page: Page) -> str:
        """The banner of a page made with the skills. Every sentence in it follows from a field of the header."""
        status = page.status
        end = f"[{README_LINK_TEXT}](../../README.md#page-status)"
        health = self.cfg["health_sentence"] + " " if page.get("category") == "health-bio" or \
            page.get("health_notice") == "yes" else ""
        made = ("An AI model wrote this page with the reader's skills; it is not a page of the published edition. "
                if self.cfg["edition"] else "An AI model wrote this page with the wiki's skills. ")
        if status == "draft":
            return (f"> **Status: `draft` (has not passed any check).** {health}{made}It may contain errors: check "
                    f"anything you rely on against the original source. {end}")
        if status not in ("reader-audited", "reader-verified"):
            raise WikiError(f"{page.rel}: a page made with the skills cannot have the status {status!r}")
        audit = (f"It passed the short audit of these skills on {page.get('reader_audited_on')}, recorded as done by "
                 f"{page.get('reader_audited_by')}. ")
        limits = ("This is less than the published edition's checks ask for. " if self.cfg["edition"] else "")
        if status == "reader-audited":
            return (f"> **Status: `reader-audited` (checked once by AI; not reviewed by a human expert).** {health}{made}"
                    f"{audit}Its numbers, identifiers and attributions have not had their separate check. {limits}{end}")
        how = {"other-company": "a model of another company than the writer's",
               "fresh-session": "a fresh session of the same company's model, not another company's",
               }.get(page.get("reader_verified_how"))
        if how is None:
            raise WikiError(f"{page.rel}: reader_verified_how must be other-company or fresh-session")
        return (f"> **Status: `reader-verified` (checked by AI; not reviewed by a human expert).** {health}{made}{audit}"
                f"Its numbers, identifiers and attributions were checked on {page.get('reader_verified_on')} by {how}, "
                f"recorded as {page.get('reader_verified_by')}. {limits}{end}")

    def banner_span(self, page: Page) -> tuple[int, int] | None:
        """(first, after last) list position of the banner in the body. A line below it that the tools did not write is
        text of the page."""
        lines = page.body.split("\n")
        i = 0
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i == len(lines) or not lines[i].startswith("> **Status: `"):
            return None
        j = i
        while j < len(lines) and BANNER.match(lines[j]):
            j += 1
        return i, j

    def with_banner(self, page: Page) -> str:
        """The page's text with the banner that its header asks for. The banner of an unchanged published page is left
        as it is: it holds sentences that no header field tells."""
        note = self.change_note(page)
        lines = page.body.split("\n")
        span = self.banner_span(page)
        if page.by_reader or (note and page.status == "draft"):
            if page.by_reader:
                block = [self.reader_banner(page)]
            else:
                block = [f"> **Status: `draft` (set back in this copy).** AI models wrote this page. It may contain "
                         "errors: check anything you rely on against the original source. "
                         f"[{README_LINK_TEXT}](../../README.md#page-status)"]
        elif span:
            block = [s for s in lines[span[0]:span[1]] if s.startswith("> **Status: `")]
        else:
            return page.file.text
        if note and not page.by_reader:
            block += [">", note]
        if span:
            lines[span[0]:span[1]] = block
        else:
            lines = block + [""] + lines
        return "---\n" + "\n".join(page.header_lines) + "\n---\n" + "\n".join(lines)
