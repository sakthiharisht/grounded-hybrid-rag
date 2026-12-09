"""Load Markdown, HTML and JSON documents together with their access and version metadata.

A document without a valid tenant, roles or status is rejected here, so nothing
unlabelled can reach the index.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from grounded_rag.models import DocumentMeta

SUFFIXES = frozenset({".md", ".markdown", ".html", ".htm", ".json"})
_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_META_FIELDS = ("doc_id", "tenant_id", "effective_date", "status", "source_uri", "title")


class IngestionError(ValueError):
    """A source document is malformed or lacks required metadata."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys instead of silently keeping the last one."""


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    keys = [loader.construct_object(key) for key, _ in node.value]
    duplicates = sorted({str(k) for k in keys if keys.count(k) > 1})
    if duplicates:
        raise IngestionError(f"duplicate metadata key(s) {duplicates}")
    return yaml.SafeLoader.construct_mapping(loader, node)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise IngestionError(f"duplicate key(s) {duplicates}")
    return dict(pairs)


@dataclass(frozen=True, slots=True)
class Section:
    heading_path: tuple[str, ...]
    body: str


@dataclass(frozen=True, slots=True)
class RawDocument:
    meta: DocumentMeta
    sections: list[Section]


class _HeadingStack:
    """Tracks the heading path; an H1 that repeats the title is not part of it."""

    def __init__(self, title: str) -> None:
        self._title = title
        self._stack: list[tuple[int, str]] = []

    def push(self, level: int, heading: str) -> None:
        self._stack = [(lvl, h) for lvl, h in self._stack if lvl < level]
        if not (level == 1 and heading == self._title):
            self._stack.append((level, heading))

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(h for _, h in self._stack)


def _validate_meta(raw: dict[str, Any], path: Path) -> DocumentMeta:
    try:
        return DocumentMeta.model_validate(raw)
    except ValidationError as exc:
        raise IngestionError(f"{path}: invalid metadata: {exc}") from exc


def _load_markdown(path: Path, text: str) -> RawDocument:
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        raise IngestionError(f"{path}: missing YAML front matter")
    raw = yaml.load(match.group(1), Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass
    if not isinstance(raw, dict):
        raise IngestionError(f"{path}: front matter must be a mapping")
    meta = _validate_meta(raw, path)

    headings = _HeadingStack(meta.title)
    sections: list[Section] = []
    lines: list[str] = []
    current = headings.path
    in_fence = False

    def flush() -> None:
        body = re.sub(r"\n\s*\n+", "\n\n", "\n".join(lines)).strip()
        if body:
            sections.append(Section(current, body))
        lines.clear()

    for line in match.group(2).splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else _MD_HEADING_RE.match(line)
        if heading:
            flush()
            headings.push(len(heading.group(1)), heading.group(2).strip())
            current = headings.path
        else:
            lines.append(line.rstrip())
    flush()
    return RawDocument(meta, sections)


class _HtmlParser(HTMLParser):
    _BLOCKS = frozenset({"p", "li", "td", "th", "dd", "dt", "pre", "blockquote", "tr"})
    _HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.title = ""
        self.body: list[tuple[int, str] | str] = []  # (level, heading) or paragraph
        self._skip = 0
        self._in_title = False
        self._heading_level = 0
        self._parts: list[str] = []

    def _flush(self) -> None:
        text = " ".join("".join(self._parts).split())
        self._parts = []
        if text and self._heading_level:
            self.body.append((self._heading_level, text))
        elif text:
            self.body.append(text)

    def close(self) -> None:
        super().close()
        self._flush()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "meta":
            attributes = dict(attrs)
            name, content = attributes.get("name"), attributes.get("content")
            if name and content is not None:
                if name in self.meta:
                    raise IngestionError(f"duplicate <meta name={name!r}>")
                self.meta[name] = content
        elif tag == "title":
            self._in_title = True
        elif tag in self._HEADINGS or tag in self._BLOCKS:
            self._flush()
            self._heading_level = int(tag[1]) if tag in self._HEADINGS else 0

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif tag in self._HEADINGS or tag in self._BLOCKS:
            self._flush()
            self._heading_level = 0

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title += data
        else:
            self._parts.append(data)


def _load_html(path: Path, text: str) -> RawDocument:
    parser = _HtmlParser()
    parser.feed(text)
    parser.close()
    raw: dict[str, Any] = {k: parser.meta[k] for k in _META_FIELDS if k in parser.meta}
    raw.setdefault("title", " ".join(parser.title.split()))
    if "allowed_roles" in parser.meta:
        raw["allowed_roles"] = [r for r in parser.meta["allowed_roles"].split(",") if r.strip()]
    meta = _validate_meta(raw, path)

    headings = _HeadingStack(meta.title)
    sections: list[Section] = []
    paragraphs: list[str] = []
    current = headings.path
    for item in [*parser.body, (1, meta.title)]:  # sentinel heading flushes the tail
        if isinstance(item, str):
            paragraphs.append(item)
            continue
        if paragraphs:
            sections.append(Section(current, "\n\n".join(paragraphs)))
            paragraphs = []
        headings.push(*item)
        current = headings.path
    return RawDocument(meta, sections)


def _field_line(key: str, value: object) -> str:
    text = str(value).strip()
    if not text.endswith((".", "!", "?")):
        text += "."
    return f"{key.replace('_', ' ').capitalize()}: {text}"


def _load_json(path: Path, text: str) -> RawDocument:
    data = json.loads(text, object_pairs_hook=_unique_json_object)
    if not isinstance(data, dict) or not isinstance(data.get("meta"), dict):
        raise IngestionError(f"{path}: JSON documents need a top-level 'meta' object")
    meta = _validate_meta(data["meta"], path)
    sections: list[Section] = []
    for key, value in data.items():
        if key == "meta":
            continue
        label = key.replace("_", " ").capitalize()
        if isinstance(value, str):
            sections.append(Section((label,), value.strip()))
        elif isinstance(value, list) and all(isinstance(r, dict) for r in value):
            for record in value:
                name = next((record[k] for k in ("code", "title", "name") if k in record), label)
                body = "\n".join(_field_line(k, v) for k, v in record.items())
                sections.append(Section((label, str(name)), body))
        else:
            raise IngestionError(f"{path}: '{key}' must be a string or a list of objects")
    return RawDocument(meta, sections)


def load_document(path: Path) -> RawDocument:
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise IngestionError(f"{path}: unsupported file type {suffix!r}")
    try:
        text = path.read_text(encoding="utf-8")
        if suffix == ".json":
            return _load_json(path, text)
        if suffix in (".html", ".htm"):
            return _load_html(path, text)
        return _load_markdown(path, text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, json.JSONDecodeError) as exc:
        raise IngestionError(f"{path}: {exc}") from exc


def load_corpus(root: Path) -> list[RawDocument]:
    """Load every document under ``root/<tenant_id>/``, in a stable order.

    The folder must agree with each file's ``tenant_id``, so a template copied from one
    tenant cannot silently publish content to another. A missing or empty root is an error:
    ingestion prunes the index to match the corpus, and must never prune it to nothing.
    """
    files = root.rglob("*") if root.is_dir() else iter(())
    paths = sorted(p for p in files if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not paths:
        raise IngestionError(f"no documents found under {root}")
    docs: list[RawDocument] = []
    seen: dict[tuple[str, str], Path] = {}
    for path in paths:
        folders = path.relative_to(root).parts[:-1]
        if not folders:
            raise IngestionError(f"{path}: documents must live in a <tenant_id>/ folder")
        doc = load_document(path)
        if folders[0].lower() != doc.meta.tenant_id:
            raise IngestionError(
                f"{path}: tenant_id {doc.meta.tenant_id!r} does not match its folder {folders[0]!r}"
            )
        key = (doc.meta.tenant_id, doc.meta.doc_id)
        if key in seen:
            raise IngestionError(f"duplicate doc_id {key[1]!r} in tenant {key[0]!r}: {seen[key]}")
        seen[key] = path
        docs.append(doc)
    return docs
