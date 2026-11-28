"""Opt-in, local retrieval examples for the curated AFSIM reference MCP."""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

ReferenceKind = Literal["handbook", "examples"]
TRACE_SCHEMA = "afsim-reference-lookup/v1"


@dataclass(frozen=True)
class ReferenceLocator:
    reference_id: str
    relative_path: str
    summary: str
    first_line: int | None = None
    last_line: int | None = None
    anchor: str | None = None

    def row(self) -> dict:
        value = {"reference_id": self.reference_id, "relative_path": self.relative_path, "summary": self.summary}
        if self.anchor is not None:
            return {**value, "anchor": self.anchor}
        return {**value, "first_line": self.first_line, "last_line": self.last_line}


class ReferenceTrace:
    """Write separate JSONL streams, correlated by a service-session ID and sequence."""

    MAX_LOOKUPS = 512
    _FILES = {"handbook": "handbook.jsonl", "examples": "examples.jsonl"}

    def __init__(self, root: Path):
        root = root.resolve(strict=True)
        self.session_id = uuid4().hex
        self.directory = root / self.session_id
        self.directory.mkdir(mode=0o700)
        self._lock = Lock()
        self._sequence = 0
        self._failed = False

    def append(self, kind: ReferenceKind, limit: int, matched_terms: set[str],
               catalog: list[tuple[str, ReferenceLocator]], hits: list[ReferenceLocator]) -> dict:
        """Receive only canonical catalog terms and locators, never the actual query or file contents."""
        with self._lock:
            if self._failed:
                return {"status": "write_failed"}
            if self._sequence >= self.MAX_LOOKUPS:
                return {"status": "limit_reached"}
            index = self._sequence + 1
            trace_id = f"{self.session_id}:{index}"
            vocabulary = {word for terms, _ in catalog for word in terms.split()}
            catalog_data = [{**ref.row(), "terms": sorted(set(terms.split()))} for terms, ref in catalog]
            catalog_bytes = json.dumps(catalog_data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            row = {"schema": TRACE_SCHEMA, "trace_id": trace_id, "session_id": self.session_id, "sequence": index,
                   "kind": kind, "catalog_sha256": sha256(catalog_bytes).hexdigest(),
                   "request": {"matched_catalog_terms": sorted(vocabulary & matched_terms), "limit": limit},
                   "result": {"outcome": "hit" if hits else "no_hit", "hits": [ref.row() for ref in hits]}}
            try:
                with (self.directory / self._FILES[kind]).open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            except OSError:
                self._failed = True
                return {"status": "write_failed"}
            self._sequence = index
            return {"status": "recorded", "trace_id": trace_id}
