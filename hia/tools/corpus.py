"""Loaders for the (fictional) document collection and postings."""

from __future__ import annotations

import json
from pathlib import Path

from ..models import Passage


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _files(dirs: Path | list[Path]) -> list[Path]:
    """*.json in one folder, or in several (curated data first, then the ingested catalogue)."""
    folders = [dirs] if isinstance(dirs, Path) else list(dirs)
    return [p for d in folders if d.exists() for p in sorted(d.glob("*.json"))]


def load_passages(circulars_dir: Path | list[Path]) -> list[Passage]:
    passages: list[Passage] = []
    for path in _files(circulars_dir):
        doc = load_json(path)
        for page in doc["pages"]:
            for p in page["passages"]:
                passages.append(
                    Passage(
                        pid=p["pid"],
                        circular_id=doc["circular_id"],
                        scheme=doc["scheme"],
                        jurisdiction=doc["jurisdiction"],
                        doc_type=doc.get("doc_type", "circular"),
                        page=page["page"],
                        effective_date=doc["effective_date"],
                        text_hi=p["text_hi"],
                        text_en=p.get("text_en", ""),
                        supersedes=doc.get("supersedes"),
                    )
                )
    return passages


def load_postings(postings_dir: Path | list[Path]) -> list[dict]:
    return [load_json(p) for p in _files(postings_dir)]
