"""Small, local, explainable knowledge store for Yusuf AI.

This is persistent reference knowledge, not neural-network training.
Only add information the user intentionally submits.
"""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def normalize_term(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", " ", value)


class KnowledgeBase:
    def __init__(self, path: str | Path = "knowledge.json") -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {"version": 1, "entries": {}}
        if self.path.exists():
            self.load()

    def load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), dict):
            raise ValueError("Geçersiz bilgi dosyası.")
        self.data = {"version": 1, "entries": raw["entries"]}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def teach(
        self,
        term: str,
        meaning: str,
        *,
        category: str = "genel",
        relations: list[str] | None = None,
        source: str = "kullanıcı",
        confidence: float = 0.7,
        consent: bool = False,
    ) -> dict[str, Any]:
        """Save an explicitly supplied fact; consent must be True."""
        if not consent:
            raise PermissionError("Kaydetmek için açık onay gerekir (consent=True).")
        term = re.sub(r"\s+", " ", term.strip())
        meaning = re.sub(r"\s+", " ", meaning.strip())
        if not term or not meaning:
            raise ValueError("Terim ve anlam boş olamaz.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Güven değeri 0 ile 1 arasında olmalı.")

        key = normalize_term(term)
        old = self.data["entries"].get(key, {})
        entry = {
            "term": term,
            "meaning": meaning,
            "category": category.strip() or "genel",
            "relations": sorted({
                re.sub(r"\s+", " ", r.strip())
                for r in (relations or []) if r.strip()
            }),
            "source": source.strip() or "belirtilmedi",
            "confidence": float(confidence),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "revision": int(old.get("revision", 0)) + 1,
        }
        self.data["entries"][key] = entry
        self.save()
        return entry

    def explain(self, term: str) -> dict[str, Any] | None:
        return self.data["entries"].get(normalize_term(term))

    def related(self, term: str) -> list[dict[str, Any]]:
        key = normalize_term(term)
        entry = self.data["entries"].get(key)
        if not entry:
            return []
        found = []
        for relation in entry.get("relations", []):
            item = self.explain(relation)
            found.append(item if item else {"term": relation, "meaning": None})
        return found

    def search(self, phrase: str, limit: int = 10) -> list[dict[str, Any]]:
        needle = normalize_term(phrase)
        if not needle:
            return []
        matches = []
        for key, item in self.data["entries"].items():
            haystack = " ".join([
                key, normalize_term(item.get("meaning", "")),
                normalize_term(item.get("category", "")),
                " ".join(normalize_term(x) for x in item.get("relations", [])),
            ])
            if needle in haystack:
                matches.append(item)
        return matches[:max(1, limit)]

    def forget(self, term: str) -> bool:
        removed = self.data["entries"].pop(normalize_term(term), None) is not None
        if removed:
            self.save()
        return removed

    def export_zip(self, destination: str | Path) -> Path:
        """Export knowledge.json as a portable ZIP backup."""
        import zipfile

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, ensure_ascii=False, indent=2)
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("knowledge/knowledge.json", payload)
            zf.writestr(
                "knowledge/README.txt",
                "Yusuf AI knowledge backup. This is reference data, not model weights.\n",
            )
        return destination

    def import_zip(self, archive: str | Path, *, consent: bool = False) -> int:
        """Merge a user-selected ZIP backup after explicit confirmation."""
        import zipfile

        if not consent:
            raise PermissionError("İçe aktarmak için açık onay gerekir.")
        with zipfile.ZipFile(archive) as zf:
            raw = json.loads(zf.read("knowledge/knowledge.json").decode("utf-8"))
        entries = raw.get("entries")
        if not isinstance(entries, dict):
            raise ValueError("ZIP içinde geçerli bilgi kaydı bulunamadı.")
        count = 0
        for key, item in entries.items():
            if not isinstance(item, dict) or not item.get("term") or not item.get("meaning"):
                continue
            self.data["entries"][normalize_term(key)] = item
            count += 1
        self.save()
        return count
