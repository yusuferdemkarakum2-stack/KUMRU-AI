"""Consent-based, portable JSON memory. This does not modify model weights."""
import json
import os
import uuid
from datetime import datetime, timezone


def _load(path):
    if not os.path.exists(path):
        return {"version": 1, "items": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("version") != 1 or not isinstance(data.get("items"), list):
        raise ValueError("Unsupported or invalid memory file")
    return data


def add_memory(path, text, *, consent=False, category="user_note"):
    if not consent:
        raise PermissionError("Memory can only be saved after explicit user consent")
    text = text.strip()
    if not text:
        raise ValueError("Memory text cannot be empty")
    data = _load(path)
    data["items"].append({
        "id": str(uuid.uuid4()),
        "category": category,
        "text": text,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def export_memory(source, destination):
    data = _load(source)
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    with open(destination, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def delete_memory(path, memory_id):
    data = _load(path)
    before = len(data["items"])
    data["items"] = [item for item in data["items"] if item.get("id") != memory_id]
    if len(data["items"]) == before:
        return False
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return True
