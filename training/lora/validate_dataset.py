"""Validate Yusuf AI's JSONL chat dataset without downloading a model or GPU packages."""
import argparse
import json
from pathlib import Path

ALLOWED_ROLES = {"system", "user", "assistant"}

def validate(path: Path, minimum: int) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    seen = set()
    errors = []
    counts = {"system": 0, "user": 0, "assistant": 0}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"line {line_no}: invalid JSON ({exc})")
            continue
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or not messages:
            errors.append(f"line {line_no}: 'messages' must be a non-empty array")
            continue
        normalized = []
        for msg in messages:
            if not isinstance(msg, dict):
                errors.append(f"line {line_no}: each message must be an object")
                continue
            role, content = msg.get("role"), msg.get("content")
            if role not in ALLOWED_ROLES or not isinstance(content, str) or not content.strip():
                errors.append(f"line {line_no}: invalid role/content")
                continue
            counts[role] += 1
            normalized.append({"role": role, "content": content.strip()})
        roles = {m["role"] for m in normalized}
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"line {line_no}: needs at least one user and assistant message")
        key = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        if key in seen:
            errors.append(f"line {line_no}: duplicate conversation")
        seen.add(key)
    if len(seen) < minimum:
        errors.append(f"only {len(seen)} unique conversations; minimum is {minimum}")
    if errors:
        raise SystemExit("DATASET VALIDATION FAILED:\n- " + "\n- ".join(errors))
    print(f"Dataset OK: {len(seen)} unique conversations")
    print("Messages: " + ", ".join(f"{role}={counts[role]}" for role in ALLOWED_ROLES))
    print("Reminder: schema validity does not prove factual quality, licensing, or safety.")
    return len(seen)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="training/seed.jsonl")
    parser.add_argument("--min-examples", type=int, default=20)
    args = parser.parse_args()
    validate(Path(args.data), args.min_examples)
