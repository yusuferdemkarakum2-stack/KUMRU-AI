"""Create a portable Yusuf AI ZIP model package."""
import argparse
import json
import os
import zipfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", default="YUSUF-AI.zip")
    parser.add_argument("--memory", help="Optional user-approved personal-memory JSON backup")
    parser.add_argument("--knowledge", help="Optional user-approved semantic knowledge JSON backup")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    required = ["weights.pt", "tokenizer.json", "config.json"]
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise SystemExit("Model run is incomplete; missing: " + ", ".join(missing))

    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    if config.get("trained_from_scratch") is not True:
        raise SystemExit("Refusing to package a model not marked as trained from scratch.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in required:
            archive.write(run_dir / name, arcname=f"model/{name}")
        archive.writestr("memory/README.txt",
                         "Kişisel bellek varsayılan olarak pakete eklenmez. "
                         "İsteğe bağlı yedek ayrı olarak eklenebilir.\n")
        if args.memory:
            memory_path = Path(args.memory)
            if not memory_path.is_file():
                raise SystemExit("Memory file not found")
            archive.write(memory_path, arcname="memory/personal-memory.json")
        if args.knowledge:
            knowledge_path = Path(args.knowledge)
            if not knowledge_path.is_file():
                raise SystemExit("Knowledge file not found")
            archive.write(knowledge_path, arcname="knowledge/knowledge.json")
        archive.writestr("PACKAGE.json", json.dumps({
            "format": "yusuf-ai-zip",
            "format_version": 1,
            "model": config["name"],
            "model_version": config["version"],
            "weights_format": "pytorch-state-dict",
            "runtime_note": "Requires compatible Yusuf AI runtime; ZIP is a container, not an executable model."
        }, ensure_ascii=False, indent=2))
    print(f"Created {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
