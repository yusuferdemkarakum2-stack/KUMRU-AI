"""Compatibility wrapper: test the new Llama checkpoint."""
from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "llama" / "generate.py"),
    run_name="__main__",
)
