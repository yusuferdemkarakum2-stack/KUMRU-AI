"""Compatibility wrapper: run the new Llama training pipeline."""
from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "llama" / "train.py"),
    run_name="__main__",
)
