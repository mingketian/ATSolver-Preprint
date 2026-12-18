#!/usr/bin/env python3
"""Dispatch this experiment to its original implementation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared.launcher import main

if __name__ == "__main__":
    raise SystemExit(main(study_dir=Path(__file__).resolve().parent))
