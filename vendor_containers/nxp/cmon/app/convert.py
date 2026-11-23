#!/usr/bin/env python3
"""Unified worker entrypoint for NXP conversion (delegates to app.converter)."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.converter import main

if __name__ == "__main__":
    main()
