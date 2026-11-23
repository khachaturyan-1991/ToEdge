#!/usr/bin/env python3
"""ToEdge — Application entry point.

Run with:  python -m app.main
"""

import os
from pathlib import Path

from nicegui import ui

# Import pages (side-effect: registers routes via @ui.page decorators)
from app.ui import pages  # noqa: F401


def main():
    ui.run(
        title="ToEdge — Model Converter",
        host="0.0.0.0",
        port=int(os.environ.get("TOEDGE_PORT", "8080")),
        reload=False,
        show=False,
        favicon="⚡",
    )


if __name__ == "__main__":
    main()
