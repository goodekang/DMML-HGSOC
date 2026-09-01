"""Redraw manuscript result figures from results/ (Fig 3–6, S1–S4).

Each paper figure is a separate call. Study flowchart and architecture
diagrams are not written here.

Usage:
    python scripts/plot_from_results.py
    python scripts/plot_from_results.py fig3 fig4 fig5
    python -m src.paper_figures
    python -m src.paper_figures figS4

Each call reads frozen CSVs / npz under results/ and writes PDF+PNG at 300 dpi.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paper_figures.__main__ import main as _dispatch


def main():
    _dispatch(sys.argv[1:])


if __name__ == "__main__":
    main()
