"""python -m src.paper_figures [fig3 fig4 ... figS4]"""

from __future__ import annotations

import sys

from . import PAPER_FIGURES, render_all


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        render_all()
        return
    unknown = [a for a in args if a not in PAPER_FIGURES]
    if unknown:
        raise SystemExit(f"unknown figure id(s): {unknown}; choose from {list(PAPER_FIGURES)}")
    for name in args:
        print(f"Generating {name} ...")
        PAPER_FIGURES[name]()


if __name__ == "__main__":
    main()
