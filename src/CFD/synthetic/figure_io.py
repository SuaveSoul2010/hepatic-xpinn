from __future__ import annotations

import os

FORMATS = ("png", "pdf", "svg")


def save(figure, path, formats=FORMATS, dpi=300):
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "hepatic-lobule"
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in formats:
        target = path.with_suffix(f".{suffix}")

        figure.savefig(target, dpi=dpi)
        written.append(target)
    return written
