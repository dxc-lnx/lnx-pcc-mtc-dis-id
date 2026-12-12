"""
Shared layout rules for a site folder under outputimages/<Site>/:

- Latest ``Results*`` run per video directory (by directory mtime).
- Overlay JPEGs: top level of that Results folder only, natural-sorted by filename.

Used by ``build_results_kml`` and ``build_project_deliverables``.
"""

from __future__ import annotations

import re
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg"}


def _natural_key(filename: str) -> list:
    """Sort key so frame_2 < frame_10 (human numeric order, not lexicographic)."""
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", filename)]


def pick_latest_results_dir(video_dir: Path) -> Path | None:
    """Return the Results* subdirectory with the newest directory mtime, or None."""
    candidates = [p for p in video_dir.glob("Results*") if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime, p.name))


def iter_overlay_jpegs(results_dir: Path, require_res_in_name: bool = True) -> list[Path]:
    """JPEGs directly under results_dir only (not labels/ or images/), natural-sorted by filename."""
    out: list[Path] = []
    for p in results_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if require_res_in_name and "res" not in p.name.lower():
            continue
        out.append(p)
    out.sort(key=lambda x: _natural_key(x.name))
    return out
