"""Per-slab distress counting (rewrite of v7 generate_slab_row)."""
from __future__ import annotations

from .config import DISTRESS_COLUMNS, DIVIDED_COLUMNS, PipelineConfig


def count_slab_distresses(distresses: list[dict], cfg: PipelineConfig) -> dict[str, int]:
    """Count unique distresses per class for one slab.

    A distress is ignored if seen for <= min_num_frames_for_distress frames. Two distresses of
    the same class are the same one if they share a tracker id or their centroids are within
    similar_x_limit_px / similar_y_limit_px. Returns a count for every DISTRESS_COLUMNS class.
    """
    counts = {name: 0 for name in DISTRESS_COLUMNS}
    unique: list[dict] = []
    for d in distresses:
        name, did = d.get('class'), d.get('id')
        start, end = d.get('first_seen_frame'), d.get('last_seen_frame')
        if start is None or end is None or name is None or did is None:
            continue
        if abs(end - start) <= cfg.min_num_frames_for_distress:
            continue
        cx, cy = d.get('center_x'), d.get('center')
        duplicate = False
        for u in unique:
            if u.get('class') != name:
                continue
            dx = abs(cx - u.get('center_x'))
            # v7 bug: compared this distress's y with the other distress's x
            dy = abs(cy - (u.get('center_x') if cfg.legacy_dedupe_y_bug else u.get('center')))
            if u.get('id') == did or (dx < cfg.similar_x_limit_px and dy < cfg.similar_y_limit_px):
                duplicate = True
                break
        if not duplicate:
            unique.append(d)
            if name in counts:
                counts[name] += 1
            else:  # class outside the distress list (should not happen); keep it visible
                counts[name] = counts.get(name, 0) + 1
    return counts


# MTC Rigid Pavements Distress Manual: divided slab severity by the majority crack severity (rows) and the
# number of pieces (columns 4-5, 6-8, more than 8).
_DIVIDED_TABLE = {'L': ('L', 'L', 'M'), 'M': ('L', 'M', 'H'), 'H': ('M', 'H', 'H')}


def divided_slab_level(counts: dict) -> str | None:
    """'L', 'M' or 'H' when the slab is divided, else None.

    Pieces = the Piece count; a slab needs 4 or more pieces and at least one crack (Linear_cracking or
    Corner_break). The majority severity is the one with the most cracks, Linear_cracking and Corner_break added
    up per severity; a tie goes to the higher severity.
    """
    pieces = int(counts.get('Piece', 0) or 0)
    cracks = {s: int(counts.get(f'Linear_cracking-{s}', 0) or 0) + int(counts.get(f'Corner_break-{s}', 0) or 0)
              for s in 'LMH'}
    if pieces < 4 or not any(cracks.values()):
        return None
    majority = max('HML', key=lambda s: cracks[s])      # max keeps the first of equals: the higher severity
    return _DIVIDED_TABLE[majority][0 if pieces <= 5 else 1 if pieces <= 8 else 2]


def divided_slab_columns(counts: dict) -> dict[str, int]:
    """The Divided_slab-H/L/M columns: 1 for the slab's level, 0 otherwise (all 0 when not divided)."""
    level = divided_slab_level(counts)
    return {c: int(level is not None and c.endswith(f'-{level}')) for c in DIVIDED_COLUMNS}


def _is_one(v) -> bool:
    try:
        return int(float(v)) == 1
    except (TypeError, ValueError):
        return False


def shattered_counts(row: dict) -> dict:
    """MTC: a medium or high severity divided slab is a shattered slab (a major structural distress) and no other
    distress is counted for it. When the row's Divided_slab-M or -H is 1, every other distress column is set to 0;
    Piece is kept (it shows why the slab is shattered). Changes and returns `row`; applying it again changes nothing.
    """
    if _is_one(row.get('Divided_slab-M')) or _is_one(row.get('Divided_slab-H')):
        for c in DISTRESS_COLUMNS:
            if c != 'Piece' and c in row:
                row[c] = 0
    return row
