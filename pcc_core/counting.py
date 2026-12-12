"""Per-slab distress counting (rewrite of v7 generate_slab_row)."""
from __future__ import annotations

from .config import DISTRESS_COLUMNS, PipelineConfig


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
