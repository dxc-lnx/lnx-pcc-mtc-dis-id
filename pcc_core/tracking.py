"""Per-frame slab tracking step (port of the tracking part of v7 `callback`).

Drawing and CSV writing were removed from the loop; retired slabs are returned instead.
"""
from __future__ import annotations

import logging

from . import legacy_tracking as lt
from .config import PipelineConfig
from .detect import FrameDetections

log = logging.getLogger(__name__)


class SlabTracker:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        lt.MAX_DISTRESS_MISSES = cfg.max_distress_misses
        self.slabs: list[lt.Slab] = []
        self.slab_id = 0
        self._retired_ids: set[int] = set()   # id() of slabs already returned as retired

    def active_slabs(self) -> list[lt.Slab]:
        return [s for s in self.slabs if s.status == 'active']

    def step(self, fd: FrameDetections, frame_index: int) -> list[lt.Slab]:
        """Advance tracking by one processed frame. Returns slabs retired during this frame."""
        max_misses, max_jt_misses = self.cfg.max_misses, self.cfg.max_jt_misses
        slabs = self.slabs
        detection_data, height = fd.data, fd.height
        retired: list[lt.Slab] = []

        left_jts = detection_data['Longitudinal_joint-Left']
        right_jts = detection_data['Longitudinal_joint-Right']
        trans_jts = detection_data['Transverse_joint']
        l_ids, r_ids = left_jts['ids'], right_jts['ids']
        l_coords, r_coords = left_jts['masks_coords'], right_jts['masks_coords']
        l_masks, r_masks = left_jts['masks'], right_jts['masks']
        l_lookup, r_lookup = left_jts['lookup'], right_jts['lookup']
        l_centers, r_centers = left_jts['centroids'], right_jts['centroids']
        long_ids = set(l_ids + r_ids)
        if trans_jts:
            pairs, unpaired_jts = lt.match_jts_filter(trans=trans_jts, l_ids=l_ids, r_ids=r_ids, l_centroids=l_centers,
                                                      r_centroids=r_centers, long_ids=long_ids, height=height)
        else:
            l_masks, l_inds = lt.filter_contained_jts(masks=l_masks, ids=l_ids)
            r_masks, r_inds = lt.filter_contained_jts(masks=r_masks, ids=r_ids)
            if l_inds:
                filtered = [item for i, item in enumerate(zip(l_ids, l_coords)) if i not in l_inds]
                if filtered:
                    l_ids, l_coords = zip(*filtered)
                    l_ids, l_coords = list(l_ids), list(l_coords)
                else:
                    l_ids, l_coords = [], []
                l_lookup = {tid: l_lookup[tid] for tid in l_ids if tid in l_lookup}
            if r_inds:
                filtered = [item for i, item in enumerate(zip(r_ids, r_coords)) if i not in r_inds]
                if filtered:
                    r_ids, r_coords = zip(*filtered)
                    r_ids, r_coords = list(r_ids), list(r_coords)
                else:
                    r_ids, r_coords = [], []
                r_lookup = {tid: r_lookup[tid] for tid in r_ids if tid in r_lookup}
            pairs, unpaired_jts = lt.match_jts_overlap(l_masks=l_coords, r_masks=r_coords, l_ids=l_ids, r_ids=r_ids)
        long_ids = set(l_ids + r_ids)

        all_slab_l_ids, new_jts, long_ids = lt.associate_pairs_to_slab(
            paired_jts=pairs, unpaired_jts=unpaired_jts, left_lookup=l_lookup, right_lookup=r_lookup,
            slabs=slabs, trans=trans_jts)
        all_slab_t_ids, matched_trans_ids, _unmatched_trans = lt.associate_trans_slabs2(slabs=slabs, trans_jts=trans_jts)
        cur_long_ids, cur_trans_ids, filter_slab_ids = set(), set(), set()
        new_jts, ids = lt.filter_jts_with_trans(slabs=slabs, unmatched_jts=new_jts, ids=filter_slab_ids)
        all_slabs_ids = all_slab_l_ids.union(all_slab_t_ids).union(ids)

        for slab in slabs:
            if slab.status == 'active':
                if slab.long_left is not None and slab.left_jt_id is not None:
                    cur_long_ids.add(slab.left_jt_id)
                if slab.long_right is not None and slab.right_jt_id is not None:
                    cur_long_ids.add(slab.right_jt_id)
                if slab.top_jt is not None and slab.top_jt_id is not None:
                    cur_trans_ids.add(slab.top_jt_id)
                if slab.bot_jt is not None and slab.bottom_jt_id is not None:
                    cur_trans_ids.add(slab.bottom_jt_id)
                if slab.top_jt_id is not None and slab.top_jt_id not in matched_trans_ids:
                    slab.top_missing_frames += 1
                if slab.bottom_jt_id is not None and slab.bottom_jt_id not in matched_trans_ids:
                    slab.bottom_missing_frames += 1
                if slab.top_missing_frames > max_jt_misses:
                    slab.update_top(new_jt=None)
                    slab.top_jt_id = None
                    slab.top_jt = None
                if slab.bottom_missing_frames > max_jt_misses:
                    slab.update_bottom(new_jt=None)
                    slab.bottom_jt_id = None
                    slab.bot_jt = None
                if slab.left_jt_id is not None and slab.left_jt_id not in long_ids:
                    slab.left_missing += 1
                if slab.right_jt_id is not None and slab.right_jt_id not in long_ids:
                    slab.right_missing += 1
                if slab.left_missing > max_jt_misses:
                    slab.update_left(new_jt=None)
                    slab.left_jt_id = None
                    slab.long_left = None
                if slab.right_missing > max_jt_misses:
                    slab.update_right(new_jt=None)
                    slab.right_jt_id = None
                    slab.long_right = None
            if slab.slab_id not in all_slabs_ids:
                slab.missing_frames += 1
            if slab.missing_frames > max_misses:
                slab.status = 'inactive'
                if slab.exit_frame is None:
                    slab.exit_frame = frame_index
                    if id(slab) not in self._retired_ids:
                        self._retired_ids.add(id(slab))
                        retired.append(slab)
                        log.info("Slab %s retired at frame %s", slab.slab_id, frame_index)

        if new_jts:
            self.slabs, last_id = lt.create_slabs_long(unmatched_jts=new_jts, active_long_ids=cur_long_ids,
                                                       last_id=self.slab_id, slabs=slabs, entry_frame=frame_index)
            if not frame_index and len(self.slabs) > 1:
                for i, slab in enumerate(sorted(self.slabs, key=lt.get_slab_y_sort_key, reverse=True)):
                    slab.slab_id = i
            self.slab_id = last_id

        lt.assign_distresses(distresses=detection_data, slabs=self.slabs, trans_exists=bool(trans_jts),
                             cur_frame=frame_index)
        lt.retire_distresses(slabs=self.slabs, current_frame=frame_index)
        return retired

    def flush(self, last_frame_index: int) -> list[lt.Slab]:
        """Retire every slab still active at end of video (v7 never wrote these)."""
        out = []
        for slab in self.slabs:
            if slab.status == 'active' and id(slab) not in self._retired_ids:
                slab.status = 'inactive'
                if slab.exit_frame is None:
                    slab.exit_frame = last_frame_index
                self._retired_ids.add(id(slab))
                out.append(slab)
        return out
