import cv2 
import supervision as sv 
from supervision.detection.core import Detections
import numpy as np
import logging
from ultralytics.models import YOLO
# from ultralytics import YOLO
from skimage.morphology import skeletonize
import csv
from pathlib import Path

videos = ['./data/GX010038.MP4', './data/GX010039.MP4', './data/GX010065.MP4', './data/GX010066.MP4', './data/GX010067.MP4', './data/GX010202.MP4']
MAX_MISSES = 15
MAX_JT_MISSES = 8
MAX_DISTRESS_MISSES = 7
FPS = 119.88011988011988
CAR_Y_PX_LIMIT = 580
CSV_FILENAME = 'pcc_results.csv' 
ESC_KEY = 27
HEADERS = [
    'slab_id', 'Corner_break-H', 'Corner_break-L', 'Corner_break-M',
    'Linear_cracking-H', 'Linear_cracking-L', 'Linear_cracking-M',
    'Patch-H', 'Patch-L', 'Patch-M', 'Piece',
    'Scaling-H', 'Scaling-L', 'Scaling-M',
    'Spalling-H', 'Spalling-L', 'Spalling-M',
    'entrance_frame', 'exit_frame'
]

# add angle property for each trans jt (mostly straight should be +- 5 degrees, check rectangularity of trans jt)
# there can only be diagonal, vertical and horiztonal cracks
class Slab:
    def __init__(self, left_id=None, right_id=None, long_left=None, long_right=None, top_jt=None, bot_jt=None, top_id=None, \
                 bottom_id=None, id=None, entry_frame=None, status=None, l_com=None, r_com=None, t_com=None, b_com=None, num_jts=None):
        self.slab_id = id
        self.left_jt_id = left_id
        self.right_jt_id = right_id
        self.bottom_jt_id = bottom_id
        self.top_jt_id = top_id
        self.distresses = []
        self.status = status
        self.entry_frame = entry_frame
        self.exit_frame: int | None = None
        self.num_jts = num_jts
        self.top_jt = top_jt
        self.bot_jt = bot_jt
        self.long_left = long_left
        self.long_right = long_right
        self.l_prev_y = l_com
        self.l_com = l_com
        self.l_cur_pred = l_com
        self.r_prev_y = r_com
        self.r_com = r_com
        self.r_cur_pred = r_com
        self.t_prev_y = t_com
        self.t_com = t_com
        self.t_cur_pred = t_com
        self.b_prev_y = b_com
        self.b_com = b_com
        self.b_cur_pred = b_com     
        self.missing_frames = 0
        self.top_missing_frames = 0
        self.bottom_missing_frames = 0
        self.left_missing = 0
        self.right_missing = 0
        self.distress_map = dict()

    def update_top(self, new_jt):
        self.t_prev_y = new_jt
        self.t_com = new_jt
        self.t_cur_pred = new_jt

    def update_bottom(self, new_jt):
        self.b_prev_y = new_jt
        self.b_com = new_jt
        self.b_cur_pred = new_jt

    def update_left(self, new_jt):
        self.l_prev_y = new_jt
        self.l_com = new_jt
        self.l_cur_pred = new_jt

    def update_right(self, new_jt):
        self.r_prev_y = new_jt
        self.r_com = new_jt
        self.r_cur_pred = new_jt

    def print_member_vars(self) -> None:
        for name, value in vars(self).items():
            print(f"{name}: {value}")
        return None
    
    def __repr__(self) -> str:
        return (
            f"Slab(ID: {self.slab_id}\n"
            f"l_id={self.left_jt_id}, l={self.l_com}, l_cur_pred={self.l_cur_pred}, l_prev={self.l_prev_y}, \n"
            f"r_id={self.right_jt_id}, r={self.r_com}, r_cur_pred={self.r_cur_pred}, r_prev={self.r_prev_y}, \n"
            f"t_id={self.top_jt_id}, t={self.t_com}, t_cur_pred={self.t_cur_pred}, t_prev={self.t_prev_y}, \n"
            f"b_id={self.bottom_jt_id}, b={self.b_com}, b_cur_pred={self.b_cur_pred}, b_prev={self.b_prev_y}, \n"
            f"missing={self.missing_frames}, top_missing={self.top_missing_frames}, bt_missing={self.bottom_missing_frames}, \n"
            f"left_missing={self.left_missing}, right_missing={self.right_missing}), distresses={self.distresses} \n"
        )

def get_annotators(fps: float) -> tuple[sv.ByteTrack, sv.MaskAnnotator, sv.LabelAnnotator]:
    # tracker = sv.ByteTrack(frame_rate=int(FPS))
    tracker = sv.ByteTrack(frame_rate=int(fps), track_activation_threshold=0.5, minimum_consecutive_frames=1, lost_track_buffer=200, minimum_matching_threshold=0.9)
    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator(text_scale=0.4, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
    return tracker, mask_annotator, label_annotator

def extract_distress_data(detections: Detections, comb_lists: dict, frame_index: int, model, MIDPT: float=322):
    labels: list[str] = []
    if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
        for i, mask in enumerate(detections.mask):
            class_id, tracker_id = detections.class_id[i], detections.tracker_id[i]
            name = model.names[class_id]
            label = f"ID: {tracker_id} {name}"
            labels.append(label)
            logging.debug(label)
            centroid = np.mean(np.argwhere(mask), axis=0)
            center_y, center_x = centroid[0], centroid[1]
            logging.debug(f"center_of_mass_height: {center_y}")
            logging.debug(f"center_of_mass_width: {center_x}")
            if "Longitudinal_joint" in name:
                sk = skeletonize(mask)
                ys, xs = np.where(sk == True)
                stacked = np.vstack([ys, xs]).T
                if name == 'Longitudinal_joint-Left':
                    if center_x >= MIDPT: # left jt is actually right jt
                        logging.debug("Left jt switched to right jt")
                        name = 'Longitudinal_joint-Right'
                    comb_lists[name]['centroids'].append({'center_x': center_x, 'center_y': center_y})
                    comb_lists[name]['masks_coords'].append(stacked)
                    comb_lists[name]['masks'].append(mask)
                    comb_lists[name]['ids'].append(tracker_id)
                    comb_lists[name]['lookup'][tracker_id] = {'id': tracker_id, 'center_y': center_y}
                elif name == 'Longitudinal_joint-Right':
                    if center_x < MIDPT: # right jt is actually left jt
                        logging.debug("Right jt switched to left jt")
                        name = 'Longitudinal_joint-Left'
                    comb_lists[name]['centroids'].append({'center_x': center_x, 'center_y': center_y})
                    comb_lists[name]['masks_coords'].append(stacked)
                    comb_lists[name]['masks'].append(mask)
                    comb_lists[name]['ids'].append(tracker_id)
                    comb_lists[name]['lookup'][tracker_id] = {'id': tracker_id, 'center_y': center_y}
            elif name == 'Transverse_joint':
                comb_lists[name].append({'id': tracker_id, 'center_y': center_y, 'center_x': center_x})
            else:
                comb_lists['distress'].append({
                    'center_x': center_x,
                    'center': center_y,
                    'id': tracker_id,
                    'class': name,
                    'first_seen_frame': frame_index,
                    'last_seen_frame': frame_index,
                    'status': 'active'
                })
    return labels

def match_long_jts(left: list[dict], right: list[dict], long_jt_ids: set[int]) -> tuple[dict[int, int], list[int]]:
    all_differences = []
    for l_item in left:
        for r_item in right:
            l_id, l_val = l_item['id'], l_item['center_y']
            r_id, r_val = r_item['id'], r_item['center_y']
            diff = np.abs(l_val-r_val)
            all_differences.append({'l_id': l_id, 'r_id': r_id, 'diff': diff})
    all_differences.sort(key=lambda x: x['diff'])
    pairs = dict()
    used_r_ids = set()
    pairs_set = set()
    for match in all_differences:
        l_id = match['l_id']
        r_id = match['r_id']
        if l_id not in pairs and r_id not in used_r_ids:
            pairs_set.add(l_id)
            pairs_set.add(r_id)
            pairs[l_id] = r_id
            used_r_ids.add(r_id)
    return pairs, list(long_jt_ids-pairs_set)

def predict_next_y(current_y, prev_y):
    if prev_y is not None:
        if current_y < prev_y:
            logging.debug("PREV IS BIGGER THAN CUR")
            current_y = prev_y
        delta_y = current_y-prev_y
        return current_y+delta_y # predicted y = current_y+delta y
    else:
        return current_y

def update_slab_long_jt(slab: Slab, side: str, cur_y: float):
    logging.debug(f"Found slab with {slab.slab_id}")
    if side == 'left':
        logging.debug(f"l_prev: {slab.l_prev_y}")
        logging.debug(f"l_cur: {cur_y}")
        logging.debug(f"l_cur pred: {slab.l_cur_pred}")
        slab.l_cur_pred = predict_next_y(current_y=cur_y, prev_y=slab.l_prev_y)
        logging.debug(f"next left pred: {slab.l_cur_pred}")
        slab.l_prev_y = cur_y
        slab.l_com = cur_y
        slab.missing_frames = 0
    elif side == 'right':
        logging.debug(f"r_prev: {slab.r_prev_y}")
        logging.debug(f"r_cur: {cur_y}")
        logging.debug(f"r_cur pred: {slab.r_cur_pred}")
        slab.r_cur_pred = predict_next_y(current_y=cur_y, prev_y=slab.r_prev_y)
        logging.debug(f"next right pred: {slab.r_cur_pred}")
        slab.r_prev_y = cur_y
        slab.r_com = cur_y
        slab.missing_frames = 0

def associate_pairs_to_slab(paired_jts, unpaired_jts, left_lookup, right_lookup, slabs: list[Slab], trans, MAX_Y_DIFF=42):
    all_slab_ids, matched_long_ids = set(), set()
    unused_jts = dict()
    for left_id, right_id in paired_jts.items():
        left_jt_data = left_lookup.get(left_id)
        right_jt_data = right_lookup.get(right_id)
        logging.debug(f"Left id: {left_id}")
        logging.debug(f"Right id: {right_id}")
        if left_jt_data is None or right_jt_data is None:
            logging.warning(f"Skipping paired joint ({left_id}, {right_id}): Missing raw data.")
            continue
        l_cur_y = left_jt_data['center_y']
        r_cur_y = right_jt_data['center_y']
        logging.debug(f"left_data: {left_jt_data}")
        logging.debug(f"right_data: {right_jt_data}")
        best_match_l_slab, best_match_r_slab = None, None
        best_l_diff, best_r_diff = MAX_Y_DIFF+1, MAX_Y_DIFF+1
        for slab in slabs:
            if slab.status == 'inactive': 
                continue
            logging.debug(f"Slab id: {slab.slab_id}")
            if slab.left_jt_id is not None and slab.right_jt_id is not None:
                if slab.left_jt_id == left_id and slab.right_jt_id == right_id:
                    logging.debug("Both jt and slab jts equal")
                    logging.debug(f"Slab left ids: {slab.left_jt_id} and slab right ids: {slab.right_jt_id}")
                    l_diff = np.abs(slab.l_cur_pred-l_cur_y)
                    r_diff = np.abs(slab.r_cur_pred-r_cur_y)
                    logging.debug(f"l_diff {l_diff}")
                    logging.debug(f"r_diff {r_diff}")
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        logging.debug(f"Potential l_slab found: {best_match_l_slab.slab_id}")
                        # Need to add condition with medium trust filter where it allows jts that match id but failed 1st prox check
                        # so it allows update
                        # also needs to fix pairing long jts fxn as it mixed with diff jts based on min height
                    elif slab.left_jt_id == left_id and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        logging.debug(f"Potential l_slab {best_match_l_slab.slab_id} found under 2nd cond. with diff: {best_l_diff}")
                    else:
                        logging.debug("Slab was too big for left jt pairing")

                    if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        logging.debug(f"Potential r_slab found: {best_match_r_slab.slab_id}")
                    elif slab.right_jt_id == right_id and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = l_diff
                        logging.debug(f"Potential r_slab {best_match_r_slab.slab_id} found under 2nd cond. with diff: {best_r_diff}")
                    else:
                        logging.debug("Slab was too big for right jt pairing")
                else:
                    logging.debug("Slab left/right ids don't match with jt ids")

            elif slab.left_jt_id is not None and slab.right_jt_id is None:
                logging.debug("Slab has left id but no right id")
                if slab.left_jt_id == left_id:
                    logging.debug("Slab left matches left jt id")
                    l_diff = np.abs(slab.l_cur_pred-l_cur_y)
                    logging.debug(f"l_diff {l_diff}")
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        logging.debug(f"Potential slab found: {best_match_l_slab.slab_id}")
                    elif slab.left_jt_id == left_id and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        logging.debug(f"Potential l_slab {best_match_l_slab.slab_id} found under 2nd cond. with diff: {best_l_diff}")
                    else:
                        logging.debug("Slab was too big for jt pairing")

            elif slab.left_jt_id is None and slab.right_jt_id is not None:
                logging.debug("Slab has no left id but has right id")
                if slab.right_jt_id == right_id:
                    logging.debug("Slab right matches right jt id")
                    r_diff = np.abs(slab.r_cur_pred-r_cur_y)
                    logging.debug(f"r_diff {r_diff}")
                    if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        logging.debug(f"Potentially best diff {best_r_diff}")
                        logging.debug(f"Potential slab found: {best_match_r_slab.slab_id}")
                    elif slab.right_jt_id == right_id and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        logging.debug(f"Potential r_slab {best_match_r_slab.slab_id} found under 2nd cond with diff: {best_r_diff}")
                    else:
                        logging.debug("Slab was too big for jt pairing")
        
        # CASE 1
        if best_match_l_slab is not None and best_match_r_slab is not None and best_match_l_slab == best_match_r_slab:
            update_slab_long_jt(slab=best_match_l_slab, side='left', cur_y=l_cur_y)
            update_slab_long_jt(slab=best_match_l_slab, side='right', cur_y=r_cur_y)
            best_match_l_slab.long_left = left_jt_data
            best_match_l_slab.long_right = right_jt_data
            best_match_l_slab.num_jts = 2
            all_slab_ids.add(best_match_l_slab.slab_id)
            matched_long_ids.add(left_id)
            matched_long_ids.add(right_id)
            best_match_l_slab.left_missing = 0
            best_match_l_slab.right_missing = 0
            best_match_l_slab.missing_frames = 0
            logging.debug("CASE 1: A 2-jt SLAB matching with pair (both are not None)")

        # CASE 2: Only left matches
        elif best_match_l_slab is not None and best_match_r_slab is None:
            if best_match_l_slab.num_jts == 1:
                logging.debug("CASE 2: A 1-jt SLAB matched with 1 jt from pair (left is not None)")
                logging.debug(f"Num jts: {best_match_l_slab.num_jts}")
                update_slab_long_jt(slab=best_match_l_slab, side='left', cur_y=l_cur_y)
                update_slab_long_jt(slab=best_match_l_slab, side='right', cur_y=r_cur_y)
                best_match_l_slab.right_jt_id = right_id
                best_match_l_slab.long_left = left_jt_data
                best_match_l_slab.long_right = right_jt_data
                best_match_l_slab.num_jts = 2
                matched_long_ids.add(left_id)
                matched_long_ids.add(right_id)
                best_match_l_slab.missing_frames = 0
                best_match_l_slab.left_missing = 0
                best_match_l_slab.right_missing = 0
                logging.debug("Upgrading to 2-jt slab by adding right jt")
                all_slab_ids.add(best_match_l_slab.slab_id)
            else:
                logging.warning("Error - CASE 2A: A 2-jt SLAB matched with 1 jt from pair (right is None)")
                logging.debug(f"Num jts: {best_match_l_slab.num_jts}")
                update_slab_long_jt(slab=best_match_l_slab, side='left', cur_y=l_cur_y)
                best_match_l_slab.long_left = left_jt_data 
                #if theres trans jt, it means that possibly it could be new jt, but if no trans jt, then its noise
                if trans:  
                    best_match_l_slab.update_right(new_jt=None)
                    best_match_l_slab.right_jt_id = None
                    best_match_l_slab.long_right = None
                    unused_jts[right_id] = {
                        'type': 'unpaired',
                        'cur_y': r_cur_y,
                        'long_data': right_jt_data,
                        'side': 'right'
                    }
                    best_match_l_slab.num_jts = 1
                    best_match_l_slab.right_missing += 1   
                elif not trans:
                    update_slab_long_jt(slab=best_match_l_slab, side='left', cur_y=r_cur_y)
                    best_match_l_slab.long_right = right_jt_data
                    best_match_l_slab.num_jts = 2
                    best_match_l_slab.right_missing = 0
                best_match_l_slab.left_missing = 0
                best_match_l_slab.missing_frames = 0
                matched_long_ids.add(left_id)
                all_slab_ids.add(best_match_l_slab.slab_id)

        # CASE 3 only right matches
        elif best_match_l_slab is None and best_match_r_slab is not None:
            if best_match_r_slab.num_jts == 1:
                logging.debug("CASE 3: A 1-jt SLAB matched with 1 jt from pair (right is not None)")
                logging.debug(f"Num jts: {best_match_r_slab.num_jts}")
                update_slab_long_jt(slab=best_match_r_slab, side='left', cur_y=l_cur_y)
                update_slab_long_jt(slab=best_match_r_slab, side='right', cur_y=r_cur_y)               
                best_match_r_slab.left_jt_id = left_id
                best_match_r_slab.long_left = left_jt_data
                best_match_r_slab.long_right = right_jt_data
                best_match_r_slab.num_jts = 2
                matched_long_ids.add(left_id)
                matched_long_ids.add(right_id)
                best_match_r_slab.missing_frames = 0
                best_match_r_slab.left_missing = 0
                best_match_r_slab.right_missing = 0
                logging.debug("Upgrading to 2-jt slab by adding left jt")
                all_slab_ids.add(best_match_r_slab.slab_id)
            else:
                logging.warning("Error - CASE 3A: A 2-jt SLAB matched with 1 jt from pair (left is None)")
                logging.debug(f"Num jts: {best_match_r_slab.num_jts}")
                update_slab_long_jt(slab=best_match_r_slab, side='right', cur_y=r_cur_y)
                best_match_r_slab.long_right = right_jt_data 
                # May need to adjust
                # if there's only long jts in frame (failed proxmity check) and no trans jts, then assume its part of cur slab
                if trans:
                    best_match_r_slab.update_left(new_jt=None) 
                    best_match_r_slab.left_jt_id = None
                    best_match_r_slab.long_left = None
                    unused_jts[left_id] = {
                        'type': 'unpaired',
                        'cur_y': l_cur_y,
                        'long_data': left_jt_data,
                        'side': 'left'
                    }
                    best_match_r_slab.num_jts = 1
                    best_match_r_slab.left_missing += 1
                elif not trans:
                    update_slab_long_jt(slab=best_match_r_slab, side='left', cur_y=r_cur_y)
                    best_match_r_slab.long_left = left_jt_data
                    best_match_r_slab.num_jts = 2
                    best_match_r_slab.left_missing = 0
                best_match_r_slab.right_missing = 0
                best_match_r_slab.missing_frames = 0
                matched_long_ids.add(right_id)
                all_slab_ids.add(best_match_r_slab.slab_id)
        
        # CASE 4: New jts
        else:
            unused_jts[left_id] = {
                'type': 'paired',                   
                'l_cur_y': l_cur_y,                   
                'r_cur_y': r_cur_y,                 
                'right_id': right_id,               
                'long_left_data': left_jt_data,       
                'long_right_data': right_jt_data,   
            }
            # unused_jts[left_id] = (l_cur_y, r_cur_y, right_id, left_jt_data, right_jt_data)
            logging.debug("CASE 4: No matching slab for paired jts")
        logging.debug('\n')
    logging.debug("Moving onto unpaired jts")
    for jt_id in unpaired_jts:
        jt_side = None 
        jt_data = left_lookup.get(jt_id) or right_lookup.get(jt_id)
        is_left_type = jt_id in left_lookup
        is_right_type = jt_id in right_lookup
        if jt_data is None:
             logging.warning(f"Skipping unpaired joint {jt_id}: Missing raw data.")
             continue
        best_match_l_slab, best_match_r_slab = None, None
        best_action = None
        best_l_diff, best_r_diff = MAX_Y_DIFF+1, MAX_Y_DIFF+1
        current_raw_y = jt_data['center_y']
        logging.debug(f"Cur id: {jt_id}")
        logging.debug(f"Cur y: {current_raw_y}")
        for slab in slabs:
            if slab.status == 'inactive': 
                continue
            if slab.slab_id in all_slab_ids: 
                continue
            logging.debug(f"Cur slab: {slab.slab_id}")
            # if slab has 2 jts but current jt is only 1 jt, will need to remove 1 jt
            if slab.left_jt_id is not None and slab.right_jt_id is not None:
                if slab.left_jt_id == jt_id:
                    l_diff = np.abs(slab.l_cur_pred-current_raw_y)
                    logging.debug(f"Matches slab id and l_diff is {l_diff}")
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        best_action = {'type': 'DEGRADE_RIGHT', 'long_data': jt_data}
                        logging.debug(f"Potentially best l_diff {best_l_diff}")
                    elif slab.left_jt_id == jt_id and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        best_action = {'type': 'DEGRADE_RIGHT', 'long_data': jt_data}
                        logging.debug(f"Potential l_slab {best_match_l_slab.slab_id} in 2nd cond. with diff: {best_l_diff}")
                    else:
                        logging.debug("2-jt slab was too big for jt pairing")

                elif slab.right_jt_id == jt_id:
                    r_diff = np.abs(slab.r_cur_pred-current_raw_y)
                    logging.debug(f"Matches slab id and r_diff is {r_diff}")
                    if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        best_action = {'type': 'DEGRADE_LEFT', 'long_data': jt_data}
                        logging.debug(f"Potentially best r_diff {best_r_diff}")
                    elif slab.right_jt_id == jt_id and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        best_action = {'type': 'DEGRADE_LEFT', 'long_data': jt_data}
                        logging.debug(f"Potential r_slab {best_match_r_slab.slab_id} in 2nd cond. with diff: {best_r_diff}")                    
                    else:
                        logging.debug("2-jt slab was too big for jt pairing")

            # If cur slab is 1-jt and matched 1 jt -> updated
            elif slab.left_jt_id is not None and slab.right_jt_id is None:
                if slab.left_jt_id == jt_id:
                    l_diff = np.abs(slab.l_cur_pred-current_raw_y)
                    logging.debug(f"l_diff {l_diff}")
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        best_action = {'type': 'MAINTAIN_LEFT', 'long_data': jt_data}
                        logging.debug(f"Potentially best diff {best_l_diff}")
                    elif slab.left_jt_id == jt_id and l_diff < best_l_diff:
                        best_match_l_slab = slab
                        best_l_diff = l_diff
                        best_action = {'type': 'MAINTAIN_LEFT', 'long_data': jt_data}
                        logging.debug(f"Potential l_slab {best_match_l_slab.slab_id} in 2nd. cond with diff {best_l_diff}")                    
                    else:
                        logging.debug("Slab was too big for jt pairing")

            elif slab.left_jt_id is None and slab.right_jt_id is not None:
                if slab.right_jt_id == jt_id:
                    r_diff = np.abs(slab.r_cur_pred-current_raw_y)
                    logging.debug(f"r_diff {r_diff}")
                    if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        best_action = {'type': 'MAINTAIN_RIGHT', 'long_data': jt_data}
                        logging.debug(f"Potentially best diff {r_diff}")
                    elif slab.right_jt_id == jt_id and r_diff < best_r_diff:
                        best_match_r_slab = slab
                        best_r_diff = r_diff
                        best_action = {'type': 'MAINTAIN_LEFT', 'long_data': jt_data}
                        logging.debug(f"Potential r_slab {best_match_r_slab.slab_id} in 2nd. cond with diff {best_r_diff}")  
                    else:
                        logging.debug("Slab was too big for jt pairing")
        
        if best_action is not None:
            if best_match_l_slab is not None and best_match_r_slab is not None:
                logging.error("ERROR: Both slabs shouldn't be not None")
                continue
            elif best_match_l_slab is None and best_match_r_slab is None:
                logging.error("ERROR: Both slabs shouldn't be None")
                continue
            match_type = best_action['type']
            jt_data = best_action['long_data']
            best_slab = None
            if best_match_l_slab is not None:
                best_slab = best_match_l_slab
                update_slab_long_jt(slab=best_slab, side='left', cur_y=current_raw_y)
                all_slab_ids.add(best_slab.slab_id)
            elif best_match_r_slab is not None:
                best_slab = best_match_r_slab
                update_slab_long_jt(slab=best_slab, side='right', cur_y=current_raw_y)
                all_slab_ids.add(best_slab.slab_id)
    
            if best_slab is None:
                logging.debug("Best is None")
                continue
            match match_type:
                case 'DEGRADE_RIGHT':
                    logging.debug("CASE 5: 2-jt slab will degrade to 1-jt (only left matched)")
                    best_slab.update_right(new_jt=None)
                    best_slab.right_jt_id = None
                    best_slab.long_right = None
                    best_slab.long_left = jt_data
                    matched_long_ids.add(jt_id)
                    best_slab.left_missing = 0
                    best_slab.right_missing += 1                   
                case 'DEGRADE_LEFT':
                    logging.debug("CASE 6: 2-jt slab will degrade to 1-jt (only right matched)")
                    best_slab.update_left(new_jt=None)
                    best_slab.left_jt_id = None
                    best_slab.long_left = None
                    best_slab.long_right = jt_data
                    matched_long_ids.add(jt_id)
                    best_slab.left_missing += 1
                    best_slab.right_missing = 0
                case 'MAINTAIN_LEFT':
                    logging.debug("CASE 7: 1-jt slab will be updated to 1-jt (only left matched)")
                    best_slab.long_left = jt_data
                    best_slab.long_right = None
                    matched_long_ids.add(jt_id)
                    best_slab.left_missing = 0
                    # may need to infcrement right to missing
                case 'MAINTAIN_RIGHT':
                    logging.debug("CASE 8: 1-jt slab will be updated to 1-jt (only right matched)")
                    best_slab.long_right = jt_data
                    best_slab.long_left = None
                    matched_long_ids.add(jt_id)
                    best_slab.right_missing = 0
                    # may need to increment left to missing
        else:
            logging.debug("Unused jt, will be used for new slab")
            if is_left_type:
                jt_side = "left"
            elif is_right_type:
                jt_side = "right"
            else:
                jt_side = None
            unused_jts[jt_id] = {
                'type': 'unpaired',                   
                'cur_y': current_raw_y,              
                'long_data': jt_data,               
                'side': jt_side                   
            }
            # unused_jts[jt_id] = (current_raw_y, jt_data, jt_side)
            logging.debug("CASE 9: No matching slab for unpaired jt")
    return all_slab_ids, unused_jts, matched_long_ids

def filter_jts_with_trans(slabs: list[Slab], unmatched_jts: dict, ids: set[int]):
    new_jts = unmatched_jts.copy()
    if not slabs:
        logging.debug("No slabs found")
        return unmatched_jts, set()
    for jt_id, data in new_jts.items():
        # unused_jts[left_id] = (l_cur_y, r_cur_y, right_id, left_jt_data, right_jt_data)
        is_paired = data['type'] == 'paired'
        best_match = None
        for slab in slabs:
            if slab.status != 'active':
                continue
            logging.debug(f"Slab: {slab.slab_id}")
            if is_paired:
                l_cur, r_cur = data['l_cur_y'], data['r_cur_y']
                if slab.t_com is None and slab.b_com is None:
                    logging.debug("Slab has no transverse jts")
                    continue 
                elif slab.t_com is not None and slab.b_com is not None:
                    if slab.t_com < l_cur < slab.b_com and slab.t_com < r_cur < slab.b_com:
                        best_match = slab
                        logging.debug("Both jts are within slab trans jts, not new")
                    elif slab.t_com < l_cur < slab.b_com and not (slab.t_com < r_cur < slab.b_com):
                        logging.warning("Left jt is within slab jts, but not right jt, ERROR")
                    elif not (slab.t_com < l_cur < slab.b_com) and  slab.t_com < r_cur < slab.b_com:
                        logging.warning("Left jt is not within slab jts, but right jt is, ERROR")
                    elif not (slab.t_com < l_cur < slab.b_com) and not (slab.t_com < r_cur < slab.b_com):
                        logging.warning("Left jt and right jt is not within slab jts, potentially new slab")
                elif slab.t_com is not None and slab.b_com is None:
                    if slab.t_com < l_cur and slab.t_com < r_cur:
                        best_match = slab
                        logging.debug("Both jts are within slab top jts, not new")
                    elif slab.t_com < l_cur and not (slab.t_com < r_cur):
                        logging.warning("Left jt is within slab top jt, but not right jt, ERROR")
                    elif not (slab.t_com < l_cur) and  slab.t_com < r_cur:
                        logging.warning("Left jt is not within slab top jt, but right jt is, ERROR")
                    elif not (slab.t_com < l_cur) and not (slab.t_com < r_cur):
                        logging.warning("Left jt and right jt is not within slab top jt, potentially new slab")
                elif slab.t_com is None and slab.b_com is not None:
                    if slab.b_com > l_cur and slab.b_com > r_cur:
                        best_match = slab
                        logging.debug("Both jts are within slab bottom jts, not new")
                    elif l_cur < slab.b_com and not (r_cur < slab.b_com):
                        logging.warning("Left jt is within slab bottom jt, but not right jt, ERROR")
                    elif not (l_cur < slab.b_com) and  r_cur < slab.b_com:
                        logging.warning("Left jt is not within slab bottom jt, but right jt is, ERROR")
                    elif not (l_cur < slab.b_com) and not (r_cur < slab.b_com):
                        logging.warning("Left jt and right jt is not within slab bottom jt, potentially new slab")
            else:
                cur_y = data['cur_y']
                # Unpaired[jt_id] = 'type', 'cur_y', 'long_data', 'side'
                if slab.t_com is None and slab.b_com is None:
                    logging.debug("Slab has no transverse jts")
                    continue
                elif slab.t_com is not None and slab.b_com is not None:
                    if slab.t_com < cur_y < slab.b_com:
                        best_match = slab
                        logging.debug("Jt is within slab trans jts, not new")
                    else:
                        logging.debug("Jt is out of bounds of both trans jts, potentially new")
                elif slab.t_com is not None and slab.b_com is None:
                    if slab.t_com < cur_y:
                        best_match = slab
                        logging.debug("Jt is within slab top jt, not new")
                    else:
                        logging.debug("Jt is out of bounds of top trans jt, potentially new")
                elif slab.t_com is None and slab.b_com is not None:
                    if slab.b_com > cur_y:
                        best_match = slab
                        logging.debug("Jt is within slab bottom jt, not new")
                    else:
                        logging.debug("Jt is out of bounds of bottom trans jt, potentially new")
                    # need to compare if diff between best matches are correct
        if best_match is not None:
            logging.debug(f"Matched slab {best_match.slab_id}")
            if is_paired:
                logging.debug(f"Paired")
                l_cur, r_cur, r_id, left_jt, right_jt = data['l_cur_y'], data['r_cur_y'], data['right_id'], data['long_left_data'], \
                      data['long_right_data']
                # unused_jts[left_id] = (l_cur_y, r_cur_y, right_id, left_jt_data, right_jt_data)
                logging.debug(f"Data values: {l_cur, r_cur, r_id, left_jt, right_jt}")
                best_match.l_prev_y = l_cur
                best_match.l_com = l_cur
                best_match.l_cur_pred = l_cur
                best_match.r_prev_y = r_cur
                best_match.r_com = r_cur
                best_match.r_cur_pred = r_cur
                best_match.left_jt_id = jt_id
                best_match.right_jt_id = r_id
                best_match.long_left = left_jt
                best_match.long_right = right_jt
                best_match.num_jts = 2
                if best_match.slab_id is not None:
                    ids.add(best_match.slab_id)
                if jt_id in unmatched_jts:
                    del unmatched_jts[jt_id]
            else:
                cur_y, jt_data, side = data['cur_y'], data['long_data'], data['side']
                # 'type': 'unpaired', 'cur_y': current_raw_y, 'long_data': jt_data, 'side': jt_side  
                if side == 'left':
                    logging.debug("left side")
                    best_match.l_prev_y = cur_y
                    best_match.l_com = cur_y
                    best_match.l_cur_pred = cur_y
                    best_match.long_left = jt_data
                    best_match.left_jt_id = jt_id
                    if best_match.slab_id is not None:
                        ids.add(best_match.slab_id)
                    if best_match.right_jt_id is not None:
                        best_match.num_jts = 2
                    else:
                        best_match.num_jts = 1
                    logging.debug(f"Left data: {cur_y, jt_data, jt_id}")
                    if jt_id in unmatched_jts:
                        del unmatched_jts[jt_id]
                elif side == 'right':
                    logging.debug("right side")
                    best_match.r_prev_y = cur_y
                    best_match.r_com = cur_y
                    best_match.r_cur_pred = cur_y
                    best_match.long_right = jt_data
                    best_match.right_jt_id = jt_id
                    if best_match.slab_id is not None:
                        ids.add(best_match.slab_id)
                    if best_match.left_jt_id is not None:
                        best_match.num_jts = 2
                    else:
                        best_match.num_jts = 1
                    logging.debug(f"Right data: {cur_y, jt_data, jt_id}")
                    if jt_id in unmatched_jts:
                        del unmatched_jts[jt_id]
                elif side is None:
                    logging.debug("Side is None")
    return unmatched_jts, ids

def associate_trans_slabs(slabs: list[Slab], trans_jts, MAX_Y_DIFF=60) -> tuple[set[int], set[int], set[int]]:
    matched_slab_ids, all_trans_ids, matched_trans_ids = set(), set(), set()
    if not slabs:
        logging.debug("No slabs were found to associate with trans jts")
        if not trans_jts:
            logging.debug("No trans jts either")
        return matched_slab_ids, matched_trans_ids, all_trans_ids-matched_trans_ids
    for jt in trans_jts:
        jt_id, jt_center = jt['id'], jt['center_y']
        all_trans_ids.add(jt_id)
        logging.debug(f"Trans jt {jt_id}: {jt_center}")
        best_l_diff, best_r_diff = np.inf, np.inf
        updated_in_phase_1 = False
        for slab in slabs:
            if slab.status == 'inactive':
                continue
            logging.debug(f"Slab: {slab.slab_id}")
            if slab.top_jt_id == jt_id:
                t_diff = np.abs(slab.t_cur_pred-jt_center)
                logging.debug("Matched top jt id")
                logging.debug(f"T_diff: {t_diff}")
                logging.debug(f"Slab top pred: {slab.t_cur_pred}")
                logging.debug(f"Slab top prev: {slab.t_prev_y}")
                logging.debug(f"Slab top com: {slab.t_com}")
                logging.debug(f"Cur top com: {jt_center}")   
                if t_diff <= MAX_Y_DIFF:                 
                    slab.t_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.t_prev_y)
                    slab.t_prev_y = jt_center
                    slab.t_com = jt_center
                    slab.top_jt = jt 
                    slab.top_missing_frames = 0                  
                    matched_trans_ids.add(jt_id)
                    matched_slab_ids.add(slab.slab_id)
                    updated_in_phase_1 = True
                    logging.debug(f"Slab {slab.slab_id}: T-joint {jt_id} maintained by prediction.")            
                else:
                    if slab.top_jt_id == jt_id:
                        slab.t_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.t_prev_y)
                        slab.t_prev_y = jt_center
                        slab.t_com = jt_center
                        slab.top_jt = jt 
                        slab.top_missing_frames = 0                  
                        matched_trans_ids.add(jt_id)
                        matched_slab_ids.add(slab.slab_id)
                        updated_in_phase_1 = True
                        logging.debug(f"Slab {slab.slab_id}: T-joint {jt_id} maintained by prediction in 2nd cond. check!")                     
                    else:
                        logging.debug("Slab didn't pass any proximity check")

            if slab.bottom_jt_id == jt_id:
                b_diff = np.abs(slab.b_cur_pred-jt_center)
                logging.debug("Matched bottom jt id")
                logging.debug(f"B_diff: {b_diff}")
                logging.debug(f"Slab bottom pred: {slab.b_cur_pred}")
                logging.debug(f"Slab bottom prev: {slab.b_prev_y}")
                logging.debug(f"Slab bottom com: {slab.b_com}")
                logging.debug(f"Cur bottom com: {jt_center}")
                if b_diff <= MAX_Y_DIFF:
                    slab.b_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.b_prev_y)
                    slab.b_prev_y = jt_center
                    slab.b_com = jt_center
                    slab.bot_jt = jt  
                    slab.bottom_missing_frames = 0
                    matched_trans_ids.add(jt_id)
                    matched_slab_ids.add(slab.slab_id)
                    updated_in_phase_1 = True
                    logging.debug(f"Slab {slab.slab_id}: B-joint {jt_id} maintained by prediction.")
                else:
                    if slab.bottom_jt_id == jt_id:
                        slab.b_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.b_prev_y)
                        slab.b_prev_y = jt_center
                        slab.b_com = jt_center
                        slab.bot_jt = jt  
                        slab.bottom_missing_frames = 0
                        matched_trans_ids.add(jt_id)
                        matched_slab_ids.add(slab.slab_id)
                        updated_in_phase_1 = True
                        logging.debug(f"Slab {slab.slab_id}: B-joint {jt_id} maintained by prediction in 2nd cond. Check!")                    
                    else:
                        logging.debug("Slab didn't pass any proximity check")
            logging.debug('\n')
        logging.debug(f"Matched trans jts are: {matched_trans_ids}")
        if jt_id not in matched_trans_ids and not updated_in_phase_1:
            logging.debug("Neither bottom or top best matches could be found")
            for slab in slabs:
                if slab.status == 'inactive':
                    continue
                logging.debug(f"Slab: {slab.slab_id} and jt {jt_id}")
                l_diff, r_diff = np.inf, np.inf
                if slab.l_com is not None:
                    l_diff = np.abs(jt_center-slab.l_com)
                    logging.debug(f"Left com: {slab.l_com}")
                    logging.debug(f"Left diff: {l_diff}")
                    if jt_center < slab.l_com and l_diff < np.inf:
                        logging.debug("Center is above left jt")
                        if slab.t_com is None or l_diff < np.abs(slab.t_com-slab.l_com):
                            logging.debug("Slab top is updated")
                            matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                            matched_trans_ids.add(jt_id)
                            slab.update_top(jt_center)
                            slab.top_jt_id = jt_id
                            logging.debug('\n')
                    if jt_center > slab.l_com and l_diff < np.inf:
                        logging.debug("Center is below left jt")
                        if slab.b_com is None or l_diff < np.abs(slab.b_com-slab.l_com):
                            logging.debug("Slab bottom is updated")
                            matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                            matched_trans_ids.add(jt_id)
                            slab.update_bottom(jt_center)
                            slab.bottom_jt_id = jt_id
                            logging.debug('\n')
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        logging.debug("Best l_diff is updated")
                        best_l_diff = l_diff
                if slab.r_com is not None:
                    r_diff = np.abs(jt_center-slab.r_com)
                    logging.debug(f"Right com: {slab.r_com}")
                    logging.debug(f"Right diff: {r_diff}")
                    if jt_center < slab.r_com and r_diff < np.inf:
                        logging.debug("Center is above right jt")
                        if slab.t_com is None or r_diff < np.abs(slab.t_com-slab.r_com):
                            logging.debug("Slab top is updated")
                            matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                            matched_trans_ids.add(jt_id)
                            slab.update_top(jt_center)
                            slab.top_jt_id = jt_id
                            logging.debug('\n')
                    if jt_center > slab.r_com and r_diff < np.inf:
                        logging.debug("Center is below right jt")
                        if slab.b_com is None or r_diff < np.abs(slab.b_com-slab.r_com):
                            logging.debug("Slab bottom is updated")
                            matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                            matched_trans_ids.add(jt_id)
                            slab.update_bottom(jt_center)
                            slab.bottom_jt_id = jt_id
                            logging.debug('\n')
                    if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                        logging.debug("Best r_diff is updated")
                        best_r_diff = r_diff
                logging.debug('\n')
    return matched_slab_ids, matched_trans_ids, all_trans_ids-matched_trans_ids

def associate_trans_slabs2(slabs: list[Slab], trans_jts, MAX_Y_DIFF=60):
    # Note: may need to filter duplicate trans jts
    # Issue isn't when trans jt is new and not tracked by any slab 
    # but if new slab appears and it needs to be updated to be bottom jt for that slab
    if not slabs or not trans_jts:
        logging.debug("Either no slabs or no trans jts")
        return set(), set(), set()
    matched_slab_ids, all_trans_ids, matched_trans_ids = set(), set(), set()
    for jt in trans_jts:
        jt_id, jt_center = jt['id'], jt['center_y']
        all_trans_ids.add(jt_id)
        logging.debug(f"Trans jt {jt_id}: {jt_center}")
        best_l_diff, best_r_diff = np.inf, np.inf
        for slab in slabs:
            if slab.status == 'inactive':
                continue
            l_diff, r_diff = np.inf, np.inf
            logging.debug(f"Slab: {slab.slab_id}")
            t_diff = np.abs(slab.t_cur_pred-jt_center) if slab.t_cur_pred is not None else np.inf
            b_diff = np.abs(slab.b_cur_pred-jt_center) if slab.b_cur_pred is not None else np.inf
            # if id matches and proximity works, then if proximity but diff id, then if same id, then update trans jt to have correct
            if slab.top_jt_id == jt_id and t_diff <= MAX_Y_DIFF:
                slab.t_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.t_prev_y)
                slab.t_prev_y = jt_center
                slab.t_com = jt_center
                slab.top_jt = jt 
                slab.top_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} top-joint {jt_id} passes id and spatial checks") 
            elif slab.bottom_jt_id == jt_id and b_diff <= MAX_Y_DIFF:
                slab.b_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.b_prev_y)
                slab.b_prev_y = jt_center
                slab.b_com = jt_center
                slab.bot_jt = jt 
                slab.bottom_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} bottom-joint {jt_id} passes id and spatial checks") 
            elif t_diff <= MAX_Y_DIFF:
                slab.t_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.t_prev_y)
                slab.t_prev_y = jt_center
                slab.t_com = jt_center
                slab.top_jt = jt 
                slab.top_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} top-joint {jt_id} passes spatial check")             
            elif b_diff <= MAX_Y_DIFF:
                slab.b_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.b_prev_y)
                slab.b_prev_y = jt_center
                slab.b_com = jt_center
                slab.bot_jt = jt 
                slab.bottom_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} bottom-joint {jt_id} spatial check")  
            elif slab.top_jt_id == jt_id:
                slab.t_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.t_prev_y)
                slab.t_prev_y = jt_center
                slab.t_com = jt_center
                slab.top_jt = jt 
                slab.top_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} top-joint {jt_id} passes id check")  
            elif slab.bottom_jt_id == jt_id:
                slab.b_cur_pred = predict_next_y(current_y=jt_center, prev_y=slab.b_prev_y)
                slab.b_prev_y = jt_center
                slab.b_com = jt_center
                slab.bot_jt = jt 
                slab.bottom_missing_frames = 0                  
                matched_trans_ids.add(jt_id)
                matched_slab_ids.add(slab.slab_id)
                logging.debug(f"Slab {slab.slab_id} bottom-joint {jt_id} passes id check")  
            else:
                if slab.l_com is not None:
                    l_diff = np.abs(jt_center-slab.l_com)
                    logging.debug(f"Left com: {slab.l_com}")
                    logging.debug(f"Left diff: {l_diff}")
                    if jt_center < slab.l_com and l_diff < np.inf:
                        logging.debug("Center is above left jt")
                        if slab.t_com is None or l_diff < np.abs(slab.t_com-slab.l_com):
                            logging.debug("Slab top is updated")
                            slab.update_top(jt_center)
                            slab.top_jt_id = jt_id
                            slab.top_jt = jt  
                            slab.top_missing_frames = 0                  
                            matched_slab_ids.add(slab.slab_id) 
                            matched_trans_ids.add(jt_id)
                            logging.debug('\n')
                    if jt_center > slab.l_com and l_diff < np.inf:
                        logging.debug("Center is below left jt")
                        if slab.b_com is None or l_diff < np.abs(slab.b_com-slab.l_com):
                            logging.debug("Slab bottom is updated")
                            slab.update_bottom(jt_center)
                            slab.bottom_jt_id = jt_id
                            slab.bot_jt = jt  
                            slab.bottom_missing_frames = 0                  
                            matched_slab_ids.add(slab.slab_id) 
                            matched_trans_ids.add(jt_id)
                            logging.debug('\n')
                    if l_diff <= MAX_Y_DIFF and l_diff < best_l_diff:
                        logging.debug("Best l_diff is updated")
                        best_l_diff = l_diff
            if slab.r_com is not None:
                r_diff = np.abs(jt_center-slab.r_com)
                logging.debug(f"Right com: {slab.r_com}")
                logging.debug(f"Right diff: {r_diff}")
                if jt_center < slab.r_com and r_diff < np.inf:
                    logging.debug("Center is above right jt")
                    if slab.t_com is None or r_diff < np.abs(slab.t_com-slab.r_com):
                        logging.debug("Slab top is updated")
                        matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                        matched_trans_ids.add(jt_id)
                        slab.update_top(jt_center)
                        slab.top_jt_id = jt_id
                        logging.debug('\n')
                if jt_center > slab.r_com and r_diff < np.inf:
                    logging.debug("Center is below right jt")
                    if slab.b_com is None or r_diff < np.abs(slab.b_com-slab.r_com):
                        logging.debug("Slab bottom is updated")
                        matched_slab_ids.add(slab.slab_id) # slab didnt get updated ad valid here
                        matched_trans_ids.add(jt_id)
                        slab.update_bottom(jt_center)
                        slab.bottom_jt_id = jt_id
                        logging.debug('\n')
                if r_diff <= MAX_Y_DIFF and r_diff < best_r_diff:
                    logging.debug("Best r_diff is updated")
                    best_r_diff = r_diff
            logging.debug('\n')
        logging.debug(f"Matched trans jts are: {matched_trans_ids}")
    return matched_slab_ids, matched_trans_ids, all_trans_ids-matched_trans_ids

def create_slabs_long(unmatched_jts: dict, active_long_ids: set[int], last_id: int, slabs: list[Slab], entry_frame: int): 
    next_id = last_id
    for jt_id_1, data in unmatched_jts.items():
        is_paired = data['type'] == 'paired'
        jt_id_2 = data.get('right_id') 
        logging.debug(f"pair or not: {is_paired}")
        if jt_id_1 in active_long_ids or (jt_id_2 is not None and jt_id_2 in active_long_ids):
            logging.warning(f"Discarded creation: Joint ID {jt_id_1} or {jt_id_2} already claimed.")
            continue
        slab_args = {
            'id': next_id,
            'entry_frame': entry_frame,
            'status': 'active',
            'long_left': None,
            'long_right': None,
            'l_com': None,
            'r_com': None,
            'left_id': None,
            'right_id': None,
        }
        # Paired[left_id] = 'type', 'l_cur_y', 'r_cur_y', 'right_id', 'long_left_data', 'long_right_data'
        # Unpaired[jt_id] = 'type', 'cur_y', 'long_data', 'side'
        new_slab = None
        logging.debug("New slab CREATED")
        if is_paired:
            slab_args.update({
                'num_jts': 2,
                'left_id': jt_id_1,
                'right_id': jt_id_2,
                'l_com': data['l_cur_y'],
                'r_com': data['r_cur_y'],
                'long_left': data['long_left_data'],
                'long_right': data['long_right_data'],
            })
            new_slab = Slab(**slab_args)
        else:
            jt_side, jt_data, cur_y = data['side'], data['long_data'], data['cur_y']
            if jt_side == 'left':
                slab_args.update({
                    'num_jts': 1,
                    'left_id': jt_id_1,
                    'l_com': cur_y,
                    'long_left': jt_data,
                })
                new_slab = Slab(**slab_args)
            elif jt_side == 'right':
                slab_args.update({
                    'num_jts': 1,
                    'right_id': jt_id_1,
                    'r_com': cur_y,
                    'long_right': jt_data,
                })
                new_slab = Slab(**slab_args)
        if new_slab is not None:
            slabs.append(new_slab)
            next_id += 1 
    return slabs, next_id

def match_jts_filter(trans, l_ids, r_ids, l_centroids, r_centroids, long_ids: set[int], height: int):
    windows, matched, matched_ids = [], dict(), set()
    trans.sort(key=lambda x: x['center_y'])
    for i, tj in enumerate(trans):
        tj_center = tj['center_y']
        if not i: # if i == 0, 1st trans jts
            windows.append({'start': np.float64(0), 'end': tj_center})
        else:
            windows.append({'start': trans[i-1]['center_y'], 'end': tj_center})
    windows.append({'start': tj_center, 'end': np.float64(height)})
    for window in windows:
        start, end = window['start'], window['end']
        for i, left in enumerate(l_centroids):
            l_id, l_center = l_ids[i], left['center_y']
            for j, right in enumerate(r_centroids):
                r_id, r_center = r_ids[j], right['center_y']
                if start < r_center < end and start < l_center < end:
                    matched[l_id] = r_id
                    matched_ids.add(l_id)
                    matched_ids.add(r_id)
    return matched, list(long_ids-matched_ids)

def match_jts_overlap(l_masks, r_masks, l_ids, r_ids):
    matched = dict()
    ids = set()
    for i, sk_L in enumerate(l_masks):
        id_L = l_ids[i]
        y_set_L = set(sk_L[:, 0])
        logging.debug(f"Left id: {id_L}")
        best = {'size': -1}
        for i, sk_R in enumerate(r_masks):
            id_R = r_ids[i]
            y_set_R = set(sk_R[:, 0])
            logging.debug(f"Right id: {id_R}")
            inter_size = len(y_set_L.intersection(y_set_R))
            logging.debug(f"Size: {inter_size}")
            if best['size'] < inter_size:
                logging.debug("Inside condition")
                best = {'l_id': id_L, 'r_id': id_R, 'size': inter_size}
        if best['size'] > -1:
            logging.debug("Bigger than -1")
            matched[id_L] = {'r_id': best['r_id'], 'size': best['size']}
            logging.debug(f"{matched}")
    m = {}
    ids = set()
    sorted_candidates = sorted(
        matched.items(), 
        key=lambda item: item[1]['size'], 
        reverse=True
    )
    sorted_candidates_dict = dict(sorted_candidates)
    for id_L, candidate in sorted_candidates_dict.items():
        id_R = candidate['r_id']        
        if id_L not in ids and id_R not in ids:            
            m[id_L] = id_R
            ids.add(id_L)
            ids.add(id_R)
    logging.debug(f"IDs: {ids}")
    logging.debug(f"final pairs: {m}")
    all_ids = set(l_ids).union(set(r_ids))
    unpairs = all_ids-set(ids)
    logging.debug(f"Remaining unpaired jts: {unpairs}")
    return m, unpairs

def create_output_file(video: str) -> str:
    video_folder = Path(f'./output/'+video)
    video_folder.mkdir(exist_ok=True)
    logging.debug(f"Directory created or existed: {video_folder}")
    csv_file_path = video_folder/CSV_FILENAME
    if csv_file_path.exists():
        headers_match = False
        with open(csv_file_path, newline='', encoding='utf-8-sig') as csvfile:
            reader = csv.reader(csvfile)
            current_headers = next(reader, [])
            logging.debug(current_headers)
            if current_headers == HEADERS:
                logging.debug("CSV file verified: Headers match.")
                headers_match = True
                next_row = next(reader, [])
                if next_row:
                    with open(csv_file_path, mode='w', newline='') as csvfile:
                        writer = csv.writer(csvfile)
                        writer.writerow(HEADERS)
                        logging.debug(f"CSV file was overwritten with just headers: {csv_file_path.name}")
            else:
                logging.debug(f"Headers in {csv_file_path.name} do not match definition.")                
        if not headers_match:
            with open(csv_file_path, mode='w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(HEADERS)
                logging.debug(f"CSV file overwritten with correct headers: {csv_file_path.name}")
    else:
        with open(csv_file_path, mode='w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(HEADERS)
            logging.debug(f"CSV file created or overwritten with correct headers: {csv_file_path.name}")
    file = f'./output/{video}/{CSV_FILENAME}'
    return file

def generate_slab_row(slab: Slab, similar_x_limit_px: int=20, similar_y_limit_px: int=20, min_num_frames_for_distress: int=7) -> list[int | None]:
    distress_counts = dict()    
    unique_distresses = [] 
    for distress_dict in slab.distresses:
        cur_distress_name = distress_dict.get('class')
        cur_distress_id = distress_dict.get('id')
        cur_centroid_x_px, cur_centroid_y_px = distress_dict.get('center_x'), distress_dict.get('center')
        start_frame, end_frame = distress_dict.get('first_seen_frame'), distress_dict.get('last_seen_frame')
        logging.debug(f"Current class and id: {cur_distress_name}, {cur_distress_id}, {cur_centroid_x_px}, {cur_centroid_y_px}")
        if start_frame is None or end_frame is None:
            continue
        frame_length = np.abs(end_frame-start_frame)
        if cur_distress_name is None or cur_distress_id is None or frame_length <= min_num_frames_for_distress:
            continue
        is_duplicate = False
        for remaining_distress in unique_distresses:
            rem_distress_name =   remaining_distress.get('class')
            rem_distress_id =   remaining_distress.get('id')
            rem_centroid_x_px, rem_centroid_y_px = remaining_distress.get('center_x'), remaining_distress.get('center')
            logging.debug(f"Existing distress: {rem_distress_name}: {rem_distress_id}, {rem_centroid_x_px, rem_centroid_y_px}")
            if cur_distress_name == rem_distress_name:
                logging.debug(f"Classes are the same")
                dist_x_px = np.abs(cur_centroid_x_px-rem_centroid_x_px)
                dist_y_px = np.abs(cur_centroid_y_px-rem_centroid_x_px)
                logging.debug(f"Distance diffs: {dist_x_px, dist_y_px}")
                if (cur_distress_id == rem_distress_id) or (dist_x_px < similar_x_limit_px and dist_y_px < similar_y_limit_px):
                    logging.debug("Matched bc of same id or similar spatial proximity")
                    is_duplicate = True
                    break
        if not is_duplicate:
            logging.debug(f"Distress added")
            unique_distresses.append(distress_dict)            
            distress_counts[cur_distress_name] = distress_counts.get(cur_distress_name, 0)+1
        logging.debug('\n')
    data_row = []
    logging.debug(f"Distress count: {distress_counts}")
    for column_name in HEADERS:
        if column_name == 'slab_id':
            value = slab.slab_id
        elif column_name == 'entrance_frame':
            value = slab.entry_frame
        elif column_name == 'exit_frame':
            value = 0
            if slab.exit_frame is not None:
                value = slab.exit_frame
        elif column_name in distress_counts:
            value = distress_counts[column_name]
            logging.debug(f"There are {value} {column_name}")
        else:
            value = 0
        data_row.append(value)
    return data_row

def write_one_slab_to_csv(slab: Slab, file: str) -> None:
    with open(file, mode='a',  newline="", encoding='utf-8-sig') as csvfile:
        writer = csv.writer(csvfile)
        logging.debug(f"Slab {slab.slab_id}")
        final_row = generate_slab_row(slab)
        logging.debug(f"Row: {final_row}")
        writer.writerow(final_row)
    return None

def new_distress(slab: Slab, cur_distress: dict, x_limit: int=50, y_limit:int=50) -> dict | None:
    if not slab.distresses:
        return None
    cur_id, cur_class = cur_distress['id'], cur_distress['class']
    cur_start_frame = cur_distress['first_seen_frame']
    cur_begin_x = cur_distress.get('beg_centroid_x', cur_distress['center_x'])
    cur_begin_y = cur_distress.get('beg_centroid_y', cur_distress['center'])
    logging.debug(f"Current distress: {cur_id, cur_class}")
    logging.debug(f"Begin_x: {cur_begin_x}, begin_y: {cur_begin_y}")
    logging.debug(f"cur_start_frame: {cur_start_frame}")
    min_frame_diff = np.inf
    min_distress = None
    for distress in slab.distresses:
        slab_dis_id, slab_dis_class = distress['id'], distress['class']
        slab_x, slab_y = distress['center_x'], distress['center']
        slab_start_frame, slab_end_frame = distress['first_seen_frame'], distress['last_seen_frame']
        logging.debug(f"Slab distress: {slab_dis_id, slab_dis_class}")
        logging.debug(f"cur slab_distress_x: {slab_x}, cur slab_distress_y: {slab_y}")
        logging.debug(f"First seen slab distress frame: {slab_start_frame}")
        logging.debug(f"Last seen slab distress frame: {slab_end_frame}")
        if slab_dis_class != cur_class:
            logging.debug("Classes don't match")
            logging.debug('\n')
            continue
        is_distress_retired = distress['status'] == 'inactive'
        if is_distress_retired:
            logging.debug("slab distress is retired")
            if slab_start_frame < cur_start_frame < slab_end_frame:
                logging.debug("Overlap frames")
                diff_frame = np.abs(slab_end_frame-cur_start_frame)   
                logging.debug(f"Diff_frame: {diff_frame}")
                if diff_frame < min_frame_diff:
                    min_frame_diff = diff_frame
                    dx = np.abs(slab_x-cur_begin_x)
                    dy = np.abs(slab_y-cur_begin_y)
                    logging.debug(f"{dx, dy}")
                    if dx <= x_limit and dy <= y_limit:
                        min_distress = distress
                        logging.debug("Succeeded filtering condition")
                        logging.debug(min_distress)  
                    else:
                        logging.debug("Failed filtering condition")                  
            else: # no overlap
                logging.debug("No overlap")
                diff_frame = np.abs(slab_end_frame-cur_start_frame)
                logging.debug(f"Diff_frame: {diff_frame}")
                if diff_frame < min_frame_diff:
                    min_frame_diff = diff_frame
                    dx = np.abs(slab_x-cur_begin_x)
                    dy = np.abs(slab_y-cur_begin_y)
                    logging.debug(f"{dx, dy}")
                    if dx <= x_limit and dy <= y_limit:
                        min_distress = distress
                        logging.debug("Succeeded filtering condition")
                        logging.debug(min_distress)  
                    else:
                        logging.debug("Failed filtering condition")                  
        elif not is_distress_retired:
            logging.debug("Distress is still active")
            diff_frame = np.abs(slab_end_frame-cur_start_frame)
            logging.debug(f"Diff_frame: {diff_frame}")
            dx = np.abs(slab_x-cur_begin_x)
            dy = np.abs(slab_y-cur_begin_y)
            logging.debug(f"{dx, dy}")
            if dx <= x_limit and dy <= y_limit:
                min_distress = distress
                logging.debug("Succeeded filtering condition")
                logging.debug(min_distress)  
            else:
                logging.debug("Failed filtering condition") 
        logging.debug('\n')
    if min_distress is not None:
        logging.debug(f"Distress found: {min_distress} with min diff: {min_frame_diff}")
        return min_distress
    logging.debug("No distress matched")
    return None

def assign_distresses(distresses: dict[str, list], slabs: list[Slab], trans_exists: bool, cur_frame: int) -> None:
    if not trans_exists:
        active_slabs = [s for s in slabs if s.status == 'active']
        logging.debug("Only 1 slab in focus")
        if len(active_slabs) == 1:
            slab = active_slabs[0]
            logging.debug(f"Slab: {slab.slab_id}")
            for distress in distresses['distress']:
                center_y, center_x, d_id, d_class = distress['center'], distress['center_x'], distress['id'], distress['class']
                distress_key = (d_id, d_class)
                logging.debug(f"Distress: {d_class}: {d_id} at {center_x, center_y}")
                logging.debug(f"Key: {distress_key}")
                if distress_key in slab.distress_map:
                    logging.debug("ID in slab, distress updated")
                    cur_distress = slab.distress_map[distress_key]
                    cur_distress['status'] = 'active'
                    cur_distress['last_seen_frame'] = cur_frame
                    cur_distress['center'] = center_y
                    cur_distress['center_x'] = center_x
                    logging.debug('\n')
                    continue
                matched = new_distress(slab=slab, cur_distress=distress)
                if matched is not None:
                    logging.debug("Pot new distress matched with existing in map")
                    matched_key = matched['id'], matched['class']
                    if matched_key not in slab.distress_map:
                        matched['status'] = 'active'
                        matched['last_seen_frame'] = cur_frame
                        matched['center'] = center_y
                        matched['center_x'] = center_x
                        slab.distress_map[matched_key] = matched
                        slab.distress_map[distress_key] = matched                
                    else:                
                        cur_distress = slab.distress_map[matched_key]
                        cur_distress['status'] = 'active'
                        cur_distress['last_seen_frame'] = cur_frame
                        cur_distress['center'] = center_y
                        cur_distress['center_x'] = center_x
                        slab.distress_map[distress_key] = cur_distress                
                elif matched is None:
                    logging.debug("Assigned")
                    distress['beg_centroid_x'] =  distress['center_x']
                    distress['beg_centroid_y'] =  distress['center']
                    distress['status'] = 'active'
                    distress['last_seen_frame'] = cur_frame
                    slab.distresses.append(distress)
                    slab.distress_map[distress_key] = distress
        return None
    
    # if there are trans_jts
    for slab in slabs:
        if slab.status == 'inactive':
            continue
        logging.debug(f"Slab {slab.slab_id}")
        for distress in distresses['distress']:
            center_y, center_x = distress['center'], distress['center_x']
            d_id, d_class = distress['id'], distress['class']
            if d_id is None or d_class is None:
                logging.warning(f"Skipping missing detection: ID={d_id}, Class={d_class}")
                continue
            distress_key = (d_id, d_class)
            logging.debug(f"Distress: {d_class}: {d_id} at {center_x, center_y}")
            logging.debug(f"Frames: {distress['first_seen_frame']}-{distress['last_seen_frame']}")
            logging.debug(f"Key: {distress_key}")
            if distress_key in slab.distress_map:
                logging.debug("ID in slab, distress updated")
                cur_distress = slab.distress_map[distress_key]
                cur_distress['status'] = 'active'
                cur_distress['last_seen_frame'] = cur_frame
                cur_distress['center'] = center_y
                cur_distress['center_x'] = center_x
                logging.debug('\n')
                continue
            logging.debug("Not in slab map")
            matched = new_distress(slab=slab, cur_distress=distress)
            if matched is not None:
                logging.debug("Pot new distress matched with existing in map")
                matched_key = matched['id'], matched['class']
                if matched_key not in slab.distress_map:
                    matched['status'] = 'active'
                    matched['last_seen_frame'] = cur_frame
                    matched['center'] = center_y
                    matched['center_x'] = center_x
                    slab.distress_map[matched_key] = matched
                    slab.distress_map[distress_key] = matched                
                else:                
                    cur_distress = slab.distress_map[matched_key]
                    cur_distress['status'] = 'active'
                    cur_distress['last_seen_frame'] = cur_frame
                    cur_distress['center'] = center_y
                    cur_distress['center_x'] = center_x
                    slab.distress_map[distress_key] = cur_distress                
            elif matched is None:
                logging.debug("Not matching any slab's distresses, may be new or may not belong")
                found = False
                if slab.t_com is not None and slab.b_com is not None:
                    logging.debug("Slab has both top and bottom jts")
                    if slab.t_com < center_y < slab.b_com:
                        logging.debug("Distress between both jts")
                        found = True
                elif slab.t_com is not None and slab.b_com is None:
                    logging.debug("Slab only has top jt")
                    if slab.t_com < center_y:
                        logging.debug("Distress below top jt")
                        found = True
                elif slab.t_com is None and slab.b_com is not None:
                    logging.debug("Slab only has bottom jt")
                    if slab.b_com > center_y:
                        logging.debug("Distress above bottom jt")
                        found = True
                if found: 
                    logging.debug("Assigned")
                    distress['beg_centroid_x'] =  distress['center_x']
                    distress['beg_centroid_y'] =  distress['center']
                    distress['status'] = 'active'
                    distress['last_seen_frame'] = cur_frame
                    slab.distresses.append(distress)
                    slab.distress_map[distress_key] = distress
            logging.debug('\n')
        logging.debug('\n')
    return None

def retire_distresses(slabs: list[Slab], current_frame: int) -> None:    
    for slab in slabs:
        if slab.status == 'inactive':
            continue     
        logging.debug(f"Slab {slab.slab_id}")       
        for distress in slab.distresses:
            d_id = distress.get('id')  
            d_class = distress.get('class')          
            if distress.get('status') == 'inactive' or d_id is None:
                continue
            logging.debug(f"Distress id: {d_id}")
            frames_missed = current_frame-distress.get('last_seen_frame', 0)            
            logging.debug(f"Frames missed: {frames_missed}")
            if frames_missed > MAX_DISTRESS_MISSES:
                distress['status'] = 'inactive' 
                distress_key = (d_id, d_class)
                logging.debug(f"Distress timeout")
                if distress_key in slab.distress_map:
                    del slab.distress_map[distress_key]
                    logging.info(f"Distress {distress_key} retired and released.")
    return None

def get_slab_text_position(slab, default_x=320):
    y_coords = [v for v in [slab.t_com, slab.b_com, slab.l_com, slab.r_com] if v is not None]
    if not y_coords:
        return None  
    y_pos = int(sum(y_coords)/len(y_coords))    
    x_pos = default_x
    return (x_pos, y_pos)

def is_inside(mask_a, mask_b):
    intersection = np.count_nonzero(mask_a & mask_b)    
    smaller_area = min(np.count_nonzero(mask_a), np.count_nonzero(mask_b))
    if smaller_area == 0:
        return 0.0        
    return intersection/smaller_area

def filter_contained_jts(masks, ids):
    n = len(masks)
    indices_to_remove = set()
    for i in range(n):
        for j in range(i+1, n):
            mask_A = masks[i]
            mask_B = masks[j]
            logging.debug(f"Mask i: {ids[i]}")
            logging.debug(f"Mask j: {ids[j]}")
            overlap_ratio = is_inside(mask_A, mask_B)
            logging.debug(f"Overlap ratio: {overlap_ratio}")
            if overlap_ratio > 0.90:
                logging.info("Over 90%")
                area_a = np.count_nonzero(mask_A)
                area_b = np.count_nonzero(mask_B)
                if area_a < area_b:
                    logging.debug(f"I: {i}: {ids[i]}")
                    indices_to_remove.add(i)
                else:
                    logging.debug(f"J: {j}: {ids[j]}")
                    indices_to_remove.add(j)
    logging.debug(f"{indices_to_remove}")
    filtered_masks = [m for idx, m in enumerate(masks) if idx not in indices_to_remove]
    return filtered_masks, indices_to_remove

def get_slab_y_sort_key(slab):
    l_y = slab.l_com if slab.l_com is not None else None
    r_y = slab.r_com if slab.r_com is not None else None
    if l_y is not None and r_y is not None:
        return (l_y+r_y)/2
    elif l_y is not None:
        return l_y
    elif r_y is not None:
        return r_y
    return np.inf

# rules: frame filtering where if distress appears in 6 frames or less, discard it, and filter Pieces if out of slab long boundaries
def callback(frame: np.ndarray, frame_index: int, model, tracker: sv.ByteTrack, mask_annotator: sv.MaskAnnotator, \
             label_annotator: sv.LabelAnnotator, slabs: list[Slab], slab_id: int, slabs_written:list[int], csv_path: str):  
    logging.debug(f"Frame {frame_index}")
    print(f"Frame {frame_index}")
    detection_data = {
        'Longitudinal_joint-Left': {'centroids': [], 'masks': [], 'masks_coords': [], 'ids': [], 'lookup': dict()},
        'Longitudinal_joint-Right': {'centroids': [], 'masks': [], 'masks_coords': [], 'ids': [], 'lookup': dict()},
        'Transverse_joint': [],
        'distress': [],
    }
    # reduce frame to roi
    height = frame.shape[0]
    frame = frame[:CAR_Y_PX_LIMIT, :]
    frame = cv2.resize(src=frame, dsize=(640, 640))
    results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(ultralytics_results=results)
    detections = tracker.update_with_detections(detections=detections)
    labels = extract_distress_data(detections=detections, comb_lists=detection_data, frame_index=frame_index, model=model)
    left_jts = detection_data['Longitudinal_joint-Left']
    right_jts = detection_data['Longitudinal_joint-Right']
    trans_jts = detection_data['Transverse_joint']
    l_ids, r_ids = left_jts['ids'], right_jts['ids']
    l_coords, r_coords = left_jts['masks_coords'], right_jts['masks_coords']
    l_masks, r_masks = left_jts['masks'], right_jts['masks']
    l_lookup, r_lookup = left_jts['lookup'], right_jts['lookup']
    l_centers, r_centers = left_jts['centroids'], right_jts['centroids']
    long_ids = set(l_ids+r_ids)
    #return long jts
    if trans_jts:
        pairs, unpaired_jts = match_jts_filter(trans=trans_jts, l_ids=l_ids, r_ids=r_ids, l_centroids=l_centers, r_centroids=r_centers, 
            long_ids=long_ids, height=height)
    else:
        l_masks, l_inds = filter_contained_jts(masks=l_masks, ids=l_ids)
        r_masks, r_inds = filter_contained_jts(masks=r_masks, ids=r_ids)
        if l_inds:
            logging.debug(f"Left inds were found needed to be filtered out: {l_inds}")
            zipped_l_data = zip(l_ids, l_coords)
            filtered_l_data = [item for i, item in enumerate(zipped_l_data) if i not in l_inds]
            if filtered_l_data:
                l_ids, l_coords = zip(*filtered_l_data)
                l_ids, l_coords = list(l_ids), list(l_coords)
            else:
                l_ids, l_coords = [], []
            l_lookup = {tid: l_lookup[tid] for tid in l_ids if tid in l_lookup}
        
        if r_inds:
            logging.debug(f"Right inds were found needed to be filtered out: {r_inds}")
            zipped_r_data = zip(r_ids, r_coords)
            filtered_r_data = [item for i, item in enumerate(zipped_r_data) if i not in r_inds]
            if filtered_r_data:
                r_ids, r_coords = zip(*filtered_r_data)
                r_ids, r_coords = list(r_ids), list(r_coords)
            else:
                r_ids, r_coords = [], []
            r_lookup = {tid: r_lookup[tid] for tid in r_ids if tid in r_lookup}
        pairs, unpaired_jts = match_jts_overlap(l_masks=l_coords, r_masks=r_coords, l_ids=l_ids, r_ids=r_ids)
    long_ids = set(l_ids+r_ids)
    logging.debug(f"Matched: {pairs}")
    logging.debug(f"Unpair: {unpaired_jts}")
    all_slab_l_ids, new_jts, long_ids = associate_pairs_to_slab(paired_jts=pairs, unpaired_jts=unpaired_jts, left_lookup=l_lookup, 
        right_lookup=r_lookup, slabs=slabs, trans=trans_jts)
    logging.debug(f'\n')
    all_slab_t_ids, matched_trans_ids, unmatched_trans = associate_trans_slabs2(slabs=slabs, trans_jts=trans_jts)
    logging.debug(f'\n')
    logging.debug(f"New jts: {new_jts}")
    logging.debug(f"all slab ids: {all_slab_l_ids}")
    cur_long_ids, cur_trans_ids, filter_slab_ids = set(), set(), set()
    new_jts, ids = filter_jts_with_trans(slabs=slabs, unmatched_jts=new_jts, ids=filter_slab_ids)
    logging.debug(f"New filtered jts: {new_jts}")
    logging.debug(f"All slab ids from trans fxn {all_slab_t_ids}")
    logging.debug(f"Matched trans jts: {matched_trans_ids}")
    all_slabs_ids  = all_slab_l_ids.union(all_slab_t_ids)
    all_slabs_ids  = all_slabs_ids.union(ids)
    for slab in slabs:
        if slab.status == 'active':
            logging.debug(f"Slab {slab.slab_id}")
            if slab.slab_id is not None:
                pos = get_slab_text_position(slab)
                if pos:
                    cv2.putText(img=frame, text="Slab "+str(slab.slab_id), org=pos, fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
                        fontScale=0.7, color=(0, 255, 0), thickness=2)     
            if slab.long_left is not None and slab.left_jt_id is not None:
                cur_long_ids.add(slab.left_jt_id)
            if slab.long_right is not None and slab.right_jt_id is not None:
                cur_long_ids.add(slab.right_jt_id)
            if slab.top_jt is not None and slab.top_jt_id is not None:
                cur_trans_ids.add(slab.top_jt_id)
            if slab.bot_jt is not None and slab.bottom_jt_id is not None:
                cur_trans_ids.add(slab.bottom_jt_id)
            if slab.top_jt_id is not None and slab.top_jt_id not in matched_trans_ids:
                    logging.debug(f"slab {slab.slab_id} missing top trans jt: {slab.top_jt_id}")
                    slab.top_missing_frames += 1
            if slab.bottom_jt_id is not None and slab.bottom_jt_id not in matched_trans_ids:
                    logging.debug(f"slab {slab.slab_id} missing bt trans jt: {slab.bottom_jt_id}")
                    slab.bottom_missing_frames += 1
            if slab.top_missing_frames > MAX_JT_MISSES:
                logging.debug(f"slab {slab.slab_id} top trans jt: {slab.top_jt_id} retired due to {slab.top_missing_frames} missing frames")
                slab.update_top(new_jt=None)
                slab.top_jt_id = None
                slab.top_jt = None
            if slab.bottom_missing_frames > MAX_JT_MISSES:
                logging.debug(f"slab {slab.slab_id} bt trans jt: {slab.bottom_jt_id} retired due to {slab.bottom_missing_frames} missing frames")
                slab.update_bottom(new_jt=None)
                slab.bottom_jt_id = None
                slab.bot_jt = None  
            if slab.left_jt_id is not None and slab.left_jt_id not in long_ids:
                slab.left_missing += 1
            if slab.right_jt_id is not None and slab.right_jt_id not in long_ids:
                slab.right_missing += 1
            if slab.left_missing > MAX_JT_MISSES:
                logging.debug(f"Slab {slab.slab_id} left jt retired due to missing for {slab.left_missing} frames")
                slab.update_left(new_jt=None)
                slab.left_jt_id = None
                slab.long_left = None
            if slab.right_missing > MAX_JT_MISSES:
                logging.debug(f"Slab {slab.slab_id} right jt retired due to missing for {slab.left_missing} frames")
                slab.update_right(new_jt=None)
                slab.right_jt_id = None
                slab.long_right = None
        if slab.slab_id not in all_slabs_ids:
            slab.missing_frames += 1
            logging.debug(f"Slab {slab.slab_id} missing frames updated to {slab.missing_frames}")
        if slab.missing_frames > MAX_MISSES:
            slab.status = 'inactive'
            if slab.exit_frame is None:
                slab.exit_frame = frame_index
                if slab.slab_id not in slabs_written:
                    write_one_slab_to_csv(slab, file=csv_path) 
                    if slab.slab_id is not None:
                        slabs_written.append(slab.slab_id)
            logging.warning(f"Slab {slab.slab_id} retired due to excessive missed frames.")
    logging.debug(f"Unmatched trans jts: {unmatched_trans}")
    if new_jts:
        slabs, last_id = create_slabs_long(unmatched_jts=new_jts, active_long_ids=cur_long_ids, last_id=slab_id, slabs=slabs, 
            entry_frame=frame_index)
        if not frame_index and len(slabs) > 1:
            logging.debug("More than 1 slab and Frame 0")
            sorted_slabs = sorted(slabs, key=get_slab_y_sort_key, reverse=True)
            for i, slab in enumerate(sorted_slabs):
                slab.slab_id = i
        slab_id = last_id
    logging.debug(f"Last id {slab_id}")
    trans_exist = False if not trans_jts else True
    assign_distresses(distresses=detection_data, slabs=slabs, trans_exists=trans_exist, cur_frame=frame_index)
    retire_distresses(slabs=slabs, current_frame=frame_index)
    for slab in slabs:
        logging.debug(f"{slab}")
    logging.debug(f"\n")
    annotated_frame = mask_annotator.annotate(scene=frame.copy(), detections=detections)
    return label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels), slab_id

def main(video_path: str, start_frame: int, end_frame: int, csv_path: str) -> None:    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.error("Cannot open camera")
        return None
    # model = YOLO("./weights/best_61_20251214.pt") 
    model= YOLO("runs/segment/train-61_20260402/weights/best.pt")
    slabs, slabs_written, slab_id = [], [], 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    track, mask, label = get_annotators(fps=fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logging.debug(f"Total frames in video: {total_frames}")
    end_frame = total_frames-1
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for frame_idx in range(start_frame, end_frame+1):
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (640, 640))
        frame, slab_id = callback(frame, frame_idx, model, track, mask, label, slabs, slab_id, slabs_written, csv_path) 
        cv2.imshow('win', frame)
        k = cv2.waitKey(200) & 0xFF
        if k == ESC_KEY:
            break
    cap.release()
    return None
    
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s | %(funcName)s:%(lineno)d | %(message)s', datefmt='%H:%M',
        filename='./logs/slab_analysis_yolo.log', filemode='w', force=True)
    video_name = input("Enter video to analyze: ")
    video = './data/'+video_name
    if video not in videos:
        print(f"{video} is not part of videos to analyze, please try again")
        exit()
    csv_path = create_output_file(video_name)
    # 0-800
    # main(video, start_frame=0, end_frame=1000, csv_path=csv_path) 
    main(video, start_frame=0, end_frame=1007, csv_path=csv_path) 
