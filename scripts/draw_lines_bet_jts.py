import cv2
import numpy as np
import supervision as sv
from ultralytics.models import YOLO
from skimage.measure import find_contours, approximate_polygon
MODEL_PATH = './weights/best_61_20251214.pt'
VIDEO_PATH = './data/GX010065.MP4'
Y_SEARCH_LIMIT = 280 
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()
tracker = sv.ByteTrack()
label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
mask_annotator = sv.MaskAnnotator(opacity=0.4)

# MIDPT = 322
def draw_joint_lines(frame: np.ndarray, left_points: np.ndarray, right_points: np.ndarray) -> np.ndarray:
    if left_points.size == 0 or right_points.size == 0:
        return frame
    potential_matches = []
    for left_idx, (xl, yl) in enumerate(left_points):
        for right_idx, (xr, yr) in enumerate(right_points):
            y_dist = np.abs(yl-yr)
            print(xl, xr)
            print(xl+(xr-xl)//2)
            if y_dist <= Y_SEARCH_LIMIT:
                potential_matches.append((y_dist, left_idx, right_idx))
    if not potential_matches:
        print("Total paired lines (Optimal Match): 0 (No matches within Y limit)")
        return frame
    potential_matches.sort(key=lambda x: x[0]) 
    paired_lines = []
    left_used = np.zeros(len(left_points), dtype=bool)
    right_used = np.zeros(len(right_points), dtype=bool) 
    for y_dist, left_idx, right_idx in potential_matches:
        if not left_used[left_idx] and not right_used[right_idx]:
            left_used[left_idx] = True
            right_used[right_idx] = True
            xl, yl = left_points[left_idx]
            xr, yr = right_points[right_idx]
            draw_y = max(int(yl), int(yr))
            paired_lines.append((int(xl), draw_y, int(xr), draw_y))
    for xl, yl, xr, yr in paired_lines:
        width = np.abs(xr-xl)
        color = (255, 255, 0)
        cv2.line(frame, (xl, yl), (xr, yr), color, 2)
        cv2.putText(
            img=frame, text=f"{width:.1f} px ({int(xl)} / {int(xr)})", org=(xl+(xr-xl)//2 -20, yl-10), 
            fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA
        )
        midpoint_x = xl+(xr-xl)//2
        # width//2
        cv2.putText(
            img=frame, text=f"{midpoint_x}", org=(xl+(xr-xl)//2-10, yl-20), 
            fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA
        )
    return frame

def process_frame(frame: np.ndarray, frame_index: int) -> np.ndarray:
    results = model(frame, verbose=False, agnostic_nms=True)[0]
    detections = sv.Detections.from_ultralytics(results) 
    detections = tracker.update_with_detections(detections) 
    labels = []
    left_points, right_points = [], []
    print(f"Frame: {frame_index}")
    if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
        for i in range(len(detections)):
            if detections.tracker_id[i] is None:
                 continue
            track_id = detections.tracker_id[i]
            class_id = detections.class_id[i]
            mask = detections.mask[i]
            name = model.names[class_id]
            labels.append(f"ID {track_id}, {name}")
            if name in ['Longitudinal_joint-Left', 'Longitudinal_joint-Right']:
                contours = find_contours(mask) 
                if not contours:
                    continue
                simplified_contour = approximate_polygon(contours[0], tolerance=2)
                max_y_index = np.argmax(simplified_contour[:, 0])
                center_y, center_x = simplified_contour[max_y_index]
                point = np.array([int(center_x), int(center_y)]) 
                if name == 'Longitudinal_joint-Left':
                    left_points.append(point)
                else:
                    right_points.append(point)
    left_points_np = np.array(left_points) if left_points else np.empty((0, 2))
    right_points_np = np.array(right_points) if right_points else np.empty((0, 2))
    annotated_frame = frame.copy()
    annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels) 
    if left_points_np.size > 0 or right_points_np.size > 0:
        annotated_frame = draw_joint_lines(annotated_frame, left_points_np, right_points_np) 
    return annotated_frame

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error opening video file: {VIDEO_PATH}")
        return
    frame_index = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 640)) 
        processed_frame = process_frame(frame, frame_index)
        cv2.imshow("Annotated Video", processed_frame) 
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q') or key == 27:
            break
        frame_index += 1
    cap.release()
    cv2.destroyAllWindows()
    print("Video processing finished.")

if __name__ == "__main__":
    main()