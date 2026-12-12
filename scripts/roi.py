import cv2
import supervision as sv
from ultralytics.models import YOLO
import numpy as np

CAR_Y_PX_LIMIT = 580
ESC_KEY = 27
tracker = sv.ByteTrack(frame_rate=119, track_activation_threshold=0.5, minimum_consecutive_frames=1, lost_track_buffer=200, minimum_matching_threshold=0.9)
img_path = './GX010202_2025-11-02_frame0001.jpg'
frame = cv2.imread(img_path)
if frame is None:
    print(f"Error: Could not load image {img_path}")
    exit()
model = YOLO("./weights/best_61_20251214.pt") 
frame = cv2.resize(src=frame, dsize=(640, 640))
option = int(input("Enter option: "))
match option:
    case 1:
        results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(ultralytics_results=results)
        detections = tracker.update_with_detections(detections=detections)
        labels, class_list, track_list = [], [], []
        if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
            has_car = np.ones(len(detections), dtype=bool)
            for i in range(len(detections.tracker_id)):
                class_id = detections.class_id[i]
                name = model.names[class_id]
                track_id = detections.tracker_id[i]
                mask = detections.mask[i]
                centroid = np.mean(np.argwhere(mask), axis=0)
                center_y, center_x = centroid[0], centroid[1]
                if center_y >= CAR_Y_PX_LIMIT:
                    has_car[i] = False
                    continue
                label = f"ID: {track_id} {name}"
                labels.append(label)
                class_list.append(name)
                track_list.append(track_id)
                print(label)
        if detections is not None:
            detections = detections[has_car]
            assert isinstance(detections, sv.Detections)
            mask_annotator = sv.MaskAnnotator()
            label_annotator = sv.LabelAnnotator(text_scale=0.3, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
            frame = mask_annotator.annotate(scene=frame, detections=detections)
            frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
    case 2:
        frame = frame[:CAR_Y_PX_LIMIT, :]
        results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(ultralytics_results=results)
        detections = tracker.update_with_detections(detections=detections)
        labels, class_list, track_list = [], [], []
        if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
            for i in range(len(detections.tracker_id)):
                class_id = detections.class_id[i]
                name = model.names[class_id]
                track_id = detections.tracker_id[i]
                mask = detections.mask[i]
                label = f"ID: {track_id} {name}"
                labels.append(label)
                class_list.append(name)
                track_list.append(track_id)
                print(label)
        mask_annotator = sv.MaskAnnotator()
        label_annotator = sv.LabelAnnotator(text_scale=0.3, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
        frame = mask_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
    case 3:
        #3. Mask frame by setting stuff outside ROI as black and then have model predict on that frame
        # DO NOT USE
        frame[CAR_Y_PX_LIMIT:, :] = 0
        results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(ultralytics_results=results)
        detections = tracker.update_with_detections(detections=detections)
        labels, class_list, track_list = [], [], []
        if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
            for i in range(len(detections.tracker_id)):
                class_id = detections.class_id[i]
                name = model.names[class_id]
                track_id = detections.tracker_id[i]
                mask = detections.mask[i]
                label = f"ID: {track_id} {name}"
                labels.append(label)
                class_list.append(name)
                track_list.append(track_id)
                print(label)
        mask_annotator = sv.MaskAnnotator()
        label_annotator = sv.LabelAnnotator(text_scale=0.3, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
        frame = mask_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
    case 4:
        frame = frame[:CAR_Y_PX_LIMIT, :]
        frame = cv2.resize(src=frame, dsize=(640, 640))
        results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(ultralytics_results=results)
        detections = tracker.update_with_detections(detections=detections)
        labels, class_list, track_list = [], [], []
        if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None:
            for i in range(len(detections.tracker_id)):
                class_id = detections.class_id[i]
                name = model.names[class_id]
                track_id = detections.tracker_id[i]
                mask = detections.mask[i]
                label = f"ID: {track_id} {name}"
                labels.append(label)
                class_list.append(name)
                track_list.append(track_id)
                print(label)
        mask_annotator = sv.MaskAnnotator()
        label_annotator = sv.LabelAnnotator(text_scale=0.3, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
        frame = mask_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
print(frame.shape)
cv2.imshow("debug", frame)
k = cv2.waitKey(0) & 0xFF
if k == ESC_KEY:
    exit()
