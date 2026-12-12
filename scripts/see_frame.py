import cv2
import supervision as sv 
import numpy as np
from ultralytics.models import YOLO
# from ultralytics import YOLO
videos = ['./data/GX010038.MP4', './data/GX010039.MP4', './data/GX010065.MP4', './data/GX010066.MP4', './data/GX010067.MP4']
tracker = sv.ByteTrack(frame_rate=119, track_activation_threshold=0.5, minimum_consecutive_frames=1, lost_track_buffer=200, minimum_matching_threshold=0.9)
# tracker = sv.ByteTrack(frame_rate=119)

def is_inside(mask_a, mask_b):
    intersection = np.count_nonzero(mask_a & mask_b)    
    smaller_area = min(np.count_nonzero(mask_a), np.count_nonzero(mask_b))
    if smaller_area == 0:
        return 0.0        
    return intersection/smaller_area

def show_frame_with_detections(video_path, frame_number):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if frame_number >= total_frames:
        print(f"Frame {frame_number} is beyond video length {total_frames}")
        cap.release()
        return
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    if not ret:
        print(f"Failed to read frame {frame_number}")
        cap.release()
        return
    model = YOLO("../weights/best_61_20251214.pt") 
    frame = cv2.resize(frame, (640, 640))
    results = model.predict(source=frame, agnostic_nms=True, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)   
    detections = tracker.update_with_detections(detections)
    labels, class_list, track_list, confidences = [], [], [], []
    masks = dict()
    masks['Longitudinal_joint-Left'] = []
    masks['Longitudinal_joint-Right'] = []
    if detections.tracker_id is not None and detections.class_id is not None and detections.mask is not None and \
        detections.confidence is not None:
        for i in range(len(detections.tracker_id)):
            class_id = detections.class_id[i]
            name = model.names[class_id]
            track_id = detections.tracker_id[i]
            mask = detections.mask[i]
            confidence = detections.confidence[i]
            label = f"ID: {track_id} {name}"
            labels.append(label)
            class_list.append(name)
            track_list.append(track_id)
            confidences.append(confidence)
            if name == 'Longitudinal_joint-Left':
                masks[name].append({'id': track_id, 'mask': mask})
            elif name == 'Longitudinal_joint-Right':
                masks[name].append({'id': track_id, 'mask': mask})
    for i in range(len(confidences)):
        print(labels[i])
    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator(text_scale=0.3, text_thickness=1, text_padding=5, text_position=sv.Position.CENTER)
    frame = mask_annotator.annotate(scene=frame, detections=detections)
    frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
    cv2.imshow(f'win', frame)
    cv2.waitKey(0)  
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    video = input("Enter video: ")
    video_path = './data/'+video
    if video_path not in videos:
        print(f"{video} is not part of videos to analyze, please try again")
        exit()
    frame_number = int(input("Enter frame: "))
    show_frame_with_detections(video_path, frame_number)