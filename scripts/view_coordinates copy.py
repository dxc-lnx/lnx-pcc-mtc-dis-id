import cv2

def show_xy(event, x, y, flags, param):
    global overlay
    overlay = frame.copy()
    if event == cv2.EVENT_MOUSEMOVE:
        text = f"({x}, {y})"
        cv2.putText(overlay, text, (x+10, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.circle(overlay, (x, y), 3, (0, 0, 255), -1)

cap = cv2.VideoCapture('./data/GX010065.MP4')
frame_index = int(input("Enter frame: "))
if not cap.isOpened():
    print("Cannot open camera")
    exit()
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
ret, frame = cap.read()
if not ret:
    print("Can't receive frame (stream end?). Exiting ...")
    exit()
frame = cv2.resize(frame, (640, 640))
cap.release()
overlay = frame.copy()
cv2.namedWindow("debug")
cv2.setMouseCallback("debug", show_xy)
while True:
    cv2.imshow("debug", overlay)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

cv2.destroyAllWindows()