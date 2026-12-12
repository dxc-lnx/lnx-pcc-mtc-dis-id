import cv2

def show_xy(event, x, y, flags, param):
    frame = param 
    global overlay    
    if event == cv2.EVENT_MOUSEMOVE:
        overlay = frame.copy()
        text = f"({x}, {y})"
        cv2.putText(overlay, text, (x + 10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)
        cv2.circle(overlay, (x, y), 3, (0, 0, 255), -1)

    elif event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked Coordinate: x={x}, y={y}")

img_path = 'GX010202_2025-11-02_frame0123.jpg'
frame = cv2.imread(img_path)
if frame is None:
    print(f"Error: Could not load image {img_path}")
    exit()
frame = cv2.resize(frame, (640, 640))
overlay = frame.copy()
cv2.namedWindow("debug")
cv2.setMouseCallback("debug", show_xy, param=frame)

while True:
    cv2.imshow("debug", overlay)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break
cv2.destroyAllWindows()
