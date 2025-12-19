import cv2

def draw_activity(image, activity_name, color=(0, 255, 0), info=None):
    """
    Draws the main activity label on the image.
    """
    h, w = image.shape[:2]
    # Draw top banner
    cv2.rectangle(image, (0, 0), (w, 60), color, -1)
    text = f"Activity: {activity_name}"
    cv2.putText(image, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    
    if info:
        sub_text = str(info)
        cv2.putText(image, sub_text, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def draw_bbox(image, box, label=None, color=(255, 0, 0)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def draw_landmarks(image, landmarks, color=(0, 255, 255)):
    h, w = image.shape[:2]
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), 1, color, -1)
