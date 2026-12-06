import cv2
import mediapipe as mp
import time

# -----------------------------
# MediaPipe Hand Detector
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -----------------------------
# Simple Gesture → Message Map
# (Rule-based for demo & clarity)
# -----------------------------
GESTURE_MESSAGES = {
    "OPEN": "HELLO",
    "FIST": "THANK YOU",
    "POINT": "HELP",
    "TWO": "HOW ARE YOU",
    "THREE": "I AM FINE"
}

def detect_gesture(landmarks):
    """Basic finger counting logic"""
    fingers = []

    # Thumb
    fingers.append(landmarks[4].x < landmarks[3].x)

    # Other fingers
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        fingers.append(landmarks[tip].y < landmarks[pip].y)

    count = fingers.count(True)

    if count == 0:
        return "FIST"
    elif count == 1:
        return "POINT"
    elif count == 2:
        return "TWO"
    elif count == 3:
        return "THREE"
    elif count >= 4:
        return "OPEN"
    return "UNKNOWN"


# -----------------------------
# Webcam Start
# -----------------------------
cap = cv2.VideoCapture(0)

print("📷 Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    message = ""

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                handLms,
                mp_hands.HAND_CONNECTIONS
            )

            # Bounding box
            h, w, _ = frame.shape
            x_list = [int(lm.x * w) for lm in handLms.landmark]
            y_list = [int(lm.y * h) for lm in handLms.landmark]

            xmin, xmax = min(x_list), max(x_list)
            ymin, ymax = min(y_list), max(y_list)

            cv2.rectangle(
                frame,
                (xmin - 20, ymin - 20),
                (xmax + 20, ymax + 20),
                (0, 255, 0),
                2
            )

            gesture = detect_gesture(handLms.landmark)
            message = GESTURE_MESSAGES.get(gesture, gesture)

    # Show message
    cv2.putText(
        frame,
        f"Message: {message}",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        3
    )

    cv2.imshow("Sign Language - Hand Only", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
