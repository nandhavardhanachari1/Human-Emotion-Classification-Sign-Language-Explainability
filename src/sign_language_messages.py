import cv2
import mediapipe as mp
import time

# --------------------------
# Initialize Mediapipe Hands
# --------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,        # detect one hand
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --------------------------
# Gesture Dictionary
# --------------------------
# Finger order: Thumb, Index, Middle, Ring, Pinky
GESTURE_MESSAGES = {
    (0,1,1,1,1): "HELLO / PLEASE / THANK YOU",
    (1,0,0,0,0): "SORRY / I NEED HELP",
    (0,1,1,0,0): "HOW ARE YOU",
    (1,0,1,1,1): "I AM FINE",
    (1,0,0,0,1): "CALL DOCTOR / I AM THIRSTY",
    (0,1,0,0,0): "WHAT IS YOUR NAME",
}

# --------------------------
# Function to check fingers
# --------------------------
def fingers_up(hand_landmarks):
    tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
    fingers = []

    # Thumb
    if hand_landmarks.landmark[tip_ids[0]].x < hand_landmarks.landmark[tip_ids[0]-1].x:
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Fingers
    for id in range(1,5):
        if hand_landmarks.landmark[tip_ids[id]].y < hand_landmarks.landmark[tip_ids[id]-2].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return tuple(fingers)

# --------------------------
# Open Webcam
# --------------------------
cap = cv2.VideoCapture(0)
p_time = 0

while True:
    success, img = cap.read()
    if not success:
        break
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)
    
    message = ""
    
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            finger_pattern = fingers_up(handLms)
            if finger_pattern in GESTURE_MESSAGES:
                message = GESTURE_MESSAGES[finger_pattern]
            else:
                message = "Unknown Gesture"
    
    # Display Message
    cv2.rectangle(img, (0,0), (640,50), (0,0,0), -1)
    cv2.putText(img, message, (10,35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # FPS
    c_time = time.time()
    fps = 1 / (c_time - p_time)
    p_time = c_time
    cv2.putText(img, f'FPS: {int(fps)}', (500,35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    
    cv2.imshow("Sign Language Detection", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
