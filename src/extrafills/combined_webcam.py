
import cv2
import os
import numpy as np
import tensorflow as tf

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

EMOTION_MODEL_PATH = os.path.join(
    SRC_DIR, "models", "emotion_model.h5"
)

SIGN_MODEL_PATH = os.path.join(
    SRC_DIR, "models", "sign_language_model.h5"
)

DATASET_PATH = os.path.join(
    BASE_DIR, "data", "sign_language"
)

# ==========================================
# 2. EMOTION AND SIGN LABELS
# ==========================================

emotions = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise'
]

if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Sign language dataset not found: {DATASET_PATH}"
    )

sign_labels = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

if not sign_labels:
    raise ValueError("No sign language classes found.")

# ==========================================
# 3. LOAD BOTH TRAINED MODELS
# ==========================================

print("Loading Emotion Detection Model...")

emotion_model = tf.keras.models.load_model(
    EMOTION_MODEL_PATH
)

print("Emotion Model Loaded!")

print("Loading Sign Language Model...")

sign_model = tf.keras.models.load_model(
    SIGN_MODEL_PATH
)

print("Sign Language Model Loaded!")

print("Sign Classes:", sign_labels)

# ==========================================
# 4. LOAD FACE DETECTION CLASSIFIER
# ==========================================

cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise FileNotFoundError(
        "Could not load Haar Cascade face detector."
    )

# ==========================================
# 5. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Webcam not detected. Check your camera."
    )

print("\n===================================")
print(" HUMAN EMOTION + SIGN DETECTION")
print("===================================")
print("Show your face and hand gesture.")
print("Press Q to quit.")

# ==========================================
# 6. COMBINED REAL-TIME DETECTION
# ==========================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Unable to capture webcam frame.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Convert frame to grayscale for face detection
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # ----------------------------------
        # EMOTION DETECTION
        # ----------------------------------

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        emotion_text = "Emotion: No Face"

        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            face = cv2.resize(
                face,
                (48, 48)
            )

            face = face.astype("float32") / 255.0

            face = face.reshape(
                1, 48, 48, 1
            )

            emotion_prediction = emotion_model.predict(
                face,
                verbose=0
            )

            emotion_index = int(
                np.argmax(emotion_prediction)
            )

            if emotion_index < len(emotions):

                emotion = emotions[emotion_index]

                emotion_confidence = float(
                    np.max(emotion_prediction)
                ) * 100

                emotion_text = (
                    f"Emotion: {emotion} "
                    f"({emotion_confidence:.1f}%)"
                )

            else:
                emotion_text = "Emotion: Unknown"

            # Draw face rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (255, 0, 0),
                2
            )

            # Display emotion above face
            cv2.putText(
                frame,
                emotion_text,
                (x, max(y-10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

        # ----------------------------------
        # SIGN LANGUAGE DETECTION
        # ----------------------------------

        sign_img = cv2.resize(
            frame,
            (64, 64)
        )

        sign_img = sign_img.astype("float32") / 255.0

        sign_img = sign_img.reshape(
            1, 64, 64, 3
        )

        sign_prediction = sign_model.predict(
            sign_img,
            verbose=0
        )

        sign_index = int(
            np.argmax(sign_prediction)
        )

        if sign_index < len(sign_labels):

            sign = sign_labels[sign_index]

            sign_confidence = float(
                np.max(sign_prediction)
            ) * 100

            sign_text = (
                f"Sign: {sign} "
                f"({sign_confidence:.1f}%)"
            )

        else:
            sign_text = "Sign: Unknown"

        # ----------------------------------
        # DISPLAY BOTH RESULTS
        # ----------------------------------

        # Emotion information panel
        cv2.putText(
            frame,
            emotion_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # Sign language information panel
        cv2.putText(
            frame,
            sign_text,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Main window
        cv2.imshow(
            "Human Emotion and Sign Language Detection",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nCombined Detection Stopped.")
