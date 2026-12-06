
import cv2
import numpy as np
import tensorflow as tf
import os

# -----------------------------------
# 1. SET PROJECT PATHS
# -----------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "emotion_model.h5"
)

# -----------------------------------
# 2. EMOTION LABELS
# -----------------------------------

emotions = [
    'Angry',
    'Disgust',
    'Fear',
    'Happy',
    'Neutral',
    'Sad',
    'Surprise'
]

IMG_SIZE = 48

# -----------------------------------
# 3. CHECK AND LOAD MODEL
# -----------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Emotion model not found: {MODEL_PATH}"
    )

print("Loading Emotion Detection Model...")

emotion_model = tf.keras.models.load_model(MODEL_PATH)

print("Emotion model loaded successfully!")

# -----------------------------------
# 4. LOAD HAAR CASCADE FACE DETECTOR
# -----------------------------------

cascade_path = (
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise FileNotFoundError(
        "Could not load Haar Cascade face detector."
    )

print("Face detector loaded successfully!")

# -----------------------------------
# 5. START WEBCAM
# -----------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open webcam. Check your camera connection."
    )

print("Emotion Detection Webcam Started!")
print("Press Q to quit.")

# -----------------------------------
# 6. REAL-TIME EMOTION DETECTION
# -----------------------------------

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Failed to capture webcam frame.")
            break

        # Mirror webcam frame
        frame = cv2.flip(frame, 1)

        # Convert frame to grayscale
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Process each detected face
        for (x, y, w, h) in faces:

            face = gray[y:y+h, x:x+w]

            # Resize face image
            face = cv2.resize(
                face,
                (IMG_SIZE, IMG_SIZE)
            )

            # Normalize image
            face = face.astype("float32") / 255.0

            # Reshape for CNN model
            face = np.reshape(
                face,
                (1, IMG_SIZE, IMG_SIZE, 1)
            )

            # Predict emotion
            prediction = emotion_model.predict(
                face,
                verbose=0
            )

            class_index = int(np.argmax(prediction))

            if class_index < len(emotions):

                emotion = emotions[class_index]

                confidence = float(
                    np.max(prediction)
                ) * 100

            else:
                emotion = "Unknown"
                confidence = 0.0

            # Draw rectangle around face
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (255, 0, 0),
                2
            )

            # Display emotion and confidence
            label = f"{emotion}: {confidence:.1f}%"

            cv2.putText(
                frame,
                label,
                (x, max(y-10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Display webcam output
        cv2.imshow(
            "Human Emotion Detection",
            frame
        )

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    # Release webcam
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print("Emotion Detection Webcam Closed.")
