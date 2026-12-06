
import cv2
import numpy as np
import tensorflow as tf
import os

# Get the project folder location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model and dataset paths
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "sign_language_model.h5"
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "data",
    "sign_language"
)

IMG_SIZE = 64

# Check whether model exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

# Check whether dataset folder exists
if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

# Load trained model
print("Loading Sign Language Model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names from dataset folders
class_names = sorted([
    folder for folder in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, folder))
])

if not class_names:
    raise ValueError("No class folders found in the dataset.")

print("Classes:", class_names)

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot open webcam. Check your camera connection."
    )

print("Sign Language Webcam Started")
print("Show a hand gesture to the camera.")
print("Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture webcam frame.")
            break

        # Flip frame for mirror-like display
        frame = cv2.flip(frame, 1)

        # Prepare image for model
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        # Predict sign language class
        prediction = model.predict(img, verbose=0)

        class_index = int(np.argmax(prediction))

        # Check model output against class names
        if class_index < len(class_names):
            label = class_names[class_index]
            confidence = float(np.max(prediction)) * 100
        else:
            label = "Unknown"
            confidence = 0.0

        # Display prediction
        text = f"Prediction: {label} ({confidence:.1f}%)"

        cv2.putText(
            frame,
            text,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Sign Language Detection", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Sign Language Webcam Closed.")
