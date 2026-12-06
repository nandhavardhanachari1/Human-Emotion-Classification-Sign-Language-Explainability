import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load trained model
model = tf.keras.models.load_model("models/sign_language_model.h5")

# Class labels (auto from folder names)
CLASS_NAMES = sorted(os.listdir("data/sign_language"))

# Image path (CHANGE IMAGE NAME ONLY)
IMG_PATH = "test_sign.jpg"   # put test image in project root

IMG_SIZE = (64, 64)

# Load & preprocess image
img = image.load_img(IMG_PATH, target_size=IMG_SIZE)
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
predictions = model.predict(img_array)
predicted_class = CLASS_NAMES[np.argmax(predictions)]
confidence = np.max(predictions) * 100

print("✅ Predicted Sign:", predicted_class)
print("🎯 Confidence:", f"{confidence:.2f}%")
