import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.title("Emotion & Sign Language Detection")

emotion_model = tf.keras.models.load_model("models/emotion_model.h5")
sign_model = tf.keras.models.load_model("models/sign_language_model.h5")

emotions = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
sign_labels = sorted(os.listdir("data/sign_language"))

img = st.file_uploader("Upload Image", type=["jpg","png"])

if img:
    image = Image.open(img)
    st.image(image)

    img_arr = np.array(image.resize((64,64))) / 255.0
    img_arr = img_arr.reshape(1,64,64,3)

    sign = sign_labels[np.argmax(sign_model.predict(img_arr))]
    st.success(f"Sign Prediction: {sign}")
