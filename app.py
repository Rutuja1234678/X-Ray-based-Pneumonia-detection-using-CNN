import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("pneumonia_detector.keras")

# App title
st.title("🩺 Pneumonia Detection from Chest X-Ray")
st.markdown("Upload a chest X-ray image and get the prediction.")

# File uploader
uploaded_file = st.file_uploader("Choose an X-ray image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open and display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-Ray", use_column_width=True)

    # Preprocess image
    img = image.resize((150, 150))   # Resize to model input size
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Predict
    prediction = model.predict(img_array)[0][0]

    # Show result
    if prediction > 0.5:
        st.error("Prediction: Pneumonia 😷")
    else:
        st.success("Prediction: Normal ✅")
