import streamlit as st
import cv2
import joblib
import numpy as np
from skimage.feature import hog
from PIL import Image

# Load Model
model = joblib.load("pneumonia_model.joblib")

st.title("🩺 Pneumonia Detection")

uploaded_file = st.file_uploader("Upload Chest X-ray", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    image = np.array(image)

    image = cv2.resize(image, (128,128))

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    feature = hog(
        image,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2)
    )

    feature = feature.reshape(1,-1)

    prediction = model.predict(feature)

    if prediction[0] == 0:
        st.success("✅ NORMAL")
    else:
        st.error("⚠️ PNEUMONIA")