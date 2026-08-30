import streamlit as st
from PIL import Image
import numpy as np

st.title("Handwritten Number Recognition System (HNRS)")
st.write("Upload an image of a handwritten digit to test the interface.")


model_choice = st.selectbox(
    "Choose a model",
    ["Logistic Regression", "KNN", "SVM (HOG)", "Naive Bayes"],
)


uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")  # grayscale
    st.image(img, caption="Uploaded image", width=200)

   
    img_resized = img.resize((28, 28))
    img_array = np.array(img_resized)

    st.write(f"Selected model: **{model_choice}**")
    st.write(f"Preprocessed shape: {img_array.shape}")

    
    st.info("Prediction not yet connected — plug in a trained model here.")
else:
    st.write("No image uploaded yet.")