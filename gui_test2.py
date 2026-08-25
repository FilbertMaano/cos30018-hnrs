"For testing only, delete this file after testing is complete."
"Run it with streamlit run gui_test2.py"

import streamlit as st
from PIL import Image

st.title("GUI Test")
uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])
if uploaded_file:
    img = Image.open(uploaded_file)
    st.image(img, width=200)