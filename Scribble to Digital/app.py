import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image
from utils import enhance_image, extract_text
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key="AIzaSyDFPkeiZZWKV63U_Xse1Mk36O7KhTq_0PQ")

model = genai.GenerativeModel("models/gemini-2.5-flash")


def clean_and_structure_text(raw_text):
    prompt = f"""
    Clean this OCR text.
    Correct spelling and grammar.
    Separate notes and tasks.

    Text:
    {raw_text}

    Format:

    Cleaned Notes:
    ...

    To-Do List:
    ...
    """
    response = model.generate_content(prompt)
    return response.text

st.title("✍️ Scribble to Digital")
st.write("Convert messy handwritten notes into structured digital content.")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("📄 Upload Notes")

with col2:
    st.info("🧠 Smart Correction")

with col3:
    st.info("✅ To-Do Extraction")

uploaded_file = st.file_uploader(
    "Upload Handwritten Notes Image",
    type=["jpg", "png", "jpeg"]
)

clean_text = "" 

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.sidebar.subheader("Image Settings")

    enhancement_mode = st.sidebar.selectbox(
        "Enhancement Mode",
        ["binary", "balanced", "none"],
        index=0,
        help="Try 'balanced' or 'none' if OCR output is messy"
    )

    if st.button("Convert to Digital ✨"):
        with st.spinner("Processing..."):

            img_array = np.array(image)

            if enhancement_mode == "binary":
                enhanced = enhance_image(img_array)

            elif enhancement_mode == "balanced":
                gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
                enhanced = cv2.GaussianBlur(gray, (5,5), 0)

            else:
                enhanced = img_array


            st.subheader("🧹 Enhanced Image")
            st.image(enhanced, use_column_width=True)
        
            raw_text = extract_text(enhanced).strip()

            st.subheader("📜 Extracted Raw Text")
            st.text_area("OCR Output", raw_text, height=150)

            clean_text = clean_and_structure_text(raw_text)

            st.subheader("✨ Cleaned & Structured Output")
            st.write(clean_text)

if clean_text:
    st.download_button(
        label="Download Text",
        data=clean_text,
        file_name="digital_notes.txt",
        mime="text/plain"
    )