import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image

# -----------------------------
# CONFIG
# -----------------------------
CLASS_NAMES = ['glioma', 'meningioma', 'no_tumor', 'pituitary']

@st.cache_resource
def load_model(path):
    model = tf.keras.models.load_model(path)
    return model

# Sidebar for model choice
st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["MobileNetV2 (Fine-tuned)", "Custom CNN (Baseline)"]
)
MODEL_PATH = "models/mobilenetv2_finetuned.keras" if "MobileNet" in model_choice else "models/custom_cnn.keras"
model = load_model(MODEL_PATH)

st.sidebar.markdown("### 📈 Model Performance")
st.sidebar.write("**MobileNetV2:** 87.2% accuracy")
st.sidebar.write("**Custom CNN:** 76.5% accuracy")

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="🧠 Brain Tumor Classifier", layout="centered")

st.title("🧠 Brain Tumor MRI Classifier")
st.caption("Upload an MRI brain scan to detect tumor type using a deep learning model.")

uploaded_file = st.file_uploader("📤 Upload an MRI image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("❌ Invalid image file. Please upload a valid MRI image.")
        st.stop()

    st.image(image, caption="Uploaded MRI Image", use_container_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    with st.spinner("🔍 Analyzing MRI image..."):
        preds = model.predict(img_array)

    predicted_class = CLASS_NAMES[np.argmax(preds)]
    confidence = np.max(preds) * 100

    # Output
    st.markdown("### 🔍 Prediction Result")
    st.success(f"**Tumor Type:** {predicted_class}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Probabilities
    st.markdown("### 📊 Class Probabilities")
    probs = {cls: float(p) for cls, p in zip(CLASS_NAMES, preds[0])}
    prob_df = pd.DataFrame(probs.items(), columns=["Class", "Probability"])
    st.bar_chart(prob_df.set_index("Class"))
else:
    st.info("👆 Please upload an MRI image to get a prediction.")
