
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

st.set_page_config(
    page_title="Intel Image Classification",
    page_icon="🌍",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102a56, #174e83);
}
[data-testid="stSidebar"] * {
    color: white;
}
.header {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}
.header h1 {
    color: white;
    margin: 0;
}
.header p {
    color: #d9eaf2;
    margin-top: 8px;
}
.result-card {
    background: white;
    padding: 25px;
    border-radius: 14px;
    border: 1px solid #e1e7ef;
}
.result-class {
    font-size: 30px;
    font-weight: bold;
    color: #176b87;
    text-transform: capitalize;
}
</style>
""", unsafe_allow_html=True)

CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "intel_mobilenet_savedmodel"
)

@st.cache_resource
def load_model():
    return tf.saved_model.load(str(MODEL_PATH))

model = load_model()
infer = model.signatures["serving_default"]

# Sidebar
with st.sidebar:
    st.title("🌍 Intel AI")
    st.markdown("---")

    st.subheader("Project Information")
    st.write("**Model:** MobileNetV2")
    st.write("**Dataset:** Intel Natural Scenes")
    st.write("**Input Size:** 224 × 224")
    st.write("**Categories:** 6")

    st.markdown("---")
    st.subheader("Available Categories")

    for name in CLASS_NAMES:
        st.write("•", name.capitalize())

# Header
st.markdown("""
<div class="header">
    <h1>🌍 Intel Image Classification</h1>
    <p>AI-powered Natural Scene Recognition System</p>
</div>
""", unsafe_allow_html=True)

st.subheader("Upload Your Image")
st.write("Select a JPG, JPEG or PNG image for classification.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.success("Image uploaded successfully!")

    st.write("**File Name:**", uploaded_file.name)

    resized_image = image.resize((224, 224))

    image_array = np.array(
        resized_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    outputs = infer(
        input_layer_4=tf.convert_to_tensor(image_array)
    )

    predictions = outputs["output_0"].numpy()[0]

    probabilities = predictions / np.sum(predictions)

    predicted_index = int(np.argmax(probabilities))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(probabilities[predicted_index]) * 100

    st.markdown("---")
    st.subheader("Classification Results")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="result-card">
            <p>Predicted Category</p>
            <div class="result-class">
        """ + predicted_class + """
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

    st.markdown("---")
    st.subheader("Class Probability Analysis")

    probability_df = pd.DataFrame(
        {
            "Probability (%)": probabilities * 100
        },
        index=CLASS_NAMES
    )

    st.bar_chart(probability_df)

    st.write("**Detailed Class Probabilities**")

    for i, name in enumerate(CLASS_NAMES):
        st.write(
            f"{name.capitalize()}: "
            f"{probabilities[i] * 100:.2f}%"
        )

else:
    st.info("Please upload an image to start classification.")
