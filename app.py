
import os
import json
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image, ImageOps

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="WildVision AI",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# TENSORFLOW IMPORT
# ==========================================

try:
    import tensorflow as tf

except ImportError as e:

    st.title("🐾 WildVision AI")

    st.error("TensorFlow Runtime Error")

    st.warning(
        "TensorFlow could not be loaded. "
        "Check your operating system security policy "
        "or TensorFlow installation."
    )

    with st.expander("View Error Details"):
        st.code(str(e))

    st.info(
        "If Windows Application Control is blocking "
        "TensorFlow, contact your system administrator "
        "or deploy this application on Streamlit Cloud."
    )

    st.stop()

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "animal_classifier.keras"
CLASS_PATH = BASE_DIR / "class_names.json"

IMG_SIZE = (224, 224)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg, #f0f8f2, #dceee2
    );
    color: #173d29;
}

h1, h2, h3 {
    color: #174d32 !important;
}

[data-testid="stSidebar"] {
    background-color: #d5e9db;
}

[data-testid="stMetricValue"] {
    color: #246b49;
    font-weight: bold;
}

[data-testid="stFileUploader"] {
    background-color: white;
    border: 2px dashed #6baf85;
    border-radius: 15px;
    padding: 20px;
}

.main-header {
    background: linear-gradient(
        120deg, #123d2c, #32845c
    );
    padding: 35px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
}

.main-header h1 {
    color: white !important;
    font-size: 42px;
}

.main-header p {
    color: #e2f5e8;
    font-size: 17px;
}

.footer {
    text-align: center;
    color: #426b52;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="main-header">

<h1>🐾 WildVision AI</h1>

<p>Intelligent Animal Species Classification</p>

<p>Powered by Deep Learning and MobileNetV2</p>

</div>
""", unsafe_allow_html=True)

# ==========================================
# CHECK REQUIRED FILES
# ==========================================

if not MODEL_PATH.is_file():

    st.error("animal_classifier.keras not found!")
    st.info("Place the trained model beside app.py.")
    st.stop()

if not CLASS_PATH.is_file():

    st.error("class_names.json not found!")
    st.stop()

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    return tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )


@st.cache_data
def load_classes():

    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


try:

    with st.spinner("Loading AI model..."):

        model = load_model()
        class_names = load_classes()

except Exception as e:

    st.error("Unable to load the trained model.")

    with st.expander("Error Details"):
        st.code(str(e))

    st.stop()

# ==========================================
# MODEL VALIDATION
# ==========================================

if not isinstance(class_names, list) or not class_names:

    st.error("Invalid class_names.json format.")
    st.stop()

if not all(isinstance(name, str) for name in class_names):

    st.error("Class names must be strings.")
    st.stop()

if model.output_shape[-1] != len(class_names):

    st.error(
        "Model output classes and JSON classes "
        "do not match."
    )

    st.write("Model classes:", model.output_shape[-1])
    st.write("JSON classes:", len(class_names))

    st.stop()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🐾 WildVision AI")

    st.success("Model Loaded Successfully")

    st.divider()

    st.subheader("Model Information")

    st.write("**Architecture:** MobileNetV2")
    st.write("**Algorithm:** Deep Learning")
    st.write("**Image Size:** 224 × 224")
    st.write(f"**Classes:** {len(class_names)}")
    st.write(f"**TensorFlow:** {tf.__version__}")

    st.divider()

    threshold = st.slider(
        "Confidence Threshold (%)",
        min_value=50,
        max_value=95,
        value=70,
        step=5
    )

    show_top3 = st.checkbox(
        "Show Top 3 Predictions",
        value=True
    )

    st.caption(
        "Low-confidence predictions are marked "
        "as Unknown Animal. This does not guarantee "
        "detection of every unsupported species."
    )

    st.divider()

    with st.expander("Supported Animal Classes"):

        for i, animal in enumerate(class_names, 1):

            st.write(f"{i}. {animal}")

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_image(image, confidence_threshold):

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    resized_image = image.resize(IMG_SIZE)

    img_array = np.asarray(
        resized_image,
        dtype=np.float32
    )

    # The trained model already contains Rescaling.
    # Do not divide by 255 again.

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    predictions = model.predict(
        img_array,
        verbose=0
    )[0]

    predictions = np.asarray(predictions)

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Invalid model prediction.")

    top3_indices = np.argsort(
        predictions
    )[-3:][::-1]

    predicted_index = int(top3_indices[0])

    confidence = float(
        predictions[predicted_index] * 100
    )

    if confidence < confidence_threshold:

        predicted_class = "Unknown Animal"

    else:

        predicted_class = class_names[predicted_index]

    top3_results = []

    for index in top3_indices:

        top3_results.append({

            "Animal": class_names[int(index)],

            "Confidence (%)": round(
                float(predictions[index] * 100),
                2
            )

        })

    return predicted_class, confidence, top3_results

# ==========================================
# IMAGE UPLOAD
# ==========================================

st.subheader("📤 Upload Animal Images")

uploaded_files = st.file_uploader(
    "Choose one or more animal images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True
)

# ==========================================
# PROCESS IMAGES
# ==========================================

if uploaded_files:

    results = []

    progress_bar = st.progress(0)
    status = st.empty()

    for i, uploaded_file in enumerate(uploaded_files):

        status.text(
            f"Analyzing image {i + 1} "
            f"of {len(uploaded_files)}..."
        )

        try:

            with Image.open(uploaded_file) as original:

                image = ImageOps.exif_transpose(
                    original
                ).convert("RGB")

            animal, confidence, top3 = predict_image(
                image,
                threshold
            )

            results.append({

                "filename": uploaded_file.name,
                "image": image,
                "animal": animal,
                "confidence": confidence,
                "top3": top3

            })

        except Exception as e:

            st.warning(
                f"Unable to process "
                f"{uploaded_file.name}: {e}"
            )

        progress_bar.progress(
            (i + 1) / len(uploaded_files)
        )

    status.empty()
    progress_bar.empty()

    if not results:

        st.error("No valid images were processed.")
        st.stop()

    st.success("Classification Completed!")

    # ======================================
    # SUMMARY DASHBOARD
    # ======================================

    total = len(results)

    recognized = sum(
        r["animal"] != "Unknown Animal"
        for r in results
    )

    unknown = total - recognized

    average_confidence = np.mean([
        r["confidence"] for r in results
    ])

    st.subheader("📊 Prediction Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Images", total)

    c2.metric("Recognized", recognized)

    c3.metric("Unknown", unknown)

    c4.metric(
        "Avg. Confidence",
        f"{average_confidence:.2f}%"
    )

    st.divider()

    # ======================================
    # DISPLAY RESULTS
    # ======================================

    st.subheader("🔍 Classification Results")

    columns = st.columns(3)

    report = []

    for i, result in enumerate(results):

        with columns[i % 3]:

            with st.container(border=True):

                st.image(
                    result["image"],
                    width="stretch"
                )

                st.caption(result["filename"])

                animal = result["animal"]
                confidence = result["confidence"]

                if animal == "Unknown Animal":

                    st.error("⚠️ Unknown Animal")

                else:

                    st.success(f"🐾 {animal}")

                st.write(
                    f"**Confidence: {confidence:.2f}%**"
                )

                st.progress(
                    max(0.0, min(1.0, confidence / 100))
                )

                if show_top3:

                    with st.expander(
                        "View Top 3 Predictions"
                    ):

                        top3_df = pd.DataFrame(
                            result["top3"]
                        )

                        st.bar_chart(
                            top3_df.set_index("Animal")
                        )

                        st.dataframe(
                            top3_df,
                            hide_index=True,
                            width="stretch"
                        )

                report.append({

                    "File Name": result["filename"],

                    "Predicted Animal": animal,

                    "Confidence (%)": round(
                        confidence, 2
                    ),

                    "Status": (
                        "Unknown"
                        if animal == "Unknown Animal"
                        else "Recognized"
                    )

                })

    st.divider()

    # ======================================
    # DISTRIBUTION CHART
    # ======================================

    st.subheader("📈 Animal Prediction Distribution")

    report_df = pd.DataFrame(report)

    animal_counts = (
        report_df["Predicted Animal"]
        .value_counts()
        .rename_axis("Animal")
        .reset_index(name="Count")
    )

    st.bar_chart(
        animal_counts.set_index("Animal")
    )

    # ======================================
    # REPORT TABLE
    # ======================================

    st.subheader("📋 Detailed Prediction Report")

    st.dataframe(
        report_df,
        width="stretch",
        hide_index=True
    )

    # ======================================
    # CSV DOWNLOAD
    # ======================================

    csv_data = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(

        label="⬇️ Download Prediction Report",

        data=csv_data,

        file_name="animal_predictions.csv",

        mime="text/csv",

        width="stretch"

    )

else:

    st.info(
        "Upload animal images to start classification."
    )

    st.subheader("How It Works")

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("### 📤 1. Upload")

        st.write(
            "Upload single or multiple animal images."
        )

    with c2:

        st.markdown("### 🧠 2. Analyze")

        st.write(
            "MobileNetV2 analyzes the uploaded images."
        )

    with c3:

        st.markdown("### 📊 3. Results")

        st.write(
            "View predictions, confidence scores "
            "and download reports."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">

<b>WildVision AI</b><br>

Animal Species Classification Using Deep Learning<br>

Department of Artificial Intelligence & Machine Learning

</div>
""", unsafe_allow_html=True)
