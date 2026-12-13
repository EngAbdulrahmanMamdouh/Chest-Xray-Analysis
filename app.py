
import os
import io
import hashlib
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import gdown

from PIL import Image

from src.model import (
    load_model,
    predict_image,
    CLASS_NAMES
)

from src.gradcam import generate_gradcam, plot_gradcam

from src.report import (
    create_report,
    create_summary,
    export_report
)

from src.medical_report import render_medical_report


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Chest X-ray AI | Intelligent Analysis",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B1220;
    color: #E5EDF7;
}

[data-testid="stSidebar"] {
    background-color: #101D30;
    border-right: 1px solid #24344B;
}

[data-testid="stSidebar"] * {
    color: #E5EDF7;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #F0F6FC;
    margin-bottom: 5px;
}

.subtitle {
    color: #91A5BD;
    font-size: 15px;
    margin-bottom: 25px;
}

.section-title {
    color: #EAF4FF;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 15px;
}

.metric-card {
    background: linear-gradient(135deg, #162840, #102033);
    border: 1px solid #29445D;
    padding: 22px;
    border-radius: 14px;
    min-height: 120px;
}

.metric-value {
    font-size: 27px;
    font-weight: 800;
    color: #4DD5E8;
}

.metric-label {
    font-size: 13px;
    color: #A8B9CC;
    margin-top: 8px;
}

.info-card {
    background: #122238;
    border: 1px solid #29445D;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #56D5E5;
    font-size: 18px;
}

.info-card p {
    color: #B8C7D8;
    font-size: 14px;
    line-height: 1.7;
}

.small-label {
    color: #7F9BB7;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

div.stButton > button {
    background: linear-gradient(90deg, #087F9B, #19B8C9);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background: #20C4D7;
    color: white;
    border: none;
}

div[data-testid="stFileUploader"] {
    background-color: #122238;
    border: 1px dashed #3C8198;
    border-radius: 12px;
    padding: 15px;
}

hr {
    border-color: #263A50;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# PROJECT CONSTANTS
# ==================================================

MODEL_PATH = Path("models/best_densenet121_finetuned.pth")

CLASS_RESULTS = {
    "Atelectasis": {
        "precision": 23.04,
        "recall": 40.95,
        "f1": 29.49
    },
    "Effusion": {
        "precision": 32.75,
        "recall": 58.47,
        "f1": 41.98
    },
    "Pneumothorax": {
        "precision": 24.74,
        "recall": 43.23,
        "f1": 31.47
    },
    "Cardiomegaly": {
        "precision": 19.23,
        "recall": 29.29,
        "f1": 23.22
    },
    "Pneumonia": {
        "precision": 4.08,
        "recall": 7.32,
        "f1": 5.24
    }
}


# ==================================================
# SESSION STATE
# ==================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

if "analysis_input_tensor" not in st.session_state:
    st.session_state.analysis_input_tensor = None

if "analysis_image" not in st.session_state:
    st.session_state.analysis_image = None

if "analysis_report_df" not in st.session_state:
    st.session_state.analysis_report_df = None

if "analysis_summary_df" not in st.session_state:
    st.session_state.analysis_summary_df = None

if "analysis_image_id" not in st.session_state:
    st.session_state.analysis_image_id = None


# ==================================================
# MODEL LOADING
# ==================================================

def get_drive_file_id():

    try:
        return st.secrets["GDRIVE_FILE_ID"]

    except Exception:
        return os.getenv("GDRIVE_FILE_ID", "")


@st.cache_resource
def load_trained_model():

    if not MODEL_PATH.exists():

        file_id = get_drive_file_id()

        if not file_id:
            raise ValueError(
                "Google Drive File ID is missing. "
                "Configure GDRIVE_FILE_ID in Streamlit Secrets."
            )

        MODEL_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        downloaded = gdown.download(
            id=file_id,
            output=str(MODEL_PATH),
            quiet=False
        )

        if downloaded is None or not MODEL_PATH.exists():
            raise RuntimeError(
                "Could not download the model from Google Drive."
            )

    model, device = load_model(str(MODEL_PATH))

    return model, device


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#4DD5E8;'>🩻 CHEST X-RAY AI</h2>",
        unsafe_allow_html=True
    )

    st.caption("INTELLIGENT IMAGING PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Project Dashboard",
            "X-ray Analysis"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### PROJECT INFORMATION")

    st.caption("Model: DenseNet121")
    st.caption("Dataset: NIH ChestX-ray14")
    st.caption("Classes: 5")
    st.caption("Framework: PyTorch")

    st.divider()

    st.caption("Educational & Research Project")


# ==================================================
# DASHBOARD PAGE
# ==================================================

if page == "Project Dashboard":

    st.markdown(
        '<div class="small-label">PROJECT OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">AI-Powered Chest X-ray Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Multi-label Chest X-ray Classification using Deep Learning, '
        'DenseNet121 and Grad-CAM.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>About The Project</h3>
        <p>
        This project explores the use of deep learning for analyzing
        chest X-ray images. It uses a DenseNet121 convolutional neural
        network to predict five different findings from chest X-rays.
        Grad-CAM is also used to visualize image regions that influence
        the model's predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ----------------------------------------------
    # OVERVIEW METRICS
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">Project at a Glance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("112,120", "X-ray Images"),
        ("5", "Classification Classes"),
        ("DenseNet121", "Deep Learning Model"),
        ("224 × 224", "Input Image Size")
    ]

    for col, (value, label) in zip(
        [c1, c2, c3, c4],
        metrics
    ):

        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ----------------------------------------------
    # DATASET
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">01. Dataset Information</div>',
        unsafe_allow_html=True
    )

    d1, d2 = st.columns([1.4, 1])

    with d1:

        st.markdown("""
        <div class="info-card">
            <h3>NIH ChestX-ray14 Dataset</h3>
            <p>
            The project uses the NIH ChestX-ray14 dataset, a large
            chest radiograph dataset containing 112,120 frontal-view
            X-ray images from 30,805 unique patients.
            </p>
            <p>
            The dataset contains multiple labels for each image.
            Images were resized to 224 × 224 pixels and normalized
            before being passed to the model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with d2:

        st.markdown("""
        <div class="info-card">
            <h3>Dataset Split</h3>
            <p><b>Training:</b> 78,566 images</p>
            <p><b>Validation:</b> 16,106 images</p>
            <p><b>Testing:</b> 17,448 images</p>
            <p>
            Patient-wise splitting was used to prevent patients
            from appearing in multiple subsets.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ----------------------------------------------
    # CLASSIFICATION CLASSES
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">02. Classification Classes</div>',
        unsafe_allow_html=True
    )

    descriptions = {
        "Atelectasis": "Partial or complete collapse of lung tissue.",
        "Effusion": "Fluid accumulation around the lungs.",
        "Pneumothorax": "Presence of air in the pleural space.",
        "Cardiomegaly": "Enlargement of the heart silhouette.",
        "Pneumonia": "Lung infection-related radiographic findings."
    }

    class_columns = st.columns(5)

    for col, name in zip(class_columns, CLASS_NAMES):

        with col:

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{name}</h3>
                    <p>{descriptions[name]}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    # ----------------------------------------------
    # MODEL ARCHITECTURE
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">03. Model Architecture</div>',
        unsafe_allow_html=True
    )

    m1, m2 = st.columns(2)

    with m1:

        st.markdown("""
        <div class="info-card">
            <h3>DenseNet121</h3>
            <p>
            DenseNet121 is a convolutional neural network architecture
            that connects each layer to subsequent layers through
            feature reuse.
            </p>
            <p>
            ImageNet pretrained weights were used as the starting point.
            The classifier was replaced with a five-output classification
            layer.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with m2:

        st.markdown("""
        <div class="info-card">
            <h3>Training Strategy</h3>
            <p>
            1. Transfer Learning: the original feature extractor
            was initially frozen.
            </p>
            <p>
            2. Fine-tuning: Dense Block 4 and Norm 5 were unfrozen.
            </p>
            <p>
            3. BCEWithLogitsLoss with positive class weights was used
            for multi-label learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # ----------------------------------------------
    # MODEL PERFORMANCE
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">04. Model Performance</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Evaluation results on the held-out test set after fine-tuning."
    )

    p1, p2, p3, p4 = st.columns(4)

    performance = [
        ("26.28%", "Macro F1-Score"),
        ("33.15%", "Micro F1-Score"),
        ("88.76%", "Overall Label Accuracy"),
        ("61.03%", "Exact Match Accuracy")
    ]

    for col, (value, label) in zip(
        [p1, p2, p3, p4],
        performance
    ):

        col.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    performance_df = pd.DataFrame(
        CLASS_RESULTS
    ).T.reset_index()

    performance_df.columns = [
        "Disease",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        performance_df["Disease"],
        performance_df["F1-Score"]
    )

    ax.set_ylabel("F1-Score (%)")
    ax.set_title("Test F1-Score by Class")
    ax.set_ylim(0, 50)
    ax.tick_params(axis="x", rotation=15)

    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#122238")

    ax.tick_params(colors="#DCE8F5")
    ax.xaxis.label.set_color("#DCE8F5")
    ax.yaxis.label.set_color("#DCE8F5")
    ax.title.set_color("#DCE8F5")

    for spine in ax.spines.values():
        spine.set_color("#29445D")

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        performance_df.style.format({
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1-Score": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The model has experimental performance limitations, "
        "particularly for Pneumonia. Overall label accuracy should "
        "not be interpreted alone because the dataset is imbalanced."
    )

    # ----------------------------------------------
    # EXPLAINABILITY
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">05. Explainable AI - Grad-CAM</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        <h3>Understanding Model Predictions</h3>
        <p>
        Grad-CAM (Gradient-weighted Class Activation Mapping) is used
        to produce visual heatmaps that highlight image regions
        influencing a selected class score.
        </p>
        <p>
        These heatmaps help explore model behavior, but they do not
        establish the presence or location of a medical condition.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ----------------------------------------------
    # WORKFLOW
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">06. Project Workflow</div>',
        unsafe_allow_html=True
    )

    workflow = [
        "Dataset Preparation",
        "Patient-wise Data Splitting",
        "Image Preprocessing",
        "DenseNet121 Transfer Learning",
        "Model Fine-tuning",
        "Threshold Optimization",
        "Test Evaluation",
        "Grad-CAM Visualization",
        "Automated Reporting"
    ]

    for index, step in enumerate(workflow, start=1):

        st.markdown(
            f"""
            <div class="info-card">
                <span class="small-label">STEP {index:02d}</span>
                <p style="margin-bottom:0; font-size:15px;">
                    {step}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.caption(
        "AI-Powered Chest X-ray Analysis | "
        "Educational and Research Project"
    )


# ==================================================
# X-RAY ANALYSIS PAGE
# ==================================================

elif page == "X-ray Analysis":

    st.markdown(
        '<div class="small-label">IMAGE ANALYSIS WORKSPACE</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">Chest X-ray Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload an image to explore the model predictions and Grad-CAM.'
        '</div>',
        unsafe_allow_html=True
    )

    st.info(
        "This is an educational AI demonstration, not a medical diagnostic service."
    )

    uploaded_file = st.file_uploader(
        "Upload a Chest X-ray image",
        type=["png", "jpg", "jpeg"],
        key="xray_uploader"
    )

    if uploaded_file is not None:

        # ------------------------------------------
        # IDENTIFY UPLOADED IMAGE
        # ------------------------------------------

        image_bytes = uploaded_file.getvalue()

        current_image_id = hashlib.sha256(
            image_bytes
        ).hexdigest()

        # Reset old results when a new image is uploaded
        if current_image_id != st.session_state.analysis_image_id:

            st.session_state.analysis_results = None
            st.session_state.analysis_input_tensor = None
            st.session_state.analysis_image = None
            st.session_state.analysis_report_df = None
            st.session_state.analysis_summary_df = None

            st.session_state.analysis_image_id = current_image_id

        # Safely read image bytes
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        st.markdown(
            '<div class="section-title">Uploaded Image</div>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            caption="Uploaded Chest X-ray",
            width=500
        )

        # ------------------------------------------
        # ANALYSIS BUTTON
        # ------------------------------------------

        if st.button("Analyze X-ray", type="primary"):

            try:

                with st.spinner("Loading trained model..."):

                    model, device = load_trained_model()

                with st.spinner("Analyzing image..."):

                    results, input_tensor = predict_image(
                        model,
                        image,
                        device
                    )

                    report_df = create_report(results)
                    summary_df = create_summary(report_df)

                    # Save analysis results
                    st.session_state.analysis_results = results

                    st.session_state.analysis_input_tensor = (
                        input_tensor.detach().cpu()
                    )

                    st.session_state.analysis_image = image.copy()

                    st.session_state.analysis_report_df = report_df

                    st.session_state.analysis_summary_df = summary_df

                st.success(
                    "Analysis completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"An error occurred during analysis: {error}"
                )

        # ------------------------------------------
        # DISPLAY SAVED RESULTS
        # ------------------------------------------

        if st.session_state.analysis_results is not None:

            report_df = st.session_state.analysis_report_df

            summary_df = st.session_state.analysis_summary_df

            saved_image = st.session_state.analysis_image

            input_tensor = st.session_state.analysis_input_tensor

            st.markdown(
                '<div class="section-title">Prediction Results</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                report_df,
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------
            # MEDICAL REPORT
            # --------------------------------------

            render_medical_report(report_df)

            # --------------------------------------
            # PREDICTION SCORES
            # --------------------------------------

            st.markdown(
                '<div class="section-title">Prediction Scores</div>',
                unsafe_allow_html=True
            )

            scores_df = report_df.set_index("Disease")[
                ["Prediction Score"]
            ]

            st.bar_chart(scores_df)

            # --------------------------------------
            # SUMMARY
            # --------------------------------------

            st.markdown(
                '<div class="section-title">Analysis Summary</div>',
                unsafe_allow_html=True
            )

            a, b, c = st.columns(3)

            a.metric(
                "Total Classes",
                int(summary_df.iloc[0]["Total Classes"])
            )

            b.metric(
                "Positive Predictions",
                int(summary_df.iloc[0]["Positive Predictions"])
            )

            c.metric(
                "Negative Predictions",
                int(summary_df.iloc[0]["Negative Predictions"])
            )

            # --------------------------------------
            # GRAD-CAM
            # --------------------------------------

            st.markdown(
                '<div class="section-title">Grad-CAM Visualization</div>',
                unsafe_allow_html=True
            )

            selected_class = st.selectbox(
                "Select a classification class",
                CLASS_NAMES,
                key="gradcam_class_selector"
            )

            target_class = CLASS_NAMES.index(
                selected_class
            )

            try:

                with st.spinner("Generating Grad-CAM..."):

                    model, device = load_trained_model()

                    # Move saved tensor back to model device
                    gradcam_input = input_tensor.to(device)

                    heatmap = generate_gradcam(
                        model,
                        gradcam_input,
                        target_class,
                        device
                    )

                    fig = plot_gradcam(
                        saved_image,
                        heatmap
                    )

                st.pyplot(fig)
                plt.close(fig)

            except Exception as error:

                st.error(
                    f"Grad-CAM error: {error}"
                )

            # --------------------------------------
            # REPORT DOWNLOAD
            # --------------------------------------

            st.markdown(
                '<div class="section-title">Download Reports</div>',
                unsafe_allow_html=True
            )

            report_csv, summary_csv = export_report(
                report_df,
                summary_df
            )

            d1, d2 = st.columns(2)

            with d1:

                st.download_button(
                    "Download Detailed Report",
                    data=report_csv,
                    file_name="chest_xray_report.csv",
                    mime="text/csv"
                )

            with d2:

                st.download_button(
                    "Download Summary",
                    data=summary_csv,
                    file_name="chest_xray_summary.csv",
                    mime="text/csv"
                )

            st.warning(
                "Predictions are experimental model outputs. "
                "They must not be used for medical diagnosis."
            )

    else:

        # Clear previous analysis when uploader is empty
        st.session_state.analysis_results = None
        st.session_state.analysis_input_tensor = None
        st.session_state.analysis_image = None
        st.session_state.analysis_report_df = None
        st.session_state.analysis_summary_df = None
        st.session_state.analysis_image_id = None

        st.markdown("""
        <div class="info-card">
            <h3>How It Works</h3>
            <p>1. Upload a chest X-ray image.</p>
            <p>2. The DenseNet121 model processes the image.</p>
            <p>3. The application displays five class scores.</p>
            <p>4. A simplified educational report is generated for positive predictions.</p>
            <p>5. Grad-CAM visualizes regions influencing the selected score.</p>
            <p>6. Download the generated CSV reports.</p>
        </div>
        """, unsafe_allow_html=True)


# ==================================================
# FOOTER
# ==================================================

st.markdown(
    """
    <br>
    <hr>
    <div style="text-align:center; color:#7890A8; font-size:12px;">
        CHEST X-RAY AI | DENSENET121 | GRAD-CAM |
        PYTORCH | STREAMLIT
        <br>
        Educational and Research Project
    </div>
    """,
    unsafe_allow_html=True
)
