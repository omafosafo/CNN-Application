import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from streamlit_image_zoom import image_zoom
from xhtml2pdf import pisa
import io
from PIL import Image
import pandas as pd
import gdown
import zipfile

# Constants
IMG_SIZE = (299, 299)
GDRIVE_FILE_ID = "1SzK_-OyMQEOeEjj2pkG0dkJWArQv5BsJ"  # replace with file's Drive ID
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "final_model.keras")
class_names = ["Normal", "Pneumonia-Bacteria", "Pneumonia-Virus"]
SAMPLE_IMAGES_DIR = os.path.join(SCRIPT_DIR, "sample_images")
SAMPLE_IMAGE_EXTS = (".jpg", ".jpeg", ".png")


# Load model
@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
    return load_model(MODEL_PATH)
model = load_trained_model()

def html_to_pdf(html_string:str) -> bytes:
    buffer = io.BytesIO()
    pisa.CreatePDF(html_string, dest=buffer)
    return buffer.getvalue()

# Grad-CAM
def make_gradcam_heatmap(img_array, model, base_model, last_conv_layer_name="block14_sepconv2_act", pred_index=None):
    grad_model = tf.keras.models.Model(
        model.inputs,
        [base_model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        predictions = tf.convert_to_tensor(predictions)
        predictions = tf.reshape(predictions, [-1, predictions.shape[-1]])
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Preprocess image
def preprocess_img(img, filename=None):
    # Metadata collection
    metadata = {
        "Filename": filename if filename else "Unknown",
        "Original Format": img.format,
        "Original Mode": img.mode,
        "Original Size": f"{img.size[0]} x {img.size[1]} px"
    }

    # Resize the image
    resized_img = img.resize(IMG_SIZE)
    metadata["Preprocessed Size"] = f"{resized_img.size[0]} x {resized_img.size[1]} px"

    # Convert to array
    img_array = image.img_to_array(resized_img)
    metadata["Pixel Value Range (Before Preprocessing)"] = f"{img_array.min():.2f} to {img_array.max():.2f}"

    # Preprocess for model
    img_array = np.expand_dims(img_array, axis=0)
    preprocessed = tf.keras.applications.xception.preprocess_input(img_array)

    return preprocessed, metadata, resized_img
def list_sample_images():
    if not os.path.isdir(SAMPLE_IMAGES_DIR):
        return []
    return [
        f for f in sorted(os.listdir(SAMPLE_IMAGES_DIR))
        if f.lower().endswith(SAMPLE_IMAGE_EXTS)
    ]


def build_sample_images_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname in list_sample_images():
            zf.write(os.path.join(SAMPLE_IMAGES_DIR, fname), arcname=fname)
    buffer.seek(0)
    return buffer.getvalue()


# Streamlit UI
st.set_page_config(page_title="Chest X-ray Classifier", layout="wide", page_icon=":chart_with_upwards_trend:")

st.title("🩺 Pneumonia Classifier with Explainability")
st.warning(
    "Research and educational use only. This model is not a medical device and "
    "must not be used to diagnose or guide treatment. Consult a qualified clinician."
)
tab_labels = ["🏠 Whitepaper", "📊 Project Demo", "🔍 Insights", "📖 Reference"]

current_tab = st.radio(
    "Navigation",
    tab_labels,
    horizontal=True,
    label_visibility="collapsed",
    key="active_tab",
)
st.divider()

if current_tab == tab_labels[0]:

    whitepaper_path = os.path.join(SCRIPT_DIR, "whitepaper.txt")
    if os.path.isfile(whitepaper_path):
        with open(whitepaper_path, "r", encoding="utf-8") as f:
            white_paper_text = f.read()

        # Bold subheadings that start with a number or specific labels
        white_paper_text = re.sub(r"(?m)^(Title:)", r"<strong>\1</strong>", white_paper_text)
        white_paper_text = re.sub(r"(?m)^(\d+\.\s+.*?:)", r"<strong>\1</strong>", white_paper_text)
        white_paper_text = re.sub(r"(?m)^(\d+\.\s+.*)", r"<strong>\1</strong>", white_paper_text)
        white_paper_text = re.sub(r"(?m)^(Call to Action|Summary|References|Scope|Outline|Detailed Explanation|Implementation Overview|Benefits|Expert and Industry Insights):?", r"<strong>\1:</strong>", white_paper_text)

        st.markdown(f"""
        <div style="text-align: left; max-width: 900px; margin: auto; padding: 20px;">
        <pre style="white-space: pre-wrap; font-family: 'Segoe UI', sans-serif; font-size: 16px;">
        {white_paper_text}
        </pre>
        </div>
        """, unsafe_allow_html=True)
        st.header("Whitepaper")

        html_template = f"""
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            body {{
                font-family: 'Segoe UI', sans-serif;
                padding: 20px;
                max-width: 800px;
                margin: auto;
            }}
            h2 {{
                font-weight: bold;
                color: #222;
            }}
            pre {{
                white-space: pre-wrap;
            }}
        </style>
    </head>
    <body>
    <pre>{white_paper_text}</pre>
    </body>
    </html>
    """
        if st.button("📄 Download as PDF"):
            pdf_bytes = html_to_pdf(html_template)
            st.download_button(
                "Click here to download PDF",
                data=pdf_bytes,
                file_name="whitepaper.pdf",
                mime="application/pdf",
            )
    else:
        st.info("Whitepaper content has not been added to this repository yet.")

elif current_tab == tab_labels[1]:
    with st.container(border=True):
        st.header("📤 Image Upload")
        uploaded_file = st.file_uploader("Upload Chest X-Ray Image", type=["jpg", "png", "jpeg"])

        sample_images = list_sample_images()
        if sample_images:
            st.download_button(
                "⬇️ Download Sample Test Images",
                data=build_sample_images_zip(),
                file_name="sample_chest_xrays.zip",
                mime="application/zip",
                help=f"{len(sample_images)} sample image(s) available to test the app with.",
            )
        else:
            st.caption(
                "No sample images yet — drop a few `.jpg`/`.jpeg`/`.png` chest X-rays into a "
                "`sample_images/` folder next to this script to enable this button."
            )
    if uploaded_file is not None:

        img = Image.open(uploaded_file).convert("RGB")
        preprocessed, metadata, resized_img = preprocess_img(img, filename=uploaded_file.name)

        preds = model.predict(preprocessed)[0]
        predicted_class = class_names[np.argmax(preds)]
        confidence = np.max(preds) * 100

        st.divider()

        # Prediction summary strip
        m1, m2 = st.columns(2)
        m1.metric("Predicted Class", predicted_class)
        m2.metric("Confidence", f"{confidence:.2f}%")

        st.write("")

        # Columns layout
        col1, col2 = st.columns([0.45, 0.45])

        with col1:
            with st.container(border=True):
                st.subheader("📸 Original Image")
                image_zoom(img, zoom_factor=2.0)

                probabilities = np.array(preds)

                df = pd.DataFrame({
                    '#': range(1, len(class_names) + 1),
                    'Class': class_names,
                    'Probability': [f"{p*100:.2f}%" for p in probabilities]
                })
                df.set_index('#', inplace=True)

                colors = ['#92C5F9' if i == np.argmax(preds) else '#707070' for i in range(len(class_names))]
                df = df.style.apply(lambda x: ['background-color: {}'.format(colors[i]) for i in range(len(colors))], axis=0)
                df.set_table_attributes('style="width: 100%; border-collapse: collapse;"')
                df.set_properties(**{'text-align': 'center'})
                df.set_table_styles([{'selector': 'th', 'props': [('background-color', '#0066CC'), ('color', 'white'), ('font-weight', 'bold')]}])
                st.table(df)

        with col2:
            with st.container(border=True):
                st.subheader("🖼️ Model's Focus Area")
                heatmap = make_gradcam_heatmap(preprocessed, model, model, last_conv_layer_name="block14_sepconv2_act")
                img_np = np.array(img.resize(IMG_SIZE))
                heatmap_resized = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
                heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
                heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
                superimposed_img = cv2.addWeighted(img_np, 0.6, heatmap_color, 0.4, 0)
                image_zoom(superimposed_img)

                st.session_state["preds"] = preds
                st.session_state["predicted_class"] = predicted_class
                st.session_state["confidence"] = confidence
                st.session_state["superimposed_img"] = superimposed_img

        st.divider()

    else:
        for key in ['uploaded_image', 'metadata', 'preds', 'predicted_class', 'confidence', 'superimposed_img']:
            st.session_state.pop(key, None)

elif current_tab == tab_labels[2]:
    st.header("Insights from the Model")
    if "preds" in st.session_state:
        preds = st.session_state["preds"]
        predicted_class = st.session_state["predicted_class"]
        superimposed_img = st.session_state["superimposed_img"]

        st.markdown(f"""
        **Base Image**: A chest X-ray, likely a frontal view (Posteroanterior or Anteroposterior).

        **Heatmap Overlay**: A color map that highlights where a deep learning model focused its attention when making a prediction.

        **Heatmap Color Explanation**:

        - Red/Yellow Areas: High activation — the model strongly focused on these regions when predicting.

        - Green/Blue Areas: Low activation — less attention from the model.

        - Transparent Areas: Not relevant for the model in this prediction.

        """, unsafe_allow_html=True)

        # Define interpretation rules per class
        interpretations = {
            "Normal": (
                "The Grad-CAM heatmap shows low activation across the lungs, which is expected for normal cases. "
                "No significant regions of concern are highlighted, indicating the absence of pneumonia-related patterns."
            ),
            "Pneumonia-Virus": (
                "The heatmap highlights diffuse regions, often in both lungs. Viral pneumonia typically presents with "
                "more generalized patterns. The model has focused on such areas to make its prediction."
            ),
            "Pneumonia-Bacteria": (
                "The Grad-CAM heatmap reveals localized activation — often in one lobe — consistent with bacterial pneumonia. "
                "This type often presents with more consolidated infiltrates, and the model appears to detect that."
            )
        }

        predicted_class = class_names[np.argmax(preds)]

        st.subheader("🧠 Model Interpretation")
        st.markdown(f"**Predicted Class:** {predicted_class}")

        interpretation_text = interpretations.get(predicted_class, "No interpretation available for this class.")
        st.info(interpretation_text)

        caption_text = f"{predicted_class} ({np.max(preds) * 100:.2f}% confidence)"
        st.image(superimposed_img, caption=f"Grad-CAM: {caption_text}", use_column_width=True)
    else:
        st.warning("Please upload an image in the **Project Demo** tab to see insights.")
        st.info("The model's focus area will be displayed here after you upload an image.")

else:
    st.header("📖 Reference")
    st.info("Reference materials coming soon.")
