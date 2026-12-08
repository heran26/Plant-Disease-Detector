"""Plant Leaf Disease Detector - Streamlit web app.

Run with:  streamlit run app.py
"""
import streamlit as st
from PIL import Image, UnidentifiedImageError

from plant_disease.disease_info import SUPPORTED_PLANTS

LOW_CONFIDENCE = 0.50

st.set_page_config(page_title="Plant Leaf Disease Detector", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading AI model (first run downloads ~10 MB)...")
def load_detector():
    from plant_disease.model import LeafDiseaseDetector
    return LeafDiseaseDetector()


def show_list(title, items):
    if items:
        st.markdown(f"**{title}**")
        st.markdown("\n".join(f"- {item}" for item in items))


with st.sidebar:
    st.title("🌿 About")
    st.write(
        "Upload a photo of a single plant leaf. A MobileNetV2 deep-learning model "
        "trained on the PlantVillage dataset (38 classes) identifies the plant and "
        "the disease, then suggests treatment."
    )
    st.markdown("**Supported plants**")
    st.write(", ".join(SUPPORTED_PLANTS))
    st.markdown("**Tips for best results**")
    st.markdown("- One leaf, centered, filling most of the photo\n- Plain background, good light\n- Sharp, in-focus image")
    st.caption("This tool assists, but does not replace, an expert diagnosis.")

st.title("🌿 Plant Leaf Disease Detector")
st.write("Upload a leaf image or take a photo to detect plant diseases instantly.")

try:
    detector = load_detector()
except Exception as exc:  # noqa: BLE001
    st.error(
        "Could not load the AI model. On the first run an internet connection is needed "
        "to download it (or run `python download_model.py` beforehand).\n\n"
        f"Details: {exc}"
    )
    st.stop()

tab_upload, tab_camera = st.tabs(["📁 Upload image", "📷 Use camera"])
with tab_upload:
    uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp", "bmp"])
with tab_camera:
    captured = st.camera_input("Take a photo of a leaf")

source = uploaded or captured
if source is None:
    st.info("👆 Upload or capture a leaf image to begin.")
    st.stop()

try:
    image = Image.open(source).convert("RGB")
except (UnidentifiedImageError, OSError):
    st.error("That file is not a valid image. Please try another one.")
    st.stop()

col_img, col_result = st.columns([1, 1.3], gap="large")
with col_img:
    st.subheader("Your image")
    st.image(image)

with col_result:
    with st.spinner("Analyzing leaf..."):
        predictions = detector.predict(image, top_k=3)
    best = predictions[0]
    info = best.info
    pct = best.confidence * 100

    st.subheader("Result")
    if best.confidence < LOW_CONFIDENCE:
        st.warning(
            f"Low confidence ({pct:.1f}%). Best guess: **{info.plant} - {info.disease}**. "
            "Make sure the image shows a single leaf of a supported plant."
        )
    elif info.is_healthy:
        st.success(f"✅ **{info.plant}** leaf is **Healthy** ({pct:.1f}% confidence)")
    else:
        st.error(f"⚠️ **{info.plant}** - **{info.disease}** detected ({pct:.1f}% confidence)")

    st.progress(min(max(best.confidence, 0.0), 1.0), text=f"Confidence: {pct:.1f}%")

    st.markdown("**Top predictions**")
    for p in predictions:
        st.write(f"{p.info.plant} - {p.info.disease}: {p.confidence * 100:.1f}%")

st.divider()
st.subheader(f"About: {info.disease}")
if info.description:
    st.write(info.description)
if info.cause and not info.is_healthy:
    st.markdown(f"**Cause:** {info.cause}")

c1, c2, c3 = st.columns(3)
with c1:
    show_list("🔍 Symptoms", info.symptoms)
with c2:
    show_list("💊 Treatment", info.treatment)
with c3:
    show_list("🛡️ Prevention" if not info.is_healthy else "🌱 Care tips", info.prevention)
