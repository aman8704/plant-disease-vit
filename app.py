"""Streamlit dashboard.  Run:  streamlit run app.py"""
import streamlit as st

from src.labels import parse_class_name
from src.predict import LOW_CONFIDENCE, Predictor
from src.preprocessing import InvalidImageError, load_image, quality_warnings

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading the model...")
def get_predictor() -> Predictor:
    return Predictor()  # loaded once from disk and reused; never retrains


def reset():
    st.session_state.upload_key += 1  # a new key gives an empty uploader
    st.session_state.pop("result", None)


st.session_state.setdefault("upload_key", 0)
st.title("🌿 Plant Identification & Disease Detection")
st.caption("Vision Transformer (ViT) trained on PlantVillage and the Medicinal Leaf Dataset (CC BY 4.0)")

try:
    predictor = get_predictor()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    st.header("Supported plants")
    st.write(", ".join(sorted({parse_class_name(c)[0] for c in predictor.classes})))
    st.info("Works best with one leaf, in focus, on a plain background. "
            "The model always picks one of its known classes, even for other plants or objects. "
            "This is a learning project, not agricultural advice.")

upload = st.file_uploader("Upload a leaf image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                          key=f"upload_{st.session_state.upload_key}")
if upload is None:
    st.session_state.pop("result", None)
    st.stop()

try:
    image = load_image(upload)
except InvalidImageError as error:
    st.error(str(error))
    st.button("Upload another image", on_click=reset)
    st.stop()

left, right = st.columns([1, 1.4], gap="large")
with left:
    st.image(image, caption=upload.name, width="stretch")
    if st.button("Predict", type="primary", width="stretch"):
        with st.spinner("Analysing the leaf..."):
            st.session_state.result = (upload.file_id, predictor.predict(image))
    st.button("Upload another image", on_click=reset, width="stretch")

with right:
    stored = st.session_state.get("result")
    if not stored or stored[0] != upload.file_id:
        st.info("Press **Predict** to analyse this image.")
        st.stop()
    result = stored[1]

    for warning in quality_warnings(image):
        st.warning(warning)
    if result.disease_confidence < LOW_CONFIDENCE:
        st.warning("The model is unsure about this image. Treat the result with caution.")

    with st.container(border=True):
        st.subheader("Plant Identification")
        st.metric("Plant", result.plant)
        st.progress(result.plant_confidence, text=f"Confidence: {result.plant_confidence:.1%}")

    with st.container(border=True):
        st.subheader("Disease Detection")
        if result.healthy is None:
            st.info(f"Health status: **Not checked**. {result.description}")
        elif result.healthy:
            st.success("Health status: **Healthy**")
        else:
            st.error("Health status: **Diseased**")
        if result.healthy is not None:
            st.metric("Disease", "None detected" if result.healthy else result.disease)
            st.progress(result.disease_confidence, text=f"Confidence: {result.disease_confidence:.1%}")
            st.write(result.description)

    st.subheader("Top 3 predictions")
    for rank, (plant, disease, probability) in enumerate(result.top3, 1):
        st.progress(probability, text=f"{rank}. {plant}: {disease} ({probability:.1%})")
