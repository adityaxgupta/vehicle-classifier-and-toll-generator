import atexit
import hashlib
import inspect
import io

import streamlit as st
from PIL import Image, ImageOps

from config import AXLE_RATE, BASE_TOLL_RATES, TRUCK_CLASSES
from worker_manager import WorkerManager

# PAGE CONFIG
st.set_page_config(page_title="Toll Calculator", layout="wide")


def _st_image_stretch_kwargs():
    width_param = inspect.signature(st.image).parameters.get("width")
    if width_param is not None and width_param.default == "content":
        return {"width": "stretch"}
    return {"use_container_width": True}


@st.cache_resource
def get_worker_manager():
    manager = WorkerManager()
    atexit.register(manager.shutdown)
    return manager


def load_display_image(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as img:
        display_img = ImageOps.exif_transpose(img).convert("RGB")
        if max(display_img.size) > 1600:
            display_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        return display_img


# MAIN APP
st.title("Vehicle Classifier, Axle Counter & Toll Calculator")
worker_manager = get_worker_manager()

if "clf_cache" not in st.session_state:
    st.session_state.clf_cache = {}

# Sidebar
with st.sidebar:
    st.header("Model Settings")

    st.markdown(
        """
    **Recommended Models:**
    * Classification: **CNN (Custom)**
    * Axle Detection: **RT-DETR-Large**
    """
    )
    st.divider()

    clf_model_name = st.selectbox("Classification Model", ["CNN (Custom)", "MobileNetV2"])
    axle_model_name = st.selectbox("Axle Detection Model", ["RT-DETR-Large", "YOLOv10s", "YOLOv8n"])
    conf_threshold = st.slider("Axle Detection Confidence", 0.1, 1.0, 0.30)

    if axle_model_name == "RT-DETR-Large":
        st.info("RT-DETR Selected: slower but higher accuracy.")

    st.divider()
    st.info("Please upload a clear picture with visible wheels.")
    st.warning("Prediction results may not be accurate.")

    if st.button("Reset Model Memory"):
        worker_manager.shutdown()
        st.session_state.clf_cache.clear()
        st.success("Model memory cleared!")

# File Uploader
uploaded_file = st.file_uploader("Choose a vehicle image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    col1, col2 = st.columns(2)
    original_image = load_display_image(image_bytes)

    with col1:
        st.subheader("Input Image")
        st.image(original_image, **_st_image_stretch_kwargs())

    if st.button("Calculate Toll", type="primary"):
        with st.spinner("Processing image..."):
            cache_key = (image_hash, clf_model_name)
            clf_result = st.session_state.clf_cache.get(cache_key)

            if clf_result is None:
                try:
                    clf_result = worker_manager.classify(image_bytes, clf_model_name)
                    if len(st.session_state.clf_cache) >= 8:
                        st.session_state.clf_cache.clear()
                    st.session_state.clf_cache[cache_key] = clf_result
                except Exception as exc:
                    st.error(f"Failed to run classification model: {exc}")
                    clf_result = None

            if clf_result is not None:
                predicted_class = clf_result["predicted_class"]
                confidence = clf_result["confidence"]
                base_toll = BASE_TOLL_RATES.get(predicted_class, 0)

                with col2:
                    st.subheader("Analysis Results")
                    st.success(f"**Vehicle Type:** {predicted_class.replace('_', ' ').title()}")
                    st.caption(f"Confidence: {confidence:.2f}%")
                    st.metric("Base Toll", f"₹{base_toll}")

                total_toll = base_toll

                if predicted_class in TRUCK_CLASSES:
                    st.divider()
                    st.write(f"**Heavy Vehicle Detected** - Counting Axles with {axle_model_name}...")

                    try:
                        axle_count, annotated_bytes, upscaled = worker_manager.detect_axles(
                            image_bytes,
                            axle_model_name,
                            conf_threshold,
                        )
                        if upscaled:
                            st.caption("Output upscaled 2x for visibility")

                        st.image(
                            annotated_bytes,
                            caption=f"Axle Detection ({axle_model_name})",
                            **_st_image_stretch_kwargs(),
                        )

                        axle_cost = axle_count * AXLE_RATE
                        total_toll += axle_cost

                        st.info(f"Axles Detected: {axle_count} | Extra Charge: ₹{axle_cost}")
                    except Exception as exc:
                        st.error(f"Failed to run axle model: {exc}")
                else:
                    st.info(f"Vehicle type '{predicted_class}' does not require axle counting.")

                st.divider()
                st.metric(label="TOTAL TOLL AMOUNT", value=f"₹{total_toll}", delta_color="inverse")
