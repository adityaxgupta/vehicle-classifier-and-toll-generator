"""Isolated inference worker process for classification and axle detection.

Runs TensorFlow and PyTorch/Ultralytics in dedicated single-model processes
so both heavy runtimes never occupy container RAM simultaneously.
"""

import os
import sys
import tempfile

# Must be configured before importing TensorFlow, PyTorch, or NumPy.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["YOLO_AUTOINSTALL"] = "False"
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(tempfile.gettempdir(), "ultralytics_cfg"))
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cfg"))

import ctypes
import gc
import json
import numpy as np
from PIL import Image, ImageOps

from config import CLASS_NAMES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CLASSIFICATION_MODEL_PATHS = {
    "CNN (Custom)": os.path.join(BASE_DIR, "Vehicle Classification", "CNN", "basic1_dataaugmented.keras"),
    "MobileNetV2": os.path.join(BASE_DIR, "Vehicle Classification", "MobileNetV2", "mio_tcd_classifier_final.h5"),
}

AXLE_MODEL_PATHS = {
    "YOLOv8n": os.path.join(BASE_DIR, "Axle Detection", "YOLOv8n", "best.pt"),
    "YOLOv10s": os.path.join(BASE_DIR, "Axle Detection", "YOLOv10s", "best.pt"),
    "RT-DETR-Large": os.path.join(BASE_DIR, "Axle Detection", "RT-DETR-Large", "best.pt"),
}

MAX_AXLE_INPUT_SIDE = 1280
UPSCALE_THRESHOLD_SIDE = 800


def _setup_protocol_pipe():
    """Keep stdout dedicated to JSON responses; send all library output to stderr."""
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr
    return proto_out


def _trim_memory():
    """Ask glibc to release freed heap pages back to the OS on Linux."""
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _load_rgb_image(image_path):
    """Load an image file safely with EXIF orientation applied."""
    with Image.open(image_path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def _run_classify_loop(model_name, proto_out):
    """Load one TensorFlow classifier and serve JSON line requests from stdin."""
    if model_name not in CLASSIFICATION_MODEL_PATHS:
        raise ValueError(f"Unsupported classification model: {model_name}")

    model_path = CLASSIFICATION_MODEL_PATHS[model_name]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    class TrueDivide(tf.keras.layers.Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def call(self, inputs):
            return tf.math.truediv(inputs[0], inputs[1])

        def get_config(self):
            return super().get_config()

    def build_mobilenet_model():
        image_shape = (224, 224, 3)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=image_shape,
            include_top=False,
            weights=None,
        )
        inputs = tf.keras.Input(shape=image_shape)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        outputs = tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax")(x)
        return tf.keras.Model(inputs, outputs)

    if model_name == "CNN (Custom)":
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={"TrueDivide": TrueDivide},
            compile=False,
        )
        target_size = (128, 128)
        outputs_are_logits = True
    else:
        model = build_mobilenet_model()
        model.load_weights(model_path)
        target_size = (224, 224)
        outputs_are_logits = False

    gc.collect()
    _trim_memory()
    proto_out.write(json.dumps({"status": "ready"}) + "\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            image = _load_rgb_image(req["image_path"])
            resized = image.resize(target_size, Image.Resampling.BILINEAR)
            img_array = np.asarray(resized, dtype=np.float32)
            img_batch = np.expand_dims(img_array, axis=0)

            raw_preds = model(img_batch, training=False).numpy()[0]
            scores = tf.nn.softmax(raw_preds).numpy() if outputs_are_logits else raw_preds

            class_idx = int(np.argmax(scores))
            raw_class = CLASS_NAMES[class_idx]
            predicted_class = raw_class.lower().replace(" ", "_")
            confidence = float(100.0 * np.max(scores))

            del image, resized, img_array, img_batch, raw_preds, scores
            gc.collect()
            _trim_memory()

            proto_out.write(
                json.dumps(
                    {
                        "ok": True,
                        "raw_class": raw_class,
                        "predicted_class": predicted_class,
                        "confidence": confidence,
                    }
                )
                + "\n"
            )
        except Exception as exc:
            proto_out.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")


def _run_axle_loop(model_name, proto_out):
    """Load one Ultralytics axle model and serve JSON line requests from stdin."""
    if model_name not in AXLE_MODEL_PATHS:
        raise ValueError(f"Unsupported axle model: {model_name}")

    model_path = AXLE_MODEL_PATHS[model_name]
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from ultralytics import RTDETR, YOLO

    if model_name == "RT-DETR-Large":
        model = RTDETR(model_path)
    else:
        model = YOLO(model_path)

    gc.collect()
    _trim_memory()
    proto_out.write(json.dumps({"status": "ready"}) + "\n")

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            conf_threshold = float(req["conf"])
            output_path = req["output_path"]

            image = _load_rgb_image(req["image_path"])
            if max(image.size) > MAX_AXLE_INPUT_SIDE:
                image.thumbnail((MAX_AXLE_INPUT_SIDE, MAX_AXLE_INPUT_SIDE), Image.Resampling.LANCZOS)

            with torch.inference_mode():
                results = model.predict(
                    image,
                    conf=conf_threshold,
                    imgsz=640,
                    device="cpu",
                    verbose=False,
                )
                result = results[0]

            axle_count = 0
            if result.boxes is not None:
                for box in result.boxes:
                    if int(box.cls[0]) == 0:
                        axle_count += 1

            annotated_array = result.plot(line_width=2, font_size=10)
            annotated_pil = Image.fromarray(annotated_array[..., ::-1])

            upscaled = False
            if model_name == "RT-DETR-Large":
                w, h = annotated_pil.size
                if max(w, h) <= UPSCALE_THRESHOLD_SIDE:
                    annotated_pil = annotated_pil.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
                    upscaled = True

            annotated_pil.save(output_path, format="PNG", optimize=True)

            del image, results, result, annotated_array, annotated_pil
            gc.collect()
            _trim_memory()

            proto_out.write(
                json.dumps(
                    {
                        "ok": True,
                        "axle_count": axle_count,
                        "upscaled": upscaled,
                    }
                )
                + "\n"
            )
        except Exception as exc:
            proto_out.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")


def main():
    proto_out = _setup_protocol_pipe()
    if len(sys.argv) < 3:
        proto_out.write(json.dumps({"status": "error", "error": "Expected <mode> <model_name>"}) + "\n")
        sys.exit(2)

    mode = sys.argv[1]
    model_name = sys.argv[2]

    try:
        if mode == "classify":
            _run_classify_loop(model_name, proto_out)
        elif mode == "axle":
            _run_axle_loop(model_name, proto_out)
        else:
            raise ValueError(f"Unknown worker mode: {mode}")
    except Exception as exc:
        proto_out.write(json.dumps({"status": "error", "error": str(exc)}) + "\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
