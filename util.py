import json
import os
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
from PIL import Image

# OpenCV is used only for video inference
import cv2

try:
    import tensorflow as tf
except Exception:  # pragma: no cover
    tf = None


def set_page_style(page_title: str) -> None:
    """Apply a clean, professional Streamlit layout."""
    import streamlit as st

    st.set_page_config(page_title=page_title, page_icon="🔥", layout="wide")

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; }
          .stApp { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial; }
          .small-note { opacity: 0.75; font-size: 0.9rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_model_and_labels(
    model_path: str = "models/best_model.keras",
    labels_path: str = "models/label_map.json",
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[Optional[object], List[str], Tuple[int, int]]:
    """Load a Keras model and class names.

    Returns (model_or_none, class_names, image_size)
    """
    class_names = ["fire", "smoke", "normal"]
    model = None

    # labels
    if os.path.exists(labels_path):
        try:
            with open(labels_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                # support {"0":"fire", "1":"smoke", ...}
                keys = sorted([int(k) for k in data.keys()])
                class_names = [data[str(k)] for k in keys]
            elif isinstance(data, list):
                class_names = data
        except Exception:
            pass

    # model
    if os.path.exists(model_path) and tf is not None:
        try:
            model = tf.keras.models.load_model(model_path)
        except Exception:
            model = None

    return model, class_names, image_size


def _prep_pil(img: Image.Image, image_size: Tuple[int, int]) -> np.ndarray:
    img = img.convert("RGB").resize(image_size)
    x = np.asarray(img).astype(np.float32) / 255.0
    return np.expand_dims(x, axis=0)


def predict_image(
    model: Optional[object],
    img: Image.Image,
    class_names: List[str],
    image_size: Tuple[int, int] = (224, 224),
) -> Tuple[str, float, Optional[np.ndarray]]:
    """Predict a single PIL image. Returns (label, confidence, probs)."""
    if model is None:
        return "Model not trained", 0.0, None

    x = _prep_pil(img, image_size)
    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs


def run_video_inference(
    model: object,
    video_path: str,
    class_names: List[str],
    image_size: Tuple[int, int],
    threshold: float,
    sample_every: int,
) -> Dict[str, Any]:
    """Sample frames from a video and run predictions."""
    alerts = []
    counts = {c: 0 for c in class_names}

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    frame_idx = 0
    sampled = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % sample_every == 0:
            sampled += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            label, conf, _ = predict_image(model, img, class_names, image_size)
            counts[label] = counts.get(label, 0) + 1

            t_sec = frame_idx / fps
            if label.lower() in ("fire", "smoke") and conf >= threshold:
                alerts.append({"time_sec": round(float(t_sec), 2), "label": label, "confidence": round(float(conf), 3)})

        frame_idx += 1

    cap.release()

    return {
        "summary": {"sampled_frames": sampled, "counts": counts, "alerts_count": len(alerts)},
        "alerts": alerts,
    }
