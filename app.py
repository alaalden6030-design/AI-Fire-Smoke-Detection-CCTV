import os
from pathlib import Path

import streamlit as st
from PIL import Image

from util import set_page_style, load_model_and_labels, predict_image, run_video_inference

APP_TITLE = "Fire & Smoke CCTV Detection"
DEFAULT_MODEL = "models/best_model.keras"
DEFAULT_LABELS = "models/label_map.json"

set_page_style(APP_TITLE)

st.markdown(f"# 🔥 {APP_TITLE}")
st.caption("Professional Streamlit web app for fire/smoke detection from CCTV-like imagery.")

with st.sidebar:
    st.subheader("Settings")
    threshold = st.slider("Confidence threshold", 0.30, 0.99, 0.60, 0.01)
    sample_every = st.slider("Video: sample every N frames", 1, 60, 15)

    st.divider()
    st.subheader("Model")
    model_path = st.text_input("Model path", DEFAULT_MODEL)
    labels_path = st.text_input("Labels path", DEFAULT_LABELS)

model, class_names, image_size = load_model_and_labels(model_path, labels_path)

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Mode", "Demo" if model is None else "Live")
with c2:
    st.metric("Classes", ", ".join(class_names))
with c3:
    st.metric("Input size", f"{image_size[0]}x{image_size[1]}")

if model is None:
    st.warning("Model not found. UI works, but predictions require training a model first.")

st.divider()

tab1, tab2, tab3 = st.tabs(["Image", "Video", "Training Guide"])

with tab1:
    st.subheader("Image prediction")
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if up:
        img = Image.open(up).convert("RGB")
        left, right = st.columns([1, 1])
        with left:
            st.image(img, use_container_width=True)
        with right:
            label, conf, probs = predict_image(model, img, class_names, image_size)
            st.markdown("### Result")
            st.write(f"**Prediction:** {label}")
            st.write(f"**Confidence:** {conf:.3f}")

            if label.lower() in ("fire", "smoke") and conf >= threshold:
                st.error(f"ALERT: {label.upper()} detected (confidence {conf:.2f})")
            else:
                st.success("No alert triggered by the current threshold.")

            st.markdown("### Probabilities")
            if probs is None:
                st.info("Demo mode: train a model to see probabilities.")
            else:
                for name, p in zip(class_names, probs):
                    st.progress(float(p), text=f"{name}: {p:.3f}")

with tab2:
    st.subheader("Video inference")
    st.caption("Uploads a video, samples frames, and runs predictions (CCTV-like).")
    vid = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])

    if vid:
        tmp = Path("temp_video.mp4")
        tmp.write_bytes(vid.read())
        st.video(str(tmp))

        if st.button("Run inference"):
            if model is None:
                st.warning("Demo mode: train a model first.")
            else:
                out = run_video_inference(model, str(tmp), class_names, image_size, threshold, sample_every)
                st.success("Done")
                st.markdown("### Summary")
                st.json(out["summary"])
                st.markdown("### Alerts")
                if out["alerts"]:
                    st.dataframe(out["alerts"], use_container_width=True)
                else:
                    st.info("No alerts triggered.")

with tab3:
    st.subheader("How to train")
    st.markdown(
        """
### 1) Download a small dataset (no account)
Download ZIP:
- https://github.com/DeepQuestAI/Fire-Smoke-Detection-Dataset/archive/refs/heads/main.zip

After extraction, you will typically see folders like `Fire/`, `Smoke/`, and `NoFire/`.

### 2) Create a classification dataset structure
Use the provided splitter script:

```bash
python scripts/split_dataset.py --source D:\\FireSmokeRaw --out dataset
```

Where `D:\\FireSmokeRaw` contains subfolders: `fire/`, `smoke/`, `normal/`.

### 3) Train
```bash
python scripts/train.py --data dataset --epochs 8 --batch 32
```

### 4) Run the app
```bash
streamlit run app.py
```
"""
    )
