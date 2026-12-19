import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from chatbot import render_chatbot

st.set_page_config(page_title="Brain Tumor MRI Detector", page_icon="🧠", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))

# ---------- Styling ----------
st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#0f172a 0%,#1e1b4b 50%,#0f172a 100%); color:#e2e8f0;}
.hero {padding:28px 32px;border-radius:20px;background:linear-gradient(90deg,#6366f1,#06b6d4);
       box-shadow:0 10px 30px rgba(99,102,241,.35);margin-bottom:22px;}
.hero h1 {margin:0;color:white;font-size:2.2rem;}
.hero p {margin:6px 0 0;color:#e0f2fe;font-size:1.05rem;}
.card {background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
       border-radius:18px;padding:20px;backdrop-filter:blur(8px);}
.pred {font-size:2rem;font-weight:800;color:#67e8f9;}
.metric {background:rgba(255,255,255,.07);border-radius:14px;padding:14px;text-align:center;}
.metric h2 {margin:0;color:#a5b4fc;} .metric span {color:#94a3b8;font-size:.85rem;}
.stTabs [data-baseweb="tab"] {font-size:1.05rem;}
footer, #MainMenu {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero"><h1>🧠 Brain Tumor MRI Detector</h1>
<p>Upload an MRI scan – the AI predicts the tumor class with confidence, and NeuroBot answers your questions.</p></div>
""", unsafe_allow_html=True)


# ---------- Loaders ----------
@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model(os.path.join(BASE, "brain_tumor_model.keras"), compile=False)


@st.cache_data
def load_class_names():
    with open(os.path.join(BASE, "class_names.json")) as f:
        data = json.load(f)
    if isinstance(data, dict):
        # either {"0": "glioma", ...} or {"glioma": 0, ...}
        items = list(data.items())
        if all(str(k).isdigit() for k, _ in items):
            return [v for _, v in sorted(items, key=lambda x: int(x[0]))]
        return [k for k, _ in sorted(items, key=lambda x: x[1])]
    return list(data)


@st.cache_data
def load_history():
    p = os.path.join(BASE, "training_history.json")
    return pd.DataFrame(json.load(open(p))) if os.path.exists(p) else None


@st.cache_data
def load_accuracy_csv():
    p = os.path.join(BASE, "accuracy_results.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def has_rescaling(model):
    return any(l.__class__.__name__ == "Rescaling" for l in model.layers)


def preprocess(img, model):
    h, w = model.input_shape[1:3]
    img = img.convert("RGB").resize((w, h))
    arr = np.array(img, dtype="float32")
    if model.input_shape[-1] == 1:
        arr = arr.mean(axis=-1, keepdims=True)
    if not has_rescaling(model):
        arr = arr / 255.0
    return np.expand_dims(arr, 0)


try:
    model = load_model()
    classes = load_class_names()
except Exception as e:
    st.error(f"Model ya class_names.json load nahi hui: {e}")
    st.stop()

hist = load_history()
acc_df = load_accuracy_csv()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📊 Model Performance")
    if acc_df is not None:
        st.dataframe(acc_df, hide_index=True, use_container_width=True)
    if hist is not None:
        for key, label in [("accuracy", "Train accuracy"), ("val_accuracy", "Validation accuracy")]:
            if key in hist:
                st.markdown(f'<div class="metric"><h2>{hist[key].iloc[-1]*100:.2f}%</h2><span>{label}</span></div>',
                            unsafe_allow_html=True)
                st.write("")
    st.markdown("---")
    st.caption("⚠️ Yeh app sirf educational purpose ke liye hai. Medical diagnosis ke liye doctor se rujoo karein.")

tab1, tab2, tab3 = st.tabs(["🔍 Prediction", "💬 Chatbot", "📈 Training Charts"])

context = "No scan analysed yet."

with tab1:
    up = st.file_uploader("MRI image upload karein (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if up:
        img = Image.open(up)
        probs = model.predict(preprocess(img, model), verbose=0)[0]
        if len(probs) == 1:  # binary sigmoid output
            probs = np.array([1 - probs[0], probs[0]])
        idx = int(np.argmax(probs))
        label = classes[idx] if idx < len(classes) else str(idx)
        conf = float(probs[idx]) * 100

        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.image(img, caption="Uploaded MRI", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="card"><span>Prediction</span><div class="pred">{label.upper()}</div>'
                        f'<span>Confidence: <b>{conf:.2f}%</b></span></div>', unsafe_allow_html=True)
            st.write("")
            st.progress(min(conf / 100, 1.0))
            chart_df = pd.DataFrame({"Class": classes[:len(probs)], "Probability (%)": probs * 100}).set_index("Class")
            st.markdown("**Class-wise probabilities**")
            st.bar_chart(chart_df)
            if acc_df is not None:
                st.markdown("**Model accuracy (test)**")
                st.dataframe(acc_df, hide_index=True, use_container_width=True)
        context = (f"The user uploaded an MRI. Model predicted '{label}' with {conf:.2f}% confidence. "
                   f"All probabilities: " + ", ".join(f"{c}: {p*100:.1f}%" for c, p in zip(classes, probs)))
        st.session_state["context"] = context
    else:
        st.info("👆 Prediction ke liye MRI image upload karein.")

with tab2:
    render_chatbot(st.session_state.get("context", context))

with tab3:
    if hist is not None:
        a, b = st.columns(2)
        acc_cols = [c for c in ["accuracy", "val_accuracy"] if c in hist]
        loss_cols = [c for c in ["loss", "val_loss"] if c in hist]
        with a:
            st.markdown("**Accuracy**")
            st.line_chart(hist[acc_cols])
        with b:
            st.markdown("**Loss**")
            st.line_chart(hist[loss_cols])
    rp = os.path.join(BASE, "classification_report.txt")
    if os.path.exists(rp):
        st.markdown("**Classification report**")
        st.code(open(rp).read())
    if hist is None and not os.path.exists(rp):
        st.info("training_history.json / classification_report.txt upload karein.")
