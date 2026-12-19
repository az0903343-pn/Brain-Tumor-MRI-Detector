import base64
import io
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from chatbot import render_chatbot

st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))

PURPLE, PURPLE_L, GREEN, DARK = "#5b3fa6", "#b9a7e8", "#10a37f", "#1b1535"

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp {background:linear-gradient(180deg,#f4f1fb 0%,#ece7f8 100%); color:#1b1535;}
.block-container {max-width:1180px; padding-top:1.6rem; padding-bottom:5rem;}
header[data-testid="stHeader"] {background:transparent;}
footer, #MainMenu {visibility:hidden;}
h1,h2,h3,h4,p,span,label,div {color:inherit;}

.hero {display:flex;align-items:center;justify-content:space-between;gap:24px;
  padding:38px 46px;border-radius:28px;color:#fff;
  background:linear-gradient(120deg,#17122f 0%,#2e2166 55%,#4b3590 100%);
  box-shadow:0 18px 40px rgba(46,33,102,.35);margin-bottom:30px;}
.hero h1 {margin:0 0 10px;font-size:3rem;font-weight:800;color:#fff;letter-spacing:-1px;}
.hero p {margin:0;max-width:560px;font-size:1.05rem;line-height:1.6;color:#d9d2f3;}
.ring {width:170px;height:170px;border-radius:50%;flex-shrink:0;padding:9px;
  background:repeating-conic-gradient(#fff 0 2deg,transparent 2deg 7deg);}
.ring .in {width:100%;height:100%;border-radius:50%;background:#fff;padding:8px;box-sizing:border-box;}
.ring .core {width:100%;height:100%;border-radius:50%;display:flex;align-items:center;
  justify-content:center;font-size:4.2rem;background:radial-gradient(circle,#f3d9ff,#c9b6ff);}

.sec {font-size:1.25rem;font-weight:800;margin:6px 0 12px;color:#1b1535;}
.card {background:#fff;border-radius:22px;padding:24px 26px;margin-bottom:22px;
  box-shadow:0 8px 28px rgba(60,40,120,.10);}
.res-name {font-size:2.5rem;font-weight:800;color:#2e2166;line-height:1.1;margin-bottom:6px;}
.res-score {font-size:1.15rem;font-weight:700;color:#5b3fa6;margin-bottom:10px;}
.res-desc {color:#3b3556;margin-bottom:14px;line-height:1.55;}
.note {border-radius:14px;padding:14px 16px;line-height:1.55;font-size:.95rem;}
.note.bad {background:#fde8e8;color:#8f1d1d;} .note.good {background:#e2f6ee;color:#0b6b52;}
.note.mid {background:#fff4dd;color:#7a5200;}

.row {margin-bottom:15px;}
.row .t {display:flex;justify-content:space-between;font-weight:600;font-size:.95rem;margin-bottom:5px;color:#1b1535;}
.row.top .t {font-weight:800;}
.track {height:11px;border-radius:99px;background:#ece7f8;overflow:hidden;}
.fill {height:100%;border-radius:99px;}

.ph {display:flex;justify-content:center;margin:18px 0 6px;}
.pring {width:310px;height:310px;border-radius:50%;padding:11px;box-sizing:border-box;
  background:repeating-conic-gradient(#1b1535 0 2deg,#fff 2deg 6deg);box-shadow:0 10px 26px rgba(40,25,90,.25);}
.pring .pin {width:100%;height:100%;border-radius:50%;background:#1b1535;padding:9px;box-sizing:border-box;}
.pring img {width:100%;height:100%;border-radius:50%;object-fit:cover;display:block;}
.cap {text-align:center;color:#6b6585;font-size:.85rem;margin-top:8px;}

.tcard {background:#fff;border-radius:18px;padding:18px 20px;height:100%;
  box-shadow:0 6px 20px rgba(60,40,120,.08);border-top:5px solid #b9a7e8;}
.tcard.det {border-top-color:#5b3fa6;} .tcard h4 {margin:0 0 6px;font-size:1.05rem;color:#2e2166;}
.tcard p {margin:0 0 10px;font-size:.9rem;line-height:1.5;color:#3b3556;}
.badge {display:inline-block;font-size:.72rem;font-weight:700;padding:3px 10px;border-radius:99px;}
.badge.y {background:#e6defa;color:#4b3590;} .badge.n {background:#f0eef4;color:#7a7493;}

/* uploader */
[data-testid="stFileUploader"] section {background:#fff;border:2px dashed #7d62cc;border-radius:18px;padding:20px;}
[data-testid="stFileUploader"] section *, [data-testid="stFileUploader"] small {color:#3b3556 !important;}
[data-testid="stFileUploader"] button {background:#2e2166 !important;border:none !important;border-radius:12px !important;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {color:#fff !important;}
[data-testid="stFileUploader"] label {display:none;}

/* floating chatbot button, bottom-right corner */
div[data-testid="stPopover"] {position:fixed !important;bottom:26px;right:26px;z-index:9999;width:auto !important;}
div[data-testid="stPopover"] > div > button {width:66px;height:66px;border-radius:50%;
  background:linear-gradient(135deg,#5b3fa6,#7d62cc) !important;border:3px solid #fff !important;
  box-shadow:0 10px 28px rgba(60,40,120,.45);font-size:1.7rem;}
div[data-testid="stPopover"] > div > button p {color:#fff !important;font-size:1.7rem;}
div[data-testid="stPopover"] > div > button svg, div[data-testid="stPopover"] > div > button span[data-testid="stIconMaterial"] {display:none;}
div[data-testid="stPopoverBody"] {min-width:380px;background:#fff;border-radius:20px;}
@media (max-width:700px){.hero{flex-direction:column;text-align:center;padding:28px;} .hero h1{font-size:2.2rem;}
  div[data-testid="stPopoverBody"]{min-width:88vw;}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div><h1>NeuroScan AI</h1>
  <p>Upload a brain MRI slice and see which tumor type the model finds most similar –
  with a score for every type, charts and an AI assistant to explain the result.</p></div>
  <div class="ring"><div class="in"><div class="core">🧠</div></div></div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ tumor knowledge
TYPE_INFO = {
    "glioma": ("Glioma", "A tumor that grows from glial (supporting) cells of the brain or spinal cord. "
               "It can be slow- or fast-growing.", "bad",
               "This type is a tumor. The model can be wrong, but if this is a real scan please show it to a neurologist soon."),
    "meningioma": ("Meningioma", "A tumor of the meninges, the membranes covering the brain. "
                   "Most are slow-growing and often non-cancerous.", "mid",
                   "This type is usually slow-growing but still needs a doctor's review. The model can be wrong."),
    "pituitary": ("Pituitary Tumor", "A growth in the pituitary gland at the base of the brain. "
                  "Most are benign but can affect hormones and vision.", "mid",
                  "Pituitary tumors are usually benign but can affect hormones. Please consult a doctor. The model can be wrong."),
    "notumor": ("No Tumor", "The scan looks similar to healthy brain MRIs the model has seen.", "good",
                "No tumor pattern was found by the model. This is not a medical clearance – a doctor must confirm."),
}

ALL_TYPES = [
    ("Glioma", "Starts in glial cells; includes astrocytoma and glioblastoma.", "glioma"),
    ("Meningioma", "Arises from the membranes covering the brain; mostly benign.", "meningioma"),
    ("Pituitary Tumor", "Grows in the pituitary gland; affects hormones and vision.", "pituitary"),
    ("Medulloblastoma", "Fast-growing tumor of the cerebellum, mostly in children.", None),
    ("Schwannoma", "Benign tumor of nerve sheath cells, e.g. acoustic neuroma near the ear nerve.", None),
    ("Ependymoma", "Develops from cells lining the brain's ventricles or spinal canal.", None),
    ("CNS Lymphoma", "A lymphoma that starts in the brain or spinal cord.", None),
    ("Brain Metastasis", "Cancer that spread to the brain from another organ such as lung or breast.", None),
]


def norm(name):
    return str(name).lower().replace(" ", "").replace("_", "").replace("-", "")


def is_normal(name):
    n = norm(name)
    return n in ("notumor", "normal", "healthy", "no") or ("no" in n and "tumor" in n)


def info_for(name):
    n = norm(name)
    if is_normal(name):
        return TYPE_INFO["notumor"]
    for k, v in TYPE_INFO.items():
        if k in n:
            return v
    return (str(name).replace("_", " ").title(), "A brain tumor class learned by the model.", "bad",
            "This is a tumor class. The model can be wrong – please consult a doctor.")


def pretty(name):
    return info_for(name)[0]


# ------------------------------------------------------------------ loaders
@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_model():
    import tensorflow as tf
    return tf.keras.models.load_model(os.path.join(BASE, "brain_tumor_model.keras"), compile=False)


@st.cache_data
def load_class_names():
    with open(os.path.join(BASE, "class_names.json")) as f:
        data = json.load(f)
    if isinstance(data, dict):
        items = list(data.items())
        if all(str(k).isdigit() for k, _ in items):
            return [v for _, v in sorted(items, key=lambda x: int(x[0]))]
        return [k for k, _ in sorted(items, key=lambda x: x[1])]
    return list(data)


def preprocess(img, model):
    h, w = model.input_shape[1:3]
    arr = np.array(img.convert("RGB").resize((w, h)), dtype="float32")
    if model.input_shape[-1] == 1:
        arr = arr.mean(axis=-1, keepdims=True)
    if not any(l.__class__.__name__ == "Rescaling" for l in model.layers):
        arr = arr / 255.0
    return np.expand_dims(arr, 0)


def img_to_b64(img, size=700):
    im = img.convert("RGB")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


try:
    model = load_model()
    classes = load_class_names()
except Exception as e:
    st.error(f"Model ya class_names.json load nahi hui: {e}")
    st.stop()

# ------------------------------------------------------------------ charts
def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Plus Jakarta Sans", color=DARK))
    return fig


def bar_chart(names, vals, top):
    cols = [PURPLE if i == top else PURPLE_L for i in range(len(names))]
    fig = go.Figure(go.Bar(x=names, y=vals, marker_color=cols, text=[f"{v:.1f}%" for v in vals],
                           textposition="outside", cliponaxis=False))
    fig.update_yaxes(range=[0, 115], showgrid=True, gridcolor="#eee9f8", ticksuffix="%")
    return style(fig)


def donut_chart(names, vals):
    normal = [v for n, v in zip(names, vals) if is_normal(n)]
    if normal:
        n_val = sum(normal)
        labels, values, colors = ["Tumor types", "No tumor"], [100 - n_val, n_val], [PURPLE, GREEN]
        centre, sub = f"{100 - n_val:.1f}%", "tumor group"
    else:
        labels, values = names, vals
        colors = [PURPLE, "#7d62cc", PURPLE_L, "#ddd3f6", "#a58be0", "#4b3590"][:len(names)]
        centre, sub = f"{max(vals):.1f}%", "top class"
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=.68, marker=dict(colors=colors),
                           textinfo="none", sort=False))
    fig.add_annotation(text=f"<b>{centre}</b><br><span style='font-size:12px;color:#6b6585'>{sub}</span>",
                       showarrow=False, font=dict(size=26))
    fig.update_layout(legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    return style(fig, 330)


def gauge_chart(conf):
    fig = go.Figure(go.Indicator(mode="gauge+number", value=conf, number=dict(suffix="%", font=dict(size=40)),
                                 gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=PURPLE),
                                            steps=[dict(range=[0, 50], color="#f1ecfb"),
                                                   dict(range=[50, 80], color="#e0d6f7"),
                                                   dict(range=[80, 100], color="#cfc0f2")])))
    return style(fig, 280)


def radar_chart(names, vals):
    fig = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself",
                                    line=dict(color=PURPLE), fillcolor="rgba(91,63,166,.30)"))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#e6e0f5"),
                                 bgcolor="rgba(0,0,0,0)"), showlegend=False)
    return style(fig, 330)


# ------------------------------------------------------------------ main
context = st.session_state.get("context", "No scan analysed yet.")
left, right = st.columns([1, 1.05], gap="large")

with left:
    st.markdown('<div class="sec">Your MRI scan</div>', unsafe_allow_html=True)
    up = st.file_uploader("MRI", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if up:
        img = Image.open(up)
        st.markdown(f'<div class="ph"><div class="pring"><div class="pin">'
                    f'<img src="data:image/jpeg;base64,{img_to_b64(img)}"/></div></div></div>'
                    f'<div class="cap">{img.size[0]} × {img.size[1]} pixels. This circle is a preview; '
                    f'the model reads the whole image.</div>', unsafe_allow_html=True)

if up:
    probs = model.predict(preprocess(img, model), verbose=0)[0]
    if len(probs) == 1:
        probs = np.array([1 - probs[0], probs[0]])
    names = [pretty(classes[i]) if i < len(classes) else f"Class {i}" for i in range(len(probs))]
    raw = [classes[i] if i < len(classes) else f"class{i}" for i in range(len(probs))]
    vals = [float(p) * 100 for p in probs]
    top = int(np.argmax(vals))
    title, desc, level, note = info_for(raw[top])
    order = sorted(range(len(vals)), key=lambda i: -vals[i])

    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><div class="res-name">{title}</div>'
                    f'<div class="res-score">Model score {vals[top]:.2f}%</div>'
                    f'<div class="res-desc">{desc}</div><div class="note {level}">{note}</div></div>',
                    unsafe_allow_html=True)
        rows = ""
        for rank, i in enumerate(order):
            color = PURPLE if rank == 0 else PURPLE_L
            rows += (f'<div class="row {"top" if rank == 0 else ""}"><div class="t"><span>{names[i]}</span>'
                     f'<span>{vals[i]:.2f}%</span></div><div class="track"><div class="fill" '
                     f'style="width:{max(vals[i], 0.6):.2f}%;background:{color}"></div></div></div>')
        st.markdown(f'<div class="sec">All {len(vals)} scores</div><div class="card">{rows}</div>',
                    unsafe_allow_html=True)

    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        st.markdown('<div class="sec">Score by tumor type</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(bar_chart(names, vals, top), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="sec">Score by group</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(donut_chart(names, vals), use_container_width=True, config={"displayModeBar": False})
        st.caption("These are model scores, not the chance of having cancer.")
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown('<div class="sec">Confidence meter</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(gauge_chart(vals[top]), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="sec">Probability radar</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.plotly_chart(radar_chart(names, vals), use_container_width=True, config={"displayModeBar": False})
        st.markdown('</div>', unsafe_allow_html=True)

    context = (f"The user uploaded an MRI. The model's top prediction is '{title}' with {vals[top]:.2f}% score. "
               "All scores: " + ", ".join(f"{n}: {v:.1f}%" for n, v in zip(names, vals)))
    st.session_state["context"] = context
else:
    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="res-name" style="font-size:1.6rem">Waiting for a scan…</div>'
                    '<div class="res-desc">Upload a brain MRI image (JPG or PNG) on the left. You will see the '
                    'predicted tumor type, a score for every type and several charts.</div></div>',
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ all tumor types guide
detected = {norm(c) for c in classes}
st.markdown('<div class="sec" style="margin-top:14px">Brain tumor types guide</div>', unsafe_allow_html=True)
cols = st.columns(4, gap="medium")
for i, (name, text, key) in enumerate(ALL_TYPES):
    can = key is not None and any(key in d for d in detected)
    badge = '<span class="badge y">Detected by this model</span>' if can else '<span class="badge n">Info only</span>'
    with cols[i % 4]:
        st.markdown(f'<div class="tcard {"det" if can else ""}"><h4>{name}</h4><p>{text}</p>{badge}</div>',
                    unsafe_allow_html=True)
        st.write("")
st.caption("⚠️ Educational project only – not a medical device. Always consult a qualified doctor for diagnosis.")

render_chatbot(st.session_state.get("context", context))
