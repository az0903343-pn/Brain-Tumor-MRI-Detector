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
MIN_CONFIDENCE = 55.0      # below this the result is shown as "uncertain"
MAX_COLORFUL = 0.12        # MRI slices are (almost) grayscale; photos are colourful

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp {background:radial-gradient(1000px 500px at 85% -10%,#e2d8fb 0%,transparent 60%),
        radial-gradient(800px 500px at -10% 30%,#d9ecfb 0%,transparent 55%),#f4f1fb; color:#1b1535;}
.block-container {max-width:1180px; padding-top:1.6rem; padding-bottom:6rem;}
header[data-testid="stHeader"] {background:transparent;}
footer, #MainMenu {visibility:hidden;}

@keyframes flow {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes spin {to{transform:rotate(360deg)}}
@keyframes rise {from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:none}}
@keyframes grow {from{width:0}}
@keyframes scan {0%,100%{top:9%}50%{top:88%}}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(91,63,166,.55)}70%{box-shadow:0 0 0 18px rgba(91,63,166,0)}100%{box-shadow:0 0 0 0 rgba(91,63,166,0)}}

.hero {position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;
  padding:42px 50px;border-radius:30px;color:#fff;margin-bottom:26px;
  background:linear-gradient(125deg,#120d2b,#2e2166,#4b3590,#1c1650);background-size:300% 300%;
  animation:flow 14s ease infinite;box-shadow:0 22px 50px rgba(46,33,102,.38);}
.hero::before {content:"";position:absolute;width:340px;height:340px;right:-90px;top:-130px;border-radius:50%;
  background:radial-gradient(circle,rgba(125,249,255,.35),transparent 70%);}
.hero::after {content:"";position:absolute;width:300px;height:300px;left:30%;bottom:-170px;border-radius:50%;
  background:radial-gradient(circle,rgba(255,120,220,.28),transparent 70%);}
.hero > * {position:relative;z-index:1;}
.hero .tag {display:inline-block;font-size:.78rem;font-weight:700;letter-spacing:.12em;padding:6px 14px;border-radius:99px;
  background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.25);margin-bottom:14px;color:#e8e2ff;}
.hero h1 {margin:0 0 10px;font-size:3.2rem;font-weight:800;color:#fff;letter-spacing:-1.2px;
  background:linear-gradient(90deg,#fff,#cfc3ff 60%,#8ff3ff);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.hero p {margin:0;max-width:560px;font-size:1.05rem;line-height:1.65;color:#d9d2f3;}
.ring {position:relative;width:176px;height:176px;border-radius:50%;flex-shrink:0;}
.ring::before {content:"";position:absolute;inset:0;border-radius:50%;
  background:repeating-conic-gradient(#fff 0 2deg,transparent 2deg 7deg);animation:spin 22s linear infinite;}
.ring .in {position:absolute;inset:10px;border-radius:50%;background:#fff;padding:8px;box-sizing:border-box;animation:pulse 2.8s infinite;}
.ring .core {width:100%;height:100%;border-radius:50%;display:flex;align-items:center;justify-content:center;
  font-size:4.2rem;background:radial-gradient(circle,#f6e3ff,#c9b6ff);}

.steps {display:flex;gap:12px;margin:0 0 26px;flex-wrap:wrap;}
.step {flex:1;min-width:180px;background:rgba(255,255,255,.7);backdrop-filter:blur(8px);border-radius:16px;
  padding:12px 16px;display:flex;align-items:center;gap:12px;box-shadow:0 4px 16px rgba(60,40,120,.07);}
.step b {width:30px;height:30px;border-radius:50%;background:linear-gradient(135deg,#5b3fa6,#8b6fe0);color:#fff;
  display:flex;align-items:center;justify-content:center;font-size:.9rem;flex-shrink:0;}
.step span {font-size:.9rem;font-weight:600;color:#2e2166;}

.sec {font-size:1.22rem;font-weight:800;margin:6px 0 12px;color:#1b1535;display:flex;align-items:center;gap:10px;}
.sec::before {content:"";width:6px;height:22px;border-radius:4px;background:linear-gradient(#5b3fa6,#8ff3ff);}
.card {background:rgba(255,255,255,.92);border-radius:24px;padding:24px 26px;margin-bottom:22px;
  box-shadow:0 10px 30px rgba(60,40,120,.10);animation:rise .6s ease both;
  transition:transform .25s ease,box-shadow .25s ease;border:1px solid rgba(255,255,255,.8);}
.card:hover {transform:translateY(-3px);box-shadow:0 16px 38px rgba(60,40,120,.16);}
.res-name {font-size:2.6rem;font-weight:800;color:#2e2166;line-height:1.1;margin-bottom:6px;}
.res-score {font-size:1.15rem;font-weight:700;color:#5b3fa6;margin-bottom:10px;}
.res-desc {color:#3b3556;margin-bottom:14px;line-height:1.55;}
.note {border-radius:14px;padding:14px 16px;line-height:1.55;font-size:.95rem;}
.note.bad {background:#fde8e8;color:#8f1d1d;} .note.good {background:#e2f6ee;color:#0b6b52;}
.note.mid {background:#fff4dd;color:#7a5200;}

.chips {display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 22px;}
.chip {background:rgba(255,255,255,.92);border-radius:18px;padding:16px 18px;box-shadow:0 6px 20px rgba(60,40,120,.08);
  animation:rise .6s ease both;}
.chip small {display:block;color:#6b6585;font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;margin-bottom:4px;}
.chip b {font-size:1.2rem;color:#2e2166;}
@media (max-width:800px){.chips{grid-template-columns:repeat(2,1fr);}}

.row {margin-bottom:15px;}
.row .t {display:flex;justify-content:space-between;font-weight:600;font-size:.95rem;margin-bottom:5px;color:#1b1535;}
.row.top .t {font-weight:800;}
.track {height:11px;border-radius:99px;background:#ece7f8;overflow:hidden;}
.fill {height:100%;border-radius:99px;animation:grow 1.2s cubic-bezier(.2,.8,.2,1);}

.ph {display:flex;justify-content:center;margin:18px 0 6px;}
.pring {position:relative;width:310px;height:310px;border-radius:50%;padding:11px;box-sizing:border-box;
  background:repeating-conic-gradient(#1b1535 0 2deg,#fff 2deg 6deg);box-shadow:0 12px 30px rgba(40,25,90,.28);}
.pring .pin {position:relative;width:100%;height:100%;border-radius:50%;background:#1b1535;padding:9px;box-sizing:border-box;overflow:hidden;}
.pring img {width:100%;height:100%;border-radius:50%;object-fit:cover;display:block;}
.pring .scanline {position:absolute;left:8%;right:8%;height:3px;border-radius:3px;z-index:3;
  background:linear-gradient(90deg,transparent,#7df9ff,transparent);box-shadow:0 0 16px 3px #7df9ff;animation:scan 2.8s ease-in-out infinite;}
.cap {text-align:center;color:#6b6585;font-size:.85rem;margin-top:8px;}

.tcard {background:#fff;border-radius:18px;padding:18px 20px;height:100%;box-shadow:0 6px 20px rgba(60,40,120,.08);
  border-top:5px solid #b9a7e8;transition:transform .25s;animation:rise .6s ease both;}
.tcard:hover {transform:translateY(-4px);} .tcard.det {border-top-color:#5b3fa6;}
.tcard h4 {margin:0 0 6px;font-size:1.05rem;color:#2e2166;}
.tcard p {margin:0 0 10px;font-size:.9rem;line-height:1.5;color:#3b3556;}
.badge {display:inline-block;font-size:.72rem;font-weight:700;padding:3px 10px;border-radius:99px;}
.badge.y {background:#e6defa;color:#4b3590;} .badge.n {background:#f0eef4;color:#7a7493;}

/* uploader (readable in any Streamlit theme) */
[data-testid="stFileUploader"] section {background:rgba(255,255,255,.95);border:2px dashed #7d62cc;border-radius:20px;padding:20px;}
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] section * , [data-testid="stFileUploader"] small {color:#3b3556 !important;}
[data-testid="stFileUploader"] button {background:#2e2166 !important;border:none !important;border-radius:12px !important;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {color:#fff !important;}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div {background:#f1ecfb !important;border-radius:12px;}
[data-testid="stFileUploaderFile"] *, [data-testid="stFileUploaderFileName"] {color:#1b1535 !important;}
[data-testid="stFileUploaderDeleteBtn"] button {background:transparent !important;}
[data-testid="stFileUploaderDeleteBtn"] button * {color:#5b3fa6 !important;}
.stCheckbox label, .stCheckbox label * {color:#1b1535 !important;}

/* floating chatbot button, bottom-right corner */
div[data-testid="stPopover"] {position:fixed !important;bottom:26px;right:26px;z-index:9999;width:auto !important;}
div[data-testid="stPopover"] > div > button {width:68px;height:68px;border-radius:50%;
  background:linear-gradient(135deg,#5b3fa6,#8b6fe0) !important;border:3px solid #fff !important;
  box-shadow:0 12px 30px rgba(60,40,120,.5);animation:pulse 2.8s infinite;}
div[data-testid="stPopover"] > div > button p {color:#fff !important;font-size:1.8rem;}
div[data-testid="stPopover"] > div > button svg, div[data-testid="stPopover"] > div > button span[data-testid="stIconMaterial"] {display:none;}

/* chat window – forced light so every message is readable */
div[data-testid="stPopoverBody"] {min-width:400px;background:#ffffff !important;border-radius:22px;border:1px solid #e3dcf6;}
div[data-testid="stPopoverBody"], div[data-testid="stPopoverBody"] p, div[data-testid="stPopoverBody"] span,
div[data-testid="stPopoverBody"] li, div[data-testid="stPopoverBody"] div {color:#1b1535;}
.chat-head {font-size:1.05rem;padding:2px 0 8px;color:#2e2166 !important;}
.chat-head span {color:#10a37f !important;font-size:.8rem;margin-left:6px;font-weight:700;}
div[data-testid="stPopoverBody"] [data-testid="stVerticalBlockBorderWrapper"] {background:#faf8ff;border:1px solid #e3dcf6 !important;border-radius:16px;}
div[data-testid="stPopoverBody"] [data-testid="stChatMessage"] {background:#ffffff !important;border:1px solid #eee9f8;border-radius:16px;padding:10px 12px;margin-bottom:8px;}
div[data-testid="stPopoverBody"] [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
div[data-testid="stPopoverBody"] [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {background:#ece7f8 !important;}
div[data-testid="stPopoverBody"] [data-testid="stChatMessage"] * {color:#1b1535 !important;}
div[data-testid="stPopoverBody"] input {background:#f4f1fb !important;color:#1b1535 !important;border:1px solid #d9d0f2 !important;border-radius:12px !important;}
div[data-testid="stPopoverBody"] input::placeholder {color:#8a84a3 !important;}
div[data-testid="stPopoverBody"] [data-baseweb="input"], div[data-testid="stPopoverBody"] [data-baseweb="base-input"] {background:#f4f1fb !important;border-radius:12px;}
div[data-testid="stPopoverBody"] button {background:linear-gradient(135deg,#5b3fa6,#7d62cc) !important;border:none !important;border-radius:12px !important;}
div[data-testid="stPopoverBody"] button, div[data-testid="stPopoverBody"] button * {color:#ffffff !important;}
@media (max-width:700px){.hero{flex-direction:column;text-align:center;padding:30px;} .hero h1{font-size:2.3rem;}
  div[data-testid="stPopoverBody"]{min-width:88vw;}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div><span class="tag">AI · BRAIN MRI ANALYSIS</span><h1>NeuroScan AI</h1>
  <p>Upload a brain MRI slice and see which tumor type the model finds most similar –
  with a score for every type, live charts and an AI assistant to explain the result.</p></div>
  <div class="ring"><div class="in"><div class="core">🧠</div></div></div>
</div>
<div class="steps">
  <div class="step"><b>1</b><span>Upload a brain MRI</span></div>
  <div class="step"><b>2</b><span>AI checks &amp; analyses it</span></div>
  <div class="step"><b>3</b><span>See scores &amp; charts</span></div>
  <div class="step"><b>4</b><span>Ask NeuroBot 💬</span></div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ tumor knowledge
TYPE_INFO = {
    "glioma": ("Glioma", "A tumor that grows from glial (supporting) cells of the brain or spinal cord. "
               "It can be slow- or fast-growing.", "bad",
               "This type is a tumor. The model can be wrong, but if this is a real scan please show it to a neurologist soon.", "High attention"),
    "meningioma": ("Meningioma", "A tumor of the meninges, the membranes covering the brain. "
                   "Most are slow-growing and often non-cancerous.", "mid",
                   "This type is usually slow-growing but still needs a doctor's review. The model can be wrong.", "Needs review"),
    "pituitary": ("Pituitary Tumor", "A growth in the pituitary gland at the base of the brain. "
                  "Most are benign but can affect hormones and vision.", "mid",
                  "Pituitary tumors are usually benign but can affect hormones. Please consult a doctor. The model can be wrong.", "Needs review"),
    "notumor": ("No Tumor", "The scan looks similar to healthy brain MRIs the model has seen.", "good",
                "No tumor pattern was found by the model. This is not a medical clearance – a doctor must confirm.", "Low"),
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
            "This is a tumor class. The model can be wrong – please consult a doctor.", "High attention")


def pretty(name):
    return info_for(name)[0]


# ------------------------------------------------------------------ loaders / helpers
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


def colorfulness(img):
    """Share of visible pixels that are clearly coloured. Brain MRI slices are ~grayscale (near 0)."""
    a = np.asarray(img.convert("RGB").resize((128, 128)), dtype="float32") / 255.0
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = (mx - mn) / (mx + 1e-6)
    lit = mx > 0.15
    return float(((sat > 0.25) & lit).sum() / max(int(lit.sum()), 1))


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


def plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ------------------------------------------------------------------ main
context = "No scan analysed yet."
left, right = st.columns([1, 1.05], gap="large")
run = False

with left:
    st.markdown('<div class="sec">Your MRI scan</div>', unsafe_allow_html=True)
    up = st.file_uploader("MRI", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if up:
        img = Image.open(up)
        color = colorfulness(img)
        mri_like = color < MAX_COLORFUL
        st.markdown(f'<div class="ph"><div class="pring"><div class="pin"><div class="scanline"></div>'
                    f'<img src="data:image/jpeg;base64,{img_to_b64(img)}"/></div></div></div>'
                    f'<div class="cap">{img.size[0]} × {img.size[1]} pixels. This circle is a preview; '
                    f'the model reads the whole image.</div>', unsafe_allow_html=True)
        run = mri_like
        if not mri_like:
            run = st.checkbox("Analyse anyway (not recommended)", value=False)

if up and not run:
    context = "The user uploaded an image that does not look like a brain MRI scan, so no prediction was made."
    st.session_state["context"] = context
    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="res-name" style="font-size:2rem">Not a brain MRI</div>'
                    '<div class="res-score">No prediction made</div>'
                    '<div class="res-desc">This image looks like a normal colour photo, not a brain MRI slice. '
                    'The model only understands grayscale brain MRI scans, so any answer for other pictures '
                    '(fruits, people, objects) would be meaningless.</div>'
                    '<div class="note mid">Please upload a clear brain MRI image (JPG or PNG).</div></div>',
                    unsafe_allow_html=True)

elif up and run:
    probs = model.predict(preprocess(img, model), verbose=0)[0]
    if len(probs) == 1:
        probs = np.array([1 - probs[0], probs[0]])
    names = [pretty(classes[i]) if i < len(classes) else f"Class {i}" for i in range(len(probs))]
    raw = [classes[i] if i < len(classes) else f"class{i}" for i in range(len(probs))]
    vals = [float(p) * 100 for p in probs]
    top = int(np.argmax(vals))
    title, desc, level, note, risk = info_for(raw[top])
    uncertain = vals[top] < MIN_CONFIDENCE
    if uncertain:
        title, desc, level, risk = ("Uncertain result",
                                    f"The model is not sure. Its best guess is {names[top]} ({vals[top]:.1f}%), "
                                    "which is too low to trust.", "mid", "Unclear")
        note = "The image may be unclear or not a typical brain MRI. Try a sharper axial/coronal slice."
    order = sorted(range(len(vals)), key=lambda i: -vals[i])

    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><div class="res-name">{title}</div>'
                    f'<div class="res-score">Model score {vals[top]:.2f}%</div>'
                    f'<div class="res-desc">{desc}</div><div class="note {level}">{note}</div></div>',
                    unsafe_allow_html=True)
        rows = ""
        for rank, i in enumerate(order):
            color_ = PURPLE if rank == 0 else PURPLE_L
            rows += (f'<div class="row {"top" if rank == 0 else ""}"><div class="t"><span>{names[i]}</span>'
                     f'<span>{vals[i]:.2f}%</span></div><div class="track"><div class="fill" '
                     f'style="width:{max(vals[i], 0.6):.2f}%;background:{color_}"></div></div></div>')
        st.markdown(f'<div class="sec">All {len(vals)} scores</div><div class="card">{rows}</div>',
                    unsafe_allow_html=True)

    st.markdown(f'<div class="chips"><div class="chip"><small>Top class</small><b>{names[top]}</b></div>'
                f'<div class="chip"><small>Confidence</small><b>{vals[top]:.1f}%</b></div>'
                f'<div class="chip"><small>Attention level</small><b>{risk}</b></div>'
                f'<div class="chip"><small>Classes checked</small><b>{len(vals)}</b></div></div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        st.markdown('<div class="sec">Score by tumor type</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        plot(bar_chart(names, vals, top))
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="sec">Score by group</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        plot(donut_chart(names, vals))
        st.caption("These are model scores, not the chance of having cancer.")
        st.markdown('</div>', unsafe_allow_html=True)

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown('<div class="sec">Confidence meter</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        plot(gauge_chart(vals[top]))
        st.markdown('</div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="sec">Probability radar</div>', unsafe_allow_html=True)
        st.markdown('<div class="card">', unsafe_allow_html=True)
        plot(radar_chart(names, vals))
        st.markdown('</div>', unsafe_allow_html=True)

    context = (f"The user uploaded a brain MRI. The model's top class is '{names[top]}' with {vals[top]:.2f}% score"
               + (" (low confidence, result uncertain)" if uncertain else "")
               + ". All scores: " + ", ".join(f"{n}: {v:.1f}%" for n, v in zip(names, vals)))
    st.session_state["context"] = context

    # Types guide – only shown AFTER a scan has been analysed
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

else:
    st.session_state["context"] = context
    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="res-name" style="font-size:1.7rem">Waiting for a scan…</div>'
                    '<div class="res-desc">Upload a brain MRI image (JPG or PNG) on the left. You will see the '
                    'predicted tumor type, a score for every type and several charts.</div></div>',
                    unsafe_allow_html=True)

st.caption("⚠️ Educational project only – not a medical device. Always consult a qualified doctor for diagnosis.")

render_chatbot(st.session_state.get("context", context))
