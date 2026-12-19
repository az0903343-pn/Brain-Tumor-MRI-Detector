import base64
import io
import json
import os
import time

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
SCAN_SECONDS = 6.0         # length of the scanning animation

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Plus Jakarta Sans',sans-serif;}
.stApp {background:#f4f1fb; color:#1b1535;}
.stApp::before {content:"";position:fixed;inset:-20%;z-index:0;pointer-events:none;
  background:radial-gradient(600px 420px at 15% 20%,rgba(139,111,224,.24),transparent 60%),
             radial-gradient(520px 420px at 85% 12%,rgba(125,249,255,.22),transparent 60%),
             radial-gradient(640px 520px at 70% 88%,rgba(255,120,220,.15),transparent 60%);
  animation:drift 18s ease-in-out infinite alternate;}
.block-container {position:relative;z-index:1;max-width:1200px; padding-top:1.6rem; padding-bottom:6rem;}
header[data-testid="stHeader"] {background:transparent;}
footer, #MainMenu {visibility:hidden;}

@keyframes drift {to{transform:translate3d(50px,-34px,0) scale(1.07)}}
@keyframes flow {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes spin {to{transform:rotate(360deg)}}
@keyframes rise {from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:none}}
@keyframes grow {from{width:0}}
@keyframes scan {0%,100%{top:9%}50%{top:88%}}
@keyframes pulse {0%{box-shadow:0 0 0 0 rgba(91,63,166,.55)}70%{box-shadow:0 0 0 18px rgba(91,63,166,0)}100%{box-shadow:0 0 0 0 rgba(91,63,166,0)}}
@keyframes shimmer {0%{background-position:-200% 0}100%{background-position:200% 0}}
@keyframes blink {50%{opacity:.35}}
@keyframes glow {0%,100%{box-shadow:0 12px 30px rgba(40,25,90,.28),0 0 0 rgba(125,249,255,0)}50%{box-shadow:0 12px 30px rgba(40,25,90,.28),0 0 38px rgba(125,249,255,.75)}}

/* ---------- hero ---------- */
.hero {position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:24px;
  padding:48px 54px;border-radius:34px;color:#fff;margin-bottom:22px;
  background:linear-gradient(125deg,#0d0924,#2a1d63,#4b3590,#150f45);background-size:300% 300%;
  animation:flow 14s ease infinite;box-shadow:0 26px 60px rgba(46,33,102,.42);}
.hero .grid {position:absolute;inset:0;background-image:linear-gradient(rgba(255,255,255,.07) 1px,transparent 1px),
  linear-gradient(90deg,rgba(255,255,255,.07) 1px,transparent 1px);background-size:38px 38px;
  -webkit-mask-image:radial-gradient(circle at 75% 35%,#000,transparent 72%);mask-image:radial-gradient(circle at 75% 35%,#000,transparent 72%);}
.hero::before {content:"";position:absolute;width:380px;height:380px;right:-100px;top:-140px;border-radius:50%;
  background:radial-gradient(circle,rgba(125,249,255,.4),transparent 70%);}
.hero::after {content:"";position:absolute;width:320px;height:320px;left:28%;bottom:-180px;border-radius:50%;
  background:radial-gradient(circle,rgba(255,120,220,.30),transparent 70%);}
.hero > * {position:relative;z-index:1;}
.hero .tag {display:inline-block;font-size:.78rem;font-weight:700;letter-spacing:.14em;padding:7px 16px;border-radius:99px;
  background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.28);margin-bottom:16px;color:#e8e2ff;backdrop-filter:blur(6px);}
.hero h1 {margin:0 0 12px;font-size:3.5rem;font-weight:800;letter-spacing:-1.6px;line-height:1.05;
  background:linear-gradient(90deg,#fff,#d4c8ff 55%,#8ff3ff);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.hero p {margin:0 0 18px;max-width:560px;font-size:1.06rem;line-height:1.65;color:#d9d2f3;}
.hstats {display:flex;gap:10px;flex-wrap:wrap;}
.hstats span {font-size:.82rem;font-weight:700;padding:7px 14px;border-radius:12px;color:#fff;
  background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.22);}
.ring {position:relative;width:190px;height:190px;border-radius:50%;flex-shrink:0;}
.ring::before {content:"";position:absolute;inset:0;border-radius:50%;
  background:repeating-conic-gradient(#fff 0 2deg,transparent 2deg 7deg);animation:spin 22s linear infinite;}
.ring::after {content:"";position:absolute;inset:-14px;border-radius:50%;border:2px dashed rgba(143,243,255,.55);animation:spin 30s linear infinite reverse;}
.ring .in {position:absolute;inset:11px;border-radius:50%;background:#fff;padding:8px;box-sizing:border-box;animation:pulse 2.8s infinite;}
.ring .core {width:100%;height:100%;border-radius:50%;display:flex;align-items:center;justify-content:center;
  font-size:4.6rem;background:radial-gradient(circle,#f6e3ff,#b9a3ff);}

.steps {display:flex;gap:12px;margin:0 0 28px;flex-wrap:wrap;}
.step {flex:1;min-width:190px;background:rgba(255,255,255,.72);backdrop-filter:blur(10px);border-radius:18px;
  padding:13px 16px;display:flex;align-items:center;gap:12px;border:1px solid rgba(255,255,255,.9);
  box-shadow:0 6px 20px rgba(60,40,120,.08);transition:transform .25s;}
.step:hover {transform:translateY(-3px);}
.step b {width:32px;height:32px;border-radius:50%;background:linear-gradient(135deg,#5b3fa6,#8b6fe0);color:#fff;
  display:flex;align-items:center;justify-content:center;font-size:.92rem;flex-shrink:0;box-shadow:0 4px 12px rgba(91,63,166,.4);}
.step span {font-size:.9rem;font-weight:600;color:#2e2166;}

/* ---------- cards ---------- */
.sec {font-size:1.25rem;font-weight:800;margin:6px 0 12px;color:#1b1535;display:flex;align-items:center;gap:10px;}
.sec::before {content:"";width:6px;height:24px;border-radius:4px;background:linear-gradient(#5b3fa6,#8ff3ff);}
.card {border:1.5px solid transparent;border-radius:26px;padding:26px 28px;margin-bottom:22px;
  background:linear-gradient(rgba(255,255,255,.96),rgba(255,255,255,.96)) padding-box,
             linear-gradient(135deg,#c9b8ff,#ffffff 45%,#9ff3ff) border-box;
  box-shadow:0 12px 34px rgba(60,40,120,.11);animation:rise .6s ease both;
  transition:transform .25s ease,box-shadow .25s ease;}
.card:hover {transform:translateY(-4px);box-shadow:0 20px 44px rgba(60,40,120,.18);}
.card.static {animation:none;}
.res-name {font-size:2.8rem;font-weight:800;line-height:1.08;margin-bottom:6px;letter-spacing:-.8px;
  background:linear-gradient(90deg,#2e2166,#6a4fd0);-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.res-name.bad {background-image:linear-gradient(90deg,#9f1d2c,#e5484d);}
.res-name.mid {background-image:linear-gradient(90deg,#a35a00,#f0a020);}
.res-name.good {background-image:linear-gradient(90deg,#0b6b52,#16c79a);}
.res-name, .res-name.bad, .res-name.mid, .res-name.good {-webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
.res-score {font-size:1.15rem;font-weight:700;color:#5b3fa6;margin-bottom:10px;}
.res-desc {color:#3b3556;margin-bottom:14px;line-height:1.6;}
.note {border-radius:16px;padding:14px 16px;line-height:1.55;font-size:.95rem;border-left:5px solid;}
.note.bad {background:#fde8e8;color:#8f1d1d;border-color:#e5484d;} .note.good {background:#e2f6ee;color:#0b6b52;border-color:#16c79a;}
.note.mid {background:#fff4dd;color:#7a5200;border-color:#f0a020;}

.chips {display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 24px;}
.chip {position:relative;overflow:hidden;background:rgba(255,255,255,.95);border-radius:20px;padding:18px 20px;
  box-shadow:0 8px 24px rgba(60,40,120,.09);animation:rise .6s ease both;transition:transform .25s;}
.chip:hover {transform:translateY(-4px);}
.chip::after {content:"";position:absolute;left:0;right:0;bottom:0;height:4px;background:linear-gradient(90deg,#5b3fa6,#8ff3ff);}
.chip i {font-style:normal;font-size:1.3rem;display:block;margin-bottom:4px;}
.chip small {display:block;color:#6b6585;font-size:.74rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;margin-bottom:3px;}
.chip b {font-size:1.25rem;color:#2e2166;}
@media (max-width:800px){.chips{grid-template-columns:repeat(2,1fr);}}

.row {margin-bottom:16px;}
.row .t {display:flex;justify-content:space-between;font-weight:600;font-size:.95rem;margin-bottom:6px;color:#1b1535;}
.row.top .t {font-weight:800;}
.track {height:12px;border-radius:99px;background:#ece7f8;overflow:hidden;}
.fill {height:100%;border-radius:99px;animation:grow 1.3s cubic-bezier(.2,.8,.2,1);}
.fill.top {background:linear-gradient(90deg,#5b3fa6,#8b6fe0,#5b3fa6) !important;background-size:200% 100%;animation:grow 1.3s cubic-bezier(.2,.8,.2,1),shimmer 3s linear infinite;}

/* ---------- scan preview ---------- */
.ph {display:flex;flex-direction:column;align-items:center;margin:18px 0 6px;}
.pring {position:relative;width:320px;height:320px;border-radius:50%;padding:11px;box-sizing:border-box;
  background:repeating-conic-gradient(#1b1535 0 2deg,#fff 2deg 6deg);box-shadow:0 12px 30px rgba(40,25,90,.28);}
.pring.busy {animation:glow 1.6s ease-in-out infinite;}
.pring .pin {position:relative;width:100%;height:100%;border-radius:50%;background:#1b1535;padding:9px;box-sizing:border-box;overflow:hidden;}
.pring img {width:100%;height:100%;border-radius:50%;object-fit:cover;display:block;}
.pring.busy img {filter:saturate(1.2) contrast(1.08) brightness(1.05);}
.pring .scanline {position:absolute;left:6%;right:6%;height:4px;border-radius:4px;z-index:3;
  background:linear-gradient(90deg,transparent,#7df9ff,transparent);box-shadow:0 0 20px 5px #7df9ff;animation:scan 1.9s ease-in-out infinite;}
.pring .tint {position:absolute;inset:9px;border-radius:50%;z-index:2;
  background:linear-gradient(180deg,rgba(125,249,255,.20),transparent 40%,rgba(125,249,255,.12));}
.pill {margin-top:14px;display:inline-flex;align-items:center;gap:8px;font-weight:700;font-size:.9rem;padding:8px 18px;border-radius:99px;}
.pill.ok {background:#e2f6ee;color:#0b6b52;} .pill.busy {background:#e8e2ff;color:#4b3590;}
.pill.busy::before {content:"";width:9px;height:9px;border-radius:50%;background:#5b3fa6;animation:blink 1s infinite;}
.cap {text-align:center;color:#6b6585;font-size:.85rem;margin-top:8px;}

/* scanning progress card */
.pbar {height:14px;border-radius:99px;background:#ece7f8;overflow:hidden;margin:6px 0 18px;}
.pbar div {height:100%;border-radius:99px;background:linear-gradient(90deg,#5b3fa6,#8ff3ff,#5b3fa6);background-size:200% 100%;animation:shimmer 1.6s linear infinite;}
.stl {list-style:none;margin:0;padding:0;}
.stl li {display:flex;align-items:center;gap:12px;padding:7px 0;font-weight:600;font-size:.97rem;color:#9a94b5;}
.stl li b {width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:.75rem;background:#ece7f8;color:#9a94b5;}
.stl li.done {color:#0b6b52;} .stl li.done b {background:#16c79a;color:#fff;}
.stl li.now {color:#2e2166;} .stl li.now b {background:#5b3fa6;color:#fff;animation:blink 1s infinite;}

/* ---------- uploader (readable in any Streamlit theme) ---------- */
[data-testid="stFileUploader"] section {background:rgba(255,255,255,.95);border:2px dashed #7d62cc;border-radius:22px;padding:22px;transition:all .25s;}
[data-testid="stFileUploader"] section:hover {border-color:#00c2e0;box-shadow:0 0 0 5px rgba(125,98,204,.12);}
[data-testid="stFileUploader"] section, [data-testid="stFileUploader"] section * , [data-testid="stFileUploader"] small {color:#3b3556 !important;}
[data-testid="stFileUploader"] button {background:linear-gradient(135deg,#2e2166,#5b3fa6) !important;border:none !important;border-radius:12px !important;}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {color:#fff !important;}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] > div {background:#f1ecfb !important;border-radius:12px;}
[data-testid="stFileUploaderFile"] *, [data-testid="stFileUploaderFileName"] {color:#1b1535 !important;}
[data-testid="stFileUploaderDeleteBtn"] button {background:transparent !important;}
[data-testid="stFileUploaderDeleteBtn"] button * {color:#5b3fa6 !important;}
.stCheckbox label, .stCheckbox label * {color:#1b1535 !important;}

.foot {text-align:center;color:#7a7493;font-size:.85rem;margin:26px 0 0;}

/* ---------- floating chatbot button, bottom-right corner ---------- */
div[data-testid="stPopover"] {position:fixed !important;bottom:26px;right:26px;z-index:9999;width:auto !important;}
div[data-testid="stPopover"] > div > button {width:70px;height:70px;border-radius:50%;
  background:linear-gradient(135deg,#5b3fa6,#8b6fe0) !important;border:3px solid #fff !important;
  box-shadow:0 12px 30px rgba(60,40,120,.5);animation:pulse 2.8s infinite;}
div[data-testid="stPopover"] > div > button p {color:#fff !important;font-size:1.85rem;}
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
@media (max-width:700px){.hero{flex-direction:column;text-align:center;padding:30px;} .hero h1{font-size:2.4rem;}
  .pring{width:270px;height:270px;} div[data-testid="stPopoverBody"]{min-width:88vw;}}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero"><div class="grid"></div>
  <div><span class="tag">AI · BRAIN MRI ANALYSIS</span><h1>NeuroScan AI</h1>
  <p>Upload a brain MRI slice and watch the AI scan it, score every tumor type and explain the result with live charts.</p>
  <div class="hstats"><span>🧬 Deep CNN</span><span>⚡ ~6 s scan</span><span>📊 Live charts</span><span>💬 AI assistant</span></div></div>
  <div class="ring"><div class="in"><div class="core">🧠</div></div></div>
</div>
<div class="steps">
  <div class="step"><b>1</b><span>Upload a brain MRI</span></div>
  <div class="step"><b>2</b><span>AI scans &amp; analyses it</span></div>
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

STAGES = [("Preprocessing the image", 0.12), ("Verifying it is a brain MRI", 0.30), ("Extracting deep features", 0.52),
          ("Running the neural network", 0.74), ("Calculating class scores", 0.92), ("Building your report", 1.0)]


def norm(name):
    return str(name).lower().replace(" ", "").replace("_", "").replace("-", "")


def is_not_mri(name):
    """The extra class added when the model is retrained with 'not_mri' images."""
    return norm(name) in ("notmri", "nonmri", "notbrain", "notbrainmri", "other", "others", "nomri", "invalid")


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


def preview_html(img, scanning):
    extra = '<div class="tint"></div><div class="scanline"></div>' if scanning else ""
    pill = ('<span class="pill busy">Scanning in progress…</span>' if scanning
            else '<span class="pill ok">✓ Scan complete</span>')
    return (f'<div class="ph"><div class="pring {"busy" if scanning else ""}"><div class="pin">{extra}'
            f'<img src="data:image/jpeg;base64,{img_to_b64(img)}"/></div></div>{pill}</div>'
            f'<div class="cap">{img.size[0]} × {img.size[1]} pixels. This circle is a preview; '
            f'the model reads the whole image.</div>')


def scan_card(pct):
    items = ""
    active_done = False
    for label, end in STAGES:
        if pct >= end:
            items += f'<li class="done"><b>✓</b>{label}</li>'
        elif not active_done:
            items += f'<li class="now"><b>●</b>{label}…</li>'
            active_done = True
        else:
            items += f'<li><b>○</b>{label}</li>'
    return (f'<div class="card static"><div class="res-name" style="font-size:2.1rem">Scanning your MRI…</div>'
            f'<div class="res-score">{int(pct * 100)}% complete</div>'
            f'<div class="pbar"><div style="width:{pct * 100:.0f}%"></div></div><ul class="stl">{items}</ul></div>')


try:
    model = load_model()
    classes = load_class_names()
except Exception as e:
    st.error(f"Model ya class_names.json load nahi hui: {e}")
    st.stop()

# True when the retrained 5-class model (with a 'not_mri' class) is used; otherwise the colour check is the fallback
GATE = any(is_not_mri(c) for c in classes)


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
file_key = None
left, right = st.columns([1, 1.05], gap="large")
run = False

with left:
    st.markdown('<div class="sec">Your MRI scan</div>', unsafe_allow_html=True)
    up = st.file_uploader("MRI", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    scanning = False
    if up:
        file_key = f"{up.name}-{up.size}"
        scanning = st.session_state.get("scanned") != file_key
        img = Image.open(up)
        st.markdown(preview_html(img, scanning), unsafe_allow_html=True)
        if not scanning:
            probs_all = model.predict(preprocess(img, model), verbose=0)[0]
            if len(probs_all) == 1:
                probs_all = np.array([1 - probs_all[0], probs_all[0]])
            if GATE:
                j = int(np.argmax(probs_all))
                rejected = j < len(classes) and is_not_mri(classes[j])
            else:
                rejected = colorfulness(img) >= MAX_COLORFUL
            run = not rejected
            if rejected:
                run = st.checkbox("Analyse anyway (not recommended)", value=False)
    else:
        st.session_state.pop("scanned", None)

if up and scanning:
    # ---- 5-7 second scanning phase (the scan line runs on the image), then rerun to show the result
    with right:
        st.markdown('<div class="sec">Analysis</div>', unsafe_allow_html=True)
        slot = st.empty()
        steps = 60
        for i in range(steps + 1):
            slot.markdown(scan_card(i / steps), unsafe_allow_html=True)
            time.sleep(SCAN_SECONDS / steps)
    st.session_state["scanned"] = file_key
    st.rerun()

elif up and not run:
    context = "The user uploaded an image that does not look like a brain MRI scan, so no prediction was made."
    st.session_state["context"] = context
    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="res-name mid" style="font-size:2.2rem">Not a brain MRI</div>'
                    '<div class="res-score">No prediction made</div>'
                    '<div class="res-desc">The AI checked this image and it does not look like a brain MRI scan. '
                    'The model only understands brain MRI slices, so any tumor answer for other pictures '
                    '(fruits, people, objects, drawings) would be meaningless.</div>'
                    '<div class="note mid">Please upload a clear brain MRI image (JPG or PNG).</div></div>',
                    unsafe_allow_html=True)

elif up and run:
    # keep only the tumor classes (drop the 'not_mri' class) and re-normalise them to 100 %
    keep = [i for i in range(len(probs_all)) if not (GATE and i < len(classes) and is_not_mri(classes[i]))]
    sub = np.asarray(probs_all)[keep]
    raw_top = float(sub.max()) * 100
    probs = sub / max(float(sub.sum()), 1e-9)
    names = [pretty(classes[i]) if i < len(classes) else f"Class {i}" for i in keep]
    raw = [classes[i] if i < len(classes) else f"class{i}" for i in keep]
    vals = [float(p) * 100 for p in probs]
    top = int(np.argmax(vals))
    title, desc, level, note, risk = info_for(raw[top])
    uncertain = raw_top < MIN_CONFIDENCE
    if uncertain:
        title, desc, level, risk = ("Uncertain result",
                                    f"The model is not sure. Its best guess is {names[top]} ({vals[top]:.1f}%), "
                                    "which is too low to trust.", "mid", "Unclear")
        note = "The image may be unclear or not a typical brain MRI. Try a sharper axial/coronal slice."
    order = sorted(range(len(vals)), key=lambda i: -vals[i])

    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><div class="res-name {level}">{title}</div>'
                    f'<div class="res-score">Model score {vals[top]:.2f}%</div>'
                    f'<div class="res-desc">{desc}</div><div class="note {level}">{note}</div></div>',
                    unsafe_allow_html=True)
        rows = ""
        for rank, i in enumerate(order):
            color_ = PURPLE if rank == 0 else PURPLE_L
            rows += (f'<div class="row {"top" if rank == 0 else ""}"><div class="t"><span>{names[i]}</span>'
                     f'<span>{vals[i]:.2f}%</span></div><div class="track"><div class="fill {"top" if rank == 0 else ""}" '
                     f'style="width:{max(vals[i], 0.6):.2f}%;background:{color_}"></div></div></div>')
        st.markdown(f'<div class="sec">All {len(vals)} scores</div><div class="card">{rows}</div>',
                    unsafe_allow_html=True)

    st.markdown(f'<div class="chips"><div class="chip"><i>🧠</i><small>Top class</small><b>{names[top]}</b></div>'
                f'<div class="chip"><i>🎯</i><small>Confidence</small><b>{vals[top]:.1f}%</b></div>'
                f'<div class="chip"><i>🩺</i><small>Attention level</small><b>{risk}</b></div>'
                f'<div class="chip"><i>🧬</i><small>Classes checked</small><b>{len(vals)}</b></div></div>',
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

else:
    st.session_state["context"] = context
    with right:
        st.markdown('<div class="sec">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="card"><div class="res-name" style="font-size:1.8rem">Waiting for a scan…</div>'
                    '<div class="res-desc">Upload a brain MRI image (JPG or PNG) on the left. The AI will scan it '
                    'for about 6 seconds, then show the predicted tumor type, a score for every type and '
                    'several charts.</div></div>', unsafe_allow_html=True)

st.markdown('<div class="foot">⚠️ Educational project only – not a medical device. '
            'Always consult a qualified doctor for diagnosis.</div>', unsafe_allow_html=True)

render_chatbot(st.session_state.get("context", context))
