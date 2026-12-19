"""NeuroBot - floating chatbot (bottom-right corner) powered by Google Gemini.

Works with both key styles:
  * "AIza..." keys  -> Gemini Developer API (generativelanguage.googleapis.com)
  * "AQ...."  keys  -> Vertex AI express mode (aiplatform.googleapis.com)
If the API cannot be reached, a small built-in offline brain keeps the chat alive.
"""
import requests
import streamlit as st

# Built-in key (Streamlit Secrets me GEMINI_API_KEY ho to wo is par priority leti hai)
DEFAULT_API_KEY = "AQ.Ab8RN6JgALiskiDBHlmmyxIShqygP7nRF6BrB14SRoA5a4VNNw"

MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]

SYSTEM_PROMPT = """You are NeuroBot, the friendly assistant inside NeuroScan AI, a brain tumor MRI web app made by a university student.

WHAT YOU TALK ABOUT
- Brain tumors and brain MRI: glioma, meningioma, pituitary tumor, medulloblastoma, schwannoma, ependymoma, CNS lymphoma, brain metastases, 'no tumor'.
- How the app works: the CNN model gives a score for each class; a score is NOT a diagnosis; the app only accepts brain MRI images.
- General symptoms, risk awareness, what an MRI is, what to ask a doctor.
- Small talk is welcome: greetings (hi, hello, hlo), how are you, thanks, bye. Answer in one short friendly sentence, then offer help with brain-tumor questions.

STYLE
- Default language is English. Keep replies short: 1-4 sentences, simple words. Use a short list only if really needed.
- If the user writes in Urdu script, reply fully in Urdu script. If the user writes Roman Urdu, reply in Roman Urdu.
- If asked about something unrelated to brain health or this app, say politely in one sentence that you only help with brain tumor topics, and invite a related question.

SAFETY
- You are not a doctor. Never diagnose, never give treatment or medicine dosage. For any real symptoms or scan, tell the user to see a neurologist/radiologist.
- Never claim the app is 100% accurate.
"""


def _api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return DEFAULT_API_KEY


def _endpoints(key):
    vertex = "https://aiplatform.googleapis.com/v1/publishers/google/models/{m}:generateContent"
    dev = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
    return [vertex, dev] if key.startswith("AQ.") else [dev, vertex]


# ------------------------------------------------------------------ offline brain
def _is_urdu(text):
    return any("\u0600" <= c <= "\u06FF" for c in text)


OFFLINE = [
    (("hi", "hello", "hlo", "hey", "helo", "salam", "assalam", "aoa"),
     "Hello! 👋 I'm NeuroBot. Ask me anything about brain tumors or your scan result.",
     "السلام علیکم! 👋 میں نیورو بوٹ ہوں۔ برین ٹیومر یا اپنی اسکین کے بارے میں کچھ بھی پوچھیں۔"),
    (("how are you", "kaise ho", "kese ho", "kya haal"),
     "I'm doing great, thanks! How can I help you with brain tumor questions today?",
     "میں ٹھیک ہوں، شکریہ! آج میں آپ کی کیا مدد کر سکتا ہوں؟"),
    (("thanks", "thank you", "shukria", "thx"),
     "You're welcome! 😊 Ask me anytime.", "آپ کا شکریہ! 😊 جب چاہیں پوچھیں۔"),
    (("bye", "allah hafiz", "khuda hafiz"), "Goodbye! Take care. 👋", "اللہ حافظ! اپنا خیال رکھیں۔ 👋"),
    (("glioma",),
     "Glioma is a tumor of the brain's glial (supporting) cells. It can be slow or fast growing, so a neurologist must evaluate it.",
     "گلائیوما دماغ کے سپورٹ کرنے والے خلیوں کا ٹیومر ہے۔ اس کا معائنہ نیورولوجسٹ سے کروائیں۔"),
    (("meningioma",),
     "Meningioma grows from the membranes covering the brain. Most are slow-growing and often benign, but still need a doctor's review.",
     "میننجیوما دماغ کی جھلیوں کا ٹیومر ہے، عموماً آہستہ بڑھتا ہے۔ پھر بھی ڈاکٹر سے دکھائیں۔"),
    (("pituitary",),
     "A pituitary tumor grows in the gland at the base of the brain. It is usually benign but can affect hormones and vision.",
     "پٹیوٹری ٹیومر دماغ کے نچلے حصے کی غدود میں بنتا ہے، عموماً بینائن ہوتا ہے مگر ہارمونز اور نظر پر اثر ڈال سکتا ہے۔"),
    (("mri",),
     "An MRI uses magnets and radio waves to make detailed pictures of the brain. Doctors use it to look for tumors.",
     "ایم آر آئی میگنیٹ اور ریڈیو ویوز سے دماغ کی تفصیلی تصویر بناتا ہے۔"),
    (("symptom", "alamat"),
     "Common warning signs include long-lasting headaches, seizures, vision changes, weakness and memory problems. If you have them, please see a doctor.",
     "عام علامات: مسلسل سر درد، دورے، نظر کی تبدیلی، کمزوری اور یادداشت کے مسائل۔ ایسی صورت میں ڈاکٹر سے ملیں۔"),
    (("accura", "score", "confidence"),
     "The score shows how strongly the model matches an image to a class. It is not a diagnosis and can be wrong.",
     "اسکور بتاتا ہے کہ ماڈل تصویر کو کس کلاس سے کتنا ملاتا ہے۔ یہ تشخیص نہیں ہے اور غلط بھی ہو سکتا ہے۔"),
]


def offline_reply(q):
    t = q.lower().strip()
    urdu = _is_urdu(q)
    for keys, en, ur in OFFLINE:
        if any(k in t for k in keys):
            return ur if urdu else en
    if urdu:
        return "میں برین ٹیومر اور ایم آر آئی کے سوالات میں مدد کرتا ہوں۔ براہ کرم اسی بارے میں پوچھیں۔"
    return "I can help with brain tumor and MRI questions. Try asking about glioma, meningioma, pituitary tumors or symptoms."


# ------------------------------------------------------------------ Gemini call
def ask_gemini(history, context_text):
    key = _api_key()
    contents = [
        {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
        for m in history[-12:]
    ]
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT + "\nCurrent app context:\n" + context_text}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.6, "maxOutputTokens": 400},
    }
    for url in _endpoints(key):
        for model in MODELS:
            try:
                r = requests.post(url.format(m=model), params={"key": key}, json=payload, timeout=40)
                if r.status_code == 200:
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if text:
                        return text
                elif r.status_code in (401, 403):
                    break  # key rejected on this endpoint -> try next endpoint
            except Exception:
                continue
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    return offline_reply(last_user) + "\n\n*(offline mode – the AI key could not be used)*"


# ------------------------------------------------------------------ UI
def _queue(q):
    st.session_state["pending"] = q


def render_chatbot(context_text="No scan analysed yet."):
    """Floating round chat button (bottom-right). Call once, at the end of the page."""
    if "chat" not in st.session_state:
        st.session_state.chat = [{
            "role": "assistant",
            "content": "Hi! 👋 I'm NeuroBot. Ask me about brain tumors, MRI scans or your result.",
        }]

    with st.popover("💬", help="Chat with NeuroBot"):
        st.markdown('<div class="chat-head">🧠 <b>NeuroBot</b> <span>● online</span></div>', unsafe_allow_html=True)
        box = st.container(height=330)
        q1, q2, q3 = st.columns(3)
        q1.button("Hello 👋", key="q1", on_click=_queue, args=("Hello",), width="stretch")
        q2.button("What is glioma?", key="q2", on_click=_queue, args=("What is glioma?",), width="stretch")
        q3.button("Symptoms?", key="q3", on_click=_queue,
                  args=("What are common brain tumor symptoms?",), width="stretch")
        with st.form("chat_form", clear_on_submit=True, border=False):
            text = st.text_input("Message", placeholder="Type your message...", label_visibility="collapsed")
            sent = st.form_submit_button("Send ➤", width="stretch")

        question = st.session_state.pop("pending", None)
        if sent and text.strip():
            question = text.strip()
        if question:
            st.session_state.chat.append({"role": "user", "content": question})
            with st.spinner("NeuroBot is typing..."):
                reply = ask_gemini(st.session_state.chat, context_text)
            st.session_state.chat.append({"role": "assistant", "content": reply})

        with box:
            for m in st.session_state.chat:
                with st.chat_message(m["role"], avatar="🧠" if m["role"] == "assistant" else "🧑"):
                    st.markdown(m["content"])
