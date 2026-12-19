"""NeuroBot - floating chatbot (bottom-right corner) powered by Google Gemini."""
import requests
import streamlit as st

# Built-in key (Streamlit Secrets me GEMINI_API_KEY ho to wo is par priority leti hai)
DEFAULT_API_KEY = "AQ.Ab8RN6JgALiskiDBHlmmyxIShqygP7nRF6BrB14SRoA5a4VNNw"

MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]

SYSTEM_PROMPT = (
    "You are NeuroBot, a friendly assistant inside a Brain Tumor MRI web app made by a "
    "university student. You explain brain tumor types (glioma, meningioma, pituitary "
    "tumor, medulloblastoma, schwannoma, ependymoma, CNS lymphoma, brain metastases, "
    "no tumor), MRI scans, how the CNN model works, what a confidence score means, and "
    "general next steps. You are NOT a doctor: never give a diagnosis or treatment plan, "
    "and remind the user to consult a neurologist/radiologist for medical decisions. "
    "Reply in the language the user writes in (English, Urdu or Roman Urdu). "
    "Keep answers clear, warm and short."
)


def _api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return DEFAULT_API_KEY


def ask_gemini(history, context_text):
    contents = [
        {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
        for m in history
    ]
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT + "\n\nCurrent app context:\n" + context_text}]},
        "contents": contents,
    }
    last_err = "unknown error"
    for model in MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            r = requests.post(url, params={"key": _api_key()}, json=payload, timeout=60)
            if r.status_code == 200:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            last_err = f"{r.status_code}: {r.text[:200]}"
        except Exception as e:  # network etc.
            last_err = str(e)
    return f"⚠️ Chatbot error – {last_err}"


def render_chatbot(context_text="No scan analysed yet."):
    """Floating round chat button (bottom-right). Call once, at the end of the page."""
    if "chat" not in st.session_state:
        st.session_state.chat = [{
            "role": "assistant",
            "content": "Assalam-o-Alaikum! 👋 Main NeuroBot hoon. Brain tumor types, MRI ya apni prediction ke baare me kuch bhi poochein.",
        }]

    with st.popover("💬", help="NeuroBot se baat karein"):
        st.markdown("**🧠 NeuroBot** · AI assistant")
        box = st.container(height=340)
        with st.form("chat_form", clear_on_submit=True, border=False):
            text = st.text_input("Message", placeholder="Apna sawal likhein...",
                                 label_visibility="collapsed")
            sent = st.form_submit_button("Send ➤", use_container_width=True)
        if sent and text.strip():
            st.session_state.chat.append({"role": "user", "content": text.strip()})
            with st.spinner("NeuroBot soch raha hai..."):
                reply = ask_gemini(st.session_state.chat, context_text)
            st.session_state.chat.append({"role": "assistant", "content": reply})
        with box:
            for m in st.session_state.chat:
                with st.chat_message(m["role"], avatar="🧠" if m["role"] == "assistant" else "🧑"):
                    st.markdown(m["content"])
