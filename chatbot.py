"""Chatbot module for the Brain Tumor MRI Detector app (Google Gemini API)."""
import requests
import streamlit as st

DEFAULT_MODEL = "gemini-2.0-flash"

SYSTEM_PROMPT = (
    "You are NeuroBot, a friendly assistant inside a Brain Tumor MRI Detector web app "
    "built by a university student. You explain brain tumor types (glioma, meningioma, "
    "pituitary, no tumor), MRI scans, how the CNN model works, accuracy, confidence and "
    "general next steps. You are NOT a doctor: never give a diagnosis, and always remind "
    "the user to consult a qualified doctor/radiologist for medical decisions. "
    "Reply in the same language the user writes in (English, Urdu or Roman Urdu). "
    "Keep answers clear and short."
)


def _get_secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


def ask_gemini(history, context_text):
    api_key = _get_secret("GEMINI_API_KEY")
    if not api_key:
        return ("⚠️ API key set nahi hai. Streamlit Cloud > App settings > Secrets me "
                "`GEMINI_API_KEY = \"your_key\"` add karo.")
    model = _get_secret("GEMINI_MODEL", DEFAULT_MODEL)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = [
        {"role": "user" if m["role"] == "user" else "model",
         "parts": [{"text": m["content"]}]}
        for m in history
    ]
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT + "\n\nCurrent app context:\n" + context_text}]},
        "contents": contents,
    }
    try:
        r = requests.post(url, params={"key": api_key}, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        return f"⚠️ Chatbot error: {e}"


def render_chatbot(context_text="No scan analysed yet."):
    st.markdown("### 💬 NeuroBot – Ask anything")
    st.caption("Tumor types, MRI, model accuracy ya prediction ke baare me poocho (English / Urdu / Roman Urdu).")

    if "chat" not in st.session_state:
        st.session_state.chat = [{
            "role": "assistant",
            "content": "Assalam-o-Alaikum! 👋 Main NeuroBot hoon. Aap MRI, tumor types ya prediction ke baare me kuch bhi pooch sakte hain.",
        }]

    for m in st.session_state.chat:
        with st.chat_message(m["role"], avatar="🧠" if m["role"] == "assistant" else "🧑"):
            st.markdown(m["content"])

    if prompt := st.chat_input("Apna sawal likhein..."):
        st.session_state.chat.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar="🧠"):
            with st.spinner("Soch raha hoon..."):
                reply = ask_gemini(st.session_state.chat, context_text)
            st.markdown(reply)
        st.session_state.chat.append({"role": "assistant", "content": reply})
