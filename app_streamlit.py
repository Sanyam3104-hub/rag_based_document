import streamlit as st
import requests
import time

API_URL = "http://127.0.0.1:8000/rag_hybrid"

st.set_page_config(page_title="Smart PDF + AI", page_icon="📄", layout="centered")

# -------- HEADER --------
st.markdown("""
<style>
body {
    background-color: #f9fafb;
}

.chat-box {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 12px;
    margin-top: 10px;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
}

.user-msg {
    background-color: #dcfce7;
    padding: 10px;
    border-radius: 8px;
    margin-bottom: 5px;
}

.bot-msg {
    background-color: #f1f5f9;
    padding: 12px;
    border-radius: 8px;
    margin-top: 5px;
}

.badge-ai {
    color: white;
    background: #2563eb;
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 12px;
}

.badge-pdf {
    color: white;
    background: #16a34a;
    padding: 4px 8px;
    border-radius: 6px;
    font-size: 12px;
}

.title {
    font-size: 32px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>📄 Smart PDF + AI Assistant</div>", unsafe_allow_html=True)
st.write("Ask questions from your document or general AI.")

# -------- SIDEBAR CONTROLS --------
with st.sidebar:
    st.header("⚙ Controls")
    api_status = st.button("Check Server Status")

    if api_status:
        try:
            test = requests.get("http://127.0.0.1:8000")
            st.success("✅ Backend is running")
        except:
            st.error("❌ Backend is not responding!")

    st.info("Hybrid Mode:\n\n• Uses PDF when relevant\n• Switches to AI otherwise")

# -------- CHAT INPUT --------
question = st.text_area(
    "Type your question:",
    placeholder="Example: What is cyber crime?",
    height=80
)

if st.button("🚀 Ask AI") and question.strip():

    # User message
    st.markdown(f"<div class='chat-box user-msg'><b>You:</b> {question}</div>", unsafe_allow_html=True)

    with st.spinner("Thinking... 🤖"):
        time.sleep(0.3)

        try:
            resp = requests.post(API_URL, json={"question": question})
        except Exception as e:
            st.error(f"❌ Backend connection failed: {e}")
            st.stop()

    if resp.status_code != 200:
        st.error("❌ Server Error")
        st.code(resp.text)
        st.stop()

    try:
        data = resp.json()
    except:
        st.error("❌ Invalid JSON from server")
        st.code(resp.text)
        st.stop()

    # Backend error
    if "answer" not in data:
        st.error("⚠ Backend Error")
        st.json(data)
        st.stop()

    # Mode badge
    mode = data.get("mode", "AI")

    if mode == "PDF":
        badge = "<span class='badge-pdf'>PDF Mode</span>"
    else:
        badge = "<span class='badge-ai'>AI Mode</span>"

    # AI Response
    st.markdown(f"""
    <div class="chat-box bot-msg">
        {badge}
        <br><br>
        {data["answer"]}
    </div>
    """, unsafe_allow_html=True)
