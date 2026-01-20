import streamlit as st
import requests

# -----------------------
# App Config
# -----------------------
st.set_page_config(
    page_title="MindGraph AI",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 MindGraph AI – Agentic Chatbot")
st.caption("LangGraph • Groq • Gemini • Tavily • FastAPI")

# -----------------------
# Backend URL
# -----------------------
BACKEND_URL = "http://127.0.0.1:9999/chat"

# -----------------------
# Sidebar – Model Settings
# -----------------------
st.sidebar.header("⚙️ Model Settings")

model_provider = st.sidebar.selectbox(
    "Model Provider",
    options=["groq", "google"]
)

if model_provider == "groq":
    model_name = st.sidebar.selectbox(
        "Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.3-8b-instant",
            "mixtral-8x7b-32768"
        ]
    )
else:
    model_name = st.sidebar.selectbox(
        "Model",
        options=["gemini-1.5-flash"]
    )

allow_search = st.sidebar.checkbox("Enable Web Search (Tavily)", value=True)

# -----------------------
# System Prompt
# -----------------------
system_prompt = st.text_area(
    "🧠 System Prompt",
    value="You are a smart, friendly AI assistant. Use tools when helpful and answer clearly.",
    height=100
)

# -----------------------
# User Input
# -----------------------
user_query = st.text_area(
    "💬 Your Question",
    placeholder="Ask me anything...",
    height=120
)

# -----------------------
# Submit Button
# -----------------------
if st.button("🚀 Ask MindGraph AI"):
    if not user_query.strip():
        st.warning("Please enter a question.")
    else:
        payload = {
            "model_name": model_name,
            "model_provider": model_provider,
            "system_prompt": system_prompt,
            "messages": [user_query],
            "allow_search": allow_search
        }

        with st.spinner("Thinking... 🤖"):
            try:
                response = requests.post(
                    BACKEND_URL,
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:
                    answer = response.json()["response"]
                    st.success("✅ Response")
                    st.write(answer)
                else:
                    st.error(f"❌ Backend error: {response.text}")

            except Exception as e:
                st.error(f"❌ Failed to connect to backend: {e}")
