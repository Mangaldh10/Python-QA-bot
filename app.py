import streamlit as st

# Backend imports
from connect_memory_with_llm import (
    load_vector_db,
    load_llm,
    answer_question
)

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Python QA Bot",
    page_icon="🐍",
    layout="wide"
)

# -----------------------------
# Cache Backend Resources
# -----------------------------
@st.cache_resource
def load_backend():
    vector_db = load_vector_db()
    llm = load_llm()
    return vector_db, llm

vector_db, llm = load_backend()

# -----------------------------
# Initialize Chat History
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Header
# -----------------------------
st.title("🐍 Python QA Bot")
st.caption("Ask Python questions. Clear answers. No guessing.")

# -----------------------------
# Display Chat History
# -----------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------------
# Chat Input
# -----------------------------
user_input = st.chat_input("Ask a Python question...")

if user_input:
    # Save and display user message
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get answer from backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = answer_question(
                vector_db=vector_db,
                llm=llm,
                question=user_input
            )
            st.markdown(answer)

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
