import os
import logging

import streamlit as st

from agent import ask_agent
from database import initialize_database

logging.basicConfig(level=logging.INFO)

# Initialize the database: creates tables and seeds the starter courses
# when the courses table is empty. Safe to call on every Streamlit rerun.
initialize_database()


def _get_config(key):
    """Read configuration from the environment, then Streamlit secrets.

    Locally this reads `.env` (loaded by `agent.py` via python-dotenv).
    On Streamlit Community Cloud it falls back to App settings > Secrets,
    so `GROQ_API_KEY` is never stored in the repository.
    """
    value = os.getenv(key)
    if value:
        return value
    try:
        return st.secrets[key]
    except Exception:
        return None


# Fail at startup with a clear, user-safe message when Groq is not configured.
if not _get_config("GROQ_API_KEY"):
    st.set_page_config(
        page_title="CampusIQ - Student Assistant",
        page_icon="\U0001F393",
        layout="centered",
    )
    st.title("\U0001F393 CampusIQ")
    st.subheader("Your Intelligent Student Assistant")
    st.error(
        "Configuration error: GROQ_API_KEY is not set.\n\n"
        "Running locally: create a `.env` file in the project folder with\n"
        "    GROQ_API_KEY=your_groq_api_key\n"
        "and optionally `GROQ_MODEL` (default: llama-3.1-8b-instant).\n\n"
        "Deploying to Streamlit Community Cloud: add GROQ_API_KEY (and "
        "GROQ_MODEL) in App settings > Secrets, then redeploy.\n\n"
        "After adding the key, restart the app."
    )
    st.stop()

GROQ_MODEL = _get_config("GROQ_MODEL") or "llama-3.1-8b-instant"

st.set_page_config(
    page_title="CampusIQ - Student Assistant",
    page_icon="\U0001F393",
    layout="centered",
)

st.title("\U0001F393 CampusIQ")
st.subheader("Your Intelligent Student Assistant")
st.write("Ask me about courses, eligibility, or student support.")

# Session state: chat history for display, agent history for the LangChain agent.
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent_history" not in st.session_state:
    st.session_state.agent_history = []

# Sidebar
with st.sidebar:
    st.header("\U0001F393 CampusIQ")
    st.write("Available services")
    st.write("\U0001F4DA Course Search - find courses by name or keyword")
    st.write("\u2705 Eligibility Check - check if you qualify for a course")
    st.write("\U0001F3AB Support Ticket - create a support ticket")
    st.divider()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.agent_history = []
        st.rerun()

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
question = st.chat_input("Ask your question here...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.agent_history.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("CampusIQ is thinking..."):
            try:
                answer, new_history = ask_agent(
                    question, st.session_state.agent_history.copy()
                )

                if not isinstance(answer, str):
                    answer = str(answer)
                if not answer.strip():
                    answer = (
                        "I'm sorry, I couldn't produce an answer. "
                        "Please try again."
                    )

                st.markdown(answer)

                # Keep conversation history safely (never mutate caller-owned lists).
                st.session_state.agent_history.extend(new_history)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )
            except Exception:
                logging.exception("CampusIQ request failed")
                st.error(
                    "CampusIQ couldn't complete that request. "
                    "Please try again."
                )
