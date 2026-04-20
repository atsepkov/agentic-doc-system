"""
app.py — Streamlit chat interface.

Run with:
    streamlit run app.py
"""
import streamlit as st
from agent import run_agent
from config import cfg

st.set_page_config(
    page_title="Document Q&A Agent",
    page_icon="📄",
    layout="centered",
)

st.title("📄 Document Q&A Agent")
st.caption(
    f"Powered by {cfg.llm_provider} · "
    "Ask questions across your ingested documents"
)

# ---------------------------------------------------------------------------
# Session state — conversation persists within a browser session
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []      # list[dict] — the raw messages list
if "display" not in st.session_state:
    st.session_state.display = []      # list[{role, content}] for rendering

# ---------------------------------------------------------------------------
# Sidebar — quick actions
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Actions")

    if st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.session_state.display = []
        st.rerun()

    if st.button("📋 List ingested docs"):
        from tools import list_documents
        st.markdown(list_documents())

    st.divider()
    st.markdown("**Sample questions**")
    samples = [
        "What documents are available?",
        "Give me a brief summary of each document.",
        "What does the research say about food deprivation and cognitive performance?",
        "How does Paul Graham describe the relationship between hacking and painting?",
        "Based on what's in the knowledge base, how does inflation affect the case for real estate investing?",
    ]
    for q in samples:
        if st.button(q, key=q, use_container_width=True):
            st.session_state["pending_query"] = q
            st.rerun()

# ---------------------------------------------------------------------------
# Render chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.display:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------------------------------------------------------------------------
# Handle input — from text box OR sidebar sample button
# ---------------------------------------------------------------------------
pending = st.session_state.pop("pending_query", None)
user_input = st.chat_input("Ask a question about your documents…") or pending

if user_input:
    # Show user message immediately
    st.session_state.display.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run agent
    with st.chat_message("assistant"):
        with st.spinner("Researching…"):
            try:
                answer, updated_history = run_agent(
                    user_input,
                    st.session_state.history,
                    verbose=True,
                )
            except Exception as e:
                st.error(f"Agent error: {e}")
                st.session_state.display.append({"role": "assistant", "content": f"Error: {e}"})
                st.stop()
        st.markdown(answer)

    st.session_state.history = updated_history
    st.session_state.display.append({"role": "assistant", "content": answer})
