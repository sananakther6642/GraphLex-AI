import httpx
import streamlit as st

from src.config import settings

st.set_page_config(page_title="GraphLex AI", page_icon="🧠", layout="wide")
st.title("🧠 GraphLex AI: Secure Document Intelligence")

if "active_file" not in st.session_state:
    st.session_state.active_file = None
if "history" not in st.session_state:
    st.session_state.history = []

st.markdown("---")

with st.sidebar:
    st.header("📂 Document Ingestion")
    uploaded_file = st.file_uploader("Upload a PDF for analysis", type="pdf")

    if st.button("Index Document") and uploaded_file:
        with st.spinner("Indexing document..."):
            try:
                resp = httpx.post(
                    f"{settings.api_base_url}/ingest",
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                    timeout=120.0,
                )
                resp.raise_for_status()
                data = resp.json()
                st.session_state.active_file = data["filename"]
                st.session_state.history = []
                st.success(f"Successfully indexed {data['chunks_indexed']} chunks.")
            except httpx.HTTPError as e:
                st.error(f"❌ System Fault: {e}")

st.header("💬 Chat with your Data")

if st.session_state.active_file:
    st.caption(f"Currently analyzing: **{st.session_state.active_file}**")
else:
    st.info("Please index a document in the sidebar to begin.")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.markdown(f"{source[:300]}...")

user_input = st.chat_input(
    "Ask a question about the uploaded document", disabled=not st.session_state.active_file
)

if user_input and st.session_state.active_file:
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document..."):
            try:
                resp = httpx.post(
                    f"{settings.api_base_url}/ask",
                    json={"prompt": user_input, "target_file": st.session_state.active_file},
                    timeout=120.0,
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["answer"]
                sources = [] if data.get("refused") else data.get("sources", [])
            except httpx.HTTPError as e:
                content, sources = f"Request failed: {e}", []

        st.write(content)
        if sources:
            with st.expander("Sources"):
                for source in sources:
                    st.markdown(f"{source[:300]}...")

    st.session_state.history.append({"role": "assistant", "content": content, "sources": sources})
