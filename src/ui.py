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

ALL = "All documents"


def show_sources(sources, citations):
    with st.expander("Sources"):
        for i, source in enumerate(sources):
            if i < len(citations):
                st.caption(f"{citations[i]['file']}, page {citations[i]['page']}")
            st.text(f"{source[:300]}...")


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
                st.session_state.picker = data["filename"]
                st.success(f"Successfully indexed {data['chunks_indexed']} chunks.")
            except httpx.HTTPError as e:
                st.error(f"❌ System Fault: {e}")

    try:
        files = httpx.get(f"{settings.api_base_url}/documents", timeout=10.0).json()["documents"]
    except (httpx.HTTPError, KeyError, ValueError):
        files = []
    if st.session_state.get("picker") not in [ALL, *files]:
        st.session_state.pop("picker", None)
    picked = st.selectbox("Ask about", [ALL, *files], key="picker")
    st.session_state.active_file = None if picked == ALL else picked

st.header("💬 Chat with your Data")

if st.session_state.active_file:
    st.caption(f"Currently analyzing: **{st.session_state.active_file}**")
elif not files:
    st.info("Please index a document in the sidebar to begin.")

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            show_sources(msg["sources"], msg.get("citations", []))

user_input = st.chat_input("Ask a question about your documents", disabled=not files)

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            sources, citations = [], []
            try:
                resp = httpx.post(
                    f"{settings.api_base_url}/ask",
                    json={"prompt": user_input, "target_file": st.session_state.active_file},
                    timeout=120.0,
                )
                resp.raise_for_status()
                data = resp.json()
                content = data["answer"]
                if not data.get("refused"):
                    sources, citations = data.get("sources", []), data.get("citations", [])
            except httpx.HTTPError as e:
                content = f"Request failed: {e}"

        st.write(content)
        if sources:
            show_sources(sources, citations)

    st.session_state.history.append(
        {"role": "assistant", "content": content, "sources": sources, "citations": citations}
    )
