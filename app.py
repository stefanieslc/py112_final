import os
import streamlit as st
from rag.care_assistant import CareAssistant

st.set_page_config(
    page_title="CareCoord AI | Early Intervention Assistant",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FFE4EC;
    }
    [data-testid="stSidebar"] {
        background-color: #FFD1DF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_api_key() -> str:
    """Reads GEMINI_API_KEY from environment variables or Streamlit cloud secrets."""
    env_key = os.getenv("GEMINI_API_KEY", "")
    if env_key:
        return env_key
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return ""


def load_sample_docs(assistant: CareAssistant) -> None:
    """Automatically ingests all .txt and .json files from the data/ folder."""
    if not os.path.exists("data"):
        return
    for fname in sorted(os.listdir("data")):
        if not fname.lower().endswith((".txt", ".json")):
            continue
        path = os.path.join("data", fname)
        if os.path.isfile(path):
            with open(path, "rb") as f:
                assistant.ingest_file(fname, f.read())


api_key = load_api_key()

st.title("CareCoord AI: Early Intervention Scheduling & Care Assistant")
st.markdown(
    "Designed for **Early Intervention Service Coordinators and Therapists** to look up "
    "scheduling rules, telehealth eligibility, client IFSP preferences, and therapist matches."
)

if not api_key:
    st.error(
        'Missing `GEMINI_API_KEY`. In your terminal, run `export GEMINI_API_KEY="AIza..."` '
        "before starting Streamlit."
    )
    st.stop()

if "assistant" not in st.session_state:
    st.session_state.assistant = CareAssistant(api_key=api_key)
    with st.spinner("Loading sample Early Intervention documents..."):
        try:
            load_sample_docs(st.session_state.assistant)
        except Exception as e:
            st.error(f"Error loading sample documents: {e}")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar: Document Management ---
with st.sidebar:
    st.header("📂 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload Additional Policies or Records (.txt, .json)",
        type=["txt", "json"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uf in uploaded_files:
            try:
                added = st.session_state.assistant.ingest_file(uf.name, uf.read())
                if added > 0:
                    st.success(f"Indexed {uf.name} ({added} chunks)")
            except Exception as e:
                st.error(f"Error reading {uf.name}: {e}")

    st.divider()
    st.subheader("Currently Loaded Files")
    if st.session_state.assistant.loaded_files:
        for f in st.session_state.assistant.loaded_files:
            st.write(f"✅ `{f}`")
    else:
        st.info("No documents indexed yet.")

# --- Main View: Example Prompts & Chat ---
with st.expander("💡 Example Questions to Test", expanded=True):
    st.markdown(
        "- *UCI 7000000 missed today's OT session due to illness—within how many days must we reschedule, and what is their preferred schedule and location?*\n"
        "- *Why is therapist_id 1 a good match for UCI 7000001 in Alhambra, and what are their available hours?*\n"
        "- *We have a new referral in Pasadena needing Speech-Language Pathology—which therapist covers that area and when do they work?*\n"
        "- *What is the therapist mileage reimbursement rate?* (Tests the 'I don't know' guardrail)"
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Retrieved References"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**{s['source']}** (Chunk {s['chunk_id']} | Similarity: `{s['score']}`)"
                    )
                    st.caption(s["text"])

if prompt := st.chat_input("Ask about scheduling policies, clients, or therapists..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating response..."):
            result = st.session_state.assistant.answer_question(prompt, top_k=4)
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("📚 Retrieved References"):
                    for s in result["sources"]:
                        st.markdown(
                            f"**{s['source']}** (Chunk {s['chunk_id']} | Similarity: `{s['score']}`)"
                        )
                        st.caption(s["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
