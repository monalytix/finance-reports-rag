import os
import streamlit as st

from rag.pipeline import create_vector_store, ask_question

st.set_page_config(
    page_title="Monalytix Financial Intelligence",
    page_icon="📊",
    layout="wide"
)

# Load server-side API credentials securely.
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

# Temporary access gate to limit public API usage.
if not st.session_state.get("authorized", False):
    st.title("Monalytix Financial Intelligence")
    password = st.text_input(
        "Demo access code",
        type="password"
    )
    if st.button("Enter demo"):
        if password == st.secrets["DEMO_PASSWORD"]:
            st.session_state.authorized = True
            st.rerun()
        else:
            st.error("Invalid access code")
    st.stop()


@st.cache_resource(show_spinner="Indexing annual report...")
def load_knowledge_base():
    return create_vector_store("data/Microsoft_2026_Annual_Report.pdf")


st.title("📊 Monalytix Financial Intelligence")
st.caption(
    "Explore company annual reports using "
    "AI-powered document intelligence."
)

st.info(
    "Demo knowledge base: one annual report. "
    "Answers are experimental and should be "
    "verified against original disclosures."
)

with st.sidebar:
    st.header("Knowledge Base")
    st.success("Annual report loaded")
    st.write("Retrieval: semantic search")
    st.write("Sources: document excerpts")
    st.divider()
    st.caption("Built by Monalytix")


vector_store = load_knowledge_base()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View retrieved evidence"):
                for source in message["sources"]:
                    st.markdown(f"**Source [{source['id']}]**")
                    st.caption(str(source["metadata"]))
                    st.text(source["text"])


question = st.chat_input(
    "Ask a question about the annual report..."
)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("assistant"):
        with st.spinner("Researching the report..."):
            answer, sources = ask_question(
                vector_store, question
            )

        st.markdown(answer)

        with st.expander("View retrieved evidence"):
            for source in sources:
                st.markdown(f"**Source [{source['id']}]**")
                st.caption(str(source["metadata"]))
                st.text(source["text"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources
    })
