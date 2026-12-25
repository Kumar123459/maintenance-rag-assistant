
import streamlit as st
from dotenv import load_dotenv

from document_loader import load_documents
from chunking import split_documents
from embeddings import get_embeddings
from vector_store import (
    create_vector_store,
    load_vector_store
)
from retriever import retrieve_documents
from llm_handler import generate_answer

load_dotenv()

st.set_page_config(
    page_title="Maintenance RAG Assistant",
    page_icon="🛠️",
    layout="wide"
)

st.title("🛠️ Maintenance RAG Assistant")

st.write(
    "Ask questions about industrial maintenance "
    "using your document knowledge base."
)

# Sidebar
with st.sidebar:

    st.header("Knowledge Base")

    if st.button("Build Knowledge Base"):

        with st.spinner("Processing documents..."):

            documents = load_documents("documents")

            if not documents:
                st.error("No PDF or TXT documents found.")

            else:

                chunks = split_documents(documents)

                embeddings = get_embeddings()

                create_vector_store(
                    chunks,
                    embeddings
                )

                st.success(
                    f"Successfully indexed {len(chunks)} chunks!"
                )

    top_k = st.slider(
        "Number of retrieved chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("chunks"):

            with st.expander("Retrieved Chunks"):

                for i, chunk in enumerate(
                    message["chunks"], start=1
                ):

                    st.markdown(f"**Chunk {i}**")
                    st.caption(chunk["source"])
                    st.write(chunk["content"])


# User question
question = st.chat_input(
    "Ask a maintenance question..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching maintenance documents..."
            ):

                embeddings = get_embeddings()

                vector_store = load_vector_store(
                    embeddings
                )

                if vector_store is None:

                    st.warning(
                        "Please build the knowledge base first."
                    )

                else:

                    retrieved_docs = retrieve_documents(
                        vector_store,
                        question,
                        top_k
                    )

                    answer = generate_answer(
                        question,
                        retrieved_docs
                    )

                    st.markdown(answer)

                    chunks = []

                    for doc in retrieved_docs:

                        chunks.append({
                            "source": doc.metadata.get(
                                "source", "Unknown"
                            ),
                            "content": doc.page_content
                        })

                    with st.expander(
                        "Retrieved Source Chunks",
                        expanded=True
                    ):

                        if not chunks:
                            st.write("No chunks retrieved.")

                        for i, chunk in enumerate(
                            chunks, start=1
                        ):

                            st.markdown(f"**Chunk {i}**")
                            st.caption(chunk["source"])
                            st.write(chunk["content"])
                            st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "chunks": chunks
                    })

        except Exception as e:

            st.error(f"Error: {e}")
