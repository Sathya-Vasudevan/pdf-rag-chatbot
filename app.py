
import streamlit as st
import chromadb
import hashlib

from sentence_transformers import SentenceTransformer
from pdf_processor import extract_pages
from embeddings import generate_embeddings
from vector_store import store_embeddings
from answer_generator import (
    generate_answer,
    rewrite_question,
    check_context_support
)


st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon="📚",
    layout="wide"
)


# Load embedding model
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# Sidebar
with st.sidebar:

    st.title("📚 PDF AI Assistant")

    st.write("Your personal document assistant.")

    st.divider()

    st.subheader("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"]
    )

    st.divider()

    # Download chat history
    if st.session_state["chat_history"]:

        chat_text = ""

        for message in st.session_state["chat_history"]:

            if message["role"] == "user":

                chat_text += f"\nYou: {message['content']}\n"

            else:

                chat_text += f"\nAssistant: {message['content']}\n"

                for index, source in enumerate(
                    message.get("sources", [])
                ):

                    chat_text += (
                        f"\nSource {index + 1} "
                        f"(Page {source['page']}):\n"
                        f"{source['text']}\n"
                    )

                chat_text += "\n" + "-" * 40 + "\n"

        st.download_button(
            label="⬇️ Download Chat History",
            data=chat_text,
            file_name="chat_history.txt",
            mime="text/plain"
        )

    # Clear chat
    if st.button("🗑️ Clear Chat"):

        st.session_state["chat_history"] = []

        st.rerun()


# Main page
st.title("💬 Chat with your PDF")

st.write(
    "Upload a document and ask questions to get answers from its content."
)


# PDF upload and processing
if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    file_id = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("processed_file_id") != file_id:

        st.session_state["pdf_processed"] = False

        st.session_state["chat_history"] = []

    st.info(f"📄 Selected document: {uploaded_file.name}")

    if st.button("⚙️ Process PDF"):

        st.session_state["pdf_processed"] = False

        try:

            with st.spinner("Processing your PDF..."):

                # Save uploaded PDF
                with open("uploaded.pdf", "wb") as file:
                    file.write(pdf_bytes)

                # Extract individual pages
                pages = extract_pages("uploaded.pdf")

                # Generate chunks, embeddings and page numbers
                chunks, embeddings, page_numbers = generate_embeddings(
                    pages,
                    model
                )

                # Store everything in ChromaDB
                collection = store_embeddings(
                    chunks,
                    embeddings,
                    page_numbers
                )

                st.session_state["pdf_processed"] = True

                st.session_state["processed_file_id"] = file_id

                st.session_state["chat_history"] = []

                st.success("PDF processed successfully!")

                st.write("Total pages:", len(pages))

                st.write("Total text chunks:", len(chunks))

        except Exception as e:

            st.error(f"Error processing PDF: {e}")


# Chat section
if (
    uploaded_file is not None
    and st.session_state.get("pdf_processed", False)
    and st.session_state.get("processed_file_id") == file_id
):

    st.divider()

    st.subheader("Ask your document anything!")

    # Display previous conversation
    for message in st.session_state["chat_history"]:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message["role"] == "assistant":

                sources = message.get("sources", [])

                if sources:

                    with st.expander("📚 View source references"):

                        for index, source in enumerate(sources):

                            st.markdown(
                                f"**Source {index + 1} — Page {source['page']}**"
                            )

                            st.write(source["text"])

                            st.divider()


    # Question input
    question = st.chat_input("Type your question here...")

    if question:

        # Get previous conversation before adding current answer
        previous_history = st.session_state["chat_history"].copy()

        # Save and display user question
        st.session_state["chat_history"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)


        # Generate answer
        with st.chat_message("assistant"):

            with st.spinner("Finding your answer..."):

                try:

                    client = chromadb.PersistentClient(
                        path="./chroma_db"
                    )

                    collection = client.get_collection(
                        name="uploaded_pdf"
                    )

                    # Rewrite follow-up question
                    search_question = rewrite_question(
                        question,
                        previous_history
                    )

                    # Generate embedding
                    question_embedding = model.encode(
                        [search_question]
                    )

                    # Search ChromaDB
                    results = collection.query(
                        query_embeddings=question_embedding.tolist(),
                        n_results=min(3, collection.count()),
                        include=["documents", "metadatas", "distances"]
                    )

                    distances = results.get("distances")

                    print("Retrieval distance scores:", distances)

                    documents = results.get("documents")
                    metadatas = results.get("metadatas")

                    if documents and documents[0]:

                        # Combine retrieved chunks
                        context = "\n".join(documents[0])

                        # Check whether PDF context supports the answer
                        is_supported = check_context_support(
                            search_question,
                            context
                        )

                        if is_supported:

                            # Generate answer only if supported
                            answer = generate_answer(
                                question,
                                context,
                                previous_history
                            )

                        else:

                            answer = (
                                "The information is not available "
                                "in the document."
                            )

                        # Collect source passages and page numbers
                        sources = []

                        for index, document in enumerate(documents[0]):

                            metadata = metadatas[0][index]

                            sources.append({
                                "page": metadata["page"],
                                "text": document
                            })

                    else:

                        answer = (
                            "The information is not available "
                            "in the document."
                        )

                        sources = []


                    st.write(answer)

                    # Display source references
                    if sources:

                        with st.expander("📚 View source references"):

                            for index, source in enumerate(sources):

                                st.markdown(
                                    f"**Source {index + 1} — Page {source['page']}**"
                                )

                                st.write(source["text"])

                                st.divider()


                    # Save answer and source references
                    st.session_state["chat_history"].append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                    # Refresh the interface
                    st.rerun()


                except Exception as e:

                    st.error(f"Error generating answer: {e}")
