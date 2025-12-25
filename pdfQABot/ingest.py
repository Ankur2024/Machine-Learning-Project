import os
import shutil
import tempfile
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

st.set_page_config(page_title="PDF QA Bot", page_icon="📄")
st.title("📄 PDF Question Answering Bot")

# -------------------------------------------------
# Hugging Face Router Client
# -------------------------------------------------
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

# -------------------------------------------------
# Session State
# -------------------------------------------------
if "retriever" not in st.session_state:
    st.session_state.retriever = None
    st.session_state.temp_dir = None
    st.session_state.chunks = None

# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

# -------------------------------------------------
# Build RAG Pipeline
# -------------------------------------------------
def build_rag_pipeline(pdf_path: str, persist_dir: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    def clean_text(text: str) -> str:
        lines = text.splitlines()
        cleaned = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if "Announcement Page" in line:
                continue
            if line.replace(":", "").isdigit():
                continue
            cleaned.append(line)
        return " ".join(cleaned)

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)
    chunks = filter_complex_metadata(chunks)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    return vectordb.as_retriever(search_kwargs={"k": 10}), chunks

# -------------------------------------------------
# Handle Upload
# -------------------------------------------------
if uploaded_file and st.session_state.retriever is None:
    with st.spinner("Processing PDF..."):
        temp_dir = tempfile.mkdtemp()
        pdf_path = os.path.join(temp_dir, uploaded_file.name)

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.read())

        retriever, chunks = build_rag_pipeline(
            pdf_path=pdf_path,
            persist_dir=os.path.join(temp_dir, "chroma_db")
        )

        st.session_state.retriever = retriever
        st.session_state.temp_dir = temp_dir
        st.session_state.chunks = chunks

    st.success(f"PDF indexed successfully ({len(chunks)} chunks)")

    with st.expander("Sample Chunk"):
        st.write(chunks[0].page_content[:500])

# -------------------------------------------------
# LLM Call
# -------------------------------------------------
def ask_llm(context: str, question: str) -> str:
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3.2:novita",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a document-based question answering assistant. "
                    "Answer ONLY using the provided context. "
                    "If the answer is not in the context, say 'I don't know.'"
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
        temperature=0.0,
        max_tokens=512,
    )

    return response.choices[0].message.content.strip()

# -------------------------------------------------
# QA UI
# -------------------------------------------------
if st.session_state.retriever:
    question = st.text_input("Ask a question about the PDF")

    if question:
        with st.spinner("Thinking..."):
            docs = st.session_state.retriever.invoke(question)
            context = "\n\n".join(doc.page_content for doc in docs)
            answer = ask_llm(context, question)

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            for i, doc in enumerate(docs, 1):
                st.markdown(f"**Chunk {i}**")
                st.write(doc.page_content[:800])

# -------------------------------------------------
# Reset & Cleanup
# -------------------------------------------------
if st.session_state.retriever:
    if st.button("Reset / Upload New PDF"):
        shutil.rmtree(st.session_state.temp_dir, ignore_errors=True)
        st.session_state.clear()
        st.experimental_rerun()
