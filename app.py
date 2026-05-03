import os
import tempfile
from dotenv import load_dotenv

import streamlit as st

from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------- Styling ----------
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg,#0f172a,#020617);
    color: white;
}
.stChatMessage {
    border-radius: 15px;
    padding: 10px;
}
.block-container {
    padding-top: 2rem;
}
.title {
    font-size: 42px;
    font-weight: 800;
    color: #38bdf8;
}
.subtitle {
    font-size: 18px;
    color: #cbd5e1;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">📄 PDF RAG Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload a PDF • Build embeddings • Ask questions</div>',
    unsafe_allow_html=True
)

# ---------- Models ----------
embedding_model = MistralAIEmbeddings(model="mistral-embed")
llm = ChatMistralAI(model="mistral-small-2506")

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful assistant. Answer only using the provided context. "
     "If answer is not present, say you don't know."),
    ("human",
     """Context:
{context}

Question:
{question}
""")
])

# ---------- Session ----------
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Upload PDF")
    uploaded_file = st.file_uploader("Choose PDF", type=["pdf"])

    if uploaded_file is not None:
        with st.spinner("Processing PDF..."):
            temp_dir = tempfile.mkdtemp()
            pdf_path = os.path.join(temp_dir, uploaded_file.name)

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.read())

            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )
            chunks = splitter.split_documents(docs)

            db_path = os.path.join(temp_dir, "chroma_db")

            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=embedding_model,
                persist_directory=db_path
            )

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 4,
                    "fetch_k": 20,
                    "lambda_mult": 0.5
                }
            )

            st.session_state.retriever = retriever

        st.success("PDF indexed successfully ✅")
        st.write(f"Pages loaded: {len(docs)}")
        st.write(f"Chunks created: {len(chunks)}")

# ---------- Chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- Chat ----------
question = st.chat_input("Ask a question about the uploaded PDF...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if st.session_state.retriever is None:
            answer = "Please upload a PDF first."
            st.markdown(answer)
        else:
            with st.spinner("Thinking..."):
                retrieved_docs = st.session_state.retriever.invoke(question)

                context = "\n\n".join(
                    doc.page_content for doc in retrieved_docs
                )

                final_prompt = prompt.invoke({
                    "context": context,
                    "question": question
                })

                response = llm.invoke(final_prompt)
                answer = response.content

                st.markdown(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })