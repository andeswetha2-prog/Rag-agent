import os

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_community.vectorstores import FAISS


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found. "
        "Make sure your .env file contains GOOGLE_API_KEY."
    )


# ============================================================
# 2. LOAD PDF
# ============================================================

def load_pdf(pdf_path: str):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    return documents


# ============================================================
# 3. SPLIT DOCUMENT INTO CHUNKS
# ============================================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    return chunks


# ============================================================
# 4. CREATE VECTOR STORE
# ============================================================

def create_vectorstore(chunks):

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY
    )

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectorstore


# ============================================================
# 5. CREATE LLM + RETRIEVER
# ============================================================

def create_rag_chain(vectorstore):

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0,
        max_tokens=500
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 4
        }
    )

    return llm, retriever


# ============================================================
# 6. ASK QUESTION
# ============================================================
def ask_question(question, llm, retriever):

    # Retrieve relevant document chunks
    documents = retriever.invoke(question)

    # Combine retrieved content
    context = "\n\n".join(
        doc.page_content
        for doc in documents
    )

    prompt = f"""
You are a helpful RAG assistant.

Answer the question using ONLY the provided context.

Context:
{context}

Question:
{question}

Give a clear and concise answer.
"""

    response = llm.invoke(prompt)

    # Gemini may return structured content
    if isinstance(response.content, list):

        text_parts = []

        for item in response.content:

            if (
                isinstance(item, dict)
                and item.get("type") == "text"
            ):
                text_parts.append(
                    item.get("text", "")
                )

        return "\n".join(text_parts)

    # Normal string response
    return str(response.content)