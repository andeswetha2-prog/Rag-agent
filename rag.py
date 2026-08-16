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
        "Make sure GOOGLE_API_KEY is set."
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
# 5. CREATE LLM
# ============================================================

def create_rag_chain(vectorstore):

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=GOOGLE_API_KEY,
        temperature=0,
        max_tokens=500
    )

    return llm, vectorstore


# ============================================================
# 6. EXTRACT GEMINI TEXT
# ============================================================

def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if (
                isinstance(item, dict)
                and item.get("type") == "text"
            ):
                text_parts.append(
                    item.get("text", "")
                )

        return "\n".join(text_parts)

    return str(content)


# ============================================================
# 7. ASK QUESTION
# ============================================================

def ask_question(question, llm, vectorstore):

    # --------------------------------------------------------
    # Retrieve documents WITH similarity scores
    # --------------------------------------------------------

    results = vectorstore.similarity_search_with_score(
        question,
        k=4
    )

    if not results:

        return (
            "I couldn't find relevant information "
            "in the uploaded document."
        )


    # --------------------------------------------------------
    # Check relevance
    # --------------------------------------------------------
    #
    # FAISS returns L2 distance.
    # LOWER distance = MORE similar.
    #
    # We use a conservative threshold so unrelated
    # questions don't automatically get PDF content.
    #

    RELEVANCE_THRESHOLD = 1.2

    relevant_documents = [
        document
        for document, score in results
        if score <= RELEVANCE_THRESHOLD
    ]


    # --------------------------------------------------------
    # No relevant document found
    # --------------------------------------------------------

    if not relevant_documents:

        return (
            "I couldn't find relevant information "
            "in the uploaded document."
        )


    # --------------------------------------------------------
    # Build context
    # --------------------------------------------------------

    context = "\n\n".join(
        document.page_content
        for document in relevant_documents
    )


    # --------------------------------------------------------
    # Ask Gemini using ONLY retrieved context
    # --------------------------------------------------------

    prompt = f"""
You are a document-based RAG assistant.

Answer the user's question using ONLY the information
contained in the provided document context.

If the answer is not present in the context, say:

"I couldn't find relevant information in the uploaded document."

Do not use outside knowledge.
Do not guess.
Do not invent information.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear and concise answer.
"""

    response = llm.invoke(prompt)

    return extract_text(response.content)
