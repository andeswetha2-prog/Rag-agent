import os
import shutil

from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse

from rag import (
    load_pdf,
    split_documents,
    create_vectorstore,
    create_rag_chain,
    ask_question
)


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
# 2. FASTAPI APP
# ============================================================

app = FastAPI(
    title="KT RAG Agent",
    version="1.0",
    description=(
        "A PDF-based Retrieval-Augmented Generation "
        "Knowledge Transfer Agent."
    )
)


# ============================================================
# 3. RAG STATE
# ============================================================

vectorstore = None
llm = None
retriever = None


# ============================================================
# 4. HOME PAGE
# ============================================================

@app.get("/", response_class=HTMLResponse)
def home():

    return """
<!DOCTYPE html>

<html>

<head>

    <title>KT RAG Agent</title>

    <style>

        body {
            font-family: Arial, sans-serif;
            max-width: 850px;
            margin: 50px auto;
            padding: 20px;
            background: #f7f7f7;
        }

        h1 {
            text-align: center;
        }

        .subtitle {
            text-align: center;
            color: #666;
            margin-bottom: 30px;
        }

        .box {
            background: white;
            padding: 25px;
            margin-top: 20px;
            border-radius: 12px;
            border: 1px solid #ddd;
        }

        input[type="file"] {
            margin-top: 10px;
        }

        textarea {
            width: 100%;
            height: 100px;
            margin-top: 10px;
            padding: 10px;
            box-sizing: border-box;
            border: 1px solid #ccc;
            border-radius: 6px;
            resize: vertical;
            font-size: 15px;
        }

        button {
            margin-top: 15px;
            padding: 10px 20px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
        }

        button:hover {
            opacity: 0.85;
        }

        .status {
            margin-top: 15px;
            font-weight: bold;
        }

        .answer {
            margin-top: 20px;
            padding: 20px;
            background: #f1f1f1;
            border-radius: 8px;
            white-space: pre-wrap;
            line-height: 1.6;
            min-height: 30px;
        }

    </style>

</head>


<body>


<h1>📚 KT RAG Agent</h1>

<p class="subtitle">
    Upload a PDF and ask questions about its contents.
</p>


<!-- =====================================================
     UPLOAD SECTION
====================================================== -->

<div class="box">

    <h2>1. Upload your PDF</h2>

    <input
        type="file"
        id="pdf"
        accept=".pdf"
    >

    <br>

    <button onclick="uploadPDF()">
        Upload PDF
    </button>

    <div
        id="uploadStatus"
        class="status"
    ></div>

</div>


<!-- =====================================================
     QUESTION SECTION
====================================================== -->

<div class="box">

    <h2>2. Ask a question</h2>

    <textarea
        id="question"
        placeholder="Ask something about your uploaded document..."
    ></textarea>

    <br>

    <button onclick="askQuestion()">
        Ask Question
    </button>

    <div
        id="answer"
        class="answer"
    ></div>

</div>


<script>


// ========================================================
// UPLOAD PDF
// ========================================================

async function uploadPDF() {

    const file =
        document
        .getElementById("pdf")
        .files[0];


    if (!file) {

        alert(
            "Please select a PDF first."
        );

        return;
    }


    const formData =
        new FormData();


    formData.append(
        "file",
        file
    );


    const status =
        document
        .getElementById(
            "uploadStatus"
        );


    status.innerText =
        "⏳ Uploading and processing PDF...";


    try {

        const response =
            await fetch(
                "/upload",
                {
                    method: "POST",
                    body: formData
                }
            );


        const data =
            await response.json();


        if (!response.ok) {

            status.innerText =
                "❌ " +
                (
                    data.message ||
                    "Upload failed."
                );

            return;
        }


        status.innerText =
            data.message;


    }

    catch (error) {

        status.innerText =
            "❌ Upload failed: " +
            error.message;

    }

}


// ========================================================
// ASK QUESTION
// ========================================================

async function askQuestion() {

    const question =
        document
        .getElementById("question")
        .value
        .trim();


    if (!question) {

        alert(
            "Please enter a question."
        );

        return;
    }


    const answerBox =
        document
        .getElementById("answer");


    answerBox.innerText =
        "⏳ Searching the document...";


    const formData =
        new FormData();


    formData.append(
        "question",
        question
    );


    try {

        const response =
            await fetch(
                "/ask",
                {
                    method: "POST",
                    body: formData
                }
            );


        const data =
            await response.json();


        // ------------------------------------------------
        // Handle HTTP errors
        // ------------------------------------------------

        if (!response.ok) {

            answerBox.innerText =
                "❌ " +
                (
                    data.answer ||
                    data.detail ||
                    "Something went wrong."
                );

            return;
        }


        // ------------------------------------------------
        // FIX [object Object]
        // ------------------------------------------------

        if (
            typeof data.answer === "string"
        ) {

            answerBox.innerText =
                data.answer;

        }

        else {

            answerBox.innerText =
                JSON.stringify(
                    data.answer,
                    null,
                    2
                );

        }


    }

    catch (error) {

        answerBox.innerText =
            "❌ Error connecting to the server: " +
            error.message;

    }

}


// ========================================================
// END SCRIPT
// ========================================================

</script>


</body>

</html>
"""


# ============================================================
# 5. UPLOAD PDF
# ============================================================

@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...)
):

    global vectorstore
    global llm
    global retriever


    # --------------------------------------------------------
    # Validate file
    # --------------------------------------------------------

    if not file.filename:

        return {
            "message":
                "No file was selected."
        }


    if not file.filename.lower().endswith(".pdf"):

        return {
            "message":
                "Please upload a PDF file."
        }


    # --------------------------------------------------------
    # Save uploaded PDF
    # --------------------------------------------------------

    file_path = "uploaded_document.pdf"


    try:

        with open(
            file_path,
            "wb"
        ) as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )


        # ----------------------------------------------------
        # Load PDF
        # ----------------------------------------------------

        documents = load_pdf(
            file_path
        )


        if not documents:

            return {
                "message":
                    "Could not read the PDF."
            }


        # ----------------------------------------------------
        # Split PDF into chunks
        # ----------------------------------------------------

        chunks = split_documents(
            documents
        )


        if not chunks:

            return {
                "message":
                    "Could not extract text from the PDF."
            }


        # ----------------------------------------------------
        # Create embeddings + vector store
        # ----------------------------------------------------

        vectorstore = create_vectorstore(
            chunks
        )


        # ----------------------------------------------------
        # Create LLM + retriever
        # ----------------------------------------------------

        llm, retriever = create_rag_chain(
            vectorstore
        )


        return {

            "message":
                (
                    "✅ PDF uploaded successfully! "
                    f"Created {len(chunks)} "
                    "document chunks. "
                    "You can now ask questions."
                )

        }


    except Exception as e:

        return {

            "message":
                (
                    "❌ Error processing PDF: "
                    f"{str(e)}"
                )

        }


# ============================================================
# 6. ASK QUESTION
# ============================================================

@app.post("/ask")
async def ask(
    question: str = Form(...)
):

    global llm
    global retriever


    # --------------------------------------------------------
    # Check if PDF has been uploaded
    # --------------------------------------------------------

    if retriever is None:

        return {

            "answer":
                "Please upload a PDF first."

        }


    if llm is None:

        return {

            "answer":
                "The AI model is not ready."

        }


    # --------------------------------------------------------
    # Generate RAG answer
    # --------------------------------------------------------

    try:

        answer = ask_question(
            question,
            llm,
            retriever
        )


        # ----------------------------------------------------
        # Make sure answer is plain text
        # ----------------------------------------------------

        if isinstance(answer, str):

            final_answer = answer

        else:

            final_answer = str(answer)


        return {

            "answer":
                final_answer

        }


    except Exception as e:

        return {

            "answer":
                (
                    "❌ Error generating answer: "
                    f"{str(e)}"
                )

        }


# ============================================================
# 7. HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    return {

        "status": "healthy",

        "rag_ready":
            retriever is not None

    }


# ============================================================
# 8. START SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn


    port = int(
        os.environ.get(
            "PORT",
            8000
        )
    )


    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port
    )