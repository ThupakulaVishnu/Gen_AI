import hashlib
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from rag import ingest_pdf
from app import ask_question


# 1. FastAPI initialization

app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# 2. Upload PDF API

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    file_bytes = await file.read()

    # Generate unique filename
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    pdf_path = UPLOAD_DIR / f"{file_hash}.pdf"

    # Save PDF only if it doesn't exist
    if not pdf_path.exists():   #--> it file not there add the file

        with open(pdf_path, "wb") as f:
            f.write(file_bytes)   # --> Writes the actual PDF bytes into the file.

    try:

        # Ingest PDF into ChromaDB
        result = ingest_pdf(pdf_path)

        return {
            "message": "PDF processed successfully",
            "filename": file.filename,
            "pages": result["pages"],
            "chunks": result["chunks"],
            "new_chunks": result["new_chunks"],
            "already_uploaded": result["already_uploaded"]
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# 3. Question request model

class QuestionRequest(BaseModel):
    question: str
    session_id: str

# 4. Ask question API
@app.post("/ask")
def ask_question_api(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    response = ask_question(
        question,
        request.session_id
    )

    return StreamingResponse(
        response,
        media_type="text/plain"
    )