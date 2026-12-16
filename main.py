import time
from pathlib import Path
from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval import retrieve_chunks
from generation import generate_answer
from config import TOP_K

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
# Create the FastAPI application
app = FastAPI(
    title="SBES-369 RAG Teaching Assistant"
)
\

# Define the expected request format
class QuestionRequest(BaseModel):

    question: str = Field(min_length=1)


# Connect the retrieval and generation pipelines
def answer_question(question, top_k=TOP_K):

    # Record the starting time
    start_time = time.perf_counter()

    # Retrieve the relevant lecture chunks
    chunks, embedding_call = retrieve_chunks(
        question,
        top_k=top_k
    )

    # Generate the answer
    generated = generate_answer(
        question,
        chunks
    )

    # Calculate the total processing time
    latency = time.perf_counter() - start_time

    # Combine all required information
    return {
        "question": question,

        "answer": generated["answer"],

        "answerable": generated["answerable"],

        "retrieved_chunks": chunks,

        "citations": generated["citations"],

        "model_calls": [
            embedding_call,
            generated["model_call"]
        ],

        "latency_seconds": round(latency, 4)
    }


# Create a simple health-check endpoint
@app.get("/")
def home():

    return {
        "status": "running",
        "message": "SBES-369 RAG Teaching Assistant"
    }


# Create the question-answering endpoint
@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    # Reject empty questions
    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    # Run the RAG pipeline
    return answer_question(question)

@app.get("/chat", include_in_schema=False)
def chat_ui():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        media_type="text/html"
    )