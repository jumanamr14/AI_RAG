import time

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from retrieval import retrieve_chunks
from generation import generate_answer
from cost_tracking import calculate_cost

from config import (
    TOP_K,
    RETRIEVAL_MODE,
    USE_VERIFICATION
)


# Create the FastAPI application
app = FastAPI(
    title="SBES-369 RAG Teaching Assistant"
)


# Define the question format
class QuestionRequest(BaseModel):

    question: str = Field(min_length=1)


# Complete RAG pipeline
def answer_question(
    question,
    top_k=TOP_K,
    mode=RETRIEVAL_MODE,
    use_verification=USE_VERIFICATION
):

    # Record the starting time
    start_time = time.perf_counter()

    model_calls = []

    # Retrieve relevant chunks
    chunks, embedding_call = retrieve_chunks(
        question,
        top_k=top_k,
        mode=mode
    )

    model_calls.append(embedding_call)

    # Generate the final answer
    generated = generate_answer(
        question,
        chunks,
        use_verification=use_verification
    )

    # Collect generation and verification calls
    model_calls.extend(
        generated["model_calls"]
    )

    # Measure total online latency
    latency = time.perf_counter() - start_time

    # Return the complete JSON response
    return {
        "question": question,

        "answer": generated["answer"],

        "answerable": generated["answerable"],

        "retrieved_chunks": chunks,

        "citations": generated["citations"],

        "model_calls": model_calls,

        "latency_seconds": round(latency, 4),
        "estimated_cost_usd": calculate_cost(model_calls),

        "configuration": {
            "retrieval_mode": mode,
            "top_k": top_k,
            "verification": use_verification
        }
        
    }


# Backend status
@app.get("/")
def home():

    return {
        "status": "running",
        "message": "SBES-369 RAG Teaching Assistant"
    }


# Question-answering endpoint
@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    return answer_question(question)


# Serve the professional CourseLens frontend
FRONTEND_DIR = (
    Path(__file__).resolve().parent / "frontend"
)


@app.get("/chat", include_in_schema=False)
def chat_ui():

    return FileResponse(
        FRONTEND_DIR / "index.html",
        media_type="text/html"
    )