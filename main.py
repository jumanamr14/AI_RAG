import time

from pathlib import Path
<<<<<<< HEAD
from typing import Optional

from fastapi.responses import FileResponse
=======
>>>>>>> origin/rag-optimization
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from retrieval import retrieve_chunks, LECTURES
from generation import generate_answer
<<<<<<< HEAD
from config import TOP_K
from controls import (
    MODELS, INFERENCE, REASONING, STRATEGY, STYLE,
    DEFAULTS, options_payload
)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

=======
from cost_tracking import calculate_cost

from config import (
    TOP_K,
    RETRIEVAL_MODE,
    USE_VERIFICATION
)


>>>>>>> origin/rag-optimization
# Create the FastAPI application
app = FastAPI(
    title="SBES-369 RAG Teaching Assistant"
)


<<<<<<< HEAD
# Define the expected request format.
# Every control is optional, so older clients keep working.
=======
# Define the question format
>>>>>>> origin/rag-optimization
class QuestionRequest(BaseModel):

    question: str = Field(min_length=1)
    top_k: int = Field(default=TOP_K, ge=1, le=10)
    lecture: Optional[str] = None
    model: Optional[str] = None
    inference: str = DEFAULTS["inference"]
    reasoning: str = DEFAULTS["reasoning"]
    strategy: str = DEFAULTS["strategy"]
    style: str = DEFAULTS["style"]


# Reject any control value that is not in the allowed lists
def validate_controls(request):

    checks = [
        ("model", request.model or DEFAULTS["model"], MODELS),
        ("inference", request.inference, INFERENCE),
        ("reasoning", request.reasoning, REASONING),
        ("strategy", request.strategy, STRATEGY),
        ("style", request.style, STYLE),
    ]

    for name, value, allowed in checks:
        if value not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid {name}: {value!r}. "
                       f"Allowed: {list(allowed)}"
            )

    if request.lecture and request.lecture not in LECTURES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown lecture: {request.lecture!r}."
        )


<<<<<<< HEAD
# Connect the retrieval and generation pipelines
def answer_question(
    question,
    top_k=TOP_K,
    lecture=None,
    model=None,
    inference=DEFAULTS["inference"],
    reasoning=DEFAULTS["reasoning"],
    strategy=DEFAULTS["strategy"],
    style=DEFAULTS["style"]
=======
# Complete RAG pipeline
def answer_question(
    question,
    top_k=TOP_K,
    mode=RETRIEVAL_MODE,
    use_verification=USE_VERIFICATION
>>>>>>> origin/rag-optimization
):

    # Record the starting time
    start_time = time.perf_counter()

    model_calls = []

    # Retrieve relevant chunks
    chunks, embedding_call = retrieve_chunks(
        question,
        top_k=top_k,
<<<<<<< HEAD
        lecture=lecture
    )

    if chunks:

        # Generate the answer
        generated = generate_answer(
            question,
            chunks,
            model=model,
            inference=inference,
            reasoning=reasoning,
            strategy=strategy,
            style=style
        )

    else:

        # Nothing to ground an answer on
        generated = {
            "answer": (
                "No lecture content was found to answer "
                "this question."
            ),
            "answerable": False,
            "citations": [],
            "model_call": None
        }
=======
        mode=mode
    )

    model_calls.append(embedding_call)

    # Generate the final answer
    generated = generate_answer(
        question,
        chunks,
        use_verification=use_verification
    )
>>>>>>> origin/rag-optimization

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

<<<<<<< HEAD
        "model_calls": [
            call for call in
            (embedding_call, generated["model_call"])
            if call
        ],

        "controls": {
            "model": model or DEFAULTS["model"],
            "inference": inference,
            "reasoning": reasoning,
            "strategy": strategy,
            "style": style,
            "top_k": top_k,
            "lecture": lecture
        },

        "latency_seconds": round(latency, 4)
=======
        "model_calls": model_calls,

        "latency_seconds": round(latency, 4),
        "estimated_cost_usd": calculate_cost(model_calls),

        "configuration": {
            "retrieval_mode": mode,
            "top_k": top_k,
            "verification": use_verification
        }
        
>>>>>>> origin/rag-optimization
    }


# Backend status
@app.get("/")
def home():

    return {
        "status": "running",
        "message": "SBES-369 RAG Teaching Assistant"
    }


<<<<<<< HEAD
# Tell the UI which controls and values exist
@app.get("/options")
def options():

    return options_payload(LECTURES)


# Create the question-answering endpoint
=======
# Question-answering endpoint
>>>>>>> origin/rag-optimization
@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

<<<<<<< HEAD
    validate_controls(request)

    # Run the RAG pipeline
    return answer_question(
        question,
        top_k=request.top_k,
        lecture=request.lecture or None,
        model=request.model,
        inference=request.inference,
        reasoning=request.reasoning,
        strategy=request.strategy,
        style=request.style
    )

=======
    return answer_question(question)
>>>>>>> origin/rag-optimization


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