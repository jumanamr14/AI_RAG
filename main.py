
import time

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from retrieval import retrieve_chunks, LECTURES
from generation import generate_answer
from config import (
    TOP_K,
    RETRIEVAL_MODE,
    USE_VERIFICATION
)
from controls import (
    MODELS, INFERENCE, REASONING, STRATEGY, STYLE,
    DEFAULTS, options_payload
)
from cost_tracking import calculate_cost


FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"


# Create the FastAPI application
app = FastAPI(
    title="SBES-369 RAG Teaching Assistant"
)


# Define the expected request format
class QuestionRequest(BaseModel):

    question: str = Field(min_length=1)
    top_k: int = Field(default=TOP_K, ge=1, le=10)
    lecture: Optional[str] = None

    model: Optional[str] = None
    inference: str = DEFAULTS["inference"]
    reasoning: str = DEFAULTS["reasoning"]
    strategy: str = DEFAULTS["strategy"]
    style: str = DEFAULTS["style"]


# Validate all user-selected controls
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


# Complete RAG pipeline
def answer_question(
    question,
    top_k=TOP_K,
    lecture=None,
    model=None,
    inference=DEFAULTS["inference"],
    reasoning=DEFAULTS["reasoning"],
    strategy=DEFAULTS["strategy"],
    style=DEFAULTS["style"],
    mode=RETRIEVAL_MODE,
    use_verification=USE_VERIFICATION
):

    # Record starting time
    start_time = time.perf_counter()

    model_calls = []

    # Retrieve relevant chunks
    chunks, embedding_call = retrieve_chunks(
        question,
        top_k=top_k,
        lecture=lecture,
        mode=mode
    )

    if embedding_call:
        model_calls.append(embedding_call)

    # Generate an answer if relevant chunks exist
    if chunks:

        generated = generate_answer(
            question,
            chunks,
            model=model,
            inference=inference,
            reasoning=reasoning,
            strategy=strategy,
            style=style,
            use_verification=use_verification
        )

        # Support both generation response formats
        # model_calls (new version) and model_call (old version)
        generation_calls = generated.get("model_calls", [])

        if not generation_calls:

            single_call = generated.get("model_call")

            if single_call:
                generation_calls = [single_call]

        model_calls.extend(generation_calls)

    else:

        # No lecture content was found
        generated = {
            "answer": (
                "No lecture content was found to answer "
                "this question."
            ),
            "answerable": False,
            "citations": [],
            "model_calls": []
        }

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

        "controls": {
            "model": model or DEFAULTS["model"],
            "inference": inference,
            "reasoning": reasoning,
            "strategy": strategy,
            "style": style,
            "top_k": top_k,
            "lecture": lecture
        },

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


# Tell the UI which controls and values exist
@app.get("/options")
def options():

    return options_payload(LECTURES)


# Question-answering endpoint
@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    validate_controls(request)

    # Run the complete RAG pipeline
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


# Serve the CourseLens frontend
@app.get("/chat", include_in_schema=False)
def chat_ui():

    return FileResponse(
        FRONTEND_DIR / "index.html",
        media_type="text/html"
    )
