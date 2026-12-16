import time
from pathlib import Path
from typing import Optional

from fastapi.responses import FileResponse
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from retrieval import retrieve_chunks, LECTURES
from generation import generate_answer
from config import TOP_K
from controls import (
    MODELS, INFERENCE, REASONING, STRATEGY, STYLE,
    DEFAULTS, options_payload
)

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

# Create the FastAPI application
app = FastAPI(
    title="SBES-369 RAG Teaching Assistant"
)


# Define the expected request format.
# Every control is optional, so older clients keep working.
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
):

    # Record the starting time
    start_time = time.perf_counter()

    # Retrieve the relevant lecture chunks
    chunks, embedding_call = retrieve_chunks(
        question,
        top_k=top_k,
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
    }


# Create a simple health-check endpoint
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


@app.get("/chat", include_in_schema=False)
def chat_ui():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        media_type="text/html"
    )