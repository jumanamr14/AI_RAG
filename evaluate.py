import json
import time

import pandas as pd

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from main import answer_question

from config import (
    GEMINI_API_KEY,
    JUDGE_MODEL,
    EXPERIMENTS_DIR,
    INDEX_VARIANT
)


client = genai.Client(
    api_key=GEMINI_API_KEY
)


VALIDATION_FILE = (
    EXPERIMENTS_DIR / "validation_questions.json"
)


# Define the expected evaluation scores
class EvaluationScores(BaseModel):

    correctness: float = Field(ge=0, le=1)

    faithfulness: float = Field(ge=0, le=1)

    relevancy: float = Field(ge=0, le=1)

    citation_support: float = Field(ge=0, le=1)

    explanation: str


# Use Gemini as an answer evaluator
def judge_answer(item, response):

    evaluation_data = {
        "question": item["question"],

        "expected_answer": item["expected_answer"],

        "expected_answerable": item["answerable"],

        "generated_answer": response["answer"],

        "retrieved_chunks": response["retrieved_chunks"],

        "citations": response["citations"]
    }

    instructions = """
    You are evaluating a lecture-grounded RAG system.

    Score each criterion between 0 and 1.

    Correctness:
    Does the generated answer match the reference?

    Faithfulness:
    Are the factual claims supported by the evidence?

    Relevancy:
    Does the answer directly address the question?

    Citation support:
    Do the cited lecture chunks support the claims?

    For unanswerable questions, reward a justified
    refusal when the lecture context is insufficient.

    Do not use outside knowledge.
    Explain your scores briefly.
    """

    response_judge = client.models.generate_content(
        model=JUDGE_MODEL,

        contents=json.dumps(
            evaluation_data,
            ensure_ascii=False
        ),

        config=types.GenerateContentConfig(
            system_instruction=instructions,
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=EvaluationScores
        )
    )

    scores = EvaluationScores.model_validate_json(
        response_judge.text
    )

    usage = response_judge.usage_metadata

    judge_usage = {
        "model": JUDGE_MODEL,
        "input_tokens": getattr(
            usage, "prompt_token_count", None
        ),
        "output_tokens": getattr(
            usage, "candidates_token_count", None
        ),
        "total_tokens": getattr(
            usage, "total_token_count", None
        )
    }

    return scores.model_dump(), judge_usage


# Convert retrieved slides to unique source-slide pairs
def get_slide_set(items):

    return {
        (
            item.get("source_file") or item["lecture"],
            slide_number
        )

        for item in items

        for slide_number in item.get(
            "slide_numbers",
            [item["slide_number"]]
        )
    }


# Calculate context precision and recall
def retrieval_metrics(expected, retrieved):

    expected_set = get_slide_set(expected)

    retrieved_set = get_slide_set(retrieved)

    correct = expected_set.intersection(
        retrieved_set
    )

    precision = (
        len(correct) / len(retrieved_set)
        if retrieved_set and expected_set
        else None
    )

    recall = (
        len(correct) / len(expected_set)
        if expected_set
        else None
    )

    return precision, recall


# Evaluate a single system configuration
def evaluate_system(
    experiment_name ='baseline',
    mode='semantic',
    top_k=5,
    use_verification=True,
    use_judge=False,
    limit=3
):

    with open(
        VALIDATION_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        validation_questions = json.load(file)

    if not validation_questions:
        raise ValueError("Validation dataset is empty.")

    # Use a small subset during initial testing
    if limit is not None:

        validation_questions = (
            validation_questions[:limit]
        )

    results = []

    output_file = (
        EXPERIMENTS_DIR
        / f"{experiment_name}_results.csv"
    )

    raw_file = (
        EXPERIMENTS_DIR
        / f"{experiment_name}_responses.jsonl"
    )

    # Each new experiment run starts a new raw log
    raw_file.write_text("", encoding="utf-8")

    for item in validation_questions:

        question = item["question"]

        print("\nTesting:", question)

        # Run our actual RAG pipeline
        response = answer_question(
            question,
            top_k=top_k,
            mode=mode,
            use_verification=use_verification
        )

        # Calculate retrieval quality
        precision, recall = retrieval_metrics(
            item["relevant_slides"],
            response["retrieved_chunks"]
        )

        # Check citation slide accuracy
        expected_slides = get_slide_set(
            item["relevant_slides"]
        )

        cited_slides = get_slide_set(
            response["citations"]
        )

        citation_precision = (
            len(expected_slides & cited_slides)
            / len(cited_slides)
            if cited_slides
            else (
                0 if expected_slides
                else None
            )
        )

        # Evaluate answerability
        answerability_correct = int(
            item["answerable"]
            == response["answerable"]
        )

        # Collect online token usage
        model_calls=response.get("model_calls") or []
        # Handle dictionary format
        if isinstance(model_calls, dict):

            if "total_tokens" in model_calls:
                model_calls = [model_calls]

            else:
                model_calls = list(model_calls.values())

        reported_token_counts = [
            call.get("total_tokens")
            for call in model_calls
            if isinstance(call, dict)
            if call.get("total_tokens") is not None
        ]

        total_tokens = (
            sum(reported_token_counts)
            if reported_token_counts
            else None
        )
        missing_token_counts=sum(
            1 for call in model_calls
            if not isinstance(call, dict)
            or call.get("total_tokens") is None
        )

        token_count_complete = bool(model_calls) and (
            missing_token_counts == 0
        )

        # Store the results
        result = {
            "experiment": experiment_name,
            "index_variant": INDEX_VARIANT,
            "retrieval_mode": mode,
            "top_k": top_k,
            "verification": use_verification,

            "question": question,

            "expected_answer": item["expected_answer"],

            "generated_answer": response["answer"],

            "context_precision": precision,

            "context_recall": recall,

            "citation_precision": citation_precision,

            "answerability_correct": answerability_correct,

            "latency_seconds": response["latency_seconds"],

            "total_tokens": total_tokens,

            "missing_token_counts": missing_token_counts,

            "token_count_complete": token_count_complete,

            "estimated_cost_usd": response.get(
                "estimated_cost_usd"  
            )
        }

        # Optional Gemini evaluation
        judge_usage = None

        if use_judge:

            time.sleep(15)

            judge_scores, judge_usage = judge_answer(
                item,
                response
            )

            result.update(judge_scores)

        results.append(result)

        # Save the completed results after each question
        dataframe = pd.DataFrame(results)

        dataframe.to_csv(
            output_file,
            index=False
        )

        # Save the detailed response separately
        with open(
            raw_file,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps(
                    {
                        "reference": item,
                        "response": response,
                        "judge_usage": judge_usage,
                        "metrics": result
                    },
                    ensure_ascii=False
                ) + "\n"
            )

        print("Question completed.")

        # Pause between requests
        time.sleep(15)

    # Calculate average evaluation metrics
    metric_columns = [
        "context_precision",
        "context_recall",
        "citation_precision",
        "answerability_correct",
        "latency_seconds",
        "total_tokens",
        "estimated_cost_usd"
    ]

    if use_judge:

        metric_columns.extend([
            "correctness",
            "faithfulness",
            "relevancy",
            "citation_support"
        ])

    dataframe = pd.DataFrame(results)

    summary = dataframe[metric_columns].mean()

    summary_dataframe = summary.to_frame().T

    summary_dataframe.insert(
        0,
        "experiment",
        experiment_name
    )

    summary_dataframe.insert(
        1,
        "completed_questions",
        len(dataframe)
    )

    summary_dataframe.to_csv(
        EXPERIMENTS_DIR
        / f"{experiment_name}_summary.csv",

        index=False
    )

    print("\nFinal evaluation summary:")

    print(summary)

    return dataframe


if __name__ == "__main__":

    evaluate_system(
        experiment_name="split_hybrid",
        mode="hybrid",
        top_k=5,
        use_verification=False,
        use_judge=False,
        limit=3
        
    )