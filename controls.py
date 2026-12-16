"""
Single source of truth for the user-adjustable controls.
The UI reads these from GET /options, and the backend validates against them.
To add a model or preset, edit only this file.
"""
from config import GENERATION_MODEL, TOP_K

# ---- Models (the embedding model is NOT selectable: it must match the index) ----
_MODEL_CANDIDATES = [
    (GENERATION_MODEL, f"{GENERATION_MODEL} (default)"),
    ("gemini-2.5-flash-lite", "Gemini 2.5 Flash-Lite"),
    ("gemini-2.5-flash", "Gemini 2.5 Flash"),
]
MODELS = {}
for _id, _label in _MODEL_CANDIDATES:
    MODELS.setdefault(_id, _label)

# ---- A. Inference (temperature) ----
INFERENCE = {
    "precise":  {"label": "Precise (T≈0.1)",  "temperature": 0.1},
    "balanced": {"label": "Balanced (T≈0.5)", "temperature": 0.5},
    "creative": {"label": "Creative (T≈0.9)", "temperature": 0.9},
}

# ---- F. Reasoning (how the answer is presented) ----
REASONING = {
    "direct": {
        "label": "Direct",
        "instruction": "State the answer directly without walking through intermediate reasoning.",
    },
    "stepwise": {
        "label": "Step by step",
        "instruction": (
            "Work through the answer step by step, showing how each step follows "
            "from the slides, then finish with a one-sentence conclusion."
        ),
    },
}

# ---- B. Strategy (how strictly the model sticks to the slides) ----
STRATEGY = {
    "conservative": {
        "label": "Conservative",
        "instruction": (
            "Be strict: answer only what a slide states directly. If a point is "
            "only implied or partly covered, say so and mark answerable false "
            "when the core of the question is not covered."
        ),
    },
    "balanced": {
        "label": "Balanced",
        "instruction": (
            "You may combine information from several chunks to build a complete "
            "answer, but every statement must be supported by the context."
        ),
    },
    "exploratory": {
        "label": "Exploratory",
        "instruction": (
            "You may compare chunks and draw reasonable inferences from them. "
            "Clearly label any inference as 'Inference:' and keep it grounded in "
            "the provided context. Never add outside facts."
        ),
    },
}

# ---- Answer style ----
STYLE = {
    "standard": {"label": "Standard",   "instruction": "Answer clearly and directly."},
    "concise":  {"label": "Concise",    "instruction": "Answer in at most 3 sentences."},
    "detailed": {"label": "Detailed",   "instruction": "Give a thorough, well-structured explanation."},
    "simple":   {"label": "Beginner",   "instruction": "Explain simply, as to a beginner, avoiding jargon where possible."},
    "exam":     {"label": "Exam-style", "instruction": "Write a precise exam-style answer that uses the key terms from the slides."},
}

TOP_K_CHOICES = [3, 5, 8, 10]

DEFAULTS = {
    "model": GENERATION_MODEL,
    "inference": "precise",
    "reasoning": "direct",
    "strategy": "conservative",
    "style": "standard",
    "top_k": TOP_K,
    "lecture": None,
}


def _items(presets):
    return [{"id": key, "label": value["label"]} for key, value in presets.items()]


def options_payload(lectures):
    """Everything the UI needs to build its dropdowns."""
    top_k_choices = sorted(set(TOP_K_CHOICES + [TOP_K]))
    return {
        "models": [{"id": k, "label": v} for k, v in MODELS.items()],
        "inference": _items(INFERENCE),
        "reasoning": _items(REASONING),
        "strategy": _items(STRATEGY),
        "style": _items(STYLE),
        "top_k": [{"id": n, "label": f"{n} slides"} for n in top_k_choices],
        "lectures": [{"id": "", "label": "All lectures"}] + [{"id": l, "label": l} for l in lectures],
        "defaults": DEFAULTS,
    }
