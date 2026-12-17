import os
from pathlib import Path
from dotenv import load_dotenv

# Find the main project directory
#using os is better for reproducibility 
BASE_DIR = Path(__file__).resolve().parent

# Load the variables stored inside .env
load_dotenv(BASE_DIR / ".env")

# Retrieve the Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Retrieve the selected Gemini model names
EMBEDDING_MODEL = os.getenv(
    "GEMINI_EMBEDDING_MODEL",
    "gemini-embedding-001"
)

GENERATION_MODEL = os.getenv(
    "GEMINI_GENERATION_MODEL",
    "gemini-3.5-flash-lite"
)

# Define the locations of the project folders
LECTURES_DIR = BASE_DIR / "lectures"
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "index"
EXPERIMENTS_DIR = BASE_DIR / "experiments"
# this is used to create the folders if they don't exist, hoewever leave the in order for thecode to be reproducible on other devices.
for folder in [
    LECTURES_DIR,
    DATA_DIR,
    INDEX_DIR,
    EXPERIMENTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# Define the locations of the generated files
EXTRACTED_FILE = DATA_DIR / "extracted_lectures.json"
CHUNKS_FILE = DATA_DIR / "chunks.json"
VECTORS_FILE = INDEX_DIR / "lecture_vectors.npy"
METADATA_FILE = INDEX_DIR / "metadata.json"

# Number of chunks retrieved for each question
TOP_K = 5

# Settings for embedding generation
EMBEDDING_DIMENSION = 768
BATCH_SIZE = 20
# Waiting time between batches in seconds
BATCH_DELAY = 15

# Waiting time when the API rate limit is exceeded
RETRY_DELAY = 65

# Maximum number of retries per batch
MAX_RETRIES = 5

# File for saving incomplete embedding progress
CHECKPOINT_FILE = INDEX_DIR / "embedding_checkpoint.npz"
# Maximum output tokens for answer generation
MAX_OUTPUT_TOKENS = 2048
# Retrieval settings
RETRIEVAL_MODE = "hybrid"
CANDIDATE_K = 15
RRF_CONSTANT = 60

# Optional optimization features
USE_RERANKING = False
USE_VERIFICATION = False

# Chunking experiment settings
CHUNK_SIZE = 180
CHUNK_OVERLAP = 30

# Visual understanding
VISUAL_MODEL = GENERATION_MODEL

# Evaluation model
JUDGE_MODEL = GENERATION_MODEL

# Files for visual understanding
VISUAL_REQUESTS_FILE = DATA_DIR / "visual_requests.json"
VISUAL_DESCRIPTIONS_FILE = DATA_DIR / "visual_descriptions.json"   # skip if you already have it
REQUIRE_VISUAL_REVIEW = True
# Choose which document index to use
INDEX_VARIANT = "visual" #change to visual when searching for visual descriptions, or split or merged for other experiments

# Keep original baseline files untouched
if INDEX_VARIANT != "baseline":

    variant_dir = INDEX_DIR / INDEX_VARIANT

    variant_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    CHUNKS_FILE = (
        DATA_DIR / f"chunks_{INDEX_VARIANT}.json"
    )

    VECTORS_FILE = (
        variant_dir / "lecture_vectors.npy"
    )

    METADATA_FILE = (
        variant_dir / "metadata.json"
    )

    CHECKPOINT_FILE = (
        variant_dir / "embedding_checkpoint.npz"
    )