from google import genai
from config import GEMINI_API_KEY, GENERATION_MODEL

# Check whether the API key was loaded
if not GEMINI_API_KEY:
    raise ValueError("Gemini API key is missing.")

# Create a client to communicate with Gemini
client = genai.Client(api_key=GEMINI_API_KEY)

# Send a simple test prompt
response = client.models.generate_content(
    model=GENERATION_MODEL,
    contents="Reply with: Gemini connection successful."
)

# Display the generated response
print(response.text)