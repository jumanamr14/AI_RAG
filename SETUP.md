# CourseLens — connect to the existing SBES-369 RAG backend

1. Copy the entire frontend folder into your AI_RAG project next to main.py.
2. At the bottom of your existing main.py, append the following code (do not remove /ask or the root health check):

```python
from pathlib import Path
from fastapi.responses import FileResponse

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"

@app.get("/chat", include_in_schema=False)
def chat_ui():
    return FileResponse(FRONTEND_DIR / "index.html", media_type="text/html")
```

3. Run (or restart) your server from the project directory:
```powershell
python -m uvicorn main:app --reload
```
4. Open http://127.0.0.1:8000/chat in your browser. Do not double-click index.html: it needs to be served by FastAPI.

The UI uses fetch("/ask") with {"question": "..."} and expects the existing response structure: answer, answerable, retrieved_chunks, citations, model_calls, latency_seconds. No additional library, CORS configuration, JavaScript framework or API key is needed. Your .env stays on the backend. The suggestion questions populate the composer; they do not submit until you click Ask assistant. Each request is independent; current-session chat history is display only and clears on page reload. Missing token measurements are shown as N/A rather than zero. API docs remain at /docs, and the root health check remains at /.

The request and response were designed against the baseline main.py from the conversation. Live Gemini and your Windows backend have not been tested here. If an error occurs, inspect the browser's response and the VS Code terminal.
