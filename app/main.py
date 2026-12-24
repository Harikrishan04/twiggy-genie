"""FastAPI entry point for Twiggy Genie."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

app = FastAPI(title="Twiggy Genie")
INDEX_PATH = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    """Serve the application scaffold page."""
    return FileResponse(INDEX_PATH)
