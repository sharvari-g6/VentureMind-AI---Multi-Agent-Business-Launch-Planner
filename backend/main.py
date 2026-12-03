
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.config import settings
from backend.llm import get_llm


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An AI-powered multi-agent system "
        "for business launch planning."
    )
)


class LLMTestRequest(BaseModel):
    prompt: str = "Reply with: Ollama connection successful."


@app.get("/")
def home():
    return {
        "message": "Welcome to VentureMind AI – Multi-Agent Business Launch Planner",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME
    }


@app.post("/api/v1/llm/test")
def test_llm(request: LLMTestRequest):
    try:
        llm = get_llm()
        response = llm.invoke(request.prompt)

        return {
            "status": "success",
            "model": settings.OLLAMA_MODEL,
            "response": response.content
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama request failed: {str(error)}"
        )
