
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.config import settings
from backend.llm import get_llm


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An AI-powered multi-agent system "
        "for business launch planning."
    )
)


# --------------------------------------------------
# Request Schema
# --------------------------------------------------

class LLMTestRequest(BaseModel):

    prompt: str = Field(
        default="Reply with: Groq connection successful.",
        min_length=1,
        max_length=1000
    )


# --------------------------------------------------
# Home Endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": (
            "Welcome to VentureMind AI – "
            "Multi-Agent Business Launch Planner"
        ),
        "status": "running"
    }


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "application": settings.APP_NAME,
        "model": settings.GROQ_MODEL
    }


# --------------------------------------------------
# LLM Connection Test
# --------------------------------------------------

@app.post("/api/v1/llm/test")
def test_llm(request: LLMTestRequest):

    try:

        llm = get_llm()

        response = llm.invoke(request.prompt)

        return {
            "status": "success",
            "provider": "Groq",
            "model": settings.GROQ_MODEL,
            "response": response.content
        }

    except Exception as error:

        raise HTTPException(
            status_code=502,
            detail=f"Groq request failed: {str(error)}"
        ) from error
