
import pytest

from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


# --------------------------------------------------
# Home Endpoint
# --------------------------------------------------

def test_home():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert "VentureMind AI" in data["message"]


# --------------------------------------------------
# Health Endpoint
# --------------------------------------------------

def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model"] == "openai/gpt-oss-20b"


# --------------------------------------------------
# LLM Endpoint
# --------------------------------------------------

class FakeResponse:

    content = "Groq connection successful."


class FakeLLM:

    def invoke(self, prompt):

        return FakeResponse()


def test_llm_endpoint_success(monkeypatch):

    monkeypatch.setattr(
        "backend.main.get_llm",
        lambda: FakeLLM()
    )

    response = client.post(
        "/api/v1/llm/test",
        json={
            "prompt": "Test Groq connection"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["provider"] == "Groq"
    assert data["model"] == "openai/gpt-oss-20b"
    assert data["response"] == "Groq connection successful."


def test_llm_endpoint_handles_failure(monkeypatch):

    def failing_llm():

        raise Exception("Connection failed")

    monkeypatch.setattr(
        "backend.main.get_llm",
        failing_llm
    )

    response = client.post(
        "/api/v1/llm/test",
        json={
            "prompt": "Test connection"
        }
    )

    assert response.status_code == 502


# --------------------------------------------------
# Request Validation
# --------------------------------------------------

def test_llm_endpoint_rejects_empty_prompt():

    response = client.post(
        "/api/v1/llm/test",
        json={
            "prompt": ""
        }
    )

    assert response.status_code == 422
