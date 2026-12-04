
from langchain_core.runnables import RunnableLambda

from backend.agents.target_audience import (
    TargetAudienceOutput,
    run_target_audience,
)


MOCK_RESPONSE = {
    "target_segments": [
        "Health-conscious working professionals",
        "Fitness enthusiasts seeking convenient meals"
    ],
    "primary_persona": (
        "An urban working professional looking for convenient "
        "and nutritious meal options."
    ),
    "demographics": [
        "Adults with busy work schedules",
        "Urban residents with access to food delivery"
    ],
    "psychographics": [
        "Interested in healthier lifestyle choices",
        "Values convenience and time savings"
    ],
    "pain_points": [
        "Limited time to prepare nutritious meals",
        "Difficulty finding convenient healthy food options"
    ],
    "buying_behaviour": [
        "May order meals during busy workdays",
        "May prefer convenient recurring meal options"
    ],
    "preferred_channels": [
        "Social media marketing",
        "Online food delivery platforms"
    ],
    "willingness_to_pay": (
        "May vary depending on perceived quality, convenience "
        "and affordability; requires customer validation."
    ),
    "assumptions": [
        "There is sufficient local demand for healthy meals",
        "Customers consider the proposed offering affordable"
    ],
    "recommendation": (
        "Validate demand with a small pilot targeting "
        "working professionals before expanding."
    )
}


class FakeLLM:

    def with_structured_output(self, schema):
        assert schema == TargetAudienceOutput

        return RunnableLambda(
            lambda prompt_value: schema.model_validate(MOCK_RESPONSE)
        )


def test_target_audience_agent_returns_structured_output(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.target_audience.get_llm",
        lambda: FakeLLM()
    )

    result = run_target_audience(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert isinstance(result, TargetAudienceOutput)


def test_target_audience_agent_contains_required_fields(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.target_audience.get_llm",
        lambda: FakeLLM()
    )

    result = run_target_audience(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert result.target_segments
    assert result.primary_persona
    assert result.demographics
    assert result.psychographics
    assert result.pain_points
    assert result.buying_behaviour
    assert result.preferred_channels
    assert result.willingness_to_pay
    assert result.assumptions
    assert result.recommendation


def test_target_audience_lists_have_valid_lengths(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.target_audience.get_llm",
        lambda: FakeLLM()
    )

    result = run_target_audience(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert 2 <= len(result.target_segments) <= 5
    assert 2 <= len(result.demographics) <= 5
    assert 2 <= len(result.psychographics) <= 5
    assert 2 <= len(result.pain_points) <= 5
    assert 2 <= len(result.buying_behaviour) <= 5
    assert 2 <= len(result.preferred_channels) <= 5
    assert 2 <= len(result.assumptions) <= 5


def test_target_audience_lists_contain_distinct_items(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.target_audience.get_llm",
        lambda: FakeLLM()
    )

    result = run_target_audience(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    for items in [
        result.target_segments,
        result.demographics,
        result.psychographics,
        result.pain_points,
        result.buying_behaviour,
        result.preferred_channels,
        result.assumptions,
    ]:
        normalized = [item.strip().casefold() for item in items]
        assert len(normalized) == len(set(normalized))
