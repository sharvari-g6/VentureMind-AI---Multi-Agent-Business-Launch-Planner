
from backend.state import BusinessState


def test_business_state_structure():

    state: BusinessState = {
        "business_idea": "Healthy snack brand",
        "location": "Mumbai",
        "budget": 1000000,

        "market_research": None,
        "target_audience": None,
        "cost_estimation": None,
        "marketing_strategy": None,
        "financial_analysis": None,

        "critic_feedback": None,
        "quality_score": None,

        "revision_count": 0,
        "final_plan": None
    }

    assert state["business_idea"] == "Healthy snack brand"
    assert state["budget"] == 1000000
    assert state["revision_count"] == 0
