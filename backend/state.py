
from typing import TypedDict, Optional, Any


class BusinessState(TypedDict):

    # User input
    business_idea: str
    location: str
    budget: float

    # Individual agent outputs
    market_research: Optional[dict[str, Any]]
    target_audience: Optional[dict[str, Any]]
    cost_estimation: Optional[dict[str, Any]]
    marketing_strategy: Optional[dict[str, Any]]
    financial_analysis: Optional[dict[str, Any]]

    # Cross-agent validation
    validation_report: Optional[dict[str, Any]]

    # Critic agent
    critic_feedback: Optional[dict[str, Any]]
    quality_score: Optional[float]

    # Revision management
    revision_count: int

    # Human-in-the-Loop
    human_approval: Optional[bool]

    # Final output
    final_plan: Optional[dict[str, Any]]
