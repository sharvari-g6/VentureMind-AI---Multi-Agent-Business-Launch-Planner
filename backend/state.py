
from typing import TypedDict, Optional, Any


class BusinessState(TypedDict):
    business_idea: str
    location: str
    budget: float

    # Specialist agent outputs
    market_research: Optional[dict[str, Any]]
    target_audience: Optional[dict[str, Any]]
    cost_estimation: Optional[dict[str, Any]]
    marketing_strategy: Optional[dict[str, Any]]
    financial_analysis: Optional[dict[str, Any]]

    # Validation and critic outputs
    validation_report: Optional[dict[str, Any]]
    critic_feedback: Optional[dict[str, Any]]
    quality_score: Optional[float]

    # Orchestrator outputs
    orchestrator_decision: Optional[dict[str, Any]]
    agents_to_revise: Optional[list[str]]
    revision_instructions: Optional[dict[str, str]]

    # Revision tracking
    revision_count: int
    max_revisions: int

    # Human approval and final output
    human_approval: Optional[bool]
    final_plan: Optional[dict[str, Any]]
