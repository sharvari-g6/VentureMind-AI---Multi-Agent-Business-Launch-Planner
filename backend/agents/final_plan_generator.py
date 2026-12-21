
import json
import math
from typing import Any

from pydantic import BaseModel

from backend.llm import get_llm


# ==================================================
# 1. FINAL BUSINESS PLAN SCHEMA
# ==================================================

class ExecutiveSummary(BaseModel):
    business_name: str
    business_overview: str
    value_proposition: str
    launch_objective: str


class MarketAnalysis(BaseModel):
    market_overview: str
    market_trends: list[str]
    competitor_analysis: str
    market_opportunities: list[str]
    market_risks: list[str]


class CustomerStrategy(BaseModel):
    primary_target_audience: str
    customer_segments: list[str]
    customer_personas: list[str]
    customer_needs: list[str]
    pricing_strategy: str


class BusinessModel(BaseModel):
    revenue_streams: list[str]
    products_or_services: list[str]
    operational_model: str
    key_resources: list[str]
    key_partnerships: list[str]


class InvestmentPlan(BaseModel):
    estimated_initial_investment_min_inr: float
    estimated_initial_investment_max_inr: float
    investment_breakdown: list[str]
    monthly_operating_costs: list[str]
    budget_feasibility: str


class MarketingPlan(BaseModel):
    brand_positioning: str
    marketing_channels: list[str]
    customer_acquisition_strategy: list[str]
    marketing_budget_allocation: list[str]
    launch_campaigns: list[str]


class FinancialPlan(BaseModel):
    estimated_monthly_revenue_inr: float
    estimated_monthly_profit_inr: float
    gross_profit_margin_percent: float
    net_profit_margin_percent: float
    break_even_estimate: str
    roi_percent: float
    financial_viability: str
    financial_risks: list[str]


class RiskManagement(BaseModel):
    risk: str
    impact: str
    mitigation: str


class LaunchMilestone(BaseModel):
    phase: str
    activities: list[str]
    expected_outcome: str


class FinalBusinessPlan(BaseModel):
    executive_summary: ExecutiveSummary
    market_analysis: MarketAnalysis
    customer_strategy: CustomerStrategy
    business_model: BusinessModel
    investment_plan: InvestmentPlan
    marketing_plan: MarketingPlan
    financial_plan: FinancialPlan
    risk_management: list[RiskManagement]
    launch_roadmap: list[LaunchMilestone]
    critic_observations: list[str]
    human_feedback_addressed: list[str]
    final_recommendations: list[str]


# ==================================================
# 2. NARRATIVE-ONLY LLM SCHEMAS
# ==================================================

class NarrativeExecutiveSummary(BaseModel):
    business_name: str
    business_overview: str
    value_proposition: str
    launch_objective: str


class NarrativeMarketAnalysis(BaseModel):
    market_overview: str
    market_trends: list[str]
    competitor_analysis: str
    market_opportunities: list[str]
    market_risks: list[str]


class NarrativeCustomerStrategy(BaseModel):
    primary_target_audience: str
    customer_segments: list[str]
    customer_personas: list[str]
    customer_needs: list[str]
    pricing_strategy: str


class NarrativeBusinessModel(BaseModel):
    revenue_streams: list[str]
    products_or_services: list[str]
    operational_model: str
    key_resources: list[str]
    key_partnerships: list[str]


class NarrativeMarketingPlan(BaseModel):
    brand_positioning: str
    marketing_channels: list[str]
    customer_acquisition_strategy: list[str]
    launch_campaigns: list[str]


class NarrativeRisk(BaseModel):
    risk: str
    impact: str
    mitigation: str


class NarrativeMilestone(BaseModel):
    phase: str
    activities: list[str]
    expected_outcome: str


class NarrativeSections(BaseModel):
    executive_summary: NarrativeExecutiveSummary
    market_analysis: NarrativeMarketAnalysis
    customer_strategy: NarrativeCustomerStrategy
    business_model: NarrativeBusinessModel
    marketing_plan: NarrativeMarketingPlan
    risk_management: list[NarrativeRisk]
    launch_roadmap: list[NarrativeMilestone]
    final_recommendations: list[str]


# ==================================================
# 3. GENERAL HELPERS
# ==================================================

def _to_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")

    return {}


def _validate_required_outputs(state: dict) -> None:
    required_fields = [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
        "validation_report",
        "critic_feedback",
    ]

    missing = [
        field
        for field in required_fields
        if not _to_dict(state.get(field))
    ]

    if missing:
        raise ValueError(
            "Cannot generate final plan. Missing or empty outputs: "
            + ", ".join(missing)
        )


def _required_number(
    data: dict,
    field: str,
    source_name: str,
    minimum: float | None = None,
) -> float:

    value = data.get(field)

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"{source_name} must contain a valid numeric "
            f"'{field}' value."
        )

    value = float(value)

    if minimum is not None and value < minimum:
        raise ValueError(
            f"{source_name}.{field} must be at least {minimum}."
        )

    return value


def _required_text(
    data: dict,
    field: str,
    source_name: str,
) -> str:

    value = data.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{source_name} must contain a non-empty '{field}'."
        )

    return value.strip()


def _list_from(data: dict, field: str) -> list[str]:

    value = data.get(field, [])

    if isinstance(value, str):
        value = [value]

    if not isinstance(value, list):
        return []

    return [
        str(item).strip()
        for item in value
        if item is not None and str(item).strip()
    ]


def _unique_items(*groups: list[str]) -> list[str]:

    result = []
    seen = set()

    for group in groups:
        for item in group:
            normalized = item.casefold()

            if normalized not in seen:
                seen.add(normalized)
                result.append(item)

    return result


# ==================================================
# 4. NORMALIZE LLM RESPONSE
# ==================================================

def _parse_json_response(value: Any) -> Any:
    """
    Parse JSON returned as a string.

    Some JSON-mode responses arrive as dictionaries, while others
    may arrive as strings. This helper supports both.
    """

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        cleaned = value.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.replace("```json", "", 1)
            cleaned = cleaned.replace("```", "")
            cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as error:
            raise ValueError(
                "The LLM response was not valid JSON."
            ) from error

    raise ValueError(
        "The LLM response must be a JSON object."
    )


def _as_section_dict(
    value: Any,
    section_name: str,
) -> dict:
    """
    Convert a narrative section into a dictionary.

    If Groq returns prose instead of a nested JSON object,
    preserve that prose under a suitable field.
    """

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return value

    if isinstance(value, str) and value.strip():
        return {
            "_plain_text": value.strip()
        }

    raise ValueError(
        f"Narrative section '{section_name}' is missing "
        "or has an unsupported value."
    )


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []

    if isinstance(value, str):
        cleaned = value.strip()

        if not cleaned:
            return []

        # A string may itself contain a JSON list.
        try:
            parsed = json.loads(cleaned)

            if isinstance(parsed, list):
                value = parsed
            else:
                value = [cleaned]
        except json.JSONDecodeError:
            value = [cleaned]

    if not isinstance(value, list):
        return [str(value).strip()]

    return [
        str(item).strip()
        for item in value
        if item is not None and str(item).strip()
    ]


def _normalize_narrative_payload(
    payload: Any,
    business_idea: str,
) -> NarrativeSections:
    """
    Normalize Groq's response before Pydantic validation.

    Expected response:
        Nested dictionaries for the first five sections.
        Lists of dictionaries for risks and milestones.
        A list of strings for final recommendations.

    If Groq returns a plain string for a section, preserve the
    string instead of failing the complete workflow.
    """

    payload = _parse_json_response(payload)

    if not isinstance(payload, dict):
        raise ValueError(
            "Narrative response must be a JSON object."
        )

    # --------------------------------------------------
    # Executive summary
    # --------------------------------------------------

    executive = _as_section_dict(
        payload.get("executive_summary"),
        "executive_summary",
    )

    executive_text = executive.get("_plain_text", "")

    executive = {
        "business_name": executive.get(
            "business_name",
            business_idea,
        ),
        "business_overview": executive.get(
            "business_overview",
            executive_text or (
                "Business overview requires further development."
            ),
        ),
        "value_proposition": executive.get(
            "value_proposition",
            "The value proposition requires further validation.",
        ),
        "launch_objective": executive.get(
            "launch_objective",
            "Launch through a controlled pilot and validate demand.",
        ),
    }

    # --------------------------------------------------
    # Market analysis
    # --------------------------------------------------

    market = _as_section_dict(
        payload.get("market_analysis"),
        "market_analysis",
    )

    market_text = market.get("_plain_text", "")

    market = {
        "market_overview": market.get(
            "market_overview",
            market_text or (
                "Market overview requires further research."
            ),
        ),
        "market_trends": _normalize_string_list(
            market.get("market_trends", [])
        ),
        "competitor_analysis": market.get(
            "competitor_analysis",
            "Competitor analysis was not separately provided.",
        ),
        "market_opportunities": _normalize_string_list(
            market.get("market_opportunities", [])
        ),
        "market_risks": _normalize_string_list(
            market.get("market_risks", [])
        ),
    }

    # --------------------------------------------------
    # Customer strategy
    # --------------------------------------------------

    customer = _as_section_dict(
        payload.get("customer_strategy"),
        "customer_strategy",
    )

    customer_text = customer.get("_plain_text", "")

    customer = {
        "primary_target_audience": customer.get(
            "primary_target_audience",
            customer_text or (
                "Target audience requires further validation."
            ),
        ),
        "customer_segments": _normalize_string_list(
            customer.get("customer_segments", [])
        ),
        "customer_personas": _normalize_string_list(
            customer.get("customer_personas", [])
        ),
        "customer_needs": _normalize_string_list(
            customer.get("customer_needs", [])
        ),
        "pricing_strategy": customer.get(
            "pricing_strategy",
            "Pricing should be validated through customer research.",
        ),
    }

    # --------------------------------------------------
    # Business model
    # --------------------------------------------------

    business_model = _as_section_dict(
        payload.get("business_model"),
        "business_model",
    )

    business_model_text = business_model.get("_plain_text", "")

    business_model = {
        "revenue_streams": _normalize_string_list(
            business_model.get("revenue_streams", [])
        ),
        "products_or_services": _normalize_string_list(
            business_model.get("products_or_services", [])
        ),
        "operational_model": business_model.get(
            "operational_model",
            business_model_text or (
                "Operational model requires further definition."
            ),
        ),
        "key_resources": _normalize_string_list(
            business_model.get("key_resources", [])
        ),
        "key_partnerships": _normalize_string_list(
            business_model.get("key_partnerships", [])
        ),
    }

    # --------------------------------------------------
    # Marketing plan
    # --------------------------------------------------

    marketing = _as_section_dict(
        payload.get("marketing_plan"),
        "marketing_plan",
    )

    marketing_text = marketing.get("_plain_text", "")

    marketing = {
        "brand_positioning": marketing.get(
            "brand_positioning",
            marketing_text or (
                "Brand positioning requires further definition."
            ),
        ),
        "marketing_channels": _normalize_string_list(
            marketing.get("marketing_channels", [])
        ),
        "customer_acquisition_strategy": _normalize_string_list(
            marketing.get("customer_acquisition_strategy", [])
        ),
        "launch_campaigns": _normalize_string_list(
            marketing.get("launch_campaigns", [])
        ),
    }

    # --------------------------------------------------
    # Risk management
    # --------------------------------------------------

    raw_risks = payload.get("risk_management", [])

    if isinstance(raw_risks, str):
        raw_risks = _normalize_string_list(raw_risks)

    if not isinstance(raw_risks, list):
        raw_risks = []

    normalized_risks = []

    for item in raw_risks:
        if isinstance(item, dict):
            normalized_risks.append({
                "risk": item.get(
                    "risk",
                    "Risk requires further assessment.",
                ),
                "impact": item.get(
                    "impact",
                    "Potential impact requires assessment.",
                ),
                "mitigation": item.get(
                    "mitigation",
                    "Define and validate a mitigation plan.",
                ),
            })

        elif isinstance(item, str) and item.strip():
            normalized_risks.append({
                "risk": item.strip(),
                "impact": (
                    "Impact requires further assessment."
                ),
                "mitigation": (
                    "Define and validate a mitigation plan."
                ),
            })

    # --------------------------------------------------
    # Launch roadmap
    # --------------------------------------------------

    raw_roadmap = payload.get("launch_roadmap", [])

    if isinstance(raw_roadmap, str):
        raw_roadmap = _normalize_string_list(raw_roadmap)

    if not isinstance(raw_roadmap, list):
        raw_roadmap = []

    normalized_roadmap = []

    for item in raw_roadmap:
        if isinstance(item, dict):
            normalized_roadmap.append({
                "phase": item.get(
                    "phase",
                    "Launch preparation",
                ),
                "activities": _normalize_string_list(
                    item.get("activities", [])
                ),
                "expected_outcome": item.get(
                    "expected_outcome",
                    "Milestone outcome requires validation.",
                ),
            })

        elif isinstance(item, str) and item.strip():
            normalized_roadmap.append({
                "phase": "Launch preparation",
                "activities": [item.strip()],
                "expected_outcome": (
                    "Complete the listed activity and review its outcome."
                ),
            })

    # --------------------------------------------------
    # Final recommendations
    # --------------------------------------------------

    recommendations = _normalize_string_list(
        payload.get("final_recommendations", [])
    )

    normalized_payload = {
        "executive_summary": executive,
        "market_analysis": market,
        "customer_strategy": customer,
        "business_model": business_model,
        "marketing_plan": marketing,
        "risk_management": normalized_risks,
        "launch_roadmap": normalized_roadmap,
        "final_recommendations": recommendations,
    }

    return NarrativeSections.model_validate(
        normalized_payload
    )


# ==================================================
# 5. AUTHORITATIVE FINANCIAL DATA
# ==================================================

def _build_authoritative_financial_plan(
    cost_data: dict,
    financial_data: dict,
) -> tuple[InvestmentPlan, FinancialPlan]:

    investment_min = _required_number(
        cost_data,
        "estimated_initial_investment_min_inr",
        "Cost Estimator",
        minimum=0,
    )

    investment_max = _required_number(
        cost_data,
        "estimated_initial_investment_max_inr",
        "Cost Estimator",
        minimum=0,
    )

    if investment_min > investment_max:
        raise ValueError(
            "Cost Estimator investment minimum cannot exceed maximum."
        )

    selling_price = _required_number(
        financial_data,
        "average_selling_price_inr",
        "Financial Analyst",
        minimum=0,
    )

    monthly_units = _required_number(
        financial_data,
        "monthly_units",
        "Financial Analyst",
        minimum=1,
    )

    variable_cost = _required_number(
        financial_data,
        "variable_cost_per_unit_inr",
        "Financial Analyst",
        minimum=0,
    )

    fixed_cost = _required_number(
        financial_data,
        "fixed_monthly_cost_inr",
        "Financial Analyst",
        minimum=0,
    )

    if selling_price <= 0:
        raise ValueError(
            "Financial Analyst selling price must be greater than zero."
        )

    # Recalculate revenue and profit using Python.

    revenue = round(
        selling_price * monthly_units,
        2,
    )

    total_variable_cost = round(
        variable_cost * monthly_units,
        2,
    )

    profit = round(
        revenue - total_variable_cost - fixed_cost,
        2,
    )

    gross_margin = _required_number(
        financial_data,
        "gross_profit_margin_percent",
        "Financial Analyst",
    )

    net_margin = _required_number(
        financial_data,
        "net_profit_margin_percent",
        "Financial Analyst",
    )

    # Verify the investment midpoint.

    initial_investment = financial_data.get(
        "initial_investment_used_inr"
    )

    if initial_investment is None:
        initial_investment = (
            investment_min + investment_max
        ) / 2

    if (
        isinstance(initial_investment, bool)
        or not isinstance(initial_investment, (int, float))
        or not math.isfinite(initial_investment)
        or initial_investment <= 0
    ):
        raise ValueError(
            "Financial Analyst initial investment is invalid."
        )

    initial_investment = float(initial_investment)

    expected_midpoint = (
        investment_min + investment_max
    ) / 2

    if not math.isclose(
        initial_investment,
        expected_midpoint,
        rel_tol=0,
        abs_tol=0.01,
    ):
        raise ValueError(
            "Financial Analyst initial investment does not match "
            "the Cost Estimator investment midpoint."
        )

    # Monthly ROI, not annualized ROI.

    roi = round(
        (profit / initial_investment) * 100,
        2,
    )

    break_even = _required_text(
        financial_data,
        "break_even_analysis",
        "Financial Analyst",
    )

    viability = _required_text(
        financial_data,
        "financial_viability",
        "Financial Analyst",
    )

    financial_risks = _list_from(
        financial_data,
        "financial_risks",
    )

    if not financial_risks:
        raise ValueError(
            "Financial Analyst must provide financial risks."
        )

    # Build investment plan from Cost Estimator.

    investment_plan = InvestmentPlan(
        estimated_initial_investment_min_inr=investment_min,
        estimated_initial_investment_max_inr=investment_max,
        investment_breakdown=_unique_items(
            _list_from(cost_data, "cost_categories"),
            _list_from(cost_data, "one_time_costs"),
        ),
        monthly_operating_costs=_list_from(
            cost_data,
            "recurring_costs",
        ),
        budget_feasibility=_required_text(
            cost_data,
            "budget_feasibility",
            "Cost Estimator",
        ),
    )

    # Build financial plan from Python calculations and
    # validated Financial Analyst outputs.

    financial_plan = FinancialPlan(
        estimated_monthly_revenue_inr=revenue,
        estimated_monthly_profit_inr=profit,
        gross_profit_margin_percent=gross_margin,
        net_profit_margin_percent=net_margin,
        break_even_estimate=break_even,
        roi_percent=roi,
        financial_viability=viability,
        financial_risks=financial_risks,
    )

    return investment_plan, financial_plan


# ==================================================
# 6. ASSEMBLE FINAL BUSINESS PLAN
# ==================================================

def _build_final_plan(
    narrative: NarrativeSections,
    state: dict,
    agent_outputs: dict,
) -> FinalBusinessPlan:

    cost_data = agent_outputs["cost_estimation"]
    financial_data = agent_outputs["financial_analysis"]
    marketing_data = agent_outputs["marketing_strategy"]

    investment_plan, financial_plan = (
        _build_authoritative_financial_plan(
            cost_data,
            financial_data,
        )
    )

    executive_summary = _to_dict(
        narrative.executive_summary
    )

    market_analysis = _to_dict(
        narrative.market_analysis
    )

    customer_strategy = _to_dict(
        narrative.customer_strategy
    )

    business_model = _to_dict(
        narrative.business_model
    )

    risk_management = [
        _to_dict(item)
        for item in narrative.risk_management
    ]

    launch_roadmap = [
        _to_dict(item)
        for item in narrative.launch_roadmap
    ]

    # Preserve the Marketing Strategist's positioning when available.

    brand_positioning = marketing_data.get(
        "brand_positioning"
    )

    if (
        not isinstance(brand_positioning, str)
        or not brand_positioning.strip()
    ):
        brand_positioning = (
            narrative.marketing_plan.brand_positioning
        )

    marketing_plan = MarketingPlan(
        brand_positioning=brand_positioning.strip(),
        marketing_channels=list(
            narrative.marketing_plan.marketing_channels
        ),
        customer_acquisition_strategy=list(
            narrative.marketing_plan.customer_acquisition_strategy
        ),
        marketing_budget_allocation=_list_from(
            marketing_data,
            "marketing_budget_allocation",
        ),
        launch_campaigns=list(
            narrative.marketing_plan.launch_campaigns
        ),
    )

    # Collect Critic observations and validation feedback.

    critic_data = _to_dict(
        state["critic_feedback"]
    )

    validation_data = _to_dict(
        state["validation_report"]
    )

    critic_observations = _unique_items(
        _list_from(critic_data, "critical_issues"),
        _list_from(critic_data, "recommendations"),
        _list_from(critic_data, "feedback"),
        _list_from(validation_data, "warnings"),
        _list_from(validation_data, "issues"),
    )

    # A low Critic score means the plan must not be presented
    # as financially validated or investment-ready.

    quality_score = critic_data.get("quality_score")

    if (
        isinstance(quality_score, (int, float))
        and not isinstance(quality_score, bool)
        and quality_score < 70
    ):
        financial_plan.financial_viability += (
            " IMPORTANT: This is a preliminary estimate, not a "
            "verified financial assessment. The Critic quality score "
            f"was {quality_score}/100. Resolve the listed critical "
            "issues and validate assumptions before committing funds."
        )

        critic_observations = _unique_items(
            critic_observations,
            [
                "The plan received a Critic quality score below 70/100 "
                "and requires further review before implementation."
            ],
        )

    # Preserve human feedback for traceability.

    human_feedback = state.get("human_feedback")
    feedback_addressed = []

    if isinstance(human_feedback, str) and human_feedback.strip():
        feedback_addressed.append(
            human_feedback.strip()
        )

    return FinalBusinessPlan(
        executive_summary=executive_summary,
        market_analysis=market_analysis,
        customer_strategy=customer_strategy,
        business_model=business_model,
        investment_plan=investment_plan,
        marketing_plan=marketing_plan,
        financial_plan=financial_plan,
        risk_management=risk_management,
        launch_roadmap=launch_roadmap,
        critic_observations=critic_observations,
        human_feedback_addressed=feedback_addressed,
        final_recommendations=list(
            narrative.final_recommendations
        ),
    )


# ==================================================
# 7. FINAL PLAN GENERATOR
# ==================================================

def generate_final_business_plan(state: dict) -> dict:
    """
    Generate the final business plan after explicit human approval.

    Groq generates narrative sections only.

    Python assembles authoritative investment and financial
    information from the specialist agents.
    """

    if not isinstance(state, dict):
        raise ValueError(
            "Business state must be a dictionary."
        )

    if state.get("human_approval") is not True:
        raise PermissionError(
            "Final business plan generation requires explicit "
            "human approval."
        )

    if state.get("workflow_status") != "approved":
        raise PermissionError(
            "Business workflow must have approved status "
            "before final plan generation."
        )

    if state.get("final_plan"):
        raise ValueError(
            "A final business plan has already been generated."
        )

    _validate_required_outputs(state)

    business_idea = state.get("business_idea")
    location = state.get("location")
    budget = state.get("budget")

    if (
        not isinstance(business_idea, str)
        or not business_idea.strip()
        or not isinstance(location, str)
        or not location.strip()
        or isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise ValueError(
            "Business input is incomplete."
        )

    agent_outputs = {
        field: _to_dict(state[field])
        for field in [
            "market_research",
            "target_audience",
            "cost_estimation",
            "marketing_strategy",
            "financial_analysis",
        ]
    }

    # Validate financial inputs before invoking Groq.

    _build_authoritative_financial_plan(
        agent_outputs["cost_estimation"],
        agent_outputs["financial_analysis"],
    )

    review_context = {
        "business_input": {
            "business_idea": business_idea,
            "location": location,
            "budget": budget,
        },
        "agent_outputs": agent_outputs,
        "validation_report": _to_dict(
            state["validation_report"]
        ),
        "critic_feedback": _to_dict(
            state["critic_feedback"]
        ),
        "human_feedback": state.get("human_feedback"),
    }

    prompt = f"""
You are the narrative generation component of VentureMind AI.

Create the narrative sections of a comprehensive business
launch plan using the supplied specialist outputs.

BUSINESS AND SPECIALIST INFORMATION:

{json.dumps(review_context, indent=2, ensure_ascii=False, default=str)}

IMPORTANT INSTRUCTIONS:

1. Use the supplied specialist information.
2. Do not invent market statistics, competitor facts or verified data.
3. Clearly distinguish estimates from verified facts.
4. Keep the plan relevant to the business idea and location.
5. Make recommendations practical and actionable.
6. Respect the target audience identified by the specialist.
7. Use the Cost Estimator's cost categories as context.
8. Use the Marketing Strategist's positioning and recommendations.
9. Do not generate investment figures.
10. Do not generate revenue, profit, margins, break-even or ROI.
11. Python will populate all investment and financial fields.
12. Do not claim that human feedback was implemented unless
    supported by the supplied feedback.
13. Do not contradict validation warnings or Critic observations.
14. If information is missing, state that it requires validation.
15. Every section must use the exact JSON data type shown below.

OUTPUT FORMAT - MANDATORY:

Return exactly one valid JSON object.

The top-level fields must be:
- executive_summary: JSON object
- market_analysis: JSON object
- customer_strategy: JSON object
- business_model: JSON object
- marketing_plan: JSON object
- risk_management: JSON array of JSON objects
- launch_roadmap: JSON array of JSON objects
- final_recommendations: JSON array of strings

EXPECTED JSON STRUCTURE:

{{
  "executive_summary": {{
    "business_name": "Business name",
    "business_overview": "Overview",
    "value_proposition": "Value proposition",
    "launch_objective": "Launch objective"
  }},
  "market_analysis": {{
    "market_overview": "Market overview",
    "market_trends": ["Trend 1", "Trend 2"],
    "competitor_analysis": "Competitor analysis",
    "market_opportunities": ["Opportunity 1"],
    "market_risks": ["Risk 1"]
  }},
  "customer_strategy": {{
    "primary_target_audience": "Target audience",
    "customer_segments": ["Segment 1"],
    "customer_personas": ["Persona 1"],
    "customer_needs": ["Need 1"],
    "pricing_strategy": "Pricing strategy"
  }},
  "business_model": {{
    "revenue_streams": ["Revenue stream 1"],
    "products_or_services": ["Product 1"],
    "operational_model": "Operational model",
    "key_resources": ["Resource 1"],
    "key_partnerships": ["Partner 1"]
  }},
  "marketing_plan": {{
    "brand_positioning": "Brand positioning",
    "marketing_channels": ["Channel 1"],
    "customer_acquisition_strategy": ["Strategy 1"],
    "launch_campaigns": ["Campaign 1"]
  }},
  "risk_management": [
    {{
      "risk": "Risk description",
      "impact": "Potential impact",
      "mitigation": "Mitigation strategy"
    }}
  ],
  "launch_roadmap": [
    {{
      "phase": "Phase name",
      "activities": ["Activity 1"],
      "expected_outcome": "Expected outcome"
    }}
  ],
  "final_recommendations": ["Recommendation 1"]
}}

Do not replace nested JSON objects with strings.
Do not replace JSON arrays with strings.
Use double quotes for all keys and string values.
Do not include Markdown fences, comments, or explanations.
Return only the JSON object.
"""

    print(
        "\n[FINAL PLAN GENERATOR] Generating narrative sections..."
    )

    last_error = None

    for attempt in range(1, 4):

        try:
            structured_llm = (
                get_llm().with_structured_output(
                    NarrativeSections,
                    method="json_mode",
                )
            )

            current_prompt = prompt

            if last_error is not None:
                current_prompt += f"""

RETRY INSTRUCTION:

Your previous attempt failed with this error:

{str(last_error)}

Correct the response structure.

Important:
- executive_summary must be a JSON object.
- market_analysis must be a JSON object.
- customer_strategy must be a JSON object.
- business_model must be a JSON object.
- marketing_plan must be a JSON object.
- risk_management must be an array of JSON objects.
- launch_roadmap must be an array of JSON objects.
- final_recommendations must be an array of strings.

Do not return plain strings for nested objects or arrays.

Return one valid JSON object only.
"""

            result = structured_llm.invoke(
                current_prompt
            )

            narrative = _normalize_narrative_payload(
                result,
                business_idea.strip(),
            )

            final_plan = _build_final_plan(
                narrative,
                state,
                agent_outputs,
            )

            final_plan_dict = final_plan.model_dump(
                mode="json"
            )

            print(
                "[FINAL PLAN GENERATOR] "
                "Business plan generated successfully."
            )

            return {
                "final_plan": final_plan_dict,
                "workflow_status": "completed",
            }

        except Exception as error:

            last_error = error

            print(
                f"[FINAL PLAN GENERATOR] "
                f"Attempt {attempt}/3 failed: {error}"
            )

    raise RuntimeError(
        "Final Business Plan Generator failed after 3 attempts. "
        f"Last error: {last_error}"
    ) from last_error
