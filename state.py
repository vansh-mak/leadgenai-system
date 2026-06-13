"""
Shared LangGraph State

This TypedDict flows through the entire agent graph.
Each agent reads from and writes to this state object.
"""

from typing import TypedDict, Annotated, Optional, List
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
import operator


# ─── Sub-models for structured data ──────────────────────────────────────────

class CompanyData(BaseModel):
    name: str = ""
    website: str = ""
    industry: str = ""
    employee_count: str = ""
    location: str = ""
    country: str = ""
    description: str = ""
    founded_year: Optional[int] = None
    funding_stage: str = ""
    total_funding_usd: Optional[float] = None
    linkedin_url: str = ""
    crunchbase_url: str = ""


class DecisionMaker(BaseModel):
    full_name: str
    title: str = ""
    seniority: str = ""           # founder / c-level / vp / director
    email: str = ""
    email_confidence: float = 0.0
    linkedin_url: str = ""
    twitter_handle: str = ""
    bio: str = ""


class ResearchData(BaseModel):
    tech_stack: List[str] = Field(default_factory=list)
    recent_news: List[dict] = Field(default_factory=list)
    products_services: List[dict] = Field(default_factory=list)
    growth_signals: List[dict] = Field(default_factory=list)


class LeadScore(BaseModel):
    total: int = 0
    icp_score: int = 0        # 0–40: how well company matches ICP
    size_score: int = 0       # 0–20: employee count fit
    growth_score: int = 0     # 0–25: hiring, funding, expansion signals
    tech_score: int = 0       # 0–15: technology fit for dev services
    reasoning: str = ""


class OutreachEmail(BaseModel):
    subject_line: str = ""
    email_body: str = ""
    personalization_hooks: List[dict] = Field(default_factory=list)
    tone: str = "professional"


# ─── Main graph state ─────────────────────────────────────────────────────────

class AgentState(TypedDict):
    # Input
    search_query: str
    session_id: str
    target_industry: Optional[str]
    target_location: Optional[str]
    employee_range: Optional[str]

    # Discovery stage
    raw_search_results: Annotated[list, operator.add]   # accumulates across searches
    company_urls: Annotated[list, operator.add]          # deduplicated URLs

    # Research stage
    company_data: Optional[CompanyData]
    research_data: Optional[ResearchData]
    decision_makers: Annotated[list, operator.add]

    # Qualification stage
    lead_score: Optional[LeadScore]
    is_qualified: bool
    disqualification_reason: Optional[str]

    # Outreach stage
    outreach_email: Optional[OutreachEmail]

    # Orchestration
    messages: Annotated[list, add_messages]   # agent-to-agent messages
    current_agent: str
    errors: Annotated[list, operator.add]
    iterations: int
    db_lead_id: Optional[str]                  # UUID after persistence
