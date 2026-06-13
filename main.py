"""
FastAPI Application

Endpoints:
  POST /api/v1/leads/generate          — run full pipeline for one query
  POST /api/v1/leads/batch             — queue multiple searches
  GET  /api/v1/leads                   — list leads with filters
  GET  /api/v1/leads/{id}              — single lead detail
  PATCH /api/v1/leads/{id}/status      — update lead status
  GET  /api/v1/sessions                — list search sessions
  GET  /api/v1/sessions/{id}           — session detail + progress
  GET  /api/v1/analytics/summary       — pipeline stats
  GET  /health                         — health check
"""

from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List
from uuid import UUID

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select, desc, func
from sqlalchemy.ext.asyncio import AsyncSession

from agents.supervisor import run_leadgen_pipeline
from config.settings import settings
from db.database import init_db, get_db
from db.models import Lead, Company, DecisionMaker, OutreachEmail, SearchSession, LeadStatus


# ─── Pydantic request/response schemas ───────────────────────────────────────

class GenerateLeadsRequest(BaseModel):
    search_query: str = Field(..., min_length=3, example="B2B SaaS startup New York")
    target_industry: Optional[str] = Field(None, example="saas")
    target_location: Optional[str] = Field(None, example="San Francisco")
    employee_range: Optional[str] = Field("10-500", example="10-200")


class BatchGenerateRequest(BaseModel):
    queries: List[GenerateLeadsRequest] = Field(..., max_length=20)


class UpdateLeadStatusRequest(BaseModel):
    status: LeadStatus
    notes: Optional[str] = None


class LeadResponse(BaseModel):
    id: str
    company_name: str
    website: str
    industry: Optional[str]
    employees: Optional[str]
    location: Optional[str]
    lead_score: Optional[int]
    status: str
    decision_makers: List[dict]
    outreach_email: Optional[dict]
    scoring_reasoning: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class AnalyticsSummary(BaseModel):
    total_leads: int
    qualified_leads: int
    avg_lead_score: float
    outreach_ready: int
    contacted: int
    responded: int
    top_industries: List[dict]
    sessions_run: int


# ─── App lifecycle ────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title="LeadGen AI API",
    description="Agentic B2B Lead Generation System powered by LangGraph",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health_check():
    return {"status": "healthy", "version": "1.0.0", "env": settings.app_env}


# ─── Lead Generation ──────────────────────────────────────────────────────────

@app.post("/api/v1/leads/generate", tags=["leads"])
async def generate_lead(
    request: GenerateLeadsRequest,
    background_tasks: BackgroundTasks,
):
    """
    Trigger the full multi-agent pipeline for one search query.
    Returns immediately with a session ID; pipeline runs async.
    Poll GET /api/v1/sessions/{session_id} for progress.
    """
    import uuid as _uuid
    session_id = str(_uuid.uuid4())

    # Run pipeline in background
    background_tasks.add_task(
        run_leadgen_pipeline,
        search_query=request.search_query,
        target_industry=request.target_industry,
        target_location=request.target_location,
        employee_range=request.employee_range,
    )

    return {
        "status": "accepted",
        "session_id": session_id,
        "message": "Lead generation pipeline started",
        "poll_url": f"/api/v1/sessions/{session_id}",
    }


@app.post("/api/v1/leads/generate/sync", tags=["leads"])
async def generate_lead_sync(request: GenerateLeadsRequest):
    """
    Synchronous version — waits for pipeline to complete.
    Use for testing or when you need immediate results.
    Timeout: 60 seconds.
    """
    try:
        result = await run_leadgen_pipeline(
            search_query=request.search_query,
            target_industry=request.target_industry,
            target_location=request.target_location,
            employee_range=request.employee_range,
        )

        # Build response from final state
        company = result.get("company_data")
        score = result.get("lead_score")
        email = result.get("outreach_email")

        return {
            "company_name": company.name if company else None,
            "website": company.website if company else None,
            "industry": company.industry if company else None,
            "employees": company.employee_count if company else None,
            "decision_makers": result.get("decision_makers", []),
            "lead_score": score.total if score else None,
            "reasoning": score.reasoning if score else None,
            "outreach_email": {
                "subject": email.subject_line,
                "body": email.email_body,
            } if email else None,
            "db_lead_id": result.get("db_lead_id"),
            "is_qualified": result.get("is_qualified", False),
            "errors": result.get("errors", []),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/leads/batch", tags=["leads"])
async def batch_generate(
    request: BatchGenerateRequest,
    background_tasks: BackgroundTasks,
):
    """Queue multiple search queries as background tasks."""
    for query_req in request.queries:
        background_tasks.add_task(
            run_leadgen_pipeline,
            search_query=query_req.search_query,
            target_industry=query_req.target_industry,
            target_location=query_req.target_location,
            employee_range=query_req.employee_range,
        )

    return {
        "status": "accepted",
        "queued": len(request.queries),
        "message": f"{len(request.queries)} searches queued",
    }


# ─── Lead CRUD ────────────────────────────────────────────────────────────────

@app.get("/api/v1/leads", response_model=List[LeadResponse], tags=["leads"])
async def list_leads(
    status: Optional[str] = Query(None),
    industry: Optional[str] = Query(None),
    min_score: Optional[int] = Query(None, ge=0, le=100),
    limit: int = Query(50, le=200),
    offset: int = Query(0),
    db: AsyncSession = Depends(get_db),
):
    """List leads with optional filtering by status, industry, min score."""
    query = (
        select(Lead, Company)
        .join(Company, Lead.company_id == Company.id)
        .order_by(desc(Lead.lead_score))
        .limit(limit)
        .offset(offset)
    )

    if status:
        query = query.where(Lead.status == status)
    if industry:
        query = query.where(Company.industry == industry)
    if min_score is not None:
        query = query.where(Lead.lead_score >= min_score)

    result = await db.execute(query)
    rows = result.all()

    leads = []
    for lead_row, company_row in rows:
        # Fetch decision makers
        dm_result = await db.execute(
            select(DecisionMaker).where(DecisionMaker.company_id == company_row.id)
        )
        dms = dm_result.scalars().all()

        # Fetch outreach email
        email_result = await db.execute(
            select(OutreachEmail).where(OutreachEmail.lead_id == lead_row.id).limit(1)
        )
        email_row = email_result.scalar_one_or_none()

        leads.append(LeadResponse(
            id=str(lead_row.id),
            company_name=company_row.name,
            website=company_row.website,
            industry=company_row.industry,
            employees=company_row.employee_count_raw,
            location=company_row.location,
            lead_score=lead_row.lead_score,
            status=lead_row.status,
            scoring_reasoning=lead_row.scoring_reasoning,
            created_at=lead_row.created_at,
            decision_makers=[{
                "name": dm.full_name,
                "title": dm.title,
                "email": dm.email,
                "linkedin": dm.linkedin_url,
            } for dm in dms],
            outreach_email={
                "subject": email_row.subject_line,
                "body": email_row.email_body,
            } if email_row else None,
        ))

    return leads


@app.get("/api/v1/leads/{lead_id}", tags=["leads"])
async def get_lead(lead_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get full lead detail including all emails and contacts."""
    lead_result = await db.execute(select(Lead).where(Lead.id == lead_id))
    lead_row = lead_result.scalar_one_or_none()
    if not lead_row:
        raise HTTPException(status_code=404, detail="Lead not found")

    company_result = await db.execute(select(Company).where(Company.id == lead_row.company_id))
    company_row = company_result.scalar_one()

    dm_result = await db.execute(
        select(DecisionMaker).where(DecisionMaker.company_id == company_row.id)
    )
    dms = dm_result.scalars().all()

    email_result = await db.execute(
        select(OutreachEmail).where(OutreachEmail.lead_id == lead_row.id)
    )
    emails = email_result.scalars().all()

    return {
        "id": str(lead_row.id),
        "status": lead_row.status,
        "company": {
            "id": str(company_row.id),
            "name": company_row.name,
            "website": company_row.website,
            "industry": company_row.industry,
            "employees": company_row.employee_count_raw,
            "location": company_row.location,
            "tech_stack": company_row.tech_stack,
            "growth_signals": company_row.growth_signals,
            "recent_news": company_row.recent_news,
        },
        "scoring": {
            "total": lead_row.lead_score,
            "icp": lead_row.icp_score,
            "size": lead_row.size_score,
            "growth": lead_row.growth_score,
            "tech": lead_row.tech_score,
            "reasoning": lead_row.scoring_reasoning,
        },
        "decision_makers": [{
            "id": str(dm.id),
            "name": dm.full_name,
            "title": dm.title,
            "seniority": dm.seniority,
            "email": dm.email,
            "email_confidence": dm.email_confidence,
            "linkedin_url": dm.linkedin_url,
            "bio": dm.bio,
        } for dm in dms],
        "outreach_emails": [{
            "id": str(e.id),
            "subject": e.subject_line,
            "body": e.email_body,
            "personalization_hooks": e.personalization_hooks,
            "tone": e.tone,
            "variant": e.variant,
            "sent_at": e.sent_at,
        } for e in emails],
    }


@app.patch("/api/v1/leads/{lead_id}/status", tags=["leads"])
async def update_lead_status(
    lead_id: UUID,
    request: UpdateLeadStatusRequest,
    db: AsyncSession = Depends(get_db),
):
    """Update lead status (e.g. mark as contacted, responded)."""
    result = await db.execute(select(Lead).where(Lead.id == lead_id))
    lead_row = result.scalar_one_or_none()
    if not lead_row:
        raise HTTPException(status_code=404, detail="Lead not found")

    lead_row.status = request.status
    if request.notes:
        lead_row.qualification_notes = request.notes
    lead_row.updated_at = datetime.utcnow()
    await db.commit()

    return {"id": str(lead_id), "status": request.status}


# ─── Sessions ─────────────────────────────────────────────────────────────────

@app.get("/api/v1/sessions", tags=["sessions"])
async def list_sessions(
    limit: int = Query(20, le=100),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(SearchSession).order_by(desc(SearchSession.started_at)).limit(limit)
    )
    sessions = result.scalars().all()
    return [{
        "id": str(s.id),
        "query": s.query,
        "status": s.status,
        "companies_found": s.companies_found,
        "leads_qualified": s.leads_qualified,
        "emails_generated": s.emails_generated,
        "started_at": s.started_at,
        "completed_at": s.completed_at,
    } for s in sessions]


@app.get("/api/v1/sessions/{session_id}", tags=["sessions"])
async def get_session(session_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(SearchSession).where(SearchSession.id == session_id))
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "id": str(session.id),
        "query": session.query,
        "status": session.status,
        "companies_found": session.companies_found,
        "leads_qualified": session.leads_qualified,
        "emails_generated": session.emails_generated,
        "agent_trace": session.agent_trace,
        "started_at": session.started_at,
        "completed_at": session.completed_at,
    }


# ─── Analytics ────────────────────────────────────────────────────────────────

@app.get("/api/v1/analytics/summary", response_model=AnalyticsSummary, tags=["analytics"])
async def analytics_summary(db: AsyncSession = Depends(get_db)):
    """Dashboard-level statistics for the lead pipeline."""
    total_result = await db.execute(select(func.count(Lead.id)))
    total = total_result.scalar_one()

    qualified_result = await db.execute(
        select(func.count(Lead.id)).where(Lead.status.in_([
            LeadStatus.QUALIFIED, LeadStatus.OUTREACH_READY,
            LeadStatus.CONTACTED, LeadStatus.RESPONDED
        ]))
    )
    qualified = qualified_result.scalar_one()

    avg_result = await db.execute(
        select(func.avg(Lead.lead_score)).where(Lead.lead_score.isnot(None))
    )
    avg_score = avg_result.scalar_one() or 0.0

    outreach_result = await db.execute(
        select(func.count(Lead.id)).where(Lead.status == LeadStatus.OUTREACH_READY)
    )
    outreach_ready = outreach_result.scalar_one()

    contacted_result = await db.execute(
        select(func.count(Lead.id)).where(Lead.status == LeadStatus.CONTACTED)
    )
    contacted = contacted_result.scalar_one()

    responded_result = await db.execute(
        select(func.count(Lead.id)).where(Lead.status == LeadStatus.RESPONDED)
    )
    responded = responded_result.scalar_one()

    industry_result = await db.execute(
        select(Company.industry, func.count(Lead.id).label("count"))
        .join(Lead, Lead.company_id == Company.id)
        .group_by(Company.industry)
        .order_by(desc("count"))
        .limit(5)
    )
    top_industries = [{"industry": row[0], "count": row[1]} for row in industry_result.all()]

    sessions_result = await db.execute(select(func.count(SearchSession.id)))
    sessions_count = sessions_result.scalar_one()

    return AnalyticsSummary(
        total_leads=total,
        qualified_leads=qualified,
        avg_lead_score=round(float(avg_score), 1),
        outreach_ready=outreach_ready,
        contacted=contacted,
        responded=responded,
        top_industries=top_industries,
        sessions_run=sessions_count,
    )
