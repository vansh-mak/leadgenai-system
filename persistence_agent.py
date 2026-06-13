"""
Persistence Agent

Saves the final enriched lead record to PostgreSQL.
Handles upserts (company may have been found in prior sessions).
"""

from datetime import datetime
from sqlalchemy import select
from langchain_core.messages import AIMessage

from agents.state import AgentState
from db.database import db_session
from db.models import Company, DecisionMaker, Lead, OutreachEmail, SearchSession, LeadStatus


async def persistence_agent(state: AgentState) -> dict:
    """
    LangGraph node: Persistence Agent

    Upserts company → decision makers → lead → outreach email
    into PostgreSQL and returns the lead UUID.
    """
    company_data = state.get("company_data")
    research_data = state.get("research_data")
    decision_makers = state.get("decision_makers", [])
    lead_score = state.get("lead_score")
    outreach_email = state.get("outreach_email")
    is_qualified = state.get("is_qualified", False)
    session_id = state.get("session_id")

    if not company_data:
        return {
            "current_agent": "persistence",
            "messages": [AIMessage(content="Persistence skipped: no data to save", name="persistence_agent")],
        }

    async with db_session() as db:
        # ── 1. Upsert Company ──────────────────────────────────────────────
        existing = await db.execute(
            select(Company).where(Company.website == company_data.website)
        )
        company_row = existing.scalar_one_or_none()

        emp_min, emp_max = _parse_employee_range(company_data.employee_count)

        if company_row:
            # Update existing
            company_row.name = company_data.name
            company_row.industry = company_data.industry or company_row.industry
            company_row.employee_count_raw = company_data.employee_count
            company_row.employee_count_min = emp_min
            company_row.employee_count_max = emp_max
            company_row.location = company_data.location
            company_row.description = company_data.description
            if research_data:
                company_row.tech_stack = research_data.tech_stack
                company_row.recent_news = research_data.recent_news
                company_row.products_services = research_data.products_services
                company_row.growth_signals = [g for g in research_data.growth_signals]
            company_row.updated_at = datetime.utcnow()
        else:
            company_row = Company(
                name=company_data.name,
                website=company_data.website,
                industry=_normalize_industry(company_data.industry),
                employee_count_raw=company_data.employee_count,
                employee_count_min=emp_min,
                employee_count_max=emp_max,
                location=company_data.location,
                country=company_data.country,
                description=company_data.description,
                linkedin_url=company_data.linkedin_url,
                tech_stack=research_data.tech_stack if research_data else [],
                recent_news=research_data.recent_news if research_data else [],
                products_services=research_data.products_services if research_data else [],
                growth_signals=[g for g in (research_data.growth_signals if research_data else [])],
            )
            db.add(company_row)
            await db.flush()  # get the ID

        # ── 2. Upsert Decision Makers ─────────────────────────────────────
        saved_dm_rows = []
        for dm in decision_makers:
            existing_dm = await db.execute(
                select(DecisionMaker).where(
                    DecisionMaker.company_id == company_row.id,
                    DecisionMaker.full_name == dm.get("full_name", ""),
                )
            )
            dm_row = existing_dm.scalar_one_or_none()

            if not dm_row:
                dm_row = DecisionMaker(
                    company_id=company_row.id,
                    full_name=dm.get("full_name", ""),
                    title=dm.get("title", ""),
                    seniority=dm.get("seniority", ""),
                    email=dm.get("email", ""),
                    email_confidence=dm.get("email_confidence", 0.0),
                    linkedin_url=dm.get("linkedin_url", ""),
                    bio=dm.get("bio", ""),
                )
                db.add(dm_row)
                await db.flush()

            saved_dm_rows.append(dm_row)

        # ── 3. Create Lead record ─────────────────────────────────────────
        status = LeadStatus.OUTREACH_READY if (is_qualified and outreach_email) else (
            LeadStatus.QUALIFIED if is_qualified else LeadStatus.DISQUALIFIED
        )

        lead_row = Lead(
            company_id=company_row.id,
            session_id=session_id,
            status=status,
            lead_score=lead_score.total if lead_score else None,
            icp_score=lead_score.icp_score if lead_score else None,
            size_score=lead_score.size_score if lead_score else None,
            growth_score=lead_score.growth_score if lead_score else None,
            tech_score=lead_score.tech_score if lead_score else None,
            scoring_reasoning=lead_score.reasoning if lead_score else None,
            disqualification_reason=state.get("disqualification_reason"),
        )
        db.add(lead_row)
        await db.flush()

        # ── 4. Create Outreach Email ──────────────────────────────────────
        if outreach_email and is_qualified:
            primary_dm_id = saved_dm_rows[0].id if saved_dm_rows else None
            email_row = OutreachEmail(
                lead_id=lead_row.id,
                decision_maker_id=primary_dm_id,
                subject_line=outreach_email.subject_line,
                email_body=outreach_email.email_body,
                personalization_hooks=outreach_email.personalization_hooks,
                tone=outreach_email.tone,
            )
            db.add(email_row)

        # ── 5. Update session stats ───────────────────────────────────────
        if session_id:
            session_row = await db.execute(
                select(SearchSession).where(SearchSession.id == session_id)
            )
            session = session_row.scalar_one_or_none()
            if session:
                session.companies_found = (session.companies_found or 0) + 1
                if is_qualified:
                    session.leads_qualified = (session.leads_qualified or 0) + 1
                if outreach_email:
                    session.emails_generated = (session.emails_generated or 0) + 1

        await db.commit()

        lead_id = str(lead_row.id)

    return {
        "db_lead_id": lead_id,
        "current_agent": "persistence",
        "messages": [AIMessage(
            content=f"Lead saved to database. Lead ID: {lead_id}",
            name="persistence_agent"
        )],
    }


def _parse_employee_range(raw: str) -> tuple[int | None, int | None]:
    """Parse '51-200' → (51, 200), '200+' → (200, None), '50' → (50, 50)"""
    if not raw:
        return None, None
    raw = raw.strip().replace(",", "")
    if "-" in raw:
        parts = raw.split("-")
        try:
            return int(parts[0]), int(parts[1])
        except ValueError:
            return None, None
    elif "+" in raw:
        try:
            return int(raw.replace("+", "")), None
        except ValueError:
            return None, None
    else:
        try:
            n = int(raw)
            return n, n
        except ValueError:
            return None, None


def _normalize_industry(industry: str) -> str:
    """Map free-text industry to our enum values."""
    industry = (industry or "").lower()
    if any(k in industry for k in ["saas", "software", "cloud"]):
        return "saas"
    if any(k in industry for k in ["ecommerce", "e-commerce", "retail", "shop"]):
        return "ecommerce"
    if any(k in industry for k in ["agency", "consulting", "services"]):
        return "agency"
    if "fintech" in industry or "finance" in industry:
        return "fintech"
    if "health" in industry or "medtech" in industry:
        return "healthtech"
    return "other"
