"""
Qualification Agent

Responsibilities:
1. Identify decision makers (CEO, CTO, VP Eng, Founder)
2. Find publicly available contact information
3. Score lead quality 1-100 across 4 dimensions
4. Generate disqualification reason if score too low
"""

import json
import httpx
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from agents.state import AgentState, DecisionMaker, LeadScore
from config.settings import settings


# ─── Tools ───────────────────────────────────────────────────────────────────

SENIORITY_TITLES = [
    "founder", "co-founder", "ceo", "chief executive",
    "cto", "chief technology", "vp engineering", "vice president engineering",
    "vp of engineering", "head of engineering", "engineering director",
    "director of engineering", "chief product", "cpo",
]


@tool
async def find_linkedin_people(company_name: str, company_domain: str) -> list[dict]:
    """
    Search LinkedIn for decision makers at the company.
    Uses Google dork: site:linkedin.com/in + company name + target titles.
    """
    results = []
    titles_to_search = ["CEO founder", "CTO", "VP Engineering", "Head of Engineering"]

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            for title in titles_to_search[:2]:  # rate limit
                resp = await client.get(
                    "https://serpapi.com/search",
                    params={
                        "q": f'site:linkedin.com/in "{company_name}" "{title}"',
                        "api_key": settings.serpapi_key,
                        "num": 3,
                        "engine": "google",
                    }
                )
                data = resp.json()
                for r in data.get("organic_results", []):
                    results.append({
                        "title_searched": title,
                        "name": r.get("title", "").split(" - ")[0],
                        "linkedin_url": r.get("link", ""),
                        "snippet": r.get("snippet", ""),
                    })
    except Exception as e:
        results.append({"error": str(e)})

    return results


@tool
async def find_email_pattern(domain: str, first_name: str, last_name: str) -> dict:
    """
    Guess email address using common corporate patterns.
    Only returns publicly inferable patterns — no data purchase.
    Returns confidence score based on pattern commonality.
    """
    patterns = [
        f"{first_name.lower()}.{last_name.lower()}@{domain}",
        f"{first_name.lower()[0]}{last_name.lower()}@{domain}",
        f"{first_name.lower()}@{domain}",
        f"{first_name.lower()}{last_name.lower()[0]}@{domain}",
    ]
    # Pattern 1 (first.last@) is most common in tech (~45%)
    # Pattern 2 (flast@) is next (~30%)
    confidences = [0.45, 0.30, 0.15, 0.10]

    return {
        "primary": patterns[0],
        "primary_confidence": confidences[0],
        "alternatives": [
            {"email": p, "confidence": c}
            for p, c in zip(patterns[1:], confidences[1:])
        ]
    }


@tool
async def check_email_validity(email: str) -> dict:
    """
    Check if email looks valid via MX record lookup (no actual sending).
    In production, integrate Hunter.io or ZeroBounce here.
    """
    domain = email.split("@")[-1]
    # Simplified: check if domain resolves (production: use DNS MX lookup)
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.head(f"https://{domain}", follow_redirects=True)
            return {"valid": resp.status_code < 500, "domain_live": True}
    except Exception:
        return {"valid": False, "domain_live": False}


# ─── Scoring logic ────────────────────────────────────────────────────────────

def score_company_size(employee_count: str) -> int:
    """
    Score 0–20 based on employee count fit for dev services.
    Sweet spot: 20–200 employees (need help, can afford it).
    """
    try:
        # Parse ranges like "51-200" or "50"
        if "-" in employee_count:
            low, high = employee_count.split("-")
            mid = (int(low) + int(high)) / 2
        else:
            mid = float(employee_count.replace(",", "").replace("+", ""))
    except (ValueError, AttributeError):
        return 10  # default

    if 20 <= mid <= 200:
        return 20
    elif 10 <= mid < 20 or 200 < mid <= 500:
        return 15
    elif 5 <= mid < 10 or 500 < mid <= 1000:
        return 8
    else:
        return 3


# ─── Agent node ──────────────────────────────────────────────────────────────

async def qualification_agent(state: AgentState) -> dict:
    """
    LangGraph node: Qualification Agent

    Uses LLM to:
    1. Find decision makers from research data
    2. Calculate multi-dimensional lead score
    3. Qualify or disqualify the lead
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.1,
    )

    company = state.get("company_data")
    research = state.get("research_data")

    if not company:
        return {
            "is_qualified": False,
            "disqualification_reason": "No company data available",
            "current_agent": "qualification",
            "messages": [AIMessage(content="Qualification skipped: no company data", name="qualification_agent")],
        }

    # Step 1: Find decision makers
    people_results = await find_linkedin_people.ainvoke({
        "company_name": company.name,
        "company_domain": company.website.replace("https://", "").replace("http://", "")
    })

    # Step 2: LLM identifies actual decision makers from search snippets
    dm_prompt = f"""You are analyzing B2B lead data for a software development services company.

Company: {company.name}
Website: {company.website}
Industry: {company.industry}
Employees: {company.employee_count}
Description: {company.description}

LinkedIn search results:
{json.dumps(people_results, indent=2)}

Tech stack found: {research.tech_stack if research else []}
Growth signals: {research.growth_signals if research else []}

Tasks:
1. Identify the most important decision maker(s) for software development services purchasing
   Priority order: Founder > CEO > CTO > VP Engineering > Head of Engineering
2. Score this lead 1-100 using these exact criteria:
   - ICP match (0-40): Are they SaaS/ecommerce/agency? 10-500 employees? Need dev services?
   - Company size fit (0-20): 20-200 employees = max score
   - Growth signals (0-25): Hiring, funding, expansion, new products?
   - Technology fit (0-15): Do they use modern tech we can help with? (React, AWS, Python, Node)

3. Write honest scoring reasoning (2-3 sentences)
4. If total score < 40, provide a disqualification reason

Return ONLY valid JSON with this exact structure:
{{
  "decision_makers": [
    {{
      "full_name": "...",
      "title": "...",
      "seniority": "founder|c-level|vp|director",
      "linkedin_url": "...",
      "bio": "..."
    }}
  ],
  "lead_score": {{
    "total": 0,
    "icp_score": 0,
    "size_score": 0,
    "growth_score": 0,
    "tech_score": 0,
    "reasoning": "..."
  }},
  "is_qualified": true,
  "disqualification_reason": null
}}"""

    response = await llm.ainvoke([
        SystemMessage(content="You are a precise B2B lead qualification expert. Return only valid JSON."),
        HumanMessage(content=dm_prompt)
    ])

    # Parse response
    try:
        raw = response.content
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
    except Exception as e:
        # Fallback scoring
        size_score = score_company_size(company.employee_count)
        data = {
            "decision_makers": [],
            "lead_score": {
                "total": size_score + 10,
                "icp_score": 10,
                "size_score": size_score,
                "growth_score": 0,
                "tech_score": 0,
                "reasoning": f"Basic scoring applied (LLM parse error: {str(e)[:50]})"
            },
            "is_qualified": size_score > 10,
            "disqualification_reason": None if size_score > 10 else "Employee count outside ICP range"
        }

    # Build DecisionMaker objects + find emails
    decision_makers = []
    for dm_raw in data.get("decision_makers", [])[:3]:  # max 3 contacts
        domain = company.website.replace("https://", "").replace("http://", "").split("/")[0]
        name_parts = dm_raw.get("full_name", "").split()
        
        email_data = {}
        if len(name_parts) >= 2:
            email_data = await find_email_pattern.ainvoke({
                "domain": domain,
                "first_name": name_parts[0],
                "last_name": name_parts[-1],
            })

        dm = DecisionMaker(
            full_name=dm_raw.get("full_name", ""),
            title=dm_raw.get("title", ""),
            seniority=dm_raw.get("seniority", ""),
            linkedin_url=dm_raw.get("linkedin_url", ""),
            bio=dm_raw.get("bio", ""),
            email=email_data.get("primary", ""),
            email_confidence=email_data.get("primary_confidence", 0.0),
        )
        decision_makers.append(dm.model_dump())

    # Build LeadScore
    score_data = data.get("lead_score", {})
    lead_score = LeadScore(
        total=score_data.get("total", 0),
        icp_score=score_data.get("icp_score", 0),
        size_score=score_data.get("size_score", 0),
        growth_score=score_data.get("growth_score", 0),
        tech_score=score_data.get("tech_score", 0),
        reasoning=score_data.get("reasoning", ""),
    )

    is_qualified = data.get("is_qualified", lead_score.total >= 40)

    return {
        "decision_makers": decision_makers,
        "lead_score": lead_score,
        "is_qualified": is_qualified,
        "disqualification_reason": data.get("disqualification_reason"),
        "current_agent": "qualification",
        "messages": [AIMessage(
            content=f"Qualification complete. Score: {lead_score.total}/100. Qualified: {is_qualified}",
            name="qualification_agent"
        )],
    }
