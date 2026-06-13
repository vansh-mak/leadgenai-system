"""
Research Agent

Responsibilities:
1. Search Google/LinkedIn/Crunchbase for ICP-matching companies
2. Scrape company websites for enrichment data
3. Identify technology stacks via public signals
4. Surface recent news and growth signals
"""

import json
import asyncio
from typing import Any
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
import httpx
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.state import AgentState, CompanyData, ResearchData
from config.settings import settings


# ─── Tools ───────────────────────────────────────────────────────────────────

@tool
async def search_google(query: str) -> list[dict]:
    """Search Google via SerpAPI for company discovery."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://serpapi.com/search",
                params={
                    "q": query,
                    "api_key": settings.serpapi_key,
                    "num": 10,
                    "engine": "google",
                }
            )
            data = resp.json()
            return [
                {"title": r.get("title", ""), "link": r.get("link", ""), "snippet": r.get("snippet", "")}
                for r in data.get("organic_results", [])
            ]
    except Exception as e:
        return [{"error": str(e)}]


@tool
async def search_crunchbase(company_name: str) -> dict:
    """Fetch company funding and employee data from Crunchbase."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://api.crunchbase.com/api/v4/entities/organizations",
                params={
                    "user_key": settings.crunchbase_api_key,
                    "field_ids": "short_description,num_employees_enum,funding_total,funding_stage,founded_on,linkedin,website_url",
                    "name": company_name,
                }
            )
            return resp.json()
    except Exception as e:
        return {"error": str(e)}


@tool
@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
async def scrape_website(url: str) -> dict:
    """
    Scrape company website to extract:
    - Meta description / about text
    - Tech stack signals (script tags, meta generators)
    - Team page for decision makers
    - Pricing page (signals B2B)
    - Job listings (growth signals)
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; LeadBot/1.0; research-agent)",
            "Accept": "text/html,application/xhtml+xml",
        }
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            soup = BeautifulSoup(resp.text, "html.parser")

            # Extract basic info
            title = soup.find("title")
            desc = soup.find("meta", attrs={"name": "description"}) or \
                   soup.find("meta", attrs={"property": "og:description"})

            # Detect tech stack from script sources + meta generator
            scripts = [s.get("src", "") for s in soup.find_all("script", src=True)]
            generator = soup.find("meta", attrs={"name": "generator"})
            tech_hints = scripts + ([generator.get("content", "")] if generator else [])

            # Extract all internal links (look for /about, /team, /careers)
            links = [a.get("href", "") for a in soup.find_all("a", href=True)]
            internal = [l for l in links if l.startswith("/") or url in l]

            return {
                "url": url,
                "title": title.get_text() if title else "",
                "description": desc.get("content", "") if desc else "",
                "tech_hints": tech_hints[:20],
                "internal_links": list(set(internal))[:30],
                "has_pricing": any("/pricing" in l or "/plans" in l for l in links),
                "has_careers": any("/careers" in l or "/jobs" in l for l in links),
                "has_team": any("/team" in l or "/about" in l or "/people" in l for l in links),
                "full_text": soup.get_text(separator=" ", strip=True)[:3000],
            }
    except Exception as e:
        return {"url": url, "error": str(e)}


@tool
async def detect_tech_stack(domain: str) -> list[str]:
    """
    Use Wappalyzer-style heuristics plus BuiltWith-like URL patterns
    to detect the technology stack of a company website.
    """
    tech_stack = []
    try:
        # Check common technology fingerprints
        fingerprints = {
            "react": ["/_next/", "react", "__NEXT_DATA__"],
            "vue": ["vue.min.js", "__vue__"],
            "angular": ["ng-version", "angular"],
            "wordpress": ["/wp-content/", "wp-includes"],
            "shopify": ["cdn.shopify.com", "shopify"],
            "stripe": ["js.stripe.com"],
            "intercom": ["widget.intercom.io"],
            "segment": ["cdn.segment.com"],
            "aws": ["amazonaws.com", "cloudfront.net"],
            "google-analytics": ["google-analytics.com", "gtag"],
            "hubspot": ["hubspot.com", "hs-scripts"],
            "salesforce": ["salesforce.com", "pardot"],
        }
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"https://{domain}", follow_redirects=True)
            body = resp.text.lower()
            for tech, signals in fingerprints.items():
                if any(s in body for s in signals):
                    tech_stack.append(tech)
    except Exception:
        pass
    return tech_stack


# ─── Agent node ──────────────────────────────────────────────────────────────

async def research_agent(state: AgentState) -> dict:
    """
    LangGraph node: Research Agent
    
    Takes the search query + ICP criteria from state,
    runs multi-source searches, scrapes top results,
    and returns enriched company + research data.
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.1,
    )

    query = state["search_query"]
    industry = state.get("target_industry", "SaaS")
    location = state.get("target_location", "")
    size = state.get("employee_range", "10-500")

    system_prompt = f"""You are a B2B lead research specialist. Your job is to find software companies
that match this Ideal Customer Profile (ICP):

ICP CRITERIA:
- Industries: SaaS startups, e-commerce companies, agencies
- Employee count: {size} employees
- Location: {location or "global"}
- Industry focus: {industry}
- Buying signal: They need software development services (custom dev, scaling engineering teams)

SEARCH STRATEGY:
1. Search for "{query} {industry} software company site:linkedin.com/company" 
2. Search for "{query} {industry} startup funding 2024"
3. Search for "{query} {industry} company careers engineering"

For each company found:
- Extract company name, website, location, employee count
- Note any growth signals (hiring, funding, expansion)
- Identify if they likely need external dev services

Return a JSON array of companies found with fields:
name, website, industry, employees, location, description, growth_signals[]
"""

    # Step 1: Google search for discovery
    search_queries = [
        f"{query} {industry} software company",
        f"site:crunchbase.com {industry} startup {location} series",
        f"{industry} company hiring engineers {location}",
    ]

    all_results = []
    for sq in search_queries[:2]:  # limit API calls
        results = await search_google.ainvoke(sq)
        all_results.extend(results)

    # Step 2: LLM extracts structured company list from search results
    results_text = json.dumps(all_results[:15], indent=2)
    
    extraction_response = await llm.ainvoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Extract companies from these search results:\n{results_text}")
    ])

    # Step 3: Parse LLM response into CompanyData
    try:
        # Strip markdown code fences if present
        raw = extraction_response.content
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        companies_list = json.loads(raw)
    except Exception:
        companies_list = []

    # Step 4: For first company, do deep website scrape
    company_data = None
    research_data = None

    if companies_list:
        top = companies_list[0]
        website = top.get("website", "")

        # Build CompanyData
        company_data = CompanyData(
            name=top.get("name", ""),
            website=website,
            industry=top.get("industry", industry),
            employee_count=str(top.get("employees", "")),
            location=top.get("location", ""),
            description=top.get("description", ""),
        )

        # Deep scrape
        if website:
            scraped = await scrape_website.ainvoke(website)
            tech = await detect_tech_stack.ainvoke(
                website.replace("https://", "").replace("http://", "").split("/")[0]
            )

            research_data = ResearchData(
                tech_stack=tech,
                recent_news=[],
                products_services=[{"name": company_data.name, "description": company_data.description}],
                growth_signals=[
                    {"signal": "active_hiring", "source": website, "detected": scraped.get("has_careers", False)},
                ],
            )

    return {
        "raw_search_results": all_results,
        "company_urls": [c.get("website", "") for c in companies_list if c.get("website")],
        "company_data": company_data,
        "research_data": research_data,
        "current_agent": "research",
        "messages": [AIMessage(content=f"Research complete. Found {len(companies_list)} companies.", name="research_agent")],
    }
