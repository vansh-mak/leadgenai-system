"""
Outreach Agent

Responsibilities:
1. Select the best decision maker to target
2. Craft a hyper-personalized cold email
3. Use company research as personalization hooks
4. Follow cold email best practices (short, value-focused, clear CTA)
"""

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from agents.state import AgentState, OutreachEmail
from config.settings import settings


COLD_EMAIL_PRINCIPLES = """
COLD EMAIL BEST PRACTICES:
- Subject: 6-10 words, curiosity-driven or result-oriented, no spam words
- Opening: reference something SPECIFIC about them (recent news, product, tech choice)
- Value prop: ONE clear benefit, tied to their specific situation (1-2 sentences)  
- Social proof: one relevant result or client type (optional, keep brief)
- CTA: single, low-friction ask (15-min call, not "schedule a demo")
- Length: 80-120 words total. Shorter wins. Never use HTML.
- Tone: peer-to-peer, NOT salesy. Write like a person, not a BDR template.
- NO: "I hope this email finds you well", generic intros, multiple CTAs, buzzwords
"""

SENDER_PERSONA = """
You are writing on behalf of:
Company: DevCraft — boutique software development agency
Services: Full-stack development, React/Node.js, AWS infrastructure, 
          mobile apps, API integrations, technical team augmentation
Differentiators: Ex-FAANG engineers, fast onboarding (1 week), 
                 fixed-price sprints, async-first for startups
Ideal clients: SaaS and e-commerce companies 20-200 employees 
               that need to ship features faster or scale engineering
"""


async def outreach_agent(state: AgentState) -> dict:
    """
    LangGraph node: Outreach Agent

    Generates a personalized cold email using all available
    company + decision maker intelligence from prior agents.
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0.7,  # slightly creative for copywriting
    )

    company = state.get("company_data")
    research = state.get("research_data")
    decision_makers = state.get("decision_makers", [])
    lead_score = state.get("lead_score")

    if not company or not decision_makers:
        return {
            "outreach_email": None,
            "current_agent": "outreach",
            "messages": [AIMessage(content="Outreach skipped: missing company or contact data", name="outreach_agent")],
        }

    # Pick the best decision maker (most senior)
    seniority_rank = {"founder": 0, "c-level": 1, "vp": 2, "director": 3}
    primary_contact = sorted(
        decision_makers,
        key=lambda dm: seniority_rank.get(dm.get("seniority", "director"), 4)
    )[0]

    # Build personalization context
    tech_stack_str = ", ".join(research.tech_stack[:5]) if research else "unknown stack"
    growth_signal = ""
    if research and research.growth_signals:
        growth_signal = research.growth_signals[0].get("signal", "")

    personalization_context = f"""
COMPANY INTELLIGENCE:
- Company: {company.name} ({company.website})
- Industry: {company.industry}
- Size: {company.employee_count} employees
- Location: {company.location}
- Description: {company.description[:200]}
- Tech stack detected: {tech_stack_str}
- Growth signals: {growth_signal or 'none detected'}
- Products/services: {json.dumps([p.get('name', '') for p in (research.products_services if research else [])[:3]])}
- Recent news: {json.dumps([(n.get('title', '')) for n in (research.recent_news if research else [])[:2]])}

PRIMARY CONTACT:
- Name: {primary_contact.get('full_name', '')}
- Title: {primary_contact.get('title', '')}
- Bio: {primary_contact.get('bio', '')[:300]}

LEAD SCORE: {lead_score.total if lead_score else 'N/A'}/100
SCORE REASONING: {lead_score.reasoning if lead_score else ''}
"""

    email_prompt = f"""
{SENDER_PERSONA}
{COLD_EMAIL_PRINCIPLES}

{personalization_context}

TASK: Write a cold outreach email from DevCraft to {primary_contact.get('full_name', 'the decision maker')}.

The email MUST:
1. Open with a SPECIFIC hook from the company intel (a product detail, recent news, tech choice, or growth signal)
2. Connect that hook to why we can help them specifically
3. Be 80-120 words in the body (not including subject)
4. Have a subject line under 8 words

Also identify 2-3 "personalization hooks" — specific things from their data you used.

Return ONLY valid JSON:
{{
  "subject_line": "...",
  "email_body": "...",
  "personalization_hooks": [
    {{"hook": "they use React", "source": "tech detection", "used_in": "opening line"}},
    ...
  ],
  "tone": "professional"
}}"""

    response = await llm.ainvoke([
        SystemMessage(content="You are an expert B2B cold email copywriter. Return only valid JSON."),
        HumanMessage(content=email_prompt)
    ])

    try:
        raw = response.content
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
    except Exception as e:
        # Fallback template
        first_name = primary_contact.get("full_name", "").split()[0]
        data = {
            "subject_line": f"Quick question about {company.name}'s engineering",
            "email_body": (
                f"Hi {first_name},\n\n"
                f"Came across {company.name} — really interesting what you're building.\n\n"
                f"We're DevCraft, a dev agency that helps {company.industry} companies ship faster "
                f"without the overhead of full-time hires. Typically get clients unblocked within a week.\n\n"
                f"Would a 15-min call make sense to see if there's a fit?\n\n"
                f"Best,\nAlex"
            ),
            "personalization_hooks": [{"hook": "industry match", "source": "ICP", "used_in": "value prop"}],
            "tone": "professional"
        }

    outreach_email = OutreachEmail(
        subject_line=data.get("subject_line", ""),
        email_body=data.get("email_body", ""),
        personalization_hooks=data.get("personalization_hooks", []),
        tone=data.get("tone", "professional"),
    )

    return {
        "outreach_email": outreach_email,
        "current_agent": "outreach",
        "messages": [AIMessage(
            content=f"Outreach email generated. Subject: '{outreach_email.subject_line}'",
            name="outreach_agent"
        )],
    }
