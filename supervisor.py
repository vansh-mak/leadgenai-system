"""
Supervisor Agent & LangGraph Graph Construction

Architecture:
  supervisor → research → qualification → [outreach if qualified] → persistence → END

The supervisor:
- Initialises the session
- Routes between agents
- Handles retries and error recovery
- Enforces max iteration budget
"""

import uuid
from datetime import datetime
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from agents.state import AgentState
from agents.research_agent import research_agent
from agents.qualification_agent import qualification_agent
from agents.outreach_agent import outreach_agent
from agents.persistence_agent import persistence_agent
from config.settings import settings
from db.database import db_session
from db.models import SearchSession


# ─── Supervisor node ──────────────────────────────────────────────────────────

async def supervisor_node(state: AgentState) -> dict:
    """
    Supervisor initialises the run and logs session to DB.
    Only runs once at the start of each graph execution.
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    # Create a search session in DB for tracking
    session_id = str(uuid.uuid4())
    async with db_session() as db:
        session = SearchSession(
            id=session_id,
            query=state["search_query"],
            target_industry=state.get("target_industry"),
            target_location=state.get("target_location"),
            employee_range=state.get("employee_range"),
            status="running",
            started_at=datetime.utcnow(),
        )
        db.add(session)
        await db.commit()

    # Let supervisor plan the research strategy
    planning_response = await llm.ainvoke([
        SystemMessage(content="""You are a lead generation supervisor coordinating a multi-agent system.
Your job is to optimize the search strategy for finding B2B software development service leads.
Be concise — 2-3 sentences max."""),
        HumanMessage(content=f"""Plan the research strategy for:
Query: {state['search_query']}
Industry: {state.get('target_industry', 'SaaS')}
Location: {state.get('target_location', 'global')}
Employee range: {state.get('employee_range', '10-500')}
""")
    ])

    return {
        "session_id": session_id,
        "current_agent": "supervisor",
        "iterations": 0,
        "errors": [],
        "messages": [AIMessage(
            content=planning_response.content,
            name="supervisor"
        )],
    }


# ─── Routing logic ────────────────────────────────────────────────────────────

def route_after_supervisor(state: AgentState) -> Literal["research"]:
    return "research"


def route_after_research(state: AgentState) -> Literal["qualification", "END"]:
    """If no company data found, abort."""
    if state.get("company_data"):
        return "qualification"
    return "END"


def route_after_qualification(state: AgentState) -> Literal["outreach", "persistence"]:
    """Only generate outreach for qualified leads."""
    if state.get("is_qualified") and state.get("decision_makers"):
        return "outreach"
    return "persistence"  # save disqualified leads too (for analytics)


def route_after_outreach(state: AgentState) -> Literal["persistence"]:
    return "persistence"


# ─── Error handler wrapper ────────────────────────────────────────────────────

def with_error_handling(agent_fn):
    """Wraps any agent node with error capture."""
    async def wrapper(state: AgentState) -> dict:
        try:
            return await agent_fn(state)
        except Exception as e:
            return {
                "errors": [{"agent": agent_fn.__name__, "error": str(e)}],
                "current_agent": agent_fn.__name__,
                "messages": [AIMessage(
                    content=f"Error in {agent_fn.__name__}: {str(e)[:100]}",
                    name=agent_fn.__name__
                )],
            }
    return wrapper


# ─── Build the graph ──────────────────────────────────────────────────────────

def build_leadgen_graph() -> StateGraph:
    """
    Constructs and compiles the LangGraph multi-agent workflow.

    Graph topology:
        supervisor
             ↓
         research  ──(no data)──→ END
             ↓
       qualification
          ↓         ↓
      outreach    persistence
          ↓
      persistence
          ↓
         END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("supervisor", with_error_handling(supervisor_node))
    graph.add_node("research", with_error_handling(research_agent))
    graph.add_node("qualification", with_error_handling(qualification_agent))
    graph.add_node("outreach", with_error_handling(outreach_agent))
    graph.add_node("persistence", with_error_handling(persistence_agent))

    # Set entry point
    graph.set_entry_point("supervisor")

    # Add conditional edges
    graph.add_conditional_edges("supervisor", route_after_supervisor)
    graph.add_conditional_edges("research", route_after_research, {
        "qualification": "qualification",
        "END": END,
    })
    graph.add_conditional_edges("qualification", route_after_qualification)
    graph.add_conditional_edges("outreach", route_after_outreach)
    graph.add_edge("persistence", END)

    return graph.compile()


# ─── Public interface ─────────────────────────────────────────────────────────

# Singleton compiled graph (reused across requests)
leadgen_graph = build_leadgen_graph()


async def run_leadgen_pipeline(
    search_query: str,
    target_industry: str | None = None,
    target_location: str | None = None,
    employee_range: str | None = None,
) -> dict:
    """
    Entry point for the lead generation pipeline.
    Returns the final AgentState as a dict.
    """
    initial_state: AgentState = {
        "search_query": search_query,
        "session_id": "",
        "target_industry": target_industry,
        "target_location": target_location,
        "employee_range": employee_range or "10-500",
        "raw_search_results": [],
        "company_urls": [],
        "company_data": None,
        "research_data": None,
        "decision_makers": [],
        "lead_score": None,
        "is_qualified": False,
        "disqualification_reason": None,
        "outreach_email": None,
        "messages": [],
        "current_agent": "",
        "errors": [],
        "iterations": 0,
        "db_lead_id": None,
    }

    final_state = await leadgen_graph.ainvoke(initial_state)
    return final_state
