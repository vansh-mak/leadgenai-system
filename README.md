# 🎯 LeadGen AI

> Agentic B2B lead generation system that autonomously discovers companies, scores them against your ICP, identifies decision makers, and writes personalized cold emails — powered by LangGraph and GPT-4o.

---

## What It Does

You define a target company profile. The system does everything else.

A four-agent LangGraph pipeline runs end-to-end: searching the web for matching companies, scraping their websites, scoring the lead quality 0–100, finding the right person to contact, and generating a hyper-personalized cold email with specific hooks pulled from real company data. Every result is saved to PostgreSQL and exposed via a REST API.

---

## Architecture

```
POST /api/v1/leads/generate
           │
           ▼
     Supervisor Agent
     (creates session, plans strategy)
           │
           ▼
     Research Agent
     (Google search → website scrape → tech stack detection)
           │
           ▼
     Qualification Agent
     (lead scoring 0-100 → decision maker identification)
           │
      ┌────┴────┐
      │         │
  qualified  disqualified
      │         │
      ▼         ▼
  Outreach   Persistence
   Agent      Agent
  (cold     (save to DB)
   email)
      │
      ▼
  Persistence
    Agent
```

All agents share a single `AgentState` TypedDict that flows through the compiled LangGraph graph. No agent-to-agent HTTP calls — state is the only communication channel.

---

## Agent Responsibilities

### Supervisor Agent
Initialises the `SearchSession` record in the database, logs the run parameters, and plans the search strategy via GPT-4o. Routes the graph to the Research Agent and handles the overall execution budget.

### Research Agent
- Queries Google via SerpAPI across 3 search strategies (company discovery, Crunchbase funding signals, engineering hiring signals)
- Sends raw results to GPT-4o for structured company extraction
- Scrapes the top company website with `httpx` + `BeautifulSoup4`
- Detects tech stack via Wappalyzer-style fingerprinting (React, AWS, Stripe, Shopify, and 8+ others)
- Returns `CompanyData` + `ResearchData` into shared state

### Qualification Agent
- Google-dorks LinkedIn for decision makers by title priority: Founder → CEO → CTO → VP Engineering → Head of Engineering
- Sends company intel + LinkedIn results to GPT-4o for structured scoring
- Scores the lead across 4 dimensions (see Scoring Model below)
- Infers email addresses using corporate pattern matching with confidence scores
- Returns `LeadScore` + list of `DecisionMaker` objects

### Outreach Agent
- Selects the most senior decision maker from the qualified list
- Sends full company research as context to GPT-4o
- Generates a cold email: 80–120 words, single CTA, peer-to-peer tone
- Tracks which specific data points were used as personalization hooks
- Returns `OutreachEmail` with subject, body, and hook attribution

### Persistence Agent
- Upserts the company record (deduplicates by website URL)
- Creates decision maker records with email confidence scores
- Creates the `Lead` record with full score breakdown
- Creates the `OutreachEmail` record linked to the primary contact
- Updates `SearchSession` counters (companies found, leads qualified, emails generated)

---

## Scoring Model

Leads are scored 0–100 across four dimensions. Leads scoring **40 or above** are qualified and proceed to the Outreach Agent.

| Dimension | Max Score | Criteria |
|-----------|-----------|----------|
| ICP Match | 40 pts | Is the company SaaS / e-commerce / agency? Do they likely need external dev services? |
| Company Size | 20 pts | 20–200 employees = max score. Too small (<10) or too large (>1000) scores low. |
| Growth Signals | 25 pts | Active engineering hiring, recent funding, new product launches, geographic expansion |
| Tech Fit | 15 pts | Modern stack detected: React, Node.js, Python, AWS, Stripe, etc. |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/leads/generate` | Trigger pipeline async — returns session ID immediately |
| `POST` | `/api/v1/leads/generate/sync` | Trigger pipeline sync — waits and returns full result |
| `POST` | `/api/v1/leads/batch` | Queue up to 20 search queries as background tasks |
| `GET` | `/api/v1/leads` | List leads with filters: `status`, `industry`, `min_score` |
| `GET` | `/api/v1/leads/{id}` | Full lead detail with score breakdown, contacts, emails |
| `PATCH` | `/api/v1/leads/{id}/status` | Update lead status (contacted, responded, etc.) |
| `GET` | `/api/v1/sessions` | List all search sessions |
| `GET` | `/api/v1/sessions/{id}` | Session detail and progress |
| `GET` | `/api/v1/analytics/summary` | Pipeline stats: totals, avg score, funnel, top industries |

---

## Database Schema

Five PostgreSQL tables connected by foreign keys:

```
search_sessions
    │
    └── leads
            │
            ├── companies
            │       └── decision_makers
            │                   │
            └───────────────────┴── outreach_emails
```

| Table | Key Columns |
|-------|-------------|
| `companies` | `name`, `website` (unique), `industry`, `employee_count_min/max`, `tech_stack[]`, `growth_signals` (JSON) |
| `decision_makers` | `full_name`, `title`, `seniority`, `email`, `email_confidence`, `linkedin_url` |
| `leads` | `lead_score`, `icp_score`, `size_score`, `growth_score`, `tech_score`, `status` (enum), `scoring_reasoning` |
| `outreach_emails` | `subject_line`, `email_body`, `personalization_hooks` (JSON), `sent_at`, `opened_at`, `replied_at` |
| `search_sessions` | `query`, `status`, `companies_found`, `leads_qualified`, `emails_generated`, `agent_trace` (JSON) |

---

## Project Structure

```
leadgen/
├── agents/
│   ├── state.py                 # Shared AgentState TypedDict + Pydantic sub-models
│   ├── supervisor.py            # Graph builder, routing logic, session init
│   ├── research_agent.py        # Discovery, scraping, tech fingerprinting
│   ├── qualification_agent.py   # Lead scoring, decision maker search, email inference
│   ├── outreach_agent.py        # Cold email generation with personalization hooks
│   └── persistence_agent.py     # PostgreSQL upsert logic
├── api/
│   └── main.py                  # FastAPI app — 10 endpoints, lifespan, CORS
├── config/
│   └── settings.py              # Pydantic-settings with .env loading
├── db/
│   ├── models.py                # SQLAlchemy ORM models (5 tables)
│   ├── database.py              # Async engine, session factory, get_db dependency
│   └── migrations/
│       └── 001_initial.py       # Alembic migration — full schema creation
├── tests/
│   └── test_pipeline.py         # Unit + integration tests (mocked LLM + APIs)
├── .env.example
├── docker-compose.yml           # Postgres + Redis + API + Celery worker
├── Dockerfile
└── requirements.txt
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Agent orchestration | LangGraph 0.2, LangChain 0.3 |
| LLM | OpenAI GPT-4o |
| API framework | FastAPI 0.115, Uvicorn |
| Database | PostgreSQL 16, SQLAlchemy 2.0 (async), asyncpg, Alembic |
| Task queue | Celery 5.4, Redis 7 |
| HTTP / scraping | httpx, BeautifulSoup4 |
| Search | SerpAPI (Google Search) |
| Validation | Pydantic v2 |
| Testing | pytest, pytest-asyncio, pytest-mock |
| Containerisation | Docker, Docker Compose |
| Language | Python 3.12 |

---

## Quickstart

### Prerequisites

- Python 3.12+
- Docker and Docker Compose
- OpenAI API key
- SerpAPI key (100 free searches/month at serpapi.com)

### 1. Clone and install

```bash
git clone https://github.com/your-username/leadgen-ai.git
cd leadgen-ai

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Open `.env` and set:

```env
OPENAI_API_KEY=sk-proj-...
SERPAPI_KEY=your-serpapi-key
DATABASE_URL=postgresql+asyncpg://leadgen:leadgen_secret@localhost:5432/leadgen_db
REDIS_URL=redis://localhost:6379/0
```

### 3. Start infrastructure

```bash
docker compose up postgres redis -d
```

### 4. Run migrations

```bash
alembic upgrade head
```

### 5. Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API is live at `http://localhost:8000`
Interactive docs at `http://localhost:8000/docs`

### 6. Generate your first lead

```bash
curl -X POST http://localhost:8000/api/v1/leads/generate/sync \
  -H "Content-Type: application/json" \
  -d '{
    "search_query": "SaaS startup project management tool",
    "target_industry": "saas",
    "target_location": "San Francisco",
    "employee_range": "10-200"
  }'
```

---

## Running Tests

```bash
pytest tests/ -v --asyncio-mode=auto
```

Tests mock all external calls (OpenAI, SerpAPI, scraper) so they run without API keys and complete in under 5 seconds.

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | Yes | OpenAI API key |
| `SERPAPI_KEY` | Yes | SerpAPI key for Google Search |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `REDIS_URL` | Yes | Redis connection string |
| `APP_ENV` | No | `development` or `production` (default: `development`) |
| `OPENAI_MODEL` | No | Model name (default: `gpt-4o`) |
| `MAX_CONCURRENT_AGENTS` | No | Max parallel pipeline runs (default: `5`) |
| `MAX_SEARCHES_PER_MINUTE` | No | SerpAPI rate limit (default: `10`) |

---

## Lead Status Lifecycle

```
discovered → researching → qualified ──→ outreach_ready → contacted → responded
                               │
                               └──→ disqualified
```

Update status via `PATCH /api/v1/leads/{id}/status` as you work through your pipeline.

---

## Output Schema

Every completed pipeline run returns:

```json
{
  "company_name": "Acme SaaS",
  "website": "https://acmesaas.com",
  "industry": "saas",
  "employees": "51-100",
  "decision_makers": [
    {
      "full_name": "Jane Smith",
      "title": "CTO",
      "seniority": "c-level",
      "email": "jane.smith@acmesaas.com",
      "email_confidence": 0.45,
      "linkedin_url": "https://linkedin.com/in/janesmith"
    }
  ],
  "lead_score": 74,
  "reasoning": "Strong ICP fit — SaaS company in the 51-100 employee range with active React/AWS stack and open engineering roles signalling growth.",
  "outreach_email": {
    "subject": "Shipping features faster at Acme SaaS",
    "body": "Hi Jane, ..."
  },
  "db_lead_id": "uuid",
  "is_qualified": true
}
```

---

## License

MIT