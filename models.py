"""
Database Models - SQLAlchemy async ORM

Schema Design:
  companies       — ICP-matched companies
  decision_makers — Contacts linked to companies
  leads           — Scored + enriched lead records
  outreach_emails — Generated personalised emails
  search_sessions — Audit trail of agent search runs
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, Text,
    DateTime, ForeignKey, JSON, Enum as SAEnum, Index
)
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship
import uuid
import enum


class Base(DeclarativeBase):
    pass


class IndustryType(str, enum.Enum):
    SAAS = "saas"
    ECOMMERCE = "ecommerce"
    AGENCY = "agency"
    FINTECH = "fintech"
    HEALTHTECH = "healthtech"
    OTHER = "other"


class LeadStatus(str, enum.Enum):
    DISCOVERED = "discovered"
    RESEARCHING = "researching"
    QUALIFIED = "qualified"
    DISQUALIFIED = "disqualified"
    OUTREACH_READY = "outreach_ready"
    CONTACTED = "contacted"
    RESPONDED = "responded"


class Company(Base):
    __tablename__ = "companies"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), nullable=False, index=True)
    website = Column(String(500), unique=True, nullable=False)
    industry = Column(SAEnum(IndustryType), nullable=True)
    employee_count_min = Column(Integer, nullable=True)
    employee_count_max = Column(Integer, nullable=True)
    employee_count_raw = Column(String(50), nullable=True)   # e.g. "51-200"
    location = Column(String(255), nullable=True)
    country = Column(String(100), nullable=True)
    description = Column(Text, nullable=True)
    founded_year = Column(Integer, nullable=True)
    funding_stage = Column(String(50), nullable=True)        # seed, series-a, etc.
    total_funding_usd = Column(Float, nullable=True)
    linkedin_url = Column(String(500), nullable=True)
    crunchbase_url = Column(String(500), nullable=True)

    # Research data (JSON blobs)
    tech_stack = Column(ARRAY(String), nullable=True)        # ["React", "AWS", "Stripe"]
    recent_news = Column(JSON, nullable=True)                # [{title, url, date}]
    products_services = Column(JSON, nullable=True)          # [{name, description}]
    growth_signals = Column(JSON, nullable=True)             # [{signal, source, date}]

    # Metadata
    raw_search_data = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    decision_makers = relationship("DecisionMaker", back_populates="company", cascade="all, delete-orphan")
    leads = relationship("Lead", back_populates="company", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_companies_industry_employees", "industry", "employee_count_min"),
    )


class DecisionMaker(Base):
    __tablename__ = "decision_makers"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    company_id = Column(UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    title = Column(String(255), nullable=True)
    seniority = Column(String(50), nullable=True)           # founder, c-level, vp, director
    department = Column(String(100), nullable=True)          # engineering, product, etc.

    # Contact info (publicly available only)
    email = Column(String(255), nullable=True)
    email_confidence = Column(Float, nullable=True)          # 0.0–1.0
    linkedin_url = Column(String(500), nullable=True)
    twitter_handle = Column(String(100), nullable=True)

    # Enrichment
    bio = Column(Text, nullable=True)
    profile_data = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    company = relationship("Company", back_populates="decision_makers")
    outreach_emails = relationship("OutreachEmail", back_populates="decision_maker")

    __table_args__ = (
        Index("ix_dm_company_seniority", "company_id", "seniority"),
    )


class Lead(Base):
    __tablename__ = "leads"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    company_id = Column(UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False, index=True)
    status = Column(SAEnum(LeadStatus), default=LeadStatus.DISCOVERED, index=True)

    # Scoring (1–100)
    lead_score = Column(Integer, nullable=True)
    icp_score = Column(Integer, nullable=True)        # 0–40
    size_score = Column(Integer, nullable=True)       # 0–20
    growth_score = Column(Integer, nullable=True)     # 0–25
    tech_score = Column(Integer, nullable=True)       # 0–15

    # Scoring rationale (LLM-generated)
    scoring_reasoning = Column(Text, nullable=True)
    qualification_notes = Column(Text, nullable=True)
    disqualification_reason = Column(String(500), nullable=True)

    # Search session that found this lead
    session_id = Column(UUID(as_uuid=True), ForeignKey("search_sessions.id"), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    company = relationship("Company", back_populates="leads")
    outreach_emails = relationship("OutreachEmail", back_populates="lead")
    session = relationship("SearchSession", back_populates="leads")

    __table_args__ = (
        Index("ix_leads_score_status", "lead_score", "status"),
    )


class OutreachEmail(Base):
    __tablename__ = "outreach_emails"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    lead_id = Column(UUID(as_uuid=True), ForeignKey("leads.id"), nullable=False, index=True)
    decision_maker_id = Column(UUID(as_uuid=True), ForeignKey("decision_makers.id"), nullable=True)

    subject_line = Column(String(500), nullable=False)
    email_body = Column(Text, nullable=False)
    personalization_hooks = Column(JSON, nullable=True)  # [{hook, source}] — what was personalised
    tone = Column(String(50), default="professional")    # professional, casual, technical
    variant = Column(Integer, default=1)                  # A/B test variant

    # Delivery tracking
    sent_at = Column(DateTime, nullable=True)
    opened_at = Column(DateTime, nullable=True)
    replied_at = Column(DateTime, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    lead = relationship("Lead", back_populates="outreach_emails")
    decision_maker = relationship("DecisionMaker", back_populates="outreach_emails")


class SearchSession(Base):
    __tablename__ = "search_sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query = Column(String(1000), nullable=False)
    target_industry = Column(SAEnum(IndustryType), nullable=True)
    target_location = Column(String(255), nullable=True)
    employee_range = Column(String(50), nullable=True)

    status = Column(String(50), default="running")       # running, completed, failed
    companies_found = Column(Integer, default=0)
    leads_qualified = Column(Integer, default=0)
    emails_generated = Column(Integer, default=0)

    agent_trace = Column(JSON, nullable=True)            # full LangGraph execution trace
    error_log = Column(JSON, nullable=True)

    started_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime, nullable=True)

    # Relationships
    leads = relationship("Lead", back_populates="session")
