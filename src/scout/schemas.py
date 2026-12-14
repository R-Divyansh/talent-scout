"""Pydantic models the LLM must fill in (structured output).

Design note: the LLM-facing models have NO default values and NO length
constraints. Gemini's schema support is stricter than OpenAI's, and defaults
or min/max constraints can be rejected. We enforce limits in Python instead
(for example, truncating questions to 3).
"""
from typing import Literal
from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """Output of the 'is this request clear enough?' LLM call."""

    is_clear: bool = Field(description="True if role AND location are specific enough to search a jobs board.")
    reasoning: str = Field(description="One sentence explaining the decision.")
    role: str = Field(description="Best understanding of the job title, e.g. 'Data Analyst'. Empty string if unknown.")
    location: str = Field(description="Location as the user said it, e.g. 'Bangalore'. Empty string if unknown.")
    seniority: str = Field(description="e.g. 'senior', 'junior'. Empty string if not stated.")
    remote: str = Field(description="'remote', 'onsite', 'hybrid' or empty string if not stated.")
    currency: str = Field(description="Currency code if the user stated one, else empty string.")
    questions: list[str] = Field(description="1-3 clarifying questions if NOT clear, otherwise an empty list.")
    assumptions: list[str] = Field(description="Assumptions to make if we proceed without further answers.")


class SearchPlan(BaseModel):
    """The plan that drives the Adzuna search."""

    country: str = Field(description="Adzuna country code, lowercase: in, us, gb, ca, au, de, fr, sg ...")
    where: str = Field(description="Location string formatted for Adzuna, e.g. 'Bangalore' or 'Texas'.")
    title_variants: list[str] = Field(description="1-3 job title variants to search, exact role first.")
    max_days_old: int = Field(description="Only postings newer than this many days. Usually 30.")
    target_postings: int = Field(description="How many postings we would like. Usually 100.")
    rationale: str = Field(description="One sentence on why this plan was chosen.")
    
# ---------- LLM-facing models (no defaults, no length constraints: Gemini is strict) ----------

class PostingExtract(BaseModel):
    """What the LLM extracts from ONE posting. It never counts or computes anything."""
    ref: str = Field(description="The posting's ref exactly as shown, e.g. 'P3'.")
    is_relevant: bool = Field(description="True only if the job is genuinely the target role.")
    skills: list[str] = Field(description="Specific skills, tools, technologies or credentials named in the posting. No soft skills.")
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]


class BatchExtract(BaseModel):
    items: list[PostingExtract]


class SkillGroup(BaseModel):
    canonical: str = Field(description="The clearest name for the skill.")
    variants: list[str] = Field(description="Names from the input list that mean the same skill. Copy them exactly.")


class SkillMerge(BaseModel):
    groups: list[SkillGroup]


class Narrative(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    outlook_reason: str = Field(description="ONE sentence explaining the hiring outlook label.")


# ---------- Output models (built by Python, so defaults are fine) ----------

class Insight(BaseModel):
    category: Literal["demand", "compensation", "skills"]
    statement: str
    confidence: Literal["High", "Medium", "Low"]   # computed by stats.confidence_level, never by the LLM
    evidence_count: int                            # postings the number was computed from


class Recommendation(BaseModel):
    suggested_title: str
    salary_band: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]   # exactly one of three
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    relevant_postings: int
    retries_used: int
    assumptions: list[str]
    llm_retries: list[str]      # visible record of LLM retries and fallbacks
    failures: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendation
    hiring_outlook: HiringOutlook
    run_notes: RunNotes