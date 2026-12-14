"""Pydantic v2 data contracts for graph inputs, postings, computed stats, and brief output."""

from typing import Literal
from pydantic import BaseModel, Field


ConfidenceTag = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class HiringRequest(BaseModel):
    role: str = Field(description="Target job title or role focus")
    location: str = Field(description="Target city, region, or country")
    seniority: str | None = Field(default=None, description="Optional seniority level")
    work_mode: Literal["remote", "onsite", "hybrid", "any"] = Field(
        default="any", description="Optional work mode preference"
    )
    target_currency: str | None = Field(
        default=None, description="Optional 3-letter ISO currency code requested by user"
    )


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True only if role and location are specific enough to search")
    reason: str = Field(description="Short rationale for clarity decision")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions when not clear",
    )


class ClarifyingQA(BaseModel):
    questions: list[str]
    answer: str


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, description="Search title variants")
    location: str = Field(description="Location passed to Adzuna `where` (empty for country-wide)")
    country_code: str = Field(description="Lowercase 2-letter Adzuna country code")
    country_supported: bool = Field(default=True)
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_count: int = Field(default=250, ge=10, le=250)
    broadening_level: int = Field(default=0, ge=0, le=2)


class RawPosting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    description: str = ""
    created: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    redirect_url: str | None = None
    category: str | None = None


class CleanPosting(BaseModel):
    id: str
    title: str
    company: str
    location: str
    description: str
    created: str | None = None
    days_old: int | None = None
    annual_salary_min: float | None = None
    annual_salary_max: float | None = None
    annual_salary_mid: float | None = None
    salary_period_inferred: Literal[
        "annual", "monthly", "hourly", "none", "predicted", "implausible"
    ] = "none"
    currency: str


class DroppedPostingSample(BaseModel):
    id: str
    title: str
    company: str
    reason: str


class CleaningStats(BaseModel):
    raw_count: int = 0
    id_dupes_removed: int = 0
    repost_dupes_removed: int = 0
    irrelevant_removed: int = 0
    relevant_count: int = 0
    predicted_salary_excluded: int = 0
    implausible_salary_dropped: int = 0
    descriptions_truncated_count: int = 0
    dropped_samples: list[DroppedPostingSample] = Field(default_factory=list)


class PostingSkillExtraction(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkillExtractionOutput(BaseModel):
    postings: list[PostingSkillExtraction] = Field(default_factory=list)


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchFailure(BaseModel):
    batch_index: int
    posting_count: int
    error: str


class EmployerCount(BaseModel):
    company: str
    count: int


class SkillCount(BaseModel):
    skill: str
    count: int
    share_pct: float


class InsightStat(BaseModel):
    topic: str
    metric_summary: str
    supporting_postings: int
    confidence: ConfidenceTag


class MarketStats(BaseModel):
    adzuna_total_count: int | None = None
    relevant_postings: int
    search_scope_location: str = ""
    broadened_to_country_wide: bool = False
    max_days_old_used: int = 30
    recent_7d_count: int
    recent_30d_count: int
    recent_7d_share_pct: float
    expected_even_7d_share_pct: float = 0.0
    top_employers: list[EmployerCount] = Field(default_factory=list)
    top3_employer_share_pct: float = 0.0
    disclosed_pay_count: int = 0
    disclosed_pay_share_pct: float = 0.0
    currency: str = "USD"
    fx_note: str | None = None
    p25_salary: float | None = None
    median_salary: float | None = None
    p75_salary: float | None = None
    min_salary: float | None = None
    max_salary: float | None = None
    predicted_salary_excluded: int = 0
    implausible_salary_dropped: int = 0
    top_skills: list[SkillCount] = Field(default_factory=list)
    descriptions_may_be_truncated: bool = False
    insight_stats: list[InsightStat] = Field(default_factory=list)
    outlook: OutlookLabel = "Competitive"
    outlook_reason: str = ""


class BriefProse(BaseModel):
    """LLM-generated narrative sections only; all numeric fields are populated from MarketStats."""

    summary: str = Field(description="2 to 3 sentences summarising the market")
    insight_findings: list[str] = Field(
        description="One concise insight sentence per InsightStat in the exact same order"
    )
    suggested_job_title: str = Field(description="Recommended job title for the requisition")
    outlook_context: str = Field(
        description="One concise sentence explaining the hiring outlook using only supplied facts"
    )


class BriefInsight(BaseModel):
    finding: str
    confidence: ConfidenceTag
    supporting_postings: int


class BriefRecommendations(BaseModel):
    suggested_title: str
    salary_band: str
    lead_skills: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    demand: dict
    compensation: dict
    skills: list[SkillCount]
    insights: list[BriefInsight]
    recommendations: BriefRecommendations
    outlook: OutlookLabel
    outlook_reason: str
    run_notes: list[str]
    source_credit: str = "The Adzuna API (https://developer.adzuna.com/)"
