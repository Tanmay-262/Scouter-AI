"""Typed LangGraph state definition and custom reducers."""

import operator
from typing import Annotated, TypedDict

from schemas import (
    BatchFailure,
    ClarifyingQA,
    CleanPosting,
    CleaningStats,
    HiringRequest,
    MarketBrief,
    MarketStats,
    PostingSkills,
    RawPosting,
    SearchPlan,
)


def merge_raw_postings(
    existing: list[RawPosting], incoming: list[RawPosting]
) -> list[RawPosting]:
    """Accumulate raw postings across fetches while deduplicating by Adzuna ID."""
    seen: set[str] = {p.id for p in existing}
    merged = list(existing)
    for posting in incoming:
        if posting.id not in seen:
            seen.add(posting.id)
            merged.append(posting)
    return merged


class ScoutState(TypedDict):
    raw_input: str
    auto_approve: bool
    request: HiringRequest | None
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_qa: Annotated[list[ClarifyingQA], operator.add]
    clarify_attempts: int
    search_plan: SearchPlan | None
    plan_approved: bool
    broaden_attempts: int
    broadened_to_country_wide: bool
    adzuna_total_count: int | None
    raw_postings: Annotated[list[RawPosting], merge_raw_postings]
    clean_postings: list[CleanPosting]
    cleaning_stats: CleaningStats | None
    batch_results: Annotated[list[PostingSkills], operator.add]
    failed_batches: Annotated[list[BatchFailure], operator.add]
    stats: MarketStats | None
    run_notes: Annotated[list[str], operator.add]
    brief: MarketBrief | None
    brief_markdown: str
    brief_json: str
