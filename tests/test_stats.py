"""Offline unit tests for cleaning, salary normalisation, percentiles, skills, confidence, and outlook."""

from datetime import datetime, timezone
import json
from pathlib import Path

from config import MIN_SKILL_RECOMMENDATION_COUNT
from nodes.analysis import (
    _find_prose_violations,
    _render_markdown,
    write_brief_node,
)
from schemas import (
    BriefProse,
    CleanPosting,
    CleaningStats,
    HiringRequest,
    PostingSkills,
    RawPosting,
    SearchPlan,
)
from stats import (
    assign_confidence_tags,
    clean_and_normalise_postings,
    compute_hiring_outlook,
    compute_market_stats,
    compute_percentile,
    dedupe_postings,
    normalise_and_validate_skills,
    normalise_salary,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "adzuna_sample.json"


def _load_fixture_postings() -> list[RawPosting]:
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return [RawPosting(**row) for row in data]


def test_dedupe_id_and_repost():
    raw = _load_fixture_postings()
    unique, id_dupes, repost_dupes = dedupe_postings(raw)
    assert id_dupes == 1
    assert repost_dupes == 1
    assert [p.id for p in unique] == ["101", "103", "104"]


def test_relevance_filter_and_monthly_salary_normalisation():
    raw = _load_fixture_postings()
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="in",
        max_days_old=30,
        target_count=250,
    )
    ref_now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    cleaned, c_stats, _ = clean_and_normalise_postings(raw, plan, now=ref_now)
    assert c_stats.irrelevant_removed == 1
    assert c_stats.dropped_samples[0].title == "Structural Engineer"
    assert c_stats.relevant_count == 2
    assert c_stats.descriptions_truncated_count == 2
    # Posting 103 has 80k-100k monthly INR -> normalised x12 to 960k-1.2M annual (mid 1.08M)
    p103 = next(p for p in cleaned if p.id == "103")
    assert p103.salary_period_inferred == "monthly"
    assert p103.annual_salary_mid == 1_080_000.0


def test_salary_predicted_flags_and_hourly_implausible_and_fx():
    for flag in (True, 1, "1", "true"):
        p = RawPosting(id="x", title="Data Analyst", salary_min=100000, salary_max=120000, salary_is_predicted=flag)
        _, _, mid, status, _, _ = normalise_salary(p, "us")
        assert status == "predicted" and mid is None

    hourly_us = RawPosting(id="h1", title="Data Analyst", salary_min=50, salary_max=60, salary_is_predicted=False)
    smin, smax, mid, status, curr, _ = normalise_salary(hourly_us, "us")
    assert status == "hourly" and curr == "USD"
    assert smin == 50 * 2080 and smax == 60 * 2080 and mid == 55 * 2080

    implausible = RawPosting(id="bad", title="Data Analyst", salary_min=2, salary_max=3, salary_is_predicted=False)
    _, _, mid_bad, status_bad, _, _ = normalise_salary(implausible, "us")
    assert status_bad == "implausible" and mid_bad is None

    fx_posting = RawPosting(id="fx", title="Data Analyst", salary_min=100_000, salary_max=100_000, salary_is_predicted=False)
    _, _, mid_gbp, _, out_curr, fx_note = normalise_salary(fx_posting, "us", target_currency="GBP")
    assert out_curr == "GBP" and mid_gbp == 79_000.0 and fx_note is not None


def test_percentiles():
    vals = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert compute_percentile(vals, 25.0) == 20.0
    assert compute_percentile(vals, 50.0) == 30.0
    assert compute_percentile(vals, 75.0) == 40.0


def test_skill_merging_and_text_validation():
    text = "Experience with Postgres, JS, ReactJS, and C/C++ required for SDET role."
    extracted = ["postgres", "PostgreSQL", "JS", "JavaScript", "ReactJS", "C++", "C/C++", "SDET", "Data Analyst", "Kubernetes"]
    validated = normalise_and_validate_skills(extracted, text)
    # C/C++ merges into C++ (counted once), SDET/title dropped, Kubernetes hallucinated -> dropped
    assert validated == ["PostgreSQL", "JavaScript", "React", "C++"]


def test_pay_confidence_uses_disclosed_count_and_under_5_suppresses_band():
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    clean = [
        CleanPosting(
            id=str(i),
            title="Data Analyst",
            company=f"Co{i}",
            location="Bangalore",
            description="SQL",
            days_old=2,
            annual_salary_mid=1_000_000.0 if i < 4 else None,
            currency="INR",
        )
        for i in range(35)
    ]
    c_stats = CleaningStats(raw_count=35, relevant_count=35, descriptions_truncated_count=35)
    batch_res = [PostingSkills(posting_id=str(i), skills=["SQL"] if i < 10 else []) for i in range(35)]
    stats = compute_market_stats(clean, c_stats, batch_res, [], plan, 35, False)
    assert stats.disclosed_pay_count == 4
    assert stats.median_salary is None  # < 5 disclosed salaries -> no median/band
    comp_ins = next(ins for ins in stats.insight_stats if ins.topic == "Compensation")
    demand_ins = next(ins for ins in stats.insight_stats if ins.topic == "Demand")
    skills_ins = next(ins for ins in stats.insight_stats if ins.topic == "Skills")
    assert demand_ins.confidence == "High"
    assert comp_ins.confidence == "Low"  # based on 4 disclosed, not 35 total
    assert skills_ins.confidence == "Medium"  # 10/35 = 28.6% (>=20%), capped at Medium due to snippets

    # Top skill < 20% share -> skills confidence must be Low even with >= 30 postings
    low_share_res = [PostingSkills(posting_id=str(i), skills=["SQL"] if i < 5 else []) for i in range(35)]
    low_stats = compute_market_stats(clean, c_stats, low_share_res, [], plan, 35, False)
    low_skills_ins = next(ins for ins in low_stats.insight_stats if ins.topic == "Skills")
    assert low_skills_ins.confidence == "Low"


def test_directional_pay_for_5_to_9_disclosed():
    tags = assign_confidence_tags(
        relevant_count=40,
        estimated_relevant_matches=40,
        recent_7d_count=10,
        recent_7d_share_pct=25.0,
        disclosed_pay_count=6,
        disclosed_pay_share_pct=15.0,
        analysed_count=40,
        top3_employer_share_pct=20.0,
        p25_salary=100_000.0,
        median_salary=120_000.0,
        p75_salary=140_000.0,
        currency="USD",
        top_skills=[],
        descriptions_truncated=True,
        has_failed_batches=False,
    )
    comp = next(t for t in tags if t.topic == "Compensation")
    assert comp.confidence == "Low" and comp.supporting_postings == 6


def test_outlook_uses_estimated_relevant_matches_and_thin_guard():
    # Requirement 1: Adzuna total=500, raw_count=100, relevant=25 -> est_relevant=125 (< 200), so no volume point!
    plan = SearchPlan(title_variants=["Data Analyst"], location="Austin", country_code="us", max_days_old=30)
    clean = [
        CleanPosting(
            id=str(i),
            title="Data Analyst",
            company=f"Co{i % 2}",  # top3 concentration 100% (>= 45%), so no employer point
            location="Austin",
            description="SQL",
            days_old=20,  # 0% in 7d, so no velocity point
            currency="USD",
        )
        for i in range(25)
    ]
    c_stats = CleaningStats(raw_count=100, relevant_count=25)
    stats = compute_market_stats(clean, c_stats, [], [], plan, adzuna_total_count=500, broadened_to_country_wide=False)
    assert stats.estimated_relevant_matches == 125
    assert stats.outlook == "Favourable"  # 0/3 because volume used est. 125 (< 200), not raw 500!

    # Thin guard: < 10 relevant postings must return Competitive, never Favourable
    label, reason = compute_hiring_outlook(
        relevant_count=6,
        adzuna_total_count=6,
        raw_fetched_count=6,
        estimated_relevant_matches=6,
        recent_7d_share_pct=0.0,
        max_days_old=30,
        top3_employer_share_pct=100.0,
        scope_label="Smalltown",
    )
    assert label == "Competitive"
    assert "too thin" in reason.lower()


def test_recommendations_require_min_3_postings_and_no_x_of_n_placeholders(monkeypatch):
    # Requirement 4 & 5: skill < 3 excluded from recommendations, and no literal X of N in rendered MD or prose
    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    clean = [
        CleanPosting(id=str(i), title="Data Analyst", company=f"Co{i}", location="Bangalore", description="SQL", days_old=3, currency="INR")
        for i in range(10)
    ]
    c_stats = CleaningStats(raw_count=10, relevant_count=10, descriptions_truncated_count=10)
    batch_res = [
        PostingSkills(posting_id=str(i), skills=["SQL"] if i < 4 else (["Python"] if i < 6 else []))
        for i in range(10)
    ]
    stats = compute_market_stats(clean, c_stats, batch_res, [], plan, 10, False)

    # Mock LLM prose returning a literal "X of N" on first call, then clean prose on retry
    calls = {"n": 0}

    def fake_invoke(messages, schema_cls):
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                BriefProse(
                    summary="10 relevant postings analysed; skill counts mean X of N postings.",
                    insight_findings=["10 active postings.", "0 of 10 disclose pay.", "SQL led at 4/10."],
                    suggested_job_title="Data Analyst",
                ),
                None,
            )
        return (
            BriefProse(
                summary="10 relevant postings analysed for Data Analyst in Bangalore, with SQL in 4 of 10 postings.",
                insight_findings=["10 active postings.", "0 of 10 disclose pay.", "SQL led at 4 of 10."],
                suggested_job_title="Data Analyst",
            ),
            None,
        )

    monkeypatch.setattr("nodes.analysis.invoke_structured_with_fallback", fake_invoke)

    out = write_brief_node(
        {
            "raw_input": "Data Analyst, Bangalore",
            "auto_approve": True,
            "request": HiringRequest(role="Data Analyst", location="Bangalore"),
            "clarifying_qa": [],
            "stats": stats,
            "run_notes": [],
        }
    )
    assert calls["n"] == 2  # rejected literal "X of N" and retried
    brief = out["brief"]
    assert MIN_SKILL_RECOMMENDATION_COUNT == 3
    assert brief.recommendations.lead_skills == ["SQL"]  # Python had count=2 (<3), excluded!
    assert "X of N" not in out["brief_markdown"]
    assert "of N postings" not in out["brief_markdown"]
    assert "no clarification needed" in out["brief_markdown"].lower()
    assert "auto-approved" in out["brief_markdown"].lower()

    bad = BriefProse(summary="at least X of N postings", insight_findings=[], suggested_job_title="Analyst")
    assert any("placeholder" in v for v in _find_prose_violations(bad, {"10"}))
