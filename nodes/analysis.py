"""Parallel batch skill extraction, stat computation, and verified brief generation."""

import math
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import (
    MIN_DISCLOSED_PAY_FOR_DIRECTIONAL,
    MIN_SKILL_RECOMMENDATION_COUNT,
    SEND_BATCH_SIZE,
)
from llm import invoke_structured_with_fallback
from prompts import ANALYSE_BATCH_SYSTEM_PROMPT, WRITE_BRIEF_SYSTEM_PROMPT
from schemas import (
    BatchFailure,
    BatchSkillExtractionOutput,
    BriefInsight,
    BriefProse,
    BriefRecommendations,
    CleanPosting,
    MarketBrief,
    MarketStats,
    PostingSkills,
)
from state import ScoutState
from stats import compute_market_stats, normalise_and_validate_skills


def _format_batch_prompt(postings: list[CleanPosting]) -> str:
    blocks = []
    for p in postings:
        blocks.append(
            f'<posting id="{p.id}">\n'
            f"Title: {p.title}\n"
            f"Snippet: {p.description}\n"
            f"</posting>"
        )
    return "\n\n".join(blocks)


def analyse_batch_node(batch_state: dict[str, Any]) -> dict[str, Any]:
    """Extract and text-validate skills for one Send batch; isolate batch failures."""
    batch_index: int = batch_state["batch_index"]
    postings: list[CleanPosting] = batch_state["postings"]

    messages = [
        SystemMessage(content=ANALYSE_BATCH_SYSTEM_PROMPT),
        HumanMessage(content=_format_batch_prompt(postings)),
    ]

    try:
        output, _ = invoke_structured_with_fallback(messages, BatchSkillExtractionOutput)
    except Exception as exc:  # noqa: BLE001 - isolate failed batch so graph continues
        return {
            "failed_batches": [
                BatchFailure(
                    batch_index=batch_index,
                    posting_count=len(postings),
                    error=f"{type(exc).__name__}: {exc}",
                )
            ]
        }

    raw_map = {item.posting_id: item.skills for item in output.postings}
    validated_results: list[PostingSkills] = []
    for posting in postings:
        raw_skills = raw_map.get(posting.id, [])
        combined_text = f"{posting.title}\n{posting.description}"
        valid = normalise_and_validate_skills(raw_skills, combined_text)
        validated_results.append(PostingSkills(posting_id=posting.id, skills=valid))

    return {"batch_results": validated_results}


def merge_analyses_node(state: ScoutState) -> dict[str, Any]:
    """Fan-in node after Send batches; records batch completion and any partial failures."""
    results_count = len(state.get("batch_results", []))
    clean_count = len(state.get("clean_postings", []))
    batches_ran = math.ceil(clean_count / SEND_BATCH_SIZE) if clean_count else 0
    failures = state.get("failed_batches", [])
    notes = [
        f"Analysed {results_count} postings across {batches_ran} Send batch(es) ({len(failures)} failed)."
    ]
    if failures:
        failed_total = sum(f.posting_count for f in failures)
        notes.append(
            f"Warning: {len(failures)} batch(es) ({failed_total} postings) failed skill extraction and were skipped."
        )
    return {"run_notes": notes}


def compute_stats_node(state: ScoutState) -> dict[str, Any]:
    """Compute all market metrics, confidence tags, and hiring outlook in Python."""
    plan = state["search_plan"]
    req = state.get("request")
    clean_postings = state.get("clean_postings", [])
    c_stats = state.get("cleaning_stats")

    fx_note = next((n for n in state.get("run_notes", []) if n.startswith("Converted ")), None)
    if c_stats is None:
        from schemas import CleaningStats

        c_stats = CleaningStats()

    stats = compute_market_stats(
        clean_postings=clean_postings,
        cleaning_stats=c_stats,
        batch_results=state.get("batch_results", []),
        failed_batches=state.get("failed_batches", []),
        plan=plan,
        adzuna_total_count=state.get("adzuna_total_count"),
        broadened_to_country_wide=state.get("broadened_to_country_wide", False),
        fx_note=fx_note,
    )

    if req and req.target_currency and stats.fx_note is None and req.target_currency.upper() != stats.currency:
        return {
            "stats": stats,
            "run_notes": [f"Requested currency '{req.target_currency}' unsupported for FX conversion; kept {stats.currency}."],
        }
    return {"stats": stats}


def _allowed_number_tokens(stats: MarketStats) -> set[str]:
    """Collect exact numeric literals present in MarketStats plus structural window constants."""
    allowed: set[str] = {"0", "1", "2", "3", "5", "7", "10", "30", "50", "500"}
    raw_numbers = re.findall(r"\d+(?:\.\d+)?", stats.model_dump_json())
    for num in raw_numbers:
        allowed.add(num)
        if "." in num:
            stripped = num.rstrip("0").rstrip(".")
            allowed.add(stripped)
            try:
                allowed.add(str(int(round(float(num)))))
            except ValueError:
                pass
    return allowed


_PLACEHOLDER_PATTERNS = [
    re.compile(r"\b[XN]\s+of\s+[XN]\b"),
    re.compile(r"\bat\s+least\s+[XN]\b"),
    re.compile(r"\bof\s+[XN]\s+postings\b"),
    re.compile(r"\{[a-zA-Z_]+\}"),
]


def _find_prose_violations(prose: BriefProse, allowed: set[str]) -> list[str]:
    combined = " ".join([prose.summary, prose.suggested_job_title, *prose.insight_findings])
    # Strip thousands/lakh separators before matching numeric literals.
    normalised = re.sub(r"(?<=\d),(?=\d)", "", combined)
    found = re.findall(r"\b\d+(?:\.\d+)?\b", normalised)
    violations = [f"ungrounded_number:{tok}" for tok in found if tok not in allowed]
    for pat in _PLACEHOLDER_PATTERNS:
        for match in pat.findall(combined):
            violations.append(f"placeholder:{match}")
    return violations


def _format_salary_band(stats: MarketStats) -> str:
    if stats.disclosed_pay_count < MIN_DISCLOSED_PAY_FOR_DIRECTIONAL or stats.p25_salary is None:
        return (
            f"Insufficient disclosed pay data ({stats.disclosed_pay_count} of "
            f"{stats.relevant_postings} postings disclose non-predicted pay)."
        )
    band = f"{stats.currency} {stats.p25_salary:,.0f} - {stats.p75_salary:,.0f} / year (median {stats.currency} {stats.median_salary:,.0f})"
    if stats.disclosed_pay_count < 10:
        band += f" [directional only: {stats.disclosed_pay_count} of {stats.relevant_postings} disclose pay]"
    return band


def _template_prose(stats: MarketStats, role: str) -> BriefProse:
    scope = stats.search_scope_location
    country_prefix = f"{scope} (broadened country-wide) " if stats.broadened_to_country_wide else f"{scope} "
    if stats.relevant_postings == 0:
        return BriefProse(
            summary=f"No relevant postings were found for {role} in {country_prefix}within the search window.",
            insight_findings=[
                f"{ins.topic}: {ins.metric_summary}." for ins in stats.insight_stats
            ],
            suggested_job_title=role,
        )

    adzuna_part = (
        f"Adzuna reports {stats.adzuna_total_count} matching ads overall; "
        if stats.adzuna_total_count is not None
        else ""
    )
    pay_part = _format_salary_band(stats)
    top_skill_str = (
        f"Top skill: {stats.top_skills[0].skill} (mentioned in at least {stats.top_skills[0].count} of {stats.relevant_postings} postings)."
        if stats.top_skills
        else "No validated skills met frequency thresholds."
    )
    summary = (
        f"{adzuna_part}{stats.relevant_postings} relevant postings were analysed for {role} in {scope}. "
        f"{pay_part} {top_skill_str}"
    )
    findings = [f"{ins.topic}: {ins.metric_summary}." for ins in stats.insight_stats]
    return BriefProse(
        summary=summary,
        insight_findings=findings,
        suggested_job_title=role,
    )


def _render_markdown(brief: MarketBrief, stats: MarketStats) -> str:
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        "## Summary",
        brief.summary,
        "",
        "## Demand",
    ]
    if stats.adzuna_total_count is not None:
        if stats.estimated_relevant_matches is not None and stats.raw_fetched_count > 0:
            est_part = (
                f" (estimated ~{stats.estimated_relevant_matches} relevant matches = "
                f"{stats.adzuna_total_count} × {stats.relevant_postings}/{stats.raw_fetched_count})"
            )
        else:
            est_part = ""
        lines.append(f"- **Matching ads reported by Adzuna:** {stats.adzuna_total_count}{est_part}")
    lines.extend(
        [
            f"- **Relevant postings analysed:** {stats.relevant_postings} (scope: {stats.search_scope_location}, window: {stats.max_days_old_used} days)",
            f"- **Recency:** {stats.recent_7d_count} posted in last 7 days ({stats.recent_7d_share_pct}% vs {stats.expected_even_7d_share_pct}% even baseline); {stats.recent_30d_count} in last 30 days",
        ]
    )
    if stats.top_employers:
        emp_str = ", ".join(f"{e.company} ({e.count})" for e in stats.top_employers)
        lines.append(f"- **Top hiring employers:** {emp_str}")
    else:
        lines.append("- **Top hiring employers:** Not specified in postings")

    lines.extend(["", "## Compensation"])
    if stats.broadened_to_country_wide:
        lines.append(f"- **Geographic scope:** Country-wide figures for {stats.search_scope_location} (broadened from original city).")
    lines.append(
        f"- **Pay disclosure:** {stats.disclosed_pay_count} of {stats.relevant_postings} disclose pay ({stats.disclosed_pay_share_pct}%), excluding {stats.predicted_salary_excluded} Adzuna-predicted and {stats.implausible_salary_dropped} implausible values."
    )
    if stats.disclosed_pay_count < MIN_DISCLOSED_PAY_FOR_DIRECTIONAL or stats.median_salary is None:
        lines.append("- **Salary band:** Insufficient disclosed pay data (fewer than 5 postings disclose non-predicted pay; no median or band estimated).")
    else:
        qual = " (directional only, Low confidence)" if stats.disclosed_pay_count < 10 else ""
        lines.append(
            f"- **Annual pay ({stats.currency}){qual}:** Median {stats.currency} {stats.median_salary:,.0f} | Middle 50% (P25–P75): {stats.currency} {stats.p25_salary:,.0f} – {stats.p75_salary:,.0f}"
        )
    if stats.fx_note:
        lines.append(f"- **FX conversion:** {stats.fx_note}")

    lines.extend(["", "## Skills"])
    if stats.descriptions_may_be_truncated:
        lines.append(
            "_Note: Adzuna search descriptions are 500-character snippets; counts represent lower bounds "
            "(true skill frequencies are likely higher) and skills confidence is capped at Medium._"
        )
    if stats.top_skills:
        for sk in stats.top_skills[:10]:
            prefix = "mentioned in at least " if stats.descriptions_may_be_truncated else ""
            lines.append(f"- **{sk.skill}:** {prefix}{sk.count} of {stats.relevant_postings} postings ({sk.share_pct}%)")
    else:
        lines.append("- No validated skills extracted.")

    lines.extend(["", "## Insights"])
    for ins in brief.insights:
        lines.append(f"- **[{ins.confidence}]** {ins.finding} _({ins.supporting_postings} supporting postings)_")

    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested job title:** {brief.recommendations.suggested_title}",
            f"- **Salary band:** {brief.recommendations.salary_band}",
            f"- **Top skills to lead JD with:** {', '.join(brief.recommendations.lead_skills) if brief.recommendations.lead_skills else 'No single skill met the minimum 3-posting threshold'}",
            "",
            "## Hiring Outlook",
            f"**{brief.outlook}** — {brief.outlook_reason}",
            "",
            "## Run Notes",
        ]
    )
    for note in brief.run_notes:
        lines.append(f"- {note}")

    lines.extend(["", "---", "Source: [The Adzuna API](https://developer.adzuna.com/)"])
    return "\n".join(lines)


def write_brief_node(state: ScoutState) -> dict[str, Any]:
    """Generate narrative via Pydantic structured output, verify all numbers, and render JSON + MD."""
    stats = state["stats"]
    req = state["request"]
    role = req.role if req else state["raw_input"]
    qa_list = state.get("clarifying_qa", [])
    notes = list(state.get("run_notes", []))

    header_notes: list[str] = []
    if qa_list:
        for item in qa_list:
            header_notes.append(f"Clarifying Q&A — Q: {' | '.join(item.questions)} -> A: {item.answer}")
    else:
        header_notes.append("Clarification: no clarification needed (request was clear).")

    if state.get("auto_approve", False):
        header_notes.append("Plan approval: auto-approved via --auto-approve flag.")

    has_assumptions = any("assumption" in n.lower() or "broadened" in n.lower() or "broadening" in n.lower() for n in notes)
    if not has_assumptions:
        header_notes.append(
            f"Assumptions: default {stats.max_days_old_used}-day window and local currency ({stats.currency})."
        )

    notes = header_notes + notes

    allowed_nums = _allowed_number_tokens(stats)
    base_messages = [
        SystemMessage(content=WRITE_BRIEF_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Role: {role}\n"
                f"Requested location: {req.location if req else ''}\n"
                f"MarketStats JSON:\n{stats.model_dump_json(indent=2)}\n\n"
                f"Run notes:\n" + "\n".join(f"- {n}" for n in notes)
            )
        ),
    ]

    prose: BriefProse | None = None
    extra_notes: list[str] = []

    try:
        candidate, fb_note = invoke_structured_with_fallback(base_messages, BriefProse)
        if fb_note:
            extra_notes.append(f"write_brief: {fb_note}")
        violations = _find_prose_violations(candidate, allowed_nums)
        if violations:
            retry_msgs = [
                *base_messages,
                HumanMessage(
                    content=(
                        f"Your draft violated validation ({sorted(set(violations))}). "
                        "Rewrite using ONLY real numbers from MarketStats and NO placeholder letters like X or N."
                    )
                ),
            ]
            candidate2, _ = invoke_structured_with_fallback(retry_msgs, BriefProse)
            violations2 = _find_prose_violations(candidate2, allowed_nums)
            if violations2:
                extra_notes.append(
                    f"write_brief template fallback used after {len(violations2)} validation violation(s) on retry."
                )
                prose = _template_prose(stats, role)
            else:
                extra_notes.append("Brief prose passed validation on retry (no template fallback).")
                prose = candidate2
        else:
            extra_notes.append("Brief prose passed validation (no template fallback).")
            prose = candidate
    except Exception as exc:  # noqa: BLE001
        extra_notes.append(f"write_brief template fallback used ({type(exc).__name__}).")
        prose = _template_prose(stats, role)

    if len(prose.insight_findings) != len(stats.insight_stats):
        prose = prose.model_copy(
            update={
                "insight_findings": [
                    f"{ins.topic}: {ins.metric_summary}." for ins in stats.insight_stats
                ]
            }
        )

    insights = [
        BriefInsight(
            finding=finding,
            confidence=ins.confidence,
            supporting_postings=ins.supporting_postings,
        )
        for finding, ins in zip(prose.insight_findings, stats.insight_stats)
    ]

    recommendations = BriefRecommendations(
        suggested_title=prose.suggested_job_title or role,
        salary_band=_format_salary_band(stats),
        lead_skills=[
            s.skill for s in stats.top_skills if s.count >= MIN_SKILL_RECOMMENDATION_COUNT
        ][:5],
    )

    all_notes = notes + extra_notes
    brief = MarketBrief(
        role=role,
        location=stats.search_scope_location,
        summary=prose.summary,
        demand={
            "adzuna_total_count": stats.adzuna_total_count,
            "relevant_postings": stats.relevant_postings,
            "recent_7d_count": stats.recent_7d_count,
            "recent_30d_count": stats.recent_30d_count,
            "top_employers": [e.model_dump() for e in stats.top_employers],
        },
        compensation={
            "currency": stats.currency,
            "disclosed_pay_count": stats.disclosed_pay_count,
            "relevant_postings": stats.relevant_postings,
            "disclosed_pay_share_pct": stats.disclosed_pay_share_pct,
            "p25_salary": stats.p25_salary,
            "median_salary": stats.median_salary,
            "p75_salary": stats.p75_salary,
            "predicted_salary_excluded": stats.predicted_salary_excluded,
            "implausible_salary_dropped": stats.implausible_salary_dropped,
            "broadened_to_country_wide": stats.broadened_to_country_wide,
            "fx_note": stats.fx_note,
        },
        skills=stats.top_skills,
        insights=insights,
        recommendations=recommendations,
        outlook=stats.outlook,
        outlook_reason=stats.outlook_reason,
        run_notes=all_notes,
    )

    brief_json = brief.model_dump_json(indent=2)
    brief_markdown = _render_markdown(brief, stats)
    return {
        "brief": brief,
        "brief_json": brief_json,
        "brief_markdown": brief_markdown,
        "run_notes": extra_notes,
    }
