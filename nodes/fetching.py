"""Fetching node: binds @tool search_jobs to the LLM and enforces approved geo constraints."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import MAX_TARGET_POSTINGS
from llm import get_chat_model
from prompts import FETCH_TOOL_SYSTEM_PROMPT
from schemas import RawPosting
from state import ScoutState
from stats import clean_and_normalise_postings
from tools.adzuna import search_jobs


def fetch_postings_node(state: ScoutState) -> dict[str, Any]:
    """Use LLM tool-calling to fetch Adzuna postings while enforcing approved country/location."""
    plan = state["search_plan"]
    if not plan.country_supported:
        return {
            "raw_postings": [],
            "adzuna_total_count": None,
            "run_notes": [
                f"Skipped fetch: country '{plan.country_code}' is not supported by Adzuna."
            ],
        }

    notes: list[str] = []
    llm_with_tools = get_chat_model().bind_tools([search_jobs])
    user_msg = (
        f"Approved SearchPlan:\n"
        f"- title_variants: {plan.title_variants}\n"
        f"- location (where): {plan.location!r}\n"
        f"- country_code: {plan.country_code!r}\n"
        f"- max_days_old: {plan.max_days_old}\n"
        f"- target_count: {plan.target_count}\n"
        f"Call `search_jobs` once with appropriate `what` / `what_or` arguments."
    )

    chosen_args: dict[str, Any] = {}
    try:
        ai_msg = llm_with_tools.invoke(
            [SystemMessage(content=FETCH_TOOL_SYSTEM_PROMPT), HumanMessage(content=user_msg)]
        )
        for tc in getattr(ai_msg, "tool_calls", []) or []:
            if tc.get("name") == "search_jobs" and isinstance(tc.get("args"), dict):
                chosen_args = dict(tc["args"])
                break
    except Exception as exc:  # noqa: BLE001
        notes.append(f"Tool-call selection error ({type(exc).__name__}); using plan defaults.")

    if not chosen_args:
        notes.append("Model did not emit a search_jobs tool call; used SearchPlan defaults.")
        chosen_args = {
            "what": plan.title_variants[0],
            "what_or": " ".join(plan.title_variants[1:]) if len(plan.title_variants) > 1 else "",
            "max_days_old": plan.max_days_old,
            "target_count": plan.target_count,
        }

    # Enforce approved country and location so the model can never alter them.
    model_country = str(chosen_args.get("country", "")).strip().lower()
    model_where = str(chosen_args.get("where", "")).strip()
    if model_country and model_country != plan.country_code:
        notes.append(
            f"Overrode model tool country '{model_country}' -> approved '{plan.country_code}'."
        )
    if model_where and model_where.lower() != plan.location.lower():
        notes.append(
            f"Overrode model tool location '{model_where}' -> approved '{plan.location}'."
        )

    enforced_args = {
        "what": str(chosen_args.get("what") or plan.title_variants[0]).strip(),
        "what_or": str(chosen_args.get("what_or") or "").strip(),
        "country": plan.country_code,
        "where": plan.location,
        "max_days_old": max(1, min(int(chosen_args.get("max_days_old", plan.max_days_old)), 365)),
        "target_count": max(10, min(int(chosen_args.get("target_count", plan.target_count)), MAX_TARGET_POSTINGS)),
    }

    result = search_jobs.invoke(enforced_args)
    if result.get("error"):
        notes.append(f"Adzuna fetch warning: {result['error']}")

    raw_items = [RawPosting(**p) for p in result.get("postings", [])]
    total_count = result.get("adzuna_total_count")
    notes.append(
        f"Fetched {len(raw_items)} postings (Adzuna total_count={total_count}, "
        f"pages={result.get('pages_fetched')}, cache_hits={result.get('cache_hits')}, "
        f"what='{enforced_args['what']}', where='{enforced_args['where']}')."
    )

    update: dict[str, Any] = {"raw_postings": raw_items, "run_notes": notes}
    if total_count is not None:
        update["adzuna_total_count"] = total_count
    return update


def clean_postings_node(state: ScoutState) -> dict[str, Any]:
    """Deduplicate, relevance-filter, and salary-normalise raw postings in Python."""
    plan = state["search_plan"]
    req = state.get("request")
    target_currency = req.target_currency if req else None

    cleaned, c_stats, fx_note = clean_and_normalise_postings(
        raw_postings=state.get("raw_postings", []),
        plan=plan,
        target_currency=target_currency,
    )
    notes = [
        f"Cleaned postings: {c_stats.raw_count} raw -> {c_stats.relevant_count} relevant "
        f"(id_dupes={c_stats.id_dupes_removed}, repost_dupes={c_stats.repost_dupes_removed}, "
        f"irrelevant={c_stats.irrelevant_removed}, predicted_pay_excluded={c_stats.predicted_salary_excluded}, "
        f"implausible_pay_dropped={c_stats.implausible_salary_dropped})."
    ]
    if fx_note:
        notes.append(fx_note)

    return {
        "clean_postings": cleaned,
        "cleaning_stats": c_stats,
        "run_notes": notes,
    }
