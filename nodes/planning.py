"""Search planning, user plan approval interrupt, and search broadening nodes."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from pydantic import BaseModel, Field

from config import (
    BROADEN_MAX_DAYS_OLD,
    DEFAULT_MAX_DAYS_OLD,
    DEFAULT_TARGET_POSTINGS,
    MAX_CLARIFY_ATTEMPTS,
    MAX_TARGET_POSTINGS,
    SUPPORTED_COUNTRIES,
)
from llm import invoke_structured_with_fallback
from prompts import PLAN_SEARCH_SYSTEM_PROMPT
from schemas import SearchPlan
from state import ScoutState


class _TitleVariantsUpdate(BaseModel):
    additional_variants: list[str] = Field(default_factory=list, max_length=3)


def validate_plan_edits(base_plan: SearchPlan, decision: Any) -> tuple[SearchPlan, list[str]]:
    """Validate and clamp user-edited SearchPlan fields after approve_plan."""
    notes: list[str] = []
    if not isinstance(decision, dict):
        return base_plan, notes

    edits = decision.get("edits") if isinstance(decision.get("edits"), dict) else decision

    variants = edits.get("title_variants", base_plan.title_variants)
    if isinstance(variants, str):
        variants = [v.strip() for v in variants.split(",") if v.strip()]
    elif isinstance(variants, list):
        variants = [str(v).strip() for v in variants if str(v).strip()]
    else:
        variants = []

    if not variants:
        variants = base_plan.title_variants
        notes.append("Plan edit validation: kept original title_variants because edited list was empty.")

    country_raw = str(edits.get("country_code", base_plan.country_code)).strip().lower()
    if len(country_raw) != 2 or not country_raw.isalpha():
        notes.append(
            f"Plan edit validation: invalid country_code '{country_raw}', kept '{base_plan.country_code}'."
        )
        country_code = base_plan.country_code
    else:
        country_code = country_raw

    country_supported = country_code in SUPPORTED_COUNTRIES
    if not country_supported:
        notes.append(f"Country '{country_code}' is not supported by the Adzuna API.")

    location = str(edits.get("location", base_plan.location)).strip()

    try:
        max_days = int(edits.get("max_days_old", base_plan.max_days_old))
    except (TypeError, ValueError):
        max_days = base_plan.max_days_old
    clamped_days = max(1, min(max_days, 365))
    if clamped_days != max_days:
        notes.append(f"Plan edit validation: clamped max_days_old to {clamped_days}.")

    try:
        target = int(edits.get("target_count", base_plan.target_count))
    except (TypeError, ValueError):
        target = base_plan.target_count
    clamped_target = max(10, min(target, MAX_TARGET_POSTINGS))
    if clamped_target != target:
        notes.append(f"Plan edit validation: clamped target_count to {clamped_target}.")

    updated = SearchPlan(
        title_variants=variants[:5],
        location=location,
        country_code=country_code,
        country_supported=country_supported,
        max_days_old=clamped_days,
        target_count=clamped_target,
        broadening_level=base_plan.broadening_level,
    )
    if updated != base_plan:
        notes.append(f"User edited search plan: {updated.model_dump()}.")
    return updated, notes


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Draft a SearchPlan from HiringRequest and validate country support."""
    req = state["request"]
    notes: list[str] = []

    if not state.get("is_clear", True) and state.get("clarify_attempts", 0) >= MAX_CLARIFY_ATTEMPTS:
        notes.append(
            "Clarification cap reached (2 attempts); proceeding with best-effort assumptions "
            f"for role='{req.role}' and location='{req.location}'."
        )

    messages = [
        SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
        HumanMessage(content=f"HiringRequest: {req.model_dump_json()}"),
    ]

    try:
        plan, fallback_note = invoke_structured_with_fallback(messages, SearchPlan)
        if fallback_note:
            notes.append(f"plan_search: {fallback_note}")
    except Exception as exc:  # noqa: BLE001
        plan = SearchPlan(
            title_variants=[req.role.strip()],
            location=req.location.strip(),
            country_code="us",
            country_supported=True,
            max_days_old=DEFAULT_MAX_DAYS_OLD,
            target_count=DEFAULT_TARGET_POSTINGS,
            broadening_level=0,
        )
        notes.append(f"plan_search fallback used ({type(exc).__name__}).")

    # Apply target_count if pre-populated in an existing plan override, else clamp cleanly
    code = plan.country_code.strip().lower()
    supported = code in SUPPORTED_COUNTRIES
    plan = plan.model_copy(
        update={
            "country_code": code,
            "country_supported": supported,
            "location": plan.location.strip(),
            "max_days_old": max(1, min(plan.max_days_old, 365)),
            "target_count": max(10, min(plan.target_count, MAX_TARGET_POSTINGS)),
            "broadening_level": 0,
        }
    )
    if not supported:
        notes.append(
            f"Unsupported country '{code}' for Adzuna API. Supported codes: "
            f"{', '.join(sorted(SUPPORTED_COUNTRIES))}."
        )

    return {
        "search_plan": plan,
        "broadened_to_country_wide": plan.location == "",
        "run_notes": notes,
    }


def approve_plan_node(state: ScoutState) -> dict[str, Any]:
    """Pure interrupt node: pause for user to approve or edit SearchPlan."""
    plan = state["search_plan"]
    decision = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    validated_plan, edit_notes = validate_plan_edits(plan, decision)
    notes = ["Search plan approved by user."] + edit_notes
    return {
        "search_plan": validated_plan,
        "plan_approved": True,
        "broadened_to_country_wide": validated_plan.location == "",
        "run_notes": notes,
    }


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Widen SearchPlan in two deterministic steps without ever changing country_code."""
    plan = state["search_plan"]
    attempt = state.get("broaden_attempts", 0) + 1
    notes: list[str] = []

    if attempt == 1:
        new_days = max(plan.max_days_old, BROADEN_MAX_DAYS_OLD)
        existing_lower = {v.lower() for v in plan.title_variants}
        extra_variants: list[str] = []
        try:
            msgs = [
                SystemMessage(
                    content="Suggest 1 to 2 closely related job title synonyms for broadening a job search. Keep the same core specialty."
                ),
                HumanMessage(content=f"Current title variants: {plan.title_variants}"),
            ]
            parsed, _ = invoke_structured_with_fallback(msgs, _TitleVariantsUpdate)
            extra_variants = [v.strip() for v in parsed.additional_variants if v.strip()]
        except Exception:  # noqa: BLE001
            pass

        merged_variants = list(plan.title_variants)
        for v in extra_variants:
            if v.lower() not in existing_lower:
                merged_variants.append(v)
                existing_lower.add(v.lower())

        updated = plan.model_copy(
            update={
                "max_days_old": new_days,
                "title_variants": merged_variants[:5],
                "broadening_level": 1,
            }
        )
        notes.append(
            f"Broadening attempt 1: widened max_days_old {plan.max_days_old} -> {new_days} "
            f"and updated title_variants to {updated.title_variants} (country='{plan.country_code}' unchanged)."
        )
        return {
            "search_plan": updated,
            "broaden_attempts": attempt,
            "run_notes": notes,
        }

    # Attempt 2: widen location (city, region -> region, or city -> country-wide).
    new_location = ""
    if "," in plan.location:
        region_part = plan.location.split(",", 1)[1].strip()
        if region_part and len(region_part) > 2:
            new_location = region_part

    country_wide = new_location == ""
    updated = plan.model_copy(
        update={
            "location": new_location,
            "broadening_level": 2,
        }
    )
    scope_desc = "country-wide" if country_wide else f"'{new_location}'"
    notes.append(
        f"Broadening attempt 2: widened location '{plan.location}' -> {scope_desc} "
        f"(country='{plan.country_code}' unchanged)."
    )
    return {
        "search_plan": updated,
        "broaden_attempts": attempt,
        "broadened_to_country_wide": country_wide or state.get("broadened_to_country_wide", False),
        "run_notes": notes,
    }
