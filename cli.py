"""CLI entrypoint for running the Talent Market Scout Agent interactively."""

import argparse
import re
import statistics
import uuid
from typing import Any

from langgraph.types import Command

from config import MAX_SEND_CONCURRENCY
from graph import build_graph
from schemas import RawPosting, SearchPlan


def _initial_state(raw_input: str, auto_approve: bool) -> dict[str, Any]:
    return {
        "raw_input": raw_input,
        "auto_approve": auto_approve,
        "request": None,
        "is_clear": False,
        "clarifying_questions": [],
        "clarifying_qa": [],
        "clarify_attempts": 0,
        "search_plan": None,
        "plan_approved": auto_approve,
        "broaden_attempts": 0,
        "broadened_to_country_wide": False,
        "adzuna_total_count": None,
        "raw_postings": [],
        "clean_postings": [],
        "cleaning_stats": None,
        "batch_results": [],
        "failed_batches": [],
        "stats": None,
        "run_notes": [],
        "brief": None,
        "brief_markdown": "",
        "brief_json": "",
    }


def _preview_relevance_filter(postings: list[RawPosting], plan: SearchPlan) -> list[RawPosting]:
    """Read-only preview of the proposed relevance filter to inspect dropped raw titles."""
    stopwords = {"the", "and", "for", "of", "in", "to", "a", "an", "with", "on", "at"}
    modifiers = {"senior", "junior", "sr", "jr", "lead", "principal", "staff", "intern", "remote", "hybrid", "ii", "iii"}

    def norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    variants = [norm(v) for v in plan.title_variants if norm(v)]
    variant_tokens = [
        [t for t in v.split() if t not in stopwords and t not in modifiers]
        for v in variants
    ]
    anchor_pool = {t for tokens in variant_tokens for t in tokens}

    dropped: list[RawPosting] = []
    for p in postings:
        title_n = norm(p.title)
        desc_n = norm(p.description)
        title_words = set(title_n.split())

        rule_a = any(v in title_n for v in variants) or any(
            tokens and all(t in title_words for t in tokens) for tokens in variant_tokens
        )
        rule_b = bool(title_words & anchor_pool) and any(v in desc_n for v in variants)
        if not (rule_a or rule_b):
            dropped.append(p)
    return dropped


def _print_fetch_inspection(state: dict[str, Any]) -> None:
    postings: list[RawPosting] = state.get("raw_postings", [])
    plan: SearchPlan | None = state.get("search_plan")
    lengths = [len(p.description) for p in postings]
    truncated = sum(1 for p in postings if p.description.endswith("...") or p.description.endswith("…"))
    non_pred = [
        p
        for p in postings
        if not p.salary_is_predicted and (p.salary_min is not None or p.salary_max is not None)
    ]

    print("\n=== Fetch Inspection ===")
    print(f"Adzuna total count reported: {state.get('adzuna_total_count')}")
    print(f"Postings fetched: {len(postings)}")
    if lengths:
        print(
            f"Description lengths (chars): min={min(lengths)}, "
            f"median={int(statistics.median(lengths))}, max={max(lengths)}, "
            f"cut_off={truncated}"
        )
    print(f"Non-predicted salary postings: {len(non_pred)}")
    for p in non_pred[:3]:
        print(f"  - [SALARY] {p.title!r}: min={p.salary_min}, max={p.salary_max}, contract_time={p.contract_time}")

    print("Sample 10 raw titles:")
    for p in postings[:10]:
        print(f"  - {p.title!r} ({p.company})")

    if plan and postings:
        dropped = _preview_relevance_filter(postings, plan)
        print(f"Proposed relevance filter would drop: {len(dropped)} of {len(postings)}")
        for item in dropped[:5]:
            print(f"  - [DROPPED] {item.title!r} (company={item.company!r})")


def run_cli(raw_request: str, auto_approve: bool) -> dict[str, Any]:
    graph = build_graph()
    config = {
        "configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"},
        "max_concurrency": MAX_SEND_CONCURRENCY,
    }
    result = graph.invoke(_initial_state(raw_request, auto_approve), config=config)

    while True:
        snapshot = graph.get_state(config)
        interrupts = snapshot.interrupts if hasattr(snapshot, "interrupts") else ()
        if not interrupts:
            break

        payload = interrupts[0].value
        if payload.get("type") == "clarify":
            print("\nClarifying questions:")
            for i, q in enumerate(payload.get("questions", []), start=1):
                print(f"  {i}. {q}")
            ans = input("\nYour answer: ").strip()
            result = graph.invoke(Command(resume=ans), config=config)
        elif payload.get("type") == "approve_plan":
            req = snapshot.values.get("request")
            if req is not None:
                print(f"\nUpdated HiringRequest: {req.model_dump()}")
            plan_dict = payload.get("plan", {})
            print("\nProposed Search Plan:")
            for k, v in plan_dict.items():
                print(f"  {k}: {v}")
            choice = input("\nPress Enter to approve, or type 'edit' to modify location/max_days_old/target_count: ").strip().lower()
            if choice == "edit":
                loc = input(f"  location [{plan_dict.get('location')}]: ").strip()
                days = input(f"  max_days_old [{plan_dict.get('max_days_old')}]: ").strip()
                cnt = input(f"  target_count [{plan_dict.get('target_count')}]: ").strip()
                edits: dict[str, Any] = {}
                if loc:
                    edits["location"] = loc
                if days:
                    edits["max_days_old"] = days
                if cnt:
                    edits["target_count"] = cnt
                result = graph.invoke(Command(resume={"approved": True, "edits": edits}), config=config)
            else:
                result = graph.invoke(Command(resume={"approved": True}), config=config)
        else:
            break

    final_plan = result.get("search_plan")
    if final_plan is not None:
        print(f"\nApplied SearchPlan: {final_plan.model_dump()}")
    print("\n=== Run Notes ===")
    for note in result.get("run_notes", []):
        print(f"- {note}")
    _print_fetch_inspection(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--request", required=True, help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the plan approval pause (useful for clear sample runs).",
    )
    args = parser.parse_args()
    run_cli(args.request, auto_approve=args.auto_approve)


if __name__ == "__main__":
    main()
