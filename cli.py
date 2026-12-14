"""CLI entrypoint for running the Talent Market Scout Agent interactively."""

import argparse
import json
from pathlib import Path
from typing import Any
import uuid

from langgraph.types import Command

from config import MAX_SEND_CONCURRENCY
from graph import build_graph


def initial_state(raw_input: str, auto_approve: bool = False) -> dict[str, Any]:
    """Create a fresh initial ScoutState payload."""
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


def save_run_outputs(result: dict[str, Any], out_dir: Path) -> None:
    """Write real brief outputs, Q&A log, and dropped-title inspection to disk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.md").write_text(result.get("brief_markdown", ""), encoding="utf-8")
    (out_dir / "brief.json").write_text(result.get("brief_json", "{}"), encoding="utf-8")

    qa_payload = [q.model_dump() for q in result.get("clarifying_qa", [])]
    (out_dir / "qa.json").write_text(json.dumps(qa_payload, indent=2), encoding="utf-8")

    c_stats = result.get("cleaning_stats")
    if c_stats is not None:
        dropped_payload = [d.model_dump() for d in c_stats.dropped_samples]
        (out_dir / "dropped_titles.json").write_text(
            json.dumps(dropped_payload, indent=2), encoding="utf-8"
        )

    notes = result.get("run_notes", [])
    clean_count = len(result.get("clean_postings", []))
    from config import SEND_BATCH_SIZE
    import math

    summary_payload = {
        "id_dupes_removed": c_stats.id_dupes_removed if c_stats else 0,
        "repost_dupes_removed": c_stats.repost_dupes_removed if c_stats else 0,
        "irrelevant_removed": c_stats.irrelevant_removed if c_stats else 0,
        "relevant_count": c_stats.relevant_count if c_stats else 0,
        "batches_ran": math.ceil(clean_count / SEND_BATCH_SIZE) if clean_count else 0,
        "batches_failed": len(result.get("failed_batches", [])),
        "template_fallback_used": any("template fallback used" in n for n in notes),
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )


def run_cli(raw_request: str, auto_approve: bool, save_dir: str | None = None) -> dict[str, Any]:
    graph = build_graph()
    config = {
        "configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"},
        "max_concurrency": MAX_SEND_CONCURRENCY,
    }
    result = graph.invoke(initial_state(raw_request, auto_approve=auto_approve), config=config)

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
            plan_dict = payload.get("plan", {})
            print("\nProposed Search Plan:")
            for k, v in plan_dict.items():
                print(f"  {k}: {v}")
            choice = input(
                "\nPress Enter to approve, or type 'edit' to modify location/max_days_old/target_count: "
            ).strip().lower()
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

    if save_dir:
        out_path = Path(save_dir)
        save_run_outputs(result, out_path)
        print(f"\nSaved outputs to {out_path}")

    print("\n" + result.get("brief_markdown", ""))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("--request", required=True, help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Skip the plan approval pause (useful for clear sample runs).",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory to write brief.md, brief.json, qa.json, and dropped_titles.json.",
    )
    args = parser.parse_args()
    run_cli(args.request, auto_approve=args.auto_approve, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
