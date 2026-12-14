"""Intake, clarity evaluation, and human-in-the-loop clarification nodes."""

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from llm import invoke_structured_with_fallback
from prompts import CLARITY_SYSTEM_PROMPT, INTAKE_SYSTEM_PROMPT
from schemas import ClarifyingQA, ClarityCheck, HiringRequest
from state import ScoutState


def _format_qa(qa_list: list[ClarifyingQA]) -> str:
    if not qa_list:
        return "None"
    lines = []
    for idx, item in enumerate(qa_list, start=1):
        qs = " | ".join(item.questions)
        lines.append(f"Turn {idx} Q: {qs}\nTurn {idx} A: {item.answer}")
    return "\n".join(lines)


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Parse raw request and any clarifying answers into a typed HiringRequest."""
    qa_text = _format_qa(state.get("clarifying_qa", []))
    messages = [
        SystemMessage(content=INTAKE_SYSTEM_PROMPT),
        HumanMessage(
            content=f"Raw request: {state['raw_input']}\n\nClarifying Q&A:\n{qa_text}"
        ),
    ]
    notes: list[str] = []
    try:
        parsed, fallback_note = invoke_structured_with_fallback(messages, HiringRequest)
        if fallback_note:
            notes.append(f"intake: {fallback_note}")
    except Exception as exc:  # noqa: BLE001 - keep graph alive with deterministic fallback
        parsed = HiringRequest(role=state["raw_input"].strip(), location="")
        notes.append(f"intake fallback used ({type(exc).__name__}); kept raw input.")

    return {"request": parsed, "run_notes": notes}


def check_clarity_node(state: ScoutState) -> dict[str, Any]:
    """Evaluate whether the parsed request is clear enough to plan a search."""
    req = state["request"]
    qa_text = _format_qa(state.get("clarifying_qa", []))
    messages = [
        SystemMessage(content=CLARITY_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Parsed HiringRequest: {req.model_dump_json() if req else state['raw_input']}\n"
                f"Original raw request: {state['raw_input']}\n"
                f"Clarifying Q&A:\n{qa_text}"
            )
        ),
    ]
    notes: list[str] = []
    try:
        check, fallback_note = invoke_structured_with_fallback(messages, ClarityCheck)
        if fallback_note:
            notes.append(f"check_clarity: {fallback_note}")
    except Exception as exc:  # noqa: BLE001
        check = ClarityCheck(
            is_clear=bool(req and req.role and req.location),
            reason="Fallback clarity check based on non-empty role and location.",
            questions=[],
        )
        notes.append(f"check_clarity fallback used ({type(exc).__name__}).")

    return {
        "is_clear": check.is_clear,
        "clarifying_questions": check.questions[:3],
        "run_notes": notes,
    }


def ask_user_node(state: ScoutState) -> dict[str, Any]:
    """Pure interrupt node: pause for clarifying answers without side effects."""
    questions = state.get("clarifying_questions") or [
        "Please clarify the target role specialty and specific city/location."
    ]
    answer = interrupt({"type": "clarify", "questions": questions})
    answer_text = str(answer).strip()
    return {
        "clarifying_qa": [ClarifyingQA(questions=questions, answer=answer_text)],
        "clarify_attempts": state.get("clarify_attempts", 0) + 1,
    }
