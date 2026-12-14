"""LangGraph StateGraph wiring and conditional routing."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from config import (
    MAX_BROADEN_ATTEMPTS,
    MAX_CLARIFY_ATTEMPTS,
    MIN_RELEVANT_POSTINGS,
    SEND_BATCH_SIZE,
)
from nodes.analysis import (
    analyse_batch_node,
    compute_stats_node,
    merge_analyses_node,
    write_brief_node,
)
from nodes.fetching import clean_postings_node, fetch_postings_node
from nodes.intake import ask_user_node, check_clarity_node, intake_node
from nodes.planning import approve_plan_node, broaden_search_node, plan_search_node
from state import ScoutState

ALLOWED_SCHEMA_MODULES = [
    ("schemas", "HiringRequest"),
    ("schemas", "ClarifyingQA"),
    ("schemas", "SearchPlan"),
    ("schemas", "RawPosting"),
    ("schemas", "CleanPosting"),
    ("schemas", "CleaningStats"),
    ("schemas", "DroppedPostingSample"),
    ("schemas", "PostingSkills"),
    ("schemas", "BatchFailure"),
    ("schemas", "MarketStats"),
    ("schemas", "EmployerCount"),
    ("schemas", "SkillCount"),
    ("schemas", "InsightStat"),
    ("schemas", "MarketBrief"),
    ("schemas", "BriefInsight"),
    ("schemas", "BriefRecommendations"),
]


def default_checkpointer() -> MemorySaver:
    """Create a MemorySaver with explicit Pydantic schema allowlisting."""
    serde = JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_SCHEMA_MODULES)
    return MemorySaver(serde=serde)


def route_clarity(state: ScoutState) -> str:
    """Pause for clarification only when unclear and under the attempt cap."""
    if not state.get("is_clear", False) and state.get("clarify_attempts", 0) < MAX_CLARIFY_ATTEMPTS:
        return "ask_user"
    return "plan_search"


def route_after_plan(state: ScoutState) -> str:
    """Skip plan approval pause only when --auto-approve is enabled."""
    if state.get("auto_approve", False):
        return "fetch_postings"
    return "approve_plan"


def route_after_cleaning(state: ScoutState) -> str | list[Send]:
    """Broaden if too few relevant postings (max 2 retries), else fan out batches via Send."""
    clean = state.get("clean_postings", [])
    plan = state.get("search_plan")
    broaden_attempts = state.get("broaden_attempts", 0)

    if (
        len(clean) < MIN_RELEVANT_POSTINGS
        and broaden_attempts < MAX_BROADEN_ATTEMPTS
        and plan is not None
        and plan.country_supported
    ):
        return "broaden_search"

    if not clean:
        return "compute_stats"

    sends: list[Send] = []
    for batch_idx, start in enumerate(range(0, len(clean), SEND_BATCH_SIZE)):
        batch_slice = clean[start : start + SEND_BATCH_SIZE]
        sends.append(
            Send("analyse_batch", {"batch_index": batch_idx, "postings": batch_slice})
        )
    return sends


def build_graph(checkpointer=None):
    """Compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("check_clarity", check_clarity_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("clean_postings", clean_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyse_batch", analyse_batch_node)
    builder.add_node("merge_analyses", merge_analyses_node)
    builder.add_node("compute_stats", compute_stats_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_clarity,
        {"ask_user": "ask_user", "plan_search": "plan_search"},
    )
    # Clarifying answers loop back through intake to update HiringRequest first.
    builder.add_edge("ask_user", "intake")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_edge("fetch_postings", "clean_postings")
    builder.add_conditional_edges(
        "clean_postings",
        route_after_cleaning,
        ["broaden_search", "analyse_batch", "compute_stats"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "merge_analyses")
    builder.add_edge("merge_analyses", "compute_stats")
    builder.add_edge("compute_stats", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=checkpointer or default_checkpointer())


def get_mermaid_diagram() -> str:
    """Return Mermaid syntax generated directly from the compiled graph."""
    graph = build_graph()
    return graph.get_graph().draw_mermaid()
