"""Offline graph routing, interrupt/resume, broadening cap, and batch failure survival tests."""

from types import SimpleNamespace

from langgraph.types import Command, Send

from config import MAX_BROADEN_ATTEMPTS, MAX_CLARIFY_ATTEMPTS
from graph import build_graph, route_after_cleaning, route_after_plan, route_clarity
from nodes.analysis import write_brief_node
from nodes.fetching import fetch_postings_node
from nodes.planning import broaden_search_node, validate_plan_edits
from schemas import (
    BatchSkillExtractionOutput,
    BriefProse,
    ClarityCheck,
    CleanPosting,
    CleaningStats,
    HiringRequest,
    MarketStats,
    PostingSkillExtraction,
    SearchPlan,
)


def _base_state(**overrides):
    state = {
        "raw_input": "Engineer, Texas",
        "auto_approve": False,
        "request": None,
        "is_clear": False,
        "clarifying_questions": [],
        "clarifying_qa": [],
        "clarify_attempts": 0,
        "search_plan": None,
        "plan_approved": False,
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
    state.update(overrides)
    return state


def test_route_decisions_and_caps():
    assert route_clarity(_base_state(is_clear=False, clarify_attempts=0)) == "ask_user"
    assert route_clarity(_base_state(is_clear=False, clarify_attempts=MAX_CLARIFY_ATTEMPTS)) == "plan_search"
    assert route_clarity(_base_state(is_clear=True, clarify_attempts=0)) == "plan_search"

    assert route_after_plan(_base_state(auto_approve=True)) == "fetch_postings"
    assert route_after_plan(_base_state(auto_approve=False)) == "approve_plan"

    plan = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    few_clean = [
        CleanPosting(id=str(i), title="Data Analyst", company="Co", location="Bangalore", description="SQL", currency="INR")
        for i in range(5)
    ]
    assert route_after_cleaning(_base_state(clean_postings=few_clean, search_plan=plan, broaden_attempts=0)) == "broaden_search"
    assert route_after_cleaning(_base_state(clean_postings=few_clean, search_plan=plan, broaden_attempts=MAX_BROADEN_ATTEMPTS)) != "broaden_search"
    assert route_after_cleaning(_base_state(clean_postings=[], search_plan=plan, broaden_attempts=2)) == "compute_stats"

    # >200 postings fan out via Send batches of 25
    many = [
        CleanPosting(id=str(i), title="Data Analyst", company="Co", location="Bangalore", description="SQL", currency="INR")
        for i in range(205)
    ]
    sends = route_after_cleaning(_base_state(clean_postings=many, search_plan=plan, broaden_attempts=0))
    assert isinstance(sends, list) and len(sends) == 9
    assert all(isinstance(s, Send) and s.node == "analyse_batch" for s in sends)


def test_validate_plan_edits_and_country_location_lock(monkeypatch):
    base = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in")
    edited, notes = validate_plan_edits(
        base, {"edits": {"title_variants": "", "country_code": "123", "target_count": 999, "max_days_old": 0}}
    )
    assert edited.title_variants == ["Data Analyst"]
    assert edited.country_code == "in"
    assert edited.target_count == 250
    assert edited.max_days_old == 1
    assert notes

    # Model tries to change country='gb' and where='London'; code must enforce 'in' and 'Bangalore'
    captured = {}

    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"what": "Data Analyst", "country": "gb", "where": "London", "max_days_old": 30, "target_count": 50},
                    }
                ]
            )

    class FakeSearchTool:
        def invoke(self, args):
            captured.update(args)
            return {"adzuna_total_count": 0, "fetched_count": 0, "pages_fetched": 0, "cache_hits": 0, "postings": [], "error": None}

    monkeypatch.setattr("nodes.fetching.get_chat_model", lambda: FakeToolLLM())
    monkeypatch.setattr("nodes.fetching.search_jobs", FakeSearchTool())

    out = fetch_postings_node(_base_state(search_plan=base))
    assert captured["country"] == "in"
    assert captured["where"] == "Bangalore"
    assert any("Overrode model tool country" in n for n in out["run_notes"])
    assert any("Overrode model tool location" in n for n in out["run_notes"])


def test_broaden_search_never_changes_country(monkeypatch):
    monkeypatch.setattr(
        "nodes.planning.invoke_structured_with_fallback",
        lambda msgs, cls: (SimpleNamespace(additional_variants=["BI Analyst"]), None),
    )
    plan0 = SearchPlan(title_variants=["Data Analyst"], location="Austin, Texas", country_code="us", max_days_old=30)

    step1 = broaden_search_node(_base_state(search_plan=plan0, broaden_attempts=0))
    plan1 = step1["search_plan"]
    assert step1["broaden_attempts"] == 1
    assert plan1.max_days_old == 90
    assert "BI Analyst" in plan1.title_variants
    assert plan1.country_code == "us" and plan1.location == "Austin, Texas"

    step2 = broaden_search_node(_base_state(search_plan=plan1, broaden_attempts=1))
    plan2 = step2["search_plan"]
    assert step2["broaden_attempts"] == 2
    assert plan2.location == "Texas"
    assert plan2.country_code == "us"

    # Single-city location widens to country-wide
    bangalore = SearchPlan(title_variants=["Data Analyst"], location="Bangalore", country_code="in", max_days_old=90)
    step2_in = broaden_search_node(_base_state(search_plan=bangalore, broaden_attempts=1))
    assert step2_in["search_plan"].location == ""
    assert step2_in["broadened_to_country_wide"] is True
    assert step2_in["search_plan"].country_code == "in"


def test_graph_interrupt_resume_and_batch_failure_survival(monkeypatch):
    """End-to-end offline graph check: clarify -> intake -> plan -> approve -> >30 postings -> 1 failed batch survives."""
    def fake_structured(messages, schema_cls):
        name = schema_cls.__name__
        if name == "HiringRequest":
            text = messages[-1].content
            if "Software Engineer" in text:
                return HiringRequest(role="Software Engineer", location="Austin, TX"), None
            return HiringRequest(role="Engineer", location="Texas"), None
        if name == "ClarityCheck":
            text = messages[-1].content
            if "Software Engineer" in text:
                return ClarityCheck(is_clear=True, reason="Clear", questions=[]), None
            return ClarityCheck(is_clear=False, reason="Ambiguous", questions=["Which specialty?", "Which city?"]), None
        if name == "SearchPlan":
            return SearchPlan(title_variants=["Software Engineer"], location="Austin, TX", country_code="us", target_count=50), None
        if name == "BatchSkillExtractionOutput":
            content = messages[-1].content
            if 'id="0"' in content:
                raise RuntimeError("Simulated batch failure")
            ids = [line.split('"')[1] for line in content.splitlines() if line.startswith("<posting id=")]
            return (
                BatchSkillExtractionOutput(
                    postings=[PostingSkillExtraction(posting_id=pid, skills=["Python"]) for pid in ids]
                ),
                None,
            )
        if name == "BriefProse":
            return (
                BriefProse(
                    summary="35 relevant postings analysed in Austin, TX with Python appearing in 10 postings.",
                    insight_findings=["35 active postings.", "0 of 35 disclose pay.", "Python led."],
                    suggested_job_title="Software Engineer",
                ),
                None,
            )
        raise AssertionError(f"Unexpected schema {name}")

    fake_postings = [
        {
            "id": str(i),
            "title": "Software Engineer",
            "company": f"Co{i}",
            "location": "Austin, TX",
            "description": "Python and SQL backend development...",
            "created": "2026-12-12T10:00:00Z",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
        }
        for i in range(35)
    ]

    class FakeToolLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, msgs):
            return SimpleNamespace(
                tool_calls=[
                    {"name": "search_jobs", "args": {"what": "Software Engineer", "country": "us", "where": "Austin, TX"}}
                ]
            )

    class FakeSearchTool:
        def invoke(self, args):
            return {
                "adzuna_total_count": 35,
                "fetched_count": 35,
                "pages_fetched": 1,
                "cache_hits": 0,
                "postings": fake_postings,
                "error": None,
            }

    monkeypatch.setattr("nodes.intake.invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr("nodes.planning.invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr("nodes.analysis.invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr("nodes.fetching.get_chat_model", lambda: FakeToolLLM())
    monkeypatch.setattr("nodes.fetching.search_jobs", FakeSearchTool())

    graph = build_graph()
    cfg = {"configurable": {"thread_id": "test-thread-1"}, "max_concurrency": 3}

    graph.invoke(_base_state(raw_input="Engineer, Texas"), config=cfg)
    assert graph.get_state(cfg).interrupts[0].value["type"] == "clarify"

    graph.invoke(Command(resume="Software Engineer in Austin, TX"), config=cfg)
    assert graph.get_state(cfg).interrupts[0].value["type"] == "approve_plan"

    final_state = graph.invoke(Command(resume={"approved": True}), config=cfg)
    assert final_state["clarify_attempts"] == 1
    assert len(final_state["failed_batches"]) == 1
    assert len(final_state["batch_results"]) == 10  # 35 total - 25 in failed batch 0 = 10 surviving
    assert final_state["brief"] is not None
    assert "failed skill extraction" in final_state["brief_markdown"]


def test_write_brief_template_fallback_on_repeated_ungrounded_numbers(monkeypatch):
    stats = MarketStats(
        adzuna_total_count=50,
        estimated_relevant_matches=25,
        relevant_postings=25,
        search_scope_location="Austin, TX",
        max_days_old_used=30,
        recent_7d_count=5,
        recent_30d_count=25,
        recent_7d_share_pct=20.0,
        expected_even_7d_share_pct=23.3,
        currency="USD",
        outlook="Competitive",
        outlook_reason="Score 1/3 for Austin, TX.",
    )
    monkeypatch.setattr(
        "nodes.analysis.invoke_structured_with_fallback",
        lambda msgs, cls: (
            BriefProse(
                summary="Average pay is 999999 dollars across 888 postings.",
                insight_findings=[],
                suggested_job_title="Engineer",
            ),
            None,
        ),
    )
    out = write_brief_node(
        {
            "raw_input": "Engineer, Austin",
            "auto_approve": False,
            "request": HiringRequest(role="Engineer", location="Austin, TX"),
            "clarifying_qa": [],
            "stats": stats,
            "run_notes": ["Search plan approved by user."],
        }
    )
    assert any("template fallback used" in n for n in out["run_notes"])
    assert "999999" not in out["brief_markdown"]
