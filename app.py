"""Minimal Streamlit UI for the Talent Market Scout Agent."""

import os
import uuid
from typing import Any

import streamlit as st
from langgraph.types import Command

from cli import initial_state
from config import MAX_SEND_CONCURRENCY, MAX_TARGET_POSTINGS
from graph import build_graph, default_checkpointer


def _sync_streamlit_secrets() -> None:
    """Copy top-level st.secrets entries into os.environ when running on Streamlit Cloud."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)):
                os.environ.setdefault(str(key), str(value))
    except Exception:  # noqa: BLE001 - local runs without secrets.toml use .env
        pass


def _ensure_session() -> None:
    _sync_streamlit_secrets()
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = default_checkpointer()
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph(checkpointer=st.session_state.checkpointer)
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "error_msg" not in st.session_state:
        st.session_state.error_msg = None


def _run_config(thread_id: str) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": MAX_SEND_CONCURRENCY,
    }


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout Agent", layout="centered")
    st.title("Talent Market Scout Agent")
    st.caption("Evidence-backed talent market briefs powered by LangGraph and the Adzuna API.")

    _ensure_session()

    with st.form("scout_request_form"):
        raw_input = st.text_input(
            "Hiring request",
            placeholder="e.g. Data Analyst, Bangalore or Engineer, Texas",
        )
        auto_approve = st.checkbox("Auto-approve search plan (skip plan approval pause)", value=False)
        submitted = st.form_submit_button("Run Scout")

    if submitted:
        if not raw_input.strip():
            st.warning("Please enter a hiring request with a role and location.")
        else:
            st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
            st.session_state.last_result = None
            st.session_state.error_msg = None
            with st.spinner("Running agent..."):
                try:
                    result = st.session_state.graph.invoke(
                        initial_state(raw_input.strip(), auto_approve=auto_approve),
                        config=_run_config(st.session_state.thread_id),
                    )
                    st.session_state.last_result = result
                except Exception as exc:  # noqa: BLE001 - never show raw traceback in UI
                    st.session_state.error_msg = f"Run failed cleanly: {type(exc).__name__}: {exc}"

    if st.session_state.error_msg:
        st.error(st.session_state.error_msg)

    if st.session_state.thread_id:
        cfg = _run_config(st.session_state.thread_id)
        snapshot = st.session_state.graph.get_state(cfg)
        interrupts = snapshot.interrupts if hasattr(snapshot, "interrupts") else ()

        if interrupts:
            payload = interrupts[0].value
            kind = payload.get("type")

            if kind == "clarify":
                st.subheader("Clarification Needed")
                for idx, question in enumerate(payload.get("questions", []), start=1):
                    st.write(f"{idx}. {question}")
                with st.form("clarify_form"):
                    answer = st.text_input("Your answer")
                    resume_btn = st.form_submit_button("Submit Answer")
                if resume_btn:
                    if not answer.strip():
                        st.warning("Please enter an answer before resuming.")
                    else:
                        with st.spinner("Resuming agent..."):
                            try:
                                result = st.session_state.graph.invoke(
                                    Command(resume=answer.strip()),
                                    config=cfg,
                                )
                                st.session_state.last_result = result
                                st.rerun()
                            except Exception as exc:  # noqa: BLE001
                                st.error(f"Resume failed cleanly: {type(exc).__name__}: {exc}")

            elif kind == "approve_plan":
                st.subheader("Approve or Edit Search Plan")
                plan = payload.get("plan", {})
                st.write(f"**Country:** `{plan.get('country_code')}` (supported: {plan.get('country_supported')})")
                with st.form("approve_plan_form"):
                    variants_str = st.text_input(
                        "Title variants (comma-separated)",
                        value=", ".join(plan.get("title_variants", [])),
                    )
                    location_val = st.text_input("Location (blank for country-wide)", value=plan.get("location", ""))
                    col1, col2 = st.columns(2)
                    days_val = col1.number_input(
                        "Max days old", min_value=1, max_value=365, value=int(plan.get("max_days_old", 30))
                    )
                    target_val = col2.number_input(
                        "Target postings",
                        min_value=10,
                        max_value=MAX_TARGET_POSTINGS,
                        value=int(plan.get("target_count", MAX_TARGET_POSTINGS)),
                    )
                    approve_btn = st.form_submit_button("Approve and Fetch")

                if approve_btn:
                    edits = {
                        "title_variants": variants_str,
                        "location": location_val,
                        "max_days_old": int(days_val),
                        "target_count": int(target_val),
                    }
                    with st.spinner("Fetching postings and analysing market..."):
                        try:
                            result = st.session_state.graph.invoke(
                                Command(resume={"approved": True, "edits": edits}),
                                config=cfg,
                            )
                            st.session_state.last_result = result
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(f"Fetch failed cleanly: {type(exc).__name__}: {exc}")

    result = st.session_state.last_result
    if result and result.get("brief_markdown"):
        st.divider()
        col_md, col_json = st.columns(2)
        col_md.download_button(
            "Download Markdown Brief",
            data=result["brief_markdown"],
            file_name="market_brief.md",
            mime="text/markdown",
        )
        col_json.download_button(
            "Download JSON Brief",
            data=result.get("brief_json", "{}"),
            file_name="market_brief.json",
            mime="application/json",
        )
        st.markdown(result["brief_markdown"])
        with st.expander("View JSON Output"):
            st.code(result.get("brief_json", "{}"), language="json")


if __name__ == "__main__":
    main()
