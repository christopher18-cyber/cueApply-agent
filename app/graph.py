from __future__ import annotations

import asyncio
import uuid
from typing import Any, Literal

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.db import configure_windows_event_loop, get_database_url, init_db
from app.nodes.fetcher import fetch_jobs_node
from app.nodes.pdf_maker import pdf_maker_node
from app.nodes.submitter import submitter_node
from app.nodes.tailor import tailor_resumes_node
from app.state import AgentState, ApplicationStatus, TailoredApplication
from app.db import save_applications

async def human_review_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() until the user approves, rejects, or requests revisions."""
    raw_apps = state.get("tailored_applications") or []
    review_payload = [
        {
            "application_id": a["application_id"],
            "job_title": a["job"]["title"],
            "company": a["job"]["company"],
            "pdf_path": a.get("pdf_path"),
            "status": a.get("status"),
            "revision_count": a.get("revision_count", 0),
        }
        for a in raw_apps
    ]

    apps_to_persist = [TailoredApplication.model_validate(a) for a in raw_apps]
    if state.get("candidate_id"):
        await save_applications(state["candidate_id"], state.get("run_id"), apps_to_persist)

    human_response = interrupt({"applications_for_review": review_payload})
    decisions: dict[str, dict[str, Any]] = (human_response or {}).get("decisions", {})

    updated_apps: list[dict[str, Any]] = []
    for raw in raw_apps:
        app_item = TailoredApplication.model_validate(raw)
        decision = decisions.get(app_item.application_id)
        if decision:
            new_status = ApplicationStatus(decision["status"])
            notes = decision.get("reviewer_notes")
            app_item = app_item.model_copy(
                update={
                    "status": new_status,
                    "reviewer_notes": notes if notes is not None else app_item.reviewer_notes,
                }
            )
        updated_apps.append(app_item.model_dump())

    return {
        "tailored_applications": updated_apps,
        "approval_decisions": decisions,
    }


def route_after_review(state: AgentState) -> Literal["tailor", "human_review", "submitter"]:
    """Loop back to tailor -> pdf_maker if any draft needs revision; otherwise submit."""
    raw_apps = state.get("tailored_applications") or []
    for raw in raw_apps:
        if raw.get("status") == ApplicationStatus.NEEDS_REVISION.value:
            return "tailor"
    # CHANGED: keep waiting until every job has a decision
    for raw in raw_apps:
        if raw.get("status") == ApplicationStatus.PENDING_REVIEW.value:
            return "human_review"
    return "submitter"


def build_cueapply_graph(checkpointer: Any):
    builder = StateGraph(AgentState)

    builder.add_node("fetcher", fetch_jobs_node)
    builder.add_node("tailor", tailor_resumes_node)
    builder.add_node("pdf_maker", pdf_maker_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("submitter", submitter_node)

    builder.add_edge(START, "fetcher")
    builder.add_edge("fetcher", "tailor")
    builder.add_edge("tailor", "pdf_maker")
    builder.add_edge("pdf_maker", "human_review")
    builder.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "tailor": "tailor",
            "human_review": "human_review",  # CHANGED
            "submitter": "submitter",
        },
    )
    builder.add_edge("submitter", END)

    return builder.compile(checkpointer=checkpointer)


async def _demo_run() -> None:
    await init_db()
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": run_id}}

    async with AsyncPostgresSaver.from_conn_string(get_database_url()) as checkpointer:
        await checkpointer.setup()
        graph = build_cueapply_graph(checkpointer)

        print(f"Starting CueApply workflow ({run_id}) from PostgreSQL profile...")
        result = await graph.ainvoke(
            {"run_id": run_id, "candidate_id": "christopher_adegoke"},
            config=config,
        )
        print("Paused at human_review interrupt:", result.get("__interrupt__"))


if __name__ == "__main__":
    configure_windows_event_loop()
    asyncio.run(_demo_run())