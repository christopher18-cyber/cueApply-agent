from __future__ import annotations

import asyncio
import os
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.db import (
    configure_windows_event_loop,
    get_candidate_profile,
    get_database_url,
    get_db_conn,
    init_db,
    upsert_candidate_profile,
)
from app.graph import build_cueapply_graph
from app.state import ApplicationStatus, CandidateProfile

configure_windows_event_loop()


async def verify_internal_api_key(
    x_internal_api_key: Optional[str] = Header(default=None),
) -> None:
    expected = (os.getenv("INTERNAL_API_KEY") or "").strip()
    if not expected or x_internal_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Internal-Api-Key")



class StartRunRequest(BaseModel):
    candidate_id: str


class ApplicationDecision(BaseModel):
    status: Literal["APPROVED", "NEEDS_REVISION", "REJECTED"]
    reviewer_notes: Optional[str] = None


class ReviewRunRequest(BaseModel):
    decisions: dict[str, ApplicationDecision] = Field(
        description="Map of application_id -> decision (APPROVED, NEEDS_REVISION, or REJECTED)."
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with AsyncPostgresSaver.from_conn_string(get_database_url()) as checkpointer:
        await checkpointer.setup()
        app.state.graph = build_cueapply_graph(checkpointer)
        yield


app = FastAPI(
    title="CueApply Agent API",
    version="1.0.0",
    lifespan=lifespan,
    dependencies=[Depends(verify_internal_api_key)],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_run_response(run_id: str, state_values: dict[str, Any]) -> dict[str, Any]:
    interrupts = state_values.get("__interrupt__") or []
    apps = state_values.get("tailored_applications") or []
    return {
        "run_id": run_id,
        "candidate_id": state_values.get("candidate_id"),
        "workflow_status": "AWAITING_REVIEW" if interrupts else "COMPLETED",
        "applications": apps,
        "errors": state_values.get("errors") or [],
    }


@app.post("/api/candidates/register", response_model=CandidateProfile)
async def register_candidate(profile: CandidateProfile) -> CandidateProfile:
    """Create or update a candidate profile (supports projects, work experience, or both)."""
    await upsert_candidate_profile(profile)
    return profile


@app.get("/api/candidates/{candidate_id}", response_model=CandidateProfile)
async def fetch_candidate(candidate_id: str) -> CandidateProfile:
    try:
        return await get_candidate_profile(candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/candidates/{candidate_id}/applications")
async def list_candidate_applications(candidate_id: str) -> dict[str, Any]:
    """Return all saved applications for a candidate ordered by most recently updated."""
    async with get_db_conn() as conn:
        cur = await conn.execute(
            """
            SELECT application_id, run_id, status, application_data, updated_at
            FROM applications
            WHERE candidate_id = %s
            ORDER BY updated_at DESC;
            """,
            (candidate_id,),
        )
        rows = await cur.fetchall()

    items: list[dict[str, Any]] = []
    for row in rows:
        app_data = dict(row["application_data"])
        app_data["run_id"] = row["run_id"]
        items.append(app_data)

    return {"candidate_id": candidate_id, "applications": items}


@app.post("/api/runs/start")
async def start_workflow_run(payload: StartRunRequest) -> dict[str, Any]:
    """Fetch jobs, tailor resumes, render 1-page PDFs, and pause at human_review."""
    try:
        await get_candidate_profile(payload.candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": run_id}}

    result = await app.state.graph.ainvoke(
        {"run_id": run_id, "candidate_id": payload.candidate_id},
        config=config,
    )
    return _format_run_response(run_id, result)


@app.get("/api/runs/{run_id}")
async def get_workflow_run(run_id: str) -> dict[str, Any]:
    """Inspect the current checkpointed LangGraph state for a run."""
    config = {"configurable": {"thread_id": run_id}}
    snapshot = await app.state.graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    response = _format_run_response(run_id, snapshot.values)
    if snapshot.next:
        response["workflow_status"] = "AWAITING_REVIEW"
    return response


@app.post("/api/runs/{run_id}/review")
async def submit_human_review(
    run_id: str, payload: ReviewRunRequest
) -> dict[str, Any]:
    """Resume a paused run: re-tailor NEEDS_REVISION drafts or submit APPROVED ones."""
    config = {"configurable": {"thread_id": run_id}}
    snapshot = await app.state.graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    serialized_decisions = {
        app_id: {
            "status": ApplicationStatus(dec.status).value,
            "reviewer_notes": dec.reviewer_notes,
        }
        for app_id, dec in payload.decisions.items()
    }

    result = await app.state.graph.ainvoke(
        Command(resume={"decisions": serialized_decisions}),
        config=config,
    )
    return _format_run_response(run_id, result)


@app.get("/api/applications/{application_id}/pdf")
async def download_application_pdf(application_id: str) -> FileResponse:
    """Serve the latest tailored 1-page PDF for preview/download in React or React Native."""
    async with get_db_conn() as conn:
        cur = await conn.execute(
            "SELECT application_data FROM applications WHERE application_id = %s;",
            (application_id,),
        )
        row = await cur.fetchone()

    if not row:
        raise HTTPException(
            status_code=404,
            detail=f"Application '{application_id}' not found in database.",
        )

    pdf_path_str = row["application_data"].get("pdf_path")
    if not pdf_path_str:
        raise HTTPException(status_code=404, detail="PDF has not been generated yet.")

    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF file missing on disk.")

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
    )


if __name__ == "__main__":
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=8000, reload=False)
    server = uvicorn.Server(config)

    if sys.platform == "win32":
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(server.serve())