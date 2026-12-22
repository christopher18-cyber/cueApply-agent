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
from app.job_import import JobImportError, build_manual_job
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


class LinkRunRequest(BaseModel):
    candidate_id: str
    url: Optional[str] = None
    text: Optional[str] = None
    title: Optional[str] = None
    company: Optional[str] = None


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


RUN_TASKS: dict[str, asyncio.Task] = {}
RUN_FAILURES: dict[str, str] = {}


def _run_is_active(run_id: str) -> bool:
    task = RUN_TASKS.get(run_id)
    return task is not None and not task.done()


def _launch_in_background(run_id: str, graph_input: Any) -> None:
    """Run the graph without making the caller wait. Poll GET /api/runs/{run_id}."""
    config = {"configurable": {"thread_id": run_id}}
    RUN_FAILURES.pop(run_id, None)

    async def work() -> None:
        try:
            await app.state.graph.ainvoke(graph_input, config=config)
        except Exception as exc:  # noqa: BLE001
            print(f"Run {run_id} failed: {exc!r}")
            RUN_FAILURES[run_id] = str(exc) or type(exc).__name__

    RUN_TASKS[run_id] = asyncio.create_task(work())


def _running_response(run_id: str, candidate_id: Optional[str] = None) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "candidate_id": candidate_id,
        "workflow_status": "RUNNING",
        "applications": [],
        "errors": [],
    }


@app.post("/api/runs/start")
async def start_workflow_run(payload: StartRunRequest) -> dict[str, Any]:
    """Start finding jobs and writing resumes in the background."""
    try:
        await get_candidate_profile(payload.candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    _launch_in_background(run_id, {"run_id": run_id, "candidate_id": payload.candidate_id})
    return _running_response(run_id, payload.candidate_id)


@app.post("/api/runs/from-link")
async def start_run_from_link(payload: LinkRunRequest) -> dict[str, Any]:
    """Write a resume for one job the user pasted (link or text)."""
    try:
        await get_candidate_profile(payload.candidate_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        job = await build_manual_job(payload.url, payload.text, payload.title, payload.company)
    except JobImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    _launch_in_background(
        run_id,
        {
            "run_id": run_id,
            "candidate_id": payload.candidate_id,
            "manual_jobs": [job.model_dump()],
        },
    )
    return _running_response(run_id, payload.candidate_id)


@app.get("/api/runs/{run_id}")
async def get_workflow_run(run_id: str) -> dict[str, Any]:
    """Check a run: RUNNING, AWAITING_REVIEW, COMPLETED or FAILED."""
    if _run_is_active(run_id):
        return _running_response(run_id)

    config = {"configurable": {"thread_id": run_id}}
    snapshot = await app.state.graph.aget_state(config)
    failure = RUN_FAILURES.get(run_id)
    if not snapshot or not snapshot.values:
        if failure:
            return {
                "run_id": run_id,
                "candidate_id": None,
                "workflow_status": "FAILED",
                "applications": [],
                "errors": [failure],
            }
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    response = _format_run_response(run_id, snapshot.values)
    response["workflow_status"] = "AWAITING_REVIEW" if snapshot.next else "COMPLETED"
    if failure:
        response["workflow_status"] = "FAILED"
        response["errors"] = [*response["errors"], failure]
    return response


@app.post("/api/runs/{run_id}/review")
async def submit_human_review(
    run_id: str, payload: ReviewRunRequest
) -> dict[str, Any]:
    """Apply your decisions in the background (revisions can take a while)."""
    if _run_is_active(run_id):
        raise HTTPException(status_code=409, detail="This run is still working. Try again shortly.")

    config = {"configurable": {"thread_id": run_id}}
    snapshot = await app.state.graph.aget_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if not snapshot.next:
        raise HTTPException(status_code=409, detail="This run is already finished.")

    serialized_decisions = {
        app_id: {
            "status": ApplicationStatus(dec.status).value,
            "reviewer_notes": dec.reviewer_notes,
        }
        for app_id, dec in payload.decisions.items()
    }
    _launch_in_background(run_id, Command(resume={"decisions": serialized_decisions}))
    return _running_response(run_id, snapshot.values.get("candidate_id"))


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