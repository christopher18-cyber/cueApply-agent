from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.db import mark_jobs_seen, save_applications
from app.nodes.fetcher import resolve_candidate_profile
from app.state import AgentState, ApplicationStatus, TailoredApplication


async def submitter_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 4 node: persist approved/rejected decisions and prepare submission records."""
    profile = await resolve_candidate_profile(state)
    raw_apps = state.get("tailored_applications") or []
    apps = [TailoredApplication.model_validate(a) for a in raw_apps]

    now_iso = datetime.now(timezone.utc).isoformat()
    finalized: list[TailoredApplication] = []
    processed_job_ids: list[str] = []

    for app_item in apps:
        processed_job_ids.append(app_item.job.job_id)
        if app_item.status == ApplicationStatus.APPROVED:
            # Hook for ATS form-fill / email dispatch integration
            app_item = app_item.model_copy(
                update={
                    "status": ApplicationStatus.SUBMITTED,
                    "updated_at": now_iso,
                }
            )
        finalized.append(app_item)

    await save_applications(profile.candidate_id, state.get("run_id"), finalized)
    await mark_jobs_seen(profile.candidate_id, processed_job_ids)

    return {
        "tailored_applications": [a.model_dump() for a in finalized],
    }