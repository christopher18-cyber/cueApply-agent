from __future__ import annotations

from typing import Any

from app.db import mark_jobs_seen, save_applications
from app.nodes.fetcher import resolve_candidate_profile
from app.state import AgentState, ApplicationStatus, TailoredApplication


async def submitter_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 4 node: persist approved/rejected decisions and prepare submission records."""
    profile = await resolve_candidate_profile(state)
    raw_apps = state.get("tailored_applications") or []
    apps = [TailoredApplication.model_validate(a) for a in raw_apps]

    # CHANGED: nothing is sent yet, so approved jobs stay APPROVED,
    # and only jobs you decided on are marked as seen
    decided = {ApplicationStatus.APPROVED, ApplicationStatus.REJECTED}

    await save_applications(profile.candidate_id, state.get("run_id"), apps)
    await mark_jobs_seen(
        profile.candidate_id,
        [a.job.job_id for a in apps if a.status in decided],
    )

    return {"tailored_applications": [a.model_dump() for a in apps]}