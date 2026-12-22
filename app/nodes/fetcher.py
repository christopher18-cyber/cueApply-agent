from __future__ import annotations

import asyncio
import hashlib
import html
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from app.db import configure_windows_event_loop, get_candidate_profile, get_seen_job_ids
from app.state import AgentState, CandidateProfile, JobPosting

REMOTIVE_URL = "https://remotive.com/api/remote-jobs?limit=50"
JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs?count=50"
ARBEITNOW_URL = "https://www.arbeitnow.com/api/job-board-api"
WWR_RSS_FEEDS = [
    "https://weworkremotely.com/categories/remote-back-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-front-end-programming-jobs.rss",
    "https://weworkremotely.com/categories/remote-full-stack-programming-jobs.rss",
]


async def resolve_candidate_profile(state: AgentState) -> CandidateProfile:
    """Load candidate profile from PostgreSQL via candidate_id, or from explicit state payload."""
    raw_profile = state.get("candidate_profile")
    if raw_profile:
        return CandidateProfile.model_validate(raw_profile)

    candidate_id = (state.get("candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError(
            "Either 'candidate_id' or 'candidate_profile' must be provided in AgentState."
        )
    return await get_candidate_profile(candidate_id)


def _clean_html(raw_html: str) -> str:
    text = html.unescape(raw_html or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _make_job_id(url: str) -> str:
    return hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:16]


async def _fetch_remotive(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(REMOTIVE_URL)
    resp.raise_for_status()
    jobs: list[JobPosting] = []
    for item in resp.json().get("jobs", []):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        jobs.append(
            JobPosting(
                job_id=_make_job_id(url),
                source="remotive",
                title=(item.get("title") or "").strip(),
                company=(item.get("company_name") or "").strip(),
                location=(item.get("candidate_required_location") or "Remote").strip(),
                url=url,
                description=_clean_html(item.get("description") or ""),
                published_at=item.get("publication_date"),
            )
        )
    return jobs


async def _fetch_jobicy(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(JOBICY_URL)
    resp.raise_for_status()
    jobs: list[JobPosting] = []
    for item in resp.json().get("jobs", []):
        url = (item.get("url") or "").strip()
        if not url:
            continue
        jobs.append(
            JobPosting(
                job_id=_make_job_id(url),
                source="jobicy",
                title=html.unescape((item.get("jobTitle") or "").strip()),
                company=html.unescape((item.get("companyName") or "").strip()),
                location=(item.get("jobGeo") or "Remote").strip(),
                url=url,
                description=_clean_html(item.get("jobDescription") or ""),
                published_at=item.get("pubDate"),
            )
        )
    return jobs


async def _fetch_arbeitnow(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(ARBEITNOW_URL)
    resp.raise_for_status()
    jobs: list[JobPosting] = []
    for item in resp.json().get("data", []):
        if not item.get("remote", True):
            continue
        url = (item.get("url") or "").strip()
        if not url:
            continue
        jobs.append(
            JobPosting(
                job_id=_make_job_id(url),
                source="arbeitnow",
                title=(item.get("title") or "").strip(),
                company=(item.get("company_name") or "").strip(),
                location=(item.get("location") or "Remote").strip(),
                url=url,
                description=_clean_html(item.get("description") or ""),
                published_at=str(item.get("created_at") or ""),
            )
        )
    return jobs


async def _fetch_wwr_feed(client: httpx.AsyncClient, feed_url: str) -> list[JobPosting]:
    resp = await client.get(feed_url)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    jobs: list[JobPosting] = []
    for item in root.findall("./channel/item"):
        link = (item.findtext("link") or "").strip()
        raw_title = (item.findtext("title") or "").strip()
        if not link or not raw_title:
            continue
        if ":" in raw_title:
            company, title = [part.strip() for part in raw_title.split(":", 1)]
        else:
            company, title = "Remote Company", raw_title
        jobs.append(
            JobPosting(
                job_id=_make_job_id(link),
                source="weworkremotely",
                title=html.unescape(title),
                company=html.unescape(company),
                location="Anywhere in the World",
                url=link,
                description=_clean_html(item.findtext("description") or ""),
                published_at=item.findtext("pubDate"),
            )
        )
    return jobs


def _score_job(job: JobPosting, profile: CandidateProfile) -> JobPosting | None:
    title_lower = job.title.lower()
    for bad in profile.excluded_keywords:
        if bad.strip() and bad.strip().lower() in title_lower:
            return None

    haystack = f"{job.title} {job.description}".lower()
    matched_skills: list[str] = []
    weighted_hits = 0.0

    for skill in profile.core_skills:
        pattern = rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])"
        if re.search(pattern, haystack):
            matched_skills.append(skill)
            weighted_hits += 2.0

    for skill in profile.secondary_skills:
        pattern = rf"(?<![a-z0-9]){re.escape(skill.lower())}(?![a-z0-9])"
        if re.search(pattern, haystack):
            matched_skills.append(skill)
            weighted_hits += 1.0

    matched_role: str | None = None
    for role in profile.target_roles:
        if role.lower() in title_lower:
            matched_role = role
            break

    max_possible = max(
        1.0,
        min(len(profile.core_skills), 6) * 2.0 + min(len(profile.secondary_skills), 4) * 1.0,
    )
    skill_score = min(1.0, weighted_hits / max_possible)
    role_bonus = 0.25 if matched_role else 0.0
    total_score = round(min(1.0, skill_score + role_bonus), 3)

    if total_score < profile.min_match_score:
        return None

    return job.model_copy(
        update={
            "match_score": total_score,
            "matched_skills": matched_skills,
            "matched_role": matched_role,
        }
    )


async def fetch_jobs_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 1 node: load candidate from PostgreSQL, fetch feeds, deduplicate, and score."""
    profile = await resolve_candidate_profile(state)

    # CHANGED: a job the user pasted skips the feeds and the match threshold
    manual = state.get("manual_jobs")
    if manual:
        open_profile = profile.model_copy(
            update={"min_match_score": 0.0, "excluded_keywords": []}
        )
        picked: list[JobPosting] = []
        for raw in manual:
            job = JobPosting.model_validate(raw)
            picked.append(_score_job(job, open_profile) or job)
        return {
            "candidate_id": profile.candidate_id,
            "candidate_profile": profile.model_dump(),
            "matched_jobs": [j.model_dump() for j in picked],
            "errors": [],
        }

    db_seen: set[str] = set()
    try:
        db_seen = await get_seen_job_ids(profile.candidate_id)
    except Exception:
        pass

    seen_ids = set(state.get("seen_job_ids") or []) | db_seen
    errors: list[str] = []
    raw_jobs: list[JobPosting] = []

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        tasks = [
            _fetch_remotive(client),
            _fetch_jobicy(client),
            _fetch_arbeitnow(client),
            *[_fetch_wwr_feed(client, url) for url in WWR_RSS_FEEDS],
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    deduped_by_id: dict[str, JobPosting] = {}
    for res in results:
        if isinstance(res, Exception):
            errors.append(f"[fetcher] feed error: {res}")
            continue
        for job in res:
            if job.job_id in seen_ids or job.job_id in deduped_by_id:
                continue
            deduped_by_id[job.job_id] = job

    raw_jobs = list(deduped_by_id.values())
    scored: list[JobPosting] = []
    for job in raw_jobs:
        ranked = _score_job(job, profile)
        if ranked is not None:
            scored.append(ranked)

    scored.sort(key=lambda j: j.match_score, reverse=True)
    top_matches = scored[: profile.max_daily_jobs]

    return {
        "candidate_id": profile.candidate_id,
        "candidate_profile": profile.model_dump(),
        "seen_job_ids": list(seen_ids),
        "raw_jobs": [j.model_dump() for j in raw_jobs],
        "matched_jobs": [j.model_dump() for j in top_matches],
        "errors": errors,
    }


async def _run_smoke_test() -> None:
    state = await fetch_jobs_node({"candidate_id": "christopher_adegoke"})
    print(f"Loaded profile: {state['candidate_profile']['full_name']}")
    print(f"Matched {len(state['matched_jobs'])} jobs:")
    for j in state["matched_jobs"]:
        print(f"  - [{j['match_score']}] {j['title']} @ {j['company']} ({j['matched_skills']})")


if __name__ == "__main__":
    configure_windows_event_loop()
    asyncio.run(_run_smoke_test())