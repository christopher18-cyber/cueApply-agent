from __future__ import annotations

import asyncio
import hashlib
import json
import re
from idlelib import query
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import feedparser
import httpx
from bs4 import BeautifulSoup

from app.state import AgentState, CandidateProfile, JobPosting

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILLS_PATH = PROJECT_ROOT / "data" /"my_skills.json"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs?count=30"
HIMALAYAS_URL = "https://himalayas.app/jobs/api?limit=30"
WWR_RSS_URL = "https://weworkremotely.com/remote-jobs.rss"


def load_candidate_profile(
        state:AgentState, fallback_path: Path = DEFAULT_SKILLS_PATH
) -> CandidateProfile:
    """Load profile from LangGraph state (backend payload) or local JSON fixture."""
    raw_profile= state.get("candidate_profile")
    if raw_profile:
        return CandidateProfile.model_validate(raw_profile)

    if not fallback_path.exists():
        raise FileNotFoundError(f"Candidate profile fixture not found at {fallback_path}")
    with fallback_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
        return CandidateProfile.model_validate(data)

def clean_html(raw_html:str)-> str:
    """Convert HTML Job descriptions into a clean, normalized plain text"""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html,"html.parser")
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+"," ",text).strip()


def canonicalize_url(url: str)-> str:
    """Strip tracking query params and trailing slashes for reliable deduplication."""
    if not url:
        return ""
    parsed = urlparse(url.strip())
    cleaned = parsed._replace(query="", fragment="")
    return urlunparse(cleaned).rstrip("/").lower()


def build_job_id(url: str, company: str, title: str) -> str:
    """Generate a deterministic ID from canonical URL or normalized company+title."""
    canon_url = canonicalize_url(url)
    fingerprint = canon_url or f"{company.strip().lower()}::{title.strip().lower()}"
    return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16]


async def fetch_jobicy(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(JOBICY_URL)
    resp.raise_for_status()
    payload = resp.json()
    jobs: list[JobPosting] = []

    for item in payload.get("jobs", []):
        title = (item.get("jobTitle") or "").strip()
        company = (item.get("companyName") or "Unknown").strip()
        url = (item.get("url") or "").strip()
        if not title or not url:
            continue

        desc = clean_html(item.get("jobDescription") or item.get("jobExcerpt") or "")
        jobs.append(
            JobPosting(
                job_id=build_job_id(url, company, title),
                source="jobicy",
                title=title,
                company=company,
                location=(item.get("jobGeo") or "Remote").strip(),
                url=url,
                description=desc,
                published_at=item.get("pubDate"),
            )
        )
    return jobs


async def fetch_himalayas(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(HIMALAYAS_URL)
    resp.raise_for_status()
    payload = resp.json()
    jobs: list[JobPosting] = []

    for item in payload.get("jobs", []):
        title = (item.get("title") or "").strip()
        company = (item.get("companyName") or "Unknown").strip()
        url = (item.get("applicationLink") or item.get("guid") or "").strip()
        if not title or not url:
            continue

        restrictions = item.get("locationRestrictions") or []
        location = ", ".join(restrictions) if restrictions else "Remote"
        desc = clean_html(item.get("description") or item.get("excerpt") or "")

        jobs.append(
            JobPosting(
                job_id=build_job_id(url, company, title),
                source="himalayas",
                title=title,
                company=company,
                location=location,
                url=url,
                description=desc,
                published_at=str(item.get("pubDate") or ""),
            )
        )
    return jobs


async def fetch_wwr_rss(client: httpx.AsyncClient) -> list[JobPosting]:
    resp = await client.get(WWR_RSS_URL)
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)
    jobs: list[JobPosting] = []

    for entry in feed.entries:
        raw_title = (entry.get("title") or "").strip()
        url = (entry.get("link") or "").strip()
        if not raw_title or not url:
            continue

        if ":" in raw_title:
            company, title = [part.strip() for part in raw_title.split(":", 1)]
        else:
            company, title = "Unknown", raw_title

        desc = clean_html(entry.get("summary") or entry.get("description") or "")
        jobs.append(
            JobPosting(
                job_id=build_job_id(url, company, title),
                source="weworkremotely",
                title=title,
                company=company,
                location=(entry.get("region") or "Remote").strip(),
                url=url,
                description=desc,
                published_at=entry.get("published"),
            )
        )
    return jobs


def _contains_term(text: str, term: str) -> bool:
    """Case-insensitive boundary-aware match that safely handles symbols like C++ or CI/CD."""
    escaped = re.escape(term.strip().lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text) is not None


def score_job(job: JobPosting, profile: CandidateProfile) -> JobPosting | None:
    """
    Score a job from 0.0 to 1.0 against target roles, core/secondary skills, and location.
    Returns None if the job triggers an excluded keyword.
    """
    title_lower = job.title.lower()
    full_text = f"{job.title} {job.description}".lower()

    for bad_kw in profile.excluded_keywords:
        if bad_kw and _contains_term(title_lower, bad_kw):
            return None

    # 1. Role title alignment (weight: 0.45)
    best_role_score = 0.0
    matched_role: str | None = None
    for role in profile.target_roles:
        role_lower = role.lower().strip()
        if role_lower in title_lower:
            best_role_score = 1.0
            matched_role = role
            break
        role_tokens = [t for t in re.findall(r"[a-z0-9]+", role_lower) if t not in {"engineer", "developer"}]
        if role_tokens:
            hits = sum(1 for tok in role_tokens if _contains_term(title_lower, tok))
            token_ratio = hits / len(role_tokens)
            if token_ratio > best_role_score:
                best_role_score = token_ratio * 0.85
                matched_role = role
        elif any(kw in title_lower for kw in ("engineer", "developer", "architect")):
            if 0.5 > best_role_score:
                best_role_score = 0.5
                matched_role = role

    # 2. Skill overlap (weight: 0.45 — core skills weighted 2x secondary skills)
    matched_skills: list[str] = []
    earned_skill_points = 0.0
    max_skill_points = (len(profile.core_skills) * 2.0) + (len(profile.secondary_skills) * 1.0)

    for skill in profile.core_skills:
        if _contains_term(full_text, skill):
            matched_skills.append(skill)
            earned_skill_points += 2.0

    for skill in profile.secondary_skills:
        if _contains_term(full_text, skill):
            matched_skills.append(skill)
            earned_skill_points += 1.0

    if max_skill_points > 0:
        skill_score = min(1.0, earned_skill_points / (max_skill_points * 0.35))
    else:
        skill_score = 0.0

    # 3. Location / Remote fit (weight: 0.10)
    loc_lower = job.location.lower()
    if profile.remote_only:
        loc_score = 1.0 if ("remote" in loc_lower or "anywhere" in loc_lower or "worldwide" in loc_lower) else 0.4
    else:
        loc_score = 1.0 if (profile.location.lower() in loc_lower or "remote" in loc_lower) else 0.5

    total_score = round((0.45 * best_role_score) + (0.45 * skill_score) + (0.10 * loc_score), 3)

    return job.model_copy(
        update={
            "match_score": total_score,
            "matched_skills": matched_skills,
            "matched_role": matched_role,
        }
    )


async def fetch_jobs_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 1 node: fetch, deduplicate, and score daily job postings."""
    profile = load_candidate_profile(state)
    seen_ids = set(state.get("seen_job_ids") or [])
    errors: list[str] = []

    async with httpx.AsyncClient(headers=HTTP_HEADERS, timeout=20.0, follow_redirects=True) as client:
        results = await asyncio.gather(
            fetch_jobicy(client),
            fetch_himalayas(client),
            fetch_wwr_rss(client),
            return_exceptions=True,
        )

    source_names = ["jobicy", "himalayas", "weworkremotely"]
    raw_jobs: list[JobPosting] = []
    for source_name, result in zip(source_names, results):
        if isinstance(result, Exception):
            errors.append(f"[{source_name}] fetch failed: {result}")
        else:
            raw_jobs.extend(result)

    deduped: list[JobPosting] = []
    seen_fingerprints: set[str] = set()
    for job in raw_jobs:
        company_title_key = f"{job.company.lower()}::{job.title.lower()}"
        if job.job_id in seen_ids or job.job_id in seen_fingerprints or company_title_key in seen_fingerprints:
            continue
        seen_fingerprints.add(job.job_id)
        seen_fingerprints.add(company_title_key)
        deduped.append(job)

    scored: list[JobPosting] = []
    for job in deduped:
        evaluated = score_job(job, profile)
        if evaluated and evaluated.match_score >= profile.min_match_score:
            scored.append(evaluated)

    scored.sort(key=lambda j: j.match_score, reverse=True)
    top_matches = scored[: profile.max_daily_jobs]

    return {
        "candidate_profile": profile.model_dump(),
        "raw_jobs": [j.model_dump() for j in deduped],
        "matched_jobs": [j.model_dump() for j in top_matches],
        "errors": errors,
    }


async def _run_smoke_test() -> None:
    print(f"Loading profile from: {DEFAULT_SKILLS_PATH}")
    result = await fetch_jobs_node({})

    if result["errors"]:
        print("\nWarnings / Non-fatal source errors:")
        for err in result["errors"]:
            print(f"  - {err}")

    raw_count = len(result["raw_jobs"])
    matched = result["matched_jobs"]
    print(f"\nFetched & deduplicated {raw_count} total jobs.")
    print(f"Matched {len(matched)} top jobs:\n")

    for idx, job in enumerate(matched, start=1):
        skills_str = ", ".join(job.get("matched_skills", [])) or "None"
        print(
            f"{idx}. [{job.get('match_score', 0.0):.2f}] {job['title']} @ {job['company']} "
            f"({job['source']} | {job['location']})"
        )
        print(f"   Matched Skills: {skills_str}")
        print(f"   URL: {job['url']}\n")

    assert len(matched) >= 3, f"Expected at least 3 matched jobs, got {len(matched)}"
    print("SUCCESS: Verified 3+ matching jobs fetched and scored cleanly.")


if __name__ == "__main__":
    asyncio.run(_run_smoke_test())