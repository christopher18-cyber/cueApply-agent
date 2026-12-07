from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from typing import Any

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from app.nodes.fetcher import load_candidate_profile
from app.state import (
    AgentState,
    ApplicationStatus,
    CandidateProfile,
    ExperienceItem,
    JobPosting,
    TailoredApplication,
)

load_dotenv()

NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODELS_URL = "https://integrate.api.nvidia.com/v1/models"
DEFAULT_NVIDIA_MODEL = "google/gemma-3-4b-it"

_SKIP_KEYWORDS = (
    "embed", "guard", "safety", "retriever", "parse",
    "reason2", "cosmos", "nvclip", "translate", "pii",
    "detector", "calibration", "decider", "starcoder",
    "1t-", "550b", "omni", "-vl-",
)
_PREFERRED_LIVE_MODELS = (
    "google/gemma-3-4b-it",
    "nvidia/nemotron-3.5-bolt-e4b",
    "google/gemma-3-12b-it",
    "z-ai/glm-5.3-flash",
    "minimaxai/minimax-m3.1-flash",
    "nvidia/nemotron-3.5-lightning-30b-a3b",
)


class TailoredResumeOutput(BaseModel):
    extracted_keywords: list[str] = Field(
        description="8 to 12 high-value ATS keywords/skills extracted from the job description."
    )
    tailored_summary: str = Field(
        description="2-3 sentence professional summary aligned to the target role and truthful candidate skills."
    )
    tailored_experience: list[ExperienceItem] = Field(
        description="Rewritten experience items keeping exact companies and periods from the base resume."
    )


PROMPT_INSTRUCTIONS = """You are an expert technical resume strategist and ATS optimization specialist.
Tailor the candidate's resume for the target software engineering job posting.

STRICT RULES:
1. TRUTHFULNESS FIRST: Never invent employers, job titles, dates, metrics, or technologies absent from the candidate's base resume or skill lists.
2. ATS ALIGNMENT: Extract 8-12 concrete technical keywords/phrases from the job posting, and naturally weave matching truthful keywords into the summary and bullets.
3. IMPACT & CLARITY: Write a 2-3 sentence summary. Keep each experience item's company and period identical to the base resume, with 2-4 concise action bullets.
4. REVISION HANDLING: If reviewer feedback is provided, satisfy every note while staying 100% factual.
5. OUTPUT FORMAT: Return ONLY raw JSON (no markdown fences, no commentary) using this exact structure:
{
  "extracted_keywords": ["keyword1", "keyword2"],
  "tailored_summary": "2-3 sentence summary...",
  "tailored_experience": [
    {
      "title": "Role Title",
      "company": "Exact Company Name",
      "period": "Exact Period",
      "bullets": ["Action bullet 1", "Action bullet 2"]
    }
  ]
}"""


async def _resolve_candidate_models(
    client: httpx.AsyncClient, api_key: str
) -> list[str]:
    configured = (os.getenv("NVIDIA_MODEL") or "").strip()
    try:
        resp = await client.get(
            NVIDIA_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15.0,
        )
        resp.raise_for_status()
        live_ids = [
            m["id"]
            for m in resp.json().get("data", [])
            if m.get("id") and not any(bad in m["id"].lower() for bad in _SKIP_KEYWORDS)
        ]
    except Exception:
        live_ids = []

    ordered: list[str] = []
    if configured and (not live_ids or configured in live_ids):
        ordered.append(configured)

    for preferred in _PREFERRED_LIVE_MODELS:
        if (not live_ids or preferred in live_ids) and preferred not in ordered:
            ordered.append(preferred)

    for live_id in live_ids:
        if live_id not in ordered:
            ordered.append(live_id)

    return ordered or [configured or DEFAULT_NVIDIA_MODEL]


def _extract_json_payload(raw_content: Any) -> str:
    if isinstance(raw_content, list):
        text = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in raw_content
        )
    else:
        text = str(raw_content or "")

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _build_initial_prompt(profile: CandidateProfile, job: JobPosting) -> str:
    candidate_payload = {
        "full_name": profile.full_name,
        "core_skills": profile.core_skills,
        "secondary_skills": profile.secondary_skills,
        "base_resume": profile.base_resume.model_dump(),
    }
    return (
        f"{PROMPT_INSTRUCTIONS}\n\n"
        f"TARGET JOB:\n"
        f"- Title: {job.title}\n"
        f"- Company: {job.company}\n"
        f"- Location: {job.location}\n"
        f"- Pre-matched Skills: {', '.join(job.matched_skills) or 'None'}\n"
        f"- Description:\n{job.description[:2200]}\n\n"
        f"CANDIDATE PROFILE & BASE RESUME:\n"
        f"{json.dumps(candidate_payload, indent=2)}\n\n"
        f"Respond with ONLY the valid JSON object."
    )


def _build_revision_prompt(
    profile: CandidateProfile, existing_app: TailoredApplication
) -> str:
    job = existing_app.job
    current_draft = {
        "extracted_keywords": existing_app.extracted_keywords,
        "tailored_summary": existing_app.tailored_summary,
        "tailored_experience": [e.model_dump() for e in existing_app.tailored_experience],
    }
    return (
        f"{PROMPT_INSTRUCTIONS}\n\n"
        f"REVISION REQUEST FOR: {job.title} @ {job.company}\n"
        f"REVIEWER NOTES (MUST ADDRESS): {existing_app.reviewer_notes or 'Refine clarity and keyword alignment.'}\n\n"
        f"CURRENT DRAFT TO REVISE:\n"
        f"{json.dumps(current_draft, indent=2)}\n\n"
        f"FACTUAL BASE RESUME & SKILLS (SOURCE OF TRUTH):\n"
        f"{json.dumps({'core_skills': profile.core_skills, 'secondary_skills': profile.secondary_skills, 'base_resume': profile.base_resume.model_dump()}, indent=2)}\n\n"
        f"Respond with ONLY the valid JSON object."
    )


async def _invoke_nim_with_fallback(
    client: httpx.AsyncClient,
    api_key: str,
    candidate_models: list[str],
    prompt: str,
) -> TailoredResumeOutput:
    attempt_errors: list[str] = []
    for model_name in candidate_models[:5]:
        print(f"   -> Trying {model_name}...")
        try:
            resp = await client.post(
                NVIDIA_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 4096,
                    "stream": False,
                },
            )
            if resp.status_code >= 400:
                err = f"[{model_name}] HTTP {resp.status_code}: {resp.text[:160]}"
                print(f"      Failed: {err}")
                attempt_errors.append(err)
                continue

            data = resp.json()
            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            raw_content = message.get("content") or ""
            json_payload = _extract_json_payload(raw_content)

            if not json_payload.strip():
                finish_reason = choice.get("finish_reason")
                has_reasoning = bool(message.get("reasoning_content"))
                err = f"[{model_name}] empty content (finish_reason={finish_reason}, reasoning={has_reasoning})"
                print(f"      Failed: {err}")
                attempt_errors.append(err)
                continue

            parsed = TailoredResumeOutput.model_validate_json(json_payload)
            print(f"   ✓ Tailored using {model_name}")
            return parsed
        except Exception as exc:
            err = f"[{model_name}] {type(exc).__name__}: {exc or 'timed out'}"
            print(f"      Failed: {err}")
            attempt_errors.append(err)
            continue

    raise RuntimeError(" | ".join(attempt_errors) or "No models attempted")


async def _tailor_single_job(
    client: httpx.AsyncClient,
    api_key: str,
    candidate_models: list[str],
    profile: CandidateProfile,
    job: JobPosting,
    existing_app: TailoredApplication | None = None,
) -> TailoredApplication:
    is_revision = existing_app is not None
    prompt = (
        _build_revision_prompt(profile, existing_app)
        if is_revision and existing_app is not None
        else _build_initial_prompt(profile, job)
    )

    result = await _invoke_nim_with_fallback(client, api_key, candidate_models, prompt)
    now_iso = datetime.now(timezone.utc).isoformat()

    if is_revision and existing_app is not None:
        return existing_app.model_copy(
            update={
                "extracted_keywords": result.extracted_keywords,
                "tailored_summary": result.tailored_summary,
                "tailored_experience": result.tailored_experience,
                "status": ApplicationStatus.PENDING_REVIEW,
                "revision_count": existing_app.revision_count + 1,
                "updated_at": now_iso,
            }
        )

    return TailoredApplication(
        application_id=f"app_{job.job_id}",
        job=job,
        extracted_keywords=result.extracted_keywords,
        tailored_summary=result.tailored_summary,
        tailored_experience=result.tailored_experience,
        status=ApplicationStatus.PENDING_REVIEW,
        updated_at=now_iso,
    )


async def tailor_resumes_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 2 node: tailor matched jobs or revise drafts flagged NEEDS_REVISION."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        return {
            "errors": [
                "[tailor] NVIDIA_API_KEY is missing. Add it to your .env file before running tailor.py."
            ]
        }

    profile = load_candidate_profile(state)
    existing_raw = state.get("tailored_applications") or []
    errors: list[str] = []

    timeout = httpx.Timeout(45.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        candidate_models = await _resolve_candidate_models(client, api_key)

        if existing_raw:
            existing_apps = [TailoredApplication.model_validate(a) for a in existing_raw]
            updated_apps: list[TailoredApplication] = []

            for app_item in existing_apps:
                if app_item.status != ApplicationStatus.NEEDS_REVISION:
                    updated_apps.append(app_item)
                    continue
                try:
                    revised = await _tailor_single_job(
                        client, api_key, candidate_models, profile, app_item.job, existing_app=app_item
                    )
                    updated_apps.append(revised)
                except Exception as exc:
                    errors.append(
                        f"[tailor] revision failed for {app_item.job.title} @ {app_item.job.company}: {exc}"
                    )
                    updated_apps.append(app_item)

            return {
                "tailored_applications": [a.model_dump() for a in updated_apps],
                "errors": errors,
            }

        matched_raw = state.get("matched_jobs") or []
        if not matched_raw:
            return {"tailored_applications": [], "errors": ["[tailor] no matched_jobs in state"]}

        matched_jobs = [JobPosting.model_validate(j) for j in matched_raw]
        tailored_apps: list[TailoredApplication] = []

        for job in matched_jobs:
            try:
                app_draft = await _tailor_single_job(
                    client, api_key, candidate_models, profile, job
                )
                tailored_apps.append(app_draft)
            except Exception as exc:
                errors.append(f"[tailor] failed for {job.title} @ {job.company}: {exc}")

        return {
            "tailored_applications": [a.model_dump() for a in tailored_apps],
            "errors": errors,
        }


async def _run_smoke_test() -> None:
    from app.nodes.fetcher import fetch_jobs_node

    print("1. Fetching top matched jobs...")
    fetch_state = await fetch_jobs_node({})
    top_two = fetch_state["matched_jobs"][:2]

    print(f"2. Tailoring resumes for {len(top_two)} jobs via NVIDIA NIM...")
    tailor_state = await tailor_resumes_node(
        {
            "candidate_profile": fetch_state["candidate_profile"],
            "matched_jobs": top_two,
        }
    )

    if tailor_state["errors"]:
        print("\nErrors:")
        for err in tailor_state["errors"]:
            print(f"  - {err}")

    apps = tailor_state["tailored_applications"]
    print(f"\nGenerated {len(apps)} tailored resume drafts:\n")
    for app_item in apps:
        job = app_item["job"]
        print(f"=== {job['title']} @ {job['company']} ({app_item['application_id']}) ===")
        print(f"Keywords: {', '.join(app_item['extracted_keywords'])}")
        print(f"Summary:  {app_item['tailored_summary']}")
        for exp in app_item["tailored_experience"]:
            print(f"  * {exp['title']} @ {exp['company']} ({exp['period']})")
            for b in exp["bullets"]:
                print(f"    - {b}")
        print()


if __name__ == "__main__":
    asyncio.run(_run_smoke_test())