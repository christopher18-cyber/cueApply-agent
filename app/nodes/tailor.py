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

from app.nodes.fetcher import resolve_candidate_profile
from app.state import (
    AgentState,
    ApplicationStatus,
    CandidateProfile,
    ExperienceItem,
    JobPosting,
    ProjectItem,
    TailoredApplication,
)

load_dotenv()

NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_MODELS_URL = "https://integrate.api.nvidia.com/v1/models"
DEFAULT_NVIDIA_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

_SKIP_KEYWORDS = (
    "embed", "guard", "safety", "retriever", "parse",
    "reason2", "cosmos", "nvclip", "translate", "pii",
    "detector", "calibration", "decider", "starcoder",
    "1t-", "550b", "omni", "-vl-",
)
_PREFERRED_LIVE_MODELS = (
    "nvidia/nemotron-3.5-bolt-e4b",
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
    tailored_projects: list[ProjectItem] = Field(
        default_factory=list,
        description="Top 4 to 5 most relevant projects selected and tailored from base_resume.projects."
    )
    tailored_experience: list[ExperienceItem] = Field(
        default_factory=list,
        description="Tailored work experience items from base_resume.experience. Must be [] if experience is empty."
    )


PROMPT_INSTRUCTIONS = """You are an expert technical resume strategist and ATS optimization specialist.
Tailor the candidate's resume for the target job posting.

STRICT RULES:
1. SOURCE OF TRUTH ONLY: Never invent employers, job titles, "Project Lead", dates, metrics, or technologies absent from the candidate's profile.
   - If `experience` is empty ([]), you MUST return `"tailored_experience": []` and present ONLY their real `projects`.
   - If `projects` is empty ([]), return `"tailored_projects": []` and tailor ONLY their `experience`.
   - If both are present, tailor both while keeping total content concise enough for 1 page.
2. STRICT 1-PAGE BUDGET: Select and rank the TOP 4 to 5 most relevant projects for the target job (omit less relevant ones so the entire resume fits cleanly on 1 single page). Keep exact project names and 2-3 crisp action bullets (max 22 words each) per project.
3. ATS ALIGNMENT: Extract 8-12 concrete technical keywords/phrases from the job posting and weave matching truthful keywords naturally into the summary and bullets.
4. JOB POST IS NOT EVIDENCE: The job posting only decides which real facts to highlight. Never copy its duties, industry, seniority or responsibilities (such as leading a team) into the resume as things the candidate has done. Avoid "proven", "expert" and "extensive".
5. REVISION HANDLING: If reviewer notes are provided, satisfy every note while staying 100% factual and within 1 page.
6. OUTPUT FORMAT: Return ONLY raw JSON (no markdown fences, no commentary) using this exact structure:
{
  "extracted_keywords": ["keyword1", "keyword2"],
  "tailored_summary": "2-3 sentence summary...",
  "tailored_projects": [
    {
      "name": "Exact Project Name",
      "tech_stack": ["Tech1", "Tech2"],
      "bullets": ["Action bullet 1", "Action bullet 2"]
    }
  ],
  "tailored_experience": []
}"""


class FactCheckOutput(BaseModel):
    unsupported_claims: list[str] = Field(default_factory=list)


FACT_CHECK_INSTRUCTIONS = """You are a strict resume fact checker.
Compare every claim in the DRAFT with the CANDIDATE PROFILE, which is the only evidence.
List each claim the profile does not support: invented duties, industry experience, leadership,
seniority, metrics or technologies. Rewording a fact the profile states is allowed.
Return ONLY raw JSON: {"unsupported_claims": ["short description of each problem"]}
Return {"unsupported_claims": []} if everything is supported."""


async def _fact_check(
    client: httpx.AsyncClient,
    api_key: str,
    candidate_models: list[str],
    profile: CandidateProfile,
    draft: TailoredResumeOutput,
) -> list[str]:
    prompt = (
        f"{FACT_CHECK_INSTRUCTIONS}\n\n"
        f"CANDIDATE PROFILE:\n{profile.model_dump_json(include={'core_skills', 'secondary_skills', 'base_resume'})}\n\n"
        f"DRAFT:\n{draft.model_dump_json(exclude={'extracted_keywords'})}"
    )
    result = await _invoke_nim_with_fallback(
        client, api_key, candidate_models, prompt, FactCheckOutput
    )
    return result.unsupported_claims


def _keep_real_projects(
    profile: CandidateProfile, projects: list[ProjectItem]
) -> list[ProjectItem]:
    """Drop projects and technologies that are not in the profile."""
    real = {p.name.strip().lower(): p for p in profile.base_resume.projects}
    kept: list[ProjectItem] = []
    for project in projects:
        source = real.get(project.name.strip().lower())
        if source is None:
            continue
        allowed = {t.lower() for t in source.tech_stack}
        stack = [t for t in project.tech_stack if t.lower() in allowed]
        kept.append(project.model_copy(update={"tech_stack": stack or source.tech_stack}))
    return kept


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
        "base_summary": profile.base_resume.summary,
        "projects": [p.model_dump() for p in profile.base_resume.projects],
        "experience": [e.model_dump() for e in profile.base_resume.experience],
    }
    return (
        f"{PROMPT_INSTRUCTIONS}\n\n"
        f"TARGET JOB:\n"
        f"- Title: {job.title}\n"
        f"- Company: {job.company}\n"
        f"- Location: {job.location}\n"
        f"- Pre-matched Skills: {', '.join(job.matched_skills) or 'None'}\n"
        f"- Description:\n{job.description[:2200]}\n\n"
        f"CANDIDATE PROFILE (SOURCE OF TRUTH):\n"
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
        "tailored_projects": [p.model_dump() for p in existing_app.tailored_projects],
        "tailored_experience": [e.model_dump() for e in existing_app.tailored_experience],
    }
    source_of_truth = {
        "core_skills": profile.core_skills,
        "secondary_skills": profile.secondary_skills,
        "projects": [p.model_dump() for p in profile.base_resume.projects],
        "experience": [e.model_dump() for e in profile.base_resume.experience],
    }
    return (
        f"{PROMPT_INSTRUCTIONS}\n\n"
        f"REVISION REQUEST FOR: {job.title} @ {job.company}\n"
        f"REVIEWER NOTES (MUST ADDRESS): {existing_app.reviewer_notes or 'Refine clarity and keep strictly 1 page.'}\n\n"
        f"CURRENT DRAFT TO REVISE:\n"
        f"{json.dumps(current_draft, indent=2)}\n\n"
        f"FACTUAL CANDIDATE DATA (SOURCE OF TRUTH):\n"
        f"{json.dumps(source_of_truth, indent=2)}\n\n"
        f"Respond with ONLY the valid JSON object."
    )


async def _invoke_nim_with_fallback(
    client: httpx.AsyncClient,
    api_key: str,
    candidate_models: list[str],
    prompt: str,
    output_type: type[BaseModel] = TailoredResumeOutput,
) -> Any:
    attempt_errors: list[str] = []
    for model_name in candidate_models[:4]:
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
                    "max_tokens": 8192,  # CHANGED: was 4096
                    "stream": False,
                    # CHANGED: Nemotron thinks by default and can use up every token before answering
                    **(
                        {"chat_template_kwargs": {"enable_thinking": False}}
                        if "nemotron" in model_name
                        else {}
                    ),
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
                err = f"[{model_name}] empty content (finish_reason={choice.get('finish_reason')})"
                print(f"      Failed: {err}")
                attempt_errors.append(err)
                continue

            parsed = output_type.model_validate_json(json_payload)
            print(f"   ✓ {output_type.__name__} from {model_name}")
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

    # CHANGED: check the draft, rewrite it once if needed, then check again
    try:
        claims = await _fact_check(client, api_key, candidate_models, profile, result)
        if claims:
            result = await _invoke_nim_with_fallback(
                client,
                api_key,
                candidate_models,
                f"{prompt}\n\nYOUR PREVIOUS DRAFT:\n{result.model_dump_json()}\n\n"
                f"Remove or correct these unsupported claims:\n- " + "\n- ".join(claims),
            )
            claims = await _fact_check(client, api_key, candidate_models, profile, result)
    except Exception:
        claims = ["The automatic fact check did not finish. Check this resume carefully."]
    now_iso = datetime.now(timezone.utc).isoformat()

    # Hard guardrails: never output sections absent from the candidate's registered profile
    final_projects = _keep_real_projects(profile, result.tailored_projects)[:5]
    final_experience = (
        result.tailored_experience if profile.base_resume.experience else []
    )

    if is_revision and existing_app is not None:
        return existing_app.model_copy(
            update={
                "extracted_keywords": result.extracted_keywords,
                "tailored_summary": result.tailored_summary,
                "tailored_projects": final_projects,
                "tailored_experience": final_experience,
                "unsupported_claims": claims,
                "status": ApplicationStatus.PENDING_REVIEW,
                "revision_count": existing_app.revision_count + 1,
                "updated_at": now_iso,
            }
        )

    return TailoredApplication(
        application_id=f"app_{profile.candidate_id}_{job.job_id}",
        job=job,
        extracted_keywords=result.extracted_keywords,
        tailored_summary=result.tailored_summary,
        tailored_projects=final_projects,
        tailored_experience=final_experience,
        unsupported_claims=claims,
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

    profile = await resolve_candidate_profile(state)
    existing_raw = state.get("tailored_applications") or []
    errors: list[str] = []

    timeout = httpx.Timeout(180.0, connect=20.0)  # CHANGED: was 45s and 10s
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