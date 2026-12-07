from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from xhtml2pdf import pisa

from app.nodes.fetcher import load_candidate_profile
from app.state import (
    AgentState,
    ApplicationStatus,
    CandidateProfile,
    TailoredApplication,
)

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
TEMPLATES_DIR = APP_DIR / "templates"
OUTPUT_DIR = PROJECT_ROOT / "output" / "resumes"


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return cleaned[:40] or "resume"


def _merge_truthful_skills(
    profile: CandidateProfile, app_item: TailoredApplication
) -> list[str]:
    """Prioritize truthful candidate skills that match extracted ATS keywords, then remaining core skills."""
    candidate_pool = profile.core_skills + profile.secondary_skills
    pool_lookup = {s.lower(): s for s in candidate_pool}

    ordered: list[str] = []
    seen: set[str] = set()

    for kw in app_item.extracted_keywords:
        canonical = pool_lookup.get(kw.strip().lower())
        if canonical and canonical.lower() not in seen:
            ordered.append(canonical)
            seen.add(canonical.lower())

    for skill in profile.core_skills:
        if skill.lower() not in seen:
            ordered.append(skill)
            seen.add(skill.lower())

    return ordered


def _render_html_to_pdf_sync(html_content: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as pdf_file:
        status = pisa.CreatePDF(src=html_content, dest=pdf_file, encoding="utf-8")
    if status.err:
        raise RuntimeError(f"xhtml2pdf reported {status.err} rendering error(s)")


async def _generate_application_pdf(
    env: Environment,
    profile: CandidateProfile,
    app_item: TailoredApplication,
) -> TailoredApplication:
    version = app_item.revision_count + 1
    filename = (
        f"{_slugify(profile.full_name)}_"
        f"{_slugify(app_item.job.company)}_"
        f"{app_item.application_id}_v{version}.pdf"
    )
    target_path = OUTPUT_DIR / filename

    # Skip re-rendering if this exact revision already exists on disk
    if app_item.pdf_path == str(target_path) and target_path.exists():
        return app_item

    template = env.get_template("resume.html")
    html_content = template.render(
        profile=profile,
        app=app_item,
        merged_skills=_merge_truthful_skills(profile, app_item),
    )

    await asyncio.to_thread(_render_html_to_pdf_sync, html_content, target_path)

    return app_item.model_copy(
        update={
            "pdf_path": str(target_path),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )


async def pdf_maker_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 3 node: render tailored resume drafts into ATS-friendly PDFs."""
    raw_apps = state.get("tailored_applications") or []
    if not raw_apps:
        return {"tailored_applications": [], "errors": ["[pdf_maker] no tailored_applications in state"]}

    profile = load_candidate_profile(state)
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "xml"]),
    )

    updated_apps: list[TailoredApplication] = []
    errors: list[str] = []

    for raw in raw_apps:
        app_item = TailoredApplication.model_validate(raw)
        if app_item.status == ApplicationStatus.REJECTED:
            updated_apps.append(app_item)
            continue

        try:
            rendered = await _generate_application_pdf(env, profile, app_item)
            updated_apps.append(rendered)
        except Exception as exc:
            errors.append(
                f"[pdf_maker] failed for {app_item.job.title} @ {app_item.job.company}: {exc}"
            )
            updated_apps.append(app_item)

    return {
        "tailored_applications": [a.model_dump() for a in updated_apps],
        "errors": errors,
    }


async def _run_smoke_test() -> None:
    from app.nodes.fetcher import fetch_jobs_node
    from app.nodes.tailor import tailor_resumes_node

    print("1. Fetching top matched job...")
    fetch_state = await fetch_jobs_node({})
    top_one = fetch_state["matched_jobs"][:1]

    print("2. Tailoring resume via NVIDIA NIM...")
    tailor_state = await tailor_resumes_node(
        {
            "candidate_profile": fetch_state["candidate_profile"],
            "matched_jobs": top_one,
        }
    )

    print("3. Rendering ATS PDF via Jinja2 + xhtml2pdf...")
    pdf_state = await pdf_maker_node(
        {
            "candidate_profile": fetch_state["candidate_profile"],
            "tailored_applications": tailor_state["tailored_applications"],
        }
    )

    if pdf_state["errors"]:
        print("\nErrors:")
        for err in pdf_state["errors"]:
            print(f"  - {err}")

    for app_item in pdf_state["tailored_applications"]:
        print(f"\n✓ Generated PDF: {app_item['pdf_path']}")


if __name__ == "__main__":
    asyncio.run(_run_smoke_test())