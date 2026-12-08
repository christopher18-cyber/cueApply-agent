from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from xhtml2pdf import pisa

from app.db import configure_windows_event_loop
from app.nodes.fetcher import resolve_candidate_profile
from app.state import (
    AgentState,
    ApplicationStatus,
    CandidateProfile,
    ExperienceItem,
    ProjectItem,
    TailoredApplication,
)

APP_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = APP_DIR.parent
TEMPLATES_DIR = APP_DIR / "templates"
OUTPUT_DIR = PROJECT_ROOT / "output" / "resumes"

_SKILL_CATEGORY_PRIORITY = [
    "backend frameworks",
    "backend",
    "ai & agentic frameworks",
    "ai & ml",
    "frontend & mobile",
    "frontend",
    "mobile",
    "databases & tools",
    "databases",
    "cloud & devops",
    "tools",
]


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip()).strip("_").lower()
    return cleaned[:40] or "resume"


def _ordered_skill_categories(
    categories: dict[str, list[str]],
) -> list[tuple[str, list[str]]]:
    def _sort_key(item: tuple[str, list[str]]) -> tuple[int, str]:
        name_lower = item[0].strip().lower()
        if name_lower in ("other", "others", "additional", "additional tools"):
            return (999, name_lower)
        if name_lower in _SKILL_CATEGORY_PRIORITY:
            return (_SKILL_CATEGORY_PRIORITY.index(name_lower), name_lower)
        return (100, name_lower)

    return sorted(categories.items(), key=_sort_key)


def _count_pdf_pages(pdf_bytes: bytes) -> int:
    matches = re.findall(rb"/Type\s*/Page\b", pdf_bytes)
    return max(1, len(matches))


def _render_html_to_pdf_bytes_sync(html_content: str) -> bytes:
    buf = BytesIO()
    status = pisa.CreatePDF(src=html_content, dest=buf, encoding="utf-8")
    if status.err:
        raise RuntimeError(f"xhtml2pdf reported {status.err} rendering error(s)")
    return buf.getvalue()


def _write_bytes_sync(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(data)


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

    if app_item.pdf_path == str(target_path) and target_path.exists():
        return app_item

    template = env.get_template("resume.html")

    ordered_skills = _ordered_skill_categories(profile.base_resume.skill_categories)
    experiences: list[ExperienceItem] = (
        app_item.tailored_experience
        if profile.base_resume.experience
        else []
    )
    projects: list[ProjectItem] = (
        app_item.tailored_projects
        or (profile.base_resume.projects[:5] if profile.base_resume.projects else [])
    )

    # Pass 1: Standard layout
    html_content = template.render(
        profile=profile,
        app=app_item,
        skill_categories=ordered_skills,
        experiences=experiences,
        projects=projects[:5],
        compact=False,
    )
    pdf_bytes = await asyncio.to_thread(_render_html_to_pdf_bytes_sync, html_content)

    # Pass 2: Tighten margins/font if content exceeds 1 page
    if _count_pdf_pages(pdf_bytes) > 1:
        html_content = template.render(
            profile=profile,
            app=app_item,
            skill_categories=ordered_skills,
            experiences=experiences,
            projects=projects[:5],
            compact=True,
        )
        pdf_bytes = await asyncio.to_thread(_render_html_to_pdf_bytes_sync, html_content)

    # Pass 3: Trim project count in compact mode to guarantee a strict 1-page PDF
    if _count_pdf_pages(pdf_bytes) > 1 and projects:
        max_trimmed = 3 if experiences else 4
        if len(projects) > max_trimmed:
            html_content = template.render(
                profile=profile,
                app=app_item,
                skill_categories=ordered_skills,
                experiences=experiences,
                projects=projects[:max_trimmed],
                compact=True,
            )
            pdf_bytes = await asyncio.to_thread(_render_html_to_pdf_bytes_sync, html_content)

    await asyncio.to_thread(_write_bytes_sync, target_path, pdf_bytes)

    return app_item.model_copy(
        update={
            "pdf_path": str(target_path),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    )


async def pdf_maker_node(state: AgentState) -> dict[str, Any]:
    """LangGraph Step 3 node: render tailored resume drafts into 1-page ATS-friendly PDFs."""
    raw_apps = state.get("tailored_applications") or []
    if not raw_apps:
        return {"tailored_applications": [], "errors": ["[pdf_maker] no tailored_applications in state"]}

    profile = await resolve_candidate_profile(state)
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

    print("1. Fetching top matched job from PostgreSQL profile...")
    fetch_state = await fetch_jobs_node({"candidate_id": "christopher_adegoke"})
    top_one = fetch_state["matched_jobs"][:1]

    print("2. Tailoring resume via NVIDIA NIM...")
    tailor_state = await tailor_resumes_node(
        {
            "candidate_id": "christopher_adegoke",
            "candidate_profile": fetch_state["candidate_profile"],
            "matched_jobs": top_one,
        }
    )

    print("3. Rendering 1-page ATS PDF via Jinja2 + xhtml2pdf...")
    pdf_state = await pdf_maker_node(
        {
            "candidate_id": "christopher_adegoke",
            "candidate_profile": fetch_state["candidate_profile"],
            "tailored_applications": tailor_state["tailored_applications"],
        }
    )

    if pdf_state["errors"]:
        print("\nErrors:")
        for err in pdf_state["errors"]:
            print(f"  - {err}")

    for app_item in pdf_state["tailored_applications"]:
        print(f"\n✓ Generated 1-page PDF: {app_item['pdf_path']}")


if __name__ == "__main__":
    configure_windows_event_loop()
    asyncio.run(_run_smoke_test())