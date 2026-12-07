from __future__ import annotations
import operator
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Optional, TypedDict

from pydantic import BaseModel, Field

class ApplicationStatus(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    NEEDS_REVISION = "NEEDS_REVISION"
    APPROVED = "APPROVED"
    SUBMITTED = "SUBMITTED"
    REJECTED = "REJECTED"

class ExperienceItem(BaseModel):
    title: str
    company: str
    period: str
    bullets: list[str] = Field(default_factory=list)

class EducationItem(BaseModel):
    degree: str
    institution: str
    year: str

class BaseResume(BaseModel):
    summary: str
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)

class CandidateProfile(BaseModel):
    candidate_id: str
    full_name: str
    email: str
    location: str = "Remote"
    remote_only: bool = True
    target_roles: list[str] = Field(default_factory=list)
    core_skills: list[str] = Field(default_factory=list)
    secondary_skills: list[str] = Field(default_factory=list)
    excluded_keywords: list[str] = Field(default_factory=list)
    min_match_score: float = 0.2
    max_daily_jobs: int = 5
    base_resume: BaseResume

class JobPosting(BaseModel):
    job_id:str
    source: str
    title: str
    company: str
    location: str = "Remote"
    url: str
    description: str
    published_at: Optional[str] = None
    match_score: float = 0.0
    matched_skills: list[str] = Field(default_factory=list)
    matched_role: Optional[str] = None


class TailoredApplication(BaseModel):
    application_id: str
    job: JobPosting
    extracted_keywords: list[str] = Field(default_factory=list)
    tailored_summary: str = ""
    tailored_experience: list[ExperienceItem] = Field(default_factory=list)
    pdf_path: Optional[str] = None
    status: ApplicationStatus = ApplicationStatus.PENDING_REVIEW
    reviewer_notes: Optional[str] = None
    reviewer_count: int = 0
    updated_at: str = Field(
        default_factory= lambda: datetime.now(timezone.utc).isoformat()
    )


class AgentState(TypedDict, total=False):
    run_id: str
    candidate_profile: dict[str,Any]
    seen_job_ids: list[str]
    raw_jobs: list[dict[str,Any]]
    matched_jobs: list[dict[str, Any]]
    tailored_applications: list[dict[str, Any]]
    approval_decisions: dict[str,Any]
    errors: Annotated[list[str], operator.add]