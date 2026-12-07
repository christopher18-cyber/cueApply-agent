from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.state import CandidateProfile, TailoredApplication

load_dotenv()


def configure_windows_event_loop() -> None:
    """psycopg async requires SelectorEventLoop on Windows."""
    if sys.platform == "win32":
        import asyncio

        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def get_database_url() -> str:
    url = (os.getenv("DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is missing. Add it to your .env file (e.g. postgresql://user:pass@localhost:5432/cueapply)."
        )
    return url


@asynccontextmanager
async def get_db_conn() -> AsyncIterator[psycopg.AsyncConnection]:
    conn = await psycopg.AsyncConnection.connect(
        get_database_url(),
        autocommit=True,
        row_factory=dict_row,
    )
    try:
        yield conn
    finally:
        await conn.close()


async def init_db() -> None:
    """Create application tables if they do not exist."""
    async with get_db_conn() as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_profiles (
                candidate_id TEXT PRIMARY KEY,
                email TEXT NOT NULL,
                full_name TEXT NOT NULL,
                profile_data JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seen_jobs (
                candidate_id TEXT NOT NULL REFERENCES candidate_profiles(candidate_id) ON DELETE CASCADE,
                job_id TEXT NOT NULL,
                seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY (candidate_id, job_id)
            );
            """
        )
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                application_id TEXT PRIMARY KEY,
                candidate_id TEXT NOT NULL REFERENCES candidate_profiles(candidate_id) ON DELETE CASCADE,
                run_id TEXT,
                status TEXT NOT NULL,
                application_data JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )


async def upsert_candidate_profile(profile: CandidateProfile) -> None:
    """Called during user registration or profile updates."""
    async with get_db_conn() as conn:
        await conn.execute(
            """
            INSERT INTO candidate_profiles (candidate_id, email, full_name, profile_data, updated_at)
            VALUES (%s, %s, %s, %s, NOW())
            ON CONFLICT (candidate_id) DO UPDATE SET
                email = EXCLUDED.email,
                full_name = EXCLUDED.full_name,
                profile_data = EXCLUDED.profile_data,
                updated_at = NOW();
            """,
            (
                profile.candidate_id,
                profile.email,
                profile.full_name,
                Jsonb(profile.model_dump()),
            ),
        )


async def get_candidate_profile(candidate_id: str) -> CandidateProfile:
    async with get_db_conn() as conn:
        cur = await conn.execute(
            "SELECT profile_data FROM candidate_profiles WHERE candidate_id = %s;",
            (candidate_id,),
        )
        row = await cur.fetchone()
    if not row:
        raise ValueError(
            f"Candidate '{candidate_id}' not found in database. Complete registration or seed the profile first."
        )
    return CandidateProfile.model_validate(row["profile_data"])


async def get_seen_job_ids(candidate_id: str) -> set[str]:
    async with get_db_conn() as conn:
        cur = await conn.execute(
            "SELECT job_id FROM seen_jobs WHERE candidate_id = %s;",
            (candidate_id,),
        )
        rows = await cur.fetchall()
    return {r["job_id"] for r in rows}


async def mark_jobs_seen(candidate_id: str, job_ids: list[str]) -> None:
    if not job_ids:
        return
    async with get_db_conn() as conn:
        async with conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO seen_jobs (candidate_id, job_id)
                VALUES (%s, %s)
                ON CONFLICT (candidate_id, job_id) DO NOTHING;
                """,
                [(candidate_id, jid) for jid in job_ids],
            )


async def save_applications(
    candidate_id: str, run_id: str | None, apps: list[TailoredApplication]
) -> None:
    if not apps:
        return
    async with get_db_conn() as conn:
        async with conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO applications (application_id, candidate_id, run_id, status, application_data, updated_at)
                VALUES (%s, %s, %s, %s, %s, NOW())
                ON CONFLICT (application_id) DO UPDATE SET
                    run_id = EXCLUDED.run_id,
                    status = EXCLUDED.status,
                    application_data = EXCLUDED.application_data,
                    updated_at = NOW();
                """,
                [
                    (
                        app.application_id,
                        candidate_id,
                        run_id,
                        app.status.value,
                        Jsonb(app.model_dump()),
                    )
                    for app in apps
                ],
            )