"""Turn a pasted job link or pasted job text into a JobPosting."""
from __future__ import annotations

import hashlib
import ipaddress
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from app.state import JobPosting

MAX_PAGE_BYTES = 2_000_000
MIN_TEXT_LENGTH = 200
CANT_READ = (
    "We could not read that page. Many job sites need a login. "
    "Paste the job description text instead."
)


class JobImportError(ValueError):
    pass


def _assert_public_url(url: str) -> None:
    """Block links that point at this computer or a private network."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise JobImportError("Enter a full link that starts with http:// or https://")
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(parsed.hostname, None)}
    except socket.gaierror as exc:
        raise JobImportError(CANT_READ) from exc
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global:
            raise JobImportError("That link is not a public website.")


async def _fetch_page(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CueApply/1.0)"}
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False, headers=headers) as client:
        for _ in range(4):  # follow a few redirects, checking each one
            _assert_public_url(url)
            resp = await client.get(url)
            if resp.is_redirect and resp.headers.get("location"):
                url = urljoin(url, resp.headers["location"])
                continue
            resp.raise_for_status()
            return resp.text[:MAX_PAGE_BYTES]
    raise JobImportError(CANT_READ)


def _read_page(html: str, url: str) -> tuple[str, str, str]:
    soup = BeautifulSoup(html, "html.parser")

    def meta(prop: str) -> str:
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
        return (tag.get("content") or "").strip() if tag else ""

    title = meta("og:title") or (soup.title.get_text(strip=True) if soup.title else "")
    company = meta("og:site_name") or (urlparse(url).hostname or "").removeprefix("www.")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ", strip=True).split())
    return title, company, text


async def build_manual_job(
    url: Optional[str],
    text: Optional[str],
    title: Optional[str],
    company: Optional[str],
) -> JobPosting:
    url = (url or "").strip()
    text = " ".join((text or "").split())
    page_title, page_company, page_text = "", "", ""

    if url:
        try:
            html = await _fetch_page(url)
            page_title, page_company, page_text = _read_page(html, url)
        except JobImportError:
            if len(text) < MIN_TEXT_LENGTH:
                raise
        except httpx.HTTPError as exc:
            if len(text) < MIN_TEXT_LENGTH:
                raise JobImportError(CANT_READ) from exc

    description = text if len(text) >= MIN_TEXT_LENGTH else page_text
    if len(description) < MIN_TEXT_LENGTH:
        raise JobImportError(
            CANT_READ if url else "Paste the full job description, or a link to it."
        )

    fingerprint = url or description[:300]
    return JobPosting(
        job_id=hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:16],
        source="manual",
        title=(title or "").strip() or page_title or "Role from your link",
        company=(company or "").strip() or page_company or "Company",
        location="See job post",
        url=url or "https://",
        description=description,
    )