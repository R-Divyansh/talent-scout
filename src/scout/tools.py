"""The Adzuna jobs API, wrapped as a LangChain tool, plus helpers to dedupe and judge relevance."""
import os
import re

import httpx
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
SUPPORTED_COUNTRIES = {
    "at", "au", "be", "br", "ca", "ch", "de", "es", "fr",
    "gb", "in", "it", "mx", "nl", "nz", "pl", "sg", "us", "za",
}
RESULTS_PER_PAGE = 50   # Adzuna's maximum
MAX_PAGES = 3           # hard cap, whatever the model asks for (protects our rate limit)


class RetryableAdzunaError(Exception):
    """Errors worth retrying: timeouts, network errors, HTTP 429 and 5xx."""


@retry(
    retry=retry_if_exception_type(RetryableAdzunaError),
    stop=stop_after_attempt(4),                          # 1 try + 3 retries
    wait=wait_exponential(multiplier=1, min=1, max=8),   # waits 1s, 2s, 4s ...
    reraise=True,                                        # after the last try, raise the real error
)
def _fetch_page(country: str, page: int, params: dict) -> dict:
    """One HTTP call to Adzuna. Retried with exponential backoff on transient errors."""
    url = f"{ADZUNA_BASE}/{country}/search/{page}"
    try:
        resp = httpx.get(url, params=params, timeout=15.0)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise RetryableAdzunaError(f"network problem: {type(exc).__name__}") from exc
    if resp.status_code == 429 or resp.status_code >= 500:
        raise RetryableAdzunaError(f"HTTP {resp.status_code}")
    resp.raise_for_status()   # other 4xx (bad key, bad params) are NOT retried
    return resp.json()


def _slim(job: dict) -> dict:
    """Keep only the fields we need, in a flat shape. Smaller state, cheaper prompts."""
    title = re.sub(r"<[^>]+>", "", job.get("title") or "")   # Adzuna wraps matches in <strong> tags
    return {
        "id": str(job.get("id", "")),
        "title": title.strip(),
        "company": (job.get("company") or {}).get("display_name", "") or "",
        "location": (job.get("location") or {}).get("display_name", "") or "",
        "salary_min": job.get("salary_min"),
        "salary_max": job.get("salary_max"),
        # Adzuna sends "1" when the salary is its own estimate, not the employer's.
        "salary_is_predicted": str(job.get("salary_is_predicted", "0")) == "1",
        "created": job.get("created"),
        "contract_time": job.get("contract_time"),
        "description": (job.get("description") or "")[:1500],   # truncated to protect the context window
        "url": job.get("redirect_url"),
    }


@tool
def search_jobs(
    what: str,
    where: str,
    country: str,
    max_days_old: int = 30,
    pages: int = 2,
    full_time: bool = False,
) -> dict:
    """Search real job postings on the Adzuna jobs API.

    Args:
        what: Job title or keywords, e.g. 'Data Analyst'.
        where: Location, e.g. 'Bangalore' or 'Texas'. Use '' for the whole country.
        country: Adzuna country code, lowercase (in, us, gb, ca, au, de, fr, sg ...).
        max_days_old: Only return postings created in the last N days.
        pages: How many pages of 50 results to fetch (1 to 3).
        full_time: If true, only full-time jobs.

    Returns a dict with: ok (bool), postings (list), error (str or None).
    It never raises: failures come back as data so the agent can carry on.
    """
    country = country.lower().strip()
    if country not in SUPPORTED_COUNTRIES:
        return {"ok": False, "postings": [], "error": f"Unsupported country code '{country}'."}
    if not os.getenv("ADZUNA_APP_ID") or not os.getenv("ADZUNA_APP_KEY"):
        return {"ok": False, "postings": [], "error": "Adzuna keys missing in .env."}

    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "results_per_page": RESULTS_PER_PAGE,
        "what": what,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if where:
        params["where"] = where
    if full_time:
        params["full_time"] = 1

    postings: list[dict] = []
    error = None
    for page in range(1, min(max(pages, 1), MAX_PAGES) + 1):
        try:
            data = _fetch_page(country, page, params)
        except RetryableAdzunaError as exc:
            error = f"Adzuna still failing after retries on page {page}: {exc}"
            break
        except httpx.HTTPStatusError as exc:
            # Only the status code is reported. The full exception text contains
            # the URL, and the URL contains our app_key. Never leak that.
            error = f"Adzuna rejected the request (HTTP {exc.response.status_code})."
            break
        results = data.get("results", [])
        postings.extend(_slim(job) for job in results)
        if len(results) < RESULTS_PER_PAGE:   # last page reached
            break

    return {"ok": bool(postings) or error is None, "postings": postings, "error": error}


# ---------- plain helpers (not tools) ----------

def _normalise(text: str) -> str:
    """Lowercase, remove punctuation, collapse spaces: 'Sr. Data  Analyst!' -> 'sr data analyst'."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())).strip()


def dedupe_postings(postings: list[dict]) -> list[dict]:
    """Remove duplicates by Adzuna id AND by (title + company + location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    unique = []
    for p in postings:
        key = (_normalise(p["title"]), _normalise(p["company"]), _normalise(p["location"]))
        if (p["id"] and p["id"] in seen_ids) or key in seen_keys:
            continue
        seen_ids.add(p["id"])
        seen_keys.add(key)
        unique.append(p)
    return unique


_SENIORITY_WORDS = {"senior", "sr", "junior", "jr", "lead", "principal", "staff", "associate", "i", "ii", "iii"}


def is_title_relevant(posting: dict, title_variants: list[str]) -> bool:
    """Cheap first-pass relevance check: does the posting title contain ALL the words of any title variant?

    Phase 2 adds an LLM check (PostingExtract.is_relevant) on top of this.
    """
    title_words = set(_normalise(posting["title"]).split())
    for variant in title_variants:
        needed = set(_normalise(variant).split()) - _SENIORITY_WORDS
        if needed and needed <= title_words:
            return True
    return False