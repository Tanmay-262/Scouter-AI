"""Adzuna Jobs API client (with disk cache and backoff) exposed as a LangChain @tool."""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool

from config import ADZUNA_MAX_RESULTS_PER_PAGE, MAX_TARGET_POSTINGS, SUPPORTED_COUNTRIES
from schemas import RawPosting

load_dotenv()

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
CACHE_DIR = Path(".cache/adzuna")
CACHE_TTL_SECONDS = 6 * 3600
MAX_HTTP_ATTEMPTS = 3


def _get_adzuna_credentials() -> tuple[str, str]:
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    if not app_id or not app_key:
        raise RuntimeError("Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.")
    return app_id, app_key


def _parse_predicted_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) == 1
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return False


def _cache_path(country: str, page: int, query_params: dict[str, Any]) -> Path:
    payload = json.dumps({"country": country, "page": page, "params": query_params}, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return CACHE_DIR / f"{country}_p{page}_{digest}.json"


def _read_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > CACHE_TTL_SECONDS:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_cache(path: Path, data: dict[str, Any]) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        pass


def _request_page_with_backoff(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Call Adzuna with exponential backoff on 429, 5xx, and transport timeouts."""
    last_exc: Exception | None = None
    for attempt in range(MAX_HTTP_ATTEMPTS):
        try:
            resp = client.get(url, params=params, timeout=15.0)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"Adzuna HTTP {resp.status_code}")
                time.sleep(1.5 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_exc = exc
            time.sleep(1.5 * (2**attempt))
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Adzuna HTTP {exc.response.status_code}") from exc

    raise RuntimeError(f"Adzuna request failed after {MAX_HTTP_ATTEMPTS} attempts: {last_exc}")


def _to_raw_posting(item: dict[str, Any]) -> RawPosting:
    company_obj = item.get("company") or {}
    location_obj = item.get("location") or {}
    category_obj = item.get("category") or {}
    return RawPosting(
        id=str(item.get("id", "")),
        title=str(item.get("title") or "").strip(),
        company=str(company_obj.get("display_name") or "Unknown").strip(),
        location=str(location_obj.get("display_name") or "").strip(),
        description=str(item.get("description") or "").strip(),
        created=item.get("created"),
        salary_min=item.get("salary_min"),
        salary_max=item.get("salary_max"),
        salary_is_predicted=_parse_predicted_flag(item.get("salary_is_predicted")),
        contract_time=item.get("contract_time"),
        contract_type=item.get("contract_type"),
        redirect_url=item.get("redirect_url"),
        category=category_obj.get("label"),
    )


def fetch_adzuna_search(
    what: str,
    country: str,
    where: str = "",
    what_or: str = "",
    max_days_old: int = 30,
    target_count: int = 100,
) -> dict[str, Any]:
    """Fetch paginated results from Adzuna without sorting by date (preserves relevance)."""
    country_norm = country.strip().lower()
    if country_norm not in SUPPORTED_COUNTRIES:
        return {
            "adzuna_total_count": None,
            "fetched_count": 0,
            "pages_fetched": 0,
            "cache_hits": 0,
            "postings": [],
            "error": f"Country '{country_norm}' is not supported by Adzuna.",
        }

    app_id, app_key = _get_adzuna_credentials()
    clamped_target = max(1, min(int(target_count), MAX_TARGET_POSTINGS))
    pages_needed = max(1, (clamped_target + ADZUNA_MAX_RESULTS_PER_PAGE - 1) // ADZUNA_MAX_RESULTS_PER_PAGE)

    base_query: dict[str, Any] = {
        "what": what.strip(),
        "max_days_old": max(1, min(int(max_days_old), 365)),
        "results_per_page": min(ADZUNA_MAX_RESULTS_PER_PAGE, clamped_target),
        "content-type": "application/json",
    }
    if where.strip():
        base_query["where"] = where.strip()
    if what_or.strip():
        base_query["what_or"] = what_or.strip()

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    adzuna_total_count: int | None = None
    pages_fetched = 0
    cache_hits = 0

    with httpx.Client() as client:
        for page in range(1, pages_needed + 1):
            c_path = _cache_path(country_norm, page, base_query)
            data = _read_cache(c_path)
            if data is not None:
                cache_hits += 1
            else:
                url = f"{ADZUNA_BASE_URL}/{country_norm}/search/{page}"
                params = {"app_id": app_id, "app_key": app_key, **base_query}
                data = _request_page_with_backoff(client, url, params)
                _write_cache(c_path, data)

            pages_fetched += 1
            if adzuna_total_count is None and isinstance(data.get("count"), int):
                adzuna_total_count = data["count"]

            results = data.get("results") or []
            if not results:
                break

            for item in results:
                posting = _to_raw_posting(item)
                if posting.id and posting.id not in seen_ids:
                    seen_ids.add(posting.id)
                    collected.append(posting.model_dump())
                    if len(collected) >= clamped_target:
                        break

            if len(collected) >= clamped_target or len(results) < base_query["results_per_page"]:
                break

    return {
        "adzuna_total_count": adzuna_total_count,
        "fetched_count": len(collected),
        "pages_fetched": pages_fetched,
        "cache_hits": cache_hits,
        "postings": collected,
        "error": None,
    }


@tool
def search_jobs(
    what: str,
    country: str,
    where: str = "",
    what_or: str = "",
    max_days_old: int = 30,
    target_count: int = 100,
) -> dict[str, Any]:
    """Search active job postings via the Adzuna Jobs API.

    Args:
        what: Primary job title or required keywords.
        country: Lowercase 2-letter Adzuna country code (e.g. 'in', 'us', 'gb').
        where: City, state, or region name; pass empty string for country-wide.
        what_or: Optional space-separated alternative title keywords.
        max_days_old: Maximum posting age in days (default 30).
        target_count: Target number of postings to fetch (10 to 250).
    """
    try:
        return fetch_adzuna_search(
            what=what,
            country=country,
            where=where,
            what_or=what_or,
            max_days_old=max_days_old,
            target_count=target_count,
        )
    except Exception as exc:  # noqa: BLE001 - return clean error payload rather than crashing graph
        return {
            "adzuna_total_count": None,
            "fetched_count": 0,
            "pages_fetched": 0,
            "cache_hits": 0,
            "postings": [],
            "error": str(exc),
        }
