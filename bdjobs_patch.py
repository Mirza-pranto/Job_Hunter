from __future__ import annotations

import time
from typing import Any

import httpx
import pandas as pd
from bs4 import BeautifulSoup


LIST_API_URL = "https://api.bdjobs.com/Jobs/api/JobSearch/GetJobSearch"
DETAIL_API_URL = "https://gateway.bdjobs.com/jobapply/api/JobSubsystem/Job-Details"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://bdjobs.com/h/jobs/",
}
RESULT_COLUMNS = ["title", "company", "location", "job_url", "description", "source"]


def _plain_text(html: str) -> str:
    return BeautifulSoup(html or "", "html.parser").get_text(
        separator="\n", strip=True
    )


def _full_description(
    client: httpx.Client, job_id: str, job_lang: Any, fallback: str
) -> str:
    try:
        response = client.get(
            DETAIL_API_URL,
            params={"jobId": job_id, "ln": job_lang},
        )
        response.raise_for_status()
        records = response.json().get("data", [])
        description = records[0].get("JobDescription") if records else None
        return _plain_text(description) if description else fallback
    except Exception:
        return fallback


def scrape_bdjobs(search_term: str, results_wanted: int = 15) -> pd.DataFrame:
    records: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    page = 1

    with httpx.Client(
        headers=REQUEST_HEADERS,
        follow_redirects=True,
        timeout=60.0,
    ) as client:
        while len(records) < results_wanted:
            response = client.get(
                LIST_API_URL,
                params={
                    "keyword": search_term,
                    "pg": page,
                    "rpp": 50,
                    "isPro": "0",
                    "ToggleJobs": "true",
                },
            )
            response.raise_for_status()
            payload = response.json()
            page_records = payload.get("premiumData", []) + payload.get("data", [])
            if not page_records:
                break

            for item in page_records:
                job_id = str(item.get("Jobid", "")).strip()
                if not job_id or job_id in seen_ids:
                    continue
                seen_ids.add(job_id)

                snippet = item.get("jobDescription") or item.get("eduRec") or ""
                if records:
                    time.sleep(0.4)
                description = _full_description(
                    client, job_id, item.get("JobLang", "1"), snippet
                )
                records.append(
                    {
                        "title": item.get("jobTitle") or "",
                        "company": item.get("companyName") or "",
                        "location": item.get("location") or "",
                        "job_url": (
                            f"https://bdjobs.com/h/details/{job_id}"
                            f"?ln={item.get('JobLang', '1')}"
                        ),
                        "description": description,
                        "source": "bdjobs",
                    }
                )
                if len(records) >= results_wanted:
                    break

            page += 1

    return pd.DataFrame(records, columns=RESULT_COLUMNS)
