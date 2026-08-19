from __future__ import annotations

import os
import time
from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd
import requests

SEARCH_URL = "https://api.github.com/search/issues"


def fetch_weekly_issue_counts(
    repositories: Iterable[str],
    weeks: int = 52,
    end_date: date | None = None,
    token: str | None = None,
    pause_seconds: float = 2.1,
) -> pd.DataFrame:
    """Fetch public issue counts from GitHub's Search API.

    A token is optional but strongly recommended because GitHub applies a much
    lower search rate limit to unauthenticated requests.
    """
    if weeks < 1:
        raise ValueError("weeks must be positive")
    end = end_date or date.today()
    start = end - timedelta(weeks=weeks)
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    auth_token = token or os.getenv("GITHUB_TOKEN")
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    rows = []
    with requests.Session() as session:
        for repository in repositories:
            if repository.count("/") != 1:
                raise ValueError(f"Expected owner/repository, got {repository!r}")
            for week in range(weeks):
                week_start = start + timedelta(weeks=week)
                week_end = week_start + timedelta(days=6)
                response = session.get(
                    SEARCH_URL,
                    headers=headers,
                    params={
                        "q": (
                            f"repo:{repository} is:issue "
                            f"created:{week_start.isoformat()}..{week_end.isoformat()}"
                        ),
                        "per_page": 1,
                    },
                    timeout=30,
                )
                response.raise_for_status()
                rows.append(
                    {
                        "repository": repository,
                        "week_start": week_start.isoformat(),
                        "issues_created": response.json()["total_count"],
                    }
                )
                time.sleep(pause_seconds)
    return pd.DataFrame(rows)
