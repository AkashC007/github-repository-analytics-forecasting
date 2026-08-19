from pathlib import Path

import pandas as pd


def test_snapshot_has_expected_coverage() -> None:
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "data/github_issue_counts.csv")
    assert data["repository"].nunique() == 12
    assert data.groupby("repository").size().eq(104).all()
    assert data["issues_created"].ge(0).all()
    assert not data.duplicated(["repository", "week_start"]).any()
