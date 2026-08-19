import numpy as np
import pandas as pd

from github_forecasting.models import (
    benchmark_all,
    mean_absolute_error,
    seasonal_naive_forecast,
    summarize_metrics,
)


def fixture_frame() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=64, freq="7D")
    rows = []
    for repository, offset in [("example/alpha", 0), ("example/beta", 5)]:
        values = 20 + offset + 4 * np.sin(np.arange(64) * 2 * np.pi / 13)
        rows.extend(
            {
                "repository": repository,
                "week_start": week,
                "issues_created": round(value),
            }
            for week, value in zip(dates, values, strict=True)
        )
    return pd.DataFrame(rows)


def test_mean_absolute_error() -> None:
    assert mean_absolute_error([1, 2, 3], [2, 2, 1]) == 1.0


def test_seasonal_naive_repeats_last_season() -> None:
    series = pd.Series(range(20), dtype=float)
    assert seasonal_naive_forecast(series, 4, season_length=3).tolist() == [17, 18, 19, 17]


def test_benchmark_and_summary_cover_each_repository() -> None:
    metrics = benchmark_all(fixture_frame(), models=["seasonal-naive"], horizon=8)
    assert set(metrics["repository"]) == {"example/alpha", "example/beta"}
    assert (metrics["mae"] >= 0).all()
    summary = summarize_metrics(metrics)
    assert summary.loc[0, "model"] == "seasonal-naive"
    assert summary.loc[0, "wins"] == 2
