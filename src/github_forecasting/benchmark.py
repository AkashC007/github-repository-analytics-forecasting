from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .models import MODEL_REGISTRY, benchmark_all, summarize_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark GitHub issue forecasting models")
    parser.add_argument("--input", type=Path, default=Path("data/github_issue_counts.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["seasonal-naive", "sarimax"],
        choices=sorted(MODEL_REGISTRY),
    )
    return parser.parse_args()


def render_summary_chart(summary: pd.DataFrame, output_path: Path) -> None:
    labels = {
        "prophet": "Prophet",
        "lstm": "LSTM",
        "sarimax": "SARIMAX",
        "seasonal-naive": "Seasonal naive",
    }
    plot_summary = summary.assign(display_model=summary["model"].map(labels))
    sns.set_theme(style="whitegrid", context="talk")
    figure, axis = plt.subplots(figsize=(8, 4.5))
    sns.barplot(
        data=plot_summary,
        x="display_model",
        y="mean_mae",
        hue="display_model",
        legend=False,
        palette="deep",
        ax=axis,
    )
    for container in axis.containers:
        axis.bar_label(container, fmt="%.1f", padding=4, fontsize=10)
    axis.set(title="12-Week Holdout Forecast Error", xlabel="Model", ylabel="Mean MAE")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run(input_path: Path, output_dir: Path, models: list[str], horizon: int) -> pd.DataFrame:
    data = pd.read_csv(input_path, parse_dates=["week_start"])
    metrics = benchmark_all(data, models=models, horizon=horizon)
    summary = summarize_metrics(metrics)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    render_summary_chart(summary, output_dir / "mae_comparison.png")
    return summary


def main() -> None:
    args = parse_args()
    summary = run(args.input, args.output_dir, args.models, args.horizon)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
