from __future__ import annotations

from pathlib import Path

import pandas as pd


def run() -> None:
    import plotly.express as px
    import streamlit as st

    project_root = Path(__file__).resolve().parents[2]
    data = pd.read_csv(project_root / "data/github_issue_counts.csv", parse_dates=["week_start"])
    metrics_path = project_root / "reports/model_metrics.csv"

    st.set_page_config(page_title="GitHub Forecasting", page_icon="📈", layout="wide")
    st.title("GitHub Repository Analytics & Forecasting")
    st.caption("A 104-week snapshot of public issue activity across 12 AI and data repositories")

    repository = st.selectbox("Repository", sorted(data["repository"].unique()))
    selected = data[data["repository"] == repository]
    left, middle, right = st.columns(3)
    left.metric("Observed weeks", f"{len(selected):,}")
    middle.metric("Issues created", f"{selected['issues_created'].sum():,}")
    right.metric("Weekly average", f"{selected['issues_created'].mean():.1f}")

    chart = px.line(
        selected,
        x="week_start",
        y="issues_created",
        title=f"Weekly issues — {repository}",
    )
    chart.update_layout(xaxis_title="Week", yaxis_title="Issues created")
    st.plotly_chart(chart, use_container_width=True)

    if metrics_path.exists():
        st.subheader("12-week holdout benchmark")
        metrics = pd.read_csv(metrics_path)
        repo_metrics = metrics[metrics["repository"] == repository].sort_values("mae")
        st.dataframe(repo_metrics, use_container_width=True, hide_index=True)
    else:
        st.info("Run `make benchmark` to generate model metrics.")
