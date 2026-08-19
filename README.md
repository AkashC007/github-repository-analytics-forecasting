# GitHub Repository Analytics & Forecasting

> A reproducible Python platform for comparing issue-volume forecasts across
> open-source AI repositories and preparing issue text for vector search.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![CI](https://github.com/AkashC007/github-repository-analytics-forecasting/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

This repository presents the project in two complementary forms:

1. **[Original full-stack application](original_app/README.md)** — the React
   dashboard, Flask GitHub API, and 1,700+ line LSTM/Prophet/SARIMAX forecasting
   service from the academic project, sanitized and documented for public use.
2. **Reproducible analytics package** — a focused benchmark, Streamlit
   dashboard, tests, and optional Elasticsearch `dense_vector` integration.

The cleaned analytics package turns public GitHub activity into a weekly time
series and evaluates forecasting models on the same chronological holdout
window. The original application shows how the models were exposed through
microservices and consumed by an interactive React interface.

The committed snapshot contains **104 weeks × 12 repositories = 1,248 weekly
observations**. No credentials are required to reproduce the included
benchmark.

## What this demonstrates

- Full-stack delivery with React, Flask, REST APIs, and Docker Compose.
- An original forecasting service implementing LSTM, Prophet, and SARIMAX
  across issues, pull requests, commits, branches, releases, and contributors.
- Time-aware model evaluation with a 12-week holdout set.
- A seasonal-naive baseline and SARIMAX model in the default, lightweight run.
- Optional Prophet and TensorFlow LSTM adapters using the identical split and
  MAE calculation.
- A credential-free local vectorizer plus an optional sentence-transformer and
  Elasticsearch k-nearest-neighbor search path.
- Testable package structure, CI, dependency extras, environment-variable
  configuration, and a small interactive dashboard.

## Architecture

```mermaid
flowchart LR
    A["GitHub Search API"] --> B["Weekly issue-count snapshot"]
    B --> C["Chronological train/test split"]
    C --> D["Seasonal naive"]
    C --> E["SARIMAX"]
    C --> F["Prophet (optional)"]
    C --> G["LSTM (optional)"]
    D --> H["MAE benchmark"]
    E --> H
    F --> H
    G --> H
    B --> I["Streamlit dashboard"]
    J["GitHub issue text"] --> K["Embeddings"]
    K --> L["Elasticsearch dense_vector index"]
```

## Repositories in the snapshot

`elastic/elasticsearch`, `huggingface/transformers`, `langchain-ai/langchain`,
`langchain-ai/langgraph`, `microsoft/autogen`, `milvus-io/pymilvus`,
`ollama/ollama`, `openai/openai-cookbook`, `openai/openai-python`,
`pytorch/pytorch`, `scikit-learn/scikit-learn`, and `vllm-project/vllm`.

Each row is a Monday-to-Sunday count of newly created issues. The snapshot
covers the 104 complete weeks beginning August 19, 2024 and ending August 16,
2026; it was collected from GitHub on August 19, 2026.

## Benchmark results

The repository generates both per-repository metrics and an aggregate summary.
Lower MAE is better.

<!-- BENCHMARK_RESULTS_START -->

| Model | Mean MAE | Median MAE | Repository wins |
|---|---:|---:|---:|
| Prophet | **13.38** | 5.40 | 4 |
| LSTM | 15.12 | **4.57** | **5** |
| SARIMAX | 16.16 | 6.06 | 1 |
| Seasonal naive | 17.22 | 7.08 | 2 |

On this common 12-week holdout, Prophet has the lowest aggregate mean MAE—about
**17% lower than SARIMAX**—while LSTM has the lowest median MAE and wins five
of the twelve repository-level comparisons.

<!-- BENCHMARK_RESULTS_END -->

![Aggregate model MAE](reports/mae_comparison.png)

The exact winner is data- and split-dependent. The project reports measured
results rather than assuming that a more complex model must outperform a
baseline.

## Quick start

Python 3.11 or 3.12 is recommended.

```bash
git clone https://github.com/AkashC007/github-repository-analytics-forecasting.git
cd github-repository-analytics-forecasting

make setup
make check
make dashboard
```

If `python3` is not Python 3.11 or 3.12, select it explicitly, for example:
`make setup PYTHON_BOOTSTRAP=python3.12`.

Open the local URL shown by Streamlit, usually `http://localhost:8501`.

### Run every forecasting model

Prophet and TensorFlow are optional because they make the environment much
larger:

```bash
make setup-all
make benchmark-all
```

The benchmark writes:

- `reports/model_metrics.csv` — MAE for every repository/model pair;
- `reports/model_summary.csv` — aggregate mean/median MAE and model wins;
- `reports/mae_comparison.png` — README-ready comparison chart.

## Vector search

Start a single-node Elasticsearch service:

```bash
docker compose up -d
```

`github_forecasting.search` provides:

- `HashingEmbedder` for deterministic, credential-free demos and tests;
- `SentenceTransformerEmbedder` for semantic local embeddings;
- `ElasticsearchIssueIndex` for index creation, bulk ingestion, and kNN search.

Install the search dependencies with `pip install -e ".[search]"`. The code
never stores API keys in source control; configuration belongs in environment
variables copied from `.env.example`.

## Repository structure

```text
data/github_issue_counts.csv       Reproducible 12-repository snapshot
src/github_forecasting/
├── benchmark.py                   CLI and chart generation
├── dashboard.py                   Streamlit analytics UI
├── github_client.py               Optional live GitHub refresh
├── models.py                      Forecast adapters and evaluation
└── search.py                      Embedding and Elasticsearch integration
tests/                             Model, vector, and data-integrity tests
reports/                           Generated benchmark tables and chart
docker-compose.yml                 Local Elasticsearch service
original_app/
├── frontend/                      Original React dashboard
├── api-service/                   Original Flask GitHub API
├── model-service/                 Original LSTM/Prophet/SARIMAX service
└── docker-compose.yml             Three-service local stack
```

## Limitations

- GitHub issues measure one dimension of repository activity; commits, pull
  requests, releases, and contributor behavior are not included in this clean
  benchmark.
- A 104-week series is useful for portfolio-scale comparison but remains small
  for neural forecasting.
- Counts can be affected by migrations, bots, issue templates, and project
  policy changes.
- Forecasts are descriptive and should not be used as staffing commitments
  without repository-specific context.

## Project history

This is a security-focused portfolio refactor of an academic microservices and
notebook project. See [the refactor notes](docs/PORTFOLIO_REFACTOR.md) for what
was deliberately excluded from the public repository.

## License

MIT © 2026 Akash Chenchugan.
