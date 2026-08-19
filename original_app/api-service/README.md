# GitHub API orchestration service

This Flask service retrieves GitHub repository, issue, pull-request, commit,
branch, release, and contributor data, aggregates activity, and calls the
forecasting service selected by the React dashboard.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export MODEL_BASE_URL=http://localhost:8080
export GITHUB_TOKEN=your_optional_token
python app.py
curl http://localhost:5000/health
```

`GITHUB_TOKEN` is optional for public repositories but recommended for higher
rate limits. Store it only in your shell or an ignored `.env` file.
