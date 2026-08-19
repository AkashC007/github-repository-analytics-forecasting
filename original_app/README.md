# Original React + Flask + forecasting application

This directory preserves the original full-stack project for portfolio review.
It has been made safe to publish without replacing the underlying application
logic.

## System architecture

```mermaid
flowchart LR
    U["React dashboard :3000"] --> A["Flask GitHub API :5000"]
    A --> G["GitHub REST API"]
    A --> M["Forecasting service :8080"]
    M --> L["TensorFlow/Keras LSTM"]
    M --> P["Prophet"]
    M --> S["StatsModels SARIMAX"]
    M --> I["Generated forecast images"]
    I --> U
```

## Original code included

| Layer | Main file | Portfolio evidence |
|---|---|---|
| React UI | `frontend/src/components/Home.js` | Repository/model controls and interactive charts |
| Flask API | `api-service/app.py` | GitHub ingestion, aggregation, and model orchestration |
| Forecasting | `model-service/app.py` | LSTM, Prophet, and SARIMAX implementations for ten metrics |

## Start all three services

Docker Compose is the simplest option:

```bash
cp .env.example .env
# Optionally place a newly generated GitHub token in .env.
docker compose up --build
```

Then open `http://localhost:3000`. Health endpoints are available at
`http://localhost:5000/health` and `http://localhost:8080/health`.

## Security cleanup

The academic submission included local `.env` files, a GitHub token, OpenAI
keys in notebooks, and a Google Cloud service-account private key. None are in
this directory or its Git history. Configuration now comes from environment
variables, and local images replace mandatory GCP uploads.

## Example model output

![Prophet issue forecast](model-service/static/images/created_at_prophet_llama3.png)

![LSTM issue forecast](model-service/static/images/created_at_lstm_llama3.png)
