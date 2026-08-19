# Forecasting model service

This is the original 1,700+ line forecasting service, cleaned for public
portfolio use. A single Flask route dispatches ten repository-activity metrics
to TensorFlow/Keras LSTM, Prophet, or StatsModels SARIMAX implementations.
Generated plots are written to `static/images/` and served locally.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
curl http://localhost:8080/health
```

The service listens on port `8080`. Set `BASE_IMAGE_URL` when it is reachable
at a different public origin. No Google Cloud key is required for local use.
