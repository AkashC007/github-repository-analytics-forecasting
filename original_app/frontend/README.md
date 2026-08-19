# React analytics dashboard

The original React dashboard lets a user select a GitHub repository and choose
LSTM, Prophet, or StatsModels. It renders repository statistics, created/closed
issue charts, and forecast images returned by the two Flask services.

## Run locally

```bash
npm ci
API_PROXY_TARGET=http://localhost:5000 npm start
```

The development server opens on `http://localhost:3000`. For a separately
hosted API, set `REACT_APP_API_BASE_URL` to its origin before building.
