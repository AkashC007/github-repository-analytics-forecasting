from __future__ import annotations

import os
import random
import warnings
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

ForecastFunction = Callable[[pd.Series, int], np.ndarray]


def mean_absolute_error(actual: Iterable[float], predicted: Iterable[float]) -> float:
    actual_array = np.asarray(list(actual), dtype=float)
    predicted_array = np.asarray(list(predicted), dtype=float)
    if actual_array.shape != predicted_array.shape:
        raise ValueError("actual and predicted values must have the same shape")
    return float(np.mean(np.abs(actual_array - predicted_array)))


def seasonal_naive_forecast(
    training: pd.Series, horizon: int, season_length: int = 13
) -> np.ndarray:
    values = _validated_values(training, horizon)
    season = values[-min(season_length, len(values)) :]
    return np.resize(season, horizon).astype(float)


def sarimax_forecast(
    training: pd.Series, horizon: int, season_length: int = 13
) -> np.ndarray:
    values = _validated_values(training, horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            values,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 0, season_length),
            trend="c",
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=100)
    return np.clip(np.asarray(model.forecast(horizon), dtype=float), 0, None)


def prophet_forecast(training: pd.Series, horizon: int) -> np.ndarray:
    _validated_values(training, horizon)
    try:
        from prophet import Prophet
    except ImportError as exc:
        raise RuntimeError("Install the 'prophet' project extra to use Prophet") from exc

    frame = pd.DataFrame({"ds": training.index, "y": training.to_numpy(dtype=float)})
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        interval_width=0.8,
    )
    model.add_seasonality(name="yearly", period=365.25, fourier_order=5)
    model.fit(frame)
    future = pd.DataFrame(
        {"ds": pd.date_range(training.index[-1], periods=horizon + 1, freq="7D")[1:]}
    )
    return np.clip(model.predict(future)["yhat"].to_numpy(dtype=float), 0, None)


def lstm_forecast(
    training: pd.Series, horizon: int, window: int = 12, epochs: int = 60
) -> np.ndarray:
    values = _validated_values(training, horizon)
    if len(values) <= window:
        raise ValueError(f"LSTM requires more than {window} training observations")
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("Install the 'lstm' project extra to use the LSTM model") from exc

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    tf.keras.backend.clear_session()

    minimum, maximum = float(values.min()), float(values.max())
    scale = maximum - minimum or 1.0
    normalized = (values - minimum) / scale
    features = np.asarray([normalized[i : i + window] for i in range(len(values) - window)])
    targets = np.asarray([normalized[i + window] for i in range(len(values) - window)])

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(window, 1)),
            tf.keras.layers.LSTM(16),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mae")
    model.fit(
        features[..., np.newaxis],
        targets,
        epochs=epochs,
        batch_size=8,
        verbose=0,
        shuffle=False,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="loss", patience=8)],
    )

    history = normalized[-window:].tolist()
    predictions = []
    for _ in range(horizon):
        batch = np.asarray(history[-window:], dtype=float).reshape(1, window, 1)
        prediction = float(model.predict(batch, verbose=0)[0, 0])
        predictions.append(prediction)
        history.append(prediction)
    return np.clip(np.asarray(predictions) * scale + minimum, 0, None)


MODEL_REGISTRY: dict[str, ForecastFunction] = {
    "seasonal-naive": seasonal_naive_forecast,
    "sarimax": sarimax_forecast,
    "prophet": prophet_forecast,
    "lstm": lstm_forecast,
}


def benchmark_repository(
    frame: pd.DataFrame,
    models: Iterable[str] = ("seasonal-naive", "sarimax"),
    horizon: int = 12,
) -> pd.DataFrame:
    required = {"repository", "week_start", "issues_created"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if frame["repository"].nunique() != 1:
        raise ValueError("benchmark_repository expects exactly one repository")

    ordered = frame.sort_values("week_start")
    if len(ordered) <= horizon + 24:
        raise ValueError("At least horizon + 25 observations are required")
    series = pd.Series(
        ordered["issues_created"].to_numpy(dtype=float),
        index=pd.to_datetime(ordered["week_start"]),
    )
    training, actual = series.iloc[:-horizon], series.iloc[-horizon:]
    rows = []
    for model_name in models:
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")
        prediction = MODEL_REGISTRY[model_name](training, horizon)
        rows.append(
            {
                "repository": ordered["repository"].iloc[0],
                "model": model_name,
                "mae": mean_absolute_error(actual, prediction),
                "train_weeks": len(training),
                "test_weeks": horizon,
            }
        )
    return pd.DataFrame(rows)


def benchmark_all(
    frame: pd.DataFrame,
    models: Iterable[str] = ("seasonal-naive", "sarimax"),
    horizon: int = 12,
) -> pd.DataFrame:
    results = [
        benchmark_repository(group, models=models, horizon=horizon)
        for _, group in frame.groupby("repository", sort=True)
    ]
    return pd.concat(results, ignore_index=True)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby("model", as_index=False)
        .agg(mean_mae=("mae", "mean"), median_mae=("mae", "median"), wins=("mae", "size"))
        .assign(
            wins=lambda summary: summary["model"].map(
                metrics.loc[metrics.groupby("repository")["mae"].idxmin(), "model"].value_counts()
            ).fillna(0).astype(int)
        )
        .sort_values("mean_mae")
        .reset_index(drop=True)
    )


def _validated_values(training: pd.Series, horizon: int) -> np.ndarray:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    values = np.asarray(training, dtype=float)
    if len(values) < 8:
        raise ValueError("At least eight training observations are required")
    if not np.isfinite(values).all():
        raise ValueError("training data contains non-finite values")
    return values
