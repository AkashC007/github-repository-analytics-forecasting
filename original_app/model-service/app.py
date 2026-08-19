import os
import json
from pathlib import Path
from flask import Flask, jsonify, request, make_response
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.dates as mdates
import time

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask_cors import CORS
from collections import Counter, defaultdict
from dotenv import load_dotenv

load_dotenv()


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping


from prophet import Prophet


from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing




app = Flask(__name__, static_url_path='/static', static_folder='static')

CORS(app)


import os






BASE_IMAGE_URL = os.environ.get(
    "BASE_IMAGE_URL", "http://localhost:8080/static/images"
).rstrip("/")
IMAGE_DIRECTORY = str(Path(__file__).resolve().parent / "static" / "images") + os.sep
LOCAL_IMAGE_PATH = IMAGE_DIRECTORY



os.makedirs(LOCAL_IMAGE_PATH, exist_ok=True)


def upload_image_to_gcp_bucket(source_file_path, destination_blob_name=None):
    """Return the public URL for a forecast image written to local static storage."""
    image_name = destination_blob_name or os.path.basename(source_file_path)
    return f"{BASE_IMAGE_URL}/{image_name}"


@app.route('/health', methods=['GET'])
def health():
    return {"service": "forecasting", "status": "ok"}

@app.route('/api/<model_name>/forecast/<metric_name>', methods=['POST'])
def predict(model_name, metric_name):
    if not request.is_json:
        return {"error": "A JSON request body is required."}, 400
    if model_name == "lstm":
        return lstm_forecast(metric_name)
    elif model_name == "prophet":
        return prophet_forecast(metric_name)
    elif model_name == "statsmodels":
        return statsmodels_forecast(metric_name)
    return {"error": f"Unknown model: {model_name}"}, 404

def lstm_forecast(metric_name):
    body = request.get_json()
    repo_name = body['repo']

    BASE_IMAGE_PATH = os.environ.get('BASE_IMAGE_PATH')

    LOCAL_IMAGE_PATH = IMAGE_DIRECTORY

    IMAGE_NAME = metric_name + "_lstm_" + repo_name + ".png"

    if metric_name == "day_of_week_max_issue_created":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])
        issues_df['day_of_week'] = issues_df['created_at'].dt.day_name()

        days_ordered = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = issues_df.groupby('day_of_week').size().reindex(days_ordered, fill_value=0)

        data = day_counts.values.reshape(-1, 1)

        # Normalize the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        X = np.array([scaled_data])  # Reshape for LSTM input [samples, time steps, features]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(units=32, return_sequences=True, input_shape=(7, 1)))
        model.add(LSTM(units=32))
        model.add(Dense(units=7))  # Output for each day of the week
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model (using historical data to predict future patterns)
        model.fit(X, scaled_data.reshape(1, 7), epochs=200, batch_size=1, verbose=0)

        # Predict future pattern
        predicted = model.predict(X)
        predicted = scaler.inverse_transform(predicted.reshape(-1, 1)).flatten()

        # Find the day with maximum predicted issues
        max_day_index = np.argmax(predicted)
        max_day = days_ordered[max_day_index]

        # Plot results
        plt.figure(figsize=(10, 6))
        plt.bar(days_ordered, predicted, color='orange')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repository: {repo_name} (Max Day: {max_day})")
        plt.ylabel("Predicted Issues Created")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "day_of_week_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])
        issues_df['close_day_of_week'] = issues_df['closed_at'].dt.day_name()

        days_ordered = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_counts = issues_df.groupby('close_day_of_week').size().reindex(days_ordered, fill_value=0)

        # Prepare data for LSTM
        data = day_counts.values.reshape(-1, 1)

        # Normalize the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        # Prepare LSTM input/output
        X = np.array([scaled_data])  # Reshape for LSTM input [samples, time steps, features]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(units=32, return_sequences=True, input_shape=(7, 1)))
        model.add(LSTM(units=32))
        model.add(Dense(units=7))  # Output for each day of the week
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X, scaled_data.reshape(1, 7), epochs=200, batch_size=1, verbose=0)

        # Predict future pattern
        predicted = model.predict(X)
        predicted = scaler.inverse_transform(predicted.reshape(-1, 1)).flatten()


        max_day_index = np.argmax(predicted)
        max_day = days_ordered[max_day_index]

        # Plot results
        plt.figure(figsize=(10, 6))
        plt.bar(days_ordered, predicted, color='pink')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repository: {repo_name} (Max Day for Closed Issues: {max_day})")
        plt.ylabel("Predicted Issues Closed")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "month_of_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])
        issues_df['close_month'] = issues_df['closed_at'].dt.month_name()

        months_ordered = ['January', 'February', 'March', 'April', 'May', 'June',
                          'July', 'August', 'September', 'October', 'November', 'December']
        month_counts = issues_df.groupby('close_month').size().reindex(months_ordered, fill_value=0)

        # Prepare data for LSTM
        data = month_counts.values.reshape(-1, 1)

        # Normalize the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        # Prepare LSTM input/output
        X = np.array([scaled_data])  # Reshape for LSTM input [samples, time steps, features]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(units=32, return_sequences=True, input_shape=(12, 1)))
        model.add(LSTM(units=32))
        model.add(Dense(units=12))  # Output for each month
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X, scaled_data.reshape(1, 12), epochs=200, batch_size=1, verbose=0)

        # Predict future pattern
        predicted = model.predict(X)
        predicted = scaler.inverse_transform(predicted.reshape(-1, 1)).flatten()

        # Find the month with maximum predicted issues closed
        max_month_index = np.argmax(predicted)
        max_month = months_ordered[max_month_index]

        # Plot results
        plt.figure(figsize=(12, 6))
        plt.bar(months_ordered, predicted, color='yellow')
        plt.axvline(x=max_month, color='red', linestyle='--')
        plt.title(f"Repository: {repo_name} (Max Month for Closed Issues: {max_month})")
        plt.ylabel("Predicted Issues Closed")
        plt.xlabel("Month of the Year")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "created_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['created_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])
        daily_counts = issues_df.resample('D', on='created_at').size()

        # Fill missing dates with zeros
        daily_counts = daily_counts.reindex(pd.date_range(start=daily_counts.index.min(),
                                                          end=daily_counts.index.max()),
                                            fill_value=0)

        # Prepare data for LSTM
        data = daily_counts.values.reshape(-1, 1)

        # Normalize the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        # Create sequences for LSTM
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:i + seq_length, 0])
                y.append(data[i + seq_length, 0])
            return np.array(X), np.array(y)

        # Use last 14 days to predict the next day
        seq_length = 14
        X, y = create_sequences(scaled_data, seq_length)

        if len(X) == 0:
            return {"error": "Not enough data to forecast. Please provide at least 15 days of issue data."}
        # Reshape for LSTM [samples, time steps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)

        # Split into train and test sets
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
        model.add(LSTM(50))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

        # Predict future values (next 30 days)
        future_days = 30
        last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

        # Generate predictions
        predictions = []
        current_sequence = last_sequence.copy()

        for _ in range(future_days):
            # Predict next value
            next_pred = model.predict(current_sequence)[0]
            # Add prediction to list
            predictions.append(next_pred[0])
            # Update sequence
            current_sequence = np.append(current_sequence[:, 1:, :],
                                         [[next_pred]],
                                         axis=1)

        # Convert predictions back to original scale
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = scaler.inverse_transform(predictions)

        # Create future dates
        last_date = daily_counts.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)

        ## Visualization
        plt.figure(figsize=(14, 7))
        plt.plot(daily_counts.index, daily_counts.values, label='Observed Data')
        plt.plot(future_dates, predictions, linestyle='--', color='red', label='LSTM Prediction')
        plt.title(f'LSTM-based Forecast of Issue Trends for {repo_name}')
        plt.xlabel('Timeline')
        plt.ylabel('Issue Count')
        plt.legend()
        plt.grid(visible=True)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)


        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "closed_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])  # Remove issues not closed yet
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])

        # Group by date and count issues closed per day
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])
        daily_counts = issues_df.resample('D', on='closed_at').size()

        # Fill missing dates with zeros
        daily_counts = daily_counts.reindex(pd.date_range(start=daily_counts.index.min(),
                                                          end=daily_counts.index.max()),
                                            fill_value=0)

        # Prepare data for LSTM
        data = daily_counts.values.reshape(-1, 1)

        # Normalize the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        # Create sequences for LSTM
        def create_sequences(data, seq_length):
            X, y = [], []
            for i in range(len(data) - seq_length):
                X.append(data[i:i + seq_length, 0])
                y.append(data[i + seq_length, 0])
            return np.array(X), np.array(y)

        # Use last 14 days to predict the next day
        seq_length = 14
        X, y = create_sequences(scaled_data, seq_length)

        # Reshape for LSTM [samples, time steps, features]
        X = X.reshape(X.shape[0], X.shape[1], 1)

        # Split into train and test sets
        split = int(0.8 * len(X))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        # Build LSTM model
        model = Sequential()
        model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
        model.add(LSTM(50))
        model.add(Dense(1))
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Train the model
        model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)

        # Predict future values (next 30 days)
        future_days = 30
        last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

        # Generate predictions
        predictions = []
        current_sequence = last_sequence.copy()

        for _ in range(future_days):
            # Predict next value
            next_pred = model.predict(current_sequence)[0]
            # Add prediction to list
            predictions.append(next_pred[0])
            # Update sequence
            current_sequence = np.append(current_sequence[:, 1:, :],
                                         [[next_pred]],
                                         axis=1)

        # Convert predictions back to original scale
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = scaler.inverse_transform(predictions)

        # Create future dates
        last_date = daily_counts.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)

        # Plot results
        plt.figure(figsize=(14, 7))
        plt.plot(daily_counts.index, daily_counts.values, label='Historical Data')
        plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
        plt.title(f'Issues Closed Forecast for {repo_name} using LSTM')
        plt.xlabel('Date')
        plt.ylabel('Number of Issues Closed')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "pulls":
        pull_requests = body['pulls']
        if pull_requests:
            # Extract created dates
            pr_dates = [pr['created_at'] for pr in pull_requests]
            pr_df = pd.DataFrame({'created_at': pd.to_datetime(pr_dates)})

            # Group by date and count
            pr_df['created_at'] = pd.to_datetime(pr_df['created_at'])
            daily_prs = pr_df.resample('D', on='created_at').size()

            # Fill missing dates with zeros
            daily_prs = daily_prs.reindex(pd.date_range(start=daily_prs.index.min(),
                                                        end=daily_prs.index.max()),
                                          fill_value=0)

            # Prepare data for LSTM
            data = daily_prs.values.reshape(-1, 1)

            # Normalize the data
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            # Create sequences for LSTM
            def create_sequences(data, seq_length):
                X, y = [], []
                for i in range(len(data) - seq_length):
                    X.append(data[i:i + seq_length, 0])
                    y.append(data[i + seq_length, 0])
                return np.array(X), np.array(y)

            # Use last 14 days to predict the next day
            seq_length = 14
            X, y = create_sequences(scaled_data, seq_length)

            # Reshape for LSTM [samples, time steps, features]
            X = X.reshape(X.shape[0], X.shape[1], 1)

            # Build LSTM model
            model = Sequential()
            model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
            model.add(LSTM(50))
            model.add(Dense(1))
            model.compile(optimizer='adam', loss='mean_squared_error')

            # Train the model
            model.fit(X, y, epochs=50, batch_size=32, verbose=0)

            # Predict future values (next 30 days)
            future_days = 35
            last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

            # Generate predictions
            predictions = []
            current_sequence = last_sequence.copy()

            for _ in range(future_days):
                # Predict next value
                next_pred = model.predict(current_sequence)[0]
                # Add prediction to list
                predictions.append(next_pred[0])
                # Update sequence
                current_sequence = np.append(current_sequence[:, 1:, :],
                                             [[next_pred]],
                                             axis=1)

            # Convert predictions back to original scale
            predictions = np.array(predictions).reshape(-1, 1)
            predictions = scaler.inverse_transform(predictions)

            # Create future dates
            last_date = daily_prs.index[-1]
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)

            # Plot results
            plt.figure(figsize=(14, 7))
            plt.plot(daily_prs.index, daily_prs.values, label='Historical Data')
            plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
            plt.title(f'Pull Requests Forecast for {repo_name} using LSTM')
            plt.xlabel('Date')
            plt.ylabel('Number of Pull Requests')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "commits":
        commits = body['commits']
        if commits:
            # Extract commit dates
            commit_dates = [commit['created_at'] for commit in commits]
            commit_df = pd.DataFrame({'commit_date': pd.to_datetime(commit_dates)})

            # Group by date and count
            daily_commits = commit_df.resample('D', on='commit_date').size()

            # Fill missing dates with zeros
            daily_commits = daily_commits.reindex(pd.date_range(start=daily_commits.index.min(),
                                                                end=daily_commits.index.max()),
                                                  fill_value=0)

            # Prepare data for LSTM
            data = daily_commits.values.reshape(-1, 1)

            # Normalize the data
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            # Create sequences for LSTM
            def create_sequences(data, seq_length):
                X, y = [], []
                for i in range(len(data) - seq_length):
                    X.append(data[i:i + seq_length, 0])
                    y.append(data[i + seq_length, 0])
                return np.array(X), np.array(y)

            # Use last 14 days to predict the next day
            seq_length = 14
            X, y = create_sequences(scaled_data, seq_length)

            # Reshape for LSTM [samples, time steps, features]
            X = X.reshape(X.shape[0], X.shape[1], 1)

            # Build LSTM model
            model = Sequential()
            model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
            model.add(LSTM(50))
            model.add(Dense(1))
            model.compile(optimizer='adam', loss='mean_squared_error')

            # Train the model
            model.fit(X, y, epochs=50, batch_size=32, verbose=0)

            # Predict future values (next 30 days)
            future_days = 30
            last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

            # Generate predictions
            predictions = []
            current_sequence = last_sequence.copy()

            for _ in range(future_days):
                # Predict next value
                next_pred = model.predict(current_sequence)[0]
                # Add prediction to list
                predictions.append(next_pred[0])
                # Update sequence
                current_sequence = np.append(current_sequence[:, 1:, :],
                                             [[next_pred]],
                                             axis=1)

            # Convert predictions back to original scale
            predictions = np.array(predictions).reshape(-1, 1)
            predictions = scaler.inverse_transform(predictions)

            # Create future dates
            last_date = daily_commits.index[-1]
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)

            # Plot results
            plt.figure(figsize=(14, 7))
            plt.plot(daily_commits.index, daily_commits.values, label='Historical Data')
            plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
            plt.title(f'Commits Forecast for {repo_name} using LSTM')
            plt.xlabel('Date')
            plt.ylabel('Number of Commits')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "branches":
        def simulate_branch_dates(branch, repo_start_date=None):
            if repo_start_date is None:
                repo_start_date = datetime.now() - timedelta(days=365 * 2)  # Default to 2 years ago

            # Create evenly distributed dates between repo start and now
            now = datetime.now()
            days_range = (now - repo_start_date).days
            branch_dates = [repo_start_date + timedelta(days=int(i * days_range / len(branch)))
                            for i in range(len(branch))]

            return branch_dates

        branches = body['branches']
        if branches:
            # Simulate branch creation dates
            branch_dates = simulate_branch_dates(branches)
            branch_df = pd.DataFrame({'branch_date': branch_dates})

            # Group by month for more meaningful forecasting (branches are typically fewer than commits/issues)
            monthly_branches = branch_df.resample('ME', on='branch_date').size()

            # Prepare data for LSTM
            data = monthly_branches.values.reshape(-1, 1)

            # Normalize the data
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            # Create sequences for LSTM
            def create_sequences(data, seq_length):
                X, y = [], []
                for i in range(len(data) - seq_length):
                    X.append(data[i:i + seq_length, 0])
                    y.append(data[i + seq_length, 0])
                return np.array(X), np.array(y)

            # Use last 6 months to predict the next month
            seq_length = min(6, len(scaled_data) - 1)  # Ensure we have enough data
            if seq_length > 0:
                X, y = create_sequences(scaled_data, seq_length)

                # Reshape for LSTM [samples, time steps, features]
                X = X.reshape(X.shape[0], X.shape[1], 1)

                # Build LSTM model
                model = Sequential()
                model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
                model.add(LSTM(50))
                model.add(Dense(1))
                model.compile(optimizer='adam', loss='mean_squared_error')

                # Train the model
                model.fit(X, y, epochs=50, batch_size=1, verbose=0)

                # Predict future values (next 12 months)
                future_months = 12
                last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

                # Generate predictions
                predictions = []
                current_sequence = last_sequence.copy()

                for _ in range(future_months):
                    # Predict next value
                    next_pred = model.predict(current_sequence)[0]
                    # Add prediction to list
                    predictions.append(next_pred[0])
                    # Update sequence
                    current_sequence = np.append(current_sequence[:, 1:, :],
                                                 [[next_pred]],
                                                 axis=1)

                # Convert predictions back to original scale
                predictions = np.array(predictions).reshape(-1, 1)
                predictions = scaler.inverse_transform(predictions)

                # Create future dates
                last_date = monthly_branches.index[-1]
                future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                             periods=future_months,
                                             freq='ME')

                # Plot results
                plt.figure(figsize=(14, 7))
                plt.plot(monthly_branches.index, monthly_branches.values, label='Historical Data')
                plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
                plt.title(f'Branches Forecast for {repo_name} using LSTM')
                plt.xlabel('Date')
                plt.ylabel('Number of Branches')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

                return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "contributors":
        contributors = body['contributors']
        if contributors:
            # Extract contribution counts and sort by time (assuming higher contribution counts are more recent)
            contributions = [c['contributions'] for c in contributors]

            # Create a time series of cumulative contributor count
            # This simulates the growth of contributors over time
            dates = pd.date_range(end=datetime.now(), periods=min(100, len(contributors)), freq='D')
            contributor_growth = pd.Series(range(1, len(dates) + 1), index=dates)

            # Group by month for more meaningful forecasting
            monthly_contributors = contributor_growth.resample('ME').max()

            # Prepare data for LSTM
            data = monthly_contributors.values.reshape(-1, 1)

            # Normalize the data
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            # Create sequences for LSTM
            def create_sequences(data, seq_length):
                X, y = [], []
                for i in range(len(data) - seq_length):
                    X.append(data[i:i + seq_length, 0])
                    y.append(data[i + seq_length, 0])
                return np.array(X), np.array(y)

            # Use last 6 months to predict the next month
            seq_length = min(6, len(scaled_data) - 1)  # Ensure we have enough data
            if seq_length > 0:
                X, y = create_sequences(scaled_data, seq_length)

                # Reshape for LSTM [samples, time steps, features]
                X = X.reshape(X.shape[0], X.shape[1], 1)

                # Build LSTM model
                model = Sequential()
                model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
                model.add(LSTM(50))
                model.add(Dense(1))
                model.compile(optimizer='adam', loss='mean_squared_error')

                # Train the model
                model.fit(X, y, epochs=50, batch_size=1, verbose=0)

                # Predict future values (next 12 months)
                future_months = 12
                last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

                # Generate predictions
                predictions = []
                current_sequence = last_sequence.copy()

                for _ in range(future_months):
                    # Predict next value
                    next_pred = model.predict(current_sequence)[0]
                    # Add prediction to list
                    predictions.append(next_pred[0])
                    # Update sequence
                    current_sequence = np.append(current_sequence[:, 1:, :],
                                                 [[next_pred]],
                                                 axis=1)

                # Convert predictions back to original scale
                predictions = np.array(predictions).reshape(-1, 1)
                predictions = scaler.inverse_transform(predictions)

                # Create future dates
                last_date = monthly_contributors.index[-1]
                future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                             periods=future_months,
                                             freq='ME')

                # Plot results
                plt.figure(figsize=(14, 7))
                plt.plot(monthly_contributors.index, monthly_contributors.values, label='Historical Data')
                plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
                plt.title(f'Contributors Forecast for {repo_name} using LSTM')
                plt.xlabel('Date')
                plt.ylabel('Number of Contributors')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

                return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "releases":
        releases = body['releases']
        if releases:
            # Extract release dates
            release_dates = [r['created_at'] for r in releases if r['created_at'] is not None]
            release_df = pd.DataFrame({'release_date': pd.to_datetime(release_dates)})

            # Group by month for meaningful forecasting (releases are typically sparse)
            monthly_releases = release_df.resample('ME', on='release_date').size()

            # Fill missing months with zeros
            monthly_releases = monthly_releases.reindex(pd.date_range(start=monthly_releases.index.min(),
                                                                      end=monthly_releases.index.max(),
                                                                      freq='M'),
                                                        fill_value=0)

            # Prepare data for LSTM
            data = monthly_releases.values.reshape(-1, 1)

            # Normalize the data
            scaler = MinMaxScaler(feature_range=(0, 1))
            scaled_data = scaler.fit_transform(data)

            # Create sequences for LSTM
            def create_sequences(data, seq_length):
                X, y = [], []
                for i in range(len(data) - seq_length):
                    X.append(data[i:i + seq_length, 0])
                    y.append(data[i + seq_length, 0])
                return np.array(X), np.array(y)

            # Use last 6 months to predict the next month
            seq_length = min(6, len(scaled_data) - 1)  # Ensure we have enough data
            if seq_length > 0:
                X, y = create_sequences(scaled_data, seq_length)

                # Reshape for LSTM [samples, time steps, features]
                X = X.reshape(X.shape[0], X.shape[1], 1)

                # Build LSTM model
                model = Sequential()
                model.add(LSTM(50, return_sequences=True, input_shape=(seq_length, 1)))
                model.add(LSTM(50))
                model.add(Dense(1))
                model.compile(optimizer='adam', loss='mean_squared_error')

                # Train the model
                model.fit(X, y, epochs=50, batch_size=1, verbose=0)

                # Predict future values (next 12 months)
                future_months = 12
                last_sequence = scaled_data[-seq_length:].reshape(1, seq_length, 1)

                # Generate predictions
                predictions = []
                current_sequence = last_sequence.copy()

                for _ in range(future_months):
                    # Predict next value
                    next_pred = model.predict(current_sequence)[0]
                    # Add prediction to list
                    predictions.append(next_pred[0])
                    # Update sequence
                    current_sequence = np.append(current_sequence[:, 1:, :],
                                                 [[next_pred]],
                                                 axis=1)

                # Convert predictions back to original scale
                predictions = np.array(predictions).reshape(-1, 1)
                predictions = scaler.inverse_transform(predictions)

                # Create future dates
                last_date = monthly_releases.index[-1]
                future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                             periods=future_months,
                                             freq='M')

                # Plot results
                plt.figure(figsize=(14, 7))
                plt.plot(monthly_releases.index, monthly_releases.values, label='Historical Data')
                plt.plot(future_dates, predictions, 'r--', label='LSTM Forecast')
                plt.title(f'Releases Forecast for {repo_name} using LSTM')
                plt.xlabel('Date')
                plt.ylabel('Number of Releases')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)

                return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    return {}


def prophet_forecast(metric_name):
    body = request.get_json()
    repo_name = body['repo']

    BASE_IMAGE_PATH = os.environ.get('BASE_IMAGE_PATH')
    # DO NOT DELETE "static/images" FOLDER as it is used to store figures/images generated by matplotlib
    LOCAL_IMAGE_PATH = IMAGE_DIRECTORY

    IMAGE_NAME = metric_name + "_prophet_" + repo_name + ".png"

    def prepare_prophet_data(df):
        # Make a copy to avoid modifying the original
        df = df.copy()

        # Ensure datetime column has no timezone
        if 'ds' in df.columns and df['ds'].dt.tz is not None:
            df['ds'] = df['ds'].dt.tz_localize(None)

        # Drop rows with NaN values
        if 'y' in df.columns:
            df = df.dropna(subset=['ds', 'y'])

        # Ensure datetime format is correct
        if 'ds' in df.columns:
            df['ds'] = pd.to_datetime(df['ds'])

        return df

    if metric_name == "day_of_week_max_issue_created":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['created_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])

        # Prepare data for Prophet
        daily_issues = issues_df.resample('D', on='created_at').size().reset_index(name='y')
        daily_issues.columns = ['ds', 'y']

        daily_issues['ds'] = daily_issues['ds'].dt.tz_localize(None)

        # Train Prophet model
        model = Prophet(weekly_seasonality=True)
        daily_issues = prepare_prophet_data(daily_issues)
        model.fit(daily_issues, algorithm='lbfgs', iter=5000)

        # Create dataframe for forecasting
        future = model.make_future_dataframe(periods=30)  # Forecast 30 days

        # Make predictions
        forecast = model.predict(future)

        # Get weekly seasonality for days of the week
        weekly_seasonality = forecast[['ds', 'weekly']]
        weekly_seasonality['day_of_week'] = weekly_seasonality['ds'].dt.day_name()

        # Calculate average effect for each day of the week
        day_effects = weekly_seasonality.groupby('day_of_week')['weekly'].mean()

        # Find the day with maximum effect
        max_day = day_effects.idxmax()

        # Plot daily seasonality
        days_ordered = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_effects = day_effects.reindex(days_ordered)

        plt.figure(figsize=(10, 6))
        plt.bar(day_effects.index, day_effects.values, color='skyblue')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Day: {max_day})")
        plt.ylabel("Effect on Issues Created")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "day_of_week_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])

        # Prepare data for Prophet
        daily_issues = issues_df.resample('D', on='closed_at').size().reset_index(name='y')
        daily_issues.columns = ['ds', 'y']

        # Train Prophet model
        model = Prophet(weekly_seasonality=True)
        daily_issues = prepare_prophet_data(daily_issues)
        model.fit(daily_issues, algorithm='lbfgs', iter=5000)

        # Create dataframe for forecasting
        future = model.make_future_dataframe(periods=30)  # Forecast 30 days

        # Make predictions
        forecast = model.predict(future)

        # Get weekly seasonality for days of the week
        weekly_seasonality = forecast[['ds', 'weekly']]
        weekly_seasonality['day_of_week'] = weekly_seasonality['ds'].dt.day_name()

        # Calculate average effect for each day of the week
        day_effects = weekly_seasonality.groupby('day_of_week')['weekly'].mean()

        # Find the day with maximum effect
        max_day = day_effects.idxmax()

        # Plot daily seasonality
        days_ordered = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        day_effects = day_effects.reindex(days_ordered)

        plt.figure(figsize=(10, 6))
        plt.bar(day_effects.index, day_effects.values, color='salmon')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Day for Closed Issues: {max_day})")
        plt.ylabel("Effect on Issues Closed")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "month_of_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])

        # Prepare data for Prophet
        monthly_issues = issues_df.resample('ME', on='closed_at').size().reset_index(name='y')
        monthly_issues.columns = ['ds', 'y']

        # Train Prophet model
        model = Prophet(yearly_seasonality=True)
        monthly_issues = prepare_prophet_data(monthly_issues)
        model.fit(monthly_issues, algorithm='lbfgs', iter=5000)

        # Create dataframe for forecasting
        future = model.make_future_dataframe(periods=365, freq='D')  # Forecast daily for a year

        # Make predictions
        forecast = model.predict(future)

        # Get yearly seasonality for months of the year
        yearly_seasonality = forecast[['ds', 'yearly']]
        yearly_seasonality['month'] = yearly_seasonality['ds'].dt.month_name()

        # Calculate average effect for each month of the year
        month_effects = yearly_seasonality.groupby('month')['yearly'].mean()

        # Find the month with maximum effect
        max_month = month_effects.idxmax()

        # Plot monthly seasonality
        months_ordered = ['January', 'February', 'March', 'April', 'May', 'June',
                          'July', 'August', 'September', 'October', 'November', 'December']
        month_effects = month_effects.reindex(months_ordered)

        plt.figure(figsize=(12, 6))
        plt.bar(month_effects.index, month_effects.values, color='lightgreen')
        plt.axvline(x=max_month, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Month for Closed Issues: {max_month})")
        plt.ylabel("Effect on Issues Closed")
        plt.xlabel("Month of the Year")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "created_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['created_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])
        daily_issues = issues_df.resample('D', on='created_at').size().reset_index(name='y')
        daily_issues.columns = ['ds', 'y']

        # Train Prophet model
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
        daily_issues = prepare_prophet_data(daily_issues)
        model.fit(daily_issues, algorithm='lbfgs', iter=5000)

        # Create dataframe for forecasting (next 30 days)
        future = model.make_future_dataframe(periods=30)

        # Make predictions
        forecast = model.predict(future)

        # Plot the forecast
        fig = model.plot(forecast)
        plt.title(f"Forecast of Issues Created for {repo_name}")
        plt.xlabel("Date")
        plt.ylabel("Number of Issues")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "closed_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])

        # Group by date and count issues closed per day
        daily_issues = issues_df.resample('D', on='closed_at').size().reset_index(name='y')
        daily_issues.columns = ['ds', 'y']

        # Train Prophet model
        model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
        daily_issues = prepare_prophet_data(daily_issues)
        model.fit(daily_issues, algorithm='lbfgs', iter=5000)

        # Create dataframe for forecasting (next 30 days)
        future = model.make_future_dataframe(periods=30)

        # Make predictions
        forecast = model.predict(future)

        # Plot the forecast
        fig = model.plot(forecast)
        plt.title(f"Forecast of Issues Closed for {repo_name}")
        plt.xlabel("Date")
        plt.ylabel("Number of Issues Closed")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}

    elif metric_name == "pulls":
        pull_requests = body['pulls']
        if pull_requests:
            # Extract creation dates and IMMEDIATELY remove timezone information
            pr_dates = pd.to_datetime([pr['created_at'] for pr in pull_requests]).tz_localize(None)
            pr_df = pd.DataFrame({'created_at': pr_dates})

            # Group by date and count pull requests per day
            daily_pulls = pr_df.resample('D', on='created_at').size().reset_index(name='y')
            daily_pulls.columns = ['ds', 'y']

            # Double-check that there's no timezone info
            if daily_pulls['ds'].dt.tz is not None:
                daily_pulls['ds'] = daily_pulls['ds'].dt.tz_localize(None)

            # Verify data is appropriate for Prophet
            print(f"Checking data for {repo_name}:")
            print(f"- Data shape: {daily_pulls.shape}")
            print(f"- ds dtype: {daily_pulls['ds'].dtype}")
            print(f"- Has timezone? {daily_pulls['ds'].dt.tz is not None}")
            print(f"- First few rows:\n{daily_pulls.head()}")

            # Train Prophet model
            model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
            daily_pulls = prepare_prophet_data(daily_pulls)
            model.fit(daily_pulls, algorithm='lbfgs', iter=5000)

            # Create dataframe for forecasting (next 30 days)
            future = model.make_future_dataframe(periods=30)

            # Make predictions
            forecast = model.predict(future)

            # Plot the forecast
            fig = model.plot(forecast)
            plt.title(f"Forecast of Pull Requests for {repo_name}")
            plt.xlabel("Date")
            plt.ylabel("Number of Pull Requests")
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "commits":
        commits = body['commits']
        if commits:
            # Extract commit dates
            commit_dates = [commit['created_at'] for commit in commits]
            commit_df = pd.DataFrame({'commit_date': pd.to_datetime(commit_dates)})

            # Remove timezone information - add this line to fix the issue
            commit_df['commit_date'] = commit_df['commit_date'].dt.tz_localize(None)

            # Group by date and count commits per day
            daily_commits = commit_df.resample('D', on='commit_date').size().reset_index(name='y')
            daily_commits.columns = ['ds', 'y']

            # Train Prophet model
            model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
            daily_commits = prepare_prophet_data(daily_commits)
            model.fit(daily_commits, algorithm='lbfgs', iter=5000)

            # Create dataframe for forecasting (next 30 days)
            future = model.make_future_dataframe(periods=30)

            # Make predictions
            forecast = model.predict(future)

            # Plot the forecast
            fig = model.plot(forecast)
            plt.title(f"Forecast of Commits for {repo_name}")
            plt.xlabel("Date")
            plt.ylabel("Number of Commits")
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "branches":
        def simulate_branch_dates(branches, repo_start_date=None):
            if repo_start_date is None:
                repo_start_date = datetime.now() - timedelta(days=365 * 2)  # Default to 2 years ago

            # Create evenly distributed dates between repo start and now
            now = datetime.now()
            days_range = (now - repo_start_date).days
            branch_dates = [repo_start_date + timedelta(days=int(i * days_range / len(branches)))
                            for i in range(len(branches))]

            return branch_dates

        branches = body['branches']
        if branches:
            # Simulate branch creation dates
            branch_dates = simulate_branch_dates(branches)
            branch_df = pd.DataFrame({'branch_date': branch_dates})

            # Group by month for more meaningful forecasting (branches typically grow more slowly)
            monthly_branches = branch_df.resample('ME', on='branch_date').size().reset_index(name='y')
            monthly_branches.columns = ['ds', 'y']

            # Train Prophet model
            model = Prophet(yearly_seasonality=True)
            monthly_branches = prepare_prophet_data(monthly_branches)
            model.fit(monthly_branches, algorithm='lbfgs', iter=5000)

            # Create dataframe for forecasting (next 12 months)
            future = model.make_future_dataframe(periods=12, freq='M')

            # Make predictions
            forecast = model.predict(future)

            # Plot the forecast
            fig = model.plot(forecast)
            plt.title(f"Forecast of Branches for {repo_name}")
            plt.xlabel("Date")
            plt.ylabel("Number of Branches")
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "releases":
        releases = body['releases']
        if releases:
            # Extract release dates
            release_dates = [r['published_at'] for r in releases if r['published_at'] is not None]
            release_df = pd.DataFrame({'release_date': pd.to_datetime(release_dates)})

            # Group by month for more meaningful forecasting (releases are typically sparse)
            monthly_releases = release_df.resample('M', on='release_date').size().reset_index(name='y')
            monthly_releases.columns = ['ds', 'y']

            # Train Prophet model
            model = Prophet(yearly_seasonality=True)
            monthly_releases = prepare_prophet_data(monthly_releases)
            model.fit(monthly_releases, algorithm='lbfgs', iter=5000)

            # Create dataframe for forecasting (next 12 months)
            future = model.make_future_dataframe(periods=12, freq='M')

            # Make predictions
            forecast = model.predict(future)

            # Plot the forecast
            fig = model.plot(forecast)
            plt.title(f"Forecast of Releases for {repo_name}")
            plt.xlabel("Date")
            plt.ylabel("Number of Releases")
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "contributors":
        def simulate_contributor_timeline(contributors):
            # Create a timeline of cumulative contributor counts
            # This assumes contributors joined the project over time
            now = datetime.now()
            start_date = now - timedelta(days=365 * 2)  # Default to 2 years ago

            # Sort contributors by contribution count (higher count likely means earlier contribution)
            contributors.sort(key=lambda x: x.get('contributions', 0), reverse=True)

            # Create evenly distributed dates for contributor additions
            days_range = (now - start_date).days
            contrib_dates = [start_date + timedelta(days=int(i * days_range / len(contributors)))
                             for i in range(len(contributors))]

            # Create a DataFrame with cumulative count by date
            df = pd.DataFrame({'date': contrib_dates})
            df['cumulative_contributors'] = range(1, len(contributors) + 1)

            return df

        contributors = body['contributors']
        if contributors:
            # Create a simulated timeline of contributor growth
            contrib_timeline = simulate_contributor_timeline(contributors)

            # Group by month for more meaningful forecasting
            monthly_contributors = contrib_timeline.resample('ME', on='date').max().reset_index()
            monthly_contributors.columns = ['ds', 'y']

            # Train Prophet model
            model = Prophet(yearly_seasonality=True, growth='logistic')
            # Set carrying capacity (max potential contributors) to a reasonable value
            max_capacity = len(contributors) * 2  # Example capacity: 2x current contributors
            monthly_contributors['cap'] = max_capacity

            monthly_contributors['ds'] = pd.to_datetime(monthly_contributors['ds']).dt.tz_localize(None)

            monthly_contributors = prepare_prophet_data(monthly_contributors)
            model.fit(monthly_contributors, algorithm='lbfgs', iter=5000)

            # Create dataframe for forecasting (next 12 months)
            future = model.make_future_dataframe(periods=12, freq='M')
            future['cap'] = max_capacity

            # Make predictions
            forecast = model.predict(future)

            # Plot the forecast
            fig = model.plot(forecast)
            plt.title(f"Forecast of Contributors for {repo_name}")
            plt.xlabel("Date")
            plt.ylabel("Number of Contributors")
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    return {}

def statsmodels_forecast(metric_name):
    body = request.get_json()
    repo_name = body['repo']

    BASE_IMAGE_PATH = os.environ.get('BASE_IMAGE_PATH')
    # DO NOT DELETE "static/images" FOLDER as it is used to store figures/images generated by matplotlib
    LOCAL_IMAGE_PATH = IMAGE_DIRECTORY

    IMAGE_NAME = metric_name + "_statsmodels_" + repo_name + ".png"
    days_ordered = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    months_ordered = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']

    if metric_name == "day_of_week_max_issue_created":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['created_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])
        issues_df['day_of_week'] = issues_df['created_at'].dt.day_name()

        day_counts = issues_df.groupby('day_of_week').size().reindex(days_ordered, fill_value=0)

        # Prepare data for SARIMAX model
        data = day_counts.values

        # Fit SARIMAX model
        model = SARIMAX(data, order=(1, 0, 1), seasonal_order=(1, 0, 0, 7))
        model_fit = model.fit(disp=False)

        # Forecast for each day of the week
        forecast = model_fit.get_forecast(steps=7)
        predicted_values = forecast.predicted_mean

        # Create a DataFrame with forecasts
        forecast_df = pd.DataFrame({
            'day_of_week': days_ordered,
            'forecast': predicted_values
        })

        # Find the day with maximum predicted issues
        max_day = forecast_df.loc[forecast_df['forecast'].idxmax(), 'day_of_week']


        # Plot the forecast
        plt.figure(figsize=(10, 6))
        plt.bar(forecast_df['day_of_week'], forecast_df['forecast'], color='skyblue')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Day: {max_day})")
        plt.ylabel("Forecasted Issues Created")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
    elif metric_name == "day_of_week_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])
        issues_df['close_day_of_week'] = issues_df['closed_at'].dt.day_name()

        # Count issues by day of the week
        day_counts = issues_df.groupby('close_day_of_week').size().reindex(days_ordered, fill_value=0)

        # Prepare data for SARIMAX model
        data = day_counts.values

        # Fit SARIMAX model
        model = SARIMAX(data, order=(1, 0, 1), seasonal_order=(1, 0, 0, 7))
        model_fit = model.fit(disp=False)

        # Forecast for each day of the week
        forecast = model_fit.get_forecast(steps=7)
        predicted_values = forecast.predicted_mean

        # Create a DataFrame with forecasts
        forecast_df = pd.DataFrame({
            'day_of_week': days_ordered,
            'forecast': predicted_values
        })

        # Find the day with maximum predicted issues closed
        max_day = forecast_df.loc[forecast_df['forecast'].idxmax(), 'day_of_week']


        # Plot the forecast
        plt.figure(figsize=(10, 6))
        plt.bar(forecast_df['day_of_week'], forecast_df['forecast'], color='salmon')
        plt.axvline(x=max_day, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Day for Closed Issues: {max_day})")
        plt.ylabel("Forecasted Issues Closed")
        plt.xlabel("Day of the Week")
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
    elif metric_name == "month_of_max_issue_closed":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])
        issues_df['close_month'] = issues_df['closed_at'].dt.month_name()

        # Count issues by month
        month_counts = issues_df.groupby('close_month').size().reindex(months_ordered, fill_value=0)

        # Prepare data for SARIMAX model
        data = month_counts.values

        # Fit SARIMAX model
        model = SARIMAX(data, order=(1, 0, 1), seasonal_order=(1, 0, 0, 12))
        model_fit = model.fit(disp=False)

        # Forecast for each month
        forecast = model_fit.get_forecast(steps=12)
        predicted_values = forecast.predicted_mean

        # Create a DataFrame with forecasts
        forecast_df = pd.DataFrame({
            'month': months_ordered,
            'forecast': predicted_values
        })

        # Find the month with maximum predicted issues closed
        max_month = forecast_df.loc[forecast_df['forecast'].idxmax(), 'month']

        # Plot the forecast
        plt.figure(figsize=(12, 6))
        plt.bar(forecast_df['month'], forecast_df['forecast'], color='lightgreen')
        plt.axvline(x=max_month, color='red', linestyle='--')
        plt.title(f"Repo: {repo_name} (Max Month for Closed Issues: {max_month})")
        plt.ylabel("Forecasted Issues Closed")
        plt.xlabel("Month of the Year")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
    elif metric_name == "created_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['created_at'])
        issues_df['created_at'] = pd.to_datetime(issues_df['created_at'])
        daily_issues = issues_df.resample('D', on='created_at').size()

        # Fill missing dates with zeros
        daily_issues = daily_issues.reindex(pd.date_range(start=daily_issues.index.min(),
                                                          end=daily_issues.index.max()),
                                            fill_value=0)

        # Fit SARIMAX model
        model = SARIMAX(daily_issues,
                        order=(1, 1, 1),  # ARIMA parameters
                        seasonal_order=(1, 1, 1, 7))  # Seasonal parameters (weekly seasonality)
        model_fit = model.fit(disp=False)

        # Forecast the next 30 days
        forecast = model_fit.get_forecast(steps=30)
        forecast_mean = forecast.predicted_mean
        forecast_ci = forecast.conf_int()

        # Plot the forecast
        plt.figure(figsize=(14, 7))
        plt.plot(daily_issues.index, daily_issues.values, label='Historical Data')
        plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
        plt.fill_between(forecast_ci.index,
                         forecast_ci.iloc[:, 0],
                         forecast_ci.iloc[:, 1],
                         color='pink', alpha=0.3)
        plt.title(f'Issues Created Forecast for {repo_name} using SARIMAX')
        plt.xlabel('Date')
        plt.ylabel('Number of Issues')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
    elif metric_name == "closed_at":
        issues = body['issues']
        issues_df = pd.DataFrame(issues)
        issues_df = issues_df.dropna(subset=['closed_at'])  # Remove issues not closed yet
        issues_df['closed_at'] = pd.to_datetime(issues_df['closed_at'])

        # Group by date and count issues closed per day
        daily_issues = issues_df.resample('D', on='closed_at').size()

        # Fill missing dates with zeros
        daily_issues = daily_issues.reindex(pd.date_range(start=daily_issues.index.min(),
                                                          end=daily_issues.index.max()),
                                            fill_value=0)

        # Fit SARIMAX model
        model = SARIMAX(daily_issues,
                        order=(1, 1, 1),  # ARIMA parameters
                        seasonal_order=(1, 1, 1, 7))  # Seasonal parameters (weekly seasonality)
        model_fit = model.fit(disp=False)

        # Forecast the next 30 days
        forecast = model_fit.get_forecast(steps=30)
        forecast_mean = forecast.predicted_mean
        forecast_ci = forecast.conf_int()

        # Plot the forecast
        plt.figure(figsize=(14, 7))
        plt.plot(daily_issues.index, daily_issues.values, label='Historical Data')
        plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
        plt.fill_between(forecast_ci.index,
                         forecast_ci.iloc[:, 0],
                         forecast_ci.iloc[:, 1],
                         color='pink', alpha=0.3)
        plt.title(f'Issues Closed Forecast for {repo_name} using SARIMAX')
        plt.xlabel('Date')
        plt.ylabel('Number of Issues Closed')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
        return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
    elif metric_name == "pulls":
        pull_requests= body['pulls']
        if pull_requests:
            # Extract creation dates
            pr_dates = [pr['created_at'] for pr in pull_requests]
            pr_df = pd.DataFrame({'created_at': pd.to_datetime(pr_dates)})

            # Group by date and count pull requests per day
            daily_pulls = pr_df.resample('D', on='created_at').size()

            # Fill missing dates with zeros
            daily_pulls = daily_pulls.reindex(pd.date_range(start=daily_pulls.index.min(),
                                                            end=daily_pulls.index.max()),
                                              fill_value=0)

            # Fit SARIMAX model
            model = SARIMAX(daily_pulls,
                            order=(1, 1, 1),  # ARIMA parameters
                            seasonal_order=(1, 1, 1, 7))  # Seasonal parameters (weekly seasonality)
            model_fit = model.fit(disp=False)

            # Forecast the next 30 days
            forecast = model_fit.get_forecast(steps=30)
            forecast_mean = forecast.predicted_mean
            forecast_ci = forecast.conf_int()

            # Plot the forecast
            plt.figure(figsize=(14, 7))
            plt.plot(daily_pulls.index, daily_pulls.values, label='Historical Data')
            plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
            plt.fill_between(forecast_ci.index,
                             forecast_ci.iloc[:, 0],
                             forecast_ci.iloc[:, 1],
                             color='pink', alpha=0.3)
            plt.title(f'Pull Requests Forecast for {repo_name} using SARIMAX')
            plt.xlabel('Date')
            plt.ylabel('Number of Pull Requests')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "commits":
        commits = body['commits']
        if commits:
            # Extract commit dates
            commit_dates = [commit['created_at'] for commit in commits]
            commit_df = pd.DataFrame({'commit_date': pd.to_datetime(commit_dates)})

            # Group by date and count commits per day
            daily_commits = commit_df.resample('D', on='commit_date').size()

            # Fill missing dates with zeros
            daily_commits = daily_commits.reindex(pd.date_range(start=daily_commits.index.min(),
                                                                end=daily_commits.index.max()),
                                                  fill_value=0)

            # Fit SARIMAX model
            model = SARIMAX(daily_commits,
                            order=(1, 1, 1),  # ARIMA parameters
                            seasonal_order=(1, 1, 1, 7))  # Seasonal parameters (weekly seasonality)
            model_fit = model.fit(disp=False)

            # Forecast the next 30 days
            forecast = model_fit.get_forecast(steps=30)
            forecast_mean = forecast.predicted_mean
            forecast_ci = forecast.conf_int()

            # Plot the forecast
            plt.figure(figsize=(14, 7))
            plt.plot(daily_commits.index, daily_commits.values, label='Historical Data')
            plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
            plt.fill_between(forecast_ci.index,
                             forecast_ci.iloc[:, 0],
                             forecast_ci.iloc[:, 1],
                             color='pink', alpha=0.3)
            plt.title(f'Commits Forecast for {repo_name} using SARIMAX')
            plt.xlabel('Date')
            plt.ylabel('Number of Commits')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "branches":
        def simulate_branch_dates(branches, repo_start_date=None):
            if repo_start_date is None:
                repo_start_date = datetime.now() - timedelta(days=365 * 2)  # Default to 2 years ago

            # Create evenly distributed dates between repo start and now
            now = datetime.now()
            days_range = (now - repo_start_date).days
            branch_dates = [repo_start_date + timedelta(days=int(i * days_range / len(branches)))
                            for i in range(len(branches))]

            return branch_dates

        branches = body['branches']
        if branches:
            # Simulate branch creation dates
            branch_dates = simulate_branch_dates(branches)
            branch_df = pd.DataFrame({'branch_date': branch_dates})

            # Group by month for more meaningful forecasting (branches typically grow more slowly)
            monthly_branches = branch_df.resample('M', on='branch_date').size()

            # Fit SARIMAX model
            model = SARIMAX(monthly_branches,
                            order=(1, 1, 1),  # ARIMA parameters
                            seasonal_order=(1, 1, 1, 12))  # Seasonal parameters (yearly seasonality)
            model_fit = model.fit(disp=False)

            # Forecast the next 12 months
            forecast = model_fit.get_forecast(steps=12)
            forecast_mean = forecast.predicted_mean
            forecast_ci = forecast.conf_int()

            # Plot the forecast
            plt.figure(figsize=(14, 7))
            plt.plot(monthly_branches.index, monthly_branches.values, label='Historical Data')
            plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
            plt.fill_between(forecast_ci.index,
                             forecast_ci.iloc[:, 0],
                             forecast_ci.iloc[:, 1],
                             color='pink', alpha=0.3)
            plt.title(f'Branches Forecast for {repo_name} using SARIMAX')
            plt.xlabel('Date')
            plt.ylabel('Number of Branches')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "releases":
        releases = body['releases']
        if releases:
            # Extract release dates
            release_dates = [r['created_at'] for r in releases if r['created_at'] is not None]
            release_df = pd.DataFrame({'release_date': pd.to_datetime(release_dates)})

            # Group by month for more meaningful forecasting (releases are typically sparse)
            monthly_releases = release_df.resample('M', on='release_date').size()

            # Fill missing months with zeros
            monthly_releases = monthly_releases.reindex(pd.date_range(start=monthly_releases.index.min(),
                                                                      end=monthly_releases.index.max(),
                                                                      freq='M'),
                                                        fill_value=0)

            # Fit SARIMAX model
            model = SARIMAX(monthly_releases,
                            order=(1, 1, 1),  # ARIMA parameters
                            seasonal_order=(1, 1, 1, 12))  # Seasonal parameters (yearly seasonality)
            model_fit = model.fit(disp=False)

            # Forecast the next 12 months
            forecast = model_fit.get_forecast(steps=12)
            forecast_mean = forecast.predicted_mean
            forecast_ci = forecast.conf_int()

            # Plot the forecast
            plt.figure(figsize=(14, 7))
            plt.plot(monthly_releases.index, monthly_releases.values, label='Historical Data')
            plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
            plt.fill_between(forecast_ci.index,
                             forecast_ci.iloc[:, 0],
                             forecast_ci.iloc[:, 1],
                             color='pink', alpha=0.3)
            plt.title(f'Releases Forecast for {repo_name} using SARIMAX')
            plt.xlabel('Date')
            plt.ylabel('Number of Releases')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    elif metric_name == "contributors":
        def simulate_contributor_timeline(contributors):
            # Create a timeline of cumulative contributor counts
            # This assumes contributors joined the project over time
            now = datetime.now()
            start_date = now - timedelta(days=365 * 2)  # Default to 2 years ago

            # Sort contributors by contribution count (higher count likely means earlier contribution)
            contributors.sort(key=lambda x: x.get('contributions', 0), reverse=True)

            # Create evenly distributed dates for contributor additions
            days_range = (now - start_date).days
            contrib_dates = [start_date + timedelta(days=int(i * days_range / len(contributors)))
                             for i in range(len(contributors))]

            # Create a DataFrame with cumulative count by date
            df = pd.DataFrame({'date': contrib_dates})
            df['cumulative_contributors'] = range(1, len(contributors) + 1)

            return df

        contributors = body['contributors']
        if contributors:
            # Create a simulated timeline of contributor growth
            contrib_timeline = simulate_contributor_timeline(contributors)

            # Group by month for more meaningful forecasting
            monthly_contributors = contrib_timeline.resample('M', on='date').max()

            # Fit SARIMAX model
            model = SARIMAX(monthly_contributors,
                            order=(1, 1, 1),  # ARIMA parameters
                            seasonal_order=(1, 1, 1, 12))  # Seasonal parameters (yearly seasonality)
            model_fit = model.fit(disp=False)

            # Forecast the next 12 months
            forecast = model_fit.get_forecast(steps=12)
            forecast_mean = forecast.predicted_mean
            forecast_ci = forecast.conf_int()

            # Plot the forecast
            plt.figure(figsize=(14, 7))
            plt.plot(monthly_contributors.index, monthly_contributors.values, label='Historical Data')
            plt.plot(forecast_mean.index, forecast_mean, 'r--', label='SARIMAX Forecast')
            plt.fill_between(forecast_ci.index,
                             forecast_ci.iloc[:, 0],
                             forecast_ci.iloc[:, 1],
                             color='pink', alpha=0.3)
            plt.title(f'Contributors Forecast for {repo_name} using SARIMAX')
            plt.xlabel('Date')
            plt.ylabel('Number of Contributors')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(LOCAL_IMAGE_PATH + IMAGE_NAME)
            return {"url": upload_image_to_gcp_bucket(LOCAL_IMAGE_PATH + IMAGE_NAME, IMAGE_NAME)}
        return {}
    return {}

if __name__ == '__main__':
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host='0.0.0.0', port=int(os.environ.get("PORT", "8080")))
