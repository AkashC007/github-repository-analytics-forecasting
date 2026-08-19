import os
import json
import requests
from datetime import datetime, timedelta
import pandas as pd
from collections import Counter, defaultdict

# Original imports from your Flask app
from bs4 import BeautifulSoup
from flask import Flask, jsonify, request, make_response, Response
from flask_cors import CORS
import dateutil.relativedelta
from dateutil import *
from datetime import date, datetime, timedelta
import pandas as pd
import requests
import pprint
from dotenv import load_dotenv

load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)

GITHUB_API_URL = "https://api.github.com/"
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("REQUEST_TIMEOUT_SECONDS", "30"))
MODEL_REQUEST_TIMEOUT_SECONDS = float(os.environ.get("MODEL_REQUEST_TIMEOUT_SECONDS", "180"))


def github_get(url, **kwargs):
    return requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS, **kwargs)


def request_model_forecast(url, **kwargs):
    return requests.post(url, timeout=MODEL_REQUEST_TIMEOUT_SECONDS, **kwargs)


@app.route('/health', methods=['GET'])
def health():
    return {"service": "github-api", "status": "ok"}



# Add response headers to accept all types of requests
def build_preflight_response():
    response = make_response()
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type")
    response.headers.add("Access-Control-Allow-Methods", "PUT, GET, POST, DELETE, OPTIONS")
    return response


# Modify response headers when returning to the origin
def build_actual_response(response):
    response.headers.set("Access-Control-Allow-Origin", "*")
    response.headers.set("Access-Control-Allow-Methods", "PUT, GET, POST, DELETE, OPTIONS")
    return response


@app.route('/api/github', methods=['POST'])
def github():
    body = request.get_json(silent=True) or {}
    repo_name = body.get('repository', '')
    model_type = body.get('model_type', '')
    if repo_name.count('/') != 1:
        return jsonify({"error": "repository must use owner/name format"}), 400
    if model_type not in {"lstm", "prophet", "statsmodels"}:
        return jsonify({"error": "model_type must be lstm, prophet, or statsmodels"}), 400
    token = os.environ.get('GITHUB_TOKEN')
    GITHUB_URL = GITHUB_API_URL
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    params = {"state": "open"}
    repository_url = GITHUB_URL + "repos/" + repo_name

    repository = github_get(repository_url, headers=headers)
    repository = repository.json()

    # Replace the current loop in the github() function with this code
    today = date.today()
    issues_response = []
    pull_response = []
    commit_response = []
    branch_response = []
    releases_response = []
    contributors_response = []

    for i in range(24):
        last_month = today + dateutil.relativedelta.relativedelta(months=-1)
        types = 'type:issue'
        repo = 'repo:' + repo_name
        ranges = 'created:' + str(last_month) + '..' + str(today)
        per_page = 'per_page=100'

        # Implement pagination to get all issues
        page = 1
        has_more_pages = True

        while has_more_pages:
            # Add page parameter to the query
            search_query = types + ' ' + repo + ' ' + ranges
            query_url = f"{GITHUB_URL}search/issues?q={search_query}&{per_page}&page={page}"

            # Fetch the current page of issues
            search_issues = github_get(query_url, headers=headers, params=params)
            search_issues = search_issues.json()

            issues_items = []
            try:
                issues_items = search_issues.get("items", [])
                total_count = search_issues.get("total_count", 0)

                # Check if we've reached the GitHub API search limit (1000 results)
                if total_count > 1000 and page * 100 >= 1000:
                    print(f"Warning: GitHub API limits search results to 1000. Total count is {total_count}")
                    has_more_pages = False

            except KeyError:
                error = {"error": "Data Not Available"}
                resp = Response(json.dumps(error), mimetype='application/json')
                resp.status_code = 500
                return resp

            # Process the issues on the current page
            if not issues_items:
                has_more_pages = False
            else:
                for issue in issues_items:
                    label_name = []
                    data = {}
                    current_issue = issue
                    data['issue_number'] = current_issue["number"]
                    data['created_at'] = current_issue["created_at"][0:10]
                    if current_issue["closed_at"] is None:
                        data['closed_at'] = current_issue["closed_at"]
                    else:
                        data['closed_at'] = current_issue["closed_at"][0:10]
                    for label in current_issue["labels"]:
                        label_name.append(label["name"])
                    data['labels'] = label_name
                    data['State'] = current_issue["state"]
                    data['Author'] = current_issue["user"]["login"]
                    issues_response.append(data)

            # Check if we need to fetch the next page
            # if len(issues_items) < 100:
            has_more_pages = False

            # Move to the next page
            page += 1

        today = last_month

    # GET PULL REQUESTS
    for i in range(2):

        per_page = 'per_page=100'
        page = 'page='
        search_query = per_page + "&" + page + f'{i}'
        # Append the search query to the GitHub API URL
        query_url = GITHUB_URL + "repos/" + repo_name + "/pulls?state=all&" + search_query
        # requsets.get will fetch requested query_url from the GitHub API
        search_pull_requests = github_get(query_url, headers=headers, params=params)
        # Convert the data obtained from GitHub API to JSON format
        search_pull_requests = search_pull_requests.json()
        pull_items = []
        pull_items = search_pull_requests
        if pull_items is None:
            continue
        for pull_req in pull_items:
            label_name = []
            data = {}
            current_pull_req = pull_req
            # Get issue number
            created_at_date = datetime.strptime(current_pull_req["created_at"][0:10], "%Y-%m-%d")
            max_date = datetime.strptime("2020-11-19", "%Y-%m-%d")
            if created_at_date > max_date:
                data['pull_req_number'] = current_pull_req["number"]
                # Get created date of issue
                data['created_at'] = current_pull_req["created_at"][0:10]
                if current_pull_req["closed_at"] == None:
                    data['closed_at'] = current_pull_req["closed_at"]
                else:
                    # Get closed date of issue
                    data['closed_at'] = current_pull_req["closed_at"][0:10]
                for label in current_pull_req["labels"]:
                    # Get label name of issue
                    label_name.append(label["name"])
                data['labels'] = label_name
                # It gives state of issue like closed or open
                data['State'] = current_pull_req["state"]
                # Get Author of issue
                data['Author'] = current_pull_req["user"]["login"]
                pull_response.append(data)

    n = 0
    # Iterating to get issues for every month for the past 2 months
    for i in range(60):
        per_page = 'per_page=100'
        page = 'page='
        search_query = per_page + "&" + page + f'{i}'
        # repo_name = 'angular/angular'
        # Append the search query to the GitHub API URL
        query_url = GITHUB_URL + "repos/" + repo_name + "/commits?" + search_query
        # requsets.get will fetch requested query_url from the GitHub API
        search_commits = github_get(query_url, headers=headers, params=params)
        # Convert the data obtained from GitHub API to JSON format
        search_commits = search_commits.json()
        # print(search_commits)

        commits_items = []
        commits_items = search_commits
        if commits_items is None:
            continue
        for commit_req in commits_items:
            label_name = []
            data = {}
            current_commit = commit_req
            # Get issue number
            # print("pulls: \n",current_commit)
            created_at_date = datetime.strptime(current_commit["commit"]["author"]["date"][0:10], "%Y-%m-%d")
            max_date = datetime.strptime("2020-11-19", "%Y-%m-%d")
            if created_at_date > max_date:
                n = n + 1
                data['commit_number'] = n
                # Get created date of issue
                data['created_at'] = current_commit["commit"]["author"]["date"][0:10]
                commit_response.append(data)

    today = date.today()
    n = 0
    for i in range(1):

        last_month = today + dateutil.relativedelta.relativedelta(months=-1)
        ranges = 'created:' + str(last_month) + '..' + str(today)
        per_page = 'per_page=100'
        search_query = per_page + "&" + ranges

        # Append the search query to the GitHub API URL
        query_url = GITHUB_URL + "repos/" + repo_name + "/branches?" + search_query
        # requsets.get will fetch requested query_url from the GitHub API
        search_branches = github_get(query_url, headers=headers, params=params)
        # Convert the data obtained from GitHub API to JSON format
        search_branches = search_branches.json()
        # print(search_branches)

        branch_items = []
        branch_items = search_branches
        if branch_items is None:
            continue
        for branch_req in branch_items:
            data = {}
            current_branch = branch_req
            # Get issue number
            # print("pulls: \n",current_branch)
            n = n + 1
            data['branch_number'] = n
            # Get branch name
            data['branch_name'] = current_branch["name"]
            branch_response.append(data)

    n = 0
    for i in range(1):

        last_month = today + dateutil.relativedelta.relativedelta(months=-1)
        ranges = 'created:' + str(last_month) + '..' + str(today)
        per_page = 'per_page=100'
        search_query = per_page + "&" + ranges

        # Append the search query to the GitHub API URL
        query_url = GITHUB_URL + "repos/" + repo_name + "/releases?" + search_query
        # requsets.get will fetch requested query_url from the GitHub API
        search_releases = github_get(query_url, headers=headers, params=params)
        # Convert the data obtained from GitHub API to JSON format
        search_releases = search_releases.json()
        # print(search_releases)

        releases_items = []
        releases_items = search_releases
        if releases_items is None:
            continue
        for releases in releases_items:
            label_name = []
            data = {}
            current_release = releases
            # Get issue number
            # print("pulls: \n",current_release)
            n = n + 1
            data['release_number'] = n
            # Get created date of issue
            data['created_at'] = current_release["created_at"][0:10]
            # Get release name
            data['name'] = current_release["name"]
            # Get Author of issue
            # data['Author'] = current_release["author"]["login"]
            releases_response.append(data)

    n = 0
    for i in range(1):

        query_url = GITHUB_URL + "repos/" + repo_name + "/contributors" + "?anon=1"
        # requsets.get will fetch requested query_url from the GitHub API
        search_contributors = github_get(query_url, headers=headers, params=params)
        # Convert the data obtained from GitHub API to JSON format
        search_contributors = search_contributors.json()
        # print(search_contributors)

        contributor_items = []
        contributor_items = search_contributors
        if contributor_items is None:
            continue
        for contributor in contributor_items:
            label_name = []
            data = {}
            current_contributor = contributor
            # print(type(current_contributor))
            # Get issue number
            # print("pulls: \n",current_contributor)
            n = n + 1
            data['contributor_number'] = n
            data['contributions'] = current_contributor["contributions"]
            data['contributor_name'] = current_contributor.get("login")  # GET ALL the contributors
            contributors_response.append(data)

    # Fix: Use the correct variable name issues_response
    df = pd.DataFrame(issues_response)

    # Daily Created Issues
    df_created_at = df.groupby(['created_at'], as_index=False).count()
    dataFrameCreated = df_created_at[['created_at', 'issue_number']]
    dataFrameCreated.columns = ['date', 'count']

    '''
    Monthly Created Issues
    Format the data by grouping the data by month
    '''
    created_at = df['created_at']
    month_issue_created = pd.to_datetime(
        pd.Series(created_at), format='%Y-%m-%d')
    month_issue_created.index = month_issue_created.dt.to_period('M')
    month_issue_created = month_issue_created.groupby(level=0).size()
    month_issue_created = month_issue_created.reindex(pd.period_range(
        month_issue_created.index.min(), month_issue_created.index.max(), freq='M'), fill_value=0)
    month_issue_created_dict = month_issue_created.to_dict()
    created_at_issues = []
    for key in month_issue_created_dict.keys():
        array = [str(key), month_issue_created_dict[key]]
        created_at_issues.append(array)

    '''
    Monthly Closed Issues
    Format the data by grouping the data by month
    '''

    closed_at = df['closed_at'].sort_values(ascending=True)
    month_issue_closed = pd.to_datetime(
        pd.Series(closed_at), format='%Y-%m-%d')
    month_issue_closed.index = month_issue_closed.dt.to_period('M')
    month_issue_closed = month_issue_closed.groupby(level=0).size()
    month_issue_closed = month_issue_closed.reindex(pd.period_range(
        month_issue_closed.index.min(), month_issue_closed.index.max(), freq='M'), fill_value=0)
    month_issue_closed_dict = month_issue_closed.to_dict()
    closed_at_issues = []
    for key in month_issue_closed_dict.keys():
        array = [str(key), month_issue_closed_dict[key]]
        closed_at_issues.append(array)

    # After processing the monthly closed issues, add this code:

    '''
    Weekly Closed Issues
    Format the data by grouping by week
    '''
    closed_at_weekly = df['closed_at'].dropna()  # Remove None values
    if not closed_at_weekly.empty:
        # Convert to datetime and group by week
        week_issue_closed = pd.to_datetime(closed_at_weekly)
        # Use the last day of the week (Sunday) as the key
        week_issue_closed = week_issue_closed.dt.to_period('W').dt.end_time.dt.date
        # Count occurrences of each week
        weekly_counts = Counter(week_issue_closed)

        # Get the min and max dates to ensure we have all weeks
        min_date = min(weekly_counts.keys())
        max_date = max(weekly_counts.keys())

        # Generate all weeks in the range
        current = min_date
        closed_issues_by_week = []
        while current <= max_date:
            # Get the end of week date (Sunday)
            end_of_week = current + timedelta(days=(6 - current.weekday()))
            if end_of_week > max_date:
                end_of_week = max_date

            count = weekly_counts.get(end_of_week, 0)
            closed_issues_by_week.append([end_of_week.strftime('%Y-%m-%d'), count])

            # Move to next week
            current = end_of_week + timedelta(days=1)
    else:
        closed_issues_by_week = []

    day_of_week_max_issue_created_body = {
        "issues": issues_response,
        "repo": repo_name.split("/")[1]
    }

    day_of_week_max_issue_closed_body = {
        "issues": issues_response,
        "repo": repo_name.split("/")[1]
    }

    month_of_year_max_issue_closed_body = {
        "issues": issues_response,
        "repo": repo_name.split("/")[1]
    }

    created_at_body = {
        "issues": issues_response,
        "repo": repo_name.split("/")[1]
    }
    closed_at_body = {
        "issues": issues_response,
        "repo": repo_name.split("/")[1]
    }
    pull_request_body = {
        "pulls": pull_response,
        "repo": repo_name.split("/")[1]
    }
    commits_body = {
        "commits": commit_response,
        "repo": repo_name.split("/")[1]
    }
    branch_body = {
        "branches": branch_response,
        "repo": repo_name.split("/")[1]
    }
    release_body = {
        "releases": releases_response,
        "repo": repo_name.split("/")[1]
    }
    contributors_body = {
        "contributors": contributors_response,
        "repo": repo_name.split("/")[1]
    }

    MODEL_BASE_URL = os.environ.get('MODEL_BASE_URL', 'http://localhost:8080').rstrip('/')
    MODEL_API_URL = MODEL_BASE_URL + "/api"

    created_at_forecast_response = None
    closed_at_forecast_response = None
    pull_forecast_response = None
    commits_forecast_response = None
    day_of_week_max_issue_created_forecast_response = None
    day_of_week_max_issue_closed_forecast_response = None
    month_of_year_max_issue_closed_forecast_response = None
    branch_response = None
    releases_response = None
    contributor_response = None

    if model_type == "lstm":
        day_of_week_max_issue_created_forecast_response = request_model_forecast(
            MODEL_API_URL + "/lstm/forecast/day_of_week_max_issue_created",
            json=day_of_week_max_issue_created_body,
            headers={'content-type': 'application/json'})

        day_of_week_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/lstm/forecast/day_of_week_max_issue_closed",
            json=day_of_week_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        month_of_year_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/lstm/forecast/month_of_max_issue_closed",
            json=month_of_year_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        created_at_forecast_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/created_at",
                                                     json=created_at_body,
                                                     headers={'content-type': 'application/json'})

        closed_at_forecast_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/closed_at",
                                                    json=closed_at_body,
                                                    headers={'content-type': 'application/json'})

        pull_forecast_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/pulls",
                                               json=pull_request_body,
                                               headers={'content-type': 'application/json'})

        commits_forecast_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/commits",
                                                  json=commits_body,
                                                  headers={'content-type': 'application/json'})

        branch_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/branches",
                                        json=branch_body,
                                        headers={'content-type': 'application/json'})

        releases_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/releases",
                                          json=release_body,
                                          headers={'content-type': 'application/json'})

        contributor_response = request_model_forecast(MODEL_API_URL + "/lstm/forecast/contributors",
                                             json=contributors_body,
                                             headers={'content-type': 'application/json'})
    elif model_type == "prophet":
        day_of_week_max_issue_created_forecast_response = request_model_forecast(
            MODEL_API_URL + "/prophet/forecast/day_of_week_max_issue_created",
            json=day_of_week_max_issue_created_body,
            headers={'content-type': 'application/json'})

        day_of_week_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/prophet/forecast/day_of_week_max_issue_closed",
            json=day_of_week_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        month_of_year_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/prophet/forecast/month_of_max_issue_closed",
            json=month_of_year_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        created_at_forecast_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/created_at",
                                                     json=created_at_body,
                                                     headers={'content-type': 'application/json'})

        closed_at_forecast_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/closed_at",
                                                    json=closed_at_body,
                                                    headers={'content-type': 'application/json'})

        pull_forecast_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/pulls",
                                               json=pull_request_body,
                                               headers={'content-type': 'application/json'})

        commits_forecast_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/commits",
                                                  json=commits_body,
                                                  headers={'content-type': 'application/json'})

        branch_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/branches",
                                        json=branch_body,
                                        headers={'content-type': 'application/json'})

        releases_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/releases",
                                          json=release_body,
                                          headers={'content-type': 'application/json'})

        contributor_response = request_model_forecast(MODEL_API_URL + "/prophet/forecast/contributors",
                                             json=contributors_body,
                                             headers={'content-type': 'application/json'})
    elif model_type == "statsmodels":
        day_of_week_max_issue_created_forecast_response = request_model_forecast(
            MODEL_API_URL + "/statsmodels/forecast/day_of_week_max_issue_created",
            json=day_of_week_max_issue_created_body,
            headers={'content-type': 'application/json'})

        day_of_week_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/statsmodels/forecast/day_of_week_max_issue_closed",
            json=day_of_week_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        month_of_year_max_issue_closed_forecast_response = request_model_forecast(
            MODEL_API_URL + "/statsmodels/forecast/month_of_max_issue_closed",
            json=month_of_year_max_issue_closed_body,
            headers={'content-type': 'application/json'})

        created_at_forecast_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/created_at",
                                                     json=created_at_body,
                                                     headers={'content-type': 'application/json'})

        closed_at_forecast_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/closed_at",
                                                    json=closed_at_body,
                                                    headers={'content-type': 'application/json'})

        pull_forecast_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/pulls",
                                               json=pull_request_body,
                                               headers={'content-type': 'application/json'})

        commits_forecast_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/commits",
                                                  json=commits_body,
                                                  headers={'content-type': 'application/json'})

        branch_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/branches",
                                        json=branch_body,
                                        headers={'content-type': 'application/json'})

        releases_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/releases",
                                          json=release_body,
                                          headers={'content-type': 'application/json'})

        contributor_response = request_model_forecast(MODEL_API_URL + "/statsmodels/forecast/contributors",
                                             json=contributors_body,
                                             headers={'content-type': 'application/json'})

    def extract_url_from_response(response):
        if response is None:
            return None

        try:
            response_data = response.json()
            # Check if response_data is a dictionary and has 'url' key
            if isinstance(response_data, dict) and 'url' in response_data:
                return response_data['url']
        except ValueError:
            return None

        return None

    '''
    Create the final response that consists of:
        1. GitHub repository data obtained from GitHub API
        2. Google cloud image urls of created and closed issues obtained from LSTM microservice
    '''
    json_response = {
        "created_issues_by_month": created_at_issues,
        "closed_issues_by_month": closed_at_issues,
        "closed_issues_by_week": closed_issues_by_week,
        "starCount": repository["stargazers_count"],
        "forkCount": repository["forks_count"],
        "forecasts": {
            "day_of_week_max_issue_created": extract_url_from_response(day_of_week_max_issue_created_forecast_response),
            "day_of_week_max_issue_closed": extract_url_from_response(day_of_week_max_issue_closed_forecast_response),
            "month_of_year_max_issue_closed": extract_url_from_response(
                month_of_year_max_issue_closed_forecast_response),
            "created_at": extract_url_from_response(created_at_forecast_response),
            "closed_at": extract_url_from_response(closed_at_forecast_response),
            "pull_requests": extract_url_from_response(pull_forecast_response),
            "commits": extract_url_from_response(commits_forecast_response),
            "branches": extract_url_from_response(branch_response),
            "releases": extract_url_from_response(releases_response),
            "contributors": extract_url_from_response(contributor_response)
        }
    }
    # Return the response back to client (React app)
    return jsonify(json_response)


# Run Flask app server on port 5000
if __name__ == '__main__':
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host='0.0.0.0', port=int(os.environ.get("PORT", "5000")))
