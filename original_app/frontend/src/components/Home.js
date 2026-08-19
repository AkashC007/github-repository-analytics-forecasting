import * as React from "react";
import { useState } from "react";
import Box from "@mui/material/Box";
import Drawer from "@mui/material/Drawer";
import AppBar from "@mui/material/AppBar";
import CssBaseline from "@mui/material/CssBaseline";
import Toolbar from "@mui/material/Toolbar";
import List from "@mui/material/List";
import Typography from "@mui/material/Typography";
import Divider from "@mui/material/Divider";
import ListItem from "@mui/material/ListItem";
import ListItemText from "@mui/material/ListItemText";
import {
  ListItemButton,
  MenuItem,
  Select,
  FormControl,
  InputLabel,
} from "@mui/material";
// Import custom components
import BarCharts from "./BarCharts";
import Loader from "./Loader";
import LineCharts from "./LineCharts";
import StackedBarCharts from "./StackedBarCharts";


const drawerWidth = 240;

// Sample data structure removed - will be loaded from API

// List of GitHub repositories
const repositories = [
  { key: "meta-llama/llama3", value: "Llama3" },
  { key: "ollama/ollama", value: "Ollama" },
  { key: "langchain-ai/langchain", value: "LangChain" },
  { key: "langchain-ai/langgraph", value: "LangGraph" },
  { key: "microsoft/autogen", value: "Autogen" },
  { key: "openai/openai-cookbook", value: "OpenAI Cookbook" },
  { key: "elastic/elasticsearch", value: "Elasticsearch" },
  { key: "milvus-io/pymilvus", value: "Milvus" },
];

// List of available forecasting models
const forecastingModels = [
  { key: "lstm", value: "LSTM (TensorFlow/Keras)" },
  { key: "prophet", value: "Prophet" },
  { key: "statsmodels", value: "StatsModels" },
];

export default function Home() {
  const [loading, setLoading] = useState(false);
  const [repository, setRepository] = useState({
    key: "meta-llama/llama3",
    value: "Llama3",
  });
  const [modelType, setModelType] = useState("lstm"); // Default model is LSTM
  const [githubRepoData, setGithubData] = useState([]);

  const handleRepositoryChange = (repo) => {
    setRepository(repo);
  };

  const handleModelChange = (event) => {
    setModelType(event.target.value);
  };

  // Format the raw data for charting
  const formatChartData = (data) => {
    if (!data) return [];
    return data.map(item => [item[0], item[1]]);
  };

  // Group data by month for monthly view
  const formatMonthlyData = (data) => {
    if (!data || !Array.isArray(data)) return [];

    const monthMap = {};

    data.forEach(item => {
      if (!item || !Array.isArray(item) || item.length < 2) return;

      const dateString = item[0];
      const count = item[1];

      // Extract month from date string (assuming format contains "YYYY-MM" somewhere)
      const monthMatch = dateString.match(/(\d{4}-\d{2})/);
      if (monthMatch && monthMatch[1]) {
        const monthId = monthMatch[1];

        if (!monthMap[monthId]) {
          monthMap[monthId] = {
            monthId: monthId,
            count: 0
          };
        }

        monthMap[monthId].count += count;
      }
    });

    // Convert the map to an array sorted by month
    return Object.values(monthMap)
      .sort((a, b) => a.monthId.localeCompare(b.monthId))
      .map(month => [month.monthId, month.count]);
  };

  // Fetch data from the Flask microservice on component load or repository/model change
  React.useEffect(() => {
    setLoading(true);
    const requestOptions = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        repository: repository.key,
        model_type: modelType,
      }),
    };
    const apiBaseURL = (process.env.REACT_APP_API_BASE_URL || "").replace(/\/$/, "");
    const backendURL = `${apiBaseURL}/api/github`;

    fetch(backendURL, requestOptions)

      .then((res) => res.json())
      .then(
        (result) => {
          console.log("API Response:", result);
          setLoading(false);

          // Process the data for charts
          const processedData = {
            // Total issues count
            issuesCount: result.issues_count || 0,
            // Create monthly issues data from API
            monthlyCreatedIssues: result.created_issues_by_month ?
              formatChartData(result.created_issues_by_month) : [],
            // Weekly closed issues data from API
            weeklyClosedIssues: result.closed_issues_by_week || [],
            monthlyClosedIssues: result.closed_issues_by_month || [] ,
            // Stars count
            starsCount: [[repository.value, result.starCount || 0]],
            // Forks count
            forksCount: [[repository.value, result.forkCount || 0]],
            // Issues list
            issuesList: result.issues || [],
            // Additional data for forecasting
            forecastResults: result.forecasts || {}
          };

          console.log("Weekly closed issues data:", processedData.weeklyClosedIssues);

          setGithubData(processedData);
        },
        (error) => {
          console.log(error);
          setLoading(false);
          setGithubData([]);
        }
      );
  }, [repository, modelType]);

  return (
    <Box sx={{ display: "flex" }}>
      <CssBaseline />
      {/* Application Header */}
      <AppBar
        position="fixed"
        sx={{ zIndex: (theme) => theme.zIndex.drawer + 1 }}
      >
        <Toolbar>
          <Typography variant="h6" noWrap component="div">
            GitHub Repository Analysis - {repository.value}
          </Typography>
        </Toolbar>
      </AppBar>

      {/* Left Drawer */}
      <Drawer
        variant="permanent"
        sx={{
          width: drawerWidth,
          flexShrink: 0,
          [`& .MuiDrawer-paper`]: {
            width: drawerWidth,
            boxSizing: "border-box",
          },
        }}
      >
        <Toolbar />
        <Box sx={{ overflow: "auto" }}>
          <List>
            {repositories.map((repo) => (
              <ListItem
                button
                key={repo.key}
                onClick={() => handleRepositoryChange(repo)}
                disabled={loading && repo.value !== repository.value}
              >
                <ListItemButton selected={repo.value === repository.value}>
                  <ListItemText primary={repo.value} />
                </ListItemButton>
              </ListItem>
            ))}
          </List>
        </Box>
      </Drawer>

      <Box component="main" sx={{ flexGrow: 1, p: 3 }}>
        <Toolbar />
        {loading ? (
          <Loader />
        ) : (
          <div>
            {/* Repository Stats */}
            <Box sx={{ mb: 3 }}>
              <Typography variant="h5" gutterBottom>
                Repository Stats
              </Typography>
              <Typography variant="body1">
                Total Issues: <b>{githubRepoData.issuesCount || 0}</b>
              </Typography>
            </Box>

            {/* Charts Section */}
            <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 3 }}>
              {/* Stats charts in first row */}
              <Box sx={{ width: '48%' }}>
                <BarCharts
                  title={`Stars Count for ${repository.value}`}
                  data={githubRepoData.starsCount || []}
                />
              </Box>
              <Box sx={{ width: '48%' }}>
                <BarCharts
                  title={`Forks Count for ${repository.value}`}
                  data={githubRepoData.forksCount || []}
                />
              </Box>

              {/* Issue charts */}
              <Box sx={{ width: '100%' }}>
                <LineCharts
                  title={`Monthly Created Issues for ${repository.value}`}
                  data={githubRepoData.monthlyCreatedIssues || []}
                />
              </Box>
              <Box sx={{ width: '100%' }}>
                <LineCharts
                  title={`Weekly Closed Issues for ${repository.value}`}
                  data={githubRepoData.weeklyClosedIssues || []}
                />
              </Box>
              <Box sx={{ width: '100%' }}>
                <StackedBarCharts
                  title={`Created vs Closed Issues for ${repository.value} (monthly)`}
                  data1={githubRepoData.monthlyCreatedIssues || []}
                  data2={githubRepoData.monthlyClosedIssues || []}
                />
              </Box>
            </Box>

            {/* Issue List */}
            <Box sx={{ mt: 4 }}>
              <Typography variant="h5" gutterBottom>
                Recent Issues
              </Typography>
              {githubRepoData.issuesList && githubRepoData.issuesList.length > 0 ? (
                <List sx={{ bgcolor: 'background.paper' }}>
                  {githubRepoData.issuesList.slice(0, 5).map((issue, index) => (
                    <ListItem key={index} divider>
                      <ListItemText
                        primary={`#${issue.issue_number}: ${issue.issue_title}`}
                        secondary={`Created: ${issue.created_at} | State: ${issue.State} | Author: ${issue.Author}`}
                      />
                    </ListItem>
                  ))}
                </List>
              ) : (
                <Typography>No issues data available</Typography>
              )}
            </Box>

            <Divider sx={{ my: 4, borderBlockWidth: "3px", borderBlockColor: "#FFA500" }} />

            {/* Forecasting Model Selector */}
            <Typography fontWeight="500" sx={{ my: 1 }} variant="h6">
              Select the forecasting model
            </Typography>

            <FormControl sx={{ my: 1, width: 250 }} size="small">
              <InputLabel id="model-select-label">Forecasting Model</InputLabel>
              <Select
                labelId="model-select-label"
                value={modelType}
                label="Forecasting Model"
                onChange={handleModelChange}
              >
                {forecastingModels.map((model) => (
                  <MenuItem key={model.key} value={model.key}>
                    {model.value}
                  </MenuItem>
                ))}
              </Select>
            </FormControl>

            {/* Timeseries Forecasting Results */}
            {githubRepoData.forecastResults && Object.keys(githubRepoData.forecastResults).length > 0 && (
              <div>
                <Box sx={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                  <Typography variant="h6" component="h2">
                    Forecasting Results
                  </Typography>
                  <ol>
                    <li style={{ marginBottom: "10px" }}>
                      <Typography fontWeight={"500"} display={"inline"}>
                        The day of the week maximum number of issues created:{" "}
                      </Typography>
                      <Box>
                        <img
                          style={{width: "50%"}}
                          src={githubRepoData.forecastResults.day_of_week_max_issue_created}
                          alt={"Day of the week maximum number of issues created forecast image"}
                          loading={"lazy"}
                        />
                      </Box>
                    </li>
                    <li style={{ marginBottom: "10px" }}>
                      <Typography fontWeight={"500"} display={"inline"}>
                        The day of the week maximum number of issues closed:{" "}
                      </Typography>
                      <Box>
                        <img
                          style={{width: "50%"}}
                          src={githubRepoData.forecastResults.day_of_week_max_issue_closed}
                          alt={"Day of the week maximum number of issues closed forecast image"}
                          loading={"lazy"}
                        />
                      </Box>
                    </li>
                    <li style={{ marginBottom: "10px" }}>
                      <Typography fontWeight={"500"} display={"inline"}>
                        The month of the year that has maximum number of issues
                        closed:
                      </Typography>
                      <Box>
                        <img
                          style={{width: "50%"}}
                          src={githubRepoData.forecastResults.month_of_year_max_issue_closed}
                          alt={"Month of the year that has maximum number of issues forecast image"}
                          loading={"lazy"}
                        />
                      </Box>
                    </li>
                    {/* Forecast Images - only show if available */}
                    {githubRepoData.forecastResults.created_at && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of created issues forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.created_at}
                            alt={"Created issues forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                    {githubRepoData.forecastResults.closed_at && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of closed issues forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.closed_at}
                            alt={"Closed issues forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                    {githubRepoData.forecastResults.pull_requests && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of pull requests forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.pull_requests}
                            alt={"Pull requests forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                    {githubRepoData.forecastResults.closed_at && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of commits forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.commits}
                            alt={"Commits forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                    {githubRepoData.forecastResults.branches && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of branches forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.branches}
                            alt={"Branches forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                    {githubRepoData.forecastResults.releases ? (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of releases forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.releases}
                            alt={"Releases issues forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    ): <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            No releases forecast available
                          </Typography>
                        </li>
                    </>
                    }
                    {githubRepoData.forecastResults.contributors && (
                      <>
                        <li style={{ marginBottom: "10px" }}>
                          <Typography fontWeight={"500"}>
                            Plot of contributors forecast
                          </Typography>
                        </li>
                        <Box>
                          <img
                            style={{width: "50%"}}
                            src={githubRepoData.forecastResults.contributors}
                            alt={"Contributors issues forecast image"}
                            loading={"lazy"}
                          />
                        </Box>
                      </>
                    )}
                  </ol>
                </Box>
              </div>
            )}
          </div>
        )}
      </Box>
    </Box>
  );
}
