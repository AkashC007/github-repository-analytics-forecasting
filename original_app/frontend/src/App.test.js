import { render, screen } from "@testing-library/react";
import App from "./App";

jest.mock("./components/BarCharts", () => () => <div data-testid="bar-chart" />);
jest.mock("./components/LineCharts", () => () => <div data-testid="line-chart" />);
jest.mock("./components/StackedBarCharts", () => () => (
  <div data-testid="stacked-bar-chart" />
));

beforeEach(() => {
  global.fetch = jest.fn(() => new Promise(() => {}));
});

afterEach(() => {
  jest.restoreAllMocks();
});

test("renders the repository analytics dashboard", () => {
  render(<App />);
  expect(screen.getByText(/GitHub Repository Analysis/i)).toBeInTheDocument();
});
