import React from "react";
import { Bar } from "react-chartjs-2";
import { Chart as ChartJS, BarElement, CategoryScale, LinearScale, Legend, Tooltip } from "chart.js";

ChartJS.register(BarElement, CategoryScale, LinearScale, Legend, Tooltip);

const StackedBarCharts = ({ title, data1, data2 }) => {
  const labels = data1.map(d => d[0]); // Month or date
  const createdData = data1.map(d => d[1]);
  const closedData = data2.map(d => d[1]);

  const data = {
    labels,
    datasets: [
      {
        label: 'Created Issues',
        data: createdData,
        backgroundColor: 'rgba(54, 162, 235, 0.6)',
      },
      {
        label: 'Closed Issues',
        data: closedData,
        backgroundColor: 'rgba(255, 99, 132, 0.6)',
      },
    ],
  };

  const options = {
    responsive: true,
    plugins: {
      legend: { position: 'top' },
      title: { display: true, text: title },
    },
    scales: {
      x: { stacked: true },
      y: { stacked: true },
    },
  };

  return <Bar data={data} options={options} />;
};

export default StackedBarCharts;
