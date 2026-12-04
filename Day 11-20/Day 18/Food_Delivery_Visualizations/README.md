# Day 18 – Exploratory Data Visualizations: Food Delivery Tracker

## Project Overview

This project performs Exploratory Data Visualization (EDA) on a Food Delivery dataset containing 30,000 records.

The objective is to understand relationships between numerical features, identify correlations, visualize feature distributions, and generate meaningful charts for data analysis.

The dataset is reused from the Day 18 Data Pre-processing project.

## Objectives

- Visualize correlations between numerical features.
- Analyze relationships between delivery distance and delivery time.
- Generate a feature correlation heatmap.
- Visualize numerical feature distributions using histograms and KDE curves.
- Save generated charts as PNG files.
- Measure and record visualization execution time.
- Handle large datasets efficiently.

## Project Structure

```text
Food_Delivery_Visualizations/
│
├── output/
│   ├── charts/
│   │   ├── correlation_scatter.png
│   │   ├── distance_vs_delivery_time.png
│   │   ├── correlation_heatmap.png
│   │   └── distribution_curves.png
│   │
│   └── report.json
│
├── config.json
├── main.py
├── requirements.txt
└── README.md
```

## Technologies Used

- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- JSON

## Visualizations

### 1. Correlation Analysis

Analyzes the relationship between numerical input features and delivery time using Pearson correlation coefficients.

A scatter plot also visualizes the relationship between delivery distance and delivery time.

### 2. Feature Correlation Heatmap

Displays the correlation matrix of numerical features using a heatmap.

It helps identify positive correlations, negative correlations, and relationships between features.

### 3. Distribution Curves

Uses histograms and Kernel Density Estimation (KDE) curves to understand the distribution of numerical features.

## Dataset

The project uses the existing Food Delivery dataset generated during the Day 18 Data Pre-processing task.

- Dataset size: 30,000 records
- Target variable: `delivery_time_minutes`
- Numerical features include delivery distance and restaurant rating.

## Configuration

Visualization settings are maintained in `config.json`.

These include:

- Dataset file path
- Output directory
- Target column
- Scatter plot sample size
- Random state
- Histogram bins
- Figure resolution

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Execution

Run the visualization pipeline:

```bash
python main.py
```

The script loads the dataset, generates the visualizations, saves the charts, and records execution time.

## Output Files

| File | Description |
|---|---|
| correlation_scatter.png | Feature correlation visualization |
| distance_vs_delivery_time.png | Distance and delivery time relationship |
| correlation_heatmap.png | Numerical feature correlation matrix |
| distribution_curves.png | Numerical feature distributions |
| report.json | Dataset statistics and execution time |

## Performance Optimization

- Processes correlation calculations using the complete dataset.
- Uses a configurable sample for scatter plot rendering.
- Saves charts directly as image files.
- Measures total execution time using Python's `time.perf_counter()`.

## Conclusion

This project demonstrates Exploratory Data Visualization techniques on a 30,000-record Food Delivery dataset. The generated charts provide insights into feature relationships, correlations, and numerical distributions while recording the time required to complete the visualization process.