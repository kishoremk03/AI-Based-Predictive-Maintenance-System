# Power BI Dashboard Instructions

This folder is dedicated to Power BI integration for the Predictive Maintenance System.

## Steps to Create the Dashboard

1. **Load Data:**
   - Open Power BI Desktop.
   - Click **Get Data** -> **Text/CSV**.
   - Load `dataset/predictive_maintenance.csv` and `predictions.csv` (generated from the Streamlit app).

2. **Data Modeling:**
   - Create a relationship between the original dataset and the predictions if utilizing batch processing logs.

3. **Visualizations to Build:**
   - **KPI Cards:** Total Machines, Total Failures, Overall Health Score.
   - **Donut Chart:** Machine Failure vs Healthy Machine ratio.
   - **Line Chart (Time Series / ID):** Trend of `Tool wear [min]` or `Rotational speed [rpm]`.
   - **Scatter Plot:** `Torque [Nm]` vs `Rotational speed [rpm]`, colored by `Machine failure`.
   - **Bar Chart:** Failure counts by `Machine Type` (L, M, H).
   - **Slicer:** Filter by `Machine Type` or Failure Status.

4. **Styling Guidelines:**
   - Use a clean, modern color palette (e.g., #2c3e50 for backgrounds, #e74c3c for failures, #2ecc71 for healthy).
   - Avoid excessive gradients or neon colors to keep a realistic engineering look.

5. **Exporting:**
   - Save the `.pbix` file in this directory.
   - Export key dashboard pages as PDFs or images to include in your portfolio.
