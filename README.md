# AutoEDA Dashboard

Day 04 — an automated exploratory data analysis application with Python, Pandas, Streamlit and Matplotlib. It profiles datasets without changing the original values.

## Features
- CSV preview, dataset and column overview, descriptive statistics.
- Missing value and duplicate analysis, data types and unique counts.
- Numeric histograms, categorical distributions and scatter plots.
- Pearson correlation heatmap and IQR potential-outlier flags.
- Downloadable JSON report.

## Quick start
```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
python -m unittest discover -s tests -v
```
Python 3.11 recommended. The included synthetic data makes the dashboard usable without uploading a file. Uploads are limited to 20 MB, 200,000 rows and 200 columns.

## Method and limitations
Pearson correlation describes linear relationships, not causation. The IQR rule marks values below Q1−1.5×IQR or above Q3+1.5×IQR as potential outliers; nothing is removed. Non-finite values are excluded from numeric statistics, and undefined correlations are serialized as null. Scatter visualizations use at most 10,000 points. Browser operation was not verified in the headless build environment.

Portfolio project for Tegar Reski Pratama.
