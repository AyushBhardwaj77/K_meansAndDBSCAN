# Customer Segmentation with RFM Analysis, K-Means & DBSCAN

An unsupervised machine learning project segmenting 4,338 e-commerce customers from the **Online Retail II** dataset using **RFM (Recency, Frequency, Monetary)** modeling, **K-Means**, **DBSCAN**, and **PCA** visualization.

## Key Steps
- **Data Cleaning & Exploration:** Loaded 541,910 transactions (`2010-12-01` to `2011-12-09`), dropped missing `Customer ID` entries, filtered out cancelled invoices (`C`) and non-positive quantities/prices, and computed line-item `Sales` (397,885 valid rows across 4,338 customers).
- **RFM Feature Engineering & Scaling:** Calculated per-customer **Recency**, **Frequency**, and **Monetary** metrics, visualized distributions, applied `np.log1p` transformation to reduce skewness, and standardized features with `StandardScaler`.
- **Clustering Models:** Segmented customers using **K-Means** (`k=4`) and density-based **DBSCAN** (`eps=0.4`, `min_samples=10`), profiling each cluster by median RFM values.
- **Dimensionality Reduction & Visualization:** Applied **PCA** (`n_components=2`), retaining **93.86%** of total variance to plot 2D cluster projections for both K-Means and DBSCAN.

## Results (Cluster Medians)

**K-Means (`k=4`)**
- **Cluster 1 — Champions (716 customers):** Recency: 8 days | Frequency: 10 | Monetary: 3,733.87
- **Cluster 2 — Loyal / Mid-Tier (1,173 customers):** Recency: 56 days | Frequency: 4 | Monetary: 1,345.62
- **Cluster 0 — Recent / Low-Frequency (837 customers):** Recency: 17 days | Frequency: 2 | Monetary: 471.70
- **Cluster 3 — At-Risk / Hibernating (1,612 customers):** Recency: 177 days | Frequency: 1 | Monetary: 298.26

**DBSCAN (`eps=0.4`, `min_samples=10`)**
- **Cluster -1 — High-Value Outliers (169 customers):** Recency: 15 days | Frequency: 9 | Monetary: 7,194.30
- **Cluster 0 — Active Regulars (1,885 customers):** Recency: 24 days | Frequency: 5 | Monetary: 1,601.14
- **Cluster 2 — Occasional Buyers (820 customers):** Recency: 62 days | Frequency: 2 | Monetary: 547.07
- **Cluster 1 — Lapsed One-Time Buyers (1,464 customers):** Recency: 134 days | Frequency: 1 | Monetary: 258.36

## Tech Stack
Python, NumPy, Pandas, Scikit-learn, Matplotlib

## Run
Place `online_retail_II.csv` in the project directory and run the notebook in Jupyter Notebook or Google Colab.
```[cite: 10]
