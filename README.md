# Customer Segmentation Project

This project demonstrates customer segmentation using Python, scikit-learn, and visualization tools.

## Goals
- Perform clustering using customer behavior and demographics
- Analyze purchase patterns and preferences across customer segments
- Visualize segment profiles and key characteristics

## Contents
- `generate_sample_data.py`: generates a synthetic customer dataset with demographics and purchase metrics
- `customer_segmentation.ipynb`: exploratory analysis, clustering, visualization, and segment profiling
- `dashboard.py`: interactive Streamlit dashboard for customer segment exploration
- `requirements.txt`: Python package dependencies

## Setup
1. Create a Python environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Generate or load data:
   ```powershell
   python generate_sample_data.py
   ```

## Running the Project

### Jupyter Notebook Analysis
```powershell
jupyter notebook customer_segmentation.ipynb
```

### Interactive Dashboard
```powershell
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501` with:
- Key metrics (customer count, avg spend, purchase frequency)
- Segment distribution and spending analysis
- PCA visualization of customer clusters
- Segment profiles and behavioral insights
- Product interest and loyalty tier distributions
- Interactive data explorer with filters

## Notes
- The notebook includes clustering validation using the silhouette score.
- Segment profiling covers average purchase frequency, recency, spend, and demographic distribution.
- Visualizations include scatter plots, cluster counts, and segment summaries.
- The dashboard allows filtering by segment to explore specific customer groups.
