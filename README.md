# TableTalk Analytics — Bangalore Restaurant Pricing & Data Readiness Audit

End-to-end exploratory data analysis, data quality audit, cleaning, target validation, and feature engineering on the Zomato Bangalore restaurant dataset for **TableTalk Analytics** (TAM VIT AI/ML Recruitment Task).

## Business Problem
TableTalk Analytics is building a **restaurant pricing assistant** for new partner restaurants in Bangalore. Given pre-launch attributes provided by a restaurant owner (`location`, `rest_type`, `cuisines`, `online_order`, `book_table`), the ML team needs a clean, leakage-free, model-ready dataset to predict a typical meal cost for two—and confirm whether the data best supports predicting price or another target.

## Key Findings (From Executed Notebook)
- **Deduplicated Dataset:** After removing exact and outlet-level (`name` + `address`) duplicates and missing target rows, the clean dataset contains **12,407 unique restaurants**.
- **Pricing Distribution (`cost_for_two`):** Right-skewed with a **median of ₹400**, **mean of ₹487.78**, IQR of **₹250–₹600**, and range from **₹40 to ₹6,000**.
- **Target Validation:** `cost_for_two` is strongly anchored by pre-launch structural attributes (`book_table`, `rest_type`, `location`, `cuisines`), making it the most suitable target for new partner restaurants. `rate` and `votes` correlate strongly with each other (`r = 0.49`) but are post-launch outcomes unavailable before opening.
- **Top Price Drivers:**
  - **Table Booking:** Strongest binary pre-launch correlation with meal cost (Spearman `r = 0.42`).
  - **Restaurant Format:** **Fine Dining** leads at a median cost of **₹2,700**, compared to budget tiers like Quick Bites and Delivery.
  - **Primary Cuisine:** Specialty/global cuisines command clear premiums—**European** (median **₹1,600**), **Finger Food** (**₹1,400**), **Asian** (**₹1,200**), and **Continental / American** (**₹1,000**).
- **Outliers (IQR Method):**
  - `cost_for_two`: **723** outliers (**5.83%**, upper bound ₹1,125) — retained and modeled with `log1p(cost_for_two)` rather than dropped, since fine-dining and luxury hotel outlets represent valid high-end segments.
  - `rate`: **188** outliers (**1.52%**, bounds 2.65–4.65).
  - `votes`: **1,643** outliers (**13.24%**, upper bound 302.75).

## Repository Structure
```text
.
├── zomato_eda_project.ipynb   # Executed Google Colab / Jupyter notebook with all 9 tasks & charts
├── requirements.txt           # Python dependencies
└── README.md                  # Project overview & key findings
```

## Pipeline Overview (9 Tasks)
1. **First Look:** Schema inspection and diagnosis of stringified numeric fields (`rate` with `/5`, `approx_cost` with commas, `Yes`/`No` flags).
2. **Data Quality Audit:** Automated inventory of explicit `NaN`s, hidden placeholders (`NEW`, `-`, `[]`), formatting issues, and exact vs. outlet-level duplicates.
3. **Cleaning & Leakage Control:** Parsed numeric types, deduplicated by `name` + `address` (retaining highest-vote record), imputed categorical gaps, and dropped identifier/post-launch leakage columns (`url`, `phone`, `address`, `name`, `dish_liked`, `reviews_list`, `menu_item`).
4. **Target Selection:** Compared candidate targets (`cost_for_two`, `rate`, `votes`) via Mutual Information against pre-launch features and Spearman correlation.
5. **Univariate Analysis:** Histograms, KDE plots, and bar charts for numeric and top categorical features (top locations led by Whitefield, Electronic City, BTM, HSR, Marathahalli; top formats led by Quick Bites and Casual Dining).
6. **Outlier Analysis:** IQR-based detection and business justification for log-transforming the target instead of removing luxury restaurants.
7. **Bivariate & Multivariate Analysis:** 6 charts with one-line insights covering table booking, online ordering, top locations, restaurant formats, primary cuisines, and a Spearman correlation heatmap, plus redundancy analysis (`location` vs. `listed_city`).
8. **Feature Engineering:** Expanded multi-value columns (`cuisine_count`, `rest_type_count`, Top-15 multi-hot cuisine flags), grouped rare high-cardinality categories (`< 30` occurrences → `'Other'`), added frequency encoding (`location_freq`), and created `log_cost_for_two`.
9. **Hand-Over:** Clean, reproducible notebook ready for downstream ML training (with leakage guardrails excluding `rate` and `votes` from pre-launch model inputs).

## How to Run
1. Open `zomato_eda_project.ipynb` in [Google Colab](https://colab.research.google.com/) or JupyterLab.
2. Install dependencies if running locally:
   ```bash
   pip install -r requirements.txt
   ```
3. Place `zomato.csv` (or `zomato.csv.zip`) in the working directory, or upload it when prompted in Cell 2.
4. Click **Runtime → Run all**.

> **Note:** The raw dataset (`zomato.csv`) is excluded from this repository due to GitHub's 100 MB file size limit.
