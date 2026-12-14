# Causal Pricing Engine (Week 1)

A minimal, beginner-friendly **Week 1** causal inference pipeline for multi-market pricing analysis, data quality validation, baseline revenue trajectory visualization, and structural causal identification using **DoWhy**.

> **Synthetic Data Notice:** All data in `data/pricing_transactions.csv` and `data/cleaned_pricing.csv` is **100% synthetic**, generated reproducibly by `generate_data.py` for development, demonstration, and review.

## Target Project Structure

```text
causal-pricing-engine/
├── data/
│   ├── pricing_transactions.csv   # Raw synthetic multi-market transactions (6,030 rows)
│   └── cleaned_pricing.csv        # Validated & cleaned dataset (5,976 rows)
├── notebooks/
│   └── week1_analysis.ipynb       # Consolidated Week 1 analysis & DoWhy DAG notebook
├── outputs/
│   ├── causal_dag.png             # DoWhy causal graph visualization
│   └── baseline_revenue.png       # Weekly market revenue & pre/post comparison
├── generate_data.py               # Reproducible synthetic data generator (seed=42)
├── requirements.txt               # Python 3.11 dependencies (including dowhy)
├── README.md
└── .gitignore
```

## Quickstart (Using the Python 3.11 Virtual Environment)

1. **Generate the synthetic multi-market dataset**
   ```powershell
   .\.venv\Scripts\python.exe generate_data.py
   ```

2. **Execute the consolidated Week 1 notebook**
   ```powershell
   .\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/week1_analysis.ipynb
   ```
   Or open `notebooks/week1_analysis.ipynb` in Jupyter / VS Code / Antigravity IDE using `.venv\Scripts\python.exe` as the kernel.

## Week 1 Completion Evidence

- **Environment:** Executed in `.venv` (`Python 3.11.9`) with `dowhy==0.14`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, and `networkx`.
- **Synthetic Multi-Market Dataset (`data/pricing_transactions.csv`):** `6,030` raw rows x `19` columns across `6` regional markets:
  - **Treated Markets** (campaign launch `2025-07-01`): `Northeast`, `Midwest`
  - **Spillover-Exposed Untreated Market:** `Mid_Atlantic` (`donor_eligible = 0`, post-intervention `max_spillover = 0.419`)
  - **Clean Spillover-Free Donor Markets (for Week 2 Synthetic Control):** `Pacific_NW`, `South`, `West` (`is_treated_market = 0`, `treatment = 0`, `spillover_exposure = 0.0`, `donor_eligible = 1`)
- **Cleaning & Validation (`data/cleaned_pricing.csv`):** Removed `30` duplicate `transaction_id` rows and `24` negative-price rows, imputed missing `competitor_price` (`120` rows) and `inventory_level` (`91` rows) using **pre-treatment-only** medians (zero future leakage into the pre-treatment baseline), and passed all notebook assertions (`5,976` clean rows × `22` columns).
- **Dynamic Pre/Post Separation (`outputs/baseline_revenue.png`):** Dynamically derived `campaign_start_date = 2025-07-01` from `market_intervention_date` and verified zero treatment leakage in `pre_treatment`.
- **Causal Identification with DoWhy (`outputs/causal_dag.png`):** Built a `dowhy.CausalModel` (`treatment="treatment"`, `outcome="revenue"`) and identified the backdoor adjustment confounders `['competitor_price', 'customer_segment', 'inventory_level', 'market', 'seasonality_index']` while excluding the post-treatment mediator `product_price`.

*Weeks 2–4 (Synthetic Control, propensity/IPTW weighting, dynamic splits, and CATE modeling) are intentionally deferred.*
