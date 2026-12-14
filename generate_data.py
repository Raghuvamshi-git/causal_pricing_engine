"""Reproducible SYNTHETIC data generator for the Causal Pricing Engine (Week 1).

NOTE: All data produced by this script is 100% synthetic and created solely for
causal inference modeling, validation, and educational demonstration.

The generator simulates daily e-commerce/retail pricing transactions across six
regional markets over 2025:
  - Treated markets (campaign starts 2025-07-01): Northeast, Midwest
  - Untreated spillover-exposed market (border overlap with Northeast): Mid_Atlantic
  - Clean untreated, spillover-free donor markets (for Week 2 Synthetic Control):
    South, West, Pacific_NW
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INTERVENTION_DATE = "2025-07-01"

MARKET_CONFIG: dict[str, dict[str, object]] = {
    "Northeast": {
        "is_treated_market": 1,
        "intervention_date": INTERVENTION_DATE,
        "base_demand": 5.2,
        "trend_slope": 0.6,
        "spillover_risk": False,
        "donor_eligible": 0,
    },
    "Midwest": {
        "is_treated_market": 1,
        "intervention_date": INTERVENTION_DATE,
        "base_demand": 4.4,
        "trend_slope": 0.4,
        "spillover_risk": False,
        "donor_eligible": 0,
    },
    "Mid_Atlantic": {
        "is_treated_market": 0,
        "intervention_date": "",
        "base_demand": 4.8,
        "trend_slope": 0.5,
        "spillover_risk": True,  # Shares media & border overlap with Northeast
        "donor_eligible": 0,
    },
    "South": {
        "is_treated_market": 0,
        "intervention_date": "",
        "base_demand": 4.9,
        "trend_slope": 0.55,
        "spillover_risk": False,
        "donor_eligible": 1,
    },
    "West": {
        "is_treated_market": 0,
        "intervention_date": "",
        "base_demand": 5.1,
        "trend_slope": 0.58,
        "spillover_risk": False,
        "donor_eligible": 1,
    },
    "Pacific_NW": {
        "is_treated_market": 0,
        "intervention_date": "",
        "base_demand": 4.3,
        "trend_slope": 0.42,
        "spillover_risk": False,
        "donor_eligible": 1,
    },
}


def generate_synthetic_pricing_data(
    n_rows: int = 6000,
    seed: int = 42,
    inject_quality_issues: bool = True,
) -> pd.DataFrame:
    """Generate reproducible SYNTHETIC multi-market pricing & demand transactions.

    Parameters
    ----------
    n_rows:
        Number of clean synthetic transactions to generate before injecting
        a small number of realistic data-quality glitches (duplicates/nulls).
    seed:
        Random seed for full reproducibility.
    inject_quality_issues:
        If True, injects a small fraction of missing values, negative prices,
        and duplicate rows so the Week 1 cleaning pipeline can demonstrate
        validation and cleaning assertions.
    """
    rng = np.random.default_rng(seed)

    # 1. Dates across full calendar year 2025 (6 months pre, 6 months post)
    start_date = pd.Timestamp("2025-01-01")
    day_offsets = np.sort(rng.integers(0, 365, size=n_rows))
    dates = start_date + pd.to_timedelta(day_offsets, unit="D")
    intervention_ts = pd.Timestamp(INTERVENTION_DATE)

    # 2. Markets, product categories, and customer segments
    market_names = list(MARKET_CONFIG.keys())
    market_probs = [0.18, 0.16, 0.16, 0.18, 0.17, 0.15]
    markets = rng.choice(market_names, size=n_rows, p=market_probs)

    categories = ["electronics", "apparel", "home", "beauty"]
    product_category = rng.choice(categories, size=n_rows, p=[0.25, 0.30, 0.25, 0.20])

    segments = ["price_sensitive", "regular", "vip"]
    customer_segment = rng.choice(segments, size=n_rows, p=[0.35, 0.45, 0.20])

    # 3. Costs, list prices, seasonality, inventory, and competitor prices (confounders)
    cat_cost_map = {"electronics": 115.0, "apparel": 30.0, "home": 55.0, "beauty": 20.0}
    base_cost = np.array([cat_cost_map[c] for c in product_category]) * rng.uniform(0.85, 1.20, size=n_rows)
    base_cost = np.round(base_cost, 2)
    list_price = np.round(base_cost * rng.uniform(1.50, 1.90, size=n_rows), 2)

    # Common seasonal demand wave + slight upward time trend
    time_frac = day_offsets / 365.0
    seasonality_index = np.round(
        np.clip(1.0 + 0.28 * np.sin(2.0 * np.pi * time_frac - 0.4) + rng.normal(0.0, 0.06, size=n_rows), 0.6, 1.5),
        4,
    )
    inventory_level = np.round(rng.gamma(shape=3.2, scale=38.0, size=n_rows)).astype(float)
    competitor_price = np.round(np.maximum(base_cost * 0.95, list_price * rng.normal(0.97, 0.07, size=n_rows)), 2)

    # 4. Market-level treatment assignment & dynamic post-intervention status
    is_treated_market = np.array([int(MARKET_CONFIG[m]["is_treated_market"]) for m in markets])
    market_intervention_date = np.array([str(MARKET_CONFIG[m]["intervention_date"]) for m in markets])
    donor_eligible = np.array([int(MARKET_CONFIG[m]["donor_eligible"]) for m in markets])

    is_post_period = dates >= intervention_ts
    treatment = ((is_treated_market == 1) & is_post_period).astype(int)

    # 5. Network spillover exposure (Mid_Atlantic exposed after Northeast campaign starts)
    spillover_exposure = np.zeros(n_rows, dtype=float)
    mid_atl_post = (markets == "Mid_Atlantic") & is_post_period
    spillover_exposure[mid_atl_post] = np.round(rng.uniform(0.18, 0.42, size=int(mid_atl_post.sum())), 3)

    # 6. Confounded pricing/discount policy:
    #    - Treated markets post-intervention receive an active promotional discount (~15%-25%),
    #      modulated by confounders (competitor price, inventory, seasonality, segment).
    #    - Untreated markets and pre-period still have occasional small clearance markdowns,
    #      so historical pricing confounding exists everywhere.
    seg_bias = {"price_sensitive": 0.65, "regular": 0.10, "vip": -0.55}
    price_gap_ratio = (list_price - competitor_price) / np.maximum(list_price, 1.0)
    inv_z = (inventory_level - 120.0) / 55.0
    seas_z = (seasonality_index - 1.0) / 0.25

    discount_prob_logit = (
        -1.35
        + 2.10 * treatment
        + 0.55 * inv_z
        - 0.65 * seas_z
        + 2.20 * price_gap_ratio
        + np.array([seg_bias[s] for s in customer_segment])
    )
    discount_prob = 1.0 / (1.0 + np.exp(-discount_prob_logit))
    has_discount = rng.binomial(1, discount_prob, size=n_rows)

    discount_depth = np.where(
        has_discount == 1,
        np.where(
            treatment == 1,
            np.clip(rng.normal(0.18, 0.04, size=n_rows), 0.08, 0.32),
            np.clip(rng.normal(0.08, 0.03, size=n_rows), 0.03, 0.16),
        ),
        0.0,
    )
    discount_pct = np.round(discount_depth, 4)
    product_price = np.round(list_price * (1.0 - discount_pct), 2)

    # 7. Structural demand & revenue DGP (parallel pre-trends across markets!)
    market_base = np.array([float(MARKET_CONFIG[m]["base_demand"]) for m in markets])
    market_trend = np.array([float(MARKET_CONFIG[m]["trend_slope"]) for m in markets])
    seg_demand_adj = np.array([{"price_sensitive": -0.3, "regular": 0.2, "vip": 0.8}[s] for s in customer_segment])
    seg_elasticity = np.array([{"price_sensitive": 8.0, "regular": 4.8, "vip": 1.8}[s] for s in customer_segment])

    baseline_lambda = (
        market_base
        + market_trend * time_frac
        + 2.4 * (seasonality_index - 1.0)
        + 1.6 * ((competitor_price - list_price) / np.maximum(list_price, 1.0))
        + seg_demand_adj
    )
    # Direct campaign + price discount lift + modest negative/positive border spillover in Mid_Atlantic
    causal_lift = seg_elasticity * discount_pct + 1.1 * treatment - 0.8 * spillover_exposure
    expected_units = np.clip(baseline_lambda + causal_lift + rng.normal(0.0, 0.6, size=n_rows), 0.2, 35.0)

    units_sold = rng.poisson(lam=expected_units).astype(float)
    revenue = np.round(product_price * units_sold, 2)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{i:06d}" for i in range(1, n_rows + 1)],
            "transaction_date": dates.strftime("%Y-%m-%d"),
            "market": markets,
            "product_category": product_category,
            "customer_segment": customer_segment,
            "seasonality_index": seasonality_index,
            "inventory_level": inventory_level,
            "base_cost": base_cost,
            "list_price": list_price,
            "competitor_price": competitor_price,
            "discount_pct": discount_pct,
            "product_price": product_price,
            "units_sold": units_sold,
            "revenue": revenue,
            "market_intervention_date": market_intervention_date,
            "is_treated_market": is_treated_market,
            "treatment": treatment,
            "spillover_exposure": spillover_exposure,
            "donor_eligible": donor_eligible,
        }
    )

    if inject_quality_issues and n_rows >= 200:
        df = _inject_quality_issues(df, rng)

    return df


def _inject_quality_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Inject minor realistic logging errors so Week 1 cleaning is verifiable."""
    out = df.copy()
    n = len(out)

    # Missing competitor_price (~2%) and inventory_level (~1.5%)
    comp_nulls = rng.choice(n, size=max(1, int(0.02 * n)), replace=False)
    inv_nulls = rng.choice(n, size=max(1, int(0.015 * n)), replace=False)
    out.loc[comp_nulls, "competitor_price"] = np.nan
    out.loc[inv_nulls, "inventory_level"] = np.nan

    # Small number of corrupted negative product prices (~0.4%)
    bad_price_idx = rng.choice(n, size=max(1, int(0.004 * n)), replace=False)
    out.loc[bad_price_idx, "product_price"] = -9.99

    # Small number of exact duplicate rows (~0.5%)
    dup_rows = out.sample(n=max(1, int(0.005 * n)), random_state=42)
    out = pd.concat([out, dup_rows], ignore_index=True)
    return out


def main() -> None:
    project_root = Path(__file__).resolve().parent
    output_path = project_root / "data" / "pricing_transactions.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_pricing_data(n_rows=6000, seed=42, inject_quality_issues=True)
    df.to_csv(output_path, index=False)

    print("Generated SYNTHETIC multi-market pricing dataset (100% synthetic data).")
    print(f"Saved to: {output_path}")
    print(f"Shape   : {df.shape}")
    print(f"Markets : {sorted(df['market'].unique().tolist())}")


if __name__ == "__main__":
    main()
