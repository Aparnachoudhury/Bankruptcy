"""
Generates a synthetic company_bankruptcy.csv with 30 financial-ratio
features + a binary `class` target (bankrupt vs healthy).

Design note: the bankruptcy label is derived from a noisy "risk" signal
that is only partially explained by the same latent "health" variable
used to generate the features (and each feature adds its own independent
noise on top). This double layer of noise keeps the classes from being
perfectly separable, unlike a naive per-class-cluster generator, which
would let any model hit 100% accuracy trivially.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 10_000

# Latent variables: overall financial health, and company size (independent of health)
health = rng.normal(0, 1, N)
size = rng.normal(0, 1, N)

# Bankruptcy risk depends on health but has its own noise -> imperfect
# correlation between the *features* (also noisy proxies of health) and the label.
risk = -1.0 * health + rng.normal(0, 0.9, N)
threshold = np.quantile(risk, 0.95)
label = (risk >= threshold).astype(int)  # ~5% bankrupt


def feature(loading_health=0.0, loading_size=0.0, noise=0.1, offset=0.0, scale=1.0, clip=None):
    val = offset + scale * (loading_health * health + loading_size * size
                             + rng.normal(0, noise, N))
    if clip is not None:
        val = np.clip(val, *clip)
    return val


data = {}

# --- Profitability ratios (higher = healthier) ---
data["net_profit_total_assets"] = feature(1.0, 0, 0.6, -0.02, 0.15, clip=(-1, 1))
data["ebit_total_assets"] = feature(1.0, 0, 0.6, -0.01, 0.14, clip=(-1, 1))
data["gross_profit_total_assets"] = feature(1.0, 0, 0.6, 0.05, 0.12, clip=(-1, 1))
data["profit_on_operating_activities_total_assets"] = feature(1.0, 0, 0.6, -0.01, 0.13, clip=(-1, 1))
data["net_profit_sales"] = feature(0.9, 0, 0.7, -0.01, 0.08, clip=(-2, 2))
data["gross_profit_sales"] = feature(0.9, 0, 0.7, 0.08, 0.10, clip=(-2, 2))
data["profit_on_sales"] = feature(0.9, 0, 0.7, -0.01, 0.09, clip=(-2, 2))
data["ebit_sales"] = feature(0.9, 0, 0.7, -0.01, 0.09, clip=(-2, 2))
data["gross_profit_short_term_liabilities"] = feature(0.8, 0, 0.8, 0.1, 0.3, clip=(-3, 5))
data["profit_on_operating_activities_financial_expenses"] = feature(0.6, 0, 1.2, 0.2, 2.0, clip=(-20, 20))
data["profit_loss_on_financial_activities_total_assets"] = feature(0.5, 0, 0.9, 0.0, 0.05, clip=(-1, 1))

# --- Leverage ratios (higher = riskier -> negative loading on health) ---
data["total_liabilities_total_assets"] = feature(-1.0, 0, 0.7, 0.55, 0.35, clip=(0, 3))
data["short_term_liabilities_total_assets"] = feature(-0.9, 0, 0.8, 0.3, 0.15, clip=(0, 2))
data["operating_expenses_total_liabilities"] = feature(-0.7, 0, 0.9, 1.0, 0.3, clip=(0, 10))
data["operating_expenses_short_term_liabilities"] = feature(-0.6, 0, 1.0, 2.0, 0.5, clip=(0, 20))

# --- Equity / solvency (higher = healthier) ---
data["equity_total_assets"] = feature(1.0, 0, 0.7, 0.45, 0.25, clip=(-1, 1))
data["book_value_equity_total_liabilities"] = feature(0.8, 0, 1.0, 1.2, 0.8, clip=(-1, 10))
data["equity_fixed_assets"] = feature(0.6, 0, 1.1, 1.5, 0.6, clip=(-2, 15))
data["constant_capital_fixed_assets"] = feature(0.6, 0, 1.1, 1.6, 0.5, clip=(-2, 15))
data["retained_earnings_total_assets"] = feature(0.8, 0, 0.8, 0.05, 0.15, clip=(-1, 1))

# --- Liquidity ratios (higher = healthier) ---
data["current_assets_short_term_liabilities"] = feature(0.7, 0, 0.9, 1.8, 0.9, clip=(0, 15))
data["current_assets_total_liabilities"] = feature(0.7, 0, 0.9, 1.5, 0.7, clip=(0, 15))
data["working_capital_total_assets"] = feature(0.9, 0, 0.7, 0.05, 0.15, clip=(-1, 1))

# --- Efficiency / turnover (weakly related to health) ---
data["sales_total_assets"] = feature(0.2, 0, 1.0, 1.2, 0.4, clip=(0, 5))
data["rotation_receivables_inventories"] = feature(0.15, 0, 1.0, 40, 20, clip=(0, 300))

# --- Absolute values (driven mostly by company size, not health) ---
company_scale = np.exp(rng.normal(12, 1, N))  # ~ base currency scale per company
data["total_assets"] = company_scale * np.exp(rng.normal(0, 0.05, N))
data["revenue"] = data["total_assets"] * data["sales_total_assets"] * np.exp(rng.normal(0, 0.1, N))
data["total_costs"] = data["revenue"] * (1 - data["net_profit_sales"]) * np.exp(rng.normal(0, 0.05, N))
growth = feature(0.5, 0, 1.0, 0.03, 0.08)
data["sales_n_1"] = data["revenue"] / (1 + growth)
data["working_capital"] = data["total_assets"] * data["working_capital_total_assets"] * np.exp(rng.normal(0, 0.1, N))

data["class"] = label

df = pd.DataFrame(data)

# Column order matching the original notebook schema
columns = [
    "net_profit_total_assets", "total_liabilities_total_assets", "working_capital_total_assets",
    "current_assets_short_term_liabilities", "retained_earnings_total_assets", "ebit_total_assets",
    "book_value_equity_total_liabilities", "sales_total_assets", "equity_total_assets",
    "gross_profit_short_term_liabilities", "gross_profit_total_assets",
    "operating_expenses_short_term_liabilities", "operating_expenses_total_liabilities",
    "profit_on_operating_activities_total_assets", "net_profit_sales", "gross_profit_sales",
    "current_assets_total_liabilities", "short_term_liabilities_total_assets", "equity_fixed_assets",
    "constant_capital_fixed_assets", "working_capital", "sales_n_1", "profit_on_sales", "ebit_sales",
    "rotation_receivables_inventories", "revenue", "total_costs",
    "profit_on_operating_activities_financial_expenses", "total_assets",
    "profit_loss_on_financial_activities_total_assets", "class",
]
df = df[columns]

df.to_csv("company_bankruptcy.csv", index=False)
print(f"Wrote company_bankruptcy.csv: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Bankruptcy rate: {df['class'].mean():.2%}")
