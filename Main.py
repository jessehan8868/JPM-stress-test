
"""
JPMorgan (JPM) Balance Sheet Stress Test
----------------------------------------
This script pulls JPM's balance sheet from Yahoo Finance via yfinance
and runs a set of hypothetical stress scenarios:
  - Deposit run-off
  - Loan defaults
  - Interest rate shock
  - Combined severe stress

Outputs:
  - Cleaned balance sheet snapshot (console)
  - Scenario results table (console + CSV)
  - Simple charts (matplotlib windows)
  - CSV: scenario_results.csv

Usage:
  pip install yfinance pandas matplotlib
  python jpm_stress_test.py

Notes:
- You can switch to quarterly or annual statements with USE_QUARTERLY.
- If some fields are missing from Yahoo data, we fall back to sensible proxies.
"""

import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime
from typing import Dict, Tuple

# ------------------------
# Configuration
# ------------------------
TICKER = "JPM"
USE_QUARTERLY = False  # set True to use quarterly balance sheet
OUTPUT_CSV = "scenario_results.csv"

# Default scenario parameters (edit freely)
SCENARIOS = {
    "Baseline": {},
    "Deposit Run-off (10%)": {"deposit_runoff_pct": 0.10},
    "Loan Defaults (5%)": {"loan_default_pct": 0.05},
    "Rate Shock (+200bps)": {"bond_loss_pct": 0.10, "funding_cost_add_pct": 0.02},
    "Combined Severe": {
        "deposit_runoff_pct": 0.10,
        "loan_default_pct": 0.05,
        "bond_loss_pct": 0.10,
        "funding_cost_add_pct": 0.02,
    },
}

# ------------------------
# Helpers
# ------------------------
def safe_get(series: pd.Series, candidates) -> float:
    """
    Try multiple possible row labels to extract a single value from a Series.
    Returns 0 if everything is missing.
    """
    for key in candidates:
        if key in series and pd.notna(series[key]):
            try:
                return float(series[key])
            except Exception:
                pass
    return 0.0

def fetch_latest_balance_sheet(ticker: str, use_quarterly: bool = False) -> Tuple[pd.Series, pd.DataFrame]:
    """
    Fetch the latest balance sheet for a ticker from Yahoo Finance (yfinance).
    Returns the latest period as a Series, and the full (transposed) DataFrame for reference.
    """
    t = yf.Ticker(ticker)
    bs = t.quarterly_balance_sheet if use_quarterly else t.balance_sheet

    if bs is None or bs.empty:
        raise ValueError("No balance sheet data returned by yfinance. Try switching USE_QUARTERLY.")

    # Transpose so rows are periods, columns are items
    bs_t = bs.T
    # bs_t index should be DatetimeIndex or strings; pick most recent row
    latest_row = bs_t.iloc[0]
    return latest_row, bs_t

def build_simplified_bs(latest_row: pd.Series) -> Dict[str, float]:
    """
    Map Yahoo Finance line items to a simplified bank balance sheet.
    We try multiple label variants to be robust to naming differences.
    Values are in the original currency units provided by Yahoo (often USD).
    """
    cash = safe_get(latest_row, [
        "Cash", "Cash And Cash Equivalents", "Cash And Cash Equivalents And Short Term Investments"
    ])

    # Loans (Yahoo often uses Net Receivables or various 'Receivables' keys)
    loans = safe_get(latest_row, [
        "Net Receivables", "Loans Net", "Net Loan Receivables", "Total Receivables Net", "Loans"
    ])

    # Investments/securities: total investments if present, else ST + LT investments
    investments_total = safe_get(latest_row, ["Total Investments"])
    if investments_total == 0:
        short_inv = safe_get(latest_row, ["Short Term Investments"])
        long_inv = safe_get(latest_row, ["Long Term Investments"])
        investments_total = short_inv + long_inv

    deposits = safe_get(latest_row, ["Total Deposits", "Deposits"])

    # Debt: prefer total debt; else combine short & long-term debt
    total_debt = safe_get(latest_row, ["Total Debt"])
    if total_debt == 0:
        st_debt = safe_get(latest_row, ["Short Long Term Debt", "Short Term Debt"])
        lt_debt = safe_get(latest_row, ["Long Term Debt", "Long Term Debt Noncurrent"])
        total_debt = st_debt + lt_debt

    equity = safe_get(latest_row, ["Total Stockholder Equity", "Total Equity Gross Minority Interest", "Stockholders Equity"])
    total_assets = safe_get(latest_row, ["Total Assets"])

    # As a final safety, recompute total assets if all components present and assets missing
    if total_assets == 0 and (cash or loans or investments_total or deposits or total_debt or equity):
        # Very rough fallback; not used if Yahoo provides Total Assets
        total_assets = max(0.0, cash + loans + investments_total)  # ignore other asset types for simplicity

    return {
        "Cash": cash,
        "Loans": loans,
        "Investments": investments_total,
        "Deposits": deposits,
        "Debt": total_debt,
        "Equity": equity,
        "Total Assets": total_assets
    }

def apply_deposit_runoff(bs: Dict[str, float], runoff_pct: float) -> Dict[str, float]:
    out = bs.copy()
    deposit_outflow = out["Deposits"] * runoff_pct
    out["Deposits"] = max(0.0, out["Deposits"] - deposit_outflow)

    # Assume cash funds the outflow first
    out["Cash"] = max(0.0, out["Cash"] - deposit_outflow)

    # Balance sheet shrinks by asset reduction if cash insufficient
    # For simplicity, if cash hits zero but more outflow needed, reduce investments
    residual = deposit_outflow - (bs["Cash"] - out["Cash"])
    if residual > 0:
        reduce_inv = min(residual, out["Investments"])
        out["Investments"] -= reduce_inv
        residual -= reduce_inv

    # If still residual (extreme), reduce loans (fire sale / runoff)
    if residual > 0:
        reduce_loans = min(residual, out["Loans"])
        out["Loans"] -= reduce_loans
        residual -= reduce_loans

    # Equity unchanged for pure funding outflow unless assets sold below book; ignore P&L for simplicity
    # Recompute total assets
    out["Total Assets"] = max(0.0, out["Cash"] + out["Loans"] + out["Investments"])
    return out

def apply_loan_defaults(bs: Dict[str, float], default_pct: float) -> Dict[str, float]:
    out = bs.copy()
    credit_loss = out["Loans"] * default_pct
    out["Loans"] = max(0.0, out["Loans"] - credit_loss)
    # Assume full hit to equity (loan loss reserves ignored here for simplicity)
    out["Equity"] = max(0.0, out["Equity"] - credit_loss)
    out["Total Assets"] = max(0.0, out["Cash"] + out["Loans"] + out["Investments"])
    return out

def apply_rate_shock(bs: Dict[str, float], bond_loss_pct: float, funding_cost_add_pct: float) -> Dict[str, float]:
    out = bs.copy()
    # Mark-to-market loss on investments (e.g., AFS/HTM bond repricing simplification)
    bond_loss = out["Investments"] * bond_loss_pct
    out["Investments"] = max(0.0, out["Investments"] - bond_loss)
    out["Equity"] = max(0.0, out["Equity"] - bond_loss)

    # Higher funding costs -> equity impact (simplified one-period cost)
    extra_cost = out["Debt"] * funding_cost_add_pct
    out["Equity"] = max(0.0, out["Equity"] - extra_cost)

    out["Total Assets"] = max(0.0, out["Cash"] + out["Loans"] + out["Investments"])
    return out

def run_scenario(baseline: Dict[str, float], params: Dict[str, float]) -> Dict[str, float]:
    state = baseline.copy()
    if "deposit_runoff_pct" in params and params["deposit_runoff_pct"]:
        state = apply_deposit_runoff(state, params["deposit_runoff_pct"])
    if "loan_default_pct" in params and params["loan_default_pct"]:
        state = apply_loan_defaults(state, params["loan_default_pct"])
    if ("bond_loss_pct" in params and params["bond_loss_pct"]) or ("funding_cost_add_pct" in params and params["funding_cost_add_pct"]):
        state = apply_rate_shock(
            state,
            params.get("bond_loss_pct", 0.0),
            params.get("funding_cost_add_pct", 0.0),
        )
    return state

def compute_ratios(bs: Dict[str, float]) -> Dict[str, float]:
    total_assets = bs.get("Total Assets", 0.0)
    equity = bs.get("Equity", 0.0)
    deposits = bs.get("Deposits", 0.0)
    liquid_assets = bs.get("Cash", 0.0) + bs.get("Investments", 0.0)

    capital_ratio = (equity / total_assets) if total_assets else 0.0
    liquidity_ratio = (liquid_assets / deposits) if deposits else 0.0
    return {
        "Capital Ratio": capital_ratio,
        "Liquidity Ratio": liquidity_ratio,
    }

def to_millions(d: Dict[str, float]) -> Dict[str, float]:
    return {k: (v / 1_000_000) if isinstance(v, (int, float)) else v for k, v in d.items()}

def main():
    print(f"Fetching {'quarterly' if USE_QUARTERLY else 'annual'} balance sheet for {TICKER} ...")
    latest_row, bs_full = fetch_latest_balance_sheet(TICKER, USE_QUARTERLY)

    print("\nRaw latest period (from Yahoo Finance):")
    print(latest_row.dropna().sort_index())

    baseline = build_simplified_bs(latest_row)
    ratios_base = compute_ratios(baseline)

    print("\nSimplified Balance Sheet (baseline):")
    for k, v in to_millions(baseline).items():
        print(f"  {k:14s}: {v:,.2f} (in millions)")

    print("\nBaseline Ratios:")
    for k, v in ratios_base.items():
        print(f"  {k:14s}: {v:.3f}")

    # Run scenarios
    results = []
    for name, params in SCENARIOS.items():
        state = run_scenario(baseline, params)
        ratios = compute_ratios(state)
        rec = {"Scenario": name, **state, **ratios}
        results.append(rec)

    df = pd.DataFrame(results).set_index("Scenario")

    # Save results
    df.to_csv(OUTPUT_CSV)
    print(f"\nSaved scenario results to: {OUTPUT_CSV}")

    # Pretty print (in millions)
    display_cols = ["Cash", "Loans", "Investments", "Deposits", "Debt", "Equity", "Total Assets", "Capital Ratio", "Liquidity Ratio"]
    df_display = df[display_cols].copy().applymap(lambda x: x if pd.isna(x) else (x/1_000_000 if isinstance(x, (int,float)) else x))
    print("\nScenario Results (values in millions):")
    print(df_display.round(2))

    # --- Charts ---
    # Equity by scenario
    plt.figure()
    df["Equity"].apply(lambda x: x/1_000_000).plot(kind="bar", title="JPM: Equity by Scenario (Millions)")
    plt.ylabel("Equity (Millions)")
    plt.tight_layout()
    plt.show()

    # Capital ratio by scenario
    plt.figure()
    df["Capital Ratio"].plot(kind="bar", title="JPM: Capital Ratio by Scenario")
    plt.ylabel("Capital Ratio")
    plt.tight_layout()
    plt.show()

    # Liquidity ratio by scenario
    plt.figure()
    df["Liquidity Ratio"].plot(kind="bar", title="JPM: Liquidity Ratio by Scenario")
    plt.ylabel("Liquidity Ratio")
    plt.tight_layout()
    plt.show()

    # Exports a timestamped CSV snapshot of the raw (transposed) Yahoo balance sheet for traceability
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_export = f"yahoo_bs_{TICKER}_{'q' if USE_QUARTERLY else 'a'}_{stamp}.csv"
    bs_full.to_csv(raw_export)
    print(f"Saved raw Yahoo balance sheet to: {raw_export}")

if __name__ == "__main__":
    main()
