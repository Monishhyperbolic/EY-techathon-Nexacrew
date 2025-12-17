# src/exim_data.py
import os
import pandas as pd
from typing import Optional, List, Dict, Any

EXIM_DATA_PATH = os.path.join("data", "exim_trade.csv")

# safe load
if os.path.exists(EXIM_DATA_PATH):
    try:
        exim_df = pd.read_csv(EXIM_DATA_PATH)
    except Exception:
        exim_df = pd.DataFrame()
else:
    exim_df = pd.DataFrame()


def _ci_equals(series: pd.Series, val: str) -> pd.Series:
    return series.fillna("").astype(str).str.lower() == str(val).lower()


def tool_exim_query(
    api: Optional[str] = None,
    country: Optional[str] = None,
    year: Optional[int] = None,
    year_range: Optional[List[int]] = None,
    product_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Filter EXIM trade dataset. Safe behavior when file/columns missing.

    Returns: {"rows": [...], "filters_applied": {...}, "message": "..."}
    """
    if exim_df.empty:
        return {
            "rows": [],
            "filters_applied": {"api": api, "country": country, "year": year, "year_range": year_range, "product_type": product_type},
            "message": f"No EXIM data at {EXIM_DATA_PATH}",
        }

    df = exim_df.copy()

    # Ensure expected columns exist (create placeholders if missing)
    expected_cols = ["api", "country", "year", "import_volume_tons", "export_volume_tons", "import_value_usd", "export_value_usd"]
    for c in expected_cols:
        if c not in df.columns:
            df[c] = pd.NA

    if api:
        df = df[_ci_equals(df["api"], api)]
    if country:
        df = df[_ci_equals(df["country"], country)]
    if year is not None and "year" in df.columns:
        try:
            df = df[df["year"].astype("Int64") == int(year)]
        except Exception:
            df = df[df["year"].astype(str) == str(year)]
    if year_range is not None and "year" in df.columns:
        try:
            start, end = year_range
            df = df[df["year"].between(int(start), int(end))]
        except Exception:
            pass
    if product_type and "product_type" in df.columns:
        df = df[df["product_type"].fillna("").str.lower() == product_type.lower()]

    return {
        "rows": df.to_dict(orient="records"),
        "filters_applied": {"api": api, "country": country, "year": year, "year_range": year_range, "product_type": product_type},
        "message": "Success" if not df.empty else "No rows matched",
    }
