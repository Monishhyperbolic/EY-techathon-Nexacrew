# src/patent_data.py
import os
import pandas as pd
from typing import Optional, List, Dict, Any

PATENT_DATA_PATH = os.path.join("data", "mock_patents.csv")

if os.path.exists(PATENT_DATA_PATH):
    try:
        patent_df = pd.read_csv(PATENT_DATA_PATH)
    except Exception:
        patent_df = pd.DataFrame()
else:
    patent_df = pd.DataFrame()


def _ci_contains(series: pd.Series, kw: str) -> pd.Series:
    return series.fillna("").astype(str).str.lower().str.contains(str(kw).lower(), na=False)


def tool_patent_query(
    molecule_or_keyword: Optional[str] = None,
    country: Optional[str] = None,
    expiry_before: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Simple patent query tool.
    Returns:
      {"filters": {...}, "rows": [...], "message": str}
    """
    if patent_df.empty:
        return {
            "filters": {"molecule_or_keyword": molecule_or_keyword, "country": country, "expiry_before": expiry_before},
            "rows": [],
            "message": f"No patent data at {PATENT_DATA_PATH}",
        }

    df = patent_df.copy()

    # ensure expected cols exist
    for c in ["title", "claims_summary", "assignee", "country", "expiry_year"]:
        if c not in df.columns:
            df[c] = pd.NA

    if molecule_or_keyword:
        kw = str(molecule_or_keyword).lower()
        mask = _ci_contains(df["title"], kw) | _ci_contains(df["claims_summary"], kw) | _ci_contains(df["assignee"], kw)
        df = df[mask]

    if country:
        df = df[df["country"].fillna("").astype(str).str.lower() == str(country).lower()]

    if expiry_before is not None:
        # coerce expiry year to numeric safely
        df["expiry_year"] = pd.to_numeric(df["expiry_year"], errors="coerce")
        df = df[df["expiry_year"].notna() & (df["expiry_year"].astype(int) <= int(expiry_before))]

    if df.empty:
        return {
            "filters": {"molecule_or_keyword": molecule_or_keyword, "country": country, "expiry_before": expiry_before},
            "rows": [],
            "message": "No patents found for given filters.",
        }

    return {
        "filters": {"molecule_or_keyword": molecule_or_keyword, "country": country, "expiry_before": expiry_before},
        "rows": df.to_dict(orient="records"),
        "message": "Success",
    }
