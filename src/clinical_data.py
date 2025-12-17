# src/clinical_data.py
import os
import pandas as pd
from typing import Optional, Dict, Any

CLINICAL_DATA_PATH = os.path.join("data", "mock_clinical_trials.csv")

# safe load: keep strings, handle missing file
if os.path.exists(CLINICAL_DATA_PATH):
    try:
        ct_df = pd.read_csv(
            CLINICAL_DATA_PATH,
            dtype=str,
            keep_default_na=False,
            na_values=["", "NA", "N/A"],
        )
    except Exception:
        ct_df = pd.DataFrame()
else:
    ct_df = pd.DataFrame()


def tool_clinical_query(
    condition: Optional[str] = None,
    country: Optional[str] = None,
    status: Optional[str] = None,
    phase: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Simple clinical query tool that returns matching trial rows.
    All parameters are substring / case-insensitive matches.
    Returns: {"filters": {...}, "rows": [...], "message": str}
    """
    if ct_df.empty:
        return {
            "filters": {"condition": condition, "country": country, "status": status, "phase": phase},
            "rows": [],
            "message": f"Clinical dataset empty or not found at {CLINICAL_DATA_PATH}.",
        }

    df = ct_df.copy()

    # normalize missing cols
    for c in ["condition", "title", "country", "status", "phase", "sponsor"]:
        if c not in df.columns:
            df[c] = ""

    if condition:
        df = df[df["condition"].str.lower().str.contains(condition.lower(), na=False) |
                df["title"].str.lower().str.contains(condition.lower(), na=False)]

    if country:
        df = df[df["country"].str.lower() == country.lower()]

    if status:
        df = df[df["status"].str.lower().str.contains(status.lower(), na=False)]

    if phase:
        df = df[df["phase"].str.lower().str.contains(phase.lower(), na=False)]

    if df.empty:
        return {
            "filters": {"condition": condition, "country": country, "status": status, "phase": phase},
            "rows": [],
            "message": "No trials found for given filters.",
        }

    return {
        "filters": {"condition": condition, "country": country, "status": status, "phase": phase},
        "rows": df.to_dict(orient="records"),
        "message": "Success",
    }
