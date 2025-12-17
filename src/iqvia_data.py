# src/iqvia_data.py

import os
import pandas as pd
from typing import Optional, List, Dict, Any

IQVIA_DATA_PATH = os.path.join("data", "iqvia_market.csv")

# load safely
if os.path.exists(IQVIA_DATA_PATH):
    try:
        iqvia_df = pd.read_csv(IQVIA_DATA_PATH)
    except Exception:
        iqvia_df = pd.DataFrame()
else:
    iqvia_df = pd.DataFrame()


def _ci_str_equals(series: pd.Series, value: str) -> pd.Series:
    """Case-insensitive equality safe for NaNs."""
    return series.fillna("").astype(str).str.lower() == str(value).lower()


def tool_iqvia_market_query(
    therapy_area: Optional[str] = None,
    indication: Optional[str] = None,
    country: Optional[str] = None,
    year: Optional[int] = None,
    year_range: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Base slice tool for IQVIA-like data.

    Returns:
      {
        "filters_applied": {...},
        "rows": [...],
        "message": "Success" | "No data found" | "No datasource"
      }
    """
    if iqvia_df.empty:
        return {
            "filters_applied": {
                "therapy_area": therapy_area,
                "indication": indication,
                "country": country,
                "year": year,
                "year_range": year_range,
            },
            "rows": [],
            "message": f"IQVIA data file not found or empty at {IQVIA_DATA_PATH}.",
        }

    df = iqvia_df.copy()

    # Normalize expected columns if missing
    for col in ["therapy_area", "indication", "country", "year"]:
        if col not in df.columns:
            # create empty/NA column rather than failing
            df[col] = pd.NA

    # Primary filters (case-insensitive where appropriate)
    if therapy_area:
        df = df[_ci_str_equals(df["therapy_area"], therapy_area)]

    if indication:
        df = df[_ci_str_equals(df["indication"], indication)]

    if country:
        df = df[_ci_str_equals(df["country"], country)]

    if year is not None:
        # be defensive about types
        try:
            df = df[df["year"].astype("Int64") == int(year)]
        except Exception:
            # fallback: compare as string
            df = df[df["year"].astype(str) == str(year)]

    if year_range is not None:
        try:
            start, end = year_range
            df = df[df["year"].between(int(start), int(end))]
        except Exception:
            pass

    if df.empty:
        return {
            "filters_applied": {
                "therapy_area": therapy_area,
                "indication": indication,
                "country": country,
                "year": year,
                "year_range": year_range,
            },
            "rows": [],
            "message": "No data found for given filters.",
        }

    return {
        "filters_applied": {
            "therapy_area": therapy_area,
            "indication": indication,
            "country": country,
            "year": year,
            "year_range": year_range,
        },
        "rows": df.to_dict(orient="records"),
        "message": "Success",
    }


# backward-compat wrapper name (you can import this as a tool)
def iqvia_market_tool(
    therapy_area: Optional[str] = None,
    indication: Optional[str] = None,
    country: Optional[str] = None,
    year: Optional[int] = None,
    year_range: Optional[List[int]] = None,
) -> Dict[str, Any]:
    return tool_iqvia_market_query(
        therapy_area=therapy_area,
        indication=indication,
        country=country,
        year=year,
        year_range=year_range,
    )
