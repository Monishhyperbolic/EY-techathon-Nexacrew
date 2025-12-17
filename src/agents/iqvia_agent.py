# src/agents/iqvia_agent.py

from typing import Dict, Any, Optional
from datetime import datetime
import pandas as pd

from src.iqvia_data import tool_iqvia_market_query


def analyze_iqvia_market_from_filters(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Dispatcher-friendly wrapper.
    Params (optional keys): therapy_area, indication, country, year, year_range

    Returns canonical dict:
      {
        "summary": str,
        "table": List[Dict],
        "provenance": Dict
      }
    """
    params = params or {}
    therapy_area = params.get("therapy_area")
    indication = params.get("indication")
    country = params.get("country", "India")
    year = params.get("year")
    year_range = params.get("year_range")

    res = tool_iqvia_market_query(
        therapy_area=therapy_area,
        indication=indication,
        country=country,
        year=year,
        year_range=year_range,
    )

    rows = res.get("rows", []) or []

    if not rows:
        summary = (
            f"No IQVIA-like data found for filters: therapy_area={therapy_area}, "
            f"indication={indication}, country={country}, year={year}, year_range={year_range}."
        )
        return {
            "summary": summary,
            "table": [],
            "provenance": {"filters": params, "row_count": 0, "message": res.get("message")},
        }

    # attempt safe aggregation by indication
    df = pd.DataFrame(rows)
    if "indication" not in df.columns:
        df["indication"] = df.get("indication", "")

    grouped = (
        df.groupby("indication", dropna=False)
        .agg(
            total_patients=pd.NamedAgg(column="patients_treated", aggfunc="sum") if "patients_treated" in df.columns else pd.NamedAgg(column=df.columns[0], aggfunc="count"),
            total_trx=pd.NamedAgg(column="trx", aggfunc="sum") if "trx" in df.columns else pd.NamedAgg(column=df.columns[0], aggfunc="count"),
            brand_count=pd.NamedAgg(column="brand_name", aggfunc=pd.Series.nunique) if "brand_name" in df.columns else pd.NamedAgg(column=df.columns[0], aggfunc="nunique"),
        )
        .reset_index()
        .sort_values("total_patients", ascending=False)
    )

    # best-effort flags
    median_patients = int(grouped["total_patients"].median()) if not grouped.empty else 0
    grouped["high_burden"] = grouped["total_patients"] >= median_patients
    grouped["low_competition"] = grouped["brand_count"] <= 2

    # build a concise summary
    lines = [
        f"Analyzed IQVIA-like market data for {country}. Filters: {params}.",
        f"Rows returned: {len(df)}. Aggregated into {len(grouped)} indication groups.",
    ]
    if not grouped.empty:
        top = grouped.iloc[0]
        lines.append(f"Top indication by patient count: {top['indication']} ({int(top['total_patients'])} patients).")

    summary = " ".join(lines)

    provenance = {
        "filters": params,
        "row_count": len(rows),
        "generated_at": datetime.utcnow().isoformat(),
    }

    return {
        "summary": summary,
        "table": grouped.to_dict(orient="records"),
        "provenance": provenance,
    }


# alias expected by dispatcher (consistent naming)
def analyze_iqvia_market_wrapper(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return analyze_iqvia_market_from_filters(params)
