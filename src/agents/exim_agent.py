# src/agents/exim_agent.py

from typing import Dict, Any, Optional
from datetime import datetime
import pandas as pd

from src.exim_data import tool_exim_query


def analyze_exim_trade_from_params(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    params expected: api (str), country (str), year (int), year_range ([start,end])
    Returns canonical dict: {"summary","table","provenance"}
    """
    params = params or {}
    api = params.get("api")
    country = params.get("country", "India")
    year = params.get("year")
    year_range = params.get("year_range")

    res = tool_exim_query(api=api, country=country, year=year, year_range=year_range)
    rows = res.get("rows", []) or []

    if not rows:
        summary = f"No EXIM trade data found for api={api} in {country} for filters: year={year} year_range={year_range}."
        return {"summary": summary, "table": [], "provenance": {"params": params, "row_count": 0, "message": res.get("message")}}

    df = pd.DataFrame(rows)

    # normalize candidate column names (fallbacks)
    imp_col = "import_volume_tons" if "import_volume_tons" in df.columns else ("import_tons" if "import_tons" in df.columns else None)
    exp_col = "export_volume_tons" if "export_volume_tons" in df.columns else ("export_tons" if "export_tons" in df.columns else None)
    imp_val_col = "import_value_usd" if "import_value_usd" in df.columns else ("import_value" if "import_value" in df.columns else None)
    exp_val_col = "export_value_usd" if "export_value_usd" in df.columns else ("export_value" if "export_value" in df.columns else None)

    # choose a safe column for aggregation if numeric columns missing (use api count fallback)
    fallback_col = df.columns[0]

    agg = df.groupby("api").agg(
        total_import_tons=(imp_col if imp_col else fallback_col, "sum"),
        total_export_tons=(exp_col if exp_col else fallback_col, "sum"),
        total_import_value=(imp_val_col if imp_val_col else fallback_col, "sum"),
        total_export_value=(exp_val_col if exp_val_col else fallback_col, "sum"),
    ).reset_index()

    # coerce numeric, replace NaN with 0
    for c in ["total_import_tons", "total_export_tons", "total_import_value", "total_export_value"]:
        try:
            agg[c] = pd.to_numeric(agg[c], errors="coerce").fillna(0)
        except Exception:
            agg[c] = 0

    # compute ratio safely
    agg["import_dependency_ratio"] = (agg["total_import_tons"] / agg["total_export_tons"].replace({0: 1})).round(2)

    # narrative summary
    lines = []
    lines.append(f"EXIM trade analysis for API={api or 'multiple APIs'} in {country}.")
    lines.append(f"Rows analyzed: {len(df)}; Aggregated into {len(agg)} API groups.")
    if not agg.empty:
        top = agg.sort_values("import_dependency_ratio", ascending=False).iloc[0]
        lines.append(f"Highest import dependency: {top['api']} (ratio {top['import_dependency_ratio']}).")

    summary = " ".join(lines)

    provenance = {"params": params, "row_count": len(rows), "generated_at": datetime.utcnow().isoformat()}

    return {"summary": summary, "table": agg.to_dict(orient="records"), "provenance": provenance}


# wrapper alias the dispatcher expects
def analyze_exim_trade_wrapper(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return analyze_exim_trade_from_params(params)
