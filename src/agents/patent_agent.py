# src/agents/patent_agent.py

from typing import Dict, Any, Optional
from datetime import datetime
import pandas as pd

from src.patent_data import tool_patent_query


def analyze_patent_landscape_from_params(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Dispatcher wrapper: params expected keys:
      - molecule_or_keyword (str)
      - country (str)
      - lookahead_years (int)  [optional]
    Returns canonical dict: {"summary", "table", "provenance"}
    """
    params = params or {}
    kw = params.get("molecule_or_keyword")
    country = params.get("country", "India")
    lookahead_years = int(params.get("lookahead_years", 5))

    # Query tool (expiry_before optional)
    res = tool_patent_query(molecule_or_keyword=kw, country=country)
    rows = res.get("rows", []) or []

    if not rows:
        summary = f"No patent records found for '{kw or 'ALL'}' in {country}."
        return {"summary": summary, "table": [], "provenance": {"params": params, "row_count": 0, "message": res.get("message")}}

    df = pd.DataFrame(rows)

    # normalize expiry_year
    df["expiry_year"] = pd.to_numeric(df.get("expiry_year", pd.Series()), errors="coerce")

    current_year = datetime.utcnow().year
    expiry_cutoff = current_year + lookahead_years

    df["years_to_expiry"] = df["expiry_year"].apply(lambda y: int(y - current_year) if pd.notna(y) else None)
    df["soon_expiry_flag"] = df["years_to_expiry"].apply(lambda x: True if (x is not None and x <= lookahead_years) else False)

    total = len(df)
    soon_count = int(df["soon_expiry_flag"].sum()) if "soon_expiry_flag" in df.columns else 0
    top_assignees = df["assignee"].fillna("").value_counts().head(5).to_dict()

    lines = []
    lines.append(f"Patent landscape for '{kw or 'ALL'}' in {country}: {total} records found.")
    if soon_count:
        lines.append(f"{soon_count} patents are expected to expire within the next {lookahead_years} years (by {expiry_cutoff}).")
    else:
        lines.append(f"No patents were flagged as expiring within the next {lookahead_years} years based on available expiry dates.")
    if top_assignees:
        lines.append("Top assignees: " + ", ".join([f"{k} ({v})" for k, v in top_assignees.items()]))

    summary = " ".join(lines)

    provenance = {
        "params": params,
        "row_count": total,
        "generated_at": datetime.utcnow().isoformat(),
    }

    return {"summary": summary, "table": df.to_dict(orient="records"), "provenance": provenance}


# alias wrapper expected by dispatcher
def analyze_patent_landscape_wrapper(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return analyze_patent_landscape_from_params(params)
