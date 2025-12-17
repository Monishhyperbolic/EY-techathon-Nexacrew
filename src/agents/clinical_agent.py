# src/agents/clinical_agent.py

from typing import Dict, Any, List, Optional
import pandas as pd
from datetime import datetime
from src.clinical_data import tool_clinical_query


def analyze_clinical_trials(condition: Optional[str] = None, country: Optional[str] = "India") -> Dict[str, Any]:
    """
    Clinical Trials Agent core function.

    Returns:
      - summary: string
      - table: list[dict]
      - provenance: dict
    """
    res = tool_clinical_query(condition=condition, country=country)
    rows = res.get("rows", []) or []

    if not rows:
        return {
            "summary": f"No clinical trials found for '{condition or 'all conditions'}' in {country}.",
            "table": [],
            "provenance": {"condition": condition, "country": country, "row_count": 0, "message": res.get("message")},
        }

    df = pd.DataFrame(rows)

    # protect against missing columns
    for c in ["phase", "status", "sponsor", "title"]:
        if c not in df.columns:
            df[c] = ""

    # phase distribution
    phase_counts = df["phase"].value_counts().to_dict()

    # status counts
    status_counts = df["status"].value_counts().to_dict()

    # top sponsors
    top_sponsors = df["sponsor"].value_counts().head(5).to_dict()

    # active late-phase (phase 3/4) trials
    late_active = df[
        df["phase"].str.lower().str.contains("phase 3|phase 4", na=False)
        & df["status"].str.lower().isin(["active", "recruiting"])
    ]

    summary_lines = [
        f"{len(df)} trial records found for '{condition or 'all conditions'}' in {country}.",
        f"Phase distribution: {phase_counts}. Trial statuses: {status_counts}."
    ]
    if top_sponsors:
        summary_lines.append(f"Top sponsors: {', '.join([f'{k} ({v})' for k, v in top_sponsors.items()])}.")
    if not late_active.empty:
        summary_lines.append(
            f"{len(late_active)} ongoing late-stage (Phase 3/4) trials were identified — useful for competitive landscaping."
        )

    provenance = {
        "condition": condition,
        "country": country,
        "row_count": len(df),
        "phases_seen": sorted([p for p in df["phase"].dropna().unique().tolist() if p != ""]),
        "top_sponsors": top_sponsors,
        "generated_at": datetime.utcnow().isoformat(),
    }

    return {"summary": " ".join(summary_lines), "table": df.to_dict(orient="records"), "provenance": provenance}


def analyze_clinical_trials_wrapper(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Dispatcher wrapper expecting params dict: {'condition':..., 'country':...}
    """
    params = params or {}
    condition = params.get("condition")
    country = params.get("country", "India")
    return analyze_clinical_trials(condition=condition, country=country)
