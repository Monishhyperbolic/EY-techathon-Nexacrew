# src/report_generator.py

import os
import math
from typing import Any, Dict, List

import pandas as pd
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT


# -------------------------
# Chart helpers
# -------------------------
def ensure_reports_dir():
    os.makedirs("reports", exist_ok=True)


def chart_patient_burden(df: pd.DataFrame, path: str):
    if df.empty or "indication" not in df.columns or "total_patients" not in df.columns:
        return
    plt.figure(figsize=(8, 4.5))
    df_sorted = df.sort_values("total_patients", ascending=False)
    plt.bar(df_sorted["indication"], df_sorted["total_patients"])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Patients (treated)")
    plt.title("Patient Burden by Indication")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def chart_trx_vs_nrx(df: pd.DataFrame, path: str):
    if df.empty or "indication" not in df.columns or "total_trx" not in df.columns:
        return
    plt.figure(figsize=(8, 4.5))
    d = df.copy()
    if "total_nrx" not in d.columns:
        # synthetic estimate when NRx is not provided
        d["total_nrx"] = (d["total_trx"] * 0.35).astype(int)
    indices = range(len(d))
    width = 0.35
    plt.bar([i - width/2 for i in indices], d["total_trx"], width=width, label="TRx")
    plt.bar([i + width/2 for i in indices], d["total_nrx"], width=width, label="NRx")
    plt.xticks(indices, d["indication"], rotation=35, ha="right")
    plt.ylabel("Volume")
    plt.title("TRx vs NRx by Indication")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def chart_market_share(df: pd.DataFrame, path: str):
    if df.empty or "indication" not in df.columns or "total_patients" not in df.columns:
        return
    plt.figure(figsize=(6, 5))
    df_local = df.copy()
    df_local["market_share"] = (df_local["total_patients"] / df_local["total_patients"].sum()) * 100
    # if many indications, show top 6 and aggregate rest
    df_local = df_local.sort_values("market_share", ascending=False)
    if len(df_local) > 6:
        top = df_local.head(6)
        rest = df_local.iloc[6:]
        rest_row = pd.DataFrame([{
            "indication": "Other",
            "market_share": rest["market_share"].sum()
        }])
        pie_df = pd.concat([top[["indication", "market_share"]], rest_row], ignore_index=True)
    else:
        pie_df = df_local[["indication", "market_share"]]
    plt.pie(pie_df["market_share"], labels=pie_df["indication"], autopct="%1.1f%%")
    plt.title("Market Share Distribution (by treated patients)")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def chart_exim_import_export(exim_df: pd.DataFrame, path: str):
    if exim_df.empty:
        return
    # If exim_df aggregated per API, plot first found row (or aggregate over years if present)
    df = exim_df.copy()
    # if there's a 'year' column with multiple rows, aggregate over years for import/export volumes
    if "year" in df.columns and len(df["year"].unique()) > 1:
        agg = df.groupby("year").agg({"import_volume_tons": "sum", "export_volume_tons": "sum"}).reset_index()
        plt.figure(figsize=(8, 4.5))
        plt.plot(agg["year"], agg["import_volume_tons"], marker="o", label="Imports")
        plt.plot(agg["year"], agg["export_volume_tons"], marker="o", label="Exports")
        plt.xlabel("Year")
        plt.ylabel("Volume (tons)")
        plt.title("EXIM Trends: Import vs Export (by Year)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        return

    # else, single-row or per-API totals -> bar chart for each API
    # aggregate per API if multiple APIs present
    if "api" in df.columns:
        agg = df.groupby("api").agg({"total_import_tons": "sum", "total_export_tons": "sum"}).reset_index()
        if len(agg) == 0:
            return
        plt.figure(figsize=(8, max(3, len(agg) * 0.4)))
        indices = range(len(agg))
        width = 0.35
        plt.bar([i - width/2 for i in indices], agg["total_import_tons"], width=width, label="Imports")
        plt.bar([i + width/2 for i in indices], agg["total_export_tons"], width=width, label="Exports")
        plt.xticks(indices, agg["api"], rotation=35, ha="right")
        plt.ylabel("Tons")
        plt.title("EXIM: Import vs Export by API")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path)
        plt.close()
        return

    # fallback: single-row sums
    row = df.iloc[0]
    labels = ["Imports", "Exports"]
    values = []
    for key in ("total_import_tons", "import_volume_tons", "import_tons", "imports"):
        if key in row:
            values.append(row.get(key))
            break
    for key in ("total_export_tons", "export_volume_tons", "export_tons", "exports"):
        if key in row:
            values.append(row.get(key))
            break
    if len(values) == 2:
        plt.figure(figsize=(6, 4))
        plt.bar(labels, values)
        plt.ylabel("Volume (tons)")
        plt.title("EXIM: Import vs Export")
        plt.tight_layout()
        plt.savefig(path)
        plt.close()


def chart_patent_expiry_hist(patent_df: pd.DataFrame, path: str):
    if patent_df.empty or "expiry_year" not in patent_df.columns:
        return
    yrs = patent_df["expiry_year"].dropna().astype(int)
    if yrs.empty:
        return
    plt.figure(figsize=(7, 3.5))
    bins = max(4, min(12, math.ceil((yrs.max() - yrs.min()) / 2)))
    plt.hist(yrs, bins=bins, edgecolor="black")
    plt.xlabel("Expiry Year")
    plt.ylabel("Patent Count")
    plt.title("Patent Expiry Distribution")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def chart_patent_assignee_top(patent_df: pd.DataFrame, path: str, top_n: int = 8):
    if patent_df.empty or "assignee" not in patent_df.columns:
        return
    counts = patent_df["assignee"].value_counts().head(top_n)
    if counts.empty:
        return
    plt.figure(figsize=(7, 3.5))
    counts.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.xlabel("Patent Count")
    plt.title("Top Patent Assignees")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# -------------------------
# Clinical chart helpers
# -------------------------
def chart_clinical_phase_distribution(clinical_df: pd.DataFrame, path: str):
    if clinical_df.empty or "phase" not in clinical_df.columns:
        return
    counts = clinical_df["phase"].value_counts()
    plt.figure(figsize=(6, 3.5))
    counts.plot(kind="bar")
    plt.xlabel("Phase")
    plt.ylabel("Trial Count")
    plt.title("Clinical Trials: Phase Distribution")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def chart_clinical_top_sponsors(clinical_df: pd.DataFrame, path: str, top_n: int = 8):
    if clinical_df.empty or "sponsor" not in clinical_df.columns:
        return
    counts = clinical_df["sponsor"].value_counts().head(top_n)
    if counts.empty:
        return
    plt.figure(figsize=(7, 3.5))
    counts.plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.xlabel("Trial Count")
    plt.title("Top Clinical Trial Sponsors")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# -------------------------
# PDF generator
# -------------------------
def generate_pdf_report(
    final_answer: str,
    iqvia_table: List[Dict[str, Any]],
    exim_table: List[Dict[str, Any]],
    patent_table: List[Dict[str, Any]],
    clinical_table: List[Dict[str, Any]],
    output_path: str = "reports/pharma_insights_report_new.pdf",
) -> str:
    ensure_reports_dir()

    # Build dataframes (defensive)
    iqvia_df = pd.DataFrame(iqvia_table) if iqvia_table else pd.DataFrame()
    exim_df = pd.DataFrame(exim_table) if exim_table else pd.DataFrame()
    patent_df = pd.DataFrame(patent_table) if patent_table else pd.DataFrame()
    clinical_df = pd.DataFrame(clinical_table) if clinical_table else pd.DataFrame()

    # Prepare chart file paths
    chart_paths = {
        "patient": "reports/chart_patient_burden.png",
        "trx_nrx": "reports/chart_trx_nrx.png",
        "share": "reports/chart_market_share.png",
        "exim": "reports/chart_exim_import_export.png",
        "patent_expiry": "reports/chart_patent_expiry.png",
        "patent_assignee": "reports/chart_patent_assignee.png",
        "clinical_phase": "reports/chart_clinical_phase.png",
        "clinical_sponsors": "reports/chart_clinical_sponsors.png",
    }

    # Generate charts
    chart_patient_burden(iqvia_df, chart_paths["patient"])
    chart_trx_vs_nrx(iqvia_df, chart_paths["trx_nrx"])
    chart_market_share(iqvia_df, chart_paths["share"])
    chart_exim_import_export(exim_df, chart_paths["exim"])
    chart_patent_expiry_hist(patent_df, chart_paths["patent_expiry"])
    chart_patent_assignee_top(patent_df, chart_paths["patent_assignee"])
    chart_clinical_phase_distribution(clinical_df, chart_paths["clinical_phase"])
    chart_clinical_top_sponsors(clinical_df, chart_paths["clinical_sponsors"])

    # Document setup
    doc = SimpleDocTemplate(output_path, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    base_styles = getSampleStyleSheet()

    # Custom styles
    styles = {
        "Title": ParagraphStyle("Title", parent=base_styles["Title"], fontSize=20, alignment=TA_CENTER, spaceAfter=12),
        "Heading": ParagraphStyle("Heading", parent=base_styles["Heading2"], fontSize=12, alignment=TA_LEFT, spaceBefore=8, spaceAfter=6),
        "Body": ParagraphStyle("Body", parent=base_styles["BodyText"], fontSize=10, leading=14, alignment=TA_LEFT),
        "Small": ParagraphStyle("Small", parent=base_styles["BodyText"], fontSize=8, leading=10, alignment=TA_LEFT),
    }

    story = []

    # Title
    story.append(Paragraph("Pharma Market & Trade Insights Report", styles["Title"]))
    story.append(Spacer(1, 8))

    # Executive summary box
    story.append(Paragraph("EXECUTIVE SUMMARY", styles["Heading"]))
    # break final_answer into paragraphs intelligently
    if final_answer:
        # try split by double newlines for paragraph grouping
        paras = [p.strip() for p in final_answer.split("\n\n") if p.strip()]
        for p in paras:
            # skip repeated headings that might be in the final_answer; we keep it concise
            story.append(Paragraph(p.replace("\n", " "), styles["Body"]))
            story.append(Spacer(1, 6))
    else:
        story.append(Paragraph("No executive narrative available.", styles["Body"]))
    story.append(Spacer(1, 12))

    # Charts section
    def add_chart_section(title: str, img_path: str):
        if os.path.exists(img_path):
            story.append(Paragraph(title, styles["Heading"]))
            story.append(Image(img_path, width=460, height=260))
            story.append(Spacer(1, 10))

    # Add IQVIA charts (side by side not trivial in platypus; we add sequentially)
    add_chart_section("Patient Burden by Indication", chart_paths["patient"])
    add_chart_section("TRx vs NRx by Indication", chart_paths["trx_nrx"])
    add_chart_section("Market Share by Indication", chart_paths["share"])
    add_chart_section("EXIM: Import vs Export", chart_paths["exim"])

    # IQVIA table
    if not iqvia_df.empty:
        story.append(Paragraph("IQVIA Market Summary (by Indication)", styles["Heading"]))

        # select sensible columns if present
        cols = [c for c in ["indication", "total_patients", "total_trx", "brand_count"] if c in iqvia_df.columns]
        if not cols:
            cols = iqvia_df.columns.tolist()
        table_data = [cols] + iqvia_df[cols].fillna("").values.tolist()

        table = Table(table_data, repeatRows=1, hAlign="LEFT")
        table_style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
        table.setStyle(table_style)
        story.append(table)
        story.append(Spacer(1, 12))

    # EXIM table
    if not exim_df.empty:
        story.append(Paragraph("EXIM Trade Summary (by API)", styles["Heading"]))
        cols = [c for c in ["api", "total_import_tons", "total_export_tons", "total_import_value", "total_export_value", "import_dependency_ratio"] if c in exim_df.columns]
        if not cols:
            cols = exim_df.columns.tolist()
        table_data = [cols] + exim_df[cols].fillna("").values.tolist()
        table = Table(table_data, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ]
            )
        )
        story.append(table)
        story.append(Spacer(1, 12))

    # Patent charts
    add_chart_section("Patent Expiry Distribution", chart_paths["patent_expiry"])
    add_chart_section("Top Patent Assignees", chart_paths["patent_assignee"])

    # Patent appendix (table) with highlighted soon-expiry rows
    if not patent_df.empty:
        story.append(Paragraph("PATENT APPENDIX: Selected Records", styles["Heading"]))

        display_cols = [c for c in ["patent_id", "title", "assignee", "expiry_year", "status", "soon_expiry_flag"] if c in patent_df.columns]
        if not display_cols:
            display_cols = patent_df.columns.tolist()
        table_data = [display_cols] + patent_df[display_cols].fillna("").values.tolist()

        # Build table
        patent_table = Table(table_data, repeatRows=1, hAlign="LEFT")
        # base style
        pt_style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("ALIGN", (0, 1), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )

        # highlight soon-expiry rows (find indices)
        soon_rows = []
        if "soon_expiry_flag" in patent_df.columns:
            for idx, val in enumerate(patent_df["soon_expiry_flag"].fillna(False).tolist(), start=1):
                if bool(val):
                    soon_rows.append(idx)  # table row index considering header row at 0

        # apply highlight style for each soon row
        for r in soon_rows:
            # color only content columns
            pt_style.add("BACKGROUND", (0, r), (-1, r), colors.HexColor("#FFF2DE"))  # pale amber
            pt_style.add("TEXTCOLOR", (0, r), (-1, r), colors.HexColor("#5A3E00"))

        patent_table.setStyle(pt_style)
        story.append(patent_table)
        story.append(Spacer(1, 12))

        # If there are urgent patents, add an Action Plan mini-table
        if soon_rows:
            story.append(Paragraph("Action: Urgent patents (near-term expiry) - recommended next steps", styles["Heading"]))
            # prepare a short action plan row per flagged patent
            action_rows = [["patent_id", "recommended_action", "owner", "timeline"]]
            for i in soon_rows:
                # index in patent_df is i-1
                row = patent_df.iloc[i - 1]
                pid = row.get("patent_id", "")
                action_rows.append([
                    pid,
                    "Run legal FTO + evaluate manufacturing route to avoid infringement.",
                    "Legal / BD",
                    "0-3 months",
                ])
            action_table = Table(action_rows, repeatRows=1, hAlign="LEFT")
            action_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                )
            )
            story.append(action_table)
            story.append(Spacer(1, 12))

    # -------------------------
    # Clinical charts & appendix
    # -------------------------
    add_chart_section("Clinical Trials: Phase Distribution", chart_paths["clinical_phase"])
    add_chart_section("Top Clinical Trial Sponsors", chart_paths["clinical_sponsors"])

    if not clinical_df.empty:
        story.append(Paragraph("CLINICAL APPENDIX: Selected Trials", styles["Heading"]))

        display_cols = [c for c in ["nct_id", "title", "condition", "phase", "status", "sponsor", "start_year", "completion_year"] if c in clinical_df.columns]
        if not display_cols:
            display_cols = clinical_df.columns.tolist()
        table_data = [display_cols] + clinical_df[display_cols].fillna("").values.tolist()

        clinical_table = Table(table_data, repeatRows=1, hAlign="LEFT")
        ct_style = TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
                ("ALIGN", (0, 1), (-1, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )

        # highlight ongoing late-stage trials (Phase 3/4 & status Active/Recruiting)
        late_rows = []
        if "phase" in clinical_df.columns and "status" in clinical_df.columns:
            for idx, row in enumerate(clinical_df.fillna("").to_dict(orient="records"), start=1):
                ph = row.get("phase", "").lower()
                st = row.get("status", "").lower()
                if ("phase 3" in ph or "phase 4" in ph) and (st in ("active", "recruiting")):
                    late_rows.append(idx)

        for r in late_rows:
            ct_style.add("BACKGROUND", (0, r), (-1, r), colors.HexColor("#E8F4FF"))  # pale blue
            ct_style.add("TEXTCOLOR", (0, r), (-1, r), colors.HexColor("#0B3D91"))

        clinical_table.setStyle(ct_style)
        story.append(clinical_table)
        story.append(Spacer(1, 12))

        # Add short action plan for flagged late-stage trials
        if late_rows:
            story.append(Paragraph("Action: Ongoing late-stage trials - recommended monitoring & actions", styles["Heading"]))
            action_rows = [["nct_id", "recommended_action", "owner", "timeline"]]
            for i in late_rows:
                row = clinical_df.iloc[i - 1]
                nid = row.get("nct_id", "")
                action_rows.append([
                    nid,
                    "Closely monitor trial readouts; prepare BD outreach if results favorable.",
                    "BD / Clinical Ops",
                    "3-12 months",
                ])
            action_table = Table(action_rows, repeatRows=1, hAlign="LEFT")
            action_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F2F2")),
                        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BDBDBD")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ]
                )
            )
            story.append(action_table)
            story.append(Spacer(1, 12))

    # Footer / appendix note
    story.append(Paragraph("Generated as part of EY Techathon 6.0 – Multi-Agent Pharma Copilot", styles["Small"]))
    story.append(Spacer(1, 8))

    # Build document
    doc.build(story)
    return output_path
