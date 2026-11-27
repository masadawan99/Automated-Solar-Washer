"""CSV and formatted PDF Cleaning Inspection Report generators (pure fpdf2 + io.BytesIO)."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from datetime import datetime, timezone

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from solarwash.schemas import ArrayAuditResult, PanelInference


def _safe_latin1(text: str) -> str:
    """Sanitize arbitrary Unicode text for standard Helvetica PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2265": ">=",
        "\u2264": "<=",
        "\u03c4": "tau",
        "\u2192": "->",
    }
    cleaned = text
    for src, dst in replacements.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def build_csv_bytes(audit: ArrayAuditResult) -> bytes:
    """Serialize per-panel inspection decisions to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "panel_id",
            "filename",
            "p_dust",
            "needs_wash",
            "severity",
            "action",
            "threshold_used",
            "array_verdict",
        ]
    )
    for dec in audit.panel_decisions:
        writer.writerow(
            [
                dec.panel_id,
                dec.filename,
                f"{dec.p_dust:.4f}",
                str(dec.needs_wash),
                dec.severity,
                dec.action,
                f"{audit.threshold_used:.2f}",
                audit.array_verdict,
            ]
        )
    return buf.getvalue().encode("utf-8")


def build_pdf_bytes(
    audit: ArrayAuditResult,
    inferences: Sequence[PanelInference],
) -> bytes:
    """Generate a formatted multi-panel PDF Cleaning Inspection Report in memory."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 26, style="F")
    pdf.set_xy(12, 7)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=15)
    pdf.cell(
        0,
        7,
        "SolarWash - Rooftop Cleaning Inspection Report",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_x(12)
    pdf.set_font("Helvetica", size=9)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf.cell(
        0,
        5,
        _safe_latin1(f"Generated: {timestamp}   |   Batch Hash: {audit.batch_hash[:12] or 'N/A'}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_y(32)
    # Verdict banner
    verdict_colors = {
        "WASH_NOW": (220, 38, 38),
        "SPOT_CLEAN": (217, 119, 6),
        "WAIT": (22, 163, 74),
    }
    r, g, b = verdict_colors.get(audit.array_verdict, (71, 85, 105))
    pdf.set_fill_color(r, g, b)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(
        0,
        10,
        _safe_latin1(f"  ARRAY VERDICT: {audit.array_verdict.replace('_', ' ')}"),
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", size=10)
    pdf.ln(2)
    pdf.multi_cell(0, 5, _safe_latin1(audit.verdict_summary))

    # Summary KPIs
    pdf.ln(3)
    pdf.set_font("Helvetica", style="B", size=11)
    pdf.cell(0, 6, "Inspection Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", size=10)
    kpi_line = (
        f"Panels Scanned: {audit.total_panels}   |   "
        f"Wash Needed: {audit.wash_count}   |   "
        f"Clean: {audit.clean_count}   |   "
        f"Dusty Ratio: {audit.dusty_ratio:.1%}   |   "
        f"Threshold: {audit.threshold_used:.2f}"
    )
    pdf.cell(0, 6, _safe_latin1(kpi_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Economics section if enabled
    if audit.economics:
        econ = audit.economics
        pdf.ln(3)
        pdf.set_font("Helvetica", style="B", size=11)
        pdf.cell(
            0,
            6,
            "Estimated Solar Yield & Wash Economics (PKR)",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_font("Helvetica", size=9.5)
        payback = (
            f"{econ['payback_days']:.1f} days"
            if econ.get("payback_days") is not None
            else "N/A (no dusty panels)"
        )
        econ_line = (
            f"Array: {econ['array_kw']:.1f} kW  |  "
            f"Tariff: {econ['tariff_pkr_per_kwh']:.0f} PKR/kWh  |  "
            f"Wash Cost: {econ['wash_cost_pkr']:.0f} PKR"
        )
        loss_line = (
            f"Est. Daily Loss: {econ['est_daily_loss_kwh']:.2f} kWh "
            f"({econ['est_daily_loss_pkr']:.0f} PKR/day)  |  Est. Wash Payback: {payback}"
        )
        pdf.cell(0, 5, _safe_latin1(econ_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.cell(0, 5, _safe_latin1(loss_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", style="I", size=8)
        pdf.set_text_color(100, 116, 139)
        pdf.multi_cell(0, 4, _safe_latin1(str(econ.get("disclaimer", ""))))
        pdf.set_text_color(15, 23, 42)

    # Per-panel table with thumbnails
    pdf.ln(4)
    pdf.set_font("Helvetica", style="B", size=11)
    pdf.cell(0, 6, "Per-Panel Inspection Details", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    thumb_map = {inf.panel_id: inf.thumbnail_bytes for inf in inferences}
    pdf.set_fill_color(241, 245, 249)
    pdf.set_font("Helvetica", style="B", size=9)
    pdf.cell(22, 7, "Preview", border=1, fill=True)
    pdf.cell(62, 7, "Panel", border=1, fill=True)
    pdf.cell(24, 7, "P(Dusty)", border=1, fill=True)
    pdf.cell(36, 7, "Severity", border=1, fill=True)
    pdf.cell(46, 7, "Recommended Action", border=1, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", size=8.5)
    row_h = 16
    for dec in audit.panel_decisions:
        if pdf.get_y() + row_h > 275:
            pdf.add_page()
        y_start = pdf.get_y()
        x_start = pdf.get_x()

        pdf.cell(22, row_h, "", border=1)
        thumb_bytes = thumb_map.get(dec.panel_id)
        if thumb_bytes:
            try:
                pdf.image(io.BytesIO(thumb_bytes), x=x_start + 2, y=y_start + 1.5, w=18, h=13)
            except Exception:
                pass

        pdf.set_xy(x_start + 22, y_start)
        pdf.cell(62, row_h, _safe_latin1(dec.panel_id[:34]), border=1)
        pdf.cell(24, row_h, f"{dec.p_dust:.1%}", border=1)
        pdf.cell(36, row_h, _safe_latin1(dec.severity), border=1)
        pdf.cell(
            46,
            row_h,
            _safe_latin1(dec.action),
            border=1,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    pdf.ln(4)
    pdf.set_font("Helvetica", style="I", size=8)
    pdf.set_text_color(100, 116, 139)
    pdf.multi_cell(
        0,
        4,
        "Privacy & Disclaimer: Uploaded images are processed ephemerally in RAM and never stored. "
        "Predictions are computer-vision decision aids; verify rooftop safety before maintenance.",
    )

    output = pdf.output()
    return bytes(output)
