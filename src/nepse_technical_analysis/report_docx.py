from __future__ import annotations

from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from . import APP_NAME
from .models import AnalysisResult, KeyLevel


# Color constants
BULL_GREEN = RGBColor(5, 150, 105)
BEAR_RED = RGBColor(220, 38, 38)
HOLD_AMBER = RGBColor(217, 119, 6)
NAVY = RGBColor(30, 58, 95)
DARK_GRAY = RGBColor(51, 65, 85)
WHITE = RGBColor(255, 255, 255)
LIGHT_BG = RGBColor(248, 250, 252)


def _set_document_defaults(document: Document) -> None:
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Cambria"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor(0, 0, 0)

    for style_name, size in (("Title", 22), ("Heading 1", 15), ("Heading 2", 12)):
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = NAVY


def _set_cell_text(cell, text: str, bold: bool = False, color: RGBColor = RGBColor(0, 0, 0), size: int = 10) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.font.name = "Cambria"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria")
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def _set_cell_bg(cell, color: RGBColor) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), f"{color[0]:02X}{color[1]:02X}{color[2]:02X}")
    cell._tc.get_or_add_tcPr().append(shading)


def _apply_table_borders(table) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "CBD5E1")
        borders.append(element)
    tbl_pr.append(borders)


def _add_heading(document: Document, text: str, level: int = 1) -> None:
    document.add_paragraph(text, style=f"Heading {level}")


def _add_bullets(document: Document, items: Iterable[str]) -> None:
    for item in items:
        paragraph = document.add_paragraph(style="List Bullet")
        run = paragraph.add_run(item)
        run.font.name = "Cambria"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria")
        run.font.size = Pt(10.5)


def _add_narrative_box(document: Document, title: str, text: str) -> None:
    _add_heading(document, title, level=2)
    p = document.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(text)
    run.font.name = "Cambria"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria")
    run.font.size = Pt(10.5)
    run.font.color.rgb = DARK_GRAY
    run.italic = True


def _decision_badge_color(decision: str) -> RGBColor:
    if decision == "BUY":
        return BULL_GREEN
    if decision == "SELL":
        return BEAR_RED
    return HOLD_AMBER


def _signal_color(signal: str) -> RGBColor:
    if signal == "bullish":
        return BULL_GREEN
    if signal == "bearish":
        return BEAR_RED
    return HOLD_AMBER


def build_docx_report(result: AnalysisResult) -> Path:
    document = Document()
    _set_document_defaults(document)

    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    # Title
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run(APP_NAME)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(f"{result.ticker.upper()} — Comprehensive Technical Analysis")
    run.bold = True
    run.font.color.rgb = DARK_GRAY
    run.font.size = Pt(12)

    # Executive Dashboard
    _add_heading(document, "Executive Dashboard", level=1)
    dash = document.add_table(rows=2, cols=4)
    dash.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(dash)

    badge_color = _decision_badge_color(result.decision)
    cells = [
        ("Decision", f"{result.decision}", badge_color),
        ("Confidence", result.confidence, LIGHT_BG),
        ("Trend", result.trend, LIGHT_BG),
        ("Regime", result.regime, LIGHT_BG),
        ("Latest Close", f"{result.latest_close:.2f}", LIGHT_BG),
        ("Buy Price", f"{result.investor_profile.buy_price:.2f}", LIGHT_BG),
        ("Unrealized P/L", f"{result.strategy.unrealized_pl_pct:.2f}%", LIGHT_BG),
        ("Risk Heat", result.risk_metrics.risk_heat, LIGHT_BG),
    ]
    for idx, (label, value, bg) in enumerate(cells):
        row = idx // 4
        col = idx % 4
        cell = dash.cell(row, col)
        _set_cell_bg(cell, bg)
        _set_cell_text(cell, label, bold=True, size=9)
        _set_cell_text(cell, f"\n{value}", bold=True, color=NAVY if bg == LIGHT_BG else WHITE, size=14 if label == "Decision" else 11)

    # Executive Narrative
    _add_narrative_box(document, "Executive Summary", result.narrative.executive)

    # Indicator Scorecard
    _add_heading(document, "Indicator Scorecard", level=1)
    score_table = document.add_table(rows=1, cols=4)
    score_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(score_table)
    hdr = score_table.cell(0, 0)
    _set_cell_text(hdr, "Indicator", bold=True)
    _set_cell_text(score_table.cell(0, 1), "Value", bold=True)
    _set_cell_text(score_table.cell(0, 2), "Signal", bold=True)
    _set_cell_text(score_table.cell(0, 3), "What It Means", bold=True)

    for reading in result.indicator_readings:
        row = score_table.add_row()
        _set_cell_text(row.cells[0], reading.name)
        _set_cell_text(row.cells[1], f"{reading.value:.2f}")
        sig_color = _signal_color(reading.signal)
        _set_cell_text(row.cells[2], reading.signal.title(), color=sig_color, bold=True)
        _set_cell_text(row.cells[3], reading.explanation, color=DARK_GRAY, size=9)

    # Trend & Momentum
    _add_heading(document, "Trend & Momentum", level=1)
    trend_table = document.add_table(rows=0, cols=2)
    trend_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(trend_table)
    for label, value in (
        ("Trend Classification", result.trend),
        ("Market Regime", result.regime),
        ("Momentum Health", result.momentum_health.classification),
        ("RSI Divergence", result.momentum_health.rsi_divergence or "None"),
        ("MACD Divergence", result.momentum_health.macd_divergence or "None"),
    ):
        row = trend_table.add_row()
        _set_cell_text(row.cells[0], label, bold=True)
        _set_cell_text(row.cells[1], value)

    _add_narrative_box(document, "What Is Happening Right Now?", result.narrative.what_is_happening)
    _add_narrative_box(document, "What Could Happen Next?", result.narrative.what_could_happen_next)
    _add_narrative_box(document, "What Should You Watch?", result.narrative.what_to_watch)

    # Volume Analysis
    _add_heading(document, "Volume Analysis", level=1)
    vol_table = document.add_table(rows=0, cols=2)
    vol_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(vol_table)
    for label, value in (
        ("Volume SMA 20", f"{float(result.volume_analysis['volume_sma_20']):.2f}"),
        ("Relative Volume", f"{float(result.volume_analysis['relative_volume']):.2f}x"),
        ("Volume Trend", str(result.volume_analysis["volume_trend"])),
        ("Volume Confirmation", "Yes" if bool(result.volume_analysis["volume_confirmation"]) else "No"),
        ("Accumulation / Distribution", str(result.volume_analysis["accumulation_distribution_bias"])),
        ("Volume Score", f"{float(result.volume_analysis['volume_score']):.2f}"),
    ):
        row = vol_table.add_row()
        _set_cell_text(row.cells[0], label, bold=True)
        _set_cell_text(row.cells[1], value)
    document.add_paragraph(result.strategy.volume_commentary)

    # Risk Metrics
    _add_heading(document, "Risk Metrics", level=1)
    risk_table = document.add_table(rows=0, cols=2)
    risk_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(risk_table)
    for label, value in (
        ("ATR (14)", f"{result.risk_metrics.atr_14:.2f}"),
        ("ATR % of Price", f"{result.risk_metrics.atr_pct:.2f}%"),
        ("Annualized Volatility", f"{result.risk_metrics.annualized_volatility_pct:.2f}%"),
        ("Max Drawdown", f"{result.risk_metrics.max_drawdown_pct:.2f}%"),
        ("Sharpe Ratio", f"{result.risk_metrics.sharpe_ratio:.2f}"),
        ("Sortino Ratio", f"{result.risk_metrics.sortino_ratio:.2f}"),
        ("Calmar Ratio", f"{result.risk_metrics.calmar_ratio:.2f}"),
        ("VaR 95%", f"{result.risk_metrics.var_95_pct:.2f}%"),
        ("Expected Move (5D)", f"{result.risk_metrics.expected_move_5d_pct:.2f}%"),
        ("Risk Heat", result.risk_metrics.risk_heat),
    ):
        row = risk_table.add_row()
        _set_cell_text(row.cells[0], label, bold=True)
        _set_cell_text(row.cells[1], value)
    _add_narrative_box(document, "Risk Assessment", result.narrative.risk_assessment)

    # Levels & Trade Framework
    _add_heading(document, "Levels & Trade Framework", level=1)
    levels = document.add_table(rows=0, cols=2)
    levels.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(levels)
    trade_rows = [
        ("Breakout Entry", f"{result.strategy.breakout_entry:.2f}" if result.strategy.breakout_entry is not None else "N/A"),
        ("Pullback Entry", f"{result.strategy.pullback_entry:.2f}" if result.strategy.pullback_entry is not None else "N/A"),
        ("Stop Loss", f"{result.strategy.stop_loss:.2f}"),
        ("Invalidation", f"{result.strategy.invalidation:.2f}"),
        ("Sell Zone", f"{result.strategy.sell_zone_low:.2f} - {result.strategy.sell_zone_high:.2f}"),
        ("Realistic Target", f"{result.strategy.realistic_target:.2f}"),
        ("Aggressive Target", f"{result.strategy.aggressive_target:.2f}"),
        ("Stretch Target", f"{result.strategy.stretch_target:.2f}" if result.strategy.stretch_target is not None else "N/A"),
        ("Realistic Profit", f"{result.strategy.realistic_profit_margin_current_pct:.2f}% from current / {result.strategy.realistic_profit_margin_entry_pct:.2f}% from entry"),
        ("Aggressive Profit", f"{result.strategy.aggressive_profit_margin_current_pct:.2f}% from current / {result.strategy.aggressive_profit_margin_entry_pct:.2f}% from entry"),
        ("RR Realistic", f"{result.strategy.risk_reward_realistic:.2f}"),
        ("RR Aggressive", f"{result.strategy.risk_reward_aggressive:.2f}"),
    ]
    if result.strategy.add_on_dip is not None:
        trade_rows.append(("Add on Dip", f"{result.strategy.add_on_dip:.2f}"))
    for label, value in trade_rows:
        row = levels.add_row()
        _set_cell_text(row.cells[0], label, bold=True)
        _set_cell_text(row.cells[1], value)

    # Position sizing & trailing stops
    document.add_paragraph()
    p = document.add_paragraph()
    p.add_run("Position Sizing: ").bold = True
    p.add_run(result.strategy.position_size_commentary)
    if result.strategy.trailing_stop_commentary:
        document.add_paragraph()
        p2 = document.add_paragraph()
        p2.add_run("Trailing Stop: ").bold = True
        p2.add_run(result.strategy.trailing_stop_commentary)

    # Support / Resistance Map
    _add_heading(document, "Support & Resistance Map", level=1)
    sr_table = document.add_table(rows=1, cols=4)
    sr_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _apply_table_borders(sr_table)
    for idx, hdr in enumerate(["Level", "Type", "Strength", "Distance"]):
        _set_cell_text(sr_table.cell(0, idx), hdr, bold=True)

    for level in result.supports:
        row = sr_table.add_row()
        _set_cell_text(row.cells[0], f"{level.price:.2f}")
        _set_cell_text(row.cells[1], level.level_type)
        _set_cell_text(row.cells[2], level.strength)
        _set_cell_text(row.cells[3], f"{level.distance_pct:.2f}% below")

    for level in result.resistances:
        row = sr_table.add_row()
        _set_cell_text(row.cells[0], f"{level.price:.2f}")
        _set_cell_text(row.cells[1], level.level_type)
        _set_cell_text(row.cells[2], level.strength)
        _set_cell_text(row.cells[3], f"{level.distance_pct:.2f}% above")

    # Detected Patterns
    _add_heading(document, "Detected Patterns", level=1)
    if result.detected_patterns:
        for pattern in result.detected_patterns[:8]:
            document.add_paragraph(f"{pattern.name} | {pattern.category} | {pattern.bias} | {pattern.state} | {pattern.reliability_tier}")
            pattern_table = document.add_table(rows=0, cols=2)
            pattern_table.alignment = WD_TABLE_ALIGNMENT.CENTER
            _apply_table_borders(pattern_table)
            for label, value in (
                ("Breakout", f"{pattern.breakout_level:.2f}" if pattern.breakout_level is not None else "N/A"),
                ("Invalidation", f"{pattern.invalidation:.2f}" if pattern.invalidation is not None else "N/A"),
                ("Measured Move", f"{pattern.measured_target:.2f}" if pattern.measured_target is not None else "N/A"),
                ("Realistic Target", f"{pattern.realistic_target:.2f}" if pattern.realistic_target is not None else "N/A"),
                ("Aggressive Target", f"{pattern.aggressive_target:.2f}" if pattern.aggressive_target is not None else "N/A"),
                ("Volume Confirmed", "Yes" if pattern.volume_confirmed else "No"),
            ):
                row = pattern_table.add_row()
                _set_cell_text(row.cells[0], label, bold=True)
                _set_cell_text(row.cells[1], value)
            _add_bullets(document, pattern.notes)
    else:
        document.add_paragraph("No high-quality patterns detected in the current window.")

    # Charts
    _add_heading(document, "Technical Charts", level=1)
    if result.charts.price_chart is not None:
        document.add_picture(str(result.charts.price_chart), width=Inches(6.7))
    if result.charts.scenario_chart is not None:
        document.add_picture(str(result.charts.scenario_chart), width=Inches(6.4))

    # Forecast Scenarios
    document.add_section(WD_SECTION.NEW_PAGE)
    _add_heading(document, "Forecast Scenarios", level=1)
    for forecast in result.forecasts:
        document.add_paragraph(f"{forecast.name} ({forecast.confidence} confidence)")
        table = document.add_table(rows=1, cols=5)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        _apply_table_borders(table)
        headers = ["Scenario", "Price", "From Current", "From Entry", "Probability"]
        for idx, header in enumerate(headers):
            _set_cell_text(table.cell(0, idx), header, bold=True)
        for band in (forecast.bearish, forecast.base, forecast.bullish):
            row = table.add_row()
            _set_cell_text(row.cells[0], band.label)
            _set_cell_text(row.cells[1], f"{band.price:.2f}")
            _set_cell_text(row.cells[2], f"{band.move_from_current_pct:.2f}%")
            _set_cell_text(row.cells[3], f"{band.move_from_entry_pct:.2f}%")
            _set_cell_text(row.cells[4], f"{band.probability_pct:.2f}%")
        document.add_paragraph(forecast.narrative)
        _add_bullets(document, forecast.drivers)

    # Bullish / Bearish Factors
    _add_heading(document, "Bullish and Bearish Factors", level=1)
    document.add_paragraph("Bullish factors")
    _add_bullets(document, result.bullish_factors or ["None"])
    document.add_paragraph("Bearish factors")
    _add_bullets(document, result.bearish_factors or ["None"])

    # Disclaimer
    _add_heading(document, "Disclaimer", level=1)
    document.add_paragraph(
        "This report provides technical analysis for NEPSE securities only. It is not financial advice. "
        "Use it together with your own judgment, liquidity review, and risk management plan. "
        "Past performance and technical signals do not guarantee future results."
    )

    output = result.output_dir / "NEPSE_Technical_Analysis_Report.docx"
    document.save(str(output))
    return output
