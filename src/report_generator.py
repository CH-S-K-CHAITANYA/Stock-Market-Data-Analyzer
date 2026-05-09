# ============================================================
# src/report_generator.py — Automated Report Generation
# Stock Market Data Analyzer
# ============================================================
"""
Generates two types of reports automatically:
  1. CSV report — machine-readable summary for data pipelines
  2. PDF report — human-readable executive summary with charts

Both are saved to reports/ and are portfolio-ready for GitHub.
"""

import warnings
import textwrap
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

try:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import inch, cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.colors import HexColor, black, white
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                     Table, TableStyle, Image as RLImage,
                                     HRFlowable, PageBreak)
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

from utils import get_logger, load_config, PROJECT_ROOT, format_currency, format_pct

logger = get_logger("report_generator")
cfg    = load_config()

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# 1. CSV Report
# ─────────────────────────────────────────────────────────────
def generate_csv_report(
    risk_summaries: list,
    backtest_metrics: list = None,
    sentiment_summaries: list = None,
    filename: str = "analysis_report.csv",
) -> str:
    """
    Writes all analysis metrics into a structured CSV file.
    Each row = one ticker.
    """
    path = str(REPORTS_DIR / filename)
    rows = []

    for risk in risk_summaries:
        row = {**risk}

        if backtest_metrics:
            bt = next((b for b in backtest_metrics if b.get("ticker") == risk.get("ticker")), {})
            row.update({f"bt_{k}": v for k, v in bt.items() if k != "ticker"})

        if sentiment_summaries:
            sent = next((s for s in sentiment_summaries
                         if s.get("ticker") == risk.get("ticker")), {})
            row.update({f"sent_{k}": v for k, v in sent.items() if k != "ticker"})

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    logger.info("CSV report saved → %s  (%d rows)", path, len(df))
    return path


# ─────────────────────────────────────────────────────────────
# 2. PDF Report (ReportLab)
# ─────────────────────────────────────────────────────────────
def generate_pdf_report(
    tickers: list,
    risk_summaries: list,
    backtest_metrics: list = None,
    chart_paths: dict = None,     # { ticker: [path1, path2, ...] }
    filename: str = "analysis_report.pdf",
) -> str:
    """
    Generates a professional multi-page PDF report.
    Falls back to a simple text file if ReportLab is not installed.
    """
    path = str(REPORTS_DIR / filename)

    if not REPORTLAB_AVAILABLE:
        logger.warning("reportlab not installed — generating plain text report")
        return _generate_text_report(tickers, risk_summaries, backtest_metrics, filename)

    # ── Colour scheme ───────────────────────────────────────────
    NAVY   = HexColor("#1A3A5C")
    TEAL   = HexColor("#2E9B8F")
    LIGHT  = HexColor("#F4F6F8")
    BORDER = HexColor("#CBD5E0")
    RED    = HexColor("#C0392B")
    GREEN  = HexColor("#1E8449")

    styles = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"],
        fontSize=22, textColor=NAVY, spaceAfter=4, spaceBefore=0,
        alignment=TA_CENTER, fontName="Helvetica-Bold",
    )
    section_style = ParagraphStyle(
        "SectionHeader", parent=styles["Heading2"],
        fontSize=13, textColor=white, backColor=NAVY,
        spaceAfter=6, spaceBefore=12, leftIndent=6,
        rightIndent=6, fontName="Helvetica-Bold",
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=9, textColor=black, spaceAfter=4,
    )
    caption_style = ParagraphStyle(
        "Caption", parent=styles["Normal"],
        fontSize=7, textColor=HexColor("#5D6D7E"),
        alignment=TA_CENTER, spaceAfter=8,
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"],
        fontSize=7, textColor=RED, alignment=TA_CENTER,
    )

    doc  = SimpleDocTemplate(path, pagesize=A4,
                              leftMargin=1.5*cm, rightMargin=1.5*cm,
                              topMargin=2*cm, bottomMargin=2*cm)
    story = []
    now   = datetime.now().strftime("%B %d, %Y  %H:%M UTC")

    # ── Cover ─────────────────────────────────────────────────
    story.append(Spacer(1, 1*inch))
    story.append(Paragraph("Stock Market Data Analyzer", title_style))
    story.append(Paragraph("Quantitative Analysis Report", styles["Heading3"]))
    story.append(Spacer(1, 0.2*inch))
    story.append(HRFlowable(width="100%", thickness=1.5, color=TEAL))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph(f"Generated: {now}", body_style))
    story.append(Paragraph(f"Analysed Tickers: {', '.join(tickers)}", body_style))
    story.append(Spacer(1, 0.15*inch))
    story.append(Paragraph(
        "⚠  EDUCATIONAL PURPOSES ONLY — NOT FINANCIAL ADVICE. "
        "This report does not constitute investment recommendations. "
        "Do not make financial decisions based on this output.",
        disclaimer_style
    ))
    story.append(PageBreak())

    # ── Risk Summary Table ─────────────────────────────────────
    story.append(Paragraph("Risk & Return Summary", section_style))
    story.append(Spacer(1, 0.1*inch))

    headers = ["Ticker", "Annual Ret%", "Annual Vol%", "Sharpe", "VaR 95%", "Max DD%"]
    table_data = [headers]
    for r in risk_summaries:
        table_data.append([
            r.get("ticker", ""),
            f"{r.get('annualised_return_pct', 0):.1f}%",
            f"{r.get('annualised_volatility_pct', 0):.1f}%",
            f"{r.get('sharpe_ratio', 0):.2f}",
            f"{r.get('var_95_daily_pct', 0):.2f}%",
            f"{r.get('max_drawdown_pct', 0):.1f}%",
        ])

    col_widths = [60, 70, 70, 55, 65, 65]
    t = Table(table_data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  NAVY),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  white),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, 0),  9),
        ("FONTSIZE",      (0, 1), (-1, -1), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT, white]),
        ("GRID",          (0, 0), (-1, -1), 0.3, BORDER),
        ("ALIGN",         (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN",         (0, 0), (0,  -1), "LEFT"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
    ]))
    story.append(t)

    # ── Backtesting Summary Table ───────────────────────────────
    if backtest_metrics:
        story.append(Spacer(1, 0.2*inch))
        story.append(Paragraph("Backtesting — MA Crossover Strategy", section_style))
        story.append(Spacer(1, 0.1*inch))

        bt_headers = ["Ticker", "Strategy Ret%", "B&H Ret%", "Alpha%", "Trades", "Win Rate%", "Max DD%"]
        bt_data = [bt_headers]
        for bm in backtest_metrics:
            bt_data.append([
                bm.get("ticker", ""),
                f"{bm.get('total_return_pct', 0):+.1f}%",
                f"{bm.get('buy_hold_return_pct', 0):+.1f}%",
                f"{bm.get('alpha_vs_buyhold_pct', 0):+.1f}%",
                str(bm.get("total_trades", 0)),
                f"{bm.get('win_rate_pct', 0):.0f}%",
                f"{bm.get('max_drawdown_pct', 0):.1f}%",
            ])

        bt_table = Table(bt_data, colWidths=[55, 80, 70, 60, 50, 70, 65])
        bt_table.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  TEAL),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  white),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT, white]),
            ("GRID",          (0, 0), (-1, -1), 0.3, BORDER),
            ("ALIGN",         (1, 0), (-1, -1), "RIGHT"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ]))
        story.append(bt_table)

    # ── Charts ──────────────────────────────────────────────────
    if chart_paths:
        story.append(PageBreak())
        story.append(Paragraph("Analysis Charts", section_style))
        story.append(Spacer(1, 0.1*inch))

        for ticker in tickers:
            paths = chart_paths.get(ticker, [])
            for cp in paths:
                if Path(cp).exists():
                    try:
                        img = RLImage(cp, width=16*cm, height=8*cm)
                        story.append(img)
                        story.append(Paragraph(
                            Path(cp).stem.replace("_", " ").title() + f" — {ticker}",
                            caption_style
                        ))
                        story.append(Spacer(1, 0.15*inch))
                    except Exception as exc:
                        logger.warning("Could not embed image %s: %s", cp, exc)

    # ── Methodology ─────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Methodology & Definitions", section_style))
    story.append(Spacer(1, 0.1*inch))

    methodology = [
        ("Annualised Return",    "Compound daily return scaled to a 252 trading-day year."),
        ("Annualised Volatility","Standard deviation of daily log returns × √252."),
        ("Sharpe Ratio",         "Excess return over 5% risk-free rate divided by volatility. >1 = good."),
        ("VaR (95%, 1-day)",     "Maximum expected daily loss on 95% of trading days (historical method)."),
        ("Maximum Drawdown",     "Largest peak-to-trough price decline over the analysis period."),
        ("LSTM Prediction",      "Long Short-Term Memory neural network trained on 60-day price sequences."),
        ("MA Crossover",         "BUY when 20-day MA > 50-day MA; SELL when 20-day MA < 50-day MA."),
        ("Sentiment Score",      "VADER compound score: +1 = most positive, -1 = most negative."),
        ("Beta",                 "Sensitivity to S&P 500 (SPY). >1 = more volatile than market."),
    ]
    for term, definition in methodology:
        story.append(Paragraph(f"<b>{term}</b>: {definition}", body_style))
        story.append(Spacer(1, 0.04*inch))

    # ── Footer disclaimer ────────────────────────────────────────
    story.append(Spacer(1, 0.4*inch))
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER))
    story.append(Spacer(1, 0.05*inch))
    story.append(Paragraph(
        "This report is produced for educational purposes only and does not constitute "
        "financial advice.  Past performance is not indicative of future results.  "
        "Do not use this output to make investment decisions.",
        disclaimer_style
    ))

    doc.build(story)
    logger.info("PDF report saved → %s", path)
    return path


# ─────────────────────────────────────────────────────────────
# 3. Plain Text Fallback Report
# ─────────────────────────────────────────────────────────────
def _generate_text_report(tickers, risk_summaries, backtest_metrics, filename) -> str:
    """Simple .txt report when ReportLab is not installed."""
    txt_path = str(REPORTS_DIR / filename.replace(".pdf", ".txt"))
    lines = [
        "=" * 65,
        "  STOCK MARKET DATA ANALYZER — ANALYSIS REPORT",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "=" * 65,
        "",
        f"  Analysed Tickers: {', '.join(tickers)}",
        "",
        "  ⚠ EDUCATIONAL ONLY — NOT FINANCIAL ADVICE",
        "",
        "─" * 65,
        "  RISK & RETURN SUMMARY",
        "─" * 65,
    ]
    for r in risk_summaries:
        lines += [
            f"  {r.get('ticker')}",
            f"    Annualised Return : {r.get('annualised_return_pct', 0):.2f}%",
            f"    Annualised Vol    : {r.get('annualised_volatility_pct', 0):.2f}%",
            f"    Sharpe Ratio      : {r.get('sharpe_ratio', 0):.4f}",
            f"    VaR (95%, 1-day)  : {r.get('var_95_daily_pct', 0):.2f}%",
            f"    Max Drawdown      : {r.get('max_drawdown_pct', 0):.2f}%",
            "",
        ]

    if backtest_metrics:
        lines += ["─" * 65, "  BACKTESTING SUMMARY", "─" * 65]
        for bm in backtest_metrics:
            lines += [
                f"  {bm.get('ticker')}",
                f"    Strategy Return : {bm.get('total_return_pct', 0):+.2f}%",
                f"    Buy & Hold Ret  : {bm.get('buy_hold_return_pct', 0):+.2f}%",
                f"    Alpha           : {bm.get('alpha_vs_buyhold_pct', 0):+.2f}%",
                f"    Total Trades    : {bm.get('total_trades', 0)}",
                f"    Win Rate        : {bm.get('win_rate_pct', 0):.1f}%",
                "",
            ]

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
    logger.info("Text report saved → %s", txt_path)
    return txt_path


# ─────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from data_fetcher     import fetch_stock_data
    from data_cleaner      import clean_stock_data
    from volatility_analysis import full_risk_summary
    from backtesting_engine  import run_backtest

    tickers = ["AAPL", "MSFT"]
    stocks  = {t: clean_stock_data(fetch_stock_data(t, "2022-01-01", "2024-01-01"), t)
               for t in tickers}

    risk_sums = [full_risk_summary(df, t) for t, df in stocks.items()]
    bt_list   = [run_backtest(df, t)["metrics"] | {"ticker": t}
                 for t, df in stocks.items()]

    csv_path = generate_csv_report(risk_sums, bt_list)
    pdf_path = generate_pdf_report(tickers, risk_sums, bt_list)

    print(f"CSV → {csv_path}")
    print(f"PDF → {pdf_path}")
