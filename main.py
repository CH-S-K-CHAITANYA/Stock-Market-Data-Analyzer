import os
import sys
import subprocess
import argparse
from pathlib import Path

# Ensure src is in the python path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from src.utils import print_banner, print_section, load_config, get_logger 
from src.etl_pipeline import run_pipeline
from src.volatility_analysis import full_risk_summary
from src.backtesting_engine import run_backtest
from src.report_generator import generate_csv_report, generate_pdf_report

logger = get_logger("main")
cfg = load_config()

def run_analysis():
    print_banner("Stock Market Data Analyzer", 60)
    
    # 1. Run ETL Pipeline
    print_section("1. Running ETL Pipeline")
    tickers = cfg["stocks"]["default_tickers"]
    start_date = cfg["stocks"]["default_start"]
    end_date = cfg["stocks"]["default_end"]
    
    results = run_pipeline(tickers=tickers, start=start_date, end=end_date)
    
    if not results:
        logger.error("ETL Pipeline failed to process any tickers. Exiting.")
        return
        
    risk_summaries = []
    backtest_metrics = []
    
    # 2. Risk & Return Analysis
    print_section("2. Performing Risk & Return Analysis")
    for ticker, data in results.items():
        df = data["prices"]
        risk = full_risk_summary(df, ticker)
        risk_summaries.append(risk)
        logger.info(f"[{ticker}] Analyzed risk. Annual Return: {risk.get('annualised_return_pct', 0):.2f}%")
        
    # 3. Backtesting
    print_section("3. Running Backtesting Strategy")
    for ticker, data in results.items():
        df = data["prices"]
        bt_results = run_backtest(df, ticker)
        metrics = bt_results["metrics"]
        metrics["ticker"] = ticker
        backtest_metrics.append(metrics)
        logger.info(f"[{ticker}] Backtest Complete. Strategy Return: {metrics.get('total_return_pct', 0):.2f}%")
        
    # 4. Report Generation
    print_section("4. Generating Final Reports")
    csv_path = generate_csv_report(risk_summaries, backtest_metrics)
    pdf_path = generate_pdf_report(tickers, risk_summaries, backtest_metrics)
    
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE!")
    print(f"CSV Report: {csv_path}")
    print(f"PDF Report: {pdf_path}")
    print("=" * 60 + "\n")

def run_dashboard():
    dashboard_path = PROJECT_ROOT / "dashboards" / "dashboard.py"
    if not dashboard_path.exists():
        logger.error(f"Dashboard file not found at {dashboard_path}")
        return
        
    print_banner("Starting Streamlit Dashboard")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])
    except KeyboardInterrupt:
        print("\nDashboard stopped by user.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Market Data Analyzer")
    parser.add_argument("--dashboard", action="store_true", help="Launch the Streamlit dashboard")
    args = parser.parse_args()
    
    if args.dashboard:
        run_dashboard()
    else:
        run_analysis()
        print("Tip: Run with --dashboard to view the interactive UI.")
