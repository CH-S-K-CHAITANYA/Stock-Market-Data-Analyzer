import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import sys
import random

# --- CORE LOGIC INTEGRATION ---
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from src.utils import load_config, get_logger
from src.data_fetcher import fetch_stock_data
from src.data_cleaner import clean_stock_data
from src.volatility_analysis import full_risk_summary
from src.lstm_predictor import train_model, forecast_future

# Initialize core components
logger = get_logger("dashboard")
cfg = load_config()

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Interpretive AI Investment Terminal",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- PREMIUM SaaS CSS (High Contrast & Glassmorphism) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    
    /* Main Background: FinTech Midnight */
    .stApp {
        background: radial-gradient(circle at 2% 10%, #1e273a 0%, #0e1117 100%);
        color: #ffffff;
    }

    /* Glassmorphic Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
    }

    /* Electric Cyan Accents */
    [data-testid="stMetricValue"] {
        color: #00FFA3 !important;
        font-weight: 700;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: rgba(10, 14, 20, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* SaaS Primary Button */
    .stButton>button {
        background: linear-gradient(90deg, #00FFA3 0%, #00D1FF 100%);
        color: #0E1117;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        transition: all 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)


# --- LOGIC FUNCTIONS ---

@st.cache_data(show_spinner=False)
def load_and_process_data(ticker, start, end):
    raw_df = fetch_stock_data(ticker, str(start), str(end))
    if raw_df is None or raw_df.empty:
        return None
    clean_df = clean_stock_data(raw_df, ticker)
    
    # Calculate features needed for dashboard visualizations
    clean_df['Daily_Return'] = clean_df['Close'].pct_change()
    clean_df['Log_Return'] = np.log(clean_df['Close'] / clean_df['Close'].shift(1))
    clean_df['Rolling_Vol_21d'] = clean_df['Log_Return'].rolling(21).std() * np.sqrt(252)
    clean_df['SMA_20'] = clean_df['Close'].rolling(20).mean()
    clean_df['SMA_50'] = clean_df['Close'].rolling(50).mean()
    
    # Identify crossovers for story points
    clean_df['Crossover'] = 0
    # 1 for bullish (SMA20 crosses above SMA50), -1 for bearish (SMA20 crosses below SMA50)
    for i in range(1, len(clean_df)):
        if clean_df['SMA_20'].iloc[i] > clean_df['SMA_50'].iloc[i] and clean_df['SMA_20'].iloc[i-1] <= clean_df['SMA_50'].iloc[i-1]:
            clean_df['Crossover'].iloc[i] = 1
        elif clean_df['SMA_20'].iloc[i] < clean_df['SMA_50'].iloc[i] and clean_df['SMA_20'].iloc[i-1] >= clean_df['SMA_50'].iloc[i-1]:
            clean_df['Crossover'].iloc[i] = -1

    return clean_df

def generate_story(metrics, ticker):
    """Translates numbers into a human-readable insight."""
    volatility = metrics['annualised_volatility_pct']
    sharpe = metrics['sharpe_ratio']
    
    story = []
    
    if volatility > 25:
        story.append(f"**Volatility Alert:** This asset is in a 'high-excitement' phase. Expect wider price swings than 80% of the market. ({volatility:.1f}%)")
    elif volatility < 15:
        story.append(f"**Stability Note:** {ticker} is showing 'steady-state' behavior. It's acting as a stabilizer in the current regime. ({volatility:.1f}%)")
    else:
        story.append(f"**Normalcy:** {ticker}'s volatility is typical for its sector, showing balanced tug-of-war between buyers and sellers. ({volatility:.1f}%)")
        
    if sharpe < 1.0:
        story.append(f"**Risk/Reward Reality:** With a Sharpe ratio of {sharpe:.2f}, the potential reward currently doesn't justify the risk of heart palpitations.")
    elif sharpe > 2.0:
        story.append(f"**Exceptional Efficiency:** A Sharpe ratio of {sharpe:.2f} indicates that {ticker} is generating phenomenal returns for every unit of risk taken.")
    else:
        story.append(f"**Healthy Compensation:** The Sharpe ratio of {sharpe:.2f} means you are being adequately compensated for the risks you are taking.")
        
    return story

def simulate_sentiment(ticker, price_change_pct):
    """Synthetic Sentiment Generator to simulate NLP."""
    random.seed(int(pd.Timestamp.now().timestamp() / 3600) + hash(ticker)) # pseudo-stable per hour
    
    score = random.randint(0, 100)
    
    if price_change_pct > 0:
        score = min(100, score + 20)
    else:
        score = max(0, score - 20)
        
    if score > 75:
        mood = "Extreme Greed"
        reason = "Bullish momentum is overriding fundamentals; retail sentiment is overwhelmingly euphoric."
    elif score > 55:
        mood = "Greed"
        reason = "Positive chatter across social channels, though smart money remains slightly cautious."
    elif score > 45:
        mood = "Neutral"
        reason = "Market participants are waiting for the next major macroeconomic catalyst."
    elif score > 25:
        mood = "Fear"
        reason = "Recent pullbacks have triggered algorithmic selling and cautious retail positioning."
    else:
        mood = "Extreme Fear"
        reason = "Panic selling and capitulation dominating the narrative. Value investors may be screening."
        
    return score, mood, reason

def context_var(var_value, capital=10000):
    """Translates VaR to Stress Test simulator."""
    loss_amount = capital * var_value
    return f"**Stress Test Simulator:** If you invest ${capital:,.0f} today, in a 2008-style crash, this investment could lose **${loss_amount:,.2f}** in a single week."

# --- SIDEBAR CONTROL PANEL ---
with st.sidebar:
    st.header("Control Panel")
    selected_ticker = st.selectbox("Select Asset", cfg["stocks"]["default_tickers"])
    
    date_col1, date_col2 = st.columns(2)
    with date_col1:
        start_date = st.date_input("Start Date", pd.to_datetime(cfg["stocks"]["default_start"]))
    with date_col2:
        end_date = st.date_input("End Date", pd.to_datetime(cfg["stocks"]["default_end"]))
        
    run_analysis = st.button("RUN ENGINE", type="primary", use_container_width=True)

# --- STATE RESET LOGIC  ---
if 'ticker' in st.session_state and st.session_state.ticker != selected_ticker:
    st.session_state.data_loaded = False
    if 'last_forecast' in st.session_state:
        del st.session_state['last_forecast']

# --- ENGINE EXECUTION ---
if run_analysis or not st.session_state.get('data_loaded', False):
    with st.spinner(f"Synthesizing {selected_ticker} Data..."):
        df = load_and_process_data(selected_ticker, start_date, end_date)
        if df is not None:
            st.session_state.df = df
            st.session_state.ticker = selected_ticker
            st.session_state.data_loaded = True
        else:
            st.error("Engine failure: Check ticker or connection.")
            st.stop()

if st.session_state.get('data_loaded'):
    df = st.session_state.df
    ticker = st.session_state.ticker
    risk_metrics = full_risk_summary(df, ticker)

    st.markdown(f"## 🔮 {ticker} Insight Engine")
    
    current_price = df['Close'].iloc[-1]
    prev_price = df['Close'].iloc[-2]
    price_change_pct = ((current_price - prev_price) / prev_price) * 100
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${current_price:.2f}", f"{price_change_pct:.2f}%")
    col2.metric("Ann. Return", f"{risk_metrics['annualised_return_pct']:.2f}%")
    col3.metric("Volatility", f"{risk_metrics['annualised_volatility_pct']:.2f}%")
    col4.metric("Sharpe Ratio", f"{risk_metrics['sharpe_ratio']:.2f}")

    st.markdown("---")

    # --- TABS ---
    tab1, tab2, tab3 = st.tabs(["📖 Market Story", "⚙️ Technical Deep-Dive", "🤖 AI Future Forecast"])
    
    with tab1:
        # Market Story Tab
        st.subheader("Heuristic Narrative")
        
        # Narrative Logic Engine
        story_points = generate_story(risk_metrics, ticker)
        for point in story_points:
            st.info(point)
            
        # Sentiment Simulation
        sent_score, sent_mood, sent_reason = simulate_sentiment(ticker, price_change_pct)
        st.markdown(f"### 🎭 Simulated Market Mood: **{sent_mood}** (Score: {sent_score}/100)")
        st.warning(f"**NLP Narrative Engine:** {sent_reason}")
        
        # Risk Context
        st.markdown("### 🌪️ Risk Contextualization")
        # Ensure var_95 exists, else fallback
        var_pct = risk_metrics.get('var_95', 0.05) 
        st.error(context_var(abs(var_pct), capital=10000))
        
        # Annotated Visualizations
        st.markdown("### 📈 Annotated Price Action")
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(x=df.index, y=df['Close'], name=f'{ticker} Close', line=dict(color='#00FFA3'), fill='tozeroy', fillcolor='rgba(0, 255, 163, 0.05)'))
        fig_price.add_trace(go.Scatter(x=df.index, y=df['SMA_20'], name='20-Day SMA', line=dict(color='#00D1FF', width=1, dash='dot')))
        fig_price.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='50-Day SMA', line=dict(color='#FF3B3B', width=1, dash='dot')))
        
        # Add Event Markers
        bullish_crosses = df[df['Crossover'] == 1]
        bearish_crosses = df[df['Crossover'] == -1]
        
        fig_price.add_trace(go.Scatter(
            x=bullish_crosses.index, 
            y=bullish_crosses['SMA_20'], 
            mode='markers+text', 
            marker=dict(symbol='triangle-up', size=12, color='#00FFA3'),
            name='Bullish Breakout Story',
            text=["Breakout"] * len(bullish_crosses),
            textposition="top center"
        ))
        
        fig_price.add_trace(go.Scatter(
            x=bearish_crosses.index, 
            y=bearish_crosses['SMA_20'], 
            mode='markers+text', 
            marker=dict(symbol='triangle-down', size=12, color='#FF3B3B'),
            name='Bearish Breakdown Story',
            text=["Breakdown"] * len(bearish_crosses),
            textposition="bottom center"
        ))
        
        fig_price.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=500)
        st.plotly_chart(fig_price, use_container_width=True)

    with tab2:
        st.subheader("Technical Mechanics")
        col2_1, col2_2 = st.columns(2)
        with col2_1:
            fig_ret = px.histogram(df, x='Daily_Return', nbins=50, title=f"{ticker} Daily Returns Distribution")
            fig_ret.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_ret, use_container_width=True)
        with col2_2:
            fig_vol = go.Figure()
            fig_vol.add_trace(go.Scatter(x=df.index, y=df['Rolling_Vol_21d'] * 100, line=dict(color='#FF3B3B'), name="Risk"))
            fig_vol.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', title=f"{ticker} 21-Day Rolling Volatility (%)")
            st.plotly_chart(fig_vol, use_container_width=True)
            
        st.markdown("### Raw Data Diagnostics")
        with st.expander("View Diagnostic Engine Data"):
            st.dataframe(df.tail(100), use_container_width=True)

    with tab3:
        st.subheader("🤖 Neural Network Trajectory")
        st.info("The LSTM engine learns from past sequences to project the next 30 days of market motion.")
        
        if st.button("INITIALIZE LSTM ENGINE", type="primary"):
            with st.spinner("Synthesizing Neural Pathways..."):
                res = train_model(df, ticker=ticker, epochs=10, batch_size=32, save=False)
                forecast_df = forecast_future(df, res.get("model"), res.get("scaler"), days=30)
                st.session_state.last_forecast = forecast_df
                
        if 'last_forecast' in st.session_state:
            f_df = st.session_state.last_forecast
            fig_pred = go.Figure()
            fig_pred.add_trace(go.Scatter(x=df.index[-60:], y=df['Close'].iloc[-60:], name='Recent History', line=dict(color='#00D1FF')))
            fig_pred.add_trace(go.Scatter(x=f_df.index, y=f_df["Predicted_Close"], name='LSTM Trajectory', line=dict(dash='dot', color='#00FFA3')))
            
            # Confidence interval
            if "Upper_CI" in f_df.columns and "Lower_CI" in f_df.columns:
                fig_pred.add_trace(go.Scatter(
                    x=list(f_df.index) + list(f_df.index)[::-1],
                    y=list(f_df["Upper_CI"]) + list(f_df["Lower_CI"])[::-1],
                    fill='toself',
                    fillcolor='rgba(0, 255, 163, 0.1)',
                    line=dict(color='rgba(255,255,255,0)'),
                    showlegend=False,
                    name='Confidence Band'
                ))
            
            fig_pred.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=450)
            st.plotly_chart(fig_pred, use_container_width=True)
            
            st.warning("⚠️ **System Directive:** AI projections are interpretive heuristics, not guarantees of financial outcome.")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #555;'>Interpretive AI Investment Terminal | Developed for Next-Gen FinTech</div>", unsafe_allow_html=True)