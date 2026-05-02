from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
from datetime import date, timedelta
from typing import Optional
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FAT SATS ₿",
    page_icon="₿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Space Grotesk', sans-serif !important;
}
.stApp {
    background: linear-gradient(135deg, #07000f 0%, #0a0018 60%, #010d1a 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c001e 0%, #080014 100%) !important;
    border-right: 1px solid #2d0055 !important;
}
[data-testid="stSidebar"] * { color: #b0aac8 !important; }
[data-testid="stSidebar"] .stMarkdown h3 { color: #00ffff !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #0c001e;
    border-radius: 12px;
    padding: 4px;
    border: 1px solid #2d0055;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    color: #8888aa;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    border-radius: 8px;
    padding: 8px 18px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #5500cc, #0077dd) !important;
    color: #fff !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #5500cc 0%, #0077dd 100%);
    color: #fff !important;
    border: none !important;
    border-radius: 8px;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    transition: all .25s ease;
    box-shadow: 0 0 18px rgba(85,0,204,.35);
}
.stButton > button:hover {
    box-shadow: 0 0 28px rgba(0,255,255,.4);
    transform: translateY(-1px);
}

/* Download button */
[data-testid="stDownloadButton"] button {
    background: linear-gradient(135deg, #003322, #001133) !important;
    border: 1px solid #00aa44 !important;
    color: #00ffff !important;
}

/* Number inputs */
input[type="number"] {
    background: #0c001e !important;
    color: #00ffff !important;
    border: 1px solid #4400aa !important;
    border-radius: 8px !important;
}

/* Select boxes */
[data-baseweb="select"] {
    background: #0c001e !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1a0035, #0d1a35);
    border: 1px solid #4400aa;
    border-radius: 12px;
    padding: 16px !important;
    box-shadow: 0 0 20px rgba(68,0,170,.25);
}
[data-testid="stMetricValue"] { color: #00ffff !important; font-size: 26px !important; }
[data-testid="stMetricLabel"] { color: #8888aa !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: 1px; }
[data-testid="stMetricDelta"] { font-size: 13px !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid #2d0055; border-radius: 8px; }

/* Expander */
details summary { color: #aaaacc !important; }

/* Misc */
hr { border-color: #2d0055 !important; }
</style>
""", unsafe_allow_html=True)

# ── Colour / layout constants ─────────────────────────────────────────────────
C = {
    "bull": "#00ff88", "base": "#00ccff", "bear": "#ff4455",
    "bottom": "#ff00ff", "btc": "#f7931a", "invest": "#aa44ff",
    "bg": "#07000f", "surface": "#0d0022", "grid": "#18003a",
    "text": "#aaaacc", "accent": "#00ffff",
}

_LAYOUT = dict(
    paper_bgcolor=C["bg"], plot_bgcolor=C["surface"],
    font=dict(family="Space Grotesk, sans-serif", color=C["text"]),
    xaxis=dict(gridcolor=C["grid"], linecolor="#2d0055", zeroline=False, showgrid=True),
    yaxis=dict(gridcolor=C["grid"], linecolor="#2d0055", zeroline=False, showgrid=True),
    legend=dict(bgcolor="rgba(7,0,15,.85)", bordercolor="#2d0055", borderwidth=1),
    margin=dict(l=60, r=24, t=52, b=56),
    hovermode="x unified",
)

# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data(ttl=60)
def fetch_live_price() -> tuple[float | None, str]:
    for url, parser in [
        ("https://api.coingecko.com/api/v3/simple/price?ids=bitcoin&vs_currencies=usd",
         lambda r: r["bitcoin"]["usd"]),
        ("https://api.coinbase.com/v2/prices/BTC-USD/spot",
         lambda r: float(r["data"]["amount"])),
    ]:
        try:
            r = requests.get(url, timeout=6)
            r.raise_for_status()
            return parser(r.json()), "live"
        except Exception:
            continue
    return None, "error"


def _sdate(d) -> date:
    return d if isinstance(d, date) else d.date()


def _t(d: date, start: date, end: date) -> float:
    span = max((end - start).days, 1)
    return max(0.0, min(1.0, (d - start).days / span))


def _smooth(alpha: float) -> float:
    return alpha * alpha * (3 - 2 * alpha)


# ── Price path engine ─────────────────────────────────────────────────────────

def build_price_df(
    start_price: float, start: date, end: date,
    bottom_date: date, bottom_price: float,
    bull_price: float, base_price: float, bear_price: float,
    freq: str,
) -> pd.DataFrame:
    dates = pd.date_range(start=start, end=end, freq=freq)
    if len(dates) < 2:
        return pd.DataFrame()

    rng = np.random.default_rng(42)
    bt = _t(_sdate(bottom_date), start, end)

    def path(target: float) -> np.ndarray:
        out = np.empty(len(dates))
        noise_scale = start_price * 0.018
        for i, d in enumerate(dates):
            t = _t(d.date(), start, end)
            if t <= bt:
                a = _smooth(t / bt) if bt > 0 else 1.0
                out[i] = start_price + (bottom_price - start_price) * a
            else:
                b = _smooth((t - bt) / (1 - bt)) if bt < 1 else 1.0
                out[i] = bottom_price + (target - bottom_price) * b
            # noise dampened near bottom
            dampen = min(abs(t - bt) * 8, 1.0)
            out[i] += rng.normal(0, noise_scale * dampen)
        return np.maximum(out, bottom_price * 0.3)

    df = pd.DataFrame({
        "date": dates,
        "price_bull": path(bull_price),
        "price_base": path(base_price),
        "price_bear": path(bear_price),
    })
    df["bottom_date"] = bottom_date
    df["bottom_price"] = bottom_price
    return df


# ── DCA weight engine ─────────────────────────────────────────────────────────

def dca_weights(
    n: int, strategy: str, bottom_idx: int,
    prices: np.ndarray, vibe: float, custom: list | None,
) -> np.ndarray:
    if strategy == "Linear / Uniform":
        w = np.ones(n)

    elif strategy == "Inverse to Price":
        inv = 1.0 / np.maximum(prices, 1.0)
        w = inv  # normalised below

    elif strategy == "Front-loaded":
        w = np.exp(-np.linspace(0, 3, n))

    elif strategy == "Back-loaded":
        c = max(bottom_idx, 1)
        sigma = max(n * 0.14, 2)
        x = np.arange(n)
        w = np.exp(-((x - c) ** 2) / (2 * sigma ** 2))
        w = np.maximum(w, 0.04)

    elif strategy == "Vibe Curve":
        c = max(bottom_idx, 1)
        intensity = vibe / 100.0
        sigma = max(n * (0.42 - 0.32 * intensity), 1.5)
        x = np.arange(n)
        bell = np.exp(-((x - c) ** 2) / (2 * sigma ** 2))
        w = (1 - intensity) * np.ones(n) + intensity * bell * n
        w = np.maximum(w, 0.01)

    elif strategy == "Custom Weights":
        if custom and len(custom) > 0:
            arr = np.maximum(np.array(custom, dtype=float), 0)
            xi = np.linspace(0, 1, len(arr))
            xo = np.linspace(0, 1, n)
            w = np.interp(xo, xi, arr)
            w = np.maximum(w, 0)
        else:
            w = np.ones(n)
    else:
        w = np.ones(n)

    total = w.sum()
    return w / total if total > 0 else np.ones(n) / n


# ── Simulation ────────────────────────────────────────────────────────────────

def simulate(
    price_df: pd.DataFrame, capital: float, strategy: str,
    vibe: float, custom: list | None, scenario: str = "base",
) -> pd.DataFrame:
    col = f"price_{scenario}"
    if col not in price_df.columns:
        col = "price_base"
    prices = price_df[col].values
    n = len(prices)

    bottom_date = _sdate(price_df["bottom_date"].iloc[0])
    bottom_idx = 0
    for i, d in enumerate(price_df["date"]):
        if d.date() <= bottom_date:
            bottom_idx = i

    w = dca_weights(n, strategy, bottom_idx, prices, vibe, custom)
    dollars = w * capital
    btc_per = dollars / np.maximum(prices, 1.0)
    cum_btc = np.cumsum(btc_per)
    cum_usd = np.cumsum(dollars)
    basis = cum_usd / np.maximum(cum_btc, 1e-12)

    return pd.DataFrame({
        "date": price_df["date"].values,
        "price": prices,
        "dollars_invested": dollars,
        "btc_acquired": btc_per,
        "cumulative_btc": cum_btc,
        "cumulative_usd": cum_usd,
        "avg_cost_basis": basis,
        "portfolio_value": cum_btc * prices,
    })


# ── Charts ────────────────────────────────────────────────────────────────────

def fig_price_path(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    bottom_date = df["bottom_date"].iloc[0]
    bottom_price = float(df["bottom_price"].iloc[0])

    for scenario, color, dash, width in [
        ("bear", C["bear"], "dot", 1.5),
        ("bull", C["bull"], "dot", 1.5),
        ("base", C["base"], "solid", 2.5),
    ]:
        col = f"price_{scenario}"
        fill = "tozeroy" if scenario == "base" else None
        fillcolor = "rgba(0,204,255,0.04)" if scenario == "base" else None
        fig.add_trace(go.Scatter(
            x=df["date"], y=df[col],
            name=f"{scenario.capitalize()} Path",
            line=dict(color=color, width=width, dash=dash),
            fill=fill, fillcolor=fillcolor,
        ))

    # bottom marker
    bd_rows = df[df["date"].dt.date <= bottom_date]
    if not bd_rows.empty:
        bd = bd_rows["date"].iloc[-1]
        fig.add_trace(go.Scatter(
            x=[bd], y=[bottom_price],
            name="Bear Bottom",
            mode="markers+text",
            marker=dict(color=C["bottom"], size=14, symbol="diamond",
                        line=dict(color="white", width=2)),
            text=[f"  ₿ ${bottom_price:,.0f}"],
            textfont=dict(color=C["bottom"], size=11),
            textposition="middle right",
        ))
        fig.add_vline(x=bd, line=dict(color=C["bottom"], width=1, dash="dash"))

    layout = dict(**_LAYOUT)
    layout.update(title=dict(text="₿  Simulated BTC Price Path",
                             font=dict(size=17, color=C["accent"])),
                  yaxis_title="USD", xaxis_title="Date")
    fig.update_layout(**layout)
    return fig


def fig_schedule(sim: pd.DataFrame, freq_label: str) -> go.Figure:
    fig = go.Figure()
    y = sim["dollars_invested"].values
    fig.add_trace(go.Bar(
        x=sim["date"], y=y,
        name=f"$ / {freq_label}",
        marker=dict(
            color=y,
            colorscale=[[0, "#1a0035"], [0.45, "#5500cc"], [1, "#00ffff"]],
            line=dict(color="rgba(0,255,255,.15)", width=.5),
        ),
    ))
    avg = y.mean()
    fig.add_hline(y=avg, line=dict(color=C["bottom"], width=1.5, dash="dash"),
                  annotation_text=f"avg ${avg:,.0f}",
                  annotation_font_color=C["bottom"])
    layout = dict(**_LAYOUT)
    layout.update(title=dict(text="Investment Schedule — $ per Period",
                             font=dict(size=17, color=C["accent"])),
                  yaxis_title="USD", xaxis_title="Date", bargap=0.12)
    fig.update_layout(**layout)
    return fig


def fig_btc_accum(sim: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sim["date"], y=sim["btc_acquired"],
        name="BTC / Period",
        marker=dict(color="rgba(247,147,26,.35)"),
        yaxis="y2",
    ))
    fig.add_trace(go.Scatter(
        x=sim["date"], y=sim["cumulative_btc"],
        name="Cumulative BTC",
        line=dict(color=C["btc"], width=2.8),
        fill="tozeroy", fillcolor="rgba(247,147,26,.08)",
    ))
    layout = dict(**_LAYOUT)
    layout.update(
        title=dict(text="₿  BTC Accumulation Over Time",
                   font=dict(size=17, color=C["accent"])),
        yaxis_title="Cumulative BTC", xaxis_title="Date",
        yaxis2=dict(title="BTC / Period", overlaying="y", side="right",
                    gridcolor=C["grid"], showgrid=False),
    )
    fig.update_layout(**layout)
    return fig


def fig_portfolio(sims: dict, total_invested: float) -> go.Figure:
    fig = go.Figure()
    styles = {"bull": ("solid", 2), "base": ("solid", 2.8), "bear": ("dot", 1.8)}
    fills = {"base": ("tozeroy", "rgba(0,204,255,.04)")}
    for sc, df in sims.items():
        if df is None or df.empty:
            continue
        dash, width = styles[sc]
        fill, fillcolor = fills.get(sc, (None, None))
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["portfolio_value"],
            name=f"{sc.capitalize()}",
            line=dict(color=C[sc], width=width, dash=dash),
            fill=fill, fillcolor=fillcolor,
        ))
    if "base" in sims and sims["base"] is not None:
        fig.add_trace(go.Scatter(
            x=sims["base"]["date"], y=sims["base"]["cumulative_usd"],
            name="Total Invested",
            line=dict(color="#666688", width=1.6, dash="dash"),
        ))
    layout = dict(**_LAYOUT)
    layout.update(title=dict(text="Portfolio Value Projection — All Scenarios",
                             font=dict(size=17, color=C["accent"])),
                  yaxis_title="Portfolio Value (USD)", xaxis_title="Date")
    fig.update_layout(**layout)
    return fig


def fig_to_html_download(fig: go.Figure, filename: str):
    buf = io.StringIO()
    fig.write_html(buf, include_plotlyjs="cdn")
    st.download_button(
        f"⬇ Download Chart (HTML)",
        data=buf.getvalue(),
        file_name=filename,
        mime="text/html",
    )


# ── App ───────────────────────────────────────────────────────────────────────

def main():
    # ─ Header ─
    st.markdown("""
    <div style="text-align:center;padding:10px 0 6px">
      <span style="font-size:54px;font-weight:700;background:linear-gradient(135deg,#00ffff,#aa00ff,#0077ff);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent">₿ FAT SATS</span>
      <p style="color:#7766aa;font-size:16px;margin-top:2px">
        Stack sats intelligently. DCA like a pro. Never panic. Always accumulate.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ─ Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### ⚡ Configuration")
        st.markdown("---")

        # Live price
        st.markdown("**₿ Bitcoin Price**")
        if "btc_price" not in st.session_state:
            st.session_state.btc_price = 95_000.0
            st.session_state.price_src = "manual"

        c1, c2 = st.columns([3, 2])
        with c2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("📡 Live", help="Fetch live price from CoinGecko / Coinbase"):
                price, src = fetch_live_price()
                if price:
                    st.session_state.btc_price = price
                    st.session_state.price_src = "live"
                    st.success(f"${price:,.0f}")
                else:
                    st.error("Unavailable")
        with c1:
            current_price = st.number_input(
                "Current Price (USD)", min_value=1_000.0, max_value=10_000_000.0,
                value=float(st.session_state.btc_price), step=500.0, format="%.0f",
                help="Current BTC/USD price.",
            )
            st.session_state.btc_price = current_price

        if st.session_state.price_src == "live":
            st.caption("✅ Live price active")

        st.markdown("---")

        # Capital
        st.markdown("**💰 Capital**")
        capital_mode = st.radio("Mode", ["Total Budget", "Periodic Budget"], horizontal=True)

        if capital_mode == "Total Budget":
            total_capital_input = st.number_input(
                "Total Capital (USD)", min_value=100.0, max_value=1e8,
                value=10_000.0, step=500.0, format="%.0f",
                help="Total amount you'll invest across all periods.",
            )
            periodic_input = None
        else:
            periodic_input = st.number_input(
                "Per-Period Amount (USD)", min_value=10.0, max_value=1e6,
                value=500.0, step=50.0, format="%.0f",
                help="Amount invested each period.",
            )
            total_capital_input = None

        st.markdown("---")

        # Timeline
        st.markdown("**📅 Timeline**")
        freq = st.selectbox("DCA Frequency", ["Weekly", "Bi-Weekly", "Monthly"],
                            help="How often you buy.")
        freq_map = {"Weekly": "W", "Bi-Weekly": "2W", "Monthly": "MS"}
        freq_label = {"Weekly": "Week", "Bi-Weekly": "2 Weeks", "Monthly": "Month"}[freq]

        today = date.today()
        start_date = st.date_input("Start Date", value=today)
        end_date   = st.date_input("End Date",   value=today + timedelta(days=730))

        if end_date <= start_date:
            st.error("End date must be after start date.")
            st.stop()

        st.markdown("---")

        # Bear market
        st.markdown("**🐻 Bear Market**")
        bear_date = st.date_input(
            "Expected Bottom Date",
            value=start_date + timedelta(days=int((end_date - start_date).days * 0.4)),
            help="When do you expect the cycle bottom?",
        )
        bear_price = st.number_input(
            "Expected Bottom Price (USD)", min_value=1_000.0,
            max_value=float(current_price) * 1.1,
            value=float(max(current_price * 0.45, 10_000)),
            step=1_000.0, format="%.0f",
            help="BTC price at the bottom. Defaults to ~55% drawdown.",
        )

        st.markdown("---")

        # Scenarios
        st.markdown("**🎯 Price Targets**")
        sc1t, sc2t, sc3t = st.tabs(["🚀", "📊", "📉"])
        with sc1t:
            bull_target = st.number_input("Bull Price ($)", min_value=1_000.0,
                max_value=1e7, value=500_000.0, step=10_000.0, format="%.0f")
            bull_end = st.date_input("Bull Date", value=end_date, key="bd1")
        with sc2t:
            base_target = st.number_input("Base Price ($)", min_value=1_000.0,
                max_value=1e7, value=200_000.0, step=5_000.0, format="%.0f")
            base_end = st.date_input("Base Date", value=end_date, key="bd2")
        with sc3t:
            bear_target = st.number_input("Bear Price ($)", min_value=1_000.0,
                max_value=1e7, value=80_000.0, step=5_000.0, format="%.0f")
            bear_end = st.date_input("Bear Date", value=end_date, key="bd3")

        st.markdown("---")

        # Strategy
        st.markdown("**⚡ DCA Strategy**")
        strategy = st.radio("Strategy", [
            "Linear / Uniform",
            "Inverse to Price",
            "Front-loaded",
            "Back-loaded",
            "Vibe Curve",
            "Custom Weights",
        ])

        vibe = 50.0
        custom_w = None

        if strategy == "Vibe Curve":
            vibe = float(st.slider("Vibe Intensity 🌊", 0, 100, 70,
                help="0 = Uniform  |  100 = Max concentration at bear bottom"))
            labels = {0: "😴 Chill", 30: "😤 Focused", 60: "🔥 Aggressive", 90: "💥 YOLO Bottom"}
            lbl = labels[min(labels, key=lambda x: abs(x - vibe))]
            st.markdown(f"<span style='color:#00ffff;font-weight:600;font-size:15px'>{lbl}</span>",
                        unsafe_allow_html=True)

        elif strategy == "Custom Weights":
            st.caption("Set quarterly allocation % (interpolated across periods)")
            cols = st.columns(4)
            custom_w = []
            defaults = [8, 10, 14, 18, 20, 15, 10, 5]
            for i in range(8):
                with cols[i % 4]:
                    custom_w.append(st.number_input(f"Q{i+1}", 0, 100,
                                    defaults[i], key=f"cw{i}"))

        st.markdown("---")
        st.markdown("<center style='color:#33224d;font-size:12px'>FAT SATS · Stack responsibly</center>",
                    unsafe_allow_html=True)

    # ─ Build price path ────────────────────────────────────────────────────────
    price_df = build_price_df(
        current_price, start_date, end_date,
        bear_date, bear_price,
        bull_target, base_target, bear_target,
        freq_map[freq],
    )

    if price_df.empty:
        st.error("Could not generate price path — check your date inputs.")
        st.stop()

    n_periods = len(price_df)

    # Resolve total capital
    if capital_mode == "Periodic Budget":
        total_capital = periodic_input * n_periods
    else:
        total_capital = total_capital_input

    # ─ Run simulations ─────────────────────────────────────────────────────────
    sim_base = simulate(price_df, total_capital, strategy, vibe, custom_w, "base")
    sim_bull = simulate(price_df, total_capital, strategy, vibe, custom_w, "bull")
    sim_bear = simulate(price_df, total_capital, strategy, vibe, custom_w, "bear")

    # ─ Key metrics ─────────────────────────────────────────────────────────────
    total_invested = float(sim_base["cumulative_usd"].iloc[-1])
    total_btc      = float(sim_base["cumulative_btc"].iloc[-1])
    avg_basis      = float(sim_base["avg_cost_basis"].iloc[-1])
    sats           = int(total_btc * 1e8)

    base_val  = total_btc * base_target
    bull_val  = total_btc * bull_target
    bear_val  = total_btc * bear_target

    base_roi  = (base_val / max(total_invested, 1) - 1) * 100
    bull_roi  = (bull_val / max(total_invested, 1) - 1) * 100
    bear_roi  = (bear_val / max(total_invested, 1) - 1) * 100

    breakeven = total_invested / max(total_btc, 1e-12)

    # ─ Tabs ────────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "⚡ Strategy Builder",
        "📈 Simulation",
        "🎯 Scenarios",
        "📖 How It Works",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — Strategy Builder
    # ══════════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("### ⚡ Strategy at a Glance")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Capital",      f"${total_invested:,.0f}")
        m2.metric("BTC Accumulated",    f"{total_btc:.5f} ₿")
        m3.metric("Satoshis Stacked",   f"{sats:,}")
        m4.metric("Avg Cost Basis",     f"${avg_basis:,.0f}")
        m5.metric("Periods",            f"{n_periods} {freq_label}s")

        st.markdown("<br>", unsafe_allow_html=True)
        cl, cr = st.columns([3, 2])

        with cl:
            st.plotly_chart(fig_schedule(sim_base, freq_label), use_container_width=True)
            fig_to_html_download(fig_schedule(sim_base, freq_label), "fat_sats_schedule.html")

        with cr:
            invest_vals = sim_base["dollars_invested"]

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#1a0035,#0d1a35);border:1px solid #4400aa;
                border-radius:12px;padding:18px;box-shadow:0 0 20px rgba(68,0,170,.25)">
              <h4 style="color:#00ffff;margin:0 0 10px">📋 Strategy Summary</h4>
              <table style="width:100%;color:#b0aac8;font-size:14px;border-collapse:collapse">
                <tr><td style="padding:4px 0">Strategy</td><td style="color:#fff;text-align:right"><b>{strategy}</b></td></tr>
                <tr><td>Frequency</td><td style="color:#fff;text-align:right"><b>{freq}</b></td></tr>
                <tr><td>Periods</td><td style="color:#fff;text-align:right"><b>{n_periods}</b></td></tr>
                <tr><td>Avg / Period</td><td style="color:#00ffff;text-align:right"><b>${total_invested/n_periods:,.0f}</b></td></tr>
                <tr><td>Bear Bottom</td><td style="color:#ff00ff;text-align:right"><b>{bear_date.strftime('%b %Y')} @ ${bear_price:,.0f}</b></td></tr>
                <tr><td>Price Discount</td><td style="color:#ff4455;text-align:right"><b>-{(1-bear_price/current_price)*100:.1f}%</b></td></tr>
                <tr><td>Max Period</td><td style="color:#fff;text-align:right"><b>${invest_vals.max():,.0f}</b></td></tr>
                <tr><td>Min Period</td><td style="color:#fff;text-align:right"><b>${invest_vals.min():,.0f}</b></td></tr>
                <tr><td>Skewness</td><td style="color:#fff;text-align:right"><b>{invest_vals.skew():.2f}</b></td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Breakeven callout
            be_pct = (breakeven / current_price - 1) * 100
            be_color = "#ff4455" if be_pct > 0 else "#00ff88"
            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#0d1a35,#1a0035);border-left:3px solid #00ffff;
                border-radius:0 8px 8px 0;padding:14px 18px;margin-top:8px">
              <span style="color:#8888aa;font-size:12px;text-transform:uppercase;letter-spacing:1px">Breakeven Price</span><br>
              <span style="color:#00ffff;font-size:26px;font-weight:700">${breakeven:,.0f}</span>
              <span style="color:{be_color};font-size:14px;margin-left:10px">{be_pct:+.1f}% vs today</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            csv_bytes = sim_base.to_csv(index=False).encode()
            st.download_button("⬇ Schedule CSV", csv_bytes,
                               "fat_sats_schedule.csv", "text/csv")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — Simulation
    # ══════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("### 📈 Price Path & Accumulation")

        cl, cr = st.columns(2)
        with cl:
            st.plotly_chart(fig_price_path(price_df), use_container_width=True)
            fig_to_html_download(fig_price_path(price_df), "fat_sats_price_path.html")
        with cr:
            st.plotly_chart(fig_btc_accum(sim_base), use_container_width=True)
            fig_to_html_download(fig_btc_accum(sim_base), "fat_sats_btc_accum.html")

        st.markdown("#### 📊 Period-by-Period Data")
        disp = sim_base.copy()
        disp["date"] = disp["date"].dt.strftime("%Y-%m-%d")
        disp = disp.rename(columns={
            "date": "Date", "price": "BTC Price", "dollars_invested": "$ Invested",
            "btc_acquired": "BTC Acquired", "cumulative_btc": "Cumul. BTC",
            "cumulative_usd": "Cumul. $", "avg_cost_basis": "Avg Basis",
            "portfolio_value": "Portfolio Value",
        })
        for col in ["BTC Price", "$ Invested", "Cumul. $", "Avg Basis", "Portfolio Value"]:
            disp[col] = disp[col].map(lambda x: f"${x:,.2f}")
        for col in ["BTC Acquired", "Cumul. BTC"]:
            disp[col] = disp[col].map(lambda x: f"{x:.7f}")

        st.dataframe(disp[["Date","BTC Price","$ Invested","BTC Acquired",
                            "Cumul. BTC","Cumul. $","Avg Basis","Portfolio Value"]],
                     use_container_width=True, height=320, hide_index=True)

        st.download_button("⬇ Full Simulation CSV",
                           sim_base.to_csv(index=False).encode(),
                           "fat_sats_simulation.csv", "text/csv")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — Scenarios
    # ══════════════════════════════════════════════════════════════════════════
    with tab3:
        st.markdown("### 🎯 Scenario Analysis")
        st.plotly_chart(
            fig_portfolio({"bull": sim_bull, "base": sim_base, "bear": sim_bear}, total_invested),
            use_container_width=True,
        )
        fig_to_html_download(
            fig_portfolio({"bull": sim_bull, "base": sim_base, "bear": sim_bear}, total_invested),
            "fat_sats_projection.html",
        )

        st.markdown("#### Projected Outcomes")
        sc1, sc2, sc3 = st.columns(3)

        def card(col, title, color, border, target_price, end_d, val, roi, mult, glyph):
            delta_color = "#ff4455" if roi < 0 else color
            col.markdown(f"""
            <div style="background:linear-gradient(135deg,#0d1a0d,#001a1a);
                border:1px solid {border};border-radius:14px;padding:22px;
                box-shadow:0 0 22px {border}44">
              <h3 style="color:{color};margin:0 0 8px">{glyph} {title}</h3>
              <hr style="border-color:{border};margin:8px 0">
              <table style="width:100%;color:#b0aac8;font-size:14px;border-collapse:collapse">
                <tr><td>Target</td><td style="text-align:right;color:#fff"><b>${target_price:,.0f}</b></td></tr>
                <tr><td>Date</td><td style="text-align:right;color:#fff"><b>{end_d.strftime('%b %Y')}</b></td></tr>
                <tr><td style="padding-top:10px;color:#8888aa">Portfolio</td>
                    <td style="text-align:right;padding-top:10px">
                        <span style="color:{color};font-size:22px;font-weight:700">${val:,.0f}</span></td></tr>
                <tr><td>ROI</td><td style="text-align:right;color:{delta_color}"><b>{roi:+.1f}%</b></td></tr>
                <tr><td>Multiple</td><td style="text-align:right;color:{delta_color}"><b>{mult:.2f}×</b></td></tr>
                <tr><td>Gain / BTC</td><td style="text-align:right;color:#fff"><b>${target_price - avg_basis:,.0f}</b></td></tr>
              </table>
            </div>
            """, unsafe_allow_html=True)

        card(sc1, "Bull Case", C["bull"], "#00aa44",
             bull_target, bull_end, bull_val, bull_roi,
             bull_val/max(total_invested,1), "🚀")
        card(sc2, "Base Case", C["base"], "#0077cc",
             base_target, base_end, base_val, base_roi,
             base_val/max(total_invested,1), "📊")
        card(sc3, "Bear Case", C["bear"], "#aa2200",
             bear_target, bear_end, bear_val, bear_roi,
             bear_val/max(total_invested,1), "📉")

        st.markdown("<br>", unsafe_allow_html=True)

        # Summary table
        st.markdown("#### 📋 Side-by-Side Summary")
        summary = pd.DataFrame({
            "Scenario":      ["🚀 Bull",       "📊 Base",       "📉 Bear"],
            "Target Price":  [f"${bull_target:,.0f}", f"${base_target:,.0f}", f"${bear_target:,.0f}"],
            "Portfolio":     [f"${bull_val:,.0f}", f"${base_val:,.0f}", f"${bear_val:,.0f}"],
            "ROI":           [f"{bull_roi:+.1f}%", f"{base_roi:+.1f}%", f"{bear_roi:+.1f}%"],
            "Multiple":      [f"{bull_val/max(total_invested,1):.2f}×",
                              f"{base_val/max(total_invested,1):.2f}×",
                              f"{bear_val/max(total_invested,1):.2f}×"],
            "Total BTC":     [f"{total_btc:.6f} ₿"] * 3,
            "Total Invested":[f"${total_invested:,.0f}"] * 3,
            "Avg Basis":     [f"${avg_basis:,.0f}"] * 3,
            "Breakeven":     [f"${breakeven:,.0f}"] * 3,
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — How It Works
    # ══════════════════════════════════════════════════════════════════════════
    with tab4:
        st.markdown("### 📖 How FAT SATS Works")

        cl, cr = st.columns(2)

        with cl:
            st.markdown("""
<div style="background:linear-gradient(135deg,#1a0035,#0d1a35);border:1px solid #4400aa;
    border-radius:12px;padding:22px;margin-bottom:16px">
<h4 style="color:#00ffff;margin:0 0 12px">🧮 The Math</h4>

<b style="color:#b0aac8">Price Path Simulation</b><br>
<span style="color:#888899;font-size:13px">
FAT SATS builds a smooth price path through three waypoints using an S-curve (smoothstep) interpolation:<br><br>
<code style="color:#00ffff">f(t) = t² × (3 − 2t)</code><br><br>
Waypoints: <b>start price → bear bottom → scenario target</b>.<br>
A small Gaussian-dampened noise term is added for visual realism,
suppressed near the bear bottom (markets are "sticky" at extremes).
</span><br><br>

<b style="color:#b0aac8">DCA Weight Formulas</b>
<table style="width:100%;color:#888899;font-size:13px;border-collapse:collapse;margin-top:8px">
  <tr style="color:#00ffff"><td><b>Strategy</b></td><td><b>Formula</b></td></tr>
  <tr><td>Linear</td><td>Wᵢ = 1/N</td></tr>
  <tr><td>Inverse Price</td><td>Wᵢ = (1/Pᵢ) / Σ(1/Pⱼ)</td></tr>
  <tr><td>Front-loaded</td><td>Wᵢ = e^(−3i/N)</td></tr>
  <tr><td>Back-loaded</td><td>Wᵢ = Gaussian(i, μ=bottom, σ=0.14N)</td></tr>
  <tr><td>Vibe Curve</td><td>Wᵢ = (1−k)·1 + k·Gaussian·N, k=intensity/100</td></tr>
</table>
<br>
<b style="color:#b0aac8">BTC Accumulation</b><br>
<span style="color:#888899;font-size:13px">
BTCᵢ = Wᵢ × Capital / Pᵢ<br>
Cumulative BTC = Σ BTCᵢ<br>
Avg Cost Basis = Σ($ᵢ) / Σ(BTCᵢ)
</span>
</div>
            """, unsafe_allow_html=True)

        with cr:
            st.markdown("""
<div style="background:linear-gradient(135deg,#1a0035,#0d1a35);border:1px solid #4400aa;
    border-radius:12px;padding:22px;margin-bottom:16px">
<h4 style="color:#00ffff;margin:0 0 12px">⚡ Strategy Guide</h4>
<span style="color:#888899;font-size:13px">
<b style="color:#b0aac8">Linear / Uniform</b> — Set-and-forget. Equal dollars every period. Great starting point, low regret.<br><br>
<b style="color:#b0aac8">Inverse to Price</b> — Mathematically optimal DCA. You automatically buy 2× the sats when price halves. Maximum efficiency at market lows.<br><br>
<b style="color:#b0aac8">Front-loaded</b> — Deploy early, worry less about timing. Good if you believe NOW is already cheap.<br><br>
<b style="color:#b0aac8">Back-loaded</b> — Concentrate buying near the expected bear bottom. Requires high conviction in your timing.<br><br>
<b style="color:#b0aac8">Vibe Curve</b> — Your gut feeling, mathematically expressed. Intensity 0 = uniform. Intensity 100 = everything goes in at the exact bottom date.<br><br>
<b style="color:#b0aac8">Custom Weights</b> — Full control. Specify quarterly allocations; the app interpolates smoothly across all periods.
</span>
</div>
<div style="background:linear-gradient(135deg,#1a0015,#0a0030);border-left:3px solid #ff4455;
    border-radius:0 8px 8px 0;padding:16px 20px">
<h4 style="color:#ff4455;margin:0 0 8px">⚠️ Disclaimer</h4>
<span style="color:#887799;font-size:13px">
This tool is for <b>educational and planning purposes only</b> — not financial advice.
Bitcoin is highly volatile. Simulated price paths are illustrative models; actual prices will differ.
Never invest more than you can afford to lose. DYOR. Stack responsibly.
</span>
</div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div style="text-align:center;color:#33224d;font-size:12px;padding:8px 0">
          FAT SATS · Built with Streamlit + Plotly · Price data: CoinGecko / Coinbase
          · Chart downloads are interactive HTML files
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
