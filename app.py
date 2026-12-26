"""Real-time rectangle consolidation scanner (crypto + forex), 4h and 8h only.

Scans only current/ongoing setups on closed candles:
  - Coiling:  `min_n`..`max_n` consecutive closes inside the impulse candle's box.
  - Breakout: `min_n`..`max_n` consecutive closes inside the box, and the latest
              closed candle just broke out above the box top.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
TF = {"4h": pd.Timedelta("4h"), "8h": pd.Timedelta("8h")}
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}
# big candle gain limits for crypto: (minimum, maximum)
LIMITS = {"4h": (0.10, 0.50), "8h": (0.15, 0.60)}
FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()


# ---------- pattern ----------
def find_live_setup(
    df,
    min_n=20,
    max_n=80,
    body_mult=2.5,
    body_ratio=0.9,
    tol=0.05,
    min_gain=0.0,
    max_gain=10.0,
):
    """
    Detect an active (real-time) rectangle setup on closed candles:
      - Coiling:  all candles after impulse candle `i` close inside [bottom, top]
      - Breakout: all candles prior to the last closed candle close inside,
                  and the latest closed candle closes strictly above `top`.
    """
    if df is None or len(df) < 20 + min_n + 1:
        return None

    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    avg_body = (df.close - df.open).abs().rolling(20).mean().shift(1).to_numpy()

    # Search oldest first so the longest active consolidation box wins
    for i in range(max(20, n - max_n - 2), n - min_n):
        body, rng = c[i] - o[i], h[i] - l[i]
        if pd.isna(avg_body[i]) or avg_body[i] <= 0:
            continue
        if not (
            body > 0
            and rng > 0
            and body >= body_mult * avg_body[i]
            and body / rng >= body_ratio
            and c[i] < 2 * o[i]  # skip candles that gained 100% or more
        ):
            continue

        gain = c[i] / o[i] - 1
        if not min_gain <= round(gain, 6) <= max_gain:
            continue

        top, bottom = h[i] + tol * rng, l[i] - tol * rng
        after = c[i + 1 :]
        inside = (after >= bottom) & (after <= top)

        if inside.all() and min_n <= len(after) <= max_n:
            status, count = "Coiling", len(after)
        elif inside[:-1].all() and after[-1] > top and min_n <= len(after) - 1 <= max_n:
            status, count = "Breakout", len(after) - 1
        else:
            continue

        return {
            "status": status,
            "candles_in_box": count,
            "box_high": round(float(h[i]), 6),
            "box_low": round(float(l[i]), 6),
            "last_close": round(float(c[-1]), 6),
            "to_top_%": round((h[i] - c[-1]) / c[-1] * 100, 2),
            "candle_gain_%": round(float(gain) * 100, 2),
            "impulse_time": df.index[i].strftime("%Y-%m-%d %H:%M UTC"),
        }
    return None


# ---------- data ----------
def get_json(path, **params):
    for attempt in range(3):
        r = requests.get(f"{BINANCE}/{path}", params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        if r.status_code == 418:
            raise RuntimeError("Temporarily banned by Binance (HTTP 418); wait before retrying")
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited by Binance")


def crypto_pairs(quote, min_volume):
    info = get_json("exchangeInfo")["symbols"]
    volume = {t["symbol"]: float(t["quoteVolume"]) for t in get_json("ticker/24hr")}
    return [
        s["symbol"]
        for s in info
        if s["status"] == "TRADING"
        and s["quoteAsset"] == quote
        and s["baseAsset"] not in STABLES
        and volume.get(s["symbol"], 0) >= min_volume
    ]


def crypto_candles(symbol, tf):
    # Only fetch enough recent candles for indicator warmup + max box length
    rows = get_json("klines", symbol=symbol, interval=tf, limit=250)
    df = pd.DataFrame([r[:5] for r in rows], columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf):
    import yfinance as yf

    df = yf.Ticker(f"{pair}=X").history(
        period={"4h": "90d", "8h": "160d"}[tf],
        interval="1h",
    )
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    # Resample 1h bars into 4h / 8h in UTC
    df = (
        df.resample(tf)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    return df


def scan_realtime(symbols, loader, market, settings, progress):
    timeframes = list(TF.keys())
    total_tasks = len(symbols) * len(timeframes)
    done = 0
    hits, errors = [], []

    for tf in timeframes:
        if market == "Crypto":
            min_gain, max_gain = LIMITS[tf]
        else:
            min_gain, max_gain = 0.0, 10.0
        tf_settings = {**settings, "min_gain": min_gain, "max_gain": max_gain}

        def one(sym, _tf=tf, _settings=tf_settings):
            try:
                df = loader(sym, _tf)
                df = df[df.index + TF[_tf] <= pd.Timestamp.now(tz="UTC")]  # closed only
                hit = find_live_setup(df, **_settings)
                return sym, hit, None
            except Exception as e:
                return sym, None, str(e)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for sym, hit, err in pool.map(one, symbols):
                done += 1
                progress.progress(done / total_tasks, f"[{tf}] {done}/{total_tasks} {sym}")
                if hit:
                    hits.append({"pair": sym, "timeframe": tf, **hit})
                if err:
                    errors.append(f"[{tf}] {sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="Real-Time Box Scanner (4h / 8h)", layout="wide")
    st.title("Real-Time Box Consolidation Scanner (4h & 8h)")

    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])
            min_vol = st.number_input("Min 24h volume (quote)", min_value=0.0, value=0.0, step=100000.0)
        min_n = st.slider("Min candles in box", 10, 50, 20)
        max_n = st.slider("Max candles in box", 25, 150, 80)
        mult = st.slider("Impulse body vs average", 1.5, 6.0, 2.5, 0.1)
        ratio = st.slider("Impulse body / full range", 0.4, 1.0, 0.9, 0.05)
        tol = st.slider("Close tolerance (% of box height)", 0, 15, 5) / 100
        if market == "Crypto":
            limits_text = " | ".join(
                f"{tf}: {lo:.0%}-{hi:.0%}" for tf, (lo, hi) in LIMITS.items()
            )
            st.caption(f"Crypto big candle gain limits — {limits_text}")
        else:
            st.caption("Forex: no big candle gain limits")
        st.caption("Real-time scan of active Coiling & fresh Breakout boxes on 4h and 8h.")
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(
            min_n=min_n,
            max_n=max_n,
            body_mult=mult,
            body_ratio=ratio,
            tol=tol,
        )
        try:
            if market == "Crypto":
                symbols, loader = crypto_pairs(quote, min_vol), crypto_candles
            else:
                symbols, loader = FOREX, forex_candles
        except Exception as e:
            st.error(f"Could not load the pair list: {e}")
            return
        if not symbols:
            st.warning("No pairs match your volume filter.")
            return
        hits, errors = scan_realtime(symbols, loader, market, settings, st.progress(0.0))
        st.session_state.rt_result = (market, len(symbols), hits, errors)

    if "rt_result" not in st.session_state:
        st.info("Choose your settings, then press **Run scan**.")
        return

    market, total, hits, errors = st.session_state.rt_result
    st.subheader(f"{len(hits)} active setups on 4h & 8h ({total} {market.lower()} pairs scanned)")
    if errors:
        with st.expander(f"{len(errors)} pair-timeframe scans failed to load"):
            st.write(errors[:50])

    if hits:
        table = pd.DataFrame(hits).sort_values(["status", "timeframe", "to_top_%"])
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        cols = [
            "pair",
            "timeframe",
            "status",
            "candles_in_box",
            "box_high",
            "box_low",
            "last_close",
            "to_top_%",
            "candle_gain_%",
            "impulse_time",
            "chart",
        ]
        table = table[cols]
        st.dataframe(
            table,
            hide_index=True,
            column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
        )
        st.download_button(
            "Download CSV",
            table.to_csv(index=False).encode("utf-8"),
            f"realtime_scan_{market.lower()}_4h_8h.csv",
            mime="text/csv",
        )
    else:
        st.info("No active Coiling or fresh Breakout setups found on 4h or 8h right now.")


if __name__ == "__main__":
    main()
