"""Rectangle consolidation scanner (crypto + forex), all timeframes: 4h / 8h / 1d.

Lists all confirmed breakouts from the past 3 months (default 90 days)
where price subsequently moved up at least 20% from the breakout close.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
TF = {"4h": pd.Timedelta("4h"), "8h": pd.Timedelta("8h"), "1d": pd.Timedelta("1d")}
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}
# big candle gain limits for crypto: (minimum, maximum)
LIMITS = {"4h": (0.10, 0.50), "8h": (0.15, 0.60), "1d": (0.20, 0.60)}
FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()


# ---------- pattern ----------
def find_confirmed_setups(
    df,
    min_n=20,
    max_n=80,
    body_mult=2.5,
    body_ratio=0.9,
    tol=0.05,
    min_gain=0.0,
    max_gain=10.0,
    lookback_days=90,
    min_post_breakout_pct=20.0,
):
    """
    Find all rectangle breakouts in the last `lookback_days` where:
      1. A big bullish impulse candle sets [box_low, box_high].
      2. Between `min_n` and `max_n` subsequent candles close inside the box.
      3. A breakout candle closes strictly above `top`.
      4. After that breakout candle, price reached at least +`min_post_breakout_pct`%
         above the breakout candle's close.
    """
    if df is None or len(df) < 20 + min_n + 2:
        return []

    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    avg_body = (df.close - df.open).abs().rolling(20).mean().shift(1).to_numpy()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=lookback_days)

    hits = []
    # Scan every candidate impulse candle `i`
    for i in range(20, n - min_n - 1):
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

        # Walk forward from i + 1 to find the first close outside the box
        b_idx = None
        max_end = min(n, i + 1 + max_n + 1)
        for j in range(i + 1, max_end):
            if bottom <= c[j] <= top:
                continue
            count = j - (i + 1)
            if c[j] > top and min_n <= count <= max_n:
                b_idx = j
            break  # either broke out or invalidated below bottom

        if b_idx is None:
            continue

        breakout_time = df.index[b_idx]
        if breakout_time < cutoff:
            continue

        # Check maximum price reached after the breakout candle
        if b_idx + 1 >= n:
            continue  # need at least 1 candle after breakout to confirm move
        post_max_high = float(h[b_idx + 1 :].max())
        breakout_close = float(c[b_idx])
        post_gain_pct = (post_max_high - breakout_close) / breakout_close * 100

        if post_gain_pct < min_post_breakout_pct:
            continue

        hits.append(
            {
                "breakout_date": breakout_time.strftime("%Y-%m-%d %H:%M UTC"),
                "breakout_ts": breakout_time,
                "candles_in_box": b_idx - (i + 1),
                "box_high": round(float(h[i]), 6),
                "box_low": round(float(l[i]), 6),
                "breakout_close": round(breakout_close, 6),
                "post_max_high": round(post_max_high, 6),
                "post_breakout_gain_%": round(post_gain_pct, 2),
                "last_close": round(float(c[-1]), 6),
                "candle_gain_%": round(float(gain) * 100, 2),
                "impulse_time": df.index[i].strftime("%Y-%m-%d %H:%M UTC"),
            }
        )
    return hits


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


def crypto_candles(symbol, tf, lookback_days=90, max_n=80):
    """Fetch enough Binance klines to cover lookback_days + max box + warmup."""
    bar_ms = int(TF[tf].total_seconds() * 1000)
    needed_bars = int((lookback_days * 86400 * 1000) / bar_ms) + max_n + 40
    all_rows = []
    end_time = None

    while len(all_rows) < needed_bars:
        batch_limit = min(1000, needed_bars - len(all_rows))
        params = {"symbol": symbol, "interval": tf, "limit": batch_limit}
        if end_time is not None:
            params["endTime"] = end_time
        rows = get_json("klines", **params)
        if not rows:
            break
        all_rows = rows + all_rows
        if len(rows) < batch_limit:
            break
        end_time = rows[0][0] - 1

    if not all_rows:
        return pd.DataFrame(columns=["open", "high", "low", "close"])

    df = pd.DataFrame([r[:5] for r in all_rows], columns=["time", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset="time").sort_values("time")
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf, lookback_days=90, max_n=80):
    import yfinance as yf

    days_needed = max(lookback_days + max_n + 40, 200)
    period = f"{days_needed}d" if tf == "1d" else f"{min(days_needed, 700)}d"
    interval = "1d" if tf == "1d" else "1h"

    df = yf.Ticker(f"{pair}=X").history(period=period, interval=interval)
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    if tf != "1d":  # Yahoo has no 4h/8h forex feed here, so build from 1h
        df = (
            df.resample(tf)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
        )
    return df


def scan_all_timeframes(symbols, loader, market, settings, progress):
    timeframes = list(TF.keys())
    total_tasks = len(symbols) * len(timeframes)
    done = 0
    hits, errors = [], []
    lookback_days = settings["lookback_days"]
    max_n = settings["max_n"]

    for tf in timeframes:
        if market == "Crypto":
            min_gain, max_gain = LIMITS[tf]
        else:
            min_gain, max_gain = 0.0, 10.0  # forex rarely moves this much: no limits
        tf_settings = {**settings, "min_gain": min_gain, "max_gain": max_gain}

        def one(sym, _tf=tf, _settings=tf_settings):
            try:
                df = loader(sym, _tf, lookback_days=lookback_days, max_n=max_n)
                df = df[df.index + TF[_tf] <= pd.Timestamp.now(tz="UTC")]  # closed only
                found = find_confirmed_setups(df, **_settings)
                return sym, found, None
            except Exception as e:
                return sym, [], str(e)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for sym, found, err in pool.map(one, symbols):
                done += 1
                progress.progress(done / total_tasks, f"[{tf}] {done}/{total_tasks} {sym}")
                for hit in found:
                    hits.append({"pair": sym, "timeframe": tf, **hit})
                if err:
                    errors.append(f"[{tf}] {sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="Box Breakout Backtest Scanner", layout="wide")
    st.title("Confirmed Box Breakout Scanner (4h / 8h / 1d)")
    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])
            min_vol = st.number_input("Min 24h volume (quote)", min_value=0.0, value=0.0, step=100000.0)
        lookback_days = st.slider("Lookback window (days)", 7, 180, 90, help="90 days = last 3 months.")
        min_post_pct = st.slider("Min gain after breakout (%)", 5.0, 100.0, 20.0, 1.0)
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
        st.caption(
            f"Scans 4h, 8h, and 1d over the last {lookback_days} days "
            f"for breakouts that gained >= {min_post_pct:.0f}%."
        )
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(
            min_n=min_n,
            max_n=max_n,
            body_mult=mult,
            body_ratio=ratio,
            tol=tol,
            lookback_days=lookback_days,
            min_post_breakout_pct=min_post_pct,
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
            st.warning("No pairs match. Lower the minimum volume.")
            return
        hits, errors = scan_all_timeframes(symbols, loader, market, settings, st.progress(0.0))
        st.session_state.result = (market, len(symbols), lookback_days, min_post_pct, hits, errors)

    if "result" not in st.session_state:
        st.info("Choose your settings, then press **Run scan**.")
        return

    market, total, lb_days, min_pct, hits, errors = st.session_state.result
    st.subheader(
        f"{len(hits)} confirmed setups (>= {min_pct:.0f}% after breakout) in last {lb_days} days "
        f"— {total} {market.lower()} pairs scanned"
    )
    if errors:
        with st.expander(f"{len(errors)} pair-timeframe scans failed to load"):
            st.write(errors[:50])

    if hits:
        table = pd.DataFrame(hits).sort_values("breakout_ts", ascending=False)
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        cols = [
            "pair",
            "timeframe",
            "breakout_date",
            "post_breakout_gain_%",
            "candles_in_box",
            "box_high",
            "box_low",
            "breakout_close",
            "post_max_high",
            "last_close",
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
            f"confirmed_breakouts_{market.lower()}_{lb_days}d_min{int(min_pct)}pct.csv",
            mime="text/csv",
        )
    else:
        st.info(
            f"No confirmed breakouts with >= {min_pct:.0f}% follow-through found "
            f"in the last {lb_days} days."
        )


if __name__ == "__main__":
    main()
