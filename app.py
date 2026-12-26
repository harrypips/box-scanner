"""Multi-timeframe (D1 -> H4) bullish consolidation scanner (crypto + forex).

Exact 5-step logic per pair (closed candles only):
  1. Scan for a bullish daily (D1) candle (close > open) with body > 70% of range
     and total wick <= 30% of range.
  2. There are at least `min_d1_inside` (default 3) subsequent D1 candles
     whose open AND close stay within the bullish D1 candle's [low, high] range
     (with optional tolerance).
  3. Inside that bullish D1 candle's UTC day window, check whether there is a
     big bullish H4 candle (body > 0, body >= body_mult * avg_body,
     body > 70% of range / total wick <= 30% of range, and within gain limits for crypto).
  4. Check whether there are at least `min_h4_inside` (default 10) subsequent
     H4 candles closing within that big bullish H4 candle's [low, high] range
     (with optional tolerance).
  5. If all conditions hold, shortlist the pair.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
D1_TF = pd.Timedelta("1d")
H4_TF = pd.Timedelta("4h")
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}

# Big bullish H4 impulse candle gain limits for crypto: (minimum, maximum)
H4_LIMITS = (0.10, 0.50)

FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()

# Fixed impulse candle parameters
IMPULSE_BODY_MULT = 2.5
MIN_BODY_RATIO = 0.70  # Body must be > 70% of total candle range (total wick <= 30%)
MAX_WICK_RATIO = 0.30
CLOSE_TOLERANCE = 0.04


# ---------- pattern ----------
def find_d1_h4_setup(
    df_d1,
    df_h4,
    min_d1_inside=3,
    max_d1_inside=30,
    min_h4_inside=10,
    max_h4_inside=80,
    body_mult=IMPULSE_BODY_MULT,
    min_body_ratio=MIN_BODY_RATIO,
    max_wick_ratio=MAX_WICK_RATIO,
    tol=CLOSE_TOLERANCE,
    min_h4_gain=0.0,
    max_h4_gain=10.0,
):
    """
    Evaluate the 5-step D1 + H4 setup on closed candles:
      1. Bullish D1 candle `i` (close > open, body > 70% of range, wick <= 30%).
      2. At least `min_d1_inside` subsequent D1 candles have BOTH open and close
         within [d1_low - tol*d1_rng, d1_high + tol*d1_rng].
      3. Within that D1 candle's UTC day, find a big bullish H4 impulse candle `k`
         (body > 70% of range, wick <= 30%).
      4. At least `min_h4_inside` subsequent H4 candles after `k` close within
         [h4_low - tol*h4_rng, h4_high + tol*h4_rng].
      5. Return the active match if found, else None.
    """
    if df_d1 is None or df_h4 is None:
        return None
    if len(df_d1) < min_d1_inside + 2 or len(df_h4) < 20 + min_h4_inside + 1:
        return None

    d_o, d_h, d_l, d_c = (df_d1[x].to_numpy() for x in ("open", "high", "low", "close"))
    h_o, h_h, h_l, h_c = (df_h4[x].to_numpy() for x in ("open", "high", "low", "close"))
    d_n = len(df_d1)
    h_n = len(df_h4)

    h4_avg_body = (df_h4.close - df_h4.open).abs().rolling(20).mean().shift(1).to_numpy()

    # Check candidate bullish D1 candles
    start_d1 = max(0, d_n - max_d1_inside - 2)
    end_d1 = d_n - min_d1_inside
    for i in range(start_d1, end_d1):
        # Step 1: Bullish daily candle with body > 70% and total wick <= 30%
        d_body = d_c[i] - d_o[i]
        d_rng = d_h[i] - d_l[i]
        if not (d_body > 0 and d_rng > 0):
            continue
        d_body_ratio = d_body / d_rng
        d_wick_ratio = (d_rng - d_body) / d_rng
        if not (d_body_ratio > min_body_ratio and d_wick_ratio <= max_wick_ratio):
            continue

        d_top = d_h[i] + tol * d_rng
        d_bot = d_l[i] - tol * d_rng

        # Step 2: All subsequent daily candles (at least `min_d1_inside`) must
        # open AND close within the bullish daily candle's range.
        after_o = d_o[i + 1 :]
        after_c = d_c[i + 1 :]
        d1_inside_count = len(after_c)
        if d1_inside_count < min_d1_inside or d1_inside_count > max_d1_inside:
            continue

        opens_in = (after_o >= d_bot) & (after_o <= d_top)
        closes_in = (after_c >= d_bot) & (after_c <= d_top)
        if not (opens_in.all() and closes_in.all()):
            continue

        # Step 3: Check if that bullish D1 candle contains a big bullish H4 candle
        day_start = df_d1.index[i]
        day_end = day_start + D1_TF
        h4_indices = [
            idx for idx in range(20, h_n - min_h4_inside)
            if day_start <= df_h4.index[idx] < day_end
        ]
        if not h4_indices:
            continue

        for k in h4_indices:
            body = h_c[k] - h_o[k]
            rng = h_h[k] - h_l[k]
            if pd.isna(h4_avg_body[k]) or h4_avg_body[k] <= 0:
                continue
            if not (body > 0 and rng > 0):
                continue

            h4_body_ratio = body / rng
            h4_wick_ratio = (rng - body) / rng
            if not (
                body >= body_mult * h4_avg_body[k]
                and h4_body_ratio > min_body_ratio
                and h4_wick_ratio <= max_wick_ratio
                and h_c[k] < 2 * h_o[k]  # skip >=100% spike candles
            ):
                continue

            h4_gain = h_c[k] / h_o[k] - 1
            if not min_h4_gain <= round(h4_gain, 6) <= max_h4_gain:
                continue

            # Step 4: At least `min_h4_inside` H4 candles within range of bullish H4 candle
            h_top = h_h[k] + tol * rng
            h_bot = h_l[k] - tol * rng
            h_after = h_c[k + 1 :]
            h4_inside_count = len(h_after)
            if h4_inside_count < min_h4_inside or h4_inside_count > max_h4_inside:
                continue

            inside = (h_after >= h_bot) & (h_after <= h_top)
            if inside.all():
                status = "Coiling"
                box_count = h4_inside_count
            elif inside[:-1].all() and h_after[-1] > h_top and (h4_inside_count - 1) >= min_h4_inside:
                status = "Breakout"
                box_count = h4_inside_count - 1
            else:
                continue

            # Step 5: Shortlist pair
            return {
                "status": status,
                "d1_date": day_start.strftime("%Y-%m-%d UTC"),
                "d1_body_%": round(float(d_body_ratio) * 100, 1),
                "d1_wick_%": round(float(d_wick_ratio) * 100, 1),
                "d1_inside_days": d1_inside_count,
                "h4_impulse_time": df_h4.index[k].strftime("%Y-%m-%d %H:%M UTC"),
                "h4_body_%": round(float(h4_body_ratio) * 100, 1),
                "h4_wick_%": round(float(h4_wick_ratio) * 100, 1),
                "h4_inside_candles": box_count,
                "h4_gain_%": round(float(h4_gain) * 100, 2),
                "d1_high": round(float(d_h[i]), 6),
                "d1_low": round(float(d_l[i]), 6),
                "h4_box_high": round(float(h_h[k]), 6),
                "h4_box_low": round(float(h_l[k]), 6),
                "last_close": round(float(h_c[-1]), 6),
                "to_h4_top_%": round((h_h[k] - h_c[-1]) / h_c[-1] * 100, 2),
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


def crypto_pairs(quote):
    info = get_json("exchangeInfo")["symbols"]
    return [
        s["symbol"]
        for s in info
        if s["status"] == "TRADING"
        and s["quoteAsset"] == quote
        and s["baseAsset"] not in STABLES
    ]


def crypto_candles(symbol, tf, limit=250):
    rows = get_json("klines", symbol=symbol, interval=tf, limit=limit)
    df = pd.DataFrame([r[:5] for r in rows], columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf):
    import yfinance as yf

    if tf == "1d":
        df = yf.Ticker(f"{pair}=X").history(period="120d", interval="1d")
    else:
        df = yf.Ticker(f"{pair}=X").history(period="90d", interval="1h")
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    if tf == "4h":
        df = (
            df.resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
        )
    return df


def scan_d1_h4(symbols, market, settings, progress):
    total = max(1, len(symbols))
    done = 0
    hits, errors = [], []
    now = pd.Timestamp.now(tz="UTC")

    min_h4_gain, max_h4_gain = H4_LIMITS if market == "Crypto" else (0.0, 10.0)
    run_settings = {**settings, "min_h4_gain": min_h4_gain, "max_h4_gain": max_h4_gain}

    def one(sym):
        try:
            if market == "Crypto":
                df_d1 = crypto_candles(sym, "1d", limit=120)
                df_h4 = crypto_candles(sym, "4h", limit=250)
            else:
                df_d1 = forex_candles(sym, "1d")
                df_h4 = forex_candles(sym, "4h")

            # Closed candles only
            df_d1 = df_d1[df_d1.index + D1_TF <= now]
            df_h4 = df_h4[df_h4.index + H4_TF <= now]

            hit = find_d1_h4_setup(df_d1, df_h4, **run_settings)
            return sym, hit, None
        except Exception as e:
            return sym, None, str(e)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, hit, err in pool.map(one, symbols):
            done += 1
            progress.progress(done / total, f"[D1->H4] {done}/{total} {sym}")
            if hit:
                hits.append({"pair": sym, **hit})
            if err:
                errors.append(f"{sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="D1 -> H4 Consolidation Scanner", layout="wide")
    st.title("D1 Bullish Inside-Day + H4 Impulse Box Scanner")

    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])

        min_d1_inside = st.slider("Min daily candles inside D1 bullish bar", 3, 15, 3)
        max_d1_inside = st.slider("Max daily candles inside D1 bullish bar", 5, 60, 30)
        min_h4_inside = st.slider("Min H4 candles inside H4 bullish bar", 5, 40, 10)
        max_h4_inside = st.slider("Max H4 candles inside H4 bullish bar", 20, 120, 80)

        if market == "Crypto":
            lo, hi = H4_LIMITS
            st.caption(f"Crypto big H4 candle gain limit: {lo:.0%}-{hi:.0%}")
        else:
            st.caption("Forex: no H4 big candle gain limit")
        st.caption(
            "Filter: Candle body > 70% & total wick <= 30% (applied to both D1 & H4 impulse candles)."
        )
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(
            min_d1_inside=min_d1_inside,
            max_d1_inside=max_d1_inside,
            min_h4_inside=min_h4_inside,
            max_h4_inside=max_h4_inside,
            body_mult=IMPULSE_BODY_MULT,
            min_body_ratio=MIN_BODY_RATIO,
            max_wick_ratio=MAX_WICK_RATIO,
            tol=CLOSE_TOLERANCE,
        )
        try:
            symbols = crypto_pairs(quote) if market == "Crypto" else FOREX
        except Exception as e:
            st.error(f"Could not load the pair list: {e}")
            return
        if not symbols:
            st.warning("No pairs found.")
            return
        hits, errors = scan_d1_h4(symbols, market, settings, st.progress(0.0))
        st.session_state.d1_h4_result = (market, len(symbols), hits, errors)

    if "d1_h4_result" not in st.session_state:
        st.info("Choose your settings, then press **Run scan**.")
        return

    market, total, hits, errors = st.session_state.d1_h4_result
    st.subheader(f"{len(hits)} shortlisted pairs ({total} {market.lower()} pairs scanned)")
    if errors:
        with st.expander(f"{len(errors)} pair scans failed to load"):
            st.write(errors[:50])

    if hits:
        table = pd.DataFrame(hits).sort_values(["status", "to_h4_top_%"])
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        cols = [
            "pair",
            "status",
            "d1_date",
            "d1_body_%",
            "d1_wick_%",
            "d1_inside_days",
            "h4_impulse_time",
            "h4_body_%",
            "h4_wick_%",
            "h4_inside_candles",
            "h4_gain_%",
            "d1_high",
            "d1_low",
            "h4_box_high",
            "h4_box_low",
            "last_close",
            "to_h4_top_%",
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
            f"d1_h4_shortlist_{market.lower()}.csv",
            mime="text/csv",
        )
    else:
        st.info("No pairs matched all 5 D1 -> H4 conditions on the latest closed candles.")


if __name__ == "__main__":
    main()
