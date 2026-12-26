"""Real-time rectangle consolidation scanner (4h/8h) + NewScanner (D1 breakout).

Both scanners share the exact same pair list for the selected market:
  - Scanner 1 (Box Scanner): Active Coiling & Breakout boxes on 4h and 8h.
  - Scanner 2 (NewScanner): D1 closed candle breaking above prior N candles
    (selectable from 20, 30, 40, 50, 60, 70, 80, 90).
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
TF = {"4h": pd.Timedelta("4h"), "8h": pd.Timedelta("8h")}
D1_TF = pd.Timedelta("1d")
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}
# big candle gain limits for crypto: (minimum, maximum)
LIMITS = {"4h": (0.10, 0.50), "8h": (0.15, 0.60)}
FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()

D1_LOOKBACK_CHOICES = [20, 30, 40, 50, 60, 70, 80, 90]

# Fixed pattern parameters
IMPULSE_BODY_MULT = 2.5
IMPULSE_BODY_RATIO = 0.65
CLOSE_TOLERANCE = 0.04


# ---------- pattern 1: 4h/8h box scanner ----------
def find_live_setup(
    df,
    min_n=20,
    max_n=80,
    body_mult=IMPULSE_BODY_MULT,
    body_ratio=IMPULSE_BODY_RATIO,
    tol=CLOSE_TOLERANCE,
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


# ---------- pattern 2: NewScanner (D1 multi-lookback breakout) ----------
def run_new_scanner_d1(df, lookbacks):
    """
    Check if the latest closed D1 candle closes strictly above the highest high
    of the previous `k` closed D1 candles for each `k` in `lookbacks`.
    """
    if df is None or not lookbacks:
        return None

    max_k = max(lookbacks)
    if len(df) < max_k + 1:
        return None

    h = df["high"].to_numpy()
    c = df["close"].to_numpy()
    last_close = float(c[-1])

    broken_levels = []
    highest_ref = None
    for k in sorted(lookbacks):
        prior_high = float(h[-(k + 1) : -1].max())
        if last_close > prior_high:
            broken_levels.append(k)
            if highest_ref is None or prior_high > highest_ref:
                highest_ref = prior_high

    if not broken_levels:
        return None

    max_broken = max(broken_levels)
    return {
        "d1_close_date": df.index[-1].strftime("%Y-%m-%d UTC"),
        "matched_lookbacks": ", ".join(str(k) for k in broken_levels),
        "max_lookback": max_broken,
        "levels_cleared": len(broken_levels),
        "last_close": round(last_close, 6),
        "prev_high_ref": round(float(highest_ref), 6),
        "above_ref_%": round((last_close - highest_ref) / highest_ref * 100, 2),
    }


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


def forex_candles_intraday(pair, tf):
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
    df = (
        df.resample(tf)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
    )
    return df


def forex_candles_d1(pair, period="220d"):
    import yfinance as yf

    df = yf.Ticker(f"{pair}=X").history(period=period, interval="1d")
    if df.empty:
        raise ValueError("No D1 data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df


def scan_realtime(symbols, market, settings, progress):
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
                if market == "Crypto":
                    df = crypto_candles(sym, _tf, limit=250)
                else:
                    df = forex_candles_intraday(sym, _tf)
                df = df[df.index + TF[_tf] <= pd.Timestamp.now(tz="UTC")]  # closed only
                hit = find_live_setup(df, **_settings)
                return sym, hit, None
            except Exception as e:
                return sym, None, str(e)

        with ThreadPoolExecutor(max_workers=6) as pool:
            for sym, hit, err in pool.map(one, symbols):
                done += 1
                progress.progress(done / total_tasks, f"[Box {_tf_label(tf)}] {done}/{total_tasks} {sym}")
                if hit:
                    hits.append({"pair": sym, "timeframe": tf, **hit})
                if err:
                    errors.append(f"[{tf}] {sym}: {err}")
    return hits, errors


def _tf_label(tf):
    return tf


def scan_new_scanner_d1(symbols, market, lookbacks, progress):
    total = max(1, len(symbols))
    done = 0
    hits, errors = [], []
    needed_bars = max(lookbacks) + 15 if lookbacks else 105
    crypto_limit = min(1000, max(150, needed_bars))
    forex_period = f"{max(220, needed_bars * 2)}d"

    def one(sym):
        try:
            if market == "Crypto":
                df = crypto_candles(sym, "1d", limit=crypto_limit)
            else:
                df = forex_candles_d1(sym, period=forex_period)
            df = df[df.index + D1_TF <= pd.Timestamp.now(tz="UTC")]  # closed D1 only
            hit = run_new_scanner_d1(df, lookbacks)
            return sym, hit, None
        except Exception as e:
            return sym, None, str(e)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, hit, err in pool.map(one, symbols):
            done += 1
            progress.progress(done / total, f"[NewScanner D1] {done}/{total} {sym}")
            if hit:
                hits.append({"pair": sym, "timeframe": "1d", **hit})
            if err:
                errors.append(f"[1d] {sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="Real-Time Box + D1 Scanner", layout="wide")
    st.title("Real-Time Box Scanner (4h & 8h) + NewScanner (D1)")

    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])

        st.markdown("### Box Scanner (4h & 8h)")
        min_n = st.slider("Min candles in box", 5, 50, 20)
        max_n = st.slider("Max candles in box", 25, 150, 80)

        st.markdown("### NewScanner (D1 Breakout)")
        d1_lookbacks = st.multiselect(
            "D1 close above previous N candles",
            options=D1_LOOKBACK_CHOICES,
            default=D1_LOOKBACK_CHOICES,
            help="Pops up if the latest closed D1 candle closes above the high of any selected lookback.",
        )

        if market == "Crypto":
            limits_text = " | ".join(
                f"{tf}: {lo:.0%}-{hi:.0%}" for tf, (lo, hi) in LIMITS.items()
            )
            st.caption(f"Crypto big candle gain limits — {limits_text}")
        else:
            st.caption("Forex: no big candle gain limits")
        st.caption("Both scanners use the exact same pair list.")

        run_mode = st.radio(
            "Scan mode",
            ["Run Both Scanners", "Box Scanner Only (4h/8h)", "NewScanner Only (D1)"],
        )
        go = st.button("Run scan", type="primary")

    if go:
        try:
            symbols = crypto_pairs(quote) if market == "Crypto" else FOREX
        except Exception as e:
            st.error(f"Could not load the pair list: {e}")
            return
        if not symbols:
            st.warning("No pairs found.")
            return

        box_hits, box_errors = [], []
        d1_hits, d1_errors = [], []

        if run_mode in ("Run Both Scanners", "Box Scanner Only (4h/8h)"):
            settings = dict(
                min_n=min_n,
                max_n=max_n,
                body_mult=IMPULSE_BODY_MULT,
                body_ratio=IMPULSE_BODY_RATIO,
                tol=CLOSE_TOLERANCE,
            )
            box_hits, box_errors = scan_realtime(symbols, market, settings, st.progress(0.0))

        if run_mode in ("Run Both Scanners", "NewScanner Only (D1)"):
            if not d1_lookbacks:
                st.warning("Select at least one D1 candle lookback (20-90) for NewScanner.")
            else:
                d1_hits, d1_errors = scan_new_scanner_d1(
                    symbols, market, d1_lookbacks, st.progress(0.0)
                )

        st.session_state.combined_result = {
            "market": market,
            "total": len(symbols),
            "lookbacks": d1_lookbacks,
            "box_hits": box_hits,
            "box_errors": box_errors,
            "d1_hits": d1_hits,
            "d1_errors": d1_errors,
        }

    if "combined_result" not in st.session_state:
        st.info("Choose your settings, then press **Run scan**.")
        return

    res = st.session_state.combined_result
    market = res["market"]
    total = res["total"]
    prefix = "BINANCE:" if market == "Crypto" else "FX:"

    tab_box, tab_d1 = st.tabs(
        [
            f"Box Scanner 4h/8h ({len(res['box_hits'])})",
            f"NewScanner D1 ({len(res['d1_hits'])})",
        ]
    )

    with tab_box:
        st.subheader(f"{len(res['box_hits'])} active setups on 4h & 8h ({total} {market.lower()} pairs)")
        if res["box_errors"]:
            with st.expander(f"{len(res['box_errors'])} pair-timeframe scans failed to load"):
                st.write(res["box_errors"][:50])
        if res["box_hits"]:
            table = pd.DataFrame(res["box_hits"]).sort_values(["status", "timeframe", "to_top_%"])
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
                "Download Box CSV",
                table.to_csv(index=False).encode("utf-8"),
                f"realtime_box_{market.lower()}_4h_8h.csv",
                mime="text/csv",
            )
        else:
            st.info("No active Coiling or fresh Breakout setups found on 4h or 8h right now.")

    with tab_d1:
        st.subheader(
            f"{len(res['d1_hits'])} D1 breakouts ({total} {market.lower()} pairs) "
            f"— lookbacks: {res['lookbacks']}"
        )
        if res["d1_errors"]:
            with st.expander(f"{len(res['d1_errors'])} D1 pair scans failed to load"):
                st.write(res["d1_errors"][:50])
        if res["d1_hits"]:
            table = pd.DataFrame(res["d1_hits"]).sort_values(
                ["max_lookback", "above_ref_%"], ascending=[False, False]
            )
            table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
            cols = [
                "pair",
                "timeframe",
                "d1_close_date",
                "matched_lookbacks",
                "max_lookback",
                "levels_cleared",
                "last_close",
                "prev_high_ref",
                "above_ref_%",
                "chart",
            ]
            table = table[cols]
            st.dataframe(
                table,
                hide_index=True,
                column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
            )
            st.download_button(
                "Download NewScanner CSV",
                table.to_csv(index=False).encode("utf-8"),
                f"newscanner_d1_{market.lower()}.csv",
                mime="text/csv",
            )
        else:
            st.info("No pairs closed above the selected D1 lookbacks on the latest closed candle.")


if __name__ == "__main__":
    main()
