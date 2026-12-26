"""Multi-timeframe (D1 -> H4 & D1 -> H8) bullish consolidation scanner + D1 >=20% Breakout Scanner.

Runs all scanners on the exact same pair list in a single scan:
  - Scanner 1 (D1 -> H4): Bullish D1 anchor + >=3 D1 inside candles (open & close inside),
    containing a big bullish H4 impulse candle (body > 70% of range, total wick <= 30%,
    body >= 2.5 * avg_body, crypto gain 10%-50%) with >=10 H4 candles inside its range.
  - Scanner 2 (D1 -> H8): Exact same D1 and impulse/box conditions applied to H8
    (body > 70% of range, total wick <= 30%, body >= 2.5 * avg_body, crypto gain 15%-60%)
    with >=10 H8 candles inside its range.
  - Scanner 3 (D1 >=20% Breakout): Latest closed D1 candle gained >= 20% (close / open - 1 >= 0.20)
    AND closed strictly above the highest high of the previous N D1 candles (selectable
    from 20, 30, 40, 50).

Each D1 -> H4/H8 shortlisted pair is labeled with whether it fulfills:
  - "H4 only"
  - "H8 only"
  - "Both (H4 & H8)"
"""
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import streamlit as st

BINANCE = "https://data-api.binance.vision/api/v3"
D1_TF = pd.Timedelta("1d")
H4_TF = pd.Timedelta("4h")
H8_TF = pd.Timedelta("8h")
STABLES = {"USDC", "FDUSD", "TUSD", "DAI", "USDP", "EUR", "USD1", "USDE"}

# Big bullish impulse candle gain limits for crypto: (minimum, maximum)
H4_LIMITS = (0.10, 0.50)
H8_LIMITS = (0.15, 0.60)

# Scanner 3 (D1 >=20% gain + breakout above previous N daily candles)
D1_BREAKOUT_MIN_GAIN = 0.20  # 20%
D1_BREAKOUT_LOOKBACKS = [20, 30, 40, 50]

FOREX = (
    "EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
    "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
    "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY"
).split()

# Fixed impulse candle parameters (body > 70% / wick <= 30% applies to H4 & H8 impulse candles only)
IMPULSE_BODY_MULT = 2.5
MIN_BODY_RATIO = 0.70
MAX_WICK_RATIO = 0.30
CLOSE_TOLERANCE = 0.04


# ---------- pattern 1 & 2: D1 -> H4 / D1 -> H8 ----------
def find_d1_ltf_setup(
    df_d1,
    df_ltf,
    ltf_label="H4",
    min_d1_inside=3,
    max_d1_inside=30,
    min_ltf_inside=10,
    max_ltf_inside=80,
    body_mult=IMPULSE_BODY_MULT,
    min_body_ratio=MIN_BODY_RATIO,
    max_wick_ratio=MAX_WICK_RATIO,
    tol=CLOSE_TOLERANCE,
    min_ltf_gain=0.0,
    max_ltf_gain=10.0,
):
    """
    Evaluate the 5-step D1 -> LTF (H4 or H8) setup on closed candles:
      1. Bullish D1 candle `i` (close > open). No 70% body / 30% wick filter on D1.
      2. At least `min_d1_inside` subsequent D1 candles have BOTH open and close
         within [d1_low - tol*d1_rng, d1_high + tol*d1_rng].
      3. Within that D1 candle's UTC day, find a big bullish LTF (H4/H8) impulse candle `k`
         (body >= body_mult * avg_body, body > 70% of range, total wick <= 30% of range).
      4. At least `min_ltf_inside` subsequent LTF candles after `k` close within
         [ltf_low - tol*ltf_rng, ltf_high + tol*ltf_rng].
      5. Return the active match if found, else None.
    """
    if df_d1 is None or df_ltf is None:
        return None
    if len(df_d1) < min_d1_inside + 2 or len(df_ltf) < 20 + min_ltf_inside + 1:
        return None

    d_o, d_h, d_l, d_c = (df_d1[x].to_numpy() for x in ("open", "high", "low", "close"))
    l_o, l_h, l_l, l_c = (df_ltf[x].to_numpy() for x in ("open", "high", "low", "close"))
    d_n = len(df_d1)
    l_n = len(df_ltf)

    ltf_avg_body = (df_ltf.close - df_ltf.open).abs().rolling(20).mean().shift(1).to_numpy()

    start_d1 = max(0, d_n - max_d1_inside - 2)
    end_d1 = d_n - min_d1_inside
    for i in range(start_d1, end_d1):
        # Step 1: Bullish daily candle (no 70% body / 30% wick filter on D1)
        d_body = d_c[i] - d_o[i]
        d_rng = d_h[i] - d_l[i]
        if not (d_body > 0 and d_rng > 0):
            continue

        d_body_ratio = d_body / d_rng
        d_wick_ratio = (d_rng - d_body) / d_rng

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

        # Step 3: Check if that bullish D1 candle contains a big bullish H4/H8 candle
        day_start = df_d1.index[i]
        day_end = day_start + D1_TF
        ltf_indices = [
            idx for idx in range(20, l_n - min_ltf_inside)
            if day_start <= df_ltf.index[idx] < day_end
        ]
        if not ltf_indices:
            continue

        for k in ltf_indices:
            body = l_c[k] - l_o[k]
            rng = l_h[k] - l_l[k]
            if pd.isna(ltf_avg_body[k]) or ltf_avg_body[k] <= 0:
                continue
            if not (body > 0 and rng > 0):
                continue

            ltf_body_ratio = body / rng
            ltf_wick_ratio = (rng - body) / rng
            if not (
                body >= body_mult * ltf_avg_body[k]
                and ltf_body_ratio > min_body_ratio
                and ltf_wick_ratio <= max_wick_ratio
                and l_c[k] < 2 * l_o[k]  # skip >=100% spike candles
            ):
                continue

            ltf_gain = l_c[k] / l_o[k] - 1
            if not min_ltf_gain <= round(ltf_gain, 6) <= max_ltf_gain:
                continue

            # Step 4: At least `min_ltf_inside` candles within range of bullish H4/H8 candle
            l_top = l_h[k] + tol * rng
            l_bot = l_l[k] - tol * rng
            l_after = l_c[k + 1 :]
            ltf_inside_count = len(l_after)
            if ltf_inside_count < min_ltf_inside or ltf_inside_count > max_ltf_inside:
                continue

            inside = (l_after >= l_bot) & (l_after <= l_top)
            if inside.all():
                status = "Coiling"
                box_count = ltf_inside_count
            elif (
                inside[:-1].all()
                and l_after[-1] > l_top
                and (ltf_inside_count - 1) >= min_ltf_inside
            ):
                status = "Breakout"
                box_count = ltf_inside_count - 1
            else:
                continue

            # Step 5: Match found
            return {
                "tf": ltf_label,
                "status": status,
                "d1_date": day_start.strftime("%Y-%m-%d UTC"),
                "d1_body_%": round(float(d_body_ratio) * 100, 1),
                "d1_wick_%": round(float(d_wick_ratio) * 100, 1),
                "d1_inside_days": d1_inside_count,
                "impulse_time": df_ltf.index[k].strftime("%Y-%m-%d %H:%M UTC"),
                "body_%": round(float(ltf_body_ratio) * 100, 1),
                "wick_%": round(float(ltf_wick_ratio) * 100, 1),
                "inside_candles": box_count,
                "gain_%": round(float(ltf_gain) * 100, 2),
                "d1_high": round(float(d_h[i]), 6),
                "d1_low": round(float(d_l[i]), 6),
                "box_high": round(float(l_h[k]), 6),
                "box_low": round(float(l_l[k]), 6),
                "last_close": round(float(l_c[-1]), 6),
                "to_top_%": round((l_h[k] - l_c[-1]) / l_c[-1] * 100, 2),
            }

    return None


# ---------- pattern 3: D1 >=20% gain + close above prev 20/30/40/50 candles ----------
def find_d1_gain_breakout(df_d1, lookbacks, min_gain=D1_BREAKOUT_MIN_GAIN):
    """
    Shortlist if the latest closed D1 candle:
      1. Gained at least `min_gain` (default 20%, i.e., close / open - 1 >= 0.20), AND
      2. Closed strictly above the highest high of the previous `k` closed D1 candles
         for at least one selected `k` in `lookbacks` (subset of [20, 30, 40, 50]).
    """
    if df_d1 is None or not lookbacks:
        return None
    max_k = max(lookbacks)
    if len(df_d1) < max_k + 1:
        return None

    o = df_d1["open"].to_numpy()
    h = df_d1["high"].to_numpy()
    c = df_d1["close"].to_numpy()

    last_open = float(o[-1])
    last_close = float(c[-1])
    if last_open <= 0:
        return None

    gain = last_close / last_open - 1.0
    if gain < min_gain:
        return None

    matched = []
    highest_ref = None
    for k in sorted(lookbacks):
        prior_high = float(h[-(k + 1) : -1].max())
        if last_close > prior_high:
            matched.append(k)
            if highest_ref is None or prior_high > highest_ref:
                highest_ref = prior_high

    if not matched:
        return None

    return {
        "d1_date": df_d1.index[-1].strftime("%Y-%m-%d UTC"),
        "gain_%": round(gain * 100, 2),
        "matched_lookbacks": ", ".join(str(k) for k in matched),
        "max_lookback": max(matched),
        "levels_cleared": len(matched),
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


def forex_candles(pair, tf, d1_period="120d"):
    import yfinance as yf

    if tf == "1d":
        df = yf.Ticker(f"{pair}=X").history(period=d1_period, interval="1d")
    elif tf == "4h":
        df = yf.Ticker(f"{pair}=X").history(period="90d", interval="1h")
    else:  # 8h
        df = yf.Ticker(f"{pair}=X").history(period="160d", interval="1h")

    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    if tf in ("4h", "8h"):
        df = (
            df.resample(tf)
            .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
            .dropna()
        )
    return df


def scan_all(symbols, market, settings, progress):
    total = max(1, len(symbols))
    done = 0
    hits_h4, hits_h8, combined_hits, breakout_hits, errors = [], [], [], [], []
    now = pd.Timestamp.now(tz="UTC")

    h4_min_gain, h4_max_gain = H4_LIMITS if market == "Crypto" else (0.0, 10.0)
    h8_min_gain, h8_max_gain = H8_LIMITS if market == "Crypto" else (0.0, 10.0)

    lookbacks = settings.get("d1_breakout_lookbacks", D1_BREAKOUT_LOOKBACKS)
    min_d1_gain = settings.get("d1_breakout_min_gain", D1_BREAKOUT_MIN_GAIN)
    needed_d1 = max(120, (max(lookbacks) + 15) if lookbacks else 120)
    forex_d1_period = f"{max(120, needed_d1 * 2)}d"

    def one(sym):
        try:
            if market == "Crypto":
                df_d1 = crypto_candles(sym, "1d", limit=min(1000, needed_d1))
                df_h4 = crypto_candles(sym, "4h", limit=250)
                df_h8 = crypto_candles(sym, "8h", limit=250)
            else:
                df_d1 = forex_candles(sym, "1d", d1_period=forex_d1_period)
                df_h4 = forex_candles(sym, "4h")
                df_h8 = forex_candles(sym, "8h")

            # Closed candles only
            df_d1 = df_d1[df_d1.index + D1_TF <= now]
            df_h4 = df_h4[df_h4.index + H4_TF <= now]
            df_h8 = df_h8[df_h8.index + H8_TF <= now]

            h4_hit = find_d1_ltf_setup(
                df_d1,
                df_h4,
                ltf_label="H4",
                min_d1_inside=settings["min_d1_inside"],
                max_d1_inside=settings["max_d1_inside"],
                min_ltf_inside=settings["min_h4_inside"],
                max_ltf_inside=settings["max_h4_inside"],
                body_mult=settings["body_mult"],
                min_body_ratio=settings["min_body_ratio"],
                max_wick_ratio=settings["max_wick_ratio"],
                tol=settings["tol"],
                min_ltf_gain=h4_min_gain,
                max_ltf_gain=h4_max_gain,
            )

            h8_hit = find_d1_ltf_setup(
                df_d1,
                df_h8,
                ltf_label="H8",
                min_d1_inside=settings["min_d1_inside"],
                max_d1_inside=settings["max_d1_inside"],
                min_ltf_inside=settings["min_h8_inside"],
                max_ltf_inside=settings["max_h8_inside"],
                body_mult=settings["body_mult"],
                min_body_ratio=settings["min_body_ratio"],
                max_wick_ratio=settings["max_wick_ratio"],
                tol=settings["tol"],
                min_ltf_gain=h8_min_gain,
                max_ltf_gain=h8_max_gain,
            )

            d1_bo_hit = find_d1_gain_breakout(df_d1, lookbacks, min_gain=min_d1_gain)
            return sym, h4_hit, h8_hit, d1_bo_hit, None
        except Exception as e:
            return sym, None, None, None, str(e)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for sym, h4_hit, h8_hit, d1_bo_hit, err in pool.map(one, symbols):
            done += 1
            progress.progress(done / total, f"[D1->H4/H8 + D1>=20%] {done}/{total} {sym}")
            if err:
                errors.append(f"{sym}: {err}")
                continue

            if d1_bo_hit:
                breakout_hits.append({"pair": sym, **d1_bo_hit})

            if not h4_hit and not h8_hit:
                continue

            if h4_hit and h8_hit:
                criteria_met = "Both (H4 & H8)"
            elif h4_hit:
                criteria_met = "H4 only"
            else:
                criteria_met = "H8 only"

            if h4_hit:
                hits_h4.append({"pair": sym, "criteria_met": criteria_met, **h4_hit})
            if h8_hit:
                hits_h8.append({"pair": sym, "criteria_met": criteria_met, **h8_hit})

            primary = h4_hit or h8_hit
            combined_hits.append(
                {
                    "pair": sym,
                    "criteria_met": criteria_met,
                    "h4_status": h4_hit["status"] if h4_hit else "-",
                    "h8_status": h8_hit["status"] if h8_hit else "-",
                    "h4_d1_date": h4_hit["d1_date"] if h4_hit else "-",
                    "h8_d1_date": h8_hit["d1_date"] if h8_hit else "-",
                    "h4_inside": h4_hit["inside_candles"] if h4_hit else "-",
                    "h8_inside": h8_hit["inside_candles"] if h8_hit else "-",
                    "h4_gain_%": h4_hit["gain_%"] if h4_hit else None,
                    "h8_gain_%": h8_hit["gain_%"] if h8_hit else None,
                    "last_close": primary["last_close"],
                }
            )

    return combined_hits, hits_h4, hits_h8, breakout_hits, errors


# ---------- UI ----------
def _render_detail_table(hits, prefix, market, label):
    if not hits:
        st.info(f"No pairs matched the D1 -> {label} conditions on the latest closed candles.")
        return
    table = pd.DataFrame(hits).sort_values(["criteria_met", "status", "to_top_%"])
    table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
    cols = [
        "pair",
        "criteria_met",
        "status",
        "d1_date",
        "d1_body_%",
        "d1_wick_%",
        "d1_inside_days",
        "impulse_time",
        "body_%",
        "wick_%",
        "inside_candles",
        "gain_%",
        "d1_high",
        "d1_low",
        "box_high",
        "box_low",
        "last_close",
        "to_top_%",
        "chart",
    ]
    table = table[cols]
    st.dataframe(
        table,
        hide_index=True,
        column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
    )
    st.download_button(
        f"Download {label} CSV",
        table.to_csv(index=False).encode("utf-8"),
        f"d1_{label.lower()}_shortlist_{market.lower()}.csv",
        mime="text/csv",
    )


def main():
    st.set_page_config(page_title="D1 -> H4 & H8 + D1 >=20% Scanner", layout="wide")
    st.title("D1 Bullish Inside-Day + H4 & H8 Impulse Box + D1 >=20% Breakout Scanner")

    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])

        st.markdown("### D1 Anchor Rules (Shared)")
        min_d1_inside = st.slider("Min daily candles inside D1 bullish bar", 3, 15, 3)
        max_d1_inside = st.slider("Max daily candles inside D1 bullish bar", 5, 60, 30)

        st.markdown("### H4 Scanner Rules")
        min_h4_inside = st.slider("Min H4 candles inside H4 bullish bar", 5, 40, 10)
        max_h4_inside = st.slider("Max H4 candles inside H4 bullish bar", 20, 120, 80)

        st.markdown("### H8 Scanner Rules")
        min_h8_inside = st.slider("Min H8 candles inside H8 bullish bar", 5, 40, 10)
        max_h8_inside = st.slider("Max H8 candles inside H8 bullish bar", 20, 120, 80)

        st.markdown("### New Scanner: D1 >=20% Breakout")
        d1_min_gain_pct = st.number_input(
            "Min D1 candle gain (%)",
            min_value=1.0,
            max_value=200.0,
            value=20.0,
            step=1.0,
        )
        d1_breakout_lookbacks = st.multiselect(
            "D1 close above previous N candles",
            options=D1_BREAKOUT_LOOKBACKS,
            default=D1_BREAKOUT_LOOKBACKS,
            help="Shortlists if latest closed D1 candle gained >= min gain and closed above any selected lookback.",
        )

        if market == "Crypto":
            st.caption(
                f"Crypto impulse gain limits — H4: {H4_LIMITS[0]:.0%}-{H4_LIMITS[1]:.0%} | "
                f"H8: {H8_LIMITS[0]:.0%}-{H8_LIMITS[1]:.0%}"
            )
        else:
            st.caption("Forex: no H4/H8 big candle gain limit")
        st.caption(
            "Filter: Body > 70% & total wick <= 30% applied to H4 & H8 impulse candles only (not D1)."
        )
        go = st.button("Run scan (All Scanners)", type="primary")

    if go:
        settings = dict(
            min_d1_inside=min_d1_inside,
            max_d1_inside=max_d1_inside,
            min_h4_inside=min_h4_inside,
            max_h4_inside=max_h4_inside,
            min_h8_inside=min_h8_inside,
            max_h8_inside=max_h8_inside,
            body_mult=IMPULSE_BODY_MULT,
            min_body_ratio=MIN_BODY_RATIO,
            max_wick_ratio=MAX_WICK_RATIO,
            tol=CLOSE_TOLERANCE,
            d1_breakout_lookbacks=d1_breakout_lookbacks,
            d1_breakout_min_gain=float(d1_min_gain_pct) / 100.0,
        )
        try:
            symbols = crypto_pairs(quote) if market == "Crypto" else FOREX
        except Exception as e:
            st.error(f"Could not load the pair list: {e}")
            return
        if not symbols:
            st.warning("No pairs found.")
            return
        combined_hits, hits_h4, hits_h8, breakout_hits, errors = scan_all(
            symbols, market, settings, st.progress(0.0)
        )
        st.session_state.d1_h4_h8_bo_result = (
            market,
            len(symbols),
            combined_hits,
            hits_h4,
            hits_h8,
            breakout_hits,
            d1_breakout_lookbacks,
            float(d1_min_gain_pct),
            errors,
        )

    if "d1_h4_h8_bo_result" not in st.session_state:
        st.info("Choose your settings, then press **Run scan (All Scanners)**.")
        return

    (
        market,
        total,
        combined_hits,
        hits_h4,
        hits_h8,
        breakout_hits,
        d1_lookbacks,
        d1_min_gain_pct,
        errors,
    ) = st.session_state.d1_h4_h8_bo_result
    prefix = "BINANCE:" if market == "Crypto" else "FX:"

    both_count = sum(1 for r in combined_hits if r["criteria_met"] == "Both (H4 & H8)")
    h4_only_count = sum(1 for r in combined_hits if r["criteria_met"] == "H4 only")
    h8_only_count = sum(1 for r in combined_hits if r["criteria_met"] == "H8 only")

    st.subheader(
        f"{len(combined_hits)} H4/H8 shortlisted pairs | "
        f"{len(breakout_hits)} D1 >= {d1_min_gain_pct:.0f}% breakout pairs "
        f"({total} {market.lower()} pairs scanned)"
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Both (H4 & H8)", both_count)
    c2.metric("H4 only", h4_only_count)
    c3.metric("H8 only", h8_only_count)
    c4.metric(f"D1 >={d1_min_gain_pct:.0f}% Breakout", len(breakout_hits))

    if errors:
        with st.expander(f"{len(errors)} pair scans failed to load"):
            st.write(errors[:50])

    tab_all, tab_h4, tab_h8, tab_bo = st.tabs(
        [
            f"All Shortlisted ({len({r['pair'] for r in combined_hits} | {r['pair'] for r in breakout_hits})})",
            f"D1 -> H4 Details ({len(hits_h4)})",
            f"D1 -> H8 Details ({len(hits_h8)})",
            f"D1 >={d1_min_gain_pct:.0f}% Breakout ({len(breakout_hits)})",
        ]
    )

    with tab_all:
        # Single unified list of all shortlisted coins across H4, H8, and D1 >=20% breakout
        unified_map = {}
        for r in combined_hits:
            sym = r["pair"]
            unified_map[sym] = {
                "pair": sym,
                "matched": r["criteria_met"],
                "last_close": r["last_close"],
            }
        for r in breakout_hits:
            sym = r["pair"]
            tag = f"D1 >={d1_min_gain_pct:.0f}% Breakout"
            if sym in unified_map:
                unified_map[sym]["matched"] = f"{unified_map[sym]['matched']} + {tag}"
            else:
                unified_map[sym] = {
                    "pair": sym,
                    "matched": tag,
                    "last_close": r["last_close"],
                }

        if unified_map:
            df_single = pd.DataFrame(list(unified_map.values())).sort_values("pair")
            df_single["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + df_single.pair
            st.dataframe(
                df_single[["pair", "matched", "last_close", "chart"]],
                hide_index=True,
                column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
            )
            st.download_button(
                "Download All Shortlisted CSV",
                df_single[["pair", "matched", "last_close", "chart"]].to_csv(index=False).encode("utf-8"),
                f"all_shortlisted_{market.lower()}.csv",
                mime="text/csv",
            )
        else:
            st.info("No pairs matched any scanner criteria.")

    with tab_h4:
        _render_detail_table(hits_h4, prefix, market, "H4")

    with tab_h8:
        _render_detail_table(hits_h8, prefix, market, "H8")

    with tab_bo:
        st.subheader(
            f"{len(breakout_hits)} pairs with D1 gain >= {d1_min_gain_pct:.0f}% "
            f"& close above previous {d1_lookbacks} candles"
        )
        if breakout_hits:
            df_bo = pd.DataFrame(breakout_hits).sort_values(
                ["max_lookback", "gain_%"], ascending=[False, False]
            )
            df_bo["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + df_bo.pair
            cols = [
                "pair",
                "d1_date",
                "gain_%",
                "matched_lookbacks",
                "max_lookback",
                "levels_cleared",
                "last_close",
                "prev_high_ref",
                "above_ref_%",
                "chart",
            ]
            df_bo = df_bo[cols]
            st.dataframe(
                df_bo,
                hide_index=True,
                column_config={"chart": st.column_config.LinkColumn(display_text="Open")},
            )
            st.download_button(
                "Download D1 Breakout CSV",
                df_bo.to_csv(index=False).encode("utf-8"),
                f"d1_gain_breakout_{market.lower()}.csv",
                mime="text/csv",
            )
        else:
            st.info("No pairs matched the D1 gain and previous-candle breakout conditions.")


if __name__ == "__main__":
    main()
