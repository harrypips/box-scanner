"""Rectangle consolidation scanner (crypto + forex), 4h / 8h / 1d."""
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
FOREX = ("EURUSD GBPUSD USDJPY USDCHF USDCAD AUDUSD NZDUSD EURGBP EURJPY EURCHF "
         "EURAUD EURCAD EURNZD GBPJPY GBPCHF GBPAUD GBPCAD GBPNZD AUDJPY AUDNZD "
         "AUDCAD AUDCHF NZDJPY NZDCAD NZDCHF CADJPY CADCHF CHFJPY").split()


# ---------- pattern ----------
def find_setup(df, min_n=20, max_n=80, body_mult=2.5, body_ratio=0.9, tol=0.05,
               bottom_n=100, prior_x=1.0, min_gain=0.0, max_gain=10.0):
    """df: closed candles (open, high, low, close), oldest first."""
    o, h, l, c = (df[x].to_numpy() for x in ("open", "high", "low", "close"))
    n = len(df)
    avg_body = (df.close - df.open).abs().rolling(20).mean().shift(1).to_numpy()
    # oldest first, so the longest valid rectangle wins
    for i in range(max(20, n - max_n - 2), n - min_n):
        body, rng = c[i] - o[i], h[i] - l[i]
        if not (body > 0 and rng > 0 and body >= body_mult * avg_body[i]
                and body / rng >= body_ratio
                and c[i] < 2 * o[i]):  # skip candles that gained 100% or more
            continue
        # the move from the bottom to this candle's open must match the candle's own gain
        low_point = l[max(0, i - bottom_n):i].min()
        gain, prior = c[i] / o[i] - 1, o[i] / low_point - 1
        if not min_gain <= round(gain, 6) <= max_gain or prior < prior_x * gain:
            continue
        top, bottom = h[i] + tol * rng, l[i] - tol * rng
        after = c[i + 1:]
        inside = (after >= bottom) & (after <= top)
        if inside.all() and min_n <= len(after) <= max_n:
            status, count = "Coiling", len(after)
        elif inside[:-1].all() and after[-1] > top and min_n <= len(after) - 1 <= max_n:
            status, count = "Breakout", len(after) - 1
        else:
            continue
        return {"status": status, "candles_in_box": count,
                "box_high": float(h[i]), "box_low": float(l[i]),
                "last_close": float(c[-1]),
                "to_top_%": round((h[i] - c[-1]) / c[-1] * 100, 2),
                "candle_gain_%": round(float(gain) * 100, 2),
                "prior_move_%": round(float(prior) * 100, 2),
                "impulse_time": df.index[i]}
    return None


# ---------- data ----------
def get_json(path, **params):
    for attempt in range(3):
        r = requests.get(f"{BINANCE}/{path}", params=params, timeout=20)
        if r.status_code == 429:
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Rate limited by Binance")


def crypto_pairs(quote, min_volume):
    info = get_json("exchangeInfo")["symbols"]
    volume = {t["symbol"]: float(t["quoteVolume"]) for t in get_json("ticker/24hr")}
    return [s["symbol"] for s in info
            if s["status"] == "TRADING" and s["quoteAsset"] == quote
            and s["baseAsset"] not in STABLES
            and volume.get(s["symbol"], 0) >= min_volume]


def crypto_candles(symbol, tf):
    rows = get_json("klines", symbol=symbol, interval=tf, limit=500)
    df = pd.DataFrame([r[:5] for r in rows],
                      columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), unit="ms", utc=True)
    return df.astype(float)


def forex_candles(pair, tf):
    import yfinance as yf
    df = yf.Ticker(f"{pair}=X").history(
        period={"4h": "120d", "8h": "240d", "1d": "2y"}[tf],
        interval="1d" if tf == "1d" else "1h")
    if df.empty:
        raise ValueError("No data from Yahoo")
    df = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    df.index = df.index.tz_convert("UTC")
    if tf != "1d":  # Yahoo has no 4h/8h forex feed here, so build from 1h
        df = df.resample(tf).agg({"open": "first", "high": "max",
                                  "low": "min", "close": "last"}).dropna()
    return df


def scan(symbols, loader, tf, settings, progress):
    def one(sym):
        try:
            df = loader(sym, tf)
            df = df[df.index + TF[tf] <= pd.Timestamp.now(tz="UTC")]  # closed only
            hit = find_setup(df, **settings)
            return sym, hit, None
        except Exception as e:
            return sym, None, str(e)

    hits, errors = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for k, (sym, hit, err) in enumerate(pool.map(one, symbols), 1):
            progress.progress(k / len(symbols), f"{k}/{len(symbols)} {sym}")
            if hit:
                hits.append({"pair": sym, **hit})
            if err:
                errors.append(f"{sym}: {err}")
    return hits, errors


# ---------- UI ----------
def main():
    st.set_page_config(page_title="Box Breakout Scanner", layout="wide")
    st.title("Box breakout scanner")
    with st.sidebar:
        market = st.radio("Market", ["Crypto", "Forex"])
        tf = st.selectbox("Timeframe", list(TF))
        if market == "Crypto":
            quote = st.selectbox("Quote currency", ["USDT", "USDC", "BTC"])
            min_vol = 0.0  # no volume filter: scan every pair
        min_n = st.slider("Min candles in box", 10, 50, 20)
        max_n = st.slider("Max candles in box", 25, 150, 80)
        mult = st.slider("Impulse body vs average", 1.5, 6.0, 2.5, 0.1)
        ratio = st.slider("Impulse body / full range", 0.4, 1.0, 0.9, 0.05)
        tol = st.slider("Close tolerance (% of box height)", 0, 15, 5) / 100
        bottom_n = st.slider("Candles to look back for the bottom", 30, 300, 100)
        prior_x = st.slider("Prior move needed (x big candle gain)", 0.0, 3.0, 1.0, 0.1)
        min_gain, max_gain = 0.0, 10.0  # forex rarely moves this much: no limits
        if market == "Crypto":
            min_gain, max_gain = LIMITS[tf]
            st.caption(f"Big candle gain on {tf}: {min_gain:.0%} to {max_gain:.0%}")
        go = st.button("Run scan", type="primary")

    if go:
        settings = dict(min_n=min_n, max_n=max_n, body_mult=mult,
                        body_ratio=ratio, tol=tol,
                        bottom_n=bottom_n, prior_x=prior_x, min_gain=min_gain,
                        max_gain=max_gain)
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
        hits, errors = scan(symbols, loader, tf, settings, st.progress(0.0))
        st.session_state.result = (market, tf, len(symbols), hits, errors)

    if "result" not in st.session_state:
        st.info("Choose your settings, then press Run scan.")
        return
    market, tf, total, hits, errors = st.session_state.result
    st.subheader(f"{len(hits)} of {total} {market.lower()} pairs matched on {tf}")
    if errors:
        with st.expander(f"{len(errors)} pairs failed to load"):
            st.write(errors[:50])
    if hits:
        table = pd.DataFrame(hits).sort_values(["status", "to_top_%"])
        prefix = "BINANCE:" if market == "Crypto" else "FX:"
        table["chart"] = "https://www.tradingview.com/chart/?symbol=" + prefix + table.pair
        st.dataframe(table, hide_index=True,
                     column_config={"chart": st.column_config.LinkColumn(display_text="Open")})
        st.download_button("Download CSV", table.to_csv(index=False), f"scan_{tf}.csv")


if __name__ == "__main__":
    main()
