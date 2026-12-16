import streamlit as st
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
import pytz
from concurrent.futures import ThreadPoolExecutor, as_completed

# Page configuration
st.set_page_config(page_title="EMA Breakout Crypto Screener", layout="wide")
st.title("📈 Crypto EMA Away & Breakout Screener")

IST = pytz.timezone('Asia/Kolkata')

EXCHANGE_OPTIONS = {
    "Binance": "binance",
    "Bybit": "bybit",
    "OKX": "okx"
}

LOOKBACK_OPTIONS_AWAY = [2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 90, 100]
LOOKBACK_OPTIONS_BREAKOUT = [2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 90, 100]

@st.cache_resource(show_spinner=False)
def get_cached_exchange(exchange_id: str):
    """Create and cache a single CCXT spot exchange instance with loaded markets."""
    exchange_cls = getattr(ccxt, exchange_id)
    opts = {'defaultType': 'spot'}
    if exchange_id == 'binance':
        opts['fetchMarkets'] = ['spot']
    ex = exchange_cls({
        'enableRateLimit': True,
        'timeout': 20000,
        'options': opts
    })
    try:
        ex.load_markets()
    except Exception:
        if exchange_id == 'binance':
            try:
                ex.options['fetchMarkets'] = ['spot']
                ex.load_markets(True)
            except Exception:
                pass
    return ex

@st.cache_data(ttl=300, show_spinner=False)
def get_top_exchange_symbols(exchange_id: str, limit: int):
    """Fetch top active USDT spot trading pairs sorted by 24h volume for selected exchange."""
    try:
        ex = get_cached_exchange(exchange_id)
        try:
            tickers = ex.fetch_tickers()
        except Exception:
            if exchange_id == 'binance':
                markets = ex.markets if getattr(ex, 'markets', None) else ex.load_markets()
                spot_symbols = [
                    s for s, m in markets.items()
                    if m.get('spot') and s.endswith('/USDT') and m.get('active', True)
                    and not any(x in s for x in ['UP/', 'DOWN/', 'BEAR/', 'BULL/'])
                ]
                return spot_symbols[:limit]
            raise

        usdt_pairs = []
        for symbol, ticker in tickers.items():
            if not symbol.endswith('/USDT'):
                continue
            if any(x in symbol for x in ['UP/', 'DOWN/', 'BEAR/', 'BULL/']):
                continue

            quote_vol = ticker.get('quoteVolume')
            if quote_vol is None:
                info = ticker.get('info') or {}
                for k in ('turnover24h', 'volCcy24h', 'quoteVolume'):
                    if info.get(k) is not None:
                        try:
                            quote_vol = float(info[k])
                            break
                        except (ValueError, TypeError):
                            pass

            if quote_vol is not None and float(quote_vol) > 0:
                usdt_pairs.append({
                    'symbol': symbol,
                    'volume': float(quote_vol)
                })

        usdt_pairs = sorted(usdt_pairs, key=lambda x: x['volume'], reverse=True)
        return [p['symbol'] for p in usdt_pairs[:limit]]
    except Exception as e:
        st.error(f"Error fetching symbols from {exchange_id.upper()}: {e}")
        return []

@st.cache_data(ttl=180, show_spinner=False)
def fetch_ohlcv_cached(exchange_id: str, symbol: str, timeframe: str, limit: int):
    """Fetch and cache OHLCV data for faster repeated scans."""
    ex = get_cached_exchange(exchange_id)
    try:
        req_limit = min(limit, 1000) if ex.id == 'bybit' else limit
        ohlcv = ex.fetch_ohlcv(symbol, timeframe, limit=req_limit)
        if not ohlcv:
            return None, None
        df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['datetime_ist'] = pd.to_datetime(df['timestamp'], unit='ms').dt.tz_localize('UTC').dt.tz_convert(IST)
        df = df.iloc[:-1].reset_index(drop=True)
        return df, None
    except Exception as e:
        return None, f"{symbol} ({timeframe}): {str(e)[:120]}"

def prepare_ema_series(df, ema_period):
    """Precompute EMA series once per dataframe for fast timestamp lookup."""
    if df is None or len(df) < ema_period:
        return None
    out = df[['datetime_ist', 'close']].copy()
    out['ema'] = out['close'].ewm(span=ema_period, adjust=False).mean()
    return out

def get_ema_at_timestamp_fast(ema_df, target_time):
    """Fast lookup of EMA value at or just before target_time."""
    if ema_df is None or ema_df.empty:
        return None
    idx = ema_df['datetime_ist'].searchsorted(target_time, side='right') - 1
    if idx >= 0:
        return float(ema_df.iloc[idx]['ema'])
    return None

def calculate_closest_ema_distance(high, low, ema_val):
    """Calculate whether High or Low is closer to EMA and return percentage string."""
    if ema_val is None or pd.isna(ema_val) or ema_val == 0:
        return "N/A"

    diff_high = abs(high - ema_val)
    diff_low = abs(low - ema_val)

    if diff_high <= diff_low:
        pct = ((high - ema_val) / ema_val) * 100
        sign = "+" if pct >= 0 else ""
        return f"High({sign}{pct:.2f}%)"
    else:
        pct = ((low - ema_val) / ema_val) * 100
        sign = "+" if pct >= 0 else ""
        return f"Low({sign}{pct:.2f}%)"

def is_large_breakout_candle(away_high, away_low, breakout_high, breakout_low, multiplier=1.70):
    """Whether breakout candle's full range is at least the requested multiple."""
    away_range = float(away_high) - float(away_low)
    breakout_range = float(breakout_high) - float(breakout_low)
    return away_range > 0 and breakout_range >= away_range * multiplier

def get_breakout_size_markers(
    away_high,
    away_low,
    previous_high,
    previous_low,
    breakout_high,
    breakout_low
):
    """Return star flags, including 2.30x setups that also exceed prior-candle range."""
    away_range = float(away_high) - float(away_low)
    previous_range = float(previous_high) - float(previous_low)
    breakout_range = float(breakout_high) - float(breakout_low)

    star = is_large_breakout_candle(
        away_high,
        away_low,
        breakout_high,
        breakout_low,
        multiplier=1.70
    )
    if not star:
        return False, False, False, False

    two_x_away = is_large_breakout_candle(
        away_high,
        away_low,
        breakout_high,
        breakout_low,
        multiplier=2.30
    )
    two_stars = two_x_away or (
        previous_range > 0
        and breakout_range >= previous_range * 1.60
    )
    two_x_away_two_stars = (
        two_x_away
        and previous_range > 0
        and breakout_range >= previous_range * 1.60
    )

    return star, two_stars, two_x_away, two_x_away_two_stars

def check_away_and_breakout(df_scan, ema_1h_51_df, ema_4h_51_df, ema_4h_101_df, ema_period, breakout_type, vol_mode, vol_condition, vol_lookback, date_filter_enabled, start_datetime, end_datetime, skip_htf_dist=False):
    """Scan dataframe for EMA away + chosen Volume/BB filter + Breakout using fast array indexing."""
    min_required = max(ema_period + vol_lookback + 5, 25)
    n_rows = len(df_scan) if df_scan is not None else 0
    if df_scan is None or n_rows < min_required:
        return []

    close_series = df_scan['close']
    ema_series = close_series.ewm(span=ema_period, adjust=False).mean()
    tf_ema_51_arr = close_series.ewm(span=51, adjust=False).mean().to_numpy(dtype=float)
    tf_ema_101_arr = close_series.ewm(span=101, adjust=False).mean().to_numpy(dtype=float)

    bb_middle = close_series.rolling(window=20).mean()
    bb_std = close_series.rolling(window=20).std(ddof=0)
    bb_upper_arr = (bb_middle + (2 * bb_std)).to_numpy()
    bb_lower_arr = (bb_middle - (2 * bb_std)).to_numpy()

    high_arr = df_scan['high'].to_numpy(dtype=float)
    low_arr = df_scan['low'].to_numpy(dtype=float)
    open_arr = df_scan['open'].to_numpy(dtype=float)
    close_arr = close_series.to_numpy(dtype=float)
    vol_arr = df_scan['volume'].to_numpy(dtype=float)
    ema_arr = ema_series.to_numpy(dtype=float)
    times_list = df_scan['datetime_ist'].tolist()

    matches = []
    start_index = max(ema_period, vol_lookback if "Previous Candles" in vol_mode else 0)

    for i in range(start_index, n_rows - 1):
        c_time = times_list[i]

        if date_filter_enabled:
            if not (start_datetime <= c_time <= end_datetime):
                continue

        high = high_arr[i]
        low = low_arr[i]
        open_p = open_arr[i]
        close_p = close_arr[i]
        vol = vol_arr[i]
        ema = ema_arr[i]

        # 1. Check Away condition (Touch Nothing on EMA)
        is_away_above = (low > ema) and (high > ema) and (open_p > ema) and (close_p > ema)
        is_away_below = (high < ema) and (low < ema) and (open_p < ema) and (close_p < ema)

        if not (is_away_above or is_away_below):
            continue

        bb_upper = bb_upper_arr[i]
        bb_lower = bb_lower_arr[i]

        # Away from Bollinger Band check: entire candle (high, low, open, close) completely outside upper or lower band
        if vol_mode == "Away from Bollinger Band":
            if np.isnan(bb_upper) or np.isnan(bb_lower):
                continue
            outside_upper_bb = (low > bb_upper) and (high > bb_upper) and (open_p > bb_upper) and (close_p > bb_upper)
            outside_lower_bb = (high < bb_lower) and (low < bb_lower) and (open_p < bb_lower) and (close_p < bb_lower)
            if not (outside_upper_bb or outside_lower_bb):
                continue

        # 2. Volume Filter Checks
        if vol_lookback > 0:
            prev_vols = vol_arr[i - vol_lookback : i]
            if vol_mode == "Away Candle Vol vs Previous Candles (Higher)":
                if not np.all(vol > prev_vols):
                    continue
            elif vol_mode == "Away Candle Vol vs Previous Candles (Lower)":
                if not np.all(vol < prev_vols):
                    continue

        bollinger_tags = []
        if not np.isnan(bb_upper) and high >= bb_upper:
            bollinger_tags.append("(BU)")
        if not np.isnan(bb_lower) and low <= bb_lower:
            bollinger_tags.append("(BD)")
        bollinger_tag = " ".join(bollinger_tags)

        # 3. Check next 1 to 3 candles for breakout
        for offset in range(1, 4):
            breakout_idx = i + offset
            if breakout_idx >= n_rows:
                break

            b_high = high_arr[breakout_idx]
            b_low = low_arr[breakout_idx]
            b_close = close_arr[breakout_idx]
            b_vol = vol_arr[breakout_idx]

            # Breakout Vol vs Away Vol Filter Check
            if vol_mode == "Breakout Vol vs Away Vol":
                if vol_condition == "Higher Volume (Breakout Vol > Away Vol)" and b_vol <= vol:
                    continue
                elif vol_condition == "Lower Volume (Breakout Vol < Away Vol)" and b_vol >= vol:
                    continue

            # Breakout Vol vs Previous Candles Filter Check
            if vol_mode == "Breakout Candle Vol vs Previous Candles":
                if breakout_idx - vol_lookback < 0:
                    continue
                b_prev_vols = vol_arr[breakout_idx - vol_lookback : breakout_idx]
                if not np.all(b_vol > b_prev_vols):
                    continue

            breakout_detected = False
            direction = ""

            # Bullish Breakout Check
            if breakout_type == "High/Low Breakout" and b_high > high:
                breakout_detected = True
                direction = "Bullish High Break"
            elif breakout_type == "Close Breakout" and b_close > high:
                breakout_detected = True
                direction = "Bullish Close Break"

            # Bearish Breakout Check
            if not breakout_detected:
                if breakout_type == "High/Low Breakout" and b_low < low:
                    breakout_detected = True
                    direction = "Bearish Low Break"
                elif breakout_type == "Close Breakout" and b_close < low:
                    breakout_detected = True
                    direction = "Bearish Close Break"

            if breakout_detected:
                position_tag = "(U)" if is_away_above else "(D)"
                (
                    large_breakout_candle,
                    double_large_breakout_candle,
                    very_large_breakout_candle,
                    very_large_double_star_breakout_candle
                ) = get_breakout_size_markers(
                    high,
                    low,
                    high_arr[i - 1],
                    low_arr[i - 1],
                    b_high,
                    b_low
                )

                ema_4h_51 = get_ema_at_timestamp_fast(ema_4h_51_df, c_time)
                ema_4h_101 = get_ema_at_timestamp_fast(ema_4h_101_df, c_time)

                # Circle strictly reflects 4h 51 EMA vs 4h 101 EMA
                if ema_4h_51 is not None and ema_4h_101 is not None:
                    trend_symbol = "🟢" if ema_4h_51 > ema_4h_101 else "🔴"
                else:
                    trend_symbol = "⚪"

                # Selected scan timeframe 51 EMA vs 101 EMA at setup candle index i
                tf_51_val = tf_ema_51_arr[i]
                tf_101_val = tf_ema_101_arr[i]
                tf_trend_symbol = "🔵" if tf_51_val > tf_101_val else "🟠"

                if skip_htf_dist:
                    dist_1h_51 = "N/A"
                    dist_4h_51 = "N/A"
                    dist_4h_101 = "N/A"
                else:
                    ema_1h_51 = get_ema_at_timestamp_fast(ema_1h_51_df, c_time)
                    dist_1h_51 = calculate_closest_ema_distance(high, low, ema_1h_51)
                    dist_4h_51 = calculate_closest_ema_distance(high, low, ema_4h_51)
                    dist_4h_101 = calculate_closest_ema_distance(high, low, ema_4h_101)

                matches.append({
                    'trend_symbol': trend_symbol,
                    'tf_trend_symbol': tf_trend_symbol,
                    'position_tag': position_tag,
                    'bollinger_tag': bollinger_tag,
                    'large_breakout_candle': large_breakout_candle,
                    'double_large_breakout_candle': double_large_breakout_candle,
                    'very_large_breakout_candle': very_large_breakout_candle,
                    'very_large_double_star_breakout_candle': very_large_double_star_breakout_candle,
                    'is_away_below': is_away_below,
                    'is_away_above': is_away_above,
                    'Away Candle Time (IST)': c_time.strftime('%Y-%m-%d %H:%M'),
                    'Away Price (High/Low)': f"{high} / {low}",
                    'Away Vol': f"{vol:,.2f}",
                    '1h 51 EMA Dist': dist_1h_51,
                    '4h 51 EMA Dist': dist_4h_51,
                    '4h 101 EMA Dist': dist_4h_101,
                    'Breakout Candle Time (IST)': times_list[breakout_idx].strftime('%Y-%m-%d %H:%M'),
                    'Breakout Offset': f"{offset} candle(s) after",
                    'Breakout Close': b_close,
                    'Breakout Vol': f"{b_vol:,.2f}",
                    'Type': direction
                })
                break

    return matches

def process_single_symbol(exchange_id, symbol, tf_option, ema_option, breakout_option, vol_mode, vol_condition, vol_lookback, enable_date, start_datetime, end_datetime, candle_limit, skip_htf_dist=False):
    """Helper function to process a single symbol using cached OHLCV fetches."""
    df_scan, err_scan = fetch_ohlcv_cached(exchange_id, symbol, tf_option, candle_limit)
    if df_scan is None:
        return [], err_scan

    if skip_htf_dist:
        ema_1h_51_df = None
        ema_4h_51_df = None
        ema_4h_101_df = None
    else:
        df_1h, _ = fetch_ohlcv_cached(exchange_id, symbol, "1h", candle_limit) if tf_option != "1h" else (df_scan, None)
        df_4h, _ = fetch_ohlcv_cached(exchange_id, symbol, "4h", candle_limit) if tf_option != "4h" else (df_scan, None)
        ema_1h_51_df = prepare_ema_series(df_1h, 51)
        ema_4h_51_df = prepare_ema_series(df_4h, 51)
        ema_4h_101_df = prepare_ema_series(df_4h, 101)

    matches = check_away_and_breakout(
        df_scan, ema_1h_51_df, ema_4h_51_df, ema_4h_101_df, ema_option, breakout_option, vol_mode, vol_condition, vol_lookback, enable_date, start_datetime, end_datetime, skip_htf_dist=skip_htf_dist
    )

    symbol_results = []
    for match in matches:
        match['coin_name'] = symbol
        label_parts = [symbol]
        if match.get("very_large_double_star_breakout_candle"):
            label_parts.insert(0, "(2) ⭐⭐")
        elif match.get("very_large_breakout_candle"):
            label_parts.insert(0, "(2) ⭐")
        elif match.get("double_large_breakout_candle"):
            label_parts.insert(0, "⭐⭐")
        elif match.get("large_breakout_candle"):
            label_parts.insert(0, "⭐")
        if match['bollinger_tag']:
            label_parts.append(match['bollinger_tag'])
        label_parts.append(match['position_tag'])
        coin_label = " ".join(label_parts)
        tf_prefix = f"{match['tf_trend_symbol']} " if match.get('tf_trend_symbol') else ""
        match['Symbol'] = f"{match['trend_symbol']} {tf_prefix}{coin_label}"

        symbol_results.append(match)

    return symbol_results, None

# Sidebar UI Options
st.sidebar.header("⚙️ Screener Controls")

# 0. Exchange Selection
exchange_label = st.sidebar.selectbox("Select Exchange:", list(EXCHANGE_OPTIONS.keys()), index=0)
exchange_id = EXCHANGE_OPTIONS[exchange_label]

# 1. EMA Period Selection
ema_option = st.sidebar.selectbox("Select EMA Period:", [2, 3, 4, 5, 6, 7], index=1)

# 2. Number of Top Coins
top_coins_count = st.sidebar.selectbox("Select Top Coins Count (by Volume):", [50, 100, 200, 400, 500, 600, 700], index=1)

# 3. Timeframe Selection
tf_option = st.sidebar.selectbox("Select Timeframe:", ["5m", "15m", "30m", "1h", "2h", "4h", "1d"], index=1)

# 4. Breakout Type
breakout_option = st.sidebar.selectbox(
    "Select Breakout Type:", 
    ["Close Breakout", "High/Low Breakout"], 
    help="Close Breakout requires candle to close beyond away candle high/low. High/Low Breakout checks if wick/touch breaks high/low."
)

# Speed Option (Optional)
skip_htf_dist = st.sidebar.checkbox(
    "⚡ Turbo Scan (Skip 1h/4h EMA Dist)",
    value=False,
    help="On karne par 1h aur 4h ki extra API calls skip hongi aur scan ~3x tez chalega."
)

# 5. Volume Filter Options
st.sidebar.subheader("📊 Volume Filter Options")
vol_mode = st.sidebar.radio(
    "Select Volume Filter Type:",
    [
        "Breakout Vol vs Away Vol", 
        "Away Candle Vol vs Previous Candles (Higher)",
        "Away Candle Vol vs Previous Candles (Lower)",
        "Breakout Candle Vol vs Previous Candles",
        "Away from Bollinger Band"
    ]
)

vol_condition = None
vol_lookback = 0

if vol_mode == "Breakout Vol vs Away Vol":
    vol_condition = st.sidebar.selectbox(
        "Select Condition:",
        [
            "Higher Volume (Breakout Vol > Away Vol)",
            "Lower Volume (Breakout Vol < Away Vol)"
        ]
    )
elif "Away Candle Vol vs Previous Candles" in vol_mode:
    vol_lookback = st.sidebar.selectbox(
        "Away Candles Lookback Count (N):",
        LOOKBACK_OPTIONS_AWAY,
        index=3,
        help="Away candle ka volume pichhli N candles ke mukable comparison ke liye."
    )
elif vol_mode == "Breakout Candle Vol vs Previous Candles":
    vol_lookback = st.sidebar.selectbox(
        "Breakout Vol Higher Than Prev N Candles:",
        LOOKBACK_OPTIONS_BREAKOUT,
        index=2,
        help="Breakout candle ka volume apni pichhli N candles ke volume se zyada hona chahiye."
    )
elif vol_mode == "Away from Bollinger Band":
    st.sidebar.caption("Aakhi away candle (High, Low, Open, Close) Upper ke Lower Bollinger Band thi bahar hoy teva scan thashe.")

# 6. Date & Time Filter (IST)
st.sidebar.subheader("📅 Date & Time Filter (IST)")
enable_date = st.sidebar.checkbox("Enable Specific Date & Time Filter")

start_datetime, end_datetime = None, None

if enable_date:
    selected_date = st.sidebar.date_input("Select Date", datetime.now(IST))
    enable_time = st.sidebar.checkbox("Specify Time Range")

    if enable_time:
        start_time_val = st.sidebar.time_input("Start Time (IST)", time(0, 0))
        end_time_val = st.sidebar.time_input("End Time (IST)", time(23, 59))
        start_datetime = IST.localize(datetime.combine(selected_date, start_time_val))
        end_datetime = IST.localize(datetime.combine(selected_date, end_time_val))
    else:
        start_datetime = IST.localize(datetime.combine(selected_date, time(0, 0))) - timedelta(minutes=5)
        end_datetime = IST.localize(datetime.combine(selected_date, time(23, 59))) + timedelta(minutes=5)

def style_breakout_symbol(row):
    """Color and bold only the requested Symbol cells in the results table."""
    styles = [""] * len(row)
    symbol_column = row.index.get_loc("Symbol")
    symbol = str(row.get("Symbol", ""))
    breakout_type = str(row.get("Type", ""))

    if "(D)" in symbol and "Bullish" in breakout_type:
        styles[symbol_column] = "color: #16803c; font-weight: bold;"
    elif "(U)" in symbol and "Bearish" in breakout_type:
        styles[symbol_column] = "color: #dc2626; font-weight: bold;"

    return styles

# Run Screener Button
if st.button("🚀 Start Scanning"):
    if enable_date:
        days_ago = max(0, (datetime.now(IST).date() - selected_date).days)
        tf_candles_per_day = {
            "5m": 288,
            "15m": 96,
            "30m": 48,
            "1h": 24,
            "2h": 12,
            "4h": 6,
            "1d": 1,
        }.get(tf_option, 24)
        needed_candles = (days_ago * tf_candles_per_day) + vol_lookback + 200
        candle_limit = max(1500, min(5000, needed_candles))
    else:
        candle_limit = max(300, vol_lookback + 100)

    st.info(f"Fetching {exchange_label} Top {top_coins_count} pairs and scanning...")
    symbols = get_top_exchange_symbols(exchange_id, top_coins_count)

    results = []
    errors = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    total_symbols = len(symbols)
    completed = 0
    max_workers = 16 if exchange_id in ("binance", "okx") else 12

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_symbol = {
            executor.submit(
                process_single_symbol, exchange_id, symbol, tf_option, ema_option, breakout_option, vol_mode, vol_condition, vol_lookback, enable_date, start_datetime, end_datetime, candle_limit, skip_htf_dist
            ): symbol for symbol in symbols
        }

        for future in as_completed(future_to_symbol):
            symbol = future_to_symbol[future]
            completed += 1
            status_text.text(f"Scanning {exchange_label} ({completed}/{total_symbols}): {symbol}")
            progress_bar.progress(completed / total_symbols)

            try:
                res, err = future.result()
                if res:
                    results.extend(res)
                if err:
                    errors.append(err)
            except Exception as e:
                errors.append(f"{symbol}: {str(e)[:120]}")

    status_text.text("Scanning Completed!")
    progress_bar.empty()

    if errors and len(errors) >= max(5, total_symbols // 2):
        st.error(f"{exchange_label} API se kaafi requests me error aaya (e.g. {errors[0]}). Agar Binance block/rate-limit kar raha ho toh Bybit ya OKX select karke scan karein.")

    if results:
        res_df = pd.DataFrame(results)

        cols = [
            'Symbol', 'Type', 'Away Candle Time (IST)', 'Away Price (High/Low)', 'Away Vol', 
            '1h 51 EMA Dist', '4h 51 EMA Dist', '4h 101 EMA Dist',
            'Breakout Candle Time (IST)', 'Breakout Offset', 'Breakout Close', 'Breakout Vol'
        ]

        final_df = res_df[cols]

        st.success(f"Found {len(final_df)} matching setup(s) on {exchange_label}!")
        red_mask = (
            res_df['is_away_above'].fillna(False)
            & res_df['Type'].str.contains("Bearish", na=False)
        )
        green_mask = (
            res_df['is_away_below'].fillna(False)
            & res_df['Type'].str.contains("Bullish", na=False)
        )

        def get_result_counts(group):
            coins = group.groupby('coin_name')[
                [
                    'large_breakout_candle',
                    'double_large_breakout_candle',
                    'very_large_breakout_candle',
                    'very_large_double_star_breakout_candle'
                ]
            ].any()
            is_double_star = coins['double_large_breakout_candle']
            is_very_large = coins['very_large_breakout_candle']
            is_very_large_double_star = coins['very_large_double_star_breakout_candle']
            is_star = coins['large_breakout_candle']
            return (
                len(coins),
                int((is_star & ~is_double_star).sum()),
                int((is_double_star & ~is_very_large).sum()),
                int((is_very_large & ~is_very_large_double_star).sum()),
                int(is_very_large_double_star.sum())
            )

        red_total, red_star, red_double_star, red_very_large, red_very_large_double = get_result_counts(res_df.loc[red_mask])
        green_total, green_star, green_double_star, green_very_large, green_very_large_double = get_result_counts(res_df.loc[green_mask])
        st.markdown(
            f'<div style="color:#dc2626;font-weight:700">Red text: total {red_total} | '
            f'⭐ {red_star} | ⭐⭐ {red_double_star} | (2) ⭐ {red_very_large} | (2) ⭐⭐ {red_very_large_double}</div>'
            f'<div style="color:#16803c;font-weight:700">Green text: total {green_total} | '
            f'⭐ {green_star} | ⭐⭐ {green_double_star} | (2) ⭐ {green_very_large} | (2) ⭐⭐ {green_very_large_double}</div>',
            unsafe_allow_html=True
        )
        st.caption(
            "⭐ = away candle se 1.70x+. ⭐⭐ = away candle se 1.70x+ aur usse pehle wali candle se 1.60x+. "
            "(2) ⭐ = away candle se 2.30x+. (2) ⭐⭐ = away candle se 2.30x+ aur usse pehle wali candle se 1.60x+."
        )

        styled_results = final_df.style.apply(
            style_breakout_symbol,
            axis=1
        )
        st.dataframe(styled_results, use_container_width=True)
    else:
        st.warning(f"Selected criteria par {exchange_label} me koi coin scan me nahi mila.")
