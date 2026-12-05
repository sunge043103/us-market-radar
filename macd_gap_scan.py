from datetime import datetime
from html import escape
from math import isfinite
from zoneinfo import ZoneInfo

import pandas as pd
import requests


SCANNER_URL = "https://scanner.tradingview.com/america/scan"
EXCHANGES = ("NASDAQ", "NYSE", "AMEX", "NYSE ARCA", "CBOE")
# Cache historical results for the session, while refreshing the gap every round.
_history_session = None
_history_signals = {}


def bottom_cross_date(close):
    """Return the date of the latest completed candle if it crossed below zero."""
    if len(close) < 35:
        return None
    diff = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = diff.ewm(span=9, adjust=False).mean()
    if diff.iloc[-2] <= signal.iloc[-2] and signal.iloc[-1] < diff.iloc[-1] < 0:
        return close.index[-1].date().isoformat()
    return None


def completed_crosses(history, session):
    daily = history["Close"].dropna().sort_index()
    if daily.index.tz is not None:
        daily.index = daily.index.tz_localize(None)
    dates = daily.index
    today = pd.Timestamp(session)
    crosses = []
    for freq in ("W-FRI", "M"):
        periods = dates.to_period(freq)
        completed = daily[periods < today.to_period(freq)]
        closes = completed.groupby(completed.index.to_period(freq)).tail(1)
        prior_period = today.to_period(freq) - 1
        if closes.empty or closes.index[-1].to_period(freq) != prior_period:
            crosses.append(None)
        else:
            crosses.append(bottom_cross_date(closes))
    return tuple(crosses)


def gap_candidates(rows, session, symbols, et):
    for row in rows:
        ticker, ts, opening, low, previous_high, cap, types, mode = row["d"]
        if ticker not in symbols or ts is None:
            continue
        bar = datetime.fromtimestamp(ts, et)
        if bar.date() != session or (bar.hour, bar.minute) != (9, 30):
            continue
        if not all(isinstance(value, (int, float)) and isfinite(value) and value > 0
                   for value in (opening, low, previous_high)):
            continue
        if opening < previous_high * 1.02 or low <= previous_high:
            continue
        types = set(types or ())
        if "etf" not in types:
            if not (types.intersection(("common", "dr", "adr")) or ticker == "SKHY"):
                continue
            if not isinstance(cap, (int, float)) or not isfinite(cap) or cap < 1_000_000_000:
                continue
        yield ticker, opening, low, previous_high, mode


def scan_macd_gaps(symbols, fetch_history, now=None):
    global _history_session
    try:
        et = ZoneInfo("America/New_York")
        now = datetime.now(et) if now is None else now.astimezone(et)
        session = now.date()
        if now.weekday() >= 5 or (now.hour, now.minute) < (9, 30):
            return [], "等待美东常规盘开盘"
        if session != _history_session:
            _history_signals.clear()
            _history_session = session
        universe = set(symbols)
        response = requests.post(
            SCANNER_URL,
            json={
                "range": [0, 1000],
                "columns": ["name", "time", "open", "low", "high[1]", "market_cap_basic",
                            "typespecs", "update_mode"],
                "filter": [
                    {"left": "name", "operation": "in_range", "right": sorted(universe)},
                    {"left": "exchange", "operation": "in_range", "right": EXCHANGES},
                ],
            },
            timeout=6,
        )
        response.raise_for_status()
        data = response.json()
        if len(data["data"]) < data["totalCount"] or not data["data"]:
            return [], "行情覆盖不足"
        # Deduplicate equity symbols across the selected exchanges.
        candidates = {row[0]: row for row in gap_candidates(data["data"], session, universe, et)}
        missing = [ticker for ticker in candidates if ticker not in _history_signals]
        if missing:
            for ticker, history in fetch_history(missing, period="5y", retries=1).items():
                _history_signals[ticker] = completed_crosses(history, session)
        matches = []
        for ticker, opening, low, previous_high, mode in candidates.values():
            week, month = _history_signals.get(ticker, (None, None))
            if week and month:
                matches.append((ticker, opening, low, previous_high, week, month, mode))
        status = "部分候选缺少历史行情" if any(t not in _history_signals for t in missing) else "当前无符合条件的标的"
        return sorted(matches, key=lambda row: row[1] / row[3], reverse=True), status
    except (requests.RequestException, KeyError, TypeError, ValueError, OSError):
        return [], "暂时无法核验行情"


def render_macd_gaps(result):
    if result is None:
        return ""
    matches, status = result
    lines = []
    for ticker, opening, low, high, week, month, mode in matches:
        delay = "约延迟 15 分钟" if mode == "delayed_streaming_900" else "延迟未核实"
        lines.append(
            f'<li><strong>{escape(ticker)}</strong> +{100 * (opening / high - 1):.2f}%'
            f'<br>昨高 {high:g} · 今开 {opening:g} · 最低 {low:g}'
            f'<br>周线 {week} · 月线 {month} · {delay}</li>'
        )
    body = f'<ul>{"".join(lines)}</ul>' if lines else f'<p>{escape(status)}</p>'
    return (f'<details{" open" if lines else ""}>'
            f'<summary>周月 MACD 底部金叉 · 当日未回补缺口 ({len(lines)})</summary>'
            f'{body}</details>')
