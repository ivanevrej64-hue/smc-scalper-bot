import os
import math
import logging
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from collections import deque
import threading

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from twelvedata import TDClient


# ==================================================
# CONFIGURATION
# ==================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

VERSION = "2.4.40"

app = FastAPI(
    title="SMC Signal Bot",
    version=VERSION,
    description="Multi-timeframe SMC signal analysis and historical backtesting."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# v2.4.30 — request receipt audit; no added TwelveData calls.
# This measures the time FastAPI first processes an HTTP request, NOT the
# unobservable cron-job.org send timestamp or network/Render queuing delay.
from fastapi import Request
import time as _v2430_time
from contextvars import ContextVar as _v2431_ContextVar
# Populated only during authenticated paper scans; reset in finally.
_v2431_paper_fetch_audit = _v2431_ContextVar("v2431_paper_fetch_audit", default=None)
# Optional scheduler-side timestamp. A client claim is NEVER treated as verified.
_v2437_scheduler_claim = _v2431_ContextVar("v2437_scheduler_sent_at_utc_claim", default=None)

@app.middleware("http")
async def _v2430_http_receipt_audit(request: Request, call_next):
    if request.url.path == "/api/paper/scan":
        request.state.v2430_received_utc = pd.Timestamp.now(tz="UTC")
        request.state.v2430_received_perf_ns = _v2430_time.perf_counter_ns()
        # Caller-controlled clock claim (optional), not a verified cron timestamp.
        claim = request.headers.get("X-Scheduler-Sent-At-UTC")
        token = _v2437_scheduler_claim.set(claim[:80] if claim else None)
        try:
            return await call_next(request)
        finally:
            _v2437_scheduler_claim.reset(token)
    return await call_next(request)

TWELVEDATA_KEY = os.getenv("TWELVEDATA_KEY")

ALLOWED_PAIRS = {
    "EUR/USD", "GBP/USD", "USD/JPY",
    "AUD/USD", "USD/CHF", "EUR/JPY"
}

TIMEFRAMES = {
    "1min": timedelta(minutes=1),
    "5min": timedelta(minutes=5),
    "15min": timedelta(minutes=15),
    "1h": timedelta(hours=1),
}

ANALYSIS_TIMEFRAMES = ["1h", "15min", "5min", "1min"]
# Fetch M1 first in LIVE scans; scoring order and historical backtest stay untouched.
# The same shared cutoff remains in force for all four downloads.
LIVE_FETCH_TIMEFRAMES = ["1min", "1h", "15min", "5min"]

CANDLE_LIMIT = 150
BACKTEST_CANDLE_LIMIT = 5000
FX_MARKET_TIMEZONE = ZoneInfo("America/New_York")
PAYOUT_RATES = (0.70, 0.80, 0.90)
SWING_LENGTH = 5
M15_MEMORY_BARS = 8  # Срок жизни подтвержденного BOS/CHoCH после свечи пробоя
CANDLE_SAFETY_SECONDS = 3
# A 1-minute paper signal observed >30 seconds after candle close is too late
# to model a practical entry. This is a safety limit, NOT an optimisation of the strategy.
PAPER_MAX_SIGNAL_AGE_SECONDS = 30
# Conservative, bounded refresh of a missing closed M1 bar. The external
# cron-job.org request has a 30-second timeout: at most 2 more M1 calls, never
# extend the 30-second signal freshness window, and reserve time for analysis.
M1_RETRY_ENABLED = os.getenv("M1_RETRY_ENABLED", "true").lower() in ("1", "true", "yes")
M1_RETRY_MAX_ATTEMPTS = 2
M1_RETRY_WAIT_SECONDS = 5.0
M1_RETRY_SAFETY_MARGIN_SECONDS = 3.0

# v2.4.29: Await the end of the existing 3-second CLOSED-bar safety window
# before pinning the shared live snapshot clock on authenticated paper scans.
# This does not loosen PAPER_MAX_SIGNAL_AGE_SECONDS, change H1/M15/M5/M1,
# or request additional history. Bound <= 3.5 seconds for scheduler timeout.
M1_BOUNDARY_SYNC_ENABLED = os.getenv("M1_BOUNDARY_SYNC_ENABLED", "true").lower() in ("1", "true", "yes")
M1_BOUNDARY_SYNC_EXTRA_SECONDS = 0.35
M1_BOUNDARY_SYNC_MAX_WAIT_SECONDS = 3.5

# v2.4.33: paper-only impossible-deadline short circuit. A candle that
# opened in the preceding minute cannot be <=30s old after second 30 of
# the current minute. NO provider calls are necessary for such paper scans.
# It does not alter the public signal endpoint or candle/age gates.
PAPER_LATE_REQUEST_SKIP_ENABLED = True

MIN_SCORE = 70
MIN_M5_SCORE_EDGE = 10

SIGNAL_HISTORY = deque(maxlen=500)
VIRTUAL_TRADES = deque(maxlen=500)


# ==================================================
# TWELVE DATA — PROCESS-LOCAL CREDIT BUDGET (BASIC PLAN)
# ==================================================
# Twelve Data Basic: 8 credits/minute, 800 credits/day; /time_series is
# one credit per requested symbol. Keep one credit of headroom for occasional
# independent API users. This counter protects only THIS Python process;
# other programs sharing the key, multi-worker processes, and restarts are
# detected through the provider's 429 response but are not pre-counted.
TD_PROVIDER_MINUTE_CREDITS = max(4, int(os.getenv("TD_PROVIDER_MINUTE_CREDITS", "8")))
TD_PROVIDER_DAILY_CREDITS = max(4, int(os.getenv("TD_PROVIDER_DAILY_CREDITS", "800")))
TD_MINUTE_RESERVE = max(0, int(os.getenv("TD_MINUTE_RESERVE", "1")))
TD_LOCAL_MINUTE_BUDGET = max(1, TD_PROVIDER_MINUTE_CREDITS - TD_MINUTE_RESERVE)
TD_LIVE_SCAN_COST = len(ANALYSIS_TIMEFRAMES)  # 4 required calls before M1 retries.

_TD_RATE_LOCK = threading.Lock()
_TD_LIVE_SCAN_LOCK = threading.Lock()
_TD_USAGE = {
    "utc_minute": None,
    "utc_day": None,
    "minute_used": 0,
    "day_used": 0,
    "upstream_block_minute": None,
    "upstream_block_day": None,
    "last_upstream_429_utc": None,
}


def _td_reset_windows_locked(now):
    minute = int(now.timestamp() // 60)
    day = int(now.timestamp() // 86400)
    if _TD_USAGE["utc_minute"] != minute:
        _TD_USAGE["utc_minute"] = minute
        _TD_USAGE["minute_used"] = 0
        _TD_USAGE["upstream_block_minute"] = None
    if _TD_USAGE["utc_day"] != day:
        _TD_USAGE["utc_day"] = day
        _TD_USAGE["day_used"] = 0
        _TD_USAGE["upstream_block_day"] = None


def _td_quota_snapshot():
    with _TD_RATE_LOCK:
        now = pd.Timestamp.now(tz="UTC")
        _td_reset_windows_locked(now)
        state = dict(_TD_USAGE)
    return {
        "scope": "current_process_only",
        "provider_plan_minute_limit": TD_PROVIDER_MINUTE_CREDITS,
        "local_minute_budget": TD_LOCAL_MINUTE_BUDGET,
        "local_minute_used": state["minute_used"],
        "local_minute_remaining": max(0, TD_LOCAL_MINUTE_BUDGET - state["minute_used"]),
        "provider_plan_daily_limit": TD_PROVIDER_DAILY_CREDITS,
        "local_day_used": state["day_used"],
        "local_day_remaining": max(0, TD_PROVIDER_DAILY_CREDITS - state["day_used"]),
        "upstream_minute_blocked": state["upstream_block_minute"] == state["utc_minute"],
        "upstream_day_blocked": state["upstream_block_day"] == state["utc_day"],
        "last_upstream_429_utc": state["last_upstream_429_utc"],
        "warning": "External clients sharing the key and other worker processes are not counted.",
    }


def _td_budget_error(reason, now=None, m1_diagnostics=None):
    now = now or pd.Timestamp.now(tz="UTC")
    remaining_today = 86400 - int(now.timestamp()) % 86400
    remaining_minute = 60 - int(now.timestamp()) % 60
    daily = reason in ("LOCAL_DAILY_BUDGET", "UPSTREAM_DAILY_QUOTA")
    retry_after = remaining_today if daily else remaining_minute
    detail = {
        "code": "API_RATE_LIMITED",
        "reason": reason,
        "message": "Twelve Data credit budget exhausted. This scan did not run; retry after quota reset.",
        "retry_after_seconds": int(retry_after),
        "quota_scope": "local_process_or_upstream_429",
    }
    if m1_diagnostics is not None:
        detail["m1_diagnostics"] = m1_diagnostics
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


def _td_claim_credits(credits=1, reserve_only=False):
    """Check/claim credits atomically BEFORE making an actual network request.

    For a 4-timeframe scan, reserve_only=True rejects an obviously
    unaffordable scan at the start, without spending 1-3 credits on a partial
    analysis. Each network request still claims a credit in its actual minute.
    """
    with _TD_RATE_LOCK:
        now = pd.Timestamp.now(tz="UTC")
        _td_reset_windows_locked(now)
        reason = None
        if _TD_USAGE["upstream_block_day"] == _TD_USAGE["utc_day"]:
            reason = "UPSTREAM_DAILY_QUOTA"
        elif _TD_USAGE["upstream_block_minute"] == _TD_USAGE["utc_minute"]:
            reason = "UPSTREAM_MINUTE_QUOTA"
        elif _TD_USAGE["day_used"] + credits > TD_PROVIDER_DAILY_CREDITS:
            reason = "LOCAL_DAILY_BUDGET"
        elif _TD_USAGE["minute_used"] + credits > TD_LOCAL_MINUTE_BUDGET:
            reason = "LOCAL_MINUTE_BUDGET"
        if reason:
            raise _td_budget_error(reason, now)
        if not reserve_only:
            _TD_USAGE["minute_used"] += credits
            _TD_USAGE["day_used"] += credits


def _td_is_provider_429(exc):
    message = str(exc).lower()
    return ("429" in message and ("credit" in message or "rate" in message or "too many" in message))


def _td_note_provider_429(exc):
    message = str(exc).lower()
    daily = "daily" in message or "per day" in message
    with _TD_RATE_LOCK:
        now = pd.Timestamp.now(tz="UTC")
        _td_reset_windows_locked(now)
        if daily:
            _TD_USAGE["upstream_block_day"] = _TD_USAGE["utc_day"]
        else:
            _TD_USAGE["upstream_block_minute"] = _TD_USAGE["utc_minute"]
        _TD_USAGE["last_upstream_429_utc"] = now.isoformat()
    logger.warning("Twelve Data upstream 429: quota exhausted (%s); back off until UTC reset", "daily" if daily else "minute")
    return _td_budget_error("UPSTREAM_DAILY_QUOTA" if daily else "UPSTREAM_MINUTE_QUOTA", now)



# ==================================================
# JSON SAFE CONVERSION
# ==================================================

def make_json_safe(value):
    if isinstance(value, dict):
        return {
            str(key): make_json_safe(val)
            for key, val in value.items()
        }

    if isinstance(value, (list, tuple, deque)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.isoformat()

    if value is pd.NaT:
        return None

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


# ==================================================
# REQUEST MODELS
# ==================================================

class SignalRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    timeframe: str = Field(default="1min")


class BacktestRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    timeframe: str = Field(default="1min")
    candles: int = Field(default=5000, ge=1000, le=5000)
    # Влияет только на исторические проверки, не на /api/signal.
    market_mode: str = Field(default="regular_forex")


class BacktestCompareRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    weeks: int = Field(default=2, ge=1, le=3)
    candles_per_week: int = Field(default=1500, ge=1000, le=3000)


class BacktestRobustnessRequest(BaseModel):
    # Only historical, completed regular-Forex weekly windows are tested.
    pair: str = Field(default="EUR/USD")
    weeks: int = Field(default=3, ge=1, le=6)
    candles_per_week: int = Field(default=3000, ge=1000, le=3000)
    expiry_timeframe: str = Field(default="1min")
    # Treat signals closer than this as the same trading opportunity.
    cooldown_minutes: int = Field(default=5, ge=0, le=30)


# ==================================================
# MARKET DATA
# ==================================================

def get_market_data(
    pair: str,
    timeframe: str,
    outputsize: int = CANDLE_LIMIT,
    end_date=None,
    as_of_utc=None,
) -> pd.DataFrame:

    if not TWELVEDATA_KEY:
        raise HTTPException(
            status_code=503,
            detail="TWELVEDATA_KEY не задан в Render"
        )

    if timeframe not in TIMEFRAMES:
        raise HTTPException(
            status_code=400,
            detail="Недопустимый таймфрейм"
        )

    outputsize = max(60, min(int(outputsize), BACKTEST_CANDLE_LIMIT))

    try:
        td = TDClient(apikey=TWELVEDATA_KEY)

        request_args = {
            "symbol": pair,
            "interval": timeframe,
            "outputsize": outputsize,
            "timezone": "UTC",
        }
        if end_date is not None:
            bound = pd.Timestamp(end_date)
            if bound.tzinfo is None:
                raise HTTPException(
                    status_code=400,
                    detail="end_date должен содержать часовой пояс",
                )
            request_args["end_date"] = bound.tz_convert("UTC").strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        provider_request_started_at = pd.Timestamp.now(tz="UTC")
        _td_claim_credits(1)
        response = td.time_series(**request_args)

        df = response.as_pandas()
        provider_response_received_at = pd.Timestamp.now(tz="UTC")

        if df is None or df.empty:
            raise HTTPException(
                status_code=502,
                detail=f"Нет данных: {pair} {timeframe}"
            )

        df.columns = [str(c).lower() for c in df.columns]

        if "datetime" in df.columns:
            df["datetime"] = pd.to_datetime(
                df["datetime"],
                utc=True,
                errors="coerce"
            )
            df = df.set_index("datetime")
        else:
            df.index = pd.to_datetime(
                df.index,
                utc=True,
                errors="coerce"
            )

        df = df.sort_index()
        df = df[~df.index.isna()]
        df = df[~df.index.duplicated(keep="last")]
        if df.empty:
            raise HTTPException(status_code=502, detail=f"No valid source timestamps: {pair} {timeframe}")
        raw_provider_times = df.index.copy()  # Before OHLC validation.
        # v2.4.31: observe timestamps as received (before OHLC cleanup).
        # Gaps can reflect closed FX markets; they are observations, not proof
        # that Twelve Data omitted valid trading bars.
        recent_source_times = raw_provider_times[-31:]
        recent_gap_observations = []
        expected_spacing_seconds = TIMEFRAMES[timeframe].total_seconds()
        for previous, current in zip(recent_source_times[:-1], recent_source_times[1:]):
            spacing = (current - previous).total_seconds()
            if spacing > expected_spacing_seconds * 1.01:
                recent_gap_observations.append({
                    "from_open_utc": pd.Timestamp(previous).isoformat(),
                    "to_open_utc": pd.Timestamp(current).isoformat(),
                    "gap_seconds": round(float(spacing), 3),
                    "missing_intervals_if_continuous": max(0, int(round(spacing / expected_spacing_seconds)) - 1),
                })

        required = ["open", "high", "low", "close"]

        for col in required:
            if col not in df.columns:
                raise HTTPException(
                    status_code=502,
                    detail=f"Отсутствует колонка {col}"
                )

            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=required)

        valid_ohlc = (
            (df["high"] >= df["low"]) &
            (df["high"] >= df["open"]) &
            (df["high"] >= df["close"]) &
            (df["low"] <= df["open"]) &
            (df["low"] <= df["close"])
        )
        df = df[valid_ohlc]
        if df.empty:
            raise HTTPException(status_code=502, detail=f"No valid source OHLC: {pair} {timeframe}")

        # One shared observation clock for H1/M15/M5/M1. A live request must
        # never include a candle which was unfinished at analysis start.
        as_of = pd.Timestamp.now(tz="UTC") if as_of_utc is None else pd.Timestamp(as_of_utc)
        if pd.isna(as_of) or as_of.tzinfo is None:
            raise HTTPException(status_code=400, detail="as_of_utc must be timezone-aware")
        as_of = as_of.tz_convert("UTC")
        cutoff = as_of - TIMEFRAMES[timeframe] - timedelta(seconds=CANDLE_SAFETY_SECONDS)
        expected_open = cutoff.floor(pd.Timedelta(TIMEFRAMES[timeframe]))
        raw_latest_open = pd.Timestamp(raw_provider_times[-1])
        raw_has_expected = bool(expected_open in raw_provider_times)
        valid_has_expected = bool(expected_open in df.index)
        # Classify *the actual provider response* before the no-look-ahead filter.
        # This distinguishes a delayed/missing bar from an accidental rejection
        # of a bar which had already arrived. No secret/API key is included.
        raw_lag_seconds = float((expected_open - raw_latest_open).total_seconds())
        raw_incomplete = bool(raw_latest_open + TIMEFRAMES[timeframe] > as_of)

        df = df[df.index <= cutoff]

        if len(df) < 60:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Недостаточно закрытых свечей: "
                    f"{pair} {timeframe}. Получено: {len(df)}"
                )
            )

        latest_usable_open = pd.Timestamp(df.index[-1])
        if raw_has_expected and not valid_has_expected:
            diagnosis = "EXPECTED_BAR_REJECTED_INVALID_OHLC"
        elif raw_has_expected and latest_usable_open < expected_open:
            diagnosis = "FILTER_REJECTED_AVAILABLE_EXPECTED_BAR"
        elif not raw_has_expected and raw_latest_open < expected_open:
            diagnosis = "PROVIDER_HAS_NOT_RETURNED_EXPECTED_BAR"
        elif not raw_has_expected:
            diagnosis = "EXPECTED_BAR_MISSING_IN_PROVIDER_SERIES"
        else:
            diagnosis = "EXPECTED_CLOSED_BAR_AVAILABLE"
        diagnostics = {
            "provider": "Twelve Data",
            "interval": timeframe,
            "request_started_at_utc": provider_request_started_at.isoformat(),
            "response_received_at_utc": provider_response_received_at.isoformat(),
            "analysis_cutoff_utc": as_of.isoformat(),
            "expected_latest_closed_open_utc": expected_open.isoformat(),
            "raw_latest_open_utc": raw_latest_open.isoformat(),
            "raw_latest_may_be_open_candle": raw_incomplete,
            "raw_has_expected_closed_bar": raw_has_expected,
            "expected_bar_passed_ohlc_validation": valid_has_expected,
            "raw_latest_minus_expected_seconds": round(-raw_lag_seconds, 3),
            "filtered_latest_open_utc": latest_usable_open.isoformat(),
            "filtered_out_newer_raw_bar": bool(raw_latest_open > latest_usable_open),
            "diagnosis": diagnosis,
        }
        # Bound audit size: no OHLC values, account identifiers or credentials.
        paper_audit = _v2431_paper_fetch_audit.get()
        if paper_audit is not None:
            fetch_number = 1 + sum(1 for row in paper_audit if row.get("interval") == timeframe)
            paper_audit.append({
                "interval": timeframe,
                "attempt_for_interval": fetch_number,
                "request_started_at_utc": provider_request_started_at.isoformat(),
                "response_received_at_utc": provider_response_received_at.isoformat(),
                "provider_wall_ms": round((provider_response_received_at - provider_request_started_at).total_seconds() * 1000, 3),
                "raw_tail_open_times_utc": [pd.Timestamp(x).isoformat() for x in raw_provider_times[-6:]],
                "raw_source_candle_count": len(raw_provider_times),
                "recent_30_spacing_gaps": recent_gap_observations[-6:],
                "recent_30_gap_count": len(recent_gap_observations),
                "expected_closed_open_utc": expected_open.isoformat(),
                "raw_latest_open_utc": raw_latest_open.isoformat(),
                "filtered_latest_open_utc": latest_usable_open.isoformat(),
                "raw_has_expected_closed_bar": raw_has_expected,
                "diagnosis": diagnosis,
            })
        result = df.tail(outputsize)
        result.attrs["live_provider_diagnostics"] = diagnostics
        return result

    except HTTPException:
        raise

    except Exception as exc:
        if _td_is_provider_429(exc):
            raise _td_note_provider_429(exc) from exc
        logger.exception(
            "Ошибка получения данных %s %s",
            pair,
            timeframe
        )
        raise HTTPException(
            status_code=502,
            detail="Ошибка получения данных Twelve Data"
        ) from exc


# ==================================================
# ATR
# ==================================================

def calculate_atr(df, period=14):
    if df is None or len(df) < period + 1:
        return 0.0

    previous_close = df["close"].shift(1)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(
        window=period,
        min_periods=period
    ).mean()

    value = atr.iloc[-1]

    if pd.isna(value) or not math.isfinite(float(value)):
        return 0.0

    return float(value)


# ==================================================
# CONFIRMED SWINGS
# ==================================================

def find_confirmed_swings(df, length=SWING_LENGTH):
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)

    swing_highs = []
    swing_lows = []

    if len(df) < length * 2 + 3:
        return swing_highs, swing_lows

    # Последние length свечей не могут быть подтверждёнными pivot:
    # справа от pivot ещё должно пройти length закрытых свечей.
    for i in range(length, len(df) - length):
        high_window = highs[i - length:i + length + 1]
        low_window = lows[i - length:i + length + 1]

        if (
            highs[i] == np.max(high_window)
            and np.count_nonzero(high_window == highs[i]) == 1
        ):
            swing_highs.append((i, float(highs[i])))

        if (
            lows[i] == np.min(low_window)
            and np.count_nonzero(low_window == lows[i]) == 1
        ):
            swing_lows.append((i, float(lows[i])))

    return swing_highs, swing_lows


# ==================================================
# H1: MARKET DIRECTION
# ==================================================

def analyze_h1(df):
    close = df["close"]

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    price = float(close.iloc[-1])
    fast = float(ema20.iloc[-1])
    slow = float(ema50.iloc[-1])

    # Условия стратегии НЕ изменены.
    if price > fast > slow:
        signal = "CALL"
        reason = "Бычье направление: цена выше EMA20, EMA20 выше EMA50"
        score = 20
    elif price < fast < slow:
        signal = "PUT"
        reason = "Медвежье направление: цена ниже EMA20, EMA20 ниже EMA50"
        score = 20
    else:
        signal = "WAIT"
        reason = "EMA не подтверждают единое направление"
        score = 0

    if signal != "WAIT":
        block_reason = None
    elif fast > slow:
        block_reason = "EMA20 выше EMA50, но закрытие H1 не выше EMA20"
    elif fast < slow:
        block_reason = "EMA20 ниже EMA50, но закрытие H1 не ниже EMA20"
    else:
        block_reason = "EMA20 и EMA50 совпадают"

    return {
        "signal": signal,
        "reason": reason,
        "score": score,
        "ema20": fast,
        "ema50": slow,
        "h1_close": price,
        "h1_candle_time": str(df.index[-1]),
        "close_minus_ema20": float(price - fast),
        "ema20_minus_ema50": float(fast - slow),
        "close_above_ema20": bool(price > fast),
        "close_below_ema20": bool(price < fast),
        "ema20_above_ema50": bool(fast > slow),
        "ema20_below_ema50": bool(fast < slow),
        "call_condition_pass": bool(price > fast > slow),
        "put_condition_pass": bool(price < fast < slow),
        "block_reason": block_reason
    }

# ==================================================
# M15: STRUCTURE / BOS / CHoCH
# ==================================================

def _find_recent_m15_break(df, swing_highs, swing_lows):
    """Находит самое новое пересечение подтвержденного swing за 0..8 M15 свечей.

    Для каждой исторической свечи учитываются только pivots, которые были
    подтверждены (SWING_LENGTH правых закрытых свечей) к моменту события.
    Это предотвращает подглядывание в будущее при backtest и live-анализе.
    События не сохраняются в памяти процесса: они восстанавливаются из OHLC.
    """
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    previous_close = np.r_[np.nan, close[:-1]]
    true_range = np.nanmax(np.vstack([
        high - low,
        np.abs(high - previous_close),
        np.abs(low - previous_close)
    ]), axis=0)
    atr_values = pd.Series(true_range).rolling(window=14, min_periods=14).mean().to_numpy()

    newest_idx = len(df) - 1
    oldest_idx = max(1, newest_idx - M15_MEMORY_BARS)

    for i in range(newest_idx, oldest_idx - 1, -1):
        # Максимум SWING_LENGTH свечей справа — к моменту i pivot уже известен.
        cutoff = i - SWING_LENGTH
        available_highs = [
            item for item in swing_highs
            if item[0] <= cutoff and i + 1 - item[0] <= 80
        ]
        available_lows = [
            item for item in swing_lows
            if item[0] <= cutoff and i + 1 - item[0] <= 80
        ]
        if len(available_highs) < 2 or len(available_lows) < 2:
            continue

        event_atr = float(atr_values[i])
        if not math.isfinite(event_atr) or event_atr <= 0:
            continue

        high_level = float(available_highs[-1][1])
        low_level = float(available_lows[-1][1])
        buffer = max(event_atr * 0.03, abs(float(close[i])) * 0.00001)
        high_threshold = high_level + buffer
        low_threshold = low_level - buffer
        bull_cross = bool(close[i - 1] <= high_threshold and close[i] > high_threshold)
        bear_cross = bool(close[i - 1] >= low_threshold and close[i] < low_threshold)
        if not bull_cross and not bear_cross:
            continue

        highs = [item[1] for item in available_highs[-2:]]
        lows = [item[1] for item in available_lows[-2:]]
        if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
            structure_at_event = "BULLISH"
        elif highs[-1] < highs[-2] and lows[-1] < lows[-2]:
            structure_at_event = "BEARISH"
        else:
            structure_at_event = "RANGE_OR_MIXED"

        if bull_cross and bear_cross:
            return {
                "signal": "WAIT",
                "structure": "NONE",
                "status": "CONFLICTING_CROSSES",
                "reason_code": "CONFLICTING_BREAKS",
                "event_index": i,
                "event_candle_time": str(df.index[i]),
                "age_bars": int(newest_idx - i),
                "market_structure_at_event": structure_at_event,
                "event_atr": event_atr,
                "event_buffer": float(buffer),
                "event_close": float(close[i]),
                "level": None,
                "threshold": None,
                "invalidation_time": None,
            }

        direction = "CALL" if bull_cross else "PUT"
        threshold = float(high_threshold if bull_cross else low_threshold)
        broken_level = float(high_level if bull_cross else low_level)
        # Старый сигнал нельзя активировать повторно после закрытия за уровнем
        # в противоположную сторону. Новый пробой станет новым событием.
        future_closes = close[i + 1:]
        if direction == "CALL":
            invalidations = np.flatnonzero(future_closes <= threshold)
        else:
            invalidations = np.flatnonzero(future_closes >= threshold)

        invalidated = len(invalidations) > 0
        invalidation_index = i + 1 + int(invalidations[0]) if invalidated else None
        event_type = "CHoCH" if (
            (direction == "CALL" and structure_at_event == "BEARISH") or
            (direction == "PUT" and structure_at_event == "BULLISH")
        ) else "BOS"

        return {
            "signal": "WAIT" if invalidated else direction,
            "structure": event_type,
            "status": "INVALIDATED" if invalidated else ("FRESH" if i == newest_idx else "REMEMBERED"),
            "reason_code": "BREAK_INVALIDATED_BY_CLOSE" if invalidated else ("FRESH_CROSS" if i == newest_idx else "ACTIVE_RECENT_CROSS"),
            "event_index": i,
            "event_candle_time": str(df.index[i]),
            "age_bars": int(newest_idx - i),
            "market_structure_at_event": structure_at_event,
            "event_atr": event_atr,
            "event_buffer": float(buffer),
            "event_close": float(close[i]),
            "level": broken_level,
            "threshold": threshold,
            "invalidation_time": str(df.index[invalidation_index]) if invalidated else None,
        }

    return None


def analyze_m15(df):
    swing_highs, swing_lows = find_confirmed_swings(df)

    recent_highs = [item for item in swing_highs if len(df) - item[0] <= 80]
    recent_lows = [item for item in swing_lows if len(df) - item[0] <= 80]

    memory_base = {
        "memory_window_bars": M15_MEMORY_BARS,
        "memory_status": "NO_RECENT_EVENT",
        "event_age_bars": None,
        "event_candle_time": None,
        "event_level": None,
        "event_break_threshold": None,
        "market_structure_at_event": None,
        "event_invalidation_time": None,
    }

    if len(recent_highs) < 2 or len(recent_lows) < 2:
        return {
            "signal": "WAIT",
            "structure": "NONE",
            "market_structure": "UNKNOWN",
            "reason": "Недостаточно актуальных подтвержденных Swing High / Low",
            "diagnostic_reason_code": "NOT_ENOUGH_CONFIRMED_SWINGS",
            "score": 0,
            "confirmed_swing_highs": int(len(recent_highs)),
            "confirmed_swing_lows": int(len(recent_lows)),
            "bullish_break_detected": False,
            "bearish_break_detected": False,
            **memory_base
        }

    previous = df.iloc[-2]
    last = df.iloc[-1]
    high_index, high_level = recent_highs[-1]
    low_index, low_level = recent_lows[-1]

    high_values = [item[1] for item in recent_highs[-2:]]
    low_values = [item[1] for item in recent_lows[-2:]]
    bullish_structure = high_values[-1] > high_values[-2] and low_values[-1] > low_values[-2]
    bearish_structure = high_values[-1] < high_values[-2] and low_values[-1] < low_values[-2]
    market_structure = "BULLISH" if bullish_structure else ("BEARISH" if bearish_structure else "RANGE_OR_MIXED")

    atr = calculate_atr(df)
    if atr <= 0:
        return {
            "signal": "WAIT",
            "structure": "NONE",
            "market_structure": market_structure,
            "reason": "Не удалось рассчитать ATR для проверки пробоя",
            "diagnostic_reason_code": "ATR_NOT_AVAILABLE",
            "score": 0,
            "confirmed_swing_highs": int(len(recent_highs)),
            "confirmed_swing_lows": int(len(recent_lows)),
            "bullish_break_detected": False,
            "bearish_break_detected": False,
            **memory_base
        }

    buffer = max(atr * 0.03, abs(float(last["close"])) * 0.00001)
    bullish_break = bool(float(previous["close"]) <= high_level + buffer and float(last["close"]) > high_level + buffer)
    bearish_break = bool(float(previous["close"]) >= low_level - buffer and float(last["close"]) < low_level - buffer)

    common = {
        "market_structure": market_structure,
        "swing_high": float(high_level),
        "swing_low": float(low_level),
        "swing_high_age": int(len(df) - high_index),
        "swing_low_age": int(len(df) - low_index),
        "atr": float(atr),
        "break_buffer": float(buffer),
        "confirmed_swing_highs": int(len(recent_highs)),
        "confirmed_swing_lows": int(len(recent_lows)),
        "bullish_break_detected": bool(bullish_break),
        "bearish_break_detected": bool(bearish_break),
        "previous_close": float(previous["close"]),
        "last_close": float(last["close"]),
        "last_candle_time": str(df.index[-1]),
        "swing_high_time": str(df.index[high_index]),
        "swing_low_time": str(df.index[low_index]),
        "bullish_break_threshold": float(high_level + buffer),
        "bearish_break_threshold": float(low_level - buffer),
        "previous_at_or_below_bull_threshold": bool(float(previous["close"]) <= high_level + buffer),
        "last_above_bull_threshold": bool(float(last["close"]) > high_level + buffer),
        "previous_at_or_above_bear_threshold": bool(float(previous["close"]) >= low_level - buffer),
        "last_below_bear_threshold": bool(float(last["close"]) < low_level - buffer),
        "close_minus_bull_threshold": float(float(last["close"]) - (high_level + buffer)),
        "close_minus_bear_threshold": float(float(last["close"]) - (low_level - buffer)),
    }

    event = _find_recent_m15_break(df, swing_highs, swing_lows)
    if event is None:
        return {
            "signal": "WAIT",
            "structure": "NONE",
            "reason": "Нет актуального BOS/CHoCH за последние 8 закрытых M15 свечей",
            "diagnostic_reason_code": "NO_RECENT_CONFIRMED_CROSS",
            "score": 0,
            **common,
            **memory_base,
        }

    memory = {
        "memory_window_bars": M15_MEMORY_BARS,
        "memory_status": event["status"],
        "event_age_bars": event["age_bars"],
        "event_candle_time": event["event_candle_time"],
        "event_level": event["level"],
        "event_break_threshold": event["threshold"],
        "market_structure_at_event": event["market_structure_at_event"],
        "event_invalidation_time": event["invalidation_time"],
        "event_atr": event["event_atr"],
        "event_buffer": event["event_buffer"],
        "event_close": event["event_close"],
        "memory_bars_remaining": max(0, M15_MEMORY_BARS - event["age_bars"]),
    }

    if event["signal"] == "WAIT":
        reason = (
            "Последний подтвержденный BOS/CHoCH отменен закрытием за пробитым уровнем"
            if event["status"] == "INVALIDATED"
            else "Противоречивые пробои на одной M15 свече"
        )
        return {
            "signal": "WAIT",
            "structure": "NONE",
            "reason": reason,
            "diagnostic_reason_code": event["reason_code"],
            "score": 0,
            **common,
            **memory,
        }

    direction = event["signal"]
    structure = event["structure"]
    label = "Бычий" if direction == "CALL" else "Медвежий"
    reason = f"{label} {structure}: подтвержденный пробой M15"
    if event["age_bars"] > 0:
        reason += f" сохраняется {event['age_bars']} закрытых свечей"

    return {
        "signal": direction,
        "structure": structure,
        "reason": reason,
        "diagnostic_reason_code": event["reason_code"],
        "score": 25,
        "level": float(event["level"]),
        **common,
        **memory,
    }

# ==================================================
# M5: LIQUIDITY SWEEP
# ==================================================

def detect_liquidity_sweep(df):
    swing_highs, swing_lows = find_confirmed_swings(df)
    last = df.iloc[-1]
    atr = calculate_atr(df)

    if atr <= 0 or len(df) < 30:
        return False, False

    bullish = False
    bearish = False

    if swing_lows:
        index, level = swing_lows[-1]
        recent_enough = len(df) - index <= 30

        bullish = bool(
            recent_enough
            and float(last["low"]) < level - atr * 0.03
            and float(last["close"]) > level
            and float(last["close"]) > float(last["open"])
        )

    if swing_highs:
        index, level = swing_highs[-1]
        recent_enough = len(df) - index <= 30

        bearish = bool(
            recent_enough
            and float(last["high"]) > level + atr * 0.03
            and float(last["close"]) < level
            and float(last["close"]) < float(last["open"])
        )

    return bool(bullish), bool(bearish)


# ==================================================
# M5: FAIR VALUE GAP
# ==================================================

def detect_fvg(df):
    if len(df) < 20:
        return "WAIT"

    atr = calculate_atr(df)
    if atr <= 0:
        return "WAIT"

    start = max(2, len(df) - 10)

    for i in range(len(df) - 1, start - 1, -1):
        first = df.iloc[i - 2]
        middle = df.iloc[i - 1]
        third = df.iloc[i]

        body = abs(float(middle["close"] - middle["open"]))

        bullish_gap = float(third["low"] - first["high"])

        if (
            bullish_gap >= atr * 0.05
            and float(middle["close"]) > float(middle["open"])
            and body >= atr * 0.5
        ):
            lower = float(first["high"])
            upper = float(third["low"])
            later = df.iloc[i + 1:]

            fully_filled = (
                not later.empty
                and float(later["low"].min()) <= lower
            )

            price = float(df["close"].iloc[-1])
            near_zone = (
                price >= lower - atr * 0.05
                and price <= upper + atr * 0.25
            )

            if not fully_filled and near_zone:
                return "CALL"

        bearish_gap = float(first["low"] - third["high"])

        if (
            bearish_gap >= atr * 0.05
            and float(middle["close"]) < float(middle["open"])
            and body >= atr * 0.5
        ):
            lower = float(third["high"])
            upper = float(first["low"])
            later = df.iloc[i + 1:]

            fully_filled = (
                not later.empty
                and float(later["high"].max()) >= upper
            )

            price = float(df["close"].iloc[-1])
            near_zone = (
                price <= upper + atr * 0.05
                and price >= lower - atr * 0.25
            )

            if not fully_filled and near_zone:
                return "PUT"

    return "WAIT"


# ==================================================
# M5: ORDER BLOCK
# ==================================================

def detect_order_block(df):
    if len(df) < 30:
        return "WAIT"

    atr = calculate_atr(df)
    if atr <= 0:
        return "WAIT"

    last = df.iloc[-1]

    for i in range(
        len(df) - 4,
        max(5, len(df) - 15),
        -1
    ):
        candle = df.iloc[i]
        following = df.iloc[i + 1:min(i + 4, len(df))]
        previous = df.iloc[max(0, i - 5):i]

        if following.empty or previous.empty:
            continue

        previous_high = float(previous["high"].max())
        previous_low = float(previous["low"].min())

        max_following_body = float(
            (following["close"] - following["open"]).abs().max()
        )

        bullish_ob = (
            float(candle["close"]) < float(candle["open"])
            and float(following["close"].max()) > previous_high
            and max_following_body >= atr * 0.7
        )

        bearish_ob = (
            float(candle["close"]) > float(candle["open"])
            and float(following["close"].min()) < previous_low
            and max_following_body >= atr * 0.7
        )

        zone_low = float(candle["low"])
        zone_high = float(candle["high"])

        overlaps = (
            float(last["high"]) >= zone_low
            and float(last["low"]) <= zone_high
        )

        distance = min(
            abs(float(last["close"]) - zone_low),
            abs(float(last["close"]) - zone_high)
        )

        near_zone = distance <= atr * 0.15

        if overlaps or near_zone:
            if bullish_ob and not bearish_ob:
                return "CALL"
            if bearish_ob and not bullish_ob:
                return "PUT"

    return "WAIT"


# ==================================================
# M5: DIAGNOSTICS ONLY (do not participate in scoring)
# ==================================================

def _diagnose_m5_sweep(df, atr):
    last = df.iloc[-1]
    highs, lows = find_confirmed_swings(df)
    valid_history = bool(atr > 0 and len(df) >= 30)

    def explain(side, swings):
        if not valid_history:
            return {"eligible": False, "reason": "INSUFFICIENT_HISTORY_OR_ATR"}
        if not swings:
            return {"eligible": False, "reason": "NO_CONFIRMED_SWING"}
        index, level = swings[-1]
        age = len(df) - index  # same age convention as signal detector
        recent = age <= 30
        if side == "bullish":
            wick_threshold = float(level - atr * 0.03)
            wick_pass = bool(float(last["low"]) < wick_threshold)
            recovered = bool(float(last["close"]) > level)
            candle_direction_pass = bool(float(last["close"]) > float(last["open"]))
            wick_price = float(last["low"])
        else:
            wick_threshold = float(level + atr * 0.03)
            wick_pass = bool(float(last["high"]) > wick_threshold)
            recovered = bool(float(last["close"]) < level)
            candle_direction_pass = bool(float(last["close"]) < float(last["open"]))
            wick_price = float(last["high"])
        missing = []
        if not recent:
            missing.append("SWING_OLDER_THAN_30_BARS")
        if not wick_pass:
            missing.append("NO_WICK_BEYOND_SWING_BUFFER")
        if not recovered:
            missing.append("CLOSE_DID_NOT_RECLAIM_SWING")
        if not candle_direction_pass:
            missing.append("CANDLE_DIRECTION_NOT_CONFIRMED")
        return {
            "eligible": True,
            "swing_level": float(level),
            "swing_time": str(df.index[index]),
            "swing_age_bars": int(age),
            "swing_recent": bool(recent),
            "wick_price": wick_price,
            "required_wick_threshold": wick_threshold,
            "wick_condition_pass": wick_pass,
            "close_reclaims_level": recovered,
            "candle_direction_pass": candle_direction_pass,
            "confirmed": bool(recent and wick_pass and recovered and candle_direction_pass),
            "failed_checks": missing
        }

    return {
        "bullish": explain("bullish", lows),
        "bearish": explain("bearish", highs),
        "required_wick_buffer": float(atr * 0.03) if atr > 0 else None,
    }


def _diagnose_m5_fvg(df, atr):
    result = {
        "lookback_candles": 10,
        "minimum_gap_size": float(atr * 0.05) if atr > 0 else None,
        "minimum_middle_body": float(atr * 0.5) if atr > 0 else None,
        "bullish": {"valid_patterns": 0, "filled_patterns": 0, "outside_zone": 0, "latest_pattern": None},
        "bearish": {"valid_patterns": 0, "filled_patterns": 0, "outside_zone": 0, "latest_pattern": None},
        "detected_signal": "WAIT",
    }
    if len(df) < 20 or atr <= 0:
        result["reason"] = "INSUFFICIENT_HISTORY_OR_ATR"
        return result

    start = max(2, len(df) - 10)
    price = float(df["close"].iloc[-1])
    # Same candle triples, order and thresholds as detect_fvg().
    for i in range(len(df) - 1, start - 1, -1):
        first, middle, third = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
        body = abs(float(middle["close"] - middle["open"]))
        for direction in ("bullish", "bearish"):
            if direction == "bullish":
                gap = float(third["low"] - first["high"])
                middle_direction = bool(float(middle["close"]) > float(middle["open"]))
                lower = float(first["high"])
                upper = float(third["low"])
                zone_min, zone_max = lower - atr * 0.05, upper + atr * 0.25
            else:
                gap = float(first["low"] - third["high"])
                middle_direction = bool(float(middle["close"]) < float(middle["open"]))
                lower = float(third["high"])
                upper = float(first["low"])
                zone_min, zone_max = lower - atr * 0.25, upper + atr * 0.05
            if not (gap >= atr * 0.05 and middle_direction and body >= atr * 0.5):
                continue
            later = df.iloc[i + 1:]
            if direction == "bullish":
                filled = bool(not later.empty and float(later["low"].min()) <= lower)
            else:
                filled = bool(not later.empty and float(later["high"].max()) >= upper)
            near = bool(zone_min <= price <= zone_max)
            bucket = result[direction]
            bucket["valid_patterns"] += 1
            if filled:
                bucket["filled_patterns"] += 1
            elif not near:
                bucket["outside_zone"] += 1
            pattern = {
                "formation_time": str(df.index[i]),
                "age_bars": int(len(df) - 1 - i),
                "gap_size": float(gap),
                "zone_low": float(lower),
                "zone_high": float(upper),
                "allowed_price_min": float(zone_min),
                "allowed_price_max": float(zone_max),
                "current_price": price,
                "fully_filled": filled,
                "price_in_entry_zone": near,
                "active": bool(not filled and near),
                "distance_to_entry_zone": float(max(zone_min - price, price - zone_max, 0.0)),
            }
            if bucket["latest_pattern"] is None:
                bucket["latest_pattern"] = pattern
            if not filled and near and result["detected_signal"] == "WAIT":
                result["detected_signal"] = "CALL" if direction == "bullish" else "PUT"
                result["selected_pattern"] = {"direction": direction, **pattern}
    if result["detected_signal"] == "WAIT":
        if not result["bullish"]["valid_patterns"] and not result["bearish"]["valid_patterns"]:
            result["reason"] = "NO_VALID_GAP_WITH_MOMENTUM_IN_LAST_10_BARS"
        else:
            result["reason"] = "GAPS_FILLED_OR_PRICE_OUTSIDE_ENTRY_ZONES"
    else:
        result["reason"] = "ACTIVE_FVG_FOUND"
    return result


def _diagnose_m5_order_block(df, atr):
    result = {
        "lookback_candles": 15,
        "minimum_following_body": float(atr * 0.7) if atr > 0 else None,
        "maximum_zone_distance": float(atr * 0.15) if atr > 0 else None,
        "bullish": {"valid_patterns": 0, "zone_revisits": 0, "latest_pattern": None},
        "bearish": {"valid_patterns": 0, "zone_revisits": 0, "latest_pattern": None},
        "detected_signal": "WAIT",
    }
    if len(df) < 30 or atr <= 0:
        result["reason"] = "INSUFFICIENT_HISTORY_OR_ATR"
        return result
    last = df.iloc[-1]
    close_price = float(last["close"])
    # Match the candidate window and order in detect_order_block().
    for i in range(len(df) - 4, max(5, len(df) - 15), -1):
        candle = df.iloc[i]
        following = df.iloc[i + 1:min(i + 4, len(df))]
        previous = df.iloc[max(0, i - 5):i]
        if following.empty or previous.empty:
            continue
        previous_high = float(previous["high"].max())
        previous_low = float(previous["low"].min())
        max_body = float((following["close"] - following["open"]).abs().max())
        bullish_ob = bool(
            float(candle["close"]) < float(candle["open"])
            and float(following["close"].max()) > previous_high
            and max_body >= atr * 0.7
        )
        bearish_ob = bool(
            float(candle["close"]) > float(candle["open"])
            and float(following["close"].min()) < previous_low
            and max_body >= atr * 0.7
        )
        zone_low, zone_high = float(candle["low"]), float(candle["high"])
        overlaps = bool(float(last["high"]) >= zone_low and float(last["low"]) <= zone_high)
        distance = min(abs(close_price - zone_low), abs(close_price - zone_high))
        near = bool(distance <= atr * 0.15)
        for direction, formed in (("bullish", bullish_ob), ("bearish", bearish_ob)):
            if not formed:
                continue
            bucket = result[direction]
            bucket["valid_patterns"] += 1
            if overlaps or near:
                bucket["zone_revisits"] += 1
            pattern = {
                "formation_time": str(df.index[i]),
                "age_bars": int(len(df) - 1 - i),
                "zone_low": zone_low,
                "zone_high": zone_high,
                "previous_structure_high": previous_high,
                "previous_structure_low": previous_low,
                "max_following_body": max_body,
                "last_candle_overlaps_zone": overlaps,
                "close_near_zone": near,
                "distance_to_zone_boundary": float(distance),
                "entry_condition_pass": bool(overlaps or near),
            }
            if bucket["latest_pattern"] is None:
                bucket["latest_pattern"] = pattern
            if (overlaps or near) and result["detected_signal"] == "WAIT":
                result["detected_signal"] = "CALL" if direction == "bullish" else "PUT"
                result["selected_pattern"] = {"direction": direction, **pattern}
    if result["detected_signal"] != "WAIT":
        result["reason"] = "VALID_OB_AND_ZONE_RETEST"
    elif not result["bullish"]["valid_patterns"] and not result["bearish"]["valid_patterns"]:
        result["reason"] = "NO_ORDER_BLOCK_PATTERN_IN_CANDIDATE_WINDOW"
    else:
        result["reason"] = "PRICE_NOT_IN_ORDER_BLOCK_ZONE"
    return result


def diagnose_m5(df, sweep_call, sweep_put, fvg_signal, ob_signal):
    """Information only. Never changes CALL, PUT, WAIT or scores."""
    atr = calculate_atr(df)
    if df is None or df.empty:
        return {"reason": "NO_DATA"}
    sweep = _diagnose_m5_sweep(df, atr)
    fvg = _diagnose_m5_fvg(df, atr)
    ob = _diagnose_m5_order_block(df, atr)
    return {
        "candle_time": str(df.index[-1]),
        "m5_close": float(df["close"].iloc[-1]),
        "atr": float(atr),
        "liquidity_sweep": sweep,
        "fvg": fvg,
        "order_block": ob,
        "consistency_checks": {
            "sweep_bullish_matches": bool(sweep["bullish"].get("confirmed", False) == sweep_call),
            "sweep_bearish_matches": bool(sweep["bearish"].get("confirmed", False) == sweep_put),
            "fvg_matches": bool(fvg["detected_signal"] == fvg_signal),
            "order_block_matches": bool(ob["detected_signal"] == ob_signal),
        }
    }


# ==================================================
# M5: COMBINED SETUP
# ==================================================

def analyze_m5(df, include_diagnostics=True):
    sweep_call, sweep_put = detect_liquidity_sweep(df)
    fvg_signal = detect_fvg(df)
    ob_signal = detect_order_block(df)

    call_points = 0
    put_points = 0

    if sweep_call:
        call_points += 20
    if sweep_put:
        put_points += 20
    if fvg_signal == "CALL":
        call_points += 15
    if fvg_signal == "PUT":
        put_points += 15
    if ob_signal == "CALL":
        call_points += 15
    if ob_signal == "PUT":
        put_points += 15

    edge = abs(call_points - put_points)

    if call_points > put_points and edge >= MIN_M5_SCORE_EDGE:
        signal = "CALL"
        score = call_points
    elif put_points > call_points and edge >= MIN_M5_SCORE_EDGE:
        signal = "PUT"
        score = put_points
    else:
        signal = "WAIT"
        score = 0

    if call_points > 0 and put_points > 0:
        reason = (
            "Конфликт условий M5: "
            "недостаточное преимущество одной стороны"
            if signal == "WAIT"
            else "M5: одна сторона имеет достаточное преимущество"
        )
    else:
        reason = "Анализ Sweep, FVG и Order Block"

    return {
        "signal": signal,
        "reason": reason,
        "liquidity_sweep": {
            "bullish": bool(sweep_call),
            "bearish": bool(sweep_put)
        },
        "fvg": fvg_signal,
        "order_block": ob_signal,
        "score": int(score),
        "details": {
            "sweep_call_points": 20 if sweep_call else 0,
            "sweep_put_points": 20 if sweep_put else 0,
            "fvg_call_points": 15 if fvg_signal == "CALL" else 0,
            "fvg_put_points": 15 if fvg_signal == "PUT" else 0,
            "ob_call_points": 15 if ob_signal == "CALL" else 0,
            "ob_put_points": 15 if ob_signal == "PUT" else 0,
            "call_points_total": int(call_points),
            "put_points_total": int(put_points),
            "directional_edge": int(edge),
            "minimum_edge_required": MIN_M5_SCORE_EDGE
        },
        **({
            "diagnostics": diagnose_m5(
                df, sweep_call, sweep_put, fvg_signal, ob_signal
            )
        } if include_diagnostics else {})
    }


# ==================================================
# M1: ENTRY CONFIRMATION
# ==================================================

def analyze_m1(df):
    last = df.iloc[-1]
    recent = df.iloc[-5:-1]
    atr = calculate_atr(df)

    if recent.empty or atr <= 0:
        return {
            "signal": "WAIT",
            "reason": "Недостаточно данных для подтверждения",
            "score": 0,
            "breakout_call": False,
            "breakout_put": False,
            "body_filter_pass": False,
            "range_filter_pass": False,
            "failed_checks": ["NO_RECENT_CANDLES_OR_INVALID_ATR"]
        }

    body = abs(float(last["close"] - last["open"]))
    candle_range = float(last["high"] - last["low"])

    if candle_range <= 0:
        return {
            "signal": "WAIT",
            "reason": "Свеча не имеет диапазона",
            "score": 0,
            "breakout_call": False,
            "breakout_put": False,
            "body_filter_pass": False,
            "range_filter_pass": False,
            "failed_checks": ["ZERO_CANDLE_RANGE"]
        }

    body_ratio = body / candle_range
    normal_range = candle_range <= atr * 2.5
    strong_body = body >= atr * 0.2 and body_ratio >= 0.35

    # Исходные формулы пробоя сохранены без изменений.
    bullish_breakout = bool(
        float(last["close"]) > float(last["open"])
        and float(last["close"]) > float(recent["high"].max()) + atr * 0.03
    )
    bearish_breakout = bool(
        float(last["close"]) < float(last["open"])
        and float(last["close"]) < float(recent["low"].min()) - atr * 0.03
    )

    bullish = bool(bullish_breakout and strong_body and normal_range)
    bearish = bool(bearish_breakout and strong_body and normal_range)

    close_price = float(last["close"])
    open_price = float(last["open"])
    recent_high = float(recent["high"].max())
    recent_low = float(recent["low"].min())
    call_threshold = float(recent_high + atr * 0.03)
    put_threshold = float(recent_low - atr * 0.03)

    failed_checks = []
    if not bullish_breakout and not bearish_breakout:
        failed_checks.append("NO_FOUR_CANDLE_BREAKOUT")
    if body < atr * 0.2:
        failed_checks.append("BODY_BELOW_MINIMUM_ATR")
    if body_ratio < 0.35:
        failed_checks.append("BODY_RATIO_BELOW_0_35")
    if not normal_range:
        failed_checks.append("CANDLE_RANGE_TOO_LARGE")

    diagnostics = {
        "breakout_call": bullish_breakout,
        "breakout_put": bearish_breakout,
        "body_filter_pass": bool(strong_body),
        "range_filter_pass": bool(normal_range),
        "candle_range_atr": round(candle_range / atr, 3),
        "body_atr": round(body / atr, 3),
        "body_ratio": round(body_ratio, 3),
        "m1_candle_time": str(df.index[-1]),
        "open": open_price,
        "close": close_price,
        "atr": float(atr),
        "previous_4_high": recent_high,
        "previous_4_low": recent_low,
        "call_breakout_threshold": call_threshold,
        "put_breakout_threshold": put_threshold,
        "close_minus_call_threshold": float(close_price - call_threshold),
        "close_minus_put_threshold": float(close_price - put_threshold),
        "body_size": float(body),
        "minimum_body_size": float(atr * 0.2),
        "minimum_body_ratio": 0.35,
        "max_normal_candle_range": float(atr * 2.5),
        "failed_checks": failed_checks
    }

    if bullish:
        return {
            "signal": "CALL",
            "reason": (
                "Бычий пробой максимума четырех свечей "
                "с фильтром тела и размера свечи"
            ),
            "score": 10,
            **diagnostics
        }

    if bearish:
        return {
            "signal": "PUT",
            "reason": (
                "Медвежий пробой минимума четырех свечей "
                "с фильтром тела и размера свечи"
            ),
            "score": 10,
            **diagnostics
        }

    return {
        "signal": "WAIT",
        "reason": "Нет подтверждения пробоем на M1 или свеча слишком слабая",
        "score": 0,
        **diagnostics
    }

# ==================================================
# MULTI-TIMEFRAME ENGINE
# ==================================================

def analyze_multi_timeframe(data, include_m5_diagnostics=True):
    h1 = analyze_h1(data["1h"])
    m15 = analyze_m15(data["15min"])
    m5 = analyze_m5(data["5min"], include_diagnostics=include_m5_diagnostics)
    m1 = analyze_m1(data["1min"])

    components = {
        "H1": h1,
        "M15": m15,
        "M5": m5,
        "M1": m1
    }

    directions = [
        h1["signal"],
        m15["signal"],
        m5["signal"],
        m1["signal"]
    ]

    call_score = 0
    put_score = 0

    if h1["signal"] == "CALL":
        call_score += 20
    elif h1["signal"] == "PUT":
        put_score += 20

    if m15["signal"] == "CALL":
        call_score += 25
    elif m15["signal"] == "PUT":
        put_score += 25

    if m5["signal"] == "CALL":
        call_score += m5["score"]
    elif m5["signal"] == "PUT":
        put_score += m5["score"]

    if m1["signal"] == "CALL":
        call_score += 10
    elif m1["signal"] == "PUT":
        put_score += 10

    final_signal = "WAIT"
    reason = "Не выполнены обязательные условия входа"

    if all(signal == "CALL" for signal in directions) and call_score >= MIN_SCORE:
        final_signal = "CALL"
        reason = "Все таймфреймы подтвердили бычий сетап"

    elif all(signal == "PUT" for signal in directions) and put_score >= MIN_SCORE:
        final_signal = "PUT"
        reason = "Все таймфреймы подтвердили медвежий сетап"

    elif h1["signal"] == "WAIT":
        reason = "Ожидание: H1 не определил направление"

    elif m15["signal"] == "WAIT":
        reason = "Ожидание: M15 не подтвердил BOS или CHoCH"

    elif m5["signal"] == "WAIT":
        reason = "Ожидание: M5 не подтвердил торговую модель"

    elif m1["signal"] == "WAIT":
        reason = "Ожидание: M1 не подтвердил точку входа"

    elif len(set(directions)) > 1:
        reason = "Ожидание: направления таймфреймов противоречат друг другу"

    elif max(call_score, put_score) < MIN_SCORE:
        reason = "Ожидание: недостаточно баллов"

    return {
        "signal": final_signal,
        "reason": reason,
        "score": {
            "CALL": int(call_score),
            "PUT": int(put_score),
            "minimum_required": MIN_SCORE
        },
        "alignment": {
            "H1": h1["signal"],
            "M15": m15["signal"],
            "M5": m5["signal"],
            "M1": m1["signal"],
            "all_timeframes_aligned": len(set(directions)) == 1 and directions[0] in ("CALL", "PUT")
        },
        "analysis": components,
        "decision_diagnostics": {
            "CALL": {
                "blocking_timeframes": [
                    tf for tf, component in components.items()
                    if component["signal"] != "CALL"
                ],
                "score_shortfall": max(0, MIN_SCORE - int(call_score))
            },
            "PUT": {
                "blocking_timeframes": [
                    tf for tf, component in components.items()
                    if component["signal"] != "PUT"
                ],
                "score_shortfall": max(0, MIN_SCORE - int(put_score))
            },
            "all_timeframes_required": True,
            "minimum_score_required": MIN_SCORE
        }
    }


# ==================================================
# M1 EXPIRY ALIGNMENT
# ==================================================

def _m1_candle_at_expiry(m1_df, expiry_at):
    """Return the *closed* M1 candle ending exactly at expiry_at.

    Twelve Data indexes candles by opening time. Never take the first candle
    opening *after* expiry: that would shift virtual/backtest outcomes by a minute.
    Return None when the precise candle is missing (weekend/data gap/history).
    The caller is responsible for ensuring input M1 candles are already closed.
    """
    expiry_at = pd.Timestamp(expiry_at)
    expected_open = expiry_at - TIMEFRAMES["1min"]
    if expected_open not in m1_df.index:
        return None
    row = m1_df.loc[expected_open]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return {
        "exit_time": expiry_at.isoformat(),
        "exit_candle_open_time": expected_open.isoformat(),
        "exit_price": float(row["close"]),
    }


# ==================================================
# VIRTUAL TRADE MANAGEMENT
# ==================================================

def settle_virtual_trades(pair, m1_df):
    for trade in VIRTUAL_TRADES:
        if trade["pair"] != pair or trade["status"] != "OPEN":
            continue

        expiry_at = pd.Timestamp(trade["expiry_at"])

        # Input only contains fully closed candles. Exact expiry required.
        if m1_df.empty or m1_df.index[-1] + TIMEFRAMES["1min"] < expiry_at:
            continue
        exit_data = _m1_candle_at_expiry(m1_df, expiry_at)
        if exit_data is None:
            # Candle missing: claiming a win/loss from the next candle is invalid.
            trade["status"] = "UNRESOLVED"
            trade["outcome"] = "EXPIRY_CANDLE_MISSING"
            continue

        exit_time = expiry_at
        exit_price = exit_data["exit_price"]
        entry_price = float(trade["entry_price"])

        if trade["signal"] == "CALL":
            if exit_price > entry_price:
                outcome = "WIN"
            elif exit_price < entry_price:
                outcome = "LOSS"
            else:
                outcome = "DRAW"
        else:
            if exit_price < entry_price:
                outcome = "WIN"
            elif exit_price > entry_price:
                outcome = "LOSS"
            else:
                outcome = "DRAW"

        trade["status"] = "CLOSED"
        trade["outcome"] = outcome
        trade["exit_price"] = exit_price
        trade["exit_time"] = exit_time.isoformat()
        trade["exit_candle_open_time"] = exit_data["exit_candle_open_time"]
        trade["price_change"] = round(exit_price - entry_price, 8)

        logger.info("Virtual trade settled: %s %s", pair, outcome)


def create_virtual_trade(pair, signal, candle_time, entry_price, timeframe):
    """Deprecated 2.4.16: never invent a past execution at candle close.

    Keep the signature for compatibility with older integrations; no fills
    or outcomes may be created without an observed DEMO broker entry.
    """
    return None


# ==================================================
# SIGNAL HISTORY
# ==================================================

def save_signal_history(pair, result, candle_time, price, requested_timeframe):
    entry = {
        "pair": pair,
        "signal": result["signal"],
        "reason": result["reason"],
        "price": float(price),
        "candle_time": candle_time,
        "requested_timeframe": requested_timeframe,
        "score": result["score"],
        "strategy_version": VERSION,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat()
    }

    SIGNAL_HISTORY.append(entry)
    return entry


# ==================================================
# LIVE DATA FRESHNESS (NO LOOK-AHEAD, NO RETROSPECTIVE EXECUTIONS)
# ==================================================

def _live_data_freshness(market_data, analysis_at_utc, observed_at_utc):
    """How old were the last fully closed candles when the analysis was observed?

    Uses the actual END of each candle, not its Twelve Data opening timestamp.
    H1/M15/M5 are contextual; only M1 freshness gates a 1-minute signal.
    No price or fill is reconstructed from a past candle after the fact.
    """
    analysis_at = pd.Timestamp(analysis_at_utc).tz_convert("UTC")
    observed_at = pd.Timestamp(observed_at_utc).tz_convert("UTC")
    candles = {}
    for tf in ANALYSIS_TIMEFRAMES:
        last_open = pd.Timestamp(market_data[tf].index[-1]).tz_convert("UTC")
        last_close = last_open + TIMEFRAMES[tf]
        candles[tf] = {
            "last_candle_open_utc": last_open.isoformat(),
            "last_candle_close_utc": last_close.isoformat(),
            "age_seconds": round(float((observed_at - last_close).total_seconds()), 3),
        }

    m1_close = pd.Timestamp(candles["1min"]["last_candle_close_utc"])
    age_seconds = float((observed_at - m1_close).total_seconds())
    if age_seconds < 0:
        status = "NOT_CLOSED"
        reason = "M1 candle has not closed at observation time"
    elif age_seconds > PAPER_MAX_SIGNAL_AGE_SECONDS:
        status = "STALE"
        reason = (
            f"M1 signal candle is {age_seconds:.1f}s old; "
            f"maximum {PAPER_MAX_SIGNAL_AGE_SECONDS}s"
        )
    else:
        status = "FRESH"
        reason = "M1 candle is recently closed"

    return {
        "status": status,
        "reason": reason,
        "analysis_at_utc": analysis_at.isoformat(),
        "observed_at_utc": observed_at.isoformat(),
        "signal_available_at_utc": m1_close.isoformat(),
        "signal_age_seconds": round(age_seconds, 3),
        "max_signal_age_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "candles": candles,
    }


# ==================================================
# BOUNDED M1 BAR REFRESH (ONLY WHILE A FRESH SIGNAL IS STILL POSSIBLE)
# ==================================================

def _refresh_missing_m1_bar(pair, market_data, analysis_at_utc):
    """Retry only the missing closed M1 bar; never reuse unfinished candles.

    The shared analysis cutoff stays fixed. A refresh only supplies a candle
    which had already closed at the start of the initial four-timeframe scan.
    Requests are capped to fit the existing 30s cron-job.org HTTP timeout.
    """
    import time as _time

    initial = market_data["1min"]
    initial_open = pd.Timestamp(initial.index[-1])
    as_of = pd.Timestamp(analysis_at_utc).tz_convert("UTC")
    cutoff = as_of - TIMEFRAMES["1min"] - timedelta(seconds=CANDLE_SAFETY_SECONDS)
    expected_open = cutoff.floor("min")
    expected_close = expected_open + TIMEFRAMES["1min"]
    # Leave a few seconds to evaluate MTF, persist the scan and respond.
    deadline = expected_close + timedelta(
        seconds=PAPER_MAX_SIGNAL_AGE_SECONDS - M1_RETRY_SAFETY_MARGIN_SECONDS
    )
    meta = {
        "enabled": bool(M1_RETRY_ENABLED),
        "initial_latest_closed_open_utc": initial_open.isoformat(),
        "expected_latest_closed_open_utc": expected_open.isoformat(),
        "attempts": 0,
        "history": [],
        "updated": False,
        "stop_reason": None,
    }
    if initial_open >= expected_open:
        meta["stop_reason"] = "ALREADY_LATEST_CLOSED_BAR"
        return meta
    if not M1_RETRY_ENABLED:
        meta["stop_reason"] = "RETRY_DISABLED"
        return meta

    for i in range(M1_RETRY_MAX_ATTEMPTS):
        seconds_left = (deadline - pd.Timestamp.now(tz="UTC")).total_seconds()
        # Avoid an expensive call once it cannot complete before expiry.
        if seconds_left < M1_RETRY_WAIT_SECONDS + 1.0:
            meta["stop_reason"] = "FRESHNESS_DEADLINE_NEAR"
            break
        _time.sleep(M1_RETRY_WAIT_SECONDS)
        try:
            candidate = get_market_data(pair, "1min", as_of_utc=as_of)
        except HTTPException as exc:
            # A transient provider failure on a retry must never erase the
            # already valid initial snapshot or create a false signal.
            meta["history"].append({
                "attempt": i + 1,
                "result": "API_RATE_LIMITED" if exc.status_code == 429 else "RETRY_FAILED",
                "http_status": exc.status_code,
            })
            if exc.status_code == 429:
                meta["stop_reason"] = "API_RATE_LIMITED"
                meta["rate_limit_reason"] = (
                    exc.detail.get("reason", "LOCAL_MINUTE_BUDGET")
                    if isinstance(exc.detail, dict) else "LOCAL_MINUTE_BUDGET"
                )
                break
            continue
        candidate_open = pd.Timestamp(candidate.index[-1])
        provider_diag = candidate.attrs.get("live_provider_diagnostics", {})
        meta["attempts"] += 1
        meta["history"].append({
            "attempt": i + 1,
            "latest_closed_open_utc": candidate_open.isoformat(),
            "provider_raw_latest_open_utc": provider_diag.get("raw_latest_open_utc"),
            "provider_diagnosis": provider_diag.get("diagnosis"),
        })
        if candidate_open > pd.Timestamp(market_data["1min"].index[-1]):
            market_data["1min"] = candidate
            meta["updated"] = True
        if candidate_open >= expected_open:
            meta["stop_reason"] = "EXPECTED_BAR_RECOVERED"
            break
    if meta["stop_reason"] is None:
        meta["stop_reason"] = "RETRIES_EXHAUSTED"
    return meta


# ==================================================
# v2.4.19 — READ-ONLY LIVE DIAGNOSTICS; STRATEGY UNCHANGED
# ==================================================

def _live_fetch_pipeline_diagnostics(analysis_at, observed_at, data,
                                    initial_m1_diag, final_m1_diag, retry_audit):
    """Report timestamps without re-requesting any candle or adding credits."""
    analysis_at = pd.Timestamp(analysis_at).tz_convert("UTC")
    observed_at = pd.Timestamp(observed_at).tz_convert("UTC")
    per_tf = {}
    for tf in LIVE_FETCH_TIMEFRAMES:
        diag = data[tf].attrs.get("live_provider_diagnostics") or {}
        request_at = diag.get("request_started_at_utc")
        response_at = diag.get("response_received_at_utc")
        duration_ms = None
        if request_at and response_at:
            duration_ms = round(float((pd.Timestamp(response_at) - pd.Timestamp(request_at)).total_seconds() * 1000), 1)
        per_tf[tf] = {
            "last_closed_open_utc": pd.Timestamp(data[tf].index[-1]).isoformat(),
            "request_started_at_utc": request_at,
            "response_received_at_utc": response_at,
            "provider_elapsed_ms": duration_ms,
            "provider_diagnosis": diag.get("diagnosis"),
        }
    return {
        "fetch_order": list(LIVE_FETCH_TIMEFRAMES),
        "m1_priority": True,
        "shared_analysis_at_utc": analysis_at.isoformat(),
        "observed_at_utc": observed_at.isoformat(),
        "pipeline_elapsed_ms": round(float((observed_at - analysis_at).total_seconds() * 1000), 1),
        "m1_initial_provider_diagnostics": initial_m1_diag,
        "m1_final_provider_diagnostics": final_m1_diag,
        "m1_refresh_attempts": int(retry_audit.get("attempts", 0)),
        "m1_refresh_stop_reason": retry_audit.get("stop_reason"),
        "per_timeframe": per_tf,
        "note": "Provider timing is measured at Render, not exchange or broker execution time.",
    }


def _live_decision_audit(signal_data):
    """A compact interpretation of the original raw multi-timeframe decision.

    This is read-only. It MUST NOT modify the score, direction or freshness gate.
    """
    analysis = signal_data.get("analysis") or {}
    alignment = signal_data.get("alignment") or {}
    score = signal_data.get("score") or {}
    raw = signal_data.get("raw_signal_before_freshness_gate", signal_data.get("signal", "WAIT"))
    by_tf = {}
    for tf in ("H1", "M15", "M5", "M1"):
        component = analysis.get(tf) or {}
        by_tf[tf] = {"signal": str(component.get("signal", alignment.get(tf, "UNKNOWN"))),
                     "reason": component.get("reason")}
    wait_timeframes = [tf for tf, item in by_tf.items() if item["signal"] == "WAIT"]
    signals = [item["signal"] for item in by_tf.values()]
    if raw in ("CALL", "PUT"):
        primary = "SETUP_CONFIRMED"
    elif wait_timeframes:
        primary = wait_timeframes[0]
    elif len(set(signals)) > 1:
        primary = "DIRECTION_CONFLICT"
    else:
        primary = "INSUFFICIENT_SCORE"
    h1 = analysis.get("H1") or {}
    m15 = analysis.get("M15") or {}
    m5 = analysis.get("M5") or {}
    m1 = analysis.get("M1") or {}
    m5diag = m5.get("diagnostics") or {}
    return make_json_safe({
        "raw_signal": raw,
        "raw_reason": signal_data.get("raw_reason_before_freshness_gate", signal_data.get("reason")),
        "primary_blocker": primary,
        "wait_timeframes": wait_timeframes,
        "per_timeframe": by_tf,
        "score": {"CALL": score.get("CALL"), "PUT": score.get("PUT"),
                  "minimum_required": score.get("minimum_required", MIN_SCORE)},
        "h1": {"block_reason": h1.get("block_reason"),
               "close": h1.get("h1_close"), "ema20": h1.get("ema20"), "ema50": h1.get("ema50"),
               "close_minus_ema20": h1.get("close_minus_ema20"),
               "ema20_minus_ema50": h1.get("ema20_minus_ema50")},
        "m15": {"reason_code": m15.get("diagnostic_reason_code"),
                "memory_status": m15.get("memory_status"),
                "market_structure": m15.get("market_structure"),
                "event_age_bars": m15.get("event_age_bars")},
        "m5": {"sweep_bullish": (m5.get("liquidity_sweep") or {}).get("bullish"),
               "sweep_bearish": (m5.get("liquidity_sweep") or {}).get("bearish"),
               "fvg_reason": (m5diag.get("fvg") or {}).get("reason"),
               "ob_reason": (m5diag.get("order_block") or {}).get("reason")},
        "m1": {"breakout_call": m1.get("breakout_call"),
               "breakout_put": m1.get("breakout_put"),
               "failed_checks": m1.get("failed_checks", [])},
    })


# ==================================================
# v2.4.21 — ISOLATED M5 SHADOW OBSERVATIONS (PAPER ONLY)
# ==================================================
# Uses the EXACT SAME historical hypothesis function as v2.4.20.
# The sole data source is the live scan's already-downloaded H1/M15/M5/M1.
# No real, DEMO or retrospective broker fills are created.

def _shadow_joint_blocker_audit(baseline_parts, altered_parts, baseline_signal,
                                shadow_signal, baseline_score, shadow_score):
    """Read-only, one-change M5 joint blocker audit, using downloaded data only.

    Primary stage is a mutually exclusive funnel; joint blockers overlap.
    This is diagnostic evidence, NOT an executable recommendation.
    """
    ordered = ("H1", "M15", "M5", "M1")
    fallback_applied = (
        baseline_parts["M5"]["signal"] == "WAIT"
        and altered_parts["M5"]["signal"] in ("CALL", "PUT")
    )
    direction = altered_parts["M5"]["signal"] if fallback_applied else None
    per_tf = {}
    joint = []
    waits = []
    opposites = []
    for tf in ordered:
        item = altered_parts[tf]
        signal = str(item.get("signal", "UNKNOWN"))
        if direction is None:
            gate = "NOT_APPLICABLE"
        elif signal == "WAIT":
            gate = "WAIT"
            waits.append(tf)
            joint.append(f"{tf}_WAIT")
        elif signal in ("CALL", "PUT") and signal != direction:
            gate = "OPPOSITE"
            opposites.append(tf)
            joint.append(f"{tf}_OPPOSITE")
        elif signal == direction:
            gate = "ALIGNED"
        else:
            gate = "UNKNOWN"
            joint.append(f"{tf}_UNKNOWN")
        diag = item.get("diagnostics") or {}
        per_tf[tf] = {
            "signal": signal,
            "gate_vs_m5_fallback": gate,
            "reason": item.get("reason"),
        }
        if tf == "H1":
            per_tf[tf]["block_reason"] = item.get("block_reason")
        elif tf == "M15":
            per_tf[tf]["reason_code"] = item.get("diagnostic_reason_code")
            per_tf[tf]["memory_status"] = item.get("memory_status")
        elif tf == "M5":
            per_tf[tf]["original_signal"] = baseline_parts["M5"].get("signal")
            per_tf[tf]["fvg_reason"] = (diag.get("fvg") or {}).get("reason")
            per_tf[tf]["order_block_reason"] = (diag.get("order_block") or {}).get("reason")
        elif tf == "M1":
            per_tf[tf]["failed_checks"] = list(item.get("failed_checks") or [])

    threshold = int(MIN_SCORE)
    score_delta = {
        side: int(shadow_score.get(side, 0)) - int(baseline_score.get(side, 0))
        for side in ("CALL", "PUT")
    }
    if direction and not joint and int(shadow_score.get(direction, 0)) < threshold:
        joint.append("SCORE_BELOW_70")
    primary = _classify_evaluation_stage({"analysis": altered_parts, "signal": shadow_signal})
    # If the baseline and alternative are unchanged, this still reports what
    # would block the final signal, but it is not a fallback-attributed case.
    return make_json_safe({
        "schema": "v2.4.22_joint_shadow_blockers_v1",
        "fallback_applied": fallback_applied,
        "fallback_direction": direction,
        "baseline_raw_signal": baseline_signal,
        "alternative_raw_signal": shadow_signal,
        "baseline_score": {side: int(baseline_score.get(side, 0)) for side in ("CALL", "PUT")},
        "shadow_score": {side: int(shadow_score.get(side, 0)) for side in ("CALL", "PUT")},
        "score_delta": score_delta,
        "minimum_required": threshold,
        "primary_stage": primary,
        "joint_blockers": joint,
        "wait_timeframes": waits,
        "opposite_timeframes": opposites,
        "per_timeframe": per_tf,
        "all_timeframes_aligned_with_fallback": bool(direction) and not waits and not opposites,
        "read_only": True,
    })


def _shadow_m5_observation(base_result, market_data, freshness, observed_at_utc,
                           raw_signal, candle_time, reference_close):
    baseline_parts = base_result["analysis"]
    reconstructed, reconstructed_score = _research_decision(baseline_parts)
    live_score = base_result.get("score") or {}
    score_mismatch = (
        reconstructed_score["CALL"] != live_score.get("CALL")
        or reconstructed_score["PUT"] != live_score.get("PUT")
    )
    if reconstructed != raw_signal or score_mismatch:
        # Fail CLOSED on a logic mismatch: baseline remains untouched.
        logger.error("SHADOW_BASELINE_MISMATCH direction=%s/%s scores=%s/%s",
                     reconstructed, raw_signal, reconstructed_score, live_score)
        return {"variant": "m5_ema_trend_fallback", "status": "BASELINE_MISMATCH",
                "candidate": False, "reference_outcome_status": "UNAVAILABLE"}

    altered_parts = _research_variant_parts(
        baseline_parts, {"5min": market_data["5min"]}, "m5_ema_trend_fallback"
    )
    alternative, alternative_score = _research_decision(altered_parts)
    # Isolation guard: even a future research-code edit cannot silently change
    # H1/M15/M1 inside the M5-only shadow variant.
    if any(altered_parts[tf] != baseline_parts[tf] for tf in ("H1", "M15", "M1")):
        logger.error("SHADOW_COMPONENT_MISMATCH: non-M5 component was altered")
        return {"variant": "m5_ema_trend_fallback", "status": "SHADOW_COMPONENT_MISMATCH",
                "candidate": False, "reference_outcome_status": "UNAVAILABLE"}
    blocker_audit = _shadow_joint_blocker_audit(
        baseline_parts, altered_parts, raw_signal, alternative,
        reconstructed_score, alternative_score,
    )
    signal_available = pd.Timestamp(candle_time).tz_convert("UTC") + TIMEFRAMES["1min"]
    expiry_at = signal_available + TIMEFRAMES["1min"]
    age = float((pd.Timestamp(observed_at_utc) - signal_available).total_seconds())
    return make_json_safe({
        "variant": "m5_ema_trend_fallback",
        "hypothesis": "M5 EMA20/50 fallback only when original M5 is WAIT",
        "status": "OBSERVED",
        "baseline_raw_signal": raw_signal,
        "alternative_raw_signal": alternative,
        "baseline_m5_signal": baseline_parts["M5"]["signal"],
        "alternative_m5_signal": altered_parts["M5"]["signal"],
        "fallback_applied": baseline_parts["M5"]["signal"] == "WAIT" and altered_parts["M5"]["signal"] in ("CALL", "PUT"),
        "changed_decision_vs_baseline": alternative != raw_signal,
        "score": alternative_score,
        "blocker_audit_v2422": blocker_audit,
        "candidate": alternative in ("CALL", "PUT"),
        "signal_candle_open_utc": candle_time,
        "reference_entry_at_utc": signal_available.isoformat(),
        "reference_expiry_at_utc": expiry_at.isoformat(),
        "reference_entry_close": float(reference_close),
        "observed_at_utc": _paper_iso(observed_at_utc),
        "observed_age_seconds": round(age, 3),
        "eligible_freshness_initial": freshness.get("status") == "FRESH",
        "reference_outcome_status": "UNDETERMINED",
        "no_actual_entry_or_broker_execution": True,
    })


def _shadow_finalize_observation(observation, timing, expiry_timeframe):
    """Second freshness check; NEVER turn a stale scan into a shadow trade."""
    if not isinstance(observation, dict):
        return None
    item = dict(observation)
    if item.get("status") != "OBSERVED":
        item["eligible"] = False
        return item
    item["eligible"] = bool(
        expiry_timeframe == "1min"
        and item.get("candidate")
        and item.get("eligible_freshness_initial")
        and timing.get("status") == "FRESH"
        and timing.get("signal_age_seconds") is not None
        and 0 <= float(timing["signal_age_seconds"]) <= PAPER_MAX_SIGNAL_AGE_SECONDS
    )
    item["observed_age_seconds"] = timing.get("signal_age_seconds")
    # Classification for the audit is independent of trade eligibility:
    # a fresh WAIT must still count toward overlap statistics.
    age = timing.get("signal_age_seconds")
    item["freshness_at_scan_v2422"] = (
        "FRESH" if (
            item.get("eligible_freshness_initial")
            and timing.get("status") == "FRESH"
            and isinstance(age, (int, float))
            and 0 <= float(age) <= PAPER_MAX_SIGNAL_AGE_SECONDS
        ) else "STALE_OR_NOT_CLOSED"
    )
    item["reference_outcome_status"] = (
        "PENDING_REFERENCE_CLOSE" if item["eligible"]
        else "REJECTED_STALE" if item.get("candidate") and (
            timing.get("status") != "FRESH" or not item.get("eligible_freshness_initial")
        ) else "NOT_APPLICABLE_TIMEFRAME" if expiry_timeframe != "1min"
        else "NO_CANDIDATE"
    )
    return make_json_safe(item)


def _paper_shadow_settle_pending(pair, closed_m1):
    """Settle earlier fresh candidates from CLOSED M1 bars in the SAME scan.

    Only a hypothetical signal-close-to-next-close directional reference;
    the actual entry price 10–30s later is unobservable from M1 candles.
    All operations are idempotent; no Twelve Data calls or trade writes.
    """
    import json
    if not closed_m1:
        return 0
    closes = {_paper_iso(k): float(v) for k, v in closed_m1.items()}
    latest_open = max(pd.Timestamp(k) for k in closes)
    # Read recent rows that could still fall into the 150 M1 candles window.
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=4))
    count = 0
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT id, last_candles_json FROM paper_scan_runs
            WHERE pair=? AND scanned_at_utc>=?
              AND last_candles_json LIKE ?
            ORDER BY scanned_at_utc DESC LIMIT 150
        """, (pair, cutoff, '%"_v2421_shadow"%')).fetchall()
        for row in rows:
            payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
            shadow = payload.get("_v2421_shadow") or {}
            if (not isinstance(shadow, dict) or not shadow.get("eligible")
                    or shadow.get("reference_outcome_status") != "PENDING_REFERENCE_CLOSE"):
                continue
            expiry_at = pd.Timestamp(shadow["reference_expiry_at_utc"])
            expiry_open = expiry_at - TIMEFRAMES["1min"]
            # Do not pretend to know a candle before it is closed. The newer
            # snapshot always consists of provider-filtered closed candles.
            if expiry_open + TIMEFRAMES["1min"] > latest_open + TIMEFRAMES["1min"]:
                continue
            exit_price = closes.get(_paper_iso(expiry_open))
            if exit_price is None:
                continue   # no imputation, no retrospective fill
            original_close = float(shadow["reference_entry_close"])
            outcome = _expiry_outcome(shadow["alternative_raw_signal"], original_close, exit_price)
            shadow["reference_outcome_status"] = "SETTLED_CANDLE_CLOSE_PROXY"
            shadow["reference_exit_close"] = float(exit_price)
            shadow["reference_outcome"] = outcome
            shadow["reference_settled_at_utc"] = _paper_iso(_paper_now())
            shadow["no_actual_entry_or_broker_execution"] = True
            payload["_v2421_shadow"] = shadow
            _paper_exec(conn, """UPDATE paper_scan_runs SET last_candles_json=?
                                 WHERE id=?""", (json.dumps(make_json_safe(payload), ensure_ascii=False), row["id"]))
            count += 1
    return count


def _paper_shadow_blocker_summary(rows, hours, truncated=False):
    """Joint evidence only from v2.4.22 telemetry; never backfill legacy rows.

    One observation may have multiple simultaneous blockers.  Count fresh
    finalized scans independently of whether they produce a trade candidate.
    """
    from collections import Counter
    primary, joint, combinations = Counter(), Counter(), Counter()
    wait_tf, opposite_tf, h1_reasons, m15_reasons, m1_checks = (
        Counter() for _ in range(5)
    )
    fallback_dir, score_changes, before_scores, after_scores = Counter(), [], [], []
    primary_vs_fallback = Counter()
    primary_basis_differences = 0
    observations = detailed = applied = applied_detailed = fresh = stale = legacy_applied = 0
    changed = fresh_candidates = 0
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
        obs = payload.get("_v2421_shadow")
        if not isinstance(obs, dict):
            continue
        observations += 1
        if obs.get("status") != "OBSERVED":
            continue  # mismatch/error observations are not valid fallback evidence
        audit = obs.get("blocker_audit_v2422")
        valid = isinstance(audit, dict) and audit.get("schema") == "v2.4.22_joint_shadow_blockers_v1"
        if valid:
            detailed += 1
        if not obs.get("fallback_applied"):
            continue
        applied += 1
        if not valid:
            legacy_applied += 1
            continue
        applied_detailed += 1
        if obs.get("freshness_at_scan_v2422") != "FRESH":
            stale += 1
            continue
        fresh += 1
        if obs.get("changed_decision_vs_baseline"):
            changed += 1
        if obs.get("candidate"):
            fresh_candidates += 1
        fallback_dir[str(audit.get("fallback_direction") or "UNKNOWN")] += 1
        primary[str(audit.get("primary_stage") or "UNKNOWN")] += 1
        reasons = list(audit.get("joint_blockers") or [])
        # The original v2.4.22 primary stage compares M15/M5/M1 with H1.
        # The joint blockers instead compare each timeframe with the M5 fallback.
        # This is why a primary M15_OPPOSITE can coexist with no joint M15_OPPOSITE.
        # Compute the first *same-reference* blocker without altering old records.
        fallback_stage = next((f"{tf}_{gate}"
                               for tf in ("H1", "M15", "M5", "M1")
                               for gate in ("WAIT", "OPPOSITE", "UNKNOWN")
                               if f"{tf}_{gate}" in reasons),
                              "SCORE_BELOW_70" if "SCORE_BELOW_70" in reasons else "NO_BLOCKERS")
        primary_vs_fallback[fallback_stage] += 1
        if fallback_stage != audit.get("primary_stage"):
            primary_basis_differences += 1
        for name in set(reasons):
            joint[str(name)] += 1
        combinations[" + ".join(reasons) if reasons else "NO_BLOCKERS"] += 1
        for tf in set(audit.get("wait_timeframes") or []):
            wait_tf[str(tf)] += 1
        for tf in set(audit.get("opposite_timeframes") or []):
            opposite_tf[str(tf)] += 1
        per_tf = audit.get("per_timeframe") or {}
        h1 = per_tf.get("H1") or {}
        m15 = per_tf.get("M15") or {}
        m1 = per_tf.get("M1") or {}
        if h1.get("gate_vs_m5_fallback") != "ALIGNED":
            h1_reasons[str(h1.get("block_reason") or h1.get("reason") or "UNKNOWN")] += 1
        if m15.get("gate_vs_m5_fallback") != "ALIGNED":
            m15_reasons[str(m15.get("reason_code") or m15.get("reason") or "UNKNOWN")] += 1
        if m1.get("gate_vs_m5_fallback") != "ALIGNED":
            for name in set(m1.get("failed_checks") or []):
                m1_checks[str(name)] += 1
        side = audit.get("fallback_direction")
        if side in ("CALL", "PUT"):
            score_changes.append(int((audit.get("score_delta") or {}).get(side, 0)))
            before_scores.append(int((audit.get("baseline_score") or {}).get(side, 0)))
            after_scores.append(int((audit.get("shadow_score") or {}).get(side, 0)))
    avg = lambda values: round(sum(values) / len(values), 2) if values else None
    return {
        "version": VERSION,
        "variant": "m5_ema_trend_fallback",
        "window_hours": int(hours),
        "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "shadow_observations_all_versions": observations,
        "observations_with_v2422_audit": detailed,
        "fallback_applied_all_versions": applied,
        "fallback_with_v2422_audit": applied_detailed,
        "legacy_fallback_without_joint_audit": legacy_applied,
        "fallback_applied_fresh_only": fresh,
        "fallback_applied_stale_only": stale,
        "changed_final_decisions_fresh_only": changed,
        "fresh_fallback_candidates": fresh_candidates,
        "fallback_directions_fresh_only": dict(fallback_dir),
        "primary_stages_fresh_only": dict(primary),
        "primary_stages_reference": "Original sequential strategy funnel: M15/M5/M1 relative to H1 (v2.4.22 legacy semantics)",
        "primary_stages_vs_fallback_fresh_only": dict(primary_vs_fallback),
        "joint_blockers_reference": "Every timeframe compared directly with experimental M5 EMA fallback direction",
        "different_stage_labels_due_to_reference_basis_fresh_only": primary_basis_differences,
        "joint_blockers_fresh_only": dict(joint),
        "joint_blocker_combinations_fresh_only": dict(combinations),
        "wait_timeframes_fresh_only": dict(wait_tf),
        "opposite_timeframes_fresh_only": dict(opposite_tf),
        "h1_block_reasons_fresh_only": dict(h1_reasons),
        "m15_block_reasons_fresh_only": dict(m15_reasons),
        "m1_failed_checks_fresh_only": dict(m1_checks),
        "scores_fresh_fallback_direction": {
            "baseline_avg": avg(before_scores),
            "shadow_avg": avg(after_scores),
            "delta_avg": avg(score_changes),
            "minimum_required": MIN_SCORE,
        },
        "actual_broker_entries": 0,
        "api_credits_spent_by_diagnostics": 0,
        "note": "One fresh scan may have several joint blockers; only v2.4.22 rows are counted in detailed statistics. Legacy rows are not reconstructed. No real/DEMO trades, no provider calls, no evidence of profitability.",
    }


def _paper_shadow_summary(rows, hours, truncated=False):
    """Report shadow outcomes only for eligible, FRESH observations.

    Reference candle-close outcomes are NOT executable trade results and
    never compute monetary returns, ROI or broker win-rate.
    """
    from collections import Counter
    stats = Counter()
    direction = Counter()
    baseline = Counter()
    outcome = Counter()
    ages = []
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
        observation = payload.get("_v2421_shadow")
        if not isinstance(observation, dict):
            continue
        stats["observations"] += 1
        if observation.get("status") != "OBSERVED":
            stats["shadow_errors_or_mismatches"] += 1
            continue
        baseline[str(observation.get("baseline_raw_signal") or "UNKNOWN")] += 1
        shadow_signal = str(observation.get("alternative_raw_signal") or "UNKNOWN")
        direction[shadow_signal] += 1
        if observation.get("fallback_applied"):
            stats["m5_fallback_applied"] += 1
        if observation.get("changed_decision_vs_baseline"):
            stats["changed_final_decisions"] += 1
        if observation.get("candidate"):
            stats["candidate_total"] += 1
            if observation.get("baseline_raw_signal") == "WAIT":
                stats["incremental_candidates_all"] += 1
        if observation.get("eligible"):
            stats["eligible_fresh_candidates"] += 1
            if observation.get("baseline_raw_signal") == "WAIT":
                stats["incremental_candidates_fresh"] += 1
            if isinstance(observation.get("observed_age_seconds"), (int, float)):
                ages.append(float(observation["observed_age_seconds"]))
            state = observation.get("reference_outcome_status")
            if state == "PENDING_REFERENCE_CLOSE":
                stats["pending_reference_close"] += 1
            elif state == "SETTLED_CANDLE_CLOSE_PROXY":
                stats["settled_reference_close"] += 1
                outcome[str(observation.get("reference_outcome") or "UNKNOWN")] += 1
        elif observation.get("candidate"):
            stats["ineligible_candidates_stale_or_wrong_expiry"] += 1
    return {
        "version": VERSION, "mode": "DEMO_ONLY", "variant": "m5_ema_trend_fallback",
        "window_hours": int(hours), "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "observations": stats["observations"],
        "shadow_errors_or_mismatches": stats["shadow_errors_or_mismatches"],
        "baseline_raw_signals": dict(baseline),
        "shadow_raw_signals": dict(direction),
        "m5_fallback_applied": stats["m5_fallback_applied"],
        "changed_final_decisions": stats["changed_final_decisions"],
        "candidate_total": stats["candidate_total"],
        "incremental_candidates_all": stats["incremental_candidates_all"],
        "incremental_candidates_fresh": stats["incremental_candidates_fresh"],
        "eligible_fresh_candidates": stats["eligible_fresh_candidates"],
        "ineligible_candidates_stale_or_wrong_expiry": stats["ineligible_candidates_stale_or_wrong_expiry"],
        "pending_reference_close": stats["pending_reference_close"],
        "settled_reference_close": stats["settled_reference_close"],
        "reference_outcomes_approximate_not_broker": dict(outcome),
        "avg_age_of_eligible_candidates_seconds": round(sum(ages)/len(ages), 2) if ages else None,
        "actual_broker_entries": 0,
        "api_credits_spent_by_shadow": 0,
        "joint_blocker_analysis_v2422": _paper_shadow_blocker_summary(rows, hours, truncated),
        "note": "Shadow does not place DEMO/real trades. Reference WIN/LOSS uses previous M1 close as hypothetical entry and next M1 close as exit, NOT an observable broker fill at signal receipt. Only authenticated scheduled scans are measured.",
    }


def _paper_query_shadow_summary(hours=24):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc >= ? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap+1)).fetchall()
    return _paper_shadow_summary(rows[:cap], hours, truncated=len(rows) > cap)



# ==================================================
# v2.4.24 — M5 EMA + M1 THREE-BAR FORWARD SHADOW (NO EXECUTION)
# ==================================================
# Only invoked by authenticated paper scans; same closed TF candles as baseline.
# No additional Twelve Data calls, no broker orders or historical fills.
V2424_COMBO_NAMESPACE = "_v2424_combo_shadow"
V2424_COMBO_SCHEMA = "v2.4.24_m5_ema_plus_m1_three_shadow_v1"


def _shadow_combo_observation(base_result, market_data, freshness,
                              observed_at_utc, raw_signal, candle_time, reference_close):
    """Read-only research on the SAME as-of market snapshot as the baseline.

    H1 and M15 must be byte-for-byte logically unchanged. The M5 and M1
    modifications are exclusively the already-tested historical study rules.
    A disagreement between reconstructed and real base aborts the study.
    """
    baseline_parts = base_result["analysis"]
    reconstructed, baseline_scores = _research_decision(baseline_parts)
    real_scores = base_result.get("score") or {}
    if (reconstructed != raw_signal or any(
            baseline_scores[side] != real_scores.get(side)
            for side in ("CALL", "PUT"))):
        logger.error("COMBO_SHADOW_BASELINE_MISMATCH")
        return {"schema": V2424_COMBO_SCHEMA, "status": "BASELINE_MISMATCH",
                "candidate": False, "no_actual_entry_or_broker_execution": True}
    windows = {"1min": market_data["1min"], "5min": market_data["5min"]}
    m5_parts = _m1_m15_research_parts(baseline_parts, windows, "m5_ema_control")
    combo_parts = _m1_m15_research_parts(baseline_parts, windows, "m5_ema_plus_m1_three")
    if (any(comparison[tf] != baseline_parts[tf] for comparison in (m5_parts, combo_parts)
            for tf in ("H1", "M15"))
            or combo_parts["M5"] != m5_parts["M5"]
            or m5_parts["M1"] != baseline_parts["M1"]):
        logger.error("COMBO_SHADOW_COMPONENT_INTEGRITY_FAILURE")
        return {"schema": V2424_COMBO_SCHEMA, "status": "COMPONENT_MISMATCH",
                "candidate": False, "no_actual_entry_or_broker_execution": True}
    m5_signal, m5_scores = _research_decision(m5_parts)
    combo_signal, combo_scores = _research_decision(combo_parts)
    available_at = pd.Timestamp(candle_time).tz_convert("UTC") + TIMEFRAMES["1min"]
    expiry_at = available_at + TIMEFRAMES["1min"]
    age = (pd.Timestamp(observed_at_utc) - available_at).total_seconds()
    combo_candidate = combo_signal in ("CALL", "PUT")
    reasons = []
    side = combo_parts["M5"].get("signal")
    if side not in ("CALL", "PUT"):
        side = combo_parts["M1"].get("signal")
    if side in ("CALL", "PUT"):
        for tf in ("H1", "M15", "M5", "M1"):
            tf_signal = combo_parts[tf].get("signal")
            if tf_signal == "WAIT":
                reasons.append(f"{tf}_WAIT")
            elif tf_signal in ("CALL", "PUT") and tf_signal != side:
                reasons.append(f"{tf}_OPPOSITE")
        if not reasons and combo_scores[side] < MIN_SCORE:
            reasons.append("SCORE_BELOW_70")
    else:
        reasons.append("NO_DIRECTION")
    return make_json_safe({
        "schema": V2424_COMBO_SCHEMA,
        "variant": "m5_ema_plus_m1_three",
        "status": "OBSERVED",
        "baseline_raw_signal": raw_signal,
        "m5_only_raw_signal": m5_signal,
        "combo_raw_signal": combo_signal,
        "baseline_m5_signal": baseline_parts["M5"].get("signal"),
        "m5_only_m5_signal": m5_parts["M5"].get("signal"),
        "baseline_m1_signal": baseline_parts["M1"].get("signal"),
        "combo_m1_signal": combo_parts["M1"].get("signal"),
        "m5_fallback_applied": baseline_parts["M5"].get("signal") == "WAIT" and m5_parts["M5"].get("signal") in ("CALL", "PUT"),
        "m1_three_applied": baseline_parts["M1"].get("signal") == "WAIT" and combo_parts["M1"].get("signal") in ("CALL", "PUT"),
        "changed_vs_baseline": combo_signal != raw_signal,
        "changed_vs_m5_control": combo_signal != m5_signal,
        "candidate": combo_candidate,
        "incremental_candidate_vs_baseline": combo_candidate and combo_signal != raw_signal,
        "incremental_candidate_vs_m5_control": combo_candidate and combo_signal != m5_signal,
        "scores": {"baseline": baseline_scores, "m5_control": m5_scores, "combo": combo_scores},
        "joint_blockers_vs_candidate_direction": reasons,
        "per_timeframe_signals": {tf: combo_parts[tf].get("signal") for tf in ("H1", "M15", "M5", "M1")},
        "signal_candle_open_utc": candle_time,
        "reference_entry_at_utc": available_at.isoformat(),
        "reference_expiry_at_utc": expiry_at.isoformat(),
        "reference_entry_close": float(reference_close),
        "observed_at_utc": _paper_iso(observed_at_utc),
        "observed_age_seconds": round(float(age), 3),
        "eligible_freshness_initial": freshness.get("status") == "FRESH",
        "reference_outcome_status": "UNDETERMINED",
        "no_actual_entry_or_broker_execution": True,
        "api_credits_spent": 0,
    })


def _shadow_combo_finalize(observation, timing, expiry_timeframe):
    """Use exactly the established M1 30s gate; never upgrade stale data."""
    item = _shadow_finalize_observation(observation, timing, expiry_timeframe)
    if item is None:
        return None
    item = dict(item)
    item["freshness_at_scan_v2424"] = item.pop("freshness_at_scan_v2422", "UNAVAILABLE")
    return make_json_safe(item)


def _paper_combo_settle_pending(pair, closed_m1):
    """Idempotent next-closed-M1 candle-close proxy, never a broker fill.

    Called only AFTER a baseline scan receipt has committed. It cannot
    cause the primary scan to return 503. No Twelve Data calls.
    """
    import json
    if not closed_m1:
        return 0
    closes = {_paper_iso(t): float(price) for t, price in closed_m1.items()}
    latest_open = max(pd.Timestamp(t) for t in closes)
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=4))
    settled = 0
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT id, last_candles_json FROM paper_scan_runs
            WHERE pair=? AND scanned_at_utc>=? AND last_candles_json LIKE ?
            ORDER BY scanned_at_utc DESC LIMIT 150
        """, (pair, cutoff, '%"_v2424_combo_shadow"%')).fetchall()
        for row in rows:
            payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
            obs = payload.get(V2424_COMBO_NAMESPACE)
            if (not isinstance(obs, dict) or obs.get("schema") != V2424_COMBO_SCHEMA
                    or not obs.get("eligible")
                    or obs.get("reference_outcome_status") != "PENDING_REFERENCE_CLOSE"):
                continue
            expiry_at = pd.Timestamp(obs["reference_expiry_at_utc"])
            expiry_open = expiry_at - TIMEFRAMES["1min"]
            if expiry_open > latest_open:
                continue
            close = closes.get(_paper_iso(expiry_open))
            if close is None:
                continue  # do not impute from older/newer candles
            obs["reference_outcome"] = _expiry_outcome(
                obs["combo_raw_signal"], float(obs["reference_entry_close"]), float(close))
            obs["reference_outcome_status"] = "SETTLED_CANDLE_CLOSE_PROXY"
            obs["reference_exit_close"] = float(close)
            obs["reference_settled_at_utc"] = _paper_iso(_paper_now())
            obs["no_actual_entry_or_broker_execution"] = True
            payload[V2424_COMBO_NAMESPACE] = obs
            _paper_exec(conn, "UPDATE paper_scan_runs SET last_candles_json=? WHERE id=?",
                        (json.dumps(make_json_safe(payload), ensure_ascii=False), row["id"]))
            settled += 1
    return settled


def _paper_combo_summary(rows, hours, truncated=False):
    """Forward-only counters for 2.4.24; counts no historic legacy rows."""
    from collections import Counter
    counts = Counter()
    directions = Counter()
    blockers = Counter()
    outcome = Counter()
    ages = []
    unique_candle_candidates = set()
    for row in rows:
        obs = _paper_parse_diagnostic_payload(row["last_candles_json"]).get(V2424_COMBO_NAMESPACE)
        if not isinstance(obs, dict) or obs.get("schema") != V2424_COMBO_SCHEMA:
            continue
        counts["observations"] += 1
        if obs.get("status") != "OBSERVED":
            counts["errors_or_mismatches"] += 1
            continue
        if obs.get("m5_fallback_applied"):
            counts["m5_fallback_applied"] += 1
        if obs.get("m1_three_applied"):
            counts["m1_three_applied"] += 1
        fresh = obs.get("freshness_at_scan_v2424") == "FRESH"
        counts["fresh_observations" if fresh else "stale_or_non_m1_observations"] += 1
        if not fresh:
            continue
        directions[str(obs.get("combo_raw_signal") or "UNKNOWN")] += 1
        for reason in set(obs.get("joint_blockers_vs_candidate_direction") or []):
            blockers[str(reason)] += 1
        if obs.get("changed_vs_baseline"):
            counts["changed_vs_baseline_fresh"] += 1
        if obs.get("changed_vs_m5_control"):
            counts["changed_vs_m5_control_fresh"] += 1
        if not obs.get("candidate"):
            continue
        counts["fresh_candidates"] += 1
        if obs.get("incremental_candidate_vs_baseline"):
            counts["incremental_vs_baseline_fresh"] += 1
        if obs.get("incremental_candidate_vs_m5_control"):
            counts["incremental_vs_m5_control_fresh"] += 1
        # Multiple authenticated calls on one M1 bar are not independent events.
        unique_candle_candidates.add((obs.get("signal_candle_open_utc"),obs.get("combo_raw_signal")))
        if obs.get("eligible"):
            counts["eligible_fresh_candidates"] += 1
            age = obs.get("observed_age_seconds")
            if isinstance(age, (int, float)):
                ages.append(float(age))
            status = obs.get("reference_outcome_status")
            if status == "PENDING_REFERENCE_CLOSE":
                counts["pending_reference_close"] += 1
            elif status == "SETTLED_CANDLE_CLOSE_PROXY":
                counts["settled_reference_close"] += 1
                outcome[str(obs.get("reference_outcome") or "UNKNOWN")] += 1
    return {
        "version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "schema": V2424_COMBO_SCHEMA, "window_hours": int(hours),
        "scans_examined": len(rows), "truncated_to_safety_limit": bool(truncated),
        "observations_with_v2424": counts["observations"],
        "errors_or_mismatches": counts["errors_or_mismatches"],
        "fresh_observations": counts["fresh_observations"],
        "stale_or_non_m1_observations": counts["stale_or_non_m1_observations"],
        "m5_fallback_applied_all": counts["m5_fallback_applied"],
        "m1_three_applied_all": counts["m1_three_applied"],
        "changed_vs_baseline_fresh": counts["changed_vs_baseline_fresh"],
        "changed_vs_m5_control_fresh": counts["changed_vs_m5_control_fresh"],
        "fresh_candidates": counts["fresh_candidates"],
        "unique_fresh_candidate_candles": len(unique_candle_candidates),
        "incremental_vs_baseline_fresh": counts["incremental_vs_baseline_fresh"],
        "incremental_vs_m5_control_fresh": counts["incremental_vs_m5_control_fresh"],
        "eligible_fresh_candidates": counts["eligible_fresh_candidates"],
        "pending_reference_close": counts["pending_reference_close"],
        "settled_reference_close": counts["settled_reference_close"],
        "candle_close_reference_outcomes_not_broker": dict(outcome),
        "avg_eligible_signal_age_seconds": round(sum(ages) / len(ages), 3) if ages else None,
        "fresh_combo_raw_signals": dict(directions),
        "fresh_joint_blockers": dict(blockers),
        "actual_broker_entries": 0, "additional_twelvedata_credits": 0,
        "note": "Only fresh authenticated scans of 2.4.24 are measured. An observed WAIT is NOT a missed historical signal. WIN/LOSS is a next-closed-M1 candle proxy, not executable broker performance.",
    }


def _paper_query_combo_summary(hours=24):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc >= ? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap+1)).fetchall()
    return _paper_combo_summary(rows[:cap], hours, truncated=len(rows) > cap)



# ==================================================
# v2.4.25 — FIVE-MINUTE EXPIRY FORWARD SHADOW (NO EXECUTION)
# ==================================================
# Keep 2.4.24 1-minute research intact; versioned independent JSON namespace.
V2425_EXPIRY5_NAMESPACE = "_v2425_expiry5_shadow"
V2425_EXPIRY5_SCHEMA = "v2.4.25_reference_close_5min_v1"
V2425_EXPIRY5_MINUTES = 5


def _shadow_expiry5_observation(combo_observation, timing):
    """Measure 5min hypothetical close-to-close for baseline and M5+M1 combo.

    The entry reference is the M1 close BEFORE actual scan receipt; thus
    a WIN here is NOT a 5min broker-expiry WIN from an executable entry.
    """
    combo = combo_observation or {}
    if combo.get("status") != "OBSERVED" or combo.get("schema") != V2424_COMBO_SCHEMA:
        return {
            "schema": V2425_EXPIRY5_SCHEMA, "status": "SOURCE_UNAVAILABLE",
            "no_actual_entry_or_broker_execution": True,
        }
    available_at = pd.Timestamp(combo["reference_entry_at_utc"])
    age = timing.get("signal_age_seconds")
    fresh = bool(
        combo.get("eligible_freshness_initial")
        and timing.get("status") == "FRESH"
        and isinstance(age, (int, float))
        and 0 <= float(age) <= PAPER_MAX_SIGNAL_AGE_SECONDS
    )
    baseline = str(combo.get("baseline_raw_signal") or "WAIT")
    alternative = str(combo.get("combo_raw_signal") or "WAIT")
    candidates = {"baseline": baseline, "m5_m1_combo": alternative}
    outcome_states = {}
    for key, direction in candidates.items():
        outcome_states[key] = {
            "direction": direction,
            "reference_outcome_status": (
                "PENDING_REFERENCE_CLOSE" if fresh and direction in ("CALL", "PUT")
                else "REJECTED_STALE" if not fresh and direction in ("CALL", "PUT")
                else "NO_CANDIDATE"
            ),
            "reference_outcome": None,
        }
    return make_json_safe({
        "schema": V2425_EXPIRY5_SCHEMA,
        "status": "OBSERVED",
        "reference_expiry_minutes": V2425_EXPIRY5_MINUTES,
        "signal_candle_open_utc": combo.get("signal_candle_open_utc"),
        "reference_entry_at_utc": available_at.isoformat(),
        "reference_expiry_at_utc": (available_at + pd.Timedelta(minutes=5)).isoformat(),
        "reference_entry_close": float(combo["reference_entry_close"]),
        "observed_at_utc": timing.get("observed_at_utc"),
        "observed_age_seconds": age,
        "freshness_at_scan_v2425": "FRESH" if fresh else "STALE_OR_NOT_CLOSED",
        "m5_fallback_applied": bool(combo.get("m5_fallback_applied")),
        "m1_three_applied": bool(combo.get("m1_three_applied")),
        "incremental_candidate_vs_baseline": fresh and alternative in ("CALL", "PUT") and alternative != baseline,
        "variants": outcome_states,
        "entry_is_old_candle_close_not_broker_fill": True,
        "no_actual_entry_or_broker_execution": True,
        "additional_twelvedata_credits": 0,
    })


def _paper_expiry5_settle_pending(pair, closed_m1):
    """Settle only when the exact M1 bar ending at five-minute target exists.

    Works solely with ALREADY-downloaded closed M1 candles; no interpolation,
    no retrospective trade creation. One stored scan may hold both variants.
    """
    import json
    if not closed_m1:
        return 0
    closes = {_paper_iso(key): float(close) for key, close in closed_m1.items()}
    latest_open = max(pd.Timestamp(key) for key in closes)
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=8))
    settled = 0
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT id, last_candles_json FROM paper_scan_runs
            WHERE pair=? AND scanned_at_utc>=? AND last_candles_json LIKE ?
            ORDER BY scanned_at_utc DESC LIMIT 300
        """, (pair, cutoff, '%"_v2425_expiry5_shadow"%')).fetchall()
        for row in rows:
            payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
            record = payload.get(V2425_EXPIRY5_NAMESPACE)
            if not isinstance(record, dict) or record.get("schema") != V2425_EXPIRY5_SCHEMA:
                continue
            states = record.get("variants") or {}
            if not any(isinstance(v, dict) and v.get("reference_outcome_status") == "PENDING_REFERENCE_CLOSE"
                       for v in states.values()):
                continue
            expiry = pd.Timestamp(record["reference_expiry_at_utc"])
            required_open = expiry - TIMEFRAMES["1min"]
            if required_open > latest_open:
                continue
            exit_close = closes.get(_paper_iso(required_open))
            if exit_close is None:
                continue
            changed = False
            for v in states.values():
                if (not isinstance(v, dict) or
                        v.get("reference_outcome_status") != "PENDING_REFERENCE_CLOSE"):
                    continue
                if v.get("direction") not in ("CALL", "PUT"):
                    continue
                v["reference_outcome"] = _expiry_outcome(
                    v["direction"], float(record["reference_entry_close"]), exit_close)
                v["reference_outcome_status"] = "SETTLED_CANDLE_CLOSE_PROXY"
                changed = True
                settled += 1
            if changed:
                record["reference_exit_close"] = exit_close
                record["reference_settled_at_utc"] = _paper_iso(_paper_now())
                payload[V2425_EXPIRY5_NAMESPACE] = record
                _paper_exec(conn, "UPDATE paper_scan_runs SET last_candles_json=? WHERE id=?",
                            (json.dumps(make_json_safe(payload), ensure_ascii=False), row["id"]))
    return settled


def _paper_expiry5_summary(rows, hours, truncated=False):
    from collections import Counter
    counts, outcomes, directions = Counter(), {
        "baseline": Counter(), "m5_m1_combo": Counter()}, {
        "baseline": Counter(), "m5_m1_combo": Counter()}
    unique = {"baseline": set(), "m5_m1_combo": set()}
    ages = []
    for row in rows:
        obs = _paper_parse_diagnostic_payload(row["last_candles_json"]).get(V2425_EXPIRY5_NAMESPACE)
        if not isinstance(obs, dict) or obs.get("schema") != V2425_EXPIRY5_SCHEMA:
            continue
        counts["observations"] += 1
        if obs.get("status") != "OBSERVED":
            counts["errors_or_mismatches"] += 1
            continue
        fresh = obs.get("freshness_at_scan_v2425") == "FRESH"
        counts["fresh_observations" if fresh else "stale_or_not_closed"] += 1
        if fresh:
            if obs.get("m5_fallback_applied"):
                counts["m5_fallback_applied_fresh"] += 1
            if obs.get("m1_three_applied"):
                counts["m1_three_applied_fresh"] += 1
            if obs.get("incremental_candidate_vs_baseline"):
                counts["incremental_combo_candidates_fresh"] += 1
            age = obs.get("observed_age_seconds")
            if isinstance(age, (int, float)):
                ages.append(age)
        for variant in ("baseline", "m5_m1_combo"):
            state = (obs.get("variants") or {}).get(variant) or {}
            direction = state.get("direction") or "WAIT"
            if fresh:
                directions[variant][direction] += 1
            if not fresh or direction not in ("CALL", "PUT"):
                continue
            counts[f"{variant}_fresh_candidates"] += 1
            unique[variant].add((obs.get("signal_candle_open_utc"), direction))
            status = state.get("reference_outcome_status")
            if status == "PENDING_REFERENCE_CLOSE":
                counts[f"{variant}_pending"] += 1
            elif status == "SETTLED_CANDLE_CLOSE_PROXY":
                counts[f"{variant}_settled"] += 1
                outcomes[variant][str(state.get("reference_outcome") or "UNKNOWN")] += 1
    return {
        "version": VERSION,
        "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "schema": V2425_EXPIRY5_SCHEMA,
        "window_hours": int(hours),
        "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "reference_expiry_minutes": 5,
        "observations_with_v2425": counts["observations"],
        "errors_or_mismatches": counts["errors_or_mismatches"],
        "fresh_observations": counts["fresh_observations"],
        "stale_or_not_closed": counts["stale_or_not_closed"],
        "m5_fallback_applied_fresh": counts["m5_fallback_applied_fresh"],
        "m1_three_applied_fresh": counts["m1_three_applied_fresh"],
        "incremental_combo_candidates_fresh": counts["incremental_combo_candidates_fresh"],
        "avg_fresh_scan_age_seconds": round(sum(ages) / len(ages), 3) if ages else None,
        "variants": {
            name: {
                "raw_fresh_signals": dict(directions[name]),
                "fresh_candidates": counts[f"{name}_fresh_candidates"],
                "unique_fresh_candidate_candles": len(unique[name]),
                "pending_reference_close": counts[f"{name}_pending"],
                "settled_reference_close": counts[f"{name}_settled"],
                "candle_close_proxy_outcomes_not_broker": dict(outcomes[name]),
            } for name in ("baseline", "m5_m1_combo")
        },
        "api_credits_spent_by_shadow": 0,
        "actual_broker_entries": 0,
        "note": "5min is measured from the previous closed M1 reference, NOT from scan receipt or broker fill. Stale observations never settle; missed exact close remains pending. No profits implied.",
    }


def _paper_query_expiry5_summary(hours=24):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc>=? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return _paper_expiry5_summary(rows[:cap], hours, truncated=len(rows) > cap)


def _paper_schedule_summary(rows, hours, expected_interval_minutes=10, truncated=False):
    """Measure RECORDED authenticated scan cadence, not external cron promises.

    This cannot enumerate the M1 signals between requests. Do not fabricate
    'missed trades'. Manual scans and scheduled scans are indistinguishable.
    """
    from collections import Counter
    parsed = [dict(row) for row in rows]
    parsed.sort(key=lambda row: row["scanned_at_utc"])
    instants = [pd.Timestamp(row["scanned_at_utc"]).tz_convert("UTC") for row in parsed]
    intervals = [round(float((b-a).total_seconds()) / 60, 3)
                 for a,b in zip(instants,instants[1:])]
    fresh = sum(row.get("freshness_status") == "FRESH" for row in parsed)
    stale = sum(row.get("freshness_status") in ("STALE", "NOT_CLOSED") for row in parsed)
    valid_ages = [float(row["signal_age_seconds"]) for row in parsed
                  if isinstance(row.get("signal_age_seconds"), (float,int))]
    recent_ages = [float(row["signal_age_seconds"]) for row in parsed
                   if row.get("freshness_status") == "FRESH"
                   and isinstance(row.get("signal_age_seconds"), (float,int))]
    slot_counts = Counter(int(t.minute % expected_interval_minutes) for t in instants)
    statuses = Counter(str(row.get("result_status") or "UNKNOWN") for row in parsed)
    candle_opens = [row.get("signal_candle_open_utc") for row in parsed
                    if row.get("signal_candle_open_utc")]
    gaps = [x for x in intervals if x > expected_interval_minutes * 1.5]
    return {
        "version": VERSION, "window_hours": int(hours),
        "expected_interval_minutes": int(expected_interval_minutes),
        "scans_examined": len(parsed), "truncated_to_safety_limit": bool(truncated),
        "first_recorded_scan_at_utc": instants[0].isoformat() if instants else None,
        "last_recorded_scan_at_utc": instants[-1].isoformat() if instants else None,
        "avg_between_recorded_scans_minutes": round(sum(intervals)/len(intervals), 3) if intervals else None,
        "median_between_recorded_scans_minutes": (round(float(__import__("statistics").median(intervals)),3)
                                                 if intervals else None),
        "long_intervals_gt_1_5x_target": len(gaps),
        "longest_interval_minutes": max(intervals) if intervals else None,
        "recorded_request_minute_modulo_interval": dict(sorted(slot_counts.items())),
        "scan_status_counts": dict(statuses),
        "fresh_logged_scans": fresh, "stale_or_not_closed_logged_scans": stale,
        "fresh_fraction_of_all_logged_percent": round(100*fresh/len(parsed),1) if parsed else None,
        "avg_fresh_signal_age_seconds": round(sum(recent_ages)/len(recent_ages),3) if recent_ages else None,
        "avg_known_signal_age_seconds": round(sum(valid_ages)/len(valid_ages),3) if valid_ages else None,
        "unique_m1_candle_opens_observed": len(set(candle_opens)),
        "scans_with_m1_candle_open": len(candle_opens),
        "nominal_m1_slots_per_interval": int(expected_interval_minutes),
        "nominal_single_scan_fraction_of_m1_slots": round(1/expected_interval_minutes,4),
        "verified_missed_trade_signals_between_scans": None,
        "actual_cron_execution_vs_manual_invocation": "UNOBSERVABLE_FROM_SCAN_LOG",
        "note": "Intervals include market closures, disabled schedule hours, Render downtime and manual scans; long gaps are NOT proof of cron failures. Missing signals between scans cannot be measured from the scan log. Slot counts are based on completed request timestamps, not the cron trigger time.",
        "twelvedata_credits_for_report": 0,
    }


def _paper_query_schedule_summary(hours=24, expected_interval_minutes=10):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT scanned_at_utc, signal_candle_open_utc, result_status,
                   signal_age_seconds, freshness_status
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap+1)).fetchall()
    return _paper_schedule_summary(rows[:cap], hours, expected_interval_minutes,
                                   truncated=len(rows) > cap)


# ==================================================
# v2.4.26 — POSTGRES/SQLITE SCAN LOG RATE-LIMIT AUDIT
# ==================================================
# Historical rows from v2.4.25 have a reason column already, so this report
# includes legacy 429s. New rows additionally persist quota state in JSON.
V2426_RATE_AUDIT_NAMESPACE = "_v2426_rate_limit_audit"
V2426_RATE_REASONS = frozenset({
    "LOCAL_MINUTE_BUDGET", "LOCAL_DAILY_BUDGET",
    "UPSTREAM_MINUTE_QUOTA", "UPSTREAM_DAILY_QUOTA",
})


def _v2426_rate_audit_summary(rows, hours, truncated=False):
    from collections import Counter
    statuses, reasons, provenance, minute_slots = (Counter() for _ in range(4))
    rejection_groups = Counter()
    m1_retry_stop = Counter()
    samples = []
    for raw_row in rows:
        row = dict(raw_row)
        status = str(row.get("result_status") or "UNKNOWN")
        statuses[status] += 1
        if status not in ("API_RATE_LIMITED", "SCAN_BUSY"):
            continue
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        audit = payload.get(V2426_RATE_AUDIT_NAMESPACE) or {}
        if not isinstance(audit, dict):
            audit = {}
        raw_reason = str(audit.get("reason_code") or row.get("reason") or "").strip()
        if status == "SCAN_BUSY":
            reason = "SCAN_BUSY"
            group = "overlapping_scan_lock_not_provider_quota"
        elif raw_reason in V2426_RATE_REASONS:
            reason = raw_reason
            group = ("local_process_budget" if reason.startswith("LOCAL_")
                     else "provider_429_detected")
        else:
            reason = "UNKNOWN_LEGACY_REASON" if not raw_reason else "OTHER_OR_UNCLASSIFIED"
            group = "unclassified"
        reasons[reason] += 1
        rejection_groups[group] += 1
        provenance["v2426_json" if audit else "legacy_reason_column"] += 1
        at_str = row.get("scanned_at_utc")
        try:
            at = pd.Timestamp(at_str)
            if at.tzinfo is None:
                raise ValueError("No timezone")
            at = at.tz_convert("UTC")
            slot = str(at.minute % 10)
        except (ValueError, TypeError):
            at = None
            slot = "UNKNOWN"
        minute_slots[f"{status}:mod10={slot}"] += 1
        m1 = payload.get("1min") or {}
        m1_refresh = m1.get("m1_refresh") if isinstance(m1, dict) else None
        if isinstance(m1_refresh, dict) and m1_refresh.get("stop_reason"):
            m1_retry_stop[str(m1_refresh["stop_reason"])] += 1
        if len(samples) < 20:
            samples.append({
                "recorded_at_utc": at.isoformat() if at is not None else str(at_str),
                "status": status, "reason_code": reason,
                "retry_after_seconds_at_rejection": audit.get("retry_after_seconds"),
                "local_minute_used_at_rejection": audit.get("local_minute_used"),
                "local_day_used_at_rejection": audit.get("local_day_used"),
            })
    denied = statuses["API_RATE_LIMITED"]
    return {
        "window_hours": hours, "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "scan_status_counts": dict(statuses),
        "api_rate_limited_scans": denied,
        "scan_busy_scans": statuses["SCAN_BUSY"],
        "rate_limit_reason_counts": dict(reasons),
        "cause_groups": dict(rejection_groups),
        "diagnostic_source_counts": dict(provenance),
        "rejection_request_minute_modulo_10": dict(minute_slots),
        "m1_retry_stop_reasons_on_rejections": dict(m1_retry_stop),
        "rate_limited_fraction_all_scans_percent": (
            round(100 * denied / len(rows), 2) if rows else None),
        "recent_rejections": samples,
        "provider_calls_for_report": 0,
        "interpretation": (
            "LOCAL means the process-local quota refused a request, not an upstream 429. "
            "UPSTREAM means Twelve Data returned a recognized 429. "
            "SCAN_BUSY means an overlapping scan/research lock, not a provider quota. "
            "Persisted timestamps are completed scan receipts, not external cron triggers. "
            "Other workers/clients sharing the key are not visible. "
            "Legacy rows have no historic quota snapshot; do not infer one from current budget."
        ),
    }


def _paper_query_rate_audit(hours=24):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT scanned_at_utc, result_status, reason, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return _v2426_rate_audit_summary(rows[:cap], hours, truncated=len(rows) > cap)

def _paper_scan_diagnostic_payload(timing):
    """Keep the existing DB schema; append a versioned namespace to JSON."""
    payload = dict((timing or {}).get("candles") or {})
    if (timing or {}).get("decision_audit") is not None:
        payload["_v2419_decision_audit"] = timing["decision_audit"]
    if (timing or {}).get("live_pipeline") is not None:
        payload["_v2419_live_pipeline"] = timing["live_pipeline"]
    if (timing or {}).get("shadow_observation") is not None:
        payload["_v2421_shadow"] = timing["shadow_observation"]
    if (timing or {}).get("combo_shadow_observation") is not None:
        payload[V2424_COMBO_NAMESPACE] = timing["combo_shadow_observation"]
    if (timing or {}).get("expiry5_shadow_observation") is not None:
        payload[V2425_EXPIRY5_NAMESPACE] = timing["expiry5_shadow_observation"]
    if (timing or {}).get("rate_limit_audit") is not None:
        payload[V2426_RATE_AUDIT_NAMESPACE] = timing["rate_limit_audit"]
    if (timing or {}).get("forward5_observation") is not None:
        payload[V2428_FORWARD_NAMESPACE] = timing["forward5_observation"]
    return payload


def _paper_parse_diagnostic_payload(payload):
    import json
    try:
        data = json.loads(payload or "{}")
        return data if isinstance(data, dict) else {}
    except (ValueError, TypeError):
        return {}


def _paper_diagnostic_summary(rows, hours, truncated=False):
    """Summarise persisted scans, excluding legacy rows from blocker statistics.

    H1/M15/etc blocker distributions use only FRESH analyzed scans so stale
    market snapshots do not get mistaken for executable missed setups.
    """
    from collections import Counter
    status_counts, primary, tf_wait, h1_reasons, m15_codes, m5_reasons = (Counter() for _ in range(6))
    m1_signals, raw_signals, provider_diagnoses, refresh_results = (Counter() for _ in range(4))
    m5_fvg_reasons, m5_ob_reasons, m1_failed_checks = (Counter() for _ in range(3))
    fresh_ages, stale_ages = [], []
    analyzed, legacy, fresh_analyzed, stale_analyzed = 0, 0, 0, 0
    for row in rows:
        row = dict(row)
        status_counts[str(row.get("result_status") or "UNKNOWN")] += 1
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        decision = payload.get("_v2419_decision_audit")
        m1 = payload.get("1min") or {}
        pdiag = m1.get("provider_diagnostics") or {}
        refresh = m1.get("m1_refresh") or {}
        if isinstance(pdiag, dict) and pdiag.get("diagnosis"):
            provider_diagnoses[str(pdiag["diagnosis"])] += 1
        if isinstance(refresh, dict) and refresh.get("stop_reason"):
            refresh_results[str(refresh["stop_reason"])] += 1
        if not isinstance(decision, dict):
            legacy += 1
            continue
        analyzed += 1
        fresh = row.get("freshness_status") == "FRESH"
        age = row.get("signal_age_seconds")
        if not fresh:
            stale_analyzed += 1
            if isinstance(age, (float, int)):
                stale_ages.append(float(age))
            continue
        fresh_analyzed += 1
        if isinstance(age, (float, int)):
            fresh_ages.append(float(age))
        primary[str(decision.get("primary_blocker") or "UNKNOWN")] += 1
        raw_signals[str(decision.get("raw_signal") or "UNKNOWN")] += 1
        for tf in decision.get("wait_timeframes") or []:
            if tf in ("H1", "M15", "M5", "M1"):
                tf_wait[tf] += 1
        h1 = decision.get("h1") or {}
        if (decision.get("per_timeframe") or {}).get("H1", {}).get("signal") == "WAIT":
            h1_reasons[str(h1.get("block_reason") or "UNKNOWN")] += 1
        m15 = decision.get("m15") or {}
        if (decision.get("per_timeframe") or {}).get("M15", {}).get("signal") == "WAIT":
            m15_codes[str(m15.get("reason_code") or "UNKNOWN")] += 1
        m5 = decision.get("m5") or {}
        if (decision.get("per_timeframe") or {}).get("M5", {}).get("signal") == "WAIT":
            m5_reasons[str((decision.get("per_timeframe") or {}).get("M5", {}).get("reason") or "UNKNOWN")] += 1
            if m5.get("fvg_reason"):
                m5_fvg_reasons[str(m5["fvg_reason"])] += 1
            if m5.get("ob_reason"):
                m5_ob_reasons[str(m5["ob_reason"])] += 1
        m1 = decision.get("m1") or {}
        if (decision.get("per_timeframe") or {}).get("M1", {}).get("signal") == "WAIT":
            for reason_code in m1.get("failed_checks") or []:
                m1_failed_checks[str(reason_code)] += 1
        m1_signals[str((decision.get("per_timeframe") or {}).get("M1", {}).get("signal") or "UNKNOWN")] += 1
    mean = lambda ages: round(sum(ages) / len(ages), 2) if ages else None
    return {
        "window_hours": hours,
        "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "status_counts": dict(status_counts),
        "diagnostic_profiles_available": analyzed,
        "legacy_or_unanalyzed_scans": legacy,
        "fresh_analyzed_scans": fresh_analyzed,
        "stale_analyzed_scans": stale_analyzed,
        "fresh_percentage_of_analyzed": round(100 * fresh_analyzed / analyzed, 1) if analyzed else None,
        "fresh_m1_avg_age_seconds": mean(fresh_ages),
        "stale_m1_avg_age_seconds": mean(stale_ages),
        "primary_blockers_fresh_only": dict(primary),
        "wait_timeframes_fresh_only": dict(tf_wait),
        "h1_wait_reasons_fresh_only": dict(h1_reasons),
        "m15_wait_reason_codes_fresh_only": dict(m15_codes),
        "m5_wait_reasons_fresh_only": dict(m5_reasons),
        "m5_fvg_reasons_fresh_only": dict(m5_fvg_reasons),
        "m5_order_block_reasons_fresh_only": dict(m5_ob_reasons),
        "m1_failed_checks_fresh_only": dict(m1_failed_checks),
        "m1_signals_fresh_only": dict(m1_signals),
        "raw_signals_fresh_only": dict(raw_signals),
        "provider_m1_diagnoses_all_recent_scans": dict(provider_diagnoses),
        "m1_refresh_stop_reasons_all_recent_scans": dict(refresh_results),
        "interpretation": "Blocker stats count fresh analyzed scans only; one scan may have multiple WAIT timeframes. Historical rows without v2.4.19 metadata are excluded. No brokerage or profitability claim.",
    }


def _paper_query_diagnostic_summary(hours=24):
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT result_status, strategy_version, signal_age_seconds,
                   freshness_status, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap+1)).fetchall()
    return _paper_diagnostic_summary(rows[:cap], hours, truncated=len(rows)>cap)


# ==================================================
# API: SIGNAL
# ==================================================

def _v2429_m1_boundary_sync(*, clock=None, sleeper=None):
    """Synchronize only an authenticated paper scan near the minute boundary.

    The initial four-timeframe as-of clock is taken AFTER this bounded wait.
    We never advance a previously fixed as-of snapshot, retroactively select
    an unclosed candle, or issue an extra Twelve Data request.

    clock/sleeper injection is solely for offline deterministic tests.
    """
    import time as _time
    if clock is None:
        clock = lambda: pd.Timestamp.now(tz="UTC")
    if sleeper is None:
        sleeper = _time.sleep
    first = pd.Timestamp(clock())
    if first.tzinfo is None:
        raise ValueError("M1 synchronization clock must be timezone-aware")
    first = first.tz_convert("UTC")
    second = first.second + first.microsecond / 1_000_000 + first.nanosecond / 1_000_000_000
    target_second = CANDLE_SAFETY_SECONDS + M1_BOUNDARY_SYNC_EXTRA_SECONDS
    requested_wait = max(0.0, target_second - second)
    reason = "ALREADY_AFTER_CANDLE_SAFETY_WINDOW"
    if not M1_BOUNDARY_SYNC_ENABLED:
        requested_wait, reason = 0.0, "DISABLED"
    elif requested_wait > M1_BOUNDARY_SYNC_MAX_WAIT_SECONDS:
        requested_wait, reason = 0.0, "WAIT_EXCEEDS_SAFETY_CAP"
    elif requested_wait > 0:
        reason = "WAITED_FOR_CLOSED_M1_SAFETY_WINDOW"
        sleeper(requested_wait)
    final = pd.Timestamp(clock()).tz_convert("UTC")
    return {
        "enabled": bool(M1_BOUNDARY_SYNC_ENABLED),
        "status": reason,
        "alignment_checked_at_utc": first.isoformat(),
        "alignment_checked_second": round(second, 3),
        "target_second_after_minute_boundary": round(target_second, 3),
        "requested_wait_ms": round(requested_wait * 1000, 1),
        "actual_elapsed_ms": round(max(0.0, (final - first).total_seconds()) * 1000, 1),
        "snapshot_ready_at_utc": final.isoformat(),
        "snapshot_ready_second": round(final.second + final.microsecond / 1_000_000, 3),
        "no_additional_provider_calls": True,
    }


def _execute_live_scan(req: SignalRequest, *, shadow_capture=False, audit=None):
    """Shared, quota-protected scan. Shadow metadata is paper-only and private."""
    if audit is not None:
        audit["lock_attempt_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
        audit["lock_attempt_perf_ns"] = _v2430_time.perf_counter_ns()
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        if audit is not None:
            audit["lock_acquired"] = False
            audit["lock_wait_ms"] = 0.0  # Non-blocking lock, never queued
        raise HTTPException(status_code=429, detail={
            "code": "SCAN_BUSY",
            "message": "Another live scan is already running; duplicate request rejected without spending API credits.",
            "retry_after_seconds": 5,
        }, headers={"Retry-After": "5"})
    try:
        if audit is not None:
            audit["lock_acquired"] = True
            audit["lock_acquired_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
            audit["lock_wait_ms"] = round((_v2430_time.perf_counter_ns() - audit["lock_attempt_perf_ns"]) / 1e6, 3)
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        if audit is not None:
            audit["provider_pipeline_started_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
        _v2431_token = _v2431_paper_fetch_audit.set([]) if audit is not None else None
        try:
            return _get_signal_core(req, shadow_capture=shadow_capture)
        finally:
            if _v2431_token is not None:
                audit["market_data_fetches_v2431"] = list(_v2431_paper_fetch_audit.get() or [])
                _v2431_paper_fetch_audit.reset(_v2431_token)
    finally:
        if audit is not None:
            audit["scan_call_finished_at_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
        _TD_LIVE_SCAN_LOCK.release()


@app.post("/api/signal")
def get_signal(req: SignalRequest):
    """Unchanged public live signal contract and original scoring rules."""
    return _execute_live_scan(req, shadow_capture=False)


def _get_signal_core(req: SignalRequest, *, shadow_capture=False):
    pair = req.pair.strip().upper()
    requested_timeframe = req.timeframe.strip()

    if pair not in ALLOWED_PAIRS:
        raise HTTPException(
            status_code=400,
            detail="Эта валютная пара не поддерживается"
        )

    if requested_timeframe not in TIMEFRAMES:
        raise HTTPException(
            status_code=400,
            detail="Недопустимый таймфрейм"
        )

    # All four downloads share the same snapshot cutoff even if Twelve Data
    # requests cross a minute/5-minute boundary while they are in flight.
    analysis_at_utc = pd.Timestamp.now(tz="UTC")
    # M1 is the only timeframe with a 30-second freshness deadline. Request it
    # before H1/M15/M5; the latter retain their original scoring semantics.
    # Do not refresh another as-of timestamp: this preserves candle safety.
    market_data = {
        tf: get_market_data(pair, tf, as_of_utc=analysis_at_utc)
        for tf in LIVE_FETCH_TIMEFRAMES
    }
    initial_m1_diagnostics = dict(
        market_data["1min"].attrs.get("live_provider_diagnostics") or {}
    )
    retry_audit = _refresh_missing_m1_bar(pair, market_data, analysis_at_utc)
    if retry_audit.get("stop_reason") == "API_RATE_LIMITED":
        raise _td_budget_error(
            retry_audit.get("rate_limit_reason", "LOCAL_MINUTE_BUDGET"),
            m1_diagnostics={
                "provider_diagnostics": market_data["1min"].attrs.get("live_provider_diagnostics"),
                "m1_refresh": retry_audit,
            },
        )

    result = analyze_multi_timeframe(market_data)
    observed_at_utc = pd.Timestamp.now(tz="UTC")
    freshness = _live_data_freshness(market_data, analysis_at_utc, observed_at_utc)
    # The raw source bar and the filtered closed bar are both reported.
    # With no creds in output, this is safe for Swagger and scan monitoring.
    for tf in ANALYSIS_TIMEFRAMES:
        diagnostics = market_data[tf].attrs.get("live_provider_diagnostics")
        if diagnostics:
            freshness["candles"][tf]["provider_diagnostics"] = diagnostics
    freshness["m1_refresh"] = retry_audit
    freshness.setdefault("candles", {}).setdefault("1min", {})["m1_refresh"] = retry_audit
    final_m1_diagnostics = (
        market_data["1min"].attrs.get("live_provider_diagnostics") or {}
    )
    live_pipeline = _live_fetch_pipeline_diagnostics(
        analysis_at_utc, observed_at_utc, market_data,
        initial_m1_diagnostics, final_m1_diagnostics, retry_audit,
    )
    raw_signal = result["signal"]
    raw_reason = result["reason"]
    if freshness["status"] != "FRESH":
        # Diagnostics and scores are preserved but an old signal must never
        # be presented as an executable, newly observed CALL or PUT.
        result["signal"] = "WAIT"
        result["reason"] = "Ожидание: данные M1 устарели или свеча ещё не закрылась"

    last_m1 = market_data["1min"].iloc[-1]
    candle_time = market_data["1min"].index[-1].isoformat()
    price = float(last_m1["close"])

    save_signal_history(
        pair,
        result,
        candle_time,
        price,
        requested_timeframe
    )

    # Do NOT create backdated virtual fills at the prior candle's close.
    # The authenticated paper workflow records an observed signal; the user
    # must record an actual DEMO fill and exit separately to assess outcomes.
    virtual_trade = None

    response = {
        "signal": result["signal"],
        "reason": result["reason"],
        "pair": pair,
        "timeframe": "1min",
        "requested_timeframe": requested_timeframe,
        "price": price,
        "candle_time": candle_time,
        "candles_used": {
            tf: int(len(market_data[tf]))
            for tf in ANALYSIS_TIMEFRAMES
        },
        "strategy": "SMC Multi-Timeframe",
        "strategy_version": VERSION,
        "score": result["score"],
        "alignment": result["alignment"],
        "analysis": result["analysis"],
        "decision_diagnostics": result["decision_diagnostics"],
        "virtual_trade": virtual_trade,
        "virtual_trade_note": "No retrospective entry/fill from historical candle close; use authenticated paper trade entry for DEMO fills.",
        "raw_signal_before_freshness_gate": raw_signal,
        "raw_reason_before_freshness_gate": raw_reason,
        "freshness": freshness,
        "live_pipeline": live_pipeline,
    }

    # Authenticated paper scans can reuse the ALREADY FETCHED candles for
    # isolated shadow evaluation and later reference-close settlement.
    # /api/signal never receives these private fields or additional API calls.
    if shadow_capture:
        try:
            response["_paper_shadow_observation"] = _shadow_m5_observation(
                result, market_data, freshness, observed_at_utc,
                raw_signal, candle_time, price,
            )
        except Exception:
            logger.exception("Shadow observation failed; baseline signal remains unchanged")
            response["_paper_shadow_observation"] = {
                "variant": "m5_ema_trend_fallback", "status": "SHADOW_ERROR",
                "candidate": False, "reference_outcome_status": "UNAVAILABLE",
            }
        # Never copy the OHLC history to the persistent JSON or public API:
        # it is used only to settle older eligible shadow candidates, as a
        # clearly labelled candle-close reference (not a broker fill).
        try:
            response["_paper_combo_shadow_observation"] = _shadow_combo_observation(
                result, market_data, freshness, observed_at_utc,
                raw_signal, candle_time, price,
            )
        except Exception:
            logger.exception("Optional 2.4.24 combo shadow failed; baseline unchanged")
            response["_paper_combo_shadow_observation"] = {
                "schema": V2424_COMBO_SCHEMA, "variant": "m5_ema_plus_m1_three",
                "status": "SHADOW_ERROR", "candidate": False,
                "no_actual_entry_or_broker_execution": True,
            }
        response["_paper_shadow_closed_m1"] = {
            pd.Timestamp(idx).isoformat(): float(value)
            for idx, value in market_data["1min"]["close"].items()
        }

    return make_json_safe(response)


# ==================================================
# API: SIGNAL HISTORY
# ==================================================

@app.get("/api/signals/history")
def get_signal_history(
    limit: int = Query(default=50, ge=1, le=500)
):
    records = list(SIGNAL_HISTORY)[-limit:]

    return make_json_safe({
        "count": len(records),
        "history": records
    })


# ==================================================
# API: VIRTUAL TRADES
# ==================================================

@app.get("/api/virtual-trades")
def get_virtual_trades(
    limit: int = Query(default=50, ge=1, le=500)
):
    trades = list(VIRTUAL_TRADES)

    closed = [
        trade for trade in trades
        if trade["status"] == "CLOSED"
    ]

    wins = sum(1 for trade in closed if trade["outcome"] == "WIN")
    losses = sum(1 for trade in closed if trade["outcome"] == "LOSS")
    draws = sum(1 for trade in closed if trade["outcome"] == "DRAW")
    open_count = sum(1 for trade in trades if trade["status"] == "OPEN")
    unresolved_count = sum(1 for trade in trades if trade["status"] == "UNRESOLVED")

    win_rate = (
        round(wins / len(closed) * 100, 2)
        if closed else None
    )

    return make_json_safe({
        "strategy_version": VERSION,
        "total_trades": len(trades),
        "open_trades": open_count,
        "unresolved_trades": unresolved_count,
        "closed_trades": len(closed),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate_percent": win_rate,
        "trades": trades[-limit:]
    })


# ==================================================
# NORMAL FOREX SESSION AND WEEKLY HISTORY
# ==================================================

def _regular_forex_candle_mask(df, timeframe):
    """True only when the WHOLE candle is in the normal Forex session.

    The usual convention is Sunday 17:00 to Friday 17:00 New York time.
    The IANA timezone handles Eastern daylight saving automatically.
    Source timestamps represent candle opens, not closes.
    """
    if df.empty:
        return np.zeros(0, dtype=bool)
    start_ny = df.index.tz_convert(FX_MARKET_TIMEZONE)
    end_ny = (df.index + pd.Timedelta(TIMEFRAMES[timeframe])).tz_convert(
        FX_MARKET_TIMEZONE
    )
    opening_minute = 17 * 60

    def in_session(idx, is_close):
        weekday = idx.dayofweek
        minutes = idx.hour * 60 + idx.minute + idx.second / 60.0
        friday_ok = (minutes <= opening_minute) if is_close else (minutes < opening_minute)
        return (
            (weekday >= 0) & (weekday <= 3)
        ) | (
            (weekday == 4) & friday_ok
        ) | (
            (weekday == 6) & (minutes >= opening_minute)
        )

    return np.asarray(in_session(start_ny, False) & in_session(end_ny, True), dtype=bool)


def _regular_forex_filter(df, timeframe):
    return df.loc[_regular_forex_candle_mask(df, timeframe)].copy()


def _last_completed_friday_anchors(number_of_weeks, now=None):
    """Fridays at 17:00 New York wall clock, latest fully completed first."""
    now_ny = (datetime.now(FX_MARKET_TIMEZONE) if now is None else
              pd.Timestamp(now).tz_convert(FX_MARKET_TIMEZONE).to_pydatetime())
    friday_date = now_ny.date() - timedelta(days=(now_ny.weekday() - 4) % 7)
    this_friday_end = datetime.combine(friday_date, time(17), FX_MARKET_TIMEZONE)
    if this_friday_end > now_ny:
        friday_date -= timedelta(days=7)
    return [
        pd.Timestamp(datetime.combine(
            friday_date - timedelta(days=7 * i), time(17), FX_MARKET_TIMEZONE
        ))
        for i in range(number_of_weeks)
    ]


def _payout_analysis(wins, losses, draws):
    closed = wins + losses + draws
    decided = wins + losses
    result = {}
    for rate in PAYOUT_RATES:
        net_units = wins * rate - losses
        result[str(int(rate * 100))] = {
            "payout_percent": int(rate * 100),
            "net_units_per_1_unit_stake": round(net_units, 4),
            "return_on_total_stakes_percent": (
                round(net_units * 100 / closed, 2) if closed else None
            ),
            "break_even_win_rate_excluding_draws_percent": round(
                100 / (1 + rate), 2
            ),
        }
    return {
        "payout_rates": result,
        "win_rate_excluding_draws_percent": (
            round(100 * wins / decided, 2) if decided else None
        ),
        "draw_policy": "RETURN_STAKE_ZERO_PROFIT",
        "stake_unit": 1,
        "closed_trades": int(closed),
        "notes": (
            "Модель бинарных опционов: WIN +ставка×выплата, LOSS -ставка, "
            "DRAW возврат ставки. Не учитывает реальное исполнение брокера."
        ),
    }


def _expiry_outcome(signal, entry_price, exit_price):
    diff = exit_price - entry_price
    if diff == 0:
        return "DRAW"
    if (signal == "CALL" and diff > 0) or (signal == "PUT" and diff < 0):
        return "WIN"
    return "LOSS"


def _settle_signal_events_for_expiry(events, m1, expiry_timeframe):
    """Compare expiries on the SAME entry signals and SAME M1 dataset."""
    wins = losses = draws = unresolved = 0
    for event in events:
        expiry = event["entry_time"] + TIMEFRAMES[expiry_timeframe]
        data = _m1_candle_at_expiry(m1, expiry)
        if data is None:
            unresolved += 1
            continue
        outcome = _expiry_outcome(
            event["signal"], event["entry_price"], data["exit_price"]
        )
        if outcome == "WIN":
            wins += 1
        elif outcome == "LOSS":
            losses += 1
        else:
            draws += 1
    closed = wins + losses + draws
    return {
        "expiry_timeframe": expiry_timeframe,
        "signals_generated": len(events),
        "closed_trades": closed,
        "unresolved_expiry_candles": unresolved,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate_percent": round(100 * wins / closed, 2) if closed else None,
        "payout_analysis": _payout_analysis(wins, losses, draws),
    }

# ==================================================
# HISTORICAL BACKTEST HELPERS
# ==================================================

def _closed_candle_slice(df, timeframe, evaluation_time, max_rows=150):
    """Only candles closed by `evaluation_time`, never later.

    Twelve Data stamps the *open* of each OHLC candle. For a candle to
    be visible at evaluation_time, open + timeframe <= evaluation_time.
    An explicit Pandas time-index lookup avoids mixing raw timestamp units.
    This helper also independently validates its own output: fail closed
    rather than silently backtest on future candles.
    """
    evaluation_time = pd.Timestamp(evaluation_time)
    if evaluation_time.tzinfo is None:
        raise ValueError("Backtest evaluation_time must be timezone-aware UTC")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Backtest candles must have a DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("Backtest candle indexes must be timezone-aware UTC")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise ValueError("Backtest candles must be chronologically sorted and unique")

    duration = TIMEFRAMES[timeframe]
    last_allowed_open = evaluation_time - duration
    # Native timestamp search on Pandas DatetimeIndex, not nanosecond int64.
    end = int(df.index.searchsorted(last_allowed_open, side="right"))
    result = df.iloc[max(0, end - max_rows):end]
    if len(result) and result.index[-1] + duration > evaluation_time:
        raise RuntimeError(
            f"LOOKAHEAD_BLOCKED: {timeframe}: last_open={result.index[-1]} "
            f"evaluation_time={evaluation_time}"
        )
    return result


def _increment_counter(counter, key):
    key = str(key)
    counter[key] = int(counter.get(key, 0)) + 1


def _classify_evaluation_stage(result):
    """One disjoint reason per M1 evaluation; H1 -> M15 -> M5 -> M1."""
    a = result["analysis"]
    h1 = a["H1"]["signal"]
    if h1 == "WAIT":
        return "H1_WAIT"
    m15 = a["M15"]["signal"]
    if m15 == "WAIT":
        return "M15_WAIT"
    if m15 != h1:
        return "M15_OPPOSITE"
    m5 = a["M5"]["signal"]
    if m5 == "WAIT":
        return "M5_WAIT"
    if m5 != h1:
        return "M5_OPPOSITE"
    m1 = a["M1"]["signal"]
    if m1 == "WAIT":
        return "M1_WAIT"
    if m1 != h1:
        return "M1_OPPOSITE"
    return "SIGNAL" if result["signal"] in ("CALL", "PUT") else "SCORE_BELOW_70"


def _new_funnel_counts():
    return {
        "H1_WAIT": 0,
        "M15_WAIT": 0,
        "M15_OPPOSITE": 0,
        "M5_WAIT": 0,
        "M5_OPPOSITE": 0,
        "M1_WAIT": 0,
        "M1_OPPOSITE": 0,
        "SCORE_BELOW_70": 0,
        "SIGNAL": 0,
    }


def run_historical_backtest(
    pair, expiry_timeframe, candle_count,
    market_mode="regular_forex", history_override=None,
    collect_signal_events=False,
):
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Недопустимый market_mode")

    raw_history = (history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count)
        for tf in ANALYSIS_TIMEFRAMES
    })
    raw_counts = {tf: int(len(raw_history[tf])) for tf in ANALYSIS_TIMEFRAMES}
    history = {
        tf: (_regular_forex_filter(raw_history[tf], tf)
             if market_mode == "regular_forex" else raw_history[tf].copy())
        for tf in ANALYSIS_TIMEFRAMES
    }
    if any(len(df) == 0 for df in history.values()):
        raise HTTPException(status_code=422, detail="Нет свечей внутри выбранной торговой сессии")
    excluded_counts = {
        tf: raw_counts[tf] - len(history[tf]) for tf in ANALYSIS_TIMEFRAMES
    }
    m1 = history["1min"]

    if len(m1) < 1000:
        raise HTTPException(
            status_code=502,
            detail=f"Для backtest получено мало M1 свечей: {len(m1)}"
        )

    expiry_duration = TIMEFRAMES[expiry_timeframe]
    evaluated = 0
    skipped = 0
    signals = 0
    wins = 0
    losses = 0
    draws = 0
    unresolved_expiry = 0
    trades = []
    signal_events = [] if collect_signal_events else None

    # These are *M1 evaluation observations*, not unique H1/M15/M5 events.
    evaluation_funnel = _new_funnel_counts()
    directional_funnel = {
        side: {
            "h1_direction": 0,
            "h1_m15_aligned": 0,
            "h1_m15_m5_aligned": 0,
            "all_four_aligned": 0,
            "confirmed_signals": 0,
        }
        for side in ("CALL", "PUT")
    }
    m5_wait_reasons = {
        "unique_closed_m5_candles": 0,
        "fvg_reasons": {},
        "order_block_reasons": {},
        "sweep_failed_checks": {},
        "diagnostic_mismatch_counts": {},
    }
    m1_entry_wait_checks = {"evaluations": 0, "failed_checks": {}}
    diagnosed_m5_candles = set()

    timeframe_signals = {
        tf: {"CALL": 0, "PUT": 0, "WAIT": 0}
        for tf in ("H1", "M15", "M5", "M1")
    }
    m15_structures = {"BOS": 0, "CHoCH": 0, "NONE": 0}
    m15_market_structures = {}
    m15_swing_totals = {"highs": 0, "lows": 0, "observations": 0}
    m15_breaks = {"bullish": 0, "bearish": 0}
    m15_memory_status_counts = {}  # Наблюдения, не уникальные торговые события
    m15_memory_age_counts = {}
    m5_components = {
        "sweep_bullish": 0, "sweep_bearish": 0,
        "fvg_call": 0, "fvg_put": 0, "fvg_wait": 0,
        "ob_call": 0, "ob_put": 0, "ob_wait": 0,
        "conflicting_setups": 0
    }
    m1_filters = {
        "breakout_call": 0, "breakout_put": 0,
        "body_filter_pass": 0, "body_filter_fail": 0,
        "range_filter_pass": 0, "range_filter_fail": 0
    }
    final_signals = {"CALL": 0, "PUT": 0, "WAIT": 0}
    final_wait_reasons = {}

    # Audit only: chronological integrity and representative market snapshots.
    # This does not change signal scoring, filters, or trade settlement.
    audit_last_candle_times = {tf: set() for tf in ANALYSIS_TIMEFRAMES}
    audit_signal_signatures = set()
    audit_m1_close_values = set()
    audit_samples = []
    audit_temporal_violations = 0
    audit_m1_window_mismatch = 0
    audit_first_signature = None
    audit_signature_changes = 0
    audit_sample_indices = {0, len(m1) // 4, len(m1) // 2,
                            (3 * len(m1)) // 4, len(m1) - 1}

    # Для каждого закрытия M1 строим срез только из свечей старших ТФ,
    # которые уже закрылись к моменту оценки. Торговые правила не меняются.
    for i in range(len(m1)):
        m1_open_time = m1.index[i]
        evaluation_time = m1_open_time + TIMEFRAMES["1min"]

        window = {
            tf: _closed_candle_slice(
                history[tf], tf, evaluation_time, max_rows=CANDLE_LIMIT
            )
            for tf in ANALYSIS_TIMEFRAMES
        }

        if any(len(window[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            skipped += 1
            continue

        # Independent time guard: every single evaluation must be chronological.
        # If one slice is wrong, STOP immediately; a backtest based on future
        # candles must never return plausible-looking WIN/LOSS/WAIT statistics.
        bad_windows = {
            tf: {
                "last_open": window[tf].index[-1].isoformat(),
                "should_be_closed_by": evaluation_time.isoformat(),
            }
            for tf in ANALYSIS_TIMEFRAMES
            if window[tf].index[-1] + TIMEFRAMES[tf] > evaluation_time
        }
        if window["1min"].index[-1] != m1_open_time:
            bad_windows["1min"] = {
                "last_open": window["1min"].index[-1].isoformat(),
                "expected_open": m1_open_time.isoformat(),
            }
        if bad_windows:
            logger.error(
                "Backtest chronological guard failed: pair=%s index=%d %s",
                pair, i, bad_windows,
            )
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "BACKTEST_LOOKAHEAD_BLOCKED",
                    "message": "Некорректные временные срезы: будущие свечи или M1 не совпадает с проверяемым моментом",
                    "evaluation_time": evaluation_time.isoformat(),
                    "bad_windows": bad_windows,
                    "strategy_version": VERSION,
                },
            )

        evaluated += 1
        result = analyze_multi_timeframe(window, include_m5_diagnostics=False)
        analysis = result["analysis"]

        for tf in ANALYSIS_TIMEFRAMES:
            last_open = window[tf].index[-1]
            audit_last_candle_times[tf].add(last_open.isoformat())
            if last_open + TIMEFRAMES[tf] > evaluation_time:
                audit_temporal_violations += 1
        if window["1min"].index[-1] != m1_open_time:
            audit_m1_window_mismatch += 1
        audit_m1_close_values.add(float(window["1min"].iloc[-1]["close"]))

        signature = (
            analysis["H1"]["signal"], analysis["M15"]["signal"],
            analysis["M15"].get("structure"),
            analysis["M15"].get("event_age_bars"),
            analysis["M5"]["signal"], analysis["M5"].get("fvg"),
            analysis["M5"].get("order_block"),
            analysis["M1"]["signal"],
            analysis["M1"].get("breakout_call"),
            analysis["M1"].get("breakout_put"),
        )
        audit_signal_signatures.add(signature)
        if audit_first_signature is None:
            audit_first_signature = signature
        elif signature != audit_first_signature:
            audit_signature_changes += 1

        if i in audit_sample_indices or evaluated == 1:
            audit_samples.append({
                "evaluation_time": evaluation_time.isoformat(),
                "m1_open_time": m1_open_time.isoformat(),
                "last_closed_candle_open_times": {
                    tf: window[tf].index[-1].isoformat()
                    for tf in ANALYSIS_TIMEFRAMES
                },
                "last_closed_candle_prices": {
                    tf: float(window[tf].iloc[-1]["close"])
                    for tf in ANALYSIS_TIMEFRAMES
                },
                "m15_memory_age": analysis["M15"].get("event_age_bars"),
                "alignment": result["alignment"],
                "final_signal": result["signal"],
            })

        # Частота направлений каждого отдельного фильтра.
        for label in ("H1", "M15", "M5", "M1"):
            _increment_counter(timeframe_signals[label], analysis[label]["signal"])

        # Диагностика M15: тип структуры, состояние рынка, доступность swing.
        m15 = analysis["M15"]
        _increment_counter(m15_structures, m15.get("structure", "NONE"))
        _increment_counter(m15_market_structures, m15.get("market_structure", "UNKNOWN"))
        m15_swing_totals["highs"] += int(m15.get("confirmed_swing_highs", 0))
        m15_swing_totals["lows"] += int(m15.get("confirmed_swing_lows", 0))
        m15_swing_totals["observations"] += 1
        if m15.get("bullish_break_detected"):
            m15_breaks["bullish"] += 1
        if m15.get("bearish_break_detected"):
            m15_breaks["bearish"] += 1
        _increment_counter(m15_memory_status_counts, m15.get("memory_status", "UNKNOWN"))
        if m15.get("memory_status") in ("FRESH", "REMEMBERED"):
            _increment_counter(m15_memory_age_counts, m15.get("event_age_bars", "UNKNOWN"))

        # Диагностика отдельных моделей M5, включая конфликты направлений.
        m5 = analysis["M5"]
        sweep = m5.get("liquidity_sweep", {})
        if sweep.get("bullish"):
            m5_components["sweep_bullish"] += 1
        if sweep.get("bearish"):
            m5_components["sweep_bearish"] += 1
        fvg = m5.get("fvg", "WAIT")
        ob = m5.get("order_block", "WAIT")
        _increment_counter(m5_components, f"fvg_{str(fvg).lower()}")
        _increment_counter(m5_components, f"ob_{str(ob).lower()}")
        details = m5.get("details", {})
        if details.get("call_points_total", 0) > 0 and details.get("put_points_total", 0) > 0:
            m5_components["conflicting_setups"] += 1

        # Диагностика M1: отдельно пробой, тело и размер свечи.
        m1_analysis = analysis["M1"]
        for field in ("breakout_call", "breakout_put", "body_filter_pass", "range_filter_pass"):
            if m1_analysis.get(field):
                m1_filters[field] += 1
        if "body_filter_pass" in m1_analysis:
            fail_key = "body_filter_fail" if not m1_analysis["body_filter_pass"] else None
            if fail_key:
                m1_filters[fail_key] += 1
        if "range_filter_pass" in m1_analysis:
            fail_key = "range_filter_fail" if not m1_analysis["range_filter_pass"] else None
            if fail_key:
                m1_filters[fail_key] += 1

        # Disjoint funnel stages: each snapshot counted once.
        stage = _classify_evaluation_stage(result)
        evaluation_funnel[stage] += 1
        side = analysis["H1"]["signal"]
        if side in directional_funnel:
            dfunnel = directional_funnel[side]
            dfunnel["h1_direction"] += 1
            if analysis["M15"]["signal"] == side:
                dfunnel["h1_m15_aligned"] += 1
                if analysis["M5"]["signal"] == side:
                    dfunnel["h1_m15_m5_aligned"] += 1
                    if analysis["M1"]["signal"] == side:
                        dfunnel["all_four_aligned"] += 1
                        if result["signal"] == side:
                            dfunnel["confirmed_signals"] += 1

            # Rich M5 diagnostics only when this is the first blocking stage;
            # deduplicate by closed M5 candle + direction to avoid counting
            # the same M5 observation once per M1 minute.
            if stage == "M5_WAIT":
                m5_key = (window["5min"].index[-1], side)
                if m5_key not in diagnosed_m5_candles:
                    diagnosed_m5_candles.add(m5_key)
                    diag = diagnose_m5(
                        window["5min"],
                        bool(m5["liquidity_sweep"]["bullish"]),
                        bool(m5["liquidity_sweep"]["bearish"]),
                        m5["fvg"], m5["order_block"]
                    )
                    m5_wait_reasons["unique_closed_m5_candles"] += 1
                    _increment_counter(m5_wait_reasons["fvg_reasons"],
                                       diag["fvg"].get("reason", "UNKNOWN"))
                    _increment_counter(m5_wait_reasons["order_block_reasons"],
                                       diag["order_block"].get("reason", "UNKNOWN"))
                    sweep_side = "bullish" if side == "CALL" else "bearish"
                    for check in diag["liquidity_sweep"][sweep_side].get("failed_checks", []):
                        _increment_counter(m5_wait_reasons["sweep_failed_checks"], check)
                    for check, passed in diag["consistency_checks"].items():
                        if not passed:
                            _increment_counter(m5_wait_reasons["diagnostic_mismatch_counts"], check)

            # We analyze M1 blockers only after H1, M15 and M5 all agree.
            if stage == "M1_WAIT":
                m1_entry_wait_checks["evaluations"] += 1
                for check in m1_analysis.get("failed_checks", []):
                    _increment_counter(m1_entry_wait_checks["failed_checks"], check)

        _increment_counter(final_signals, result["signal"])
        if result["signal"] == "WAIT":
            _increment_counter(final_wait_reasons, result["reason"])
            continue

        signals += 1
        entry_price = float(m1.iloc[i]["close"])
        entry_time = m1_open_time + TIMEFRAMES["1min"]
        expiry_at = entry_time + expiry_duration
        if signal_events is not None:
            signal_events.append({
                "signal": result["signal"],
                "entry_price": entry_price,
                "entry_time": entry_time,
            })
        # Exact expiration price: M1 candle opens at expiry - 1m and
        # closes at expiry. Missing candle means unresolved, never a guess.
        exit_data = _m1_candle_at_expiry(m1, expiry_at)
        if exit_data is None:
            unresolved_expiry += 1
            continue

        exit_time = expiry_at
        exit_price = exit_data["exit_price"]

        if result["signal"] == "CALL":
            if exit_price > entry_price:
                outcome = "WIN"
                wins += 1
            elif exit_price < entry_price:
                outcome = "LOSS"
                losses += 1
            else:
                outcome = "DRAW"
                draws += 1
        else:
            if exit_price < entry_price:
                outcome = "WIN"
                wins += 1
            elif exit_price > entry_price:
                outcome = "LOSS"
                losses += 1
            else:
                outcome = "DRAW"
                draws += 1

        if len(trades) < 200:
            trades.append({
                "pair": pair,
                "signal": result["signal"],
                "entry_time": entry_time.isoformat(),
                "entry_price": entry_price,
                "expiry_at": expiry_at.isoformat(),
                "exit_time": exit_time.isoformat(),
                "exit_candle_open_time": exit_data["exit_candle_open_time"],
                "exit_price": exit_price,
                "outcome": outcome,
                "score": result["score"]
            })

    closed_trades = wins + losses + draws
    win_rate = round(wins / closed_trades * 100, 2) if closed_trades else None

    audit_warnings = []
    if audit_temporal_violations:
        audit_warnings.append("FUTURE_CANDLES_IN_HISTORICAL_SLICES")
    if audit_m1_window_mismatch:
        audit_warnings.append("M1_WINDOW_NOT_ALIGNED_WITH_EVALUATION")
    if evaluated >= 100:
        for tf in ("1min", "5min", "15min", "1h"):
            if len(audit_last_candle_times[tf]) <= 1:
                audit_warnings.append(f"FROZEN_LAST_CLOSED_CANDLE_{tf}")
        if len(audit_signal_signatures) == 1:
            audit_warnings.append("IDENTICAL_SIGNAL_DIAGNOSTICS_AT_ALL_TIMES")
        if len(audit_m1_close_values) == 1:
            audit_warnings.append("IDENTICAL_M1_CLOSE_AT_ALL_TIMES")
    if audit_temporal_violations or audit_m1_window_mismatch:
        raise HTTPException(
            status_code=502,
            detail={
                "error": "BACKTEST_LOOKAHEAD_BLOCKED",
                "message": "Исторические свечи содержат будущее относительно времени проверки",
                "future_candle_violations": audit_temporal_violations,
                "m1_window_alignment_violations": audit_m1_window_mismatch,
                "strategy_version": VERSION,
            },
        )
    audit = {
        "status": "SUSPICIOUS" if audit_warnings else "CHECKED",
        "warnings": audit_warnings,
        "slice_engine": "pandas_datetime_searchsorted_v2",
        "integrity_guard_enabled": True,
        "time_basis": "UTC; Twelve Data candles indexed by opening time",
        "history_ranges": {
            tf: {
                "rows": int(len(history[tf])),
                "first_candle_open": history[tf].index[0].isoformat(),
                "last_candle_open": history[tf].index[-1].isoformat(),
            }
            for tf in ANALYSIS_TIMEFRAMES
        },
        "unique_last_closed_candle_times": {
            tf: len(audit_last_candle_times[tf])
            for tf in ANALYSIS_TIMEFRAMES
        },
        "unique_m1_close_values": len(audit_m1_close_values),
        "unique_signal_diagnostic_signatures": len(audit_signal_signatures),
        "observations_differing_from_first_signature": audit_signature_changes,
        "future_candle_violations": audit_temporal_violations,
        "m1_window_alignment_violations": audit_m1_window_mismatch,
        "sample_evaluations": audit_samples,
    }

    output = {
        "strategy_version": VERSION,
        "pair": pair,
        "expiry_timeframe": expiry_timeframe,
        "market_mode": market_mode,
        "session_filter": {
            "timezone": "America/New_York",
            "hours": "Sunday 17:00 through Friday 17:00 ET",
            "whole_candle_must_fit_session": True,
            "raw_candles": raw_counts,
            "excluded_candles": {k: int(v) for k, v in excluded_counts.items()},
            "retained_candles": {tf: int(len(history[tf])) for tf in ANALYSIS_TIMEFRAMES},
        },
        "payout_analysis": _payout_analysis(wins, losses, draws),
        "requested_m1_candles": candle_count,
        "available_candles": {tf: int(len(history[tf])) for tf in ANALYSIS_TIMEFRAMES},
        "evaluated_points": evaluated,
        "skipped_points_insufficient_history": skipped,
        "signals_generated": signals,
        "closed_trades": closed_trades,
        "unresolved_expiry_candles": unresolved_expiry,
        "signals_per_1000_evaluations": round(signals * 1000 / evaluated, 2) if evaluated else 0,
        "signal_rate_percent": round(signals * 100 / evaluated, 3) if evaluated else 0,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate_percent": win_rate,
        "trades_returned": len(trades),
        "trades": trades,
        "backtest_data_audit": audit,
        "diagnostics": {
            "timeframe_signal_counts": timeframe_signals,
            "m15": {
                "structure_counts": m15_structures,
                "market_structure_counts": m15_market_structures,
                "average_confirmed_swings_per_evaluation": {
                    "highs": round(m15_swing_totals["highs"] / m15_swing_totals["observations"], 2) if evaluated else 0,
                    "lows": round(m15_swing_totals["lows"] / m15_swing_totals["observations"], 2) if evaluated else 0
                },
                "break_detections": m15_breaks,
                "memory_window_bars": M15_MEMORY_BARS,
                "memory_status_observations": m15_memory_status_counts,
                "memory_age_observations": m15_memory_age_counts
            },
            "m5": m5_components,
            "m1": m1_filters,
            "final_signal_counts": final_signals,
            "final_wait_reasons": final_wait_reasons,
            "wait_funnel": {
                "evaluations": evaluated,
                "stages": evaluation_funnel,
                "directional": directional_funnel,
                "description": (
                    "Каждая проверенная закрытая M1 свеча учитывается один раз; "
                    "ступени воронки взаимоисключающие. H1/M15/M5 события "
                    "могут повторяться в разных M1 наблюдениях."
                ),
            },
            "targeted_blockers": {
                "m5_when_h1_m15_aligned": m5_wait_reasons,
                "m1_when_h1_m15_m5_aligned": m1_entry_wait_checks,
            }
        },
        "limitations": [
            "Backtest использует доступную историю Twelve Data и текущие правила стратегии.",
            "Комиссии, спред, проскальзывание и выплаты брокера не учитываются.",
            "Результат не гарантирует будущую доходность.",
            "Если сделок больше 200, в ответе показаны только первые 200; итоговая статистика учитывает все закрытые сделки.",
            "Статистика M15 memory считает наблюдения на M1-срезах; это не уникальные события BOS/CHoCH.",
            "Диагностика показывает частоту условий фильтров, но сама по себе не доказывает прибыльность стратегии.",
            "Экспирация измеряется по закрытию M1 свечи ровно в момент expiry_at; если такой свечи нет, исход остаётся неопределённым.",
            "Статистика воронки — по проверкам M1, а не независимым торговым возможностям; соседние проверки статистически зависимы.",
            "WIN/LOSS не учитывает цену входа/выхода на брокере и скорость исполнения.",
            "backtest_data_audit проверяет временную целостность и разнообразие результатов; предупреждения требуют проверки входных свечей."
        ]
    }
    if signal_events is not None:
        output["_signal_events_for_comparison"] = signal_events
    return output


# ==================================================
# API: HISTORICAL BACKTEST
# ==================================================

@app.post("/api/backtest")
def historical_backtest(req: BacktestRequest):
    pair = req.pair.strip().upper()
    expiry_timeframe = req.timeframe.strip()

    if pair not in ALLOWED_PAIRS:
        raise HTTPException(
            status_code=400,
            detail="Эта валютная пара не поддерживается"
        )

    if expiry_timeframe not in ("1min", "5min"):
        raise HTTPException(
            status_code=400,
            detail="Для backtest разрешена экспирация 1min или 5min"
        )

    result = run_historical_backtest(
        pair=pair,
        expiry_timeframe=expiry_timeframe,
        candle_count=req.candles,
        market_mode=req.market_mode,
    )

    return make_json_safe(result)


@app.post("/api/backtest/compare")
def compare_expiry_across_weeks(req: BacktestCompareRequest):
    """Compare 1m and 5m settlement from identical signals in separate weeks.

    One Twelve Data request per TF per week. Historical windows are anchored
    at the LAST fully completed Friday 17:00 ET and at previous Fridays.
    The window uses up to candles_per_week M1 source candles: it is a SAMPLE,
    not necessarily a complete trading week.
    """
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Эта валютная пара не поддерживается")

    weekly = []
    failures = []
    total = {expiry: {"signals_generated": 0, "closed_trades": 0,
                      "unresolved_expiry_candles": 0,
                      "wins": 0, "losses": 0, "draws": 0}
             for expiry in ("1min", "5min")}

    for week_end in _last_completed_friday_anchors(req.weeks):
        try:
            input_history = {
                tf: get_market_data(
                    pair, tf, outputsize=req.candles_per_week,
                    end_date=week_end.tz_convert("UTC"),
                )
                for tf in ANALYSIS_TIMEFRAMES
            }
            report = run_historical_backtest(
                pair=pair,
                expiry_timeframe="1min",
                candle_count=req.candles_per_week,
                market_mode="regular_forex",
                history_override=input_history,
                collect_signal_events=True,
            )
            events = report.pop("_signal_events_for_comparison")
            clean_m1 = _regular_forex_filter(input_history["1min"], "1min")

            one_min = {
                "expiry_timeframe": "1min",
                "signals_generated": report["signals_generated"],
                "closed_trades": report["closed_trades"],
                "unresolved_expiry_candles": report["unresolved_expiry_candles"],
                "wins": report["wins"], "losses": report["losses"],
                "draws": report["draws"],
                "win_rate_percent": report["win_rate_percent"],
                "payout_analysis": report["payout_analysis"],
            }
            five_min = _settle_signal_events_for_expiry(
                events, clean_m1, "5min"
            )
            for expiry, result in (("1min", one_min), ("5min", five_min)):
                for metric in total[expiry]:
                    total[expiry][metric] += int(result[metric])

            weekly.append({
                "week_end_new_york": week_end.isoformat(),
                "week_end_utc": week_end.tz_convert("UTC").isoformat(),
                "evaluated_points": report["evaluated_points"],
                "skipped_points_insufficient_history": report[
                    "skipped_points_insufficient_history"
                ],
                "session_filter": report["session_filter"],
                "data_audit": {
                    "status": report["backtest_data_audit"]["status"],
                    "warnings": report["backtest_data_audit"]["warnings"],
                    "future_candle_violations": report["backtest_data_audit"][
                        "future_candle_violations"
                    ],
                    "m1_window_alignment_violations": report["backtest_data_audit"][
                        "m1_window_alignment_violations"
                    ],
                },
                "expiry_results": {"1min": one_min, "5min": five_min},
            })
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get("error") == "BACKTEST_LOOKAHEAD_BLOCKED":
                # A chronology violation invalidates the entire comparison.
                raise
            failures.append({
                "week_end_new_york": week_end.isoformat(),
                "error": make_json_safe(exc.detail),
                "status_code": exc.status_code,
            })

    if not weekly:
        raise HTTPException(
            status_code=502,
            detail={"error": "NO_VALID_WEEKS", "failures": failures,
                    "hint": "Проверьте лимит Twelve Data и доступность истории"},
        )

    overall = {}
    for expiry, stats in total.items():
        wins, losses, draws = stats["wins"], stats["losses"], stats["draws"]
        overall[expiry] = {
            **stats,
            "win_rate_percent": (
                round(100 * wins / stats["closed_trades"], 2)
                if stats["closed_trades"] else None
            ),
            "payout_analysis": _payout_analysis(wins, losses, draws),
        }

    return make_json_safe({
        "strategy_version": VERSION,
        "pair": pair,
        "market_mode": "regular_forex",
        "requested_weeks": req.weeks,
        "completed_weeks": len(weekly),
        "partial": bool(failures),
        "candles_per_week_requested": req.candles_per_week,
        "week_sampling": "Отдельные исторические окна перед пятничным закрытием; не вся неделя",
        "rates_percent": [70, 80, 90],
        "weeks": weekly,
        "failures": failures,
        "overall": overall,
        "limitations": [
            "До четырёх запросов Twelve Data на неделю; тариф и доступная история могут ограничивать результат.",
            "Свечи внутри обычной сессии Forex (America/New_York), не котировки OTC.",
            "Выборка ограничена candles_per_week свечами M1 на неделю; это не полные пять торговых дней.",
            "Обе экспирации проверены на ОДНИХ сигналах и одной M1 истории для каждого окна.",
            "Свечи выходных отбрасываются до расчётов индикаторов; результат не совместим с OTC котировками брокера.",
            "Не учитываются спред, задержки исполнения и реальные выплаты; ничья означает возврат ставки.",
            "Исторические сигналы соседних M1 свечей зависимы, выборка может быть малой.",
        ],
    })


# ==================================================
# ROBUSTNESS BACKTEST: EXECUTION PROXIES AND COOLDOWN
# ==================================================

def _pip_size_for_pair(pair):
    """Conventional pip sizes (0.01 for JPY-quote pairs, else 0.0001)."""
    return 0.01 if pair.upper().endswith("/JPY") else 0.0001


def _select_cooldown_events(events, cooldown_minutes):
    """Select chronologically separated entries; no strategy rule is changed.

    The original raw events are still included in the report. A cooldown is a
    reporting variant only, not a new /api/signal condition.
    """
    ordered = sorted(events, key=lambda e: pd.Timestamp(e["entry_time"]))
    accepted = []
    previous = None
    spacing = pd.Timedelta(minutes=cooldown_minutes)
    for event in ordered:
        timestamp = pd.Timestamp(event["entry_time"])
        if timestamp.tzinfo is None:
            raise ValueError("Robustness event timestamps must be timezone-aware")
        if previous is None or timestamp - previous >= spacing:
            accepted.append(event)
            previous = timestamp
    return accepted


def _simulate_execution(events, m1, pair, expiry_timeframe,
                        delay_minutes=0, adverse_slippage_pips=0.0,
                        collect_hours=False):
    """Evaluate an explicitly labeled *M1 candle-open execution proxy*.

    No tick data exists, so no sub-minute latency or actual fill prices are
    inferred. The original signal appears after a completed M1 candle (time T).
    Entry is the M1 candle OPEN at T + delay_minutes, if present. Exit uses the
    M1 close ending at entry time + requested expiry. An unfavorable pip offset
    is applied to entry alone for sensitivity testing. Weekend gaps or missing
    expiry candles produce UNRESOLVED, never invented WIN/LOSS results.
    """
    if expiry_timeframe not in ("1min", "5min"):
        raise ValueError("Unsupported expiry timeframe")
    if delay_minutes not in (0, 1):
        raise ValueError("Execution delay must be 0 or 1 whole minute")
    if adverse_slippage_pips not in (0.0, 0.2, 0.5):
        raise ValueError("Unsupported slippage scenario")
    pip = _pip_size_for_pair(pair)
    counts = {"signals_generated": int(len(events)), "closed_trades": 0,
              "unresolved_entry_candles": 0, "unresolved_expiry_candles": 0,
              "wins": 0, "losses": 0, "draws": 0}
    hour_counts = {}
    gap_pips = []
    gap_directional_pips = []
    for event in events:
        signal = event["signal"]
        if signal not in ("CALL", "PUT"):
            raise ValueError("Invalid historical signal direction")
        signal_time = pd.Timestamp(event["entry_time"])
        if signal_time.tzinfo is None:
            raise ValueError("Robustness event time must be timezone-aware")
        entry_time = signal_time + pd.Timedelta(minutes=delay_minutes)
        # An entry candle must actually exist in the filtered regular-Forex M1.
        if entry_time not in m1.index:
            counts["unresolved_entry_candles"] += 1
            continue
        entry_row = m1.loc[entry_time]
        if isinstance(entry_row, pd.DataFrame):
            raise ValueError("Duplicate entry candle; cannot evaluate fill")
        entry_open = float(entry_row["open"])
        reference_close = float(event["entry_price"])
        if delay_minutes == 0:
            gap = (entry_open - reference_close) / pip
            gap_pips.append(gap)
            gap_directional_pips.append(gap if signal == "CALL" else -gap)

        if signal == "CALL":
            simulated_entry = entry_open + adverse_slippage_pips * pip
        else:
            simulated_entry = entry_open - adverse_slippage_pips * pip
        if simulated_entry <= 0:
            counts["unresolved_entry_candles"] += 1
            continue
        expiry_at = entry_time + TIMEFRAMES[expiry_timeframe]
        exit_info = _m1_candle_at_expiry(m1, expiry_at)
        if exit_info is None:
            counts["unresolved_expiry_candles"] += 1
            continue
        outcome = _expiry_outcome(signal, simulated_entry, exit_info["exit_price"])
        counts[{"WIN":"wins", "LOSS":"losses", "DRAW":"draws"}[outcome]] += 1
        counts["closed_trades"] += 1
        if collect_hours:
            hour_key = entry_time.tz_convert(FX_MARKET_TIMEZONE).strftime("%H:00")
            hour = hour_counts.setdefault(hour_key, {"wins": 0, "losses": 0, "draws": 0})
            hour[{"WIN":"wins", "LOSS":"losses", "DRAW":"draws"}[outcome]] += 1

    wins, losses, draws = (counts[k] for k in ("wins", "losses", "draws"))
    closed = counts["closed_trades"]
    result = {
        **counts,
        "win_rate_percent": round(wins * 100 / closed, 2) if closed else None,
        "payout_analysis": _payout_analysis(wins, losses, draws),
        "entry_basis": "M1_OPEN_AT_SIGNAL_CLOSE_PLUS_WHOLE_MINUTE_DELAY",
        "expiry_basis": "M1_CLOSE_EXACTLY_AT_EXPIRY",
        "delay_minutes": delay_minutes,
        "adverse_slippage_pips": adverse_slippage_pips,
    }
    if collect_hours:
        result["by_entry_hour_new_york"] = {
            hour: {
                **c,
                "trades": sum(c.values()),
                "win_rate_excluding_draws_percent": (
                    round(100 * c["wins"] / (c["wins"] + c["losses"]), 2)
                    if c["wins"] + c["losses"] else None
                ),
                "net_units_80pct_per_unit_stake": round(c["wins"] * 0.80 - c["losses"], 4),
            }
            for hour, c in sorted(hour_counts.items())
        }
        result["signal_close_to_next_open_gap_pips"] = {
            "observations": len(gap_pips),
            "mean_absolute": round(float(np.mean(np.abs(gap_pips))), 4) if gap_pips else None,
            "max_absolute": round(float(np.max(np.abs(gap_pips))), 4) if gap_pips else None,
            "mean_adverse_directional": round(float(np.mean(gap_directional_pips)), 4)
                if gap_directional_pips else None,
        }
    return result


def _robustness_result_summary(result):
    """Compact snapshot for each weekly scenario."""
    return {
        k: result[k] for k in (
            "signals_generated", "closed_trades", "unresolved_entry_candles",
            "unresolved_expiry_candles", "wins", "losses", "draws", "win_rate_percent",
            "payout_analysis"
        )
    }


def _combine_robustness_reports(reports):
    totals = {
        "signals_generated": 0, "closed_trades": 0,
        "unresolved_entry_candles": 0, "unresolved_expiry_candles": 0,
        "wins": 0, "losses": 0, "draws": 0,
    }
    for report in reports:
        for k in totals:
            totals[k] += int(report[k])
    wins, losses, draws = totals["wins"], totals["losses"], totals["draws"]
    return {
        **totals,
        "win_rate_percent": (
            round(100 * wins / totals["closed_trades"], 2)
            if totals["closed_trades"] else None
        ),
        "payout_analysis": _payout_analysis(wins, losses, draws),
    }


# ==================================================
# PRICE/TIME AUDIT: NO TRADING LOGIC CHANGES
# ==================================================

def _pip_summary(values):
    """Distribution of REAL adjacent M1 opening/closing gaps in pips."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {
            "observations": 0, "mean_pips": None, "median_pips": None,
            "mean_absolute_pips": None, "median_absolute_pips": None,
            "p90_absolute_pips": None, "p99_absolute_pips": None,
            "maximum_absolute_pips": None, "positive": 0, "negative": 0,
            "zero": 0, "absolute_at_least_half_pip": 0,
            "absolute_at_least_one_pip": 0,
        }
    abs_vals = np.abs(arr)
    epsilon = 1e-8
    return {
        "observations": int(arr.size),
        "mean_pips": round(float(np.mean(arr)), 5),
        "median_pips": round(float(np.median(arr)), 5),
        "mean_absolute_pips": round(float(np.mean(abs_vals)), 5),
        "median_absolute_pips": round(float(np.median(abs_vals)), 5),
        "p90_absolute_pips": round(float(np.percentile(abs_vals, 90)), 5),
        "p99_absolute_pips": round(float(np.percentile(abs_vals, 99)), 5),
        "maximum_absolute_pips": round(float(np.max(abs_vals)), 5),
        "positive": int(np.sum(arr > epsilon)),
        "negative": int(np.sum(arr < -epsilon)),
        "zero": int(np.sum(np.abs(arr) <= epsilon)),
        "absolute_at_least_half_pip": int(np.sum(abs_vals + epsilon >= 0.5)),
        "absolute_at_least_one_pip": int(np.sum(abs_vals + epsilon >= 1.0)),
    }


def _audit_execution_price_gaps(events, m1, pair, expiry_timeframe):
    """Compare signal-close to next-M1-open, keeping SAME exit timestamp.

    This does NOT simulate tick-level fills and does NOT alter outcomes used
    anywhere else in the bot. It is deliberately a diagnostic-only function.
    """
    if expiry_timeframe not in ("1min", "5min"):
        raise ValueError("Unsupported audit expiry")
    if not m1.index.is_unique or not m1.index.is_monotonic_increasing:
        raise HTTPException(
            status_code=422,
            detail="PRICE_AUDIT_REQUIRES_SORTED_UNIQUE_M1_CANDLES",
        )
    pip = _pip_size_for_pair(pair)
    step = pd.Timedelta(minutes=1)
    tolerance = max(pip * 1e-5, 1e-12)
    close = m1["close"].to_numpy(dtype=float)
    opening = m1["open"].to_numpy(dtype=float)
    # IMPORTANT: .asi8 uses the index's underlying datetime unit (ns/us/ms/s),
    # whereas Timedelta.value always uses nanoseconds. Comparing the raw ints
    # incorrectly produced ZERO adjacent candles on some pandas versions.
    # Compare actual timestamps directly so this works for any datetime unit.
    valid = np.asarray((m1.index[1:] - m1.index[:-1]) == step, dtype=bool)
    # Only CONSECUTIVE fully closed M1 candles, never crossing weekends/gaps.
    adjacent_gaps = ((opening[1:] - close[:-1]) / pip)[valid].tolist()
    adjacent_pairs = int(np.count_nonzero(valid))
    baseline_coverage = {
        "m1_candles": int(len(m1)),
        "candidate_pairs": max(0, int(len(m1)) - 1),
        "one_minute_adjacent_pairs": adjacent_pairs,
        "nonadjacent_pairs": max(0, int(len(m1)) - 1 - adjacent_pairs),
        "datetime_index_dtype": str(m1.index.dtype),
        "comparison_method": "timestamp_timedelta_equality_unit_independent",
        "sufficient_for_baseline": bool(adjacent_pairs >= 100),
    }
    rows = []
    all_gaps = []
    adverse_gaps = []
    consistency = {
        "signals_seen": int(len(events)),
        "verified_signal_closes": 0,
        "reference_close_mismatches": 0,
        "missing_signal_candle": 0,
        "missing_next_open_candle": 0,
        "missing_expiry_candle": 0,
        "non_finite_price": 0,
        "nonpositive_prices": 0,
        "invalid_time_order": 0,
    }
    matrix = {
        "WIN": {"WIN": 0, "LOSS": 0, "DRAW": 0},
        "LOSS": {"WIN": 0, "LOSS": 0, "DRAW": 0},
        "DRAW": {"WIN": 0, "LOSS": 0, "DRAW": 0},
    }
    for event in sorted(events, key=lambda v: pd.Timestamp(v["entry_time"])):
        side = event["signal"]
        if side not in ("CALL", "PUT"):
            raise ValueError("Expected CALL/PUT signal event")
        signal_time = pd.Timestamp(event["entry_time"])
        if signal_time.tzinfo is None:
            raise ValueError("Historical signal timestamp is naive")
        candle_open = signal_time - step
        if candle_open not in m1.index:
            consistency["missing_signal_candle"] += 1
            continue
        if signal_time not in m1.index:
            consistency["missing_next_open_candle"] += 1
            continue
        source_close = float(m1.at[candle_open, "close"])
        event_close = float(event["entry_price"])
        next_open = float(m1.at[signal_time, "open"])
        if not all(math.isfinite(v) for v in (source_close, event_close, next_open)):
            consistency["non_finite_price"] += 1
            continue
        if min(source_close, event_close, next_open) <= 0:
            consistency["nonpositive_prices"] += 1
            continue
        if abs(source_close - event_close) > tolerance:
            consistency["reference_close_mismatches"] += 1
            # A mismatch is a test-integrity failure, not a trade to use.
            continue
        consistency["verified_signal_closes"] += 1
        expiry_at = signal_time + TIMEFRAMES[expiry_timeframe]
        if not candle_open < signal_time < expiry_at:
            consistency["invalid_time_order"] += 1
            continue
        exit_info = _m1_candle_at_expiry(m1, expiry_at)
        if exit_info is None:
            consistency["missing_expiry_candle"] += 1
            continue
        exit_price = float(exit_info["exit_price"])
        if not math.isfinite(exit_price) or exit_price <= 0:
            consistency["non_finite_price"] += 1
            continue
        gap = (next_open - source_close) / pip
        # POSITIVE is adverse to CALL when open rises, adverse to PUT when open falls.
        adverse = gap if side == "CALL" else -gap
        old_outcome = _expiry_outcome(side, event_close, exit_price)
        next_outcome = _expiry_outcome(side, next_open, exit_price)
        matrix[old_outcome][next_outcome] += 1
        all_gaps.append(float(gap))
        adverse_gaps.append(float(adverse))
        rows.append({
            "side": side,
            "signal_candle_open_utc": candle_open.isoformat(),
            "signal_available_at_utc": signal_time.isoformat(),
            "next_m1_open_utc": signal_time.isoformat(),
            "expiry_utc": expiry_at.isoformat(),
            "exit_candle_open_utc": exit_info["exit_candle_open_time"],
            "signal_candle_close": round(source_close, 7),
            "next_candle_open": round(next_open, 7),
            "expiry_close": round(exit_price, 7),
            "raw_gap_pips": round(float(gap), 5),
            "adverse_directional_gap_pips": round(float(adverse), 5),
            "close_entry_outcome": old_outcome,
            "next_open_outcome": next_outcome,
            "outcome_changed": old_outcome != next_outcome,
        })
    positive_adverse = sum(a > 1e-8 for a in adverse_gaps)
    favorable = sum(a < -1e-8 for a in adverse_gaps)
    neutral = len(adverse_gaps) - positive_adverse - favorable
    changes = sum(r["outcome_changed"] for r in rows)
    alerts = []
    if any(consistency[k] for k in (
        "reference_close_mismatches", "missing_signal_candle",
        "missing_next_open_candle", "invalid_time_order", "non_finite_price",
        "nonpositive_prices",
    )):
        alerts.append("EVENT_PRICE_OR_TIME_MISMATCH")
    if len(adverse_gaps) >= 8 and float(np.mean(adverse_gaps)) <= -0.25:
        alerts.append("SYSTEMATIC_FAVORABLE_NEXT_OPEN_FOR_SIGNAL_DIRECTION")
    if len(adverse_gaps) >= 8 and favorable / len(adverse_gaps) >= 0.80:
        alerts.append("UNUSUAL_FAVORABLE_GAP_FRACTION_AT_SIGNALS")
    if len(adjacent_gaps) < 100:
        alerts.append("INSUFFICIENT_ADJACENT_M1_BASELINE")
    if len(adjacent_gaps) >= 100 and float(np.mean(np.abs(adjacent_gaps))) >= 0.30:
        alerts.append("MATERIAL_GAPS_COMMON_IN_UNFILTERED_M1_DATA")
    if len(all_gaps) >= 8 and float(np.mean(np.abs(all_gaps))) >= 0.50:
        alerts.append("MATERIAL_GAPS_AT_SIGNAL_TIMES")
    if len(rows) < len(events):
        alerts.append("UNRESOLVED_OR_UNVERIFIED_AUDIT_EVENTS")
    # Keep output short enough to paste into chat; make samples deterministic.
    selected = set(range(min(4, len(rows))))
    selected.update(sorted(range(len(rows)), key=lambda i: abs(rows[i]["raw_gap_pips"]),
                           reverse=True)[:5])
    selected.update(i for i, row in enumerate(rows) if row["outcome_changed"])
    samples = [rows[i] for i in sorted(selected)[:25]]
    return {
        "status": "REVIEW_REQUIRED" if alerts else "CHECKED",
        "warnings": alerts,
        "price_basis": "Twelve Data M1 candle close/open, not broker bid/ask or tick fills",
        "pip_size": pip,
        "signal_close_to_next_open": _pip_summary(all_gaps),
        "adverse_gap_by_trade_direction": {
            **_pip_summary(adverse_gaps),
            "favorable": favorable,
            "adverse": positive_adverse,
            "neutral": neutral,
            "by_direction": {
                side: {
                    **_pip_summary([r["raw_gap_pips"] for r in rows if r["side"] == side]),
                    "favorable": sum(r["adverse_directional_gap_pips"] < -1e-8 for r in rows if r["side"] == side),
                    "adverse": sum(r["adverse_directional_gap_pips"] > 1e-8 for r in rows if r["side"] == side),
                }
                for side in ("CALL", "PUT")
            },
        },
        "all_adjacent_m1_close_to_next_open_gaps": _pip_summary(adjacent_gaps),
        "baseline_coverage": baseline_coverage,
        "gap_comparison": {
            "mean_absolute_signal_gap_pips": round(float(np.mean(np.abs(all_gaps))), 5) if all_gaps else None,
            "mean_absolute_baseline_gap_pips": round(float(np.mean(np.abs(adjacent_gaps))), 5) if adjacent_gaps else None,
            "signal_vs_baseline_mean_abs_ratio": round(
                float(np.mean(np.abs(all_gaps)) / np.mean(np.abs(adjacent_gaps))), 3
            ) if all_gaps and adjacent_gaps and float(np.mean(np.abs(adjacent_gaps))) > 1e-9 else None,
            "baseline_positive_gap_fraction_percent": round(
                100 * sum(g > 1e-8 for g in adjacent_gaps) / len(adjacent_gaps), 2
            ) if adjacent_gaps else None,
        },
        "outcome_effect_same_expiry": {
            "compared_settled_trades": len(rows),
            "outcome_changed_count": changes,
            "outcome_transition_matrix": matrix,
            "close_entry": {
                k: sum(row["close_entry_outcome"] == k for row in rows)
                for k in ("WIN", "LOSS", "DRAW")
            },
            "next_open_entry": {
                k: sum(row["next_open_outcome"] == k for row in rows)
                for k in ("WIN", "LOSS", "DRAW")
            },
            "expiry_time_changed": False,
        },
        "data_consistency": consistency,
        "sample_trades": samples,
        "_private_all_gaps": all_gaps,
        "_private_adverse_gaps": adverse_gaps,
        "_private_adjacent_gaps": adjacent_gaps,
        "_private_rows": rows,
    }


@app.post("/api/backtest/execution-audit")
def backtest_execution_price_audit(req: BacktestRobustnessRequest):
    """Investigate suspicious close-to-open gaps without modifying /api/signal.

    Uses the same independent weekly windows and historic signal generation as
    /api/backtest/robustness; returns detailed audit instead of large P&L data.
    """
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Эта валютная пара не поддерживается")
    timeframe = req.expiry_timeframe.strip()
    if timeframe not in ("1min", "5min"):
        raise HTTPException(status_code=400, detail="expiry_timeframe должен быть 1min или 5min")
    weekly = []
    failures = []
    agg_raw = []
    agg_adverse = []
    agg_adjacent = []
    aggregate_consistency = {}
    outcome_matrix = {
        k: {kk: 0 for kk in ("WIN", "LOSS", "DRAW")}
        for k in ("WIN", "LOSS", "DRAW")
    }
    combined_rows = []
    total_events = 0
    total_independent = 0
    aggregate_warnings = set()

    for week_end in _last_completed_friday_anchors(req.weeks):
        try:
            raw = {
                tf: get_market_data(
                    pair, tf, outputsize=req.candles_per_week,
                    end_date=week_end.tz_convert("UTC"),
                )
                for tf in ANALYSIS_TIMEFRAMES
            }
            base = run_historical_backtest(
                pair=pair, expiry_timeframe=timeframe,
                candle_count=req.candles_per_week,
                market_mode="regular_forex", history_override=raw,
                collect_signal_events=True,
            )
            events = base.pop("_signal_events_for_comparison")
            m1 = _regular_forex_filter(raw["1min"], "1min")
            report = _audit_execution_price_gaps(events, m1, pair, timeframe)
            # Compare close-entry audit to the existing legacy backtest. If
            # different, surface the discrepancy rather than silently claiming P&L.
            legacy_counts = {"WIN": base["wins"], "LOSS": base["losses"], "DRAW": base["draws"]}
            if report["outcome_effect_same_expiry"]["close_entry"] != legacy_counts:
                report["warnings"].append("AUDIT_DISAGREES_WITH_LEGACY_BACKTEST")
                report["status"] = "REVIEW_REQUIRED"
            for k, val in report["data_consistency"].items():
                aggregate_consistency[k] = aggregate_consistency.get(k, 0) + val
            for old_side, transitions in report["outcome_effect_same_expiry"]["outcome_transition_matrix"].items():
                for new_side, count in transitions.items():
                    outcome_matrix[old_side][new_side] += count
            agg_raw.extend(report.pop("_private_all_gaps"))
            agg_adverse.extend(report.pop("_private_adverse_gaps"))
            agg_adjacent.extend(report.pop("_private_adjacent_gaps"))
            combined_rows.extend(report.pop("_private_rows"))
            aggregate_warnings.update(report["warnings"])
            independent = _select_cooldown_events(events, req.cooldown_minutes)
            total_events += len(events)
            total_independent += len(independent)
            weekly.append({
                "week_end_new_york": week_end.isoformat(),
                "evaluated_points": base["evaluated_points"],
                "signals_generated": len(events),
                "independent_signals_after_cooldown": len(independent),
                "data_audit": {
                    "status": base["backtest_data_audit"]["status"],
                    "future_candle_violations": base["backtest_data_audit"]["future_candle_violations"],
                    "m1_window_alignment_violations": base["backtest_data_audit"]["m1_window_alignment_violations"],
                },
                "execution_price_audit": report,
            })
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get("error") == "BACKTEST_LOOKAHEAD_BLOCKED":
                raise
            failures.append({"week_end_new_york": week_end.isoformat(),
                             "status_code": exc.status_code,
                             "error": make_json_safe(exc.detail)})

    if not weekly:
        raise HTTPException(status_code=502, detail={"error": "NO_VALID_WEEKS",
                                                      "failures": failures})
    total_wins_close = {
        k: sum(outcome_matrix[k].values()) for k in ("WIN", "LOSS", "DRAW")
    }
    total_wins_open = {
        k: sum(outcome_matrix[j][k] for j in ("WIN", "LOSS", "DRAW"))
        for k in ("WIN", "LOSS", "DRAW")
    }
    gap_warnings = []
    if len(agg_adverse) >= 8 and np.mean(agg_adverse) <= -0.25:
        gap_warnings.append("SYSTEMATIC_FAVORABLE_NEXT_OPEN_FOR_SIGNAL_DIRECTION")
    if len(agg_adjacent) < 100:
        gap_warnings.append("INSUFFICIENT_ADJACENT_M1_BASELINE")
    if len(agg_adjacent) >= 100 and np.mean(np.abs(agg_adjacent)) >= 0.30:
        gap_warnings.append("MATERIAL_GAPS_COMMON_IN_UNFILTERED_M1_DATA")
    if len(agg_raw) >= 8 and np.mean(np.abs(agg_raw)) >= 0.50:
        gap_warnings.append("MATERIAL_GAPS_AT_SIGNAL_TIMES")
    aggregate_warnings.update(gap_warnings)
    return make_json_safe({
        "strategy_version": VERSION,
        "pair": pair,
        "expiry_timeframe": timeframe,
        "market_mode": "regular_forex",
        "requested_weeks": req.weeks,
        "completed_weeks": len(weekly),
        "partial": bool(failures),
        "candles_per_week_requested": req.candles_per_week,
        "cooldown_minutes": req.cooldown_minutes,
        "status": "REVIEW_REQUIRED" if aggregate_warnings else "CHECKED",
        "warnings": sorted(aggregate_warnings),
        "overall": {
            "signal_events": total_events,
            "cooldown_selected_events": total_independent,
            "signal_close_to_next_open": _pip_summary(agg_raw),
            "adverse_gap_by_trade_direction": {
                **_pip_summary(agg_adverse),
                "favorable": int(sum(v < -1e-8 for v in agg_adverse)),
                "adverse": int(sum(v > 1e-8 for v in agg_adverse)),
                "neutral": int(sum(abs(v) <= 1e-8 for v in agg_adverse)),
            },
            "baseline_all_adjacent_m1_gaps": _pip_summary(agg_adjacent),
            "baseline_comparison": {
                "mean_abs_signal_gap_pips": round(float(np.mean(np.abs(agg_raw))), 5) if agg_raw else None,
                "mean_abs_baseline_gap_pips": round(float(np.mean(np.abs(agg_adjacent))), 5) if agg_adjacent else None,
                "signal_vs_baseline_abs_gap_ratio": round(
                    float(np.mean(np.abs(agg_raw)) / np.mean(np.abs(agg_adjacent))), 3
                ) if agg_raw and agg_adjacent and float(np.mean(np.abs(agg_adjacent))) > 1e-9 else None,
                "baseline_positive_gap_fraction_percent": round(
                    100 * sum(v > 1e-8 for v in agg_adjacent) / len(agg_adjacent), 2
                ) if agg_adjacent else None,
                "baseline_adequate": len(agg_adjacent) >= 100,
            },
            "data_consistency": aggregate_consistency,
            "outcome_effect_same_expiry": {
                "close_entry": total_wins_close,
                "next_open_entry": total_wins_open,
                "changed_outcomes": sum(
                    outcome_matrix[old][new] for old in outcome_matrix
                    for new in outcome_matrix[old] if old != new
                ),
                "matrix": outcome_matrix,
                "expiry_time_changed": False,
            },
        },
        "weeks": weekly,
        "failures": failures,
        "limitations": [
            "Обнаружение необычных разрывов — сигнал о проверке качества данных, а не доказательство ошибки поставщика.",
            "Котировки Twelve Data M1 не воспроизводят bid/ask и точку исполнения брокера.",
            "Цена после секундной задержки неизвестна по минутным свечам.",
            "Для close-entry и next-open-entry используется ОДНА И ТА ЖЕ свеча экспирации.",
            "Систематически выгодный next-open может быть следствием смещения котировок или правил формирования свечей.",
            "Исторические сигналы близки по времени и не являются независимыми наблюдениями.",
            "Соседние M1 свечи сравниваются по разнице времён, независимо от единиц хранения pandas DatetimeIndex.",
            "Ни один показатель аудита не изменяет торговые фильтры или реальные /api/signal ответы.",
        ],
    })


@app.post("/api/backtest/robustness")
def backtest_execution_robustness(req: BacktestRobustnessRequest):
    """Separate historical weeks, entry sensitivity and cooldown selection.

    Strategy generation is unmodified and uses the same historical engine.
    Fractions of a minute cannot be backtested without tick/second data.
    """
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Эта валютная пара не поддерживается")
    expiry_timeframe = req.expiry_timeframe.strip()
    if expiry_timeframe not in ("1min", "5min"):
        raise HTTPException(status_code=400, detail="expiry_timeframe должен быть 1min или 5min")
    scenarios = {
        "next_open_0pip": (0, 0.0),
        "next_open_0_2pip": (0, 0.2),
        "next_open_0_5pip": (0, 0.5),
        "one_minute_later_0pip": (1, 0.0),
    }
    week_results = []
    failures = []
    by_scenario = {name: [] for name in scenarios}
    independent_by_scenario = {name: [] for name in scenarios}
    legacy_results = []
    overall_hours = {}
    cooldown_hours = {}
    overall_gap_pips = []
    excluded_total = 0

    for week_end in _last_completed_friday_anchors(req.weeks):
        try:
            raw = {
                tf: get_market_data(
                    pair, tf, outputsize=req.candles_per_week,
                    end_date=week_end.tz_convert("UTC")
                )
                for tf in ANALYSIS_TIMEFRAMES
            }
            report = run_historical_backtest(
                pair=pair,
                expiry_timeframe=expiry_timeframe,
                candle_count=req.candles_per_week,
                market_mode="regular_forex",
                history_override=raw,
                collect_signal_events=True,
            )
            events = report.pop("_signal_events_for_comparison")
            m1 = _regular_forex_filter(raw["1min"], "1min")
            independent = _select_cooldown_events(events, req.cooldown_minutes)
            week_reports = {}
            independent_reports = {}
            for name, (delay, slip) in scenarios.items():
                details = _simulate_execution(
                    events, m1, pair, expiry_timeframe,
                    delay_minutes=delay, adverse_slippage_pips=slip,
                    collect_hours=(name == "next_open_0pip"),
                )
                by_scenario[name].append(details)
                week_reports[name] = _robustness_result_summary(details)
                ind = _simulate_execution(
                    independent, m1, pair, expiry_timeframe,
                    delay_minutes=delay, adverse_slippage_pips=slip,
                    collect_hours=(name == "next_open_0pip"),
                )
                independent_by_scenario[name].append(ind)
                independent_reports[name] = _robustness_result_summary(ind)
                if name == "next_open_0pip":
                    for hour, counts in ind["by_entry_hour_new_york"].items():
                        total = cooldown_hours.setdefault(hour, {"wins": 0, "losses": 0, "draws": 0})
                        for key in total:
                            total[key] += int(counts[key])
                    for hour, counts in details["by_entry_hour_new_york"].items():
                        total = overall_hours.setdefault(hour, {"wins": 0, "losses": 0, "draws": 0})
                        for key in total:
                            total[key] += int(counts[key])
                    gap = details["signal_close_to_next_open_gap_pips"]
                    if gap["observations"]:
                        overall_gap_pips.append({
                            "week_end_new_york": week_end.isoformat(), **gap,
                        })
            baseline_legacy = {
                "signals_generated": report["signals_generated"],
                "closed_trades": report["closed_trades"],
                "unresolved_entry_candles": 0,
                "unresolved_expiry_candles": report["unresolved_expiry_candles"],
                "wins": report["wins"], "losses": report["losses"], "draws": report["draws"],
            }
            legacy_results.append(baseline_legacy)
            excluded_total += len(events) - len(independent)
            week_results.append({
                "week_end_new_york": week_end.isoformat(),
                "week_end_utc": week_end.tz_convert("UTC").isoformat(),
                "evaluated_points": report["evaluated_points"],
                "signals_generated": len(events),
                "independent_signals": len(independent),
                "excluded_by_cooldown": len(events) - len(independent),
                "data_audit": {
                    "status": report["backtest_data_audit"]["status"],
                    "warnings": report["backtest_data_audit"]["warnings"],
                    "future_candle_violations": report["backtest_data_audit"]["future_candle_violations"],
                    "m1_window_alignment_violations": report["backtest_data_audit"]["m1_window_alignment_violations"],
                },
                "legacy_close_price_entry": _combine_robustness_reports([baseline_legacy]),
                "scenarios": week_reports,
                "cooldown_scenarios": independent_reports,
            })
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get("error") == "BACKTEST_LOOKAHEAD_BLOCKED":
                raise
            failures.append({
                "week_end_new_york": week_end.isoformat(),
                "status_code": exc.status_code,
                "error": make_json_safe(exc.detail),
            })

    if not week_results:
        raise HTTPException(
            status_code=502,
            detail={"error":"NO_VALID_WEEKS", "failures": failures},
        )
    hour_result = {
        hour: {
            **counts, "trades": sum(counts.values()),
            "win_rate_excluding_draws_percent": (
                round(counts["wins"] * 100 / (counts["wins"] + counts["losses"]), 2)
                if counts["wins"] + counts["losses"] else None
            ),
            "net_units_80pct_per_unit_stake": round(counts["wins"] * 0.8 - counts["losses"], 4),
        }
        for hour, counts in sorted(overall_hours.items())
    }
    cooldown_hour_result = {
        hour: {
            **counts, "trades": sum(counts.values()),
            "win_rate_excluding_draws_percent": (
                round(counts["wins"] * 100 / (counts["wins"] + counts["losses"]), 2)
                if counts["wins"] + counts["losses"] else None
            ),
            "net_units_80pct_per_unit_stake": round(counts["wins"] * 0.8 - counts["losses"], 4),
        }
        for hour, counts in sorted(cooldown_hours.items())
    }
    return make_json_safe({
        "strategy_version": VERSION,
        "pair": pair,
        "expiry_timeframe": expiry_timeframe,
        "requested_weeks": req.weeks,
        "completed_weeks": len(week_results),
        "partial": bool(failures),
        "candles_per_week_requested": req.candles_per_week,
        "market_mode": "regular_forex",
        "cooldown_minutes": req.cooldown_minutes,
        "execution_proxy": (
            "Signal computed after M1 close T. Execute at the next available M1 candle "
            "open T, or after a full 1-minute delay at T+1min; optional adverse "
            "0.2/0.5 pip entry-price shift. No second-level/tick fills are modeled."
        ),
        "legacy_close_price_entry": _combine_robustness_reports(legacy_results),
        "overall": {
            name: _combine_robustness_reports(results)
            for name, results in by_scenario.items()
        },
        "independent_cooldown": {
            "excluded_signals_by_cooldown": excluded_total,
            "by_entry_hour_new_york": cooldown_hour_result,
            "overall": {
                name: _combine_robustness_reports(results)
                for name, results in independent_by_scenario.items()
            },
        },
        "by_entry_hour_new_york": hour_result,
        "weekly_price_gap_diagnostics": overall_gap_pips,
        "weeks": week_results,
        "failures": failures,
        "limitations": [
            "Диагностика исполнения приблизительная: M1 OHLC не содержит цены через 5/10/15 секунд после сигнала.",
            "Вариант next_open использует цену открытия следующей минутной свечи, но не реальный брокерский fill.",
            "Вариант one_minute_later меняет момент входа на +1 минуту, экспирация отсчитывается от нового входа.",
            "Сдвиг цены 0.2/0.5 пипса — стресс-сценарий, не фактическая оценка проскальзывания.",
            "Cooldown отбирает разнесённые сигналы для анализа; это не гарантия статистической независимости и не изменение /api/signal.",
            "Ранее исследованные недели не являются независимой от подбора модели контрольной выборкой.",
            "Одна неделя — лишь выборка до candles_per_week свечей, не полные пять дней.",
            "Не учитываются отдельные правила Pocket Option, OTC, реальные выплаты и задержки платформы.",
            "Ничьи считаются возвратом ставки; соседние сигналы статистически зависимы.",
            "Отчёт по часам основан на небольшом числе сигналов, использовать его как подбор лучших часов нельзя без внешней проверки.",
        ],
    })


# ==================================================
# CONSERVATIVE EXECUTION AUDIT - NO FAVORABLE GAPS ASSUMED
# ==================================================

def _conservative_fill_test(events, m1, pair, expiry_timeframe):
    """Pessimistic historical settlement without using favorable close/open gaps.

    This is a sensitivity test, NOT a claim to reproduce actual broker fills.
    Signal is available at T after the preceding M1 candle closes.
    Settlement is M1 closing at T + expiry_timeframe.
    When a later M1 OPEN would have improved the entry, the pessimistic
    scenario uses the less favorable *reference close* instead. When OPEN
    is worse, it uses OPEN. Additional 0.2/0.5 pip moves are adverse.
    """
    if expiry_timeframe not in ('1min', '5min'):
        raise ValueError('Only 1min and 5min expiries supported')
    pip = _pip_size_for_pair(pair)
    one_minute = pd.Timedelta(minutes=1)
    names = ('reference_close', 'observed_next_open', 'no_favorable_gap',
             'no_favorable_gap_plus_0_2pip', 'no_favorable_gap_plus_0_5pip')
    counters = {
        name: {'signals_generated': len(events), 'closed_trades': 0,
               'wins': 0, 'losses': 0, 'draws': 0,
               'unresolved_price_or_time': 0,
               'unresolved_expiry_candles': 0}
        for name in names
    }
    favorable_gap_events = 0
    adverse_gap_events = 0
    neutral_gap_events = 0
    total_pips_favorable_removed = 0.0
    observations = 0
    example_rows = []
    for event in sorted(events, key=lambda x: pd.Timestamp(x['entry_time'])):
        side = event['signal']
        if side not in ('CALL', 'PUT'):
            raise ValueError('Expected CALL/PUT event')
        t = pd.Timestamp(event['entry_time'])
        if t.tzinfo is None:
            raise ValueError('Naive event timestamp')
        preceding_open = t - one_minute
        if preceding_open not in m1.index or t not in m1.index:
            for counter in counters.values():
                counter['unresolved_price_or_time'] += 1
            continue
        source_close = float(m1.at[preceding_open, 'close'])
        reference_close = float(event['entry_price'])
        next_open = float(m1.at[t, 'open'])
        if (not all(math.isfinite(x) and x > 0 for x in
                    (source_close, reference_close, next_open))):
            for counter in counters.values():
                counter['unresolved_price_or_time'] += 1
            continue
        if abs(source_close - reference_close) > max(1e-8, pip / 1000.0):
            # Never silently price an event against a different source candle.
            raise ValueError('Signal event entry_price does not match preceding closed candle')
        expiry_at = t + TIMEFRAMES[expiry_timeframe]
        exit_info = _m1_candle_at_expiry(m1, expiry_at)
        if exit_info is None:
            for counter in counters.values():
                counter['unresolved_expiry_candles'] += 1
            continue
        exit_price = float(exit_info['exit_price'])
        if not math.isfinite(exit_price) or exit_price <= 0:
            for counter in counters.values():
                counter['unresolved_expiry_candles'] += 1
            continue
        # Lower entry is favorable for CALL, higher entry favorable for PUT.
        guarded = max(source_close, next_open) if side == 'CALL' else min(source_close, next_open)
        favorable_in_pips = ((source_close - next_open) / pip
                             if side == 'CALL' else (next_open - source_close) / pip)
        if favorable_in_pips > 1e-8:
            favorable_gap_events += 1
            total_pips_favorable_removed += favorable_in_pips
        elif favorable_in_pips < -1e-8:
            adverse_gap_events += 1
        else:
            neutral_gap_events += 1
        observations += 1
        adverse_sign = 1 if side == 'CALL' else -1
        prices = {
            'reference_close': source_close,
            'observed_next_open': next_open,
            'no_favorable_gap': guarded,
            'no_favorable_gap_plus_0_2pip': guarded + adverse_sign * 0.2 * pip,
            'no_favorable_gap_plus_0_5pip': guarded + adverse_sign * 0.5 * pip,
        }
        outcomes = {}
        for name, entry_price in prices.items():
            outcome = _expiry_outcome(side, entry_price, exit_price)
            outcomes[name] = outcome
            counts = counters[name]
            counts['closed_trades'] += 1
            counts[{'WIN': 'wins', 'LOSS': 'losses', 'DRAW': 'draws'}[outcome]] += 1
        # Detailed examples are diagnostic only, never used for computing rates.
        if len(example_rows) < 8 and (favorable_in_pips > 1e-8 or
                                     outcomes['observed_next_open'] != outcomes['no_favorable_gap']):
            example_rows.append({
                'direction': side, 'entry_time_utc': t.isoformat(),
                'expiry_at_utc': expiry_at.isoformat(),
                'signal_close': round(source_close, 7),
                'observed_next_open': round(next_open, 7),
                'conservative_entry': round(guarded, 7),
                'exit_close': round(exit_price, 7),
                'favorable_gap_pips': round(max(0.0, favorable_in_pips), 4),
                'observed_outcome': outcomes['observed_next_open'],
                'conservative_outcome': outcomes['no_favorable_gap'],
            })
    totals = {}
    for name, counts in counters.items():
        wins, losses, draws = (counts[k] for k in ('wins', 'losses', 'draws'))
        total = counts['closed_trades']
        totals[name] = {
            **counts,
            'win_rate_percent': round(100 * wins / total, 2) if total else None,
            'payout_analysis': _payout_analysis(wins, losses, draws),
        }
    return {
        'scenario_results': totals,
        'gap_dependency': {
            'verified_events': observations,
            'favorable_gap_events': favorable_gap_events,
            'adverse_gap_events': adverse_gap_events,
            'neutral_gap_events': neutral_gap_events,
            'total_favorable_pips_removed': round(total_pips_favorable_removed, 4),
            'avg_favorable_pips_removed_per_verified_signal': (
                round(total_pips_favorable_removed / observations, 4)
                if observations else None
            ),
        },
        'sample_trades': example_rows,
    }


def _combine_conservative_scenarios(reports):
    if not reports:
        return {}
    result = {}
    for name in reports[0]:
        counts = {key: sum(int(r[name][key]) for r in reports)
                  for key in ('signals_generated', 'closed_trades', 'wins',
                              'losses', 'draws', 'unresolved_price_or_time',
                              'unresolved_expiry_candles')}
        wins, losses, draws = counts['wins'], counts['losses'], counts['draws']
        result[name] = {
            **counts,
            'win_rate_percent': (round(100 * wins / counts['closed_trades'], 2)
                                 if counts['closed_trades'] else None),
            'payout_analysis': _payout_analysis(wins, losses, draws),
        }
    return result


@app.post('/api/backtest/conservative')
def backtest_conservative_execution(req: BacktestRobustnessRequest):
    """Compare historical observed fills with conservative no-gap-advantage fills.

    No modification to strategy filters, production /api/signal or execution.
    Use same weekly signal events as robustness and same expiry for ALL cases.
    """
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail='Эта валютная пара не поддерживается')
    expiry = req.expiry_timeframe.strip()
    if expiry not in ('1min', '5min'):
        raise HTTPException(status_code=400, detail='expiry_timeframe должен быть 1min или 5min')
    week_results = []
    failures = []
    raw_reports = []
    cooldown_reports = []
    gap_flags = set()
    gap_totals = {'verified_events': 0, 'favorable_gap_events': 0,
                  'adverse_gap_events': 0, 'neutral_gap_events': 0,
                  'total_favorable_pips_removed': 0.0}
    gap_examples = []

    for week_end in _last_completed_friday_anchors(req.weeks):
        try:
            raw = {
                tf: get_market_data(pair, tf, outputsize=req.candles_per_week,
                                    end_date=week_end.tz_convert('UTC'))
                for tf in ANALYSIS_TIMEFRAMES
            }
            base = run_historical_backtest(
                pair=pair, expiry_timeframe=expiry,
                candle_count=req.candles_per_week, market_mode='regular_forex',
                history_override=raw, collect_signal_events=True,
            )
            events = base.pop('_signal_events_for_comparison')
            m1 = _regular_forex_filter(raw['1min'], '1min')
            audit = _audit_execution_price_gaps(events, m1, pair, expiry)
            gap_flags.update(audit['warnings'])
            raw_test = _conservative_fill_test(events, m1, pair, expiry)
            cooldown = _select_cooldown_events(events, req.cooldown_minutes)
            cooldown_test = _conservative_fill_test(cooldown, m1, pair, expiry)
            for k in gap_totals:
                gap_totals[k] += raw_test['gap_dependency'][k]
            raw_reports.append(raw_test['scenario_results'])
            cooldown_reports.append(cooldown_test['scenario_results'])
            gap_examples.extend(raw_test['sample_trades'])
            week_results.append({
                'week_end_new_york': week_end.isoformat(),
                'evaluated_points': base['evaluated_points'],
                'signals': len(events),
                'after_cooldown': len(cooldown),
                'time_audit': {
                    'status': base['backtest_data_audit']['status'],
                    'future_candle_violations': base['backtest_data_audit']['future_candle_violations'],
                    'm1_window_alignment_violations': base['backtest_data_audit']['m1_window_alignment_violations'],
                },
                'price_audit': {
                    'status': audit['status'], 'warnings': audit['warnings'],
                    'mean_abs_signal_gap_pips': audit['gap_comparison']['mean_absolute_signal_gap_pips'],
                    'mean_abs_baseline_gap_pips': audit['gap_comparison']['mean_absolute_baseline_gap_pips'],
                    'baseline_observations': audit['all_adjacent_m1_close_to_next_open_gaps']['observations'],
                },
                'scenarios': raw_test['scenario_results'],
                'cooldown_scenarios': cooldown_test['scenario_results'],
            })
        except HTTPException as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'BACKTEST_LOOKAHEAD_BLOCKED':
                raise
            failures.append({'week_end_new_york': week_end.isoformat(),
                             'status_code': exc.status_code,
                             'error': make_json_safe(exc.detail)})
        except ValueError as exc:
            failures.append({'week_end_new_york': week_end.isoformat(),
                             'status_code': 422, 'error': str(exc)})

    if not week_results:
        raise HTTPException(status_code=502,
                            detail={'error': 'NO_VALID_WEEKS', 'failures': failures})
    verified_events = gap_totals['verified_events']
    gap_totals['total_favorable_pips_removed'] = round(
        gap_totals['total_favorable_pips_removed'], 4)
    gap_totals['avg_favorable_pips_removed_per_verified_signal'] = (
        round(gap_totals['total_favorable_pips_removed'] / verified_events, 4)
        if verified_events else None
    )
    gap_status = 'REVIEW_REQUIRED' if gap_flags else 'CHECKED'
    return make_json_safe({
        'strategy_version': VERSION,
        'pair': pair, 'market_mode': 'regular_forex',
        'expiry_timeframe': expiry,
        'requested_weeks': req.weeks,
        'completed_weeks': len(week_results),
        'partial': bool(failures),
        'candles_per_week_requested': req.candles_per_week,
        'cooldown_minutes': req.cooldown_minutes,
        'data_quality_status': gap_status,
        'data_quality_warnings': sorted(gap_flags),
        'live_trading_validation': 'NOT_VALIDATED',
        'method': {
            'reference_close': 'Non-executable reference: close of the signal candle',
            'observed_next_open': 'Historical next M1 OPEN; NOT a broker execution price',
            'no_favorable_gap': 'CALL=max(signal close, next open); PUT=min(signal close, next open)',
            'no_favorable_gap_plus_0_2pip': 'No favorable gap + 0.2 pip adverse entry adjustment',
            'no_favorable_gap_plus_0_5pip': 'No favorable gap + 0.5 pip adverse entry adjustment',
            'expiry': 'All scenarios use the same closed M1 candle at entry clock T + expiry',
        },
        'overall': _combine_conservative_scenarios(raw_reports),
        'cooldown_overall': _combine_conservative_scenarios(cooldown_reports),
        'gap_dependency': gap_totals,
        'sample_trades': gap_examples[:12],
        'weeks': week_results,
        'failures': failures,
        'limitations': [
            'Это консервативная оценка чувствительности, а не моделирование реального исполнения брокером.',
            'Сценарий no_favorable_gap удаляет положительный эффект разницы Close→Open, но не устраняет прочие систематические погрешности.',
            'Данные Twelve Data не являются котировками Pocket Option и не отражают OTC цены.',
            'Не учитываются задержки 5–15 секунд, bid/ask, фактические выплаты и правила ничьих.',
            'Четыре короткие недельные выборки и сигналы внутри одной недели не являются независимыми испытаниями.',
            'Положительный результат теста не означает доказанную доходность; для живой торговли нужна независимая проверка исполнения.',
            'Торговые фильтры и эндпоинт /api/signal не изменены.',
        ],
    })


# ==================================================
# v2.4.20 — ISOLATED RESEARCH BACKTEST
# ==================================================
# This code path is NEVER called by /api/signal or /api/paper/scan.
# Variants are experimental hypotheses, not live trading strategies.

class BacktestResearchRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    # The minute-within-each-10-minute UTC slot, not necessarily the
    # actual timezone configured on cron-job.org.
    cron_utc_minute_offset: int = Field(default=7, ge=0, le=9)
    cooldown_minutes: int = Field(default=5, ge=0, le=30)


RESEARCH_VARIANTS = (
    "baseline_2419",
    "h1_ema_order_only",
    "m15_structure_fallback",
    "m5_ema_trend_fallback",
    "m1_three_candle_breakout",
)
RESEARCH_ADVERSE_ENTRY_PIPS = (0.0, 0.2, 0.5, 1.0)


def _research_variant_parts(baseline_analysis, windows, variant):
    """Shallow-copy 4 historical components; never mutate live components."""
    parts = {tf: dict(baseline_analysis[tf]) for tf in ("H1", "M15", "M5", "M1")}
    if variant == "h1_ema_order_only" and parts["H1"]["signal"] == "WAIT":
        fast, slow = parts["H1"]["ema20"], parts["H1"]["ema50"]
        if fast != slow:
            parts["H1"].update(signal="CALL" if fast > slow else "PUT", score=20)

    if variant == "m15_structure_fallback" and parts["M15"]["signal"] == "WAIT":
        structure = parts["M15"].get("market_structure")
        if structure in ("BULLISH", "BEARISH"):
            parts["M15"].update(
                signal="CALL" if structure == "BULLISH" else "PUT", score=25,
            )

    if variant == "m5_ema_trend_fallback" and parts["M5"]["signal"] == "WAIT":
        closes = windows["5min"]["close"]
        fast = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
        slow = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
        price = float(closes.iloc[-1])
        if price > fast > slow:
            parts["M5"].update(signal="CALL", score=20)
        elif price < fast < slow:
            parts["M5"].update(signal="PUT", score=20)

    if variant == "m1_three_candle_breakout" and parts["M1"]["signal"] == "WAIT":
        candles = windows["1min"]
        recent = candles.iloc[-4:-1]  # Exactly the three PREVIOUS, closed M1 bars.
        last = candles.iloc[-1]
        atr = float(parts["M1"].get("atr") or calculate_atr(candles))
        if len(recent) == 3 and atr > 0:
            body = abs(float(last["close"] - last["open"]))
            candle_range = float(last["high"] - last["low"])
            valid_body = (
                candle_range > 0 and body >= atr * 0.2
                and body / candle_range >= 0.35
                and candle_range <= atr * 2.5
            )
            if valid_body:
                if (float(last["close"]) > float(last["open"]) and
                        float(last["close"]) > float(recent["high"].max()) + atr * 0.03):
                    parts["M1"].update(signal="CALL", score=10)
                elif (float(last["close"]) < float(last["open"]) and
                      float(last["close"]) < float(recent["low"].min()) - atr * 0.03):
                    parts["M1"].update(signal="PUT", score=10)
    return parts


def _research_decision(parts):
    """Same four-way strict agreement and MIN_SCORE as live 2.4.19."""
    signals = [parts[tf]["signal"] for tf in ("H1", "M15", "M5", "M1")]
    score = {"CALL": 0, "PUT": 0}
    weights = {"H1": 20, "M15": 25, "M1": 10}
    for tf in ("H1", "M15", "M5", "M1"):
        direction = parts[tf]["signal"]
        if direction in score:
            score[direction] += (
                int(parts["M5"].get("score", 0)) if tf == "M5" else weights[tf]
            )
    direction = signals[0]
    if direction in score and all(s == direction for s in signals) and score[direction] >= MIN_SCORE:
        return direction, score
    return "WAIT", score


def _research_new_counter():
    return {
        "signals_generated": 0, "signals_by_direction": {"CALL": 0, "PUT": 0},
        "stage_counts": _new_funnel_counts(),
        "events": [], "raw_changed_vs_baseline": 0,
    }


def _research_settlement(events, m1, pair, cron_offset, cooldown, expiry_minutes=1):
    """Settle to the EXACT closed M1 candle at the chosen expiry in minutes.

    A 0.2-pip adverse price offset is NOT an estimate of 20-second latency;
    there are no sub-minute prices in the input data.
    """
    if expiry_minutes not in (1, 3, 5, 10):
        raise ValueError("Unsupported research expiry")
    pip_size = _pip_size_for_pair(pair)
    outcomes = {str(pips): {"wins": 0, "losses": 0, "draws": 0} for pips in RESEARCH_ADVERSE_ENTRY_PIPS}
    samples = []
    resolved = 0
    unresolved = 0
    for event in events:
        expiry = event["entry_time"] + pd.Timedelta(minutes=expiry_minutes)
        exit_data = _m1_candle_at_expiry(m1, expiry)
        if exit_data is None:
            unresolved += 1
            continue
        resolved += 1
        exit_price = float(exit_data["exit_price"])
        for pips in RESEARCH_ADVERSE_ENTRY_PIPS:
            entry_price = float(event["entry_price"])
            entry_price += (1 if event["signal"] == "CALL" else -1) * pips * pip_size
            outcome = _expiry_outcome(event["signal"], entry_price, exit_price)
            bucket = {"WIN": "wins", "LOSS": "losses", "DRAW": "draws"}[outcome]
            outcomes[str(pips)][bucket] += 1
        if len(samples) < 10:
            samples.append({
                "entry_time_utc": event["entry_time"].isoformat(),
                "signal": event["signal"],
                "entry_price_at_close": float(event["entry_price"]),
                "expiry_price_at_close": exit_price,
                "outcome_at_zero_adverse_pips": _expiry_outcome(
                    event["signal"], float(event["entry_price"]), exit_price
                ),
            })

    sensitivity = {}
    for pips in RESEARCH_ADVERSE_ENTRY_PIPS:
        row = outcomes[str(pips)]
        count = sum(row.values())
        sensitivity[str(pips)] = {
            **row,
            "win_rate_percent": round(row["wins"] * 100 / count, 2) if count else None,
            "payout_80_net_stake_units": round(row["wins"] * 0.8 - row["losses"], 4),
        }
    # Cron-aligned opportunities are hypothetical minute-slot samples only:
    # provider availability and actual cron timezone/lag cannot be inferred.
    cron_events = [e for e in events if e["entry_time"].minute % 10 == cron_offset]
    chronological = sorted(events, key=lambda e: e["entry_time"])
    spaced = []
    last_entry = None
    for event in chronological:
        if last_entry is None or event["entry_time"] >= last_entry + timedelta(minutes=cooldown):
            spaced.append(event)
            last_entry = event["entry_time"]
    return {
        "resolved": resolved,
        "unresolved_expiry_candles": unresolved,
        "win_rate_percent": sensitivity["0.0"]["win_rate_percent"],
        "payout_analysis": _payout_analysis(
            outcomes["0.0"]["wins"], outcomes["0.0"]["losses"], outcomes["0.0"]["draws"]
        ),
        "adverse_entry_price_pips_sensitivity": sensitivity,
        "cron_ten_minute_proxy": {
            "minute_offset_utc": cron_offset,
            "candidate_signals_on_these_minute_slots": len(cron_events),
            "no_provider_arrival_or_runtime_guarantee": True,
        },
        "cooldown_proxy": {
            "minutes": cooldown,
            "raw_signals": len(events),
            "non_overlapping_candidates": len(spaced),
        },
        "sample_settled_trades": samples,
    }


def run_research_backtest(pair, candle_count=2000, market_mode="regular_forex",
                          cron_offset=7, cooldown=5, history_override=None):
    """One shared history, one baseline calculation per M1 point, isolated variants."""
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Неподдерживаемая валютная пара")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Недопустимый market_mode")
    if not (1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT):
        raise HTTPException(status_code=400, detail="candles должен быть от 1000 до 5000")
    if not (0 <= cron_offset <= 9 and 0 <= cooldown <= 30):
        raise HTTPException(status_code=400, detail="Недопустимые параметры расписания")

    raw_history = history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count)
        for tf in ANALYSIS_TIMEFRAMES
    }
    history = {
        tf: (_regular_forex_filter(raw_history[tf], tf)
             if market_mode == "regular_forex" else raw_history[tf].copy())
        for tf in ANALYSIS_TIMEFRAMES
    }
    if any(len(history[tf]) == 0 for tf in ANALYSIS_TIMEFRAMES):
        raise HTTPException(status_code=422, detail="Нет свечей в выбранной сессии")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=502, detail="Для исследования требуется не менее 1000 M1 свечей")
    counters = {variant: _research_new_counter() for variant in RESEARCH_VARIANTS}
    evaluated = 0
    skipped = 0
    temporal_violations = 0
    altered_component_counts = {v: 0 for v in RESEARCH_VARIANTS if v != "baseline_2419"}
    for i in range(len(m1)):
        m1_open = m1.index[i]
        evaluation_time = m1_open + TIMEFRAMES["1min"]
        windows = {
            tf: _closed_candle_slice(history[tf], tf, evaluation_time, max_rows=CANDLE_LIMIT)
            for tf in ANALYSIS_TIMEFRAMES
        }
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            skipped += 1
            continue
        if (windows["1min"].index[-1] != m1_open or any(
            windows[tf].index[-1] + TIMEFRAMES[tf] > evaluation_time
            for tf in ANALYSIS_TIMEFRAMES
        )):
            temporal_violations += 1
            raise HTTPException(status_code=502, detail="BACKTEST_LOOKAHEAD_BLOCKED")
        evaluated += 1
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        base_parts = base["analysis"]
        reconstructed_signal, reconstructed_score = _research_decision(base_parts)
        if reconstructed_signal != base["signal"] or reconstructed_score != {
            "CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]
        }:
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")

        for variant, entry in counters.items():
            parts = (base_parts if variant == "baseline_2419"
                     else _research_variant_parts(base_parts, windows, variant))
            if variant != "baseline_2419":
                timeframe = {"h1_ema_order_only":"H1", "m15_structure_fallback":"M15",
                             "m5_ema_trend_fallback":"M5", "m1_three_candle_breakout":"M1"}[variant]
                if parts[timeframe]["signal"] != base_parts[timeframe]["signal"]:
                    altered_component_counts[variant] += 1
            signal, scores = _research_decision(parts)
            if signal != base["signal"]:
                entry["raw_changed_vs_baseline"] += 1
            # One mutually exclusive stage per M1 evaluation.
            synthetic = {"analysis": parts, "signal": signal}
            stage = _classify_evaluation_stage(synthetic)
            entry["stage_counts"][stage] += 1
            if signal in ("CALL", "PUT"):
                entry["signals_generated"] += 1
                entry["signals_by_direction"][signal] += 1
                entry["events"].append({
                    "entry_time": evaluation_time,
                    "entry_price": float(m1.iloc[i]["close"]),
                    "signal": signal,
                    "scores": scores,
                })

    result_variants = {}
    for variant, entry in counters.items():
        settlement = _research_settlement(entry["events"], m1, pair, cron_offset, cooldown)
        result_variants[variant] = {
            "hypothesis": {
                "baseline_2419": "Неизменённая стратегия 2.4.19",
                "h1_ema_order_only": "H1: направление только по порядку EMA20/50, без фильтра цены",
                "m15_structure_fallback": "M15: если BOS/CHoCH отсутствует, использовать подтвержденную структуру swings",
                "m5_ema_trend_fallback": "M5: если модели Sweep/FVG/OB отсутствуют, разрешить сильное EMA20/50 направление",
                "m1_three_candle_breakout": "M1: если пробой четырех свечей отсутствует, проверить три предыдущие с теми же ATR/телом",
            }[variant],
            "evaluated_points": evaluated,
            "signals_generated": entry["signals_generated"],
            "signals_per_1000_evaluations": round(entry["signals_generated"] * 1000 / evaluated, 2) if evaluated else 0,
            "signals_by_direction": entry["signals_by_direction"],
            "changed_final_decisions_vs_baseline": entry["raw_changed_vs_baseline"],
            "stage_counts": entry["stage_counts"],
            **settlement,
        }

    return {
        "strategy_version": VERSION,
        "research_only": True,
        "live_signal_rules_unchanged": True,
        "paper_scan_rules_unchanged": True,
        "comparison_isolated_one_change_per_variant": True,
        "pair": pair,
        "expiry_timeframe": "1min",
        "market_mode": market_mode,
        "requested_m1_candles": candle_count,
        "available_candles": {tf: int(len(history[tf])) for tf in ANALYSIS_TIMEFRAMES},
        "evaluated_points": evaluated,
        "skipped_points_insufficient_history": skipped,
        "future_candle_violations": temporal_violations,
        "baseline_consistency_checked_each_evaluation": True,
        "altered_single_timeframe_signal_counts": altered_component_counts,
        "variants": result_variants,
        "latency_analysis": {
            "historical_20_or_30_second_entry_price": "UNOBSERVABLE_FROM_M1_CANDLES",
            "adverse_entry_pips_is_stress_test_not_latency_estimate": True,
            "ten_minute_slot_is_proxy_not_verified_cron_execution": True,
        },
        "warnings": [
            "Исследовательские варианты НЕ работают в /api/signal или /api/paper/scan.",
            "Сигналы на соседних M1 свечах зависимы и не являются независимыми сделками.",
            "Изменённые правила могут переобучиться на выбранном участке рынка.",
            "Стресс смещения цены входа в пипсах не моделирует задержку 10/20/30 секунд.",
            "Нет тиковых цен, спреда, выплат брокера в момент входа и реального исполнения.",
            "Статистика истории не гарантирует будущий результат и не разрешает реальные сделки.",
            "По четырём запросам истории расходуются кредиты Twelve Data; повторов в одном запуске нет.",
        ],
    }


@app.post("/api/backtest/research")
def backtest_strategy_research(req: BacktestResearchRequest):
    # This research can take seconds: never compete with a live paper scan
    # for the same in-process Eight-credit Twelve Data allowance.
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "A live scan or research run is already in progress; try again later.",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        pair = req.pair.strip().upper()
        result = run_research_backtest(
            pair=pair,
            candle_count=req.candles,
            market_mode=req.market_mode,
            cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes,
        )
        return make_json_safe(result)
    finally:
        _TD_LIVE_SCAN_LOCK.release()




# ==================================================
# v2.4.23 — ISOLATED M1 / M15 FACTORIAL RESEARCH
# ==================================================
# ONLY a manual backtest endpoint. None of these functions are called by
# /api/signal or /api/paper/scan. Baseline calculations and cron are unchanged.

M1_M15_RESEARCH_VARIANTS = (
    "baseline_2422",
    "m1_three_candle_only",
    "m15_structure_safe_only",
    "m15_structure_h1_aligned_only",
    "m1_three_plus_m15_safe",
    "m1_three_plus_m15_h1_aligned",
    "m5_ema_control",
    "m5_ema_plus_m1_three",
    "m5_ema_plus_m15_safe",
    "m5_ema_plus_m1_three_plus_m15_safe",
)

M1_M15_RESEARCH_COMPONENTS = {
    "baseline_2422": (),
    "m1_three_candle_only": ("M1_3",),
    "m15_structure_safe_only": ("M15_SAFE",),
    "m15_structure_h1_aligned_only": ("M15_H1",),
    "m1_three_plus_m15_safe": ("M1_3", "M15_SAFE"),
    "m1_three_plus_m15_h1_aligned": ("M1_3", "M15_H1"),
    "m5_ema_control": ("M5_EMA",),
    "m5_ema_plus_m1_three": ("M5_EMA", "M1_3"),
    "m5_ema_plus_m15_safe": ("M5_EMA", "M15_SAFE"),
    "m5_ema_plus_m1_three_plus_m15_safe": ("M5_EMA", "M1_3", "M15_SAFE"),
}


def _m1_m15_research_parts(baseline_analysis, windows, variant):
    """Copy baseline; change only selected historical-study components.

    The M15 safe fallback is deliberately stricter than v2.4.20's broad
    exploratory fallback: NEVER resurrect an explicitly invalidated BOS/CHoCH.
    """
    if variant not in M1_M15_RESEARCH_COMPONENTS:
        raise ValueError(f"Unknown research variant: {variant}")
    parts = {tf: dict(baseline_analysis[tf]) for tf in ("H1", "M15", "M5", "M1")}
    components = M1_M15_RESEARCH_COMPONENTS[variant]

    if "M5_EMA" in components:
        parts = _research_variant_parts(parts, {"5min": windows["5min"]},
                                        "m5_ema_trend_fallback")
    if "M1_3" in components:
        parts = _research_variant_parts(parts, {"1min": windows["1min"]},
                                        "m1_three_candle_breakout")
    if ("M15_SAFE" in components or "M15_H1" in components):
        item = parts["M15"]
        if (item.get("signal") == "WAIT"
                and item.get("diagnostic_reason_code") == "NO_RECENT_CONFIRMED_CROSS"):
            structure = item.get("market_structure")
            direction = {"BULLISH": "CALL", "BEARISH": "PUT"}.get(structure)
            h1_agreement = (parts["H1"].get("signal") == direction)
            if direction and ("M15_H1" not in components or h1_agreement):
                item.update({
                    "signal": direction, "score": 25,
                    "research_only": True,
                    "research_m15_reason": "CONFIRMED_SWING_STRUCTURE_WITHOUT_RECENT_CROSS",
                })
    return parts


def _research_event_difference(events, reference_events):
    """Paired evaluation-slot event difference; no independent-trade claims."""
    keys = {(e["entry_time"], e["signal"]) for e in reference_events}
    return [e for e in events if (e["entry_time"], e["signal"]) not in keys]


def run_m1_m15_research(pair, candle_count=2000, market_mode="regular_forex",
                        cron_offset=7, cooldown=5, history_override=None):
    """Paired, no-lookahead comparison of M1/M15 variations on ONE history.

    Does not call execution code, write to database, or mutate live strategy.
    An optional injected history is used exclusively for offline unit tests.
    """
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Неподдерживаемая валютная пара")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Недопустимый market_mode")
    if not (1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT):
        raise HTTPException(status_code=400, detail="candles должен быть от 1000 до 5000")
    if not (0 <= cron_offset <= 9 and 0 <= cooldown <= 30):
        raise HTTPException(status_code=400, detail="Недопустимые параметры расписания")

    raw_history = history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count)
        for tf in ANALYSIS_TIMEFRAMES
    }
    history = {
        tf: (_regular_forex_filter(raw_history[tf], tf)
             if market_mode == "regular_forex" else raw_history[tf].copy())
        for tf in ANALYSIS_TIMEFRAMES
    }
    if any(len(history[tf]) == 0 for tf in ANALYSIS_TIMEFRAMES):
        raise HTTPException(status_code=422, detail="Нет свечей в выбранной сессии")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=502, detail="Для исследования требуется не менее 1000 M1 свечей")

    counters = {variant: _research_new_counter() for variant in M1_M15_RESEARCH_VARIANTS}
    changed_tf = {v: {"M1": 0, "M15": 0, "M5": 0} for v in M1_M15_RESEARCH_VARIANTS}
    evaluated = skipped = temporal_violations = 0
    for i in range(len(m1)):
        m1_open = m1.index[i]
        evaluation_time = m1_open + TIMEFRAMES["1min"]
        windows = {
            tf: _closed_candle_slice(history[tf], tf, evaluation_time, max_rows=CANDLE_LIMIT)
            for tf in ANALYSIS_TIMEFRAMES
        }
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            skipped += 1
            continue
        if (windows["1min"].index[-1] != m1_open or any(
            windows[tf].index[-1] + TIMEFRAMES[tf] > evaluation_time
            for tf in ANALYSIS_TIMEFRAMES
        )):
            temporal_violations += 1
            raise HTTPException(status_code=502, detail="BACKTEST_LOOKAHEAD_BLOCKED")
        evaluated += 1
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        base_parts = base["analysis"]
        reconstructed, baseline_score = _research_decision(base_parts)
        if reconstructed != base["signal"] or baseline_score != {
            "CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]
        }:
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")

        for variant, entry in counters.items():
            parts = (base_parts if variant == "baseline_2422"
                     else _m1_m15_research_parts(base_parts, windows, variant))
            for tf in ("M1", "M15", "M5"):
                if parts[tf]["signal"] != base_parts[tf]["signal"]:
                    changed_tf[variant][tf] += 1
            # No candidate may modify H1 in this research.
            if parts["H1"] != base_parts["H1"]:
                raise HTTPException(status_code=502, detail="RESEARCH_H1_INTEGRITY_VIOLATION")
            signal, scores = _research_decision(parts)
            if signal != base["signal"]:
                entry["raw_changed_vs_baseline"] += 1
            entry["stage_counts"][_classify_evaluation_stage({
                "analysis": parts, "signal": signal,
            })] += 1
            if signal in ("CALL", "PUT"):
                entry["signals_generated"] += 1
                entry["signals_by_direction"][signal] += 1
                entry["events"].append({
                    "entry_time": evaluation_time,
                    "entry_price": float(m1.iloc[i]["close"]),
                    "signal": signal,
                    "scores": scores,
                })

    baseline_events = counters["baseline_2422"]["events"]
    m5_control_events = counters["m5_ema_control"]["events"]
    variant_results = {}
    for variant, counter in counters.items():
        events = counter["events"]
        new_vs_baseline = _research_event_difference(events, baseline_events)
        new_vs_m5 = _research_event_difference(events, m5_control_events)
        lost_vs_baseline = _research_event_difference(baseline_events, events)
        # Settlement is a historical candle-close proxy, NOT broker fill.
        settlement = _research_settlement(events, m1, pair, cron_offset, cooldown)
        incremental_baseline = _research_settlement(new_vs_baseline, m1, pair, cron_offset, cooldown)
        incremental_m5 = _research_settlement(new_vs_m5, m1, pair, cron_offset, cooldown)
        variant_results[variant] = {
            "components_changed": list(M1_M15_RESEARCH_COMPONENTS[variant]),
            "m1_rule": "THREE_PREVIOUS_CLOSED_BARS" if "M1_3" in M1_M15_RESEARCH_COMPONENTS[variant]
                        else "FOUR_PREVIOUS_CLOSED_BARS",
            "m15_rule": ("STRUCTURE_IF_NO_RECENT_CROSS_AND_H1_ALIGNED"
                           if "M15_H1" in M1_M15_RESEARCH_COMPONENTS[variant]
                           else "STRUCTURE_ONLY_IF_NO_RECENT_CROSS"
                           if "M15_SAFE" in M1_M15_RESEARCH_COMPONENTS[variant]
                           else "ORIGINAL_CONFIRMED_BOS_CHOCH"),
            "evaluated_points": evaluated,
            "signals_generated": counter["signals_generated"],
            "signals_per_1000_evaluations": round(counter["signals_generated"] * 1000 / evaluated, 2) if evaluated else 0,
            "signals_by_direction": counter["signals_by_direction"],
            "changed_final_decisions_vs_baseline": counter["raw_changed_vs_baseline"],
            "changed_timeframe_decisions_vs_baseline": changed_tf[variant],
            "incremental_signal_events_vs_baseline": len(new_vs_baseline),
            "lost_baseline_signal_events": len(lost_vs_baseline),
            "incremental_signal_events_vs_m5_control": len(new_vs_m5),
            "stage_counts": counter["stage_counts"],
            "all_candidate_reference_settlement": settlement,
            "incremental_vs_baseline_reference_settlement": incremental_baseline,
            "incremental_vs_m5_reference_settlement": incremental_m5,
        }

    return {
        "strategy_version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "pair": pair,
        "market_mode": market_mode,
        "expiry_timeframe": "1min",
        "requested_m1_candles": int(candle_count),
        "available_candles": {tf: int(len(history[tf])) for tf in ANALYSIS_TIMEFRAMES},
        "evaluated_points": evaluated,
        "skipped_points_insufficient_history": skipped,
        "future_candle_violations": temporal_violations,
        "baseline_consistency_checked_each_evaluation": True,
        "single_history_shared_for_all_variants": True,
        "historical_samples_are_not_independent": True,
        "minimum_score_unchanged": MIN_SCORE,
        "live_and_paper_scan_strategy_unchanged": True,
        "m15_invalidated_event_never_reactivated_in_safe_variants": True,
        "variants": variant_results,
        "comparisons": {
            "baseline": "baseline_2422",
            "m5_control": "m5_ema_control",
            "event_identity": "(entry_time_utc, signal_direction)",
            "settlement": "previous M1 candle close to exact expiry closed M1 candle; non-executable proxy",
        },
        "warnings": [
            "Исследовательские варианты не используются в /api/signal и /api/paper/scan.",
            "У M15 fallback нет нового BOS/CHoCH: это только гипотеза по структуре подтвержденных swings.",
            "Фильтр H1 не изменяется; комбинации M1/M15/M5 могут переобучаться на короткой истории.",
            "Сигналы соседних M1 свечей не независимы; внутринедельная выборка не доказывает результативность.",
            "M1 candle close — не цена реального входа спустя 10–30 секунд; 0.2/0.5/1.0 пипса — только стресс-тест.",
            "10-минутное расписание cron отражается только как совпадение временных слотов, не реальная доступность провайдера.",
            "Нет тиков, котировок брокера/OTC, спредов, фактической выплаты или подтверждения исполнения.",
            "Ручной запуск делает четыре запроса исторических свечей Twelve Data, автоматический cron не меняется.",
        ],
    }


def backtest_m1_m15_research(req: BacktestResearchRequest):
    """Manually-triggered research only. Same limiter and lock as 2.4.20."""
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "A live scan or research run is already in progress; try again later.",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        return make_json_safe(run_m1_m15_research(
            pair=req.pair.strip().upper(),
            candle_count=req.candles,
            market_mode=req.market_mode,
            cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes,
        ))
    finally:
        _TD_LIVE_SCAN_LOCK.release()



# ==================================================
# v2.4.25 — 3 / 5 / 10-MINUTE EXPIRY RESEARCH, PRIMARY 5 MINUTES
# ==================================================
# Manual endpoint only: 4 history calls, one shared snapshot, no database writes.
# Existing 1-minute research endpoints are intentionally unchanged.
V2425_RESEARCH_VARIANTS = (
    "baseline_2424", "m5_ema_control", "m5_ema_plus_m1_three",
)
V2425_RESEARCH_EXPIRIES_MINUTES = (3, 5, 10)


class ExpiryFiveResearchRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    cron_utc_minute_offset: int = Field(default=7, ge=0, le=9)
    cooldown_minutes: int = Field(default=5, ge=0, le=30)


def run_expiry_five_research(pair, candle_count=2000, market_mode="regular_forex",
                             cron_offset=7, cooldown=5, history_override=None):
    """Paired 3/5/10-minute outcomes, exactly one set of research signals.

    Does not alter live analysis or create paper/real trades; reference entry
    is the prior CLOSED M1 candle, NOT the later actual receipt/broker price.
    """
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Invalid market_mode")
    if not 1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT:
        raise HTTPException(status_code=400, detail="candles must be 1000..5000")
    if not (0 <= cron_offset <= 9 and 0 <= cooldown <= 30):
        raise HTTPException(status_code=400, detail="Invalid cron offset or cooldown")

    raw = history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count)
        for tf in ANALYSIS_TIMEFRAMES
    }
    history = {
        tf: (_regular_forex_filter(raw[tf], tf) if market_mode == "regular_forex"
             else raw[tf].copy()) for tf in ANALYSIS_TIMEFRAMES
    }
    if any(history[tf].empty for tf in ANALYSIS_TIMEFRAMES):
        raise HTTPException(status_code=422, detail="Missing session candle history")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=502, detail="At least 1000 M1 candles required")
    counters = {variant: _research_new_counter() for variant in V2425_RESEARCH_VARIANTS}
    evaluated = skipped = future_violations = 0
    for i in range(len(m1)):
        bar_open = m1.index[i]
        evaluation_time = bar_open + TIMEFRAMES["1min"]
        windows = {
            tf: _closed_candle_slice(history[tf], tf, evaluation_time, max_rows=CANDLE_LIMIT)
            for tf in ANALYSIS_TIMEFRAMES
        }
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            skipped += 1
            continue
        if (windows["1min"].index[-1] != bar_open or any(
                windows[tf].index[-1] + TIMEFRAMES[tf] > evaluation_time
                for tf in ANALYSIS_TIMEFRAMES)):
            future_violations += 1
            raise HTTPException(status_code=502, detail="RESEARCH_LOOKAHEAD_BLOCKED")
        evaluated += 1
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        base_parts = base["analysis"]
        base_signal, base_score = _research_decision(base_parts)
        if (base_signal != base["signal"] or base_score != {
                "CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]}):
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")
        for variant, counter in counters.items():
            parts = base_parts if variant == "baseline_2424" else _m1_m15_research_parts(
                base_parts, windows, variant)
            if parts["H1"] != base_parts["H1"] or parts["M15"] != base_parts["M15"]:
                raise HTTPException(status_code=502, detail="RESEARCH_H1_M15_INTEGRITY_VIOLATION")
            direction, scores = _research_decision(parts)
            if direction != base["signal"]:
                counter["raw_changed_vs_baseline"] += 1
            counter["stage_counts"][_classify_evaluation_stage({
                "analysis": parts, "signal": direction})] += 1
            if direction in ("CALL", "PUT"):
                counter["signals_generated"] += 1
                counter["signals_by_direction"][direction] += 1
                counter["events"].append({
                    "entry_time": evaluation_time,
                    "entry_price": float(m1.iloc[i]["close"]),
                    "signal": direction, "scores": scores,
                })

    base_events = counters["baseline_2424"]["events"]
    m5_events = counters["m5_ema_control"]["events"]
    results = {}
    for variant, counter in counters.items():
        events = counter["events"]
        increments_base = _research_event_difference(events, base_events)
        increments_m5 = _research_event_difference(events, m5_events)
        expiry_outcomes = {
            f"{minutes}min": _research_settlement(
                events, m1, pair, cron_offset, cooldown, expiry_minutes=minutes)
            for minutes in V2425_RESEARCH_EXPIRIES_MINUTES
        }
        results[variant] = {
            "components_changed": list({
                "baseline_2424": (),
                "m5_ema_control": ("M5_EMA",),
                "m5_ema_plus_m1_three": ("M5_EMA", "M1_3"),
            }[variant]),
            "signals_generated": counter["signals_generated"],
            "signals_by_direction": counter["signals_by_direction"],
            "changed_final_decisions_vs_baseline": counter["raw_changed_vs_baseline"],
            "incremental_signal_events_vs_baseline": len(increments_base),
            "incremental_signal_events_vs_m5_control": len(increments_m5),
            "stage_counts": counter["stage_counts"],
            "expiry_comparison": expiry_outcomes,
            "incremental_vs_baseline_5min": _research_settlement(
                increments_base, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "incremental_vs_m5_control_5min": _research_settlement(
                increments_m5, m1, pair, cron_offset, cooldown, expiry_minutes=5),
        }
    return make_json_safe({
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "pair": pair, "market_mode": market_mode,
        "primary_expiry_minutes": 5,
        "comparison_expiry_minutes": [3, 5, 10],
        "requested_m1_candles": int(candle_count),
        "available_candles": {tf: len(history[tf]) for tf in ANALYSIS_TIMEFRAMES},
        "evaluated_points": evaluated,
        "skipped_points_insufficient_history": skipped,
        "future_candle_violations": future_violations,
        "one_shared_history_and_same_entry_events_per_expiry": True,
        "historical_samples_are_not_independent": True,
        "current_live_and_paper_signal_logic_unchanged": True,
        "minimum_score_unchanged": MIN_SCORE,
        "variants": results,
        "comparison_caveats": {
            "reference_entry": "LAST_CLOSED_M1_CANDLE_PRICE_NOT_ACTUAL_SCAN_OR_BROKER_FILL",
            "reference_exit": "EXACT_M1_CLOSE_AT_3_5_OR_10_MIN_AFTER_REFERENCE_ENTRY",
            "adverse_price_pips": "SENSITIVITY_STRESS_NOT_MEASURED_20_SECOND_DELAY",
            "actual_5min_broker_entry_to_expiry": "UNOBSERVABLE_WITH_ONLY_M1_OHLC",
            "cron_alignment": "HISTORICAL_MINUTE_SLOT_PROXY_NOT_CONFIRMED_CANDIDATE",
            "daily_api_cost": "MANUAL_ROUTE_FOUR_HISTORY_CALLS_NOT_FREE",
            "no_autotrading_or_provider_calls_in_cron": True,
        },
    })


def backtest_expiry_five_research(req: ExpiryFiveResearchRequest):
    """Authenticated, manually triggered; no automatic extra TD requests."""
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "Live scan or another research run is in progress",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        return run_expiry_five_research(
            pair=req.pair.strip().upper(), candle_count=req.candles,
            market_mode=req.market_mode,
            cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes,
        )
    finally:
        _TD_LIVE_SCAN_LOCK.release()


# ==================================================
# v2.4.26 — M15 STRUCTURE RESEARCH ON 5-MINUTE EXPIRY
# ==================================================
# MANUAL research only. The original H1/M15/M5/M1 signal funnel remains
# untouched, as do every automatic scan, forward paper trade and cron path.
# The model uses the EXACT next-5-min CLOSED M1 bar, not broker quotations.

V2426_M15_VARIANTS = {
    "baseline_2425": "baseline_2422",
    "m15_safe_only": "m15_structure_safe_only",
    "m15_safe_h1_aligned_only": "m15_structure_h1_aligned_only",
    "m5_ema_control": "m5_ema_control",
    "m5_ema_plus_m1_three_control": "m5_ema_plus_m1_three",
    "m5_ema_plus_m15_safe": "m5_ema_plus_m15_safe",
    "m5_ema_plus_m1_three_plus_m15_safe": "m5_ema_plus_m1_three_plus_m15_safe",
    "m1_three_plus_m15_safe_h1": "m1_three_plus_m15_h1_aligned",
}


class M15FiveResearchRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    cron_utc_minute_offset: int = Field(default=7, ge=0, le=9)
    cooldown_minutes: int = Field(default=5, ge=0, le=30)


def _v2426_cooldown_events(events, minutes):
    """Keep at most one event per cooldown window, chronological per variant."""
    out = []
    previous = None
    for event in sorted(events, key=lambda item: item["entry_time"]):
        when = event["entry_time"]
        if previous is None or when >= previous + pd.Timedelta(minutes=minutes):
            out.append(event)
            previous = when
    return out


def run_m15_five_research(pair, candle_count=2000, market_mode="regular_forex",
                          cron_offset=7, cooldown=5, history_override=None,
                          _return_event_data=False):
    """Fixed hypothesis comparison; 5min proxy, paired slots, no future candles.

    history_override is ONLY for offline tests. No DB/paper writes here.
    The early/late split is DESCRIPTIVE, not an independently tuned OOS test.
    """
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported pair")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Invalid market_mode")
    if not 1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT:
        raise HTTPException(status_code=400, detail="candles must be 1000..5000")
    if not 0 <= cron_offset <= 9 or not 0 <= cooldown <= 30:
        raise HTTPException(status_code=400, detail="Invalid cron offset or cooldown")
    if history_override is None:
        raw = {tf: get_market_data(pair, tf, outputsize=candle_count)
               for tf in ANALYSIS_TIMEFRAMES}
    else:
        raw = history_override
    history = {
        tf: (_regular_forex_filter(raw[tf], tf) if market_mode == "regular_forex"
             else raw[tf].copy()) for tf in ANALYSIS_TIMEFRAMES
    }
    if any(history[tf].empty for tf in ANALYSIS_TIMEFRAMES):
        raise HTTPException(status_code=422, detail="No history in requested session")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=422, detail="At least 1000 M1 candles required")
    counters = {name: _research_new_counter() for name in V2426_M15_VARIANTS}
    m15_change_counts = dict.fromkeys(V2426_M15_VARIANTS, 0)
    m15_fallback_counts = dict.fromkeys(V2426_M15_VARIANTS, 0)
    evaluated_times = []
    skipped = 0
    for i in range(len(m1)):
        bar_open = m1.index[i]
        at = bar_open + TIMEFRAMES["1min"]
        windows = {tf: _closed_candle_slice(history[tf], tf, at,
                                            max_rows=CANDLE_LIMIT)
                   for tf in ANALYSIS_TIMEFRAMES}
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            skipped += 1
            continue
        if windows["1min"].index[-1] != bar_open or any(
                windows[tf].index[-1] + TIMEFRAMES[tf] > at
                for tf in ANALYSIS_TIMEFRAMES):
            raise HTTPException(status_code=502, detail="RESEARCH_LOOKAHEAD_BLOCKED")
        evaluated_times.append(at)
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        parts = base["analysis"]
        checked, score = _research_decision(parts)
        if checked != base["signal"] or score != {
                "CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]}:
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")
        for name, source_name in V2426_M15_VARIANTS.items():
            sample = (parts if name == "baseline_2425" else
                      _m1_m15_research_parts(parts, windows, source_name))
            if sample["H1"] != parts["H1"]:
                raise HTTPException(status_code=502, detail="RESEARCH_H1_INTEGRITY_VIOLATION")
            # An invalidated structure MUST never be resurrected as a signal.
            if (parts["M15"].get("diagnostic_reason_code") == "BREAK_INVALIDATED_BY_CLOSE"
                    and parts["M15"].get("signal") == "WAIT"
                    and sample["M15"].get("signal") != "WAIT"):
                raise HTTPException(status_code=502, detail="RESEARCH_INVALIDATED_M15_REUSED")
            if sample["M15"]["signal"] != parts["M15"]["signal"]:
                m15_change_counts[name] += 1
                if sample["M15"].get("research_only"):
                    m15_fallback_counts[name] += 1
            direction, scores = _research_decision(sample)
            counter = counters[name]
            if direction != base["signal"]:
                counter["raw_changed_vs_baseline"] += 1
            counter["stage_counts"][_classify_evaluation_stage({
                "analysis": sample, "signal": direction})] += 1
            if direction in ("CALL", "PUT"):
                counter["signals_generated"] += 1
                counter["signals_by_direction"][direction] += 1
                counter["events"].append({
                    "entry_time": at, "entry_price": float(m1.iloc[i]["close"]),
                    "signal": direction, "scores": scores,
                })

    split_index = int(len(evaluated_times) * 0.70)
    late_start = (evaluated_times[split_index] if split_index < len(evaluated_times)
                  else None)
    baseline_events = counters["baseline_2425"]["events"]
    m5_events = counters["m5_ema_control"]["events"]
    combo_events = counters["m5_ema_plus_m1_three_control"]["events"]
    variants = {}
    for name, counter in counters.items():
        events = counter["events"]
        nonoverlap = _v2426_cooldown_events(events, cooldown)
        on_cron_slots = [e for e in events if e["entry_time"].minute % 10 == cron_offset]
        on_cron_spaced = _v2426_cooldown_events(on_cron_slots, cooldown)
        incremental = _research_event_difference(events, baseline_events)
        incremental_vs_m5 = _research_event_difference(events, m5_events)
        incremental_vs_combo = _research_event_difference(events, combo_events)
        early = [e for e in nonoverlap if late_start is None or e["entry_time"] < late_start]
        late = [e for e in nonoverlap if late_start is not None and e["entry_time"] >= late_start]
        variants[name] = {
            "components_changed": list(M1_M15_RESEARCH_COMPONENTS[V2426_M15_VARIANTS[name]]),
            "signals_generated": len(events),
            "signals_by_direction": counter["signals_by_direction"],
            "changed_final_decisions_vs_baseline": counter["raw_changed_vs_baseline"],
            "m15_decisions_changed": m15_change_counts[name],
            "m15_safe_fallbacks_applied": m15_fallback_counts[name],
            "stage_counts": counter["stage_counts"],
            "raw_5min_reference": _research_settlement(events, m1, pair, cron_offset,
                                                         cooldown, expiry_minutes=5),
            "cooldown_filtered_5min_reference": _research_settlement(
                nonoverlap, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "incremental_vs_baseline_5min": _research_settlement(
                incremental, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "incremental_vs_m5_5min": _research_settlement(
                incremental_vs_m5, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "incremental_vs_m5_m1_combo_5min": _research_settlement(
                incremental_vs_combo, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "on_cron_slot_proxy_5min": _research_settlement(
                on_cron_spaced, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "early_70pct_evaluated_window_cooldown_reference": _research_settlement(
                early, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "late_30pct_evaluated_window_cooldown_reference": _research_settlement(
                late, m1, pair, cron_offset, cooldown, expiry_minutes=5),
        }
    report = make_json_safe({
        "version": VERSION, "mode": "RESEARCH_ONLY_NO_EXECUTION", "pair": pair,
        "market_mode": market_mode, "reference_expiry_minutes": 5,
        "requested_m1_candles": int(candle_count),
        "available_candles": {tf: len(history[tf]) for tf in ANALYSIS_TIMEFRAMES},
        "evaluated_points": len(evaluated_times),
        "skipped_insufficient_history": skipped,
        "future_candle_violations": 0,
        "baseline_logic_unchanged_and_checked_each_evaluation": True,
        "h1_not_modified": True,
        "invalidated_m15_breaks_never_reenabled": True,
        "early_late_split_at_utc": late_start.isoformat() if late_start is not None else None,
        "min_score": MIN_SCORE, "cooldown_minutes": cooldown,
        "cron_utc_minute_offset": cron_offset,
        "variants": variants,
        "caveats": [
            "Reference entry is previous CLOSED M1 price, NOT scan receipt or broker entry.",
            "Reference exit is M1 close exactly 5 minutes after reference entry.",
            "Payout models exclude broker spreads, slippage and OTC prices.",
            "Adjacent M1 signals and early/late samples can overlap; these are not independent trades.",
            "The fixed chronological early/late split is descriptive, not validated out-of-sample performance.",
            "Cron-aligned historical slots are not verified live opportunities.",
            "One manual run may fetch four Twelve Data histories; the existing cron is unchanged.",
            "No real or paper trade execution; no database writes.",
        ],
    })
    if _return_event_data:
        # Internal, non-HTTP path. 2.4.27 reuses EXACT same generated events
        # and historical bars, avoiding a second round of provider calls.
        return report, {key: list(row["events"]) for key, row in counters.items()}, m1
    return report


def backtest_m15_five_research(req: M15FiveResearchRequest):
    """Authenticated manual route; reuse existing TD lock and quota guard."""
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY", "message": "Another scan/research run is active"
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        return run_m15_five_research(
            pair=req.pair.strip().upper(), candle_count=req.candles,
            market_mode=req.market_mode, cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes,
        )
    finally:
        _TD_LIVE_SCAN_LOCK.release()

# ==================================================
# v2.4.27 — DIRECTION / FX SESSION / DAY RESEARCH, 5-MIN EXPIRY
# ==================================================
# MANUAL ONLY. No changes to /api/signal, /api/paper/scan, automatic cron,
# paper DB, expiry shadow, M1 freshness, score or Twelve Data credit guards.
# Existing v2.4.26 single-pass research provides all events and one M1 history.

V2427_SESSION_NAMES = (
    "london_new_york_overlap", "london_only", "new_york_only",
    "asia_tokyo", "outside_named_sessions",
)
V2427_DIRECTION_NAMES = ("CALL", "PUT")
V2427_VARIANTS = tuple(V2426_M15_VARIANTS)
V2427_PIP_ADVERSE = (0.0, 0.5, 1.0)


class DirectionSessionFiveRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    cron_utc_minute_offset: int = Field(default=7, ge=0, le=9)
    cooldown_minutes: int = Field(default=5, ge=0, le=30)


def _v2427_session(at):
    """UTC instant -> non-overlapping, DST-aware *approximate* FX sessions.

    Priority is London/NY overlap, London, NY, Tokyo. All session windows
    are local civil time; these are descriptive windows, NOT broker sessions.
    """
    at = pd.Timestamp(at)
    if at.tzinfo is None:
        raise ValueError("Session times must be timezone-aware")
    london = at.tz_convert("Europe/London")
    ny = at.tz_convert("America/New_York")
    tokyo = at.tz_convert("Asia/Tokyo")
    is_london = (london.weekday() < 5 and 8 <= london.hour < 17)
    is_ny = (ny.weekday() < 5 and 8 <= ny.hour < 17)
    is_tokyo = (tokyo.weekday() < 5 and 9 <= tokyo.hour < 18)
    if is_london and is_ny:
        return "london_new_york_overlap"
    if is_london:
        return "london_only"
    if is_ny:
        return "new_york_only"
    if is_tokyo:
        return "asia_tokyo"
    return "outside_named_sessions"


def _v2427_resolve_events(events, m1, pair):
    """Close-vs-close 5-minute proxy, no forward bar or broker prices.

    Unresolved exact exits are retained as unresolved and NEVER treated as
    losses or omitted from the eligible event count.
    """
    resolved = []
    pip_size = _pip_size_for_pair(pair)
    for event in sorted(events, key=lambda row: row["entry_time"]):
        at = pd.Timestamp(event["entry_time"])
        if at.tzinfo is None:
            raise ValueError("Event entry_time needs timezone")
        direction = event["signal"]
        if direction not in V2427_DIRECTION_NAMES:
            raise ValueError("Non-trading event in research set")
        exit_data = _m1_candle_at_expiry(m1, at + pd.Timedelta(minutes=5))
        outcome_map = {}
        if exit_data is not None:
            exit_price = float(exit_data["exit_price"])
            for pips in V2427_PIP_ADVERSE:
                entry_price = float(event["entry_price"])
                entry_price += (1 if direction == "CALL" else -1) * pips * pip_size
                outcome_map[str(pips)] = _expiry_outcome(direction, entry_price, exit_price)
        resolved.append({
            "entry_time": at,
            "direction": direction,
            "session": _v2427_session(at),
            "utc_day": at.strftime("%Y-%m-%d"),
            "utc_weekday": at.strftime("%A"),
            "outcome_by_adverse_pips": outcome_map,
            "has_exact_exit": bool(exit_data is not None),
        })
    return resolved


def _v2427_group_stats(rows):
    """Stake-based model 80% payout. WIN +0.8, LOSS -1, DRAW zero."""
    seen = len(rows)
    def count(pips):
        settled = [r["outcome_by_adverse_pips"].get(str(pips)) for r in rows]
        counts = {n: settled.count(n) for n in ("WIN", "LOSS", "DRAW")}
        n = sum(counts.values())
        decided = counts["WIN"] + counts["LOSS"]
        profit = counts["WIN"] * 0.8 - counts["LOSS"]
        return {
            "wins": counts["WIN"], "losses": counts["LOSS"],
            "draws": counts["DRAW"],
            "win_rate_excluding_draws_percent": round(100 * counts["WIN"] / decided, 2) if decided else None,
            "net_stake_units_at_80pct_payout": round(profit, 4),
            "return_on_resolved_stakes_percent": round(100 * profit / n, 2) if n else None,
        }
    baseline = count(0.0)
    return {
        "eligible_events": seen,
        "resolved": sum(row["has_exact_exit"] for row in rows),
        "unresolved_exact_exit": sum(not row["has_exact_exit"] for row in rows),
        **baseline,
        "adverse_entry_0_5_pips": count(0.5),
        "adverse_entry_1_0_pips": count(1.0),
        "low_sample_under_30_resolved": sum(row["has_exact_exit"] for row in rows) < 30,
    }


def _v2427_summarize_variant(events, m1, pair, cooldown, cron_offset, split_at):
    """Group AFTER global chronological cooldown: no per-group cherry-picking."""
    raw = _v2427_resolve_events(events, m1, pair)
    selected = _v2426_cooldown_events(events, cooldown)
    settled = _v2427_resolve_events(selected, m1, pair)
    def by_dimension(data, key, groups=None):
        keys = list(groups) if groups is not None else sorted({row[key] for row in data})
        return {label: _v2427_group_stats([r for r in data if r[key] == label]) for label in keys}
    session_direction = {
        session: by_dimension([r for r in settled if r["session"] == session],
                              "direction", V2427_DIRECTION_NAMES)
        for session in V2427_SESSION_NAMES
    }
    early = [r for r in settled if split_at is None or r["entry_time"] < split_at]
    late = [r for r in settled if split_at is not None and r["entry_time"] >= split_at]
    cron = [r for r in settled if r["entry_time"].minute % 10 == cron_offset]
    return {
        "raw": _v2427_group_stats(raw),
        "cooldown": _v2427_group_stats(settled),
        "raw_by_direction": by_dimension(raw, "direction", V2427_DIRECTION_NAMES),
        "cooldown_by_direction": by_dimension(settled, "direction", V2427_DIRECTION_NAMES),
        "cooldown_by_session": by_dimension(settled, "session", V2427_SESSION_NAMES),
        "cooldown_by_session_and_direction": session_direction,
        "cooldown_by_utc_day": by_dimension(settled, "utc_day"),
        "cooldown_by_utc_weekday": by_dimension(settled, "utc_weekday"),
        "chronological_early_by_direction": by_dimension(early, "direction", V2427_DIRECTION_NAMES),
        "chronological_late_by_direction": by_dimension(late, "direction", V2427_DIRECTION_NAMES),
        "cron_slot_proxy_by_direction": by_dimension(cron, "direction", V2427_DIRECTION_NAMES),
        "cron_slot_proxy_total": _v2427_group_stats(cron),
    }


def run_direction_session_five_research(pair, candle_count=2000,
                                        market_mode="regular_forex", cron_offset=7,
                                        cooldown=5, history_override=None):
    """Same v2.4.26 event-generation pass, 0 extra Twelve Data histories."""
    report, events_by_variant, m1 = run_m15_five_research(
        pair, candle_count, market_mode, cron_offset, cooldown, history_override,
        _return_event_data=True,
    )
    split_text = report["early_late_split_at_utc"]
    split = pd.Timestamp(split_text) if split_text is not None else None
    variants = {
        name: _v2427_summarize_variant(events_by_variant[name], m1, pair,
                                       cooldown, cron_offset, split)
        for name in V2427_VARIANTS
    }
    # Paired same-window incremental contributions, not independent forecasts.
    baseline = events_by_variant["baseline_2425"]
    variants["m15_safe_h1_aligned_only"]["incremental_vs_baseline_by_direction"] = {
        direction: _v2427_group_stats([
            row for row in _v2427_resolve_events(
                _research_event_difference(events_by_variant["m15_safe_h1_aligned_only"], baseline),
                m1, pair) if row["direction"] == direction
        ]) for direction in V2427_DIRECTION_NAMES
    }
    return make_json_safe({
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "pair": pair, "market_mode": market_mode,
        "reference_expiry_minutes": 5,
        "requested_m1_candles": candle_count,
        "available_candles": report["available_candles"],
        "evaluated_points": report["evaluated_points"],
        "skipped_insufficient_history": report["skipped_insufficient_history"],
        "future_candle_violations": report["future_candle_violations"],
        "one_shared_event_generation_pass": True,
        "additional_twelvedata_credits_vs_v2426_research": 0,
        "manual_research_twelvedata_history_calls": 4 if history_override is None else 0,
        "five_minute_cooldown_applied_globally_before_grouping": True,
        "cooldown_minutes": cooldown, "cron_utc_minute_offset": cron_offset,
        "chronological_split_utc": split_text,
        "session_definition": {
            "timezone_rules": "Civil clocks with Europe/London, America/New_York, Asia/Tokyo DST where applicable",
            "london": "08:00-16:59 Europe/London, weekdays",
            "new_york": "08:00-16:59 America/New_York, weekdays",
            "tokyo": "09:00-17:59 Asia/Tokyo, weekdays",
            "priority": list(V2427_SESSION_NAMES),
            "warning": "Approximate session labels; not broker trading hours or guaranteed liquidity",
        },
        "variants": variants,
        "caveats": [
            "Same source bars and signal event timestamps as v2.4.26, not independently sampled.",
            "Results use previous CLOSED M1 as entry and exactly five minutes later M1 close as exit, not broker fill.",
            "Cron minute matching is a slot proxy, not proof of signal receipt or available provider candles.",
            "Cooldown applied globally before direction/session/day grouping; remaining trades may still be dependent.",
            "Per-session/day/direction groups with fewer than 30 exact exits are flagged low_sample; even larger groups do not prove profitability.",
            "Do not select the best-looking session after seeing these same results as a validated trading strategy.",
            "Adverse entry pips are synthetic price changes, not latency or real broker quotes.",
            "No automatic trade execution, paper DB writes or cron change.",
        ],
    })


def backtest_direction_session_five(req: DirectionSessionFiveRequest):
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "Another scan or research run is active",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        return run_direction_session_five_research(
            req.pair.strip().upper(), req.candles, req.market_mode,
            req.cron_utc_minute_offset, req.cooldown_minutes,
        )
    finally:
        _TD_LIVE_SCAN_LOCK.release()


# ==================================================
# HEALTH
# ==================================================

@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "SMC Signal Bot",
        "version": VERSION
    }


@app.get("/api/health")
def api_health():
    return {
        "status": "online",
        "version": VERSION,
        "twelvedata_key_configured": bool(TWELVEDATA_KEY),
        "backtest_slice_engine": "pandas_datetime_searchsorted_v2",
        "regular_forex_sessions": True,
        "weekly_expiry_comparison": True,
        "execution_robustness_backtest": True,
        "execution_price_audit": True,
        "execution_gap_baseline_unit_safe": True,
        "conservative_execution_backtest": True,
        "forward_paper_test": True,
        "paper_storage_configured": (PAPER_DB_TYPE == "postgres" or (PAPER_DB_TYPE == "sqlite" and (not os.getenv("RENDER") or os.getenv("PAPER_SQLITE_PERSISTENT_ACK") == "YES"))),
        "paper_api_key_configured": len(PAPER_API_KEY) >= 16,
        "paper_mode": "DEMO_ONLY",
        "paper_capture_requires_authenticated_scan": True,
        "paper_scan_monitoring": True,
        "paper_scan_receipt_required": True,
        "live_candle_snapshot_clock": "shared_analysis_timestamp_v1",
        "m1_paper_freshness_guard_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "m1_source_timing_audit": True,
        "m1_missing_closed_bar_bounded_retry": bool(M1_RETRY_ENABLED),
        "m1_max_refresh_attempts": M1_RETRY_MAX_ATTEMPTS,
        "m1_live_fetch_priority": True,
        "paper_decision_audit_persisted": True,
        "paper_diagnostics_report": True,
        "isolated_strategy_research_backtest": True,
        "research_live_rules_unchanged": True,
        "td_credit_guard_enabled": True,
        "td_local_minute_budget": TD_LOCAL_MINUTE_BUDGET,
        "td_provider_minute_limit": TD_PROVIDER_MINUTE_CREDITS,
        "td_local_daily_budget": TD_PROVIDER_DAILY_CREDITS,
        "td_overlapping_live_scans_blocked": True,
        "td_upstream_429_circuit_breaker": True,
        "stale_scan_audit": True,
        "retrospective_virtual_fills_disabled": True,
        "m5_shadow_observation_persisted": True,
        "m5_shadow_reference_settlement": "CLOSED_M1_CANDLE_PROXY_ONLY",
        "m5_shadow_additional_td_credits": 0,
        "shadow_live_and_paper_rules_unchanged": True,
        "m5_shadow_joint_blocker_audit_v2422": True,
        "m5_shadow_joint_blocker_report_v2422": True,
        "m5_shadow_joint_blockers_no_extra_td_credits": True,
        "m1_m15_factorial_research_v2423": True,
        "research_endpoint": "/api/backtest/research/m1-m15",
        "m1_m15_research_live_and_paper_unchanged": True,
        "m5_shadow_stage_basis_clarified_v2423": True,
        "m5_m1_combo_forward_shadow_v2424": True,
        "m5_m1_combo_additional_td_credits": 0,
        "m5_m1_combo_storage_namespace": V2424_COMBO_NAMESPACE,
        "m5_m1_combo_report_endpoint": "/api/paper/shadow/combo",
        "observed_scan_schedule_report_endpoint": "/api/paper/schedule",
        "v2424_live_and_paper_signal_rules_unchanged": True,
        "v2425_primary_research_expiry_minutes": 5,
        "v2425_research_compare_expiry_minutes": [3, 5, 10],
        "v2425_research_endpoint": "/api/backtest/research/expiry5",
        "v2425_shadow_reference_expiry_minutes": 5,
        "v2425_shadow_report_endpoint": "/api/paper/shadow/expiry5",
        "v2425_shadow_additional_td_credits": 0,
        "v2425_live_and_paper_signal_rules_unchanged": True,
        "v2426_m15_expiry5_research_endpoint": "/api/backtest/research/m15-expiry5",
        "v2426_rate_limit_audit_endpoint": "/api/paper/rate-limit-audit",
        "v2426_rate_limit_audit_additional_td_credits": 0,
        "v2426_m15_research_expiry_minutes": 5,
        "v2426_live_and_paper_signal_rules_unchanged": True,
        "v2427_direction_session_research_endpoint": "/api/backtest/research/direction-session5",
        "v2427_research_expiry_minutes": 5,
        "v2427_session_timezones_dst_aware": True,
        "v2427_additional_cron_twelvedata_credits": 0,
        "v2427_live_and_paper_signal_rules_unchanged": True,
        "v2428_forward_shadow_expiry_minutes": 5,
        "v2428_forward_report_endpoint": "/api/paper/forward5",
        "v2428_coverage_report_endpoint": "/api/paper/coverage",
        "v2428_forward_clock": "SERVER_PAPER_OBSERVATION_AFTER_DECISION_NOT_CLIENT_BROKER",
        "v2428_entry_price": "PREVIOUS_CLOSED_M1_PROXY_NOT_BROKER_FILL",
        "v2428_exit_price": "FIRST_CLOSED_M1_AT_OR_AFTER_SERVER_RECEIPT_PLUS_5MIN",
        "v2428_extra_twelvedata_credits_per_scan": 0,
        "v2428_live_scoring_and_safety_unchanged": True,
        "v2429_m1_boundary_sync_enabled": M1_BOUNDARY_SYNC_ENABLED,
        "v2429_m1_boundary_sync_max_wait_seconds": M1_BOUNDARY_SYNC_MAX_WAIT_SECONDS,
        "v2429_m1_safety_seconds_unchanged": CANDLE_SAFETY_SECONDS,
        "v2429_m1_max_signal_age_seconds_unchanged": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "v2429_m1_sync_report_endpoint": "/api/paper/m1-sync",
        "v2429_extra_twelvedata_credits": 0,
        "v2429_paper_only_live_strategy_unchanged": True,
        "v2430_request_timing_audit_enabled": True,
        "v2430_request_timing_report_endpoint": "/api/paper/request-timing",
        "v2430_extra_twelvedata_credits": 0,
        "v2430_live_scoring_and_safety_unchanged": True,
        "v2431_source_audit_endpoint": "/api/paper/source-audit",
        "v2431_no_extra_twelvedata_calls": True,
        "v2431_live_scoring_and_safety_unchanged": True,
        "v2432_stale_cause_report_endpoint": "/api/paper/stale-causes",
        "v2433_paper_preflight_enabled": PAPER_LATE_REQUEST_SKIP_ENABLED,
        "v2433_preflight_report_endpoint": "/api/paper/deadline-audit",
        "v2433_no_extra_provider_calls": True,
        "v2434_joint_m15_m1_five_research_endpoint": "/api/backtest/research/joint-m15-m1-5",
        "v2434_reference_expiry_minutes": 5,
        "v2434_cron_slot_minutes": 5,
        "v2434_manual_only_no_execution": True,
        "v2434_live_paper_and_cron_unchanged": True,
        "v2434_extra_twelvedata_credits_per_paper_scan": 0,
        "v2435_m5_quality_endpoint": "/api/backtest/research/m5-quality-5",
        "v2435_multi_pair_cached_report_endpoint": "/api/backtest/research/m5-quality-pairs",
        "v2436_execution_validation_endpoint": "/api/backtest/research/execution-validation-5",
        "v2436_validation_runs_endpoint": "/api/backtest/research/validation-runs",
        "v2436_server_timing_endpoint": "/api/backtest/research/server-timing",
        "v2436_research_only_no_execution": True,
        "v2436_historical_delay_resolution_seconds": 60,
        "v2436_additional_automatic_twelvedata_calls": 0,
        "v2437_timing_diagnostics_endpoint": "/api/backtest/research/timing-diagnostics",
        "v2437_timing_recent_endpoint": "/api/backtest/research/timing-diagnostics/recent",
        "v2437_optional_scheduler_timestamp_header": "X-Scheduler-Sent-At-UTC_UNVERIFIED",
        "v2437_no_additional_twelvedata_calls": True,
        "v2437_trading_rules_and_paper_gates_unchanged": True,
        "v2438_timing_optimization_endpoint": "/api/backtest/research/timing-optimization",
        "v2438_timing_optimization_recent_endpoint": "/api/backtest/research/timing-optimization/recent",
        "v2438_inferred_slot_not_verified": True,
        "v2438_historical_sensitivity_shifts_seconds": [2, 5, 10],
        "v2438_additional_twelvedata_calls": 0,
        "v2439_m1_scheduler_audit_endpoint": "/api/backtest/research/m1-scheduler-audit",
        "v2439_m1_scheduler_recent_endpoint": "/api/backtest/research/m1-scheduler-audit/recent",
        "v2439_additional_twelvedata_calls": 0,
        "v2439_live_cron_strategy_unchanged": True,
        "v2439_observed_scheduler_send_verified": False,
        "v2439_paper_freshness_seconds_unchanged": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "v2440_timing_register_endpoint": "/api/backtest/research/timing-experiment/register",
        "v2440_timing_report_endpoint": "/api/backtest/research/timing-experiment/report/{experiment_id}",
        "v2440_pre_registered_four_day_abba": True,
        "v2440_provider_calls": 0,
        "v2440_trade_cron_retry_and_freshness_unchanged": True,
        "v2440_scheduler_dispatch_not_verified": True,

        "v2438_cron_freshness_strategy_unchanged": True,
        "v2435_expiry_minutes": 5,
        "v2435_multi_pair_provider_calls": 0,
        "v2435_live_paper_and_cron_unchanged": True,
        "v2432_stale_cause_audit_enabled": True,
        "v2432_no_extra_twelvedata_calls": True,
        "v2432_live_scoring_and_safety_unchanged": True,
    }


# ==================================================
# v2.4.16 — FORWARD PAPER TEST + FRESHNESS AUDIT
# ==================================================
# This extension does not change SMC signal calculations or backtest rules.
# The public /api/signal response now includes freshness and blocks stale signals.
# It records *observed forward* opportunities only when an authenticated
# client explicitly invokes POST /api/paper/scan.

import csv
import hmac
import io
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from fastapi import Depends, Header
from fastapi.responses import Response

PAPER_API_KEY = os.getenv("PAPER_API_KEY", "")
PAPER_DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
PAPER_SQLITE_PATH = os.getenv("PAPER_SQLITE_PATH", "").strip()
PAPER_DB_TYPE = "postgres" if PAPER_DATABASE_URL else ("sqlite" if PAPER_SQLITE_PATH else "disabled")
_PAPER_DB_READY = False
_PAPER_DB_LOCK = threading.Lock()

PAPER_DDL = """
CREATE TABLE IF NOT EXISTS paper_trades (
    id TEXT PRIMARY KEY,
    pair TEXT NOT NULL,
    side TEXT NOT NULL,
    expiry_timeframe TEXT NOT NULL,
    signal_candle_open_utc TEXT NOT NULL,
    signal_available_at_utc TEXT NOT NULL,
    observed_at_utc TEXT NOT NULL,
    signal_age_seconds DOUBLE PRECISION NOT NULL,
    signal_close DOUBLE PRECISION NOT NULL,
    signal_reason TEXT NOT NULL,
    score_call INTEGER NOT NULL,
    score_put INTEGER NOT NULL,
    strategy_version TEXT NOT NULL,
    analysis_json TEXT NOT NULL,
    status TEXT NOT NULL,
    entry_at_utc TEXT,
    entry_price DOUBLE PRECISION,
    expiry_at_utc TEXT,
    stake DOUBLE PRECISION,
    payout_percent DOUBLE PRECISION,
    broker TEXT,
    exit_at_utc TEXT,
    exit_price DOUBLE PRECISION,
    price_outcome TEXT,
    broker_outcome TEXT,
    effective_outcome TEXT,
    net_profit DOUBLE PRECISION,
    entry_adverse_gap_pips DOUBLE PRECISION,
    void_reason TEXT,
    notes TEXT,
    updated_at_utc TEXT NOT NULL,
    UNIQUE (pair, side, expiry_timeframe, signal_candle_open_utc)
)
"""


PAPER_SCAN_DDL = """
CREATE TABLE IF NOT EXISTS paper_scan_runs (
    id TEXT PRIMARY KEY,
    pair TEXT NOT NULL,
    expiry_timeframe TEXT NOT NULL,
    scanned_at_utc TEXT NOT NULL,
    result_status TEXT NOT NULL,
    signal_candle_open_utc TEXT,
    trade_id TEXT,
    reason TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    analysis_at_utc TEXT,
    signal_available_at_utc TEXT,
    signal_age_seconds DOUBLE PRECISION,
    freshness_status TEXT,
    freshness_reason TEXT,
    last_candles_json TEXT
)
"""


class PaperScanRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    timeframe: str = Field(default="1min")


class PaperEntryRequest(BaseModel):
    entry_at_utc: datetime
    entry_price: float = Field(gt=0, allow_inf_nan=False)
    stake: float = Field(default=1.0, gt=0, le=100000, allow_inf_nan=False)
    payout_percent: float = Field(default=80.0, ge=0, le=100, allow_inf_nan=False)
    broker: str = Field(default="DEMO", min_length=1, max_length=100)
    expiry_at_utc: datetime | None = None
    notes: str = Field(default="", max_length=500)


class PaperExitRequest(BaseModel):
    exit_at_utc: datetime
    exit_price: float = Field(gt=0, allow_inf_nan=False)
    broker_outcome: str | None = Field(default=None)
    notes: str = Field(default="", max_length=500)


class PaperVoidRequest(BaseModel):
    reason: str = Field(min_length=5, max_length=500)


def _paper_auth(x_paper_key: str | None = Header(default=None, alias="X-Paper-Key")):
    # Authentication is required even to list/export paper results.
    if len(PAPER_API_KEY) < 16:
        raise HTTPException(status_code=503, detail="Configure PAPER_API_KEY (minimum 16 characters) in Render")
    if not x_paper_key:
        raise HTTPException(status_code=401, detail="X-Paper-Key header is required")
    if not hmac.compare_digest(PAPER_API_KEY, x_paper_key):
        raise HTTPException(status_code=403, detail="Invalid paper API key")
    return True


# Manual research uses credits: require the existing private paper API key.
# This dependency is attached after _paper_auth is defined, with no new secret.
app.post("/api/backtest/research/m1-m15", dependencies=[Depends(_paper_auth)])(
    backtest_m1_m15_research
)
app.post("/api/backtest/research/expiry5", dependencies=[Depends(_paper_auth)])(
    backtest_expiry_five_research
)
app.post("/api/backtest/research/m15-expiry5", dependencies=[Depends(_paper_auth)])(
    backtest_m15_five_research
)
app.post("/api/backtest/research/direction-session5", dependencies=[Depends(_paper_auth)])(
    backtest_direction_session_five
)


def _paper_require_storage_config():
    if PAPER_DB_TYPE == "disabled":
        raise HTTPException(
            status_code=503,
            detail="Configure DATABASE_URL (Postgres) or PAPER_SQLITE_PATH on a persistent disk; do not use an ephemeral Render filesystem",
        )
    if PAPER_DB_TYPE == "sqlite" and os.getenv("RENDER") and os.getenv("PAPER_SQLITE_PERSISTENT_ACK") != "YES":
        raise HTTPException(
            status_code=503,
            detail="For SQLite on Render, attach a persistent disk and set PAPER_SQLITE_PERSISTENT_ACK=YES",
        )


@contextmanager
def _paper_db():
    _paper_require_storage_config()
    if PAPER_DB_TYPE == "postgres":
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError:
            raise HTTPException(status_code=503, detail="Install psycopg[binary] in requirements.txt")
        try:
            with psycopg.connect(PAPER_DATABASE_URL, row_factory=dict_row, connect_timeout=8) as conn:
                yield conn
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Paper Postgres connection/operation error")
            raise HTTPException(status_code=503, detail="Paper Postgres is unavailable") from exc
    else:
        path = Path(PAPER_SQLITE_PATH).expanduser().resolve()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), timeout=15)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=15000")
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Paper SQLite connection/operation error")
            raise HTTPException(status_code=503, detail="Paper SQLite is unavailable") from exc


def _paper_exec(conn, sql, params=()):
    if PAPER_DB_TYPE == "postgres":
        sql = sql.replace("?", "%s")
    return conn.execute(sql, params)


def _paper_initialize():
    global _PAPER_DB_READY
    if _PAPER_DB_READY:
        return
    with _PAPER_DB_LOCK:
        if _PAPER_DB_READY:
            return
        with _paper_db() as conn:
            _paper_exec(conn, PAPER_DDL)
            _paper_exec(conn, "CREATE INDEX IF NOT EXISTS paper_status_idx ON paper_trades(status, observed_at_utc)")
            _paper_exec(conn, PAPER_SCAN_DDL)
            # Existing 2.4.15 databases already have this table: migrate in
            # place without dropping scans or paper trades (SQLite + Postgres).
            extra_columns = (
                ("analysis_at_utc", "TEXT"),
                ("signal_available_at_utc", "TEXT"),
                ("signal_age_seconds", "DOUBLE PRECISION"),
                ("freshness_status", "TEXT"),
                ("freshness_reason", "TEXT"),
                ("last_candles_json", "TEXT"),
            )
            if PAPER_DB_TYPE == "postgres":
                for column_name, column_type in extra_columns:
                    _paper_exec(conn, f"ALTER TABLE paper_scan_runs ADD COLUMN IF NOT EXISTS {column_name} {column_type}")
            else:
                existing = {row["name"] for row in _paper_exec(conn, "PRAGMA table_info(paper_scan_runs)").fetchall()}
                for column_name, column_type in extra_columns:
                    if column_name not in existing:
                        _paper_exec(conn, f"ALTER TABLE paper_scan_runs ADD COLUMN {column_name} {column_type}")
            _paper_exec(conn, "CREATE INDEX IF NOT EXISTS paper_runs_time_idx ON paper_scan_runs(scanned_at_utc)")
        _PAPER_DB_READY = True


def _paper_iso(value):
    # ISO-8601 UTC, preserving microseconds; strict timezone required.
    ts = pd.Timestamp(value)
    if ts.tzinfo is None or pd.isna(ts):
        raise HTTPException(status_code=422, detail="Time must include an explicit timezone, e.g. +00:00")
    return ts.tz_convert("UTC").isoformat()


def _paper_time(value):
    return pd.Timestamp(value).tz_convert("UTC")


def _paper_dict(row):
    return dict(row) if row is not None else None


def _paper_fetch(conn, trade_id):
    return _paper_dict(_paper_exec(conn, "SELECT * FROM paper_trades WHERE id=?", (trade_id,)).fetchone())


def _paper_now():
    return pd.Timestamp.now(tz="UTC")


def _paper_public_trade(row):
    if row is None:
        return None
    result = dict(row)
    result.pop("analysis_json", None)
    result["outcome_mismatch"] = bool(
        row.get("broker_outcome") and row.get("price_outcome")
        and row["broker_outcome"] != row["price_outcome"]
    )
    return make_json_safe(result)


def _paper_record_scan_result(pair: str, timeframe: str, result: dict, candle_time=None, reason="", timing=None):
    """Persist every authenticated scan and return an independently verified DB receipt.

    IMPORTANT: Successful HTTP 200 with WAIT used to be returned even when the
    scan-log insert failed. In 2.4.14, logging failures must surface as HTTP 503,
    so GitHub Actions cannot report a false successful scan.

    For a confirmed CALL/PUT, the paper opportunity may already have committed
    before this log is written; clients may retry, as trade insertion is deduped.
    """
    status = str(result.get("status", "UNKNOWN"))
    trade = result.get("trade") or {}
    timing = timing or {}
    # Passive v2.4.37 audit. Failures must never change the original scan result.
    try:
        timing = _v2437_enrich_paper_timing(timing, status)
    except Exception:
        logger.exception("Optional v2.4.37 paper timing audit failed; preserving scan result")
    scan_id = str(uuid.uuid4())
    try:
        with _paper_db() as conn:
            cursor = _paper_exec(conn, """
                INSERT INTO paper_scan_runs (
                    id, pair, expiry_timeframe, scanned_at_utc, result_status,
                    signal_candle_open_utc, trade_id, reason, strategy_version,
                    analysis_at_utc, signal_available_at_utc, signal_age_seconds,
                    freshness_status, freshness_reason, last_candles_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                scan_id, pair, timeframe, _paper_iso(_paper_now()),
                status, str(candle_time) if candle_time is not None else None,
                trade.get("id"), str(reason or result.get("reason") or "")[:500], VERSION,
                timing.get("analysis_at_utc"), timing.get("signal_available_at_utc"),
                timing.get("signal_age_seconds"), timing.get("status"),
                str(timing.get("reason") or "")[:500],
                __import__("json").dumps(_paper_scan_diagnostic_payload(timing), ensure_ascii=False),
            ))
            if cursor.rowcount != 1:
                raise RuntimeError("Scan log insert affected no rows")

        # A second connection confirms that the committed row is readable by
        # the same backend used by GET /api/paper/monitor.
        with _paper_db() as conn:
            receipt = _paper_exec(
                conn,
                "SELECT id FROM paper_scan_runs WHERE id=?", (scan_id,),
            ).fetchone()
        if receipt is None:
            raise RuntimeError("Committed scan log receipt is not readable")
    except Exception as exc:
        logger.exception("Paper scan logging FAILED: no durable receipt for scan_id=%s", scan_id)
        raise HTTPException(
            status_code=503,
            detail="Paper scan result could not be verified in storage; inspect Render server logs",
        ) from exc
    # The baseline scan is already safely committed at this point.
    # Shadow settlement is optional, idempotent, and never writes paper_trades.
    if timing.get("shadow_closed_m1"):
        try:
            _paper_shadow_settle_pending(pair, timing["shadow_closed_m1"])
        except Exception:
            logger.exception("Optional M5 shadow reference settlement failed")
        try:
            _paper_combo_settle_pending(pair, timing["shadow_closed_m1"])
        except Exception:
            logger.exception("Optional M5+M1 combo shadow reference settlement failed")
        try:
            _paper_expiry5_settle_pending(pair, timing["shadow_closed_m1"])
        except Exception:
            logger.exception("Optional 5-minute shadow settlement failed")
        try:
            _v2428_forward_settle_pending(pair, timing["shadow_closed_m1"])
        except Exception:
            logger.exception("Optional v2.4.28 server-receipt five-minute settlement failed")
    return {
        **result,
        "scan_logged": True,
        "scan_log_id": scan_id,
        "signal_age_seconds": timing.get("signal_age_seconds"),
        "data_freshness_status": timing.get("status"),
        "max_signal_age_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        **({"shadow_observation": timing["shadow_observation"]}
           if timing.get("shadow_observation") is not None else {}),
        **({"combo_shadow_observation": timing["combo_shadow_observation"]}
           if timing.get("combo_shadow_observation") is not None else {}),
        **({"expiry5_shadow_observation": timing["expiry5_shadow_observation"]}
           if timing.get("expiry5_shadow_observation") is not None else {}),
        **({"forward5_observation": timing["forward5_observation"]}
           if timing.get("forward5_observation") is not None else {}),
    }


@app.get("/api/paper/monitor", dependencies=[Depends(_paper_auth)])
def paper_monitor(limit: int = Query(default=12, ge=1, le=50)):
    """Report actual API scans, not assumed external scheduler availability."""
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=24))
    with _paper_db() as conn:
        recent = _paper_exec(conn, """
            SELECT id, pair, expiry_timeframe, scanned_at_utc, result_status,
                   signal_candle_open_utc, trade_id, reason, strategy_version,
                   analysis_at_utc, signal_available_at_utc, signal_age_seconds,
                   freshness_status, freshness_reason, last_candles_json
            FROM paper_scan_runs ORDER BY scanned_at_utc DESC LIMIT ?
        """, (limit,)).fetchall()
        counts = _paper_exec(conn, """
            SELECT result_status, COUNT(*) AS n FROM paper_scan_runs
            WHERE scanned_at_utc >= ? GROUP BY result_status
        """, (cutoff,)).fetchall()
        total = _paper_exec(conn, "SELECT COUNT(*) AS n FROM paper_scan_runs").fetchone()["n"]
    runs = []
    for row in recent:
        item = _paper_dict(row)
        payload = item.pop("last_candles_json", None)
        try:
            candles = __import__("json").loads(payload or "{}")
            m1 = candles.get("1min") or {}
            item["m1_provider_diagnostics"] = m1.get("provider_diagnostics")
            item["m1_refresh"] = m1.get("m1_refresh")
            item["decision_audit"] = candles.get("_v2419_decision_audit")
            item["live_pipeline"] = candles.get("_v2419_live_pipeline")
            item["shadow_observation"] = candles.get("_v2421_shadow")
            item["combo_shadow_observation_v2424"] = candles.get(V2424_COMBO_NAMESPACE)
            item["expiry5_shadow_observation_v2425"] = candles.get(V2425_EXPIRY5_NAMESPACE)
            item["forward5_observation_v2428"] = candles.get(V2428_FORWARD_NAMESPACE)
            item["shadow_blockers_v2422"] = (
                (candles.get("_v2421_shadow") or {}).get("blocker_audit_v2422")
                if isinstance(candles.get("_v2421_shadow"), dict) else None
            )
        except (ValueError, TypeError, AttributeError):
            item["m1_provider_diagnostics"] = None
            item["m1_refresh"] = None
            item["decision_audit"] = None
            item["live_pipeline"] = None
            item["shadow_observation"] = None
            item["combo_shadow_observation_v2424"] = None
            item["expiry5_shadow_observation_v2425"] = None
            item["forward5_observation_v2428"] = None
            item["shadow_blockers_v2422"] = None
        runs.append(item)
    return {
        "version": VERSION,
        "mode": "DEMO_ONLY",
        "scheduler": "EXTERNAL_REQUIRED_NOT_VERIFIED",
        "total_logged_scans": int(total),
        "last_scan_at_utc": runs[0]["scanned_at_utc"] if runs else None,
        "last_scan_status": runs[0]["result_status"] if runs else None,
        "scans_last_24_hours": int(sum(row["n"] for row in counts)),
        "status_counts_last_24_hours": {row["result_status"]: int(row["n"]) for row in counts},
        "recent_scans": runs,
        "max_signal_age_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "twelvedata_budget": _td_quota_snapshot(),
        "diagnostics_last_24_hours": _paper_query_diagnostic_summary(hours=24),
        "shadow_last_24_hours": _paper_query_shadow_summary(hours=24),
        "note": "Shows authenticated scan calls, whether automatic or manual. Local API counters do not include other applications or worker processes. No broker execution.",
    }


@app.get("/api/paper/diagnostics", dependencies=[Depends(_paper_auth)])
def paper_diagnostics(hours: int = Query(default=24, ge=1, le=168)):
    """Persistent, read-only root-cause counters; no Twelve Data calls."""
    return make_json_safe({
        "version": VERSION,
        "mode": "DEMO_ONLY",
        "statistics": _paper_query_diagnostic_summary(hours=hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/rate-limit-audit", dependencies=[Depends(_paper_auth)])
def paper_rate_limit_audit(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only cause breakdown for logged 429/busy scans. Zero TD credits."""
    return make_json_safe({
        "version": VERSION, "mode": "DEMO_ONLY",
        "statistics": _paper_query_rate_audit(hours=hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/shadow", dependencies=[Depends(_paper_auth)])
def paper_shadow(hours: int = Query(default=24, ge=1, le=168)):
    """Authenticated, read-only M5 shadow audit; no API requests to provider."""
    return make_json_safe({
        "version": VERSION,
        "mode": "DEMO_ONLY",
        "statistics": _paper_query_shadow_summary(hours=hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/shadow/blockers", dependencies=[Depends(_paper_auth)])
def paper_shadow_blockers(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only joint blockers for v2.4.22 shadow; no Twelve Data credits."""
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    cap = 5000
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc >= ? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return make_json_safe({
        "version": VERSION,
        "mode": "DEMO_ONLY",
        "statistics": _paper_shadow_blocker_summary(rows[:cap], hours, len(rows) > cap),
        "twelvedata_budget": _td_quota_snapshot(),
    })



@app.get("/api/paper/shadow/combo", dependencies=[Depends(_paper_auth)])
def paper_shadow_combo(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only forward M5+M1 study. No trades and no Twelve Data calls."""
    return make_json_safe({
        "version": VERSION, "mode": "DEMO_ONLY",
        "statistics": _paper_query_combo_summary(hours=hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/shadow/expiry5", dependencies=[Depends(_paper_auth)])
def paper_shadow_expiry5(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only 5-minute reference-close Shadow for baseline vs M5+M1."""
    return make_json_safe({
        "version": VERSION, "mode": "DEMO_ONLY",
        "statistics": _paper_query_expiry5_summary(hours=hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/schedule", dependencies=[Depends(_paper_auth)])
def paper_schedule(hours: int = Query(default=24, ge=1, le=168),
                   expected_interval_minutes: int = Query(default=10, ge=1, le=60)):
    """Observed scan timestamps only. Does NOT invent missed M1 trades."""
    return make_json_safe({
        "version": VERSION, "mode": "DEMO_ONLY",
        "statistics": _paper_query_schedule_summary(hours=hours,
            expected_interval_minutes=expected_interval_minutes),
        "twelvedata_budget": _td_quota_snapshot(),
    })


# ==================================================
# v2.4.28 - Forward observation anchored to a SERVER scan receipt timestamp.
# No broker price, client receipt timestamp, additional API calls, or trades.
# ==================================================

V2428_FORWARD_NAMESPACE = "_v2428_forward5"
V2428_FORWARD_SCHEMA = "v2428_server_receipt_closed_m1_exit_proxy_v1"


def _v2428_rejected_scan(scan_received_at_utc, status):
    return {
        "schema": V2428_FORWARD_SCHEMA,
        "status": "REJECTED_SCAN",
        "rejection_status": str(status),
        "scan_request_received_at_server_utc": _paper_iso(scan_received_at_utc),
        "states": {},
        "no_broker_price_or_execution": True,
    }


def _v2428_forward_observation(scan_received_at_utc, signal_data,
                               combo_observation, timing, *, fresh):
    """Record a prospective SIGNAL at the second server-side freshness check.

    The entry CLOSE predates the recorded decision. We explicitly do NOT claim
    a contemporaneous quote at decision time or executable 5-minute broker P&L.
    """
    scan_started = _paper_time(scan_received_at_utc)
    decision_at = _paper_time((signal_data.get("freshness") or {})["observed_at_utc"])
    scan_processed = _paper_time(timing["observed_at_utc"])
    m1_open = _paper_time(signal_data["candle_time"])
    reference_close_at = m1_open + TIMEFRAMES["1min"]
    combo = combo_observation if isinstance(combo_observation, dict) else {}
    if combo.get("schema") == V2424_COMBO_SCHEMA and combo.get("status") == "OBSERVED":
        experimental = str(combo.get("combo_raw_signal") or "WAIT")
        experimental_source = "v2424_combo_shadow"
    else:
        experimental = "UNAVAILABLE"
        experimental_source = "unavailable"
    baseline = str(signal_data.get("raw_signal_before_freshness_gate") or "WAIT")
    target = scan_processed + pd.Timedelta(minutes=5)
    states = {}
    for variant, direction in (("baseline", baseline), ("m5_m1_combo", experimental)):
        is_candidate = direction in ("CALL", "PUT")
        states[variant] = {
            "direction": direction,
            "outcome_status": ("PENDING_SERVER_RECEIPT_5MIN_M1_PROXY" if fresh and is_candidate
                               else "REJECTED_STALE" if not fresh and is_candidate
                               else "UNAVAILABLE" if direction == "UNAVAILABLE"
                               else "NO_CANDIDATE"),
            "proxy_outcome": None,
        }
    session = _v2427_session(scan_processed.isoformat())
    return make_json_safe({
        "schema": V2428_FORWARD_SCHEMA,
        "status": "OBSERVED",
        "pair": signal_data["pair"],
        "scan_request_received_at_server_utc": _paper_iso(scan_started),
        "analysis_started_at_utc": (signal_data.get("freshness") or {}).get("analysis_at_utc"),
        "signal_decision_computed_at_server_utc": _paper_iso(decision_at),
        "signal_observed_by_paper_server_utc": _paper_iso(scan_processed),
        "server_request_to_paper_observation_ms": round((scan_processed - scan_started).total_seconds() * 1000, 3),
        "decision_to_paper_observation_ms": round((scan_processed - decision_at).total_seconds() * 1000, 3),
        "fresh_at_final_paper_gate": bool(fresh),
        "freshness_age_seconds": timing.get("signal_age_seconds"),
        "signal_candle_open_utc": _paper_iso(m1_open),
        "reference_previous_closed_m1_at_utc": _paper_iso(reference_close_at),
        "reference_previous_closed_m1_price": float(signal_data["price"]),
        "previous_close_price_age_seconds": round((scan_processed - reference_close_at).total_seconds(), 3),
        "forward_target_at_server_observation_plus_5min_utc": _paper_iso(target),
        "expiry_minutes": 5,
        "session_at_paper_observation": session,
        "experiment_source": experimental_source,
        "states": states,
        "real_client_receipt_time_not_observed": True,
        "reference_entry_price_is_previous_closed_M1_not_trade_price": True,
        "reference_exit_price_is_first_closed_M1_at_or_after_target": True,
        "no_broker_price_or_execution": True,
        "additional_twelvedata_credits": 0,
    })


def _v2428_required_exit_open(target_utc):
    """Earliest *fully closed* M1 whose close timestamp is >= exact target.

    12:05:00 target -> 12:04 opening candle; 12:05:03 -> 12:05.
    Last case over-shoots target by 57s and must be reported, not hidden.
    """
    target = _paper_time(target_utc)
    minute = target.floor("min")
    return minute - pd.Timedelta(minutes=1) if target == minute else minute


def _v2428_settle_record(record, closed_m1):
    """Pure settlement, only with ALREADY-DOWNLOADED CLOSED M1 candles."""
    record = dict(record)
    states = {k: dict(v) for k, v in (record.get("states") or {}).items()}
    record["states"] = states
    pending = [v for v in states.values()
               if v.get("outcome_status") == "PENDING_SERVER_RECEIPT_5MIN_M1_PROXY"]
    if not pending or not closed_m1:
        return record, 0
    target = _paper_time(record["forward_target_at_server_observation_plus_5min_utc"])
    exit_open = _v2428_required_exit_open(target)
    key = _paper_iso(exit_open)
    # Keys are M1 OPEN timestamps. The core get_market_data() guarantees that
    # these bars have fully closed as of the scan's shared as_of UTC clock.
    closes = {_paper_iso(k): float(v) for k, v in closed_m1.items()}
    if key not in closes:
        return record, 0  # no fallback to another minute or interpolation
    exit_price = closes[key]
    close_at = exit_open + TIMEFRAMES["1min"]
    overshoot = (close_at - target).total_seconds()
    if not (0 <= overshoot < 60):
        return record, 0
    entry = float(record["reference_previous_closed_m1_price"])
    settled = 0
    for state in pending:
        direction = state.get("direction")
        if direction not in ("CALL", "PUT"):
            continue
        state["proxy_outcome"] = _expiry_outcome(direction, entry, exit_price)
        state["outcome_status"] = "SETTLED_SERVER_RECEIPT_5MIN_CLOSED_M1_PROXY"
        settled += 1
    if settled:
        record["proxy_exit_m1_open_utc"] = key
        record["proxy_exit_m1_close_utc"] = _paper_iso(close_at)
        record["proxy_exit_close_price"] = exit_price
        record["proxy_expiry_overshoot_seconds"] = round(overshoot, 3)
        record["settled_recorded_at_utc"] = _paper_iso(_paper_now())
    return record, settled


def _v2428_forward_settle_pending(pair, closed_m1):
    """Settle prior real-time observations after a later authenticated scan."""
    import json
    if not closed_m1:
        return 0
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=8))
    updates = 0
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT id, last_candles_json FROM paper_scan_runs
            WHERE pair=? AND scanned_at_utc>=? AND last_candles_json LIKE ?
            ORDER BY scanned_at_utc DESC LIMIT 400
        """, (pair, cutoff, '%"_v2428_forward5"%')).fetchall()
        for row in rows:
            payload = _paper_parse_diagnostic_payload(row["last_candles_json"])
            record = payload.get(V2428_FORWARD_NAMESPACE)
            if not isinstance(record, dict) or record.get("schema") != V2428_FORWARD_SCHEMA:
                continue
            updated, count = _v2428_settle_record(record, closed_m1)
            if not count:
                continue
            payload[V2428_FORWARD_NAMESPACE] = updated
            _paper_exec(conn, "UPDATE paper_scan_runs SET last_candles_json=? WHERE id=?",
                        (json.dumps(make_json_safe(payload), ensure_ascii=False), row["id"]))
            updates += count
    return updates


def _v2428_outcome_stats(events):
    from collections import Counter
    c = Counter(x["outcome"] for x in events)
    wins, losses, draws = c["WIN"], c["LOSS"], c["DRAW"]
    count = wins + losses + draws
    net = round(0.8 * wins - losses, 4)
    return {
        "resolved": count, "wins": wins, "losses": losses, "draws": draws,
        "win_rate_excluding_draws_percent": round(100 * wins / (wins + losses), 2) if wins + losses else None,
        "model_net_stake_units_at_80pct_payout": net,
        "model_return_on_stakes_percent": round(100 * net / count, 2) if count else None,
        "low_sample_under_30": count < 30,
    }


def _v2428_forward_summary(rows, hours, truncated=False):
    from collections import Counter, defaultdict
    tallies, offsets = Counter(), []
    events = defaultdict(list)
    for row in rows:
        obs = _paper_parse_diagnostic_payload(row["last_candles_json"]).get(V2428_FORWARD_NAMESPACE)
        if not isinstance(obs, dict) or obs.get("schema") != V2428_FORWARD_SCHEMA:
            continue
        tallies["observations"] += 1
        if obs.get("status") == "REJECTED_SCAN":
            tallies["rejected_scans"] += 1
            continue
        if obs.get("status") != "OBSERVED":
            tallies["errors"] += 1
            continue
        fresh = bool(obs.get("fresh_at_final_paper_gate"))
        tallies["fresh" if fresh else "stale"] += 1
        for variant in ("baseline", "m5_m1_combo"):
            state = (obs.get("states") or {}).get(variant) or {}
            direction = state.get("direction", "UNKNOWN")
            tallies[f"{variant}:{direction}"] += int(fresh)
            if not fresh or direction not in ("CALL", "PUT"):
                continue
            tallies[f"{variant}_candidate_observations"] += 1
            if state.get("outcome_status") == "PENDING_SERVER_RECEIPT_5MIN_M1_PROXY":
                tallies[f"{variant}_pending"] += 1
            elif state.get("outcome_status") == "SETTLED_SERVER_RECEIPT_5MIN_CLOSED_M1_PROXY":
                tallies[f"{variant}_settled"] += 1
                offsets.append(obs.get("proxy_expiry_overshoot_seconds"))
                pip = _pip_size_for_pair(obs.get("pair") or row.get("pair", "EUR/USD"))
                previous_close = float(obs["reference_previous_closed_m1_price"])
                next_close = float(obs["proxy_exit_close_price"])
                adverse_sign = 1 if direction == "CALL" else -1
                events[variant].append({
                    "outcome_0_5_adverse": _expiry_outcome(direction, previous_close + adverse_sign * 0.5 * pip, next_close),
                    "outcome_1_0_adverse": _expiry_outcome(direction, previous_close + adverse_sign * pip, next_close),
                    "at": _paper_time(obs["signal_observed_by_paper_server_utc"]),
                    "pair": obs.get("pair") or row.get("pair", "UNKNOWN"),
                    "candle": obs.get("signal_candle_open_utc"),
                    "direction": direction,
                    "session": obs.get("session_at_paper_observation") or "unknown",
                    "outcome": state.get("proxy_outcome"),
                })
    result = {}
    for variant in ("baseline", "m5_m1_combo"):
        ordered = sorted(events[variant], key=lambda x: x["at"])
        # Dedupe repeated authenticated scans of the same M1 signal candle.
        seen, unique = set(), []
        for e in ordered:
            identity = (e["pair"], e["candle"], e["direction"])
            if identity not in seen:
                seen.add(identity)
                unique.append(e)
        cooled, last = [], None
        for e in unique:
            if last is None or (e["at"] - last).total_seconds() >= 300:
                cooled.append(e)
                last = e["at"]
        directions = {d: _v2428_outcome_stats([e for e in cooled if e["direction"] == d])
                      for d in ("CALL", "PUT")}
        by_session = {name: _v2428_outcome_stats([e for e in cooled if e["session"] == name])
                      for name in ("london_new_york_overlap", "london_only", "new_york_only",
                                   "asia_tokyo", "outside_named_sessions")}
        by_session_direction = {
            name: {direction: _v2428_outcome_stats(
                [e for e in cooled if e["session"] == name and e["direction"] == direction]
            ) for direction in ("CALL", "PUT")}
            for name in by_session
        }
        by_day = {
            day: _v2428_outcome_stats([e for e in cooled if e["at"].date().isoformat() == day])
            for day in sorted({e["at"].date().isoformat() for e in cooled})
        }
        result[variant] = {
            "fresh_raw_directions": {
                d: tallies[f"{variant}:{d}"] for d in ("WAIT", "CALL", "PUT", "UNAVAILABLE")
            },
            "candidate_observations": tallies[f"{variant}_candidate_observations"],
            "settled_observations": tallies[f"{variant}_settled"],
            "pending_observations": tallies[f"{variant}_pending"],
            "unique_settled_by_pair_candle_direction": len(unique),
            "five_minute_cooldown": _v2428_outcome_stats(cooled),
            "cooldown_adverse_entry_0_5_pips": _v2428_outcome_stats(
                [{**e, "outcome": e["outcome_0_5_adverse"]} for e in cooled]),
            "cooldown_adverse_entry_1_0_pips": _v2428_outcome_stats(
                [{**e, "outcome": e["outcome_1_0_adverse"]} for e in cooled]),
            "cooldown_by_direction": directions,
            "cooldown_by_session": by_session,
            "cooldown_by_session_and_direction": by_session_direction,
            "cooldown_by_utc_day": by_day,
        }
    return {
        "version": VERSION,
        "window_hours": int(hours), "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "observations_v2428": tallies["observations"],
        "fresh_observations": tallies["fresh"],
        "stale_observations": tallies["stale"],
        "rejected_scans": tallies["rejected_scans"],
        "observation_errors": tallies["errors"],
        "reference_expiry_minutes": 5,
        "variants": result,
        "modelled_entry_price": "LAST_FULLY_CLOSED_M1_PRECEDING_SERVER_DECISION",
        "proxy_exit_clock": "FIRST_CLOSED_M1_AT_OR_AFTER_SERVER_PAPER_RECEIPT_PLUS_5MIN",
        "proxy_expiry_overshoot_avg_seconds": (round(sum(float(x) for x in offsets if x is not None) /
                                                     len([x for x in offsets if x is not None]), 2)
                                               if any(x is not None for x in offsets) else None),
        "broker_price_known": False,
        "client_receipt_time_known": False,
        "provider_credits_for_report": 0,
        "actual_broker_entries": 0,
        "note": "Prospective reference-close price can be older than scan; close-at-or-after target may be up to 60s late. Results are NOT broker execution or validated profitability.",
    }


def _v2428_forward_query(hours=24):
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT pair, last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc >= ? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return _v2428_forward_summary([dict(row) for row in rows[:cap]], hours, truncated=len(rows) > cap)


def _v2428_coverage_summary(rows, hours, expected_interval_minutes=10, truncated=False):
    from collections import Counter
    buckets, status, source = Counter(), Counter(), Counter()
    durations_ms, known_ages = [], []
    stamps = []
    for row in rows:
        status[row["result_status"]] += 1
        obs = _paper_parse_diagnostic_payload(row["last_candles_json"]).get(V2428_FORWARD_NAMESPACE)
        if isinstance(obs, dict) and obs.get("scan_request_received_at_server_utc"):
            received = _paper_time(obs["scan_request_received_at_server_utc"])
            source["server_request_receipt"] += 1
            elapsed = obs.get("server_request_to_paper_observation_ms")
            if isinstance(elapsed, (int, float)):
                durations_ms.append(float(elapsed))
            age = obs.get("freshness_age_seconds")
            if isinstance(age, (int, float)):
                known_ages.append(float(age))
        else:
            received = _paper_time(row["scanned_at_utc"])
            source["legacy_completion_fallback"] += 1
        stamps.append(received)
        minute = received.hour * 60 + received.minute
        buckets[minute % expected_interval_minutes] += 1
    stamps.sort()
    gaps = [(right - left).total_seconds() / 60 for left, right in zip(stamps, stamps[1:])]
    return {
        "version": VERSION, "window_hours": int(hours),
        "scans_examined": len(rows), "truncated_to_safety_limit": bool(truncated),
        "expected_interval_minutes_for_grouping_only": int(expected_interval_minutes),
        "request_minute_modulo_interval": {str(i): buckets[i] for i in range(expected_interval_minutes)},
        "timestamp_sources": dict(source), "scan_status_counts": dict(status),
        "mean_server_request_to_paper_observation_ms": (round(sum(durations_ms)/len(durations_ms), 1) if durations_ms else None),
        "mean_observed_m1_age_seconds": (round(sum(known_ages)/len(known_ages), 2) if known_ages else None),
        "median_interval_between_observed_requests_minutes": (round(float(pd.Series(gaps).median()), 3) if gaps else None),
        "large_gaps_gt_1_5_expected_interval": sum(x > 1.5 * expected_interval_minutes for x in gaps),
        "verified_external_cron_trigger_times": None,
        "verified_missed_signals_between_scans": None,
        "multiple_external_schedules_detected": None,
        "additional_twelvedata_credits": 0,
        "note": "This is a distribution of authenticated SERVER HTTP receipt timestamps, not verified cron-job.org triggers. Legacy rows use completion time. Market closure/manual testing changes gaps. No missed-trade claims.",
    }


def _v2428_coverage_query(hours=24, expected_interval_minutes=10):
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT scanned_at_utc, result_status, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return _v2428_coverage_summary([dict(row) for row in rows[:cap]], hours,
                                   expected_interval_minutes, truncated=len(rows)>cap)


# ==================================================
# v2.4.29 — M1 paper-scan start synchronization, read-only audit
# ==================================================

def _v2429_m1_sync_summary(rows, hours, truncated=False):
    from collections import Counter
    count = Counter()
    observed_seconds, elapsed_ms, waited_ms, fresh_ages, stale_ages = [], [], [], [], []
    examples = []
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        pipeline = payload.get("_v2419_live_pipeline") or {}
        sync = pipeline.get("m1_scan_start_sync_v2429") if isinstance(pipeline, dict) else None
        if not isinstance(sync, dict):
            count["legacy_without_sync_audit"] += 1
            continue
        count["v2429_scans_with_sync_audit"] += 1
        state = str(sync.get("status") or "UNKNOWN")
        count[f"start_state:{state}"] += 1
        status = str(row.get("result_status") or "UNKNOWN")
        count[f"scan_status:{status}"] += 1
        count[f"start_state_and_status:{state}:{status}"] += 1
        if isinstance(sync.get("alignment_checked_second"), (int, float)):
            second = float(sync["alignment_checked_second"])
            observed_seconds.append(second)
            count["arrived_in_first_3_seconds"] += int(second < CANDLE_SAFETY_SECONDS)
            count["arrived_at_second_30_or_later"] += int(second >= 30)
        if isinstance(sync.get("actual_elapsed_ms"), (int, float)):
            elapsed_ms.append(float(sync["actual_elapsed_ms"]))
        if isinstance(sync.get("requested_wait_ms"), (int, float)):
            waited_ms.append(float(sync["requested_wait_ms"]))
        age = row.get("signal_age_seconds")
        if isinstance(age, (int, float)):
            if status == "STALE_SKIPPED":
                stale_ages.append(float(age))
            elif row.get("freshness_status") == "FRESH":
                fresh_ages.append(float(age))
        diag = (payload.get("1min") or {}).get("provider_diagnostics") or {}
        if isinstance(diag, dict) and diag.get("diagnosis"):
            count[f"provider:{diag['diagnosis']}"] += 1
        if len(examples) < 5:
            examples.append({
                "arrival_second": sync.get("alignment_checked_second"),
                "wait_ms": sync.get("requested_wait_ms"),
                "snapshot_second": sync.get("snapshot_ready_second"),
                "start_state": state,
                "scan_status": status,
                "signal_age_seconds": age,
            })
    avg = lambda v: round(sum(v) / len(v), 2) if v else None
    pref = lambda prefix: {k[len(prefix):]: v for k,v in sorted(count.items()) if k.startswith(prefix)}
    return {
        "version": VERSION,
        "window_hours": int(hours),
        "scans_examined": len(rows),
        "truncated_to_safety_limit": bool(truncated),
        "v2429_scans_with_sync_audit": count["v2429_scans_with_sync_audit"],
        "legacy_without_sync_audit": count["legacy_without_sync_audit"],
        "arrived_in_first_3_seconds": count["arrived_in_first_3_seconds"],
        "arrived_at_second_30_or_later": count["arrived_at_second_30_or_later"],
        "alignment_status_counts": pref("start_state:"),
        "scan_status_counts_new_only": pref("scan_status:"),
        "alignment_by_scan_status": pref("start_state_and_status:"),
        "m1_provider_diagnoses_new_only": pref("provider:"),
        "mean_wait_requested_ms": avg(waited_ms),
        "mean_alignment_elapsed_ms": avg(elapsed_ms),
        "mean_m1_age_fresh_seconds": avg(fresh_ages),
        "mean_m1_age_stale_seconds": avg(stale_ages),
        "recent_examples": examples,
        "additional_twelvedata_credits": 0,
        "note": (
            "Counts are authenticated paper scans with v2.4.29 start-audit metadata. "
            "Arrival seconds were measured by Render when the lock was acquired; "
            "not cron-job.org trigger time. Aligning the first 3 seconds is a hypothesis-driven "
            "fix, not proof that the provider will return a new closed bar. "
            "No candle safety relaxation, broker fills, or retroactive scan replay."
        ),
    }


def _v2429_m1_sync_query(hours=24):
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """
            SELECT result_status, freshness_status, signal_age_seconds,
                   last_candles_json FROM paper_scan_runs
            WHERE scanned_at_utc >= ? ORDER BY scanned_at_utc DESC LIMIT ?
        """, (cutoff, cap + 1)).fetchall()
    return _v2429_m1_sync_summary([dict(row) for row in rows[:cap]], hours,
                                   truncated=len(rows) > cap)


# ==================================================
# v2.4.30 — read-only HTTP receipt / alignment / M1 diagnostics
# ==================================================

def _v2430_timing_audit(received_utc, receipt_perf_ns, sync, lock,
                         m1_candle_open=None):
    """Versioned diagnostic only. No API/provider calls and no strategy changes."""
    now = pd.Timestamp.now(tz="UTC")
    received = pd.Timestamp(received_utc).tz_convert("UTC")
    sync_at = pd.Timestamp(sync["alignment_checked_at_utc"])
    # Expected 5-minute cron slots are supplied by the user's setup, NOT verified
    # cron send timestamps. Delay includes outside-application latency.
    slot = received.floor("5min")
    def milliseconds(a, b):
        if not a or not b:
            return None
        return round((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()*1000, 3)
    audit = {
        "schema": "request_timing_audit_v2430",
        "http_application_received_at_utc": received.isoformat(),
        "http_receipt_second": round(received.second + received.microsecond/1e6, 3),
        "expected_cron_slot_utc_inferred": slot.isoformat(),
        "seconds_after_inferred_5min_slot": round((received-slot).total_seconds(), 3),
        "cron_send_time_verified": False,
        "request_to_sync_ms": milliseconds(received, sync_at),
        "sync_to_lock_attempt_ms": milliseconds(sync.get("snapshot_ready_at_utc"),lock.get("lock_attempt_at_utc")),
        "lock_acquired": lock.get("lock_acquired"),
        "lock_wait_ms": lock.get("lock_wait_ms"),
        "lock_attempt_at_utc": lock.get("lock_attempt_at_utc"),
        "lock_acquired_at_utc": lock.get("lock_acquired_at_utc"),
        "provider_pipeline_started_at_utc": lock.get("provider_pipeline_started_at_utc"),
        "scan_call_finished_at_utc": lock.get("scan_call_finished_at_utc"),
        "provider_pipeline_wall_ms": milliseconds(lock.get("provider_pipeline_started_at_utc"), lock.get("scan_call_finished_at_utc")),
        "http_receipt_to_audit_ms": (round((_v2430_time.perf_counter_ns()-receipt_perf_ns)/1e6, 3)
                                      if receipt_perf_ns is not None else None),
        "last_closed_m1_open_utc": m1_candle_open,
        "no_additional_provider_calls": True,
        "paper_only": True,
    }
    return audit


def _v2430_timing_summary(rows, hours, truncated=False):
    from collections import Counter
    c = Counter()
    examples=[]
    receipt_delays=[]
    lock_waits=[]
    provider_ms=[]
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        pipe = payload.get("_v2419_live_pipeline") or {}
        a = pipe.get("request_timing_audit_v2430") if isinstance(pipe,dict) else None
        if not isinstance(a,dict):
            c["older_without_v2430_audit"] += 1
            continue
        c["audited"] += 1
        status = str(row.get("result_status") or "UNKNOWN")
        c["status:"+status] += 1
        value=a.get("seconds_after_inferred_5min_slot")
        if isinstance(value,(float,int)):
            receipt_delays.append(float(value))
            if value <= 3: c["within_first_3_seconds"] += 1
            if value >= 30: c["at_second_30_or_later"] += 1
        if isinstance(a.get("lock_wait_ms"),(float,int)):
            lock_waits.append(float(a["lock_wait_ms"]))
        if isinstance(a.get("provider_pipeline_wall_ms"),(float,int)):
            provider_ms.append(float(a["provider_pipeline_wall_ms"]))
        diag = (payload.get("1min") or {}).get("provider_diagnostics") or {}
        if isinstance(diag,dict) and diag.get("diagnosis"):
            c["provider:"+str(diag["diagnosis"])] += 1
        if len(examples)<8:
            examples.append({"receipt_utc":a.get("http_application_received_at_utc"),
              "inferred_slot_utc":a.get("expected_cron_slot_utc_inferred"),
              "slot_offset_seconds":value,"request_to_sync_ms":a.get("request_to_sync_ms"),
              "lock_wait_ms":a.get("lock_wait_ms"),"provider_pipeline_ms":a.get("provider_pipeline_wall_ms"),
              "m1_candle_open_utc":a.get("last_closed_m1_open_utc"),
              "provider_diagnosis":diag.get("diagnosis") if isinstance(diag,dict) else None,
              "scan_status":status})
    mean=lambda x:round(sum(x)/len(x),3) if x else None
    return {"version":VERSION,"window_hours":hours,"scans_examined":len(rows),
      "v2430_audited_scans":c["audited"],"older_without_v2430_audit":c["older_without_v2430_audit"],
      "http_received_within_first_3_seconds":c["within_first_3_seconds"],
      "http_received_after_second_30":c["at_second_30_or_later"],
      "mean_seconds_after_inferred_5min_slot":mean(receipt_delays),
      "mean_lock_wait_ms":mean(lock_waits),"mean_provider_pipeline_ms":mean(provider_ms),
      "scan_status_counts":{k[7:]:v for k,v in c.items() if k.startswith("status:")},
      "provider_diagnoses":{k[9:]:v for k,v in c.items() if k.startswith("provider:")},
      "recent_examples":examples,"truncated_to_safety_limit":bool(truncated),
      "additional_twelvedata_credits":0,
      "warning":"Scheduled slot is inferred from user-configured 5-minute schedule. Cron send and pre-ASGI Render/network delays are NOT independently measured. HTTP receipt is FastAPI middleware time. Nonblocking lock does not queue."}


# ==================================================
# v2.4.31 — paper-only source timestamps and per-timeframe latency
# ==================================================

def _v2431_source_summary(rows, hours, truncated=False):
    from collections import Counter
    c = Counter()
    per_tf_ms = {tf: [] for tf in ANALYSIS_TIMEFRAMES}
    m1_gap_counts = []
    hour_counts = {}
    examples = []
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        pipe = payload.get("_v2419_live_pipeline") or {}
        a = pipe.get("market_data_fetch_audit_v2431") if isinstance(pipe, dict) else None
        if not isinstance(a, dict):
            c["older_without_v2431_audit"] += 1
            continue
        c["v2431_audited_scans"] += 1
        status = str(row.get("result_status") or "UNKNOWN")
        c["scan:" + status] += 1
        fetches = a.get("fetches") if isinstance(a.get("fetches"), list) else []
        receipt = (pipe.get("request_timing_audit_v2430") or {}).get("http_application_received_at_utc")
        receipt_ts = None
        if receipt:
            try:
                receipt_ts = pd.Timestamp(receipt).tz_convert("UTC")
            except (ValueError, TypeError):
                pass
        # >=60s from previous 5-minute boundary flags an off-slot request,
        # but does not prove source or whether manual invocation occurred.
        slot_offset = ((pipe.get("request_timing_audit_v2430") or {})
                       .get("seconds_after_inferred_5min_slot"))
        if isinstance(slot_offset, (float, int)):
            c["observed_within_first_60s_of_slot" if slot_offset < 60
              else "observed_outside_first_60s_of_slot"] += 1
        hour = f"{receipt_ts.hour:02d}:00" if receipt_ts is not None else "UNKNOWN"
        h = hour_counts.setdefault(hour, {"audited_scans": 0, "stale_skipped": 0,
                                      "expected_m1_missing": 0})
        h["audited_scans"] += 1
        if status == "STALE_SKIPPED":
            h["stale_skipped"] += 1
        m1 = None
        for f in fetches:
            if not isinstance(f, dict):
                continue
            tf = f.get("interval")
            duration = f.get("provider_wall_ms")
            if tf in per_tf_ms and isinstance(duration, (int, float)):
                per_tf_ms[tf].append(float(duration))
            if tf == "1min":
                m1 = f
                c["m1_diagnosis:" + str(f.get("diagnosis") or "UNKNOWN")] += 1
                if f.get("diagnosis") == "PROVIDER_HAS_NOT_RETURNED_EXPECTED_BAR":
                    h["expected_m1_missing"] += 1
                if isinstance(f.get("recent_30_gap_count"), int):
                    m1_gap_counts.append(f["recent_30_gap_count"])
        if len(examples) < 12:
            examples.append({
                "http_receipt_utc": receipt, "slot_offset_seconds": slot_offset,
                "scan_status": status, "m1_attempts": sum(1 for f in fetches if isinstance(f, dict) and f.get("interval") == "1min"),
                "m1_latest_raw_open_utc": m1.get("raw_latest_open_utc") if m1 else None,
                "m1_expected_closed_open_utc": m1.get("expected_closed_open_utc") if m1 else None,
                "m1_provider_diagnosis": m1.get("diagnosis") if m1 else None,
                "m1_recent_spacing_gaps": m1.get("recent_30_spacing_gaps") if m1 else [],
                "per_timeframe_fetch_ms": {tf: [f.get("provider_wall_ms") for f in fetches
                    if isinstance(f, dict) and f.get("interval") == tf] for tf in ANALYSIS_TIMEFRAMES},
            })
    avg = lambda values: round(sum(values)/len(values), 3) if values else None
    return {
        "version": VERSION, "window_hours": hours, "scans_examined": len(rows),
        "v2431_audited_scans": c["v2431_audited_scans"],
        "older_without_v2431_audit": c["older_without_v2431_audit"],
        "observed_within_first_60s_of_slot": c["observed_within_first_60s_of_slot"],
        "observed_outside_first_60s_of_slot": c["observed_outside_first_60s_of_slot"],
        "scan_status_counts": {k[5:]: v for k,v in c.items() if k.startswith("scan:")},
        "m1_fetch_diagnoses_by_attempt": {k[13:]:v for k,v in c.items() if k.startswith("m1_diagnosis:")},
        "per_timeframe_provider_wall_ms": {tf: {"observations":len(values),
            "mean_ms":avg(values), "max_ms":round(max(values),3) if values else None}
            for tf,values in per_tf_ms.items()},
        "mean_observed_m1_recent_30_gap_count": avg(m1_gap_counts),
        "by_receipt_utc_hour": hour_counts,
        "recent_examples": examples, "truncated_to_safety_limit": bool(truncated),
        "additional_twelvedata_credits":0,
        "warnings": ["Times and gaps are those observed in existing provider responses, not independent proof of source outage.",
            "Provider latency includes TDClient serialization/as_pandas; does not isolate TwelveData network time.",
            "Multiple M1 attempts in a scan are counted separately; no new attempts added by this version.",
            "Schedule slot classification is inferred, not verified cron-send telemetry.",
            "History predating v2.4.31 has no source fetch audit."],
    }


# ==================================================
# v2.4.32 — SECOND-GATE FRESHNESS CAUSE AUDIT, paper-only
# ==================================================

def _v2432_stale_cause(received_utc, timing, age_at_paper_gate,
                       paper_observed_utc, result_status):
    """Explain existing freshness decisions; does not change either gate.

    Existing gate uses age_at_paper_gate, captured before optional shadow work.
    A later diagnostic clock is never used to reject a signal retroactively.
    """
    pipe = timing.get("live_pipeline") or {}
    source_audit = pipe.get("market_data_fetch_audit_v2431") or {}
    fetches = source_audit.get("fetches") or []
    m1 = [x for x in fetches if isinstance(x, dict) and x.get("interval") == "1min"]
    latest = m1[-1] if m1 else {}
    provider_diag = str(latest.get("diagnosis") or "UNKNOWN")
    # NOTE: timing.signal_age_seconds gets overwritten by the PAPER gate;
    # callers must pass a snapshot of the pre-paper freshness values.
    first = timing.get("_v2432_first_gate_snapshot") or {}
    first_status = str(first.get("status") or "UNKNOWN")
    first_age = first.get("age_seconds")
    age = float(age_at_paper_gate)
    second_gate = ("PAPER_NOT_CLOSED" if age < 0 else
                   "PAPER_AGE_OVER_30" if age > PAPER_MAX_SIGNAL_AGE_SECONDS else
                   "PAPER_AGE_WITHIN_LIMIT")
    if result_status == "STALE_SKIPPED":
        if second_gate != "PAPER_AGE_WITHIN_LIMIT":
            cause = second_gate
        elif first_status != "FRESH":
            cause = "ANALYSIS_GATE_" + first_status
        else:
            cause = "UNCLASSIFIED_STALE_GUARD"
    else:
        cause = "NOT_STALE_SKIPPED"
    try:
        receipt = pd.Timestamp(received_utc).tz_convert("UTC")
        available = pd.Timestamp(timing.get("signal_available_at_utc")).tz_convert("UTC")
        age_receipt = round(float((receipt-available).total_seconds()), 3)
    except (ValueError, TypeError, AttributeError):
        age_receipt = None
    try:
        last_gate = pd.Timestamp(paper_observed_utc).tz_convert("UTC")
        elapsed_from_receipt = round(float((last_gate - pd.Timestamp(received_utc).tz_convert("UTC")).total_seconds()), 3)
    except (ValueError, TypeError, AttributeError):
        elapsed_from_receipt = None
    return {
        "schema": "stale_cause_audit_v2432", "result_status": result_status,
        "primary_cause": cause, "analysis_gate_status": first_status,
        "analysis_gate_age_seconds": first_age,
        "paper_gate_check": second_gate,
        "paper_gate_age_seconds": round(age, 3),
        "paper_gate_observed_at_utc": str(paper_observed_utc),
        "signal_age_at_http_receipt_seconds": age_receipt,
        "receipt_to_paper_gate_seconds": elapsed_from_receipt,
        "provider_last_attempt_diagnosis": provider_diag,
        "provider_expected_m1_missing": provider_diag == "PROVIDER_HAS_NOT_RETURNED_EXPECTED_BAR",
        "provider_expected_m1_available": provider_diag == "EXPECTED_CLOSED_BAR_AVAILABLE",
        "m1_attempts": len(m1), "max_allowed_age_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "provider_is_context_not_always_direct_rejection_cause": True,
        "no_extra_twelvedata_calls": True,
        "does_not_change_original_freshness_gate": True,
    }


def _v2432_stale_causes_summary(rows, hours, truncated=False):
    from collections import Counter
    c = Counter()
    examples = []
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        pipe = payload.get("_v2419_live_pipeline") or {}
        audit = pipe.get("stale_cause_audit_v2432") if isinstance(pipe, dict) else None
        if not isinstance(audit, dict):
            c["older_without_v2432_audit"] += 1
            continue
        c["v2432_audited_scans"] += 1
        status = str(row.get("result_status") or "UNKNOWN")
        c["status:" + status] += 1
        slot_offset = (pipe.get("request_timing_audit_v2430") or {}).get("seconds_after_inferred_5min_slot")
        if isinstance(slot_offset, (int, float)):
            bucket = ("00_to_30_seconds" if slot_offset <= 30 else
                      "30_to_60_seconds" if slot_offset < 60 else "off_slot_60_to_300_seconds")
        else:
            bucket = "unknown_slot_offset"
        c["slot:" + bucket] += 1
        primary = str(audit.get("primary_cause") or "UNKNOWN")
        if status == "STALE_SKIPPED":
            c["cause:" + primary] += 1
            c["provider:" + str(audit.get("provider_last_attempt_diagnosis") or "UNKNOWN")] += 1
            if audit.get("provider_expected_m1_available"):
                c["stale_despite_expected_m1_available"] += 1
            if audit.get("provider_expected_m1_missing"):
                c["stale_with_expected_m1_missing"] += 1
        if len(examples) < 15:
            examples.append({
                "receipt_utc": (pipe.get("request_timing_audit_v2430") or {}).get("http_application_received_at_utc"),
                "slot_offset_seconds": slot_offset,
                "scan_status": status, "primary_cause": primary,
                "age_at_http_receipt_seconds": audit.get("signal_age_at_http_receipt_seconds"),
                "age_at_analysis_gate_seconds": audit.get("analysis_gate_age_seconds"),
                "age_at_paper_gate_seconds": audit.get("paper_gate_age_seconds"),
                "paper_gate_check": audit.get("paper_gate_check"),
                "provider_last_attempt_diagnosis": audit.get("provider_last_attempt_diagnosis"),
                "receipt_to_paper_gate_seconds": audit.get("receipt_to_paper_gate_seconds"),
            })
    return {
        "version": VERSION, "window_hours": hours, "scans_examined": len(rows),
        "v2432_audited_scans": c["v2432_audited_scans"],
        "older_without_v2432_audit": c["older_without_v2432_audit"],
        "scan_status_counts": {k[7:]:v for k,v in c.items() if k.startswith("status:")},
        "receipt_slot_buckets": {k[5:]:v for k,v in c.items() if k.startswith("slot:")},
        "stale_primary_causes": {k[6:]:v for k,v in c.items() if k.startswith("cause:")},
        "provider_diagnoses_for_stale_scans": {k[9:]:v for k,v in c.items() if k.startswith("provider:")},
        "stale_despite_expected_m1_available": c["stale_despite_expected_m1_available"],
        "stale_with_expected_m1_missing": c["stale_with_expected_m1_missing"],
        "recent_examples": examples,
        "truncated_to_safety_limit": bool(truncated),
        "additional_twelvedata_credits": 0,
        "notes": [
            "Paper decision uses original second-gate clock, not diagnostic clock.",
            "Primary cause names the existing guard; provider diagnosis is correlated context.",
            "Age at HTTP receipt is inferred against the selected candle close and is not a tradable quote.",
            "No broker execution or retroactive signals; older scans have no v2.4.32 audit.",
        ],
    }


@app.get("/api/paper/stale-causes", dependencies=[Depends(_paper_auth)])
def paper_stale_causes(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only breakdown of actual post-scan freshness guard decisions."""
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """SELECT result_status, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?""", (cutoff, cap + 1)).fetchall()
    return make_json_safe({"version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2432_stale_causes_summary([dict(r) for r in rows[:cap]], hours, len(rows) > cap),
        "twelvedata_budget": _td_quota_snapshot()})


@app.get("/api/paper/source-audit", dependencies=[Depends(_paper_auth)])
def paper_source_audit(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only, historical source timestamps and latency; zero provider calls."""
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """SELECT result_status, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?""", (cutoff, cap + 1)).fetchall()
    return make_json_safe({"version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2431_source_summary([dict(row) for row in rows[:cap]],hours,len(rows)>cap),
        "twelvedata_budget": _td_quota_snapshot()})


@app.get("/api/paper/request-timing", dependencies=[Depends(_paper_auth)])
def paper_request_timing(hours: int = Query(default=24, ge=1, le=168)):
    """Read only persisted 2.4.30 timing metadata; no Twelve Data access."""
    _paper_initialize()
    cap=5000
    cutoff=_paper_iso(_paper_now()-pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows=_paper_exec(conn,"""SELECT result_status,last_candles_json
                FROM paper_scan_runs WHERE scanned_at_utc >= ?
                ORDER BY scanned_at_utc DESC LIMIT ?""",(cutoff,cap+1)).fetchall()
    return make_json_safe({"version":VERSION,"mode":"RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics":_v2430_timing_summary([dict(r) for r in rows[:cap]],hours,len(rows)>cap),
        "twelvedata_budget":_td_quota_snapshot()})


@app.get("/api/paper/m1-sync", dependencies=[Depends(_paper_auth)])
def paper_m1_sync(hours: int = Query(default=24, ge=1, le=168)):
    """New paper-scanning alignment versus candle freshness; no source calls."""
    return make_json_safe({
        "version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2429_m1_sync_query(hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/forward5", dependencies=[Depends(_paper_auth)])
def paper_forward_five(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only, server-observed forward 5min proxy. No provider calls."""
    return make_json_safe({
        "version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2428_forward_query(hours),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/coverage", dependencies=[Depends(_paper_auth)])
def paper_coverage(hours: int = Query(default=24, ge=1, le=168),
                   expected_interval_minutes: int = Query(default=10, ge=1, le=60)):
    """Observed scan receipts, not authoritative external cron logs."""
    return make_json_safe({
        "version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2428_coverage_query(hours, expected_interval_minutes),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.get("/api/paper/health", dependencies=[Depends(_paper_auth)])
def paper_health():
    _paper_initialize()
    with _paper_db() as conn:
        count = _paper_exec(conn, "SELECT COUNT(*) AS n FROM paper_trades").fetchone()["n"]
    return {"status": "READY", "version": VERSION, "storage": PAPER_DB_TYPE,
            "stored_trades": int(count), "automation": "EXTERNAL_SCHEDULER_REQUIRED",
            "mode": "DEMO_ONLY", "scan_monitoring": True}


# ==================================================
# v2.4.33 — avoid credits for paper requests already beyond the deadline
# ==================================================

def _v2433_preflight(received_utc):
    """No-lookahead necessary condition for a <=30s-old CLOSED M1.

    The most recently closed M1 ends on the current minute boundary.
    When the received request is >=30 seconds into that minute, any
    already-closed candle will be at least that old at the decision gate.
    No provider data is inspected and no future candle can be used.
    """
    received = pd.Timestamp(received_utc)
    if received.tzinfo is None:
        received = received.tz_localize("UTC")
    else:
        received = received.tz_convert("UTC")
    second = (received - received.floor("min")).total_seconds()
    late = second >= PAPER_MAX_SIGNAL_AGE_SECONDS
    return {
        "schema": "paper_preflight_v2433",
        "request_received_utc": received.isoformat(),
        "seconds_after_minute_boundary": round(second, 3),
        "max_age_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        "impossible_fresh_m1_at_receipt": bool(late),
        "enabled": bool(PAPER_LATE_REQUEST_SKIP_ENABLED),
        "decision": "SKIP_NO_PROVIDER_CALLS" if late and PAPER_LATE_REQUEST_SKIP_ENABLED else "PROCEED",
        "no_extra_twelvedata_credits": True,
    }


def _v2433_deadline_summary(rows, hours, truncated=False):
    from collections import Counter
    c = Counter()
    examples = []
    for row in rows:
        payload = _paper_parse_diagnostic_payload(row.get("last_candles_json"))
        pipeline = payload.get("_v2419_live_pipeline") or {}
        audit = pipeline.get("paper_preflight_v2433") if isinstance(pipeline, dict) else None
        if not isinstance(audit, dict):
            c["legacy"] += 1
            continue
        c["audited"] += 1
        c[str(audit.get("decision") or "UNKNOWN")] += 1
        c["status:" + str(row.get("result_status") or "UNKNOWN")] += 1
        if len(examples) < 12:
            examples.append({
                "receipt_utc": audit.get("request_received_utc"),
                "second": audit.get("seconds_after_minute_boundary"),
                "preflight_decision": audit.get("decision"),
                "scan_status": row.get("result_status"),
            })
    return {
        "version": VERSION,
        "window_hours": hours,
        "scans_examined": len(rows),
        "v2433_audited_scans": c["audited"],
        "older_without_v2433_audit": c["legacy"],
        "skipped_before_provider_calls": c["SKIP_NO_PROVIDER_CALLS"],
        "proceeded_to_existing_pipeline": c["PROCEED"],
        "scan_status_counts": {k[7:]: v for k, v in c.items() if k.startswith("status:")},
        "recent_examples": examples,
        "truncated_to_safety_limit": bool(truncated),
        "added_twelvedata_calls": 0,
        "note": "Only paper scans are affected. A preflight skip does not fetch candles or infer broker fills. It saves API credits but cannot fix cron delivery or provider data freshness.",
    }


@app.get("/api/paper/deadline-audit", dependencies=[Depends(_paper_auth)])
def paper_deadline_audit(hours: int = Query(default=24, ge=1, le=168)):
    """Read-only report of v2.4.33 safe preflight decisions."""
    _paper_initialize()
    cap = 5000
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        rows = _paper_exec(conn, """SELECT result_status, last_candles_json
            FROM paper_scan_runs WHERE scanned_at_utc >= ?
            ORDER BY scanned_at_utc DESC LIMIT ?""", (cutoff, cap + 1)).fetchall()
    return make_json_safe({
        "version": VERSION, "mode": "RESEARCH_SHADOW_ONLY_NO_EXECUTION",
        "statistics": _v2433_deadline_summary([dict(r) for r in rows[:cap]], hours, len(rows) > cap),
        "twelvedata_budget": _td_quota_snapshot(),
    })


@app.post("/api/paper/scan", dependencies=[Depends(_paper_auth)])
def paper_scan(req: PaperScanRequest, request: Request):
    """DEMO observation only. Persist both fresh WAIT and stale scan diagnostics."""
    v2428_scan_received_at_utc = _paper_now()
    v2430_receipt_utc = getattr(request.state, "v2430_received_utc", v2428_scan_received_at_utc)
    v2430_receipt_perf_ns = getattr(request.state, "v2430_received_perf_ns", None)
    v2430_lock_audit = {}
    _paper_initialize()
    pair = req.pair.strip().upper()
    timeframe = req.timeframe.strip()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if timeframe not in ("1min", "5min"):
        raise HTTPException(status_code=400, detail="Paper test supports 1min and 5min expiry")

    # The request was authenticated, and its immutable ingress timestamp was
    # captured by FastAPI middleware before this handler began. At second >=30
    # no already closed M1 can meet the existing <=30 second paper deadline.
    v2433_preflight = _v2433_preflight(v2430_receipt_utc)
    if v2433_preflight["decision"] == "SKIP_NO_PROVIDER_CALLS":
        v2433_audit_pipeline = {
            "paper_preflight_v2433": v2433_preflight,
            "m1_scan_start_sync_v2429": {"status": "SKIPPED_BEFORE_SYNC"},
        }
        return _paper_record_scan_result(pair, timeframe, {
            "status": "STALE_SKIPPED", "stored": False, "pair": pair,
            "reason": "HTTP request arrived after M1 30-second paper freshness deadline",
            "strategy_version": VERSION,
            "preflight_decision": "SKIP_NO_PROVIDER_CALLS",
        }, reason="PAPER_PREFLIGHT_DEADLINE_EXPIRED", timing={
            "status": "STALE", "reason": "PAPER_PREFLIGHT_DEADLINE_EXPIRED",
            "live_pipeline": v2433_audit_pipeline,
        })

    # v2.4.29: a bounded wait BEFORE the unchanged live scan fixes the
    # initial shared no-look-ahead snapshot timestamp. Paper endpoint only.
    start_sync_audit = _v2429_m1_boundary_sync()
    try:
        signal_data = _execute_live_scan(
            SignalRequest(pair=pair, timeframe=timeframe), shadow_capture=True,
            audit=v2430_lock_audit,
        )
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        code = detail.get("code")
        if exc.status_code == 429 and code in ("API_RATE_LIMITED", "SCAN_BUSY"):
            status = "SCAN_BUSY" if code == "SCAN_BUSY" else "API_RATE_LIMITED"
            reason = str(detail.get("reason") or detail.get("message") or status)
            m1_diagnostics = detail.get("m1_diagnostics") or {}
            rejected_snapshot = _td_quota_snapshot()
            rejected_timing = {
                "live_pipeline": {"m1_scan_start_sync_v2429": start_sync_audit,
                                  "paper_preflight_v2433": v2433_preflight,
                                  "request_timing_audit_v2430": _v2430_timing_audit(
                                      v2430_receipt_utc, v2430_receipt_perf_ns,
                                      start_sync_audit, v2430_lock_audit)},
                "market_data_fetch_audit_v2431": {"schema": "market_data_fetch_audit_v2431",
                    "fetches": v2430_lock_audit.get("market_data_fetches_v2431", []),
                    "partial_or_rejected": True, "additional_twelvedata_credits": 0},
                "forward5_observation": _v2428_rejected_scan(v2428_scan_received_at_utc, status),
                "candles": {"1min": m1_diagnostics} if m1_diagnostics else {},
                "rate_limit_audit": {
                    "reason_code": (str(detail.get("reason") or "SCAN_BUSY")
                                    if status == "SCAN_BUSY"
                                    else str(detail.get("reason") or "UNKNOWN")),
                    "retry_after_seconds": detail.get("retry_after_seconds"),
                    "local_minute_used": rejected_snapshot["local_minute_used"],
                    "local_day_used": rejected_snapshot["local_day_used"],
                    "local_minute_budget": rejected_snapshot["local_minute_budget"],
                    "local_day_limit": rejected_snapshot["provider_plan_daily_limit"],
                    "provider_429_detected": str(detail.get("reason") or "").startswith("UPSTREAM_"),
                },
            }
            return _paper_record_scan_result(pair, timeframe, {
                "status": status,
                "stored": False,
                "pair": pair,
                "reason": reason,
                "strategy_version": VERSION,
                "retry_after_seconds": detail.get("retry_after_seconds"),
                "twelvedata_budget": _td_quota_snapshot(),
            }, reason=reason, timing=rejected_timing)
        raise
    # These private fields do not exist in the public /api/signal response.
    shadow_observation = signal_data.pop("_paper_shadow_observation", None)
    combo_shadow_observation = signal_data.pop("_paper_combo_shadow_observation", None)
    shadow_closed_m1 = signal_data.pop("_paper_shadow_closed_m1", None)
    timing = dict(signal_data["freshness"])
    v2432_initial_freshness = {
        "status": timing.get("status"),
        "age_seconds": timing.get("signal_age_seconds"),
        "observed_at_utc": timing.get("observed_at_utc"),
    }
    # Capture raw decision even if paper execution later marks M1 stale.
    # Never count stale snapshots as actionable signals in summary.
    timing["decision_audit"] = _live_decision_audit(signal_data)
    timing["live_pipeline"] = dict(signal_data.get("live_pipeline") or {})
    timing["live_pipeline"]["m1_scan_start_sync_v2429"] = start_sync_audit
    timing["live_pipeline"]["paper_preflight_v2433"] = v2433_preflight
    timing["live_pipeline"]["request_timing_audit_v2430"] = _v2430_timing_audit(
        v2430_receipt_utc, v2430_receipt_perf_ns,
        start_sync_audit, v2430_lock_audit, m1_candle_open=signal_data.get("candle_time"),
    )
    timing["live_pipeline"]["market_data_fetch_audit_v2431"] = {
        "schema": "market_data_fetch_audit_v2431",
        "fetches": v2430_lock_audit.get("market_data_fetches_v2431", []),
        "paper_only": True,
        "additional_twelvedata_credits": 0,
    }
    candle_open = _paper_time(signal_data["candle_time"])
    available_at = candle_open + TIMEFRAMES["1min"]
    observed_at = _paper_now()  # repeat the safety check after get_signal returns
    age_seconds = float((observed_at - available_at).total_seconds())
    timing["signal_age_seconds"] = round(age_seconds, 3)
    timing["observed_at_utc"] = _paper_iso(observed_at)
    # Shadow settlement reads only candles from the already-completed scan.
    # Failure of optional shadow analytics must never block baseline paper scans.
    # Defer optional settlement until AFTER the baseline scan receipt commits.
    # This prevents secondary DB processing from delaying a valid paper signal.
    timing["shadow_closed_m1"] = shadow_closed_m1
    timing["shadow_observation"] = _shadow_finalize_observation(
        shadow_observation, timing, timeframe,
    )
    timing["combo_shadow_observation"] = _shadow_combo_finalize(
        combo_shadow_observation, timing, timeframe,
    )
    try:
        timing["expiry5_shadow_observation"] = _shadow_expiry5_observation(
            combo_shadow_observation, timing)
    except Exception:
        logger.exception("Optional five-minute reference observation failed")
        timing["expiry5_shadow_observation"] = {
            "schema": V2425_EXPIRY5_SCHEMA,
            "status": "SHADOW_ERROR", "no_actual_entry_or_broker_execution": True,
        }

    # Optional new research observation. Never promotes a WAIT/stale result.
    # Capture after the SECOND (paper) freshness gate, not the first analysis.
    v2428_is_fresh = bool(
        0 <= age_seconds <= PAPER_MAX_SIGNAL_AGE_SECONDS
        and timing["status"] == "FRESH"
    )
    try:
        timing["forward5_observation"] = _v2428_forward_observation(
            v2428_scan_received_at_utc, signal_data,
            combo_shadow_observation, timing,
            fresh=v2428_is_fresh,
        )
    except Exception:
        logger.exception("Optional v2.4.28 forward observation failed")
        timing["forward5_observation"] = {
            "schema": V2428_FORWARD_SCHEMA, "status": "SHADOW_ERROR",
            "no_broker_price_or_execution": True,
        }

    # v2.4.32 diagnostic only: classify the EXACT original second-gate result.
    # Do not move the gate clock or change the guard predicate below.
    v2432_stale = bool(age_seconds < 0 or age_seconds > PAPER_MAX_SIGNAL_AGE_SECONDS
                       or timing["status"] != "FRESH")
    v2432_status = "STALE_SKIPPED" if v2432_stale else (
        "WAIT" if signal_data["signal"] not in ("CALL", "PUT") else "SIGNAL_OBSERVED")
    v2432_audit_input = dict(timing)
    v2432_audit_input["_v2432_first_gate_snapshot"] = v2432_initial_freshness
    timing["live_pipeline"]["stale_cause_audit_v2432"] = _v2432_stale_cause(
        v2430_receipt_utc, v2432_audit_input, age_seconds,
        timing["observed_at_utc"], v2432_status,
    )

    # This also applies to WAIT scans; otherwise the monitor hides stale data.
    if age_seconds < 0 or age_seconds > PAPER_MAX_SIGNAL_AGE_SECONDS or timing["status"] != "FRESH":
        timing["status"] = "STALE" if age_seconds >= 0 else "NOT_CLOSED"
        timing["reason"] = (
            f"M1 candle age {age_seconds:.1f}s (limit {PAPER_MAX_SIGNAL_AGE_SECONDS}s)"
            if age_seconds >= 0 else "M1 candle not closed at observation time"
        )
        return _paper_record_scan_result(pair, timeframe, {
            "status": "STALE_SKIPPED", "stored": False, "pair": pair,
            "reason": timing["reason"],
            "candle_time": signal_data["candle_time"],
            "raw_signal": signal_data["raw_signal_before_freshness_gate"],
            "strategy_version": VERSION,
        }, candle_time=signal_data["candle_time"], reason=timing["reason"], timing=timing)

    side = signal_data["signal"]
    if side not in ("CALL", "PUT"):
        return _paper_record_scan_result(pair, timeframe, {
            "status": "WAIT", "stored": False, "pair": pair,
            "reason": signal_data["reason"],
            "candle_time": signal_data["candle_time"],
            "strategy_version": VERSION,
        }, candle_time=signal_data["candle_time"], reason=signal_data["reason"], timing=timing)

    # Store only the observed SIGNAL; never infer a fill from the old candle close.
    # A real DEMO entry/exit must be recorded via the manual paper-trade APIs.
    score = signal_data.get("score") or {}
    trade_id = str(uuid.uuid4())
    with _paper_db() as conn:
        _paper_exec(conn, """
            INSERT INTO paper_trades (
                id,pair,side,expiry_timeframe,signal_candle_open_utc,
                signal_available_at_utc,observed_at_utc,signal_age_seconds,
                signal_close,signal_reason,score_call,score_put,
                strategy_version,analysis_json,status,updated_at_utc
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT (pair, side, expiry_timeframe, signal_candle_open_utc) DO NOTHING
        """, (
            trade_id, pair, side, timeframe, _paper_iso(candle_open),
            _paper_iso(available_at), _paper_iso(observed_at), round(age_seconds, 3),
            float(signal_data["price"]), str(signal_data["reason"]),
            int(score.get("CALL", 0)), int(score.get("PUT", 0)),
            VERSION, __import__("json").dumps(make_json_safe(signal_data.get("analysis", {})), ensure_ascii=False),
            "SIGNAL", _paper_iso(observed_at),
        ))
        row = _paper_exec(conn, """
            SELECT * FROM paper_trades WHERE pair=? AND side=? AND expiry_timeframe=? AND signal_candle_open_utc=?
        """, (pair, side, timeframe, _paper_iso(candle_open))).fetchone()
        result = _paper_public_trade(_paper_dict(row))
    return _paper_record_scan_result(pair, timeframe, {
        "status": "CAPTURED" if result["id"] == trade_id else "ALREADY_CAPTURED",
        "stored": True, "trade": result,
        "note": "Signal observation only. DEMO fill and exit must be recorded separately; no broker execution.",
    }, candle_time=signal_data["candle_time"], reason=signal_data["reason"], timing=timing)


@app.post("/api/paper/trades/{trade_id}/entry", dependencies=[Depends(_paper_auth)])
def paper_record_entry(trade_id: str, req: PaperEntryRequest):
    """Attach actual observed broker DEMO entry (never reconstruct from M1 OHLC)."""
    _paper_initialize()
    entry_at = _paper_time(_paper_iso(req.entry_at_utc))
    now = _paper_now()
    if entry_at > now + pd.Timedelta(seconds=10):
        raise HTTPException(status_code=422, detail="Entry timestamp cannot be in the future")
    with _paper_db() as conn:
        trade = _paper_fetch(conn, trade_id)
        if trade is None:
            raise HTTPException(status_code=404, detail="Paper signal not found")
        if trade["status"] != "SIGNAL":
            raise HTTPException(status_code=409, detail="Entry already recorded or signal voided")
        available_at = _paper_time(trade["signal_available_at_utc"])
        observed_at = _paper_time(trade["observed_at_utc"])
        if entry_at < available_at or entry_at < observed_at:
            raise HTTPException(status_code=422, detail="Entry must be at/after live signal observation")
        expiry_at = (
            _paper_time(_paper_iso(req.expiry_at_utc))
            if req.expiry_at_utc is not None
            else entry_at + TIMEFRAMES[trade["expiry_timeframe"]]
        )
        if expiry_at <= entry_at:
            raise HTTPException(status_code=422, detail="Expiry must be after entry")
        if expiry_at - entry_at > pd.Timedelta(minutes=15):
            raise HTTPException(status_code=422, detail="Expiry more than 15 minutes after entry is unsupported")
        pip = _pip_size_for_pair(trade["pair"])
        adverse_gap = (float(req.entry_price) - float(trade["signal_close"])) / pip
        if trade["side"] == "PUT":
            adverse_gap = -adverse_gap
        cursor = _paper_exec(conn, """
            UPDATE paper_trades SET
                status='OPEN',entry_at_utc=?,entry_price=?,expiry_at_utc=?,
                stake=?,payout_percent=?,broker=?,entry_adverse_gap_pips=?,
                notes=?,updated_at_utc=?
            WHERE id=? AND status='SIGNAL'
        """, (_paper_iso(entry_at), float(req.entry_price), _paper_iso(expiry_at),
              float(req.stake),float(req.payout_percent),req.broker.strip(),round(adverse_gap,5),
              req.notes,_paper_iso(now),trade_id))
        if cursor.rowcount != 1:
            raise HTTPException(status_code=409, detail="Entry changed concurrently")
        updated = _paper_fetch(conn, trade_id)
    return {"status": "OPEN", "trade": _paper_public_trade(updated),
            "disclaimer": "Manual DEMO fill; entry price is provided by the user, not Twelve Data."}


@app.post("/api/paper/trades/{trade_id}/exit", dependencies=[Depends(_paper_auth)])
def paper_record_exit(trade_id: str, req: PaperExitRequest):
    _paper_initialize()
    exit_at = _paper_time(_paper_iso(req.exit_at_utc))
    if exit_at > _paper_now() + pd.Timedelta(seconds=10):
        raise HTTPException(status_code=422, detail="Exit timestamp cannot be in the future")
    if req.broker_outcome is not None and req.broker_outcome not in ("WIN","LOSS","DRAW"):
        raise HTTPException(status_code=422, detail="broker_outcome must be WIN, LOSS or DRAW")
    with _paper_db() as conn:
        trade = _paper_fetch(conn, trade_id)
        if trade is None:
            raise HTTPException(status_code=404, detail="Paper signal not found")
        if trade["status"] != "OPEN":
            raise HTTPException(status_code=409, detail="Trade is not OPEN")
        entry_at = _paper_time(trade["entry_at_utc"])
        expiry_at = _paper_time(trade["expiry_at_utc"])
        if exit_at <= entry_at:
            raise HTTPException(status_code=422, detail="Exit must occur after entry")
        # Real broker expiry may differ slightly. Keep discrepancy visible.
        discrepancy_seconds = round(float((exit_at - expiry_at).total_seconds()),3)
        price_outcome = _expiry_outcome(trade["side"], float(trade["entry_price"]), float(req.exit_price))
        effective_outcome = req.broker_outcome or price_outcome
        stake = float(trade["stake"])
        payout = float(trade["payout_percent"])
        profit = round((stake * payout / 100 if effective_outcome == "WIN"
                        else -stake if effective_outcome == "LOSS" else 0.0), 6)
        notes = (trade.get("notes") or "")
        if req.notes:
            notes = (notes + " | " + req.notes).strip(" |")[:1000]
        cursor = _paper_exec(conn, """
            UPDATE paper_trades SET
                status='CLOSED',exit_at_utc=?,exit_price=?,price_outcome=?,
                broker_outcome=?,effective_outcome=?,net_profit=?,notes=?,updated_at_utc=?
            WHERE id=? AND status='OPEN'
        """, (_paper_iso(exit_at),float(req.exit_price),price_outcome,req.broker_outcome,
              effective_outcome,profit,notes,_paper_iso(_paper_now()),trade_id))
        if cursor.rowcount != 1:
            raise HTTPException(status_code=409, detail="Exit changed concurrently")
        updated = _paper_fetch(conn, trade_id)
    return {"status": "CLOSED", "trade": _paper_public_trade(updated),
            "expiry_timestamp_error_seconds": discrepancy_seconds,
            "expiry_timestamp_review_required": abs(discrepancy_seconds) > 5,
            "broker_vs_price_outcome_mismatch": bool(req.broker_outcome and req.broker_outcome != price_outcome)}


@app.post("/api/paper/trades/{trade_id}/void", dependencies=[Depends(_paper_auth)])
def paper_void_trade(trade_id: str, req: PaperVoidRequest):
    """Do not delete or rewrite an observation; retain a reasoned audit trail."""
    _paper_initialize()
    with _paper_db() as conn:
        row = _paper_fetch(conn, trade_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Paper trade not found")
        if row["status"] == "VOID":
            raise HTTPException(status_code=409, detail="Already voided")
        _paper_exec(conn, "UPDATE paper_trades SET status='VOID',void_reason=?,updated_at_utc=? WHERE id=? AND status!='VOID'",
                    (req.reason,_paper_iso(_paper_now()),trade_id))
    return {"status": "VOID", "id": trade_id, "reason": req.reason}


@app.get("/api/paper/trades", dependencies=[Depends(_paper_auth)])
def paper_list_trades(limit: int = Query(default=50, ge=1, le=500),
                      offset: int = Query(default=0, ge=0),
                      status: str | None = Query(default=None)):
    _paper_initialize()
    if status is not None and status not in ("SIGNAL","OPEN","CLOSED","VOID"):
        raise HTTPException(status_code=422, detail="Invalid status filter")
    with _paper_db() as conn:
        if status:
            total = _paper_exec(conn,"SELECT COUNT(*) AS n FROM paper_trades WHERE status=?",(status,)).fetchone()["n"]
            rows = _paper_exec(conn,"SELECT * FROM paper_trades WHERE status=? ORDER BY observed_at_utc DESC LIMIT ? OFFSET ?",
                               (status,limit,offset)).fetchall()
        else:
            total = _paper_exec(conn,"SELECT COUNT(*) AS n FROM paper_trades").fetchone()["n"]
            rows = _paper_exec(conn,"SELECT * FROM paper_trades ORDER BY observed_at_utc DESC LIMIT ? OFFSET ?",
                               (limit,offset)).fetchall()
    return {"total":int(total),"returned":len(rows),"trades":[_paper_public_trade(_paper_dict(row)) for row in rows]}


@app.get("/api/paper/trades/{trade_id}", dependencies=[Depends(_paper_auth)])
def paper_get_trade(trade_id: str):
    _paper_initialize()
    with _paper_db() as conn:
        row = _paper_fetch(conn,trade_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Paper trade not found")
    return {"trade": _paper_public_trade(row)}


@app.get("/api/paper/stats", dependencies=[Depends(_paper_auth)])
def paper_stats():
    _paper_initialize()
    with _paper_db() as conn:
        counts = _paper_exec(conn, "SELECT status, COUNT(*) AS n FROM paper_trades GROUP BY status").fetchall()
        closed = [_paper_dict(row) for row in _paper_exec(conn,
            "SELECT side,expiry_timeframe,effective_outcome,price_outcome,broker_outcome,net_profit,stake,entry_adverse_gap_pips FROM paper_trades WHERE status='CLOSED'").fetchall()]
    c = {row["status"]:int(row["n"]) for row in counts}
    wins = sum(x["effective_outcome"]=="WIN" for x in closed)
    losses = sum(x["effective_outcome"]=="LOSS" for x in closed)
    draws = sum(x["effective_outcome"]=="DRAW" for x in closed)
    total_stakes = sum(float(x["stake"]) for x in closed)
    net = sum(float(x["net_profit"]) for x in closed)
    mismatch = sum(bool(x["broker_outcome"] and x["broker_outcome"]!=x["price_outcome"]) for x in closed)
    per_side = {}
    for side in ("CALL","PUT"):
        group = [x for x in closed if x["side"]==side]
        per_side[side] = {"count":len(group),"wins":sum(x["effective_outcome"]=="WIN" for x in group),
                          "losses":sum(x["effective_outcome"]=="LOSS" for x in group),
                          "net_profit":round(sum(float(x["net_profit"]) for x in group), 4)}
    return {"version":VERSION,"mode":"MANUAL_DEMO_FORWARD_TEST","storage":PAPER_DB_TYPE,
            "total":sum(c.values()),"by_status":c,"closed":len(closed),
            "wins":wins,"losses":losses,"draws":draws,
            "win_rate_excluding_draws_percent":round(wins/(wins+losses)*100,2) if wins+losses else None,
            "total_stakes":round(total_stakes,4),"net_profit":round(net,4),
            "return_on_stakes_percent":round(net/total_stakes*100,2) if total_stakes else None,
            "broker_outcome_mismatches":mismatch,"by_direction":per_side,
            "warning":"Forward DEMO observations only; no trades are executed by this API. Small samples have high uncertainty."}


@app.get("/api/paper/export.csv", dependencies=[Depends(_paper_auth)])
def paper_export_csv():
    _paper_initialize()
    with _paper_db() as conn:
        rows = [_paper_public_trade(_paper_dict(row)) for row in _paper_exec(
            conn,"SELECT * FROM paper_trades ORDER BY observed_at_utc ASC").fetchall()]
    fields = ["id","pair","side","expiry_timeframe","signal_candle_open_utc",
              "signal_available_at_utc","observed_at_utc","signal_age_seconds",
              "signal_close","strategy_version","status","entry_at_utc","entry_price",
              "expiry_at_utc","stake","payout_percent","broker","exit_at_utc",
              "exit_price","price_outcome","broker_outcome","effective_outcome",
              "net_profit","entry_adverse_gap_pips","outcome_mismatch","void_reason","notes"]
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        # Neutralize spreadsheet-formula injection if a CSV is opened in Excel.
        safe_row = {k: ("'" + str(row.get(k)) if isinstance(row.get(k),str) and row.get(k).startswith(("=","+","-","@","\t","\r")) else row.get(k)) for k in fields}
        writer.writerow(safe_row)
    return Response(content="\ufeff"+data.getvalue(),media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition":"attachment; filename=smc_paper_trades.csv",
                             "Cache-Control":"no-store"})



# ==================================================
# v2.4.34 — ISOLATED M15 x M1 JOINT RESEARCH, EXACT 5-MIN PROXY
# ==================================================
# v2.4.35 — M5 QUALITY STUDY + PERSISTENT CROSS-PAIR REPORT
import json as _v2435_json

# ==================================================
# Manual-only / research-only. NO new calls from /api/signal,
# /api/paper/scan or cron. All production thresholds and gates are unchanged.
# Variants use the exact same CLOSED historical H1/M15/M5/M1 data.
# A study of several pairs is completed via SEPARATE private POST requests;
# each consumes up to 4 provider calls and respects the existing minute/day
# budget and the shared live scan lock. Cached reports use existing paper DB.

V2435_M5_VARIANTS = (
    "baseline_smc",
    "m5_ema_only_v2434_control",
    "m5_ema_joint_v2434_reference",
    "m5_ema_joint_separation",
    "m5_ema_joint_slope",
    "m5_ema_joint_not_extended",
    "m5_ema_joint_candle_quality",
    "m5_ema_joint_combined",
)

V2435_M5_FILTERS = {
    "m5_ema_joint_separation": ("separation",),
    "m5_ema_joint_slope": ("slope",),
    "m5_ema_joint_not_extended": ("not_extended",),
    "m5_ema_joint_candle_quality": ("candle_quality",),
    "m5_ema_joint_combined": (
        "separation", "slope", "not_extended", "candle_quality",
    ),
}

# PRE-DEFINED research hypotheses; deliberately not fitted to EUR/USD returns.
V2435_SEPARATION_MIN_ATR = 0.15
V2435_SLOPE_MIN_ATR = 0.08  # EMA20 change over three completed M5 bars
V2435_MAX_EXTENSION_ATR = 0.85
V2435_MIN_BODY_TO_RANGE = 0.30
V2435_MAX_CANDLE_RANGE_ATR = 1.80


class V2435M5QualityRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    sampling: str = Field(default="cron5")
    cron_utc_minute_offset: int = Field(default=0, ge=0, le=4)
    cooldown_minutes: int = Field(default=5, ge=5, le=30)
    # To test earlier non-overlapping periods, pass a TZ-aware ISO timestamp.
    # No future timestamp is allowed. Data availability is still provider-specific.
    history_end_utc: datetime | None = None


def _v2435_m5_features(m5_window: pd.DataFrame, direction: str):
    """Directional M5 properties computed ONLY on closed candles <= evaluation.

    Values are dimensionless ATR ratios, comparable across FX pip scales.
    The current M5 candle is not in m5_window until it is fully closed.
    """
    if direction not in ("CALL", "PUT") or len(m5_window) < 60:
        return {"valid": False, "checks": {k: False for k in (
            "separation", "slope", "not_extended", "candle_quality")}}
    close = m5_window["close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    atr = float(calculate_atr(m5_window))
    if not math.isfinite(atr) or atr <= 0:
        return {"valid": False, "checks": {k: False for k in (
            "separation", "slope", "not_extended", "candle_quality")}}
    last = m5_window.iloc[-1]
    close_price = float(last["close"])
    fast, slow = float(ema20.iloc[-1]), float(ema50.iloc[-1])
    prior_fast = float(ema20.iloc[-4])  # 3 PREVIOUS closed M5 intervals
    sign = 1 if direction == "CALL" else -1
    separation = sign * (fast - slow) / atr
    slope = sign * (fast - prior_fast) / atr
    extension = sign * (close_price - fast) / atr
    candle_range = float(last["high"] - last["low"])
    candle_body = abs(float(last["close"] - last["open"]))
    body_ratio = candle_body / candle_range if candle_range > 0 else 0.0
    range_atr = candle_range / atr
    checks = {
        "separation": bool(separation >= V2435_SEPARATION_MIN_ATR),
        "slope": bool(slope >= V2435_SLOPE_MIN_ATR),
        "not_extended": bool(0 <= extension <= V2435_MAX_EXTENSION_ATR),
        "candle_quality": bool(sign * (float(last["close"]) - float(last["open"])) > 0
                               and body_ratio >= V2435_MIN_BODY_TO_RANGE
                               and range_atr <= V2435_MAX_CANDLE_RANGE_ATR
                               and candle_range > 0),
    }
    return {
        "valid": True,
        "ema20_minus_ema50_in_direction_atr": round(separation, 6),
        "ema20_3bar_slope_in_direction_atr": round(slope, 6),
        "price_extension_from_ema20_atr": round(extension, 6),
        "last_candle_body_ratio": round(body_ratio, 6),
        "last_candle_range_atr": round(range_atr, 6),
        "checks": checks,
    }


def _v2435_variant_parts(base_parts, windows, name, features_by_direction=None):
    """Preserves v2.4.34 M15/M1 guards; added M5 changes only VETO signals."""
    if name not in V2435_M5_VARIANTS:
        raise ValueError("Unknown v2.4.35 research variant")
    if name == "baseline_smc":
        return base_parts
    old_variant = ("m5_ema_control" if name == "m5_ema_only_v2434_control"
                   else "m5_ema_plus_m1_three_plus_m15_safe")
    parts = _m1_m15_research_parts(base_parts, windows, old_variant)
    features = M1_M15_RESEARCH_COMPONENTS[old_variant]
    _v2434_guard_variant(base_parts, parts, features)
    # A quality filter may ONLY suppress an M5 signal; never create one.
    requirements = V2435_M5_FILTERS.get(name, ())
    if requirements and parts["M5"]["signal"] in ("CALL", "PUT"):
        direction = parts["M5"]["signal"]
        feature = ((features_by_direction or {}).get(direction)
                   or _v2435_m5_features(windows["5min"], direction))
        if not feature["valid"] or not all(feature["checks"].get(k, False)
                                           for k in requirements):
            parts["M5"]["signal"] = "WAIT"
            parts["M5"]["score"] = 0
            parts["M5"]["v2435_veto"] = [
                key for key in requirements if not feature["checks"].get(key, False)
            ] or ["FEATURES_NOT_AVAILABLE"]
    return parts


def _v2435_settle_compact(events, m1, pair):
    """Exactly five minutes, no approximate later candle or broker-fill claim."""
    outcome_counts = {str(x): {"wins": 0, "losses": 0, "draws": 0}
                      for x in RESEARCH_ADVERSE_ENTRY_PIPS}
    unresolved = 0
    sample = []
    for event in events:
        exit_bar = _m1_candle_at_expiry(
            m1, event["entry_time"] + pd.Timedelta(minutes=5))
        if exit_bar is None:
            unresolved += 1
            continue
        exit_price = float(exit_bar["exit_price"])
        for pips in RESEARCH_ADVERSE_ENTRY_PIPS:
            entry_price = float(event["entry_price"])
            entry_price += ((1 if event["signal"] == "CALL" else -1)
                            * pips * _pip_size_for_pair(pair))
            outcome = _expiry_outcome(event["signal"], entry_price, exit_price)
            outcome_counts[str(pips)][{"WIN": "wins", "LOSS": "losses",
                                      "DRAW": "draws"}[outcome]] += 1
        if len(sample) < 6:
            sample.append({
                "entry_time_utc": event["entry_time"].isoformat(),
                "signal": event["signal"],
                "outcome_at_0_pips": _expiry_outcome(
                    event["signal"], event["entry_price"], exit_price),
            })
    base = outcome_counts["0.0"]
    return {
        "resolved": sum(base.values()),
        "unresolved_exact_expiry": unresolved,
        "wins": base["wins"], "losses": base["losses"], "draws": base["draws"],
        "payout_analysis": _payout_analysis(base["wins"], base["losses"], base["draws"]),
        "adverse_entry_pips": {
            key: {
                **value,
                "win_rate_excluding_draws_percent": (
                    round(100 * value["wins"] / (value["wins"] + value["losses"]), 2)
                    if value["wins"] + value["losses"] else None),
                "net_stake_units_at_80pct": round(value["wins"] * 0.8 - value["losses"], 4),
            } for key, value in outcome_counts.items()
        },
        "sample": sample,
    }


def _v2435_empty_variant():
    return {"directions": {"CALL": 0, "PUT": 0, "WAIT": 0},
            "stage_counts": _new_funnel_counts(), "events": [],
            "vetoed_m5_by_checks": {key: 0 for key in (
                "separation", "slope", "not_extended", "candle_quality",
                "FEATURES_NOT_AVAILABLE")}}


def run_v2435_m5_quality(pair="EUR/USD", candle_count=2000,
                          market_mode="regular_forex", cron_offset=0,
                          cooldown=5, sampling="cron5", history_end_utc=None,
                          history_override=None, capture=None):
    """One pair per invocation; all variants paired on one historical snapshot."""
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Invalid market_mode")
    if not 1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT:
        raise HTTPException(status_code=400, detail="candles must be 1000..5000")
    if sampling not in ("cron5", "all_m1"):
        raise HTTPException(status_code=400, detail="Invalid sampling mode")
    if not (0 <= int(cron_offset) <= 4 and 5 <= int(cooldown) <= 30):
        raise HTTPException(status_code=400, detail="Invalid cron offset or cooldown")
    end = None
    if history_end_utc is not None:
        end = pd.Timestamp(history_end_utc)
        if pd.isna(end) or end.tzinfo is None:
            raise HTTPException(status_code=422, detail="history_end_utc must be timezone-aware")
        end = end.tz_convert("UTC")
        if end > pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=5):
            raise HTTPException(status_code=422, detail="history_end_utc must be in the past")
    raw = history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count, end_date=end)
        for tf in ANALYSIS_TIMEFRAMES
    }
    for tf in ANALYSIS_TIMEFRAMES:
        if tf not in raw or not isinstance(raw[tf].index, pd.DatetimeIndex):
            raise HTTPException(status_code=422, detail=f"Missing datetime history: {tf}")
    history = {
        tf: (_regular_forex_filter(raw[tf], tf) if market_mode == "regular_forex"
             else raw[tf].copy()) for tf in ANALYSIS_TIMEFRAMES
    }
    for tf, frame in history.items():
        if frame.empty or frame.index.tz is None or not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            raise HTTPException(status_code=422, detail=f"Malformed {tf} history")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=422, detail="At least 1000 M1 candles required")
    rows = {key: _v2435_empty_variant() for key in V2435_M5_VARIANTS}
    evaluated_times = []
    counters = {"eligible_slots": 0, "evaluated": 0,
                "skipped_insufficient_history": 0, "skipped_m1_gap": 0}
    feature_stats = {"m5_active_evaluations": 0, "quality_check_passes": {
        k: 0 for k in ("separation", "slope", "not_extended", "candle_quality")}}
    cached_features = {}  # Same M5 candle can serve several M1 evaluation slots.

    for open_at, candle in m1.iterrows():
        evaluation_at = open_at + TIMEFRAMES["1min"]
        if sampling == "cron5" and evaluation_at.minute % 5 != int(cron_offset):
            continue
        counters["eligible_slots"] += 1
        windows = {tf: _closed_candle_slice(history[tf], tf, evaluation_at,
                                              max_rows=CANDLE_LIMIT)
                   for tf in ANALYSIS_TIMEFRAMES}
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            counters["skipped_insufficient_history"] += 1
            continue
        if windows["1min"].index[-1] != open_at:
            counters["skipped_m1_gap"] += 1
            continue
        if any(windows[tf].index[-1] + TIMEFRAMES[tf] > evaluation_at
               for tf in ANALYSIS_TIMEFRAMES):
            raise HTTPException(status_code=502, detail="RESEARCH_LOOKAHEAD_BLOCKED")
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        parts_base = base["analysis"]
        direction, score = _research_decision(parts_base)
        if direction != base["signal"] or score != {"CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]}:
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")
        counters["evaluated"] += 1
        evaluated_times.append(evaluation_at)
        current_m5_index = windows["5min"].index[-1]
        if current_m5_index not in cached_features:
            cached_features[current_m5_index] = {
                direction: _v2435_m5_features(windows["5min"], direction)
                for direction in ("CALL", "PUT")
            }
        features_by_direction = cached_features[current_m5_index]
        for variant in V2435_M5_VARIANTS:
            parts = _v2435_variant_parts(parts_base, windows, variant,
                                          features_by_direction)
            new_direction, _ = _research_decision(parts)
            row = rows[variant]
            row["directions"][new_direction] += 1
            row["stage_counts"][_classify_evaluation_stage({
                "analysis": parts, "signal": new_direction})] += 1
            if "v2435_veto" in parts["M5"]:
                for check in parts["M5"]["v2435_veto"]:
                    row["vetoed_m5_by_checks"][check] += 1
            if new_direction in ("CALL", "PUT"):
                row["events"].append({"entry_time": evaluation_at,
                    "entry_price": float(candle["close"]), "signal": new_direction})
            if variant == "m5_ema_joint_v2434_reference" and parts["M5"]["signal"] in ("CALL", "PUT"):
                feature_stats["m5_active_evaluations"] += 1
                for check, passed in features_by_direction[parts["M5"]["signal"]]["checks"].items():
                    feature_stats["quality_check_passes"][check] += int(passed)

    split_position = int(len(evaluated_times) * 0.7)
    split_at = (evaluated_times[split_position] if split_position < len(evaluated_times)
                else None)
    reference_events = rows["m5_ema_joint_v2434_reference"]["events"]
    result_variants = {}
    for name, row in rows.items():
        events = row["events"]
        spaced = _v2426_cooldown_events(events, cooldown)
        early = [e for e in spaced if split_at is None or e["entry_time"] < split_at]
        late = [e for e in spaced if split_at is not None and e["entry_time"] >= split_at]
        reference_keys = {(e["entry_time"], e["signal"]) for e in reference_events}
        if name in V2435_M5_FILTERS:
            # Strict veto-only candidates MUST be a subset of v2.4.34 control.
            if not {(e["entry_time"], e["signal"]) for e in events} <= reference_keys:
                raise HTTPException(status_code=502, detail="M5_FILTER_CREATED_NEW_SIGNAL")
        outcome = _v2435_settle_compact(spaced, m1, pair)
        result_variants[name] = {
            "experimental_m5_filters": list(V2435_M5_FILTERS.get(name, ())),
            "signal_counts": row["directions"],
            "candidate_signals": len(events),
            "candidate_signals_after_cooldown": len(spaced),
            "vetoed_m5_by_checks": row["vetoed_m5_by_checks"],
            "stage_counts": row["stage_counts"],
            "five_minute_cooldown": outcome,
            "early_70pct_cooldown": _v2435_settle_compact(early, m1, pair),
            "late_30pct_cooldown": _v2435_settle_compact(late, m1, pair),
            "low_sample_under_30": outcome["resolved"] < 30,
        }
    if capture is not None:
        # v2.4.36: passive AFTER-DECISION event capture for private validation.
        # The v2.4.35 result, scoring and market decisions remain identical.
        capture["m1"] = m1
        capture["events_by_variant"] = {
            key: _v2426_cooldown_events(row["events"], cooldown)
            for key, row in rows.items()
        }
        capture["evaluated_times"] = tuple(evaluated_times)
    return make_json_safe({
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "pair": pair,
        "market_mode": market_mode,
        "sampling": sampling,
        "candles_requested": int(candle_count),
        "history_end_utc_requested": end.isoformat() if end is not None else None,
        "cron_slot_spacing_minutes": 5,
        "cron_slot_minute_offset_utc": int(cron_offset),
        "cooldown_minutes": int(cooldown),
        "reference_expiry_minutes": 5,
        "source_history_requests_if_manually_invoked": 4 if history_override is None else 0,
        "extra_twelvedata_calls_on_automatic_paper_scans": 0,
        "available_candles": {tf: len(history[tf]) for tf in ANALYSIS_TIMEFRAMES},
        "history_m1_first_open_utc": m1.index[0].isoformat(),
        "history_m1_last_open_utc": m1.index[-1].isoformat(),
        "evaluated_first_utc": evaluated_times[0].isoformat() if evaluated_times else None,
        "evaluated_last_utc": evaluated_times[-1].isoformat() if evaluated_times else None,
        "late_30pct_starts_at_utc": split_at.isoformat() if split_at is not None else None,
        **counters,
        "m5_feature_audit": feature_stats,
        "m5_filters_predeclared": {
            "min_ema20_ema50_separation_atr": V2435_SEPARATION_MIN_ATR,
            "min_ema20_three_closed_bar_slope_atr": V2435_SLOPE_MIN_ATR,
            "max_price_extension_from_ema20_atr": V2435_MAX_EXTENSION_ATR,
            "min_last_m5_candle_body_to_range": V2435_MIN_BODY_TO_RANGE,
            "max_last_m5_candle_range_atr": V2435_MAX_CANDLE_RANGE_ATR,
        },
        "baseline_rechecked_at_each_evaluation": True,
        "same_candles_used_for_all_variants": True,
        "no_future_candles_in_decision": True,
        "m15_invalidated_break_never_reenabled": True,
        "m5_filters_are_veto_only": True,
        "live_and_paper_rules_unchanged": True,
        "min_score": MIN_SCORE,
        "variants": result_variants,
        "warnings": [
            "Fixed research filters are hypotheses, not profitable live rules.",
            "Historical 5min return is exact M1 CLOSE proxy; no broker fill or spread is known.",
            "M5, M15, H1, M1 inputs use only candles completed before each entry.",
            "70/30 early/late split is descriptive and NOT genuine external validation.",
            "No signal-freshness or cron arrival-time replay from historical candles.",
            "A low trade count or all-PUT exposure makes pair and variant rankings unstable.",
            "Manual runs require four TwelveData calls per pair; multiple pairs must be run separately.",
            "No production-signal changes, no automatic paper research calls, no broker execution.",
        ],
    })


V2435_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS v2435_m5_research (
    pair TEXT PRIMARY KEY,
    captured_at_utc TEXT NOT NULL,
    report_json TEXT NOT NULL
)
"""


def _v2435_persist_report(report):
    """Separate table, existing persistent paper database, no scans modified."""
    _paper_require_storage_config()
    with _paper_db() as conn:
        _paper_exec(conn, V2435_TABLE_DDL)
        _paper_exec(conn, """INSERT INTO v2435_m5_research
            (pair, captured_at_utc, report_json) VALUES (?, ?, ?)
            ON CONFLICT(pair) DO UPDATE SET
                captured_at_utc=excluded.captured_at_utc,
                report_json=excluded.report_json
        """, (report["pair"], pd.Timestamp.now(tz="UTC").isoformat(),
              _v2435_json.dumps(report, ensure_ascii=False, allow_nan=False)))
    return "PERSISTED_IN_PAPER_DATABASE"


def _v2435_pairs_comparison(reports, requested_pairs):
    """Read cached summaries only; comparisons cannot fetch TwelveData."""
    by_pair = {r["pair"]: r for r in reports if r.get("version") in ("2.4.35", VERSION)
               and r.get("pair") in requested_pairs}
    missing = [p for p in requested_pairs if p not in by_pair]
    comparisons = {}
    signatures = set()
    for pair in requested_pairs:
        report = by_pair.get(pair)
        if report is None:
            continue
        signatures.add((report["candles_requested"], report["sampling"],
                        report["market_mode"], report["cooldown_minutes"],
                        report["cron_slot_minute_offset_utc"]))
        variants = {}
        for name in V2435_M5_VARIANTS:
            variant = report["variants"][name]
            outcome = variant["five_minute_cooldown"]
            payout = outcome["payout_analysis"]["payout_rates"]["80"]
            variants[name] = {
                "candidates": variant["candidate_signals_after_cooldown"],
                "wins": outcome["wins"], "losses": outcome["losses"],
                "draws": outcome["draws"], "resolved": outcome["resolved"],
                "unresolved_exact_expiry": outcome["unresolved_exact_expiry"],
                "win_rate_excluding_draws_percent": outcome["payout_analysis"]["win_rate_excluding_draws_percent"],
                "model_net_stake_units_at_80pct": payout["net_units_per_1_unit_stake"],
                "model_return_on_stakes_percent_at_80pct": payout["return_on_total_stakes_percent"],
                "low_sample_under_30": variant["low_sample_under_30"],
            }
        comparisons[pair] = {
            "evaluated": report["evaluated"],
            "cached_at_utc": report.get("_v2435_cache_time_utc"),
            "observed_range_first_utc": report["evaluated_first_utc"],
            "observed_range_last_utc": report["evaluated_last_utc"],
            "candles_requested": report["candles_requested"],
            "history_end_utc_requested": report["history_end_utc_requested"],
            "variants": variants,
        }
    dates = [(r["observed_range_first_utc"], r["observed_range_last_utc"])
             for r in comparisons.values()]
    same_window = len(set(dates)) <= 1
    nonempty_outcomes = [v for p in comparisons.values()
                         for v in p["variants"].values() if v["candidates"] > 0]
    all_nonempty_have_30_resolved = bool(nonempty_outcomes) and all(
        v["resolved"] >= 30 for v in nonempty_outcomes)
    return {
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "source": "PERSISTED_SINGLE_PAIR_STUDIES_NO_PROVIDER_CALLS",
        "requested_pairs": requested_pairs,
        "compared_pairs": list(comparisons),
        "missing_pairs": missing,
        "same_study_parameters": len(signatures) <= 1,
        "identical_evaluated_time_windows": same_window,
        "all_nonempty_variant_samples_at_least_30": all_nonempty_have_30_resolved,
        "reference_expiry_minutes": 5,
        "additional_twelvedata_calls": 0,
        "pair_results": comparisons,
        "warnings": [
            "Cached summaries are the latest saved manual run for each pair, not live signals.",
            "Different periods or parameter choices invalidate simple cross-pair rankings.",
            "Even 30 trades are not evidence of independent or profitable outcomes.",
            "M1 historical close is not a broker entry or settlement quote.",
            "Only completed comparisons are shown; missing pairs were not tested by this route.",
        ],
    }


@app.post("/api/backtest/research/m5-quality-5", dependencies=[Depends(_paper_auth)])
def v2435_m5_quality_research(req: V2435M5QualityRequest):
    """Authenticated single-pair manual study; no cron integration."""
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "Another scan or research run is already active",
        }, headers={"Retry-After": "15"})
    try:
        # Claim only a pre-check, never pre-spend credits. Each provider call
        # is billed by get_market_data under existing limiter.
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        report = run_v2435_m5_quality(
            pair=pair, candle_count=req.candles, market_mode=req.market_mode,
            sampling=req.sampling, cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes, history_end_utc=req.history_end_utc)
        try:
            report["storage_status"] = _v2435_persist_report(report)
        except Exception:
            # The study succeeded even if paper DB is temporarily unavailable.
            logger.exception("v2.4.35 research persistence unavailable")
            report["storage_status"] = "UNAVAILABLE_RESULTS_NOT_SAVED"
        return report
    finally:
        _TD_LIVE_SCAN_LOCK.release()


@app.get("/api/backtest/research/m5-quality-pairs", dependencies=[Depends(_paper_auth)])
def v2435_m5_quality_pair_comparison(
        pairs: str = Query(default="EUR/USD,GBP/USD,USD/JPY,AUD/USD,USD/CHF,EUR/JPY")):
    """Compare up to six persisted reports with ZERO network/provider credits."""
    requested = [p.strip().upper() for p in pairs.split(",")]
    if (not requested or len(requested) > 6 or len(set(requested)) != len(requested)
            or any(p not in ALLOWED_PAIRS for p in requested)):
        raise HTTPException(status_code=400, detail="Use 1..6 unique allowed Forex pairs")
    with _paper_db() as conn:
        _paper_exec(conn, V2435_TABLE_DDL)
        rows = _paper_exec(conn, "SELECT captured_at_utc, report_json FROM v2435_m5_research").fetchall()
    reports = []
    for row in rows:
        report = _v2435_json.loads(row["report_json"])
        report["_v2435_cache_time_utc"] = row["captured_at_utc"]
        reports.append(report)
    return _v2435_pairs_comparison(reports, requested)


# ==================================================
# No calls from /api/signal or /api/paper/scan, no new cron work.
# One MANUAL private request can fetch four OHLC histories (each billed);
# source returns candle-open timestamps, each timeframe is sliced by CLOSED
# time before making a decision. Never modify the original H1/M15/M5/M1
# functions, the live filters, the paper flow, or the provider retry budget.

V2434_VARIANTS = (
    "baseline_m1_4_m15_bos",
    "m1_three_only",
    "m15_safe_m1_four",
    "m15_h1_aligned_m1_four",
    "joint_m15_safe_m1_three",
    "joint_m15_h1_m1_three",
    "m5_ema_control",
    "m5_ema_plus_m1_three",
    "m5_ema_plus_m15_safe",
    "m5_ema_plus_joint_m15_safe_m1_three",
)
V2434_VARIANT_IMPL = {
    "baseline_m1_4_m15_bos": "baseline_2422",
    "m1_three_only": "m1_three_candle_only",
    "m15_safe_m1_four": "m15_structure_safe_only",
    "m15_h1_aligned_m1_four": "m15_structure_h1_aligned_only",
    "joint_m15_safe_m1_three": "m1_three_plus_m15_safe",
    "joint_m15_h1_m1_three": "m1_three_plus_m15_h1_aligned",
    "m5_ema_control": "m5_ema_control",
    "m5_ema_plus_m1_three": "m5_ema_plus_m1_three",
    "m5_ema_plus_m15_safe": "m5_ema_plus_m15_safe",
    "m5_ema_plus_joint_m15_safe_m1_three": "m5_ema_plus_m1_three_plus_m15_safe",
}


class V2434JointResearchRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: str = Field(default="regular_forex")
    # The actual user cron is 00,05,10... UTC, not the 10-minute proxy
    # used by older research routes. Offset allows alternate 5-minute slots.
    cron_utc_minute_offset: int = Field(default=0, ge=0, le=4)
    cooldown_minutes: int = Field(default=5, ge=0, le=30)
    # By default compare only theoretical 5min cron slots. all_m1 is a
    # diagnostic sensitivity study, NOT claimed to be the live schedule.
    sampling: str = Field(default="cron5")


def _v2434_joint_components(parts):
    """Mutually exclusive M15/M1 alignment states for the same closed bars."""
    m15 = parts["M15"]["signal"]
    m1 = parts["M1"]["signal"]
    if m15 == "WAIT" and m1 == "WAIT":
        category = "both_wait"
    elif m15 == "WAIT":
        category = "m15_wait_m1_active"
    elif m1 == "WAIT":
        category = "m15_active_m1_wait"
    elif m15 == m1:
        category = "same_direction"
    else:
        category = "direction_conflict"
    return {
        "category": category,
        "joint_direction": m15 if category == "same_direction" else None,
        "joint_h1_agreement": bool(category == "same_direction" and parts["H1"]["signal"] == m15),
        "joint_h1_m5_agreement": bool(category == "same_direction" and
            parts["H1"]["signal"] == m15 and parts["M5"]["signal"] == m15),
    }


def _v2434_empty_stat():
    return {
        "stage_counts": _new_funnel_counts(),
        "joint_m15_m1": {k: 0 for k in (
            "both_wait", "m15_wait_m1_active", "m15_active_m1_wait",
            "same_direction", "direction_conflict",
        )},
        "joint_h1_agreement": 0,
        "joint_h1_m5_agreement": 0,
        "m15_fallbacks_applied": 0,
        "m1_changes_vs_baseline": 0,
        "m15_changes_vs_baseline": 0,
        "m5_changes_vs_baseline": 0,
        "final_changes_vs_baseline": 0,
        "signal_directions": {"CALL": 0, "PUT": 0, "WAIT": 0},
        "events": [],
    }


def _v2434_guard_variant(base_parts, parts, features):
    """Prevent re-enabling invalidated breaks or altering control components."""
    if parts["H1"] != base_parts["H1"]:
        raise HTTPException(status_code=502, detail="RESEARCH_H1_CHANGED")
    if "M5_EMA" not in features and parts["M5"] != base_parts["M5"]:
        raise HTTPException(status_code=502, detail="RESEARCH_M5_CHANGED_WITHOUT_CONTROL")
    if "M1_3" not in features and parts["M1"] != base_parts["M1"]:
        raise HTTPException(status_code=502, detail="RESEARCH_M1_CHANGED_WITHOUT_VARIANT")
    if not ({"M15_SAFE", "M15_H1"} & set(features)) and parts["M15"] != base_parts["M15"]:
        raise HTTPException(status_code=502, detail="RESEARCH_M15_CHANGED_WITHOUT_VARIANT")
    if (base_parts["M15"].get("diagnostic_reason_code") == "BREAK_INVALIDATED_BY_CLOSE"
            and base_parts["M15"]["signal"] == "WAIT"
            and parts["M15"]["signal"] != "WAIT"):
        raise HTTPException(status_code=502, detail="RESEARCH_INVALIDATED_M15_REENABLED")
    if (base_parts["M15"]["signal"] != "WAIT"
            and parts["M15"]["signal"] != base_parts["M15"]["signal"]):
        raise HTTPException(status_code=502, detail="RESEARCH_CONFIRMED_M15_OVERWRITTEN")
    if (base_parts["M1"]["signal"] != "WAIT"
            and parts["M1"]["signal"] != base_parts["M1"]["signal"]):
        raise HTTPException(status_code=502, detail="RESEARCH_CONFIRMED_M1_OVERWRITTEN")


def run_v2434_joint_m15_m1_five(pair="EUR/USD", candle_count=2000,
                                 market_mode="regular_forex", cron_offset=0,
                                 cooldown=5, sampling="cron5", history_override=None):
    """Manual, non-executable paired study on the SAME 4 historical series.

    No forward source bar influences any generated entry. Price settlement is
    computed afterwards using the exact M1 candle close 5 minutes later.
    This is NOT a real broker entry or a historical replay of cron latency.
    """
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if market_mode not in ("regular_forex", "all_data"):
        raise HTTPException(status_code=400, detail="Invalid market_mode")
    if not (1000 <= int(candle_count) <= BACKTEST_CANDLE_LIMIT):
        raise HTTPException(status_code=400, detail="candles must be 1000..5000")
    if not (0 <= cron_offset <= 4 and 0 <= cooldown <= 30):
        raise HTTPException(status_code=400, detail="Invalid cron slot or cooldown")
    if sampling not in ("cron5", "all_m1"):
        raise HTTPException(status_code=400, detail="sampling must be cron5 or all_m1")

    raw = history_override if history_override is not None else {
        tf: get_market_data(pair, tf, outputsize=candle_count)
        for tf in ANALYSIS_TIMEFRAMES
    }
    for tf in ANALYSIS_TIMEFRAMES:
        if tf not in raw or not isinstance(raw[tf].index, pd.DatetimeIndex):
            raise HTTPException(status_code=422, detail=f"Missing datetime history: {tf}")
    history = {
        tf: (_regular_forex_filter(raw[tf], tf) if market_mode == "regular_forex"
             else raw[tf].copy()) for tf in ANALYSIS_TIMEFRAMES
    }
    for tf, df in history.items():
        if df.empty:
            raise HTTPException(status_code=422, detail=f"Empty history: {tf}")
        if (df.index.tz is None or not df.index.is_monotonic_increasing
                or not df.index.is_unique):
            raise HTTPException(status_code=422, detail=f"Malformed history index: {tf}")
    m1 = history["1min"]
    if len(m1) < 1000:
        raise HTTPException(status_code=422, detail="At least 1000 M1 candles required")

    stats = {name: _v2434_empty_stat() for name in V2434_VARIANTS}
    counters = {"eligible_slot_candles": 0, "evaluated": 0,
                "skipped_insufficient_history": 0, "skipped_m1_gap": 0}
    evaluated_times = []
    for i, (open_at, candle) in enumerate(m1.iterrows()):
        at = open_at + TIMEFRAMES["1min"]
        if sampling == "cron5" and at.minute % 5 != cron_offset:
            continue
        counters["eligible_slot_candles"] += 1
        windows = {
            tf: _closed_candle_slice(history[tf], tf, at, max_rows=CANDLE_LIMIT)
            for tf in ANALYSIS_TIMEFRAMES
        }
        if any(len(windows[tf]) < 60 for tf in ANALYSIS_TIMEFRAMES):
            counters["skipped_insufficient_history"] += 1
            continue
        if windows["1min"].index[-1] != open_at:
            counters["skipped_m1_gap"] += 1
            continue
        if any(windows[tf].index[-1] + TIMEFRAMES[tf] > at
               for tf in ANALYSIS_TIMEFRAMES):
            raise HTTPException(status_code=502, detail="RESEARCH_LOOKAHEAD_BLOCKED")
        base = analyze_multi_timeframe(windows, include_m5_diagnostics=False)
        parts_base = base["analysis"]
        direction_base, score_base = _research_decision(parts_base)
        if (direction_base != base["signal"] or score_base != {
                "CALL": base["score"]["CALL"], "PUT": base["score"]["PUT"]}):
            raise HTTPException(status_code=502, detail="RESEARCH_BASELINE_MISMATCH")
        counters["evaluated"] += 1
        evaluated_times.append(at)
        for name in V2434_VARIANTS:
            old_name = V2434_VARIANT_IMPL[name]
            features = M1_M15_RESEARCH_COMPONENTS[old_name]
            parts = (parts_base if name == "baseline_m1_4_m15_bos" else
                     _m1_m15_research_parts(parts_base, windows, old_name))
            _v2434_guard_variant(parts_base, parts, features)
            direction, scores = _research_decision(parts)
            row = stats[name]
            if direction != direction_base:
                row["final_changes_vs_baseline"] += 1
            for key, tf in (("m1_changes_vs_baseline", "M1"),
                            ("m15_changes_vs_baseline", "M15"),
                            ("m5_changes_vs_baseline", "M5")):
                if parts[tf]["signal"] != parts_base[tf]["signal"]:
                    row[key] += 1
            if parts["M15"].get("research_only"):
                row["m15_fallbacks_applied"] += 1
            joint = _v2434_joint_components(parts)
            row["joint_m15_m1"][joint["category"]] += 1
            row["joint_h1_agreement"] += int(joint["joint_h1_agreement"])
            row["joint_h1_m5_agreement"] += int(joint["joint_h1_m5_agreement"])
            row["stage_counts"][_classify_evaluation_stage({
                "analysis": parts, "signal": direction,
            })] += 1
            row["signal_directions"][direction] += 1
            if direction in ("CALL", "PUT"):
                row["events"].append({
                    "entry_time": at,
                    "entry_price": float(candle["close"]),
                    "signal": direction,
                    "scores": scores,
                })

    # A fixed chronological 70/30 split, for DESCRIPTION only; the model
    # variants are not trained on the first half. No future bars affect entry.
    cut = int(len(evaluated_times) * 0.7)
    split_at = evaluated_times[cut] if cut < len(evaluated_times) else None
    baseline_events = stats["baseline_m1_4_m15_bos"]["events"]
    results = {}
    for name, row in stats.items():
        events = row["events"]
        spaced = _v2426_cooldown_events(events, cooldown)
        added = _research_event_difference(events, baseline_events)
        early = [e for e in spaced if split_at is None or e["entry_time"] < split_at]
        late = [e for e in spaced if split_at is not None and e["entry_time"] >= split_at]
        results[name] = {
            "experimental_components": list(M1_M15_RESEARCH_COMPONENTS[V2434_VARIANT_IMPL[name]]),
            "m1_previous_closed_bars": 3 if "M1_3" in M1_M15_RESEARCH_COMPONENTS[V2434_VARIANT_IMPL[name]] else 4,
            "signal_counts": row["signal_directions"],
            "joint_m15_m1": row["joint_m15_m1"],
            "joint_h1_agreement": row["joint_h1_agreement"],
            "joint_h1_m5_agreement": row["joint_h1_m5_agreement"],
            "m15_safe_fallbacks": row["m15_fallbacks_applied"],
            "m15_direction_changes": row["m15_changes_vs_baseline"],
            "m1_direction_changes": row["m1_changes_vs_baseline"],
            "m5_direction_changes": row["m5_changes_vs_baseline"],
            "final_direction_changes_vs_baseline": row["final_changes_vs_baseline"],
            "stage_counts": row["stage_counts"],
            "candidate_signals": len(events),
            "candidate_signals_after_cooldown": len(spaced),
            "incremental_candidates_vs_baseline": len(added),
            "five_minute_reference_all_candidates": _research_settlement(
                events, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "five_minute_reference_cooldown": _research_settlement(
                spaced, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "five_minute_reference_incremental_vs_baseline": _research_settlement(
                added, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "early_70pct_cooldown_reference": _research_settlement(
                early, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "late_30pct_cooldown_reference": _research_settlement(
                late, m1, pair, cron_offset, cooldown, expiry_minutes=5),
            "low_candidate_sample_under_30": len(spaced) < 30,
        }
    return make_json_safe({
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "pair": pair,
        "market_mode": market_mode,
        "sampling": sampling,
        "cron_slot_spacing_minutes": 5,
        "cron_slot_minute_offset_utc": cron_offset,
        "cooldown_minutes": cooldown,
        "reference_expiry_minutes": 5,
        "source_history_requests_if_manually_invoked": 4 if history_override is None else 0,
        "extra_twelvedata_calls_on_automatic_paper_scans": 0,
        "available_candles": {tf: len(history[tf]) for tf in ANALYSIS_TIMEFRAMES},
        **counters,
        "no_future_candles_in_decision": True,
        "same_source_history_for_all_variants": True,
        "baseline_rechecked_at_each_evaluation": True,
        "m15_invalidated_break_never_reenabled": True,
        "min_score_unchanged": MIN_SCORE,
        "live_signal_and_paper_scan_unchanged": True,
        "chronological_late_30pct_starts_at_utc": split_at.isoformat() if split_at is not None else None,
        "variants": results,
        "warnings": [
            "This is manual HISTORICAL counterfactual research, not live signals or broker fills.",
            "5min outcomes use closed M1 at decision as entry PROXY and EXACT 5min-later close as exit PROXY.",
            "Historical M1 bars cannot reproduce TwelveData freshness, cron lag, 3s safety or actual broker prices.",
            "Five-minute slot sampling only approximates configured UTC cron grid; does not confirm provider availability.",
            "The early/late 70/30 split is descriptive, NOT a prospectively validated out-of-sample test.",
            "Results from repeated consecutive bars are dependent; 30+ events alone do not prove profitability.",
            "M15 safe fallback is not a confirmed BOS/CHoCH and is NEVER promoted after invalidated break.",
            "M5 EMA variants are diagnostic controls, not production strategy changes.",
            "One manual run requests four TwelveData histories and shares the existing credit limiter and scan lock.",
            "No cron changes, no paper database writes, no broker execution, and no modified production thresholds.",
        ],
    })


@app.post("/api/backtest/research/joint-m15-m1-5", dependencies=[Depends(_paper_auth)])
def v2434_joint_m15_m1_five_research(req: V2434JointResearchRequest):
    """Authenticated manual-only study; same atomic lock/quota as legacy tests."""
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "Another scan or research run is already active",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        return run_v2434_joint_m15_m1_five(
            pair=req.pair.strip().upper(), candle_count=req.candles,
            market_mode=req.market_mode,
            cron_offset=req.cron_utc_minute_offset,
            cooldown=req.cooldown_minutes,
            sampling=req.sampling,
        )
    finally:
        _TD_LIVE_SCAN_LOCK.release()


# ==================================================
# LOCAL START
# ==================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000))
    )
# ==================================================
# v2.4.36 — MANUAL EXECUTION-QUALITY / MULTI-WINDOW VALIDATION
# ==================================================
# Strategy, /api/signal, /api/paper/scan, clock and provider budget are
# unchanged. This research is strictly read-only with regard to trading.
# Historical 60/120-second entry delays are minute-CLOSE scenarios; live
# seconds-scale provider readiness is measured separately from saved scans.
import hashlib as _v2436_hashlib
import json as _v2436_json
from typing import Literal as _v2436_Literal

V2436_DELAY_MINUTES = (0, 1, 2)
V2436_EMBARGO_MINUTES = 7  # 5m expiry + maximum 2m historical entry delay
V2436_ADVERSE_PIPS = (0.0, 0.2, 0.5, 1.0)
V2436_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS v2436_validation_runs (
    run_id TEXT PRIMARY KEY,
    pair TEXT NOT NULL,
    cohort TEXT NOT NULL,
    study_signature TEXT NOT NULL,
    window_start_utc TEXT NOT NULL,
    window_end_utc TEXT NOT NULL,
    captured_at_utc TEXT NOT NULL,
    report_json TEXT NOT NULL
)
"""


class V2436ExecutionValidationRequest(BaseModel):
    pair: str = Field(default="EUR/USD")
    candles: int = Field(default=2000, ge=1000, le=5000)
    market_mode: _v2436_Literal["regular_forex", "all_data"] = "regular_forex"
    sampling: _v2436_Literal["cron5", "all_m1"] = "cron5"
    cron_utc_minute_offset: int = Field(default=0, ge=0, le=4)
    cooldown_minutes: int = Field(default=5, ge=5, le=30)
    history_end_utc: datetime | None = None
    cohort: _v2436_Literal["exploratory", "holdout"] = "exploratory"


def _v2436_group(rows, *, delay_minutes=0, adverse_pips=0.0):
    """One mutually exclusive outcome per simulated signal; DRAW returns stake."""
    outcomes = [r["scenarios"][str(delay_minutes)][str(adverse_pips)] for r in rows]
    wins = outcomes.count("WIN")
    losses = outcomes.count("LOSS")
    draws = outcomes.count("DRAW")
    unresolved = outcomes.count("UNRESOLVED")
    resolved = wins + losses + draws
    net = 0.8 * wins - losses
    return {
        "events": len(rows), "resolved": resolved, "unresolved_exact_m1": unresolved,
        "wins": wins, "losses": losses, "draws": draws,
        "win_rate_excluding_draws_percent": round(100*wins/(wins+losses), 2) if wins+losses else None,
        "model_net_stake_units_at_80pct": round(net, 4),
        "model_return_on_resolved_stakes_percent_at_80pct": round(100*net/resolved, 2) if resolved else None,
        "low_sample_under_30": resolved < 30,
    }


def _v2436_event_record(event, m1, pair):
    """Historical OHLC-only delayed entry; decision always at ORIGINAL time.

    For delay d, entry is CLOSE of M1 opened at original_entry+d-1m;
    expiry is CLOSE of M1 opened at original_entry+d+4m, exactly 5m later.
    No sub-minute fills, broker quotes, actual signal-arrival latency or
    real settlement can be reconstructed from M1 bars.
    """
    at = pd.Timestamp(event["entry_time"])
    if at.tzinfo is None:
        raise ValueError("Entry time must be timezone-aware")
    signal = event["signal"]
    if signal not in ("CALL", "PUT"):
        raise ValueError("Non-directional event")
    unit = _pip_size_for_pair(pair)
    sign = 1 if signal == "CALL" else -1
    by_delay = {}
    for delay in V2436_DELAY_MINUTES:
        shifted_at = at + pd.Timedelta(minutes=delay)
        # Requires exactly the closed M1 bar at the simulated later boundary.
        entry_bar = _m1_candle_at_expiry(m1, shifted_at)
        exit_bar = _m1_candle_at_expiry(m1, shifted_at + pd.Timedelta(minutes=5))
        if entry_bar is None or exit_bar is None:
            by_delay[str(delay)] = {str(x): "UNRESOLVED" for x in V2436_ADVERSE_PIPS}
            continue
        entry_price = float(entry_bar["exit_price"])
        exit_price = float(exit_bar["exit_price"])
        by_delay[str(delay)] = {
            str(adverse): _expiry_outcome(signal, entry_price + sign*adverse*unit, exit_price)
            for adverse in V2436_ADVERSE_PIPS
        }
    return {
        "entry_time_utc": at.isoformat(),
        "direction": signal,
        "session": _v2427_session(at),
        "scenarios": by_delay,
    }


def _v2436_study_signature(request):
    # Fixed strategy, no risk of mixing incompatible research settings.
    settings = {
        "market_mode": request.market_mode,
        "sampling": request.sampling,
        "candles_requested": request.candles,
        "cron_utc_minute_offset": request.cron_utc_minute_offset,
        "cooldown_minutes": request.cooldown_minutes,
        "reference_expiry_minutes": 5,
        "variant_definitions": "v2435_frozen",
        "delay_minutes": list(V2436_DELAY_MINUTES),
        "adverse_pips": list(V2436_ADVERSE_PIPS),
    }
    raw = _v2436_json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return _v2436_hashlib.sha256(raw.encode()).hexdigest()[:24]


def run_v2436_execution_validation(req: V2436ExecutionValidationRequest, *, history_override=None):
    """One 4-series fetch at most, single decision pass via v2.4.35 engine."""
    pair = req.pair.strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    if req.cohort == "holdout" and req.history_end_utc is None:
        raise HTTPException(status_code=422, detail="Holdout requires explicit history_end_utc")
    capture = {}
    baseline = run_v2435_m5_quality(
        pair=pair, candle_count=req.candles, market_mode=req.market_mode,
        cron_offset=req.cron_utc_minute_offset, cooldown=req.cooldown_minutes,
        sampling=req.sampling, history_end_utc=req.history_end_utc,
        history_override=history_override, capture=capture,
    )
    m1 = capture["m1"]
    first, last = baseline["evaluated_first_utc"], baseline["evaluated_last_utc"]
    if not first or not last:
        raise HTTPException(status_code=422, detail="No eligible historical evaluations")
    summary = {}
    for variant in V2435_M5_VARIANTS:
        events = capture["events_by_variant"][variant]
        rows = [_v2436_event_record(event, m1, pair) for event in events]
        # No re-cooldown inside a group: use globally selected events.
        by_direction = {
            direction: _v2436_group([r for r in rows if r["direction"] == direction])
            for direction in ("CALL", "PUT")
        }
        by_session = {
            session: _v2436_group([r for r in rows if r["session"] == session])
            for session in (
                "asia_tokyo", "london_only", "new_york_only",
                "london_new_york_overlap", "outside_named_sessions",
            )
        }
        by_scenario = {
            str(delay): {
                str(pip): _v2436_group(rows, delay_minutes=delay, adverse_pips=pip)
                for pip in V2436_ADVERSE_PIPS
            }
            for delay in V2436_DELAY_MINUTES
        }
        reference = baseline["variants"][variant]["five_minute_cooldown"]
        primary = by_scenario["0"]["0.0"]
        for key in ("resolved", "wins", "losses", "draws"):
            if primary[key] != reference[key]:
                raise HTTPException(status_code=502, detail={
                    "code": "V2436_REFERENCE_REPLAY_MISMATCH", "variant": variant,
                    "field": key, "reference": reference[key], "observed": primary[key],
                })
        # Never persist raw price, full trade history or API credentials.
        summary[variant] = {
            "candidates_after_global_cooldown": len(events),
            "scenario_results": by_scenario,
            "directions_at_0m_0pips": by_direction,
            "sessions_at_0m_0pips": by_session,
            "matches_v2435_exact_5min_reference": True,
        }
    signature = _v2436_study_signature(req)
    # Same pair, settings and historical time period = one study, regardless
    # of user-selected cohort. Prevent a re-run from relabelling exploration.
    fingerprint = "|".join((pair, signature, str(first), str(last)))
    run_id = _v2436_hashlib.sha256(fingerprint.encode()).hexdigest()[:32]
    return make_json_safe({
        "version": VERSION,
        "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "run_id": run_id,
        "study_signature": signature,
        "pair": pair,
        "cohort": req.cohort,
        "market_mode": req.market_mode,
        "sampling": req.sampling,
        "candles_requested": req.candles,
        "history_end_utc_requested": baseline["history_end_utc_requested"],
        "window_start_utc": first,
        "window_end_utc": last,
        "evaluated": baseline["evaluated"],
        "cron_utc_minute_offset": req.cron_utc_minute_offset,
        "cooldown_minutes": req.cooldown_minutes,
        "reference_expiry_minutes": 5,
        "historical_delay_minutes": list(V2436_DELAY_MINUTES),
        "between_windows_embargo_minutes": V2436_EMBARGO_MINUTES,
        "adverse_entry_pips": list(V2436_ADVERSE_PIPS),
        "variants": summary,
        "additional_twelvedata_calls_on_paper_scan": 0,
        "provider_calls_if_manual": 4 if history_override is None else 0,
        "same_decision_events_as_v2435": True,
        "no_future_candles_in_decisions": baseline["no_future_candles_in_decision"],
        "latency_provenance": {
            "historical_entry_delay": "SIMULATED_INTEGER_MINUTE_M1_CLOSE_NOT_REAL_LATENCY",
            "server_request_to_signal": "ONLY_FROM_SEPARATE_OBSERVED_PAPER_SCAN_ROUTE",
            "broker_quote_or_settlement": "NOT_AVAILABLE",
        },
        "warnings": [
            "Historical entry delays of 0, 1 and 2 minutes are scenario proxies, not actual network latency.",
            "Minute OHLC cannot resolve 1-59-second slippage or exact broker 5-minute settlement.",
            "Simulated delayed entry shifts the exact five-minute exit; it does not revise the earlier decision.",
            "A user-labelled holdout is not guaranteed independently pre-registered.",
            "A 70/30 split on one period is not external validation; use non-overlapping future windows.",
            "Historical cross-pair observations may correlate; 30 trades do not prove profitability.",
            "No order execution, no change to /api/paper/scan or cron.",
        ],
    })


def _v2436_persist_run(report):
    _paper_require_storage_config()
    with _paper_db() as conn:
        _paper_exec(conn, V2436_RUNS_DDL)
        found = _paper_exec(conn,
            "SELECT cohort, report_json FROM v2436_validation_runs WHERE run_id = ?",
            (report["run_id"],)).fetchone()
        if found is not None:
            old = _v2436_json.loads(found["report_json"])
            if old.get("variants") != report.get("variants"):
                return {"status": "EXISTING_WINDOW_DIFFERENT_RESULTS_NOT_OVERWRITTEN",
                        "original_cohort": found["cohort"],
                        "reason": "Provider candle revision or study code difference; compare reports manually"}
            return {"status": "ALREADY_STORED_IDENTICAL_WINDOW", "original_cohort": found["cohort"]}
        _paper_exec(conn, """INSERT INTO v2436_validation_runs (
            run_id, pair, cohort, study_signature, window_start_utc,
            window_end_utc, captured_at_utc, report_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id) DO NOTHING""",
            (report["run_id"], report["pair"], report["cohort"],
             report["study_signature"], report["window_start_utc"],
             report["window_end_utc"], pd.Timestamp.now(tz="UTC").isoformat(),
             _v2436_json.dumps(report, ensure_ascii=False, allow_nan=False)),
        )
    return {"status": "PERSISTED_APPEND_ONLY"}


def _v2436_interval_overlap(a, b):
    # Even disjoint decision-time windows can share M1 exit information.
    # Embargo >= maximum delay (2m) + full 5m expiry, in both directions.
    guard = pd.Timedelta(minutes=V2436_EMBARGO_MINUTES)
    a_start, a_end = pd.Timestamp(a["window_start_utc"]), pd.Timestamp(a["window_end_utc"])
    b_start, b_end = pd.Timestamp(b["window_start_utc"]), pd.Timestamp(b["window_end_utc"])
    return a_start <= b_end + guard and b_start <= a_end + guard


def _v2436_cached_summary(reports, *, pair=None):
    """Only non-overlapping, same-pair, same-cohort, same-parameter runs aggregate."""
    reports = [r for r in reports if pair is None or r["pair"] == pair]
    reports = sorted(reports, key=lambda r: (r["pair"], r["study_signature"],
                                              r["window_start_utc"], r["run_id"]))
    annotated = []
    pool = {}  # (pair, study signature, cohort) -> accepted nonoverlapping windows
    # Compare holdouts against ALL exploratory windows, irrespective of the
    # historical order or insertion sequence.
    exploratory = {}
    for original in reports:
        if original["cohort"] == "exploratory":
            exploratory.setdefault((original["pair"], original["study_signature"]), []).append(original)
    for r in reports:
        key = (r["pair"], r["study_signature"], r["cohort"])
        chosen = pool.setdefault(key, [])
        overlap = any(_v2436_interval_overlap(r, previous) for previous in chosen)
        exploration_windows = exploratory.get((r["pair"], r["study_signature"]), [])
        holdout_separate = (
            not any(_v2436_interval_overlap(r, x) for x in exploration_windows)
            if r["cohort"] == "holdout" and exploration_windows else None
        )
        # Overlapping holdout is descriptive, NEVER validation evidence.
        holdout_disqualified = r["cohort"] == "holdout" and holdout_separate is False
        if not overlap and not holdout_disqualified:
            chosen.append(r)
        annotated.append({
            "run_id": r["run_id"], "pair": r["pair"], "cohort": r["cohort"],
            "study_signature": r["study_signature"],
            "window_start_utc": r["window_start_utc"],
            "window_end_utc": r["window_end_utc"],
            "excluded_from_aggregate_due_to_overlap": overlap or holdout_disqualified,
            "excluded_due_to_exploratory_holdout_overlap": holdout_disqualified,
            "holdout_nonoverlap_with_any_exploratory": holdout_separate,
            "reference_cooldown": r["variants"]["m5_ema_joint_v2434_reference"]["scenario_results"]["0"]["0.0"],
        })
    aggregates = {}
    for (p, sig, cohort), chosen in pool.items():
        key = f"{p}|{cohort}|{sig}"
        variants = {}
        for name in V2435_M5_VARIANTS:
            comparisons = {}
            for delay in V2436_DELAY_MINUTES:
                by_pip = {}
                for pip in V2436_ADVERSE_PIPS:
                    parts = [r["variants"][name]["scenario_results"][str(delay)][str(pip)]
                             for r in chosen]
                    wins = sum(x["wins"] for x in parts)
                    losses = sum(x["losses"] for x in parts)
                    draws = sum(x["draws"] for x in parts)
                    stakes = wins + losses + draws
                    net = round(0.8*wins-losses, 4)
                    by_pip[str(pip)] = {
                        "wins": wins, "losses": losses, "draws": draws,
                        "resolved": stakes,
                        "unresolved_exact_m1": sum(x["unresolved_exact_m1"] for x in parts),
                        "win_rate_excluding_draws_percent": round(100*wins/(wins+losses),2) if wins+losses else None,
                        "model_net_stake_units_at_80pct": net,
                        "model_return_on_resolved_stakes_percent_at_80pct": round(100*net/stakes,2) if stakes else None,
                        "low_sample_under_30": stakes < 30,
                    }
                comparisons[str(delay)] = by_pip
            variants[name] = {"scenarios": comparisons}
        aggregates[key] = {
            "pair": p, "cohort": cohort, "study_signature": sig,
            "nonoverlapping_windows": len(chosen), "variants": variants,
        }
    return {
        "version": VERSION, "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "source": "PERSISTED_HISTORICAL_VALIDATION_NO_PROVIDER_CALLS",
        "requested_pair": pair, "stored_runs": len(annotated),
        "between_windows_embargo_minutes": V2436_EMBARGO_MINUTES,
        "runs": annotated, "comparable_nonoverlapping_aggregates": aggregates,
        "additional_twelvedata_calls": 0,
        "warnings": [
            "Aggregates separate cohorts, pairs and study settings; windows with <=7min boundary gaps are excluded.",
            "Study signatures and chronology do not prove preregistration or independent trade outcomes.",
            "Holdout overlap check requires exploratory runs of the same pair and settings; label alone does not prove independence.",
            "A run with no matching exploratory history cannot be claimed externally validated.",
            "No live broker quotes or seconds-scale historical fills are present.",
        ],
    }


@app.post("/api/backtest/research/execution-validation-5", dependencies=[Depends(_paper_auth)])
def v2436_execution_validation(req: V2436ExecutionValidationRequest):
    """Explicit manual only: four OHLC calls, existing 7/min budget and lock."""
    if not _TD_LIVE_SCAN_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail={
            "code": "RESEARCH_OR_SCAN_BUSY",
            "message": "Another scan or research run is already active",
        }, headers={"Retry-After": "15"})
    try:
        _td_claim_credits(TD_LIVE_SCAN_COST, reserve_only=True)
        report = run_v2436_execution_validation(req)
        try:
            report["storage"] = _v2436_persist_run(report)
        except Exception:
            logger.exception("v2.4.36 validation storage failure")
            report["storage"] = {"status": "UNAVAILABLE_RESULTS_NOT_SAVED"}
        return report
    finally:
        _TD_LIVE_SCAN_LOCK.release()


@app.get("/api/backtest/research/validation-runs", dependencies=[Depends(_paper_auth)])
def v2436_validation_runs(pair: str | None = Query(default=None)):
    """Persistent, append-only research summaries. Zero TwelveData calls."""
    if pair is not None:
        pair = pair.strip().upper()
        if pair not in ALLOWED_PAIRS:
            raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    with _paper_db() as conn:
        _paper_exec(conn, V2436_RUNS_DDL)
        found = _paper_exec(conn, """SELECT report_json FROM v2436_validation_runs
            ORDER BY window_start_utc ASC, run_id ASC LIMIT 201""").fetchall()
    if len(found) > 200:
        raise HTTPException(status_code=422, detail="More than 200 runs; export or archive studies before aggregation")
    reports = [_v2436_json.loads(row["report_json"]) for row in found]
    return _v2436_cached_summary(reports, pair=pair)


def _v2436_percentiles(values):
    # Finite non-negative server-side timings only; no synthetic timestamps.
    vals = sorted(float(x) for x in values if x is not None and math.isfinite(float(x)) and float(x) >= 0)
    if not vals:
        return {"observations": 0, "p50_seconds": None, "p90_seconds": None, "max_seconds": None}
    def nearest(p):
        return round(vals[max(0, math.ceil(p * len(vals)) - 1)], 3)
    return {"observations": len(vals), "p50_seconds": nearest(.5),
            "p90_seconds": nearest(.9), "max_seconds": round(vals[-1], 3)}


def _v2436_server_timing_from_rows(rows, hours, *, truncated=False):
    """Observed server HTTP receipt -> signal-analysis finish, not broker fill.

    The legacy signal_available_at_utc is a M1 candle CLOSE boundary,
    not a completed signal. NEVER compute wall time against it.
    """
    processed = 0
    receipt_to_scan_done, pipeline_ms, slot_offsets, signal_ages = [], [], [], []
    fresh, stale, no_http_receipt = 0, 0, 0
    statuses = {}
    for row in rows:
        r = dict(row)
        processed += 1
        status = str(r.get("result_status") or "UNKNOWN")
        statuses[status] = statuses.get(status, 0) + 1
        fresh += int(r.get("freshness_status") == "FRESH")
        stale += int(r.get("freshness_status") == "STALE")
        age = r.get("signal_age_seconds")
        if age is not None and isinstance(age, (int, float)):
            signal_ages.append(age)
        payload = _paper_parse_diagnostic_payload(r.get("last_candles_json"))
        pipeline = payload.get("_v2419_live_pipeline") or {}
        audit = (pipeline.get("request_timing_audit_v2430") or {}) if isinstance(pipeline, dict) else {}
        if not isinstance(audit, dict) or not audit.get("http_application_received_at_utc"):
            no_http_receipt += 1
            continue
        try:
            receipt = pd.Timestamp(audit["http_application_received_at_utc"])
            finished = pd.Timestamp(audit["scan_call_finished_at_utc"]) if audit.get("scan_call_finished_at_utc") else None
            if receipt.tzinfo is None:
                no_http_receipt += 1
                continue
            if finished is not None and finished.tzinfo is not None:
                receipt_to_scan_done.append((finished-receipt).total_seconds())
            if audit.get("provider_pipeline_wall_ms") is not None:
                pipeline_ms.append(float(audit["provider_pipeline_wall_ms"]))
            if audit.get("seconds_after_inferred_5min_slot") is not None:
                slot_offsets.append(float(audit["seconds_after_inferred_5min_slot"]))
        except (TypeError, ValueError):
            no_http_receipt += 1
    # Milliseconds are converted to seconds; the raw per-scan sample was
    # captured in the existing original scan, NOT by a new provider call.
    return {
        "version": VERSION, "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "source": "OBSERVED_PERSISTED_SERVER_PAPER_SCANS_NO_PROVIDER_CALLS",
        "window_hours": hours, "scans_examined": processed,
        "truncated_to_safety_limit": bool(truncated),
        "fresh_scans": fresh, "stale_scans": stale,
        "status_counts": statuses,
        "without_v2430_http_receipt_metadata": no_http_receipt,
        "observed_http_receipt_to_scan_finish": _v2436_percentiles(receipt_to_scan_done),
        "observed_provider_pipeline_duration": _v2436_percentiles([v/1000 for v in pipeline_ms]),
        "http_receipt_offset_from_inferred_cron_slot": _v2436_percentiles(slot_offsets),
        "observed_m1_age_at_paper_freshness_gate": _v2436_percentiles(signal_ages),
        "negative_m1_age_not_yet_closed": sum(a < 0 for a in signal_ages),
        "additional_twelvedata_calls": 0,
        "warnings": [
            "The true HTTP arrival comes from v2430 audit metadata; scanned_at_utc is written AFTER processing.",
            "signal_available_at_utc is the CLOSED M1 boundary, not when processing completes.",
            "scan_call_finished_at_utc is before optional post-analysis paper processing and DB logging.",
            "Inferred cron slot offset is NOT a verified cron send timestamp.",
            "Provider publication time, network queuing, user click, broker quotes and settlement are unobserved.",
            "Observed signal age is at the paper gate and cannot be treated as actual broker fill delay.",
        ],
    }


@app.get("/api/backtest/research/server-timing", dependencies=[Depends(_paper_auth)])
def v2436_server_timing(hours: int = Query(default=24, ge=1, le=168),
                        pair: str | None = Query(default=None)):
    """Read-only latency observations from persisted paper scans."""
    if pair is not None:
        pair = pair.strip().upper()
        if pair not in ALLOWED_PAIRS:
            raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    _paper_initialize()
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=hours)
    with _paper_db() as conn:
        if pair:
            rows = _paper_exec(conn, """SELECT result_status, freshness_status,
                signal_age_seconds, last_candles_json
                FROM paper_scan_runs WHERE scanned_at_utc >= ? AND pair = ?
                ORDER BY scanned_at_utc DESC LIMIT 3001""",
                (cutoff.isoformat(), pair)).fetchall()
        else:
            rows = _paper_exec(conn, """SELECT result_status, freshness_status,
                signal_age_seconds, last_candles_json
                FROM paper_scan_runs WHERE scanned_at_utc >= ?
                ORDER BY scanned_at_utc DESC LIMIT 3001""",
                (cutoff.isoformat(),)).fetchall()
    return _v2436_server_timing_from_rows(rows[:3000], hours, truncated=len(rows)>3000)

# =============================================================
# v2.4.37 — PASSIVE OBSERVED TIMING FORENSICS FOR PAPER SCANS
# =============================================================
# NO retries, network calls, changes to live analysis, threshold, clock
# used by the freshness gate, cron, strategy decisions, or expiry.
# Only append bounded metadata to the ALREADY EXISTING paper scan JSON.

from collections import Counter as _v2437_Counter


def _v2437_timestamp(value):
    """Parse only explicitly timezone-aware timestamps; no guessed UTC."""
    if value is None or value == "":
        return None
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            return None
        return timestamp.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return None


def _v2437_delta_seconds(first, second):
    a, b = _v2437_timestamp(first), _v2437_timestamp(second)
    if a is None or b is None:
        return None
    return round(float((b - a).total_seconds()), 3)


def _v2437_observed_scheduler_claim(received):
    """Optional external header is caller-declared and cannot verify cron delivery.

    Never accept a future claim or claim older than 15 minutes as usable for
    an illustrative interval. This does not authenticate clock quality.
    """
    raw = _v2437_scheduler_claim.get()
    if not raw:
        return {"present": False, "provenance": "NO_SCHEDULER_SEND_INSTRUMENTATION",
                "claimed_send_utc": None, "claimed_send_to_server_receipt_seconds": None,
                "verified_cron_send": False}
    claimed = _v2437_timestamp(raw)
    delta = _v2437_delta_seconds(claimed, received) if claimed is not None else None
    plausible = delta is not None and 0 <= delta <= 900
    return {
        "present": True,
        "provenance": "CALLER_SUPPLIED_HEADER_NOT_INDEPENDENTLY_VERIFIED",
        "claimed_send_utc": claimed.isoformat() if plausible else None,
        "claimed_send_to_server_receipt_seconds": delta if plausible else None,
        "verified_cron_send": False,
        "validation": "PLAUSIBLE_UNVERIFIED" if plausible else "INVALID_OR_CLOCK_SKEW_OR_TOO_OLD",
    }


def _v2437_build_scan_audit(timing, status):
    """Explain a persisted scan using ONLY source timestamps already captured.

    Classification is based on the *existing* final paper decision and its
    original v2432 audit; provider M1 diagnostics are contextual, never proof
    that the provider caused a late/stale decision.
    """
    timing = timing if isinstance(timing, dict) else {}
    pipeline = timing.get("live_pipeline") or {}
    if not isinstance(pipeline, dict):
        pipeline = {}
    request = pipeline.get("request_timing_audit_v2430") or {}
    preflight = pipeline.get("paper_preflight_v2433") or {}
    stale = pipeline.get("stale_cause_audit_v2432") or {}
    if not isinstance(request, dict): request = {}
    if not isinstance(preflight, dict): preflight = {}
    if not isinstance(stale, dict): stale = {}

    receive = _v2437_timestamp(request.get("http_application_received_at_utc")
                               or preflight.get("request_received_utc"))
    now = pd.Timestamp.now(tz="UTC")
    receipt_iso = receive.isoformat() if receive is not None else None
    slot = receive.floor("5min") if receive is not None else None
    # Use original explicit audit for decisions; do not recompute a freshness gate.
    if status == "SCAN_BUSY":
        cause, evidence = "SCAN_LOCK_BUSY", "SCAN_BUSY_RESULT_STATUS"
    elif status == "API_RATE_LIMITED":
        cause, evidence = "PROVIDER_OR_LOCAL_CREDIT_LIMIT", "API_RATE_LIMITED_RESULT_STATUS"
    elif status == "STALE_SKIPPED":
        if preflight.get("decision") == "SKIP_NO_PROVIDER_CALLS":
            cause, evidence = "PREFLIGHT_LATE_HTTP_RECEIPT", "PAPER_PREFLIGHT_V2433"
        elif stale.get("primary_cause"):
            cause = str(stale["primary_cause"])
            evidence = "EXISTING_V2432_PAPER_GATE_AUDIT"
        else:
            cause, evidence = "STALE_REASON_NOT_INSTRUMENTED", "RESULT_STATUS_ONLY"
    elif status in ("WAIT", "CAPTURED", "ALREADY_CAPTURED", "SIGNAL_OBSERVED"):
        cause, evidence = "NOT_REJECTED_BY_PAPER_TIMING", "SCAN_RESULT_STATUS"
    else:
        cause, evidence = "OTHER_SCAN_STATUS", "RESULT_STATUS_ONLY"

    rate = timing.get("rate_limit_audit") or {}
    if not isinstance(rate, dict): rate = {}
    rate_reason = (str(rate.get("reason_code") or "UNKNOWN")
                   if status in ("API_RATE_LIMITED", "SCAN_BUSY") else None)
    rate_scope = ("UPSTREAM_REPORTED_429" if (rate_reason or "").startswith("UPSTREAM_")
                  else "LOCAL_PROCESS_BUDGET" if (rate_reason or "").startswith("LOCAL_")
                  else "UNKNOWN") if status == "API_RATE_LIMITED" else None

    # Successful scans store the fetches nested in live_pipeline. Rejected scans
    # may store it outside that tree. Neither path adds a provider request.
    fetch_audit = pipeline.get("market_data_fetch_audit_v2431") or timing.get("market_data_fetch_audit_v2431") or {}
    fetches = fetch_audit.get("fetches") or [] if isinstance(fetch_audit, dict) else []
    m1_fetches = [x for x in fetches if isinstance(x, dict) and x.get("interval") == "1min"]
    m1 = m1_fetches[-1] if m1_fetches else {}
    m1_details = (timing.get("candles") or {}).get("1min") or {}
    if not isinstance(m1_details, dict): m1_details = {}
    provider = m1_details.get("provider_diagnostics") or {}
    if not isinstance(provider, dict): provider = {}
    m1_expected = m1.get("expected_closed_open_utc") or provider.get("expected_latest_closed_open_utc")
    m1_last_usable = m1.get("filtered_latest_open_utc") or provider.get("filtered_latest_open_utc")
    m1_last_raw = m1.get("raw_latest_open_utc") or provider.get("raw_latest_open_utc")
    m1_diagnosis = m1.get("diagnosis") or provider.get("diagnosis")
    m1_refresh = m1_details.get("m1_refresh") or {}
    if not isinstance(m1_refresh, dict):
        m1_refresh = {}

    age = timing.get("signal_age_seconds")
    if not isinstance(age, (int, float)) or isinstance(age, bool) or not math.isfinite(age):
        age = None
    last_closed = request.get("last_closed_m1_open_utc")
    if last_closed is None and timing.get("signal_available_at_utc"):
        avail = _v2437_timestamp(timing.get("signal_available_at_utc"))
        last_closed = (avail - pd.Timedelta(minutes=1)).isoformat() if avail is not None else None
    now_iso = now.isoformat()
    return {
        "schema": "timing_diagnostics_v2437",
        "scan_status": status,
        "classified_cause": cause,
        "classification_evidence": evidence,
        "http_receipt_observed_utc": receipt_iso,
        "inferred_schedule_slot_utc": slot.isoformat() if slot is not None else None,
        "http_receipt_offset_from_inferred_slot_seconds":
            round((receive-slot).total_seconds(), 3) if slot is not None else None,
        "schedule_slot_verified": False,
        "optional_scheduler_send": _v2437_observed_scheduler_claim(receipt_iso),
        "timeline_utc": {
            "snapshot_ready": (pipeline.get("m1_scan_start_sync_v2429") or {}).get("snapshot_ready_at_utc"),
            "lock_attempt": request.get("lock_attempt_at_utc"),
            "provider_pipeline_start": request.get("provider_pipeline_started_at_utc"),
            "scan_analysis_finish": request.get("scan_call_finished_at_utc"),
            "paper_freshness_gate": stale.get("paper_gate_observed_at_utc") or timing.get("observed_at_utc"),
            "diagnostics_pre_db_insert": now_iso,
        },
        "phase_durations_seconds": {
            "receipt_to_snapshot_ready": _v2437_delta_seconds(receipt_iso, (pipeline.get("m1_scan_start_sync_v2429") or {}).get("snapshot_ready_at_utc")),
            "receipt_to_lock_attempt": _v2437_delta_seconds(receipt_iso, request.get("lock_attempt_at_utc")),
            "lock_attempt_to_provider_start": _v2437_delta_seconds(request.get("lock_attempt_at_utc"), request.get("provider_pipeline_started_at_utc")),
            "provider_pipeline": _v2437_delta_seconds(request.get("provider_pipeline_started_at_utc"), request.get("scan_call_finished_at_utc")),
            "analysis_finish_to_paper_freshness_gate": _v2437_delta_seconds(request.get("scan_call_finished_at_utc"), stale.get("paper_gate_observed_at_utc") or timing.get("observed_at_utc")),
            "http_receipt_to_paper_freshness_gate": _v2437_delta_seconds(receipt_iso, stale.get("paper_gate_observed_at_utc") or timing.get("observed_at_utc")),
        },
        "m1": {
            "analysis_expected_closed_open_utc": m1_expected,
            "raw_latest_open_utc": m1_last_raw,
            "filtered_latest_open_utc": m1_last_usable,
            "selected_closed_open_utc": last_closed,
            "provider_diagnosis_context_only": m1_diagnosis,
            "attempts_observed": len(m1_fetches),
            "raw_expected_available": m1.get("raw_has_expected_closed_bar", provider.get("raw_has_expected_closed_bar")),
            "expected_minus_filtered_open_seconds": _v2437_delta_seconds(m1_last_usable, m1_expected),
            "first_gate_age_seconds": stale.get("analysis_gate_age_seconds"),
            "paper_gate_age_seconds": age,
            "analysis_gate_status": stale.get("analysis_gate_status"),
            "paper_gate_check": stale.get("paper_gate_check"),
            "m1_refresh_stop_reason": m1_refresh.get("stop_reason") or (timing.get("live_pipeline") or {}).get("m1_refresh_stop_reason"),
            "paper_age_limit_seconds": PAPER_MAX_SIGNAL_AGE_SECONDS,
        },
        "rate_limit": {
            "reason_code": rate_reason,
            "origin_evidence": rate_scope,
            "retry_after_seconds": rate.get("retry_after_seconds") if status in ("API_RATE_LIMITED", "SCAN_BUSY") else None,
            "local_minute_used": rate.get("local_minute_used") if status == "API_RATE_LIMITED" else None,
            "local_minute_budget": rate.get("local_minute_budget") if status == "API_RATE_LIMITED" else None,
            "local_day_used": rate.get("local_day_used") if status == "API_RATE_LIMITED" else None,
            "local_day_limit": rate.get("local_day_limit") if status == "API_RATE_LIMITED" else None,
        },
        "provider_publication_at_utc": None,
        "broker_execution_at_utc": None,
        "broker_price": None,
        "no_provider_calls": True,
        "no_change_to_signal_or_freshness_gates": True,
    }


def _v2437_enrich_paper_timing(timing, status):
    """Append a diagnostic only; never re-evaluate a candle or reject a scan."""
    original = timing if isinstance(timing, dict) else {}
    updated = dict(original)
    pipeline = updated.get("live_pipeline") or {}
    pipeline = dict(pipeline) if isinstance(pipeline, dict) else {}
    pipeline["timing_diagnostics_v2437"] = _v2437_build_scan_audit(updated, status)
    updated["live_pipeline"] = pipeline
    return updated


def _v2437_summary_from_rows(rows, hours, *, truncated=False, recent_limit=12):
    """Aggregate persisted scan evidence, excluding uninstru­mented legacy rows."""
    statuses = _v2437_Counter()
    reasons = _v2437_Counter()
    rate_codes = _v2437_Counter()
    rate_scopes = _v2437_Counter()
    provider_diagnoses = _v2437_Counter()
    receipt_buckets = _v2437_Counter()
    scheduler_claims = _v2437_Counter()
    phases = {}
    m1_lags = []
    ages = []
    negative_paper_ages = 0
    legacy = 0
    fresh = 0
    stale = 0
    recent = []
    for row in rows:
        r = dict(row)
        status = str(r.get("result_status") or "UNKNOWN")
        statuses[status] += 1
        payload = _paper_parse_diagnostic_payload(r.get("last_candles_json"))
        pipeline = payload.get("_v2419_live_pipeline") or {}
        audit = pipeline.get("timing_diagnostics_v2437") if isinstance(pipeline, dict) else None
        if not isinstance(audit, dict) or audit.get("schema") != "timing_diagnostics_v2437":
            legacy += 1
            continue
        fresh += int(r.get("freshness_status") == "FRESH")
        stale += int(r.get("freshness_status") == "STALE")
        reasons[str(audit.get("classified_cause") or "UNCLASSIFIED")] += 1
        rate = audit.get("rate_limit") or {}
        if status == "API_RATE_LIMITED":
            rate_codes[str(rate.get("reason_code") or "UNKNOWN")] += 1
            rate_scopes[str(rate.get("origin_evidence") or "UNKNOWN")] += 1
        m1 = audit.get("m1") or {}
        if m1.get("provider_diagnosis_context_only"):
            provider_diagnoses[str(m1["provider_diagnosis_context_only"])] += 1
        lag = m1.get("expected_minus_filtered_open_seconds")
        if isinstance(lag, (int, float)) and math.isfinite(lag):
            m1_lags.append(float(lag))
        age = m1.get("paper_gate_age_seconds")
        if isinstance(age, (int, float)) and math.isfinite(age):
            ages.append(float(age))
            if age < 0:
                negative_paper_ages += 1
        offset = audit.get("http_receipt_offset_from_inferred_slot_seconds")
        if isinstance(offset, (int, float)) and math.isfinite(offset):
            receipt_buckets["0_30s" if offset < 30 else "30_60s" if offset < 60 else "60s_or_more"] += 1
        else:
            receipt_buckets["NO_OBSERVED_HTTP_RECEIPT"] += 1
        claimed = audit.get("optional_scheduler_send") or {}
        scheduler_claims[str(claimed.get("validation") or "ABSENT")] += 1
        for name, val in (audit.get("phase_durations_seconds") or {}).items():
            if isinstance(val, (int, float)) and math.isfinite(val) and val >= 0:
                phases.setdefault(name, []).append(float(val))
        if len(recent) < recent_limit:
            recent.append({"scan_id":r.get("id"), "pair":r.get("pair"),
                           "scan_status":status, "logged_at_utc":r.get("scanned_at_utc"),
                           "cause":audit.get("classified_cause"),
                           "receipt_utc":audit.get("http_receipt_observed_utc"),
                           "inferred_slot_offset_seconds":offset,
                           "m1_diagnosis":m1.get("provider_diagnosis_context_only"),
                           "m1_expected_minus_filtered_seconds":lag,
                           "m1_paper_age_seconds":age,
                           "rate_limit_reason":rate.get("reason_code"),
                           "phases_seconds":audit.get("phase_durations_seconds")})
    return {
        "version": VERSION, "mode": "RESEARCH_ONLY_NO_EXECUTION",
        "source": "PERSISTED_PAPER_SCAN_V2437_PASSIVE_DIAGNOSTICS",
        "window_hours": hours, "scans_examined":len(rows),
        "audited_v2437":len(rows)-legacy, "older_without_v2437":legacy,
        "truncated_to_safety_limit": bool(truncated),
        "all_scan_status_counts":dict(statuses),
        "v2437_fresh_scans":fresh, "v2437_stale_scans":stale,
        "v2437_classified_causes":dict(reasons),
        "api_rate_limit_reason_codes":dict(rate_codes),
        "api_rate_limit_origin_evidence":dict(rate_scopes),
        "provider_m1_diagnoses_context_not_causality":dict(provider_diagnoses),
        "http_receipt_offsets_from_inferred_cron_slot":dict(receipt_buckets),
        "optional_scheduler_claim_quality":dict(scheduler_claims),
        "phase_durations_seconds":{name:_v2436_percentiles(values) for name,values in phases.items()},
        "m1_expected_minus_filtered_seconds":_v2436_percentiles(m1_lags),
        "m1_paper_gate_age_seconds":_v2436_percentiles(ages),
        "negative_not_yet_closed_m1_paper_age_count":negative_paper_ages,
        "recent_examples":recent,
        "additional_twelvedata_calls":0,
        "warnings":[
            "Only scans made after deploying v2.4.37 have v2437 evidence; older scans are shown in status totals but excluded from v2437 cause metrics.",
            "Cron slot is inferred from the server HTTP receipt; cron-job.org trigger time and network/Render queueing cannot be inferred without scheduler-side instrumentation.",
            "Optional X-Scheduler-Sent-At-UTC is caller-supplied and unverified; never interpret it as an authoritative cron timestamp.",
            "Provider M1 diagnosis is context, not proof that stale scans were caused by a provider outage.",
            "No broker quote, broker execution or provider publication timestamp is observed.",
            "Freshness guard, retry rules, scan strategy and 5-minute research expiry are unchanged.",
        ],
    }


@app.get("/api/backtest/research/timing-diagnostics", dependencies=[Depends(_paper_auth)])
def v2437_timing_diagnostics(hours: int = Query(default=24, ge=1, le=168),
                             pair: str | None = Query(default=None),
                             recent_limit: int = Query(default=12, ge=0, le=50)):
    """Read-only analysis of observed server timestamps and original gate causes."""
    if pair is not None:
        pair = pair.strip().upper()
        if pair not in ALLOWED_PAIRS:
            raise HTTPException(status_code=400, detail="Unsupported Forex pair")
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        if pair:
            rows = _paper_exec(conn, """SELECT id,pair,scanned_at_utc,result_status,freshness_status,
              last_candles_json FROM paper_scan_runs
              WHERE scanned_at_utc>=? AND pair=? ORDER BY scanned_at_utc DESC LIMIT 5001""",
              (cutoff,pair)).fetchall()
        else:
            rows = _paper_exec(conn, """SELECT id,pair,scanned_at_utc,result_status,freshness_status,
              last_candles_json FROM paper_scan_runs
              WHERE scanned_at_utc>=? ORDER BY scanned_at_utc DESC LIMIT 5001""",
              (cutoff,)).fetchall()
    return make_json_safe(_v2437_summary_from_rows(rows[:5000],hours,
                                                  truncated=len(rows)>5000,
                                                  recent_limit=recent_limit))


@app.get("/api/backtest/research/timing-diagnostics/recent", dependencies=[Depends(_paper_auth)])
def v2437_timing_recent(limit: int = Query(default=15,ge=1,le=50),
                        pair: str | None = Query(default=None)):
    """Detailed per-scan provenance; only previously saved paper diagnostics."""
    if pair is not None:
        pair=pair.strip().upper()
        if pair not in ALLOWED_PAIRS:
            raise HTTPException(status_code=400,detail="Unsupported Forex pair")
    _paper_initialize()
    # Include legacy rows but clearly distinguish which cannot be diagnosed.
    with _paper_db() as conn:
        if pair:
            rows=_paper_exec(conn,"""SELECT id,pair,scanned_at_utc,result_status,last_candles_json
                FROM paper_scan_runs WHERE pair=? ORDER BY scanned_at_utc DESC LIMIT ?""",
                (pair,limit)).fetchall()
        else:
            rows=_paper_exec(conn,"""SELECT id,pair,scanned_at_utc,result_status,last_candles_json
                FROM paper_scan_runs ORDER BY scanned_at_utc DESC LIMIT ?""",
                (limit,)).fetchall()
    out=[]
    for row in rows:
        record=dict(row)
        payload=_paper_parse_diagnostic_payload(record.get("last_candles_json"))
        pipeline=payload.get("_v2419_live_pipeline") or {}
        audit=pipeline.get("timing_diagnostics_v2437") if isinstance(pipeline,dict) else None
        out.append({"scan_id":record.get("id"),"pair":record.get("pair"),
                    "status":record.get("result_status"),
                    "logged_at_utc":record.get("scanned_at_utc"),
                    "timing_diagnostics_v2437":audit if isinstance(audit,dict) else None,
                    "legacy_without_v2437":not isinstance(audit,dict)})
    return {"version":VERSION,"mode":"RESEARCH_ONLY_NO_EXECUTION",
            "source":"PERSISTED_PAPER_SCANS_NO_PROVIDER_CALLS",
            "scans":out,"additional_twelvedata_calls":0}


# =============================================================
# v2.4.38 — READ-ONLY TIMING OPTIMISATION RESEARCH
# =============================================================
# All findings below are based on persisted v2.4.37 audit metadata.
# No changes to paper scan / cron / providers / scoring / freshness gates.
# A hypothetical earlier arrival is a fixed-observation sensitivity check,
# NEVER a replay of actual TwelveData publication or scheduler delivery.

_V2438_SHIFTS_SECONDS = (2, 5, 10)
_V2438_REASONABLE_RECEIPT_RANGE = (0, 300)  # inferred 5-minute slot only


def _v2438_finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _v2438_overrun_bucket(excess):
    """Exclusive zero, inclusive bucket ceilings, in seconds."""
    n = _v2438_finite_number(excess)
    if n is None or n <= 0:
        return 'MISSING_OR_NOT_OVERRUN'
    if n <= 2:
        return 'over_0_to_2s'
    if n <= 5:
        return 'over_2_to_5s'
    if n <= 10:
        return 'over_5_to_10s'
    return 'over_10s'


def _v2438_receipt_bucket(offset):
    n = _v2438_finite_number(offset)
    if n is None or not _V2438_REASONABLE_RECEIPT_RANGE[0] <= n < _V2438_REASONABLE_RECEIPT_RANGE[1]:
        return 'UNKNOWN_OR_INVALID_OFFSET'
    if n < 10: return '00_to_10s'
    if n < 20: return '10_to_20s'
    if n < 25: return '20_to_25s'
    if n < 30: return '25_to_30s'
    if n < 35: return '30_to_35s'
    if n < 60: return '35_to_60s'
    return '60_to_300s_OFF_CYCLE_OR_LATE_UNVERIFIED'


def _v2438_m1_availability_context(m1):
    lag = _v2438_finite_number(m1.get('expected_minus_filtered_open_seconds'))
    if lag is None:
        return 'UNKNOWN_NO_ALIGNED_CLOSED_M1_EVIDENCE'
    if lag < 0:
        return 'INVALID_FUTURE_FILTERED_M1'
    if lag == 0:
        return 'EXPECTED_CLOSED_M1_SEEN_AT_OBSERVED_REQUEST'
    if lag <= 60:
        return 'FILTERED_M1_BEHIND_BY_UP_TO_60S'
    return 'FILTERED_M1_BEHIND_OVER_60S'


def _v2438_scan_projection(row):
    """Summarize a single saved scan. No model estimation, clock mutation or I/O."""
    r = dict(row)
    payload = _paper_parse_diagnostic_payload(r.get('last_candles_json'))
    pipeline = payload.get('_v2419_live_pipeline') or {}
    audit = pipeline.get('timing_diagnostics_v2437') if isinstance(pipeline, dict) else None
    result = {
        'scan_id': r.get('id'), 'pair': r.get('pair'),
        'scan_status': r.get('result_status'),
        'logged_at_utc': r.get('scanned_at_utc'),
        'has_v2437_audit': isinstance(audit, dict) and audit.get('schema') == 'timing_diagnostics_v2437',
    }
    if not result['has_v2437_audit']:
        return {**result, 'classification': 'LEGACY_NO_V2437_AUDIT'}
    m1 = audit.get('m1') or {}
    m1 = m1 if isinstance(m1, dict) else {}
    rate = audit.get('rate_limit') or {}
    rate = rate if isinstance(rate, dict) else {}
    cause = str(audit.get('classified_cause') or 'UNCLASSIFIED')
    age = _v2438_finite_number(m1.get('paper_gate_age_seconds'))
    limit = _v2438_finite_number(m1.get('paper_age_limit_seconds'))
    # Use recorded safety limit only, not a new configurable threshold.
    excess = round(age-limit, 3) if age is not None and limit is not None and age > limit else None
    lag_context = _v2438_m1_availability_context(m1)
    receipt = _v2438_finite_number(audit.get('http_receipt_offset_from_inferred_slot_seconds'))
    preflight_excess = round(receipt-30, 3) if cause == 'PREFLIGHT_LATE_HTTP_RECEIPT' and receipt is not None and receipt > 30 else None
    phase = audit.get('phase_durations_seconds') or {}
    phase = phase if isinstance(phase, dict) else {}
    observed_pipeline = _v2438_finite_number(phase.get('http_receipt_to_paper_freshness_gate'))
    scheduler = audit.get('optional_scheduler_send') or {}
    scheduler = scheduler if isinstance(scheduler, dict) else {}
    claim = (str(scheduler.get('validation') or 'ABSENT') if scheduler.get('present') else 'ABSENT')

    # Counterfactual DOES NOT claim that moving the HTTP request would have
    # produced the same broker fill or even the same provider candle response.
    frozen = {}
    for seconds in _V2438_SHIFTS_SECONDS:
        frozen[str(seconds)] = {
            'paper_age_gate_might_cross_with_frozen_m1_and_processing': (
                excess is not None and excess <= seconds and
                cause == 'PAPER_AGE_OVER_30' and
                lag_context == 'EXPECTED_CLOSED_M1_SEEN_AT_OBSERVED_REQUEST'
            ),
            'preflight_gate_only_might_cross_without_provider_evidence': (
                preflight_excess is not None and preflight_excess <= seconds
            ),
        }
    return {
        **result,
        'classification': cause,
        'classification_evidence': audit.get('classification_evidence'),
        'm1_diagnosis_context_only': m1.get('provider_diagnosis_context_only'),
        'm1_availability_context': lag_context,
        'm1_expected_minus_filtered_seconds': _v2438_finite_number(m1.get('expected_minus_filtered_open_seconds')),
        'm1_paper_age_seconds': age,
        'm1_paper_age_limit_seconds': limit,
        'm1_age_overrun_seconds': excess,
        'm1_age_overrun_bucket': _v2438_overrun_bucket(excess) if cause == 'PAPER_AGE_OVER_30' else None,
        'preflight_offset_over_30_seconds': preflight_excess,
        'preflight_overrun_bucket': _v2438_overrun_bucket(preflight_excess) if cause == 'PREFLIGHT_LATE_HTTP_RECEIPT' else None,
        'inferred_slot_offset_seconds': receipt,
        'inferred_slot_offset_bucket': _v2438_receipt_bucket(receipt),
        'http_receipt_to_gate_seconds': observed_pipeline,
        'scheduler_claim_quality': claim,
        'scheduler_send_verified': False,
        'rate_limit_reason_code': rate.get('reason_code') if r.get('result_status') == 'API_RATE_LIMITED' else None,
        'rate_limit_origin_evidence': rate.get('origin_evidence') if r.get('result_status') == 'API_RATE_LIMITED' else None,
        'rate_limit_retry_after_seconds': rate.get('retry_after_seconds') if r.get('result_status') == 'API_RATE_LIMITED' else None,
        'frozen_observation_what_if_seconds': frozen,
    }


def _v2438_summary_from_rows(rows, hours, *, truncated=False, recent_limit=12):
    total = len(rows)
    old = 0
    cause_counts = _v2437_Counter()
    statuses_all = _v2437_Counter()
    stale_age = _v2437_Counter()
    preflight_age = _v2437_Counter()
    availability = _v2437_Counter()
    by_cause_provider = {}
    receipts_by_status = {}
    rate_reason = _v2437_Counter()
    rate_origin = _v2437_Counter()
    scheduler = _v2437_Counter()
    observed_pipeline = []
    recovered_by_frozen_hypothesis = {str(s): {'paper_age_guard_only_conditional':0,
        'preflight_guard_only_conditional':0} for s in _V2438_SHIFTS_SECONDS}
    age_stale_expected_seen = 0
    age_stale_expected_not_seen = 0
    age_stale_unknown = 0
    recent = []
    for row in rows:
        p = _v2438_scan_projection(row)
        status = str(p.get('scan_status') or 'UNKNOWN')
        statuses_all[status] += 1
        if not p['has_v2437_audit']:
            old += 1
            continue
        cause = p['classification']
        cause_counts[cause] += 1
        avail = p['m1_availability_context']
        availability[avail] += 1
        by_cause_provider.setdefault(cause, _v2437_Counter())[avail] += 1
        receipts_by_status.setdefault(status, _v2437_Counter())[p['inferred_slot_offset_bucket']] += 1
        scheduler[p['scheduler_claim_quality']] += 1
        if status == 'API_RATE_LIMITED':
            rate_reason[str(p.get('rate_limit_reason_code') or 'UNKNOWN')] += 1
            rate_origin[str(p.get('rate_limit_origin_evidence') or 'UNKNOWN')] += 1
        if cause == 'PAPER_AGE_OVER_30':
            stale_age[p['m1_age_overrun_bucket']] += 1
            if avail == 'EXPECTED_CLOSED_M1_SEEN_AT_OBSERVED_REQUEST': age_stale_expected_seen += 1
            elif avail in ('FILTERED_M1_BEHIND_BY_UP_TO_60S', 'FILTERED_M1_BEHIND_OVER_60S'):
                age_stale_expected_not_seen += 1
            else: age_stale_unknown += 1
        if cause == 'PREFLIGHT_LATE_HTTP_RECEIPT':
            preflight_age[p['preflight_overrun_bucket']] += 1
        dur = p['http_receipt_to_gate_seconds']
        if dur is not None and dur >= 0: observed_pipeline.append(dur)
        for seconds in _V2438_SHIFTS_SECONDS:
            evidence = p['frozen_observation_what_if_seconds'][str(seconds)]
            if evidence['paper_age_gate_might_cross_with_frozen_m1_and_processing']:
                recovered_by_frozen_hypothesis[str(seconds)]['paper_age_guard_only_conditional'] += 1
            if evidence['preflight_gate_only_might_cross_without_provider_evidence']:
                recovered_by_frozen_hypothesis[str(seconds)]['preflight_guard_only_conditional'] += 1
        if len(recent) < recent_limit:
            recent.append(p)
    return {
        'version': VERSION, 'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'source':'PERSISTED_V2437_TIMING_DIAGNOSTICS_READ_ONLY',
        'hours':hours, 'scans_examined':total,
        'v2437_audited_scans':total-old, 'legacy_uninstrumented_scans':old,
        'truncated_to_safety_limit':bool(truncated),
        'status_counts_all_scans':dict(statuses_all),
        'audited_primary_cause_counts':dict(cause_counts),
        'paper_age_over_30_overrun_buckets':dict(stale_age),
        'preflight_after_30_overrun_buckets':dict(preflight_age),
        'm1_availability_context_counts':dict(availability),
        'm1_availability_by_primary_cause':{k:dict(v) for k,v in by_cause_provider.items()},
        'paper_age_over_30_breakdown':{'expected_m1_seen_at_observation':age_stale_expected_seen,
            'filtered_m1_behind_expected':age_stale_expected_not_seen,
            'unknown_or_invalid_m1_evidence':age_stale_unknown},
        'receipt_offset_buckets_by_status_inferred_slot_only':{k:dict(v) for k,v in receipts_by_status.items()},
        'http_receipt_to_freshness_gate_seconds':_v2436_percentiles(observed_pipeline),
        'scheduler_claim_quality_unverified':dict(scheduler),
        'new_api_rate_limit_reason_codes':dict(rate_reason),
        'new_api_rate_limit_origin_evidence':dict(rate_origin),
        'frozen_observation_sensitivity_not_actual_recovery':{
            'hypothetical_earlier_http_receipt_seconds':list(_V2438_SHIFTS_SECONDS),
            'assumptions':'SAME M1 BARS AND DURATION AS OBSERVED; PROVIDER MAY NOT YET HAVE PUBLISHED A BAR',
            'conditional_guard_crossings':recovered_by_frozen_hypothesis,
            'does_not_estimate':'CRON_DELIVERY_RELIABILITY_OR_BROKER_TRADE_OUTCOMES',
        },
        'recent_audited_examples':recent,
        'additional_twelvedata_calls':0,
        'existing_freshness_gate_seconds_unchanged':PAPER_MAX_SIGNAL_AGE_SECONDS,
        'reference_expiry_minutes_unchanged':5,
        'changes_to_scan_cron_strategy_or_retry_rules':False,
        'warnings':[
            'The 5-minute slot is inferred from HTTP receipt, not a verified external cron scheduled or sent time.',
            'Earlier HTTP arrival is a frozen-observation sensitivity calculation, not an execution replay or a proven fix.',
            'M1 availability is known only when the provider was queried; an earlier request may receive different candles.',
            'PREFLIGHT_LATE_HTTP_RECEIPT skips provider calls; crossing its time guard cannot imply a valid/fresh M1 signal.',
            'M1 diagnostics are context, not proof of provider outage or publication timestamp.',
            'No real broker quotes, server queues before HTTP receipt, verified scheduler clock, or second-resolution execution are observed.',
            'Older v2.4.36 and earlier scans are not backfilled; no changes to expiry, signals, cron, or provider budgets.',
        ],
    }


def _v2438_read_rows(hours, pair=None, max_results=5001):
    """Bounded, authenticated-caller-only scan read; no provider access."""
    if pair is not None:
        pair = pair.strip().upper()
        if pair not in ALLOWED_PAIRS:
            raise HTTPException(status_code=400, detail='Unsupported Forex pair')
    _paper_initialize()
    cutoff = _paper_iso(_paper_now() - pd.Timedelta(hours=hours))
    with _paper_db() as conn:
        if pair is not None:
            rows = _paper_exec(conn, '''SELECT id,pair,scanned_at_utc,result_status,last_candles_json
                FROM paper_scan_runs WHERE scanned_at_utc>=? AND pair=?
                ORDER BY scanned_at_utc DESC LIMIT ?''', (cutoff,pair,max_results)).fetchall()
        else:
            rows = _paper_exec(conn, '''SELECT id,pair,scanned_at_utc,result_status,last_candles_json
                FROM paper_scan_runs WHERE scanned_at_utc>=?
                ORDER BY scanned_at_utc DESC LIMIT ?''', (cutoff,max_results)).fetchall()
    return rows


@app.get('/api/backtest/research/timing-optimization', dependencies=[Depends(_paper_auth)])
def v2438_timing_optimization(hours: int = Query(default=24, ge=1, le=168),
                              pair: str | None = Query(default=None),
                              recent_limit: int = Query(default=12, ge=0, le=50)):
    """Observed age overruns, provider evidence and noncausal shift sensitivity."""
    rows = _v2438_read_rows(hours, pair, 5001)
    return make_json_safe(_v2438_summary_from_rows(rows[:5000],hours,
                                              truncated=len(rows)>5000,
                                              recent_limit=recent_limit))


@app.get('/api/backtest/research/timing-optimization/recent', dependencies=[Depends(_paper_auth)])
def v2438_timing_optimization_recent(limit: int = Query(default=15,ge=1,le=50),
                                     hours: int = Query(default=24,ge=1,le=168),
                                     pair: str | None = Query(default=None)):
    """Latest already persisted scans, with original evidence provenance."""
    rows = _v2438_read_rows(hours,pair,limit)
    return make_json_safe({
        'version':VERSION, 'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'source':'PERSISTED_V2437_TIMING_DIAGNOSTICS_READ_ONLY',
        'hours':hours, 'scans':[ _v2438_scan_projection(row) for row in rows ],
        'additional_twelvedata_calls':0,
        'changes_to_scan_cron_strategy_or_retry_rules':False,
    })
# =============================================================
# v2.4.39 — READ-ONLY M1 AVAILABILITY & SCHEDULER AUDIT
# =============================================================
# Only persisted v2.4.37 timing evidence. Does NOT intercept scans,
# alter cron, fetch provider data, rescore signals, or change paper gates.
# In particular a M1 candle observed at a fetch is NOT known to have
# existed at the preceding HTTP receipt or before that fetch.


def _v2439_dict(value):
    return value if isinstance(value, dict) else {}


def _v2439_nonnegative(value):
    value = _v2438_finite_number(value)
    return value if value is not None and value >= 0 else None


def _v2439_m1_readiness(m1, *, preflight=False):
    """Readiness observed at market-data fetch, not HTTP receipt/pub-time.

    This is evidence about filtered candles, not the age of the signal,
    external provider publication, or a broker settlement quote.
    """
    if preflight:
        return 'UNKNOWN_PREFLIGHT_NO_PROVIDER_QUERY'
    lag = _v2438_finite_number(m1.get('expected_minus_filtered_open_seconds'))
    if lag is None:
        return 'UNKNOWN_NO_ALIGNED_CLOSED_M1_EVIDENCE'
    if lag < 0:
        return 'ANOMALOUS_FILTERED_LATER_THAN_EXPECTED'
    if lag == 0:
        return 'EXPECTED_CLOSED_M1_OBSERVED_AT_FETCH'
    if lag <= 60:
        return 'FILTERED_M1_ONE_MINUTE_BEHIND'
    return 'FILTERED_M1_MORE_THAN_ONE_MINUTE_BEHIND'


def _v2439_scan_projection(row):
    """Extract only recorded evidence; malformed/legacy entries stay unknown."""
    r = dict(row)
    result = {
        'scan_id': r.get('id'), 'pair': r.get('pair'),
        'scan_status': r.get('result_status'),
        'logged_at_utc': r.get('scanned_at_utc'),
        'has_v2437_evidence': False,
        'm1_readiness_at_observed_provider_fetch': 'UNKNOWN_NO_V2437_AUDIT',
        'real_scheduler_send_verified': False,
    }
    payload = _paper_parse_diagnostic_payload(r.get('last_candles_json'))
    pipeline = _v2439_dict(payload.get('_v2419_live_pipeline'))
    audit = _v2439_dict(pipeline.get('timing_diagnostics_v2437'))
    if audit.get('schema') != 'timing_diagnostics_v2437':
        return result

    cause = str(audit.get('classified_cause') or 'UNCLASSIFIED')
    preflight = cause == 'PREFLIGHT_LATE_HTTP_RECEIPT'
    m1 = _v2439_dict(audit.get('m1'))
    scheduler = _v2439_dict(audit.get('optional_scheduler_send'))
    phases = _v2439_dict(audit.get('phase_durations_seconds'))
    received = _v2437_timestamp(audit.get('http_receipt_observed_utc'))
    received_iso = received.isoformat() if received is not None else None
    # This offset assumes an arbitrary floor(5-minute) bucket. It is
    # not evidence that the cron was scheduled at this boundary.
    inferred = (round((received-received.floor('5min')).total_seconds(), 3)
                if received is not None else None)
    stored_offset = _v2438_finite_number(audit.get('http_receipt_offset_from_inferred_slot_seconds'))
    offset_consistency = (abs(inferred-stored_offset) <= 0.01
                          if inferred is not None and stored_offset is not None
                          else None)
    latency_claim = _v2439_nonnegative(scheduler.get('claimed_send_to_server_receipt_seconds'))
    plausible_claim = scheduler.get('present') is True and scheduler.get('validation') == 'PLAUSIBLE_UNVERIFIED'
    if not plausible_claim or latency_claim is None or latency_claim > 900:
        latency_claim = None
    attempts = m1.get('attempts_observed')
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
        attempts = None
    raw_flag = m1.get('raw_expected_available')
    if not isinstance(raw_flag, bool):
        raw_flag = None
    readiness = _v2439_m1_readiness(m1, preflight=preflight)
    age = _v2438_finite_number(m1.get('paper_gate_age_seconds'))
    limit = _v2439_nonnegative(m1.get('paper_age_limit_seconds'))
    overrun = round(age-limit,3) if age is not None and limit is not None and age > limit else None
    provider_duration = _v2439_nonnegative(phases.get('provider_pipeline'))
    receipt_to_gate = _v2439_nonnegative(phases.get('http_receipt_to_paper_freshness_gate'))
    raw_filtered_discordant = (
        raw_flag is True and readiness in (
            'FILTERED_M1_ONE_MINUTE_BEHIND',
            'FILTERED_M1_MORE_THAN_ONE_MINUTE_BEHIND')
    )
    rate = _v2439_dict(audit.get('rate_limit'))
    return {
        **result,
        'has_v2437_evidence': True,
        'classified_cause': cause,
        'http_receipt_observed_utc': received_iso,
        'http_receipt_offset_from_inferred_5min_slot_seconds': inferred,
        'inferred_5min_slot_offset_bucket': _v2438_receipt_bucket(inferred),
        'stored_inferred_slot_offset_matches_receipt': offset_consistency,
        'm1_readiness_at_observed_provider_fetch': readiness,
        'm1_expected_minus_filtered_seconds': _v2438_finite_number(m1.get('expected_minus_filtered_open_seconds')),
        'm1_expected_closed_open_utc': m1.get('analysis_expected_closed_open_utc'),
        'm1_filtered_closed_open_utc': m1.get('filtered_latest_open_utc'),
        'm1_provider_diagnosis_context_only': m1.get('provider_diagnosis_context_only'),
        'm1_fetch_attempts_logged': attempts,
        'm1_refresh_stop_reason': m1.get('m1_refresh_stop_reason'),
        'm1_raw_expected_present_at_fetch': raw_flag,
        'raw_expected_present_while_filtered_behind_context_only': raw_filtered_discordant,
        'm1_age_at_paper_gate_seconds': age,
        'paper_age_limit_seconds': limit,
        'age_limit_overrun_seconds': overrun,
        'provider_pipeline_duration_seconds': provider_duration,
        'receipt_to_paper_gate_duration_seconds': receipt_to_gate,
        'scheduler_claim_quality': (str(scheduler.get('validation') or 'MISSING_VALIDATION')
                                    if scheduler.get('present') else 'ABSENT'),
        'caller_claimed_send_to_receipt_seconds_unverified': latency_claim,
        'real_scheduler_send_verified': False,
        'rate_limit_reason_code': rate.get('reason_code') if r.get('result_status') == 'API_RATE_LIMITED' else None,
    }


def _v2439_gap_category(seconds):
    """Spacing of observed HTTP receipts for one currency pair."""
    s = _v2439_nonnegative(seconds)
    if s is None:
        return 'INVALID_INTERVAL'
    if s < 60:
        return 'UNDER_60S_CLUSTER_OR_REPEAT'
    if abs(s-300) <= 10:
        return 'NEAR_5MIN_PLUS_MINUS_10S'
    if abs(s-600) <= 10:
        return 'NEAR_10MIN_PLUS_MINUS_10S'
    if s >= 610:
        return 'LONG_OR_OFF_CYCLE_GAP'
    return 'IRREGULAR_BETWEEN_1_AND_10MIN'


def _v2439_cadence_by_pair(evidence):
    """Observed HTTP arrival cadence only, never cron schedule reliability."""
    by_pair = {}
    for p in evidence:
        if not p['has_v2437_evidence']:
            continue
        ts = _v2437_timestamp(p.get('http_receipt_observed_utc'))
        if ts is None:
            continue
        by_pair.setdefault(p['pair'], []).append(ts)
    outputs = {}
    for pair, stamps in sorted(by_pair.items()):
        stamps.sort()
        gaps = [(b-a).total_seconds() for a,b in zip(stamps,stamps[1:])]
        gaps = [g for g in gaps if g >= 0 and math.isfinite(g)]
        bucket = _v2437_Counter(_v2439_gap_category(g) for g in gaps)
        outputs[pair] = {
            'observed_http_receipts': len(stamps),
            'adjacent_intervals':len(gaps),
            'gap_buckets': dict(bucket),
            'http_interarrival_seconds':_v2436_percentiles(gaps),
            'cron_trigger_or_delivery_verified':False,
        }
    return outputs


def _v2439_summary_from_rows(rows, hours, *, truncated=False, recent_limit=12):
    """Aggregate v2437 audits with exact denominators and provenance."""
    status_counts = _v2437_Counter()
    cause_counts = _v2437_Counter()
    readiness_counts = _v2437_Counter()
    readiness_by_slot = {}
    readiness_by_cause = {}
    readiness_by_pair = {}
    provider_diag = _v2437_Counter()
    refresh_reasons = _v2437_Counter()
    attempt_hist = _v2437_Counter()
    raw_flags = _v2437_Counter()
    claim_quality = _v2437_Counter()
    rate_codes = _v2437_Counter()
    claim_latency = []
    provider_durations = {}
    age_overruns = {}
    near_threshold_ready = 0
    preflight_without_provider = 0
    expected_behind_stale = 0
    raw_present_filtered_behind = 0
    legacy = 0
    audited = []
    recent = []
    for row in rows:
        p = _v2439_scan_projection(row)
        status = str(p.get('scan_status') or 'UNKNOWN')
        status_counts[status] += 1
        if not p['has_v2437_evidence']:
            legacy += 1
            continue
        audited.append(p)
        if len(recent) < recent_limit:
            recent.append(p)
        cause = p['classified_cause']
        ready = p['m1_readiness_at_observed_provider_fetch']
        slot = p['inferred_5min_slot_offset_bucket']
        pair = str(p['pair'] or 'UNKNOWN')
        cause_counts[cause] += 1
        readiness_counts[ready] += 1
        readiness_by_slot.setdefault(slot,_v2437_Counter())[ready] += 1
        readiness_by_cause.setdefault(cause,_v2437_Counter())[ready] += 1
        readiness_by_pair.setdefault(pair,_v2437_Counter())[ready] += 1
        if p['m1_provider_diagnosis_context_only']:
            provider_diag[str(p['m1_provider_diagnosis_context_only'])] += 1
        if p['m1_refresh_stop_reason']:
            refresh_reasons[str(p['m1_refresh_stop_reason'])] += 1
        attempts = p['m1_fetch_attempts_logged']
        attempt_hist[str(attempts) if attempts is not None else 'UNKNOWN'] += 1
        raw = p['m1_raw_expected_present_at_fetch']
        raw_flags['TRUE' if raw is True else 'FALSE' if raw is False else 'UNKNOWN'] += 1
        raw_present_filtered_behind += int(p['raw_expected_present_while_filtered_behind_context_only'])
        claim_quality[p['scheduler_claim_quality']] += 1
        claimed = p['caller_claimed_send_to_receipt_seconds_unverified']
        if claimed is not None:
            claim_latency.append(claimed)
        if status == 'API_RATE_LIMITED':
            rate_codes[str(p['rate_limit_reason_code'] or 'UNKNOWN')] += 1
        if p['provider_pipeline_duration_seconds'] is not None:
            provider_durations.setdefault(ready,[]).append(p['provider_pipeline_duration_seconds'])
        if p['age_limit_overrun_seconds'] is not None and cause=='PAPER_AGE_OVER_30':
            age_overruns.setdefault(ready,[]).append(p['age_limit_overrun_seconds'])
            if ready=='EXPECTED_CLOSED_M1_OBSERVED_AT_FETCH' and p['age_limit_overrun_seconds'] <= 2:
                near_threshold_ready += 1
        if cause=='PAPER_AGE_OVER_30' and ready in ('FILTERED_M1_ONE_MINUTE_BEHIND', 'FILTERED_M1_MORE_THAN_ONE_MINUTE_BEHIND'):
            expected_behind_stale += 1
        if cause=='PREFLIGHT_LATE_HTTP_RECEIPT':
            preflight_without_provider += 1
    observed_m1 = sum(n for k,n in readiness_counts.items() if k in (
        'EXPECTED_CLOSED_M1_OBSERVED_AT_FETCH',
        'FILTERED_M1_ONE_MINUTE_BEHIND',
        'FILTERED_M1_MORE_THAN_ONE_MINUTE_BEHIND'))
    ready_count = readiness_counts['EXPECTED_CLOSED_M1_OBSERVED_AT_FETCH']
    return {
        'version':VERSION, 'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'source':'PERSISTED_V2437_M1_AND_HTTP_EVIDENCE_ONLY_NO_PROVIDER_CALLS',
        'hours':hours,'scans_examined':len(rows),
        'audited_v2437_scans':len(audited), 'legacy_without_v2437_evidence':legacy,
        'truncated_to_safety_limit':bool(truncated),
        'all_scan_status_counts':dict(status_counts),
        'audited_primary_cause_counts':dict(cause_counts),
        'm1_readiness_at_observed_fetch_counts':dict(readiness_counts),
        'm1_readiness_by_inferred_receipt_offset':{k:dict(v) for k,v in sorted(readiness_by_slot.items())},
        'm1_readiness_by_primary_cause':{k:dict(v) for k,v in sorted(readiness_by_cause.items())},
        'm1_readiness_by_pair':{k:dict(v) for k,v in sorted(readiness_by_pair.items())},
        'm1_evidence_coverage':{
            'aligned_closed_m1_fetch_observations': observed_m1,
            'expected_m1_seen_at_observed_fetch': ready_count,
            'filtered_m1_behind_at_observed_fetch': observed_m1-ready_count,
            'observed_readiness_percent_not_provider_sla':round(100*ready_count/observed_m1,2) if observed_m1 else None,
            'unknown_or_not_queried_excluded_from_denominator':len(audited)-observed_m1,
        },
        'm1_provider_diagnoses_context_only':dict(provider_diag),
        'm1_refresh_stop_reasons_context_only':dict(refresh_reasons),
        'm1_fetch_attempts_logged_counts':dict(attempt_hist),
        'raw_has_expected_closed_m1_flag_counts':dict(raw_flags),
        'raw_expected_present_but_filtered_behind_count_context_only':raw_present_filtered_behind,
        'provider_pipeline_duration_by_readiness_seconds':{k:_v2436_percentiles(v) for k,v in provider_durations.items()},
        'paper_age_overrun_by_readiness_seconds':{k:_v2436_percentiles(v) for k,v in age_overruns.items()},
        'practical_diagnostics_not_proven_recoveries':{
            'paper_age_over_30_expected_bar_seen_overrun_at_most_2s':near_threshold_ready,
            'paper_age_over_30_filtered_bar_behind_expected':expected_behind_stale,
            'preflight_skips_with_no_provider_m1_evidence':preflight_without_provider,
        },
        'scheduler_audit':{
            'externally_claimed_send_quality_unverified_counts':dict(claim_quality),
            'caller_claimed_send_to_http_receipt_unverified_seconds':_v2436_percentiles(claim_latency),
            'http_arrival_cadence_by_pair_not_scheduler_dispatch':_v2439_cadence_by_pair(audited),
            'verified_external_scheduler_send_timestamps':0,
            'verified_cron_delivery_latency_available':False,
            'measures_actual_dispatch_latency':False,
        },
        'audited_api_rate_limit_reason_codes':dict(rate_codes),
        'recent_audited_examples':recent,
        'additional_twelvedata_calls':0,
        'existing_m1_paper_freshness_limit_seconds_unchanged':PAPER_MAX_SIGNAL_AGE_SECONDS,
        'reference_expiry_minutes_unchanged':5,
        'changes_to_paper_scan_cron_signal_or_retry_rules':False,
        'warnings':[
            'M1 readiness is observed only when fetched by the provider, not at HTTP receipt or an earlier hypothetical request.',
            'The expected closed M1 missing in an observed response is not proof of a provider outage or a publication timestamp.',
            'HTTP arrival cadence is grouped per pair, may include manual scans, and does not prove scheduler dispatch, delivery, or missed cron jobs.',
            'Optional X-Scheduler-Sent-At-UTC is caller-controlled and never verifies the actual external send time; no signed scheduler source is configured.',
            'An apparent raw-versus-filtered candle mismatch may reflect intentional no-look-ahead/safety filtering, not an algorithm defect.',
            'A smaller timing overrun is a diagnostic target, not an actual recovered signal, broker fill, or profitable trade.',
            'Legacy scans lack v2.4.37 evidence, and are never backfilled; no API credits, cron, M1 guard, trading logic or execution changes.',
        ],
    }


@app.get('/api/backtest/research/m1-scheduler-audit', dependencies=[Depends(_paper_auth)])
def v2439_m1_scheduler_audit(hours: int = Query(default=24,ge=1,le=168),
                             pair: str | None = Query(default=None),
                             recent_limit: int = Query(default=12,ge=0,le=50)):
    """Read-only M1 provider-observation and observed HTTP receipt cadence."""
    rows = _v2438_read_rows(hours, pair, 5001)
    return make_json_safe(_v2439_summary_from_rows(rows[:5000], hours,
                           truncated=len(rows)>5000, recent_limit=recent_limit))


@app.get('/api/backtest/research/m1-scheduler-audit/recent',dependencies=[Depends(_paper_auth)])
def v2439_m1_scheduler_recent(hours: int = Query(default=24,ge=1,le=168),
                              pair: str | None = Query(default=None),
                              limit: int = Query(default=15,ge=1,le=50)):
    """Last saved scan receipts and M1 availability; never fetches quotes."""
    rows = _v2438_read_rows(hours,pair,limit)
    return make_json_safe({
        'version':VERSION,'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'source':'PERSISTED_V2437_M1_AND_HTTP_EVIDENCE_ONLY_NO_PROVIDER_CALLS',
        'hours':hours, 'scans':[_v2439_scan_projection(r) for r in rows],
        'additional_twelvedata_calls':0,
        'real_scheduler_send_verified':False,
        'changes_to_paper_scan_cron_signal_or_retry_rules':False,
    })
# =============================================================
# v2.4.40 — PROSPECTIVE CONTROLLED TIMING OBSERVATION
# =============================================================
# Append-only registration of four fixed UTC day blocks (A-B-B-A).
# Study statistics are entirely passive over existing paper_scan_runs.
# No changes to cron, trading decisions, signal freshness, retry rules,
# provider budgets, broker execution, or five-minute research expiry.

_V2440_BLOCK_PATTERN = ('BASELINE', 'EARLY', 'EARLY', 'BASELINE')
_V2440_BLOCK_HOURS = 24
_V2440_TOTAL_HOURS = 96
_V2440_SLOT_SECONDS = 300
_V2440_RECEIPT_MAX_OFFSET_SECONDS = 60  # not a freshness relaxation


class V2440RegisterRequest(BaseModel):
    pair: str = Field(default='EUR/USD')
    start_utc: str = Field(..., description='Future Monday 00:00 UTC, e.g. 2026-12-07T00:00:00Z')
    baseline_target_http_offset_seconds: int = Field(default=25, ge=15, le=28)
    early_target_http_offset_seconds: int = Field(default=20, ge=10, le=26)


def _v2440_validate_plan(req, now=None):
    """Predeclare immutable A-B-B-A; no post-hoc schedule selection."""
    pair = str(req.pair).strip().upper()
    if pair not in ALLOWED_PAIRS:
        raise HTTPException(422, 'Unsupported Forex pair')
    try:
        start = pd.Timestamp(req.start_utc)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(422, 'start_utc must be a valid ISO-8601 timestamp') from exc
    if pd.isna(start) or start.tzinfo is None:
        raise HTTPException(422, 'start_utc must include timezone')
    start = start.tz_convert('UTC')
    if start.weekday() != 0 or start.hour != 0 or start.minute != 0 or start.second != 0 or start.microsecond != 0:
        raise HTTPException(422, 'Experiment must start on Monday 00:00:00 UTC to avoid weekend contamination')
    now = _paper_now() if now is None else pd.Timestamp(now).tz_convert('UTC')
    if start < now + pd.Timedelta(hours=1):
        raise HTTPException(422, 'Start must be at least one hour in the future at first registration')
    if start > now + pd.Timedelta(days=90):
        raise HTTPException(422, 'Start must be within the next 90 days')
    base = req.baseline_target_http_offset_seconds
    early = req.early_target_http_offset_seconds
    if not (2 <= base - early <= 10):
        raise HTTPException(422, 'EARLY target must be 2 to 10 seconds before BASELINE target')
    return {'pair':pair,'start_utc':start.isoformat(),
            'end_utc':(start+pd.Timedelta(hours=_V2440_TOTAL_HOURS)).isoformat(),
            'baseline_target_http_offset_seconds':base,
            'early_target_http_offset_seconds':early}


def _v2440_init_storage():
    """Creates only the separate experiment-plan table; leaves existing schemas intact."""
    _paper_initialize()
    with _paper_db() as conn:
        _paper_exec(conn, '''CREATE TABLE IF NOT EXISTS paper_timing_experiments_v2440 (
            experiment_id TEXT PRIMARY KEY,
            pair TEXT NOT NULL,
            start_utc TEXT NOT NULL,
            end_utc TEXT NOT NULL,
            baseline_target_http_offset_seconds INTEGER NOT NULL,
            early_target_http_offset_seconds INTEGER NOT NULL,
            registered_at_utc TEXT NOT NULL,
            UNIQUE(pair, start_utc)
        )''')


def _v2440_register(req, *, now=None):
    """Append-only, idempotent for identical plan; conflicts cannot rewrite the plan."""
    now = _paper_now() if now is None else pd.Timestamp(now).tz_convert('UTC')
    new = _v2440_validate_plan(req, now)
    _v2440_init_storage()
    with _paper_db() as conn:
        row = _paper_exec(conn, '''SELECT * FROM paper_timing_experiments_v2440
                                  WHERE pair=? AND start_utc=?''',
                          (new['pair'],new['start_utc'])).fetchone()
        if row is None:
            _paper_exec(conn, '''INSERT INTO paper_timing_experiments_v2440
                (experiment_id,pair,start_utc,end_utc,baseline_target_http_offset_seconds,
                 early_target_http_offset_seconds,registered_at_utc)
                VALUES (?,?,?,?,?,?,?) ON CONFLICT(pair,start_utc) DO NOTHING''',
                (uuid.uuid4().hex,new['pair'],new['start_utc'],new['end_utc'],
                 new['baseline_target_http_offset_seconds'],
                 new['early_target_http_offset_seconds'],now.isoformat()))
            row = _paper_exec(conn, '''SELECT * FROM paper_timing_experiments_v2440
                                      WHERE pair=? AND start_utc=?''',
                              (new['pair'],new['start_utc'])).fetchone()
        saved = dict(row)
    for key in new:
        if saved[key] != new[key]:
            raise HTTPException(409, 'Experiment already registered with different immutable parameters')
    return saved


def _v2440_fetch_plan(experiment_id):
    if not isinstance(experiment_id,str) or len(experiment_id)!=32 or any(c not in '0123456789abcdef' for c in experiment_id):
        raise HTTPException(422,'Invalid experiment_id')
    _v2440_init_storage()
    with _paper_db() as conn:
        row = _paper_exec(conn, 'SELECT * FROM paper_timing_experiments_v2440 WHERE experiment_id=?',
                          (experiment_id,)).fetchone()
    if row is None:
        raise HTTPException(404,'No registered experiment with this ID')
    return dict(row)


def _v2440_blocks(plan):
    start = pd.Timestamp(plan['start_utc']).tz_convert('UTC')
    out=[]
    for day,arm in enumerate(_V2440_BLOCK_PATTERN):
        a = start+pd.Timedelta(days=day)
        out.append({'block_index':day+1,'arm':arm,'date_utc':a.strftime('%Y-%m-%d'),
                    'start_utc':a.isoformat(),'end_utc':(a+pd.Timedelta(days=1)).isoformat(),
                    'target_http_receipt_offset_seconds': int(plan['baseline_target_http_offset_seconds']
                        if arm=='BASELINE' else plan['early_target_http_offset_seconds']),
                    'expected_five_minute_slots':288})
    return out


def _v2440_plan_public(plan):
    return {
        'version':VERSION,'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'experiment_id':plan['experiment_id'], 'registered_at_utc':plan['registered_at_utc'],
        'pair':plan['pair'],'start_utc':plan['start_utc'],'end_utc':plan['end_utc'],
        'sequence':'A-B-B-A','blocks':_v2440_blocks(plan),
        'single_existing_cron_job_only':True,
        'schedule_is_not_modified_by_this_api':True,
        'must_change_external_cron_timing_manually_if_second_level_scheduling_is_supported':True,
        'target_is_http_receipt_not_guaranteed_scheduler_send':True,
        'additional_twelvedata_calls':0,
        'reference_expiry_minutes':5,'m1_paper_freshness_guard_seconds':PAPER_MAX_SIGNAL_AGE_SECONDS,
        'not_verified_causal_experiment':True,
    }


def _v2440_empty_arm(name):
    return {'arm':name,'planned_slots_full_48h':576,'matured_slots':0,
            'observed_distinct_slots':0,'missing_slots':0,'duplicate_receipts':0,
            'observed_uninstrumented_slots':0,'status_counts':{},
            'm1_expected_available_at_fetch':0,'m1_one_or_more_minutes_behind_at_fetch':0,
            'm1_unknown_or_no_fetch':0,'m1_observed_fetch_denominator':0,
            'm1_expected_available_at_fetch_pct':None,
            'passed_paper_timing':0,'stale_paper_age':0,'preflight_late':0,
            'rate_limited_or_busy':0,'receipt_offset_seconds':{'observations':0,'p50_seconds':None,'p90_seconds':None,'max_seconds':None},
            'observed_slot_coverage_pct':None,'paper_timing_pass_per_planned_slot_pct':None,
            'target_http_receipt_offset_seconds':None}


def _v2440_report_from_rows(plan, rows, *, now=None, truncated=False):
    """Compare assigned UTC day blocks on common 5-minute *planned slot* denominator.

    Slot attribution is a proxy based on HTTP receipt; manual or delayed
    requests cannot be authenticated as cron. Future slots are excluded.
    """
    now = _paper_now() if now is None else pd.Timestamp(now).tz_convert('UTC')
    start, end = (pd.Timestamp(plan[k]).tz_convert('UTC') for k in ('start_utc','end_utc'))
    blocks = _v2440_blocks(plan)
    arms = {arm:_v2440_empty_arm(arm) for arm in ('BASELINE','EARLY')}
    for arm in arms:
        arms[arm]['target_http_receipt_offset_seconds'] = plan[
            'baseline_target_http_offset_seconds' if arm=='BASELINE' else 'early_target_http_offset_seconds']
    # A slot is mature one minute after the nominal boundary to avoid treating
    # still-in-flight scans as absent. This DOES NOT affect the 30-second guard.
    mature_before = min(now-pd.Timedelta(seconds=60),end)
    per_slot={}
    unavailable_receipts=0; off_cycle=0; outside_or_immature=0
    for row in rows:
        p = _v2439_scan_projection(row)
        ts = _v2437_timestamp(p.get('http_receipt_observed_utc'))
        if ts is None:
            unavailable_receipts+=1
            continue
        if ts < start or ts >= end or ts.floor('5min') > mature_before:
            outside_or_immature+=1
            continue
        slot=ts.floor('5min')
        offset=(ts-slot).total_seconds()
        if offset >= _V2440_RECEIPT_MAX_OFFSET_SECONDS:
            off_cycle+=1
            continue
        index=int((slot-start).total_seconds()//86400)
        if index not in (0,1,2,3):
            outside_or_immature+=1
            continue
        key=slot.isoformat()
        per_slot.setdefault(key,[]).append((ts,p,index,offset))
    for b in blocks:
        a=pd.Timestamp(b['start_utc'])
        block_end=pd.Timestamp(b['end_utc'])
        count=max(0,min(288,int((min(mature_before,block_end)-a).total_seconds()//300)+1))
        # First 5-minute boundary eligible after 60s; end-exclusive.
        if mature_before < a: count=0
        if mature_before >= block_end: count=288
        b['matured_slots']=count
        arms[b['arm']]['matured_slots']+=count
    offsets={'BASELINE':[],'EARLY':[]}
    by_block={i+1:{'block_index':i+1,'arm':arm,'matured_slots':blocks[i]['matured_slots'],
                    'observed_distinct_slots':0,'m1_expected_available_at_fetch':0,
                    'paper_timing_pass':0,'missing_slots':0}
             for i,arm in enumerate(_V2440_BLOCK_PATTERN)}
    for values in per_slot.values():
        values.sort(key=lambda t:t[0])
        ts,p,index,offset=values[0]
        arm_name=_V2440_BLOCK_PATTERN[index]
        arm=arms[arm_name]; block=by_block[index+1]
        arm['observed_distinct_slots']+=1; block['observed_distinct_slots']+=1
        arm['duplicate_receipts']+=len(values)-1
        offsets[arm_name].append(offset)
        status=str(p.get('scan_status') or 'UNKNOWN')
        arm['status_counts'][status]=arm['status_counts'].get(status,0)+1
        if not p.get('has_v2437_evidence'):
            arm['observed_uninstrumented_slots']+=1
        ready=p.get('m1_readiness_at_observed_provider_fetch')
        if ready=='EXPECTED_CLOSED_M1_OBSERVED_AT_FETCH':
            arm['m1_expected_available_at_fetch']+=1
            arm['m1_observed_fetch_denominator']+=1
            block['m1_expected_available_at_fetch']+=1
        elif ready in ('FILTERED_M1_ONE_MINUTE_BEHIND','FILTERED_M1_MORE_THAN_ONE_MINUTE_BEHIND'):
            arm['m1_one_or_more_minutes_behind_at_fetch']+=1
            arm['m1_observed_fetch_denominator']+=1
        else:
            arm['m1_unknown_or_no_fetch']+=1
        cause=p.get('classified_cause')
        if cause=='NOT_REJECTED_BY_PAPER_TIMING':
            arm['passed_paper_timing']+=1;block['paper_timing_pass']+=1
        elif cause=='PAPER_AGE_OVER_30': arm['stale_paper_age']+=1
        elif cause=='PREFLIGHT_LATE_HTTP_RECEIPT': arm['preflight_late']+=1
        if status in ('API_RATE_LIMITED','SCAN_BUSY'): arm['rate_limited_or_busy']+=1
    for b in by_block.values():
        b['missing_slots']=max(0,b['matured_slots']-b['observed_distinct_slots'])
    for name,a in arms.items():
        count=a['matured_slots']; denominator=a['m1_observed_fetch_denominator']
        a['missing_slots']=max(0,count-a['observed_distinct_slots'])
        a['receipt_offset_seconds']=_v2436_percentiles(offsets[name])
        a['observed_slot_coverage_pct']=round(100*a['observed_distinct_slots']/count,2) if count else None
        a['paper_timing_pass_per_planned_slot_pct']=round(100*a['passed_paper_timing']/count,2) if count else None
        a['m1_expected_available_at_fetch_pct']=round(100*a['m1_expected_available_at_fetch']/denominator,2) if denominator else None
    full = now>=end+pd.Timedelta(minutes=1)
    both_observed=all(arms[k]['observed_distinct_slots']>=30 for k in arms)
    control=arms['BASELINE']['receipt_offset_seconds']['p50_seconds']
    early=arms['EARLY']['receipt_offset_seconds']['p50_seconds']
    observed_delta=round(early-control,3) if early is not None and control is not None else None
    shift_observed=bool(both_observed and observed_delta is not None and observed_delta<=-2)
    c_rate=arms['BASELINE']['paper_timing_pass_per_planned_slot_pct']
    e_rate=arms['EARLY']['paper_timing_pass_per_planned_slot_pct']
    delta_pp=round(e_rate-c_rate,2) if c_rate is not None and e_rate is not None else None
    if truncated: qualification='TRUNCATED_DATABASE_ROWS_NOT_INTERPRETABLE'
    elif not full: qualification='IN_PROGRESS_OR_NOT_STARTED_NO_CONCLUSION'
    elif not both_observed: qualification='INSUFFICIENT_OBSERVED_SLOTS'
    elif not shift_observed: qualification='EARLIER_ARRIVAL_NOT_DEMONSTRATED'
    else: qualification='DESCRIPTIVE_COMPARISON_ONLY_NOT_CAUSAL'
    return {
        'version':VERSION,'mode':'RESEARCH_ONLY_NO_EXECUTION',
        'source':'PERSISTED_PRE_REGISTERED_PLAN_AND_PAPER_SCAN_OBSERVATIONS_NO_PROVIDER_CALLS',
        'experiment_id':plan['experiment_id'],'pair':plan['pair'],
        'registered_at_utc':plan['registered_at_utc'],
        'start_utc':plan['start_utc'],'end_utc':plan['end_utc'],
        'sequence':'A-B-B-A','as_of_utc':now.isoformat(),
        'experiment_completed':bool(full),'report_qualification':qualification,
        'baseline_vs_early':arms,
        'four_utc_day_blocks':[by_block[i+1] for i in range(4)],
        'observed_median_http_offset_difference_early_minus_baseline_seconds':observed_delta,
        'earlier_http_receipt_shift_observed_but_not_scheduler_dispatch_verified':shift_observed,
        'paper_timing_pass_per_planned_slot_difference_early_minus_baseline_percentage_points':delta_pp,
        'unattributable_rows_without_v2437_receipt':unavailable_receipts,
        'off_cycle_http_receipts_excluded':off_cycle,
        'outside_or_immature_receipts_excluded':outside_or_immature,
        'row_limit_truncated':bool(truncated),'additional_twelvedata_calls':0,
        'no_new_scans_or_retry_calls':True,
        'existing_live_cron_changes':False,
        'existing_m1_freshness_guard_seconds':PAPER_MAX_SIGNAL_AGE_SECONDS,
        'reference_expiry_minutes':5,
        'verified_external_scheduler_send_timestamps':0,
        'warnings':[
            'The API does NOT schedule or reschedule cron. A SINGLE existing external job must be changed by the operator at the pre-registered UTC block boundaries; no extra scans per slot.',
            'A schedule target in seconds is an HTTP receipt TARGET, not guaranteed by cron-job.org or any other scheduler; verify second-level scheduling is possible before running.',
            'Arm assignment is by pre-registered UTC day (intention-to-treat), never by success, status, actual observed offset or desired hypothesis.',
            'Missing slots represent absence of matching persisted HTTP receipts, not proven missing cron dispatches; external manual scans are not authenticated as cron and can contaminate results.',
            'Receipt-to-slot mapping uses inferred five-minute boundaries; arrivals >=60 seconds into a slot are treated as off-cycle rather than silently reclassified.',
            'Readiness is conditional on observed provider fetch. A missing or late preflight request is NOT imputed as missing M1 at the provider.',
            'The A-B-B-A comparison is nonrandomized across days, with temporal market conditions, DST, trading sessions, broker execution and provider publication timing unobserved.',
            'Use observed HTTP offsets to evaluate adherence; caller-provided X-Scheduler-Sent-At-UTC timestamps are not authenticated scheduler data.',
            'No evidence of increased trading edge, execution price, profit or real-time broker 5-minute expiry is produced.',
        ],
    }


def _v2440_study_scan_rows(plan):
    """Bounded database-only retrieval for one pair / four-day study."""
    _paper_initialize()
    start=pd.Timestamp(plan['start_utc']).tz_convert('UTC')
    end=pd.Timestamp(plan['end_utc']).tz_convert('UTC')
    with _paper_db() as conn:
        rows=_paper_exec(conn, '''SELECT id,pair,scanned_at_utc,result_status,last_candles_json
                                  FROM paper_scan_runs
                                  WHERE pair=? AND scanned_at_utc>=? AND scanned_at_utc<?
                                  ORDER BY scanned_at_utc ASC LIMIT 5001''',
                          (plan['pair'],start.isoformat(),(end+pd.Timedelta(minutes=2)).isoformat())).fetchall()
    return rows[:5000],len(rows)>5000


@app.post('/api/backtest/research/timing-experiment/register',dependencies=[Depends(_paper_auth)])
def v2440_register_timing_experiment(req: V2440RegisterRequest):
    """Register a future immutable four-day timing observation before seeing outcomes."""
    saved=_v2440_register(req)
    return make_json_safe(_v2440_plan_public(saved))


@app.get('/api/backtest/research/timing-experiment/plan/{experiment_id}',dependencies=[Depends(_paper_auth)])
def v2440_timing_plan(experiment_id: str):
    """Retrieve registered block calendar; never controls a scheduler."""
    return make_json_safe(_v2440_plan_public(_v2440_fetch_plan(experiment_id)))


@app.get('/api/backtest/research/timing-experiment/report/{experiment_id}',dependencies=[Depends(_paper_auth)])
def v2440_timing_report(experiment_id: str):
    """Intention-to-treat, missing-inclusive descriptive outcome audit."""
    plan=_v2440_fetch_plan(experiment_id)
    rows,truncated=_v2440_study_scan_rows(plan)
    return make_json_safe(_v2440_report_from_rows(plan,rows,truncated=truncated))
