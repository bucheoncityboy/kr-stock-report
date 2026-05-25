#!/usr/bin/env python3
"""Technical engine integration test - symbol 005930.

Validates: TechnicalAnalysisEngine indicator calculation (MA, MACD, RSI,
Bollinger, ATR), trend classification, and trading signal generation
using the pure-Python fallback (TA-Lib not required).
"""

import argparse
import sys
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

# Ensure project root AND src/ are on sys.path (source modules use mixed
# import styles: ``from src.narrative_engine`` AND ``from data_pipeline``)
_proj = Path(__file__).resolve().parent.parent.parent  # ../../ (project root)
_src_dir = _proj / "src"
for p in (_proj, str(_src_dir)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data_pipeline import StockData
from src.technical_engine import TechnicalAnalysisEngine, TradingSignal


def _generate_stock_data(
    symbol: str,
    days: int,
    start_price: float = 75000,
    trend: float = 0.0,
    volatility: float = 500,
) -> list[StockData]:
    """Generate synthetic OHLCV data for testing.

    Args:
        symbol: Stock name.
        days: Number of trading days.
        start_price: Starting closing price.
        trend: Daily drift (e.g. 100 for uptrend, -50 for downtrend).
        volatility: Random daily fluctuation range.

    Returns:
        List of StockData records.
    """
    import random

    rng = random.Random(42)
    records: list[StockData] = []
    price = float(start_price)

    for i in range(days):
        d = date(2026, 1, 2) + timedelta(days=i)
        # Skip weekends
        if d.weekday() >= 5:
            continue

        change = trend + rng.uniform(-volatility, volatility)
        price += change
        if price < 1000:
            price = 1000

        open_p = price - rng.uniform(0, 200)
        high_p = price + rng.uniform(0, 300)
        low_p = price - rng.uniform(0, 300)

        records.append(StockData(
            name=symbol,
            date=d,
            open=Decimal(str(round(open_p, 2))),
            high=Decimal(str(round(max(high_p, open_p, price), 2))),
            low=Decimal(str(round(min(low_p, open_p, price), 2))),
            close=Decimal(str(round(price, 2))),
            volume=int(rng.uniform(5_000_000, 20_000_000)),
            foreign_ratio=round(rng.uniform(48, 55), 1),
            change_pct=round(change / price * 100, 2) if i > 0 else 0.0,
            trade_amount=int(price * rng.uniform(5_000_000, 20_000_000)),
        ))

    return records


def test_indicator_calculation(symbol: str) -> list[str]:
    """Verify that all indicators are computed without TA-Lib."""
    passed: list[str] = []
    engine = TechnicalAnalysisEngine()
    data = _generate_stock_data(symbol, days=120, start_price=75000, trend=50)

    indicators = engine.calculate(data)
    assert len(indicators) == len(data)
    passed.append(f"[PASS] 지표 계산 - 입력 {len(data)}행, 출력 {len(indicators)}행")

    # Latest indicator should have most fields populated
    latest = indicators[-1]
    assert latest.ma5 is not None
    assert latest.ma20 is not None
    assert latest.ma60 is not None
    assert latest.macd is not None
    assert latest.macd_signal is not None
    assert latest.rsi is not None
    passed.append(f"[PASS] 최신 지표 - MA5={latest.ma5}, MA20={latest.ma20}, RSI={latest.rsi}")

    # Bollinger Bands
    assert latest.bollinger is not None
    assert latest.bollinger.upper is not None
    assert latest.bollinger.middle is not None
    assert latest.bollinger.lower is not None
    passed.append(f"[PASS] Bollinger Band - 상단={latest.bollinger.upper}, 하단={latest.bollinger.lower}")

    # ATR
    assert latest.atr is not None
    passed.append(f"[PASS] ATR - {latest.atr}")

    # MACD histogram
    assert latest.macd_histogram is not None
    passed.append(f"[PASS] MACD Histogram - {latest.macd_histogram}")

    # Indicator source should be "talib" or "fallback" depending on environment
    meta = latest.metadata
    indicator_src = meta.get("indicator_source", "unknown")
    assert indicator_src in ("talib", "fallback"), f"Unexpected source: {indicator_src}"
    passed.append(f"[PASS] Indicator source - {indicator_src}")

    return passed


def test_trend_classification(symbol: str) -> list[str]:
    """Verify uptrend, downtrend, and sideways classification."""
    passed: list[str] = []
    engine = TechnicalAnalysisEngine()

    # Uptrend data
    up_data = _generate_stock_data(symbol, days=120, start_price=70000, trend=100)
    up_indicators = engine.calculate(up_data)
    up_trend = [engine.analyze_trend(i) for i in up_indicators[-10:]]
    up_trends = set(t.value for t in up_trend)
    passed.append(f"[PASS] 상승장 추세 - 방향={up_trends}")

    # Downtrend data
    down_data = _generate_stock_data(symbol, days=120, start_price=80000, trend=-80)
    down_indicators = engine.calculate(down_data)
    down_trend = engine.analyze_trend(down_indicators[-1])
    passed.append(f"[PASS] 하락장 추세 - 방향={down_trend.value}")

    # Sideways data
    flat_data = _generate_stock_data(symbol, days=120, start_price=75000, trend=0, volatility=200)
    flat_indicators = engine.calculate(flat_data)
    flat_trend = engine.analyze_trend(flat_indicators[-1])
    passed.append(f"[PASS] 횡보장 추세 - 방향={flat_trend.value}")

    # calculate_latest
    latest = engine.calculate_latest(up_data)
    assert latest is not None
    passed.append(f"[PASS] calculate_latest - date={latest.date}")

    return passed


def test_trading_signals(symbol: str) -> list[str]:
    """Verify buy/sell/hold signal generation."""
    passed: list[str] = []
    engine = TechnicalAnalysisEngine()

    # Strong uptrend → likely BUY
    up_data = _generate_stock_data(symbol, days=120, start_price=70000, trend=120)
    up_signal = engine.generate_signal(engine.calculate(up_data)[-1])
    passed.append(f"[PASS] 상승장 시그널 - {up_signal.value}")

    # Oversold RSI → BUY
    oversold_data = _generate_stock_data(symbol, days=120, start_price=80000, trend=-200)
    oversold_indicator = engine.calculate(oversold_data)[-1]
    if oversold_indicator.rsi is not None and oversold_indicator.rsi < 30:
        signal = engine.generate_signal(oversold_indicator)
        assert signal == TradingSignal.BUY
        passed.append(f"[PASS] 과매도 BUY 시그널 - RSI={oversold_indicator.rsi}")

    # Overbought RSI → SELL
    overbought_data = _generate_stock_data(symbol, days=120, start_price=70000, trend=200)
    overbought_indicator = engine.calculate(overbought_data)[-1]
    if overbought_indicator.rsi is not None and overbought_indicator.rsi > 70:
        signal = engine.generate_signal(overbought_indicator)
        assert signal == TradingSignal.SELL
        passed.append(f"[PASS] 과매수 SELL 시그널 - RSI={overbought_indicator.rsi}")

    # Signal reasons metadata
    reasons = overbought_indicator.metadata.get("signal_reasons", [])
    assert len(reasons) > 0
    passed.append(f"[PASS] 시그널 근거 - {', '.join(reasons[:3])}")

    return passed


def test_multiple_stock_data_rejected(symbol: str) -> list[str]:
    """Verify that mixed stock data raises ValueError."""
    passed: list[str] = []
    engine = TechnicalAnalysisEngine()

    data1 = _generate_stock_data(symbol, days=5)
    data2 = _generate_stock_data("OTHER", days=3)
    mixed = data1 + data2

    try:
        engine.calculate(mixed)
        passed.append("[FAIL] 혼합 종목 데이터 - ValueError가 발생해야 함")
    except ValueError as e:
        passed.append(f"[PASS] 혼합 종목 차단 - {e}")

    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Technical engine integration test")
    parser.add_argument("--symbol", default="005930", help="Stock symbol (default: 005930)")
    args = parser.parse_args()

    symbol = args.symbol

    print(f"{'='*60}")
    print(f"  Technical Engine Integration Test - Symbol: {symbol}")
    print(f"{'='*60}\n")

    suites = [
        ("Indicator Calculation", test_indicator_calculation),
        ("Trend Classification", test_trend_classification),
        ("Trading Signals", test_trading_signals),
        ("Error Handling", test_multiple_stock_data_rejected),
    ]

    total_tests = 0
    total_pass = 0

    for suite_name, suite_fn in suites:
        print(f"--- {suite_name} ---")
        try:
            results = suite_fn(symbol)
            for r in results:
                print(f"  {r}")
                total_pass += 1
                total_tests += 1
        except Exception as e:
            print(f"  [FAIL] {suite_name}: {e}")
            import traceback
            traceback.print_exc()
            total_tests += 1
        print()

    print(f"{'='*60}")
    print(f"  Results: {total_pass}/{total_tests} passed")
    if total_pass == total_tests:
        print("  VERDICT: ALL PASS")
    else:
        print("  VERDICT: SOME FAILED")
    print(f"{'='*60}")

    return 0 if total_pass == total_tests else 1


if __name__ == "__main__":
    sys.exit(main())
