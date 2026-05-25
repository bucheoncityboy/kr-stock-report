"""TA-Lib-backed technical indicator calculations.

The engine consumes canonical :class:`data_pipeline.StockData` records and
returns :class:`data_pipeline.TechnicalIndicator` instances populated with
moving averages, MACD, RSI, Bollinger Bands, ATR, trend classification, and a
buy/sell/hold signal.  TA-Lib is used when available; a numerically compatible
pure-Python fallback keeps local/offline execution working when the native
TA-Lib wheel is not installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from math import isfinite, sqrt
from typing import Any, Iterable, Mapping

from data_pipeline import BollingerBand, StockData, TechnicalIndicator


class TrendDirection(str, Enum):
    """Korean trend labels derived from MA5/MA20/MA60 ordering."""

    UP = "상승"
    DOWN = "하락"
    SIDEWAYS = "횡보"


class TradingSignal(str, Enum):
    """Trading action labels generated from plan-defined indicator rules."""

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


@dataclass(frozen=True)
class IndicatorSeries:
    """Calculated indicator arrays aligned to the input stock data order."""

    ma5: list[float | None]
    ma20: list[float | None]
    ma60: list[float | None]
    macd: list[float | None]
    macd_signal: list[float | None]
    macd_histogram: list[float | None]
    rsi: list[float | None]
    bollinger_upper: list[float | None]
    bollinger_middle: list[float | None]
    bollinger_lower: list[float | None]
    bollinger_bandwidth: list[float | None]
    atr: list[float | None]
    source: str


class TechnicalAnalysisEngine:
    """Calculate TA-Lib technical indicators and plan-defined signals.

    Args:
        ma_periods: Moving-average periods to calculate. The plan requires
            ``(5, 20, 60)`` and the engine exposes those as MA5/MA20/MA60.
        rsi_period: RSI lookback period.
        bollinger_period: Bollinger middle-band SMA period.
        bollinger_stddev: Number of standard deviations for upper/lower bands.
        atr_period: ATR lookback period.
        macd_fast: MACD fast EMA period.
        macd_slow: MACD slow EMA period.
        macd_signal: MACD signal EMA period.
    """

    def __init__(
        self,
        ma_periods: tuple[int, int, int] = (5, 20, 60),
        rsi_period: int = 14,
        bollinger_period: int = 20,
        bollinger_stddev: float = 2.0,
        atr_period: int = 14,
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
    ) -> None:
        self.ma_periods = self._validate_periods(ma_periods, "ma_periods")
        self.rsi_period = self._validate_period(rsi_period, "rsi_period")
        self.bollinger_period = self._validate_period(bollinger_period, "bollinger_period")
        self.bollinger_stddev = self._validate_positive_float(bollinger_stddev, "bollinger_stddev")
        self.atr_period = self._validate_period(atr_period, "atr_period")
        self.macd_fast = self._validate_period(macd_fast, "macd_fast")
        self.macd_slow = self._validate_period(macd_slow, "macd_slow")
        self.macd_signal = self._validate_period(macd_signal, "macd_signal")
        if self.macd_fast >= self.macd_slow:
            raise ValueError("macd_fast must be smaller than macd_slow")

    def calculate(self, stock_data: Sequence[StockData]) -> list[TechnicalIndicator]:
        """Return technical indicators for each supplied stock data row.

        Args:
            stock_data: OHLCV rows for a single symbol. Rows may be unsorted;
                they are sorted by ``date`` before calculation.

        Returns:
            A list of :class:`TechnicalIndicator` records aligned to ascending
            dates. Missing lookback windows are represented by ``None`` fields.

        Raises:
            ValueError: If rows from multiple stock names are supplied.
        """

        if not stock_data:
            return []

        rows = sorted(stock_data, key=lambda row: row.date)
        names = {row.name for row in rows}
        if len(names) > 1:
            raise ValueError("stock_data must contain a single stock name")

        closes = [float(row.close) for row in rows]
        highs = [float(row.high) for row in rows]
        lows = [float(row.low) for row in rows]
        series = self._calculate_series(highs, lows, closes)

        indicators: list[TechnicalIndicator] = []
        for index, row in enumerate(rows):
            indicator = self._build_indicator(row, index, series)
            indicators.append(indicator)
        return indicators

    def calculate_latest(self, stock_data: Sequence[StockData]) -> TechnicalIndicator | None:
        """Return the latest technical indicator for a stock data window."""

        indicators = self.calculate(stock_data)
        return indicators[-1] if indicators else None

    def analyze_trend(self, indicator: TechnicalIndicator) -> TrendDirection:
        """Classify trend using the plan's MA ordering logic.

        ``MA5 > MA20 > MA60`` is 상승, ``MA5 < MA20 < MA60`` is 하락, and all
        incomplete or mixed configurations are 횡보.
        """

        ma5 = indicator.ma5
        ma20 = indicator.ma20
        ma60 = indicator.ma60
        if ma5 is None or ma20 is None or ma60 is None:
            return TrendDirection.SIDEWAYS
        if ma5 > ma20 > ma60:
            return TrendDirection.UP
        if ma5 < ma20 < ma60:
            return TrendDirection.DOWN
        return TrendDirection.SIDEWAYS

    def generate_signal(self, indicator: TechnicalIndicator) -> TradingSignal:
        """Generate a buy/sell/hold signal from MACD and RSI plan rules.

        Rules implemented:
        - RSI < 30: oversold buy signal.
        - RSI > 70: overbought sell signal.
        - MACD > signal line: buy signal.
        - Otherwise: hold, except bearish MACD during 하락 trend maps to sell.
        """

        trend = self.analyze_trend(indicator)
        if indicator.rsi is not None:
            if indicator.rsi < 30:
                return TradingSignal.BUY
            if indicator.rsi > 70:
                return TradingSignal.SELL

        if indicator.macd is None or indicator.macd_signal is None:
            return TradingSignal.HOLD
        if indicator.macd > indicator.macd_signal:
            return TradingSignal.BUY
        if indicator.macd < indicator.macd_signal and trend == TrendDirection.DOWN:
            return TradingSignal.SELL
        return TradingSignal.HOLD

    def _calculate_series(self, highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]) -> IndicatorSeries:
        talib_series = self._calculate_with_talib(highs, lows, closes)
        if talib_series is not None:
            return talib_series
        return self._calculate_with_fallback(highs, lows, closes)

    def _calculate_with_talib(
        self,
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
    ) -> IndicatorSeries | None:
        try:
            import numpy as np
            import talib
        except Exception:
            return None

        close_array = np.array(closes, dtype=float)
        high_array = np.array(highs, dtype=float)
        low_array = np.array(lows, dtype=float)
        ma_values = {
            period: self._clean_array(talib.MA(close_array, timeperiod=period))
            for period in self.ma_periods
        }
        macd, macd_signal, macd_histogram = talib.MACD(
            close_array,
            fastperiod=self.macd_fast,
            slowperiod=self.macd_slow,
            signalperiod=self.macd_signal,
        )
        upper, middle, lower = talib.BBANDS(
            close_array,
            timeperiod=self.bollinger_period,
            nbdevup=self.bollinger_stddev,
            nbdevdn=self.bollinger_stddev,
            matype=0,
        )
        upper_values = self._clean_array(upper)
        middle_values = self._clean_array(middle)
        lower_values = self._clean_array(lower)
        bandwidth = self._calculate_bandwidth(upper_values, middle_values, lower_values)

        return IndicatorSeries(
            ma5=ma_values[self.ma_periods[0]],
            ma20=ma_values[self.ma_periods[1]],
            ma60=ma_values[self.ma_periods[2]],
            macd=self._clean_array(macd),
            macd_signal=self._clean_array(macd_signal),
            macd_histogram=self._clean_array(macd_histogram),
            rsi=self._clean_array(talib.RSI(close_array, timeperiod=self.rsi_period)),
            bollinger_upper=upper_values,
            bollinger_middle=middle_values,
            bollinger_lower=lower_values,
            bollinger_bandwidth=bandwidth,
            atr=self._clean_array(talib.ATR(high_array, low_array, close_array, timeperiod=self.atr_period)),
            source="talib",
        )

    def _calculate_with_fallback(
        self,
        highs: Sequence[float],
        lows: Sequence[float],
        closes: Sequence[float],
    ) -> IndicatorSeries:
        ma5 = self._sma(closes, self.ma_periods[0])
        ma20 = self._sma(closes, self.ma_periods[1])
        ma60 = self._sma(closes, self.ma_periods[2])
        macd, macd_signal, macd_histogram = self._macd(closes)
        upper, middle, lower, bandwidth = self._bollinger(closes)
        return IndicatorSeries(
            ma5=ma5,
            ma20=ma20,
            ma60=ma60,
            macd=macd,
            macd_signal=macd_signal,
            macd_histogram=macd_histogram,
            rsi=self._rsi(closes),
            bollinger_upper=upper,
            bollinger_middle=middle,
            bollinger_lower=lower,
            bollinger_bandwidth=bandwidth,
            atr=self._atr(highs, lows, closes),
            source="fallback",
        )

    def _build_indicator(self, row: StockData, index: int, series: IndicatorSeries) -> TechnicalIndicator:
        bollinger = self._build_bollinger(
            series.bollinger_upper[index],
            series.bollinger_middle[index],
            series.bollinger_lower[index],
            series.bollinger_bandwidth[index],
        )
        provisional = TechnicalIndicator(
            name=row.name,
            date=row.date,
            ma5=self._to_decimal(series.ma5[index]),
            ma20=self._to_decimal(series.ma20[index]),
            ma60=self._to_decimal(series.ma60[index]),
            macd=self._to_decimal(series.macd[index]),
            macd_signal=self._to_decimal(series.macd_signal[index]),
            macd_histogram=self._to_decimal(series.macd_histogram[index]),
            rsi=self._round_float(series.rsi[index]),
            bollinger=bollinger,
            atr=self._to_decimal(series.atr[index]),
        )
        trend = self.analyze_trend(provisional)
        signal = self.generate_signal(provisional)
        reasons = self._signal_reasons(provisional, trend, signal)
        return TechnicalIndicator(
            name=provisional.name,
            date=provisional.date,
            ma5=provisional.ma5,
            ma20=provisional.ma20,
            ma60=provisional.ma60,
            macd=provisional.macd,
            macd_signal=provisional.macd_signal,
            macd_histogram=provisional.macd_histogram,
            rsi=provisional.rsi,
            bollinger=provisional.bollinger,
            atr=provisional.atr,
            metadata={
                "trend": trend.value,
                "signal": signal.value,
                "signal_reasons": reasons,
                "indicator_source": series.source,
                "parameters": self._parameter_metadata(),
            },
        )

    def _build_bollinger(
        self,
        upper: float | None,
        middle: float | None,
        lower: float | None,
        bandwidth: float | None,
    ) -> BollingerBand | None:
        upper_decimal = self._to_decimal(upper)
        middle_decimal = self._to_decimal(middle)
        lower_decimal = self._to_decimal(lower)
        if upper_decimal is None or middle_decimal is None or lower_decimal is None:
            return None
        return BollingerBand(
            upper=upper_decimal,
            middle=middle_decimal,
            lower=lower_decimal,
            bandwidth=self._round_float(bandwidth) or 0.0,
        )

    def _signal_reasons(
        self,
        indicator: TechnicalIndicator,
        trend: TrendDirection,
        signal: TradingSignal,
    ) -> list[str]:
        reasons: list[str] = [f"trend={trend.value}"]
        if indicator.ma5 is not None and indicator.ma20 is not None and indicator.ma60 is not None:
            if trend == TrendDirection.UP:
                reasons.append("MA5 > MA20 > MA60")
            elif trend == TrendDirection.DOWN:
                reasons.append("MA5 < MA20 < MA60")
        if indicator.macd is not None and indicator.macd_signal is not None:
            comparator = ">" if indicator.macd > indicator.macd_signal else "<="
            reasons.append(f"MACD {comparator} Signal")
        if indicator.rsi is not None:
            if indicator.rsi < 30:
                reasons.append("RSI < 30 oversold")
            elif indicator.rsi > 70:
                reasons.append("RSI > 70 overbought")
            else:
                reasons.append("30 <= RSI <= 70")
        reasons.append(f"signal={signal.value}")
        return reasons

    def _parameter_metadata(self) -> Mapping[str, Any]:
        return {
            "ma_periods": self.ma_periods,
            "macd_fast": self.macd_fast,
            "macd_slow": self.macd_slow,
            "macd_signal": self.macd_signal,
            "rsi_period": self.rsi_period,
            "bollinger_period": self.bollinger_period,
            "bollinger_stddev": self.bollinger_stddev,
            "atr_period": self.atr_period,
        }

    def _macd(self, closes: Sequence[float]) -> tuple[list[float | None], list[float | None], list[float | None]]:
        fast_ema = self._ema(closes, self.macd_fast)
        slow_ema = self._ema(closes, self.macd_slow)
        macd = [
            fast - slow if fast is not None and slow is not None else None
            for fast, slow in zip(fast_ema, slow_ema)
        ]
        signal = self._ema_optional(macd, self.macd_signal)
        histogram = [
            macd_value - signal_value if macd_value is not None and signal_value is not None else None
            for macd_value, signal_value in zip(macd, signal)
        ]
        return macd, signal, histogram

    def _bollinger(
        self,
        values: Sequence[float],
    ) -> tuple[list[float | None], list[float | None], list[float | None], list[float | None]]:
        upper: list[float | None] = []
        middle: list[float | None] = []
        lower: list[float | None] = []
        for index in range(len(values)):
            if index + 1 < self.bollinger_period:
                upper.append(None)
                middle.append(None)
                lower.append(None)
                continue
            window = values[index + 1 - self.bollinger_period : index + 1]
            mean = sum(window) / self.bollinger_period
            variance = sum((value - mean) ** 2 for value in window) / self.bollinger_period
            stddev = sqrt(variance)
            middle.append(mean)
            upper.append(mean + (self.bollinger_stddev * stddev))
            lower.append(mean - (self.bollinger_stddev * stddev))
        return upper, middle, lower, self._calculate_bandwidth(upper, middle, lower)

    def _rsi(self, closes: Sequence[float]) -> list[float | None]:
        if len(closes) <= self.rsi_period:
            return [None] * len(closes)

        rsi: list[float | None] = [None] * len(closes)
        gains: list[float] = []
        losses: list[float] = []
        for index in range(1, self.rsi_period + 1):
            change = closes[index] - closes[index - 1]
            gains.append(max(change, 0.0))
            losses.append(abs(min(change, 0.0)))

        average_gain = sum(gains) / self.rsi_period
        average_loss = sum(losses) / self.rsi_period
        rsi[self.rsi_period] = self._rsi_value(average_gain, average_loss)

        for index in range(self.rsi_period + 1, len(closes)):
            change = closes[index] - closes[index - 1]
            gain = max(change, 0.0)
            loss = abs(min(change, 0.0))
            average_gain = ((average_gain * (self.rsi_period - 1)) + gain) / self.rsi_period
            average_loss = ((average_loss * (self.rsi_period - 1)) + loss) / self.rsi_period
            rsi[index] = self._rsi_value(average_gain, average_loss)
        return rsi

    def _atr(self, highs: Sequence[float], lows: Sequence[float], closes: Sequence[float]) -> list[float | None]:
        if not highs:
            return []
        true_ranges = [highs[0] - lows[0]]
        for index in range(1, len(highs)):
            true_ranges.append(
                max(
                    highs[index] - lows[index],
                    abs(highs[index] - closes[index - 1]),
                    abs(lows[index] - closes[index - 1]),
                )
            )
        if len(true_ranges) < self.atr_period:
            return [None] * len(true_ranges)

        atr: list[float | None] = [None] * len(true_ranges)
        first_atr = sum(true_ranges[: self.atr_period]) / self.atr_period
        atr[self.atr_period - 1] = first_atr
        previous_atr = first_atr
        for index in range(self.atr_period, len(true_ranges)):
            previous_atr = ((previous_atr * (self.atr_period - 1)) + true_ranges[index]) / self.atr_period
            atr[index] = previous_atr
        return atr

    @staticmethod
    def _sma(values: Sequence[float], period: int) -> list[float | None]:
        averages: list[float | None] = []
        running_sum = 0.0
        for index, value in enumerate(values):
            running_sum += value
            if index >= period:
                running_sum -= values[index - period]
            if index + 1 >= period:
                averages.append(running_sum / period)
            else:
                averages.append(None)
        return averages

    @staticmethod
    def _ema(values: Sequence[float], period: int) -> list[float | None]:
        if len(values) < period:
            return [None] * len(values)

        ema: list[float | None] = [None] * len(values)
        multiplier = 2 / (period + 1)
        previous = sum(values[:period]) / period
        ema[period - 1] = previous
        for index in range(period, len(values)):
            previous = ((values[index] - previous) * multiplier) + previous
            ema[index] = previous
        return ema

    @staticmethod
    def _ema_optional(values: Sequence[float | None], period: int) -> list[float | None]:
        ema: list[float | None] = [None] * len(values)
        valid_seen = 0
        seed_values: list[float] = []
        previous: float | None = None
        multiplier = 2 / (period + 1)
        for index, value in enumerate(values):
            if value is None:
                continue
            valid_seen += 1
            if previous is None:
                seed_values.append(value)
                if valid_seen == period:
                    previous = sum(seed_values) / period
                    ema[index] = previous
                continue
            previous = ((value - previous) * multiplier) + previous
            ema[index] = previous
        return ema

    @staticmethod
    def _rsi_value(average_gain: float, average_loss: float) -> float:
        if average_loss == 0:
            return 100.0 if average_gain > 0 else 50.0
        relative_strength = average_gain / average_loss
        return 100 - (100 / (1 + relative_strength))

    @staticmethod
    def _calculate_bandwidth(
        upper: Sequence[float | None],
        middle: Sequence[float | None],
        lower: Sequence[float | None],
    ) -> list[float | None]:
        bandwidth: list[float | None] = []
        for upper_value, middle_value, lower_value in zip(upper, middle, lower):
            if upper_value is None or middle_value in (None, 0) or lower_value is None:
                bandwidth.append(None)
            else:
                bandwidth.append((upper_value - lower_value) / middle_value)
        return bandwidth

    @staticmethod
    def _clean_array(values: Iterable[Any]) -> list[float | None]:
        cleaned: list[float | None] = []
        for value in values:
            try:
                float_value = float(value)
            except (TypeError, ValueError):
                cleaned.append(None)
                continue
            cleaned.append(float_value if isfinite(float_value) else None)
        return cleaned

    @staticmethod
    def _to_decimal(value: float | None) -> Decimal | None:
        if value is None or not isfinite(value):
            return None
        return Decimal(str(round(value, 6)))

    @staticmethod
    def _round_float(value: float | None) -> float | None:
        if value is None or not isfinite(value):
            return None
        return round(value, 6)

    @staticmethod
    def _validate_period(value: int, field_name: str) -> int:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field_name} must be a positive integer")
        return value

    @classmethod
    def _validate_periods(cls, values: tuple[int, int, int], field_name: str) -> tuple[int, int, int]:
        if len(values) != 3:
            raise ValueError(f"{field_name} must contain exactly three periods")
        return tuple(cls._validate_period(value, field_name) for value in values)  # type: ignore[return-value]

    @staticmethod
    def _validate_positive_float(value: float, field_name: str) -> float:
        value = float(value)
        if value <= 0:
            raise ValueError(f"{field_name} must be positive")
        return value
