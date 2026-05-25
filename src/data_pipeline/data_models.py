"""Core data schema definitions for the quantitative data pipeline.

This module defines the canonical dataclasses that represent financial
market data, narrative materials, technical indicators, and analysis
reports flowing through the pipeline. Every upstream source (KRX,
news/DART, technical calculator) produces records that conform to one
of these schemas, and every downstream consumer reads them.

Field names follow English conventions with Korean aliases documented
in each class's Attributes section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Mapping


class MaterialCategory(str, Enum):
    """Narrative material lifecycle state for a stock.

    APPEAR (등장):
        A new catalyst or material event appears for the stock.
    SUSTAIN (유지):
        An existing material remains active or is reinforced.
    DISAPPEAR (소멸):
        A material weakens, ends, or turns into risk.
    """

    APPEAR = "appear"
    SUSTAIN = "sustain"
    DISAPPEAR = "disappear"


@dataclass(frozen=True)
class StockData:
    """Daily Korean stock market OHLCV data with foreign ownership ratio.

    Corresponds to a single trading-day row from KRX or a similar data feed.

    Attributes:
        name: 종목명 — stock ticker symbol or company name.
        date: 날짜 — trading date.
        open: 시가 — opening price.
        high: 고가 — intraday high price.
        low: 저가 — intraday low price.
        close: 종가 — closing price.
        volume: 총거래량 — total number of shares traded.
        foreign_ratio: 외식비율 — foreign ownership ratio (percentage).
        change_pct: 등락률 — daily price change in percent.
        trade_amount: 거래대금 — total transaction amount (KRW).
        metadata: Supplementary fields from the original source.
    """

    name: str
    date: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    foreign_ratio: float
    change_pct: float
    trade_amount: int
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Material:
    """A narrative material event for a stock.

    Materials are extracted from news articles, DART disclosures,
    analyst reports, or other textual sources.  Each record describes
    one material appearance, continuation, or disappearance event.

    Attributes:
        name: 종목명 — stock ticker or company name.
        date: 날짜 — event date.
        content: 내용 — raw or summarised material text.
        category: 카테고리 — lifecycle phase (APPEAR / SUSTAIN / DISAPPEAR).
        source: Origin source label (e.g. ``news``, ``dart``, ``analyst``).
        metadata: Supplementary fields from extraction.
    """

    name: str
    date: date
    content: str
    category: MaterialCategory
    source: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BollingerBand:
    """Bollinger Band values for a single trading day.

    Attributes:
        upper: Upper band (middle + k * std).
        middle: Middle band (SMA).
        lower: Lower band (middle - k * std).
        bandwidth: (upper - lower) / middle, normalised measure.
    """

    upper: Decimal
    middle: Decimal
    lower: Decimal
    bandwidth: float = 0.0


@dataclass(frozen=True)
class TechnicalIndicator:
    """Technical analysis indicators for a stock on a given date.

    Computed from the corresponding ``StockData`` window.  Every field
    is optional so that partial indicator sets (e.g. only RSI) are valid.

    Attributes:
        name: 종목명 — stock ticker or company name.
        date: 날짜 — indicator date.
        ma5: 5-day simple moving average.
        ma20: 20-day simple moving average.
        ma60: 60-day simple moving average.
        macd: MACD line value.
        macd_signal: MACD signal line value.
        macd_histogram: MACD histogram (MACD - signal).
        rsi: Relative Strength Index (0–100).
        bollinger: Bollinger Band components (upper / middle / lower).
        atr: Average True Range.
        metadata: Supplementary computation parameters.
    """

    name: str
    date: date
    ma5: Decimal | None = None
    ma20: Decimal | None = None
    ma60: Decimal | None = None
    macd: Decimal | None = None
    macd_signal: Decimal | None = None
    macd_histogram: Decimal | None = None
    rsi: float | None = None
    bollinger: BollingerBand | None = None
    atr: Decimal | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Report:
    """Consolidated investment analysis report for a stock.

    A ``Report`` aggregates material analysis, technical indicator
    evaluation, and a final opinion with risk assessment.

    Attributes:
        name: 종목명 — stock ticker or company name.
        date: 날짜 — report creation date.
        summary: 요약 — executive summary of the report.
        material_analysis: 재료분석 — narrative material evaluation.
        technical_analysis: 기술적분석 — technical indicator evaluation.
        overall_opinion: 종합의견 — final investment opinion.
        risk: 리스크 — identified risk factors.
        created_at: Timestamp when the report was generated.
        metadata: Supplementary generation context.
    """

    name: str
    date: date
    summary: str
    material_analysis: str
    technical_analysis: str
    overall_opinion: str
    risk: str
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Mapping[str, Any] = field(default_factory=dict)


__all__ = [
    "BollingerBand",
    "Material",
    "MaterialCategory",
    "Report",
    "StockData",
    "TechnicalIndicator",
]
