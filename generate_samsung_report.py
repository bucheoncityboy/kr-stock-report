from __future__ import annotations

import json
import math
import re
import sys
from datetime import date, datetime
from decimal import Decimal
from html import escape
from pathlib import Path
from typing import Any, Iterable

import yfinance as yf


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from src.data_pipeline import StockData, TechnicalIndicator  # noqa: E402
from src.technical_engine import (  # noqa: E402
    TechnicalAnalysisEngine,
    TradingSignal,
    TrendDirection,
)


TICKER = "005930.KS"
STOCK_NAME = "005930"
COMPANY_NAME_KR = "삼성전자"


def _scalar(value: Any) -> Any:
    """Return a plain scalar from pandas/numpy values without hiding data errors."""
    if hasattr(value, "item"):
        return value.item()
    return value


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    value = _scalar(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _to_decimal(value: Any) -> Decimal:
    value = _scalar(value)
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"Invalid numeric value from yfinance: {value!r}")
    return Decimal(str(value))


def _format_int(value: Any, default: str = "-", suffix: str = "") -> str:
    number = _to_float(value)
    if number is None:
        return default
    return f"{int(round(number)):,}{suffix}"


def _format_price(value: Any, default: str = "-") -> str:
    number = _to_float(value)
    if number is None:
        return default
    return f"{int(round(number)):,}원"


def _format_plain_number(value: Any, digits: int = 2, default: str = "-") -> str:
    number = _to_float(value)
    if number is None:
        return default
    return f"{number:,.{digits}f}"


def _format_market_cap(value: Any) -> str:
    number = _to_float(value)
    if number is None:
        return "-"
    trillion_krw = number / 1_000_000_000_000
    return f"{trillion_krw:,.1f}조 원"


def _format_volume(value: Any) -> str:
    number = _to_float(value)
    if number is None:
        return "-"
    if number >= 100_000_000:
        return f"{number / 100_000_000:,.2f}억주"
    if number >= 10_000:
        return f"{number / 10_000:,.1f}만주"
    return f"{int(round(number)):,}주"


def _format_percent(value: Any, default: str = "-") -> str:
    number = _to_float(value)
    if number is None:
        return default
    if abs(number) <= 1:
        number *= 100
    return f"{number:.2f}%"


def _safe_info_value(info: dict[str, Any], key: str, default: Any) -> Any:
    value = info.get(key, default)
    if value is None:
        return default
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return default
    return value


def _normalize_download_columns(data: Any) -> Any:
    if data.empty:
        raise ValueError("yfinance returned no daily price data for 005930.KS")

    if hasattr(data.columns, "nlevels") and data.columns.nlevels > 1:
        levels = [list(data.columns.get_level_values(i)) for i in range(data.columns.nlevels)]
        if TICKER in levels[-1]:
            data = data.xs(TICKER, axis=1, level=data.columns.nlevels - 1)
        elif TICKER in levels[0]:
            data = data.xs(TICKER, axis=1, level=0)
        else:
            data = data.copy()
            data.columns = [column[0] for column in data.columns]

    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required yfinance columns: {', '.join(missing)}")

    data = data.dropna(subset=required_columns)
    if data.empty:
        raise ValueError("All downloaded yfinance rows contain missing OHLCV values")
    return data


def fetch_yfinance_data() -> tuple[Any, dict[str, Any]]:
    prices = yf.download(TICKER, period="1y", progress=False, auto_adjust=False)
    prices = _normalize_download_columns(prices)
    info = yf.Ticker(TICKER).info
    if not isinstance(info, dict):
        raise ValueError("yfinance returned unexpected company info payload")
    return prices, info


def convert_to_stock_data(prices: Any) -> list[StockData]:
    stock_data: list[StockData] = []
    for index, row in prices.iterrows():
        open_price = _to_decimal(row["Open"])
        high_price = _to_decimal(row["High"])
        low_price = _to_decimal(row["Low"])
        close_price = _to_decimal(row["Close"])
        volume = int(_scalar(row["Volume"]))

        if open_price == 0:
            raise ValueError(f"Open price is zero on {index.date()}")

        change_pct = float((close_price / open_price - Decimal("1")) * Decimal("100"))
        trade_amount = int(Decimal(volume) * close_price)

        stock_data.append(
            StockData(
                name=STOCK_NAME,
                date=index.date(),
                open=open_price,
                high=high_price,
                low=low_price,
                close=close_price,
                volume=volume,
                foreign_ratio=0.0,
                change_pct=change_pct,
                trade_amount=trade_amount,
                metadata={"source": "yfinance", "ticker": TICKER},
            )
        )

    if len(stock_data) < 2:
        raise ValueError("At least two trading days are required to build the report")
    return stock_data


def calculate_technical_analysis(
    stock_data: list[StockData],
) -> tuple[list[TechnicalIndicator], TechnicalIndicator, TrendDirection, TradingSignal]:
    engine = TechnicalAnalysisEngine()
    indicators = engine.calculate(stock_data)
    if not indicators:
        raise ValueError("TechnicalAnalysisEngine returned no indicators")
    latest_indicator = indicators[-1]
    trend = engine.analyze_trend(latest_indicator)
    signal = engine.generate_signal(latest_indicator)
    return indicators, latest_indicator, trend, signal


def _indicator_series(
    indicators: list[TechnicalIndicator], stock_count: int, field_name: str
) -> list[float | None]:
    values = [_to_float(getattr(indicator, field_name, None)) for indicator in indicators]
    if len(values) < stock_count:
        values = [None] * (stock_count - len(values)) + values
    return values[-stock_count:]


def _enum_key(value: Any) -> str:
    if hasattr(value, "name"):
        return str(value.name).upper()
    raw_value = getattr(value, "value", value)
    return str(raw_value).upper()


def _trend_label_and_class(trend: TrendDirection) -> tuple[str, str]:
    key = _enum_key(trend)
    if any(token in key for token in ("UP", "BULL", "RISING", "상승")):
        return "상승 추세", "positive"
    if any(token in key for token in ("DOWN", "BEAR", "FALLING", "하락")):
        return "하락 추세", "negative"
    return "중립·횡보", "neutral"


def _signal_label_and_class(signal: TradingSignal) -> tuple[str, str]:
    key = _enum_key(signal)
    if "BUY" in key or "매수" in key:
        return "매수", "positive"
    if "SELL" in key or "매도" in key:
        return "매도", "negative"
    return "관망", "neutral"


def _rsi_label(value: Any) -> str:
    rsi = _to_float(value)
    if rsi is None:
        return "-"
    if rsi >= 70:
        return "과매수"
    if rsi <= 30:
        return "과매도"
    return "중립"


def _first_sentences(text: str, max_sentences: int = 3) -> str:
    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        return "Yahoo Finance에서 사업 설명을 제공하지 않았습니다."
    pieces = re.findall(r"[^.!?。]+[.!?。]?", clean_text)
    selected = " ".join(piece.strip() for piece in pieces[:max_sentences]).strip()
    return selected or clean_text


def _js_number_list(values: Iterable[Any]) -> list[float | None]:
    return [_to_float(value) for value in values]


def _json_script(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def generate_html(
    stock_data: list[StockData],
    info: dict[str, Any],
    indicators: list[TechnicalIndicator],
    latest_indicator: TechnicalIndicator,
    trend: TrendDirection,
    signal: TradingSignal,
) -> str:
    latest = stock_data[-1]
    previous = stock_data[-2]
    current_price = _to_float(latest.close)
    previous_close = _to_float(previous.close)
    if current_price is None or previous_close is None:
        raise ValueError("Latest close prices are not numeric")

    daily_change = current_price - previous_close
    daily_change_pct = daily_change / previous_close * 100 if previous_close else latest.change_pct
    change_class = "positive" if daily_change >= 0 else "negative"
    change_symbol = "△" if daily_change >= 0 else "▽"

    market_cap = _safe_info_value(info, "marketCap", None)
    trailing_pe = _safe_info_value(info, "trailingPE", None)
    trailing_eps = _safe_info_value(info, "trailingEps", None)
    fifty_two_week_high = _safe_info_value(
        info, "fiftyTwoWeekHigh", max(_to_float(item.high) or 0 for item in stock_data)
    )
    fifty_two_week_low = _safe_info_value(
        info, "fiftyTwoWeekLow", min(_to_float(item.low) or 0 for item in stock_data)
    )
    dividend_yield = _safe_info_value(info, "dividendYield", None)
    sector = str(_safe_info_value(info, "sector", "-"))
    industry = str(_safe_info_value(info, "industry", "-"))
    business_summary = str(_safe_info_value(info, "longBusinessSummary", ""))

    trend_label, trend_class = _trend_label_and_class(trend)
    signal_label, signal_class = _signal_label_and_class(signal)

    bollinger = latest_indicator.bollinger
    macd = _to_float(latest_indicator.macd)
    macd_signal = _to_float(latest_indicator.macd_signal)
    macd_state = "-"
    macd_class = "neutral"
    if macd is not None and macd_signal is not None:
        operator = ">" if macd >= macd_signal else "<"
        macd_class = "positive" if macd >= macd_signal else "negative"
        macd_state = f"MACD {macd:,.2f} {operator} Signal {macd_signal:,.2f}"

    dates = [item.date.isoformat() if isinstance(item.date, date) else str(item.date) for item in stock_data]
    closes = _js_number_list(item.close for item in stock_data)
    volumes = [item.volume for item in stock_data]
    ma5 = _indicator_series(indicators, len(stock_data), "ma5")
    ma20 = _indicator_series(indicators, len(stock_data), "ma20")
    ma60 = _indicator_series(indicators, len(stock_data), "ma60")

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    report_date = latest.date.strftime("%Y년 %-m월 %-d일") if sys.platform != "win32" else f"{latest.date.year}년 {latest.date.month}월 {latest.date.day}일"

    metrics = [
        ("시가총액", _format_market_cap(market_cap)),
        ("PER", _format_plain_number(trailing_pe, 2)),
        ("EPS", _format_price(trailing_eps)),
        ("52주 최고가", _format_price(fifty_two_week_high)),
        ("52주 최저가", _format_price(fifty_two_week_low)),
        ("거래량", _format_volume(latest.volume)),
        ("배당수익률", _format_percent(dividend_yield)),
        ("거래대금", _format_market_cap(latest.trade_amount)),
    ]

    metric_cells = "\n".join(
        f'<div class="metric-cell"><span class="metric-label">{escape(label)}</span><strong>{escape(value)}</strong></div>'
        for label, value in metrics
    )

    technical_rows = [
        (
            "추세 방향",
            f'<span class="indicator {trend_class}"><span class="dot"></span>{escape(trend_label)}</span>',
        ),
        (
            "트레이딩 시그널",
            f'<span class="indicator {signal_class}"><span class="dot"></span>{escape(signal_label)}</span>',
        ),
        ("RSI(14)", f"{_format_plain_number(latest_indicator.rsi, 2)} <span class=\"muted\">({_rsi_label(latest_indicator.rsi)})</span>"),
        ("MACD 상태", f'<span class="indicator {macd_class}"><span class="dot"></span>{escape(macd_state)}</span>'),
        (
            "볼린저 밴드",
            (
                f"상단 {_format_price(bollinger.upper)} · "
                f"중심 {_format_price(bollinger.middle)} · "
                f"하단 {_format_price(bollinger.lower)} · "
                f"폭 {_format_plain_number(bollinger.bandwidth, 2)}"
            ),
        ),
        ("ATR(14)", _format_plain_number(latest_indicator.atr, 2)),
    ]

    technical_table = "\n".join(
        f'<tr><th scope="row">{escape(label)}</th><td>{value}</td></tr>'
        for label, value in technical_rows
    )

    company_description = escape(_first_sentences(business_summary))

    return f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>삼성전자 기술 리포트 | 005930</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;900&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #FAFAF8;
      --text-primary: #1A1A1A;
      --text-secondary: #5A5A5A;
      --accent: #1B3A5C;
      --accent-light: #2E5A88;
      --positive: #1B7A3D;
      --negative: #B22222;
      --border: #D4D4D0;
      --card-bg: #FFFFFF;
      --header-bg: #1B3A5C;
      --section-bg: #F5F5F0;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text-primary);
      font-family: 'Noto Sans KR', Arial, sans-serif;
      line-height: 1.6;
    }}

    .page {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 24px;
    }}

    .masthead {{
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 16px;
      align-items: end;
      background: var(--header-bg);
      color: white;
      border: 1px solid var(--accent);
      padding: 30px 34px;
    }}

    .identity {{ grid-column: span 7; }}
    .price-panel {{ grid-column: span 5; text-align: right; }}

    .kicker {{
      display: block;
      font-size: 13px;
      letter-spacing: 0.14em;
      color: rgba(255,255,255,0.76);
      text-transform: uppercase;
      margin-bottom: 8px;
    }}

    h1 {{
      margin: 0;
      font-size: clamp(36px, 6vw, 64px);
      line-height: 1.05;
      font-weight: 900;
      letter-spacing: -0.05em;
    }}

    .ticker {{
      margin-left: 10px;
      font-size: 18px;
      font-weight: 500;
      color: rgba(255,255,255,0.78);
      letter-spacing: 0;
    }}

    .subtitle {{
      margin: 14px 0 0;
      color: rgba(255,255,255,0.72);
      font-size: 15px;
    }}

    .current-price {{
      font-size: clamp(42px, 7vw, 72px);
      line-height: 1;
      font-weight: 900;
      letter-spacing: -0.06em;
    }}

    .change-line {{
      margin-top: 12px;
      font-size: 18px;
      font-weight: 700;
    }}

    .positive {{ color: var(--positive); }}
    .negative {{ color: var(--negative); }}
    .neutral {{ color: var(--text-secondary); }}
    .masthead .positive {{ color: #75D59A; }}
    .masthead .negative {{ color: #F0A0A0; }}

    section {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-top: 3px solid var(--accent);
      margin-top: 18px;
      padding: 24px;
    }}

    .section-title {{
      margin: 0 0 18px;
      font-size: 22px;
      font-weight: 900;
      letter-spacing: -0.04em;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }}

    .metrics-grid {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      border-top: 1px solid var(--border);
      border-left: 1px solid var(--border);
    }}

    .metric-cell {{
      min-height: 96px;
      padding: 18px;
      border-right: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      background: var(--section-bg);
    }}

    .metric-label {{
      display: block;
      color: var(--text-secondary);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: -0.01em;
      margin-bottom: 10px;
    }}

    .metric-cell strong {{
      display: block;
      color: var(--text-primary);
      font-size: 24px;
      font-weight: 900;
      letter-spacing: -0.05em;
    }}

    .chart-section {{ position: relative; }}

    .chart-shell {{
      position: relative;
      width: 100%;
      height: 450px;
      border: 1px solid var(--border);
      background: #fff;
    }}

    #priceChart {{
      display: block;
      width: 100%;
      height: 100%;
    }}

    .tooltip {{
      position: absolute;
      display: none;
      pointer-events: none;
      z-index: 10;
      min-width: 150px;
      background: rgba(255,255,255,0.96);
      border: 1px solid var(--accent);
      padding: 8px 10px;
      font-size: 12px;
      color: var(--text-primary);
    }}

    .two-column {{
      display: grid;
      grid-template-columns: repeat(12, 1fr);
      gap: 18px;
    }}

    .technical {{ grid-column: span 7; }}
    .company {{ grid-column: span 5; }}

    .indicator-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 15px;
    }}

    .indicator-table th,
    .indicator-table td {{
      border-bottom: 1px solid var(--border);
      padding: 14px 8px;
      vertical-align: middle;
    }}

    .indicator-table th {{
      width: 34%;
      text-align: left;
      color: var(--text-secondary);
      font-weight: 700;
    }}

    .indicator-table td {{
      text-align: right;
      font-weight: 700;
    }}

    .indicator {{
      display: inline-flex;
      align-items: center;
      justify-content: flex-end;
      gap: 7px;
    }}

    .dot {{
      display: inline-block;
      width: 9px;
      height: 9px;
      background: currentColor;
      border-radius: 50%;
    }}

    .muted {{ color: var(--text-secondary); font-weight: 500; }}

    .company-meta {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0;
      border-top: 1px solid var(--border);
      border-left: 1px solid var(--border);
      margin-bottom: 18px;
    }}

    .company-meta div {{
      padding: 14px;
      border-right: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      background: var(--section-bg);
    }}

    .company-meta span {{
      display: block;
      color: var(--text-secondary);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 4px;
    }}

    .company-meta strong {{ font-size: 15px; }}

    .description {{
      margin: 0;
      color: var(--text-primary);
      font-size: 15px;
      text-align: justify;
    }}

    footer {{
      margin: 26px 0 0;
      padding: 18px 0 4px;
      border-top: 1px solid var(--border);
      text-align: center;
      color: var(--text-secondary);
      font-size: 12px;
    }}

    footer p {{ margin: 4px 0; }}

    @media (max-width: 900px) {{
      .masthead, .two-column {{ display: block; }}
      .price-panel {{ text-align: left; margin-top: 22px; }}
      .metrics-grid {{ grid-template-columns: repeat(2, 1fr); }}
      .technical, .company {{ margin-top: 18px; }}
      .chart-shell {{ height: 380px; }}
    }}

    @media (max-width: 560px) {{
      .page {{ padding: 12px; }}
      .masthead, section {{ padding: 18px; }}
      .metrics-grid, .company-meta {{ grid-template-columns: 1fr; }}
      .indicator-table th, .indicator-table td {{ display: block; width: 100%; text-align: left; }}
      .indicator-table td {{ padding-top: 0; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header class="masthead">
      <div class="identity">
        <span class="kicker">Technical Market Report</span>
        <h1>{COMPANY_NAME_KR}<span class="ticker">005930</span></h1>
        <p class="subtitle">기준일 {escape(report_date)} · Yahoo Finance 1년 일별 OHLCV</p>
      </div>
      <div class="price-panel">
        <div class="current-price">{escape(_format_price(current_price))}</div>
        <div class="change-line {change_class}">{change_symbol} {escape(_format_price(abs(daily_change)))} ({daily_change_pct:+.2f}%)</div>
      </div>
    </header>

    <section aria-labelledby="metrics-title">
      <h2 id="metrics-title" class="section-title">핵심 지표</h2>
      <div class="metrics-grid">
        {metric_cells}
      </div>
    </section>

    <section class="chart-section" aria-labelledby="chart-title">
      <h2 id="chart-title" class="section-title">주가 추세 (1년)</h2>
      <div class="chart-shell">
        <canvas id="priceChart" aria-label="삼성전자 1년 주가와 이동평균선 차트"></canvas>
        <div id="chartTooltip" class="tooltip"></div>
      </div>
    </section>

    <div class="two-column">
      <section class="technical" aria-labelledby="technical-title">
        <h2 id="technical-title" class="section-title">기술 지표</h2>
        <table class="indicator-table">
          <tbody>
            {technical_table}
          </tbody>
        </table>
      </section>

      <section class="company" aria-labelledby="company-title">
        <h2 id="company-title" class="section-title">기업 개요</h2>
        <div class="company-meta">
          <div><span>Sector</span><strong>{escape(sector)}</strong></div>
          <div><span>Industry</span><strong>{escape(industry)}</strong></div>
        </div>
        <p class="description">{company_description}</p>
      </section>
    </div>

    <footer>
      <p>데이터 출처: Yahoo Finance (yfinance) | 생성일: {escape(generated_at)}</p>
      <p>본 리포트는 정보 제공 목적으로만 제공되며, 투자 권유를 목적으로 하지 않습니다.</p>
    </footer>
  </main>

  <script>
    const chartDates = {_json_script(dates)};
    const chartCloses = {_json_script(closes)};
    const chartVolumes = {_json_script(volumes)};
    const chartMA5 = {_json_script(ma5)};
    const chartMA20 = {_json_script(ma20)};
    const chartMA60 = {_json_script(ma60)};

    function formatKRW(value) {{
      if (!Number.isFinite(value)) return '-';
      if (value >= 10000) return (value / 10000).toFixed(0) + '만';
      return Math.round(value).toLocaleString('ko-KR') + '원';
    }}

    function formatDateKR(dateString) {{
      const date = new Date(dateString + 'T00:00:00');
      return `${{date.getFullYear()}}년 ${{date.getMonth() + 1}}월 ${{date.getDate()}}일`;
    }}

    function drawLine(ctx, series, xForIndex, yForPrice, color, width) {{
      ctx.beginPath();
      let started = false;
      series.forEach((value, index) => {{
        if (!Number.isFinite(value)) {{ started = false; return; }}
        const x = xForIndex(index);
        const y = yForPrice(value);
        if (!started) {{ ctx.moveTo(x, y); started = true; }}
        else {{ ctx.lineTo(x, y); }}
      }});
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }}

    function drawPriceChart(canvas, dates, closes, volumes, ma5, ma20, ma60) {{
      const ctx = canvas.getContext('2d');
      const tooltip = document.getElementById('chartTooltip');
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.max(1, Math.floor(rect.width * dpr));
      canvas.height = Math.max(1, Math.floor(rect.height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const width = rect.width;
      const height = rect.height;
      const padding = {{ left: 70, right: 24, top: 58, bottom: 38 }};
      const volumeHeight = Math.max(70, height * 0.18);
      const priceBottom = height - padding.bottom - volumeHeight - 18;
      const volumeTop = priceBottom + 18;
      const volumeBottom = height - padding.bottom;
      const plotWidth = width - padding.left - padding.right;
      const priceHeight = priceBottom - padding.top;
      const finitePrices = [closes, ma5, ma20, ma60].flat().filter(Number.isFinite);
      const minPrice = Math.min(...finitePrices);
      const maxPrice = Math.max(...finitePrices);
      const pricePad = Math.max(100, (maxPrice - minPrice) * 0.08);
      const yMin = minPrice - pricePad;
      const yMax = maxPrice + pricePad;
      const maxVolume = Math.max(...volumes.filter(Number.isFinite));
      const xForIndex = (index) => padding.left + (dates.length <= 1 ? 0 : (index / (dates.length - 1)) * plotWidth);
      const yForPrice = (price) => priceBottom - ((price - yMin) / (yMax - yMin)) * priceHeight;
      const yForVolume = (volume) => volumeBottom - (volume / maxVolume) * volumeHeight;

      function render(activeIndex = null) {{
        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, width, height);

        ctx.font = '700 13px "Noto Sans KR", sans-serif';
        ctx.textBaseline = 'middle';
        const legend = [
          ['종가', '#1A1A1A'], ['MA5', '#4A90D9'], ['MA20', '#E58A2E'], ['MA60', '#8B5CF6']
        ];
        let legendX = padding.left;
        legend.forEach(([label, color]) => {{
          ctx.strokeStyle = color;
          ctx.lineWidth = label === '종가' ? 1.5 : 1;
          ctx.beginPath();
          ctx.moveTo(legendX, 26);
          ctx.lineTo(legendX + 24, 26);
          ctx.stroke();
          ctx.fillStyle = '#1A1A1A';
          ctx.fillText(label, legendX + 31, 26);
          legendX += label === '종가' ? 82 : 76;
        }});

        ctx.strokeStyle = '#E4E4E0';
        ctx.lineWidth = 1;
        ctx.fillStyle = '#5A5A5A';
        ctx.font = '12px "Noto Sans KR", sans-serif';
        ctx.textAlign = 'right';
        for (let i = 0; i <= 5; i += 1) {{
          const y = padding.top + (priceHeight / 5) * i;
          const price = yMax - ((yMax - yMin) / 5) * i;
          ctx.beginPath();
          ctx.moveTo(padding.left, y);
          ctx.lineTo(width - padding.right, y);
          ctx.stroke();
          ctx.fillText(formatKRW(price), padding.left - 10, y);
        }}

        const barWidth = Math.max(1, plotWidth / dates.length * 0.72);
        volumes.forEach((volume, index) => {{
          const x = xForIndex(index) - barWidth / 2;
          const y = yForVolume(volume);
          const up = index === 0 ? closes[index] >= closes[index] : closes[index] >= closes[index - 1];
          ctx.fillStyle = up ? 'rgba(27, 122, 61, 0.28)' : 'rgba(178, 34, 34, 0.28)';
          ctx.fillRect(x, y, barWidth, volumeBottom - y);
        }});

        ctx.strokeStyle = '#D4D4D0';
        ctx.beginPath();
        ctx.moveTo(padding.left, volumeBottom);
        ctx.lineTo(width - padding.right, volumeBottom);
        ctx.stroke();

        ctx.textAlign = 'center';
        ctx.fillStyle = '#5A5A5A';
        let lastMonth = '';
        dates.forEach((dateString, index) => {{
          const date = new Date(dateString + 'T00:00:00');
          const month = String(date.getMonth() + 1);
          if (month !== lastMonth && (index === 0 || xForIndex(index) - xForIndex(Math.max(0, index - 18)) > 42)) {{
            const x = xForIndex(index);
            ctx.fillText(`${{month}}월`, x, height - 16);
            lastMonth = month;
          }}
        }});

        drawLine(ctx, closes, xForIndex, yForPrice, '#1A1A1A', 1.5);
        drawLine(ctx, ma5, xForIndex, yForPrice, '#4A90D9', 1);
        drawLine(ctx, ma20, xForIndex, yForPrice, '#E58A2E', 1);
        drawLine(ctx, ma60, xForIndex, yForPrice, '#8B5CF6', 1);

        if (Number.isInteger(activeIndex)) {{
          const x = xForIndex(activeIndex);
          const y = yForPrice(closes[activeIndex]);
          ctx.strokeStyle = 'rgba(27, 58, 92, 0.55)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x, padding.top);
          ctx.lineTo(x, volumeBottom);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(x, y, 3.5, 0, Math.PI * 2);
          ctx.fillStyle = '#1B3A5C';
          ctx.fill();
        }}
      }}

      render();

      canvas.onmousemove = (event) => {{
        const bounds = canvas.getBoundingClientRect();
        const mouseX = event.clientX - bounds.left;
        const rawIndex = Math.round(((mouseX - padding.left) / plotWidth) * (dates.length - 1));
        const index = Math.max(0, Math.min(dates.length - 1, rawIndex));
        render(index);
        tooltip.style.display = 'block';
        tooltip.style.left = `${{Math.min(width - 170, Math.max(8, xForIndex(index) + 12))}}px`;
        tooltip.style.top = `${{Math.max(8, yForPrice(closes[index]) - 46)}}px`;
        tooltip.innerHTML = `<strong>${{formatDateKR(dates[index])}}</strong><br>종가 ${{Math.round(closes[index]).toLocaleString('ko-KR')}}원<br>거래량 ${{Math.round(volumes[index]).toLocaleString('ko-KR')}}주`;
      }};

      canvas.onmouseleave = () => {{
        tooltip.style.display = 'none';
        render();
      }};
    }}

    function renderChart() {{
      const canvas = document.getElementById('priceChart');
      drawPriceChart(canvas, chartDates, chartCloses, chartVolumes, chartMA5, chartMA20, chartMA60);
    }}

    window.addEventListener('load', renderChart);
    window.addEventListener('resize', renderChart);
  </script>
</body>
</html>
"""


def main() -> None:
    prices, info = fetch_yfinance_data()
    stock_data = convert_to_stock_data(prices)
    indicators, latest_indicator, trend, signal = calculate_technical_analysis(stock_data)
    html = generate_html(stock_data, info, indicators, latest_indicator, trend, signal)
    output_path = PROJECT_ROOT / "samsung_report.html"
    output_path.write_text(html, encoding="utf-8")
    print(f"삼성전자 리포트 생성 완료: {output_path}")


if __name__ == "__main__":
    main()
