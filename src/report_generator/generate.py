#!/usr/bin/env python3
"""Report generator integration test - symbol 005930.

Generates a full investment report for Samsung Electronics by:
1. Creating synthetic narrative texts (news/disclosures)
2. Generating synthetic OHLCV stock data
3. Running MaterialAnalyzer and TechnicalAnalysisEngine
4. Producing a consolidated Report with all 5 sections
5. Saving to Markdown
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
from src.narrative_engine import MaterialAnalyzer, SentimentAnalyzer
from src.technical_engine import TechnicalAnalysisEngine
from src.report_generator import ReportGenerator


class FakeBertPipeline:
    def __call__(self, text: str, truncation: bool = True):
        if "하락" in text or "분쟁" in text:
            return [{"label": "negative", "score": 0.91}]
        if "증가" in text or "투자" in text:
            return [{"label": "positive", "score": 0.88}]
        return [{"label": "neutral", "score": 0.72}]


def _generate_news_texts(symbol: str) -> list[str]:
    """Return a diverse set of Korean financial news texts for this symbol."""
    return [
        f"{symbol} 500억 규모 반도체 공장 신규 투자 발표",
        f"{symbol} AI 반도체 수주 증가세 지속... 매출 성장 기대감",
        f"{symbol} 2분기 실적 하락 전망... 증권가 컨센서스 하향",
        f"{symbol} 해외 전기차 배터리 합작법인(JV) 설립 추진",
        f"{symbol} 신사업 부문 확장 및 조직 개편 단행",
        f"{symbol} 주주환원 정책 강화... 분기 배당 확대",
        f"{symbol} 노조 임금 협상 난항... 생산 차질 우려",
    ]


def _generate_stock_data(symbol: str, days: int = 120) -> list[StockData]:
    """Generate realistic OHLCV data for this symbol."""
    import random
    rng = random.Random(42)
    records: list[StockData] = []
    price = 75000.0

    for i in range(days):
        d = date(2026, 1, 2) + timedelta(days=i)
        if d.weekday() >= 5:
            continue
        change = rng.uniform(-800, 800) + 30  # slight uptrend
        price += change
        if price < 10000:
            price = 10000

        open_p = price - rng.uniform(0, 300)
        high_p = price + rng.uniform(0, 400)
        low_p = price - rng.uniform(0, 400)

        records.append(StockData(
            name=symbol,
            date=d,
            open=Decimal(str(round(max(open_p, 1000), 2))),
            high=Decimal(str(round(max(high_p, open_p, price), 2))),
            low=Decimal(str(round(max(min(low_p, open_p, price), 1000), 2))),
            close=Decimal(str(round(price, 2))),
            volume=int(rng.uniform(5_000_000, 25_000_000)),
            foreign_ratio=round(rng.uniform(48, 55), 1),
            change_pct=round(change / price * 100, 2) if i > 0 else 0.0,
            trade_amount=int(price * rng.uniform(5_000_000, 25_000_000)),
        ))

    return records


def test_full_report_generation(symbol: str) -> list[str]:
    """End-to-end: narrative + technical → Report → Markdown."""
    passed: list[str] = []

    # ---- Setup ----
    sentiment_analyzer = SentimentAnalyzer(model=FakeBertPipeline())
    material_analyzer = MaterialAnalyzer(sentiment_analyzer=sentiment_analyzer)
    technical_engine = TechnicalAnalysisEngine()
    report_gen = ReportGenerator(
        material_analyzer=material_analyzer,
        technical_engine=technical_engine,
    )

    # ---- Generate inputs ----
    news_texts = _generate_news_texts(symbol)
    stock_data = _generate_stock_data(symbol, days=120)
    report_date = date(2026, 5, 25)

    passed.append(f"[PASS] 입력 준비 - 뉴스 {len(news_texts)}건, OHLCV {len(stock_data)}행")

    # ---- Generate Report ----
    report = report_gen.generate_report(
        name=symbol,
        report_date=report_date,
        narrative_texts=news_texts,
        stock_data=stock_data,
    )

    # Verify all 5 sections exist
    assert report.name == symbol
    assert report.date == report_date
    assert report.summary
    assert report.material_analysis
    assert report.technical_analysis
    assert report.overall_opinion
    assert report.risk is not None
    passed.append("[PASS] Report 생성 - 5개 섹션 모두 존재")

    # Summary should mention the symbol
    assert symbol in report.summary
    passed.append(f"[PASS] 요약 섹션 - {report.summary[:80]}...")

    # Material analysis should classify texts
    assert "분석 대상 뉴스/공시 건수" in report.material_analysis
    passed.append(f"[PASS] 재료 분석 섹션 - {report.material_analysis[:80]}...")

    # Technical analysis should have indicators
    assert "추세 방향" in report.technical_analysis or "기술적" in report.technical_analysis
    passed.append(f"[PASS] 기술적 분석 섹션 - {report.technical_analysis[:80]}...")

    # Opinion should be populated
    assert "기술적" in report.overall_opinion
    passed.append(f"[PASS] 종합 의견 섹션 - {report.overall_opinion[:80]}...")

    # ---- Generate Markdown ----
    md = report_gen.generate_markdown(report)
    assert f"# 투자 리포트: {symbol}" in md
    assert "## 1. 요약" in md
    assert "## 2. 재료 분석" in md
    assert "## 3. 기술적 분석" in md
    assert "## 4. 종합 의견" in md
    assert "## 5. 리스크" in md
    assert "*보고서 생성일:" in md
    passed.append(f"[PASS] Markdown 생성 - {len(md)} chars, 5개 섹션 포함")

    # ---- Save to file ----
    output_dir = Path("data/reports")
    saved_path = report_gen.save_report(report, output_dir=output_dir)
    saved_file = Path(saved_path)
    assert saved_file.exists()
    assert saved_file.suffix == ".md"
    assert symbol in saved_file.stem
    passed.append(f"[PASS] 파일 저장 - {saved_path}")

    # Verify file contents
    saved_content = saved_file.read_text(encoding="utf-8")
    assert f"# 투자 리포트: {symbol}" in saved_content
    passed.append(f"[PASS] 저장된 파일 내용 검증 - {len(saved_content)} chars")

    # ---- Edge cases ----
    # Empty narrative texts
    report_no_narrative = report_gen.generate_report(
        name=symbol,
        report_date=report_date,
        narrative_texts=[],
        stock_data=stock_data,
    )
    assert report_no_narrative.material_analysis == ""
    passed.append("[PASS] Empty narrative → 빈 재료 분석 섹션")

    # Empty stock data
    report_no_technical = report_gen.generate_report(
        name=symbol,
        report_date=report_date,
        narrative_texts=news_texts,
        stock_data=[],
    )
    assert report_no_technical.technical_analysis == ""
    passed.append("[PASS] Empty stock data → 빈 기술적 분석 섹션")

    # Both empty → should raise
    try:
        report_gen.generate_report(
            name=symbol,
            report_date=report_date,
            narrative_texts=[],
            stock_data=[],
        )
        passed.append("[FAIL] Both empty - ReportGeneratorError가 발생해야 함")
    except Exception:
        passed.append("[PASS] Both empty → ReportGeneratorError 발생")

    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Report generator integration test")
    parser.add_argument("--symbol", default="005930", help="Stock symbol (default: 005930)")
    args = parser.parse_args()

    symbol = args.symbol

    print(f"{'='*60}")
    print(f"  Report Generator Integration Test - Symbol: {symbol}")
    print(f"{'='*60}\n")
    print("  Generating full investment report with narrative + technical analysis\n")

    total_pass = 0
    total_tests = 0

    try:
        results = test_full_report_generation(symbol)
        for r in results:
            total_tests += 1
            if r.startswith("[PASS]"):
                total_pass += 1
            print(f"  {r}")
    except Exception as e:
        import traceback
        print(f"  [FAIL] Report generation: {e}")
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
