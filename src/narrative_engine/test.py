#!/usr/bin/env python3
"""Narrative engine integration test — symbol 005930.

Validates: MaterialAnalyzer (EVENT/SUSTAIN/EXIT), SentimentAnalyzer
(Korean financial lexicon), and NewsParser (HTML + DART-like announcements).
"""

import argparse
import sys
from pathlib import Path

# Ensure project root AND src/ are on sys.path (source modules use mixed
# import styles: ``from src.narrative_engine`` AND ``from data_pipeline``)
_proj = Path(__file__).resolve().parent.parent.parent  # ../../ (project root)
_src_dir = _proj / "src"
for p in (_proj, str(_src_dir)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.narrative_engine import (
    MaterialAnalyzer,
    MaterialType,
    SentimentAnalyzer,
    NewsParser,
)


class FakeBertPipeline:
    """Simulates a Hugging Face BERT sentiment pipeline for reproducible tests."""
    def __call__(self, text: str, truncation: bool = True):
        if "하락" in text or "분쟁" in text:
            return [{"label": "negative", "score": 0.91}]
        if "증가" in text or "투자" in text:
            return [{"label": "positive", "score": 0.88}]
        return [{"label": "neutral", "score": 0.72}]


def test_sentiment_analyzer(symbol: str) -> list[str]:
    """Test sentiment analysis with fake BERT and lexicon fallback."""
    passed: list[str] = []

    # ---- With injected fake BERT pipeline ----
    analyzer_bert = SentimentAnalyzer(
        model=FakeBertPipeline(),
        positive_threshold=0.70,
        negative_threshold=0.70,
    )
    result_pos = analyzer_bert.analyze(f"{symbol} 매출 증가와 투자 확대 발표")
    assert result_pos.label == "positive"
    assert result_pos.score > 0
    passed.append(f"[PASS] SentimentAnalyzer (BERT) positive - label={result_pos.label}, score={result_pos.score}")

    result_neg = analyzer_bert.analyze(f"{symbol} 실적 하락과 경영권 분쟁")
    assert result_neg.label == "negative"
    assert result_neg.score < 0
    passed.append(f"[PASS] SentimentAnalyzer (BERT) negative - label={result_neg.label}, score={result_neg.score}")

    result_neu = analyzer_bert.analyze(f"{symbol} 정기 주주총회 안내")
    assert result_neu.label == "neutral"
    assert result_neu.score == 0.0
    passed.append(f"[PASS] SentimentAnalyzer (BERT) neutral - label={result_neu.label}, score={result_neu.score}")

    # ---- Lexicon fallback (no model) ----
    analyzer_lex = SentimentAnalyzer(model=None, fallback_enabled=True)
    # Set model_load_failed to True so it goes straight to lexicon
    analyzer_lex._model_load_failed = True
    lex_pos = analyzer_lex.analyze(f"{symbol} 상승 확대 성장 호재")
    assert lex_pos.label == "positive"
    passed.append(f"[PASS] SentimentAnalyzer (Lexicon) positive - label={lex_pos.label}, score={lex_pos.score}")

    lex_neg = analyzer_lex.analyze(f"{symbol} 하락 리스크 손실")
    assert lex_neg.label == "negative"
    passed.append(f"[PASS] SentimentAnalyzer (Lexicon) negative - label={lex_neg.label}, score={lex_neg.score}")

    lex_neu = analyzer_lex.analyze(f"{symbol} 일반 공지사항입니다")
    assert lex_neu.label == "neutral"
    passed.append(f"[PASS] SentimentAnalyzer (Lexicon) neutral - label={lex_neu.label}, score={lex_neu.score}")

    return passed


def test_material_analyzer(symbol: str) -> list[str]:
    """Test material lifecycle classification with Korean patterns."""
    passed: list[str] = []
    analyzer = MaterialAnalyzer(
        sentiment_analyzer=SentimentAnalyzer(model=FakeBertPipeline())
    )

    # EVENT patterns
    assert analyzer.classify_material(f"{symbol} 250억 규모 신규 투자 유치") == MaterialType.EVENT
    assert analyzer.classify_material(f"{symbol} 해외 기업과 M&A 및 합병 추진") == MaterialType.EVENT
    assert analyzer.classify_material(f"{symbol} 신제품 출시와 신사업 발표") == MaterialType.EVENT
    passed.append("[PASS] MaterialAnalyzer EVENT classify - invest/M&A/new product")

    # SUSTAIN patterns
    assert analyzer.classify_material(f"{symbol} 매출 증가 흐름이 지속") == MaterialType.SUSTAIN
    assert analyzer.classify_material(f"{symbol} 주력 사업 확장 계획 공개") == MaterialType.SUSTAIN
    passed.append("[PASS] MaterialAnalyzer SUSTAIN classify - increase/expand")

    # EXIT patterns
    assert analyzer.classify_material(f"{symbol} 실적 하락과 매출 감소 우려") == MaterialType.EXIT
    assert analyzer.classify_material(f"{symbol} 경영권 분쟁 발생") == MaterialType.EXIT
    passed.append("[PASS] MaterialAnalyzer EXIT classify - decline/dispute")

    # Detailed analysis
    analysis = analyzer.analyze_material(f"{symbol} 1000억 규모 AI 반도체 투자")
    assert analysis.material_type == MaterialType.EVENT
    assert analysis.confidence >= 0.35
    assert len(analysis.matched_patterns) > 0
    passed.append(f"[PASS] MaterialAnalyzer detail - type={analysis.material_type.value}, confidence={analysis.confidence}")

    return passed


def test_news_parser(symbol: str) -> list[str]:
    """Test Korean financial news and DART announcement parsing."""
    passed: list[str] = []
    analyzer = MaterialAnalyzer(
        sentiment_analyzer=SentimentAnalyzer(model=FakeBertPipeline())
    )
    parser = NewsParser(material_analyzer=analyzer)

    # HTML news
    html = f"""
    <html><head><title>{symbol} 신사업 발표</title><script>ignore()</script></head>
    <body><h1>{symbol} 신사업 발표</h1>
    <p>{symbol}는 300억 규모 투자와 신제품 출시를 밝혔다.</p></body></html>
    """
    parsed = parser.parse_news(html, source="news")
    assert "신사업 발표" in parsed.title
    assert "300억 규모 투자" in parsed.content
    assert parsed.material_type == MaterialType.EVENT
    assert parsed.source == "news"
    passed.append(f"[PASS] NewsParser HTML - title={parsed.title}, type={parsed.material_type.value}")

    # DART company announcement
    announcement = {
        "corp_name": symbol,
        "stock_code": "005930",
        "report_nm": "주요사항보고서(경영권 분쟁)",
        "rcept_dt": "20260525",
        "content": "경영권 분쟁 관련 공시입니다.",
    }
    parsed_dart = parser.parse_company_announcement(announcement)
    assert parsed_dart.company == symbol
    assert parsed_dart.symbol == "005930"
    assert parsed_dart.disclosure_type == "주요사항보고서"
    assert parsed_dart.material_type == MaterialType.EXIT
    assert parsed_dart.source == "company_announcement"
    passed.append(f"[PASS] NewsParser DART - company={parsed_dart.company}, type={parsed_dart.material_type.value}")

    # Plain text news
    text = f"{symbol} 500억 자사주 매입 결정, 주주가치 제고"
    parsed_text = parser.parse_news(text, source="news")
    assert parsed_text.source == "news"
    passed.append(f"[PASS] NewsParser text - title={parsed_text.title}")

    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Narrative engine integration test")
    parser.add_argument("--symbol", default="005930", help="Stock symbol (default: 005930)")
    args = parser.parse_args()

    symbol = args.symbol

    print(f"{'='*60}")
    print(f"  Narrative Engine Integration Test - Symbol: {symbol}")
    print(f"{'='*60}\n")

    suites = [
        ("Sentiment Analyzer", test_sentiment_analyzer),
        ("Material Analyzer", test_material_analyzer),
        ("News Parser", test_news_parser),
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
