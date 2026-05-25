import unittest

from narrative_engine.material_analyzer import MaterialAnalyzer, MaterialType
from narrative_engine.news_parser import NewsParser
from narrative_engine.sentiment_analyzer import SentimentAnalyzer


class FakeBertPipeline:
    def __call__(self, text: str, truncation: bool = True):
        if "하락" in text or "분쟁" in text:
            return [{"label": "negative", "score": 0.91}]
        if "증가" in text or "투자" in text:
            return [{"label": "positive", "score": 0.88}]
        return [{"label": "neutral", "score": 0.72}]


class NarrativeEngineTests(unittest.TestCase):
    def test_material_analyzer_classifies_required_korean_patterns(self):
        analyzer = MaterialAnalyzer(sentiment_analyzer=SentimentAnalyzer(model=FakeBertPipeline()))

        self.assertEqual(analyzer.classify_material("250억 규모 신규 투자 유치"), MaterialType.EVENT)
        self.assertEqual(analyzer.classify_material("해외 기업과 M&A 및 합병 추진"), MaterialType.EVENT)
        self.assertEqual(analyzer.classify_material("신제품 출시와 신사업 발표"), MaterialType.EVENT)
        self.assertEqual(analyzer.classify_material("매출 증가 흐름이 지속"), MaterialType.SUSTAIN)
        self.assertEqual(analyzer.classify_material("주력 사업 확장 계획 공개"), MaterialType.SUSTAIN)
        self.assertEqual(analyzer.classify_material("실적 하락과 매출 감소 우려"), MaterialType.EXIT)
        self.assertEqual(analyzer.classify_material("경영권 분쟁 발생"), MaterialType.EXIT)

    def test_sentiment_analyzer_uses_injected_bert_pipeline_and_thresholds(self):
        analyzer = SentimentAnalyzer(
            model=FakeBertPipeline(),
            positive_threshold=0.70,
            negative_threshold=0.70,
        )

        positive = analyzer.analyze("매출 증가와 투자 확대")
        negative = analyzer.analyze("실적 하락과 경영권 분쟁")
        neutral = analyzer.analyze("정기 주주총회 안내")

        self.assertEqual(positive.label, "positive")
        self.assertGreater(positive.score, 0)
        self.assertEqual(negative.label, "negative")
        self.assertLess(negative.score, 0)
        self.assertEqual(neutral.label, "neutral")
        self.assertEqual(neutral.score, 0.0)

    def test_news_parser_extracts_korean_financial_news_and_infers_material(self):
        parser = NewsParser(material_analyzer=MaterialAnalyzer(sentiment_analyzer=SentimentAnalyzer(model=FakeBertPipeline())))
        html = """
        <html><head><title>삼성전자 신사업 발표</title><script>ignore()</script></head>
        <body><h1>삼성전자 신사업 발표</h1><p>삼성전자는 300억 규모 투자와 신제품 출시를 밝혔다.</p></body></html>
        """

        parsed = parser.parse_news(html, source="news")

        self.assertIn("삼성전자 신사업 발표", parsed.title)
        self.assertIn("300억 규모 투자", parsed.content)
        self.assertEqual(parsed.material_type, MaterialType.EVENT)

    def test_news_parser_parses_company_announcement_fields(self):
        parser = NewsParser(material_analyzer=MaterialAnalyzer(sentiment_analyzer=SentimentAnalyzer(model=FakeBertPipeline())))
        announcement = {
            "corp_name": "테스트전자",
            "stock_code": "123456",
            "report_nm": "주요사항보고서(경영권 분쟁)",
            "rcept_dt": "20260525",
            "content": "경영권 분쟁 관련 공시입니다.",
        }

        parsed = parser.parse_company_announcement(announcement)

        self.assertEqual(parsed.company, "테스트전자")
        self.assertEqual(parsed.symbol, "123456")
        self.assertEqual(parsed.disclosure_type, "주요사항보고서")
        self.assertEqual(parsed.material_type, MaterialType.EXIT)


if __name__ == "__main__":
    unittest.main()
