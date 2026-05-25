"""BERT-backed Korean sentiment analysis for financial narrative text.

The module integrates a Hugging Face Transformers sentiment pipeline while
remaining safe for local/offline execution. Callers can inject a preloaded BERT
pipeline for tests or production model sharing; otherwise the analyzer lazily
loads the configured Korean BERT model and falls back to a Korean financial
lexicon if model loading or inference fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class SentimentScore:
    """Normalized sentiment result.

    Attributes:
        label: One of ``positive``, ``negative``, or ``neutral``.
        score: Signed sentiment score from -1.0 to 1.0.
        confidence: Classifier confidence from 0.0 to 1.0.
        raw_label: Original model label before normalization.
    """

    label: str
    score: float
    confidence: float
    raw_label: str


class SentimentAnalyzer:
    """Analyze Korean financial sentiment with a Hugging Face BERT model.

    Args:
        model: Optional preloaded Hugging Face pipeline-like callable. It should
            accept text and return a Transformers sentiment result.
        model_name: Hugging Face model id used for lazy loading when ``model`` is
            not supplied. The default is a Korean financial BERT classifier.
        positive_threshold: Minimum confidence required for a positive label.
        negative_threshold: Minimum confidence required for a negative label.
        fallback_enabled: Whether to use Korean financial lexicon scoring if the
            BERT model cannot be loaded or cannot score text.
    """

    POSITIVE_WORDS = (
        "상승",
        "증가",
        "성장",
        "확대",
        "개선",
        "강화",
        "수주",
        "계약",
        "호재",
        "투자",
        "신제품",
        "신사업",
        "확장",
        "실적개선",
    )
    NEGATIVE_WORDS = (
        "하락",
        "감소",
        "악화",
        "리스크",
        "위험",
        "분쟁",
        "소송",
        "규제",
        "제재",
        "손실",
        "부실",
        "논란",
        "축소",
    )
    LABEL_ALIASES = {
        "positive": "positive",
        "pos": "positive",
        "긍정": "positive",
        "label_2": "positive",
        "negative": "negative",
        "neg": "negative",
        "부정": "negative",
        "label_0": "negative",
        "neutral": "neutral",
        "neu": "neutral",
        "중립": "neutral",
        "label_1": "neutral",
    }

    def __init__(
        self,
        model: Optional[Any] = None,
        model_name: str = "snunlp/KR-FinBert-SC",
        positive_threshold: float = 0.60,
        negative_threshold: float = 0.60,
        fallback_enabled: bool = True,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.positive_threshold = self._validate_threshold(positive_threshold, "positive_threshold")
        self.negative_threshold = self._validate_threshold(negative_threshold, "negative_threshold")
        self.fallback_enabled = fallback_enabled
        self._model_load_failed = False

    def analyze(self, text: str) -> SentimentScore:
        """Return a normalized positive/negative/neutral sentiment score.

        Args:
            text: Korean financial news, disclosure text, or extracted article
                body to analyze.

        Returns:
            ``SentimentScore`` with a signed score and normalized label.
        """

        normalized_text = self._normalize_text(text)
        if not normalized_text:
            return SentimentScore("neutral", 0.0, 0.0, "empty")

        try:
            return self._analyze_with_bert(normalized_text)
        except Exception:
            if not self.fallback_enabled:
                raise
            return self._analyze_with_lexicon(normalized_text)

    def _analyze_with_bert(self, text: str) -> SentimentScore:
        model = self._get_model()
        result = model(text, truncation=True)
        first_result = self._first_result(result)
        raw_label = str(first_result.get("label", "neutral"))
        confidence = float(first_result.get("score", 0.0))
        label = self._normalize_label(raw_label, confidence)
        signed_score = self._signed_score(label, confidence)
        return SentimentScore(label, round(signed_score, 4), round(confidence, 4), raw_label)

    def _get_model(self) -> Any:
        if self.model is not None:
            return self.model
        if self._model_load_failed:
            raise RuntimeError("sentiment model load previously failed")
        try:
            from transformers import pipeline

            self.model = pipeline("sentiment-analysis", model=self.model_name)
            return self.model
        except Exception:
            self._model_load_failed = True
            raise

    def _analyze_with_lexicon(self, text: str) -> SentimentScore:
        positive_hits = sum(1 for word in self.POSITIVE_WORDS if word in text)
        negative_hits = sum(1 for word in self.NEGATIVE_WORDS if word in text)
        total_hits = positive_hits + negative_hits

        if total_hits == 0 or positive_hits == negative_hits:
            return SentimentScore("neutral", 0.0, 0.5 if total_hits else 0.0, "lexicon")

        confidence = abs(positive_hits - negative_hits) / total_hits
        if positive_hits > negative_hits:
            return SentimentScore("positive", round(confidence, 4), round(confidence, 4), "lexicon")
        return SentimentScore("negative", round(-confidence, 4), round(confidence, 4), "lexicon")

    def _normalize_label(self, raw_label: str, confidence: float) -> str:
        label = self.LABEL_ALIASES.get(raw_label.strip().lower(), raw_label.strip().lower())
        if label == "positive" and confidence >= self.positive_threshold:
            return "positive"
        if label == "negative" and confidence >= self.negative_threshold:
            return "negative"
        if label == "neutral":
            return "neutral"
        return "neutral"

    @staticmethod
    def _first_result(result: Any) -> Mapping[str, Any]:
        if isinstance(result, list):
            if not result:
                return {"label": "neutral", "score": 0.0}
            first = result[0]
            if isinstance(first, list):
                first = first[0] if first else {"label": "neutral", "score": 0.0}
            if isinstance(first, Mapping):
                return first
        if isinstance(result, Mapping):
            return result
        return {"label": "neutral", "score": 0.0}

    @staticmethod
    def _signed_score(label: str, confidence: float) -> float:
        if label == "positive":
            return min(confidence, 1.0)
        if label == "negative":
            return -min(confidence, 1.0)
        return 0.0

    @staticmethod
    def _normalize_text(text: str) -> str:
        if text is None:
            return ""
        return " ".join(str(text).split())

    @staticmethod
    def _validate_threshold(value: float, field_name: str) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{field_name} must be between 0.0 and 1.0")
        return value
