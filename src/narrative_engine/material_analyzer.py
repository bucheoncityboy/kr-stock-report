"""Korean material lifecycle classification for narrative investing.

The analyzer classifies financial news and disclosure text into material
appearance (등장), continuation (유지), or disappearance/risk (소멸) states using
the project-defined Korean regex patterns plus optional BERT sentiment context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Mapping, Pattern

from .sentiment_analyzer import SentimentAnalyzer, SentimentScore


class MaterialType(str, Enum):
    """Narrative material lifecycle state.

    EVENT: 등장, a new material catalyst appears.
    SUSTAIN: 유지, an existing material remains active or expands.
    EXIT: 소멸, a material weakens, disappears, or turns into risk.
    """

    EVENT = "event"
    SUSTAIN = "sustain"
    EXIT = "exit"


@dataclass(frozen=True)
class MaterialAnalysis:
    """Detailed material classification result.

    Attributes:
        material_type: Classified material lifecycle state.
        sentiment: BERT or fallback sentiment result for the source text.
        matched_patterns: Regex patterns that matched by material type.
        confidence: Rule/sentiment confidence from 0.0 to 1.0.
    """

    material_type: MaterialType
    sentiment: SentimentScore
    matched_patterns: Mapping[MaterialType, List[str]]
    confidence: float


class MaterialAnalyzer:
    """Classify Korean financial material text into EVENT/SUSTAIN/EXIT.

    Required Korean regex patterns are compiled at initialization. Regex matches
    drive the classification first, and Hugging Face BERT sentiment is used as a
    tie-breaker or fallback when no explicit material pattern is found.
    """

    PATTERN_STRINGS: Mapping[MaterialType, Iterable[str]] = {
        MaterialType.EVENT: (
            r"(\d+)\s*억.*투자",
            r"(M&A|합병|인수)",
            r"(신제품|신사업)",
        ),
        MaterialType.SUSTAIN: (
            r"(실적|매출).*(유지|지속|증가)",
            r"(사업).*(확장)",
        ),
        MaterialType.EXIT: (
            r"(실적|매출).*(하락|감소)",
            r"(경영권).*(분쟁)",
        ),
    }
    TIE_BREAK_PRIORITY = (MaterialType.EXIT, MaterialType.EVENT, MaterialType.SUSTAIN)

    def __init__(self, sentiment_analyzer: SentimentAnalyzer | None = None) -> None:
        self.sentiment_analyzer = sentiment_analyzer or SentimentAnalyzer()
        self.patterns: Dict[MaterialType, List[Pattern[str]]] = {
            material_type: [re.compile(pattern, re.IGNORECASE | re.DOTALL) for pattern in patterns]
            for material_type, patterns in self.PATTERN_STRINGS.items()
        }

    def classify_material(self, text: str) -> MaterialType:
        """Classify text into a material type.

        Args:
            text: Korean news or disclosure text.

        Returns:
            ``MaterialType.EVENT``, ``MaterialType.SUSTAIN``, or
            ``MaterialType.EXIT``.
        """

        return self.analyze_material(text).material_type

    def analyze_material(self, text: str) -> MaterialAnalysis:
        """Return detailed classification metadata for a material text.

        Args:
            text: Korean financial source text.

        Raises:
            ValueError: If ``text`` is not a string.
        """

        if not isinstance(text, str):
            raise ValueError("text must be a string")

        normalized_text = " ".join(text.split())
        sentiment = self.sentiment_analyzer.analyze(normalized_text)
        matched_patterns = self._match_patterns(normalized_text)
        material_type = self._select_material_type(matched_patterns, sentiment)
        confidence = self._calculate_confidence(material_type, matched_patterns, sentiment)

        return MaterialAnalysis(
            material_type=material_type,
            sentiment=sentiment,
            matched_patterns=matched_patterns,
            confidence=confidence,
        )

    def _match_patterns(self, text: str) -> Dict[MaterialType, List[str]]:
        return {
            material_type: [pattern.pattern for pattern in patterns if pattern.search(text)]
            for material_type, patterns in self.patterns.items()
        }

    def _select_material_type(
        self,
        matched_patterns: Mapping[MaterialType, List[str]],
        sentiment: SentimentScore,
    ) -> MaterialType:
        pattern_scores = {material_type: len(patterns) for material_type, patterns in matched_patterns.items()}
        if any(pattern_scores.values()):
            max_score = max(pattern_scores.values())
            candidates = {material_type for material_type, score in pattern_scores.items() if score == max_score}
            if len(candidates) == 1:
                return next(iter(candidates))

            sentiment_preferred = self._sentiment_to_material(sentiment)
            if sentiment_preferred in candidates:
                return sentiment_preferred
            for material_type in self.TIE_BREAK_PRIORITY:
                if material_type in candidates:
                    return material_type

        return self._sentiment_to_material(sentiment)

    @staticmethod
    def _sentiment_to_material(sentiment: SentimentScore) -> MaterialType:
        if sentiment.label == "positive":
            return MaterialType.EVENT
        if sentiment.label == "negative":
            return MaterialType.EXIT
        return MaterialType.SUSTAIN

    @staticmethod
    def _calculate_confidence(
        material_type: MaterialType,
        matched_patterns: Mapping[MaterialType, List[str]],
        sentiment: SentimentScore,
    ) -> float:
        matched_count = len(matched_patterns.get(material_type, []))
        rule_confidence = min(0.35 + (matched_count * 0.25), 0.90) if matched_count else 0.35
        sentiment_bonus = min(sentiment.confidence * 0.10, 0.10)
        return round(min(rule_confidence + sentiment_bonus, 1.0), 4)
