"""Report generation engine for Korean investment analysis.

Integrates narrative material analysis (MaterialAnalyzer) and technical
indicator analysis (TechnicalAnalysisEngine) into consolidated Markdown
investment reports following a standardised five-section template.

Usage::

    from narrative_engine import MaterialAnalyzer
    from technical_engine import TechnicalAnalysisEngine
    from report_generator import ReportGenerator

    analyzer = MaterialAnalyzer(...)
    engine = TechnicalAnalysisEngine(...)
    gen = ReportGenerator(analyzer, engine)

    report = gen.generate_report("삼성전자", date(2026, 5, 25),
                                 narrative_texts, stock_data)
    md = gen.generate_markdown(report)
    path = gen.save_report(report)
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Mapping

from data_pipeline import Report, StockData, TechnicalIndicator
from narrative_engine import MaterialAnalysis, MaterialAnalyzer, MaterialType
from technical_engine import TechnicalAnalysisEngine


class ReportGeneratorError(Exception):
    """Raised when report generation or serialisation fails."""


_KOREAN_MATERIAL_LABELS: Mapping[MaterialType, str] = {
    MaterialType.EVENT: "등장",
    MaterialType.SUSTAIN: "유지",
    MaterialType.EXIT: "소멸",
}

_KOREAN_MATERIAL_HEADINGS: Mapping[MaterialType, str] = {
    MaterialType.EVENT: "### 등장 (신규 재료)",
    MaterialType.SUSTAIN: "### 유지 (기존 재료 지속)",
    MaterialType.EXIT: "### 소멸 (리스크/약화)",
}

_DEFAULT_REPORT_DIR = "data/reports"


# ---------------------------------------------------------------------------
# ReportGenerator
# ---------------------------------------------------------------------------


class ReportGenerator:
    """Generate Korean investment reports from narrative and technical analysis.

    Integrates :class:`MaterialAnalyzer` (narrative material classification)
    and :class:`TechnicalAnalysisEngine` (indicator calculation and signal
    generation) to produce a :class:`Report` dataclass and its Markdown
    representation.

    Args:
        material_analyzer: Analyzer for Korean financial narrative material
            classification (EVENT / SUSTAIN / EXIT).
        technical_engine: Engine for technical indicator calculation, trend
            classification, and trading signal generation.
    """

    def __init__(
        self,
        material_analyzer: MaterialAnalyzer,
        technical_engine: TechnicalAnalysisEngine,
    ) -> None:
        self.material_analyzer = material_analyzer
        self.technical_engine = technical_engine

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_report(
        self,
        name: str,
        report_date: date,
        narrative_texts: Sequence[str],
        stock_data: Sequence[StockData],
    ) -> Report:
        """Generate a consolidated :class:`Report` for a single stock.

        Args:
            name: Stock ticker or company name (종목명).
            report_date: Report creation date.
            narrative_texts: Korean news / disclosure texts to analyse for
                material lifecycle classification.
            stock_data: OHLCV rows for technical indicator calculation.
                Pass an empty sequence when technical data is unavailable.

        Returns:
            A :class:`Report` dataclass with all sections populated.

        Raises:
            ReportGeneratorError: If both ``narrative_texts`` and
                ``stock_data`` are empty (no data to analyse).
        """
        if not narrative_texts and not stock_data:
            raise ReportGeneratorError(
                "At least one of narrative_texts or stock_data must be provided"
            )

        material_section = self._build_material_section(narrative_texts)
        technical_section, latest_indicator = self._build_technical_section(stock_data)
        summary = self._build_summary(name, report_date, material_section, technical_section)
        opinion = self._build_opinion(material_section, technical_section, latest_indicator)
        risk = self._build_risk_assessment(material_section, technical_section, latest_indicator)

        return Report(
            name=name,
            date=report_date,
            summary=summary,
            material_analysis=material_section,
            technical_analysis=technical_section,
            overall_opinion=opinion,
            risk=risk,
            created_at=datetime.now(),
            metadata={
                "narrative_count": len(narrative_texts),
                "stock_data_rows": len(stock_data),
            },
        )

    def generate_markdown(self, report: Report) -> str:
        """Render a :class:`Report` dataclass as a Markdown document.

        Args:
            report: The report to format.

        Returns:
            Markdown string following the project's standard template.
        """
        sections = [
            f"# 투자 리포트: {report.name} ({report.date.isoformat()})",
            "",
            "## 1. 요약",
            report.summary or "분석에 필요한 데이터가 충분하지 않습니다.",
            "",
            "## 2. 재료 분석 (등장/유지/소멸)",
            report.material_analysis or "분석된 재료가 없습니다.",
            "",
            "## 3. 기술적 분석 (추세/RSI/MACD)",
            report.technical_analysis or "기술적 지표 데이터가 충분하지 않습니다.",
            "",
            "## 4. 종합 의견",
            report.overall_opinion or "종합 의견을 생성할 수 없습니다.",
            "",
            "## 5. 리스크",
            report.risk or "특별히 식별된 리스크가 없습니다.",
            "",
            "---",
            f"*보고서 생성일: {report.created_at.strftime('%Y-%m-%d %H:%M:%S')}*",
        ]
        return "\n".join(sections)

    def save_report(
        self,
        report: Report,
        output_dir: str | os.PathLike[str] | None = None,
    ) -> str:
        """Save a :class:`Report` as a Markdown file to disk.

        The file is named ``{name}_{date}.md`` (e.g.
        ``삼성전자_2026-05-25.md``) and placed under ``output_dir``.

        Args:
            report: The report to persist.
            output_dir: Output directory. Defaults to ``"data/reports/"``.

        Returns:
            Absolute path to the saved Markdown file.

        Raises:
            ReportGeneratorError: If the file cannot be written.
        """
        output_path = Path(output_dir or _DEFAULT_REPORT_DIR)
        output_path.mkdir(parents=True, exist_ok=True)

        file_name = f"{report.name}_{report.date.isoformat()}.md"
        file_path = output_path / file_name

        markdown = self.generate_markdown(report)

        try:
            file_path.write_text(markdown, encoding="utf-8")
        except OSError as exc:
            raise ReportGeneratorError(f"Failed to write report to {file_path}: {exc}") from exc

        return str(file_path.resolve())

    # ------------------------------------------------------------------
    # Section builders (internal)
    # ------------------------------------------------------------------

    def _build_material_section(self, narrative_texts: Sequence[str]) -> str:
        """Analyse narrative texts and produce the material analysis section text.

        Args:
            narrative_texts: Korean financial texts to classify.

        Returns:
            Formatted Markdown content for the 재료 분석 section.
        """
        if not narrative_texts:
            return ""

        analyses: list[MaterialAnalysis] = []
        for text in narrative_texts:
            try:
                analysis = self.material_analyzer.analyze_material(text)
                analyses.append(analysis)
            except Exception:
                continue

        if not analyses:
            return "분석된 재료가 없습니다."

        type_counts: Counter[MaterialType] = Counter(
            a.material_type for a in analyses
        )
        avg_confidence = sum(a.confidence for a in analyses) / len(analyses)

        lines: list[str] = [
            f"- **분석 대상 뉴스/공시 건수**: {len(analyses)}건",
            f"- **평균 신뢰도**: {avg_confidence:.2%}",
            "",
        ]

        # Group analyses by material type
        for material_type in (MaterialType.EVENT, MaterialType.SUSTAIN, MaterialType.EXIT):
            count = type_counts.get(material_type, 0)
            if count == 0:
                continue
            heading = _KOREAN_MATERIAL_HEADINGS[material_type]
            lines.append(heading)
            grouped = [a for a in analyses if a.material_type == material_type]
            for analysis in grouped:
                sentiment_note = (
                    f" (감성: {analysis.sentiment.label}, "
                    f"신뢰도: {analysis.sentiment.confidence:.2%})"
                )
                lines.append(
                    f"  - 유형: {_KOREAN_MATERIAL_LABELS[analysis.material_type]} | "
                    f"신뢰도: {analysis.confidence:.2%}{sentiment_note}"
                )
            lines.append("")

        if not any(type_counts.values()):
            lines.append("뚜렷한 재료 패턴이 감지되지 않았습니다.")

        return "\n".join(lines).strip()

    def _build_technical_section(
        self,
        stock_data: Sequence[StockData],
    ) -> tuple[str, TechnicalIndicator | None]:
        """Compute technical indicators and produce the technical analysis section.

        Args:
            stock_data: OHLCV stock data rows.

        Returns:
            A ``(section_text, latest_indicator)`` tuple. The text is the
            formatted Markdown content, and the indicator is the latest
            available record (``None`` when no data).
        """
        if not stock_data:
            return "", None

        latest = self.technical_engine.calculate_latest(stock_data)
        if latest is None:
            return "기술적 지표를 계산할 수 없습니다 (데이터 부족).", None

        trend = self.technical_engine.analyze_trend(latest)
        signal = self.technical_engine.generate_signal(latest)
        metadata = latest.metadata
        reasons: list[str] = metadata.get("signal_reasons", [])

        lines: list[str] = [
            f"- **추세 방향**: {trend.value}",
            f"- **트레이딩 시그널**: {signal.value}",
        ]
        if reasons:
            lines.append(f"- **시그널 근거**: {', '.join(reasons)}")

        lines.append("")

        if latest.ma5 is not None and latest.ma20 is not None and latest.ma60 is not None:
            lines.append(
                f"- **MA5**: {latest.ma5}  |  "
                f"**MA20**: {latest.ma20}  |  "
                f"**MA60**: {latest.ma60}"
            )

        if latest.macd is not None and latest.macd_signal is not None:
            comparison = "MACD > Signal" if latest.macd > latest.macd_signal else "MACD < Signal"
            lines.append(
                f"- **MACD**: {latest.macd}  |  "
                f"**Signal**: {latest.macd_signal}  |  "
                f"({comparison})"
            )

        if latest.macd_histogram is not None:
            lines.append(f"- **MACD Histogram**: {latest.macd_histogram}")

        if latest.rsi is not None:
            rsi_label = self._rsi_label(latest.rsi)
            lines.append(f"- **RSI(14)**: {latest.rsi:.2f} ({rsi_label})")

        if latest.bollinger is not None:
            lines.append(
                f"- **Bollinger Band**: 상단 {latest.bollinger.upper} / "
                f"중간 {latest.bollinger.middle} / "
                f"하단 {latest.bollinger.lower}"
            )
            lines.append(f"  - 대역폭: {latest.bollinger.bandwidth:.4f}")

        if latest.atr is not None:
            lines.append(f"- **ATR(14)**: {latest.atr}")

        return "\n".join(lines), latest

    def _build_summary(
        self,
        name: str,
        report_date: date,
        material_section: str,
        technical_section: str,
    ) -> str:
        """Generate an executive summary from the analysed sections.

        Args:
            name: Stock name.
            report_date: Report date.
            material_section: The material analysis section text.
            technical_section: The technical analysis section text.

        Returns:
            Concise executive summary.
        """
        parts: list[str] = [
            f"**{name}**에 대한 {report_date.isoformat()} 기준 통합 분석 결과입니다."
        ]

        # Summarise material sentiment
        if material_section:
            parts.append("재료 분석을 수행하였으며, 뉴스/공시 데이터를 기반으로 재료 상태를 분류했습니다.")

        # Summarise technical outlook
        if technical_section:
            parts.append("기술적 분석에서는 이동평균선, MACD, RSI 등을 활용하여 추세와 시그널을 평가했습니다.")

        return " ".join(parts)

    def _build_opinion(
        self,
        material_section: str,
        technical_section: str,
        latest_indicator: TechnicalIndicator | None,
    ) -> str:
        """Synthesise material and technical analysis into a final opinion.

        Args:
            material_section: Formatted material analysis text.
            technical_section: Formatted technical analysis text.
            latest_indicator: Latest technical indicator, if available.

        Returns:
            Overall investment opinion text.
        """
        lines: list[str] = []

        # Technical opinion
        if latest_indicator is not None:
            trend = self.technical_engine.analyze_trend(latest_indicator)
            signal = self.technical_engine.generate_signal(latest_indicator)
            lines.append(
                f"기술적 관점에서 현재 추세는 **{trend.value}**이며, "
                f"트레이딩 시그널은 **{signal.value}**입니다."
            )
        else:
            lines.append("기술적 데이터가 부족하여 추세 평가가 어렵습니다.")

        # Material opinion
        if material_section:
            lines.append("재료 분석 결과를 종합하면, 뉴스 및 공시 데이터에서 일부 의미 있는 패턴이 확인되었습니다.")
        else:
            lines.append("재료 분석 데이터가 부족하여 뉴스/공시 기반 평가는 제한적입니다.")

        # Combined view
        if latest_indicator is not None and material_section:
            lines.append(
                "두 분석을 통합할 때, 기술적 지표와 재료 상태가 모두 긍정적이면 적극적인 관점을, "
                "어느 한쪽이 부정적이면 보다 보수적인 접근이 필요합니다."
            )

        return "\n".join(lines)

    def _build_risk_assessment(
        self,
        material_section: str,
        technical_section: str,
        latest_indicator: TechnicalIndicator | None,
    ) -> str:
        """Identify and describe risks from both analysis streams.

        Args:
            material_section: Formatted material analysis text.
            technical_section: Formatted technical analysis text.
            latest_indicator: Latest technical indicator, if available.

        Returns:
            Risk assessment text.
        """
        risk_factors: list[str] = []

        # Technical risks
        if latest_indicator is not None:
            trend = self.technical_engine.analyze_trend(latest_indicator)
            signal = self.technical_engine.generate_signal(latest_indicator)

            if trend.value == "하락":
                risk_factors.append("주요 이동평균선이 하락 배열(MA5 < MA20 < MA60)을 보이고 있습니다.")
            if signal.value == "sell":
                risk_factors.append("과매수 또는 MACD 하락 교차 등 매도 시그널이 감지되었습니다.")
            if latest_indicator.rsi is not None and latest_indicator.rsi > 70:
                risk_factors.append(f"RSI({latest_indicator.rsi:.1f})가 70을 초과하여 과매수 구간에 진입했습니다.")
            if latest_indicator.rsi is not None and latest_indicator.rsi < 30:
                risk_factors.append(f"RSI({latest_indicator.rsi:.1f})가 30 미만으로 과매도 구간에 진입했으나, 이는 추가 하락 리스크일 수 있습니다.")

        # Material risks (EXIT-type materials)
        if material_section and "소멸" in material_section:
            risk_factors.append("일부 재료에서 소멸(리스크) 신호가 감지되었습니다.")

        if not risk_factors:
            return "현재 분석 기준으로 특별히 식별된 주요 리스크는 없습니다."

        lines = [f"- {factor}" for factor in risk_factors]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _rsi_label(rsi_value: float) -> str:
        """Return a Korean label for an RSI value.

        Args:
            rsi_value: RSI value between 0 and 100.

        Returns:
            Korean label describing the RSI zone.
        """
        if rsi_value >= 70:
            return "과매수"
        if rsi_value <= 30:
            return "과매도"
        return "중립"
