"""Report generation engine.

Combines narrative material analysis (MaterialAnalyzer) and technical
indicator analysis (TechnicalAnalysisEngine) into consolidated Markdown
investment reports.
"""

from .generator import ReportGenerator, ReportGeneratorError

__all__ = [
    "ReportGenerator",
    "ReportGeneratorError",
]
