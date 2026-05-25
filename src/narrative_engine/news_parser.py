"""Korean financial news and company announcement parser.

The parser extracts clean text from Korean financial news HTML/plain text,
normalizes DART-like company announcements (公司公告), and infers material types
from parsed content through ``MaterialAnalyzer``.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Optional

from .material_analyzer import MaterialAnalyzer, MaterialType


class NewsParserError(Exception):
    """Raised when Korean news or company announcement parsing fails."""


@dataclass(frozen=True)
class ParsedNews:
    """Normalized parsed news or company announcement.

    Attributes:
        title: Article or announcement title.
        content: Clean text content.
        source: Source category such as ``news`` or ``company_announcement``.
        material_type: Inferred narrative material lifecycle state.
        company: Company name if present.
        symbol: Stock code if present.
        published_at: Parsed publication/receipt date if present.
        disclosure_type: Company announcement type if present.
        metadata: Original or supplementary fields.
    """

    title: str
    content: str
    source: str
    material_type: MaterialType
    company: Optional[str] = None
    symbol: Optional[str] = None
    published_at: Optional[datetime] = None
    disclosure_type: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class NewsParser:
    """Extract Korean financial news text and infer material type.

    Args:
        material_analyzer: Optional analyzer used for EVENT/SUSTAIN/EXIT
            inference. A default ``MaterialAnalyzer`` is created when omitted.
    """

    TITLE_PATTERNS = (
        re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL),
        re.compile(r"<h1[^>]*>(.*?)</h1>", re.IGNORECASE | re.DOTALL),
        re.compile(r"제목\s*[:：]\s*(.+)"),
    )
    REMOVE_BLOCKS = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
    TAGS = re.compile(r"<[^>]+>")
    WHITESPACE = re.compile(r"\s+")

    def __init__(self, material_analyzer: MaterialAnalyzer | None = None) -> None:
        self.material_analyzer = material_analyzer or MaterialAnalyzer()

    def parse_news(self, raw_news: str | Mapping[str, Any], source: str = "news") -> ParsedNews:
        """Parse Korean financial news and infer its material type.

        Args:
            raw_news: HTML/plain text article or a mapping with title/content
                fields from a news API.
            source: Source label to store in the parsed result.

        Raises:
            NewsParserError: If title/content extraction fails.
        """

        try:
            title = self._extract_title(raw_news)
            content = self.extract_news_text(raw_news)
            if not content:
                raise NewsParserError("news content is empty")
            combined_text = f"{title} {content}".strip()
            return ParsedNews(
                title=title or self._title_from_content(content),
                content=content,
                source=source,
                material_type=self.infer_material_type(combined_text),
                published_at=self._parse_date(self._mapping_value(raw_news, "date", "publishedAt", "published_at")),
                metadata=dict(raw_news) if isinstance(raw_news, Mapping) else {},
            )
        except NewsParserError:
            raise
        except Exception as exc:
            raise NewsParserError(f"failed to parse news: {exc}") from exc

    def parse_company_announcement(self, announcement: str | Mapping[str, Any]) -> ParsedNews:
        """Parse DART/Korean company announcement or 公司公告 content.

        Args:
            announcement: Disclosure text or mapping. Korean DART keys
                (``corp_name``, ``stock_code``, ``report_nm``, ``rcept_dt``) and
                Chinese announcement keys (``公司``, ``证券代码``, ``公告标题``,
                ``公告内容``, ``公告日期``) are supported.

        Raises:
            NewsParserError: If announcement content cannot be parsed.
        """

        try:
            if isinstance(announcement, Mapping):
                title = str(self._mapping_value(announcement, "report_nm", "title", "公告标题") or "").strip()
                content = self.extract_news_text(
                    self._mapping_value(announcement, "content", "body", "公告内容", "report_nm") or title
                )
                company = self._optional_str(self._mapping_value(announcement, "corp_name", "company", "公司"))
                symbol = self._optional_str(self._mapping_value(announcement, "stock_code", "symbol", "证券代码"))
                raw_date = self._mapping_value(announcement, "rcept_dt", "date", "公告日期")
                metadata = dict(announcement)
            else:
                title = self._extract_title(announcement)
                content = self.extract_news_text(announcement)
                company = None
                symbol = None
                raw_date = None
                metadata = {}

            if not title and not content:
                raise NewsParserError("announcement title and content are empty")

            combined_text = f"{title} {content}".strip()
            title = title or self._title_from_content(content)
            return ParsedNews(
                title=title,
                content=content,
                source="company_announcement",
                material_type=self.infer_material_type(combined_text),
                company=company,
                symbol=symbol,
                published_at=self._parse_date(raw_date),
                disclosure_type=self._extract_disclosure_type(title),
                metadata=metadata,
            )
        except NewsParserError:
            raise
        except Exception as exc:
            raise NewsParserError(f"failed to parse company announcement: {exc}") from exc

    def extract_news_text(self, raw_news: str | Mapping[str, Any]) -> str:
        """Extract clean Korean financial news text from HTML, plain text, or mapping."""

        if isinstance(raw_news, Mapping):
            fields = ["content", "description", "body", "article", "summary", "title", "report_nm", "公告内容", "公告标题"]
            parts = [str(raw_news[field]) for field in fields if field in raw_news and raw_news[field]]
            return self._clean_text(" ".join(parts))
        if raw_news is None:
            raise NewsParserError("raw_news cannot be None")
        return self._clean_text(str(raw_news))

    def infer_material_type(self, content: str) -> MaterialType:
        """Infer EVENT/SUSTAIN/EXIT material type from parsed news content."""

        return self.material_analyzer.classify_material(content)

    def _extract_title(self, raw_news: str | Mapping[str, Any]) -> str:
        if isinstance(raw_news, Mapping):
            return str(self._mapping_value(raw_news, "title", "report_nm", "headline", "公告标题") or "").strip()

        raw_text = str(raw_news or "")
        for pattern in self.TITLE_PATTERNS:
            match = pattern.search(raw_text)
            if match:
                return self._clean_text(match.group(1))
        return ""

    def _clean_text(self, text: str) -> str:
        text = html.unescape(text)
        text = self.REMOVE_BLOCKS.sub(" ", text)
        text = self.TAGS.sub(" ", text)
        return self.WHITESPACE.sub(" ", text).strip()

    @staticmethod
    def _mapping_value(mapping: str | Mapping[str, Any], *keys: str) -> Any:
        if not isinstance(mapping, Mapping):
            return None
        for key in keys:
            if key in mapping and mapping[key] not in (None, ""):
                return mapping[key]
        return None

    @staticmethod
    def _optional_str(value: Any) -> Optional[str]:
        return str(value).strip() if value not in (None, "") else None

    @staticmethod
    def _title_from_content(content: str) -> str:
        return content[:80].strip()

    @staticmethod
    def _extract_disclosure_type(title: str) -> Optional[str]:
        if not title:
            return None
        return re.split(r"[\(（]", title, maxsplit=1)[0].strip() or None

    @staticmethod
    def _parse_date(value: Any) -> Optional[datetime]:
        if value in (None, ""):
            return None
        if isinstance(value, datetime):
            return value

        text = str(value).strip()
        for date_format in ("%Y%m%d%H%M%S", "%Y%m%d", "%Y-%m-%d", "%Y.%m.%d"):
            try:
                return datetime.strptime(text, date_format)
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
