"""SQLite and Parquet storage backends for the data pipeline.

This module provides:

- **SQLiteStore**: Lightweight relational store for querying small-to-medium
  datasets.  Tables mirror the dataclass schemas from ``data_models``.
- **ParquetStore**: Columnar file store for high-volume / time-series data.
  Each dataclass type is written as a partitioned Parquet dataset.

Usage::

    store = SQLiteStore("market_data.db")
    store.store_stock_data([stock_daily])
    rows = store.load_stock_data("005930", date(2026, 1, 1), date(2026, 5, 25))

    pstore = ParquetStore("data/parquet")
    pstore.store_technical_indicators([indicator])
    df = pstore.load_technical_indicators("005930")
"""

from __future__ import annotations

import sqlite3
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import fields
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .data_models import (
    BollingerBand,
    Material,
    MaterialCategory,
    Report,
    StockData,
    TechnicalIndicator,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DECIMAL_PRECISION = 18
_DECIMAL_SCALE = 4


def _decimal_to_str(value: Decimal | None) -> str | None:
    """Serialize a ``Decimal`` to a fixed-precision string."""
    if value is None:
        return None
    return f"{value:.{_DECIMAL_SCALE}f}"


def _str_to_decimal(value: str | float | None) -> Decimal | None:
    """Deserialize a string back to ``Decimal``."""
    if value is None:
        return None
    return Decimal(str(value)).quantize(Decimal(10) ** -_DECIMAL_SCALE)


def _dataclass_to_row(obj: Any) -> tuple:
    """Convert a frozen dataclass to a flat tuple, serialising special types."""
    row = []
    for f in fields(obj):
        val = getattr(obj, f.name)
        if isinstance(val, Decimal):
            row.append(_decimal_to_str(val))
        elif isinstance(val, BollingerBand):
            # Flatten BollingerBand into individual columns
            row.extend([
                _decimal_to_str(val.upper),
                _decimal_to_str(val.middle),
                _decimal_to_str(val.lower),
                val.bandwidth,
            ])
        elif isinstance(val, date):
            row.append(val.isoformat())
        elif isinstance(val, datetime):
            row.append(val.isoformat())
        elif isinstance(val, MaterialCategory):
            row.append(val.value)
        elif isinstance(val, dict):
            import json
            row.append(json.dumps(val, ensure_ascii=False))
        else:
            row.append(val)
    return tuple(row)


# ---------------------------------------------------------------------------
# SQLiteStore
# ---------------------------------------------------------------------------

_TABLE_DDL = {
    "stock_data": """
        CREATE TABLE IF NOT EXISTS stock_data (
            name          TEXT NOT NULL,
            date          TEXT NOT NULL,
            open          TEXT,
            high          TEXT,
            low           TEXT,
            close         TEXT,
            volume        INTEGER,
            foreign_ratio REAL,
            change_pct    REAL,
            trade_amount  INTEGER,
            metadata      TEXT,
            PRIMARY KEY (name, date)
        )
    """,
    "materials": """
        CREATE TABLE IF NOT EXISTS materials (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            name     TEXT NOT NULL,
            date     TEXT NOT NULL,
            content  TEXT,
            category TEXT,
            source   TEXT DEFAULT '',
            metadata TEXT
        )
    """,
    "technical_indicators": """
        CREATE TABLE IF NOT EXISTS technical_indicators (
            name            TEXT NOT NULL,
            date            TEXT NOT NULL,
            ma5             TEXT,
            ma20            TEXT,
            ma60            TEXT,
            macd            TEXT,
            macd_signal     TEXT,
            macd_histogram  TEXT,
            rsi             REAL,
            bb_upper        TEXT,
            bb_middle       TEXT,
            bb_lower        TEXT,
            bb_bandwidth    REAL,
            atr             TEXT,
            metadata        TEXT,
            PRIMARY KEY (name, date)
        )
    """,
    "reports": """
        CREATE TABLE IF NOT EXISTS reports (
            name                TEXT NOT NULL,
            date                TEXT NOT NULL,
            summary             TEXT,
            material_analysis   TEXT,
            technical_analysis  TEXT,
            overall_opinion     TEXT,
            risk                TEXT,
            created_at          TEXT,
            metadata            TEXT,
            PRIMARY KEY (name, date)
        )
    """,
}

class SQLiteStore:
    """Lightweight SQLite storage for pipeline data.

    Args:
        db_path: Path to the SQLite database file.  Created if missing.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- connection management --------------------------------------------

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self._db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- schema -----------------------------------------------------------

    def create_tables(self) -> None:
        """Create all pipeline tables if they do not exist.

        Safe to call repeatedly.
        """
        with self._connect() as conn:
            for ddl in _TABLE_DDL.values():
                conn.execute(ddl)

    # ---- StockData --------------------------------------------------------

    def store_stock_data(self, records: Iterable[StockData]) -> int:
        """Insert or replace stock data rows.

        Args:
            records: Iterable of ``StockData`` instances.

        Returns:
            Number of rows inserted/replaced.
        """
        sql = (
            "INSERT OR REPLACE INTO stock_data "
            "(name, date, open, high, low, close, volume, foreign_ratio, "
            " change_pct, trade_amount, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        count = 0
        with self._connect() as conn:
            for r in records:
                row = _dataclass_to_row(r)
                conn.execute(sql, row)
                count += 1
        return count

    def load_stock_data(
        self,
        name: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[StockData]:
        """Load stock data for a given name, optionally filtered by date range.

        Args:
            name: Stock name/symbol.
            start_date: Inclusive start date.
            end_date: Inclusive end date.

        Returns:
            List of matching ``StockData`` rows.
        """
        clauses = ["name = ?"]
        params: list[Any] = [name]
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date.isoformat())
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date.isoformat())
        sql = f"SELECT * FROM stock_data WHERE {' AND '.join(clauses)} ORDER BY date"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_stock_data(r) for r in rows]

    @staticmethod
    def _row_to_stock_data(row: sqlite3.Row) -> StockData:
        import json
        return StockData(
            name=row[0],
            date=date.fromisoformat(row[1]),
            open=_str_to_decimal(row[2]),
            high=_str_to_decimal(row[3]),
            low=_str_to_decimal(row[4]),
            close=_str_to_decimal(row[5]),
            volume=row[6],
            foreign_ratio=row[7],
            change_pct=row[8],
            trade_amount=row[9],
            metadata=json.loads(row[10]) if row[10] else {},
        )

    # ---- Material ---------------------------------------------------------

    def store_materials(self, records: Iterable[Material]) -> int:
        """Insert material event rows."""
        sql = (
            "INSERT INTO materials "
            "(name, date, content, category, source, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?)"
        )
        count = 0
        with self._connect() as conn:
            for r in records:
                conn.execute(sql, _dataclass_to_row(r))
                count += 1
        return count

    def load_materials(
        self,
        name: str,
        start_date: date | None = None,
        end_date: date | None = None,
        category: MaterialCategory | None = None,
    ) -> list[Material]:
        """Load material events with optional filters."""
        clauses = ["name = ?"]
        params: list[Any] = [name]
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date.isoformat())
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date.isoformat())
        if category:
            clauses.append("category = ?")
            params.append(category.value)
        sql = f"SELECT * FROM materials WHERE {' AND '.join(clauses)} ORDER BY date"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_material(r) for r in rows]

    @staticmethod
    def _row_to_material(row: sqlite3.Row) -> Material:
        import json
        return Material(
            name=row[1],
            date=date.fromisoformat(row[2]),
            content=row[3],
            category=MaterialCategory(row[4]),
            source=row[5],
            metadata=json.loads(row[6]) if row[6] else {},
        )

    # ---- TechnicalIndicator -----------------------------------------------

    def store_technical_indicators(self, records: Iterable[TechnicalIndicator]) -> int:
        """Insert or replace technical indicator rows."""
        sql = (
            "INSERT OR REPLACE INTO technical_indicators "
            "(name, date, ma5, ma20, ma60, macd, macd_signal, macd_histogram, "
            " rsi, bb_upper, bb_middle, bb_lower, bb_bandwidth, atr, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        count = 0
        with self._connect() as conn:
            for r in records:
                conn.execute(sql, _dataclass_to_row(r))
                count += 1
        return count

    def load_technical_indicators(
        self,
        name: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[TechnicalIndicator]:
        """Load technical indicators with optional date filter."""
        clauses = ["name = ?"]
        params: list[Any] = [name]
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date.isoformat())
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date.isoformat())
        sql = f"SELECT * FROM technical_indicators WHERE {' AND '.join(clauses)} ORDER BY date"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_technical_indicator(r) for r in rows]

    @staticmethod
    def _row_to_technical_indicator(row: sqlite3.Row) -> TechnicalIndicator:
        import json
        bb = None
        if row[9]:  # bb_upper present
            bb = BollingerBand(
                upper=_str_to_decimal(row[9]),
                middle=_str_to_decimal(row[10]),
                lower=_str_to_decimal(row[11]),
                bandwidth=row[12] if row[12] else 0.0,
            )
        return TechnicalIndicator(
            name=row[0],
            date=date.fromisoformat(row[1]),
            ma5=_str_to_decimal(row[2]),
            ma20=_str_to_decimal(row[3]),
            ma60=_str_to_decimal(row[4]),
            macd=_str_to_decimal(row[5]),
            macd_signal=_str_to_decimal(row[6]),
            macd_histogram=_str_to_decimal(row[7]),
            rsi=row[8],
            bollinger=bb,
            atr=_str_to_decimal(row[13]),
            metadata=json.loads(row[14]) if row[14] else {},
        )

    # ---- Report -----------------------------------------------------------

    def store_reports(self, records: Iterable[Report]) -> int:
        """Insert or replace report rows."""
        sql = (
            "INSERT OR REPLACE INTO reports "
            "(name, date, summary, material_analysis, technical_analysis, "
            " overall_opinion, risk, created_at, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        count = 0
        with self._connect() as conn:
            for r in records:
                conn.execute(sql, _dataclass_to_row(r))
                count += 1
        return count

    def load_reports(
        self,
        name: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[Report]:
        """Load reports with optional date filter."""
        clauses = ["name = ?"]
        params: list[Any] = [name]
        if start_date:
            clauses.append("date >= ?")
            params.append(start_date.isoformat())
        if end_date:
            clauses.append("date <= ?")
            params.append(end_date.isoformat())
        sql = f"SELECT * FROM reports WHERE {' AND '.join(clauses)} ORDER BY date"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_report(r) for r in rows]

    @staticmethod
    def _row_to_report(row: sqlite3.Row) -> Report:
        import json
        return Report(
            name=row[0],
            date=date.fromisoformat(row[1]),
            summary=row[2],
            material_analysis=row[3],
            technical_analysis=row[4],
            overall_opinion=row[5],
            risk=row[6],
            created_at=datetime.fromisoformat(row[7]) if row[7] else datetime.now(),
            metadata=json.loads(row[8]) if row[8] else {},
        )

    # ---- convenience ------------------------------------------------------

    def table_row_count(self, table_name: str) -> int:
        """Return the number of rows in *table_name*."""
        with self._connect() as conn:
            return conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]

    def drop_tables(self) -> None:
        """Drop all pipeline tables (useful for testing)."""
        with self._connect() as conn:
            for table in _TABLE_DDL:
                conn.execute(f"DROP TABLE IF EXISTS {table}")


# ---------------------------------------------------------------------------
# ParquetStore
# ---------------------------------------------------------------------------


class ParquetStore:
    """Parquet-based columnar store for high-volume pipeline data.

    Each dataclass type is stored in a separate directory under *root_path*
    as partitioned Parquet datasets.  Partitioning is by **name** (stock
    symbol) and **year** (derived from the date field).

    Requires ``pandas`` and ``pyarrow``.

    Args:
        root_path: Root directory for Parquet datasets.
    """

    def __init__(self, root_path: str | Path) -> None:
        self._root = Path(root_path)

    # ---- StockData --------------------------------------------------------

    def store_stock_data(self, records: Sequence[StockData]) -> int:
        """Write stock data rows to a partitioned Parquet dataset.

        Args:
            records: Stock data records to persist.

        Returns:
            Number of rows written.
        """
        return self._write("stock_data", self._stock_to_dict, records)

    def load_stock_data(
        self,
        name: str,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> list[StockData]:
        """Load stock data from Parquet, filtered by name and optional date range."""
        filters = [("name", "==", name)]
        if start_date:
            filters.append(("year", ">=", start_date.year))
        if end_date:
            filters.append(("year", "<=", end_date.year))

        df = self._read("stock_data", filters)
        if df.empty:
            return []

        # Apply precise date filter if needed
        if start_date:
            df = df[df["date"] >= start_date.isoformat()]
        if end_date:
            df = df[df["date"] <= end_date.isoformat()]

        return [self._dict_to_stock_data(r) for _, r in df.iterrows()]

    @staticmethod
    def _stock_to_dict(r: StockData) -> dict[str, Any]:
        return {
            "name": r.name,
            "date": r.date.isoformat(),
            "year": r.date.year,
            "open": float(r.open),
            "high": float(r.high),
            "low": float(r.low),
            "close": float(r.close),
            "volume": r.volume,
            "foreign_ratio": r.foreign_ratio,
            "change_pct": r.change_pct,
            "trade_amount": r.trade_amount,
        }

    @staticmethod
    def _dict_to_stock_data(d: dict[str, Any]) -> StockData:
        return StockData(
            name=d["name"],
            date=date.fromisoformat(d["date"]),
            open=Decimal(str(d["open"])),
            high=Decimal(str(d["high"])),
            low=Decimal(str(d["low"])),
            close=Decimal(str(d["close"])),
            volume=int(d["volume"]),
            foreign_ratio=float(d["foreign_ratio"]),
            change_pct=float(d["change_pct"]),
            trade_amount=int(d["trade_amount"]),
        )

    # ---- Material ---------------------------------------------------------

    def store_materials(self, records: Sequence[Material]) -> int:
        """Write material event rows to a partitioned Parquet dataset."""
        return self._write("materials", self._material_to_dict, records)

    def load_materials(
        self,
        name: str,
        category: MaterialCategory | None = None,
    ) -> list[Material]:
        """Load material events, optionally filtered by category."""
        filters = [("name", "==", name)]
        df = self._read("materials", filters)
        if df.empty:
            return []
        if category:
            df = df[df["category"] == category.value]
        return [self._dict_to_material(r) for _, r in df.iterrows()]

    @staticmethod
    def _material_to_dict(r: Material) -> dict[str, Any]:
        return {
            "name": r.name,
            "date": r.date.isoformat(),
            "year": r.date.year,
            "content": r.content,
            "category": r.category.value,
            "source": r.source,
        }

    @staticmethod
    def _dict_to_material(d: dict[str, Any]) -> Material:
        return Material(
            name=d["name"],
            date=date.fromisoformat(d["date"]),
            content=d["content"],
            category=MaterialCategory(d["category"]),
            source=d.get("source", ""),
        )

    # ---- TechnicalIndicator -----------------------------------------------

    def store_technical_indicators(self, records: Sequence[TechnicalIndicator]) -> int:
        """Write technical indicator rows to a partitioned Parquet dataset."""
        return self._write("technical_indicators", self._ti_to_dict, records)

    @staticmethod
    def _ti_to_dict(r: TechnicalIndicator) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": r.name,
            "date": r.date.isoformat(),
            "year": r.date.year,
        }
        for field_name in ("ma5", "ma20", "ma60", "macd", "macd_signal", "macd_histogram", "atr"):
            val = getattr(r, field_name)
            d[field_name] = float(val) if val is not None else None
        d["rsi"] = r.rsi
        d["bb_upper"] = float(r.bollinger.upper) if r.bollinger else None
        d["bb_middle"] = float(r.bollinger.middle) if r.bollinger else None
        d["bb_lower"] = float(r.bollinger.lower) if r.bollinger else None
        d["bb_bandwidth"] = r.bollinger.bandwidth if r.bollinger else None
        return d

    # ---- Report -----------------------------------------------------------

    def store_reports(self, records: Sequence[Report]) -> int:
        """Write report rows to a partitioned Parquet dataset."""
        return self._write("reports", self._report_to_dict, records)

    @staticmethod
    def _report_to_dict(r: Report) -> dict[str, Any]:
        return {
            "name": r.name,
            "date": r.date.isoformat(),
            "year": r.date.year,
            "summary": r.summary,
            "material_analysis": r.material_analysis,
            "technical_analysis": r.technical_analysis,
            "overall_opinion": r.overall_opinion,
            "risk": r.risk,
            "created_at": r.created_at.isoformat(),
        }

    # ---- internal helpers -------------------------------------------------

    def _write(
        self,
        dataset: str,
        to_dict_fn: Any,
        records: Sequence[Any],
    ) -> int:
        """Write records to a partitioned Parquet dataset."""
        import pandas as pd

        if not records:
            return 0
        rows = [to_dict_fn(r) for r in records]
        df = pd.DataFrame(rows)
        path = self._root / dataset
        path.mkdir(parents=True, exist_ok=True)
        df.to_parquet(
            path,
            partition_cols=["name", "year"],
            index=False,
            engine="pyarrow",
        )
        return len(records)

    def _read(self, dataset: str, filters: list[tuple] | None = None) -> Any:
        """Read and return a pandas DataFrame from a partitioned dataset.

        Returns an empty DataFrame if no data exists.
        """
        import pandas as pd

        path = self._root / dataset
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path, filters=filters, engine="pyarrow")

    def dataset_size(self, dataset: str) -> int:
        """Return the estimated number of Parquet files for *dataset*."""
        path = self._root / dataset
        if not path.exists():
            return 0
        return sum(1 for _ in path.rglob("*.parquet"))


__all__ = [
    "ParquetStore",
    "SQLiteStore",
]
