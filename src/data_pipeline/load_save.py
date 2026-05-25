"""High-level load/save utilities for pipeline data records.

Provides convenience wrappers that accept individual dataclass instances
or lists and dispatch to the appropriate storage backend (SQLite or
Parquet).  Also includes JSON / CSV serialisation helpers.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, fields
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Sequence

from .data_models import (
    BollingerBand,
    Material,
    MaterialCategory,
    Report,
    StockData,
    TechnicalIndicator,
)
from .storage import ParquetStore, SQLiteStore


# ---------------------------------------------------------------------------
# Custom JSON encoder for dataclass types
# ---------------------------------------------------------------------------


class PipelineJSONEncoder(json.JSONEncoder):
    """JSON encoder that handles pipeline dataclass types."""

    def default(self, o: Any) -> Any:
        if isinstance(o, (Decimal, BollingerBand)):
            return str(o)
        if isinstance(o, (date, datetime)):
            return o.isoformat()
        if isinstance(o, MaterialCategory):
            return o.value
        # Frozen dataclasses
        if hasattr(o, "__dataclass_fields__"):
            return asdict(o)
        return super().default(o)


def to_json(records: Sequence[Any], ensure_ascii: bool = False, **kwargs: Any) -> str:
    """Serialise a sequence of dataclass records to a JSON string.

    Args:
        records: Dataclass instances (StockData, Material, etc.).
        ensure_ascii: Whether to escape non-ASCII characters (default ``False``).
        **kwargs: Passed through to ``json.dumps``.

    Returns:
        JSON array string.
    """
    return json.dumps(
        [_dataclass_to_dict(r) for r in records],
        cls=PipelineJSONEncoder,
        ensure_ascii=ensure_ascii,
        indent=kwargs.pop("indent", 2),
        **kwargs,
    )


def to_csv(records: Sequence[Any], path: str | Path) -> None:
    """Write a sequence of dataclass records to a CSV file.

    Nested types (dict, BollingerBand) are JSON-encoded per cell.

    Args:
        records: Dataclass instances. All must be the same type.
        path: Output CSV file path.
    """
    if not records:
        return

    cls = type(records[0])
    field_names = [f.name for f in fields(cls)]
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    with open(path_obj, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=field_names)
        writer.writeheader()
        for record in records:
            row = {}
            for field_name in field_names:
                val = getattr(record, field_name)
                if isinstance(val, (Decimal, BollingerBand, MaterialCategory, date, datetime)):
                    row[field_name] = str(val)
                elif isinstance(val, dict):
                    row[field_name] = json.dumps(val, ensure_ascii=False, cls=PipelineJSONEncoder)
                else:
                    row[field_name] = val
            writer.writerow(row)


def from_json(json_str: str, cls: type) -> list[Any]:
    """Deserialise a JSON array into a list of dataclass instances.

    Args:
        json_str: JSON array string.
        cls: Target dataclass type (``StockData``, ``Material``, etc.).

    Returns:
        List of deserialised instances.
    """
    raw_list = json.loads(json_str)
    return [_dict_to_dataclass(item, cls) for item in raw_list]


def from_csv(path: str | Path, cls: type) -> list[Any]:
    """Read a CSV file and return a list of dataclass instances.

    Args:
        path: CSV file path.
        cls: Target dataclass type.

    Returns:
        List of deserialised instances.
    """
    records: list[Any] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(_dict_to_dataclass(row, cls))
    return records


# ---------------------------------------------------------------------------
# Convenience functions: save / load from default store
# ---------------------------------------------------------------------------


def save_stock_data(
    records: Iterable[StockData],
    db_path: str | Path = "data/market.db",
    parquet_root: str | Path | None = None,
) -> int:
    """Save stock data to SQLite (and optionally Parquet).

    Args:
        records: Stock data records.
        db_path: SQLite database path.
        parquet_root: If set, also write to this Parquet root.

    Returns:
        Number of records saved to SQLite.
    """
    sqlite = SQLiteStore(db_path)
    sqlite.create_tables()
    count = sqlite.store_stock_data(records)

    if parquet_root:
        pq = ParquetStore(parquet_root)
        pq.store_stock_data(list(records))

    return count


def load_stock_data(
    name: str,
    start_date: date | None = None,
    end_date: date | None = None,
    db_path: str | Path = "data/market.db",
) -> list[StockData]:
    """Load stock data from SQLite.

    Args:
        name: Stock name/symbol.
        start_date: Inclusive start date.
        end_date: Inclusive end date.
        db_path: SQLite database path.

    Returns:
        List of matching ``StockData`` records.
    """
    sqlite = SQLiteStore(db_path)
    sqlite.create_tables()
    return sqlite.load_stock_data(name, start_date, end_date)


def save_materials(
    records: Iterable[Material],
    db_path: str | Path = "data/market.db",
    parquet_root: str | Path | None = None,
) -> int:
    """Save material events to SQLite (and optionally Parquet)."""
    sqlite = SQLiteStore(db_path)
    sqlite.create_tables()
    count = sqlite.store_materials(records)
    if parquet_root:
        ParquetStore(parquet_root).store_materials(list(records))
    return count


def save_technical_indicators(
    records: Iterable[TechnicalIndicator],
    db_path: str | Path = "data/market.db",
    parquet_root: str | Path | None = None,
) -> int:
    """Save technical indicators to SQLite (and optionally Parquet)."""
    sqlite = SQLiteStore(db_path)
    sqlite.create_tables()
    count = sqlite.store_technical_indicators(records)
    if parquet_root:
        ParquetStore(parquet_root).store_technical_indicators(list(records))
    return count


def save_reports(
    records: Iterable[Report],
    db_path: str | Path = "data/market.db",
    parquet_root: str | Path | None = None,
) -> int:
    """Save reports to SQLite (and optionally Parquet)."""
    sqlite = SQLiteStore(db_path)
    sqlite.create_tables()
    count = sqlite.store_reports(records)
    if parquet_root:
        ParquetStore(parquet_root).store_reports(list(records))
    return count


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _dataclass_to_dict(record: Any) -> dict[str, Any]:
    """Convert a frozen dataclass to a plain dict with serialised values."""
    result: dict[str, Any] = {}
    for f in fields(record):
        val = getattr(record, f.name)
        if isinstance(val, Decimal):
            result[f.name] = str(val)
        elif isinstance(val, BollingerBand):
            result[f.name] = {
                "upper": str(val.upper),
                "middle": str(val.middle),
                "lower": str(val.lower),
                "bandwidth": val.bandwidth,
            }
        elif isinstance(val, MaterialCategory):
            result[f.name] = val.value
        elif isinstance(val, date):
            result[f.name] = val.isoformat()
        elif isinstance(val, datetime):
            result[f.name] = val.isoformat()
        else:
            result[f.name] = val
    return result


def _dict_to_dataclass(d: dict[str, Any], cls: type) -> Any:
    """Convert a plain dict back to a dataclass instance.

    Handles the special nested types used in the pipeline schemas.
    """
    # NOTE: from __future__ import annotations stores f.type as strings,
    # so we compare against str representations rather than runtime classes.
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        key = f.name
        if key not in d:
            continue
        raw = d[key]
        t = f.type if isinstance(f.type, str) else str(f.type)

        if key == "category" and cls is Material:
            kwargs[key] = MaterialCategory(raw) if raw else MaterialCategory.APPEAR
        elif key == "bollinger" and cls is TechnicalIndicator:
            if isinstance(raw, dict) and raw.get("upper"):
                kwargs[key] = BollingerBand(
                    upper=Decimal(str(raw["upper"])),
                    middle=Decimal(str(raw["middle"])),
                    lower=Decimal(str(raw["lower"])),
                    bandwidth=float(raw.get("bandwidth", 0.0)),
                )
            else:
                kwargs[key] = None
        elif "Decimal" in t:
            kwargs[key] = Decimal(str(raw)) if raw is not None else None
        elif "datetime.date" in t or t == "date":
            kwargs[key] = date.fromisoformat(raw) if raw else None
        elif "datetime.datetime" in t or t == "datetime":
            kwargs[key] = datetime.fromisoformat(raw) if raw else None
        elif "Mapping" in t or "dict" in t:
            if isinstance(raw, str):
                kwargs[key] = json.loads(raw)
            else:
                kwargs[key] = raw or {}
        else:
            kwargs[key] = raw
    return cls(**kwargs)


__all__ = [
    "PipelineJSONEncoder",
    "from_csv",
    "from_json",
    "load_stock_data",
    "save_materials",
    "save_reports",
    "save_stock_data",
    "save_technical_indicators",
    "to_csv",
    "to_json",
]
