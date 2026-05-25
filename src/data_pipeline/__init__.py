"""Data pipeline: schemas, storage backends, load/save utilities, and
financial instruction-tuning dataset builder.

Modules
-------
data_models:
    Canonical dataclass definitions (StockData, Material,
    TechnicalIndicator, Report).
storage:
    SQLiteStore and ParquetStore backends.
load_save:
    High-level convenience wrappers and JSON / CSV serialisation.
financial_dataset:
    Financial instruction-tuning dataset builder that loads
    gbharti/finance-alpaca and Korean financial datasets, normalises
    them, enriches with narrative engine metadata, and exports
    train/validation/test splits.
"""

from .data_models import (
    BollingerBand,
    Material,
    MaterialCategory,
    Report,
    StockData,
    TechnicalIndicator,
)
from .financial_dataset import (
    FinancialSample,
    build_financial_dataset,
    export_splits,
    load_financial_dataset,
)
from .load_save import (
    PipelineJSONEncoder,
    from_csv,
    from_json,
    load_stock_data,
    save_materials,
    save_reports,
    save_stock_data,
    save_technical_indicators,
    to_csv,
    to_json,
)
from .storage import ParquetStore, SQLiteStore

__all__ = [
    "BollingerBand",
    "FinancialSample",
    "Material",
    "MaterialCategory",
    "ParquetStore",
    "PipelineJSONEncoder",
    "Report",
    "SQLiteStore",
    "StockData",
    "TechnicalIndicator",
    "build_financial_dataset",
    "export_splits",
    "from_csv",
    "from_json",
    "load_financial_dataset",
    "load_stock_data",
    "save_materials",
    "save_reports",
    "save_stock_data",
    "save_technical_indicators",
    "to_csv",
    "to_json",
]
