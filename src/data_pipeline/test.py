#!/usr/bin/env python3
"""Data pipeline integration test - symbol 005930 (Samsung Electronics).

Validates: data_models, load_save JSON/CSV, and SQLite store CRUD.
"""

import argparse
import sys
import tempfile
from datetime import date
from decimal import Decimal
from pathlib import Path

# Ensure project root AND src/ are on sys.path (source modules use mixed
# import styles: ``from src.narrative_engine`` AND ``from data_pipeline``)
_proj = Path(__file__).resolve().parent.parent.parent  # ../../ (project root)
_src_dir = _proj / "src"
for p in (_proj, str(_src_dir)):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.data_pipeline import (
    BollingerBand,
    Material,
    MaterialCategory,
    Report,
    StockData,
    TechnicalIndicator,
    SQLiteStore,
    to_json,
    from_json,
    to_csv,
    from_csv,
)


def test_data_models(symbol: str) -> list[str]:
    """Exercise all six dataclass constructors with symbol-specific data."""
    passed: list[str] = []

    # StockData
    sd = StockData(
        name=symbol,
        date=date(2026, 5, 22),
        open=Decimal("75000"),
        high=Decimal("76500"),
        low=Decimal("74800"),
        close=Decimal("76000"),
        volume=12345678,
        foreign_ratio=52.3,
        change_pct=1.25,
        trade_amount=950_000_000_000,
        metadata={"source": "KRX"},
    )
    assert sd.name == symbol
    assert sd.close == Decimal("76000")
    passed.append(f"[PASS] StockData 생성 및 필드 접근 - 종가={sd.close}")

    # BollingerBand
    bb = BollingerBand(
        upper=Decimal("78000"),
        middle=Decimal("75500"),
        lower=Decimal("73000"),
        bandwidth=0.0656,
    )
    assert bb.upper == Decimal("78000")
    assert bb.bandwidth == 0.0656
    passed.append(f"[PASS] BollingerBand 생성 - 상단={bb.upper}")

    # TechnicalIndicator
    ti = TechnicalIndicator(
        name=symbol,
        date=date(2026, 5, 22),
        ma5=Decimal("75800"),
        ma20=Decimal("74500"),
        ma60=Decimal("72000"),
        macd=Decimal("120.5"),
        macd_signal=Decimal("98.3"),
        macd_histogram=Decimal("22.2"),
        rsi=62.5,
        bollinger=bb,
        atr=Decimal("1200"),
        metadata={"indicator_source": "fallback"},
    )
    assert ti.name == symbol
    assert ti.rsi == 62.5
    passed.append(f"[PASS] TechnicalIndicator 생성 - RSI={ti.rsi}")

    # Material
    mat = Material(
        name=symbol,
        date=date(2026, 5, 22),
        content="삼성전자, 500억 규모 반도체 신규 투자 발표",
        category=MaterialCategory.APPEAR,
        source="news",
    )
    assert mat.category == MaterialCategory.APPEAR
    passed.append(f"[PASS] Material 생성 - category={mat.category.value}")

    # Report
    rpt = Report(
        name=symbol,
        date=date(2026, 5, 22),
        summary="삼성전자 통합 분석 리포트",
        material_analysis="재료 분석 내용",
        technical_analysis="기술적 분석 내용",
        overall_opinion="긍정적 의견",
        risk="특별 리스크 없음",
    )
    assert rpt.name == symbol
    passed.append(f"[PASS] Report 생성 - 요약={rpt.summary}")

    return passed


def test_json_serialization(symbol: str) -> list[str]:
    """Round-trip StockData through JSON."""
    passed: list[str] = []
    records = [
        StockData(
            name=symbol,
            date=date(2026, 5, 20),
            open=Decimal("74000"), high=Decimal("75500"),
            low=Decimal("73800"), close=Decimal("75000"),
            volume=11_000_000, foreign_ratio=52.0,
            change_pct=0.8, trade_amount=850_000_000_000,
        ),
        StockData(
            name=symbol,
            date=date(2026, 5, 21),
            open=Decimal("75200"), high=Decimal("76800"),
            low=Decimal("75000"), close=Decimal("76200"),
            volume=12_500_000, foreign_ratio=52.1,
            change_pct=1.6, trade_amount=920_000_000_000,
        ),
    ]
    json_str = to_json(records)
    parsed: list[StockData] = from_json(json_str, StockData)
    assert len(parsed) == 2
    assert parsed[0].name == symbol
    assert parsed[1].close == Decimal("76200")
    passed.append(f"[PASS] JSON 직렬화/역직렬화 - {len(parsed)}건")

    return passed


def test_csv_serialization(symbol: str) -> list[str]:
    """Round-trip StockData through CSV."""
    passed: list[str] = []
    records = [
        StockData(
            name=symbol,
            date=date(2026, 5, 20),
            open=Decimal("74000"), high=Decimal("75500"),
            low=Decimal("73800"), close=Decimal("75000"),
            volume=11_000_000, foreign_ratio=52.0,
            change_pct=0.8, trade_amount=850_000_000_000,
        ),
    ]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8-sig"
    ) as f:
        csv_path = f.name
    try:
        to_csv(records, csv_path)
        loaded = from_csv(csv_path, StockData)
        assert len(loaded) == 1
        assert loaded[0].close == Decimal("75000")
        passed.append(f"[PASS] CSV 직렬화/역직렬화 - 종가={loaded[0].close}")
    finally:
        Path(csv_path).unlink(missing_ok=True)

    return passed


def test_sqlite_store(symbol: str) -> list[str]:
    """CRUD via SQLiteStore."""
    passed: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "test.db"
        store = SQLiteStore(db_path)
        store.create_tables()

        # Insert
        records = [
            StockData(
                name=symbol,
                date=date(2026, 5, 20),
                open=Decimal("74000"), high=Decimal("75500"),
                low=Decimal("73800"), close=Decimal("75000"),
                volume=11_000_000, foreign_ratio=52.0,
                change_pct=0.8, trade_amount=850_000_000_000,
            ),
        ]
        count = store.store_stock_data(records)
        assert count == 1
        passed.append(f"[PASS] SQLite 저장 - {count}건")

        # Query
        loaded = store.load_stock_data(symbol)
        assert len(loaded) == 1
        assert loaded[0].close == Decimal("75000")
        passed.append(f"[PASS] SQLite 조회 - {len(loaded)}건, 종가={loaded[0].close}")

        # Table size
        row_count = store.table_row_count("stock_data")
        assert row_count >= 1
        passed.append(f"[PASS] SQLite row_count - stock_data={row_count}")

    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description="Data pipeline integration test")
    parser.add_argument("--symbol", default="005930", help="Stock symbol (default: 005930)")
    args = parser.parse_args()

    symbol = args.symbol

    print(f"{'='*60}")
    print(f"  Data Pipeline Integration Test - Symbol: {symbol}")
    print(f"{'='*60}\n")

    suites = [
        ("Data Models", test_data_models),
        ("JSON Serialization", test_json_serialization),
        ("CSV Serialization", test_csv_serialization),
        ("SQLite Store", test_sqlite_store),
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
