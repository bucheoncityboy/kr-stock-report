"""Financial instruction-tuning dataset builder.

Loads the **gbharti/finance-alpaca** English dataset and optionally augments
it with Korean financial instruction datasets (e.g. finance-alpaca-ko translations,
korean-financial-sft, fin-term-instruct). Each sample is normalised to a unified
``instruction`` / ``input`` / ``output`` dict and enriched with material- and
sentiment-analysis metadata from the narrative engine. The combined dataset is
split 80/10/10 and exported as separate JSON files under
``src/data_pipeline/financial_data/``.

Typical usage::

    from src.data_pipeline.financial_dataset import build_financial_dataset

    splits = build_financial_dataset()
    # -> {"train": [...], "validation": [...], "test": [...]}
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from datasets import DatasetDict, load_dataset, concatenate_datasets

from src.narrative_engine.material_analyzer import MaterialAnalyzer
from src.narrative_engine.news_parser import ParsedNews
from src.narrative_engine.sentiment_analyzer import SentimentAnalyzer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HERE = Path(__file__).resolve().parent
FINANCIAL_DATA_DIR = _HERE / "financial_data"

RANDOM_SEED = 42
TRAIN_RATIO = 0.80
VALID_RATIO = 0.10
TEST_RATIO = 0.10

_EN_DATASET = "gbharti/finance-alpaca"
_KO_DATASETS: Tuple[Tuple[str, str, str], ...] = (
    # (hf_path, config_name, description)
    ("42MARU/korean-financial-sft", "all", "한국 금융 FAQ + 신용등급 QA"),
    ("taetae030/fin-term-instruct", None, "한국 금융 용어 QA"),
)
_KO_ALT_DATASETS = (
    "nayohan/finance-alpaca-ko",
    "didi0di/finance-alpaca-ko-chat-template",
)

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class FinancialSample:
    """A single instruction-tuning sample in the financial domain.

    Attributes:
        instruction: Task instruction or question in natural language.
        input: Optional context / reference text (empty string if absent).
        output: Expected answer or response.
        source: Origin dataset label (e.g. ``gbharti/finance-alpaca``).
        language: ISO 639-1 language code (``en`` or ``ko``).
        material_type: Material lifecycle label if enrichment succeeded, else ``""``.
        sentiment_label: Sentiment label (positive/negative/neutral) or ``""``.
        sentiment_score: Signed sentiment score or ``0.0``.
        metadata: Arbitrary supplementary fields.
    """

    instruction: str
    input: str
    output: str
    source: str = ""
    language: str = "en"
    material_type: str = ""
    sentiment_label: str = ""
    sentiment_score: float = 0.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


def _load_finance_alpaca() -> List[FinancialSample]:
    """Load **gbharti/finance-alpaca** and convert to ``FinancialSample`` list.

    Returns:
        List of normalised instruction-tuning samples.
    """
    try:
        ds = load_dataset(_EN_DATASET, split="train", trust_remote_code=True)
    except Exception as exc:
        logger.warning("Failed to load %s: %s", _EN_DATASET, exc)
        return []

    samples: List[FinancialSample] = []
    for row in ds:
        instruction = str(row.get("instruction", "")).strip()
        input_text = str(row.get("input", "")).strip()
        output = str(row.get("output", "")).strip()
        if not instruction or not output:
            continue
        samples.append(
            FinancialSample(
                instruction=instruction,
                input=input_text,
                output=output,
                source=_EN_DATASET,
                language="en",
            )
        )
    logger.info("Loaded %d samples from %s", len(samples), _EN_DATASET)
    return samples


def _load_korean_financial_datasets() -> List[FinancialSample]:
    """Load known Korean financial instruction datasets.

    Attempts to load each dataset in ``_KO_DATASETS`` and falls back to
    alternative datasets if the primary ones are unavailable.

    Returns:
        Merged list of Korean financial samples.
    """
    samples: List[FinancialSample] = []

    for hf_path, config, desc in _KO_DATASETS:
        try:
            kwargs: Dict[str, Any] = {"trust_remote_code": True, "split": "train"}
            if config is not None:
                kwargs["name"] = config
            ds = load_dataset(hf_path, **kwargs)
            converted = _convert_korean_sft_to_samples(ds, hf_path)
            samples.extend(converted)
            logger.info("Loaded %d samples from %s (%s)", len(converted), hf_path, desc)
        except Exception as exc:
            logger.warning("Failed to load %s (config=%s): %s", hf_path, config, exc)

    # If no Korean data was loaded, try alternative translated datasets
    if not samples:
        for alt_path in _KO_ALT_DATASETS:
            try:
                ds = load_dataset(alt_path, split="train", trust_remote_code=True)
                converted = _convert_korean_sft_to_samples(ds, alt_path)
                samples.extend(converted)
                logger.info("Loaded %d samples from fallback %s", len(converted), alt_path)
                break
            except Exception as exc:
                logger.warning("Fallback %s also unavailable: %s", alt_path, exc)

    return samples


def _convert_korean_sft_to_samples(
    ds: DatasetDict | Any,
    source_label: str,
) -> List[FinancialSample]:
    """Convert a Hugging Face SFT dataset to ``FinancialSample`` list.

    Handles both conversational (TRL-style) and flat instruction/input/output
    formats commonly found in Korean financial datasets.

    Args:
        ds: Loaded dataset (single split or DatasetDict).
        source_label: Identifier stored in ``FinancialSample.source``.

    Returns:
        List of normalised samples.
    """
    samples: List[FinancialSample] = []

    # If it is a DatasetDict, pick the first available split.
    if hasattr(ds, "keys"):
        splits = list(ds.keys())
        if not splits:
            return samples
        rows = ds[splits[0]]
    else:
        rows = ds

    for row in rows:
        instruction = str(row.get("instruction", "") or "").strip()
        input_text = str(row.get("input", "") or "").strip()
        output = str(row.get("output", "") or "").strip()

        # Attempt to parse conversational format (TRL style).
        if not instruction and "messages" in row:
            messages = row["messages"]
            if isinstance(messages, list) and len(messages) >= 2:
                # Extract from system/user/assistant turns.
                user_msg = next(
                    (m["content"] for m in messages if m.get("role") == "user"), ""
                )
                asst_msg = next(
                    (m["content"] for m in messages if m.get("role") == "assistant"), ""
                )
                # Use the first user message as instruction.
                parts = user_msg.split("\n", 1)
                instruction = parts[0].strip()
                input_text = parts[1].strip() if len(parts) > 1 else ""
                output = asst_msg.strip()

        # Fallback: use 'text' field if structure is unknown.
        if not instruction and not output and "text" in row:
            text = str(row["text"])
            # Many datasets concatenate instruction + output with a separator.
            for sep in ("\n### 출력:\n", "\n### Output:\n", "\n\n### 응답:\n"):
                if sep in text:
                    parts = text.split(sep, 1)
                    instruction = parts[0].strip()
                    output = parts[1].strip()
                    break

        if not instruction or not output:
            continue

        samples.append(
            FinancialSample(
                instruction=instruction,
                input=input_text,
                output=output,
                source=source_label,
                language="ko",
            )
        )

    return samples


# ---------------------------------------------------------------------------
# Enrichment with material / sentiment analyzers
# ---------------------------------------------------------------------------


def _enrich_with_narrative(
    samples: List[FinancialSample],
    material_analyzer: MaterialAnalyzer | None = None,
    sentiment_analyzer: SentimentAnalyzer | None = None,
) -> List[FinancialSample]:
    """Attach material-type and sentiment metadata to each sample.

    The combined ``instruction + input + output`` text is analysed through the
    narrative engine's material classifier and sentiment scorer.

    Args:
        samples: Financial samples to enrich.
        material_analyzer: Optional pre-configured material analyzer.
        sentiment_analyzer: Optional pre-configured sentiment analyzer.

    Returns:
        Enriched samples (same objects, mutated in-place).
    """
    mat = material_analyzer or MaterialAnalyzer()
    sent = sentiment_analyzer or SentimentAnalyzer()

    for sample in samples:
        combined_text = f"{sample.instruction} {sample.input} {sample.output}"
        if not combined_text.strip():
            continue

        try:
            material_result = mat.analyze_material(combined_text)
            sample.material_type = material_result.material_type.value
        except Exception:
            sample.material_type = ""

        try:
            sentiment_result = sent.analyze(combined_text)
            sample.sentiment_label = sentiment_result.label
            sample.sentiment_score = sentiment_result.score
        except Exception:
            sample.sentiment_label = ""
            sample.sentiment_score = 0.0

    return samples


# ---------------------------------------------------------------------------
# Train / Validation / Test split
# ---------------------------------------------------------------------------


def _train_val_test_split(
    samples: List[FinancialSample],
    train_ratio: float = TRAIN_RATIO,
    valid_ratio: float = VALID_RATIO,
    seed: int = RANDOM_SEED,
) -> Dict[str, List[FinancialSample]]:
    """Split samples into train / validation / test sets.

    Args:
        samples: Full list of financial samples.
        train_ratio: Proportion for training (default ``0.80``).
        valid_ratio: Proportion for validation (default ``0.10``).
        seed: Random seed for reproducible shuffling (default ``42``).

    Returns:
        Dictionary with keys ``train``, ``validation``, ``test``.
    """
    if not samples:
        return {"train": [], "validation": [], "test": []}

    rng = random.Random(seed)
    indices = list(range(len(samples)))
    rng.shuffle(indices)

    n = len(samples)
    n_train = int(n * train_ratio)
    n_valid = int(n * valid_ratio)

    train_idx = indices[:n_train]
    valid_idx = indices[n_train : n_train + n_valid]
    test_idx = indices[n_train + n_valid :]

    return {
        "train": [samples[i] for i in train_idx],
        "validation": [samples[i] for i in valid_idx],
        "test": [samples[i] for i in test_idx],
    }


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------


def _sample_to_dict(sample: FinancialSample) -> Dict[str, Any]:
    """Convert a ``FinancialSample`` to a JSON-compatible dictionary.

    Args:
        sample: Financial sample to serialise.

    Returns:
        Plain dictionary with scalar values only.
    """
    d = asdict(sample)
    # Ensure metadata is a plain dict.
    d["metadata"] = dict(d.get("metadata", {}))
    return d


def export_splits(
    splits: Dict[str, List[FinancialSample]],
    output_dir: str | Path = FINANCIAL_DATA_DIR,
) -> Dict[str, Path]:
    """Write each split to a JSON file under ``output_dir``.

    Args:
        splits: Dictionary with keys ``train``, ``validation``, ``test``.
        output_dir: Target directory for output files
            (default ``src/data_pipeline/financial_data/``).

    Returns:
        Mapping of split name to output file path.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    file_map: Dict[str, Path] = {}
    for split_name, split_samples in splits.items():
        if not split_samples:
            logger.warning("Split '%s' is empty -- skipping export.", split_name)
            continue
        file_path = output_path / f"{split_name}.json"
        records = [_sample_to_dict(s) for s in split_samples]
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        file_map[split_name] = file_path
        logger.info(
            "Exported %d samples to %s",
            len(split_samples),
            file_path.resolve(),
        )

    # Write a dataset info manifest.
    manifest = _build_manifest(splits, file_map)
    manifest_path = output_path / "dataset_info.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    logger.info("Dataset manifest written to %s", manifest_path.resolve())

    return file_map


def _build_manifest(
    splits: Dict[str, List[FinancialSample]],
    file_map: Dict[str, Path],
) -> Dict[str, Any]:
    """Build a dataset info manifest summarising the exported dataset.

    Args:
        splits: Train/validation/test split mapping.
        file_map: Split name to file path mapping.

    Returns:
        Manifest dictionary with counts, sources, and language distribution.
    """
    all_samples = sum(splits.values(), [])
    source_counts: Dict[str, int] = {}
    language_counts: Dict[str, int] = {}
    for s in all_samples:
        source_counts[s.source] = source_counts.get(s.source, 0) + 1
        language_counts[s.language] = language_counts.get(s.language, 0) + 1

    return {
        "dataset_name": "financial-instruction-tuning",
        "total_samples": len(all_samples),
        "split_summary": {k: len(v) for k, v in splits.items()},
        "sources": dict(sorted(source_counts.items(), key=lambda x: -x[1])),
        "languages": language_counts,
        "files": {k: str(v) for k, v in file_map.items()},
        "random_seed": RANDOM_SEED,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_financial_dataset(
    include_korean: bool = True,
    enrich: bool = True,
    output_dir: str | Path | None = None,
    force_rebuild: bool = False,
) -> Dict[str, List[FinancialSample]]:
    """Load, enrich, split, and export the full financial instruction dataset.

    This is the primary entry point.  It:

    1. Loads **gbharti/finance-alpaca** (English, ~69k rows).
    2. Optionally loads Korean financial instruction datasets.
    3. Converts all rows to a unified ``FinancialSample`` format.
    4. Optionally enriches each sample with material-type classification
       and sentiment scoring via the narrative engine.
    5. Shuffles and splits 80/10/10 into train / validation / test.
    6. Exports each split to ``output_dir`` (or the default
       ``src/data_pipeline/financial_data/`` directory).

    Args:
        include_korean: Whether to attempt loading Korean financial datasets
            (default ``True``).
        enrich: Whether to enrich samples with material and sentiment analysis
            (default ``True``).  Disable for faster iteration.
        output_dir: Custom output directory.  Uses the default
            ``src/data_pipeline/financial_data/`` if ``None``.
        force_rebuild: If ``True``, re-download datasets even if cached
            (default ``False``).  Currently a no-op — the ``datasets`` library
            manages its own cache.

    Returns:
        Dictionary with keys ``train``, ``validation``, ``test``, each mapping
        to a list of ``FinancialSample`` objects.

    Raises:
        RuntimeError: If the English finance-alpaca dataset cannot be loaded
            and no samples are returned from any source.

    Example::

        >>> from src.data_pipeline.financial_dataset import build_financial_dataset
        >>> splits = build_financial_dataset()
        >>> len(splits["train"])
        55000
        >>> splits["train"][0].instruction[:50]
        'For a car, what scams can be plotted with 0% financ'
    """
    logger.info("Building financial instruction-tuning dataset …")

    # ---- Step 1: Load English dataset ----
    en_samples = _load_finance_alpaca()
    if not en_samples:
        logger.warning(
            "English finance-alpaca dataset returned 0 samples — "
            "proceeding with Korean data only."
        )

    # ---- Step 2: Load Korean datasets (optional) ----
    ko_samples: List[FinancialSample] = []
    if include_korean:
        ko_samples = _load_korean_financial_datasets()
        if not ko_samples:
            logger.info("No Korean financial datasets loaded -- using English only.")

    # ---- Step 3: Combine ----
    all_samples = en_samples + ko_samples
    if not all_samples:
        raise RuntimeError(
            "No samples could be loaded from any dataset source. "
            "Check your internet connection and Hugging Face access."
        )

    logger.info(
        "Combined dataset: %d samples (EN=%d, KO=%d)",
        len(all_samples),
        len(en_samples),
        len(ko_samples),
    )

    # ---- Step 4: Enrich with narrative engine (optional) ----
    if enrich:
        _enrich_with_narrative(all_samples)
        enriched_count = sum(
            1 for s in all_samples if s.material_type or s.sentiment_label
        )
        logger.info("Enriched %d / %d samples with narrative metadata.", enriched_count, len(all_samples))

    # ---- Step 5: Split ----
    splits = _train_val_test_split(all_samples)
    logger.info(
        "Split sizes -- train: %d, validation: %d, test: %d",
        len(splits["train"]),
        len(splits["validation"]),
        len(splits["test"]),
    )

    # ---- Step 6: Export ----
    out_dir = Path(output_dir) if output_dir else FINANCIAL_DATA_DIR
    export_splits(splits, output_dir=out_dir)

    return splits


def load_financial_dataset(
    data_dir: str | Path | None = None,
) -> Dict[str, List[FinancialSample]]:
    """Load previously exported financial dataset splits from JSON files.

    Args:
        data_dir: Directory containing ``train.json``, ``validation.json``,
            and ``test.json``.  Uses the default
            ``src/data_pipeline/financial_data/`` if ``None``.

    Returns:
        Dictionary with keys ``train``, ``validation``, ``test``, each mapping
        to a list of ``FinancialSample`` objects.
    """
    data_path = Path(data_dir) if data_dir else FINANCIAL_DATA_DIR
    splits: Dict[str, List[FinancialSample]] = {}
    for split_name in ("train", "validation", "test"):
        file_path = data_path / f"{split_name}.json"
        if not file_path.exists():
            logger.warning("Split file not found: %s", file_path)
            splits[split_name] = []
            continue
        with open(file_path, "r", encoding="utf-8") as f:
            records = json.load(f)
        splits[split_name] = [FinancialSample(**r) for r in records]
    return splits


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Build the financial dataset from scratch (CLI entry point).

    Usage::

        python -m src.data_pipeline.financial_dataset
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    splits = build_financial_dataset(include_korean=True, enrich=True)
    total = sum(len(v) for v in splits.values())
    print(f"\n{'='*60}")
    print(f"  Financial dataset built successfully!")
    print(f"  Total samples: {total}")
    print(f"  Train: {len(splits['train'])}")
    print(f"  Validation: {len(splits['validation'])}")
    print(f"  Test: {len(splits['test'])}")
    print(f"  Output: {FINANCIAL_DATA_DIR.resolve()}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
