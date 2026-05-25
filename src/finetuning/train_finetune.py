"""Train a Qwen2.5 LoRA adapter on the financial instruction dataset.

This module uses Unsloth for efficient 4-bit loading and PEFT LoRA training.
It consumes the exported dataset produced by
``src.data_pipeline.financial_dataset`` and saves only the LoRA adapter plus
tokenizer files for downstream report-generation use.

Example:
    python -m src.finetuning.train_finetune --output-dir outputs/qwen25_lora
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset

# Allow both ``python -m src.finetuning.train_finetune`` from the project root
# and direct script execution via ``python src/finetuning/train_finetune.py``.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline.financial_dataset import (  # noqa: E402
    FinancialSample,
    load_financial_dataset,
)

logger = logging.getLogger(__name__)


DEFAULT_MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "qwen2_5_1_5b_financial_lora"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass(frozen=True)
class FineTuneConfig:
    """Configuration for Qwen2.5 financial LoRA fine-tuning.

    Attributes:
        model_name: Hugging Face/Unsloth model identifier to load.
        output_dir: Directory where checkpoints and the final adapter are saved.
        max_seq_length: Maximum token sequence length passed to Unsloth/TRL.
        num_train_epochs: Number of complete passes over the training dataset.
        per_device_train_batch_size: Per-device batch size. Defaults to 4.
        learning_rate: Optimizer learning rate.
        gradient_accumulation_steps: Accumulation steps for effective batch size.
        warmup_ratio: Scheduler warmup ratio.
        seed: Reproducibility seed.
        dataset_num_proc: Preprocessing workers. Keep at 1 for Windows safety.
        save_steps: Checkpoint save interval.
        logging_steps: Logging interval.
    """

    model_name: str = DEFAULT_MODEL_NAME
    output_dir: Path = DEFAULT_OUTPUT_DIR
    max_seq_length: int = 2048
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    learning_rate: float = 2e-4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.03
    seed: int = 3407
    dataset_num_proc: int = 1
    save_steps: int = 100
    logging_steps: int = 10


def build_prompt(sample: FinancialSample) -> str:
    """Format a financial sample as a Qwen2.5-Instruct ChatML prompt.

    Args:
        sample: Normalized financial instruction sample.

    Returns:
        A ChatML prompt containing instruction, optional input, and response.
    """
    instruction = sample.instruction.strip()
    input_text = sample.input.strip()
    output = sample.output.strip()

    user_content = instruction if not input_text else f"{instruction}\n\n{input_text}"
    return (
        "<|im_start|>system\n"
        "You are a financial analyst assistant that writes accurate, structured "
        "investment analysis.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_content}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{output}\n"
        "<|im_end|>"
    )


def to_text_dataset(samples: Iterable[FinancialSample]) -> Dataset:
    """Convert financial samples to a Hugging Face text dataset.

    Args:
        samples: Iterable of normalized financial samples.

    Returns:
        ``datasets.Dataset`` with a single ``text`` column for SFTTrainer.

    Raises:
        ValueError: If no usable samples are provided.
    """
    records = [
        {"text": build_prompt(sample)}
        for sample in samples
        if sample.instruction.strip() and sample.output.strip()
    ]
    if not records:
        raise ValueError("Financial dataset contains no trainable samples.")
    return Dataset.from_list(records)


def load_training_splits() -> tuple[Dataset, Dataset | None]:
    """Load exported financial train/validation splits for fine-tuning.

    Returns:
        Pair of ``(train_dataset, eval_dataset)``. The eval dataset is ``None``
        when the exported validation split is empty.
    """
    splits = load_financial_dataset()
    train_dataset = to_text_dataset(splits.get("train", []))
    validation_samples = splits.get("validation", [])
    eval_dataset = to_text_dataset(validation_samples) if validation_samples else None

    logger.info("Loaded %d training rows", len(train_dataset))
    if eval_dataset is not None:
        logger.info("Loaded %d validation rows", len(eval_dataset))

    return train_dataset, eval_dataset


def load_qwen_lora_model(config: FineTuneConfig) -> tuple[Any, Any]:
    """Load Qwen2.5-1.5B-Instruct with a PEFT LoRA adapter via Unsloth.

    Args:
        config: Fine-tuning configuration.

    Returns:
        Tuple of ``(model, tokenizer)`` ready for supervised fine-tuning.
    """
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.model_name,
        max_seq_length=config.max_seq_length,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
        use_rslora=False,
        loftq_config=None,
    )

    return model, tokenizer


def train(config: FineTuneConfig) -> Path:
    """Run supervised fine-tuning and save the LoRA adapter.

    Args:
        config: Fine-tuning configuration.

    Returns:
        Path to the saved LoRA adapter directory.
    """
    from transformers import TrainingArguments
    from trl import SFTTrainer

    train_dataset, eval_dataset = load_training_splits()
    model, tokenizer = load_qwen_lora_model(config)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    training_kwargs: dict[str, Any] = {
        "output_dir": str(config.output_dir),
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "fp16": True,
        "bf16": False,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "linear",
        "logging_steps": config.logging_steps,
        "save_steps": config.save_steps,
        "save_strategy": "steps",
        "evaluation_strategy": "steps" if eval_dataset is not None else "no",
        "report_to": "none",
        "seed": config.seed,
    }
    if eval_dataset is not None:
        training_kwargs["eval_steps"] = config.save_steps
    training_args = TrainingArguments(**training_kwargs)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        dataset_num_proc=config.dataset_num_proc,
        packing=False,
        args=training_args,
    )

    trainer.train()

    adapter_dir = config.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved LoRA adapter to %s", adapter_dir)
    return adapter_dir


def parse_args() -> FineTuneConfig:
    """Parse CLI arguments into a typed fine-tuning configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--logging-steps", type=int, default=10)
    args = parser.parse_args()

    return FineTuneConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
    )


def main() -> None:
    """CLI entry point for Qwen2.5 financial LoRA training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    adapter_dir = train(parse_args())
    print(f"LoRA adapter saved to: {adapter_dir}")


if __name__ == "__main__":
    main()
