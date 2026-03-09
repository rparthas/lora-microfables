import sys
from pathlib import Path
from typing import Any


def _import_hf_datasets():
    project_root = Path(__file__).resolve().parents[1]
    original_sys_path = sys.path[:]

    try:
        sys.path = [
            entry for entry in sys.path if Path(entry or ".").resolve() != project_root
        ]
        from datasets import DatasetDict, load_dataset
    finally:
        sys.path = original_sys_path

    return DatasetDict, load_dataset


def convert_to_chatml(example: dict) -> dict:
    return {
        "conversations": [
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]},
        ]
    }


def tokenize_conversations(examples: dict, tokenizer, max_seq_length: int) -> dict:
    input_ids = []
    attention_masks = []
    labels = []
    prompts = []

    for conversation in examples["conversations"]:
        prompt_ids = tokenizer.apply_chat_template(
            [conversation[0]],
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=False,
        )
        full_ids = full_ids[:max_seq_length]
        prompt_length = min(len(prompt_ids), len(full_ids))

        input_ids.append(full_ids)
        attention_masks.append([1] * len(full_ids))
        labels.append(([-100] * prompt_length + full_ids[prompt_length:])[:max_seq_length])
        prompts.append(conversation[0]["content"])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels,
        "prompt": prompts,
    }


def resolve_dataset_files(dataset_path: Path) -> list[str]:
    if dataset_path.is_dir():
        files = sorted(path for path in dataset_path.glob("*.jsonl") if path.is_file())
    elif dataset_path.is_file():
        files = [dataset_path]
    else:
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    if not files:
        raise FileNotFoundError(f"No JSONL files found at dataset path: {dataset_path}")

    return [str(path) for path in files]


def load_training_dataset(dataset_path, tokenizer, max_seq_length: int) -> Any:
    DatasetDict, load_dataset = _import_hf_datasets()
    dataset_files = resolve_dataset_files(Path(dataset_path))
    dataset = load_dataset("json", data_files=dataset_files)
    dataset = dataset.map(convert_to_chatml)
    dataset = dataset.map(
        lambda examples: tokenize_conversations(
            examples,
            tokenizer,
            max_seq_length,
        ),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    return dataset
