from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    lm_model: str = "google/gemma-3-270m-it"
    hf_model_repo: str = "rparthas/gemma-3-270m-microfables"
    dataset_path: Path = Path("datasets")
    max_seq_length: int = 2048
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 5
    num_train_epochs: int = 10
    learning_rate: float = 5e-5
    logging_steps: int = 1
    weight_decay: float = 0.01
    output_dir: Path = Path("outputs")
    merged_model_dir: Path = Path("gemma-3-270m-microfables-merged")

    @property
    def model_slug(self) -> str:
        return self.lm_model.split("/")[-1]

    @property
    def base_model_dir(self) -> Path:
        return Path(f"{self.model_slug}-base")

    @property
    def lora_model_dir(self) -> Path:
        return Path(f"{self.model_slug}-microfables")

    @property
    def gguf_model_dir(self) -> Path:
        return Path(f"{self.model_slug}-microfables-gguf")

    @property
    def local_inference_model_dir(self) -> Path:
        return self.merged_model_dir
