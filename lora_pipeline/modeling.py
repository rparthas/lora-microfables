import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_pipeline.config import PipelineConfig


def initialize_model(config: PipelineConfig):
    tokenizer = AutoTokenizer.from_pretrained(config.lm_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.lm_model,
        torch_dtype=get_torch_dtype(),
    )
    model.save_pretrained(config.base_model_dir)
    tokenizer.save_pretrained(config.base_model_dir)
    return model, tokenizer


def get_torch_dtype() -> torch.dtype:
    if torch.backends.mps.is_available():
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def apply_lora(model):
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    return get_peft_model(
        model,
        LoraConfig(
            r=128,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_alpha=128,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
