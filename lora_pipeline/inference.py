import torch
from pathlib import Path
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

from lora_pipeline.config import PipelineConfig
from lora_pipeline.modeling import get_torch_dtype
from lora_pipeline.training import get_training_device


def load_inference_model(config: PipelineConfig, use_hf: bool = False):
    model_name = config.hf_model_repo if use_hf else str(config.local_inference_model_dir)
    if not use_hf and not Path(model_name).exists():
        raise FileNotFoundError(
            f"Local model not found at {model_name}. Run training first or pass --hf."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_path = Path(model_name)
    adapter_config_path = model_path / "adapter_config.json"
    if adapter_config_path.exists():
        model = AutoPeftModelForCausalLM.from_pretrained(model_name, torch_dtype=get_torch_dtype())
    elif use_hf:
        try:
            model = AutoPeftModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=get_torch_dtype(),
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=get_torch_dtype(),
            )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=get_torch_dtype(),
        )
    return model, tokenizer


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 1024) -> str:
    device = get_training_device()
    model = model.to(device)
    model.eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    streamer = TextStreamer(tokenizer, skip_prompt=True)
    with torch.no_grad():
        output = model.generate(
            input_ids=inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)
