from lora_pipeline.config import PipelineConfig


def save_local_artifacts(model, tokenizer, config: PipelineConfig) -> None:
    model.save_pretrained(config.lora_model_dir)
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(config.merged_model_dir)
    tokenizer.save_pretrained(config.lora_model_dir)
    tokenizer.save_pretrained(config.merged_model_dir)


def push_artifacts_to_hub(model, tokenizer, config: PipelineConfig) -> None:
    tokenizer.push_to_hub(config.hf_model_repo)
    model.push_to_hub(config.hf_model_repo)
