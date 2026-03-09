import argparse

from lora_pipeline.config import PipelineConfig
from lora_pipeline.data import load_training_dataset
from lora_pipeline.exporting import push_artifacts_to_hub, save_local_artifacts
from lora_pipeline.inference import generate_text, load_inference_model
from lora_pipeline.modeling import apply_lora, initialize_model
from lora_pipeline.serving import (
    copy_ollama_model,
    create_ollama_model,
    generate_with_ollama,
    install_ollama,
    list_ollama_models,
    pull_ollama_model,
    push_ollama_model,
    run_ollama_model,
    start_ollama_server,
)
from lora_pipeline.training import build_trainer, generate_sample, train_model

PUSH_TO_HUB = False  # Set to True when you want to upload to Hugging Face.
RUN_OLLAMA_STEPS = False


def run_training(config: PipelineConfig) -> None:

    model, tokenizer = initialize_model(config)
    model = apply_lora(model)

    dataset = load_training_dataset(
        config.dataset_path,
        tokenizer,
        config.max_seq_length,
    )
    print(dataset["train"][10]["input_ids"][:20])

    trainer = build_trainer(model, tokenizer, dataset, config)
    print(tokenizer.decode(trainer.train_dataset[10]["input_ids"]))

    trainer_stats = train_model(trainer)
    print(trainer_stats)

    sample_prompt = dataset["train"][10]["prompt"]
    sample_output = generate_sample(model, tokenizer, sample_prompt)
    print(sample_output)

    if PUSH_TO_HUB:
        push_artifacts_to_hub(model, tokenizer, config)

    save_local_artifacts(model, tokenizer, config)

    if RUN_OLLAMA_STEPS:
        install_ollama()
        start_ollama_server()
        create_ollama_model(config.lora_model_dir.name)
        list_ollama_models()
        generate_with_ollama(
            config.lora_model_dir.name,
            "Write a short story about a brave knight.",
        )
        copy_ollama_model(config.lora_model_dir.name, config.hf_model_repo)
        if PUSH_TO_HUB:
            push_ollama_model(config.hf_model_repo)


def run_inference(
    config: PipelineConfig,
    prompt: str,
    use_ollama: bool,
    use_hf: bool,
) -> None:
    if use_ollama:
        install_ollama()
        start_ollama_server()
        pull_ollama_model(f"{config.hf_model_repo}:latest")
        list_ollama_models()
        run_ollama_model(f"{config.hf_model_repo}:latest", prompt)
        generate_with_ollama(f"{config.hf_model_repo}:latest", prompt)
        return

    model, tokenizer = load_inference_model(config, use_hf=use_hf)
    output = generate_text(model, tokenizer, prompt)
    print(output)


def parse_args():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train")

    infer_parser = subparsers.add_parser("infer")
    infer_parser.add_argument(
        "--prompt",
        default="Write a short story about a brave knight.",
    )
    infer_parser.add_argument(
        "--ollama",
        action="store_true",
        help="Run inference through Ollama instead of transformers.",
    )
    infer_parser.add_argument(
        "--hf",
        action="store_true",
        help="Load the model from Hugging Face instead of local artifacts.",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    config = PipelineConfig()

    if args.command == "train":
        run_training(config)
    elif args.command == "infer":
        run_inference(config, args.prompt, args.ollama, args.hf)


if __name__ == "__main__":
    main()
