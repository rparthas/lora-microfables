import torch
from transformers import DataCollatorForSeq2Seq, TextStreamer, Trainer, TrainingArguments

from lora_pipeline.config import PipelineConfig


def get_training_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_trainer(model, tokenizer, dataset, config: PipelineConfig) -> Trainer:
    trainer = Trainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=None,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            padding=True,
            return_tensors="pt",
        ),
        args=TrainingArguments(
            per_device_train_batch_size=config.per_device_train_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_steps=config.warmup_steps,
            num_train_epochs=config.num_train_epochs,
            learning_rate=config.learning_rate,
            logging_steps=config.logging_steps,
            optim="adamw_torch",
            weight_decay=config.weight_decay,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(config.output_dir),
            report_to="none",
            remove_unused_columns=False,
            save_strategy="epoch",
            bf16=False,
            fp16=False,
            use_cpu=get_training_device() == "cpu",
        ),
    )
    return trainer


def train_model(trainer: Trainer):
    return trainer.train()


def generate_sample(model, tokenizer, user_prompt: str):
    device = get_training_device()
    model = model.to(device)
    model.eval()
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
    ).removeprefix("<bos>")
    with torch.no_grad():
        token_ids = model.generate(
            **tokenizer(text, return_tensors="pt").to(device),
            max_new_tokens=125,
            temperature=1,
            top_p=0.95,
            top_k=64,
            streamer=TextStreamer(tokenizer, skip_prompt=True),
        )
    return tokenizer.decode(token_ids[0])
