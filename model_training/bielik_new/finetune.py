import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    logging,
    TrainerCallback,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import os
import sys
import argparse
from typing import Dict
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_common import COMPUTE_DTYPE, build_quantization_config, render_prompt, tokenize_example

BASE_MODEL = os.getenv(
    "FINETUNE_BASE_MODEL",
    "speakleash/Bielik-11B-v3.0-Instruct",
)

LORA_R = int(os.getenv("FINETUNE_LORA_R", "32"))
LORA_ALPHA = int(os.getenv("FINETUNE_LORA_ALPHA", "32"))
LORA_DROPOUT = float(os.getenv("FINETUNE_LORA_DROPOUT", "0.10"))

BATCH_SIZE = int(os.getenv("FINETUNE_BATCH_SIZE", "2"))
EVAL_BATCH_SIZE = int(os.getenv("FINETUNE_EVAL_BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("FINETUNE_GRADIENT_ACCUMULATION_STEPS", "16"))
LEARNING_RATE = float(os.getenv("FINETUNE_LEARNING_RATE", "2e-5"))
NUM_EPOCHS = int(os.getenv("FINETUNE_NUM_EPOCHS", "3"))
WARMUP_RATIO = float(os.getenv("FINETUNE_WARMUP_RATIO", "0.1"))

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

MAX_SEQ_LENGTH = int(os.getenv("FINETUNE_MAX_SEQ_LENGTH", "800"))
SEED = 42

MAX_GRAD_NORM = float(os.getenv("FINETUNE_MAX_GRAD_NORM", "0.5"))
EARLY_STOPPING_THRESHOLD = float(os.getenv("FINETUNE_EARLY_STOPPING_THRESHOLD", "0.0001"))

DOMAIN_TRAINING_DEFAULTS = {
    "rynek": {"eval_steps": 30, "weight_decay": 0.1},
    "uokik": {"eval_steps": 15, "weight_decay": 0.05},
    "opieka_v2": {"eval_steps": 30, "weight_decay": 0.05},
}

logging.set_verbosity_warning()

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

def format_instruction(example: dict, tokenizer) -> dict:
    messages = example["messages"]
    system_content = ""
    user_content = ""
    response = ""

    for msg in messages:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "system":
            system_content = content
        elif role == "user":
            user_content = content
        elif role == "assistant":
            response = content
            break

    return {"prompt": render_prompt(tokenizer, system_content, user_content), "response": response}

def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def load_model():
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=build_quantization_config(),
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=COMPUTE_DTYPE,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    return model

class LossMonitorCallback(TrainerCallback):
    def __init__(self):
        self.best_valid_loss = float("inf")
        self.logged_metrics = []

    def on_log(self, args, state, control, logs: Dict[str, float], **kwargs):
        current_log = {
            'step': state.global_step,
            'loss': logs.get('loss'),
            'eval_loss': logs.get('eval_loss')
        }
        self.logged_metrics.append(current_log)

        if 'loss' in logs:
            print(f"\nStep {state.global_step} - Training loss: {logs['loss']:.4f}")
        if 'eval_loss' in logs:
            val_loss = logs['eval_loss']
            print(f"Step {state.global_step} - Validation loss: {val_loss:.4f}")
            if val_loss < self.best_valid_loss:
                self.best_valid_loss = val_loss
                print(f"New best validation loss: {val_loss:.4f}")

def save_training_results(metrics, config, model_name, loss_monitor: LossMonitorCallback, trainer_state, trainable_params, all_params):
    system_prompt_used = ""
    try:
        with open(config["dataset_path"], "r", encoding="utf-8") as f:
            first_line = f.readline()
            if first_line:
                import json
                first_sample = json.loads(first_line)
                for msg in first_sample.get('messages', []):
                    if msg.get('role') == 'system':
                        system_prompt_used = msg.get('content', '')
                        break
    except Exception as e:
        system_prompt_used = f"Read error: {e}"

    os.makedirs(config["results_dir"], exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    domain = config["domain"]
    results_file = os.path.join(config["results_dir"], f"training_results_{domain}_{model_name.replace('/', '_')}_{timestamp}.txt")

    total_steps = trainer_state.max_steps
    interval_losses = []

    last_train_loss = None
    last_eval_loss = None

    percentage_targets = [i * 10 for i in range(1, 11)]
    current_percentage_index = 0

    history_by_step = {}
    log_history = trainer_state.log_history if trainer_state and getattr(trainer_state, "log_history", None) else loss_monitor.logged_metrics
    for entry in log_history:
        step = entry.get('step')
        if step is None:
            continue
        if step not in history_by_step:
            history_by_step[step] = {'step': step, 'loss': None, 'eval_loss': None}
        if 'loss' in entry:
            history_by_step[step]['loss'] = entry['loss']
        if 'eval_loss' in entry:
            history_by_step[step]['eval_loss'] = entry['eval_loss']

    sorted_steps = sorted(history_by_step.keys())
    logged_metrics = [history_by_step[step] for step in sorted_steps]

    for log_entry in logged_metrics:
        step = log_entry['step']

        if log_entry['loss'] is not None:
            last_train_loss = log_entry['loss']
        if log_entry['eval_loss'] is not None:
            last_eval_loss = log_entry['eval_loss']

        current_percentage = (step / total_steps) * 100 if total_steps > 0 else 0

        while current_percentage_index < len(percentage_targets) and \
              current_percentage >= percentage_targets[current_percentage_index]:

            interval_losses.append({
                'percentage': percentage_targets[current_percentage_index],
                'step': step,
                'train_loss': last_train_loss,
                'eval_loss': last_eval_loss
            })
            current_percentage_index += 1

    results_content = f"""Training results for {model_name} (Domain: {domain})
Date and time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Training metrics:
----------------
Final training loss: {metrics['train_loss']:.4f}
Training duration: {metrics['train_runtime']:.2f} seconds
Samples per second: {metrics['train_samples_per_second']:.2f}

Losses at intervals:
--------------------
"""
    if interval_losses:
        for entry in interval_losses:
            train_loss_str = f"{entry['train_loss']:.4f}" if entry['train_loss'] is not None else "N/A"
            eval_loss_str = f"{entry['eval_loss']:.4f}" if entry['eval_loss'] is not None else "N/A"
            results_content += f"{entry['percentage']}% (Step {entry['step']}): Training loss = {train_loss_str}, Validation loss = {eval_loss_str}\n"
    else:
        results_content += "No interval loss data.\n"

    results_content += f"""
LoRA model parameters:
--------------------------
Trainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.2f}% of all)
All parameters: {all_params:,}

Model configuration:
--------------------
Model: {BASE_MODEL}
LoRA rank (r): {LORA_R}
LoRA alpha: {LORA_ALPHA}
LoRA dropout: {LORA_DROPOUT}
Target modules: {', '.join(LORA_TARGET_MODULES)}
Dataset: {config["dataset_path"]}

System prompt from the dataset:
-------------------------
{system_prompt_used}
"""
    results_content += f"""
Training configuration:
---------------------
Batch size (training): {BATCH_SIZE}
Batch size (evaluation): {EVAL_BATCH_SIZE}
Learning rate: {LEARNING_RATE}
Number of epochs: {NUM_EPOCHS}
Gradient accumulation steps: {GRADIENT_ACCUMULATION_STEPS}
Warmup ratio: {WARMUP_RATIO}
Weight decay: {config["weight_decay"]}
Maximum sequence length: {MAX_SEQ_LENGTH}

Output directory: {config["output_dir"]}
"""

    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(results_content)

    print(f"\nTraining results saved to: {results_file}")
    return results_file

import ctypes

def prevent_windows_sleep():
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception as e:
        print(f"\n[Windows API] Failed to block system sleep: {e}")

def restore_windows_sleep():
    try:
        ES_CONTINUOUS = 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception as e:
        print(f"\n[Windows API] Failed to restore system sleep: {e}")

def train(config: dict, dry_run: bool = False):
    if not dry_run:
        prevent_windows_sleep()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"\nLoading dataset: {config['dataset_path']}")
    dataset = load_dataset('json', data_files={'train': config["dataset_path"], 'val': config["val_path"]}, download_mode="force_redownload")
    tokenizer = load_tokenizer()
    dataset = dataset.map(format_instruction, fn_kwargs={"tokenizer": tokenizer}, remove_columns=dataset["train"].column_names)

    if dry_run:
        print("\n=== DRY-RUN MODE: preview of 3 formatted samples ===")
        raw_sample = dataset['train'].select(range(min(3, len(dataset['train']))))
        for i, item in enumerate(raw_sample):
            print(f"\n--- SAMPLE {i+1} ---")
            print("PROMPT:")
            print(item['prompt'])
            print("\nRESPONSE:")
            print(item['response'][:300] + "..." if len(item['response']) > 300 else item['response'])
        print("\n=== END OF DRY-RUN. After checking, run without the --dry-run flag ===")
        return

    model = load_model()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")
    print(f"All parameters:       {all_params:,}")

    tokenized_datasets = dataset.map(
        lambda example: tokenize_example(tokenizer, example["prompt"], example["response"], MAX_SEQ_LENGTH),
        remove_columns=['prompt', 'response']
    )

    train_count = len(tokenized_datasets['train'])
    val_count = len(tokenized_datasets['val'])
    print(f"\nTraining set: {train_count} samples | Validation set: {val_count} samples")

    loss_monitor = LossMonitorCallback()

    bf16_active = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=config["eval_steps"],
        save_strategy="steps",
        save_steps=config["eval_steps"],
        save_total_limit=3,
        save_only_model=False,
        weight_decay=config["weight_decay"],
        report_to="tensorboard",
        bf16=bf16_active,
        fp16=not bf16_active,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=os.getenv("FINETUNE_OPTIM", "adamw_torch"),
        lr_scheduler_type="cosine",
        seed=SEED,
        max_grad_norm=MAX_GRAD_NORM,
        dataloader_num_workers=0,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    from transformers import DataCollatorForSeq2Seq
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["val"],
        data_collator=data_collator,
        callbacks=[
            loss_monitor,
            EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            ),
        ],
    )

    print("\n--- Training started ---\n")

    resume_from_checkpoint = None
    output_dir = config["output_dir"]
    if os.path.exists(output_dir):
        checkpoints = [
            os.path.join(output_dir, d)
            for d in os.listdir(output_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
        ]
        valid_checkpoints = []
        for cp in checkpoints:
            state_file = os.path.join(cp, "trainer_state.json")
            if os.path.exists(state_file):
                valid_checkpoints.append(cp)
            else:
                print(f"[Trainer] Ignoring incomplete checkpoint: {cp} (no trainer_state.json)")

        if valid_checkpoints:
            valid_checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
            latest_checkpoint = valid_checkpoints[-1]
            resume_from_checkpoint = latest_checkpoint
            print(f"[Trainer] Complete checkpoints found. Resuming training from: {latest_checkpoint}\n")
        else:
            print("[Trainer] No complete checkpoints. Starting training from scratch (step 0).\n")

    try:
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        print("\n--- Training finished ---\n")
        print(f"Best validation loss: {loss_monitor.best_valid_loss:.4f}")

        trainer.save_model(config["output_dir"])
        trainer.save_state()
        tokenizer.save_pretrained(config["output_dir"])
        print(f"Model and tokenizer saved to: {config['output_dir']}")

        model_name = BASE_MODEL.split('/')[-1]
        save_training_results(train_result.metrics, config, model_name, loss_monitor, trainer.state, trainable_params, all_params)
    finally:
        if not dry_run:
            restore_windows_sleep()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning Bielik QLoRA - universal script for all domains")
    parser.add_argument("--domain", type=str, choices=["rynek", "uokik", "opieka_v2"], required=True, help="Domain to train the model for: [rynek|uokik|opieka_v2]")
    parser.add_argument("--dry-run", action="store_true", help="Check the data format without running training")
    args = parser.parse_args()

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    splits_dir = os.path.join(PROJECT_ROOT, "Dastaset_pipeline", "4.dataset", "output", "splits")

    domain_defaults = DOMAIN_TRAINING_DEFAULTS[args.domain]
    config = {
        "domain": args.domain,
        "dataset_path": os.path.join(splits_dir, "train", f"dataset_{args.domain}_with_ctx.jsonl"),
        "val_path": os.path.join(splits_dir, "val", f"dataset_{args.domain}_with_ctx.jsonl"),
        "output_dir": os.getenv("FINETUNE_OUTPUT_DIR", os.path.join(SCRIPT_DIR, f"model_{args.domain}_v5")),
        "results_dir": os.getenv("FINETUNE_RESULTS_DIR", os.path.join(SCRIPT_DIR, "training_results")),
        "eval_steps": int(os.getenv("FINETUNE_EVAL_STEPS", str(domain_defaults["eval_steps"]))),
        "weight_decay": float(os.getenv("FINETUNE_WEIGHT_DECAY", str(domain_defaults["weight_decay"]))),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device in use: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    train(config, dry_run=args.dry_run)
