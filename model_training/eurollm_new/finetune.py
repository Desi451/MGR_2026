import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    logging,
    TrainerCallback,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import os
import argparse
from typing import Dict
from datetime import datetime

# --- KONFIGURACJA ---
BASE_MODEL = os.getenv(
    "FINETUNE_BASE_MODEL",
    "utter-project/EuroLLM-9B-Instruct",
)

# System prompts dla poszczególnych domen
SYSTEM_PROMPTS = {
    "uokik": "Jesteś asystentem specjalizującym się w obsłudze platformy informacyjnej Urzędu Ochrony Konkurencji i Konsumentów (UOKiK). "
             "Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi na pytania dotyczące wymagań funkcjonalnych systemu, "
             "treści serwisu oraz informacji z zakresu ochrony konsumentów i konkurencji.",
             
    "rynek": "Jesteś wybitnym ekspertem od inżynierii wymagań i analizy systemowej. "
             "Odpowiadaj zwięźle, precyzyjnie i ściśle na podstawie dostarczonego kontekstu. "
             "Nie używaj żadnych zwrotów wprowadzających (takich jak 'Na podstawie tekstu...', 'Zgodnie z wymaganiami...'). "
             "Jeżeli w kontekście brakuje informacji niezbędnych do udzielenia odpowiedzi, "
             "odpowiedz dokładnie: 'Dostarczone wymagania funkcjonalne nie precyzują tych informacji.'",
             
    "opieka": "Jesteś asystentem administracyjnym specjalizującym się w obsłudze systemu Opieka "
              "Urzędu Miasta Krakowa. Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi "
              "na pytania dotyczące procedur administracyjnych, obsługi spraw i wymagań funkcjonalnych systemu."
}
USE_SYSTEM_PROMPT = os.getenv("FINETUNE_USE_SYSTEM_PROMPT", "True").lower() == "true"
CURRENT_SYSTEM_PROMPT = ""

# Parametry LoRA - zoptymalizowane pod kątem optymalnej zbieżności i redukcji niedouczenia (underfitting)
LORA_R = int(os.getenv("FINETUNE_LORA_R", "32"))
LORA_ALPHA = int(os.getenv("FINETUNE_LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.getenv("FINETUNE_LORA_DROPOUT", "0.08"))

# Parametry treningu — zoptymalizowane pod stabilność GPU (unika freeze, optymalny krok uczenia)
BATCH_SIZE = int(os.getenv("FINETUNE_BATCH_SIZE", "2"))
EVAL_BATCH_SIZE = int(os.getenv("FINETUNE_EVAL_BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("FINETUNE_GRADIENT_ACCUMULATION_STEPS", "16"))
LEARNING_RATE = float(os.getenv("FINETUNE_LEARNING_RATE", "4.5e-5"))
NUM_EPOCHS = int(os.getenv("FINETUNE_NUM_EPOCHS", "3"))
WARMUP_RATIO = float(os.getenv("FINETUNE_WARMUP_RATIO", "0.1"))

# Konfiguracja LoRA — EuroLLM-9B
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Konfiguracja treningu - zmniejszona długość sekwencji (800) dla przyspieszenia treningu i oszczędności VRAM
MAX_SEQ_LENGTH = int(os.getenv("FINETUNE_MAX_SEQ_LENGTH", "800"))
WEIGHT_DECAY = 0.08
SEED = 42

# bf16 natywny na Blackwell (RTX 50xx) — stabilniejszy od fp16, ten sam VRAM
USE_BF16 = os.getenv("FINETUNE_USE_BF16", "True").lower() == "true"
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
# max_grad_norm 1.0 (luźniej niż 0.5 — bf16 zdejmuje powód ciasnego clipu)
MAX_GRAD_NORM = float(os.getenv("FINETUNE_MAX_GRAD_NORM", "1.0"))
# Gęstsza ewaluacja: na małych domenach (np. uokik ~117 kroków) 50 dawało tylko 2 punkty.
# Dla dużych domen (opieka) można podnieść: FINETUNE_EVAL_STEPS=50
EVAL_STEPS = int(os.getenv("FINETUNE_EVAL_STEPS", "15"))
EARLY_STOPPING_THRESHOLD = float(os.getenv("FINETUNE_EARLY_STOPPING_THRESHOLD", "0.001"))

logging.set_verbosity_info()

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

def format_instruction(example: dict) -> dict:
    """ChatML — zgodnie z EuroLLM (HF), odczytuje/nadpisuje ROLE SYSTEM z nowego datasetu."""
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

    prompt = ""
    if system_content or USE_SYSTEM_PROMPT:
        sys_to_use = CURRENT_SYSTEM_PROMPT if USE_SYSTEM_PROMPT else system_content
        if sys_to_use:
            prompt += f"<|im_start|>system\n{sys_to_use}<|im_end|>\n"
    
    prompt += f"<|im_start|>user\n{user_content}<|im_end|>\n"
    prompt += f"<|im_start|>assistant\n"

    return {"prompt": prompt, "response": response}

def load_model_and_tokenizer():
    """Wczytuje model i tokenizer z konfiguracją QLoRA"""
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=COMPUTE_DTYPE,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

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

    return model, tokenizer

class LossMonitorCallback(TrainerCallback):
    """Callback do monitorowania i logowania straty podczas treningu."""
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
            print(f"\nKrok {state.global_step} - Strata treningowa: {logs['loss']:.4f}")
        if 'eval_loss' in logs:
            val_loss = logs['eval_loss']
            print(f"Krok {state.global_step} - Strata walidacyjna: {val_loss:.4f}")
            if val_loss < self.best_valid_loss:
                self.best_valid_loss = val_loss
                print(f"Nowa najlepsza strata walidacyjna: {val_loss:.4f}")

def save_training_results(metrics, config, model_name, loss_monitor: LossMonitorCallback, trainer_state, trainable_params, all_params):
    """Zapisuje podsumowanie i wyniki treningu do pliku tekstowego."""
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

    # Rekonstrukcja logged_metrics z trainer_state.log_history (obsługa wznawiania treningu)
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

    results_content = f"""Wyniki treningu dla {model_name} (Domena: {domain})
Data i czas: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Metryki treningu:
----------------
Końcowa strata treningowa: {metrics['train_loss']:.4f}
Czas trwania treningu: {metrics['train_runtime']:.2f} sekund
Próbki na sekundę: {metrics['train_samples_per_second']:.2f}

Straty w interwałach:
--------------------
"""
    if interval_losses:
        for entry in interval_losses:
            train_loss_str = f"{entry['train_loss']:.4f}" if entry['train_loss'] is not None else "N/A"
            eval_loss_str = f"{entry['eval_loss']:.4f}" if entry['eval_loss'] is not None else "N/A"
            results_content += f"{entry['percentage']}% (Krok {entry['step']}): Strata treningowa = {train_loss_str}, Strata walidacyjna = {eval_loss_str}\n"
    else:
        results_content += "Brak danych o stratach w interwałach.\n"

    results_content += f"""
Parametry modelu LoRA:
--------------------------
Trainowalnych parametrów: {trainable_params:,} ({100 * trainable_params / all_params:.2f}% wszystkich)
Wszystkich parametrów: {all_params:,}

Konfiguracja modelu:
--------------------
Model: {BASE_MODEL}
Ranga LoRA (r): {LORA_R}
Alpha LoRA: {LORA_ALPHA}
Dropout LoRA: {LORA_DROPOUT}
Moduły docelowe: {', '.join(LORA_TARGET_MODULES)}
Zbiór danych: {config["dataset_path"]}

System Prompt:
--------------
Używanie system prompt: {"TAK" if USE_SYSTEM_PROMPT else "NIE"}
"""
    if USE_SYSTEM_PROMPT:
        results_content += f"System prompt: {CURRENT_SYSTEM_PROMPT}\n"

    results_content += f"""
Konfiguracja treningu:
---------------------
Rozmiar batcha (trening): {BATCH_SIZE}
Rozmiar batcha (ewaluacja): {EVAL_BATCH_SIZE}
Współczynnik uczenia: {LEARNING_RATE}
Liczba epok: {NUM_EPOCHS}
Kroki akumulacji gradientu: {GRADIENT_ACCUMULATION_STEPS}
Stosunek rozgrzewki (warmup ratio): {WARMUP_RATIO}
Zanikanie wagi (weight decay): {WEIGHT_DECAY}
Maksymalna długość sekwencji: {MAX_SEQ_LENGTH}

Katalog wyjściowy: {config["output_dir"]}
"""

    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(results_content)

    print(f"\nWyniki treningu zapisano w: {results_file}")
    return results_file

# Unikanie uśpienia systemu Windows podczas treningu
import ctypes

def prevent_windows_sleep():
    """Zapobiega przejściu systemu Windows w tryb uśpienia podczas działania skryptu."""
    try:
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("\n[Windows API] Zapobieganie uśpieniu systemu zostało włączone.")
    except Exception as e:
        print(f"\n[Windows API] Nie udało się zablokować uśpienia systemu: {e}")

def restore_windows_sleep():
    """Przywraca standardowe ustawienia uśpienia systemu Windows."""
    try:
        ES_CONTINUOUS = 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        print("\n[Windows API] Przywrócono standardowe ustawienia uśpienia systemu.")
    except Exception as e:
        print(f"\n[Windows API] Nie udało się przywrócić uśpienia systemu: {e}")

def train(config: dict, dry_run: bool = False):
    """Główna funkcja uruchamiająca proces treningu."""
    if not dry_run:
        prevent_windows_sleep()

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model, tokenizer = load_model_and_tokenizer()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    print(f"\nTrainowalnych parametrów: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")
    print(f"Wszystkich parametrów:     {all_params:,}")

    def preprocess_function(examples):
        """Buduje input_ids/attention_mask/labels z maską na prefiksie (system+user)."""
        input_ids_list = []
        attention_mask_list = []
        labels_list = []

        for i in range(len(examples["prompt"])):
            prompt_text = examples["prompt"][i]
            response_text = examples["response"][i] + tokenizer.eos_token

            full_text = prompt_text + response_text
            tokenized = tokenizer(
                full_text,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                padding=False,
                return_offsets_mapping=True,
            )

            input_ids = tokenized["input_ids"]
            attention_mask = tokenized["attention_mask"]
            offsets = tokenized.get("offset_mapping", None)

            sequence_start = 0
            if offsets:
                for idx, (start, end) in enumerate(offsets):
                    if start is not None and end is not None:
                        sequence_start = idx
                        break

            prompt_end_pos = len(prompt_text)
            prefix_len = len(input_ids)

            if offsets:
                for idx in range(sequence_start, len(offsets)):
                    start, end = offsets[idx]
                    if start is not None and end is not None and start >= prompt_end_pos:
                        prefix_len = idx
                        break
            else:
                prompt_tokenized = tokenizer(prompt_text, add_special_tokens=False, truncation=False)
                prompt_ids = prompt_tokenized["input_ids"]

                pad_token_id = tokenizer.pad_token_id
                sequence_start = 0
                for idx, tok_id in enumerate(input_ids):
                    if tok_id != pad_token_id:
                        sequence_start = idx
                        break

                found = False
                for start_idx in range(sequence_start, len(input_ids) - len(prompt_ids) + 1):
                    if input_ids[start_idx:start_idx + len(prompt_ids)] == prompt_ids:
                        prefix_len = start_idx + len(prompt_ids)
                        found = True
                        break

                if not found:
                    response_tokenized = tokenizer(response_text, add_special_tokens=False, truncation=False)
                    response_len = len(response_tokenized["input_ids"])
                    sequence_end = len(input_ids)
                    for idx in range(len(input_ids) - 1, -1, -1):
                        if input_ids[idx] != pad_token_id:
                            sequence_end = idx + 1
                            break
                    prefix_len = max(sequence_start, sequence_end - response_len - 1)

            labels = []
            for idx, tok_id in enumerate(input_ids):
                if idx < prefix_len or attention_mask[idx] == 0:
                    labels.append(-100)
                else:
                    labels.append(tok_id)

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)
            labels_list.append(labels)

        return {
            "input_ids": input_ids_list,
            "attention_mask": attention_mask_list,
            "labels": labels_list,
        }

    print(f"\nŁadowanie datasetu: {config['dataset_path']}")
    dataset = load_dataset('json', data_files={'train': config["dataset_path"]}, download_mode="force_redownload")
    dataset = dataset.map(format_instruction, remove_columns=["messages"])

    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=['prompt', 'response']
    )

    split_dataset = tokenized_datasets['train'].train_test_split(test_size=0.1, seed=SEED)
    train_count = len(split_dataset['train'])
    val_count = len(split_dataset['test'])
    print(f"\nZbiór treningowy: {train_count} próbek | Walidacyjny: {val_count} próbek")

    if dry_run:
        print("\n=== TRYB DRY-RUN: podgląd 3 sformatowanych próbek ===")
        raw_sample = dataset['train'].select(range(min(3, len(dataset['train']))))
        for i, item in enumerate(raw_sample):
            print(f"\n--- PRÓBKA {i+1} ---")
            print("PROMPT:")
            print(item['prompt'])
            print("\nRESPONSE:")
            print(item['response'][:300] + "..." if len(item['response']) > 300 else item['response'])
        print("\n=== KONIEC DRY-RUN. Po weryfikacji uruchom bez flagi --dry-run ===")
        return

    loss_monitor = LossMonitorCallback()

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
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=3,
        weight_decay=WEIGHT_DECAY,
        report_to="tensorboard",
        fp16=not USE_BF16,
        bf16=USE_BF16,
        tf32=True,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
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
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"],
        data_collator=data_collator,
        callbacks=[
            loss_monitor,
            EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=EARLY_STOPPING_THRESHOLD,
            ),
        ],
    )

    print("\n--- Rozpoczęcie treningu ---\n")
    
    # Automatyczne wznawianie z checkpointu, jeśli istnieje w output_dir i jest kompletny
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
                print(f"[Trainer] Ignorowanie niekompletnego checkpointu: {cp} (brak trainer_state.json)")
                
        if valid_checkpoints:
            valid_checkpoints.sort(key=lambda x: int(x.split("-")[-1]))
            latest_checkpoint = valid_checkpoints[-1]
            resume_from_checkpoint = latest_checkpoint
            print(f"[Trainer] Znaleziono kompletne punkty kontrolne. Wznawianie treningu z: {latest_checkpoint}\n")
        else:
            print("[Trainer] Brak kompletnych punktów kontrolnych (lub są niekompletne). Rozpoczynanie treningu od zera (krok 0).\n")

    try:
        train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        print("\n--- Trening zakończony ---\n")
        print(f"Najlepsza strata walidacyjna: {loss_monitor.best_valid_loss:.4f}")

        trainer.save_model(config["output_dir"])
        tokenizer.save_pretrained(config["output_dir"])
        print(f"Model zapisany w katalogu: {config['output_dir']}")

        model_name = BASE_MODEL.split('/')[-1]
        save_training_results(train_result.metrics, config, model_name, loss_monitor, trainer.state, trainable_params, all_params)
    finally:
        if not dry_run:
            restore_windows_sleep()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning EuroLLM QLoRA - Uniwersalny skrypt dla nowych datasetów")
    parser.add_argument("--domain", type=str, choices=["opieka", "rynek", "uokik"], required=True, help="Domena dla której trenujemy model: [opieka|rynek|uokik]")
    parser.add_argument("--dry-run", action="store_true", help="Weryfikacja formatu danych bez uruchamiania treningu")
    args = parser.parse_args()

    # Dynamiczne ustawienie system promptu dla wybranej domeny
    CURRENT_SYSTEM_PROMPT = os.getenv("FINETUNE_SYSTEM_PROMPT", SYSTEM_PROMPTS[args.domain])

    if USE_SYSTEM_PROMPT:
        if not CURRENT_SYSTEM_PROMPT or not CURRENT_SYSTEM_PROMPT.strip():
            raise ValueError("USE_SYSTEM_PROMPT=True ale CURRENT_SYSTEM_PROMPT jest pusty! Ustaw SYSTEM_PROMPTS w konfiguracji.")

    # Dynamiczne ścieżki względne dla zachowania reprodukowalności (D1)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
    
    config = {
        "domain": args.domain,
        "dataset_path": os.path.join(PROJECT_ROOT, "x_Dastaset_pipeline", "4.dataset", "output", "jsonl_with_context", f"dataset_{args.domain}_with_ctx.jsonl"),
        "output_dir": os.path.join(SCRIPT_DIR, f"model_{args.domain}_v6"),
        "results_dir": os.path.join(SCRIPT_DIR, "training_results")
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Pamięć CUDA: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    train(config, dry_run=args.dry_run)
