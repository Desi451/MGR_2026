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
BASE_MODEL = "speakleash/Bielik-11B-v3.0-Instruct"

# Ścieżki projektu RYNEK
DATASET_PATH = os.getenv(
    "FINETUNE_DATASET_PATH",
    "d:/MGR_2026/requirement_pipeline/datasets/jsonl_with_context/dataset_rynek_with_req.jsonl"
)
OUTPUT_DIR = os.getenv(
    "FINETUNE_OUTPUT_DIR",
    "d:/MGR_2026/model_training/bielik/model_rynek_v1"
)
RESULTS_DIR = os.getenv(
    "FINETUNE_RESULTS_DIR",
    "d:/MGR_2026/model_training/bielik/training_results"
)

# System prompt dopasowany do kontekstu aplikacji RYNEK
SYSTEM_PROMPT = os.getenv(
    "FINETUNE_SYSTEM_PROMPT",
    "Jesteś asystentem administracyjnym specjalizującym się w obsłudze Aplikacji RYNEK "
    "Urzędu Miasta Krakowa. Twoim zadaniem jest udzielanie precyzyjnych, rzeczowych odpowiedzi "
    "na pytania dotyczące procedur administracyjnych, obsługi spraw i wymagań funkcjonalnych systemu."
)
USE_SYSTEM_PROMPT = os.getenv("FINETUNE_USE_SYSTEM_PROMPT", "True").lower() == "true"

# Parametry LoRA — bezpieczna konfiguracja (Run #4: jedyny run bez garbled text)
LORA_R = int(os.getenv("FINETUNE_LORA_R", "8"))                      # r=8: Bielik-11B (Qwen2) nie toleruje r=16 — degeneracja tekstu
LORA_ALPHA = int(os.getenv("FINETUNE_LORA_ALPHA", "16"))             # alpha/r = 2
LORA_DROPOUT = float(os.getenv("FINETUNE_LORA_DROPOUT", "0.1"))

# Parametry treningu — konserwatywne, sprawdzone dla stabilności Bielika-11B
BATCH_SIZE = int(os.getenv("FINETUNE_BATCH_SIZE", "2"))              # bez zmian: 11B potrzebuje więcej VRAM
EVAL_BATCH_SIZE = int(os.getenv("FINETUNE_EVAL_BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("FINETUNE_GRADIENT_ACCUMULATION_STEPS", "16"))  # efektywny batch = 32 (2*16)
LEARNING_RATE = float(os.getenv("FINETUNE_LEARNING_RATE", "2e-5"))   # 2e-5: jedyne LR przy którym Bielik nie generuje garbled text
NUM_EPOCHS = int(os.getenv("FINETUNE_NUM_EPOCHS", "2"))              # 2 epoki — bezpieczne, unikamy overfittingu
WARMUP_STEPS = int(os.getenv("FINETUNE_WARMUP_STEPS", "30"))         # 30 kroków warmup dla łagodnego startu

# Walidacja konfiguracji
if USE_SYSTEM_PROMPT:
    try:
        if not SYSTEM_PROMPT or not SYSTEM_PROMPT.strip():
            raise ValueError("USE_SYSTEM_PROMPT=True ale SYSTEM_PROMPT jest pusty! Ustaw SYSTEM_PROMPT w konfiguracji.")
    except NameError:
        raise ValueError("USE_SYSTEM_PROMPT=True ale SYSTEM_PROMPT nie jest zdefiniowany! Ustaw SYSTEM_PROMPT w konfiguracji.")

# Konfiguracja LoRA (dla architektury Llama — Bielik-11B-v3.0-Instruct)
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]

# Konfiguracja treningu
MAX_SEQ_LENGTH = 512   # maks. tokeny w zbiorze = 448, 512 daje margines
WEIGHT_DECAY = 0.05
SEED = 42

logging.set_verbosity_info()

# Preferencje wydajności dla GPU RTX (TF32)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

def format_instruction(example: dict) -> dict:
    """
    Konwertuje listę wiadomości na parę prompt/response w formacie ChatML
    wymaganym przez Bielik-11B-v3.0-Instruct (architektura Llama, format ChatML).
    Format: <|im_start|>system\n...\n<|im_end|>\n<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n
    """
    messages = example["messages"]
    user_content = ""
    response = ""

    for msg in messages:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "user":
            user_content = content
        elif role == "assistant":
            response = content
            break

    # Budowanie promptu ChatML
    if USE_SYSTEM_PROMPT:
        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    else:
        prompt = (
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    return {"prompt": prompt, "response": response}

def load_model_and_tokenizer():
    """Wczytuje model i tokenizer z konfiguracją QLoRA"""
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        pretraining_tp=1,
    )
    model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    # Bielik-11B-v3.0-Instruct ma natywny pad_token=</s> (id=2), osobny od eos_token=<|im_end|> (id=4).
    # NIE nadpisuj pad_token — używamy natywnego ustawienia z tokenizer_config.json.
    # Dzięki temu padding nie koliduje z tokenem końca tury.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # fallback, jeśli brak natywnego
    tokenizer.padding_side = "right"  # Ważne dla uniknięcia problemów z paddingiem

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

def save_training_results(metrics, output_dir, model_name, loss_monitor: LossMonitorCallback, trainer_state, trainable_params, all_params):
    """Zapisuje podsumowanie i wyniki treningu do pliku tekstowego."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(RESULTS_DIR, f"training_results_{model_name.replace('/', '_')}_{timestamp}.txt")
    
    total_steps = trainer_state.max_steps
    interval_losses = []
    
    last_train_loss = None
    last_eval_loss = None
    
    percentage_targets = [i * 10 for i in range(1, 11)]
    current_percentage_index = 0

    for log_entry in loss_monitor.logged_metrics:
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
            
    results_content = f"""Wyniki treningu dla {model_name}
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
Par ampamity modelu LoRA:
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
Zbiór danych: {DATASET_PATH}

System Prompt:
--------------
Używanie system prompt: {"TAK" if USE_SYSTEM_PROMPT else "NIE"}
"""
    if USE_SYSTEM_PROMPT:
        results_content += f"System prompt: {SYSTEM_PROMPT}\n"
    
    results_content += f"""
Konfiguracja treningu:
---------------------
Rozmiar batcha (trening): {BATCH_SIZE}
Rozmiar batcha (ewaluacja): {EVAL_BATCH_SIZE}
Współczynnik uczenia: {LEARNING_RATE}
Liczba epok: {NUM_EPOCHS}
Kroki akumulacji gradientu: {GRADIENT_ACCUMULATION_STEPS}
Kroki rozgrzewki (warmup): {WARMUP_STEPS}
Zanikanie wagi (weight decay): {WEIGHT_DECAY}
Maksymalna długość sekwencji: {MAX_SEQ_LENGTH}

Katalog wyjściowy: {output_dir}
"""
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write(results_content)
    
    print(f"\nWyniki treningu zapisano w: {results_file}")
    return results_file

def train(dry_run: bool = False):
    """Główna funkcja uruchamiająca proces treningu."""
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    model, tokenizer = load_model_and_tokenizer()
    
    # Wypisujemy trainowalne parametry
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

            # Tokenizuj pełny ciąg (prompt + response)
            full_text = prompt_text + response_text
            tokenized = tokenizer(
                full_text,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                padding="max_length",
                return_offsets_mapping=True,
            )
            
            input_ids = tokenized["input_ids"]
            attention_mask = tokenized["attention_mask"]
            offsets = tokenized.get("offset_mapping", None)
            
            # Znajdź gdzie zaczyna się rzeczywista sekwencja (pomijając padding na początku)
            sequence_start = 0
            if offsets:
                for idx, (start, end) in enumerate(offsets):
                    if start is not None and end is not None:
                        sequence_start = idx
                        break
            
            # Znajdź gdzie kończy się prompt w oryginalnym tekście
            prompt_end_pos = len(prompt_text)
            prefix_len = len(input_ids)  # Domyślnie maskuj wszystko (błąd bezpieczeństwa)
            
            if offsets:
                # Znajdź pierwszy token po sekwencji start, który zaczyna się po końcu promptu
                for idx in range(sequence_start, len(offsets)):
                    start, end = offsets[idx]
                    if start is not None and end is not None and start >= prompt_end_pos:
                        prefix_len = idx
                        break
            else:
                # Fallback: użyj tokenizacji promptu i znajdź ją w pełnej sekwencji
                prompt_tokenized = tokenizer(prompt_text, add_special_tokens=False, truncation=False)
                prompt_ids = prompt_tokenized["input_ids"]
                
                # Znajdź gdzie zaczyna się rzeczywista sekwencja (pomijając padding)
                pad_token_id = tokenizer.pad_token_id
                sequence_start = 0
                for idx, tok_id in enumerate(input_ids):
                    if tok_id != pad_token_id:
                        sequence_start = idx
                        break
                
                # Szukaj prompt_ids w input_ids zaczynając od sequence_start
                found = False
                for start_idx in range(sequence_start, len(input_ids) - len(prompt_ids) + 1):
                    if input_ids[start_idx:start_idx + len(prompt_ids)] == prompt_ids:
                        prefix_len = start_idx + len(prompt_ids)
                        found = True
                        break
                
                if not found:
                    # Ostatnia deska ratunku: użyj długości response jako wskazówki
                    response_tokenized = tokenizer(response_text, add_special_tokens=False, truncation=False)
                    response_len = len(response_tokenized["input_ids"])
                    # Znajdź gdzie kończy się rzeczywista sekwencja (pomijając padding na końcu)
                    sequence_end = len(input_ids)
                    for idx in range(len(input_ids) - 1, -1, -1):
                        if input_ids[idx] != pad_token_id:
                            sequence_end = idx + 1
                            break
                    # Zakładamy że response jest na końcu rzeczywistej sekwencji
                    prefix_len = max(sequence_start, sequence_end - response_len - 1)
            
            # Maskuj etykiety: -100 dla promptu i paddingu, normalne dla response
            # Używamy attention_mask do identyfikacji paddingu (pad_token=</s>, id=2)
            # zamiast porównania tok_id == pad_token_id, które jest mniej niezawodne.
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

    dataset = load_dataset('json', data_files={'train': DATASET_PATH}, download_mode="force_redownload")
    # Zastosowanie formatowania ChatML (Bielik / Llama + ChatML)
    dataset = dataset.map(format_instruction, remove_columns=["messages"])
    
    # Tokenizacja danych (z przygotowaniem labels z maskowaniem)
    tokenized_datasets = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=['prompt', 'response']
    )
    
    split_dataset = tokenized_datasets['train'].train_test_split(test_size=0.1, seed=SEED)
    train_count = len(split_dataset['train'])
    val_count = len(split_dataset['test'])
    print(f"\nZbiór treningowy: {train_count} próbek | Walidacyjny: {val_count} próbek")

    # --- TRYB DRY-RUN ---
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
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=30,             # co 30 kroków (~9 ewaluacji przy ~276 krokach)
        save_strategy="steps",
        save_steps=30,
        save_total_limit=3,        # zachowaj 3 ostatnie checkpointy (oszczędność miejsca)
        weight_decay=WEIGHT_DECAY,
        report_to="tensorboard",
        fp16=True,
        tf32=True,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        seed=SEED,
        max_grad_norm=1.0,         # zwiększone z 0.5→1.0: mniej agresywny clipping, lepsze uczenie EOS
        dataloader_num_workers=0, # Ustawienie na 0 dla lepszej kompatybilności
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"],
        callbacks=[
            loss_monitor,
            EarlyStoppingCallback(
                early_stopping_patience=3,  # Stop jeśli brak poprawy przez 3 eval
                early_stopping_threshold=0.0001,  # Minimalna poprawa wymagana
            ),
        ],
    )

    print("\n--- Rozpoczęcie treningu ---\n")
    train_result = trainer.train()
    print("\n--- Trening zakończony ---\n")
    print(f"Najlepsza strata walidacyjna: {loss_monitor.best_valid_loss:.4f}")
    
    # Zapisanie finalnego modelu
    trainer.save_model(OUTPUT_DIR)
    print(f"Model zapisany w katalogu: {OUTPUT_DIR}")

    model_name = BASE_MODEL.split('/')[-1]
    save_training_results(train_result.metrics, OUTPUT_DIR, model_name, loss_monitor, trainer.state, trainable_params, all_params)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tuning Bielik QLoRA - Aplikacja RYNEK")
    parser.add_argument("--dry-run", action="store_true", help="Weryfikacja formatu danych bez uruchamiania treningu")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Pamięć CUDA: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    train(dry_run=args.dry_run)
