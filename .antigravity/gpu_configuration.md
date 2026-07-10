# Konfiguracja GPU i Zalecenia Dotyczące Typów Danych

Dokument opisuje specyfikację sprzętową oraz rekomendacje konfiguracyjne dla procesu fine-tuningu modeli w tym repozytorium.

## Specyfikacja Sprzętowa
* **Karta graficzna (GPU):** NVIDIA GeForce RTX 5070 Ti
* **Pamięć VRAM:** 16 GB
* **Architektura:** Ada Lovelace (obsługuje FP8, bfloat16, float16, TF32, Tensor Cores)

## Zalecenia dotyczące Typów Danych (torch_dtype)

W konfiguracji wczytywania modelu (`AutoModelForCausalLM.from_pretrained`) zaleca się stosowanie **`torch.float16`** dla parametru `torch_dtype` z następujących powodów:

1. **Kompatybilność z Attention**: Zapobiega problemom ze zgodnością z domyślną implementacją uwagi w bibliotece `transformers`.
2. **Zużycie pamięci**: Pozwala zachować optymalne zużycie pamięci VRAM (16 GB), zapobiegając błędom Out-Of-Memory (OOM).

### Rekomendowane Ustawienia Treningu dla RTX 5070 Ti (16GB VRAM)

| Parametr | Rekomendowana Wartość | Opis |
| :--- | :--- | :--- |
| `load_in_4bit` | `True` | Użycie QLoRA (BitsAndBytes) do zmniejszenia wagi modelu |
| `bnb_4bit_quant_type` | `"nf4"` | Format kwantyzacji optymalny dla modeli LLM |
| `bnb_4bit_use_double_quant` | `True` | Dodatkowa kwantyzacja wag stałych (oszczędność ~0.4 bit/parametr) |
| `torch_dtype` | `torch.float16` | Wczytywanie wag bazowych jako float16 |
| `gradient_checkpointing` | `True` | Zmniejsza zapotrzebowanie na VRAM kosztem lekkiego narzutu obliczeniowego |
| `optim` | `"paged_adamw_8bit"` | Stronicowany optymalizator AdamW w 8 bitach (zapobiega OOM podczas szczytów alokacji) |
| `per_device_train_batch_size` | `4` | Wielkość paczki na krok |
| `gradient_accumulation_steps` | `8` | Efektywny batch size wynoszący 32 przy stabilnym treningu |
| `max_seq_length` | `1024` | Maksymalna długość kontekstu dopasowana pod VRAM 16GB |

---

## Szczegółowa Konfiguracja LoRA i Optymalizatora

Aby zminimalizować zużycie pamięci VRAM przy zachowaniu najwyższej jakości treningu, konfiguracja LoRA powinna być precyzyjnie zaadaptowana do architektury modelu Llama 3:

* **Modyfikowane moduły (`target_modules`)**: Wszystkie warstwy liniowe powinny być objęte adaptacją, co daje lepsze rezultaty uczenia przy niskiej randze.
  * Zestaw modułów: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
* **Ranga LoRA (`r`)**: `32` – zapewnia zbalansowaną pojemność reprezentacji bez drastycznego narzutu na pamięć podręczną adapterów.
* **Alpha LoRA (`lora_alpha`)**: `64` – standardowo ustawione na $2 \times r$ dla właściwego skalowania wag.
* **Dropout LoRA (`lora_dropout`)**: `0.05` – chroni model przed przeuczeniem (overfitting).
* **Optymalizator (`paged_adamw_8bit`)**: Zapewnia stronicowanie pamięci stanów optymalizatora na dysk (CPU/system RAM) w przypadku chwilowych przeciążeń VRAM. Jest kluczowy przy treningu z batch_size >= 4 na kartach 16GB.

---

## Rekomendowane Wersje Bibliotek

W celu uniknięcia problemów z kompatybilnością bibliotek na systemie Windows, zaleca się stosowanie następujących wersji pakietów:

* **Python**: `3.10` lub `3.11`
* **PyTorch**: `>= 2.1.2` (skompilowane z CUDA 12.1 lub wyższym)
* **Transformers (HuggingFace)**: `>= 4.40.0` (zapewnia natywną obsługę Llama 3)
* **PEFT (Parameter-Efficient Fine-Tuning)**: `>= 0.10.0`
* **BitsAndBytes**: `>= 0.42.0` (stabilna wersja wspierająca Windows i nowsze GPU RTX Ada Lovelace)
