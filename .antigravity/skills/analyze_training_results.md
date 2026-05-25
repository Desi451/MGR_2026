# Skill: Analiza Wyników Treningu Modelu (Training Results)

Niniejszy dokument opisuje umiejętność analizowania logów i metryk z procesu fine-tuningu (dostrajania LoRA) modeli Bielik, EuroLLM i PLLuM.

## Cel i kontekst biznesowy
Trening modeli jest przeprowadzany na maszynach obliczeniowych i generuje pliki raportów `.txt` podsumowujące parametry LoRA, hiperparametry optymalizatora oraz postęp straty (strata treningowa vs strata walidacyjna).
Analiza tych wyników pozwala stwierdzić:
1. Czy proces uczenia przebiegł pomyślnie (czy strata systematycznie malała).
2. Czy nie wystąpił **overfitting** (przeuczenie) — objawiający się tym, że strata treningowa spada do bardzo niskich wartości, podczas gdy strata walidacyjna zatrzymuje się lub rośnie (tzw. gap walidacyjny).
3. Jak efektywnie dobrano parametry LoRA i hiperparametry.

## Pliki i lokalizacja danych
Raporty z treningów znajdują się w podkatalogach poszczególnych modeli w folderze `model_training/`:
- **Bielik**: [model_training/bielik/training_results/](file:///d:/MGR_2026/model_training/bielik/training_results/)
- **Bielik New**: [model_training/bielik_new/training_results/](file:///d:/MGR_2026/model_training/bielik_new/training_results/)
- **EuroLLM**: [model_training/eurollm/training_results/](file:///d:/MGR_2026/model_training/eurollm/training_results/)
- **EuroLLM New**: [model_training/eurollm_new/training_results/](file:///d:/MGR_2026/model_training/eurollm_new/training_results/)
- **PLLuM**: [model_training/PLLuM/training_results/](file:///d:/MGR_2026/model_training/PLLuM/training_results/)

Pliki mają format: `training_results_[domena]_[model]_[timestamp].txt`.

## Procedura analizy wyników treningu

1. **Identyfikacja parametrów LoRA i hiperparametrów**:
   - Odczytaj z raportu wersję bazową modelu (np. `utter-project/EuroLLM-9B-Instruct` lub `Bielik-11B-v2.3-Instruct`).
   - Sprawdź parametry adaptacji LoRA: rangę ($r$, np. 16 lub 64), współczynnik skalowania $alpha$ (np. 32 lub 128) oraz docelowe moduły wagowe (np. `q_proj`, `v_proj`).
   - Sprawdź parametry uczenia: współczynnik uczenia (`learning_rate`), rozmiar batcha (`per_device_train_batch_size`), kroki akumulacji gradientu (`gradient_accumulation_steps`) oraz liczbę epok.

2. **Analiza krzywej straty (Loss Curve)**:
   - Zbierz wartości straty treningowej (`train_loss`) oraz walidacyjnej (`val_loss`) raportowane w interwałach procentowych (10%, 20%, ... 90%, 100%).
   - Sprawdź końcową stratę treningową.
   - **Ocena przeuczenia**: Oblicz różnicę (gap):
     $$\text{Gap} = \text{val\_loss}_{\text{final}} - \text{train\_loss}_{\text{final}}$$
     - Gap $< 0.05$: trening stabilny, model dobrze uogólnia.
     - Gap $\in [0.05, 0.15]$: lekki, dopuszczalny overfitting.
     - Gap $> 0.15$: silny overfitting. Należy rozważyć silniejszą regularyzację (wyższy dropout, mniejszą rangę LoRA, augmentację danych lub skrócenie treningu).

3. **Efektywność czasowa i sprzętowa**:
   - Wyodrębnij całkowity czas treningu w sekundach.
   - Odczytaj przepustowość w próbkach na sekundę (`samples_per_second`). Pozwoli to oszacować czas potrzebny na kolejne eksperymenty przy zmianie rozmiaru zbioru.

## Narzędzia i komendy do uruchomienia
Uruchom dedykowany parser logów treningowych:
```powershell
python d:\MGR_2026\commands\analyze_project.py --mode training
```
Skrypt ten automatycznie przeskanuje wszystkie foldery, znajdzie najświeższe logi treningowe i wygeneruje zbiorcze zestawienie porównawcze w tabeli.

## Oczekiwane wnioski i metryki
Raport z analizy treningu powinien dać jasną rekomendację:
- Który model osiągnął najniższą stratę walidacyjną (najlepsze dopasowanie).
- Czy parametry LoRA (np. $r=16$) były wystarczające.
- Czy należy skrócić lub wydłużyć proces uczenia (np. zmiana liczby epok z 3 na 2).
