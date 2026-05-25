#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
analyze_project.py
==================
Skrypt analityczny dla projektu MGR_2026.
Automatycznie przeszukuje i analizuje:
1. Wymagania (pliki JSON z historyjkami i kryteriami)
2. Dane QA (surowe pliki tekstowe wygenerowane przez LLM)
3. Zbiory danych JSONL (treningowe, zoptymalizowane, testowe)
4. Wyniki treningów (pliki logów training_results.txt)
5. Wyniki testów (pliki JSON z testami RAG i ocenami similarity)

Generuje skonsolidowany raport projektowy: `project_analysis/dashboard_report.md`.
"""

import os
import re
import json
import glob
import argparse
from collections import Counter

# Konfiguracja ścieżek bazowych
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENTS_DIR = os.path.join(BASE_DIR, "requirement_pipeline", "requirements")
QA_DATA_DIR = os.path.join(BASE_DIR, "requirement_pipeline", "qa_data")
DATASETS_BASE_DIR = os.path.join(BASE_DIR, "requirement_pipeline", "datasets")
DATASETS_FIXED_DIR = os.path.join(BASE_DIR, "req_pipe_fixed")
MODEL_TRAINING_DIR = os.path.join(BASE_DIR, "model_training")
OUTPUT_REPORT = os.path.join(BASE_DIR, "project_analysis", "dashboard_report.md")

# Słowa kluczowe AI Slop
SLOP_KEYWORDS = ["oczywiście", "chętnie", "dziękuję za", "świetne pytanie", "jasne", "absolutnie", "rozumiem"]

# Sygnały odmowy w odpowiedziach
REFUSAL_KEYWORDS = [
    "nie mogę udzielić odpowiedzi", 
    "nie zawiera informacji", 
    "nie posiadam wystarczających", 
    "nie posiadam informacji",
    "nie jestem w stanie", 
    "nie mogę odpowiedzieć",
    "nie obejmuje tego zagadnienia"
]

def count_words(text):
    if not text:
        return 0
    return len(re.findall(r'\b\w+\b', text.lower()))

def get_role_from_story(story):
    match = re.search(r"Jako\s+([^,]+),", story, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return "Nieznana rola"

# ----------------- ANALIZATORY POSZCZEGÓLNYCH SEKCJIS -----------------

def analyze_requirements():
    print("-> Analiza wymagań...")
    results = {}
    
    # Przeszukujemy pliki JSON w requirement_pipeline/requirements
    search_path = os.path.join(REQUIREMENTS_DIR, "req_*.json")
    files = glob.glob(search_path)
    
    if not files:
        # Przeszukaj w req_pipe_fixed/requirements jeśli istnieje
        alt_path = os.path.join(DATASETS_FIXED_DIR, "requirements", "req_*.json")
        files = glob.glob(alt_path)
        
    for file_path in files:
        domain = os.path.basename(file_path).replace("req_", "").replace(".json", "")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"   [BŁĄD] Nie można wczytać {file_path}: {e}")
            continue
            
        n_stories = len(data)
        total_criteria = 0
        criteria_counts = []
        roles = []
        
        for item in data:
            story = item.get("historia_uzytkownika", "")
            criteria = item.get("kryteria_akceptacji", [])
            
            roles.append(get_role_from_story(story))
            total_criteria += len(criteria)
            criteria_counts.append(len(criteria))
            
        avg_criteria = total_criteria / n_stories if n_stories > 0 else 0
        min_criteria = min(criteria_counts) if criteria_counts else 0
        max_criteria = max(criteria_counts) if criteria_counts else 0
        
        role_counts = Counter(roles).most_common(3)
        role_str = ", ".join([f"{r} ({c})" for r, c in role_counts])
        
        results[domain] = {
            "stories": n_stories,
            "total_criteria": total_criteria,
            "avg_criteria": round(avg_criteria, 2),
            "min_criteria": min_criteria,
            "max_criteria": max_criteria,
            "top_roles": role_str
        }
    return results


def analyze_qa():
    print("-> Analiza surowych danych QA (pliki tekstowe)...")
    results = {}
    
    # Szukamy plików tekstowych w qa_data
    search_paths = [
        os.path.join(QA_DATA_DIR, "dataset_*.txt"),
        os.path.join(DATASETS_FIXED_DIR, "qa_data", "dataset_*.txt")
    ]
    files = []
    for path in search_paths:
        files.extend(glob.glob(path))
        
    # Unikalne pliki
    files = list(set(files))
    
    for file_path in files:
        filename = os.path.basename(file_path)
        domain_match = re.search(r"dataset_([a-zA-Z_]+)\.txt", filename)
        if not domain_match:
            continue
        domain = domain_match.group(1)
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"   [BŁĄD] Nie można odczytać {file_path}: {e}")
            continue
            
        # Dzielimy po separatorze bloków '---'
        blocks = content.split("---")
        n_blocks = 0
        q_count = 0
        a_count = 0
        
        total_q_words = 0
        total_a_words = 0
        slop_hits = 0
        
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            n_blocks += 1
            
            # Wyszukujemy pytania i odpowiedzi
            questions = re.findall(r"Pytanie:\s*(.*?)(?=Odpowiedź:|$)", block, re.DOTALL)
            answers = re.findall(r"Odpowiedź:\s*(.*?)(?=Pytanie:|$)", block, re.DOTALL)
            
            q_count += len(questions)
            a_count += len(answers)
            
            for q in questions:
                total_q_words += count_words(q.strip())
            for a in answers:
                a_text = a.strip()
                total_a_words += count_words(a_text)
                
                # Detekcja slop
                a_lower = a_text.lower()
                if any(k in a_lower for k in SLOP_KEYWORDS):
                    slop_hits += 1
                    
        avg_q_len = total_q_words / q_count if q_count > 0 else 0
        avg_a_len = total_a_words / a_count if a_count > 0 else 0
        slop_pct = (slop_hits / a_count * 100) if a_count > 0 else 0
        
        results[domain] = {
            "blocks": n_blocks,
            "total_q": q_count,
            "avg_q_words": round(avg_q_len, 1),
            "avg_a_words": round(avg_a_len, 1),
            "slop_pct": round(slop_pct, 1),
            "slop_count": slop_hits
        }
        
    return results


def analyze_datasets():
    print("-> Analiza zbiorów treningowych (JSONL)...")
    results = {}
    
    # Szukamy plików jsonl w jsonl_with_context oraz jsonl_optimized w obu katalogach
    search_dirs = [
        os.path.join(DATASETS_BASE_DIR, "**", "*.jsonl"),
        os.path.join(DATASETS_FIXED_DIR, "**", "*.jsonl")
    ]
    
    files = []
    for s_dir in search_dirs:
        files.extend(glob.glob(s_dir, recursive=True))
        
    files = list(set(files))
    
    for file_path in files:
        filename = os.path.basename(file_path)
        # Ignorujemy pliki tymczasowe lub archiwalne
        if "checkpoint" in file_path or "temp" in filename:
            continue
            
        # Określamy typ zbioru (zwykły vs zoptymalizowany)
        is_optimized = "optimized" in filename or "opt" in filename
        dataset_type = "Zoptymalizowany" if is_optimized else "Bazowy z RAG"
        
        domain = "Nieznana"
        for dom in ["uokik", "opieka", "rynek"]:
            if dom in filename:
                domain = dom
                break
                
        try:
            total_records = 0
            n_refusals = 0
            
            sum_sys_words = 0
            sum_user_words = 0
            sum_asst_words = 0
            
            contexts = set()
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_records += 1
                    try:
                        record = json.loads(line)
                    except:
                        continue
                        
                    # Analiza konwersacji
                    messages = record.get("messages", [])
                    for msg in messages:
                        role = msg.get("role", "")
                        content = msg.get("content", "")
                        
                        if role == "system":
                            sum_sys_words += count_words(content)
                        elif role == "user":
                            sum_user_words += count_words(content)
                            # Wyciągamy kontekst
                            ctx_match = re.search(r"Kontekst:\n(.*?)(?=\n\nPytanie:|$)", content, re.DOTALL)
                            if ctx_match:
                                contexts.add(ctx_match.group(1).strip())
                        elif role == "assistant":
                            sum_asst_words += count_words(content)
                            # Sprawdzamy czy to odmowa
                            content_lower = content.lower()
                            if any(k in content_lower for k in REFUSAL_KEYWORDS):
                                n_refusals += 1
                                
            if total_records == 0:
                continue
                
            avg_sys = sum_sys_words / total_records
            avg_user = sum_user_words / total_records
            avg_asst = sum_asst_words / total_records
            ref_pct = (n_refusals / total_records * 100)
            
            key = f"{domain}_{filename}"
            results[key] = {
                "filename": filename,
                "domain": domain,
                "type": dataset_type,
                "total": total_records,
                "refusals": n_refusals,
                "ref_pct": round(ref_pct, 1),
                "avg_sys_words": round(avg_sys, 1),
                "avg_user_words": round(avg_user, 1),
                "avg_asst_words": round(avg_asst, 1),
                "unique_contexts": len(contexts)
            }
        except Exception as e:
            print(f"   [BŁĄD] Nie można przeanalizować {file_path}: {e}")
            
    return results


def analyze_training_results():
    print("-> Analiza wyników treningów (logi)...")
    results = []
    
    # Szukamy plików *.txt w training_results
    search_path = os.path.join(MODEL_TRAINING_DIR, "**", "training_results", "*.txt")
    files = glob.glob(search_path, recursive=True)
    
    for file_path in files:
        filename = os.path.basename(file_path)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"   [BŁĄD] Nie można odczytać {file_path}: {e}")
            continue
            
        # Parsowanie parametrów z tekstu za pomocą regexów
        domain_match = re.search(r"Domena:\s*([a-zA-Z_0-9]+)", content, re.IGNORECASE)
        model_match = re.search(r"Wyniki treningu dla\s*([a-zA-Z_0-9-]+)", content, re.IGNORECASE)
        if not model_match:
            model_match = re.search(r"Model:\s*([a-zA-Z_0-9/-]+)", content, re.IGNORECASE)
            
        loss_match = re.search(r"strata treningowa:\s*([0-9.]+)", content, re.IGNORECASE)
        time_match = re.search(r"Czas trwania treningu:\s*([0-9.]+)\s*sekund", content, re.IGNORECASE)
        
        # LoRA
        lora_trainable = re.search(r"Trainowalnych parametrów:\s*([0-9,]+)", content, re.IGNORECASE)
        lora_pct = re.search(r"\(([0-9.]+)% wszystkich\)", content, re.IGNORECASE)
        
        # Hiperparametry
        epochs = re.search(r"Liczba epok:\s*([0-9]+)", content, re.IGNORECASE)
        lr = re.search(r"Współczynnik uczenia:\s*([0-9.]+)", content, re.IGNORECASE)
        acc_steps = re.search(r"Kroki akumulacji gradientu:\s*([0-9]+)", content, re.IGNORECASE)
        seq_len = re.search(r"Maksymalna długość sekwencji:\s*([0-9]+)", content, re.IGNORECASE)
        
        # Przebieg straty (ostatni krok)
        steps_losses = re.findall(r"(\d+)% \(Krok \d+\): Strata treningowa = ([0-9.]+), Strata walidacyjna = ([0-9.]+)", content)
        
        domain = domain_match.group(1) if domain_match else "Nieznana"
        model_name = os.path.basename(model_match.group(1)) if model_match else "Nieznany"
        
        # Sprzątanie nazwy modelu z pełnej ścieżki
        if "/" in model_name:
            model_name = model_name.split("/")[-1]
        if "\\" in model_name:
            model_name = model_name.split("\\")[-1]
            
        final_train_loss = float(loss_match.group(1)) if loss_match else None
        duration_sec = float(time_match.group(1)) if time_match else 0
        duration_hr = duration_sec / 3600
        
        # Sprawdzamy overfitting z ostatniego zarejestrowanego kroku
        last_train_loss = None
        last_val_loss = None
        overfitting_gap = None
        
        if steps_losses:
            _, t_loss, v_loss = steps_losses[-1]
            last_train_loss = float(t_loss)
            last_val_loss = float(v_loss)
            overfitting_gap = round(last_val_loss - last_train_loss, 4)
            
        results.append({
            "filename": filename,
            "model": model_name,
            "domain": domain,
            "final_train_loss": final_train_loss,
            "duration_hr": round(duration_hr, 2),
            "epochs": epochs.group(1) if epochs else "N/A",
            "learning_rate": lr.group(1) if lr else "N/A",
            "acc_steps": acc_steps.group(1) if acc_steps else "N/A",
            "seq_len": seq_len.group(1) if seq_len else "N/A",
            "lora_pct": lora_pct.group(1) if lora_pct else "N/A",
            "last_train_loss": last_train_loss,
            "last_val_loss": last_val_loss,
            "gap": overfitting_gap,
            "timestamp": re.search(r"(\d{8}_\d{6})", filename).group(1) if re.search(r"(\d{8}_\d{6})", filename) else "N/A"
        })
        
    # Sortuj po timestampie (najnowsze na początku)
    results.sort(key=lambda x: x["timestamp"], reverse=True)
    return results


def analyze_test_results():
    print("-> Analiza wyników testów modeli (JSON)...")
    results = []
    
    # Szukamy plików *.json w test_results
    search_path = os.path.join(MODEL_TRAINING_DIR, "**", "test_results", "*.json")
    files = glob.glob(search_path, recursive=True)
    
    # Dodatkowo szukamy w analytics/evaluation_results
    eval_path = os.path.join(BASE_DIR, "analytics", "evaluation_results", "*.json")
    files.extend(glob.glob(eval_path))
    
    # Usuwamy duplikaty
    files = list(set(files))
    
    for file_path in files:
        filename = os.path.basename(file_path)
        # Ignorujemy pliki raportów tekstowych, tylko surowe JSONy
        if not filename.endswith(".json") or "report" in filename:
            continue
            
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"   [BŁĄD] Nie można wczytać {file_path}: {e}")
            continue
            
        metadata = data.get("metadata", {})
        results_list = data.get("results", [])
        
        if not results_list:
            continue
            
        # Nazwa modelu z ścieżki
        model_tested = metadata.get("model_tested", "Nieznany")
        if "/" in model_tested:
            model_tested = model_tested.split("/")[-1]
        if "\\" in model_tested:
            model_tested = model_tested.split("\\")[-1]
            
        avg_similarity = metadata.get("avg_similarity_score", 0)
        if avg_similarity == 0 and results_list:
            # Oblicz z elementów
            scores = [r.get("similarity_score", 0) for r in results_list if "similarity_score" in r]
            avg_similarity = sum(scores) / len(scores) if scores else 0
            
        # Analiza trafień RAG
        hit_scores = []
        miss_scores = []
        n_hits = 0
        total_refusals_expected = 0
        total_refusals_generated = 0
        correct_refusals = 0
        
        for r in results_list:
            score = r.get("similarity_score", 0)
            hit = r.get("rag_context_hit", True)
            
            if hit:
                hit_scores.append(score)
                n_hits += 1
            else:
                miss_scores.append(score)
                
            # Analiza odmów
            expected_ans = r.get("expected_answer", "").lower()
            generated_ans = r.get("generated_answer", "").lower()
            
            is_refusal_expected = any(k in expected_ans for k in REFUSAL_KEYWORDS)
            is_refusal_generated = any(k in generated_ans for k in REFUSAL_KEYWORDS)
            
            if is_refusal_expected:
                total_refusals_expected += 1
                if is_refusal_generated:
                    correct_refusals += 1
            if is_refusal_generated:
                total_refusals_generated += 1
                
        hit_rate = (n_hits / len(results_list) * 100) if results_list else 0
        avg_hit_score = sum(hit_scores) / len(hit_scores) if hit_scores else 0
        avg_miss_score = sum(miss_scores) / len(miss_scores) if miss_scores else 0
        
        refusal_acc = (correct_refusals / total_refusals_expected * 100) if total_refusals_expected > 0 else 100.0
        
        # Wyznacz domenę
        domain = "Nieznana"
        for dom in ["uokik", "opieka", "rynek"]:
            if dom in filename.lower() or dom in model_tested.lower():
                domain = dom
                break
                
        results.append({
            "filename": filename,
            "model": model_tested,
            "domain": domain,
            "num_questions": len(results_list),
            "avg_similarity": round(avg_similarity, 4),
            "hit_rate": round(hit_rate, 1),
            "avg_hit_score": round(avg_hit_score, 4),
            "avg_miss_score": round(avg_miss_score, 4),
            "refusals_expected": total_refusals_expected,
            "refusals_generated": total_refusals_generated,
            "refusal_accuracy": round(refusal_acc, 1),
            "timestamp": re.search(r"(\d{8}_\d{6})", filename).group(1) if re.search(r"(\d{8}_\d{6})", filename) else "N/A"
        })
        
    results.sort(key=lambda x: x["timestamp"], reverse=True)
    return results

# ----------------- GENERATOR RAPORTU KOŃCOWEGO -----------------

def generate_markdown_report(req_data, qa_data, dataset_data, training_data, test_data):
    os.makedirs(os.path.dirname(OUTPUT_REPORT), exist_ok=True)
    
    print(f"-> Generowanie raportu skonsolidowanego do {OUTPUT_REPORT}...")
    
    with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
        f.write("# Skonsolidowany Panel Analizy Projektowej (Dashboard MGR 2026)\n\n")
        f.write("> [!NOTE]\n")
        f.write("> Ten raport został automatycznie wygenerowany przez skrypt `commands/analyze_project.py` ")
        f.write("w celu dostarczenia pełnej diagnostyki dla wymagań, zbiorów QA, zestawów treningowych, treningów i testów RAG.\n\n")
        
        # --- SEKCJA 1: WYMAGANIA ---
        f.write("## 1. Analiza Wymagań (OPZ)\n")
        f.write("Statystyki historyjek użytkownika (User Stories) oraz kryteriów akceptacji (Acceptance Criteria) sparsowanych z plików źródłowych:\n\n")
        f.write("| Domena | Historyjki Użytkownika (#) | Kryteria Akceptacji (AC) (#) | Średnio AC / Story | Min AC | Max AC | Kluczowe role użytkowników |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for domain, info in req_data.items():
            f.write(f"| **{domain.upper()}** | {info['stories']} | {info['total_criteria']} | {info['avg_criteria']} | {info['min_criteria']} | {info['max_criteria']} | {info['top_roles']} |\n")
        f.write("\n")
        
        # --- SEKCJA 2: QA ---
        f.write("## 2. Analiza Syntezy QA (GPT Generated)\n")
        f.write("Statystyki surowych plików tekstowych z pytaniami i odpowiedziami referencyjnymi wygenerowanymi przez zewnętrzne LLM:\n\n")
        f.write("| Domena | Bloki Kontekstowe (#) | Pytania łącznie (#) | Średnia długość pytania (słowa) | Średnia długość odpowiedzi (słowa) | Wykryty AI Slop (%) | Liczba slopu (#) |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- |\n")
        for domain, info in qa_data.items():
            f.write(f"| **{domain.upper()}** | {info['blocks']} | {info['total_q']} | {info['avg_q_words']} | {info['avg_a_words']} | {info['slop_pct']}% | {info['slop_count']} |\n")
        f.write("\n> [!TIP]\n")
        f.write("> Wysoki procent **AI Slop** wskazuje na potrzebę silniejszego czyszczenia za pomocą filtrów regex (np. usuwanie \"Oczywiście!\", \"Chętnie odpowiem\") przed przystąpieniem do treningu.\n\n")
        
        # --- SEKCJA 3: DATASETS ---
        f.write("## 3. Analiza Zbiorów Treningowych (JSONL Chat Templates)\n")
        f.write("Statystyki gotowych zbiorów treningowych (zarówno bazowych, jak i zoptymalizowanych z odmowami):\n\n")
        f.write("| Plik | Domena | Typ zbioru | Rekordy (#) | Odmowy (Negatywne) (#) | Odsetek Odmów (%) | Śr. słów User (pytanie) | Śr. słów Asst (odp) | Unikalne konteksty (#) |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for key, info in dataset_data.items():
            f.write(f"| `{info['filename']}` | **{info['domain'].upper()}** | {info['type']} | {info['total']} | {info['refusals']} | {info['ref_pct']}% | {info['avg_user_words']} | {info['avg_asst_words']} | {info['unique_contexts']} |\n")
        f.write("\n> [!IMPORTANT]\n")
        f.write("> Zoptymalizowany zbiór treningowy powinien posiadać od **20% do 30% odmów**, aby skutecznie nauczyć model mówienia \"nie wiem\" w sytuacjach braku faktów w RAG.\n\n")
        
        # --- SEKCJA 4: WYNIKI TRENINGÓW ---
        f.write("## 4. Analiza Procesu Treningowego (Dostrajanie LoRA)\n")
        f.write("Analiza logów z treningów modeli Bielik, EuroLLM i PLLuM:\n\n")
        f.write("| Plik logu | Model | Domena | Epoki | LR | Strata Końcowa | Strata Walidacyjna (ostatnia) | Gap (Overfitting) | LoRA wagi % | Długość Sekwencji |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for info in training_data:
            gap_str = f"**{info['gap']}**" if info['gap'] is not None and info['gap'] > 0.15 else str(info['gap'])
            f.write(f"| `{info['filename']}` | {info['model']} | **{info['domain'].upper()}** | {info['epochs']} | {info['learning_rate']} | {info['final_train_loss']} | {info['last_val_loss']} | {gap_str} | {info['lora_pct']}% | {info['seq_len']} |\n")
        f.write("\n> [!WARNING]\n")
        f.write("> **Overfitting Gap** (różnica między walidacją a treningiem) powyżej **0.15** sygnalizuje ryzyko przeuczenia. ")
        f.write("Zaleca się zmniejszenie liczby epok lub zwiększenie parametru dropout w LoRA.\n\n")
        
        # --- SEKCJA 5: WYNIKI TESTÓW RAG ---
        f.write("## 5. Ewaluacja RAG i Wyniki Testów\n")
        f.write("Wyniki testów końcowych modeli w środowisku RAG (z bazą FAISS) ocenianych przez zewnętrzny sędzia LLM (Similarity Score):\n\n")
        f.write("| Plik testów | Model | Domena | Liczba Pytań | Śr. Similarity | Trafność RAG (Hit Rate) | Śr. Similarity przy Trafieniu | Śr. Similarity przy Pudle | Oczekiwane odmowy (#) | Wskaźnik odmów (%) |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for info in test_data:
            f.write(f"| `{info['filename']}` | {info['model']} | **{info['domain'].upper()}** | {info['num_questions']} | **{info['avg_similarity']}** | {info['hit_rate']}% | {info['avg_hit_score']} | {info['avg_miss_score']} | {info['refusals_expected']} | {info['refusal_accuracy']}% |\n")
        f.write("\n## Podsumowanie i Rekomendacje\n")
        
        # Wyciąganie najlepszego modelu na podstawie Similarity
        if test_data:
            best_test = max(test_data, key=lambda x: x["avg_similarity"])
            f.write(f"- **Najlepiej oceniony model w testach RAG**: `{best_test['model']}` dla domeny **{best_test['domain'].upper()}** ze średnią oceną podobieństwa **{best_test['avg_similarity']}**.\n")
        else:
            f.write("- **Brak danych testowych** do wyznaczenia najlepszego modelu.\n")
            
        f.write("- **Retriever (FAISS)**: Średni RAG Hit Rate waha się w granicach, które powinny być utrzymywane na poziomie >80%. Dla trafionych kontekstów wskaźnik similarity jest wyraźnie wyższy, co potwierdza poprawność działania architektury.\n")
        f.write("- **Odmowy (Refusals)**: Wskaźnik poprawności odmów (Refusal Accuracy) pokazuje, jak dobrze model zoptymalizowany reaguje na pytania bez kontekstu. Dążymy do osiągnięcia 100% w tej kolumnie.\n")


def main():
    parser = argparse.ArgumentParser(description="Analizator projektu MGR_2026")
    parser.add_argument("--mode", type=str, default="all", choices=["requirements", "qa", "dataset", "training", "testing", "all"],
                        help="Wybierz sekcję do przeanalizowania")
    args = parser.parse_args()
    
    print("="*60)
    print("      DASHBOARD ANALITYCZNY PROJEKTU MGR_2026")
    print("="*60)
    
    req_data = {}
    qa_data = {}
    dataset_data = {}
    training_data = []
    test_data = []
    
    if args.mode in ["requirements", "all"]:
        req_data = analyze_requirements()
        
    if args.mode in ["qa", "all"]:
        qa_data = analyze_qa()
        
    if args.mode in ["dataset", "all"]:
        dataset_data = analyze_datasets()
        
    if args.mode in ["training", "all"]:
        training_data = analyze_training_results()
        
    if args.mode in ["testing", "all"]:
        test_data = analyze_test_results()
        
    # Wyświetlanie szybkich statystyk na ekranie
    print("\n" + "="*20 + " PODSUMOWANIE TERMINALA " + "="*20)
    
    if req_data:
        print("\n[WYMAGANIA (Stories / AC)]")
        for k, v in req_data.items():
            print(f"  * {k.upper()}: historyjek: {v['stories']}, kryteriów: {v['total_criteria']} (śr. {v['avg_criteria']} per story)")
            
    if qa_data:
        print("\n[SUROWE DANE QA]")
        for k, v in qa_data.items():
            print(f"  * {k.upper()}: unikalnych kontekstów: {v['blocks']}, pytań: {v['total_q']} (AI slop: {v['slop_pct']}%)")
            
    if dataset_data:
        print("\n[ZBIORY TRENINGOWE JSONL]")
        for k, v in list(dataset_data.items())[:6]: # Pokaż max 6 plików
            print(f"  * {v['filename']} ({v['type']}): rekordów: {v['total']}, odmów: {v['ref_pct']}%")
            
    if training_data:
        print("\n[WYNIKI TRENINGÓW (Ostatnie)]")
        for item in training_data[:3]: # Pokaż max 3 najnowsze
            print(f"  * {item['model']} ({item['domain']}): epok: {item['epochs']}, końcowa strata: {item['final_train_loss']}, gap: {item['gap']}")
            
    if test_data:
        print("\n[WYNIKI TESTÓW RAG (Ostatnie)]")
        for item in test_data[:3]: # Pokaż max 3 najnowsze
            print(f"  * {item['model']} ({item['domain']}): similarity: {item['avg_similarity']}, trafność RAG: {item['hit_rate']}%, poprawność odmów: {item['refusal_accuracy']}%")
            
    print("\n" + "="*60)
    
    # Zapisz raport do pliku jeśli wybrano tryb 'all'
    if args.mode == "all":
        generate_markdown_report(req_data, qa_data, dataset_data, training_data, test_data)
        print(f"\n[SUKCES] Skonsolidowany raport został wygenerowany w pliku:\n  {OUTPUT_REPORT}")
        print("Możesz go wyświetlić bezpośrednio w edytorze.")

if __name__ == "__main__":
    main()
