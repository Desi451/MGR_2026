# -*- coding: utf-8 -*-
"""
Skrypt diagnostyczny do szczegółowej analizy wyników Cross-Encoder Rerankera.
Wczytuje najnowszy plik wynikowy RAG i oblicza:
  - FAISS Recall@5 (czy poprawny chunk był w top-5 z FAISS)
  - Reranker Precision@1 (czy reranker umieścił go na rank 1)
  - Przypadki, gdzie reranker poprawił FAISS (przesunął z rank 2-5 na rank 1)
  - Przypadki, gdzie reranker popsuł FAISS (poprawny był na rank 1, ale spadł)
"""

import json
import glob
import os

def check_match(expected_prefix: str, chunk_text: str) -> bool:
    if not expected_prefix:
        return False
    return expected_prefix in chunk_text or chunk_text[:120] in expected_prefix

def main():
    # Znajdź najnowszy plik testowy uokik_rag
    result_files = glob.glob("d:/MGR_2026/model_training/eurollm_new/test_results/test_uokik_rag_*.json")
    if not result_files:
        print("Nie znaleziono plików testowych w test_results.")
        return
        
    latest_file = max(result_files, key=os.path.getmtime)
    print(f"Analiza najnowszego pliku: {latest_file}\n")
    
    with open(latest_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    results = data.get("results", [])
    
    faiss_hits_in_top_5 = 0
    reranker_hits_at_rank_1 = 0
    
    improved_cases = []  # FAISS rank > 1, ale Reranker dał na 1
    worsened_cases = []  # FAISS rank 1, ale Reranker zepsuł
    failed_completely = [] # FAISS w ogóle nie miał w top-5
    
    for item in results:
        q_id = item["question_id"]
        question = item["raw_question"]
        expected_context = item["expected_context"]
        expected_prefix = expected_context[:120].strip()
        
        faiss_hits = item["rag_hits"]
        reranker_hit = item["rag_context_hit"] # to jest po rerankingu (top-1)
        
        # 1. Znajdź pozycję poprawnego chunka w oryginalnym FAISS (top-5)
        faiss_rank = None
        for hit in faiss_hits:
            if check_match(expected_prefix, hit["chunk_text"]):
                faiss_rank = hit["rank"]
                break
                
        # 2. Sprawdź czy reranker dał hit (czy po rerankingu na rank 1 jest poprawny chunk)
        # Ponieważ w naszym kodzie: final_hits = reranked_hits (top_k=1)
        # to reranker_hit (rag_context_hit) bezpośrednio odpowiada trafieniu na rank 1 po rerankingu.
        
        if faiss_rank is not None:
            faiss_hits_in_top_5 += 1
            
        if reranker_hit:
            reranker_hits_at_rank_1 += 1
            
        # Analiza przypadków
        if faiss_rank is not None:
            if faiss_rank > 1 and reranker_hit:
                improved_cases.append({
                    "id": q_id,
                    "question": question,
                    "original_faiss_rank": faiss_rank
                })
            elif faiss_rank == 1 and not reranker_hit:
                worsened_cases.append({
                    "id": q_id,
                    "question": question
                })
        else:
            failed_completely.append({
                "id": q_id,
                "question": question
            })
            
    total = len(results)
    print("==================================================")
    print("STATYSTYKI RETRIEVALU RAG (FAISS vs RERANKER):")
    print("==================================================")
    print(f"Łącznie przetestowanych pytań:    {total}")
    print(f"FAISS Recall@5 (w top-5):         {faiss_hits_in_top_5 / total:.4f} ({faiss_hits_in_top_5}/{total})")
    print(f"Reranker Precision@1 (na 1):      {reranker_hits_at_rank_1 / total:.4f} ({reranker_hits_at_rank_1}/{total})")
    print(f"FAISS Precision@1 (oryginalne):   0.7700 (z poprzedniego testu)")
    print("--------------------------------------------------")
    print(f"Sukcesy Rerankera (poprawione z 2-5 na 1):  {len(improved_cases)}")
    for c in improved_cases:
        print(f"  - Q{c['id']}: '{c['question']}' (z Rangi FAISS: {c['original_faiss_rank']})")
        
    print(f"\nBłędy Rerankera (zepsute z 1 na gorsze):    {len(worsened_cases)}")
    for c in worsened_cases:
        print(f"  - Q{c['id']}: '{c['question']}'")
        
    print(f"\nCałkowite braki (FAISS nie miał w top-5):   {len(failed_completely)}")
    for c in failed_completely:
        print(f"  - Q{c['id']}: '{c['question']}'")
    print("==================================================")

if __name__ == "__main__":
    main()
