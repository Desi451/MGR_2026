# -*- coding: utf-8 -*-
"""
Moduł Cross-Encoder Rerankera dla poprawy dokładności RAG.
Szereguje pobrane chunki z FAISS pod kątem bezpośredniego dopasowania semantycznego z zapytaniem.
"""

import os
import torch
from sentence_transformers import CrossEncoder

class CrossEncoderReranker:
    def __init__(self, model_name: str = None, device: str = None):
        """
        Inicjalizuje model Cross-Encoder.
        Domyślnie używa 'BAAI/bge-reranker-base', który jest szybki i wydajny pamięciowo.
        Dla maksymalnej dokładności (kosztem VRAM) zaleca się 'BAAI/bge-reranker-large' 
        lub dedykowany model polskojęzyczny 'maurycy/polish-reranker-large'.
        """
        if model_name is None:
            model_name = os.getenv("RAG_RERANKER_MODEL", "sdadas/polish-reranker-roberta-v3")
            
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"Ładowanie Cross-Encoder Rerankera: {model_name} na urządzenie {self.device}...")
        self.model = CrossEncoder(model_name, device=self.device)
        print("Cross-Encoder został załadowany pomyślnie.")

    def rerank(self, query: str, hits: list, top_k: int = 1) -> list:
        """
        Szereguje listę trafień (hits) z wyszukiwarki wektorowej.
        
        Parametry:
            query (str): Surowe zapytanie użytkownika.
            hits (list): Lista słowników z FAISS zawierających klucz 'chunk_text'.
            top_k (int): Liczba najwyżej ocenionych chunków, które mają zostać zwrócone.
            
        Zwraca:
            list: Posortowana lista top_k chunków z dodatkowym kluczem 'rerank_score'.
        """
        if not hits:
            return []

        # Tworzenie par (zapytanie, tekst_chunka) dla Cross-Encodera
        pairs = [[query, hit["chunk_text"]] for hit in hits]
        
        # Predykcja wyników podobieństwa
        with torch.no_grad():
            scores = self.model.predict(pairs)
            
        # Zapisanie wyników w obiektach hitów
        reranked_hits = []
        for hit, score in zip(hits, scores):
            # Tworzymy kopię, aby nie modyfikować oryginalnych danych w miejscu
            new_hit = hit.copy()
            new_hit["rerank_score"] = float(score)
            reranked_hits.append(new_hit)
            
        # Sortowanie malejąco po wynikach rerankingu
        reranked_hits.sort(key=lambda x: x["rerank_score"], reverse=True)
        
        # Aktualizacja rangi po rerankingu
        for rank, hit in enumerate(reranked_hits, 1):
            hit["rerank_rank"] = rank
            
        return reranked_hits[:top_k]
