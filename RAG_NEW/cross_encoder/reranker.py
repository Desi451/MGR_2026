import torch
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    def __init__(self, model_name: str, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=self.device)
        print(f"Reranker: {model_name} na {self.device}")

    def rerank(self, query: str, chunks: list, top_k: int) -> list:
        if not chunks:
            return []
        with torch.no_grad():
            scores = self.model.predict([[query, chunk] for chunk in chunks])
        ranked = sorted(zip(chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [chunk for chunk, _ in ranked[:top_k]]
