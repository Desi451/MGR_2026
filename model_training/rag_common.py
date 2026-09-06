from datetime import datetime
import argparse
import json
import math
import os
import random
import re
import sys

import numpy as np
import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)
from peft import PeftModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
DEFAULT_RERANKER = "sdadas/polish-reranker-roberta-v3"
SEED = 42

_REFUSAL_PATTERNS = [
    "brak takich informacji",
    "nie mog",
    "nie posiadam",
    "przekazany fragment",
    "na podstawie dostarczonego kontekstu",
    "dostarczony kontekst nie zawiera",
    "nie precyzują",
    "nie precyzuje",
    "nie zawiera",
    "nie zostało opisane",
    "nie ma informacji",
]

POLISH_STOP_WORDS = {
    "i", "w", "na", "z", "do", "o", "że", "się", "jest", "a", "po", "za", "jak", "to", "dla",
    "wraz", "oraz", "lub", "czy", "ale", "bo", "gdy", "tu", "tam", "tylko", "te", "ta",
    "ten", "tych", "tym", "tej", "taki", "takie", "takich", "przez", "przy", "pod", "nad",
    "przed", "czyli", "jego", "jej", "ich", "go", "ci", "mu", "im", "we", "ze", "od",
}


def clean_and_tokenize(text: str) -> list:
    text = text.lower()
    text = re.sub(r'[^\w\s\-_]', ' ', text)
    tokens = text.split()
    return [t for t in tokens if t not in POLISH_STOP_WORDS and len(t) > 1]


class BM25:
    def __init__(self, corpus: list, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus)
        self.avg_doc_len = 0.0

        self.doc_lengths = []
        self.doc_token_counts = []
        self.doc_freqs = {}
        self.postings = {}  # term -> zbiór indeksów dokumentów zawierających ten term

        total_len = 0
        for doc_idx, doc in enumerate(corpus):
            tokens = clean_and_tokenize(doc)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len

            term_freqs = {}
            for token in tokens:
                term_freqs[token] = term_freqs.get(token, 0) + 1

            self.doc_token_counts.append(term_freqs)

            for token in term_freqs.keys():
                self.doc_freqs[token] = self.doc_freqs.get(token, 0) + 1
                self.postings.setdefault(token, set()).add(doc_idx)

        self.avg_doc_len = total_len / self.corpus_size if self.corpus_size > 0 else 0.0

        self.idfs = {}
        for term, df in self.doc_freqs.items():
            self.idfs[term] = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

    def get_scores(self, query: str) -> np.ndarray:
        query_tokens = clean_and_tokenize(query)
        scores = np.zeros(self.corpus_size, dtype=np.float32)

        for q_token in query_tokens:
            if q_token not in self.idfs:
                continue
            idf = self.idfs[q_token]

            for doc_idx in self.postings.get(q_token, ()):
                tf = self.doc_token_counts[doc_idx].get(q_token, 0)
                if tf == 0:
                    continue

                doc_len = self.doc_lengths[doc_idx]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[doc_idx] += idf * (numerator / denominator)

        return scores

    def search(self, query: str, top_k: int = 10) -> list:
        scores = self.get_scores(query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(idx, float(scores[idx])) for idx in top_indices if scores[idx] > 0]


class RAGRetriever:
    """Hybrydowy retriever: FAISS (dense) + BM25 (sparse) + Reciprocal Rank Fusion."""
    def __init__(self, index_path: str, chunks_path: str, device):
        print("Inicjalizacja Hybrydowego RAGRetrievera (FAISS + BM25 + RRF)...")
        self.device = device
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=self.device)
        import faiss
        self.index = faiss.read_index(index_path)
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.doc_chunks = json.load(f)
        print(f"Załadowano {len(self.doc_chunks)} chunków wiedzy.")
        print(f"  Wymiar indeksu FAISS: {self.index.d}")
        print(f"  Liczba wektorów w indeksie: {self.index.ntotal}")

        self.bm25 = BM25(self.doc_chunks)
        print("BM25 załadowany pomyślnie.")

    def retrieve(self, query: str, top_k: int = 1, faiss_retrieve_k: int = 20,
                 bm25_retrieve_k: int = 20, rrf_k: int = 60, use_bm25: bool = True) -> dict:
        """Pobiera i łączy dokumenty z FAISS i BM25 za pomocą RRF.
        use_bm25=False pomija warstwę leksykalną — czysty ranking FAISS (do ablacji)."""
        q_text = f"query: {query}"
        query_embedding = self.embedding_model.encode([q_text], normalize_embeddings=True).astype(np.float32)
        _, faiss_indices = self.index.search(query_embedding, faiss_retrieve_k)

        faiss_ranking = []
        for idx in faiss_indices[0]:
            if idx != -1 and idx < len(self.doc_chunks):
                faiss_ranking.append(int(idx))

        bm25_ranking = []
        if use_bm25:
            bm25_results = self.bm25.search(query, top_k=bm25_retrieve_k)
            bm25_ranking = [idx for idx, _ in bm25_results]

        rrf_scores = {}
        for rank_idx, doc_idx in enumerate(faiss_ranking):
            rank = rank_idx + 1
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))
        for rank_idx, doc_idx in enumerate(bm25_ranking):
            rank = rank_idx + 1
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))

        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        hits = []
        context_parts = []
        for rank_idx, (doc_idx, score) in enumerate(sorted_rrf[:top_k]):
            chunk_text = self.doc_chunks[doc_idx]
            hits.append({
                "rank": rank_idx + 1,
                "chunk_idx": int(doc_idx),
                "rrf_score": round(float(score), 6),
                "chunk_text": chunk_text,
            })
            context_parts.append(chunk_text)

        return {
            "context_str": "\n---\n".join(context_parts),
            "hits": hits,
        }


def load_jsonl(file_path: str) -> list:
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_raw_question(user_content: str) -> str:
    """Wyodrębnia samo pytanie z pola 'user' (format: '...Pytanie: ...')."""
    match = re.search(r"Pytanie:\s*(.+)$", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return user_content.strip()


def extract_expected_context(user_content: str) -> str:
    """Wyodrębnia 'złoty standard' kontekstu z pola 'user' (między 'Kontekst:' a 'Pytanie:')."""
    match = re.search(r"Kontekst:\n(.+?)\n\nPytanie:", user_content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def compute_context_hit(expected_context: str, hits: list) -> dict:
    """Sprawdza czy oczekiwany kontekst pokrywa się z pobranym przez RAG (dopasowanie prefiksowe)."""
    if not expected_context or not hits:
        return {"context_hit": False, "best_match_rank": None, "match_type": "none"}

    expected_prefix = expected_context[:120].strip()

    for hit in hits:
        chunk = hit["chunk_text"]
        if expected_prefix in chunk or chunk[:120] in expected_context:
            return {
                "context_hit": True,
                "best_match_rank": hit["rank"],
                "match_type": "prefix",
            }
    return {"context_hit": False, "best_match_rank": None, "match_type": "none"}


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _REFUSAL_PATTERNS)


def get_split_indices(n_rows: int, seed: int = SEED, test_size: float = 0.1) -> dict:
    """Odtwarza podział train/val użyty w treningu.

    finetune.py robi `load_dataset('json', ...)` (kolejność z pliku), potem `.map()`
    (kolejność zachowana), a na końcu `train_test_split(test_size=0.1, seed=SEED)`.
    Ta sama liczba wierszy i to samo ziarno dają tę samą permutację, więc podział da się
    odtworzyć bez ładowania modelu.
    """
    from datasets import Dataset

    probe = Dataset.from_dict({"idx": list(range(n_rows))})
    parts = probe.train_test_split(test_size=test_size, seed=seed)
    return {"train": set(parts["train"]["idx"]), "val": set(parts["test"]["idx"])}


def sample_questions(dataset: list, num_questions: int, seed: int = SEED,
                     split: str = "all", question_type: str = "answerable",
                     refusal_quota: float = None) -> list:
    """Losuje pytania do testu.

    split: 'all' | 'train' | 'val' — z której puli losować (odtworzony podział z treningu).
    question_type: 'answerable' | 'refusal' | 'all' — odmowy są osobną klasą zachowania
    i mierzy się je metryką binarną, nie podobieństwem.

    refusal_quota: ułamek próbki, który mają stanowić odmowy — losowanie warstwowe zamiast
    prostego. Bez kwoty udział odmów zależy od składu zbioru (13,7–16,7% w naszych domenach),
    więc zbiorcze metryki trzech domen uśredniają się z różnymi wagami i nie są porównywalne
    wprost. Kwota wyrównuje te wagi.
    """
    if split not in {"all", "train", "val"}:
        raise ValueError(f"split musi być 'all' | 'train' | 'val', otrzymano {split!r}")
    if question_type not in {"answerable", "refusal", "all"}:
        raise ValueError(
            f"question_type musi być 'answerable' | 'refusal' | 'all', otrzymano {question_type!r}"
        )

    random.seed(seed)

    indexed = list(enumerate(dataset))
    if split != "all":
        wanted = get_split_indices(len(dataset), seed=seed)[split]
        indexed = [(i, item) for i, item in indexed if i in wanted]

    answerable = []
    refusals = []
    for i, item in indexed:
        item = dict(item)
        item["dataset_index"] = i
        is_ref = any(
            is_refusal(m["content"])
            for m in item["messages"]
            if m["role"] == "assistant"
        )
        if is_ref:
            refusals.append(item)
        else:
            answerable.append(item)

    print(f"Pula '{split}': {len(indexed)} / {len(dataset)} próbek datasetu")
    print(f"  merytorycznych: {len(answerable)}, odmów: {len(refusals)}")

    if refusal_quota is not None:
        if question_type != "all":
            raise ValueError(
                f"refusal_quota dzieli mieszaną pulę, więc wymaga question_type='all'; "
                f"otrzymano {question_type!r}."
            )
        if not 0.0 <= refusal_quota <= 1.0:
            raise ValueError(f"refusal_quota musi leżeć w [0, 1], otrzymano {refusal_quota!r}")

        n_refusal = round(num_questions * refusal_quota)
        n_answerable = num_questions - n_refusal
        # Niedobór w którejkolwiek warstwie po cichu zmieniłby kwotę, czyli to jedno,
        # co ten tryb ma gwarantować — dlatego błąd, nie ostrzeżenie.
        if len(refusals) < n_refusal or len(answerable) < n_answerable:
            raise ValueError(
                f"Pula '{split}' nie utrzyma kwoty {refusal_quota:.0%}: potrzeba "
                f"{n_refusal} odmów i {n_answerable} merytorycznych, dostępne "
                f"{len(refusals)} i {len(answerable)}."
            )

        sampled = random.sample(refusals, n_refusal) + random.sample(answerable, n_answerable)
        print(f"Wylosowano warstwowo: {n_answerable} merytorycznych + {n_refusal} odmów "
              f"= {num_questions} pytań, kwota {refusal_quota:.0%} (seed={seed})")
    else:
        if question_type == "answerable":
            pool = answerable
        elif question_type == "refusal":
            pool = refusals
        else:
            pool = sorted(answerable + refusals, key=lambda x: x["dataset_index"])

        n = min(num_questions, len(pool))
        sampled = random.sample(pool, n)
        print(f"Wylosowano ({question_type}): {n} pytań (seed={seed})")
        if n < num_questions:
            print(f"  UWAGA: pula ma tylko {len(pool)} pozycji, poproszono o {num_questions}")

    sampled.sort(key=lambda x: x["dataset_index"])

    return sampled


def get_system_message_from_dataset(dataset_path: str) -> str:
    """System message pobierany z pierwszej próbki datasetu (taki sam we wszystkich)."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    for msg in first["messages"]:
        if msg["role"] == "system":
            return msg["content"]
    return ""


def get_user_prefix_from_dataset(dataset_path: str) -> str:
    """Stała część bloku 'user' poprzedzająca 'Kontekst:' (np. 'Na podstawie poniższego
    kontekstu, odpowiedz na pytanie.'). W treningu jest identyczna w każdej próbce, więc
    prompt testowy musi ją odtworzyć — bez niej model dostaje inny format niż ten,
    na którym był dostrajany."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    for msg in first["messages"]:
        if msg["role"] == "user":
            i = msg["content"].find("Kontekst:")
            return msg["content"][:i] if i >= 0 else ""
    return ""


def build_prompt(question: str, context: str, system_message: str, tokenizer,
                 style: str = "chat_template", user_prefix: str = "") -> str:
    """Odtwarza prompt dokładnie tak, jak buduje go format_instruction w skryptach treningowych.

    style='llama3' → ręczny format Llama-3 (PLLuM); 'chat_template' → ręczny ChatML
    (Bielik/EuroLLM). Świadomie NIE używamy tokenizer.apply_chat_template — szablon Bielika
    dokleja na początku <s>, którego prompt treningowy nie zawiera, a tokenizer nie dodaje
    BOS samodzielnie. Dla EuroLLM wyjście szablonu jest identyczne z ręcznym ChatML."""
    user_content = f"{user_prefix}Kontekst:\n{context}\n\nPytanie: {question}"

    if style == "llama3":
        sys_part = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_message}<|eot_id|>\n"
            if system_message else "<|begin_of_text|>"
        )
        return (
            f"{sys_part}"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user_content}<|eot_id|>\n"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )

    sys_part = f"<|im_start|>system\n{system_message}<|im_end|>\n" if system_message else ""
    return (
        f"{sys_part}"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


class StopOnTokens(StoppingCriteria):
    def __init__(self, stop_token_ids):
        self.stop_token_ids = set(stop_token_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return input_ids[0][-1].item() in self.stop_token_ids


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512,
                      repetition_penalty: float = 1.05, no_repeat_ngram_size: int = None,
                      do_sample: bool = False) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_length = inputs["input_ids"].shape[1]

    stop_tokens = ["<|im_end|>", "<|eot_id|>", "</s>"]
    stop_token_ids = {tokenizer.eos_token_id}
    # convert_tokens_to_ids zwraca id tokenu <unk> dla tokenow spoza slownika, wiec sam
    # warunek tid >= 0 wpuszczal <unk> na liste stopu (Bielik i EuroLLM nie maja <|eot_id|>).
    vocab = tokenizer.get_vocab()
    for token in stop_tokens:
        if token in vocab:
            stop_token_ids.add(vocab[token])
    stop_token_ids = list(stop_token_ids - {None})
    stopping_criteria = StoppingCriteriaList([StopOnTokens(stop_token_ids)])

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_token_ids,
        stopping_criteria=stopping_criteria,
        repetition_penalty=repetition_penalty,
    )
    if do_sample:
        gen_kwargs["temperature"] = 0.1
        gen_kwargs["top_p"] = 1.0
    if no_repeat_ngram_size:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    response_tokens = outputs[0][input_length:]
    return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()


def calculate_similarity(text1: str, text2: str, sim_model, e5_prefix: bool = True) -> float:
    """Podobieństwo kosinusowe. e5_prefix dodaje wymagany przez multilingual-e5 przedrostek
    'query: ' po obu stronach (porównanie symetryczne) — bez niego embedder pracuje poza
    formatem wejścia, na którym był trenowany."""
    if not text1 or not text2:
        return 0.0
    if e5_prefix:
        text1 = f"query: {text1}"
        text2 = f"query: {text2}"
    emb1 = sim_model.encode([text1], convert_to_tensor=True)
    emb2 = sim_model.encode([text2], convert_to_tensor=True)
    return torch.nn.functional.cosine_similarity(emb1, emb2).item()


def _detect_domain(adapter_path: str) -> str:
    match = re.search(r"model_(uokik|rynek|opieka_v2|opieka)", adapter_path)
    if not match:
        raise ValueError(
            f"Nie można wykryć domeny ze ścieżki adaptera: {adapter_path!r} "
            f"(oczekiwano wzorca 'model_<uokik|rynek|opieka_v2|opieka>...' w nazwie). "
            f"Podaj domain jawnie w run_evaluation()."
        )
    return match.group(1)


def build_eval_cli(description: str, base_model: str, default_adapter: str,
                   output_dir: str) -> argparse.ArgumentParser:
    """Wspólny zestaw argumentów testowych dla wrapperów o ustalonej domenie (PLLuM).

    Domyślne wartości odtwarzają dotychczasowe zachowanie sterowane zmiennymi środowiskowymi,
    więc uruchomienie bez argumentów daje ten sam wynik co przed dodaniem CLI.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--base-model", default=base_model, help="Nazwa lub ścieżka modelu bazowego")
    parser.add_argument("--adapter-path", default=default_adapter, help="Ścieżka do adaptera LoRA")
    parser.add_argument("--num-questions", type=int, default=int(os.getenv("TEST_NUM_QUESTIONS", "100")))
    parser.add_argument("--output-dir", default=output_dir)
    parser.add_argument("--base-only", action="store_true",
                        help="Model bazowy bez adaptera LoRA — punkt odniesienia")
    parser.add_argument("--split", choices=["all", "train", "val"], default="val",
                        help="Pula pytań: odtworzony podział train/val z treningu")
    parser.add_argument("--question-type", choices=["answerable", "refusal", "all"],
                        default="all", help="Domyślnie cały zbiór walidacyjny, bez filtrowania")
    parser.add_argument("--refusal-quota", type=float, default=None,
                        help="Stały udział odmów w próbce, np. 0.15 — losowanie warstwowe")
    parser.add_argument("--no-rag", action="store_true",
                        help="Bez retrievalu — kształt promptu zachowany, kontekst zastąpiony placeholderem")
    parser.add_argument("--no-bm25", action="store_true",
                        help="Wyszukiwanie samym FAISS, bez warstwy leksykalnej i fuzji RRF (ablacja)")
    parser.add_argument("--sample", action="store_true",
                        help="Generacja losowa; domyślnie zachłanna i deterministyczna")
    parser.add_argument("--run-tag", default=None, help="Etykieta doklejana do nazwy pliku wyników")
    return parser


def resolve_adapter(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """Zwraca ścieżkę adaptera albo None dla --base-only; przerywa, gdy katalog nie istnieje."""
    if args.base_only:
        return None
    if not os.path.isdir(args.adapter_path):
        parser.error(
            f"Adapter LoRA nie istnieje: {args.adapter_path}\n"
            f"Ustaw PLLUM_NEW_ADAPTER_PATH albo podaj --adapter-path wskazujący na istniejący katalog adaptera."
        )
    return args.adapter_path


def run_evaluation(
    base_model_name: str,
    adapter_path: str = None,
    output_dir: str = None,
    domain: str = None,
    num_questions: int = 100,
    set_pad_to_eos: bool = True,
    extra_model_kwargs: dict = None,
    prompt_style: str = "chat_template",
    use_reranker: bool = True,
    reranker_model: str = DEFAULT_RERANKER,
    top_k_retriever: int = 1,
    faiss_top_k: int = 5,
    repetition_penalty: float = 1.05,
    no_repeat_ngram_size: int = None,
    split: str = "val",
    question_type: str = "all",
    refusal_quota: float = None,
    use_rag: bool = True,
    use_bm25: bool = True,
    do_sample: bool = False,
    e5_prefix: bool = True,
    no_context_placeholder: str = "brak",
    max_new_tokens: int = 512,
    run_tag: str = None,
) -> str:
    """adapter_path=None uruchamia model bazowy bez LoRA (punkt odniesienia).
    use_rag=False wstawia w miejsce kontekstu placeholder, zachowując kształt promptu."""
    if output_dir is None:
        raise ValueError("output_dir jest wymagany.")
    if domain is None:
        if adapter_path is None:
            raise ValueError(
                "Bez adaptera nie da się wykryć domeny — podaj domain='uokik'|'rynek'|'opieka_v2'."
            )
        domain = _detect_domain(adapter_path)

    dataset_path = os.path.join(
        PROJECT_ROOT, "Dastaset_pipeline", "4.dataset", "output",
        "jsonl_with_context", f"dataset_{domain}_with_ctx.jsonl",
    )
    faiss_index_path = os.path.join(PROJECT_ROOT, "RAG_NEW", domain, "preprocessing_faiss_index.bin")
    doc_chunks_path = os.path.join(PROJECT_ROOT, "RAG_NEW", domain, "preprocessing_doc_chunks.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używane urządzenie: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    system_message = get_system_message_from_dataset(dataset_path)
    user_prefix = get_user_prefix_from_dataset(dataset_path)
    print(f"\nSystem message (pierwsze 100 znaków): {system_message[:100]}...")
    print(f"Prefiks bloku user: {user_prefix!r}")

    rag_retriever = RAGRetriever(index_path=faiss_index_path, chunks_path=doc_chunks_path, device=device)

    reranker = None
    if use_reranker and use_rag:
        if PROJECT_ROOT not in sys.path:
            sys.path.append(PROJECT_ROOT)
        try:
            from RAG_NEW.cross_encoder.reranker import CrossEncoderReranker
            reranker = CrossEncoderReranker(model_name=reranker_model, device=device)
        except Exception as e:
            print(f"Błąd ładowania CrossEncoderRerankera: {e}\nKontynuacja bez rerankera...")
            reranker = None

    print(f"\nŁadowanie tokenizera: {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    if set_pad_to_eos and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"pad_token: {repr(tokenizer.pad_token)} (id={tokenizer.pad_token_id})")
    print(f"eos_token: {repr(tokenizer.eos_token)} (id={tokenizer.eos_token_id})")

    print(f"\nŁadowanie modelu bazowego: {base_model_name}...")
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model_kwargs = dict(
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    if extra_model_kwargs:
        model_kwargs.update(extra_model_kwargs)

    base_model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)

    if adapter_path:
        print(f"Ładowanie adaptera LoRA z: {adapter_path}...")
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        print("Tryb bazowy: bez adaptera LoRA — punkt odniesienia dla fine-tuningu.")
        model = base_model
    model.eval()
    print("Model gotowy.\n")

    # Reuse embeddera już załadowanego przez RAGRetriever zamiast ładować drugą kopię do pamięci
    similarity_model = rag_retriever.embedding_model

    print(f"\nwczytywanie datasetu: {dataset_path}")
    dataset = load_jsonl(dataset_path)
    print(f"laczenie probek w datasecie: {len(dataset)}")

    test_samples = sample_questions(
        dataset, num_questions, split=split, question_type=question_type,
        refusal_quota=refusal_quota
    )
    print()

    results_list = []
    similarities = []
    context_hits = []

    for i, sample in enumerate(tqdm(test_samples, desc="Testowanie RAG"), 1):
        messages = sample.get("messages", [])
        user_content = next((m["content"] for m in messages if m["role"] == "user"), "").strip()
        expected_answer = next((m["content"] for m in messages if m["role"] == "assistant"), "").strip()

        if not user_content or not expected_answer:
            continue

        raw_question = extract_raw_question(user_content)
        expected_context = extract_expected_context(user_content)

        if use_rag:
            retrieval_k = faiss_top_k if (use_reranker and reranker) else top_k_retriever
            rag_result = rag_retriever.retrieve(raw_question, top_k=retrieval_k,
                                                use_bm25=use_bm25)
            hits = rag_result["hits"]

            if use_reranker and reranker:
                reranked_hits = reranker.rerank(raw_question, hits, top_k=top_k_retriever)
                if reranked_hits:
                    retrieved_context_str = "\n---\n".join([h["chunk_text"] for h in reranked_hits])
                    final_hits = reranked_hits
                else:
                    retrieved_context_str = ""
                    final_hits = []
            else:
                retrieved_context_str = rag_result["context_str"]
                final_hits = hits

            hit_info = compute_context_hit(expected_context, final_hits)
            context_hits.append(hit_info["context_hit"])
        else:
            # Kształt promptu zostaje taki jak w treningu — model nigdy nie widział wejścia
            # bez bloku 'Kontekst:'. Mierzymy brak wiedzy, a nie szok formatu.
            hits = []
            final_hits = []
            retrieved_context_str = no_context_placeholder
            hit_info = {"context_hit": None, "best_match_rank": None, "match_type": "no_rag"}

        prompt = build_prompt(raw_question, retrieved_context_str, system_message, tokenizer,
                              style=prompt_style, user_prefix=user_prefix)
        generated = generate_response(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            do_sample=do_sample,
        )
        similarity = calculate_similarity(
            generated, expected_answer, similarity_model, e5_prefix=e5_prefix
        )
        similarities.append(similarity)

        results_list.append({
            "question_id": i,
            "dataset_index": sample.get("dataset_index"),
            "raw_question": raw_question,
            "expected_context": expected_context,
            "rag_hits": hits,
            "rag_final_hits": final_hits,
            "retrieved_context": retrieved_context_str,
            "rag_context_hit": hit_info["context_hit"],
            "rag_best_match_rank": hit_info["best_match_rank"],
            "rag_match_type": hit_info["match_type"],
            "expected_answer": expected_answer,
            "generated_answer": generated,
            "generated_is_refusal": is_refusal(generated),
            "expected_is_refusal": is_refusal(expected_answer),
            "similarity_score": round(similarity, 4),
        })

    avg_similarity = float(np.mean(similarities)) if similarities else 0.0
    rag_precision = float(np.mean(context_hits)) if context_hits else None
    n_hits = sum(context_hits) if context_hits else 0
    refusal_rate = (
        float(np.mean([r["generated_is_refusal"] for r in results_list])) if results_list else 0.0
    )

    warunek = (
        f"{'dostrojony' if adapter_path else 'bazowy'} / "
        f"{'RAG' if use_rag else 'bez RAG'} / pula '{split}'"
    )
    print(f"\n--- Podsumowanie ({domain} | {warunek}) ---")
    print(f"Przetestowano pytań:                {len(results_list)}")
    print(f"Średnie podobieństwo semantyczne:   {avg_similarity:.4f}")
    print(f"Odsetek odmów w wygenerowanych:     {refusal_rate:.4f}")
    if rag_precision is not None:
        print(f"RAG Precision@{top_k_retriever}:             {rag_precision:.4f}  ({n_hits}/{len(context_hits)} trafień)")
    else:
        print("RAG Precision:                      n/d (tryb bez RAG)")

    final_result = {
        "metadata": {
            "test_type": "RAG_EVALUATION",
            "run_tag": run_tag,
            "model_tested": adapter_path,
            "is_base_model": adapter_path is None,
            "split": split,
            "question_type": question_type,
            "refusal_quota": refusal_quota,
            "use_rag": use_rag,
            "use_bm25": use_bm25,
            "do_sample": do_sample,
            "max_new_tokens": max_new_tokens,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "e5_prefix": e5_prefix,
            "user_prefix": user_prefix,
            "base_model": base_model_name,
            "dataset_questions": dataset_path,
            "faiss_index": faiss_index_path,
            "doc_chunks_path": doc_chunks_path,
            "top_k_retriever": top_k_retriever,
            "use_reranker": use_reranker and reranker is not None,
            "reranker_model": reranker_model if (use_reranker and reranker is not None) else None,
            "faiss_top_k": faiss_top_k if (use_reranker and reranker is not None) else None,
            "num_questions": len(results_list),
            "avg_similarity_score": round(avg_similarity, 4),
            "rag_precision_at_k": round(rag_precision, 4) if rag_precision is not None else None,
            "rag_hits_count": n_hits,
            "refusal_rate": round(refusal_rate, 4),
            "seed": SEED,
            "timestamp": datetime.now().isoformat(),
        },
        "results": results_list,
    }

    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"_{run_tag}" if run_tag else ""
    output_file = os.path.join(output_dir, f"test_{domain}_rag{tag}_{timestamp}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(final_result, f, ensure_ascii=False, indent=4)

    print(f"\nWyniki rag zapisano w: {output_file}")
    return output_file
