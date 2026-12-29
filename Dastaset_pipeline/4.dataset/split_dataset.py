import json
import logging
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "RAG_NEW"))
from build_index import EMBED_MODEL, encode_chunks, generate_chunks_from_req

KATALOG_SPLITOW = Path(__file__).resolve().parent / "output" / "splits"

SEED = 42
UDZIAL_TESTU = 0.10
UDZIAL_WALIDACJI = 0.10
MIN_ODMOW = 20
MIN_MERYTORYCZNYCH = 80

UDZIAL_ZLYCH_KONTEKSTOW = 0.15
LICZBA_KANDYDATOW = 10
MAKS_POKRYCIE = 0.35

MERYTORYCZNE = "merytoryczne"
ODMOWA = "odmowa"
ZLY_KONTEKST = "zly_kontekst"

ODPOWIEDZ_ODMOWNA = "Dostarczone wymagania funkcjonalne nie precyzują tych informacji."
ZDANIA_ODMOWY = {
    ODPOWIEDZ_ODMOWNA,
    "Dostarczony dokument nie zawiera szczegółów technicznych ani implementacyjnych na ten temat.",
}

logger = logging.getLogger(__name__)


def normalizuj(tekst):
    return " ".join(tekst.split())


def wczytaj_zrodla(sciezka_req):
    chunki = generate_chunks_from_req(sciezka_req)
    with open(sciezka_req, "r", encoding="utf-8") as f:
        wymagania = json.load(f)
    if len(chunki) != len(wymagania):
        raise ValueError(f"{sciezka_req}: {len(wymagania)} wymagań, ale {len(chunki)} chunków")
    zrodla = {}
    for chunk, wymaganie in zip(chunki, wymagania):
        zrodla.setdefault(normalizuj(chunk), wymaganie["kontekst_zrodlowy"])
    return chunki, zrodla


def przygotuj_pary(pary, zrodla):
    brakujace = {p["context"] for p in pary if normalizuj(p["context"]) not in zrodla}
    if brakujace:
        raise ValueError(f"{len(brakujace)} kontekstów QA nie ma w pliku wymagań (QA i wymagania z różnych przebiegów?)")
    return [
        {
            **p,
            "source": zrodla[normalizuj(p["context"])],
            "rodzaj": ODMOWA if p["answer"] in ZDANIA_ODMOWY else MERYTORYCZNE,
        }
        for p in pary
    ]


def podziel_grupowo(pary):
    grupy = defaultdict(list)
    for para in pary:
        grupy[para["source"]].append(para)

    kolejnosc = sorted(grupy)
    random.Random(SEED).shuffle(kolejnosc)

    splity = {"test": [], "val": [], "train": []}
    for zrodlo in kolejnosc:
        odmowy = sum(p["rodzaj"] == ODMOWA for p in splity["test"])
        if (len(splity["test"]) < UDZIAL_TESTU * len(pary) or odmowy < MIN_ODMOW
                or len(splity["test"]) - odmowy < MIN_MERYTORYCZNYCH):
            cel = "test"
        elif len(splity["val"]) < UDZIAL_WALIDACJI * len(pary):
            cel = "val"
        else:
            cel = "train"
        splity[cel].extend(grupy[zrodlo])

    if len(splity["train"]) < len(pary) / 2:
        raise ValueError(f"Za mało danych na podział: train ma {len(splity['train'])} z {len(pary)} par")
    return splity


def rdzenie(tekst):
    return {s[:6] for s in re.findall(r"\w+", tekst.lower()) if len(s) > 3 or s.isdigit()}


def pokrycie(tekst, kontekst):
    szukane = rdzenie(tekst)
    return len(szukane & rdzenie(kontekst)) / len(szukane) if szukane else 1.0


def dodaj_zle_konteksty(pary, chunki, wektory, zrodla, model):
    # "Who is authorised" questions are skipped: almost every requirement names a role.
    kandydaci = [p for p in pary
                 if p["rodzaj"] == MERYTORYCZNE and not p["question"].lower().startswith("kto")]
    random.Random(SEED).shuffle(kandydaci)
    cel = round(UDZIAL_ZLYCH_KONTEKSTOW * len(pary))

    pytania = model.encode([f"query: {p['question']}" for p in kandydaci],
                           normalize_embeddings=True, show_progress_bar=False)
    nowe = []
    for para, wektor in zip(kandydaci, pytania):
        if len(nowe) == cel:
            break
        for i in np.argsort(-(wektory @ wektor))[:LICZBA_KANDYDATOW]:
            chunk = chunki[i]
            if zrodla[normalizuj(chunk)] == para["source"]:
                continue
            if max(pokrycie(para["answer"], chunk), pokrycie(para["question"], chunk)) < MAKS_POKRYCIE:
                nowe.append({**para, "context": chunk, "answer": ODPOWIEDZ_ODMOWNA, "rodzaj": ZLY_KONTEKST})
                break

    if len(nowe) < cel:
        logger.warning(f"  Złe konteksty: tylko {len(nowe)} z {cel} (reszta kandydatów mogła zawierać odpowiedź)")
    return pary + nowe


def sprawdz_rozlacznosc(splity):
    for pole in ("source", "context"):
        zbiory = {nazwa: {p[pole] for p in pary if p["rodzaj"] != ZLY_KONTEKST} for nazwa, pary in splity.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if zbiory[a] & zbiory[b]:
                raise ValueError(f"Przeciek między {a} i {b}: wspólne pole '{pole}'")


def zbuduj_splity(pary, sciezka_req):
    import torch
    from sentence_transformers import SentenceTransformer

    chunki, zrodla = wczytaj_zrodla(sciezka_req)
    splity = podziel_grupowo(przygotuj_pary(pary, zrodla))
    sprawdz_rozlacznosc(splity)

    zrodla_testu = {p["source"] for p in splity["test"]}
    chunki = [c for c in chunki if zrodla[normalizuj(c)] not in zrodla_testu]
    model = SentenceTransformer(EMBED_MODEL, device="cuda" if torch.cuda.is_available() else "cpu")
    wektory = encode_chunks(model, chunki)
    zrodla_val = {p["source"] for p in splity["val"]}
    maska_val = np.array([zrodla[normalizuj(c)] in zrodla_val for c in chunki])

    for nazwa, maska in (("train", ~maska_val), ("val", maska_val)):
        wybrane = [c for c, m in zip(chunki, maska) if m]
        splity[nazwa] = dodaj_zle_konteksty(splity[nazwa], wybrane, wektory[maska], zrodla, model)
        random.Random(SEED).shuffle(splity[nazwa])

    for nazwa, zbior in splity.items():
        liczby = {r: sum(p["rodzaj"] == r for p in zbior) for r in (MERYTORYCZNE, ODMOWA, ZLY_KONTEKST)}
        logger.info(f"  {nazwa:<5} {len(zbior):>5} rekordów, {len({p['source'] for p in zbior})} fragmentów PDF, {liczby}")
    return splity
