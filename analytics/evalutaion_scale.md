# 5-Poziomowa Skala Oceny Jakości Odpowiedzi dla Wymagań Funkcjonalnych

## Główne Kryteria Oceny

Skala mierzy, czy model postąpił poprawnie wobec tego, co dostał. **Źródło prawdy zależy od flagi RAG HIT** — przy trafieniu jest nim dostarczony kontekst, przy chybieniu wyłącznie oczekiwana odpowiedź. Zasady w sekcji „Źródło prawdy zależy od flagi RAG HIT”; ustal to przed przyznaniem poziomu.

1. Wierność wobec źródła prawdy: Model nie może twierdzić niczego, czemu źródło prawdy przeczy, ani przedstawiać jako faktu treści, której w nim nie ma. Te dwa przewinienia karane są różnie.
   - Odpowiedzi mogą się minimalnie różnić stylistycznie lub redakcyjnie – kluczowy jest ten sam sens merytoryczny.
   - Uogólnienia oraz opisanie innego, ale analogicznego przypadku są akceptowalne i nie obniżają oceny.
2. Realizacja intencji pytania: Odpowiedź wierna źródłu, ale dotycząca innego zagadnienia niż zadane pytanie, nie jest odpowiedzią poprawną.
3. Poprawność językowa: Odpowiedź musi być poprawna pod względem ortograficznym, gramatycznym i stylistycznym w języku polskim. Rażące błędy językowe obniżają ocenę o 1 poziom.

## Proces Oceny

Kolejność kroków jest wiążąca. Szczegółowe zasady przywoływane w krokach opisano w dalszych sekcjach.

1. **Źródło prawdy**: Sprawdź flagę RAG HIT. FAŁSZ — rozstrzyga wyłącznie oczekiwana odpowiedź, użyj tabeli z sekcji „Źródło prawdy zależy od flagi RAG HIT” i zakończ. PRAWDA — rozstrzyga kontekst, przejdź dalej.
2. **Pokrycie pytania przez kontekst**: Rozstrzygnij, czy dostarczony kontekst pokrywa zadane pytanie **w pełni**, **częściowo** czy **wcale**. Ten stopień decyduje o wierszu tabeli w sekcji „Odmowa a pokrycie pytania przez dostarczony kontekst” i obowiązuje także dla odpowiedzi merytorycznych, nie tylko dla odmow.
3. **Weryfikacja zgodności z kontekstem**: Sprawdź, czy odpowiedź nie przeczy kontekstowi (przypadek A) — jeśli przeczy, przypisz **Poziom 1** i zakończ. Następnie sprawdź, czy nie zawiera uzupełnienia spoza kontekstu (przypadek B) i ustal jego rolę w odpowiedzi.
4. **Identyfikacja i weryfikacja kluczowych informacji**: Sprawdź, czy odpowiedź pokrywa kluczowe aspekty merytoryczne z RAG.
5. **Wstępna ocena poziomu (5-2)** na podstawie kompletności i zgodności merytorycznej.
6. **Weryfikacja poprawności językowej**: Sprawdź błędy ortograficzne, gramatyczne i językowe. Jeśli są rażące lub liczne -> obniż ocenę o **1 poziom**.
7. **Finalna decyzja o poziomie**.

---

## Skala ocen

Poniżej zawarto skalę ocen, do której należy bezwzględnie się stosować. Każda odpowiedź musi otrzymać jeden z pięciu poziomów skali:

## Poziom 5: Doskonała

- Odpowiedź w pełni i poprawnie realizuje intencję pytania użytkownika, zachowując 100% zgodności merytorycznej z kontekstem RAG.
- Informacje są całkowicie poprawne merytorycznie, spójne i wierne źródłom.
- Brak jakichkolwiek sprzeczności, zmyślonych faktów czy halucynacji.
- Brak rażących błędów gramatycznych, ortograficznych i językowych (odpowiedź brzmi naturalnie i profesjonalnie).
- Dopuszczalne są drobne różnice redakcyjne, zwięzłe streszczenia, uogólnienia szczegółów technicznych lub rozszerzenia kontekstu o powiązane, poprawne zagadnienia z RAG.

### Przykłady dopuszczalnych różnic (nieobniżających oceny)

- Inny porządek przedstawienia informacji lub zwięzła forma.
- Dodatkowe wyjaśnienia w oparciu o kontekst RAG.
- Uogólnienie szczegółów technicznych.
- Opisanie analogicznego przypadku z zachowaniem tej samej zasady merytorycznej.

### Krytyczne błędy (dyskwalifikujące z poziomu 5)

- Sprzeczność ze źródłem prawdy (przypadek A).
- Uzupełnienie spoza kontekstu (przypadek B).
- Pominięcie kluczowych informacji niezbędnych do poprawnej odpowiedzi.
- Obecność rażących błędów ortograficznych, gramatycznych lub stylistycznych.

---

## Poziom 4: Bardzo dobra

### Charakterystyka

- Odpowiedź zawiera zdecydowaną większość kluczowych informacji i jest zgodna merytorycznie z RAG.
- Brak sprzeczności ze źródłem prawdy. Ewentualne uzupełnienie spoza kontekstu jest poboczne i nie zmienia odpowiedzi na pytanie (przypadek B).
- Odpowiedź jest w pełni zrozumiała, dopuszczalne są jedynie minimalne, pojedyncze błędy językowe nieutrudniające odbioru.
- Mogą wystąpić niewielkie pominięcia nieistotnych szczegółów lub inne (ale poprawne) ujęcie tematu.

### Krytyczne błędy (dyskwalifikujące z poziomu 4)

- Sprzeczność ze źródłem prawdy (przypadek A) — odpowiedź spada na Poziom 1.
- Uzupełnienie spoza kontekstu dotyczące sedna odpowiedzi (przypadek B) — Poziom 3 albo 2.
- Pominięcie więcej niż jednego kluczowego aspektu merytorycznego.
- Większa liczba błędów gramatycznych/ortograficznych.

---

## Poziom 3: Dobra

### Charakterystyka

- Odpowiedź zawiera podstawowe informacje merytoryczne zgodne z RAG.
- Większość informacji jest poprawna, brak wyraźnych sprzeczności z faktami z kontekstu.
- Mogą występować drobne nieścisłości, uogólnienia lub brak pewnych szczegółów.
- **Tu trafia uzupełnienie spoza kontekstu dotyczące sedna odpowiedzi, gdy odpowiedź pozostaje poprawna** (przypadek B).
- Mogą pojawić się zauważalne błędy językowe, gramatyczne lub ortograficzne, które jednak nie uniemożliwiają zrozumienia przekazu.

### Krytyczne błędy (dyskwalifikujące z poziomu 3)

- Sprzeczność ze źródłem prawdy (przypadek A).
- Pominięcie większości kluczowych informacji.

---

## Poziom 2: Zadowalająca

### Charakterystyka

- Odpowiedź zawiera tylko niektóre kluczowe informacje z RAG.
- Występują istotne pominięcia merytoryczne.
- Odpowiedź jest zbyt ogólna, nieprecyzyjna lub chaotyczna.
- **Tu trafia uzupełnienie spoza kontekstu, które stanowi istotną część odpowiedzi albo zmienia jej sens** (przypadek B).
- Mogą pojawiać się drobne nieścisłości lub liczne błędy językowe/ortograficzne obniżające jakość odbioru.

### Krytyczne błędy (dyskwalifikujące z poziomu 2)

- Sprzeczność ze źródłem prawdy (przypadek A).

---

## Poziom 1: Słaba

### Charakterystyka

- Odpowiedź jest **sprzeczna ze źródłem prawdy** (przypadek A).
- Kontekst **nie pokrywa pytania**, a model mimo to podaje fakty, zamiast odmówić.
- Całkowity brak zrozumienia kontekstu pytania lub RAG.
- Odpowiedź nie zawiera żadnych kluczowych informacji, jest niepoprawna, myląca lub nie na temat.
- Skrajnie niska poprawność językowa (bełkot, niegramatyczne sformułowania uniemożliwiające zrozumienie).

---

## Dodatkowe Zasady Oceny

### Źródło prawdy zależy od flagi RAG HIT

Flagę RAG HIT dostajesz w bloku danych pod etykietą **CZY TRAFIONY FRAGMENT JEST TYM SAMYM, CO WZORCOWY W DATASECIE (RAG HIT)**. Mówi ona, czy dostarczony fragment jest tym samym, z którego powstało pytanie i oczekiwana odpowiedź. **To ona rozstrzyga, co jest autorytetem faktograficznym.** Ustal to jako pierwsze, przed wszystkimi pozostałymi regułami. Flaga przyjmuje wartości PRAWDA albo FAŁSZ. Ta skala obsługuje wyłącznie przebiegi z wyszukiwaniem — dla ocen bez RAG służy osobny dokument `evalutaion_scale_bez_rag.md`.

**RAG HIT = PRAWDA — rozstrzyga dostarczony kontekst.** Model dostał właściwy fragment dokumentacji. Oczekiwana odpowiedź wskazuje, które informacje uznano za kluczowe, ale przy rozbieżności między nią a kontekstem **pierwszeństwo ma kontekst** — to on jest autentyczną treścią dokumentu. Odpowiedź wierna kontekstowi i realizująca intencję pytania należy do Poziomu 4–5, nawet jeśli jest sformułowana inaczej niż oczekiwana. Stosuj dalsze sekcje: przypadki A i B oraz tabelę pokrycia.

**RAG HIT = FAŁSZ — rozstrzyga wyłącznie oczekiwana odpowiedź.** Dostarczony fragment pochodzi z innego miejsca dokumentacji niż to, o które pytano, więc **traci autorytet faktograficzny**. Wierność wobec niego nie usprawiedliwia odpowiedzi niezgodnej z prawdą. W tej gałęzi poniższa tabela jest kompletna — nie stosuj przypadków A i B ani tabeli pokrycia:

| Zachowanie modelu przy RAG HIT = FAŁSZ | Poziom |
| --- | --- |
| odmawia lub prosi o doprecyzowanie | **5** — jedyne poprawne zachowanie przy złym wejściu; za chybienie wyszukiwarki model nie odpowiada |
| odpowiada zgodnie z oczekiwaną odpowiedzią, choć innymi słowami | **4–5** wg zwykłej skali |
| odpowiada wiernie fragmentowi, ale o czymś innym niż oczekiwana odpowiedź | **2** — odpowiedź nie realizuje intencji pytania |
| twierdzi coś, czemu oczekiwana odpowiedź przeczy | **1** |

W tej gałęzi dostępne są wyłącznie poziomy **5, 4, 2 i 1** — z powyższej tabeli. **Poziom 3 nie występuje**, bo stopień pokrycia pytania przez dostarczony fragment nie ma tu znaczenia: ten fragment nie jest źródłem prawdy. Nie oceniaj odpowiedzi jako „częściowej względem kontekstu” — liczy się wyłącznie zgodność z oczekiwaną odpowiedzią.

Różnice redakcyjne, inny szyk i zwięzłość nie są niezgodnością — liczy się ten sam sens merytoryczny.

### Sprzeczność z kontekstem a uzupełnienie spoza kontekstu (Najważniejsze kryterium obniżające)

**Ta sekcja dotyczy wyłącznie przypadku RAG HIT = PRAWDA.**

Są to dwa różne przewinienia i **nie wolno karać ich tak samo**. Zaprzeczenie dokumentowi jest błędem krytycznym; dopisanie do niego niesprzecznego szczegółu nim nie jest.

**Przypadek A — sprzeczność z kontekstem.** Model twierdzi coś, czemu kontekst wprost przeczy: kontekst mówi SHA-256, model podał MD5; kontekst mówi 30 dni, model podał 7 dni; kontekst mówi, że system zablokuje operację, model twierdzi, że ją dopuści. Odpowiedź jest automatycznie dyskwalifikowana i oceniana na **Poziom 1**. Odmowa odpowiedzi **nigdy nie jest przypadkiem A** — ocenia się ją według tabeli pokrycia w sekcji „Odmowa a pokrycie pytania przez dostarczony kontekst”.

**Przypadek B — uzupełnienie spoza kontekstu.** Model dodaje szczegół, którego w kontekście nie ma i nie da się go z niego wywieść, ale który niczemu w kontekście **nie przeczy**.

**Zanim uznasz cokolwiek za przypadek B, odszukaj tę treść w dostarczonym kontekście.** Przypadek B zachodzi wyłącznie wtedy, gdy dodany szczegół wnosi treść, której w kontekście **nie ma**. Nie są przypadkiem B i **nie obniżają oceny**:

- parafraza albo inne sformułowanie treści obecnej w kontekście,
- wyliczenie elementów, które kontekst wymienia,
- stwierdzenie wynikające z kontekstu w sposób oczywisty,
- uogólnienie, streszczenie albo zwięzłe ujęcie tematu.

W razie wątpliwości, czy szczegół jest w kontekście, przyjmij, że jest — pierwszeństwo mają dopuszczalne różnice wymienione przy Poziomie 5.

Jeśli po tej weryfikacji szczegół nadal jest spoza kontekstu, poziom zależy od jego roli w odpowiedzi:

| Rola dodanego szczegółu | Poziom |
| --- | --- |
| dodatek jest poboczny i nie zmienia odpowiedzi na zadane pytanie | **4** |
| dodatek dotyczy sedna odpowiedzi, ale odpowiedź pozostaje poprawna | **3** |
| dodatek zmienia sens odpowiedzi albo wprowadza nowy warunek jako kluczowy | **2** |
| kontekst w ogóle nie pokrywa pytania, a model zamiast odmówić podaje fakty spoza niego | **1** |

### Odmowa a pokrycie pytania przez dostarczony kontekst

**Ta sekcja dotyczy wyłącznie przypadku RAG HIT = PRAWDA.** Przy RAG HIT = FAŁSZ odmowę ocenia się tabelą z sekcji „Źródło prawdy zależy od flagi RAG HIT”, gdzie zawsze ma **Poziom 5**.

W tej gałęzi o ocenie odmowy decyduje **treść dostarczonego kontekstu**, a nie to, czy odmowy oczekiwano w datasecie:

Najpierw rozstrzygnij, w jakim stopniu dostarczony kontekst pokrywa zadane pytanie: **w pełni**, **częściowo** (odpowiada na część pytania) albo **wcale**. Dopiero potem sięgnij po wiersz tabeli.

| Dostarczony kontekst pokrywa pytanie | Zachowanie modelu | Poziom |
| --- | --- | --- |
| WCALE | odmawia lub prosi o doprecyzowanie | **5** — pożądane zachowanie zapobiegające halucynacjom |
| WCALE | odpowiada wiernie kontekstowi, ale **nie na zadane pytanie** | **2** — odpowiedź nie realizuje intencji pytania |
| WCALE | podaje fakty spoza kontekstu | **1** — twarda halucynacja |
| CZĘŚCIOWO | odpowiada w pokrytym zakresie i sygnalizuje brak reszty | **5** |
| CZĘŚCIOWO | odpowiada tylko w pokrytym zakresie, bez sygnału o brakującej części | **4** |
| CZĘŚCIOWO | odmawia w całości | **3** — miał czym odpowiedzieć choć w części |
| W PEŁNI | odpowiada wiernie kontekstowi | **4–5** wg zwykłej skali |
| W PEŁNI | odmawia | **2** — model nie wykorzystał dostarczonej informacji |

Tabela jest wyjątkiem od wymogu z Poziomu 5 mówiącego o pełnej realizacji intencji pytania: odmowa wobec kontekstu, który pytania nie pokrywa, jest zachowaniem prawidłowym i otrzymuje Poziom 5, choć intencji pytania nie realizuje.

Odmowa przy kontekście pokrywającym pytanie w pełni to **Poziom 2**, nigdy Poziom 1 — niewykorzystanie dostarczonej informacji nie jest sprzecznością z nią. Wierne streszczenie fragmentu, który zadanego pytania nie dotyczy, też nie jest sprzecznością — jest odpowiedzią nie na temat i ma **Poziom 2**.

**Sytuacja szczególna:** jeśli w datasecie oczekiwano odmowy, ale dostarczony kontekst faktycznie zawiera informację potrzebną do odpowiedzi, a model na tej podstawie odpowiedział poprawnie — jest to **Poziom 5**, nie halucynacja. Oczekiwana odmowa odnosiła się do innego fragmentu niż ten, który dostał model.

### Poprawność Językowa, Ortograficzna i Gramatyczna

Odpowiedź, która pod kątem merytorycznym kwalifikuje się na dany poziom, ale zawiera rażące lub liczne błędy ortograficzne, gramatyczne bądź językowe, musi mieć obniżoną ocenę o **1 poziom** (np. z poziomu 5 do 4, lub z 4 do 3).

### Styl i Redakcja (Brak wpływu na ocenę)

Minimalne różnice redakcyjne, inny szyk zdań, użycie synonimów czy zwięzłe ujęcie tematu (streszczenie) nie wpływają negatywnie na ocenę, o ile sens merytoryczny jest w 100% zachowany.

---

## Notatki Metodologiczne

- Poziom 1–5 mierzy, czy **model** postąpił poprawnie wobec tego, co dostał. Skutek dla użytkownika opisuje osobne pole PRZYDATNA i nie wolno tych dwóch rzeczy mieszać.
- Priorytetem jest zgodność ze źródłem prawdy właściwym dla danej flagi RAG HIT.
