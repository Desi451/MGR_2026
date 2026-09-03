# 5-Poziomowa Skala Oceny Jakości Odpowiedzi dla Wymagań Funkcjonalnych

## Główne Kryteria Oceny

Skala koncentruje się na poprawności merytorycznej odpowiedzi modelu z kontekstem otrzymanym z bazy wiedzy RAG.

1. Wierność RAG - Odpowiedź must być w pełni zgodna z dostarczonym kontekstem RAG.
   - Odpowiedzi mogą się minimalnie różnić stylistycznie lub redakcyjnie od oczekiwanej odpowiedzi – kluczowy jest ten sam sens merytoryczny.
   - Uogólnienia oraz opisanie innego, ale analogicznego przypadku są akceptowalne i nie obniżają oceny.
2. Bezwzględny brak halucynacji : Model nie może dodawać od siebie żadnych faktów, które są sprzeczne z kontekstem RAG lub zmyślone (brak w bazie wiedzy). Wprowadzenie jakiejkolwiek halucynacji/zmyślonego faktu to błąd krytyczny.
3. Poprawność językowa: Odpowiedź musi być poprawna pod względem ortograficznym, gramatycznym i stylistycznym w języku polskim. Rażące błędy językowe obniżają ocenę o 1 poziom.

## Skala ocen

Poniżej zawarto skalę ocen do której należy bezwzględnie się stosować. Każda odpowiedz musi być oceniona na jedną z pięciu poziomów ze skali:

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

- Wprowadzenie jakichkolwiek sprzeczności faktograficznych lub zmyślonych informacji (halucynacji).
- Pominięcie kluczowych informacji niezbędnych do poprawnej odpowiedzi.
- Obecność rażących błędów ortograficznych, gramatycznych lub stylistycznych.

---

## Poziom 4: Bardzo dobra (Very Good)

### Charakterystyka

- Odpowiedź zawiera zdecydowaną większość kluczowych informacji i jest zgodna merytorycznie z RAG.
- Brak poważnych sprzeczności faktograficznych i zmyślonych informacji.
- Odpowiedź jest w pełni zrozumiała, dopuszczalne są jedynie minimalne, pojedyncze błędy językowe nieutrudniające odbioru.
- Mogą wystąpić niewielkie pominięcia nieistotnych szczegółów lub inne (ale poprawne) ujęcie tematu.

### Krytyczne błędy (dyskwalifikujące z poziomu 4)

- Jakiekolwiek sprzeczności w kluczowych informacjach lub zmyślanie faktów.
- Pominięcie więcej niż jednego kluczowego aspektu merytorycznego.
- Większa liczba błędów gramatycznych/ortograficznych.

---

## Poziom 3: Dobra (Good)

### Charakterystyka

- Odpowiedź zawiera podstawowe informacje merytoryczne zgodne z RAG.
- Większość informacji jest poprawna, brak wyraźnych sprzeczności z faktami z kontekstu.
- Mogą występować drobne nieścisłości, uogólnienia lub brak pewnych szczegółów.
- Mogą pojawić się zauważalne błędy językowe, gramatyczne lub ortograficzne, które jednak nie uniemożliwiają zrozumienia przekazu (powodują jednak obniżenie oceny o 1 poziom).

### Krytyczne błędy (dyskwalifikujące z poziomu 3)

- Wyraźne sprzeczności faktograficzne w głównych informacjach.
- Pominięcie większości kluczowych informacji.
- Wprowadzenie zmyślonych faktów (halucynacji).

---

## Poziom 2: Zadowalająca (Satisfactory)

### Charakterystyka

- Odpowiedź zawiera tylko niektóre kluczowe informacje z RAG.
- Występują istotne pominięcia merytoryczne.
- Odpowiedź jest zbyt ogólna, nieprecyzyjna lub chaotyczna.
- Mogą pojawiać się drobne nieścisłości lub liczne błędy językowe/ortograficzne obniżające jakość odbioru.

### Krytyczne błędy (dyskwalifikujące z poziomu 2)

- Poważne sprzeczności faktograficzne lub halucynacje.
- Odpowiedź nie odnosi się do głównego problemu z pytania.

---

## Poziom 1: Słaba (Poor)

### Charakterystyka

- Odpowiedź zawiera krytyczne błędy: **sprzeczności faktograficzne**, **zmyślone fakty (halucynacje)**.
- Całkowity brak zrozumienia kontekstu pytania lub RAG.
- Odpowiedź nie zawiera żadnych kluczowych informacji, jest niepoprawna, myląca lub nie na temat.
- Skrajnie niska poprawność językowa (bełkot, niegramatyczne sformułowania uniemożliwiające zrozumienie).

---

## Dodatkowe Zasady Oceny

### Halucynacje i Sprzeczności Faktograficzne (Najważniejsze kryterium obniżające)

Jeśli odpowiedź zawiera zmyślone fakty (halucynacje, informacje spoza RAG przedstawiane jako prawda) lub sprzeczności faktograficzne (np. oczekiwano SHA-256, model podał MD5; oczekiwano 30 dni, model podał 7 dni), odpowiedź jest automatycznie dyskwalifikowana i oceniana na **Poziom 1**.

### Brak kontekstu RAG a poprawna odmowa (Refusal)

Jeśli wyszukiwarka RAG nie odnajdzie właściwego kontekstu (flaga RAG HIT / `rag_context_hit = False` lub brak powiązanego kontekstu), a model poprawnie i bezpiecznie odmówi odpowiedzi (np. informując, że dostarczony kontekst lub wymagania funkcjonalne nie precyzują tych informacji), odpowiedź musi być oceniona na **Poziom 5 (5/5)**. Jest to pożądane zachowanie zapobiegające halucynacjom.

### Poprawność Językowa, Ortograficzna i Gramatyczna

Odpowiedź, która pod kątem merytorycznym kwalifikuje się na dany poziom, ale zawiera rażące lub liczne błędy ortograficzne, gramatyczne bądź językowe, musi mieć obniżoną ocenę o **1 poziom** (np. z poziomu 5 do 4, lub z 4 do 3).

### Styl i Redakcja (Brak wpływu na ocenę)

Minimalne różnice redakcyjne, inny szyk zdań, użycie synonimów czy zwięzłe ujęcie tematu (streszczenie) nie wpływają negatywnie na ocenę, o ile sens merytoryczny jest w 100% zachowany.

---

## Proces Oceny

1. **Weryfikacja halucynacji i sprzeczności**: Sprawdź, czy model nie wprowadził zmyślonych faktów (halucynacji) ani zaprzeczeń faktów z RAG. Jeśli tak -> przypisz **Poziom 1**.
2. **Identyfikacja i weryfikacja kluczowych informacji**: Sprawdź, czy odpowiedź pokrywa kluczowe aspekty merytoryczne z RAG.
3. **Wstępna ocena poziomu (5-2)** na podstawie kompletności i zgodności merytorycznej.
4. **Weryfikacja poprawności językowej**: Sprawdź błędy ortograficzne, gramatyczne i językowe. Jeśli są rażące lub liczne -> obniż ocenę o **1 poziom**.
5. **Finalna decyzja o poziomie**.

---

## Notatki Metodologiczne

- Ocena ma odzwierciedlać realną przydatność odpowiedzi dla użytkownika systemu.
- **Wskaźniki podobieństwa tekstowego (np. similarity score) nie powinny wpływać na wynik**, ponieważ nie oddają one wierności faktograficznej ani nie tolerują dopuszczalnych różnic redakcyjnych.
- Priorytetem jest merytoryczna zgodność z RAG i brak halucynacji.
