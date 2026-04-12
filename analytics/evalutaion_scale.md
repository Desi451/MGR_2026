# 5-Poziomowa Skala Oceny Jakości Odpowiedzi dla Wymagań Funkcjonalnych

## Kryteria Oceny
Skala koncentruje się na **zgodności informacyjnej** odpowiedzi modelu z oczekiwaną odpowiedzią, przy czym:
- ✅ Uogólnienia są akceptowalne
- ✅ Opisanie innego przypadku jest dopuszczalne
- ❌ Sprzeczności faktograficzne (np. różne algorytmy, różne standardy) znacząco obniżają ocenę

---

## Poziom 5: Doskonała (Excellent)
**Zakres similarity_score: 0.95-1.00**

### Charakterystyka:
- Odpowiedź zawiera wszystkie kluczowe informacje z oczekiwanej odpowiedzi
- Informacje są faktycznie poprawne i spójne
- Brak sprzeczności z oczekiwaną odpowiedzią
- Mogą występować uogólnienia lub rozszerzenia kontekstu, które wzbogacają odpowiedź
- Struktura i język odpowiedzi są jasne i zrozumiałe

### Przykłady dopuszczalnych różnic:
- Dodatkowe wyjaśnienia lub przykłady
- Inny porządek przedstawienia informacji
- Uogólnienie szczegółów technicznych
- Rozszerzenie kontekstu o powiązane zagadnienia

### Krytyczne błędy (dyskwalifikujące z poziomu 5):
- Jakiekolwiek sprzeczności faktograficzne
- Pominięcie kluczowych informacji

---

## Poziom 4: Bardzo dobra (Very Good)
**Zakres similarity_score: 0.90-0.94**

### Charakterystyka:
- Odpowiedź zawiera większość kluczowych informacji
- Informacje są faktycznie poprawne
- Brak poważnych sprzeczności
- Mogą być niewielkie pominięcia nieistotnych szczegółów
- Może występować inne ujęcie tematu, które jednak jest zgodne merytorycznie

### Przykłady dopuszczalnych różnic:
- Pominięcie drugorzędnych szczegółów
- Inna kolejność lub struktura argumentacji
- Opisanie analogicznego przypadku zamiast dokładnie tego samego
- Niewielkie różnice w terminologii (ale zachowana zgodność merytoryczna)

### Krytyczne błędy (dyskwalifikujące z poziomu 4):
- Sprzeczności w kluczowych informacjach (np. inne algorytmy, inne standardy)
- Pominięcie więcej niż jednej kluczowej informacji

---

## Poziom 3: Dobra (Good)
**Zakres similarity_score: 0.85-0.89**

### Charakterystyka:
- Odpowiedź zawiera podstawowe kluczowe informacje
- Większość informacji jest faktycznie poprawna
- Mogą występować drobne nieścisłości, ale nie są one sprzeczne z faktami
- Mogą brakować pewne szczegóły lub kontekst
- Ogólny przekaz jest zgodny z oczekiwaniami

### Przykłady dopuszczalnych różnic:
- Pominięcie kilku szczegółów
- Mniej precyzyjne sformułowania
- Opisanie problemu z ogólniejszej perspektywy
- Niewielkie przesunięcia w akcentach (co jest ważniejsze)

### Krytyczne błędy (dyskwalifikujące z poziomu 3):
- Wyraźne sprzeczności faktograficzne w głównych informacjach
- Pominięcie większości kluczowych informacji
- Wprowadzenie mylących lub niepoprawnych informacji

---

## Poziom 2: Zadowalająca (Satisfactory)
**Zakres similarity_score: 0.80-0.84**

### Charakterystyka:
- Odpowiedź zawiera niektóre kluczowe informacje
- Występują istotne pominięcia
- Mogą występować drobne sprzeczności lub nieścisłości
- Odpowiedź może być zbyt ogólna lub zbyt szczegółowa w niewłaściwych miejscach
- Ogólny kierunek odpowiedzi jest właściwy, ale wykonanie słabe

### Przykłady problemów:
- Brak połowy kluczowych informacji
- Nieprecyzyjne lub mylące sformułowania
- Drobne sprzeczności w szczegółach (ale nie w głównych faktach)
- Zbyt duże uogólnienie prowadzące do utraty istotnych szczegółów

### Krytyczne błędy (dyskwalifikujące z poziomu 2):
- Poważne sprzeczności faktograficzne (np. podanie różnych algorytmów, standardów, metod)
- Odpowiedź nie odnosi się do głównego problemu
- Wprowadzenie znaczących błędów merytorycznych

---

## Poziom 1: Słaba (Poor)
**Zakres similarity_score: 0.00-0.79**

### Charakterystyka:
- Odpowiedź zawiera niewiele lub żadnych kluczowych informacji
- Występują poważne sprzeczności faktograficzne
- Informacje są w dużej mierze niepoprawne lub mylące
- Odpowiedź nie odnosi się właściwie do pytania
- Brak zrozumienia kontekstu pytania

### Przykłady problemów:
- Podanie innych algorytmów, standardów, metod niż oczekiwane
- Całkowite pominięcie kluczowych aspektów
- Odpowiedź na inne pytanie
- Wprowadzenie wielu błędów merytorycznych
- Sprzeczności z oczekiwaną odpowiedzią w głównych faktach

---

## Dodatkowe Zasady Oceny

### Sprzeczności Faktograficzne (najważniejsze kryterium obniżające ocenę):
Jeśli odpowiedź zawiera sprzeczności faktograficzne, automatycznie obniża to ocenę co najmniej o 2 poziomy:
- **Przykład sprzeczności**: Oczekiwana odpowiedź mówi o SHA-256, a model odpowiada MD5
- **Przykład sprzeczności**: Oczekiwana odpowiedź mówi o WCAG 2.1, a model odpowiada o innym standardzie
- **Przykład sprzeczności**: Oczekiwana odpowiedź wskazuje 30 dni, a model odpowiada 7 dni

### Uogólnienia (akceptowalne):
- Zamiana szczegółowych przykładów na ogólne zasady
- Przedstawienie szerszego kontekstu problemu
- Podanie kategorii zamiast konkretnych elementów (jeśli kategoria jest poprawna)

### Inne Przypadki (akceptowalne):
- Opisanie analogicznej sytuacji, która ilustruje tę samą zasadę
- Podanie innego przykładu tego samego zagadnienia
- Rozszerzenie odpowiedzi o powiązane scenariusze

---

## Proces Oceny

1. **Identyfikacja kluczowych informacji** w oczekiwanej odpowiedzi
2. **Sprawdzenie obecności** tych informacji w odpowiedzi modelu
3. **Weryfikacja sprzeczności** faktograficznych
4. **Ocena completeness** - czy wszystkie ważne aspekty zostały uwzględnione
5. **Przypisanie poziomu** na podstawie powyższych kryteriów
6. **Korekta oceny** jeśli similarity_score znacząco odbiega od jakościowej oceny

---

## Notatki Metodologiczne

- **Similarity score jest wskaźnikiem pomocniczym**, nie jedynym kryterium
- W przypadku rozbieżności między similarity_score a jakościową oceną, priorytet ma ocena jakościowa
- Każda odpowiedź powinna być oceniana w kontekście konkretnego pytania o wymagania funkcjonalne
- Specjalna uwaga na **sprzeczności w nazwach technologii, standardów, liczb, terminów prawnych**






Użyj poniższej skali do oceny odpowiedzi modelu w kontekście wymagań funkcjonalnych, porównując ją z oczekiwaną odpowiedzią.

Główne zasady oceny
Kryterium kluczowe: Zgodność informacyjna.

✅ Akceptowalne są: Uogólnienia oraz opisanie innego, ale analogicznego przypadku.

❌ Krytyczny błąd: Sprzeczności faktograficzne (np. inny algorytm, inny standard, inna liczba) znacząco obniżają ocenę.

Poziomy Oceny
Poziom 5: Doskonała

Odpowiedź zawiera wszystkie kluczowe informacje z oczekiwanej odpowiedzi.

Brak jakichkolwiek sprzeczności faktograficznych.

Informacje są spójne i poprawne.

Poziom 4: Bardzo dobra

Odpowiedź zawiera większość kluczowych informacji.

Brak poważnych sprzeczności.

Mogą wystąpić niewielkie pominięcia nieistotnych szczegółów lub inne ujęcie tematu (zgodne merytorycznie).

Poziom 3: Dobra

Odpowiedź zawiera podstawowe kluczowe informacje.

Większość informacji jest poprawna.

Mogą brakować pewne szczegóły lub wystąpić drobne nieścisłości (ale nie sprzeczności).

Poziom 2: Zadowalająca

Odpowiedź zawiera tylko niektóre kluczowe informacje.

Występują istotne pominięcia lub drobne sprzeczności.

Odpowiedź jest zbyt ogólna lub nieprecyzyjna.

Poziom 1: Słaba

Odpowiedź nie zawiera kluczowych informacji lub zawiera poważne sprzeczności faktograficzne.

Informacje są w dużej mierze niepoprawne, mylące lub nie na temat.

⚠️ Reguła specjalna: Sprzeczności Faktograficzne
Jeśli odpowiedź zawiera sprzeczności faktograficzne (np. oczekiwano SHA-256, model podał MD5; oczekiwano 30 dni, model podał 7 dni; oczekiwano WCAG 2.1, model podał inny standard), ocena jest automatycznie obniżana o co najmniej 2 poziomy.