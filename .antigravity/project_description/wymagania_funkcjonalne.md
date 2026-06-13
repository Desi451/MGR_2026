# Wymagania Funkcjonalne w Projekcie

Dokument opiera się na kodzie i logice zaimplementowanej w etapie [2.requirements](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements). Opisuje on rolę, strukturę oraz szczegółowe, sztywne zasady generowania, walidacji i audytowania wymagań funkcjonalnych systemu.

---

## 1. Czym jest Wymaganie Funkcjonalne w Projekcie?

Wymaganie funkcjonalne (WF) w naszym pipeline stanowi podstawową jednostkę specyfikacji operacyjnej oprogramowania. Zamiast surowych fragmentów specyfikacji, wymagania są automatycznie przekształcane w ustrukturyzowaną formę inżynierii wymagań, która służy jako baza wejściowa do generowania par QA w etapie [3.Qa](file:///d:/MGR_2026/x_Dastaset_pipeline/3.Qa).

### Podstawy Teoretyczne i Definicje
W inżynierii oprogramowania proces formułowania wymagań to metodyczna i uporządkowana praktyka obejmująca pozyskiwanie, analizę, specyfikację, walidację oraz zarządzanie wymaganiami. Stanowi ona kluczowy kanał komunikacji pozwalający przełożyć koncepcje biznesowe na formalne i weryfikowalne wytyczne dla zespołu deweloperskiego.

> [!NOTE]
> **Definicja Wymagania (Wiegers):**
> Wymaganie to normatywny opis oczekiwanego rezultatu procesu wytwarzania, który obejmuje zarówno pożądany sposób działania systemu, jak i jego właściwości bądź atrybuty. Może ono także ustanawiać ograniczenia dotyczące przebiegu procesu wytwórczego.

> [!NOTE]
> **Definicja Wymagania Funkcjonalnego:**
> Specyfikacja, która rejestruje zamierzone zachowanie systemu. Zachowanie to jest wyrażone w formie usługi, zadania lub funkcji, które system jest zobowiązany wykonać.

### Cechy Dobrze Sformułowanego Wymagania
Każde indywidualne wymaganie (w projekcie mapowane na historię użytkownika oraz powiązane z nią kryteria akceptacji) powinno charakteryzować się następującymi cechami:
- **Kompletne** – zawiera wszystkie informacje konieczne do jednakowego zrozumienia i implementacji, nie pozostawiając miejsca na domysły ani dodatkowe uzupełnienia.
- **Poprawne** – treść wiernie odzwierciedla uzasadnioną potrzebę interesariuszy i pozostaje zgodna z wymaganiami wyższego rzędu oraz wskazanym źródłem (np. regułą biznesową lub przypadkiem użycia).
- **Wykonalne** – spełnienie wymagania mieści się w uznawanych możliwościach technicznych, organizacyjnych, budżetowych oraz czasowych projektu.
- **Konieczne** – dokumentuje niezbędną potrzebę użytkownika lub wymóg zgodności i pozostaje bezpośrednio powiązane z celami biznesowymi.
- **Określony priorytet** – posiada przypisany poziom ważności, który umożliwia racjonalne planowanie zakresu oraz niezbędności realizacji wymagań.
- **Jednoznaczne** – sformułowane w sposób, który umożliwia różnym odbiorcom nadanie identycznej interpretacji. Unika nieprecyzyjnych i wieloznacznych konstrukcji w zdaniach, w szczególności nieprecyzyjnego nadużywania spójników typu *„i”*, *„lub”*, *„albo”*.
- **Weryfikowalne** – wyposażone w obiektywne kryteria akceptacji (np. scenariusze lub warunki testowe), które pozwalają jednoznacznie potwierdzić spełnienie wymagania w trakcie weryfikacji bądź testów.

### Struktura i Format Pliku
Wymagania funkcjonalne są generowane i składowane w ustrukturyzowanych plikach JSON w katalogu [2.requirements/output](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output) (np. [req_uokik.json](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/output/req_uokik.json)). Każdy rekord zawiera następujące klucze:

- **`historia_uzytkownika`**: Formalny opis roli, potrzeby i wartości biznesowej.
- **`kryteria_akceptacji`**: Lista precyzyjnych i testowalnych scenariuszy zachowań systemu (gwarantujących *weryfikowalność* i *kompletność* wymagania).
- **`kontekst_zrodlowy`**: Fragment oryginalnego tekstu (do 2000 znaków) wykorzystywany później jako kontekst RAG w zbiorze treningowym QLoRA.

---

## 2. Jak Powinny Powstawać Wymagania? (Sztywne Definicje i Standardy)

Proces generowania wymagań realizowany przez skrypt [generate_req.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py) opiera się na definicjach w funkcji [stworz_prompt_generujacy](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L157). Wyznacza ona następujące sztywne kryteria jakościowe:

### A. Format Historii Użytkownika (User Story)
Każda historia użytkownika musi być sformułowana w języku polskim i ściśle odpowiadać szablonowi:
> **`Jako [rola], chcę [funkcjonalność], aby [wartość biznesowa].`**
>
> *Przykład:* *„Jako administrator portalu, chcę mieć możliwość zarządzania kontami użytkowników, aby kontrolować ich dostęp do modułów redakcyjnych.”*

### B. Kryteria Akceptacji (Format BDD)
Dla każdej historii użytkownika należy wygenerować **minimum 3 rozbudowane kryteria akceptacji** spełniające następujące warunki:
1. **Polskie Słowa Kluczowe:** Zamiast angielskich terminów `Given-When-Then`, należy bezwzględnie stosować:
   - **Mając** `[stan początkowy/kontekst]`
   - **Gdy** `[akcja użytkownika lub zdarzenie]`
   - **Wtedy** `[oczekiwany rezultat/zmiana stanu]`
2. **Wymóg Formy Osobowej Czasowników:** Czasowniki w sekcjach "Gdy" i "Wtedy" muszą być w formie osobowej. Kategorycznie zakazuje się skrótów myślowych oraz równoważników zdań (np. *„Gdy zatwierdzenie formularza”* jest błędne – poprawna wersja to *„Gdy redaktor zatwierdzi formularz”*).
3. **Mierzalność i Testowalność:** Kryteria muszą opisywać konkretne przepływy, walidację danych i zmiany stanu systemu. Zakazane są ogólniki typu *„system działa poprawnie”*.

### C. Kategoryczny Zakaz Wymagań Niefunkcjonalnych i Deklaratywnych
Pipeline skupia się wyłącznie na konkretnej, funkcjonalnej logice biznesowej. Z tego powodu **bezwzględnie ignorowane i pomijane** są:
- **Wymagania techniczne i niefunkcjonalne:** standardy kodowania znaków (np. UTF-8, Unicode), protokoły sieciowe (np. TLS 1.3), wydajność infrastruktury, testy walidacyjne kodu (np. Markup Validation Service, CSS Validation).
- **Zapisy kontraktowe i harmonogramy:** terminy realizacji, kary umowne, podziały etapów umowy.
- **Slogany i deklaracje jakościowe:** stwierdzenia typu *„dokumentacja musi być kompletna i klarowna”* (brak mierzalnego przepływu funkcjonalnego).
- **Subiektywne oceny estetyczne:** sformułowania typu *„strona ma estetyczny układ elementów”*.

---

## 3. Agnostyczność Technologiczna (Słownik Mapowań)

Wymagania funkcjonalne nie mogą zawierać żadnych nazw technologii, języków programowania, bibliotek, baz danych czy protokołów. 

> [!IMPORTANT]
> **Słownik Mapowań Technologicznych (Obowiązkowy):**
> Jeśli w tekście źródłowym występują pojęcia techniczne, należy je bezwzględnie zastąpić ich opisem funkcjonalnym według poniższej tabeli:

| Pojęcie w tekście źródłowym | Wymagany czysty opis funkcjonalny |
| :--- | :--- |
| **HTML5 / CSS3 / JavaScript / React / SPA** | *responsywny i dynamiczny interfejs użytkownika* |
| **Google Analytics / Search Console** | *zewnętrzne narzędzia do analizy ruchu i optymalizacji widoczności portalu* |
| **Tagi OpenGraph / Google Snippets** | *metadane optymalizacyjne dla wyszukiwarek i platform społecznościowych* |
| **JWT / tokeny sesyjne** | *bezpieczny token identyfikujący sesję użytkownika* |
| **Active Directory / LDAP** | *centralny rejestr tożsamości i uprawnień* |
| **Relacyjne bazy danych / PostgreSQL / MySQL** | *trwały, transakcyjny magazyn danych* |
| **REST API / Webhooki** | *standardowy interfejs integracyjny / powiadomienia o zdarzeniach przesyłane do systemów zewnętrznych* |
| **PDF / XLS / CSV** | *formaty dokumentów biurowych, arkuszy kalkulacyjnych i danych strukturyzowanych* |
| **WYSIWYG** | *wizualny edytor treści* |
| **Markup Validation Service / CSS Validation** | *narzędzia do automatycznej weryfikacji poprawności struktury interfejsu* |

---

## 4. Automatyczna Kontrola Jakości i Audyt

Jakość wymagań funkcjonalnych jest kontrolowana na dwóch niezależnych poziomach:

### Poziom 1: Walidacja w locie (`generate_req.py`)
Podczas generowania, funkcja [waliduj_wymaganie](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/generate_req.py#L300) automatycznie sprawdza strukturę JSON oraz filtruje wymagania pod kątem obecności zakazanych słów (zbiór `ZAKAZANE_TERMINY`, np. *react, django, postgres, docker, rest api, jwt, html, css, wysiwyg*). Wykrycie zakazanego słowa powoduje odrzucenie całego wymagania.

### Poziom 2: Audyt Czystości i Spójności (`audit_requirements.py`)
Skrypt [audit_requirements.py](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/audit_requirements.py) wczytuje gotowe pliki JSON i wykonuje audyt w funkcji [audit_file](file:///d:/MGR_2026/x_Dastaset_pipeline/2.requirements/audit_requirements.py#L47):
1. **Wykrywanie wycieków technologicznych:** Skanuje połączony tekst historii użytkownika i kryteriów akceptacji pod kątem występowania wyrażeń regularnych zdefiniowanych w tablicy `ZABRONIONE` (np. `jwt`, `oauth`, `react`, `html\d?`, `css\d?`, `postgres`, `mysql`, `rest api`, `webhook` itp.).
2. **Analiza statystyczna:**
   - Oblicza całkowitą liczbę historyjek użytkownika.
   - Oblicza całkowitą liczbę kryteriów akceptacji.
   - Wyznacza średnią liczbę kryteriów na jedną historię (rekomendowana wartość to **$\ge 3.0$**). W przypadku zbyt niskiej średniej lub wykrycia technologii w pliku, audytor zgłasza błędy w konsoli i logach.
