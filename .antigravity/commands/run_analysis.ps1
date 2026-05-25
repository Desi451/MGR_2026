# run_analysis.ps1
# =========================================================================
# Skrypt uruchamiający panel analityczny dla projektu MGR_2026.
# Zapewnia interaktywne menu i wywołuje commands/analyze_project.py.
# =========================================================================

param (
    [Parameter(Mandatory=$false)]
    [ValidateSet("requirements", "qa", "dataset", "training", "testing", "all")]
    [string]$Mode = ""
)

Clear-Host

Write-Host "=========================================================" -ForegroundColor Cyan
Write-Host "         PANEL INICJUJĄCY ANALIZĘ PROJEKTU MGR_2026      " -ForegroundColor Cyan
Write-Host "=========================================================" -ForegroundColor Cyan

# 1. Sprawdzenie czy Python jest dostępny
try {
    $pythonVer = python --version 2>&1
    Write-Host "[OK] Wykryto Python: $pythonVer" -ForegroundColor Green
} catch {
    Write-Host "[BŁĄD] Python nie jest zainstalowany lub nie jest dodany do zmiennej PATH." -ForegroundColor Red
    Write-Host "Proszę zainstalować Python, aby móc korzystać z analizatora." -ForegroundColor Yellow
    Exit 1
}

# 2. Ścieżki
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonScript = Join-Path $ScriptDir "analyze_project.py"

if (-not (Test-Path $PythonScript)) {
    Write-Host "[BŁĄD] Nie znaleziono skryptu analyze_project.py pod ścieżką: $PythonScript" -ForegroundColor Red
    Exit 1
}

# 3. Interaktywny wybór trybu, jeśli nie podano parametru
if ([string]::IsNullOrEmpty($Mode)) {
    Write-Host "`nWybierz rodzaj analizy, którą chcesz przeprowadzić:" -ForegroundColor Yellow
    Write-Host "  1. Analiza Wymagań (User Stories i Acceptance Criteria)"
    Write-Host "  2. Analiza surowych danych QA (wygenerowane pytania/odpowiedzi)"
    Write-Host "  3. Analiza gotowych zbiorów treningowych (rekordy JSONL i odmowy)"
    Write-Host "  4. Analiza wyników treningów (logi i strata trening/walidacja)"
    Write-Host "  5. Analiza wyników testów modeli (RAG similarity i trafność FAISS)"
    Write-Host "  6. Pełna analiza (Wszystko razem + Generowanie raportu markdown)"
    Write-Host "  Q. Wyjście"

    $choice = Read-Host "`nWybierz opcję (1-6 lub Q)"
    
    switch ($choice) {
        "1" { $Mode = "requirements" }
        "2" { $Mode = "qa" }
        "3" { $Mode = "dataset" }
        "4" { $Mode = "training" }
        "5" { $Mode = "testing" }
        "6" { $Mode = "all" }
        "q" { Write-Host "`nWyjście." -ForegroundColor Gray; Exit 0 }
        "Q" { Write-Host "`nWyjście." -ForegroundColor Gray; Exit 0 }
        Default { 
            Write-Host "`nNieprawidłowy wybór. Uruchamianie pełnej analizy..." -ForegroundColor Cyan
            $Mode = "all" 
        }
    }
}

# 4. Wywołanie skryptu Python
Write-Host "`nUruchamianie analizy w trybie: $Mode. Proszę czekać...`n" -ForegroundColor Green

python $PythonScript --mode $Mode

Write-Host "`n=========================================================" -ForegroundColor Cyan
Write-Host "                 ANALIZA ZAKOŃCZONA                      " -ForegroundColor Cyan
Write-Host "=========================================================" -ForegroundColor Cyan
if ($Mode -eq "all") {
    Write-Host "Skonsolidowany raport markdown został zapisany w:" -ForegroundColor Yellow
    Write-Host "  d:\MGR_2026\project_analysis\dashboard_report.md`n" -ForegroundColor Green
}
