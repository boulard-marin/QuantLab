@echo off
REM ============================================================
REM  Installe la tâche planifiée Windows pour QuantLab XTB
REM ============================================================

schtasks /Create /F ^
  /TN "QuantLab_Daily_Signal_XTB" ^
  /SC WEEKLY ^
  /D MON,TUE,WED,THU,FRI ^
  /ST 21:55 ^
  /TR "C:\Users\marin\Projects\QuantLab\run_daily_signal.bat"

if %ERRORLEVEL% == 0 (
    echo.
    echo [OK] Tache planifiee enregistree avec succes !
    echo.
    schtasks /Query /TN "QuantLab_Daily_Signal_XTB" /FO LIST
) else (
    echo.
    echo [ERREUR] Echec de creation de la tache.
)
