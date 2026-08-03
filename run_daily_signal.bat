@echo off
REM ============================================================
REM  Wrapper QuantLab — Signal quotidien XTB
REM  Force UTF-8, active le venv, lance le script
REM ============================================================
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

cd /d "C:\Users\marin\Projects\QuantLab"

"C:\Users\marin\Projects\QuantLab\venv\Scripts\python.exe" "C:\Users\marin\Projects\QuantLab\src\daily_signal_xtb.py"
