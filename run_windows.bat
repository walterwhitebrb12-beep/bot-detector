@echo off
chcp 65001 > nul
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Не удалось установить библиотеки. Проверьте подключение к интернету и версию Python.
  pause
  exit /b 1
)
python -m streamlit run app.py
pause
