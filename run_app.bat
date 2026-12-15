@echo off
REM Double-click to start SentimentLab (run setup once first, see README.md)
cd /d "%~dp0"
python -m streamlit run app\app.py
