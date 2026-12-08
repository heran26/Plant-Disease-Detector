@echo off
if not exist model\config.json python download_model.py
streamlit run app.py
pause
