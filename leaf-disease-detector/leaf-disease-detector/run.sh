#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -f model/config.json ] || python download_model.py
streamlit run app.py
