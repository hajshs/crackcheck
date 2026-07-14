@echo off
setlocal

if not exist .venv (
    echo Creating virtual environment...
    py -m venv .venv
)

call .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
