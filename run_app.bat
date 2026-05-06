@echo off
echo Starting Spam Email Detection App...
echo.
echo Make sure you have installed the requirements using: pip install -r requirements.txt
echo.

start "" http://127.0.0.1:5000/
python app.py
pause
