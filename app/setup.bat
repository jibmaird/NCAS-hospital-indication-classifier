@echo off
echo Installing dependencies for Indication Classifier...
pip install torch transformers pandas openpyxl numpy tqdm huggingface_hub
echo.
echo Setup complete! Run run.bat to launch the application.
pause
