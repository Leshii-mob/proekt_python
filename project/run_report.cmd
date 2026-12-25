@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Preparing a local Python environment for this project...
    python -m venv --system-site-packages .venv
    if errorlevel 1 goto failed
)
"%PY%" -c "import sklearn, joblib, pandas, matplotlib, seaborn, openpyxl, scipy, numpy; assert sklearn.__version__=='1.8.0'" 2>nul
if errorlevel 1 (
    echo Installing requirements in .venv. Internet is needed for the first run.
    "%PY%" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto failed
)
"%PY%" src\report.py data\raw\data.csv reports
if errorlevel 1 goto failed
echo Done. Open reports\report.xlsx
pause
exit /b 0
:failed
echo Please check the error above and README.md
pause
exit /b 1

