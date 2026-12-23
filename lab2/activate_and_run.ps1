# Активация виртуального окружения и запуск Jupyter Notebook / отдельного скрипта
# lab2: . .\activate_and_run.ps1          -> активирует среду и открывает Jupyter Notebook
# lab2: .\activate_and_run.ps1 -RunScript -> активирует среду и запускает run_lab2.py

param([switch]$RunScript)

$venvActivate = Join-Path $PSScriptRoot '.venv\Scripts\Activate.ps1'
if (-not (Test-Path $venvActivate)) {
    Write-Error "Виртуальная среда не найдена. Создайте её: python -m venv .venv; .venv\Scripts\pip install -r requirements.txt"
    exit 1
}

. $venvActivate
Write-Host "Активирована среда: $env:VIRTUAL_ENV" -ForegroundColor Green

Set-Location $PSScriptRoot
if ($RunScript) {
    python run_lab2.py
} else {
    jupyter notebook lab2.ipynb --ServerApp.token='' --ServerApp.password=''
}
