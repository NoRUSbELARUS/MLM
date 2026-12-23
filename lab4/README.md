# Лабораторная работа № 4 (Jupyter Notebook + активированная среда)

## Состав
- `lab4.ipynb` — основной ноутбук, все ячейки выполнены в ядре `Python (lab4 venv)`, выводы, метрики и графики сохранены.
- `run_lab4.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/Bank Loan Defaulter/Bankloan.csv` — распакованный датасет.
- `results/lab4/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab4_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab4
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab4.ipynb
```
Ядро ноутбука: **Python (lab4 venv)** (`lab4-venv`). После Run All все переменные (`df`, `X`, `y`, `models`, `results`, `metrics`) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab4.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab4-venv --display-name "Python (lab4 venv)"
```
