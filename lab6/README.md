# Лабораторная работа № 6 (Jupyter Notebook + активированная среда)

## Состав
- `lab6.ipynb` — основной ноутбук, все ячейки выполнены в ядре `Python (lab6 venv)`, выводы и графики сохранены.
- `run_lab6.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/StudentPerformanceFactors.csv` — датасет из лабораторной № 2.
- `results/lab6/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab6_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab6
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab6.ipynb
```
Ядро ноутбука: **Python (lab6 venv)** (`lab6-venv`). После Run All все переменные (`df`, `X`, `base_model`, `grid`, `best_model`, `importance`) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab6.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab6-venv --display-name "Python (lab6 venv)"
```
