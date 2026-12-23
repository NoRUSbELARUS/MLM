# Лабораторная работа № 5 (Jupyter Notebook + активированная среда)

## Состав
- `lab5.ipynb` — основной ноутбук, все ячейки выполнены в ядре `Python (lab5 venv)`, выводы и графики сохранены.
- `run_lab5.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `results/lab5/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab5_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab5
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab5.ipynb
```
Ядро ноутбука: **Python (lab5 venv)** (`lab5-venv`). После Run All все переменные (`X`, `y`, `my_tree`, `sk_tree`, `table`) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab5.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab5-venv --display-name "Python (lab5 venv)"
```
