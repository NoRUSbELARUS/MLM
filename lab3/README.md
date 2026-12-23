# Лабораторная работа № 3 (Jupyter Notebook + активированная среда)

## Состав
- `lab3.ipynb` — основной ноутбук, все ячейки выполнены в ядре `Python (lab3 venv)`, выводы и графики сохранены.
- `run_lab3.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `results/lab3/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab3_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab3
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab3.ipynb
```
Ядро ноутбука: **Python (lab3 venv)** (`lab3-venv`). После Run All все переменные (`X`, `Xb`, `y`, `w_gd`, `w_sgd`, `weights_path`, `df`-подобные таблицы и др.) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab3.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab3-venv --display-name "Python (lab3 venv)"
```
