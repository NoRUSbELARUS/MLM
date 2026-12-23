# Лабораторная работа № 2 (Jupyter Notebook + активированная среда)

## Состав
- `lab2.ipynb` — основной отчёт-ноутбук, все ячейки выполнены в ядре `Python (lab2 venv)`, выводы и графики сохранены.
- `run_lab2.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — список зависимостей для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/StudentPerformanceFactors/StudentPerformanceFactors.csv` — распакованный датасет.
- `results/lab2/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab2_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab2
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab2.ipynb
```
Ядро ноутбука: **Python (lab2 venv)** (`lab2-venv`). При открытии ноутбука выберите именно его — тогда все переменные (`df`, `df_clean`, `df_feat`, `df_encoded`, `df_final` и др.) загружены в оперативную память после Run All.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab2.py
```
Скрипт выведет сводки по каждому пункту и пересоздаст 8 графиков в `results/lab2/images/`.

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab2-venv --display-name "Python (lab2 venv)"
```
