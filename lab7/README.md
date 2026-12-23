# Лабораторная работа № 7 (Jupyter Notebook + активированная среда)

## Состав
- `lab7.ipynb` — основной ноутбук, все ячейки выполнены в ядре `Python (lab7 venv)`, выводы и графики сохранены.
- `run_lab7.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение с установленными библиотеками.
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/Wine Dataset for Clustering/wine-clustering.csv` — распакованный датасет.
- `results/lab7/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab7_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab7
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab7.ipynb
```
Ядро ноутбука: **Python (lab7 venv)** (`lab7-venv`). После Run All все переменные (`df`, `X`, `pca2`, `pca3`, `tsne2`, `labels`, `quality_df`) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab7.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab7-venv --display-name "Python (lab7 venv)"
```
