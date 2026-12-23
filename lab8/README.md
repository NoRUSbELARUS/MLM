# Лабораторная работа № 8 (Jupyter Notebook + активированная среда)

## Состав
- `lab8.ipynb` — основной ноутбук (часть 1: CNN на CIFAR-10; часть 2: AdamW/AMSGrad vs Adam), все ячейки выполнены в ядре `Python (lab8 venv)`.
- `run_lab8.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение (включая `tensorflow-cpu`).
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/cifar-10-batches-py/` — распакованный датасет CIFAR-10 (`cifar-10-python.tar.gz` рядом).
- `results/lab8/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab8_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab8
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab8.ipynb
```
Ядро ноутбука: **Python (lab8 venv)** (`lab8-venv`). После Run All все переменные (`X_fit`, `base_model`, `improved_model`, `opt_hist`) загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab8.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab8-venv --display-name "Python (lab8 venv)"
```
Датасет CIFAR-10: `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` (или зеркало `https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz`), распаковать в `data/`.
