# Лабораторная работа № 9 (Jupyter Notebook + активированная среда)

## Состав
- `lab9.ipynb` — основной ноутбук (DCGAN на MNIST, оценка FID, эксперимент с LSGAN), все ячейки выполнены в ядре `Python (lab9 venv)`.
- `run_lab9.py` — отдельный запускаемый скрипт с тем же кодом (работает из любой директории, пути к данным и графикам определяются относительно файла).
- `.venv/` — активированное виртуальное окружение (включая `tensorflow-cpu`).
- `requirements.txt` — зависимости для восстановления среды.
- `activate_and_run.ps1` — скрипт активации среды и запуска.
- `data/keras/datasets/mnist.npz` — локальный кэш MNIST; `data/inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5` — веса InceptionV3 для FID.
- `results/lab9/` — отчёт по СТП (`main.pdf`, `report.docx`, `report_lab9_var29.zip`) и графики.

## Активация среды и запуск (PowerShell)
```powershell
cd lab9
. .\.venv\Scripts\Activate.ps1
jupyter notebook lab9.ipynb
```
Ядро ноутбука: **Python (lab9 venv)** (`lab9-venv`). После Run All переменные `G`, `D`, `G_ls`, `D_ls`, `fid_dcgan`, `fid_lsgan` загружены в оперативную память.

Либо одной командой:
```powershell
. .\activate_and_run.ps1
```

## Отдельный запуск кода без Jupyter
```powershell
. .\.venv\Scripts\Activate.ps1
python run_lab9.py
```

## Восстановление среды на другом компьютере
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name lab9-venv --display-name "Python (lab9 venv)"
```
При первом запуске MNIST и веса InceptionV3 скачаются автоматически (также можно положить в `data/` вручную).
