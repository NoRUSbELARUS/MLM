"""Лабораторная работа № 2 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab2.py

Скрипт выполняет все этапы ноутбука lab2.ipynb, выводит сводки в консоль
и сохраняет графики в results/lab2/images/.
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "StudentPerformanceFactors" / "StudentPerformanceFactors.csv"
IMG_DIR = BASE_DIR / "results" / "lab2" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["axes.titlesize"] = 14


def main():
    # 1. Импорт датасета
    df = pd.read_csv(DATA_PATH)
    print("1. Импорт датасета")
    print("   Размер:", df.shape)
    print(df.head().to_string(), "\n")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 2.1. Анализ пропусков
    missing = df.isna().sum()
    print("2. Проверка на пропуски и аномальные значения")
    print("   Пропуски по признакам:")
    for col, cnt in missing[missing > 0].items():
        print(f"     {col}: {cnt} ({cnt / len(df) * 100:.2f} %)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(df.isna(), cbar=True, cmap="YlOrRd", ax=axes[0], yticklabels=False)
    axes[0].set_title("Тепловая карта пропусков (до очистки)")
    axes[0].set_xlabel("Признаки")
    missing[missing > 0].plot(kind="bar", color="coral", ax=axes[1])
    axes[1].set_title("Количество пропусков по признакам")
    axes[1].set_ylabel("Пропусков")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_missing_before.png", dpi=120)
    plt.close()

    # 2.2. Анализ аномальных значений (1.5 * IQR)
    iqr_bounds = {}
    for col in num_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((df[col] < low) | (df[col] > high)).sum())
        iqr_bounds[col] = (low, high, cnt)
        if cnt:
            print(f"   {col}: границы [{low:.2f}, {high:.2f}], выбросов {cnt}")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, num_cols):
        sns.histplot(df[col], bins=30, kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_distributions_before.png", dpi=120)
    plt.close()

    plt.figure(figsize=(13, 5))
    sns.boxplot(data=df[num_cols], color="lightsteelblue")
    plt.title("BoxPlot числовых признаков (до устранения выбросов)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_boxplot_before.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True)
    plt.title("Тепловая карта корреляций числовых признаков")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_corr_heatmap.png", dpi=120)
    plt.close()

    # 2.3. Заполнение пропусков модой и винзоризация выбросов
    df_clean = df.copy()
    for col in missing[missing > 0].index:
        mode_val = df_clean[col].mode()[0]
        df_clean[col] = df_clean[col].fillna(mode_val)
        print(f"   Заполнено {col}: модой «{mode_val}»")
    for col in num_cols:
        low, high, _ = iqr_bounds[col]
        df_clean[col] = df_clean[col].clip(lower=low, upper=high)

    print("   Пропусков после очистки:", int(df_clean.isna().sum().sum()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    sns.heatmap(df_clean.isna(), cbar=False, cmap="YlOrRd", ax=axes[0], yticklabels=False)
    axes[0].set_title("Тепловая карта пропусков (после очистки)")
    axes[1].barh(["Пропусков"], [df_clean.isna().sum().sum()], color="seagreen")
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Пропуски после очистки: 0")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_missing_after.png", dpi=120)
    plt.close()

    plt.figure(figsize=(13, 5))
    sns.boxplot(data=df_clean[num_cols], color="lightgreen")
    plt.title("BoxPlot числовых признаков (после устранения выбросов)")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_boxplot_after.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, num_cols):
        sns.histplot(df_clean[col], bins=30, kde=True, ax=ax, color="seagreen")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "07_distributions_after.png", dpi=120)
    plt.close()

    # 3. Новые признаки, бинаризация и OHE
    print("3. Генерация новых признаков и кодирование")
    df_feat = df_clean.copy()
    df_feat["Effective_Study_Hours"] = df_feat["Hours_Studied"] * df_feat["Attendance"] / 100.0
    df_feat["Sleep_Deficit"] = (8 - df_feat["Sleep_Hours"]).clip(lower=0)
    ordinal_map = {"Low": 1, "Medium": 2, "High": 3}
    df_feat["Support_Score"] = (
        df_feat["Parental_Involvement"].map(ordinal_map)
        + df_feat["Teacher_Quality"].map(ordinal_map)
        + df_feat["Motivation_Level"].map(ordinal_map)
    )
    binary_map = {"Yes": 1, "No": 0}
    for col in ["Extracurricular_Activities", "Internet_Access", "Learning_Disabilities"]:
        df_feat[col + "_Bin"] = df_feat[col].map(binary_map)
    df_feat["High_Attendance"] = (df_feat["Attendance"] >= 80).astype(int)
    new_features = ["Effective_Study_Hours", "Sleep_Deficit", "Support_Score",
                    "Extracurricular_Activities_Bin", "Internet_Access_Bin",
                    "Learning_Disabilities_Bin", "High_Attendance"]
    print("   Новые признаки:", new_features)

    cat_cols = df_feat.select_dtypes(include=["object", "str"]).columns.tolist()
    df_encoded = pd.get_dummies(df_feat, columns=cat_cols, drop_first=True, dtype=int)
    print("   Размер после OHE:", df_encoded.shape)

    # 4. Стандартизация и нормализация
    print("4. Стандартизация и нормализация")
    scale_cols = [c for c in df_encoded.select_dtypes(include=[np.number]).columns
                  if df_encoded[c].nunique() > 2]
    df_std = pd.DataFrame(StandardScaler().fit_transform(df_encoded[scale_cols]),
                          columns=[c + "_std" for c in scale_cols], index=df_encoded.index)
    df_minmax = pd.DataFrame(MinMaxScaler().fit_transform(df_encoded[scale_cols]),
                             columns=[c + "_minmax" for c in scale_cols], index=df_encoded.index)
    binary_cols = [c for c in df_encoded.columns if c not in scale_cols]
    df_final = pd.concat([df_std, df_minmax, df_encoded[binary_cols]], axis=1)
    print("   Итоговый датасет:", df_final.shape)
    print("   Среднее/стд.отклонение после StandardScaler:",
          round(float(df_std.values.mean()), 4), round(float(df_std.values.std()), 4))
    print("  Min/Max после MinMaxScaler:",
          round(float(df_minmax.values.min()), 4), round(float(df_minmax.values.max()), 4))

    col = "Effective_Study_Hours"
    plt.figure(figsize=(10, 5))
    sns.kdeplot(df_encoded[col], label="До масштабирования", fill=True, alpha=0.3)
    sns.kdeplot(df_std[col + "_std"], label="StandardScaler", fill=True, alpha=0.3)
    sns.kdeplot(df_minmax[col + "_minmax"], label="MinMaxScaler", fill=True, alpha=0.3)
    plt.title(f"Распределение признака {col} до и после масштабирования")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMG_DIR / "08_scaling_before_after.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    main()
