"""Лабораторная работа № 4 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab4.py

Выполняет очистку данных, стандартизацию, обучение и оценку моделей
логистической регрессии, SVM и CART; сохраняет графики в results/lab4/images/.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Bank Loan Defaulter" / "Bankloan.csv"
IMG_DIR = BASE_DIR / "results" / "lab4" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
TARGET = "default"


def main():
    # 1. Импорт
    df_raw = pd.read_csv(DATA_PATH)
    print("1. Датасет:", df_raw.shape, "| пропусков в целевом:", int(df_raw[TARGET].isna().sum()))

    # 2. Очистка: удаление строк с пропущенной целью + винзоризация по IQR
    df = df_raw.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    feature_cols = [c for c in df.columns if c != TARGET]

    iqr_info = {}
    for c in feature_cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((df[c] < low) | (df[c] > high)).sum())
        iqr_info[c] = (low, high, cnt)
        print(f"   {c:10s}: выбросов по 1.5*IQR = {cnt}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    df_raw.isna().sum().plot(kind="bar", color="coral", ax=axes[0])
    axes[0].set_title("Пропуски до очистки")
    axes[0].set_ylabel("Количество")
    sns.boxplot(data=df[feature_cols], color="lightsteelblue", ax=axes[1])
    axes[1].set_title("BoxPlot признаков до устранения выбросов")
    axes[1].tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_missing_boxplot_before.png", dpi=120)
    plt.close()

    for c in feature_cols:
        low, high, _ = iqr_info[c]
        df[c] = df[c].clip(lower=low, upper=high)
    print("   Пропусков после очистки:", int(df.isna().sum().sum()),
          "| баланс классов:", df[TARGET].value_counts().to_dict())

    plt.figure(figsize=(13, 4.5))
    sns.boxplot(data=df[feature_cols], color="lightgreen")
    plt.title("BoxPlot признаков после устранения выбросов")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_boxplot_after.png", dpi=120)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    df[TARGET].value_counts().plot(kind="bar", color=["steelblue", "coral"], ax=ax)
    ax.set_xticklabels(["Кредит погашен (0)", "Дефолт (1)"], rotation=0)
    ax.set_ylabel("Объектов")
    ax.set_title("Распределение целевого признака после очистки")
    for i, v in enumerate(df[TARGET].value_counts().values):
        ax.text(i, v + 8, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_class_balance.png", dpi=120)
    plt.close()

    # 3. Признаки, цель, разбиение, стандартизация
    X, y = df[feature_cols], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("2. X:", X.shape, "| train:", X_train.shape, "| test:", X_test.shape)

    # 4. Модели
    models = {
        "Логистическая регрессия": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=42),
        "CART (дерево)": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42),
    }
    results = {}
    rows = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_test_scaled)
        score = (model.decision_function(X_test_scaled) if hasattr(model, "decision_function")
                 else model.predict_proba(X_test_scaled)[:, 1])
        rows[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, score),
        }
        results[name] = {"pred": pred, "score": score, "cm": confusion_matrix(y_test, pred)}

    metrics = pd.DataFrame(rows).T
    print("\n3. Метрики качества:\n", metrics.round(3).to_string())
    best_name = metrics["roc_auc"].idxmax()
    print("\nЛучшая модель по ROC-AUC:", best_name)
    print(classification_report(y_test, results[best_name]["pred"], target_names=["Не дефолт", "Дефолт"]))

    metrics.plot(kind="bar", figsize=(12, 5), rot=15)
    plt.ylim(0, 1.05)
    plt.title("Сравнение метрик качества моделей бинарной классификации")
    plt.ylabel("Значение метрики")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_metrics_comparison.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 7))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["score"])
        plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {metrics.loc[name, "roc_auc"]:.3f})')
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-кривые моделей бинарной классификации")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_roc_curves.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["cm"], annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["0", "1"], yticklabels=["0", "1"], ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Предсказано")
        ax.set_ylabel("Фактически")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_confusion_matrices.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
