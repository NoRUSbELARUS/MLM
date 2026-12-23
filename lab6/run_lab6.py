"""Лабораторная работа № 6 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab6.py

Вариант 29 (нечётный): градиентный бустинг, GridSearchCV, исследование
learning_rate / n_estimators и важность признаков.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "StudentPerformanceFactors.csv"
IMG_DIR = BASE_DIR / "results" / "lab6" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)


def metrics_dict(actual, pred, proba):
    return {
        "accuracy": accuracy_score(actual, pred),
        "precision": precision_score(actual, pred),
        "recall": recall_score(actual, pred),
        "f1": f1_score(actual, pred),
        "roc_auc": roc_auc_score(actual, proba),
    }


def main():
    # 1. Подготовка и предобработка
    df = pd.read_csv(DATA_PATH)
    missing = df.isna().sum()
    print("1. Датасет:", df.shape, "| пропуски:", {k: int(v) for k, v in missing[missing > 0].items()})
    for col in missing[missing > 0].index:
        df[col] = df[col].fillna(df[col].mode()[0])

    target = "High_Exam_Score"
    df[target] = (df["Exam_Score"] >= 70).astype(int)
    X_raw = df.drop(columns=["Exam_Score", target])
    y = df[target]
    X = pd.get_dummies(X_raw, columns=X_raw.select_dtypes(include=["object", "str"]).columns,
                       drop_first=True, dtype=int)
    num_cols = [c for c in X.columns if X[c].nunique() > 2]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25,
                                                        random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    print("   Признаков:", X.shape[1], "| баланс:", y.value_counts().to_dict())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    missing[missing > 0].plot(kind="bar", color="coral", ax=axes[0])
    axes[0].set_title("Пропуски до очистки")
    axes[0].set_ylabel("Количество")
    y.value_counts().plot(kind="bar", color=["steelblue", "coral"], ax=axes[1])
    axes[1].set_xticklabels(["Exam_Score < 70 (0)", "Exam_Score >= 70 (1)"], rotation=0)
    axes[1].set_title("Распределение целевого признака")
    axes[1].set_ylabel("Объектов")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_missing_and_target.png", dpi=120)
    plt.close()

    # 2. Базовая модель
    base_model = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
    base_pred = base_model.predict(X_test)
    base_proba = base_model.predict_proba(X_test)[:, 1]
    base_metrics = metrics_dict(y_test, base_pred, base_proba)
    print("\n2. Метрики базовой модели:", {k: round(v, 4) for k, v in base_metrics.items()})
    print(classification_report(y_test, base_pred, target_names=["Класс 0", "Класс 1"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(confusion_matrix(y_test, base_pred), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["0", "1"], yticklabels=["0", "1"], ax=axes[0])
    axes[0].set_title("Матрица ошибок (базовая модель)")
    axes[0].set_xlabel("Предсказано")
    axes[0].set_ylabel("Фактически")
    fpr, tpr, _ = roc_curve(y_test, base_proba)
    axes[1].plot(fpr, tpr, linewidth=2, label=f'GB (AUC = {base_metrics["roc_auc"]:.3f})')
    axes[1].plot([0, 1], [0, 1], "k--")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC-кривая базовой модели")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_baseline_confusion_roc.png", dpi=120)
    plt.close()

    # 3. GridSearchCV
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [2, 3],
        "min_samples_leaf": [5, 10],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(GradientBoostingClassifier(random_state=42), param_grid,
                        scoring="roc_auc", cv=cv, n_jobs=1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    best_pred = best_model.predict(X_test)
    best_proba = best_model.predict_proba(X_test)[:, 1]
    best_metrics = metrics_dict(y_test, best_pred, best_proba)
    print("\n3. Лучшие параметры:", grid.best_params_, "| CV ROC-AUC:", round(grid.best_score_, 4))
    print("   Метрики после настройки:", {k: round(v, 4) for k, v in best_metrics.items()})

    pivot = pd.DataFrame(grid.cv_results_).pivot_table(
        index="param_max_depth", columns="param_n_estimators", values="mean_test_score", aggfunc="mean")
    plt.figure(figsize=(7, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlGnBu")
    plt.title("Средний CV ROC-AUC: глубина × число деревьев")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_gridsearch_heatmap.png", dpi=120)
    plt.close()

    pd.DataFrame({"Базовая": base_metrics, "После GridSearchCV": best_metrics}).plot(
        kind="bar", figsize=(11, 5), rot=15)
    plt.ylim(0, 1.05)
    plt.title("Сравнение метрик до и после настройки гиперпараметров")
    plt.ylabel("Значение метрики")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_metrics_before_after.png", dpi=120)
    plt.close()

    # 4. Влияние learning_rate и n_estimators
    other = {k: v for k, v in grid.best_params_.items() if k not in ("learning_rate", "n_estimators")}
    plt.figure(figsize=(11, 6))
    for lr in [0.01, 0.05, 0.1, 0.3]:
        model = GradientBoostingClassifier(n_estimators=300, learning_rate=lr,
                                           random_state=42, **other).fit(X_train, y_train)
        aucs = [roc_auc_score(y_test, p[:, 1]) for p in model.staged_predict_proba(X_test)]
        steps = np.arange(10, len(aucs) + 1, 10)
        plt.plot(steps, [aucs[i - 1] for i in steps], marker="o", markersize=3,
                 linewidth=2, label=f"learning_rate = {lr}")
    plt.xlabel("Число деревьев (n_estimators)")
    plt.ylabel("ROC-AUC на тестовой выборке")
    plt.title("Влияние learning_rate и числа деревьев на качество градиентного бустинга")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_lr_n_estimators.png", dpi=120)
    plt.close()

    # 5. Важность признаков
    importance = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\n4. Топ-5 признаков по важности:\n", importance.head(5).round(4).to_string())
    plt.figure(figsize=(11, 7))
    importance.head(15).sort_values().plot(kind="barh", color="steelblue")
    plt.title("Важность признаков (топ-15, модель после GridSearchCV)")
    plt.xlabel("Суммарный вклад в уменьшение ошибки")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_feature_importance.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
