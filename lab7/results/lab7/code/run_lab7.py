"""Лабораторная работа № 7 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab7.py

Кластеризация данных вин: очистка, стандартизация, PCA/t-SNE, подбор k,
KMeans / иерархическая / DBSCAN и оценка качества.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, adjusted_rand_score,
                             adjusted_mutual_info_score)
from sklearn.datasets import load_wine

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Wine Dataset for Clustering" / "wine-clustering.csv"
IMG_DIR = BASE_DIR / "results" / "lab7" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.05)


def main():
    # 1. Загрузка, очистка, стандартизация
    df = pd.read_csv(DATA_PATH)
    print("1. Датасет:", df.shape, "| пропусков:", int(df.isna().sum().sum()))
    outliers = {}
    for c in df.columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        cnt = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
        if cnt:
            outliers[c] = cnt
        df[c] = df[c].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
    print("   Выбросы по 1.5*IQR до устранения:", outliers or "нет")
    X = StandardScaler().fit_transform(df)
    y_true = load_wine().target  # только для внешней проверки

    # 2. PCA и t-SNE
    pca_full = PCA().fit(X)
    pca2 = PCA(n_components=2, random_state=42).fit_transform(X)
    pca3 = PCA(n_components=3, random_state=42).fit_transform(X)
    tsne2 = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto").fit_transform(X)
    print("2. PCA: 2 компоненты —", round(pca_full.explained_variance_ratio_[:2].sum(), 3),
          "| 3 компоненты —", round(pca_full.explained_variance_ratio_[:3].sum(), 3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(range(1, len(pca_full.explained_variance_ratio_) + 1),
                pca_full.explained_variance_ratio_, color="steelblue")
    axes[0].set_title("Спектр собственных значений (scree plot)")
    axes[0].set_xlabel("Компонента PCA")
    axes[0].set_ylabel("Доля дисперсии")
    axes[1].plot(np.cumsum(pca_full.explained_variance_ratio_), marker="o", color="darkorange")
    axes[1].axhline(0.95, color="red", linestyle="--", label="95 % дисперсии")
    axes[1].set_title("Накопленная объяснённая дисперсия")
    axes[1].set_xlabel("Число компонент")
    axes[1].set_ylabel("Накопленная дисперсия")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_pca_variance.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, emb, title in [(axes[0], pca2, "PCA (2 компоненты)"), (axes[1], tsne2, "t-SNE (2 компоненты)")]:
        ax.scatter(emb[:, 0], emb[:, 1], c=y_true, cmap="tab10", s=30, edgecolors="k", linewidths=0.3)
        ax.set_title(title + " (цвет — известный сорт)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_pca_tsne_true.png", dpi=120)
    plt.close()

    # 3. Подбор k
    ks, inertias, silhouettes = [], [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        ks.append(k)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, km.labels_))
    best_k = ks[int(np.argmax(silhouettes))]
    print("3. Оптимальное k по силуэту:", best_k)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(ks, inertias, marker="o", color="steelblue")
    axes[0].set_title("Метод локтя")
    axes[0].set_xlabel("Число кластеров k")
    axes[0].set_ylabel("Инерция (WCSS)")
    axes[1].plot(ks, silhouettes, marker="o", color="darkgreen")
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"лучший k = {best_k}")
    axes[1].set_title("Зависимость силуэта от k")
    axes[1].set_xlabel("Число кластеров k")
    axes[1].set_ylabel("Коэффициент силуэта")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_elbow_silhouette.png", dpi=120)
    plt.close()

    # 4. Модели кластеризации
    labels = {
        "KMeans": KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(X),
        "Иерархическая (Ward)": AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X),
        "DBSCAN (PCA-3)": DBSCAN(eps=0.9, min_samples=5).fit_predict(pca3),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (name, lbl) in zip(axes, labels.items()):
        ax.scatter(pca2[:, 0], pca2[:, 1], c=lbl, cmap="tab10", s=30, edgecolors="k", linewidths=0.3)
        ax.set_title(name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_clusters_pca.png", dpi=120)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(tsne2[:, 0], tsne2[:, 1], c=labels["KMeans"], cmap="tab10", s=35,
                edgecolors="k", linewidths=0.3)
    plt.title("Кластеры KMeans в пространстве t-SNE")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_tsne_clusters.png", dpi=120)
    plt.close()

    # 5. Оценка качества
    rows = []
    for name, lbl in labels.items():
        mask = lbl != -1
        X_eval, l_eval = (X[mask], lbl[mask]) if name.startswith("DBSCAN") else (X, lbl)
        rows.append({
            "Алгоритм": name,
            "Кластеров": len(set(lbl)) - (1 if -1 in lbl else 0),
            "Шум": int(np.sum(lbl == -1)),
            "Silhouette": silhouette_score(X_eval, l_eval),
            "Calinski-Harabasz": calinski_harabasz_score(X_eval, l_eval),
            "Davies-Bouldin": davies_bouldin_score(X_eval, l_eval),
            "ARI": adjusted_rand_score(y_true, lbl),
            "AMI": adjusted_mutual_info_score(y_true, lbl),
        })
    q = pd.DataFrame(rows)
    print("\n4. Качество кластеризации:\n", q.round(3).to_string(index=False))
    q.set_index("Алгоритм")[["Silhouette", "ARI", "AMI"]].plot(
        kind="bar", figsize=(11, 5), rot=15, color=["steelblue", "coral", "seagreen"])
    plt.ylim(0, 1.05)
    plt.title("Сравнение качества алгоритмов кластеризации")
    plt.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_quality_comparison.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
