#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 7 — Кластеризация данных
# ### Вариант 29
# 
# **Датасет:** `wine-clustering.csv` (178 объектов, 13 числовых признаков, без целевого признака).
# **Цель:** очистка и стандартизация, понижение размерности (PCA / t-SNE), подбор оптимального
# числа кластеров, сравнение алгоритмов (k-means, иерархическая кластеризация, DBSCAN) и оценка качества.

# ## 1. Импорт датасета, проверка пропусков и выбросов, стандартизация

# In[1]:


import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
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

sns.set_theme(style='whitegrid', font_scale=1.05)
IMG_DIR = Path('results/lab7/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(Path('data/Wine Dataset for Clustering/wine-clustering.csv'))
print('Размер:', df.shape, '| пропусков:', int(df.isna().sum().sum()))
print('\nСтатистика признаков:')
display(df.describe().T.round(2))

# Проверка выбросов по правилу 1.5*IQR
outliers = {}
for c in df.columns:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    outliers[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
print('Выбросы по 1.5*IQR:', {k: v for k, v in outliers.items() if v > 0} or 'нет')

# Устранение выбросов винзоризацией (clip по границам 1.5*IQR)
for c in df.columns:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    df[c] = df[c].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)
leftover = {}
for c in df.columns:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    cnt = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    if cnt:
        leftover[c] = cnt
print('После винзоризации выбросов по 1.5*IQR:', leftover or 'нет')

# Стандартизация (обязательна из-за разного масштаба: Proline ~ 1000, Hue ~ 1)
scaler = StandardScaler()
X = scaler.fit_transform(df)
print('\nПосле StandardScaler: mean =', round(float(X.mean()), 3), '| std =', round(float(X.std()), 3))


# ## 2. Понижение размерности: PCA и t-SNE
# 
# 13 признаков невозможно изобразить на плоскости, поэтому применим **PCA** (для визуализации и DBSCAN)
# и **t-SNE** (для нелинейной визуализации). Для интерпретации кластеров используем известные метки
# сортов вина из `sklearn.datasets.load_wine` — они **не участвуют** в обучении моделей, а служат
# внешним эталоном при оценке качества.

# In[2]:


y_true = load_wine().target   # только для внешней проверки, не для обучения
pca_full = PCA().fit(X)
pca2 = PCA(n_components=2, random_state=42).fit_transform(X)
pca3 = PCA(n_components=3, random_state=42).fit_transform(X)
print('Объяснённая дисперсия 2 компонент:', np.round(pca_full.explained_variance_ratio_[:2], 3),
      '| сумма:', round(pca_full.explained_variance_ratio_[:2].sum(), 3))
print('Объяснённая дисперсия 3 компонент:', round(pca_full.explained_variance_ratio_[:3].sum(), 3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar(range(1, len(pca_full.explained_variance_ratio_) + 1),
            pca_full.explained_variance_ratio_, color='steelblue')
axes[0].set_xlabel('Компонента PCA')
axes[0].set_ylabel('Доля дисперсии')
axes[0].set_title('Спектр собственных значений (scree plot)')
axes[1].plot(np.cumsum(pca_full.explained_variance_ratio_), marker='o', color='darkorange')
axes[1].axhline(0.95, color='red', linestyle='--', label='95 % дисперсии')
axes[1].set_xlabel('Число компонент')
axes[1].set_ylabel('Накопленная дисперсия')
axes[1].set_title('Накопленная объяснённая дисперсия')
axes[1].legend()
plt.tight_layout()
plt.savefig(IMG_DIR / '01_pca_variance.png', dpi=120)
plt.show()

tsne2 = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(X)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, emb, title in [(axes[0], pca2, 'PCA (2 компоненты)'), (axes[1], tsne2, 't-SNE (2 компоненты)')]:
    ax.scatter(emb[:, 0], emb[:, 1], c=y_true, cmap='tab10', s=30, edgecolors='k', linewidths=0.3)
    ax.set_title(title + ' (цвет — известный сорт)')
    ax.set_xlabel('Компонента 1')
    ax.set_ylabel('Компонента 2')
plt.tight_layout()
plt.savefig(IMG_DIR / '02_pca_tsne_true.png', dpi=120)
plt.show()


# ## 3. Подбор оптимального числа кластеров (метод «локтя» и силуэт)
# 
# Перебираем $k = 2 \dots 10$ для k-means: ищем изгиб на графике инерции (Elbow) и максимум силуэта.

# In[3]:


ks = range(2, 11)
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, km.labels_))

print('k | инерция | силуэт')
for k, inert, sil in zip(ks, inertias, silhouettes):
    print(f'{k:>2} | {inert:8.1f} | {sil:.3f}')
best_k = list(ks)[int(np.argmax(silhouettes))]
print('\nОптимальное число кластеров по силуэту:', best_k)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(list(ks), inertias, marker='o', color='steelblue')
axes[0].set_xlabel('Число кластеров k')
axes[0].set_ylabel('Инерция (WCSS)')
axes[0].set_title('Метод локтя')
axes[0].grid(alpha=0.4)
axes[1].plot(list(ks), silhouettes, marker='o', color='darkgreen')
axes[1].axvline(best_k, color='red', linestyle='--', label=f'лучший k = {best_k}')
axes[1].set_xlabel('Число кластеров k')
axes[1].set_ylabel('Коэффициент силуэта')
axes[1].set_title('Зависимость силуэта от k')
axes[1].legend()
axes[1].grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '03_elbow_silhouette.png', dpi=120)
plt.show()


# ## 4. Модели кластеризации: k-means, иерархическая, DBSCAN
# 
# - **KMeans** ($k=3$) на стандартизованных признаках;
# - **AgglomerativeClustering** (`linkage='ward'`, $k=3$);
# - **DBSCAN** на PCA-проекции (3 компоненты): `eps=0.9`, `min_samples=5` (плотностный метод чувствителен к размерности).

# In[4]:


kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(X)
agg = AgglomerativeClustering(n_clusters=best_k, linkage='ward').fit(X)
dbscan = DBSCAN(eps=0.9, min_samples=5).fit(pca3)
labels = {
    'KMeans': kmeans.labels_,
    'Иерархическая (Ward)': agg.labels_,
    'DBSCAN (PCA-3)': dbscan.labels_,
}
for name, lbl in labels.items():
    n_cl = len(set(lbl)) - (1 if -1 in lbl else 0)
    noise = int(np.sum(lbl == -1))
    print(f'{name}: кластеров {n_cl}, шумовых точек {noise}, ARI = {adjusted_rand_score(y_true, lbl):.3f}')

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, lbl) in zip(axes, labels.items()):
    ax.scatter(pca2[:, 0], pca2[:, 1], c=lbl, cmap='tab10', s=30,
               edgecolors='k', linewidths=0.3)
    ax.set_title(name)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
plt.tight_layout()
plt.savefig(IMG_DIR / '04_clusters_pca.png', dpi=120)
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(tsne2[:, 0], tsne2[:, 1], c=labels['KMeans'], cmap='tab10', s=35,
            edgecolors='k', linewidths=0.3)
plt.title('Кластеры KMeans в пространстве t-SNE')
plt.xlabel('t-SNE 1')
plt.ylabel('t-SNE 2')
plt.tight_layout()
plt.savefig(IMG_DIR / '05_tsne_clusters.png', dpi=120)
plt.show()


# ## 5. Оценка качества кластеризации
# 
# Внутренние метрики (без использования меток): **Silhouette**, **Calinski–Harabasz**, **Davies–Bouldin**
# (для DBSCAN считаются только по нешумовым объектам). Внешние метрики (с эталонными сортами):
# **ARI** и **AMI**.

# In[5]:


quality = []
for name, lbl in labels.items():
    mask = lbl != -1
    X_eval, l_eval = (X[mask], lbl[mask]) if name.startswith('DBSCAN') else (X, lbl)
    quality.append({
        'Алгоритм': name,
        'Кластеров': len(set(lbl)) - (1 if -1 in lbl else 0),
        'Шум': int(np.sum(lbl == -1)),
        'Silhouette': silhouette_score(X_eval, l_eval),
        'Calinski-Harabasz': calinski_harabasz_score(X_eval, l_eval),
        'Davies-Bouldin': davies_bouldin_score(X_eval, l_eval),
        'ARI': adjusted_rand_score(y_true, lbl),
        'AMI': adjusted_mutual_info_score(y_true, lbl),
    })

quality_df = pd.DataFrame(quality)
display(quality_df.round(3))

metrics_to_plot = ['Silhouette', 'ARI', 'AMI']
quality_df.set_index('Алгоритм')[metrics_to_plot].plot(
    kind='bar', figsize=(11, 5), rot=15, color=['steelblue', 'coral', 'seagreen'])
plt.ylim(0, 1.05)
plt.title('Сравнение качества алгоритмов кластеризации')
plt.ylabel('Значение метрики')
plt.legend(loc='upper right')
plt.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '06_quality_comparison.png', dpi=120)
plt.show()

# Таблица соответствия кластеров KMeans и истинных сортов
print('\nСоответствие кластеров KMeans и истинных классов:')
display(pd.crosstab(y_true, labels['KMeans'], rownames=['Сорт'], colnames=['Кластер']))


# ## Выводы
# 
# - Датасет `wine-clustering.csv` не содержит пропусков; обнаруженные выбросы по `1,5·IQR` (21 значение в 7 признаках) устранены винзоризацией, после чего выполнена стандартизация (признаки имеют разный порядок значений).
# - PCA сохраняет ~55 % дисперсии в первых двух компонентах; t-SNE подтверждает наличие трёх компактных групп.
# - Метод локтя и максимум силуэта показывают оптимальное число кластеров $k = 3$, что совпадает с числом сортов вина.
# - KMeans (ARI ≈ 0,90) и иерархическая кластеризация Ward (ARI ≈ 0,79) значительно точнее восстанавливают известные сорта; DBSCAN на PCA-проекции выделяет плотные ядра и относит часть пограничных объектов к шуму, уступая по ARI, но имея высокий силуэт на нешумовых точках.
# - Лучший алгоритм для данных вин — KMeans при $k = 3$ (см. таблицу метрик и матрицу соответствия).
