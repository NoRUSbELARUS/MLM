#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 4 — Бинарная классификация
# ### Вариант 29
# 
# **Датасет:** `Bank Loan Defaulter` (`Bankloan.csv`, 1150 записей, 9 признаков) — задача предсказания дефолта по кредиту (`default`: 0/1).
# 
# **Цель:** очистить данные, сформировать признаки и целевую переменную, обучить и сравнить три модели бинарной классификации: логистическую регрессию, SVM и CART (дерево решений).

# ## 1. Импорт датасета и первичный анализ

# In[1]:


import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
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

sns.set_theme(style='whitegrid', font_scale=1.05)
IMG_DIR = Path('results/lab4/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = Path('data/Bank Loan Defaulter/Bankloan.csv')
df_raw = pd.read_csv(DATA_PATH)
print('Размер:', df_raw.shape)
print('\nПропуски:')
display(df_raw.isna().sum().to_frame('Пропусков'))
print('\nПервые строки:')
display(df_raw.head())
print('\nТипы данных:')
df_raw.info()


# ## 2. Очистка данных: пропуски и выбросы
# 
# В целевом признаке `default` пропущено 450 значений (такие записи нельзя использовать ни для обучения, ни для проверки — удаляем их).
# Выбросы в числовых признаках ищем по правилу $1{,}5 \cdot IQR$ и устраняем винзоризацией (`clip`), не удаляя строки.

# In[2]:


TARGET = 'default'
print('Баланс классов до очистки:', df_raw[TARGET].value_counts(dropna=False).to_dict())

# 2.1 Удаление строк с пропуском в целевом признаке
df = df_raw.dropna(subset=[TARGET]).copy()
df[TARGET] = df[TARGET].astype(int)
feature_cols = [c for c in df.columns if c != TARGET]

# 2.2 Границы выбросов по 1.5*IQR
iqr_info = {}
for c in feature_cols:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    cnt = int(((df[c] < low) | (df[c] > high)).sum())
    iqr_info[c] = (low, high, cnt)
print('\nВыбросы по признакам (1.5*IQR):')
display(pd.DataFrame(iqr_info, index=['Нижняя граница', 'Верхняя граница', 'Выбросов']).T.round(2))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
df_raw.isna().sum().plot(kind='bar', color='coral', ax=axes[0])
axes[0].set_title('Пропуски до очистки')
axes[0].set_ylabel('Количество')
sns.boxplot(data=df[feature_cols], color='lightsteelblue', ax=axes[1])
axes[1].set_title('BoxPlot признаков до устранения выбросов')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(IMG_DIR / '01_missing_boxplot_before.png', dpi=120)
plt.show()

for c in feature_cols:
    low, high, _ = iqr_info[c]
    df[c] = df[c].clip(lower=low, upper=high)
print('\nПропусков после очистки:', int(df.isna().sum().sum()))
print('Баланс классов после очистки:', df[TARGET].value_counts().to_dict())


# In[3]:


plt.figure(figsize=(13, 4.5))
sns.boxplot(data=df[feature_cols], color='lightgreen')
plt.title('BoxPlot признаков после устранения выбросов')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_boxplot_after.png', dpi=120)
plt.show()

fig, ax = plt.subplots(figsize=(7, 4))
df[TARGET].value_counts().plot(kind='bar', color=['steelblue', 'coral'], ax=ax)
ax.set_xticklabels(['Кредит погашен (0)', 'Дефолт (1)'], rotation=0)
ax.set_ylabel('Объектов')
ax.set_title('Распределение целевого признака после очистки')
for i, v in enumerate(df[TARGET].value_counts().values):
    ax.text(i, v + 8, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(IMG_DIR / '03_class_balance.png', dpi=120)
plt.show()


# ## 3. Целевая переменная, признаки, разбиение и стандартизация
# 
# Целевая переменная — `default` (бинарная). Признаки — 8 числовых столбцов.
# Разбиение на обучающую и тестовую выборки (75/25) выполняется со стратификацией из-за дисбаланса классов.
# `StandardScaler` обучается **только на обучающей выборке**, чтобы избежать утечки данных.

# In[4]:


X = df[feature_cols]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print('X:', X.shape, '| train:', X_train.shape, '| test:', X_test.shape)
print('Доля дефолтов train/test:', round(y_train.mean(), 3), round(y_test.mean(), 3))
print('Среднее после StandardScaler (train):', np.round(X_train_scaled.mean(axis=0), 3))
print('Std после StandardScaler (train):', np.round(X_train_scaled.std(axis=0), 3))


# ## 4. Модели бинарной классификации: логистическая регрессия, SVM, CART
# 
# Из-за дисбаланса классов (~74 % / 26 %) моделям передаётся `class_weight='balanced'`.
# Сравниваем Accuracy, Precision, Recall, F1 и ROC-AUC; для ROC логическая регрессия и SVM
# используют `decision_function`, CART — `predict_proba`.

# In[5]:


models = {
    'Логистическая регрессия': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'SVM (RBF)': SVC(kernel='rbf', class_weight='balanced', random_state=42),
    'CART (дерево)': DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    if hasattr(model, 'decision_function'):
        score = model.decision_function(X_test_scaled)
    else:
        score = model.predict_proba(X_test_scaled)[:, 1]
    results[name] = {
        'model': model, 'pred': pred, 'score': score,
        'accuracy': accuracy_score(y_test, pred),
        'precision': precision_score(y_test, pred),
        'recall': recall_score(y_test, pred),
        'f1': f1_score(y_test, pred),
        'roc_auc': roc_auc_score(y_test, score),
        'cm': confusion_matrix(y_test, pred),
    }

metrics = pd.DataFrame({k: {m: round(v[m], 3) for m in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']}
                        for k, v in results.items()}).T
display(metrics)
print('\nОтчёт классификации для лучшей модели по ROC-AUC:')
best_name = metrics['roc_auc'].idxmax()
print(best_name)
print(classification_report(y_test, results[best_name]['pred'], target_names=['Не дефолт', 'Дефолт']))


# In[6]:


metrics.plot(kind='bar', figsize=(12, 5), rot=15)
plt.ylim(0, 1.05)
plt.title('Сравнение метрик качества моделей бинарной классификации')
plt.ylabel('Значение метрики')
plt.legend(loc='lower right')
plt.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_metrics_comparison.png', dpi=120)
plt.show()

plt.figure(figsize=(9, 7))
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['score'])
    plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {res["roc_auc"]:.3f})')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые моделей бинарной классификации')
plt.legend(loc='lower right')
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '05_roc_curves.png', dpi=120)
plt.show()


# In[7]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, res) in zip(axes, results.items()):
    sns.heatmap(res['cm'], annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['0', '1'], yticklabels=['0', '1'], ax=ax)
    ax.set_title(name)
    ax.set_xlabel('Предсказано')
    ax.set_ylabel('Фактически')
plt.tight_layout()
plt.savefig(IMG_DIR / '06_confusion_matrices.png', dpi=120)
plt.show()


# ## Выводы
# 
# - Загружен датасет `Bankloan.csv`; удалены 450 строк с пропущенным целевым признаком, выбросы в 8 числовых признаках устранены винзоризацией по правилу $1{,}5\cdot IQR$; после очистки пропусков и аномалий нет.
# - Сформирована бинарная целевая переменная `default` и набор из 8 числовых признаков; выполнено стратифицированное разбиение 75/25 и стандартизация признаков (обучена только на train).
# - Обучены и оценены три модели: логистическая регрессия, SVM (RBF) и CART с балансировкой классов; рассчитаны Accuracy, Precision, Recall, F1, ROC-AUC, построены ROC-кривые и матрицы ошибок.
# - Лучшая модель определяется по максимальному ROC-AUC в таблице метрик; при дисбалансе классов ROC-AUC и F1 информативнее Accuracy. Логистическая регрессия и SVM обычно устойчивее на стандартизованных данных, а CART склонен к переобучению и уступает по обобщающей способности.
