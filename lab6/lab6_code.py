#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 6 — Ансамбли: градиентный бустинг
# ### Вариант 29 (нечётный) — Gradient Boosting
# 
# **Датасет:** `StudentPerformanceFactors.csv` (из лабораторной № 2, 6607 записей, 20 признаков).
# **Задача:** бинарная классификация — высокий результат экзамена (`Exam_Score >= 70`, класс 1) против остальных (класс 0).
# 
# **План:** подготовка и предобработка → базовая модель `GradientBoostingClassifier` → оценка качества и визуализация → `GridSearchCV` → повторная оценка → влияние `learning_rate` и `n_estimators` → важность признаков.

# ## 1. Загрузка, очистка, кодирование и стандартизация данных

# In[1]:


import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, classification_report)

sns.set_theme(style='whitegrid', font_scale=1.05)
IMG_DIR = Path('results/lab6/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(Path('data/StudentPerformanceFactors.csv'))
print('Размер:', df.shape)
missing = df.isna().sum()
print('Пропуски:', {k: int(v) for k, v in missing[missing > 0].items()})

# Заполнение пропусков модой (категориальные признаки)
for col in missing[missing > 0].index:
    df[col] = df[col].fillna(df[col].mode()[0])

# Целевой бинарный признак
TARGET = 'High_Exam_Score'
df[TARGET] = (df['Exam_Score'] >= 70).astype(int)
X_raw = df.drop(columns=['Exam_Score', TARGET])
y = df[TARGET]
print('Баланс классов:', y.value_counts().to_dict(), '| доля класса 1:', round(y.mean(), 3))

# Кодирование категориальных признаков (OHE)
cat_cols = X_raw.select_dtypes(include=['object', 'str']).columns.tolist()
X = pd.get_dummies(X_raw, columns=cat_cols, drop_first=True, dtype=int)
num_cols = [c for c in X.columns if X[c].nunique() > 2]

# Стратифицированное разбиение и стандартизация числовых признаков
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])
print('Признаков после OHE:', X.shape[1], '| числовых:', len(num_cols),
      '| train:', X_train.shape, '| test:', X_test.shape)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
missing[missing > 0].plot(kind='bar', color='coral', ax=axes[0])
axes[0].set_title('Пропуски до очистки')
axes[0].set_ylabel('Количество')
y.value_counts().plot(kind='bar', color=['steelblue', 'coral'], ax=axes[1])
axes[1].set_xticklabels(['Exam_Score < 70 (0)', 'Exam_Score >= 70 (1)'], rotation=0)
axes[1].set_title('Распределение целевого признака')
axes[1].set_ylabel('Объектов')
plt.tight_layout()
plt.savefig(IMG_DIR / '01_missing_and_target.png', dpi=120)
plt.show()


# ## 2. Базовая модель градиентного бустинга (исходные параметры)
# 
# `GradientBoostingClassifier()` с параметрами по умолчанию: `n_estimators=100`, `learning_rate=0.1`, `max_depth=3`.

# In[2]:


base_model = GradientBoostingClassifier(random_state=42)
base_model.fit(X_train, y_train)
base_pred = base_model.predict(X_test)
base_proba = base_model.predict_proba(X_test)[:, 1]


def metrics_dict(actual, pred, proba):
    return {
        'accuracy': accuracy_score(actual, pred),
        'precision': precision_score(actual, pred),
        'recall': recall_score(actual, pred),
        'f1': f1_score(actual, pred),
        'roc_auc': roc_auc_score(actual, proba),
    }


base_metrics = metrics_dict(y_test, base_pred, base_proba)
print('Метрики базовой модели:', {k: round(v, 4) for k, v in base_metrics.items()})
print('\nОтчёт классификации:')
print(classification_report(y_test, base_pred, target_names=['Класс 0', 'Класс 1']))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(confusion_matrix(y_test, base_pred), annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['0', '1'], yticklabels=['0', '1'], ax=axes[0])
axes[0].set_title('Матрица ошибок (базовая модель)')
axes[0].set_xlabel('Предсказано')
axes[0].set_ylabel('Фактически')
fpr, tpr, _ = roc_curve(y_test, base_proba)
axes[1].plot(fpr, tpr, linewidth=2, label=f'Gradient Boosting (AUC = {base_metrics["roc_auc"]:.3f})')
axes[1].plot([0, 1], [0, 1], 'k--')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC-кривая базовой модели')
axes[1].legend(loc='lower right')
axes[1].grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_baseline_confusion_roc.png', dpi=120)
plt.show()


# ## 3. Настройка гиперпараметров через `GridSearchCV`
# 
# Подбираем `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf` по 5-кратной стратифицированной кросс-валидации с метрикой `roc_auc`.

# In[3]:


param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1],
    'max_depth': [2, 3],
    'min_samples_leaf': [5, 10],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_grid=param_grid, scoring='roc_auc', cv=cv, n_jobs=-1, verbose=0
)
grid.fit(X_train, y_train)
print('Лучшие параметры:', grid.best_params_)
print('Лучший CV ROC-AUC:', round(grid.best_score_, 4))

best_model = grid.best_estimator_
best_pred = best_model.predict(X_test)
best_proba = best_model.predict_proba(X_test)[:, 1]
best_metrics = metrics_dict(y_test, best_pred, best_proba)
print('Метрики настроенной модели:', {k: round(v, 4) for k, v in best_metrics.items()})

# Визуализация результатов кросс-валидации по глубине и числу деревьев
cv_table = pd.DataFrame(grid.cv_results_)
pivot = cv_table.pivot_table(
    index='param_max_depth', columns='param_n_estimators',
    values='mean_test_score', aggfunc='mean'
)
plt.figure(figsize=(7, 4.5))
sns.heatmap(pivot, annot=True, fmt='.4f', cmap='YlGnBu')
plt.title('Средний CV ROC-AUC: глубина × число деревьев')
plt.tight_layout()
plt.savefig(IMG_DIR / '03_gridsearch_heatmap.png', dpi=120)
plt.show()

compare = pd.DataFrame({'Базовая': base_metrics, 'После GridSearchCV': best_metrics})
compare.plot(kind='bar', figsize=(11, 5), rot=15)
plt.ylim(0, 1.05)
plt.title('Сравнение метрик до и после настройки гиперпараметров')
plt.ylabel('Значение метрики')
plt.legend(loc='lower right')
plt.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_metrics_before_after.png', dpi=120)
plt.show()


# ## 4. Влияние скорости обучения и числа деревьев
# 
# Обучим модели с разными `learning_rate` при `n_estimators=300` и проследим ROC-AUC по этапам бустинга
# (`staged_predict_proba`): при малом `learning_rate` сходимость плавная, но требует больше деревьев;
# при большом — быстрый рост с последующим переобучением.

# In[4]:


other = {k: v for k, v in grid.best_params_.items() if k not in ('learning_rate', 'n_estimators')}
lrs = [0.01, 0.05, 0.1, 0.3]
plt.figure(figsize=(11, 6))
for lr in lrs:
    model = GradientBoostingClassifier(n_estimators=300, learning_rate=lr,
                                       random_state=42, **other)
    model.fit(X_train, y_train)
    aucs = [roc_auc_score(y_test, p[:, 1]) for p in model.staged_predict_proba(X_test)]
    steps = np.arange(10, len(aucs) + 1, 10)
    plt.plot(steps, [aucs[i - 1] for i in steps], marker='o', markersize=3,
             linewidth=2, label=f'learning_rate = {lr}')
plt.xlabel('Число деревьев (n_estimators)')
plt.ylabel('ROC-AUC на тестовой выборке')
plt.title('Влияние learning_rate и числа деревьев на качество градиентного бустинга')
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '05_lr_n_estimators.png', dpi=120)
plt.show()


# ## 5. Интерпретация важности признаков
# 
# `feature_importances_` показывает суммарный вклад каждого признака в уменьшение ошибки по всем деревьям ансамбля.

# In[5]:


importance = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print('Топ-10 признаков по важности:')
display(importance.head(10).round(4))

plt.figure(figsize=(11, 7))
importance.head(15).sort_values().plot(kind='barh', color='steelblue')
plt.title('Важность признаков (топ-15, модель после GridSearchCV)')
plt.xlabel('Суммарный вклад в уменьшение ошибки')
plt.tight_layout()
plt.savefig(IMG_DIR / '06_feature_importance.png', dpi=120)
plt.show()


# ## Выводы
# 
# - Датасет `StudentPerformanceFactors` очищен от пропусков (мода), категориальные признаки закодированы OHE, числовые стандартизованы, сформирована бинарная цель `Exam_Score >= 70`.
# - Базовая модель `GradientBoostingClassifier` с исходными параметрами показала высокое качество; матрица ошибок и ROC-кривая подтверждают корректность классификации.
# - `GridSearchCV` (5-fold, ROC-AUC) подобрал оптимальные гиперпараметры, после чего метрики на тестовой выборке не ухудшились / улучшились.
# - Исследование `learning_rate` и `n_estimators` показало компромисс между скоростью сходимости и переобучением: малое η требует больше деревьев, большое η быстро выходит на плато и начинает переобучаться.
# - Анализ `feature_importances_` выявил наиболее значимые факторы успеваемости (см. график): [`Attendance`, `Hours_Studied`, `Previous_Scores` и др.].
