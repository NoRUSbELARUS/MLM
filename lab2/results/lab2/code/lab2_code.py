#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 2 — Разведочный и предиктивный анализ данных
# ### Знакомство с инструментами сбора и подготовки данных (вариант 29)
# 
# **Датасет:** `StudentPerformanceFactors.csv` (Kaggle, факторы успеваемости студентов: 6607 записей, 20 признаков).
# 
# **Цель:** провести разведочный анализ данных, обнаружить и устранить пропуски и аномальные значения, сгенерировать новые признаки, закодировать категориальные переменные и выполнить масштабирование данных.

# ## 1. Импорт библиотек и загрузка датасета

# In[1]:


import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from pathlib import Path

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['axes.titlesize'] = 14

DATA_PATH = Path('data/StudentPerformanceFactors/StudentPerformanceFactors.csv')
IMG_DIR = Path('results/lab2/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
print('Размер датасета:', df.shape)
display(df.head())
print('\nИнформация о типах и непустых значениях:')
df.info()


# ## 2. Проверка данных на пропуски и аномальные значения
# ### 2.1. Статистический и графический анализ пропусков

# In[2]:


missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_table = pd.DataFrame({'Пропусков': missing, 'Доля, %': missing_pct})
print('Сводка по пропускам:')
display(missing_table[missing_table['Пропусков'] > 0])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.heatmap(df.isna(), cbar=True, cmap='YlOrRd', ax=axes[0], yticklabels=False)
axes[0].set_title('Тепловая карта пропусков (до очистки)')
axes[0].set_xlabel('Признаки')
missing[missing > 0].plot(kind='bar', color='coral', ax=axes[1])
axes[1].set_title('Количество пропусков по признакам')
axes[1].set_ylabel('Пропусков')
plt.tight_layout()
plt.savefig(IMG_DIR / '01_missing_before.png', dpi=120)
plt.show()


# ### 2.2. Статистический и графический анализ аномальных значений

# In[3]:


num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print('Числовые признаки:', num_cols)
display(df[num_cols].describe().T.round(2))

# Границы выбросов по правилу 1.5 * IQR
iqr_bounds = {}
for col in num_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    cnt = ((df[col] < low) | (df[col] > high)).sum()
    iqr_bounds[col] = (low, high, cnt)

bounds_table = pd.DataFrame(iqr_bounds, index=['Нижняя граница', 'Верхняя граница', 'Выбросов']).T
display(bounds_table.round(2))
print('Всего аномальных значений (по отдельным признакам):', int(bounds_table['Выбросов'].sum()))


# In[4]:


fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flat, num_cols):
    sns.histplot(df[col], bins=30, kde=True, ax=ax, color='steelblue')
    ax.set_title(col)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_distributions_before.png', dpi=120)
plt.show()

plt.figure(figsize=(13, 5))
sns.boxplot(data=df[num_cols], color='lightsteelblue')
plt.title('BoxPlot числовых признаков (до устранения выбросов)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(IMG_DIR / '03_boxplot_before.png', dpi=120)
plt.show()


# In[5]:


corr = df[num_cols].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title('Тепловая карта корреляций числовых признаков')
plt.tight_layout()
plt.savefig(IMG_DIR / '04_corr_heatmap.png', dpi=120)
plt.show()


# ### 2.3. Заполнение пропусков и устранение выбросов
# 
# Пропуски обнаружены только в категориальных признаках — заполняем **модой** (наиболее частым значением).
# Аномальные значения числовых признаков устраняем **винзоризацией** по границам `Q1 − 1.5·IQR` и `Q3 + 1.5·IQR` (ограничиваем значения границами, не удаляя строки).

# In[6]:


df_clean = df.copy()

# 1) Заполнение пропусков модой для категориальных признаков
for col in missing[missing > 0].index:
    mode_val = df_clean[col].mode()[0]
    print(f'{col}: пропусков {df[col].isna().sum()} -> заполнено значением «{mode_val}»')
    df_clean[col] = df_clean[col].fillna(mode_val)

# 2) Устранение выбросов винзоризацией по IQR
for col in num_cols:
    low, high, _ = iqr_bounds[col]
    df_clean[col] = df_clean[col].clip(lower=low, upper=high)

print('\nПроверка: всего пропусков после очистки =', int(df_clean.isna().sum().sum()))
display(df_clean[num_cols].describe().T.round(2))


# In[7]:


# Графическая проверка отсутствия пропусков и аномалий
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.heatmap(df_clean.isna(), cbar=False, cmap='YlOrRd', ax=axes[0], yticklabels=False)
axes[0].set_title('Тепловая карта пропусков (после очистки)')
axes[1].barh(['Пропусков'], [df_clean.isna().sum().sum()], color='seagreen')
axes[1].set_xlim(0, 1)
axes[1].set_title('Пропуски после очистки: 0')
plt.tight_layout()
plt.savefig(IMG_DIR / '05_missing_after.png', dpi=120)
plt.show()

plt.figure(figsize=(13, 5))
sns.boxplot(data=df_clean[num_cols], color='lightgreen')
plt.title('BoxPlot числовых признаков (после устранения выбросов)')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(IMG_DIR / '06_boxplot_after.png', dpi=120)
plt.show()

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, col in zip(axes.flat, num_cols):
    sns.histplot(df_clean[col], bins=30, kde=True, ax=ax, color='seagreen')
    ax.set_title(col)
plt.tight_layout()
plt.savefig(IMG_DIR / '07_distributions_after.png', dpi=120)
plt.show()


# ## 3. Генерация новых признаков и кодирование категориальных переменных
# 
# Создадим новые производные признаки:
# 1. `Effective_Study_Hours` — эффективные часы занятий с учётом посещаемости;
# 2. `Sleep_Deficit` — дефицит сна относительно нормы 8 часов;
# 3. `Support_Score` — суммарная оценка поддержки (родители, учителя, мотивация);
# 4. `High_Attendance` — бинарный признак высокой посещаемости (≥ 80 %).
# 
# Категориальные признаки закодируем бинаризацией (Yes/No и High_Attendance) и **OHE** (`pd.get_dummies`).

# In[8]:


df_feat = df_clean.copy()

# Новые числовые признаки
df_feat['Effective_Study_Hours'] = df_feat['Hours_Studied'] * df_feat['Attendance'] / 100.0
df_feat['Sleep_Deficit'] = (8 - df_feat['Sleep_Hours']).clip(lower=0)
ordinal_map = {'Low': 1, 'Medium': 2, 'High': 3}
df_feat['Support_Score'] = (
    df_feat['Parental_Involvement'].map(ordinal_map)
    + df_feat['Teacher_Quality'].map(ordinal_map)
    + df_feat['Motivation_Level'].map(ordinal_map)
)

# Бинаризация признаков
binary_map = {'Yes': 1, 'No': 0}
for col in ['Extracurricular_Activities', 'Internet_Access', 'Learning_Disabilities']:
    df_feat[col + '_Bin'] = df_feat[col].map(binary_map)
df_feat['High_Attendance'] = (df_feat['Attendance'] >= 80).astype(int)

new_features = ['Effective_Study_Hours', 'Sleep_Deficit', 'Support_Score',
                'Extracurricular_Activities_Bin', 'Internet_Access_Bin',
                'Learning_Disabilities_Bin', 'High_Attendance']
print('Сгенерированные признаки:', new_features)
display(df_feat[new_features].head())

# OHE-кодирование категориальных признаков
cat_cols = df_feat.select_dtypes(include=['object', 'str']).columns.tolist()
print('\nКатегориальные признаки для OHE:', cat_cols)
df_encoded = pd.get_dummies(df_feat, columns=cat_cols, drop_first=True, dtype=int)
print('Размер после OHE и генерации признаков:', df_encoded.shape)
display(df_encoded.head())


# ## 4. Стандартизация и нормализация данных
# 
# К числовым признакам (включая новые) применим `StandardScaler` (среднее 0, std 1) и `MinMaxScaler` (диапазон `[0, 1]`). Бинарные и OHE-признаки оставляем без масштабирования.

# In[9]:


scale_cols = [c for c in df_encoded.select_dtypes(include=[np.number]).columns
              if df_encoded[c].nunique() > 2]
print('Признаки для масштабирования:', len(scale_cols))

scaler_std = StandardScaler()
scaler_minmax = MinMaxScaler()

df_std = pd.DataFrame(scaler_std.fit_transform(df_encoded[scale_cols]),
                      columns=[c + '_std' for c in scale_cols], index=df_encoded.index)
df_minmax = pd.DataFrame(scaler_minmax.fit_transform(df_encoded[scale_cols]),
                         columns=[c + '_minmax' for c in scale_cols], index=df_encoded.index)

compare = pd.DataFrame({
    'До (mean)': df_encoded[scale_cols].mean(),
    'До (std)': df_encoded[scale_cols].std(),
    'StandardScaler (mean)': df_std.mean().values,
    'StandardScaler (std)': df_std.std().values,
    'MinMaxScaler (min)': df_minmax.min().values,
    'MinMaxScaler (max)': df_minmax.max().values,
})
display(compare.round(3))

# Итоговый подготовленный датасет
binary_cols = [c for c in df_encoded.columns if c not in scale_cols]
df_final = pd.concat([df_std, df_minmax, df_encoded[binary_cols]], axis=1)
print('Итоговый датасет:', df_final.shape)
display(df_final.head())

col = 'Effective_Study_Hours'
plt.figure(figsize=(10, 5))
sns.kdeplot(df_encoded[col], label='До масштабирования', fill=True, alpha=0.3)
sns.kdeplot(df_std[col + '_std'], label='StandardScaler', fill=True, alpha=0.3)
sns.kdeplot(df_minmax[col + '_minmax'], label='MinMaxScaler', fill=True, alpha=0.3)
plt.title(f'Распределение признака {col} до и после масштабирования')
plt.legend()
plt.tight_layout()
plt.savefig(IMG_DIR / '08_scaling_before_after.png', dpi=120)
plt.show()


# ## Выводы по лабораторной работе № 2
# 
# - Загружен датасет `StudentPerformanceFactors.csv` (6607 строк, 20 признаков).
# - Статистическими и графическими методами (гистограммы, BoxPlot, тепловые карты, корреляции) выявлены пропуски в 3 категориальных признаках (`Teacher_Quality`, `Parental_Education_Level`, `Distance_from_Home`) и выбросы в числовых признаках (`Hours_Studied`, `Tutoring_Sessions`, `Physical_Activity`, `Exam_Score`).
# - Пропуски заполнены модой, выбросы устранены винзоризацией по правилу `1.5·IQR`; повторные графики подтверждают отсутствие пропусков и аномалий.
# - Сгенерировано 4 новых признака (в том числе 2 производных числовых и бинарные флаги), выполнено бинарное и OHE-кодирование категориальных переменных.
# - Применены `StandardScaler` и `MinMaxScaler`; сформирован готовый к анализу датасет без пропусков и выбросов.
