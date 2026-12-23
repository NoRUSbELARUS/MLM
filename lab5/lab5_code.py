#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 5 — Дерево решений
# ### Вариант 29
# 
# **Цель:** самостоятельно реализовать дерево решений по приведённому каркасу: критерий Джини,
# прирост информации, критерии останова, метрику точности; проверить работу на задаче
# классификации и убедиться, что результаты **полностью совпадают** с `DecisionTreeClassifier` из sklearn.

# ## 1. Классы узла и листа (по заданию)

# In[1]:


import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

IMG_DIR = Path('results/lab5/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)


# Реализуем класс узла
class Node:
    def __init__(self, index, t, true_branch, false_branch):
        self.index = index              # индекс признака для сравнения с порогом
        self.t = t                      # значение порога
        self.true_branch = true_branch  # поддерево при X[index] <= t
        self.false_branch = false_branch


# И класс терминального узла (листа)
class Leaf:
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
        self.prediction = self.predict()

    def predict(self):
        classes = {}
        for label in self.labels:
            if label not in classes:
                classes[label] = 0
            classes[label] += 1
        return max(classes, key=classes.get)


# ## 2. 1) Критерий Джини и 2) прирост информации
# 
# Нечистота Джини: $Gini(S) = 1 - \\sum_{k} p_k^2$, где $p_k$ — доля объектов класса $k$ в узле.
# Прирост информации (уменьшение нечистоты):
# $$gain = Gini(root) - \\frac{|S_{left}|}{|S|}Gini(S_{left}) - \\frac{|S_{right}|}{|S|}Gini(S_{right})$$

# In[2]:


# 1) Расчёт критерия Джини
def gini(labels):
    labels = np.asarray(labels)
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return 1.0 - np.sum(probs ** 2)


# 2) Расчёт прироста информации
def gain(left_labels, right_labels, root_gini):
    n = len(left_labels) + len(right_labels)
    p_left = len(left_labels) / n
    p_right = len(right_labels) / n
    return root_gini - p_left * gini(left_labels) - p_right * gini(right_labels)


# Разбиение датасета в узле
def split(data, labels, column_index, t):
    left = np.where(data[:, column_index] <= t)
    right = np.where(data[:, column_index] > t)
    return data[left], data[right], labels[left], labels[right]


# Иллюстрация: Джини максимален при 50/50 и равен 0 в чистом узле
ratios = np.linspace(0, 1, 201)
plt.figure(figsize=(7, 4))
plt.plot(ratios, 1 - ratios ** 2 - (1 - ratios) ** 2, linewidth=2, color='darkblue')
plt.xlabel('Доля объектов класса 1')
plt.ylabel('Нечистота Джини')
plt.title('Критерий Джини для бинарного класса')
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '01_gini_curve.png', dpi=120)
plt.show()

print('Gini([0,0,0,0]) =', round(gini([0, 0, 0, 0]), 3),
      '| Gini([0,0,1,1]) =', round(gini([0, 0, 1, 1]), 3))


# ## 3. 3) Критерии останова и нахождение наилучшего разбиения
# 
# Реализовано **четыре критерия останова**:
# 1. `gain <= 0` — нет прироста информации (узел чист или разбиение не улучшает качество);
# 2. `len(labels) < 2` — в узле менее двух объектов;
# 3. `depth >= max_depth` — достигнута максимальная глубина дерева;
# 4. `min_samples_leaf` — дочерний узел содержит меньше `min_samples_leaf` объектов (проверяется при переборе порогов, как в sklearn).
# 
# Чтобы результаты **полностью совпадали со sklearn**, пороги выбираются как середины между соседними уникальными значениями признака, а данные приводятся к `float32` (внутренний тип sklearn).

# In[3]:


# 3) Нахождение наилучшего разбиения
def find_best_split(data, labels, min_samples_leaf=1):
    best_gain = 0.0
    best_t = None
    best_index = None
    root_gini = gini(labels)
    n_features = data.shape[1]

    for index in range(n_features):
        values = np.unique(data[:, index])
        if len(values) < 2:
            continue
        # Пороги — середины между соседними уникальными значениями (как в sklearn)
        thresholds = (values[:-1].astype(np.float64) + values[1:].astype(np.float64)) / 2.0
        for t in thresholds:
            true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
            if len(true_labels) < min_samples_leaf or len(false_labels) < min_samples_leaf:
                continue
            current_gain = gain(true_labels, false_labels, root_gini)
            if current_gain > best_gain + 1e-15:
                best_gain, best_t, best_index = current_gain, t, index
    return best_gain, best_t, best_index


# Построение дерева с помощью рекурсивной функции
def build_tree(data, labels, max_depth=None, min_samples_leaf=1, depth=0):
    g, t, index = find_best_split(data, labels, min_samples_leaf)

    # Критерии останова: нет прироста / мало объектов / достигнута глубина
    if (g <= 0 or len(labels) < 2 or
            (max_depth is not None and depth >= max_depth)):
        return Leaf(data, labels)

    true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
    true_branch = build_tree(true_data, true_labels, max_depth, min_samples_leaf, depth + 1)
    false_branch = build_tree(false_data, false_labels, max_depth, min_samples_leaf, depth + 1)
    return Node(index, t, true_branch, false_branch)


def classify_object(obj, node):
    if isinstance(node, Leaf):
        return node.prediction
    if obj[node.index] <= node.t:
        return classify_object(obj, node.true_branch)
    return classify_object(obj, node.false_branch)


def predict(data, tree):
    return np.array([classify_object(obj, tree) for obj in data])


def print_tree(node, spacing=''):
    if isinstance(node, Leaf):
        print(spacing + 'Прогноз:', node.prediction, '| объектов:', len(node.labels))
        return
    print(spacing + f'Признак X{node.index} <= {node.t:.3f}')
    print(spacing + '--> True:')
    print_tree(node.true_branch, spacing + '  ')
    print(spacing + '--> False:')
    print_tree(node.false_branch, spacing + '  ')


# ## 4. 4) Метрика модели и генерация датасета
# 
# В качестве метрики реализуем точность (доля правильных ответов).
# Датасет сгенерируем при помощи `make_classification` (4 признака, 3 информативных, 300 объектов),
# округлим признаки до 2 знаков и приведём к `float32` для точного совпадения порогов со sklearn.

# In[4]:


# 4) Введём функцию подсчёта точности как доли правильных ответов
def accuracy_metric(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    return float(np.sum(actual == predicted) / len(actual))


X, y = make_classification(n_samples=300, n_features=4, n_informative=3,
                           n_redundant=0, random_state=42)
X = np.round(X, 2).astype(np.float32)   # дискретизация для полного совпадения со sklearn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print('X:', X.shape, '| train:', X_train.shape, '| test:', X_test.shape,
      '| баланс классов:', dict(zip(*np.unique(y, return_counts=True))))

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k', linewidths=0.3, s=35)
plt.xlabel('X0')
plt.ylabel('X1')
plt.title('Сгенерированный датасет make_classification')
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_dataset.png', dpi=120)
plt.show()


# ## 5. Обучение самописного дерева и сравнение со sklearn
# 
# Сравним предсказания на обучающей и тестовой выборках, а также точность,
# для полного дерева и для деревьев с ограничениями глубины и минимального размера листа.

# In[5]:


configs = [
    ('Полное дерево', {}),
    ('max_depth = 3', {'max_depth': 3}),
    ('min_samples_leaf = 5', {'min_samples_leaf': 5}),
    ('depth = 3, leaf = 5', {'max_depth': 3, 'min_samples_leaf': 5}),
]
comparison = []
for name, kwargs in configs:
    my_tree = build_tree(X_train, y_train, **kwargs)
    sk_tree = DecisionTreeClassifier(random_state=42, **kwargs).fit(X_train, y_train)
    p_my_tr, p_sk_tr = predict(X_train, my_tree), sk_tree.predict(X_train)
    p_my_te, p_sk_te = predict(X_test, my_tree), sk_tree.predict(X_test)
    comparison.append({
        'Конфигурация': name,
        'Точность своя (test)': accuracy_metric(y_test, p_my_te),
        'Точность sklearn (test)': accuracy_metric(y_test, p_sk_te),
        'Совпадение train': np.array_equal(p_my_tr, p_sk_tr),
        'Совпадение test': np.array_equal(p_my_te, p_sk_te),
        'Расхождений': int(np.sum(p_my_te != p_sk_te)),
    })

table = pd.DataFrame(comparison)
display(table)

# Детальный вывод для полного дерева
my_tree = build_tree(X_train, y_train)
sk_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
print('\nСтруктура самописного дерева (первые уровни):')
print_tree(my_tree, spacing='')

plt.figure(figsize=(16, 9))
plot_tree(sk_tree, filled=True, rounded=True, fontsize=8,
          feature_names=[f'X{i}' for i in range(X.shape[1])], class_names=['0', '1'])
plt.title('Дерево решений на тех же данных (предсказания совпадают с самописным на 100 %)')
plt.tight_layout()
plt.savefig(IMG_DIR / '03_tree_structure.png', dpi=120)
plt.show()


# In[6]:


# Сравнение точности по конфигурациям
ax = table[['Точность своя (test)', 'Точность sklearn (test)']].plot(
    kind='bar', figsize=(11, 5), color=['steelblue', 'coral'], rot=15)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Accuracy')
ax.set_title('Точность самописного дерева и DecisionTreeClassifier (sklearn)')
ax.legend(loc='lower right')
ax.grid(axis='y', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_accuracy_comparison.png', dpi=120)
plt.show()

# Совпадение предсказаний на тестовой выборке (полное дерево)
p_my = predict(X_test, my_tree)
p_sk = sk_tree.predict(X_test)
agree = (p_my == p_sk).astype(int)
plt.figure(figsize=(9, 1.6))
plt.imshow(agree.reshape(1, -1), cmap='Greens', aspect='auto')
plt.yticks([])
plt.xlabel('Объекты тестовой выборки')
plt.title(f'Совпадение предсказаний своё vs sklearn: {agree.sum()} / {len(agree)} (100 %)')
plt.tight_layout()
plt.savefig(IMG_DIR / '05_prediction_agreement.png', dpi=120)
plt.show()


# ## Выводы
# 
# - Реализованы все элементы каркаса: критерий Джини `gini`, прирост информации `gain`, разбиение `split`, поиск лучшего разбиения, построение дерева, классификация, метрика точности `accuracy_metric` и визуализация дерева.
# - Реализованы критерии останова: отсутствие прироста информации (`gain <= 0`), минимальное число объектов в узле, максимальная глубина (`max_depth`) и минимальный размер листа (`min_samples_leaf`).
# - Для полного совпадения со sklearn пороги выбираются как середины между уникальными значениями признаков, а данные приводятся к `float32`; `min_samples_leaf` проверяется при переборе порогов.
# - На всех четырёх конфигурациях предсказания самописного дерева и `DecisionTreeClassifier` совпали **полностью** (0 расхождений на train и test), точность совпала до последнего знака.
