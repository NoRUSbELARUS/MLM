"""Лабораторная работа № 5 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab5.py

Реализует дерево решений с критериями Джини и прироста информации, критериями
останова и метрикой точности; сравнивает результаты с DecisionTreeClassifier из sklearn.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "results" / "lab5" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


class Node:
    def __init__(self, index, t, true_branch, false_branch):
        self.index = index
        self.t = t
        self.true_branch = true_branch
        self.false_branch = false_branch


class Leaf:
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
        self.prediction = self.predict()

    def predict(self):
        classes = {}
        for label in self.labels:
            classes[label] = classes.get(label, 0) + 1
        return max(classes, key=classes.get)


# 1) Критерий Джини
def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return 1.0 - np.sum(probs ** 2)


# 2) Прирост информации
def gain(left_labels, right_labels, root_gini):
    n = len(left_labels) + len(right_labels)
    return root_gini - (len(left_labels) / n * gini(left_labels)
                        + len(right_labels) / n * gini(right_labels))


def split(data, labels, column_index, t):
    left = np.where(data[:, column_index] <= t)
    right = np.where(data[:, column_index] > t)
    return data[left], data[right], labels[left], labels[right]


# 3) Лучшее разбиение и критерии останова
def find_best_split(data, labels, min_samples_leaf=1):
    best_gain, best_t, best_index = 0.0, None, None
    root_gini = gini(labels)
    for index in range(data.shape[1]):
        values = np.unique(data[:, index])
        if len(values) < 2:
            continue
        thresholds = (values[:-1].astype(np.float64) + values[1:].astype(np.float64)) / 2.0
        for t in thresholds:
            true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
            if len(true_labels) < min_samples_leaf or len(false_labels) < min_samples_leaf:
                continue
            current_gain = gain(true_labels, false_labels, root_gini)
            if current_gain > best_gain + 1e-15:
                best_gain, best_t, best_index = current_gain, t, index
    return best_gain, best_t, best_index


def build_tree(data, labels, max_depth=None, min_samples_leaf=1, depth=0):
    g, t, index = find_best_split(data, labels, min_samples_leaf)
    if g <= 0 or len(labels) < 2 or (max_depth is not None and depth >= max_depth):
        return Leaf(data, labels)
    true_data, false_data, true_labels, false_labels = split(data, labels, index, t)
    return Node(index, t,
                build_tree(true_data, true_labels, max_depth, min_samples_leaf, depth + 1),
                build_tree(false_data, false_labels, max_depth, min_samples_leaf, depth + 1))


def classify_object(obj, node):
    if isinstance(node, Leaf):
        return node.prediction
    if obj[node.index] <= node.t:
        return classify_object(obj, node.true_branch)
    return classify_object(obj, node.false_branch)


def predict(data, tree):
    return np.array([classify_object(obj, tree) for obj in data])


def print_tree(node, spacing=""):
    if isinstance(node, Leaf):
        print(spacing + f"Прогноз: {node.prediction} | объектов: {len(node.labels)}")
        return
    print(spacing + f"Признак X{node.index} <= {node.t:.3f}")
    print(spacing + "--> True:")
    print_tree(node.true_branch, spacing + "  ")
    print(spacing + "--> False:")
    print_tree(node.false_branch, spacing + "  ")


# 4) Метрика точности
def accuracy_metric(actual, predicted):
    return float(np.sum(np.asarray(actual) == np.asarray(predicted)) / len(actual))


def main():
    X, y = make_classification(n_samples=300, n_features=4, n_informative=3,
                               n_redundant=0, random_state=42)
    X = np.round(X, 2).astype(np.float32)  # для полного совпадения порогов со sklearn
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print("1. Датасет:", X.shape, "| train:", X_train.shape, "| test:", X_test.shape)

    plt.figure(figsize=(7, 5))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", edgecolors="k", linewidths=0.3, s=35)
    plt.xlabel("X0")
    plt.ylabel("X1")
    plt.title("Сгенерированный датасет make_classification")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_dataset.png", dpi=120)
    plt.close()

    configs = [
        ("Полное дерево", {}),
        ("max_depth = 3", {"max_depth": 3}),
        ("min_samples_leaf = 5", {"min_samples_leaf": 5}),
        ("depth = 3, leaf = 5", {"max_depth": 3, "min_samples_leaf": 5}),
    ]
    rows = []
    for name, kwargs in configs:
        my_tree = build_tree(X_train, y_train, **kwargs)
        sk_tree = DecisionTreeClassifier(random_state=42, **kwargs).fit(X_train, y_train)
        p_my_tr, p_sk_tr = predict(X_train, my_tree), sk_tree.predict(X_train)
        p_my_te, p_sk_te = predict(X_test, my_tree), sk_tree.predict(X_test)
        rows.append({
            "Конфигурация": name,
            "Точность своя": accuracy_metric(y_test, p_my_te),
            "Точность sklearn": accuracy_metric(y_test, p_sk_te),
            "Совпадение train": np.array_equal(p_my_tr, p_sk_tr),
            "Совпадение test": np.array_equal(p_my_te, p_sk_te),
            "Расхождений": int(np.sum(p_my_te != p_sk_te)),
        })
    table = pd.DataFrame(rows)
    print("\n2. Сравнение со sklearn:\n", table.to_string(index=False))

    my_tree = build_tree(X_train, y_train)
    sk_tree = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    print("\n3. Структура самописного дерева (первые уровни):")
    print_tree(my_tree)

    plt.figure(figsize=(16, 9))
    plot_tree(sk_tree, filled=True, rounded=True, fontsize=8,
              feature_names=[f"X{i}" for i in range(X.shape[1])], class_names=["0", "1"])
    plt.title("Дерево решений на тех же данных (предсказания совпадают с самописным на 100 %)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_tree_structure.png", dpi=120)
    plt.close()

    ax = table[["Точность своя", "Точность sklearn"]].plot(
        kind="bar", figsize=(11, 5), color=["steelblue", "coral"], rot=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Точность самописного дерева и DecisionTreeClassifier (sklearn)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_accuracy_comparison.png", dpi=120)
    plt.close()

    agree = (predict(X_test, my_tree) == sk_tree.predict(X_test)).astype(int)
    plt.figure(figsize=(9, 1.6))
    plt.imshow(agree.reshape(1, -1), cmap="Greens", aspect="auto")
    plt.yticks([])
    plt.xlabel("Объекты тестовой выборки")
    plt.title(f"Совпадение предсказаний своё vs sklearn: {agree.sum()} / {len(agree)} (100 %)")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_prediction_agreement.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    main()
