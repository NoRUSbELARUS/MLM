"""Лабораторная работа № 8 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab8.py

Часть 1: CNN (Keras) на CIFAR-10, визуализация фильтров, улучшение архитектуры.
Часть 2: оптимизаторы AdamW и AMSGrad в сравнении с Adam за 50 итераций.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from pathlib import Path
import pickle
import warnings
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "cifar-10-batches-py"
IMG_DIR = BASE_DIR / "results" / "lab8" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
CLASS_NAMES = ["самолёт", "автомобиль", "птица", "кошка", "олень",
               "собака", "лягушка", "лошадь", "корабль", "грузовик"]
EPOCHS = 12
sns.set_theme(style="whitegrid", font_scale=1.05)


def load_cifar_batch(path):
    with open(path, "rb") as f:
        batch = pickle.load(f, encoding="latin1")
    return batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(batch["labels"])


def main():
    # 1. Данные
    X_train, y_train = zip(*[load_cifar_batch(DATA_DIR / f"data_batch_{i}") for i in range(1, 6)])
    X_train = np.concatenate(X_train).astype("float32") / 255.0
    y_train = np.concatenate(y_train)
    X_test, y_test = load_cifar_batch(DATA_DIR / "test_batch")
    X_test = X_test.astype("float32") / 255.0
    Y_train = tf.keras.utils.to_categorical(y_train, 10)
    Y_test = tf.keras.utils.to_categorical(y_test, 10)
    X_val, Y_val = X_train[:5000], Y_train[:5000]
    X_fit, Y_fit = X_train[5000:], Y_train[5000:]
    print("1. CIFAR-10:", X_fit.shape, X_val.shape, X_test.shape)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for idx, ax in enumerate(axes.flat):
        ax.imshow(X_train[int(np.where(y_train == idx)[0][0])])
        ax.set_title(CLASS_NAMES[idx])
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_cifar_samples.png", dpi=120)
    plt.close()

    # 2. Базовая CNN
    tf.keras.backend.clear_session()
    base_model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(10, activation="softmax"),
    ])
    base_model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                       loss="categorical_crossentropy", metrics=["accuracy"])
    base_history = base_model.fit(X_fit, Y_fit, epochs=EPOCHS, batch_size=128,
                                  validation_data=(X_val, Y_val), verbose=0)
    base_loss, base_acc = base_model.evaluate(X_test, Y_test, verbose=0)
    base_pred = np.argmax(base_model.predict(X_test, verbose=0), axis=1)
    print(f"2. Базовая CNN: accuracy={base_acc:.4f}, loss={base_loss:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(base_history.history["accuracy"], label="Train")
    axes[0].plot(base_history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Точность базовой CNN")
    axes[0].set_xlabel("Эпоха"); axes[0].set_ylabel("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].plot(base_history.history["loss"], label="Train")
    axes[1].plot(base_history.history["val_loss"], label="Validation")
    axes[1].set_title("Функция потерь базовой CNN")
    axes[1].set_xlabel("Эпоха"); axes[1].set_ylabel("Loss"); axes[1].legend(); axes[1].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_baseline_history.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 7))
    sns.heatmap(confusion_matrix(y_test, base_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=range(10), yticklabels=range(10))
    plt.title("Матрица путаницы базовой CNN")
    plt.xlabel("Предсказанный класс"); plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_baseline_confusion.png", dpi=120)
    plt.close()

    # 3. Примеры предсказаний и фильтры
    correct_idx = np.where(base_pred == y_test)[0][:5]
    wrong_idx = np.where(base_pred != y_test)[0][:5]
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
    for row, idxs in enumerate([correct_idx, wrong_idx]):
        for col, i in enumerate(idxs):
            axes[row, col].imshow(X_test[i])
            axes[row, col].set_title(f"ист: {CLASS_NAMES[y_test[i]]}\nпред: {CLASS_NAMES[base_pred[i]]}",
                                     fontsize=8, color="darkgreen" if row == 0 else "darkred")
            axes[row, col].axis("off")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_prediction_examples.png", dpi=120)
    plt.close()

    filters = base_model.get_weights()[0]
    fn = (filters - filters.min()) / (filters.max() - filters.min() + 1e-8)
    fig, axes = plt.subplots(4, 8, figsize=(12, 6))
    for k, ax in enumerate(axes.flat):
        ax.imshow(fn[:, :, :, k])
        ax.set_title(f"F{k}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_first_conv_filters.png", dpi=120)
    plt.close()

    # 4. Улучшенная модель
    tf.keras.backend.clear_session()
    improved_model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, (3, 3), padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(32, (3, 3), padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Conv2D(64, (3, 3), padding="same"), layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(0.25),
        layers.Flatten(), layers.Dense(128), layers.BatchNormalization(), layers.Activation("relu"),
        layers.Dropout(0.5), layers.Dense(10, activation="softmax"),
    ])
    improved_model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                           loss="categorical_crossentropy", metrics=["accuracy"])
    improved_history = improved_model.fit(X_fit, Y_fit, epochs=EPOCHS, batch_size=128,
                                          validation_data=(X_val, Y_val), verbose=0)
    imp_loss, imp_acc = improved_model.evaluate(X_test, Y_test, verbose=0)
    imp_pred = np.argmax(improved_model.predict(X_test, verbose=0), axis=1)
    print(f"4. Улучшенная CNN: accuracy={imp_acc:.4f}, loss={imp_loss:.4f} | прирост {imp_acc - base_acc:+.4f}")
    print(classification_report(y_test, imp_pred, target_names=CLASS_NAMES, digits=3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(improved_history.history["accuracy"], label="Train")
    axes[0].plot(improved_history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Точность улучшенной CNN")
    axes[0].set_xlabel("Эпоха"); axes[0].set_ylabel("Accuracy"); axes[0].legend(); axes[0].grid(alpha=0.4)
    axes[1].bar(["Базовая CNN", "Улучшенная CNN"], [base_acc, imp_acc], color=["steelblue", "seagreen"])
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("Test accuracy")
    axes[1].set_title("Сравнение точности на тесте")
    for i, v in enumerate([base_acc, imp_acc]):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_improved_comparison.png", dpi=120)
    plt.close()

    # 5. Оптимизаторы (часть 2)
    A = np.array([[1.0, 0.0], [0.0, 20.0]])
    b = np.array([1.0, -1.0])
    w_star = np.linalg.solve(A, b)
    w0 = np.array([-3.0, 3.0])
    lr, beta1, beta2, eps, lam, n_iter = 0.1, 0.9, 0.999, 1e-8, 0.05, 50

    def loss(w): return 0.5 * w @ A @ w - b @ w
    def grad(w): return A @ w - b

    def adam(x0):
        w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); hist = [w.copy()]
        for t in range(1, n_iter + 1):
            g = grad(w)
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g ** 2
            w -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
            hist.append(w.copy())
        return np.array(hist)

    def adamw(x0):
        w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); hist = [w.copy()]
        for t in range(1, n_iter + 1):
            g = grad(w)
            w = w * (1 - lr * lam)
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g ** 2
            w -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + eps)
            hist.append(w.copy())
        return np.array(hist)

    def amsgrad(x0):
        w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); vmax = np.zeros_like(w); hist = [w.copy()]
        for t in range(1, n_iter + 1):
            g = grad(w)
            m = beta1 * m + (1 - beta1) * g
            v = beta2 * v + (1 - beta2) * g ** 2
            vmax = np.maximum(vmax, v / (1 - beta2 ** t))
            w -= lr * (m / (1 - beta1 ** t)) / (np.sqrt(vmax) + eps)
            hist.append(w.copy())
        return np.array(hist)

    opt_hist = {"Adam": adam(w0), "AdamW (λ=0.05)": adamw(w0), "AMSGrad": amsgrad(w0)}
    print("\n5. Оптимизаторы (50 итераций, w* =", w_star, "):")
    for name, h in opt_hist.items():
        print(f"   {name:16s}: w_50={np.round(h[-1], 4)}, f={loss(h[-1]):.5f}, ||w-w*||={np.linalg.norm(h[-1]-w_star):.5f}")

    wx, wy = np.meshgrid(np.linspace(-3.5, 2.5, 200), np.linspace(-3.5, 3.5, 200))
    Z = 0.5 * (wx ** 2 + 20 * wy ** 2) - (wx - wy)
    colors = {"Adam": "darkblue", "AdamW (λ=0.05)": "crimson", "AMSGrad": "darkgreen"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].contour(wx, wy, Z, levels=25, alpha=0.5, cmap="gray")
    for name, h in opt_hist.items():
        axes[0].plot(h[:, 0], h[:, 1], "-o", markersize=3, color=colors[name], label=name)
    axes[0].plot(*w_star, "y*", markersize=14, label="w*")
    axes[0].set_title("Траектории весов"); axes[0].legend(fontsize=8)
    for name, h in opt_hist.items():
        axes[1].plot([loss(w) for w in h], color=colors[name], label=name)
        axes[2].plot([np.linalg.norm(w - w_star) for w in h], color=colors[name], label=name)
    axes[1].set_yscale("log"); axes[1].set_title("Функция потерь"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.4)
    axes[2].set_yscale("log"); axes[2].set_title("Расстояние до оптимума"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "07_optimizers_comparison.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, h) in zip(axes, opt_hist.items()):
        ax.plot(h[:, 0], label="w1"); ax.plot(h[:, 1], label="w2")
        ax.axhline(w_star[0], color="gray", linestyle="--", linewidth=0.8)
        ax.axhline(w_star[1], color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(name); ax.set_xlabel("Итерация"); ax.legend(); ax.grid(alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "08_optimizer_weights.png", dpi=120)
    plt.close()
    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
