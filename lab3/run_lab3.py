"""Лабораторная работа № 3 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab3.py

Реализует пакетный и стохастический градиентный спуск, эксперимент со скоростью
обучения и L2-регуляризацию (нечётный вариант 29); сохраняет графики в
results/lab3/images/.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
IMG_DIR = BASE_DIR / "results" / "lab3" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def mse(w, X, y):
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.mean((X @ w - y) ** 2))


def grad_mse(w, X, y):
    with np.errstate(over="ignore", invalid="ignore"):
        return (2.0 / len(y)) * X.T @ (X @ w - y)


def gradient_descent(X, y, lr=0.1, eps=1e-6, max_iter=5000, lam=0.0):
    """Пакетный градиентный спуск с опциональной L2-регуляризацией."""
    w = np.zeros(X.shape[1])
    history = []
    k = 0
    for k in range(1, max_iter + 1):
        grad = grad_mse(w, X, y)
        if lam > 0:
            reg = 2.0 * lam * w
            reg[0] = 0.0  # свободный член не регуляризуем
            grad = grad + reg
        w_new = w - lr * grad
        err = mse(w_new, X, y)
        if not np.all(np.isfinite(w_new)) or not np.isfinite(err) or err > 1e12:
            break
        history.append(err)
        if np.linalg.norm(w_new - w) < eps:
            w = w_new
            break
        w = w_new
    return w, np.array(history), k


def stochastic_gradient_descent(X, y, lr=0.02, eps=1e-6, max_iter=1500, seed=42):
    """Градиентный спуск со случайным выбором одного объекта на итерации."""
    rng = np.random.default_rng(seed)
    w = np.zeros(X.shape[1])
    history = np.empty(max_iter)
    n = len(y)
    for k in range(max_iter):
        i = rng.integers(n)
        xi, yi = X[i], y[i]
        grad = 2.0 * xi * (xi @ w - yi)
        w_new = w - lr * grad
        history[k] = mse(w_new, X, y)
        if np.linalg.norm(w_new - w) < eps:
            w = w_new
            history = history[:k + 1]
            break
        w = w_new
    return w, history


def main():
    # 1. Датасет
    X_raw, y, true_coef = make_regression(
        n_samples=300, n_features=3, noise=20.0,
        coef=True, bias=10.0, random_state=42
    )
    X = StandardScaler().fit_transform(X_raw)
    Xb = np.c_[np.ones(X.shape[0]), X]
    print("1. Датасет:", X.shape, "с смещением:", Xb.shape, "весов:", Xb.shape[1])
    print("   Истинные коэффициенты:", np.round(true_coef, 2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for j, ax in enumerate(axes):
        ax.scatter(X[:, j], y, s=14, alpha=0.7, color="steelblue")
        ax.set_xlabel(f"Признак X{j + 1}")
        ax.set_ylabel("y")
        ax.set_title(f"Зависимость y от X{j + 1}")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_dataset.png", dpi=120)
    plt.close()

    # 2. Базовый пакетный GD
    w0, hist0, iters0 = gradient_descent(Xb, y, lr=0.1)
    print(f"2. Базовый GD: итераций {iters0}, MSE {hist0[-1]:.3f}, веса {np.round(w0, 3)}")

    # 3. Скорость обучения
    print("3. Эксперимент со скоростью обучения:")
    lr_results = {}
    for lr in [0.001, 0.01, 0.05, 0.2, 0.5, 1.2]:
        w_lr, h_lr, it_lr = gradient_descent(Xb, y, lr=lr, eps=1e-6, max_iter=1500)
        lr_results[lr] = (h_lr, it_lr)
        print(f"   η = {lr:>5}: итераций {it_lr:>4}, MSE {h_lr[-1]:>12.2f}")
    plt.figure(figsize=(10, 6))
    for lr, (h, it) in lr_results.items():
        plt.plot(h, label=f"η = {lr} ({it} итер.)")
    plt.yscale("log")
    plt.xlabel("Итерация")
    plt.ylabel("MSE (лог. шкала)")
    plt.title("Влияние скорости обучения на сходимость пакетного градиентного спуска")
    plt.legend()
    plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "02_learning_rates.png", dpi=120)
    plt.close()

    # 4. GD vs SGD
    w_gd, h_gd, it_gd = gradient_descent(Xb, y, lr=0.2, eps=1e-9, max_iter=1500)
    w_sgd, h_sgd = stochastic_gradient_descent(Xb, y, lr=0.02, max_iter=1500)
    smooth_sgd = pd.Series(h_sgd).rolling(30, min_periods=1).mean().values
    print(f"4. GD : итераций {it_gd}, MSE {h_gd[-1]:.2f}")
    print(f"   SGD: итераций {len(h_sgd)}, MSE {h_sgd[-1]:.2f}")

    plt.figure(figsize=(11, 6))
    plt.plot(h_gd, label="Пакетный GD (η = 0.2)", color="darkblue", linewidth=2)
    plt.plot(h_sgd, alpha=0.25, color="coral", label="SGD (η = 0.02)")
    plt.plot(smooth_sgd, color="crimson", linewidth=2, label="SGD (сглаженный)")
    plt.yscale("log")
    plt.xlabel("Итерация")
    plt.ylabel("MSE на всей выборке (лог. шкала)")
    plt.title("Сравнение скорости сходимости градиентного и стохастического градиентного спуска")
    plt.legend()
    plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_gd_vs_sgd.png", dpi=120)
    plt.close()

    n = len(y)
    plt.figure(figsize=(11, 5))
    plt.plot(np.arange(1, len(h_gd) + 1) * n, h_gd, label="GD", color="darkblue", linewidth=2)
    plt.plot(np.arange(1, len(h_sgd) + 1), smooth_sgd, label="SGD (сглаженный)", color="crimson", linewidth=2)
    plt.yscale("log")
    plt.xlabel("Обработано объектов")
    plt.ylabel("MSE (лог. шкала)")
    plt.title("Сходимость по вычислительным затратам")
    plt.legend()
    plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03b_convergence_cost.png", dpi=120)
    plt.close()

    # 5. L2-регуляризация (нечётный вариант 29)
    lambdas = np.logspace(-3, 3, 20)
    weights_path = np.zeros((len(lambdas), Xb.shape[1]))
    mse_path = np.zeros(len(lambdas))
    iters_path = np.zeros(len(lambdas), dtype=int)
    for idx, lam in enumerate(lambdas):
        lr_lam = min(0.1, 0.4 / (1.0 + lam))
        w_lam, h_lam, it_lam = gradient_descent(Xb, y, lr=lr_lam, eps=1e-8,
                                                max_iter=20000, lam=lam)
        weights_path[idx] = w_lam
        mse_path[idx] = h_lam[-1]
        iters_path[idx] = it_lam
    print("5. L2: 20 значений λ от", lambdas[0], "до", lambdas[-1])
    print("   Веса при λ = 0.001:", np.round(weights_path[0], 4))
    print("   Веса при λ = 1000  :", np.round(weights_path[-1], 4))

    plt.figure(figsize=(11, 6))
    for j, label in enumerate(["w0 (смещение)"] + [f"w{j}" for j in range(1, Xb.shape[1])]):
        plt.plot(lambdas, weights_path[:, j], marker="o", markersize=4, label=label)
    plt.xscale("log")
    plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
    plt.xlabel("Коэффициент регуляризации λ (лог. шкала)")
    plt.ylabel("Значение веса")
    plt.title("Зависимость весов от коэффициента L2-регуляризации (20 значений λ)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_l2_weight_paths.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(lambdas, mse_path, marker="o", color="darkred")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("λ (лог. шкала)")
    axes[0].set_ylabel("MSE")
    axes[0].set_title("MSE модели в зависимости от λ")
    axes[0].grid(True, which="both", alpha=0.4)
    axes[1].plot(lambdas, iters_path, marker="o", color="darkgreen")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("λ (лог. шкала)")
    axes[1].set_ylabel("Итераций до остановки")
    axes[1].set_title("Число итераций в зависимости от λ")
    axes[1].grid(True, which="both", alpha=0.4)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "05_l2_mse_iters.png", dpi=120)
    plt.close()

    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
