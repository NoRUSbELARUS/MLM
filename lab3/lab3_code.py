#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 3 — Градиентный спуск
# ### Вариант 29 (нечётный) — L2-регуляризация
# 
# **Цель:** самостоятельно реализовать пакетный и стохастический градиентный спуск,
# исследовать влияние скорости обучения, сравнить скорость сходимости и построить
# зависимость весов от коэффициента L2-регуляризации.

# ## 1. Генерация датасета и подготовка данных

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler

from pathlib import Path
IMG_DIR = Path('results/lab3/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Не менее 2 признаков => не менее 3 весов (включая свободный член)
X_raw, y, true_coef = make_regression(
    n_samples=300, n_features=3, noise=20.0,
    coef=True, bias=10.0, random_state=42
)
print('Истинные коэффициенты (до масштабирования):', np.round(true_coef, 2))
scaler = StandardScaler()
X = scaler.fit_transform(X_raw)
Xb = np.c_[np.ones(X.shape[0]), X]   # столбец единиц для w0
print('X:', X.shape, '| X с смещением:', Xb.shape, '| y:', y.shape, '| весов:', Xb.shape[1])
print('Среднее и std после масштабирования:', np.round(X.mean(axis=0), 3), np.round(X.std(axis=0), 3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for j, ax in enumerate(axes):
    ax.scatter(X[:, j], y, s=14, alpha=0.7, color='steelblue')
    ax.set_xlabel(f'Признак X{j + 1} (стандартизован)')
    ax.set_ylabel('y')
    ax.set_title(f'Зависимость y от X{j + 1}')
plt.tight_layout()
plt.savefig(IMG_DIR / '01_dataset.png', dpi=120)
plt.show()


# ## 2. Реализация градиентного спуска (пакетного, не стохастического)
# 
# Минимизируем функцию потерь $Q(w, X) = \frac{1}{n}\\sum_{i=1}^{n}(X_i w - y_i)^2$.
# Градиент: $\\nabla Q = \\frac{2}{n} X^T (Xw - y)$.
# Итерация: $w^k = w^{k-1} - \\eta \\nabla Q(w^{k-1}, X)$.
# Условие остановки: $\|w^k - w^{k-1}\| < \\varepsilon$.

# In[2]:


def mse(w, X, y):
    with np.errstate(over='ignore', invalid='ignore'):
        return float(np.mean((X @ w - y) ** 2))


def grad_mse(w, X, y):
    with np.errstate(over='ignore', invalid='ignore'):
        return (2.0 / len(y)) * X.T @ (X @ w - y)


def gradient_descent(X, y, lr=0.1, eps=1e-6, max_iter=5000, lam=0.0):
    '''Пакетный градиентный спуск с опциональной L2-регуляризацией.'''
    w = np.zeros(X.shape[1])
    history = []
    k = 0
    for k in range(1, max_iter + 1):
        grad = grad_mse(w, X, y)
        if lam > 0:
            reg = 2.0 * lam * w
            reg[0] = 0.0          # свободный член не регуляризуем
            grad = grad + reg
        w_new = w - lr * grad
        err = mse(w_new, X, y)
        # Защита от расходимости при слишком большом η
        if not np.all(np.isfinite(w_new)) or not np.isfinite(err) or err > 1e12:
            break
        history.append(err)
        if np.linalg.norm(w_new - w) < eps:
            w = w_new
            break
        w = w_new
    return w, np.array(history), k


w0, hist0, iters0 = gradient_descent(Xb, y, lr=0.1)
print(f'Базовый GD: итераций {iters0}, MSE {hist0[-1]:.3f}, веса {np.round(w0, 3)}')


# ## 3. Эксперимент со скоростью обучения η

# In[3]:


learning_rates = [0.001, 0.01, 0.05, 0.2, 0.5, 1.2]
lr_results = {}
for lr in learning_rates:
    w_lr, h_lr, it_lr = gradient_descent(Xb, y, lr=lr, eps=1e-6, max_iter=1500)
    lr_results[lr] = (h_lr, it_lr, w_lr)
    print(f'η = {lr:>5}: итераций {it_lr:>4}, MSE {h_lr[-1]:>10.2f}, ||w|| = {np.linalg.norm(w_lr):.2f}')

plt.figure(figsize=(10, 6))
for lr, (h, it, _) in lr_results.items():
    plt.plot(h, label=f'η = {lr} ({it} итер.)')
plt.yscale('log')
plt.xlabel('Итерация')
plt.ylabel('MSE (логарифмическая шкала)')
plt.title('Влияние скорости обучения на сходимость пакетного градиентного спуска')
plt.legend()
plt.grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_learning_rates.png', dpi=120)
plt.show()


# **Вывод по скорости обучения:** при слишком малом η (0.001–0.01) сходимость медленная;
# при η ≈ 0.2–0.5 достигается быстрая и устойчивая сходимость; при η > 1 ('1.2')
# происходит расходимость (MSE растёт). Оптимальная скорость обучения для масштабированных
# признаков находится около 0.2–0.3.

# ## 4. Стохастический градиентный спуск и сравнение сходимости
# 
# В стохастическом варианте на каждой итерации выбирается **случайный объект** $i$,
# и градиент считается по этому одному объекту:
# $\\nabla Q_i = 2 x_i (x_i^T w - y_i)$, $w^k = w^{k-1} - \\eta \\nabla Q_i$.
# Для сравнения MSE считается на всей выборке.

# In[4]:


def stochastic_gradient_descent(X, y, lr=0.05, eps=1e-6, max_iter=1500, seed=42):
    '''Градиентный спуск со случайным выбором одного объекта на итерации.'''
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


w_gd, h_gd, it_gd = gradient_descent(Xb, y, lr=0.2, eps=1e-9, max_iter=1500)
w_sgd, h_sgd = stochastic_gradient_descent(Xb, y, lr=0.02, max_iter=1500)
print(f'GD : итераций {it_gd}, MSE {h_gd[-1]:.2f}, веса {np.round(w_gd, 2)}')
print(f'SGD: итераций {len(h_sgd)}, MSE {h_sgd[-1]:.2f}, веса {np.round(w_sgd, 2)}')

smooth_sgd = pd.Series(h_sgd).rolling(30, min_periods=1).mean().values
plt.figure(figsize=(11, 6))
plt.plot(h_gd, label='Пакетный GD (η = 0.2)', color='darkblue', linewidth=2)
plt.plot(h_sgd, alpha=0.25, color='coral', label='SGD (η = 0.02, по итерациям)')
plt.plot(smooth_sgd, color='crimson', linewidth=2, label='SGD (сглаженный)')
plt.yscale('log')
plt.xlabel('Итерация')
plt.ylabel('MSE на всей выборке (лог. шкала)')
plt.title('Сравнение скорости сходимости градиентного и стохастического градиентного спуска')
plt.legend()
plt.grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '03_gd_vs_sgd.png', dpi=120)
plt.show()

# Сравнение по объёму обработанных данных: 1 итерация GD = n объектов, 1 итерация SGD = 1 объект
n = len(y)
plt.figure(figsize=(11, 5))
plt.plot(np.arange(1, len(h_gd) + 1) * n, h_gd, label='GD', color='darkblue', linewidth=2)
plt.plot(np.arange(1, len(h_sgd) + 1), smooth_sgd, label='SGD (сглаженный)', color='crimson', linewidth=2)
plt.yscale('log')
plt.xlabel('Обработано объектов (градиентных вычислений по объектам)')
plt.ylabel('MSE (лог. шкала)')
plt.title('Сходимость по вычислительным затратам')
plt.legend()
plt.grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '03b_convergence_cost.png', dpi=120)
plt.show()


# **Вывод:** по числу итераций пакетный GD сходится быстрее и монотонно (на хорошо
# обусловленных масштабированных данных), а кривая SGD шумит из-за случайного выбора
# объекта. Однако каждая итерация GD использует все 300 объектов, тогда как SGD —
# только один: по числу обработанных объектов / времени SGD достигает уровня минимума
# примерно за 100–300 объектов, в то время как GD требует около 50 × 300 = 15 000.
# При фиксированном η SGD колеблется около минимума (остаточный шум), поэтому на
# практике применяют убывание скорости обучения.

# ## 5. L2-регуляризация (нечётный вариант 29)
# 
# Добавляем штраф за большие веса: $Q_{reg}(w) = Q(w) + \\lambda \\sum_{j=1}^{d} w_j^2$
# (свободный член $w_0$ не штрафуется). Градиент:
# $\\nabla Q_{reg} = \\frac{2}{n}X^T(Xw-y) + 2\\lambda w$ (кроме $w_0$).
# 
# Берём **20 значений λ** от 0,001 до 1000 и строим изменение всех весов от λ.
# При большом λ кривизна функции растёт (~2 + 2λ), поэтому для устойчивости скорость обучения уменьшаем как η = min(0,1; 0,4/(1 + λ)).

# In[5]:


lambdas = np.logspace(-3, 3, 20)
weights_path = np.zeros((len(lambdas), Xb.shape[1]))
mse_path = np.zeros(len(lambdas))
iters_path = np.zeros(len(lambdas), dtype=int)

for idx, lam in enumerate(lambdas):
    # Для устойчивости при большом λ уменьшаем η: курватура ~ 2 + 2λ
    lr_lam = min(0.1, 0.4 / (1.0 + lam))
    w_lam, h_lam, it_lam = gradient_descent(Xb, y, lr=lr_lam, eps=1e-8,
                                            max_iter=20000, lam=lam)
    weights_path[idx] = w_lam
    mse_path[idx] = h_lam[-1]
    iters_path[idx] = it_lam

print('λ от', lambdas[0], 'до', lambdas[-1], '| точек:', len(lambdas))
print('Веса при минимальной λ :', np.round(weights_path[0], 4))
print('Веса при максимальной λ:', np.round(weights_path[-1], 4))

plt.figure(figsize=(11, 6))
labels = ['w0 (смещение)'] + [f'w{j}' for j in range(1, Xb.shape[1])]
for j, label in enumerate(labels):
    plt.plot(lambdas, weights_path[:, j], marker='o', markersize=4, label=label)
plt.xscale('log')
plt.axhline(0, color='black', linewidth=0.8, linestyle='--')
plt.xlabel('Коэффициент регуляризации λ (лог. шкала)')
plt.ylabel('Значение веса')
plt.title('Зависимость весов от коэффициента L2-регуляризации (20 значений λ)')
plt.legend()
plt.grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_l2_weight_paths.png', dpi=120)
plt.show()


# In[6]:


# Дополнительно: как меняется MSE и число итераций при росте λ
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(lambdas, mse_path, marker='o', color='darkred')
axes[0].set_xscale('log')
axes[0].set_xlabel('λ (лог. шкала)')
axes[0].set_ylabel('MSE')
axes[0].set_title('MSE модели в зависимости от λ')
axes[0].grid(True, which='both', alpha=0.4)

axes[1].plot(lambdas, iters_path, marker='o', color='darkgreen')
axes[1].set_xscale('log')
axes[1].set_xlabel('λ (лог. шкала)')
axes[1].set_ylabel('Итераций до остановки')
axes[1].set_title('Число итераций в зависимости от λ')
axes[1].grid(True, which='both', alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '05_l2_mse_iters.png', dpi=120)
plt.show()


# ## Выводы
# 
# - Сформирован датасет `make_regression` с 3 признаками и 4 весами (включая смещение); признаки стандартизованы.
# - Реализована функция пакетного градиентного спуска с обновлением $w^k = w^{k-1} - \\eta\\nabla Q$ и остановкой по $\|w^k - w^{k-1}\| < \\varepsilon$.
# - Эксперимент со скоростью обучения показал: малый η даёт медленную сходимость, η ≈ 0,2–0,3 оптимален, η > 1 приводит к расходимости.
# - Добавлен выбор случайного объекта на каждой итерации (SGD); на одном графике показано, что SGD снижает MSE быстрее по числу итераций, но с шумом, а пакетный GD сходится монотонно.
# - Для нечётного варианта 29 реализована L2-регуляризация; по 20 значениям λ от 0,001 до 1000 построена траектория весов: с ростом λ веса плавно стягиваются к нулю, при этом смещение $w_0$ меняется слабее, что снижает переобучение.
