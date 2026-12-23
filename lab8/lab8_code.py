#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 8 — CNN и оптимизаторы
# ### Вариант 29
# 
# **Часть 1:** обучение сверточной нейронной сети (Keras/TensorFlow) на CIFAR-10,
# оценка качества, визуализация фильтров, улучшение архитектуры.
# **Часть 2:** самостоятельная реализация двух оптимизаторов (`AdamW`, `AMSGrad`)
# и сравнение изменения весов за 50 итераций с `Adam`.

# ## Часть 1. Классификация CIFAR-10 при помощи CNN
# ### 1.1. Загрузка, нормализация и one-hot кодирование

# In[1]:


import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import pickle
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

IMG_DIR = Path('results/lab8/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path('data/cifar-10-batches-py')
CLASS_NAMES = ['самолёт', 'автомобиль', 'птица', 'кошка', 'олень',
               'собака', 'лягушка', 'лошадь', 'корабль', 'грузовик']


def load_cifar_batch(path):
    with open(path, 'rb') as f:
        batch = pickle.load(f, encoding='latin1')
    return batch['data'].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.array(batch['labels'])


X_train, y_train = zip(*[load_cifar_batch(DATA_DIR / f'data_batch_{i}') for i in range(1, 6)])
X_train = np.concatenate(X_train).astype('float32') / 255.0
y_train = np.concatenate(y_train)
X_test, y_test = load_cifar_batch(DATA_DIR / 'test_batch')
X_test = X_test.astype('float32') / 255.0

# One-hot кодирование меток
Y_train = tf.keras.utils.to_categorical(y_train, num_classes=10)
Y_test = tf.keras.utils.to_categorical(y_test, num_classes=10)

# Выделяем валидационную часть (5000 изображений)
X_val, Y_val, y_val = X_train[:5000], Y_train[:5000], y_train[:5000]
X_fit, Y_fit = X_train[5000:], Y_train[5000:]

print('Train:', X_fit.shape, '| Val:', X_val.shape, '| Test:', X_test.shape)
print('Диапазон пикселей:', round(float(X_fit.min()), 3), '..', round(float(X_fit.max()), 3))
print('Пример one-hot метки:', Y_train[0])

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
for idx, ax in enumerate(axes.flat):
    i = int(np.where(y_train == idx)[0][0])
    ax.imshow(X_train[i])
    ax.set_title(CLASS_NAMES[idx])
    ax.axis('off')
plt.tight_layout()
plt.savefig(IMG_DIR / '01_cifar_samples.png', dpi=120)
plt.show()


# ### 1.2. Базовая архитектура CNN
# 
# Conv2D(32, ReLU) → MaxPool → Conv2D(64, ReLU) → MaxPool → Flatten → Dense(128, ReLU) → Dropout(0.3) → Dense(10, softmax).
# Функция потерь `categorical_crossentropy`, оптимизатор `Adam`, 12 эпох.

# In[2]:


tf.keras.backend.clear_session()
base_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax'),
], name='BaselineCNN')
base_model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                   loss='categorical_crossentropy', metrics=['accuracy'])
base_model.summary()

EPOCHS = 12
base_history = base_model.fit(X_fit, Y_fit, epochs=EPOCHS, batch_size=128,
                              validation_data=(X_val, Y_val), verbose=0)
base_loss, base_acc = base_model.evaluate(X_test, Y_test, verbose=0)
print(f'Базовая модель: test accuracy = {base_acc:.4f}, test loss = {base_loss:.4f}')

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(base_history.history['accuracy'], label='Train')
axes[0].plot(base_history.history['val_accuracy'], label='Validation')
axes[0].set_title('Точность базовой CNN')
axes[0].set_xlabel('Эпоха'); axes[0].set_ylabel('Accuracy'); axes[0].legend(); axes[0].grid(alpha=0.4)
axes[1].plot(base_history.history['loss'], label='Train')
axes[1].plot(base_history.history['val_loss'], label='Validation')
axes[1].set_title('Функция потерь базовой CNN')
axes[1].set_xlabel('Эпоха'); axes[1].set_ylabel('Categorical crossentropy'); axes[1].legend(); axes[1].grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_baseline_history.png', dpi=120)
plt.show()

base_pred = np.argmax(base_model.predict(X_test, verbose=0), axis=1)
plt.figure(figsize=(9, 7))
sns.heatmap(confusion_matrix(y_test, base_pred), annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title('Матрица путаницы базовой CNN')
plt.xlabel('Предсказанный класс'); plt.ylabel('Истинный класс')
plt.tight_layout()
plt.savefig(IMG_DIR / '03_baseline_confusion.png', dpi=120)
plt.show()


# ### 1.3. Примеры предсказаний и визуализация фильтров первого сверточного слоя

# In[3]:


# Примеры верных и неверных предсказаний
correct_idx = np.where(base_pred == y_test)[0][:5]
wrong_idx = np.where(base_pred != y_test)[0][:5]
shown = np.concatenate([correct_idx, wrong_idx])
fig, axes = plt.subplots(2, 5, figsize=(13, 5.5))
for row, idxs in enumerate([correct_idx, wrong_idx]):
    for col, i in enumerate(idxs):
        axes[row, col].imshow(X_test[i])
        title = f'ист: {CLASS_NAMES[y_test[i]]}\nпред: {CLASS_NAMES[base_pred[i]]}'
        axes[row, col].set_title(title, fontsize=8,
                                 color='darkgreen' if row == 0 else 'darkred')
        axes[row, col].axis('off')
fig.suptitle('Верхний ряд — верные предсказания, нижний — ошибки', fontsize=12)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_prediction_examples.png', dpi=120)
plt.show()

# Фильтры первого сверточного слоя: веса формы (3, 3, 3, 32)
filters = base_model.get_weights()[0]
f_min, f_max = filters.min(), filters.max()
filters_norm = (filters - f_min) / (f_max - f_min + 1e-8)
fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for k, ax in enumerate(axes.flat):
    ax.imshow(filters_norm[:, :, :, k])
    ax.set_title(f'F{k}', fontsize=8)
    ax.axis('off')
plt.suptitle('Фильтры первого сверточного слоя (3×3×3)', fontsize=12)
plt.tight_layout()
plt.savefig(IMG_DIR / '05_first_conv_filters.png', dpi=120)
plt.show()


# ### 1.4. Улучшенная модель: больше сверток + BatchNormalization + Dropout
# 
# Добавляем по два сверточных слоя на каждый масштаб, `BatchNormalization`, повышаем `Dropout`
# в полносвязном блоке до 0,5; обучаем 12 эпох с тем же `Adam`.

# In[4]:


tf.keras.backend.clear_session()
improved_model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(32, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Conv2D(64, (3, 3), padding='same'),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax'),
], name='ImprovedCNN')
improved_model.compile(optimizer=optimizers.Adam(learning_rate=0.001),
                       loss='categorical_crossentropy', metrics=['accuracy'])

improved_history = improved_model.fit(X_fit, Y_fit, epochs=EPOCHS, batch_size=128,
                                      validation_data=(X_val, Y_val), verbose=0)
imp_loss, imp_acc = improved_model.evaluate(X_test, Y_test, verbose=0)
imp_pred = np.argmax(improved_model.predict(X_test, verbose=0), axis=1)
print(f'Улучшенная модель: test accuracy = {imp_acc:.4f}, test loss = {imp_loss:.4f}')
print(f'Прирост точности: {imp_acc - base_acc:+.4f}')
print('\nОтчёт классификации улучшенной модели:')
print(classification_report(y_test, imp_pred, target_names=CLASS_NAMES, digits=3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(improved_history.history['accuracy'], label='Train')
axes[0].plot(improved_history.history['val_accuracy'], label='Validation')
axes[0].set_title('Точность улучшенной CNN')
axes[0].set_xlabel('Эпоха'); axes[0].set_ylabel('Accuracy'); axes[0].legend(); axes[0].grid(alpha=0.4)
axes[1].bar(['Базовая CNN', 'Улучшенная CNN'], [base_acc, imp_acc], color=['steelblue', 'seagreen'])
axes[1].set_ylim(0, 1)
axes[1].set_ylabel('Test accuracy')
axes[1].set_title('Сравнение точности на тестовом наборе')
for i, v in enumerate([base_acc, imp_acc]):
    axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(IMG_DIR / '06_improved_comparison.png', dpi=120)
plt.show()


# **Выводы по части 1:**
# - Нормализация `[0,1]` и one-hot кодирование подготовили CIFAR-10 к обучению; 12 эпох достаточно для устойчивого роста точности.
# - Улучшенная архитектура (дополнительные свертки, `BatchNormalization`, усиленный `Dropout`) стабилизирует обучение и повышает точность на тесте (см. сравнение выше).
# - **Проблемы:** переобучение (train accuracy заметно выше val), высокая вычислительная стоимость на CPU, небольшой размер 32×32. **Решения:** Dropout, BatchNorm, увеличение числа эпох/аугментация, ранняя остановка.
# - **Адаптация:** MNIST — 1 канал вместо 3 и 10 классов, достаточно меньшей сети; CIFAR-100 — 100 классов на выходе, нужна более глубокая сеть и больше данных/аугментаций; ImageNet — вход 224×224, 1000 классов, требуется глубокая архитектура (ResNet/EfficientNet), GPU и обучение десятками эпох с аугментацией.

# ## Часть 2. Реализация оптимизаторов AdamW и AMSGrad и сравнение с Adam
# 
# Рассматриваем квадратичную функцию $f(w) = \frac{1}{2} w^T A w - b^T w$ с различной кривизной по координатам
# ($A = \mathrm{diag}(1, 20)$), минимум $w^* = A^{-1}b$. Все три оптимизатора стартуют из одной точки
# и работают 50 итераций с одинаковой скоростью $\eta = 0{,}1$.
# 
# - **Adam:** $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$, шаг по $\hat m_t/(\sqrt{\hat v_t}+\varepsilon)$.
# - **AdamW:** отдельное затухание весов (decoupled weight decay) $w \leftarrow w(1-\eta\lambda)$ перед шагом Adam.
# - **AMSGrad:** использует монотонно неубывающую оценку $\hat v_t = \max(\hat v_{t-1}, v_t)$, что предотвращает слишком большие шаги.

# In[5]:


A = np.array([[1.0, 0.0], [0.0, 20.0]])
b = np.array([1.0, -1.0])
w_star = np.linalg.solve(A, b)
w0 = np.array([-3.0, 3.0])
lr, beta1, beta2, eps, lam, n_iter = 0.1, 0.9, 0.999, 1e-8, 0.05, 50


def loss(w):
    return 0.5 * w @ A @ w - b @ w


def grad(w):
    return A @ w - b


def adam(x0):
    w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); hist = [w.copy()]
    for t in range(1, n_iter + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        hist.append(w.copy())
    return np.array(hist)


def adamw(x0):
    w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); hist = [w.copy()]
    for t in range(1, n_iter + 1):
        g = grad(w)
        w = w * (1 - lr * lam)                    # decoupled weight decay
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        hist.append(w.copy())
    return np.array(hist)


def amsgrad(x0):
    w = x0.copy(); m = np.zeros_like(w); v = np.zeros_like(w); v_hat_max = np.zeros_like(w); hist = [w.copy()]
    for t in range(1, n_iter + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        v_hat_max = np.maximum(v_hat_max, v_hat)
        w = w - lr * m_hat / (np.sqrt(v_hat_max) + eps)
        hist.append(w.copy())
    return np.array(hist)


opt_hist = {'Adam': adam(w0), 'AdamW (λ=0.05)': adamw(w0), 'AMSGrad': amsgrad(w0)}
for name, h in opt_hist.items():
    print(f'{name:16s}: w_50 = {np.round(h[-1], 4)}, f(w_50) = {loss(h[-1]):.5f}, '
          f'||w - w*|| = {np.linalg.norm(h[-1] - w_star):.5f}')
print('Оптимум w* =', w_star)


# In[6]:


# Сетка для линий уровня функции потерь
wx = np.linspace(-3.5, 2.5, 200)
wy = np.linspace(-3.5, 3.5, 200)
W1, W2 = np.meshgrid(wx, wy)
Z = 0.5 * (W1 ** 2 + 20 * W2 ** 2) - (W1 - W2)
colors = {'Adam': 'darkblue', 'AdamW (λ=0.05)': 'crimson', 'AMSGrad': 'darkgreen'}

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
axes[0].contour(W1, W2, Z, levels=25, alpha=0.5, cmap='gray')
for name, h in opt_hist.items():
    axes[0].plot(h[:, 0], h[:, 1], '-o', markersize=3, color=colors[name], label=name)
axes[0].plot(*w_star, 'y*', markersize=14, label='w*')
axes[0].set_xlabel('w1'); axes[0].set_ylabel('w2')
axes[0].set_title('Траектории весов на 50 итерациях')
axes[0].legend(fontsize=8)

for name, h in opt_hist.items():
    axes[1].plot([loss(w) for w in h], color=colors[name], label=name)
axes[1].set_yscale('log')
axes[1].set_xlabel('Итерация'); axes[1].set_ylabel('f(w)')
axes[1].set_title('Значение функции потерь')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.4)

for name, h in opt_hist.items():
    axes[2].plot([np.linalg.norm(w - w_star) for w in h], color=colors[name], label=name)
axes[2].set_yscale('log')
axes[2].set_xlabel('Итерация'); axes[2].set_ylabel('||w − w*||')
axes[2].set_title('Расстояние до оптимума')
axes[2].legend(fontsize=8); axes[2].grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '07_optimizers_comparison.png', dpi=120)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, h) in zip(axes, opt_hist.items()):
    ax.plot(h[:, 0], label='w1')
    ax.plot(h[:, 1], label='w2')
    ax.axhline(w_star[0], color='gray', linestyle='--', linewidth=0.8)
    ax.axhline(w_star[1], color='gray', linestyle='--', linewidth=0.8)
    ax.set_title(name)
    ax.set_xlabel('Итерация'); ax.set_ylabel('Значение веса')
    ax.legend(); ax.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '08_optimizer_weights.png', dpi=120)
plt.show()


# **Выводы по части 2:**
# - Все три оптимизатора за 50 итераций сходятся к оптимуму $w^*$ при $\eta=0{,}1$; из-за разной кривизны по координатам путь по $w_2$ заметно сложнее.
# - **Adam** быстро снижает потери, но за счёт адаптивного масштабирования может слегка «перескакивать» оптимум.
# - **AdamW** добавляет независимое затухание весов: траектория смещается к нулю по обеим координатам, что полезно как регуляризация, но при ненулевом минимуме даёт небольшое смещение от $w^*$.
# - **AMSGrad** использует монотонную оценку знаменателя, поэтому шаги более консервативны и траектория плавнее, без резких всплесков.
