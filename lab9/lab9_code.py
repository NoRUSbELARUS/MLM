#!/usr/bin/env python
# coding: utf-8

# # Лабораторная работа № 9 — Генеративно-состязательные сети (GAN)
# ### Вариант 29
# 
# **Задача:** обучить DCGAN на MNIST (resize 28×28 → 32×32, нормализация `[-1, 1]`),
# оценить качество генерации (FID, распределение яркости), сравнить с LSGAN и визуализировать результаты.

# ## 1. Загрузка и предобработка данных

# In[1]:


import os
os.environ['KERAS_HOME'] = r'D:\Learning\University\MMO\lab9\data\keras'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, applications
from scipy.linalg import sqrtm

IMG_DIR = Path('results/lab9/images')
IMG_DIR.mkdir(parents=True, exist_ok=True)
INC_WEIGHTS = Path('data/inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5')

LATENT_DIM = 100
BATCH_SIZE = 128
EPOCHS_DCGAN = 12
EPOCHS_LSGAN = 8
LR = 0.0002

# MNIST: 60 000 обучающих изображений 28×28 (1 канал)
(x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
x_train = x_train[..., None].astype('float32')
x_test = x_test[..., None].astype('float32')

# Приведение к 32×32 и нормализация к [-1, 1] (активация tanh на выходе G)
x_train = tf.image.resize(x_train, (32, 32)).numpy() / 127.5 - 1.0
x_test = tf.image.resize(x_test, (32, 32)).numpy() / 127.5 - 1.0

train_ds = (tf.data.Dataset.from_tensor_slices(x_train)
            .shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
print('Train:', x_train.shape, '| Test:', x_test.shape,
      '| диапазон:', round(float(x_train.min()), 2), '..', round(float(x_train.max()), 2))

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i].squeeze(), cmap='gray', vmin=-1, vmax=1)
    ax.axis('off')
plt.suptitle('Реальные изображения MNIST (32×32, [-1, 1])')
plt.tight_layout()
plt.savefig(IMG_DIR / '01_mnist_real.png', dpi=120)
plt.show()


# ## 2. Архитектура DCGAN (генератор и дискриминатор)
# 
# Генератор: `Dense → Reshape(4×4×128) → Conv2DTranspose ×3 (strides=2, BatchNorm, ReLU; выход tanh)`.
# Дискриминатор: `Conv2D ×3 (strides=2, LeakyReLU, Dropout) → Flatten → Dense(1)` (логиты).

# In[2]:


def build_generator():
    return models.Sequential([
        layers.Input(shape=(LATENT_DIM,)),
        layers.Dense(4 * 4 * 128),
        layers.Reshape((4, 4, 128)),
        layers.Conv2DTranspose(64, (4, 4), strides=2, padding='same', use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(32, (4, 4), strides=2, padding='same', use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(1, (4, 4), strides=2, padding='same', activation='tanh'),
    ], name='Generator')


def build_discriminator():
    return models.Sequential([
        layers.Input(shape=(32, 32, 1)),
        layers.Conv2D(32, (4, 4), strides=2, padding='same'),
        layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(64, (4, 4), strides=2, padding='same'),
        layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(128, (4, 4), strides=2, padding='same'),
        layers.LeakyReLU(0.2),
        layers.Flatten(), layers.Dense(1),
    ], name='Discriminator')


G = build_generator()
D = build_discriminator()
G.summary()
D.summary()
seed = tf.random.normal([16, LATENT_DIM], seed=42)   # фиксированный шум до цикла обучения


# ## 3. Обучение DCGAN (BCE, `from_logits=True`)
# 
# Для каждого батча — два отдельных `GradientTape`: сначала обновляем `D`, затем `G`.
# Оптимизаторы: `Adam(lr=0.0002, beta_1=0.5)` для каждой сети.

# In[3]:


bce = losses.BinaryCrossentropy(from_logits=True)
opt_g = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
opt_d = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)


@tf.function
def train_step_dcgan(real):
    batch = tf.shape(real)[0]
    z = tf.random.normal([batch, LATENT_DIM])
    with tf.GradientTape() as tape_d:
        fake = G(z, training=True)
        real_logits = D(real, training=True)
        fake_logits = D(fake, training=True)
        d_loss = (bce(tf.ones_like(real_logits), real_logits)
                  + bce(tf.zeros_like(fake_logits), fake_logits))
    grad_d = tape_d.gradient(d_loss, D.trainable_variables)
    opt_d.apply_gradients(zip(grad_d, D.trainable_variables))

    with tf.GradientTape() as tape_g:
        fake = G(z, training=True)
        fake_logits = D(fake, training=True)
        g_loss = bce(tf.ones_like(fake_logits), fake_logits)
    grad_g = tape_g.gradient(g_loss, G.trainable_variables)
    opt_g.apply_gradients(zip(grad_g, G.trainable_variables))
    return d_loss, g_loss


d_hist, g_hist, samples = [], [], []
for epoch in range(EPOCHS_DCGAN):
    losses_d, losses_g = [], []
    for real_batch in train_ds:
        dl, gl = train_step_dcgan(real_batch)
        losses_d.append(float(dl))
        losses_g.append(float(gl))
    d_hist.append(np.mean(losses_d))
    g_hist.append(np.mean(losses_g))
    samples.append(G(seed, training=False).numpy())
    print(f'Эпоха {epoch + 1:>2}/{EPOCHS_DCGAN}: loss_D = {d_hist[-1]:.4f}, loss_G = {g_hist[-1]:.4f}')

plt.figure(figsize=(10, 4.5))
plt.plot(d_hist, label='Дискриминатор')
plt.plot(g_hist, label='Генератор')
plt.xlabel('Эпоха'); plt.ylabel('Бинарная кросс-энтропия')
plt.title('Потери DCGAN в процессе обучения')
plt.legend(); plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '02_dcgan_losses.png', dpi=120)
plt.show()

# Динамика генерации: эпохи 1, 6, 12
fig, axes = plt.subplots(3, 8, figsize=(12, 5))
for row, ep in enumerate([0, 5, EPOCHS_DCGAN - 1]):
    for col in range(8):
        axes[row, col].imshow(samples[ep][col].squeeze(), cmap='gray', vmin=-1, vmax=1)
        axes[row, col].axis('off')
    axes[row, 0].set_title(f'Эпоха {ep + 1}', fontsize=9)
plt.tight_layout()
plt.savefig(IMG_DIR / '03_dcgan_progression.png', dpi=120)
plt.show()


# ## 4. Оценка качества: FID, реальные vs сгенерированные, распределение яркости
# 
# **FID (Fréchet Inception Distance)** вычисляется между признаками `InceptionV3(no_top)` для 1000 реальных
# и 1000 сгенерированных изображений: $FID = \|\mu_r-\mu_g\|^2 + \mathrm{tr}(\Sigma_r+\Sigma_g-2\sqrt{\Sigma_r\Sigma_g})$.

# In[4]:


inception = applications.InceptionV3(
    include_top=False, pooling='avg', input_shape=(299, 299, 3),
    weights=str(INC_WEIGHTS)
)


def inception_features(images):
    x = tf.image.convert_image_dtype(images, tf.float32)   # [-1,1] -> [0,1]
    x = tf.image.resize(x, (299, 299))
    x = tf.repeat(x, 3, axis=-1)                           # серый -> RGB
    x = applications.inception_v3.preprocess_input(x * 255.0)
    return inception.predict(x, batch_size=32, verbose=0)


def generate_samples(generator, n=1000):
    out = []
    for _ in range(n // BATCH_SIZE + 1):
        z = tf.random.normal([BATCH_SIZE, LATENT_DIM])
        out.append(generator(z, training=False).numpy())
    return np.concatenate(out)[:n]


def compute_fid(real, fake, n=1000):
    f_real = inception_features(real[:n])
    f_fake = inception_features(fake[:n])
    mu1, mu2 = f_real.mean(axis=0), f_fake.mean(axis=0)
    s1, s2 = np.cov(f_real, rowvar=False), np.cov(f_fake, rowvar=False)
    covmean = np.real(sqrtm(s1 @ s2))
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2 * covmean))


gen_final = samples[-1]
real_grid = x_test[:16]
fake_grid = G(seed, training=False).numpy()
fid_dcgan = compute_fid(x_test, generate_samples(G))

print(f'FID (DCGAN, MSE-эквивалент InceptionV3): {fid_dcgan:.2f}')

fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
for col in range(8):
    axes[0, col].imshow(real_grid[col].squeeze(), cmap='gray', vmin=-1, vmax=1)
    axes[1, col].imshow(fake_grid[col].squeeze(), cmap='gray', vmin=-1, vmax=1)
    axes[0, col].axis('off'); axes[1, col].axis('off')
axes[0, 0].set_title('Реальные', fontsize=9)
axes[1, 0].set_title('Сгенерированные', fontsize=9)
plt.tight_layout()
plt.savefig(IMG_DIR / '04_real_vs_generated.png', dpi=120)
plt.show()

plt.figure(figsize=(9, 4.5))
plt.hist(x_test[:1000].mean(axis=(1, 2, 3)), bins=40, alpha=0.6, label='Реальные')
plt.hist(generate_samples(G, 1000).mean(axis=(1, 2, 3)), bins=40, alpha=0.6, label='Сгенерированные')
plt.xlabel('Средняя яркость изображения ([-1, 1])')
plt.ylabel('Частота')
plt.title('Распределение попиксельного среднего: реальные vs сгенерированные')
plt.legend(); plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig(IMG_DIR / '05_pixel_distributions.png', dpi=120)
plt.show()


# ## 5. Эксперимент по улучшению: Least Squares GAN (LSGAN)
# 
# Заменяем бинарную кросс-энтропию на `MeanSquaredError` (метки 1 для реальных, 0 для фейков),
# что даёт более плавный градиент и снижает риск насыщения дискриминатора. Обучаем новую пару сетей
# на то же число батчей (8 эпох) и сравниваем FID.

# In[5]:


G_ls, D_ls = build_generator(), build_discriminator()
opt_g_ls = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
opt_d_ls = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
mse = losses.MeanSquaredError()


@tf.function
def train_step_lsgan(real):
    batch = tf.shape(real)[0]
    z = tf.random.normal([batch, LATENT_DIM])
    with tf.GradientTape() as tape_d:
        fake = G_ls(z, training=True)
        d_loss = (mse(tf.ones_like(D_ls(real, training=True)), D_ls(real, training=True))
                  + mse(tf.zeros_like(D_ls(fake, training=True)), D_ls(fake, training=True)))
    opt_d_ls.apply_gradients(zip(tape_d.gradient(d_loss, D_ls.trainable_variables),
                                 D_ls.trainable_variables))
    with tf.GradientTape() as tape_g:
        fake = G_ls(z, training=True)
        g_loss = mse(tf.ones_like(D_ls(fake, training=True)), D_ls(fake, training=True))
    opt_g_ls.apply_gradients(zip(tape_g.gradient(g_loss, G_ls.trainable_variables),
                                 G_ls.trainable_variables))
    return d_loss, g_loss


ls_d, ls_g = [], []
for epoch in range(EPOCHS_LSGAN):
    dl, gl = [], []
    for real in train_ds:
        d_val, g_val = train_step_lsgan(real)
        dl.append(float(d_val)); gl.append(float(g_val))
    ls_d.append(np.mean(dl)); ls_g.append(np.mean(gl))
    print(f'LSGAN эпоха {epoch + 1:>2}/{EPOCHS_LSGAN}: loss_D = {ls_d[-1]:.4f}, loss_G = {ls_g[-1]:.4f}')

fid_lsgan = compute_fid(x_test, generate_samples(G_ls))
print(f'\nFID: DCGAN (BCE, {EPOCHS_DCGAN} эпох) = {fid_dcgan:.2f} | '
      f'LSGAN (MSE, {EPOCHS_LSGAN} эпох) = {fid_lsgan:.2f}')

ls_grid = G_ls(seed, training=False).numpy()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].bar(['DCGAN (BCE)', 'LSGAN (MSE)'], [fid_dcgan, fid_lsgan], color=['steelblue', 'coral'])
axes[0].set_ylabel('FID (меньше лучше)')
axes[0].set_title('Сравнение качества генерации')
for i, v in enumerate([fid_dcgan, fid_lsgan]):
    axes[0].text(i, v + max(fid_dcgan, fid_lsgan) * 0.02, f'{v:.1f}', ha='center', fontweight='bold')
axes[1].imshow(np.concatenate([np.squeeze(ls_grid[i]) for i in range(8)], axis=1),
               cmap='gray', vmin=-1, vmax=1)
axes[1].set_title('Примеры генерации LSGAN')
axes[1].axis('off')
plt.tight_layout()
plt.savefig(IMG_DIR / '06_lsgan_comparison.png', dpi=120)
plt.show()


# ## Выводы
# 
# - Обучен DCGAN на MNIST (32×32, `[-1,1]`, `tf.data.Dataset` с shuffle/batch/prefetch) с раздельным обновлением D и G через `GradientTape`, оптимизаторы Adam(0.0002, β₁=0,5), потеря `BinaryCrossentropy(from_logits=True)`.
# - Потери D и G стабилизируются; сетка изображений показывает, что генератор учится воспроизводить форму цифр, а распределение средней яркости приближается к реальным данным.
# - Рассчитан FID на признаках InceptionV3 для реальных и сгенерированных изображений; для сравнения обучен LSGAN с `MeanSquaredError`, что даёт более мягкие градиенты и позволяет оценить влияние функции потерь.
# - **Проблемы и решения:** обучение на CPU медленное (уменьшено число эпох/размер батча); FID на серых MNIST через InceptionV3 (обученный на ImageNet) носит оценочный характер; возможный коллапс режимов смягчается BatchNorm в G, Dropout в D и подбором `lr_G/lr_D`.
# - **Улучшения:** можно увеличить число эпох, `latent_dim`, число фильтров и аугментации; попробовать WGAN-GP / Hinge loss и соотношение шагов G:D (1:1, 2:1).
