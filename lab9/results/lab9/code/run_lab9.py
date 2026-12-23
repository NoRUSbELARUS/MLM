"""Лабораторная работа № 9 — самостоятельный запуск кода из Jupyter Notebook.

Запуск в активированной среде:
    .venv\\Scripts\\Activate.ps1
    python run_lab9.py

DCGAN на MNIST (32×32, [-1,1]), оценка FID и сравнение с LSGAN.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import warnings
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, applications
from scipy.linalg import sqrtm

BASE_DIR = Path(__file__).resolve().parent
os.environ["KERAS_HOME"] = str(BASE_DIR / "data" / "keras")
IMG_DIR = BASE_DIR / "results" / "lab9" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)
INC_WEIGHTS = BASE_DIR / "data" / "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5"

LATENT_DIM = 100
BATCH_SIZE = 128
EPOCHS_DCGAN = 12
EPOCHS_LSGAN = 8
LR = 0.0002


def build_generator():
    return models.Sequential([
        layers.Input(shape=(LATENT_DIM,)),
        layers.Dense(4 * 4 * 128), layers.Reshape((4, 4, 128)),
        layers.Conv2DTranspose(64, (4, 4), strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(32, (4, 4), strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.ReLU(),
        layers.Conv2DTranspose(1, (4, 4), strides=2, padding="same", activation="tanh"),
    ], name="Generator")


def build_discriminator():
    return models.Sequential([
        layers.Input(shape=(32, 32, 1)),
        layers.Conv2D(32, (4, 4), strides=2, padding="same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(64, (4, 4), strides=2, padding="same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(128, (4, 4), strides=2, padding="same"), layers.LeakyReLU(0.2),
        layers.Flatten(), layers.Dense(1),
    ], name="Discriminator")


def main():
    # 1. Данные
    (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    x_train = tf.image.resize(x_train[..., None].astype("float32"), (32, 32)).numpy() / 127.5 - 1.0
    x_test = tf.image.resize(x_test[..., None].astype("float32"), (32, 32)).numpy() / 127.5 - 1.0
    train_ds = (tf.data.Dataset.from_tensor_slices(x_train)
                .shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
    print("1. MNIST:", x_train.shape, x_test.shape, "| диапазон [-1, 1]")

    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for i, ax in enumerate(axes.flat):
        ax.imshow(x_train[i].squeeze(), cmap="gray", vmin=-1, vmax=1)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "01_mnist_real.png", dpi=120)
    plt.close()

    # 2. DCGAN
    G, D = build_generator(), build_discriminator()
    seed = tf.random.normal([16, LATENT_DIM], seed=42)
    bce = losses.BinaryCrossentropy(from_logits=True)
    opt_g = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
    opt_d = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)

    @tf.function
    def train_step_dcgan(real):
        batch = tf.shape(real)[0]
        z = tf.random.normal([batch, LATENT_DIM])
        with tf.GradientTape() as td:
            fake = G(z, training=True)
            d_loss = (bce(tf.ones_like(D(real, training=True)), D(real, training=True))
                      + bce(tf.zeros_like(D(fake, training=True)), D(fake, training=True)))
        opt_d.apply_gradients(zip(td.gradient(d_loss, D.trainable_variables), D.trainable_variables))
        with tf.GradientTape() as tg:
            fake = G(z, training=True)
            g_loss = bce(tf.ones_like(D(fake, training=True)), D(fake, training=True))
        opt_g.apply_gradients(zip(tg.gradient(g_loss, G.trainable_variables), G.trainable_variables))
        return d_loss, g_loss

    d_hist, g_hist, samples = [], [], []
    for epoch in range(EPOCHS_DCGAN):
        dl, gl = [], []
        for real_batch in train_ds:
            d_val, g_val = train_step_dcgan(real_batch)
            dl.append(float(d_val)); gl.append(float(g_val))
        d_hist.append(np.mean(dl)); g_hist.append(np.mean(gl))
        samples.append(G(seed, training=False).numpy())
        print(f"DCGAN эпоха {epoch + 1:>2}/{EPOCHS_DCGAN}: loss_D={d_hist[-1]:.4f}, loss_G={g_hist[-1]:.4f}")

    plt.figure(figsize=(10, 4.5))
    plt.plot(d_hist, label="Дискриминатор"); plt.plot(g_hist, label="Генератор")
    plt.xlabel("Эпоха"); plt.ylabel("Бинарная кросс-энтропия")
    plt.title("Потери DCGAN в процессе обучения")
    plt.legend(); plt.grid(alpha=0.4); plt.tight_layout()
    plt.savefig(IMG_DIR / "02_dcgan_losses.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for row, ep in enumerate([0, 5, EPOCHS_DCGAN - 1]):
        for col in range(8):
            axes[row, col].imshow(samples[ep][col].squeeze(), cmap="gray", vmin=-1, vmax=1)
            axes[row, col].axis("off")
        axes[row, 0].set_title(f"Эпоха {ep + 1}", fontsize=9)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "03_dcgan_progression.png", dpi=120)
    plt.close()

    # 3. FID и распределения
    inception = applications.InceptionV3(
        include_top=False, pooling="avg", input_shape=(299, 299, 3), weights=str(INC_WEIGHTS))

    def inception_features(images):
        x = tf.image.convert_image_dtype(images, tf.float32)
        x = tf.image.resize(x, (299, 299))
        x = tf.repeat(x, 3, axis=-1)
        x = applications.inception_v3.preprocess_input(x * 255.0)
        return inception.predict(x, batch_size=32, verbose=0)

    def generate_samples(generator, n=1000):
        out = [generator(tf.random.normal([BATCH_SIZE, LATENT_DIM]), training=False).numpy()
               for _ in range(n // BATCH_SIZE + 1)]
        return np.concatenate(out)[:n]

    def compute_fid(real, fake, n=1000):
        f1, f2 = inception_features(real[:n]), inception_features(fake[:n])
        mu1, mu2 = f1.mean(0), f2.mean(0)
        s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
        return float(np.sum((mu1 - mu2) ** 2)
                     + np.trace(s1 + s2 - 2 * np.real(sqrtm(s1 @ s2))))

    fid_dcgan = compute_fid(x_test, generate_samples(G))
    fake_grid = G(seed, training=False).numpy()
    print(f"2. FID DCGAN = {fid_dcgan:.2f}")

    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for col in range(8):
        axes[0, col].imshow(x_test[col].squeeze(), cmap="gray", vmin=-1, vmax=1)
        axes[1, col].imshow(fake_grid[col].squeeze(), cmap="gray", vmin=-1, vmax=1)
        axes[0, col].axis("off"); axes[1, col].axis("off")
    axes[0, 0].set_title("Реальные", fontsize=9)
    axes[1, 0].set_title("Сгенерированные", fontsize=9)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "04_real_vs_generated.png", dpi=120)
    plt.close()

    plt.figure(figsize=(9, 4.5))
    plt.hist(x_test[:1000].mean(axis=(1, 2, 3)), bins=40, alpha=0.6, label="Реальные")
    plt.hist(generate_samples(G, 1000).mean(axis=(1, 2, 3)), bins=40, alpha=0.6, label="Сгенерированные")
    plt.xlabel("Средняя яркость"); plt.ylabel("Частота")
    plt.title("Распределение попиксельного среднего")
    plt.legend(); plt.grid(alpha=0.4); plt.tight_layout()
    plt.savefig(IMG_DIR / "05_pixel_distributions.png", dpi=120)
    plt.close()

    # 4. LSGAN
    G_ls, D_ls = build_generator(), build_discriminator()
    opt_g_ls = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
    opt_d_ls = optimizers.Adam(learning_rate=LR, beta_1=0.5, beta_2=0.999)
    mse = losses.MeanSquaredError()

    @tf.function
    def train_step_lsgan(real):
        batch = tf.shape(real)[0]
        z = tf.random.normal([batch, LATENT_DIM])
        with tf.GradientTape() as td:
            fake = G_ls(z, training=True)
            d_loss = (mse(tf.ones_like(D_ls(real, training=True)), D_ls(real, training=True))
                      + mse(tf.zeros_like(D_ls(fake, training=True)), D_ls(fake, training=True)))
        opt_d_ls.apply_gradients(zip(td.gradient(d_loss, D_ls.trainable_variables),
                                     D_ls.trainable_variables))
        with tf.GradientTape() as tg:
            fake = G_ls(z, training=True)
            g_loss = mse(tf.ones_like(D_ls(fake, training=True)), D_ls(fake, training=True))
        opt_g_ls.apply_gradients(zip(tg.gradient(g_loss, G_ls.trainable_variables),
                                     G_ls.trainable_variables))
        return d_loss, g_loss

    for epoch in range(EPOCHS_LSGAN):
        dl, gl = [], []
        for real in train_ds:
            d_val, g_val = train_step_lsgan(real)
            dl.append(float(d_val)); gl.append(float(g_val))
        print(f"LSGAN эпоха {epoch + 1:>2}/{EPOCHS_LSGAN}: loss_D={np.mean(dl):.4f}, loss_G={np.mean(gl):.4f}")

    fid_lsgan = compute_fid(x_test, generate_samples(G_ls))
    print(f"3. FID: DCGAN = {fid_dcgan:.2f} | LSGAN = {fid_lsgan:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["DCGAN (BCE)", "LSGAN (MSE)"], [fid_dcgan, fid_lsgan], color=["steelblue", "coral"])
    axes[0].set_ylabel("FID (меньше лучше)"); axes[0].set_title("Сравнение качества генерации")
    for i, v in enumerate([fid_dcgan, fid_lsgan]):
        axes[0].text(i, v + max(fid_dcgan, fid_lsgan) * 0.02, f"{v:.1f}", ha="center", fontweight="bold")
    ls_grid = G_ls(seed, training=False).numpy()
    axes[1].imshow(np.concatenate([np.squeeze(ls_grid[i]) for i in range(8)], axis=1),
                   cmap="gray", vmin=-1, vmax=1)
    axes[1].set_title("Примеры генерации LSGAN"); axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "06_lsgan_comparison.png", dpi=120)
    plt.close()
    print("\nГотово. Графики сохранены в:", IMG_DIR)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
