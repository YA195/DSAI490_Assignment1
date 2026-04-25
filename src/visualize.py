import os
import numpy as np
import matplotlib.pyplot as plt


def _history_dict(history):
    return history.history if hasattr(history, "history") else history


def plot_loss(history, title, save_path):
    h = _history_dict(history)
    plt.figure(figsize=(8, 5))

    if "loss" in h:
        plt.plot(h["loss"], label="train_loss")
    if "val_loss" in h:
        plt.plot(h["val_loss"], label="val_loss")
    if "total_loss" in h:
        plt.plot(h["total_loss"], label="train_total")
    if "val_total_loss" in h:
        plt.plot(h["val_total_loss"], label="val_total")
    if "reconstruction_loss" in h:
        plt.plot(h["reconstruction_loss"], label="train_recon")
    if "val_reconstruction_loss" in h:
        plt.plot(h["val_reconstruction_loss"], label="val_recon")
    if "kl_loss" in h:
        plt.plot(h["kl_loss"], label="train_kl")
    if "val_kl_loss" in h:
        plt.plot(h["val_kl_loss"], label="val_kl")

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()


def show_reconstructions(model, dataset, title, save_path, n=8):
    images, _ = next(iter(dataset))
    images = images[:n]
    recon = model.predict(images, verbose=0)

    plt.figure(figsize=(2 * n, 4))
    for i in range(n):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(images[i].numpy().squeeze(), cmap="gray")
        ax.axis("off")
        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(recon[i].squeeze(), cmap="gray")
        ax.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()


def plot_vae_latent(vae, dataset, title, save_path, max_batches=30):
    zs = []
    count = 0
    for images, _ in dataset:
        z_mean, _, _ = vae.encoder(images, training=False)
        zs.append(z_mean.numpy())
        count += 1
        if count >= max_batches:
            break

    z = np.concatenate(zs, axis=0)
    plt.figure(figsize=(6, 6))
    plt.scatter(z[:, 0], z[:, 1], s=8, alpha=0.6)
    plt.title(title)
    plt.xlabel("z1")
    plt.ylabel("z2")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()


def generate_vae_samples(vae, save_path, n=16):
    latent_dim = vae.decoder.input_shape[-1]
    z = np.random.normal(size=(n, latent_dim)).astype("float32")
    generated = vae.decoder.predict(z, verbose=0)

    grid = int(np.sqrt(n))
    plt.figure(figsize=(2 * grid, 2 * grid))
    for i in range(n):
        ax = plt.subplot(grid, grid, i + 1)
        plt.imshow(generated[i].squeeze(), cmap="gray")
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()


def show_denoising(model, clean_dataset, noisy_dataset, title, save_path, n=8):
    noisy, clean = next(iter(noisy_dataset))
    noisy = noisy[:n]
    clean = clean[:n]
    recon = model.predict(noisy, verbose=0)

    plt.figure(figsize=(2 * n, 6))
    for i in range(n):
        ax = plt.subplot(3, n, i + 1)
        plt.imshow(noisy[i].numpy().squeeze(), cmap="gray")
        ax.axis("off")
        ax = plt.subplot(3, n, i + 1 + n)
        plt.imshow(recon[i].squeeze(), cmap="gray")
        ax.axis("off")
        ax = plt.subplot(3, n, i + 1 + 2 * n)
        plt.imshow(clean[i].numpy().squeeze(), cmap="gray")
        ax.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.show()
    plt.close()
