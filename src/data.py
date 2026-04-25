import os
import tensorflow as tf


AUTOTUNE = tf.data.AUTOTUNE


def _normalize(images):
    return tf.cast(images, tf.float32) / 255.0


def _to_autoencoder_pairs(images):
    images = _normalize(images)
    return images, images


def load_region_dataset(
    data_dir,
    region,
    image_size=(64, 64),
    batch_size=64,
    val_split=0.2,
    seed=42,
):
    region_dir = os.path.join(data_dir, region)
    if not os.path.isdir(region_dir):
        raise FileNotFoundError(f"Region folder not found: {region_dir}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        region_dir,
        labels=None,
        color_mode="grayscale",
        image_size=image_size,
        batch_size=batch_size,
        validation_split=val_split,
        subset="training",
        seed=seed,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        region_dir,
        labels=None,
        color_mode="grayscale",
        image_size=image_size,
        batch_size=batch_size,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        shuffle=True,
    )

    train_ds = train_ds.map(_to_autoencoder_pairs, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds = val_ds.map(_to_autoencoder_pairs, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    return train_ds, val_ds


def add_gaussian_noise(images, stddev=0.2):
    noise = tf.random.normal(tf.shape(images), mean=0.0, stddev=stddev)
    noisy = images + noise
    return tf.clip_by_value(noisy, 0.0, 1.0)


def make_noisy_dataset(dataset, stddev=0.2):
    def _map_fn(clean, _):
        noisy = add_gaussian_noise(clean, stddev=stddev)
        return noisy, clean

    return dataset.map(_map_fn, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
