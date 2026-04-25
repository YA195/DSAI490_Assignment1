import os
import tensorflow as tf

from .data import load_region_dataset
from .models import build_ae, build_vae
from .utils import create_output_dirs


DEFAULT_REGIONS = ["AbdomenCT", "BreastMRI", "CXR", "ChestCT", "Hand", "HeadCT"]


def train_ae(region, data_dir, output_dir, epochs=10, batch_size=64, latent_dim=2):
    create_output_dirs(output_dir)
    train_ds, val_ds = load_region_dataset(
        data_dir=data_dir,
        region=region,
        image_size=(64, 64),
        batch_size=batch_size,
    )

    ae, _, _ = build_ae(latent_dim=latent_dim, input_shape=(64, 64, 1))
    ae.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    history = ae.fit(train_ds, validation_data=val_ds, epochs=epochs)

    model_path = os.path.join(output_dir, "models", f"ae_{region}.keras")
    ae.save(model_path)
    return ae, history


def train_vae(region, data_dir, output_dir, epochs=10, batch_size=64, latent_dim=2):
    create_output_dirs(output_dir)
    train_ds, val_ds = load_region_dataset(
        data_dir=data_dir,
        region=region,
        image_size=(64, 64),
        batch_size=batch_size,
    )

    vae = build_vae(latent_dim=latent_dim, input_shape=(64, 64, 1))
    vae.build((None, 64, 64, 1))
    vae.compile(optimizer=tf.keras.optimizers.Adam())
    history = vae.fit(train_ds, validation_data=val_ds, epochs=epochs)

    sample_batch, _ = next(iter(val_ds))
    _ = vae(sample_batch[:1], training=False)

    encoder_path = os.path.join(output_dir, "models", f"vae_encoder_{region}.weights.h5")
    decoder_path = os.path.join(output_dir, "models", f"vae_decoder_{region}.weights.h5")
    vae.encoder.save_weights(encoder_path)
    vae.decoder.save_weights(decoder_path)

    weights_path = os.path.join(output_dir, "models", f"vae_{region}.weights.h5")
    try:
        vae.save_weights(weights_path)
    except ValueError:
        pass
    return vae, history


def train_all_regions(
    data_dir,
    output_dir,
    regions=None,
    epochs=10,
    batch_size=64,
    latent_dim=2,
):
    if regions is None:
        regions = DEFAULT_REGIONS

    ae_results = {}
    vae_results = {}

    for region in regions:
        ae_model, ae_history = train_ae(
            region=region,
            data_dir=data_dir,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
        )
        vae_model, vae_history = train_vae(
            region=region,
            data_dir=data_dir,
            output_dir=output_dir,
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
        )
        ae_results[region] = {"model": ae_model, "history": ae_history}
        vae_results[region] = {"model": vae_model, "history": vae_history}

    return ae_results, vae_results
