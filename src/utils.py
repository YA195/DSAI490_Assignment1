import os
import random
import numpy as np
import tensorflow as tf


def create_output_dirs(output_dir):
    folders = [
        "reconstructions",
        "latent_plots",
        "generated",
        "denoising",
        "losses",
        "models",
    ]
    os.makedirs(output_dir, exist_ok=True)
    for name in folders:
        os.makedirs(os.path.join(output_dir, name), exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
