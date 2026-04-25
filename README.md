# DSAI 490 Assignment 1

## Representation Learning with Autoencoders (AE) and Variational Autoencoders (VAE)

## Assignment Objective
This project implements representation learning experiments on Medical MNIST using TensorFlow/Keras. The work includes reconstruction with Autoencoders, probabilistic latent learning with Variational Autoencoders, latent space visualization, random sample generation, and denoising.

## Dataset Setup
The project expects the image-folder version of Medical MNIST, not npz/csv.

Expected folder structure inside the dataset root:

```
MedicalMNIST/
├── AbdomenCT/
├── BreastMRI/
├── CXR/
├── ChestCT/
├── Hand/
└── HeadCT/
```

Each region folder should contain images organized in subfolders accepted by `tf.keras.utils.image_dataset_from_directory`.

## How To Run In Colab
1. Upload the full `DSAI490_Assignment1` folder to Google Drive.
2. Make sure dataset is available at `/content/drive/MyDrive/MedicalMNIST`.
3. Open `notebook.ipynb` from Drive in Colab.
4. Run all cells from top to bottom.

The notebook handles:
- Drive mount
- Training AE and VAE per region
- Saving outputs and plots

## How To Run Locally
1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Open the notebook and set:
- `PROJECT_DIR` to your local project folder
- `DATA_DIR` to your local `MedicalMNIST` path

4. Run all notebook cells.

## Project Structure

```
DSAI490_Assignment1/
├── notebook.ipynb
├── README.md
├── report.md
├── requirements.txt
├── src/
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── visualize.py
│   └── utils.py
└── outputs/
    ├── reconstructions/
    ├── latent_plots/
    ├── generated/
    ├── denoising/
    └── losses/
```

## Deliverables
- Modular source code for data loading, models, training, and visualization
- Complete notebook for end-to-end experiments
- Output figures for reconstructions, latent plots, generated images, denoising, and losses
- Short technical report (`report.md`)

## AE vs VAE (Short Explanation)
- AE learns a direct latent representation and reconstructs images by minimizing reconstruction error.
- VAE learns a latent distribution with `z_mean` and `z_log_var`, and uses KL divergence to regularize latent space.
- AE usually gives sharper reconstructions, while VAE provides smoother latent interpolation and meaningful random generation.
