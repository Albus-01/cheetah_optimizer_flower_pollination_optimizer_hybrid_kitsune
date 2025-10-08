# Hybrid Optimizer for Anomaly Detection with an Autoencoder

This project utilizes a hybrid metaheuristic algorithm (FPA-COA) to train an Autoencoder for anomaly detection on the Kitsune Network Intrusion Dataset. The goal is to minimize the reconstruction error of network traffic features.

## Project Structure

- `main.py`: The main script that runs the data preprocessing and optimizer.
- `model_architecture.py`: Defines the PyTorch Autoencoder model structure.
- `preprocessing_and_model_training.py`: Contains functions for loading and preparing the Kitsune dataset.
- `smo_optimizer.py`: Implements the hybrid Flower Pollination and Cheetah Optimization algorithm used to train the model.
- `Kitsune.csv`: The dataset file (you must provide this).

## Requirements

The following Python libraries are required:
- `torch`
- `pandas`
- `scikit-learn`
- `imblearn` (for SMOTE)
- `numpy`
- `scipy`

Install them using pip:
```bash
pip install torch pandas scikit-learn imbalanced-learn numpy scipy