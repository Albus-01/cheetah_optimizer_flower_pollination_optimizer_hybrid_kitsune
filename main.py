import torch
from torch import nn
import numpy as np
import math

from preprocessing_and_metric_functions import load_and_preprocess_data
from model_architecture import KitsuneAutoencoder
from smo_optimizer import hybrid_optimizer

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    X_train, X_test, y_train, y_test = load_and_preprocess_data(file_path="Kitsune.csv", device=device)

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    model = KitsuneAutoencoder().to(device)
    loss_fn = nn.MSELoss()

    def objective_function(x):
        # Unpack the flattened weights vector into the model's layers
        p = 0
        model.encoder.linear_1.weight.data = torch.from_numpy(x[p:p+115*75].reshape(75, 115)).float().to(device)
        p += 115*75
        model.encoder.linear_2.weight.data = torch.from_numpy(x[p:p+75*50].reshape(50, 75)).float().to(device)
        p += 75*50
        model.encoder.linear_3.weight.data = torch.from_numpy(x[p:p+50*25].reshape(25, 50)).float().to(device)
        p += 50*25
        model.encoder.linear_4.weight.data = torch.from_numpy(x[p:p+25*8].reshape(8, 25)).float().to(device)
        p += 25*8
        model.decoder.linear_1.weight.data = torch.from_numpy(x[p:p+8*25].reshape(25, 8)).float().to(device)
        p += 8*25
        model.decoder.linear_2.weight.data = torch.from_numpy(x[p:p+25*50].reshape(50, 25)).float().to(device)
        p += 25*50
        model.decoder.linear_3.weight.data = torch.from_numpy(x[p:p+50*75].reshape(75, 50)).float().to(device)
        p += 50*75
        model.decoder.linear_4.weight.data = torch.from_numpy(x[p:p+75*115].reshape(115, 75)).float().to(device)
        
        # This model is an autoencoder, so it predicts the input itself
        reconstructed_x = model(X_train)
        loss = loss_fn(reconstructed_x, X_train)
        rmse = math.sqrt(loss.item())
        print(f"Current RMSE: {rmse:.6f}")
        
        return rmse

    # Total weights: (115*75)*2 + (75*50)*2 + (50*25)*2 + (25*8)*2 = 27650
    bounds = np.array([[-1, 1]] * 27650)
    n_agents = 50
    n_iterations_coa = 5000
    n_iterations_fpa = 500

    params = {
        'alpha': 0.5,
        'beta': 0.5,
        'delta': 0.5,
        'gamma_val': 0.5,
        'lambda_val': 1.4,
        'p': 0.8
    }

    print("\nStarting Hybrid Optimization for Autoencoder...")
    best_position, best_score = hybrid_optimizer(
        bounds=bounds,
        n_agents=n_agents,
        n_iterations_coa=n_iterations_coa,
        n_iterations_fpa=n_iterations_fpa,
        objective_function=objective_function,
        **params
    )
    
    print("\nOptimization Finished.")
    print(f"Final Best Score (RMSE): {best_score}")